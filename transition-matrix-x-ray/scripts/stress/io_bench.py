#!/usr/bin/env python3
"""S4 tests D01-D04: storage throughput, small files, hashing and archive tools (docs/STRESS_TEST_AGENTS_PROMPT.md,
Section 4 S4).

    python scripts/stress/io_bench.py --out artifacts/stress/<run_id> [--smoke] [--tests D01,D02,D03,D04]

D01  Sequential throughput. Writable locations /workspace/data, /workspace/artifacts, /cache (ext4 volumes on F:)
     and /archive (bind mount from C:): a 4 GiB incompressible file (a 256 MiB random seed repeated with cat) written
     with `dd bs=16M iflag=fullblock conv=fdatasync`, then read 3 times with `dd iflag=direct` (fallback: a
     posix_fadvise cache drop and a buffered read, noted as "page cache may inflate the read figure"). /workspace
     (bind mount from E:) is read-only for this suite (rule 4): only a read of every tracked file is timed.
D02  Small files: 50,000 files of 100 KiB on /workspace/data and /archive scratch; create, stat, read and delete
     rates (files/s); one pass, median and IQR over 50 directory batches of 1,000 files.
D03  Hashing: `sha256sum` and Python hashlib MB/s over each D01 file, before it is deleted (so D03 creates the D01
     file when D01 itself is not selected). The two digests must agree.
D04  Archive tools: 2 GiB of synthetic 16-bit PNGs in /archive scratch; `7z a -tzip -v1g` multi-volume archive and
     `7z x` into /workspace/data scratch (3 timed extractions); pigz on a tar file; `unzip` of a zip written by
     Python's zipfile; `rsync -a --checksum` to /archive/stress/<run_id>/backup/; `tar | pigz` and back. Every
     round trip is compared file by file with SHA-256.

All test files live under scratch(kind, run_id)/<test>/ and are deleted at the end of each test; at most one
4 GiB file (D01/D03), 5 GB of small files (D02) or about 6 GiB of archives (D04) exists per location at a time.
Smoke: 16 MiB files, 200 small files, 20 MiB of PNGs (512 px, 4 MiB volumes).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from common import (
    Result,
    median_iqr,
    parse_args,
    scratch,
    sha256_file,
    synthetic_radiograph,
    wanted,
)
from stresskit import drop_file_cache, free_gib, q, sh, short

MIB, GIB = 2**20, 2**30
WRITABLE = [("/workspace/data", "data"), ("/workspace/artifacts", "artifacts"), ("/cache", "cache"),
            ("/archive", "archive")]


def sizes(smoke: bool) -> dict:
    if smoke:
        return {"file": 16 * MIB, "seed": 4 * MIB, "bs": MIB, "bs_dd": "1M", "repeats": 3, "small_files": 200,
                "small_bytes": 100 * 1024, "png_bytes": 20 * MIB, "png_size": 512, "volume": "4m", "timeout": 120,
                "workspace_files": 200}
    return {"file": 4 * GIB, "seed": 256 * MIB, "bs": 16 * MIB, "bs_dd": "16M", "repeats": 3, "small_files": 50_000,
            "small_bytes": 100 * 1024, "png_bytes": 2 * GIB, "png_size": 2048, "volume": "1g", "timeout": 1800,
            "workspace_files": None}


def mb_per_s(nbytes: int, seconds: float) -> float:
    return round(nbytes / 1e6 / seconds, 1) if seconds > 0 else float("nan")


def timed(script: str, timeout_s: float) -> tuple[float, dict]:
    """Wall time of a bash pipeline (perf_counter; common.run rounds to 10 ms) and its run record."""
    start = time.perf_counter()
    res = sh(script, timeout_s)
    return time.perf_counter() - start, res


def checked(res: dict, what: str) -> None:
    if res["returncode"] != 0:
        raise RuntimeError(f"{what} failed (exit {res['returncode']}): {short(res['stderr_tail'])}")


# ---------------------------------------------------------------------------------------------------------------
# D01 and D03
# ---------------------------------------------------------------------------------------------------------------
def workspace_read(sz: dict) -> dict:
    """Read every tracked file of the E: bind mount (never data/ or artifacts/, which are volumes)."""
    proc = subprocess.run(["git", "-C", "/workspace", "--no-optional-locks", "ls-files", "-z"],
                          capture_output=True, check=False)
    names = [n for n in proc.stdout.decode().split("\0") if n and not n.startswith(("data/", "artifacts/"))]
    names = names[: sz["workspace_files"]] if sz["workspace_files"] else names
    samples, total = [], 0
    for _ in range(sz["repeats"]):
        total, start = 0, time.perf_counter()
        for name in names:
            try:
                with open(Path("/workspace") / name, "rb") as fh:
                    while block := fh.read(MIB):
                        total += len(block)
            except OSError:
                continue   # tracked but absent from the working tree
        samples.append(time.perf_counter() - start)
    stats = median_iqr(samples)
    return {"mount": "/workspace", "files": len(names), "bytes": total, "read_s": stats,
            "read_mb_per_s": mb_per_s(total, stats["median"]),
            "write": "skipped: /workspace is read-only for this suite (rule 4)",
            "caveat": "small files, recently read by git: page cache may inflate the read figure"}


def seed_file(args, sz: dict) -> Path:
    """The incompressible source: seed bytes from /dev/urandom, repeated with cat to build each test file."""
    path = scratch("cache", args.run_id) / "io_seed.bin"
    if not path.exists() or path.stat().st_size != sz["seed"]:
        res = sh(f"head -c {sz['seed']} /dev/urandom > {q(path)}", sz["timeout"])
        checked(res, "seed generation")
    return path


def seq_location(args, sz: dict, mount: str, kind: str, seed: Path, want01: bool, want03: bool) -> tuple[dict, dict]:
    folder = scratch(kind, args.run_id) / "d01"
    folder.mkdir(exist_ok=True)
    test_file = folder / "seq_test.bin"
    d01: dict = {"mount": mount, "free_gib_before": free_gib(folder)}
    d03: dict = {"mount": mount}
    if d01["free_gib_before"] < sz["file"] / GIB + 1:
        d01["skipped"] = d03["skipped"] = "insufficient free space"
        return d01, d03
    count, copies = sz["file"] // sz["bs"], sz["file"] // sz["seed"]
    write = (f"for i in $(seq {copies}); do cat {q(seed)}; done | "
             f"dd of={q(test_file)} bs={sz['bs_dd']} count={count} iflag=fullblock conv=fdatasync status=none")
    try:
        writes = []
        for _ in range(sz["repeats"] if want01 else 1):
            test_file.unlink(missing_ok=True)
            seconds, res = timed(write, sz["timeout"])
            checked(res, "dd write")
            writes.append(seconds)
        if want01:
            stats = median_iqr(writes)
            d01.update(write_s=stats, write_mb_per_s=mb_per_s(sz["file"], stats["median"]))
            direct = f"dd if={q(test_file)} of=/dev/null bs={sz['bs_dd']} iflag=direct status=none"
            buffered = f"dd if={q(test_file)} of=/dev/null bs={sz['bs_dd']} status=none"
            seconds, res = timed(direct, sz["timeout"])
            d01["read_mode"] = "O_DIRECT" if res["returncode"] == 0 else "buffered"
            reads = []
            for _ in range(sz["repeats"]):
                if d01["read_mode"] == "O_DIRECT":
                    seconds, res = timed(direct, sz["timeout"])
                else:
                    drop_file_cache(test_file)
                    seconds, res = timed(buffered, sz["timeout"])
                checked(res, "dd read")
                reads.append(seconds)
            stats = median_iqr(reads)
            d01.update(read_s=stats, read_mb_per_s=mb_per_s(sz["file"], stats["median"]))
            if d01["read_mode"] != "O_DIRECT":
                d01["caveat"] = "O_DIRECT unsupported; page cache may inflate the read figure"
        if want03:
            d03.update(hash_file(sz, test_file))
    finally:
        test_file.unlink(missing_ok=True)
        d01["free_gib_after"] = free_gib(folder)
    return d01, d03


def hash_file(sz: dict, path: Path) -> dict:
    tool, lib, digests = [], [], set()
    for _ in range(sz["repeats"]):
        drop_file_cache(path)
        seconds, res = timed(f"sha256sum {q(path)}", sz["timeout"])
        checked(res, "sha256sum")
        digests.add(res["stdout_tail"].split()[0])
        tool.append(seconds)
    lib_digests = set()
    for _ in range(sz["repeats"]):
        drop_file_cache(path)
        start = time.perf_counter()
        lib_digests.add(sha256_file(path))
        lib.append(time.perf_counter() - start)
    tool_stats, lib_stats = median_iqr(tool), median_iqr(lib)
    return {"bytes": sz["file"], "sha256sum_s": tool_stats, "sha256sum_mb_per_s": mb_per_s(sz["file"], tool_stats["median"]),
            "hashlib_s": lib_stats, "hashlib_mb_per_s": mb_per_s(sz["file"], lib_stats["median"]),
            "digests_agree": len(digests | lib_digests) == 1,
            "caveat": "cache drop is advisory (posix_fadvise); on bind mounts the page cache may inflate the figure"}


def d01_d03(args, want01: bool, want03: bool) -> None:
    sz = sizes(args.smoke)
    params = {"file_bytes": sz["file"], "seed_bytes": sz["seed"], "dd_bs": sz["bs_dd"], "repeats": sz["repeats"],
              "locations": [m for m, _ in WRITABLE] + (["/workspace (read-only)"] if want01 else [])}
    r01 = Result(args, "D01", "S4", params) if want01 else None
    r03 = Result(args, "D03", "S4", params) if want03 else None
    active = [r for r in (r01, r03) if r is not None]
    rows01, rows03 = [], []
    try:
        seed = seed_file(args, sz)
        for mount, kind in WRITABLE:
            try:
                d01, d03 = seq_location(args, sz, mount, kind, seed, want01, want03)
            except (RuntimeError, OSError) as exc:
                for r in active:
                    r.error(f"{mount}: {short(exc)}")
                continue
            rows01.append(d01)
            rows03.append(d03)
        if want01:
            rows01.append(workspace_read(sz))
    except Exception as exc:  # noqa: BLE001 - recorded in the results, which are still written below
        for r in active:
            r.error(f"{type(exc).__name__}: {short(exc)}")
    finally:
        (scratch("cache", args.run_id) / "io_seed.bin").unlink(missing_ok=True)
        for _, kind in WRITABLE:
            shutil.rmtree(scratch(kind, args.run_id) / "d01", ignore_errors=True)
    if r01 is not None:
        r01.metric("locations", rows01)
        measured = [row for row in rows01 if "write_mb_per_s" in row]
        r01.check("all_writable_locations_measured", len(measured), "==", len(WRITABLE))
        r01.finish()
    if r03 is not None:
        r03.metric("locations", rows03)
        hashed = [row for row in rows03 if "digests_agree" in row]
        r03.check("all_locations_hashed", len(hashed), "==", len(WRITABLE))
        r03.check("sha256sum_equals_hashlib", all(row["digests_agree"] for row in hashed), "==", True)
        r03.finish()


# ---------------------------------------------------------------------------------------------------------------
# D02 small files
# ---------------------------------------------------------------------------------------------------------------
def small_files(args, sz: dict, kind: str) -> dict:
    """One pass of create, stat, read and delete; each directory of files is one timing batch.

    50,000 files take about 15 minutes per pass on the C: bind mount (smoke rates), so the repeats of rule 8 are
    the 50 batches of 1,000 files per phase rather than three full passes; median and IQR are over batches.
    """
    base = scratch(kind, args.run_id) / "d02"
    n, nbytes = sz["small_files"], sz["small_bytes"]
    need = n * nbytes / GIB + 1
    if free_gib(scratch(kind, args.run_id)) < need:
        return {"skipped": f"less than {need:.1f} GiB free"}
    per_dir = max(1, min(1000, n // 10))
    batches = [[(i, base / f"d{b:03d}" / f"f{i:06d}.bin") for i in range(b * per_dir, min(n, (b + 1) * per_dir))]
               for b in range(-(-n // per_dir))]
    payload = os.urandom(nbytes)
    phases: dict[str, list[float]] = {"create": [], "stat": [], "read": [], "delete": []}
    sizes_ok, total = True, 0
    try:
        for batch in batches:
            batch[0][1].parent.mkdir(parents=True, exist_ok=True)
        for batch in batches:
            start = time.perf_counter()
            for i, path in batch:
                with open(path, "wb") as fh:
                    fh.write(i.to_bytes(8, "little") + payload[8:])   # distinct content per file
            phases["create"].append(time.perf_counter() - start)
        for batch in batches:
            start = time.perf_counter()
            sizes_ok &= all(os.stat(path).st_size == nbytes for _, path in batch)
            phases["stat"].append(time.perf_counter() - start)
        for batch in batches:
            start = time.perf_counter()
            for _, path in batch:
                with open(path, "rb") as fh:
                    total += len(fh.read())
            phases["read"].append(time.perf_counter() - start)
        for batch in batches:
            start = time.perf_counter()
            for _, path in batch:
                path.unlink()
            phases["delete"].append(time.perf_counter() - start)
    finally:
        shutil.rmtree(base, ignore_errors=True)
    result = {"files": n, "file_bytes": nbytes, "files_per_batch": per_dir, "batches": len(batches),
              "sizes_ok": sizes_ok, "bytes_read": total,
              "caveat": "reads follow the writes, so the page cache may inflate the read rate"}
    for phase, samples in phases.items():
        stats = median_iqr(samples)
        result[f"{phase}_batch_s"] = stats
        result[f"{phase}_files_per_s"] = round(per_dir / stats["median"], 1)
        result[f"{phase}_total_s"] = round(sum(samples), 2)
    return result


def d02(args) -> None:
    sz = sizes(args.smoke)
    with Result(args, "D02", "S4", {"files": sz["small_files"], "file_bytes": sz["small_bytes"],
                                    "timing": "one pass; median and IQR over directory batches of 1,000 files",
                                    "locations": ["/workspace/data", "/archive"]}) as r:
        rows = {}
        for mount, kind in (("/workspace/data", "data"), ("/archive", "archive")):
            rows[mount] = small_files(args, sz, kind)
        r.metric("locations", rows)
        r.check("all_files_round_trip", all(row.get("sizes_ok") and row.get("bytes_read") ==
                                            sz["small_files"] * sz["small_bytes"] for row in rows.values()), "==", True)


# ---------------------------------------------------------------------------------------------------------------
# D04 archive tools on the acquisition path
# ---------------------------------------------------------------------------------------------------------------
def make_png(path: str, size: int, seed: int) -> int:
    """One synthetic 16-bit grayscale PNG (Pillow mode I;16); returns its size in bytes."""
    from PIL import Image
    arr, _, _ = synthetic_radiograph(size, seed, bits=16)
    Image.fromarray(arr).save(path, format="PNG", compress_level=1)
    return Path(path).stat().st_size


def manifest(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): sha256_file(p) for p in sorted(root.rglob("*")) if p.is_file()}


def compare(reference: dict[str, str], root: Path) -> dict:
    got = manifest(root) if root.exists() else {}
    missing = sorted(set(reference) - set(got))
    mismatched = sorted(k for k in reference if k in got and got[k] != reference[k])
    return {"files": len(reference), "missing": len(missing), "mismatched": len(mismatched),
            "extra": len(set(got) - set(reference)), "examples": (missing + mismatched)[:3],
            "identical": not missing and not mismatched}


def d04(args) -> None:
    sz = sizes(args.smoke)
    work = scratch("archive", args.run_id) / "d04"
    src, arch = work / "src", work / "archives"
    dest_root = scratch("data", args.run_id) / "d04"
    backup = scratch("archive", args.run_id) / "backup"
    params = {"png_target_bytes": sz["png_bytes"], "png_size": sz["png_size"], "volume": sz["volume"],
              "src": str(src), "extract_to": str(dest_root), "rsync_backup": str(backup)}
    with Result(args, "D04", "S4", params) as r:
        try:
            for folder in (src, arch, dest_root):
                folder.mkdir(parents=True, exist_ok=True)
            # 1. synthetic PNGs: size the batch from the first image, then generate the rest in 8 processes
            first = make_png(str(src / "img_00000.png"), sz["png_size"], 0)
            count = max(2, -(-sz["png_bytes"] // first))
            start = time.perf_counter()
            with ProcessPoolExecutor(max_workers=8) as pool:
                list(pool.map(make_png, [str(src / f"img_{i:05d}.png") for i in range(1, count)],
                              [sz["png_size"]] * (count - 1), range(1, count)))
            ref = manifest(src)
            total = sum((src / name).stat().st_size for name in ref)
            r.metric("source", {"files": len(ref), "bytes": total, "generate_s": round(time.perf_counter() - start, 1)})
            steps: dict[str, dict] = {}

            # 2. 7z multi-volume zip in /archive, extracted three times into /workspace/data
            zip7 = arch / "pngs.zip"
            seconds, res = timed(f"cd {q(src)} && 7z a -tzip -mx=0 -v{sz['volume']} -bd -y {q(zip7)} .", sz["timeout"])
            checked(res, "7z a")
            volumes = sorted(p.name for p in arch.glob("pngs.zip.*"))
            extracts, check = [], {}
            for _ in range(sz["repeats"]):
                out = dest_root / "7z"
                shutil.rmtree(out, ignore_errors=True)
                t_x, res_x = timed(f"7z x {q(arch / 'pngs.zip.001')} -o{q(out)} -y -bd", sz["timeout"])
                checked(res_x, "7z x")
                extracts.append(t_x)
                check = compare(ref, out)
            stats = median_iqr(extracts)
            steps["7z_multivolume"] = {"archive_s": round(seconds, 2), "archive_mb_per_s": mb_per_s(total, seconds),
                                       "volumes": volumes, "extract_s": stats,
                                       "extract_mb_per_s": mb_per_s(total, stats["median"]), **check}
            shutil.rmtree(dest_root / "7z", ignore_errors=True)
            for part in arch.glob("pngs.zip.*"):
                part.unlink()

            # 3. pigz round trip of a tar file
            tar_file, back = arch / "src.tar", dest_root / "src_roundtrip.tar"
            checked(sh(f"tar -cf {q(tar_file)} -C {q(src)} .", sz["timeout"]), "tar")
            t_c, res = timed(f"pigz -k -p 8 {q(tar_file)}", sz["timeout"])
            checked(res, "pigz")
            t_d, res = timed(f"pigz -d -c -p 8 {q(tar_file)}.gz > {q(back)}", sz["timeout"])
            checked(res, "pigz -d")
            same = sha256_file(tar_file) == sha256_file(back)
            steps["pigz"] = {"compress_s": round(t_c, 2), "decompress_s": round(t_d, 2),
                             "decompress_mb_per_s": mb_per_s(tar_file.stat().st_size, t_d), "identical": same}
            for path in (tar_file, Path(f"{tar_file}.gz"), back):
                path.unlink(missing_ok=True)

            # 4. unzip of a zip written by Python's zipfile
            zpy, out = arch / "pngs_py.zip", dest_root / "unzip"
            start = time.perf_counter()
            with zipfile.ZipFile(zpy, "w", compression=zipfile.ZIP_STORED) as zf:
                for name in ref:
                    zf.write(src / name, arcname=name)
            t_zip = time.perf_counter() - start
            t_u, res = timed(f"unzip -q -o {q(zpy)} -d {q(out)}", sz["timeout"])
            checked(res, "unzip")
            steps["unzip"] = {"zipfile_create_s": round(t_zip, 2), "unzip_s": round(t_u, 2),
                              "unzip_mb_per_s": mb_per_s(total, t_u), **compare(ref, out)}
            zpy.unlink(missing_ok=True)
            shutil.rmtree(out, ignore_errors=True)

            # 5. rsync --checksum to the archive backup folder
            t_r, res = timed(f"rsync -a --checksum {q(src)}/ {q(backup)}/", sz["timeout"])
            checked(res, "rsync")
            steps["rsync_checksum"] = {"s": round(t_r, 2), "mb_per_s": mb_per_s(total, t_r), **compare(ref, backup)}
            shutil.rmtree(backup, ignore_errors=True)

            # 6. tar piped to pigz, and back
            tgz, out = arch / "stream.tgz", dest_root / "tarpigz"
            t_c, res = timed(f"tar -cf - -C {q(src)} . | pigz -p 8 > {q(tgz)}", sz["timeout"])
            checked(res, "tar | pigz")
            t_d, res = timed(f"mkdir -p {q(out)} && pigz -dc -p 8 {q(tgz)} | tar -xf - -C {q(out)}", sz["timeout"])
            checked(res, "pigz -dc | tar -x")
            steps["tar_pigz"] = {"pack_s": round(t_c, 2), "unpack_s": round(t_d, 2),
                                 "unpack_mb_per_s": mb_per_s(total, t_d), **compare(ref, out)}
            r.metric("round_trips", steps)
            for name, step in steps.items():
                r.check(f"{name}_byte_identical", bool(step["identical"]), "==", True)
            r.check("7z_made_multiple_volumes", len(steps["7z_multivolume"]["volumes"]), ">=", 2)
        finally:
            shutil.rmtree(work, ignore_errors=True)
            shutil.rmtree(dest_root, ignore_errors=True)
            shutil.rmtree(backup, ignore_errors=True)


def main() -> int:
    args = parse_args("S4 storage, hashing and archive-tool tests D01-D04")
    if wanted(args, "D01") or wanted(args, "D03"):
        d01_d03(args, wanted(args, "D01"), wanted(args, "D03"))
    if wanted(args, "D02"):
        d02(args)
    if wanted(args, "D04"):
        d04(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
