"""Label-blind MIMIC-CXR external sample (SPECIFICATION.md 3.0.0 Section 4.3; configs/cohorts.yaml `mimic`).

`sample` reads only identifiers and view metadata: the JPG metadata, the official split file (identifier
columns only), IMAGE_FILENAMES, the official study/patient identifier catalog (no report text archive) and,
optionally, MIMIC-IV hosp.patients (age). Universe: patients with at least one JPG whose ViewPosition is PA
or AP and whose parent study has a report. The first N patients by SHA256(salt + namespaced id), ties by the
id, are selected; every eligible study of a selected patient is kept with one image, the smallest eligible
dicom_id. With --require-labels-absent the run refuses before inputs if label/derivative payloads,
report archives or extracted reports (including partial artifacts) are present. Directory membership
and filenames establish absence; report content is never opened and unverifiable locations refuse.

`mscxr-paths` (run after the sample is frozen) maps MS-CXR image file names to release paths.

    python scripts/data/mimic_sample.py sample --mimic-root /workspace/data/restricted/mimic \
        --reports <report archive> --out-dir /workspace/data/manifests --require-labels-absent
"""
from __future__ import annotations

import argparse
import csv
import datetime
import gzip
import hashlib
import io
import json
import pathlib
import re
import stat
import sys
import tarfile
import zipfile

JPG = pathlib.PurePosixPath("mimic-cxr-jpg/2.1.0")
LABEL_FILES = [JPG / "mimic-cxr-2.0.0-chexpert.csv.gz", JPG / "mimic-cxr-2.0.0-negbio.csv.gz",
               JPG / "mimic-cxr-2.1.0-test-set-labeled.csv", pathlib.PurePosixPath("chest-imagenome"),
               pathlib.PurePosixPath("ms-cxr"),
               pathlib.PurePosixPath("mimic-cxr/2.1.0/mimic-cxr-reports.zip"),
               pathlib.PurePosixPath("mimic-cxr/2.1.0/mimic-cxr-reports.tar.gz")]
FRONTAL = {"PA", "AP"}
PATH_RE = re.compile(r"^files/p\d{2}/p(\d+)/s(\d+)/([^/]+)\.jpg$")
REPORT_RE = re.compile(r"(?:^|/)p(\d+)/s(\d+)\.txt$")


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def open_text(path: pathlib.Path) -> io.TextIOBase:
    """Text handle for a plain or gzip-compressed CSV; callers use it in a with statement."""
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open(encoding="utf-8", newline="")


def read_config(path: pathlib.Path) -> dict:
    import yaml  # pyyaml is in the locked environment

    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)["mimic"]


def report_studies(archive: pathlib.Path) -> set[tuple[str, str]]:
    """Report-bearing studies from the identifier catalog; legacy archive names only after freeze."""
    if archive.name == "cxr-study-list.csv.gz":
        # Official study/patient identifiers establish the report-bearing universe
        # without downloading or opening any report text before the sample freeze.
        out, seen_studies = set(), set()
        with open_text(archive) as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames or []
            if len(fields) != len(set(fields)) or set(fields) not in (
                {"subject_id", "study_id"}, {"subject_id", "study_id", "path"}
            ):
                raise SystemExit("REFUSED: study identifier catalog has an unexpected schema")
            for row in reader:
                if None in row or any(not re.fullmatch(r"[0-9]+", row.get(k) or "")
                                      for k in ("subject_id", "study_id")):
                    raise SystemExit("REFUSED: study identifier catalog has a malformed identifier row")
                subject, study = str(int(row["subject_id"])), str(int(row["study_id"]))
                if int(subject) <= 0 or int(study) <= 0 or study in seen_studies:
                    raise SystemExit("REFUSED: study identifier catalog repeats or invalidates a study")
                if "path" in row:
                    match = REPORT_RE.search(row["path"] or "")
                    if not match or (str(int(match[1])), str(int(match[2]))) != (subject, study):
                        raise SystemExit("REFUSED: study identifier catalog path contradicts its identifiers")
                out.add((subject, study))
                seen_studies.add(study)
        if not out:
            raise SystemExit("REFUSED: study identifier catalog is empty")
        return out
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            names = z.namelist()
    else:
        with tarfile.open(archive, "r:*") as t:
            names = [m.name for m in t if m.isfile()]
    out = set()
    for n in names:
        m = REPORT_RE.search(n)
        if m:
            out.add((str(int(m.group(1))), str(int(m.group(2)))))
    if not out:
        raise SystemExit("no report member names matched the required identifier grammar")
    return out


def adults(patients_csv: pathlib.Path) -> set[str]:
    """Subjects with MIMIC-IV anchor_age > 18 (Decision DEC-2 rule as proposed)."""
    with open_text(patients_csv) as fh:
        return {str(int(r["subject_id"])) for r in csv.DictReader(fh) if r["anchor_age"] and int(r["anchor_age"]) > 18}


def require_label_blind_absence(root: pathlib.Path) -> None:
    """Inspect names/metadata only, preserving payloads, sidecars and anomalous entries."""
    def members(directory):
        # Do not follow even broken directory symlinks while establishing absence.
        for parent in reversed((directory, *directory.parents)):
            try:
                mode = parent.lstat().st_mode
            except FileNotFoundError:
                return ()
            if not stat.S_ISDIR(mode):
                raise SystemExit("REFUSED: label-blind absence cannot be established (details withheld)")
        return directory.iterdir()

    def present(unexpected=False):
        if unexpected:
            raise SystemExit("REFUSED: unexpected file under the MIMIC root (counts only): 1")
        raise SystemExit("REFUSED: label, report or derivative files already on disk (counts only): 1")

    try:
        parents = {}
        for relative in LABEL_FILES:
            parents.setdefault(root / relative.parent, set()).add(relative.name.casefold())
        for parent, names in parents.items():
            for entry in members(parent):
                name = entry.name.casefold()
                if any(name == blocked or name.startswith(blocked + ".") for blocked in names):
                    present()
        # The root includes extraction mistakes, other releases and private AWS staging.
        # Only identifier/index metadata, its known recovery artifacts and adopted index receipts
        # can attest absence without reading content. Unknown payloads stay preserved and block.
        release = pathlib.PurePosixPath("mimic-cxr/2.1.0")
        metadata = {
            JPG: {"license.txt", "sha256sums.txt", "image_filenames",
                  "mimic-cxr-2.0.0-metadata.csv.gz", "mimic-cxr-2.0.0-split.csv.gz"},
            release: {"license.txt", "sha256sums.txt", "cxr-record-list.csv.gz", "cxr-study-list.csv.gz"},
            pathlib.PurePosixPath("mimiciv/3.1"): {"license.txt", "sha256sums.txt"},
            pathlib.PurePosixPath("mimiciv/3.1/hosp"): {"patients.csv.gz"},
        }
        artifact_suffix = re.compile(
            r"(?:\.(?:part|aria2))?(?:\.(?:pre-aws-[0-9a-f]{32}|unverified-[0-9]{8}t[0-9]{6}z|"
            r"pre-wget-[0-9]{8}t[0-9]{6}z-[0-9]+))?"
        )
        pending = [root]
        while pending:
            for entry in members(pending.pop()):
                mode = entry.lstat().st_mode
                name = entry.name.casefold()
                relative = pathlib.PurePosixPath(entry.relative_to(root).as_posix())
                if stat.S_ISDIR(mode):
                    if relative.parts[0] == "_aws_staging" and len(relative.parts) > 1:
                        present(unexpected=True)
                    if ".txt" in name or name.startswith("mimic-cxr-reports"):
                        present()
                    pending.append(entry)
                elif not stat.S_ISREG(mode):
                    raise SystemExit("REFUSED: label-blind absence cannot be established (details withheld)")
                elif any(name.startswith(allowed) and artifact_suffix.fullmatch(name[len(allowed):])
                         for allowed in metadata.get(relative.parent, ())):
                    continue
                elif relative.parent == pathlib.PurePosixPath("_aws_staging") and re.fullmatch(r"[0-9a-f]{64}\.(?:ok|size|result)", entry.name):
                    # Worker/adopter retain receipts, measured sizes and copied/skipped results; no payloads.
                    continue
                elif relative.is_relative_to(release / "files") and name.endswith(".dcm"):
                    continue
                else:
                    report_like = name.startswith("mimic-cxr-reports") or re.fullmatch(r"s[0-9]+(?:\..*)?", name)
                    present(unexpected=not report_like)
    except OSError:
        raise SystemExit("REFUSED: label-blind absence cannot be established (details withheld)") from None


def build(args) -> int:
    root = pathlib.Path(args.mimic_root)
    if args.require_labels_absent:
        require_label_blind_absence(root)
    cohort = read_config(pathlib.Path(args.config))
    if cohort.get("age_rule") == "mimiciv_anchor_age_gt_18" and not args.patients:
        raise SystemExit("REFUSED: configured adult MIMIC sample requires --patients before any sample input is opened")
    if args.require_labels_absent and pathlib.Path(args.reports).name != "cxr-study-list.csv.gz":
        raise SystemExit("REFUSED: label-blind sampling requires the study identifier catalog, not report text archives")
    cfg = cohort["patient_sample"]
    salt, n_target = cfg["hash_salt"], int(cfg["n_patients"])
    args.id_format = args.id_format or cfg.get("namespaced_id_format")
    if not args.id_format or "{subject_id}" not in args.id_format:
        raise SystemExit("namespaced id format (Decision DEC-1) missing: set mimic.patient_sample.namespaced_id_format "
                         "in configs/cohorts.yaml, e.g. 'mimic:{subject_id}'")

    jpg = root / JPG
    inputs = {"metadata": jpg / "mimic-cxr-2.0.0-metadata.csv.gz", "split": jpg / "mimic-cxr-2.0.0-split.csv.gz",
              "image_filenames": jpg / "IMAGE_FILENAMES", "reports": pathlib.Path(args.reports)}
    if args.patients:
        inputs["mimiciv_patients"] = pathlib.Path(args.patients)
    for k, p in inputs.items():
        if not p.is_file():
            raise SystemExit(f"missing input {k}")

    with open_text(inputs["metadata"]) as fh:
        view = {r["dicom_id"]: (r["ViewPosition"] or "").strip() for r in csv.DictReader(fh)}
    with open_text(inputs["split"]) as fh:
        ids = {r["dicom_id"]: (str(int(r["subject_id"])), str(int(r["study_id"]))) for r in csv.DictReader(fh)}
    paths: dict[str, str] = {}
    with inputs["image_filenames"].open(encoding="utf-8") as fh:
        for line in fh:
            rel = line.strip()
            if not rel:
                continue
            m = PATH_RE.match(rel)
            if not m:
                raise SystemExit("unexpected IMAGE_FILENAMES identifier path")
            subj, study, dicom = str(int(m.group(1))), str(int(m.group(2))), m.group(3)
            if dicom in ids and ids[dicom] != (subj, study):
                raise SystemExit("identifier mismatch between image path and split")
            paths[dicom] = rel
    reports = report_studies(inputs["reports"])
    adult = adults(inputs["mimiciv_patients"]) if args.patients else None

    eligible: dict[str, dict[str, list[str]]] = {}   # subject -> study -> [dicom_id]
    counts = {"jpg_images": len(paths), "frontal_with_report": 0, "not_in_split": 0}
    for dicom, rel in paths.items():
        if dicom not in ids:
            counts["not_in_split"] += 1
            continue
        subj, study = ids[dicom]
        if view.get(dicom) in FRONTAL and (subj, study) in reports:
            counts["frontal_with_report"] += 1
            eligible.setdefault(subj, {}).setdefault(study, []).append(dicom)
    counts["universe_patients_before_age"] = len(eligible)
    if adult is not None:
        eligible = {s: v for s, v in eligible.items() if s in adult}
    counts["universe_patients"] = len(eligible)
    if len(eligible) < n_target:
        raise SystemExit(f"universe has {len(eligible)} patients, fewer than {n_target}")

    ranked = sorted((hashlib.sha256((salt + args.id_format.format(subject_id=s)).encode("utf-8")).hexdigest(),
                     args.id_format.format(subject_id=s), s) for s in eligible)
    rows = []
    for rank, (h, ns_id, subj) in enumerate(ranked[:n_target], 1):
        for study in sorted(eligible[subj], key=int):
            dicom = min(eligible[subj][study])
            rows.append([rank, ns_id, subj, h, study, dicom, view[dicom], paths[dicom]])

    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "mimic_sample_manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["rank", "namespaced_patient_id", "subject_id", "patient_hash", "study_id", "dicom_id",
                    "view_position", "jpg_relpath"])
        w.writerows(rows)
    (out / "mimic_sample_jpg_paths.txt").write_text("".join(r[7] + "\n" for r in rows), encoding="utf-8", newline="\n")
    views = {v: sum(1 for r in rows if r[6] == v) for v in sorted(FRONTAL)}
    summary = {
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "rule": "SPECIFICATION.md 3.0.0 Section 4.3", "hash_salt": salt, "n_patients": n_target,
        "id_format": args.id_format, "age_restriction": "mimiciv_anchor_age_gt_18" if adult is not None else "none_age_UNKNOWN",
        "label_files_absent_at_run": bool(args.require_labels_absent),
        "inputs": {k: {"path": str(p), "sha256": sha256_file(p)} for k, p in inputs.items()},
        "counts": {**counts, "selected_patients": n_target, "selected_studies": len(rows), "selected_images": len(rows),
                   "views": views},
        "manifest": {"path": str(manifest), "sha256": sha256_file(manifest)},
    }
    (out / "mimic_sample_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"manifest_sha256": summary["manifest"]["sha256"], **summary["counts"]}))
    return 0


def mscxr_paths(args) -> int:
    root = pathlib.Path(args.mimic_root)
    index = {}
    with (root / JPG / "IMAGE_FILENAMES").open(encoding="utf-8") as fh:
        for line in fh:
            rel = line.strip()
            if rel:
                index[pathlib.PurePosixPath(rel).stem] = rel
    with open(args.mscxr_json, encoding="utf-8") as fh:
        stems = sorted({pathlib.PurePosixPath(im["file_name"]).stem for im in json.load(fh)["images"]})
    missing = [s for s in stems if s not in index]
    if missing:
        raise SystemExit(f"{len(missing)} MS-CXR images missing from IMAGE_FILENAMES")
    have = set()
    if args.exclude_paths:
        with open(args.exclude_paths, encoding="utf-8") as fh:
            have = {line.strip() for line in fh if line.strip()}
    new = [index[s] for s in stems if index[s] not in have]
    pathlib.Path(args.out).write_text("".join(p + "\n" for p in new), encoding="utf-8", newline="\n")
    print(json.dumps({"mscxr_images": len(stems), "already_in_sample": len(stems) - len(new), "additional": len(new)}))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--mimic-root", required=True)
    s.add_argument("--reports", required=True, help="mimic-cxr 2.1.0 cxr-study-list.csv.gz; legacy report archives only after freeze")
    s.add_argument("--patients", help="MIMIC-IV hosp/patients.csv.gz, only if Decision DEC-2 is yes")
    s.add_argument("--id-format", help='override of mimic.patient_sample.namespaced_id_format (Decision DEC-1)')
    s.add_argument("--config", default="configs/cohorts.yaml")
    s.add_argument("--out-dir", required=True)
    s.add_argument("--require-labels-absent", action="store_true")
    s.set_defaults(func=build)
    m = sub.add_parser("mscxr-paths")
    m.add_argument("--mimic-root", required=True)
    m.add_argument("--mscxr-json", required=True)
    m.add_argument("--exclude-paths", help="paths already fetched (the sample list)")
    m.add_argument("--out", required=True)
    m.set_defaults(func=mscxr_paths)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001 - private rows can appear in parser and filesystem errors
        sys.exit("REFUSED: invalid or incomplete private MIMIC input (details withheld)")
