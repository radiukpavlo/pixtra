"""The bundle freeze of the submission bundle (make_submission_bundle.py): supplement numbers frozen by label, and the
results pipeline's build output copied in by hash.

F-5 option (b), widened to every supplement label the article references (F-3): the article cites supplement tables
and figures as ``\\ref{S-<label>}`` through xr-hyper, which needs supply.aux beside main.tex. MDPI's build cannot be
relied on for that, so the bundle copy of main.tex carries the numbers as text. They are frozen once, at the final
freeze, in manuscript/journal/article/frozen_s_labels.json (a build input, not part of the submission zip); every
bundle run checks that the frozen labels are exactly the ones main.tex references, that supply.tex is the one they were
frozen from, and that the bundle's own supply build gives the same numbers. The numbers are read from supply.aux by
:func:`aux_numbers` only, which keeps the label and the number field of a ``\\newlabel`` line and nothing else (PI FINAL
2154). Any mismatch fails closed.

B-2 and B-3: the two documents read the results pipeline's values file, tables and figures through ``\\rpout``, an
absolute path on the authors' computer. The bundle copies exactly the files the documents use from ONE named pipeline
build folder into ``rp/``, checks each copy's SHA-256 against that folder's assets.json (whose own SHA-256 is named at
the freeze), and points ``\\rpout`` at ``rp``. The copied files are never decoded, printed or scanned.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

FROZEN_SCHEMA = "cxr.frozen_s_labels/1"
FROZEN_FILE = "frozen_s_labels.json"
RP_DIR = "rp"
S_REF = re.compile(r"\\ref\{S-([^{}]+)\}")
S_ARGUMENT = re.compile(r"[{\[]S-")                       # any S- argument left: \ref*{S-, \hyperref[S-, \nameref{S- ...
XR_LINES = (re.compile(r"^\\usepackage\{xr-hyper\}[^\n]*\n", re.MULTILINE),
            re.compile(r"^\\externaldocument\[S-\]\{supply\}[^\n]*\n", re.MULTILINE))
NEWLABEL = re.compile(r"\\newlabel\{([^{}]+)\}\{\{([^{}]*)\}")
RPOUT_DEFINITION = re.compile(r"^\\newcommand\{\\rpout\}\{[^{}\n]*\}[ \t]*$", re.MULTILINE)
RP_USE = re.compile(r"\\(?:InputIfFileExists|input|includegraphics(?:\[[^\]]*\])?)\{\\rpout/([^{}]+)\}")
DRIVE = re.compile(r"[A-Za-z]:")
SHA256 = re.compile(r"[0-9a-f]{64}")


class FreezeError(RuntimeError):
    """A bundle freeze refusal; the message names labels, files and checks, never a value or a source line."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------------------------------------ supplement labels
def s_labels(main_tex: str) -> list[str]:
    """The supplement labels main.tex references as \\ref{S-<label>} (without the S- prefix), sorted."""
    return sorted(set(S_REF.findall(main_tex)))


def aux_numbers(aux_text: str) -> dict[str, str]:
    """label -> number field of every \\newlabel line of an .aux file (PI FINAL 2154: nothing else is kept)."""
    out: dict[str, str] = {}
    for line in aux_text.splitlines():
        m = NEWLABEL.match(line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def frozen_doc(labels: list[str], numbers: dict[str, str], supply_tex: bytes) -> dict:
    """The frozen store: the number of every label main references, from the supply build at the freeze."""
    missing = [lab for lab in labels if lab not in numbers]
    if missing:
        raise FreezeError(f"supply.aux has no number for {len(missing)} referenced label(s): {', '.join(missing)}")
    return {"schema": FROZEN_SCHEMA, "supply_tex_sha256": sha256_bytes(supply_tex),
            "labels": {lab: numbers[lab] for lab in labels}}


def load_frozen(path: Path) -> dict:
    """The committed frozen store; refuses a missing, malformed or not yet frozen file."""
    if not path.is_file():
        raise FreezeError(f"{path.name} is missing: run --freeze-labels at the final freeze")
    doc = json.loads(path.read_text(encoding="ascii"))
    labels = doc.get("labels") if isinstance(doc, dict) else None
    if (not isinstance(doc, dict) or doc.get("schema") != FROZEN_SCHEMA
            or not isinstance(doc.get("supply_tex_sha256"), str) or not SHA256.fullmatch(doc["supply_tex_sha256"])):
        raise FreezeError(f"{path.name}: not a {FROZEN_SCHEMA} document")
    if labels is None:
        raise FreezeError(f"{path.name} is not frozen yet: run --freeze-labels at the final freeze")
    if not isinstance(labels, dict) or not all(isinstance(k, str) and isinstance(v, str) and v
                                               for k, v in labels.items()):
        raise FreezeError(f"{path.name}: labels must map each label to its number text")
    return doc


def check_frozen(main_tex: str, supply_tex: bytes, frozen: dict) -> list[str]:
    """Problems (by label name) between main's referenced labels, supply.tex and the frozen store."""
    want, have = set(s_labels(main_tex)), set(frozen["labels"])
    problems = [f"frozen_s_labels: label {lab} is referenced by main.tex but not frozen" for lab in sorted(want - have)]
    problems += [f"frozen_s_labels: label {lab} is frozen but not referenced by main.tex" for lab in sorted(have - want)]
    if sha256_bytes(supply_tex) != frozen["supply_tex_sha256"]:
        problems.append("frozen_s_labels: supply.tex differs from the one the labels were frozen from")
    return problems


def check_numbers(aux_text: str, frozen: dict) -> list[str]:
    """Problems (by label name) between the bundle's own supply build and the frozen numbers: a frozen label the
    build does not define is MISSING; one it numbers differently has another number (review R2 NIT-3)."""
    numbers = aux_numbers(aux_text)
    problems = []
    for lab, num in sorted(frozen["labels"].items()):
        if lab not in numbers:
            problems.append(f"frozen_s_labels: label {lab} is MISSING from the bundle's supply build")
        elif numbers[lab] != num:
            problems.append(f"frozen_s_labels: label {lab} has another number in the bundle's supply build")
    return problems


def substitute(main_tex: str, frozen: dict) -> str:
    """main.tex with each \\ref{S-<label>} replaced by its frozen number and the two xr lines removed; refuses if any
    S- argument is left (Claude main 204709Z condition 1)."""
    for pat in XR_LINES:
        main_tex, n = pat.subn("", main_tex)
        if n != 1:
            raise FreezeError("main.tex: expected exactly one xr-hyper line and one \\externaldocument[S-] line")

    def number(m: re.Match[str]) -> str:
        if m.group(1) not in frozen["labels"]:
            raise FreezeError(f"main.tex: label {m.group(1)} is not frozen")
        return frozen["labels"][m.group(1)]

    out = S_REF.sub(number, main_tex)
    left = len(S_ARGUMENT.findall(out))
    if left:
        raise FreezeError(f"main.tex: {left} S- argument(s) remain after the substitution (only \\ref{{S-...}} can be "
                          f"frozen)")
    return out


# ------------------------------------------------------------------------------------------------ rp files
def rp_files(*texts: str) -> list[str]:
    """The \\rpout/<name> files the documents input or include, sorted."""
    return sorted({name for t in texts for name in RP_USE.findall(t)})


def rewrite_rpout(tex: str, doc: str) -> str:
    """The document with its one \\rpout definition pointing at the bundle's rp/ folder."""
    out, n = RPOUT_DEFINITION.subn(lambda _m: "\\newcommand{\\rpout}{" + RP_DIR + "}", tex)
    if n != 1:
        raise FreezeError(f"{doc}.tex: expected exactly one \\rpout definition, found {n}")
    return out


def rp_manifest(rp_folder: Path, assets_sha256: str) -> dict[str, str]:
    """name -> sha256 of the build folder's assets.json ``files`` map, after the file's own SHA-256 is checked."""
    if not SHA256.fullmatch(assets_sha256 or ""):
        raise FreezeError("--rp-assets-sha256 must be 64 lowercase hex digits")
    assets = rp_folder / "assets.json"
    if not assets.is_file():
        raise FreezeError("the rp folder has no assets.json")
    data = assets.read_bytes()
    if sha256_bytes(data) != assets_sha256:
        raise FreezeError("the rp folder's assets.json differs from the named SHA-256")
    files = json.loads(data).get("files")
    if not isinstance(files, dict) or not all(isinstance(v, str) and SHA256.fullmatch(v) for v in files.values()):
        raise FreezeError("assets.json: files must map each name to its SHA-256")
    return files


def rp_name_problem(name: str) -> str | None:
    """Why an rp name may not be joined to a folder (review R2 NIT-1, Claude main 220919Z): absolute, a drive letter,
    a backslash, or a ".." part; else None. Checked before any path is built."""
    if DRIVE.match(name):
        return "holds a drive letter"
    if name.startswith("/"):
        return "is absolute"
    if "\\" in name:
        return "holds a backslash"
    if ".." in name.split("/"):
        return "has a '..' part"
    return None


def copy_rp(rp_folder: Path, assets_sha256: str, names: list[str], dest: Path) -> list[tuple[str, str]]:
    """Copy each named file as bytes to dest/rp/<name> and check its SHA-256 against the manifest; (name, sha256).
    Every name is checked by :func:`rp_name_problem` first, before the manifest is read or any path is built."""
    for name in names:
        why = rp_name_problem(name)
        if why:
            raise FreezeError(f"rp name {name} {why}")
    manifest = rp_manifest(rp_folder, assets_sha256)
    out = []
    for name in names:
        if name not in manifest:
            raise FreezeError(f"rp file {name} is not in the rp folder's assets.json")
        src, target = rp_folder / name, dest / RP_DIR / name
        if not src.is_file() or src.is_symlink():
            raise FreezeError(f"rp file {name} is missing from the rp folder")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
        digest = sha256_bytes(target.read_bytes())
        if digest != manifest[name]:
            raise FreezeError(f"rp file {name}: the copy's SHA-256 differs from assets.json")
        out.append((name, digest))
    return out
