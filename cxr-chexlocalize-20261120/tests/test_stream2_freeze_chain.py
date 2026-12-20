"""F-1 increment 2: A-1 steps 6 to 9 over a byte-bound Git object bundle.

Generated synthetic fixtures only. Every Git object is built in memory from synthetic bytes, and one test checks
those builders against the image's own git in ``tmp_path``. Keys are ephemeral OpenSSL keys. No real tag, signer,
manifest, record or study data exists; the production route runs with synthetic signers or, for the refusal, None.
"""
from __future__ import annotations

import base64
import dataclasses
import hashlib
import inspect
import os
import subprocess
import types
from pathlib import Path

import pytest
from test_stream2_freeze_evidence import TAGGER, Key, armor, sshsig_blob

from cxr_audit.provenance import freeze_evidence as fe

PRINCIPAL = "__PIXTRA_CONTACT_1BA3858A0FD8__"
PERSON = b"Synthetic Tester <__PIXTRA_CONTACT_FAA296D58B7D__> 1761177600 +0000"
PACKAGE = {"__init__.py": b'"""Synthetic package."""\n', "provenance/__init__.py": b"",
           "provenance/guard.py": b"GUARD = 'synthetic'\n"}
LATER = {"provenance/later.py": b"# added after the tag\n"}


@pytest.fixture(scope="module")
def keys(tmp_path_factory):
    root = tmp_path_factory.mktemp("ephemeral-chain-keys")
    return Key(root / "k1"), Key(root / "k2")


@pytest.fixture(scope="module")
def identity():
    return (fe.openssl_identity(),)


# ---- synthetic Git object builders ----

def put(objects, kind, raw):
    object_id = fe.git_object_id(kind, raw)
    objects[object_id] = raw
    return object_id


def tree_bytes(entries):
    """Canonical raw tree bytes from (mode, name, object ID) entries: trees sort as if their name ended in '/'."""
    def key(entry):
        return entry[1].encode() + (b"/" if entry[0] == fe.TREE_MODE else b"")

    return b"".join(mode + b" " + name.encode() + b"\0" + bytes.fromhex(object_id)
                    for mode, name, object_id in sorted(entries, key=key))


def build_tree(objects, files):
    """Store the blobs and trees of {path: bytes} and return the root tree ID."""
    groups, entries = {}, []
    for path, data in files.items():
        head, _, rest = path.partition("/")
        if rest:
            groups.setdefault(head, {})[rest] = data
        else:
            entries.append((b"100644", head, put(objects, "blob", data)))
    entries += [(fe.TREE_MODE, name, build_tree(objects, below)) for name, below in groups.items()]
    return put(objects, "tree", tree_bytes(entries))


def commit_bytes(tree, parents=(), message=b"synthetic commit\n", extra=b""):
    return (b"tree " + tree.encode() + b"\n" + b"".join(b"parent " + p.encode() + b"\n" for p in parents)
            + b"author " + PERSON + b"\ncommitter " + PERSON + b"\n" + extra + b"\n" + message)


def signers_line(key, principal=PRINCIPAL):
    key_blob = fe.ssh_string(b"ssh-ed25519") + fe.ssh_string(key.public)
    return (principal.encode() + b" " + fe.ALLOWED_SIGNERS_OPTIONS + b" ssh-ed25519 " + base64.b64encode(key_blob)
            + b"\n")


def in_scope(path):
    return any(path == root or path.startswith(root + "/") for root in fe.FROZEN_SCOPE)


def manifest_bytes(files):
    return b"".join(hashlib.sha256(files[p]).hexdigest().encode() + b"  " + p.encode() + b"\n"
                    for p in sorted(p for p in files if in_scope(p)))


def files_for(line, package=PACKAGE):
    files = {"SPECIFICATION.md": b"# Synthetic specification 4.0.0\n", "registry/heads.yaml": b"heads: []\n",
             "configs/v4/cloud.yaml": b"gpu: synthetic\n", fe.ALLOWED_SIGNERS_PATH: line, "uv.lock": b"version = 1\n",
             "pyproject.toml": b"[project]\nname = 'synthetic'\n", ".python-version": b"3.12\n",
             "Dockerfile": b"FROM scratch\n", "compose.yaml": b"services: {}\n",
             "docs/adr/0004-v4-semantic-ready-network-and-cloud-compute.md": b"# Synthetic ADR\n",
             "README.md": b"outside the frozen scope\n"}
    files.update({f"{fe.PACKAGE_PATH}/{p}": data for p, data in package.items()})
    files[fe.TAG_MANIFEST_PATH] = manifest_bytes(files)
    return files


def make_tag(key, commit):
    payload = (b"object " + commit.encode() + b"\ntype commit\ntag protocol-v4.0.0\ntagger " + TAGGER
               + b"\n\nSynthetic protocol tag fixture\n")
    signature = key.sign(fe.sshsig_signed_data("git", payload))
    raw = payload + armor(sshsig_blob(key.public, b"git", signature))
    return raw, fe.git_object_id("tag", raw)


def write_package(root: Path, package):
    for relative, data in package.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def loaded_modules(package_dir):
    package = types.ModuleType("cxr_audit")
    package.__file__, package.__path__ = os.path.join(package_dir, "__init__.py"), [package_dir]
    guard = types.ModuleType("cxr_audit.provenance.guard")
    guard.__file__ = os.path.join(package_dir, "provenance", "guard.py")
    return {"cxr_audit": package, "cxr_audit.provenance.guard": guard, "os": os}


@dataclasses.dataclass
class World:
    bundle: fe.FreezeBundle
    signer: fe.ExpectedSigner
    package_dir: str
    modules: dict
    tagged: str
    middle: str
    executing: str


def world(tmp_path, signing_key, *, pinned_key=None, line=None, edit=None):
    """A tagged commit, one later commit and an executing commit that adds a package file, all in one bundle."""
    objects, line = {}, line if line is not None else signers_line(signing_key)
    files = files_for(line)
    if edit is not None:
        edit(files)
    tagged = put(objects, "commit", commit_bytes(build_tree(objects, files)))
    middle = put(objects, "commit", commit_bytes(build_tree(objects, files), (tagged,), b"middle\n"))
    later = files_for(line, dict(PACKAGE, **LATER))
    executing = put(objects, "commit", commit_bytes(build_tree(objects, later), (middle,), b"executing\n"))
    raw, tag_id = make_tag(signing_key, tagged)
    pinned = pinned_key or signing_key
    signer = fe.ExpectedSigner(principal=PRINCIPAL, public_key=pinned.public,
                               line_sha256=hashlib.sha256(signers_line(pinned)).hexdigest(), namespaces=fe.NAMESPACES)
    package_dir = tmp_path / "pkg" / "cxr_audit"
    write_package(package_dir, dict(PACKAGE, **LATER))
    bundle = fe.FreezeBundle(tag_object_id=tag_id, tag_raw=raw, executing_commit=executing, objects=objects)
    return World(bundle, signer, str(package_dir), loaded_modules(str(package_dir)), tagged, middle, executing)


def verify(w, identity, **changes):
    return fe._verify_bundle(changes.get("bundle", w.bundle), changes.get("signer", w.signer),
                             package_dir=changes.get("package_dir", w.package_dir),
                             modules=changes.get("modules", w.modules), openssl_identities=identity)


def with_objects(w, objects=None, **fields):
    return dataclasses.replace(w.bundle, objects=objects if objects is not None else dict(w.bundle.objects), **fields)


# ---- the positive control and the A-1 bootstrap tests ----

def test_a_complete_k1_bundle_verifies_and_records_the_chain(tmp_path, keys, identity):
    w = world(tmp_path, keys[0])
    receipt = verify(w, identity)
    assert receipt["tag_commit"] == w.tagged and receipt["executing_commit"] == w.executing
    assert receipt["ancestry_path"] == [w.executing, w.middle, w.tagged]
    assert receipt["allowed_signers_sha256"] == w.signer.line_sha256
    assert receipt["tag_manifest_entries"] == 10 and receipt["package_files"] == 4
    package = dict(PACKAGE, **LATER)
    blob_set = "".join(f"{fe.git_object_id('blob', package[p])} {p}\n" for p in sorted(package)).encode()
    assert receipt["package_blob_set_sha256"] == hashlib.sha256(blob_set).hexdigest()
    assert receipt["openssl"] == identity[0] and receipt["tagger"] == TAGGER.decode()


def test_a_self_consistent_k2_bundle_refuses_at_step_four_before_reading_any_object(tmp_path, keys, identity,
                                                                                   monkeypatch):
    w = world(tmp_path, keys[1], pinned_key=keys[0])
    verified, read = [], []
    real_verify, real_get = fe.ed25519_verify, fe._Store.get
    monkeypatch.setattr(fe, "ed25519_verify", lambda key, *a, **kw: verified.append(key) or real_verify(key, *a, **kw))
    monkeypatch.setattr(fe._Store, "get", lambda self, *a: read.append(a) or real_get(self, *a))
    with pytest.raises(fe.FreezeEvidenceError, match="other than the independently pinned signer"):
        verify(w, identity)
    assert keys[1].public not in verified and keys[0].public not in verified and read == []


def test_a_k1_signed_bundle_whose_allowed_signers_lists_k2_refuses_at_step_seven(tmp_path, keys, identity):
    w = world(tmp_path, keys[0], line=signers_line(keys[1]))
    with pytest.raises(fe.FreezeEvidenceError, match="differs from the pinned line"):
        verify(w, identity)


def test_a_pinned_line_hash_cannot_admit_a_line_naming_another_principal(tmp_path, keys, identity):
    line = signers_line(keys[0], principal="__PIXTRA_CONTACT_E5C4C2FDEFCC__")
    w = world(tmp_path, keys[0], line=line)
    signer = dataclasses.replace(w.signer, line_sha256=hashlib.sha256(line).hexdigest())
    with pytest.raises(fe.FreezeEvidenceError, match="disagrees with the pinned signer"):
        verify(w, identity, signer=signer)


def test_an_unreviewed_openssl_identity_refuses_before_the_bundle(tmp_path, keys, monkeypatch):
    w = world(tmp_path, keys[0])
    monkeypatch.setattr(fe, "_store", lambda bundle: pytest.fail("the bundle was read"))
    with pytest.raises(fe.FreezeEvidenceError, match="not a measured, reviewed identity"):
        verify(w, ())


# ---- step 7: the allowed_signers line ----

def _key_text(blob):
    return base64.b64encode(blob)


SIGNER_FAULTS = {
    "crlf": lambda line, key: line[:-1] + b"\r\n",
    "no_final_lf": lambda line, key: line[:-1],
    "two_lines": lambda line, key: line + line,
    "extra_option": lambda line, key: line.replace(b" namespaces=", b" cert-authority namespaces=", 1),
    "reordered_namespaces": lambda line, key: line.replace(b"git,cxr-audit-osf", b"cxr-audit-osf,git", 1),
    "missing_namespace": lambda line, key: line.replace(b",cxr-audit-hg9", b"", 1),
    "rsa_key_type": lambda line, key: line.replace(b" ssh-ed25519 ", b" ssh-rsa ", 1),
    "double_space": lambda line, key: line.replace(b" ssh-ed25519 ", b"  ssh-ed25519 ", 1),
    "trailing_space": lambda line, key: line[:-1] + b" \n",
    "extra_padding": lambda line, key: line[:-1] + b"==\n",
    "non_base64": lambda line, key: line[:-2] + b"!\n",
    "short_key": lambda line, key: line.rsplit(b" ", 1)[0] + b" " + _key_text(
        fe.ssh_string(b"ssh-ed25519") + fe.ssh_string(key.public[:31])) + b"\n",
    "wrong_inner_type": lambda line, key: line.rsplit(b" ", 1)[0] + b" " + _key_text(
        fe.ssh_string(b"ssh-rsa") + fe.ssh_string(key.public)) + b"\n",
    "too_long": lambda line, key: b"x" * 1100 + line,
}


def test_the_allowed_signers_line_parses_exactly(keys):
    assert fe.parse_allowed_signers(signers_line(keys[0])) == (PRINCIPAL, keys[0].public, fe.NAMESPACES)


@pytest.mark.parametrize("name", sorted(SIGNER_FAULTS))
def test_every_malformed_allowed_signers_line_refuses(keys, name):
    line = signers_line(keys[0])
    altered = SIGNER_FAULTS[name](line, keys[0])
    assert altered != line
    with pytest.raises(fe.FreezeEvidenceError, match="allowed_signers"):
        fe.parse_allowed_signers(altered)


# ---- step 8: the tag manifest and the frozen scope ----

def _lines(files):
    return files[fe.TAG_MANIFEST_PATH].split(b"\n")[:-1]


def _set_lines(files, lines):
    files[fe.TAG_MANIFEST_PATH] = b"".join(line + b"\n" for line in lines)


def _drop(path):
    def edit(files):
        _set_lines(files, [line for line in _lines(files) if not line.endswith(b"  " + path.encode())])
    return edit


def _edit_lines(change):
    def edit(files):
        _set_lines(files, change(_lines(files)))
    return edit


def _crlf(files):
    files[fe.TAG_MANIFEST_PATH] = files[fe.TAG_MANIFEST_PATH].replace(b"\n", b"\r\n")


def _absent(files):
    del files[fe.TAG_MANIFEST_PATH]


def _changed_after_manifest(files):
    files["uv.lock"] = b"version = 2\n"


MANIFEST_FAULTS = {
    "allowed_signers_unlisted": _drop(fe.ALLOWED_SIGNERS_PATH),
    "scope_file_unlisted": _drop("registry/heads.yaml"),
    "file_outside_scope_listed": _edit_lines(lambda lines: sorted(
        [*lines, hashlib.sha256(b"outside the frozen scope\n").hexdigest().encode() + b"  README.md"],
        key=lambda line: line[66:])),
    "wrong_digest": _edit_lines(lambda lines: [b"0" * 64 + line[64:] if line.endswith(b"SPECIFICATION.md") else line
                                               for line in lines]),
    "unsorted": _edit_lines(lambda lines: lines[::-1]),
    "duplicate_line": _edit_lines(lambda lines: [lines[0], *lines]),
    "one_space": _edit_lines(lambda lines: [lines[0].replace(b"  ", b" ", 1), *lines[1:]]),
    "escaped_path": _edit_lines(lambda lines: [lines[0][:66] + b"\\" + lines[0][66:], *lines[1:]]),
    "dot_dot_path": _edit_lines(lambda lines: [lines[0][:66] + b"../" + lines[0][66:], *lines[1:]]),
    "crlf": _crlf,
    "absent": _absent,
    "scope_file_changed_after_manifest": _changed_after_manifest,
}


@pytest.mark.parametrize("name", sorted(MANIFEST_FAULTS))
def test_every_manifest_fault_refuses_at_step_eight(tmp_path, keys, identity, name):
    w = world(tmp_path, keys[0], edit=MANIFEST_FAULTS[name])
    with pytest.raises(fe.FreezeEvidenceError, match="manifest"):
        verify(w, identity)


def test_a_missing_frozen_scope_root_refuses(tmp_path, keys, identity):
    def edit(files):
        files.pop("compose.yaml")
        files[fe.TAG_MANIFEST_PATH] = manifest_bytes(files)

    w = world(tmp_path, keys[0], edit=edit)
    with pytest.raises(fe.FreezeEvidenceError, match="the tree has no compose.yaml"):
        verify(w, identity)


# ---- commit and tree objects ----

BASE_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
PARENTS = ("1" * 40, "2" * 40)
COMMIT_FAULTS = {
    "no_tree": lambda raw: raw.split(b"\n", 1)[1],
    "two_trees": lambda raw: raw.replace(b"\n", b"\ntree " + BASE_TREE.encode() + b"\n", 1),
    "uppercase_parent": lambda raw: raw.replace(b"parent " + b"1" * 40, b"parent " + b"A" * 40, 1),
    "short_parent": lambda raw: raw.replace(b"parent " + b"1" * 40, b"parent " + b"1" * 39, 1),
    "parent_after_author": lambda raw: raw.replace(b"parent " + b"2" * 40 + b"\n", b"", 1).replace(
        b"\ncommitter", b"\nparent " + b"2" * 40 + b"\ncommitter", 1),
    "missing_committer": lambda raw: raw.replace(b"committer " + PERSON + b"\n", b"", 1),
    "two_authors": lambda raw: raw.replace(b"author ", b"author " + PERSON + b"\nauthor ", 1),
    "encoding_header": lambda raw: raw.replace(b"\n\n", b"\nencoding ISO-8859-1\n\n", 1),
    "mergetag_header": lambda raw: raw.replace(b"\n\n", b"\nmergetag object " + b"3" * 40 + b"\n\n", 1),
    "header_after_gpgsig": lambda raw: raw.replace(b"\n\n", b"\ngpgsig x\n y\nencoding x\n\n", 1),
    "no_message_separator": lambda raw: raw.replace(b"\n\n", b"\n", 1),
    "nul_in_author": lambda raw: raw.replace(b"author Synthetic", b"author Syn\x00thetic", 1),
}


def test_a_commit_parses_exactly_with_or_without_a_gpgsig_block():
    raw = commit_bytes(BASE_TREE, PARENTS)
    assert fe.parse_commit(raw) == fe.Commit(tree=BASE_TREE, parents=PARENTS)
    signed = commit_bytes(BASE_TREE, PARENTS, extra=b"gpgsig -----BEGIN SSH SIGNATURE-----\n U1NIU0lH\n \n"
                                                    b" -----END SSH SIGNATURE-----\n")
    assert fe.parse_commit(signed) == fe.Commit(tree=BASE_TREE, parents=PARENTS)


@pytest.mark.parametrize("name", sorted(COMMIT_FAULTS))
def test_every_malformed_commit_refuses(name):
    raw = commit_bytes(BASE_TREE, PARENTS)
    altered = COMMIT_FAULTS[name](raw)
    assert altered != raw
    with pytest.raises(fe.FreezeEvidenceError, match="commit"):
        fe.parse_commit(altered)


def _entry(mode, name, object_id="5" * 40):
    return mode + b" " + name + b"\0" + bytes.fromhex(object_id)


TREE_FAULTS = {
    "symlink": _entry(b"120000", b"link"),
    "gitlink": _entry(b"160000", b"module"),
    "group_writable": _entry(b"100664", b"file"),
    "zero_padded_tree": _entry(b"040000", b"folder"),
    "dot": _entry(b"100644", b"."),
    "dot_dot": _entry(b"40000", b".."),
    "slash": _entry(b"100644", b"a/b"),
    "empty_name": _entry(b"100644", b""),
    "unsorted": _entry(b"100644", b"b") + _entry(b"100644", b"a"),
    "tree_before_shorter_blob_name": _entry(b"40000", b"a") + _entry(b"100644", b"a.txt"),
    "duplicate_name": _entry(b"100644", b"a") + _entry(b"40000", b"a"),
    "truncated_id": _entry(b"100644", b"a")[:-1],
    "non_utf8_name": _entry(b"100644", b"\xff"),
    "no_space": b"100644name\0" + b"\x55" * 20,
}


def test_a_tree_parses_in_canonical_order_with_trees_sorting_as_name_slash():
    raw = _entry(b"100644", b"a.txt") + _entry(b"40000", b"a", "6" * 40) + _entry(b"100755", b"z", "7" * 40)
    assert fe.parse_tree(raw) == (fe.TreeEntry(b"100644", "a.txt", "5" * 40), fe.TreeEntry(b"40000", "a", "6" * 40),
                                  fe.TreeEntry(b"100755", "z", "7" * 40))
    assert fe.parse_tree(b"") == ()


@pytest.mark.parametrize("name", sorted(TREE_FAULTS))
def test_every_malformed_tree_refuses(name):
    with pytest.raises(fe.FreezeEvidenceError, match="tree"):
        fe.parse_tree(TREE_FAULTS[name])


def test_the_builders_and_parsers_agree_with_the_image_git(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp_path), "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_CONFIG_GLOBAL": os.devnull, "LC_ALL": "C"}
    for role in ("AUTHOR", "COMMITTER"):
        env.update({f"GIT_{role}_NAME": "Synthetic Tester", f"GIT_{role}_EMAIL": "__PIXTRA_CONTACT_FAA296D58B7D__",
                    f"GIT_{role}_DATE": "1761177600 +0000"})

    def git(*args):
        return subprocess.run(["git", "-c", "commit.gpgSign=false", "-c", "core.autocrlf=false", *args], cwd=repo,
                              env=env, stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=60).stdout

    files = {"a.txt": b"alpha\n", "a/b.txt": b"beta\n", "src/cxr_audit/__init__.py": b"", "z": b"zed\n"}
    write_package(repo, files)
    git("init", "-q")
    git("add", "-A")
    git("commit", "-q", "-m", "synthetic commit")
    head, tree = (git("rev-parse", rev).decode().strip() for rev in ("HEAD", "HEAD^{tree}"))
    raw_commit, raw_tree = git("cat-file", "commit", head), git("cat-file", "tree", tree)
    assert fe.git_object_id("commit", raw_commit) == head and fe.git_object_id("tree", raw_tree) == tree
    assert fe.parse_commit(raw_commit) == fe.Commit(tree=tree, parents=())
    assert [entry.name for entry in fe.parse_tree(raw_tree)] == ["a.txt", "a", "src", "z"]
    assert build_tree({}, files) == tree


# ---- object roles and A-2 bundle bounds ----

def test_an_object_supplied_in_the_wrong_role_refuses(tmp_path, keys, identity):
    w = world(tmp_path, keys[0])
    objects = dict(w.bundle.objects)
    objects[w.tagged] = objects[fe.parse_commit(objects[w.tagged]).tree]
    with pytest.raises(fe.FreezeEvidenceError, match="does not hash to its ID as a commit"):
        verify(w, identity, bundle=with_objects(w, objects))


def test_a_missing_tagged_commit_refuses(tmp_path, keys, identity):
    w = world(tmp_path, keys[0])
    objects = dict(w.bundle.objects)
    del objects[w.tagged]
    with pytest.raises(fe.FreezeEvidenceError, match="lacks the commit object"):
        verify(w, identity, bundle=with_objects(w, objects))


@pytest.mark.parametrize("field, value, message", [
    ("commit_bytes", 100, "exceeds its 100-byte bound"),
    ("tree_bytes", 100, "exceeds its 100-byte bound"),
    ("chain_objects", 3, "more objects than the chain bound"),
    ("bundle_bytes", 2000, "evidence bundle exceeds"),
    ("tree_entries", 3, "more than 3 entries"),
    ("path_depth", 1, "bounded relative path"),
    ("package_files", 3, "too many files"),
])
def test_each_a2_bound_refuses(tmp_path, keys, identity, monkeypatch, field, value, message):
    w = world(tmp_path, keys[0])
    monkeypatch.setattr(fe, "LIMITS", dataclasses.replace(fe.LIMITS, **{field: value}))
    with pytest.raises(fe.FreezeEvidenceError, match=message):
        verify(w, identity)


@pytest.mark.parametrize("change", [
    {"objects": {"A" * 40: b""}}, {"objects": {"a" * 40: "text"}}, {"objects": [("a" * 40, b"")]},
    {"executing_commit": "E" * 40}, {"tag_raw": "text"},
])
def test_a_malformed_bundle_refuses(tmp_path, keys, identity, change):
    w = world(tmp_path, keys[0])
    with pytest.raises(fe.FreezeEvidenceError, match="bundle|executing commit"):
        verify(w, identity, bundle=dataclasses.replace(w.bundle, **change))


# ---- step 9: ancestry (G-2b) ----

def test_the_tagged_commit_itself_may_execute(tmp_path, keys, identity):
    w = world(tmp_path, keys[0])
    tagged_package = tmp_path / "tagged" / "cxr_audit"
    write_package(tagged_package, PACKAGE)
    receipt = verify(w, identity, bundle=with_objects(w, executing_commit=w.tagged), package_dir=str(tagged_package),
                     modules=loaded_modules(str(tagged_package)))
    assert receipt["ancestry_path"] == [w.tagged] and receipt["package_files"] == 3


def test_a_merge_reaches_the_tag_through_any_parent(tmp_path, keys, identity):
    w = world(tmp_path, keys[0])
    objects = dict(w.bundle.objects)
    executing_tree = fe.parse_commit(objects[w.executing]).tree
    unrelated = put(objects, "commit", commit_bytes(executing_tree, (), b"unrelated root\n"))
    merge = put(objects, "commit", commit_bytes(executing_tree, (unrelated, w.middle), b"merge\n"))
    receipt = verify(w, identity, bundle=with_objects(w, objects, executing_commit=merge))
    assert receipt["ancestry_path"] == [merge, w.middle, w.tagged]


@pytest.mark.parametrize("case", ["unrelated_root", "missing_middle"])
def test_an_executing_commit_that_does_not_reach_the_tag_refuses(tmp_path, keys, identity, case):
    w = world(tmp_path, keys[0])
    objects = dict(w.bundle.objects)
    executing = w.executing
    if case == "unrelated_root":
        executing = put(objects, "commit", commit_bytes(fe.parse_commit(objects[w.executing]).tree, (), b"root\n"))
    else:
        del objects[w.middle]
    with pytest.raises(fe.FreezeEvidenceError, match="does not descend from the tag's commit"):
        verify(w, identity, bundle=with_objects(w, objects, executing_commit=executing))


# ---- step 9: the executing package (G-2c) ----

def _extra(root):
    (root / "provenance" / "extra.py").write_bytes(b"# not in the commit\n")


def _missing(root):
    (root / "provenance" / "later.py").unlink()


def _changed(root):
    (root / "provenance" / "guard.py").write_bytes(b"GUARD = 'changed'\n")


def _symlink(root):
    os.symlink(root / "provenance" / "guard.py", root / "provenance" / "alias.py")


def _pycache(root):
    (root / "provenance" / "__pycache__").mkdir()


def _pyc(root):
    (root / "provenance" / "guard.cpython-312.pyc").write_bytes(b"\0")


def _fifo(root):
    os.mkfifo(root / "provenance" / "pipe")


PACKAGE_FAULTS = {"extra_file": (_extra, "1 extra"), "missing_file": (_missing, "1 missing"),
                  "changed_file": (_changed, "1 changed"), "symlink": (_symlink, "link or reparse point"),
                  "pycache_folder": (_pycache, "bytecode"), "pyc_file": (_pyc, "bytecode"),
                  "fifo": (_fifo, "non-regular file")}


@pytest.mark.parametrize("name", sorted(PACKAGE_FAULTS))
def test_every_executing_package_fault_refuses(tmp_path, keys, identity, name):
    w = world(tmp_path, keys[0])
    fault, message = PACKAGE_FAULTS[name]
    fault(Path(w.package_dir))
    with pytest.raises(fe.FreezeEvidenceError, match=message):
        verify(w, identity)


def _outside(modules, package_dir):
    module = types.ModuleType("cxr_audit.elsewhere")
    module.__file__ = os.path.join(os.path.dirname(package_dir), "elsewhere.py")
    modules["cxr_audit.elsewhere"] = module


def _namespace(modules, package_dir):
    modules["cxr_audit"].__file__ = None


def _two_paths(modules, package_dir):
    modules["cxr_audit"].__path__ = [package_dir, package_dir + "_copy"]


def _other_dir(modules, package_dir):
    modules["cxr_audit"].__path__ = [os.path.dirname(package_dir)]


def _not_loaded(modules, package_dir):
    del modules["cxr_audit"]


@pytest.mark.parametrize("fault", [_outside, _namespace, _two_paths, _other_dir, _not_loaded])
def test_every_loaded_package_fault_refuses(tmp_path, keys, identity, fault):
    w = world(tmp_path, keys[0])
    fault(w.modules, w.package_dir)
    with pytest.raises(fe.FreezeEvidenceError, match="cxr_audit"):
        verify(w, identity)


# ---- the production route ----

def test_the_production_route_refuses_at_step_one_before_anything_runs(tmp_path, keys, monkeypatch):
    w = world(tmp_path, keys[0])

    def sentinel(*args, **kwargs):
        raise AssertionError("the production route acted before step 1")

    for name in ("openssl_identity", "self_test", "_store", "_verify_tag", "parse_commit", "parse_tree",
                 "package_files", "_check_loaded_package", "_unlinked_directory", "_bounded_run"):
        monkeypatch.setattr(fe, name, sentinel)
    monkeypatch.setattr(subprocess, "Popen", sentinel)
    monkeypatch.setattr(os, "scandir", sentinel)
    monkeypatch.setattr(fe, "PRODUCTION_SIGNER", None)                     # the route as it was before the D-2 pin
    with pytest.raises(fe.FreezeEvidenceError, match="trust root not established"):
        fe.verify_freeze_bundle(w.bundle)


def test_the_production_route_reads_only_the_constant_and_the_imported_package(tmp_path, keys, identity, monkeypatch):
    assert list(inspect.signature(fe.verify_freeze_bundle).parameters) == ["bundle"]
    w = world(tmp_path, keys[0])
    monkeypatch.setattr(fe, "PRODUCTION_SIGNER", w.signer)
    monkeypatch.setattr(fe, "sys", types.SimpleNamespace(modules=w.modules))
    assert fe.verify_freeze_bundle(w.bundle) == verify(w, (fe.WORKSTATION_OPENSSL,))
    monkeypatch.setattr(fe, "sys", types.SimpleNamespace(modules={}))
    with pytest.raises(fe.FreezeEvidenceError, match="exactly one package directory"):
        fe.verify_freeze_bundle(w.bundle)


# ---- L2: a walk is bounded by the entries it visits; each distinct object is hashed and parsed once ----

def _count_tree_parses(monkeypatch):
    calls, real = [], fe.parse_tree

    def counting(raw):
        calls.append(raw)
        return real(raw)

    monkeypatch.setattr(fe, "parse_tree", counting)
    return calls


def test_a_package_tree_naming_one_subtree_many_times_refuses_at_the_visit_bound(tmp_path, keys, identity,
                                                                                 monkeypatch):
    w = world(tmp_path, keys[0])
    objects = dict(w.bundle.objects)
    subtree = put(objects, "tree", tree_bytes([(b"100644", "leaf.py", put(objects, "blob", b"# leaf\n"))]))
    for _ in range(6):                    # 8 names per level, 6 levels: 299,592 entries, but only 7 distinct trees
        subtree = put(objects, "tree", tree_bytes([(fe.TREE_MODE, f"d{i}", subtree) for i in range(8)]))
    src = put(objects, "tree", tree_bytes([(fe.TREE_MODE, "cxr_audit", subtree)]))
    executing = put(objects, "commit", commit_bytes(put(objects, "tree", tree_bytes([(fe.TREE_MODE, "src", src)])),
                                                    (w.middle,), b"repeated subtree\n"))
    calls = _count_tree_parses(monkeypatch)
    with pytest.raises(fe.FreezeEvidenceError, match=f"visits more than {fe.LIMITS.tree_entries} entries"):
        verify(w, identity, bundle=with_objects(w, objects, executing_commit=executing))
    assert calls and len(calls) == len(set(calls))


def test_a_package_whose_two_folders_share_one_tree_object_verifies(tmp_path, keys, identity, monkeypatch):
    w = world(tmp_path, keys[0])
    objects = dict(w.bundle.objects)
    package = dict(PACKAGE, **{"twin_a/__init__.py": b"# twin\n", "twin_b/__init__.py": b"# twin\n"})
    scratch = {}
    package_tree = build_tree(scratch, package)
    twin = fe.git_object_id("tree", tree_bytes([(b"100644", "__init__.py", fe.git_object_id("blob", b"# twin\n"))]))
    assert scratch[package_tree].count(bytes.fromhex(twin)) == 2
    files = {f"{fe.PACKAGE_PATH}/{p}": data for p, data in package.items()}
    executing = put(objects, "commit", commit_bytes(build_tree(objects, files), (w.middle,), b"twins\n"))
    package_dir = tmp_path / "twins" / "cxr_audit"
    write_package(package_dir, package)
    calls = _count_tree_parses(monkeypatch)
    receipt = verify(w, identity, bundle=with_objects(w, objects, executing_commit=executing),
                     package_dir=str(package_dir), modules=loaded_modules(str(package_dir)))
    assert receipt["package_tree"] == package_tree and receipt["package_files"] == len(package) == 5
    assert len(calls) == len(set(calls))


# ---- I1: shared merge ancestry, absent off-path parents, the discovery bound and cycles ----

def test_shared_merge_ancestry_is_explored_once_and_the_path_never_repeats(tmp_path, keys, identity):
    w = world(tmp_path, keys[0])
    objects = dict(w.bundle.objects)
    tree = fe.parse_commit(objects[w.executing]).tree
    left = put(objects, "commit", commit_bytes(tree, (w.middle,), b"left\n"))
    right = put(objects, "commit", commit_bytes(tree, (w.middle,), b"right\n"))
    merge = put(objects, "commit", commit_bytes(tree, (left, right), b"diamond merge\n"))
    path = verify(w, identity, bundle=with_objects(w, objects, executing_commit=merge))["ancestry_path"]
    assert path == [merge, left, w.middle, w.tagged] and len(set(path)) == len(path)


def test_an_absent_parent_off_the_demonstrated_path_is_skipped(tmp_path, keys, identity):
    w = world(tmp_path, keys[0])
    objects = dict(w.bundle.objects)
    tree = fe.parse_commit(objects[w.executing]).tree
    merge = put(objects, "commit", commit_bytes(tree, ("9" * 40, w.middle), b"merge with an absent parent\n"))
    path = verify(w, identity, bundle=with_objects(w, objects, executing_commit=merge))["ancestry_path"]
    assert path == [merge, w.middle, w.tagged]


def test_the_ancestry_search_refuses_past_the_discovery_bound(monkeypatch):
    objects = {}
    tree = build_tree(objects, {"a.txt": b"a\n"})
    roots = tuple(put(objects, "commit", commit_bytes(tree, (), b"root %d\n" % i)) for i in range(4))
    merge = put(objects, "commit", commit_bytes(tree, roots, b"octopus\n"))
    monkeypatch.setattr(fe, "LIMITS", dataclasses.replace(fe.LIMITS, chain_objects=3))
    with pytest.raises(fe.FreezeEvidenceError, match="discover more commits than the chain bound"):
        fe._ancestry(fe._Store(objects), merge, "f" * 40)


def test_a_cycle_among_the_explored_commits_refuses(tmp_path, keys, identity, monkeypatch):
    """A real SHA-1 cycle cannot be built, so one parent link is substituted after hashing: the search must refuse
    rather than rely on content addressing."""
    w = world(tmp_path, keys[0])
    real = fe._commit

    def commit(store, commit_id):
        parsed = real(store, commit_id)
        if commit_id == w.middle:                           # middle -> executing is a back edge
            return fe.Commit(tree=parsed.tree, parents=(w.executing, w.tagged))
        return parsed

    monkeypatch.setattr(fe, "_commit", commit)
    with pytest.raises(fe.FreezeEvidenceError, match="cycle among the explored commits"):
        verify(w, identity)


def _boundary_parents(monkeypatch, w, parents, *, unread=()):
    """Substitute the tag's commit's parent links after hashing (a real SHA-1 back edge cannot be built). A commit in
    ``unread`` must never be read."""
    real = fe._commit

    def commit(store, commit_id):
        assert commit_id not in unread, "the search read below the tag's commit"
        parsed = real(store, commit_id)
        return fe.Commit(tree=parsed.tree, parents=parents) if commit_id == w.tagged else parsed

    monkeypatch.setattr(fe, "_commit", commit)


@pytest.mark.parametrize("back", ["tagged", "middle", "executing"])
def test_a_back_edge_out_of_the_tags_commit_refuses(tmp_path, keys, identity, monkeypatch, back):
    """N-3: the tag's commit is the search boundary, and its parent links still join the cycle check: a self-cycle and
    a link back to an explored commit refuse."""
    w = world(tmp_path, keys[0])
    _boundary_parents(monkeypatch, w, (getattr(w, back),))
    with pytest.raises(fe.FreezeEvidenceError, match="cycle among the explored commits"):
        verify(w, identity)


def test_an_acyclic_link_from_the_tags_commit_passes_and_nothing_below_it_is_read(tmp_path, keys, identity,
                                                                                 monkeypatch):
    """N-3 control: a link from the tag's commit to an explored side root closes no cycle, and the boundary's other
    parent, present in the bundle, is never read."""
    w = world(tmp_path, keys[0])
    objects = dict(w.bundle.objects)
    tree = fe.parse_commit(objects[w.executing]).tree
    side = put(objects, "commit", commit_bytes(tree, (), b"side root\n"))
    below = put(objects, "commit", commit_bytes(tree, (), b"below the boundary\n"))
    merge = put(objects, "commit", commit_bytes(tree, (w.middle, side), b"merge with a side root\n"))
    _boundary_parents(monkeypatch, w, (side, below), unread=(below,))
    path = verify(w, identity, bundle=with_objects(w, objects, executing_commit=merge))["ancestry_path"]
    assert path == [merge, w.middle, w.tagged]


# ---- R2: the executing package root and every ancestor are real directories ----

def _package_path(tmp_path, package_dir, case):
    real = Path(package_dir)
    if case == "root_symlink":
        alias = tmp_path / "alias_root"
        os.symlink(real, alias, target_is_directory=True)
        return str(alias)
    if case == "ancestor_symlink":
        alias = tmp_path / "alias_parent"
        os.symlink(real.parent, alias, target_is_directory=True)
        return str(alias / real.name)
    if case == "unnormalised":
        return package_dir + "/../" + real.name
    return os.path.relpath(package_dir)


@pytest.mark.parametrize("case", ["root_symlink", "ancestor_symlink", "unnormalised", "relative"])
def test_an_aliased_or_unnormalised_package_directory_refuses(tmp_path, keys, identity, case):
    w = world(tmp_path, keys[0])
    package_dir = _package_path(tmp_path, w.package_dir, case)
    message = "link, junction or reparse point|absolute, normalised path"
    with pytest.raises(fe.FreezeEvidenceError, match=message):
        verify(w, identity, package_dir=package_dir, modules=loaded_modules(package_dir))
    with pytest.raises(fe.FreezeEvidenceError, match=message):
        fe.package_files(package_dir)


def test_a_regular_package_directory_on_a_regular_chain_verifies(tmp_path, keys, identity):
    w = world(tmp_path, keys[0])
    assert os.path.realpath(w.package_dir) == w.package_dir
    assert verify(w, identity)["package_files"] == 4
    assert set(fe.package_files(w.package_dir)) == set(PACKAGE) | set(LATER)


@pytest.mark.parametrize("kind", ["junction", "reparse_point"])
def test_a_junction_or_reparse_point_on_the_package_chain_refuses(tmp_path, keys, identity, monkeypatch, kind):
    """Simulated: this Linux image has no junctions or reparse points, so an ancestor is reported as one. This is
    not a measured Windows result."""
    w = world(tmp_path, keys[0])
    target = os.path.dirname(w.package_dir)
    if kind == "junction":
        real_isjunction = os.path.isjunction
        monkeypatch.setattr(os.path, "isjunction", lambda p: p == target or real_isjunction(p))
    else:
        real_lstat = os.lstat

        def lstat(p, *args, **kwargs):
            info = real_lstat(p, *args, **kwargs)
            if p != target:
                return info
            return types.SimpleNamespace(st_mode=info.st_mode, st_file_attributes=fe._REPARSE_POINT)

        monkeypatch.setattr(os, "lstat", lstat)
    with pytest.raises(fe.FreezeEvidenceError, match="link, junction or reparse point"):
        verify(w, identity)


@pytest.mark.parametrize("case", ["alias_outside", "link_inside"])
def test_a_module_file_named_through_an_alias_refuses(tmp_path, keys, identity, case):
    w = world(tmp_path, keys[0])
    if case == "alias_outside":
        alias = tmp_path / "alias_package"
        os.symlink(w.package_dir, alias, target_is_directory=True)
        file = alias / "provenance" / "guard.py"
    else:
        alias = Path(w.package_dir) / "linked"
        os.symlink(Path(w.package_dir) / "provenance", alias, target_is_directory=True)
        file = alias / "guard.py"
    modules = dict(w.modules)
    modules["cxr_audit.provenance.guard"] = types.ModuleType("cxr_audit.provenance.guard")
    modules["cxr_audit.provenance.guard"].__file__ = str(file)
    with pytest.raises(fe.FreezeEvidenceError, match="cxr_audit.provenance.guard is not a file inside"):
        verify(w, identity, modules=modules)


# ---- R3: the executing package's directory walk counts every entry it visits ----

@pytest.mark.parametrize("folders, refuses", [(5, False), (40, True)])
def test_empty_folders_count_toward_the_package_walk_bound(tmp_path, keys, identity, monkeypatch, folders, refuses):
    w = world(tmp_path, keys[0])
    for i in range(folders):
        (Path(w.package_dir) / f"empty{i:02d}").mkdir()
    monkeypatch.setattr(fe, "LIMITS", dataclasses.replace(fe.LIMITS, tree_entries=20))
    if refuses:
        with pytest.raises(fe.FreezeEvidenceError, match="executing package walk visits more than 20 entries"):
            verify(w, identity)
    else:
        assert verify(w, identity)["package_files"] == 4


@pytest.mark.parametrize("extras, refuses", [(0, False), (10, True)])
def test_the_frozen_scope_walk_shares_one_budget_across_its_roots(tmp_path, keys, identity, monkeypatch, extras,
                                                                  refuses):
    """With 10 extra registry files the scope walk visits 22 entries: 11 in registry, 4 in configs and 7 blob roots.
    No tree holds more than 15 entries (the root tree has 12), so only the one budget all roots share refuses."""
    def edit(files):
        files.update({f"registry/extra{i:02d}.yaml": b"extra: true\n" for i in range(extras)})
        files[fe.TAG_MANIFEST_PATH] = manifest_bytes(files)

    w = world(tmp_path, keys[0], edit=edit)
    assert verify(w, identity)["tag_manifest_entries"] == 10 + extras
    monkeypatch.setattr(fe, "LIMITS", dataclasses.replace(fe.LIMITS, tree_entries=15))
    if refuses:
        with pytest.raises(fe.FreezeEvidenceError, match="frozen-scope walk visits more than 15 entries"):
            verify(w, identity)
    else:
        assert verify(w, identity)["tag_manifest_entries"] == 10
