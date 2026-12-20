"""Synthetic controls for the A.8 figure-selection record producer (isic2017.figure_select, scripts/select_figures.py;
integrator instruction 20261119-111950Z section 6): pinned train files verified first (null or different pins
refuse), in-memory Part 2 / Part 3 parsing with no extraction and no write, no validation or test file opened or
listed, the salted SHA-256 walk with its tie rule and its stop after 4 eligible images, the licence and attribution
rules, the complete / shortfall / empty / unreachable dispositions, the honest User-Agent and the HTTP layer without
proxy, cookies, redirects or retries, the exclusive record write and the validator's acceptance of the output.
No ISIC data and no real network: every socket connection and urlopen call fails in these tests.
Exploratory, not pre-registered."""
from __future__ import annotations

import copy
import email.message
import hashlib
import io
import json
import os
import socket
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
for _p in (str(ISIC), str(ISIC / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pytest
import select_figures as SF
import yaml
from isic2017 import figure_select as FS
from isic2017 import figures as FG
from isic2017.common import load_config

CFG_PATH = ISIC / "configs" / "isic2017.yaml"
BASE = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
RULE = BASE["analysis"]["figures"]
SALT = RULE["salt"]
FILES = BASE["data"]["files"]
DECOYS = [f["name"] for split in ("validation", "test") for f in FILES[split].values()]
P2, P3 = FILES["train"]["part2"]["name"], FILES["train"]["part3"]["name"]
MISSING = object()


# --------------------------------------------------------------------------------------- guards for every test
@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a real network call in a test")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(urllib.request, "urlopen", refuse)


_EVENTS: list | None = None
_WATCHED = {"open", "os.listdir", "os.scandir", "os.rename", "os.link", "os.remove", "os.mkdir", "os.rmdir",
            "shutil.copyfile", "shutil.move", "tempfile.mkstemp"}


def _audit(event, args):                 # stays installed for the process; inert unless a test arms it
    if _EVENTS is not None and event in _WATCHED:
        _EVENTS.append((event, args))


sys.addaudithook(_audit)


# --------------------------------------------------------------------------------------------- synthetic data
def iid(k: int) -> str:
    return f"ISIC_{k:07d}"


def walk_order(ids):
    return sorted(ids, key=lambda i: (hashlib.sha256((SALT + i).encode("utf-8")).hexdigest(), i))


def make_spec(n_mel=8, n_sk=7, n_nev=9, n_plain=2):
    """(id, diagnosis, has a pattern) rows; n_plain images per stratum have no pattern (never candidates)."""
    rows, k = [], 0
    for diag, n in (("melanoma", n_mel), ("seborrheic_keratosis", n_sk), ("nevus", n_nev)):
        for j in range(n + n_plain):
            rows.append((iid(k), diag, j < n))
            k += 1
    return rows


def features(has: bool, k: int) -> bytes:
    n = 5
    f = {key: [0] * n for key in ("pigment_network", "negative_network", "streaks", "milia_like_cyst")}
    if has:
        f[("pigment_network", "negative_network", "streaks", "milia_like_cyst")[k % 4]][k % n] = 1
    return json.dumps(f).encode("utf-8")


def build(tmp_path: Path, rows, *, part3_extra: str = "", part2_skip: int | None = None,
          part2_member: dict[int, bytes] | None = None):
    raw = tmp_path / "raw"
    raw.mkdir()
    lines = ["image_id,melanoma,seborrheic_keratosis"]
    for i, d, _ in rows:
        lines.append(f"{i},{1.0 if d == 'melanoma' else 0.0},{1.0 if d == 'seborrheic_keratosis' else 0.0}")
    (raw / P3).write_bytes(("\n".join(lines) + "\n" + part3_extra).encode("ascii"))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("ISIC-2017_Training_Part2_GroundTruth/", b"")
        for k, (i, _, has) in enumerate(rows):
            if k == part2_skip:
                continue
            suffix = "_features.json" if k % 2 else ".json"
            z.writestr(f"ISIC-2017_Training_Part2_GroundTruth/{i}{suffix}",
                       (part2_member or {}).get(k, features(has, k)))
        z.writestr("ISIC-2017_Training_Part2_GroundTruth/LICENSE.txt", b"synthetic")
    (raw / P2).write_bytes(buf.getvalue())
    for name in DECOYS:                       # validation and test stand-ins that must never be opened
        (raw / name).write_bytes(b"DECOY " + name.encode("ascii"))
    cfg = copy.deepcopy(BASE)
    for kind, name in (("part2", P2), ("part3", P3)):
        data = (raw / name).read_bytes()
        cfg["data"]["files"]["train"][kind].update(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
    out_dir = tmp_path / "records"
    out_dir.mkdir()
    diag = {i: d for i, d, _ in rows}
    return cfg, raw, out_dir, diag


class Stub:
    """The injected HTTP layer: a JSON image record per id (CC-BY with an attribution unless overridden)."""

    def __init__(self, over=None):
        self.over, self.calls = over or {}, []

    def __call__(self, url, *, user_agent, timeout):
        self.calls.append({"url": url, "user_agent": user_agent, "timeout": timeout})
        i = url.rstrip("/").rsplit("/", 1)[-1]
        o = self.over.get(i, {})
        if isinstance(o, FS.FetchResult):
            return o
        rec = {"isic_id": i, "copyright_license": o.get("lic", "CC-BY"),
               "attribution": o.get("att", "Synthetic contributor"),
               "metadata": {"clinical": {"diagnosis": "synthetic, never stored"}}}
        rec = {k: v for k, v in rec.items() if v is not MISSING}
        return FS.FetchResult(200, json.dumps(rec).encode("utf-8"), "application/json")

    def ids(self):
        return [c["url"].rstrip("/").rsplit("/", 1)[-1] for c in self.calls]


def run(tmp_path, rows=None, over=None, log=True, **kw):
    rows = rows if rows is not None else make_spec()
    cfg, raw, out_dir, diag = build(tmp_path, rows)
    stub = Stub(over)
    out, lg = out_dir / "figure_selection.json", (out_dir / "queries.jsonl" if log else None)
    data, rec, summary = FS.select(cfg, raw, out, log=lg, fetch=stub, sleep=lambda s: None, **kw)
    return {"data": data, "rec": rec, "summary": summary, "stub": stub, "out": out, "log": lg, "diag": diag,
            "rows": rows, "raw": raw, "cfg": cfg}


def cands(rows, stratum):
    return walk_order([i for i, d, has in rows if d == stratum and has])


def sel(rec, stratum, part):
    return [im["isic_id"] for im in rec["strata"][stratum][part]]


def queried(rec, stratum):
    return [q for q in rec["queried"] if q["stratum"] == stratum]


def sources(r):
    """The validator's inputs: the verified train Part 2 / Part 3 of the run's raw folder, read in memory."""
    return FG.load_train_sources(r["cfg"], r["raw"])


# ------------------------------------------------------------------------------------------------------ cases
def test_complete_walk_stops_after_four_eligible_and_the_record_validates(tmp_path):
    r = run(tmp_path)
    rec, rows = r["rec"], r["rows"]
    assert rec["schema"] == FG.SCHEMA and rec["label"] == FG.LABEL and rec["rule"] == RULE
    FG.parse_utc(rec["created_utc"])
    for s in FG.STRATA:
        o = cands(rows, s)
        assert len(o) > 4
        st = rec["strata"][s]
        assert st["disposition"] == "complete" and st["n_eligible"] == 4 and "reason" not in st
        assert sel(rec, s, "main") == o[:2] and sel(rec, s, "supplement") == o[2:4]
        assert [q["isic_id"] for q in queried(rec, s)] == o[:4]          # later candidates are never queried
        assert [q["outcome"] for q in queried(rec, s)] == ["main", "main", "supplement", "supplement"]
        for im in st["main"] + st["supplement"]:
            assert im["copyright_license"] == "CC-BY" and im["http_status"] == 200
            assert len(im["response_sha256"]) == 64
    assert r["stub"].ids() == [q["isic_id"] for q in rec["queried"]] and len(r["stub"].calls) == 12
    plain = {i for i, _, has in rows if not has}
    assert not plain & set(r["stub"].ids())                                # no pattern: never a candidate
    for c in r["stub"].calls:
        assert c["url"] == f"https://api.isic-archive.com/api/v2/images/{c['url'].split('/')[-2]}/"
        assert c["user_agent"] == FS.USER_AGENT and "mozilla" not in c["user_agent"].lower()
        assert c["timeout"] == FS.TIMEOUT_S
    raw, parsed, summary = FG.check_record(r["out"], RULE, sources(r), r["diag"])   # the validator accepts it
    assert raw == r["data"] and parsed == rec and summary == r["summary"]
    assert rec["sources"] == {k: {f: r["cfg"]["data"]["files"]["train"][k][f] for f in ("name", "sha256", "bytes")}
                              for k in ("part2", "part3")}
    assert all(rec["strata"][s]["walk_end"] == "four_eligible" and rec["strata"][s]["n_candidates"] > 4
               for s in FG.STRATA)
    log = [json.loads(x) for x in r["log"].read_text(encoding="ascii").splitlines()]
    assert log == rec["queried"]
    assert b"never stored" not in r["data"] and b"never stored" not in r["log"].read_bytes()
    assert r["data"].decode("ascii") and b"\r" not in r["data"]


def test_cc_by_nc_and_missing_licence_or_attribution_are_skipped_and_recorded(tmp_path):
    rows = make_spec(n_mel=10)
    o = cands(rows, "melanoma")
    over = {o[0]: {"lic": "CC-BY-NC"}, o[1]: {"lic": MISSING}, o[2]: {"att": "  "}, o[3]: {"att": MISSING},
            o[4]: {"lic": "CC-0"}, o[5]: {"lic": "CC-BY-SA"}}
    rec = run(tmp_path, rows, over)["rec"]
    q = queried(rec, "melanoma")
    assert [x["isic_id"] for x in q] == o[:9]
    assert [x["outcome"] for x in q] == ["skipped"] * 4 + ["main", "skipped", "main", "supplement", "supplement"]
    assert [x["copyright_license"] for x in q[:6]] == ["CC-BY-NC", None, "CC-BY", "CC-BY", "CC-0", "CC-BY-SA"]
    assert "CC-BY-NC" in q[0]["reason"] and "attribution" in q[2]["reason"] and "attribution" in q[3]["reason"]
    assert sel(rec, "melanoma", "main") == [o[4], o[6]] and sel(rec, "melanoma", "supplement") == [o[7], o[8]]
    assert rec["strata"]["melanoma"]["main"][0]["copyright_license"] == "CC-0"


def test_shortfall_uses_all_eligible_main_first(tmp_path):
    rows = make_spec(n_sk=5)
    o = cands(rows, "seborrheic_keratosis")
    rec = run(tmp_path, rows, {o[1]: {"lic": "CC-BY-NC"}, o[3]: {"lic": "CC-BY-NC"}})["rec"]
    st = rec["strata"]["seborrheic_keratosis"]
    assert st["disposition"] == "shortfall" and st["n_eligible"] == 3 and "only 3" in st["reason"]
    assert sel(rec, "seborrheic_keratosis", "main") == [o[0], o[2]]
    assert sel(rec, "seborrheic_keratosis", "supplement") == [o[4]]
    assert [x["isic_id"] for x in queried(rec, "seborrheic_keratosis")] == o


def test_empty_strata_without_candidates_or_without_eligible_images(tmp_path):
    rows = make_spec(n_nev=0, n_sk=3)
    o = cands(rows, "seborrheic_keratosis")
    r = run(tmp_path, rows, {i: {"lic": "CC-BY-NC"} for i in o})
    rec = r["rec"]
    nev = rec["strata"]["nevus"]
    assert nev == {"main": [], "supplement": [], "disposition": "empty", "n_eligible": 0, "n_candidates": 0,
                   "candidates_sha256": FS.hash_ids([]), "walk_end": "no_candidates",
                   "reason": "no official train image of this stratum meets the Part 2 pattern requirement"}
    assert rec["strata"]["seborrheic_keratosis"]["walk_end"] == "exhausted"
    FG.check_record(r["out"], RULE, sources(r))
    assert not queried(rec, "nevus")
    sk = rec["strata"]["seborrheic_keratosis"]
    assert sk["disposition"] == "empty" and sk["n_eligible"] == 0 and "none of the 3" in sk["reason"]
    assert [x["isic_id"] for x in queried(rec, "seborrheic_keratosis")] == o
    assert rec["strata"]["melanoma"]["disposition"] == "complete"


@pytest.mark.parametrize("case", ["403", "timeout", "html", "nonjson", "foreign", "redirect"])
def test_unreachable_stops_only_its_stratum_with_no_selection(tmp_path, case):
    rows = make_spec()
    o = cands(rows, "melanoma")
    res = {"403": FS.FetchResult(403, b"Forbidden", "text/plain", "HTTP 403 Forbidden"),
           "timeout": FS.FetchResult(None, b"", None, "TimeoutError: timed out"),
           "html": FS.FetchResult(200, b"<!DOCTYPE html><html>Just a moment...</html>", "text/html"),
           "nonjson": FS.FetchResult(200, b"challenge", "application/json"),
           "foreign": FS.FetchResult(200, json.dumps({"isic_id": "ISIC_9999999", "copyright_license": "CC-0",
                                                      "attribution": "x"}).encode(), "application/json"),
           "redirect": FS.FetchResult(301, b"", "text/html", "HTTP 301 Moved Permanently")}[case]
    r = run(tmp_path, rows, {o[2]: res})
    rec = r["rec"]
    st = rec["strata"]["melanoma"]
    assert st["disposition"] == "unreachable" and st["main"] == [] and st["supplement"] == []
    assert st["n_eligible"] == 2 and o[2] in st["reason"] and f"HTTP status {res.status}" in st["reason"]
    q = queried(rec, "melanoma")
    assert [x["isic_id"] for x in q] == o[:3]                                # the walk stopped at the failure
    assert q[-1]["outcome"] == "unreachable" and q[-1]["http_status"] == res.status
    assert q[-1]["response_sha256"] == (None if res.status is None else hashlib.sha256(res.body).hexdigest())
    assert r["stub"].ids().count(o[2]) == 1                                  # no retry
    for s in ("seborrheic_keratosis", "nevus"):                               # other strata go on
        assert rec["strata"][s]["disposition"] == "complete"
    assert st["walk_end"] == "unreachable"
    FG.check_record(r["out"], RULE, sources(r))


def test_order_is_the_salted_sha256_with_the_smaller_id_on_ties(tmp_path, monkeypatch):
    rows = make_spec(n_mel=6)
    o = cands(rows, "melanoma")
    assert o != sorted(o)                                    # the synthetic order is not the id order
    assert FS.candidates({i: d for i, d, _ in rows}, {i: h for i, _, h in rows}, SALT)["melanoma"] == o
    monkeypatch.setattr(FG, "_order_key", lambda salt, i: ("0" * 64, i))     # every key ties
    r = run(tmp_path, rows)
    ids = sorted(i for i, d, has in rows if d == "melanoma" and has)
    assert [x["isic_id"] for x in queried(r["rec"], "melanoma")] == ids[:4]
    assert sel(r["rec"], "melanoma", "main") == ids[:2]
    FG.check_record(r["out"], RULE, sources(r))


def test_the_request_interval_is_kept(tmp_path):
    cfg, raw, out_dir, _ = build(tmp_path, make_spec())
    t, slept = [100.0], []

    def sleep(s):
        slept.append(s)
        t[0] += s
    FS.select(cfg, raw, out_dir / "r.json", fetch=Stub(), sleep=sleep, clock=lambda: t[0], interval=2.5)
    assert slept == [2.5] * 11
    with pytest.raises(FS.FigureSelectStop, match="interval"):
        FS.select(cfg, raw, out_dir / "r2.json", fetch=Stub(), interval=0.5)


def test_null_pins_are_refused(tmp_path):
    stub = Stub()
    cfg = load_config(CFG_PATH)                                       # the committed config carries the real pins
    assert all(cfg["data"]["files"]["train"][k][f] is not None for k in ("part2", "part3") for f in ("sha256", "bytes"))
    cfg, raw, out_dir, _ = build(tmp_path, make_spec())
    cfg["data"]["files"]["train"]["part3"]["bytes"] = None
    with pytest.raises(FS.FigureSelectStop, match=f"{P3}: the pinned sha256/bytes are null"):
        FS.select(cfg, raw, out_dir / "r.json", fetch=stub)
    assert stub.calls == [] and not (out_dir / "r.json").exists() and not (tmp_path / "r.json").exists()


@pytest.mark.parametrize("field", ["sha256", "bytes"])
def test_pin_mismatch_is_refused(tmp_path, field):
    stub = Stub()
    cfg, raw, out_dir, _ = build(tmp_path, make_spec())
    spec = cfg["data"]["files"]["train"]["part2"]
    spec[field] = "0" * 64 if field == "sha256" else spec["bytes"] + 1
    with pytest.raises(FS.FigureSelectStop, match=P2):
        FS.select(cfg, raw, out_dir / "r.json", log=out_dir / "q.jsonl", fetch=stub)
    assert stub.calls == [] and list(out_dir.iterdir()) == []


def test_existing_out_or_log_is_refused_and_kept(tmp_path):
    stub = Stub()
    cfg, raw, out_dir, _ = build(tmp_path, make_spec())
    out = out_dir / "r.json"
    out.write_bytes(b"earlier")
    with pytest.raises(FS.FigureSelectStop, match="never overwritten"):
        FS.select(cfg, raw, out, fetch=stub)
    assert out.read_bytes() == b"earlier"
    lg = out_dir / "q.jsonl"
    lg.write_bytes(b"earlier")
    with pytest.raises(FS.FigureSelectStop, match="never overwritten"):
        FS.select(cfg, raw, out_dir / "r2.json", log=lg, fetch=stub)
    with pytest.raises(FS.FigureSelectStop, match="different files"):
        FS.select(cfg, raw, out_dir / "r3.json", log=out_dir / "r3.json", fetch=stub)
    with pytest.raises(FS.FigureSelectStop, match="never overwritten"):
        FS.write_exclusive(out, b"new")
    assert stub.calls == [] and lg.read_bytes() == b"earlier" and out.read_bytes() == b"earlier"
    assert sorted(p.name for p in out_dir.iterdir()) == ["q.jsonl", "r.json"]


def test_label_and_id_inconsistencies_are_refused(tmp_path):
    rows = make_spec()
    for kw, match in (({"part3_extra": "ISIC_0000099,0,0\n"}, "Part 2 and Part 3 image ids differ"),
                      ({"part2_skip": 0}, "Part 2 and Part 3 image ids differ"),
                      ({"part3_extra": "ISIC_0000099,1,1\n"}, "both melanoma and seborrheic keratosis")):
        d = tmp_path / str(len(list(tmp_path.iterdir())))
        d.mkdir()
        cfg, raw, out_dir, _ = build(d, rows, **kw)
        stub = Stub()
        with pytest.raises(FS.FigureSelectStop, match=match):
            FS.select(cfg, raw, out_dir / "r.json", fetch=stub)
        assert stub.calls == []


def test_rule_drift_is_refused(tmp_path):
    cfg, raw, out_dir, _ = build(tmp_path, make_spec())
    for key, value in (("eligible_licences", ["CC-0", "CC-BY", "CC-BY-NC"]), ("eligible_licences", ["CC-0"]),
                       ("licence_source", "https://example.org/api/v2/images/<ISIC_ID>/ fields x"),
                       ("order", "ascending_isic_id"), ("per_stratum", {"main": 3, "supplement": 1}),
                       ("pool", "official_train_and_validation_images")):
        c = copy.deepcopy(cfg)
        c["analysis"]["figures"][key] = value
        with pytest.raises(FS.FigureSelectStop, match=key):
            FS.select(c, raw, out_dir / "r.json", fetch=Stub())


def test_only_the_two_train_files_are_opened_nothing_is_extracted_or_written(tmp_path, monkeypatch):
    global _EVENTS
    rows = make_spec()
    cfg, raw, out_dir, diag = build(tmp_path, rows)

    def no_extract(*a, **k):
        raise AssertionError("a ZIP member was extracted")
    monkeypatch.setattr(zipfile.ZipFile, "extract", no_extract)
    monkeypatch.setattr(zipfile.ZipFile, "extractall", no_extract)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    out, lg = out_dir / "figure_selection.json", out_dir / "queries.jsonl"
    _EVENTS = []
    try:
        FS.select(cfg, raw, out, log=lg, fetch=Stub(), sleep=lambda s: None)
    finally:
        events, _EVENTS = _EVENTS, None
    write_bits = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
    opened, written, other = set(), set(), []
    for event, args in events:
        target = args[0] if args else None
        path = None if isinstance(target, int) or target is None else Path(os.fsdecode(target))
        if path is not None:
            assert path.name not in DECOYS, f"{event} touched {path.name}"
        if event == "open" and path is not None:
            mode, flags = (list(args) + [None, None])[1:3]
            if (isinstance(mode, str) and set(mode) & set("wax+")) or (isinstance(flags, int) and flags & write_bits):
                written.add(path.resolve())
            else:
                opened.add(path.resolve())
        elif event != "open":
            other.append((event, path))
    raw_r = raw.resolve()
    assert {p for p in opened if p.parent == raw_r} == {(raw / P2).resolve(), (raw / P3).resolve()}
    assert not [e for e in other if e[0] in ("os.listdir", "os.scandir") and e[1] and e[1].resolve() == raw_r]
    assert all(p == lg.resolve() or (p.parent == out_dir.resolve() and p.name.endswith(".tmp")) for p in written)
    assert lg.resolve() in written and any(p.name.endswith(".tmp") for p in written)
    after = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert set(after) == set(before) | {out, lg}                             # no member, temp or derived file left
    assert all(after[p] == b for p, b in before.items())
    FG.check_record(out, RULE, FG.load_train_sources(cfg, raw), diag)


def test_the_http_layer_is_honest_and_does_not_retry(monkeypatch):
    seen = []

    class Resp(io.BytesIO):
        status = 200

        def __init__(self, body):
            super().__init__(body)
            self.headers = {"Content-Type": "application/json"}

    def fake_open(self, req, data=None, timeout=None):
        seen.append({"req": req, "timeout": timeout, "handlers": list(self.handlers)})
        if len(seen) == 1:
            return Resp(b'{"isic_id": "ISIC_0000000"}')
        if len(seen) == 2:
            hdrs = email.message.Message()
            hdrs["Content-Type"] = "text/html"
            raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", hdrs, io.BytesIO(b"<html>no</html>"))
        raise TimeoutError("timed out")
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", fake_open)
    url = "https://api.isic-archive.com/api/v2/images/ISIC_0000000/"
    ok = FS.urllib_fetch(url)
    assert (ok.status, ok.body, ok.content_type, ok.error) == (200, b'{"isic_id": "ISIC_0000000"}',
                                                               "application/json", None)
    req = seen[0]["req"]
    assert req.full_url == url and req.get_method() == "GET" and seen[0]["timeout"] == 30.0
    hdrs = {k.lower(): v for k, v in req.header_items()}
    assert hdrs["user-agent"] == FS.USER_AGENT == "cxr-isic-lane-figure-select/1 (research script; no browser)"
    assert "mozilla" not in hdrs["user-agent"].lower() and not {"cookie", "authorization"} & set(hdrs)
    handlers = seen[0]["handlers"]
    assert not any(isinstance(h, urllib.request.ProxyHandler) for h in handlers)   # ProxyHandler({}): no proxy
    assert any(isinstance(h, FS._NoRedirect) for h in handlers)
    assert not any(isinstance(h, urllib.request.HTTPCookieProcessor) for h in handlers)
    assert FS._NoRedirect().redirect_request(req, None, 301, "Moved", {}, "https://elsewhere.example/") is None
    forbidden = FS.urllib_fetch(url)
    assert forbidden.status == 403 and forbidden.body == b"<html>no</html>" and "403" in forbidden.error
    timeout = FS.urllib_fetch(url)
    assert timeout.status is None and timeout.body == b"" and "timed out" in timeout.error
    assert len(seen) == 3                                                    # one request per call, no retry
    with pytest.raises(FS.FigureSelectStop, match="outside"):
        FS.urllib_fetch("https://example.org/api/v2/images/ISIC_0000000/")
    assert len(seen) == 3


def test_an_oversized_body_is_hashed_in_full_and_kept_as_a_prefix(tmp_path, monkeypatch):   # review L1
    big = b'{"isic_id": "ISIC_0000000", "pad": "' + b"x" * (FS.MAX_BODY + 70000) + b'"}'

    class Resp(io.BytesIO):
        status = 200

        def __init__(self, body):
            super().__init__(body)
            self.headers = {"Content-Type": "application/json"}
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", lambda self, req, data=None, timeout=None: Resp(big))
    r = FS.urllib_fetch("https://api.isic-archive.com/api/v2/images/ISIC_0000000/")
    assert r.body == big[:FS.MAX_BODY] and "over" in r.error
    assert r.body_sha256 == hashlib.sha256(big).hexdigest() != hashlib.sha256(r.body).hexdigest()
    rows = make_spec()
    o = cands(rows, "melanoma")
    q = queried(run(tmp_path, rows, {o[0]: r})["rec"], "melanoma")
    assert q[0]["outcome"] == "unreachable" and q[0]["response_sha256"] == hashlib.sha256(big).hexdigest()


def test_cli_writes_once_and_prints_the_sha256(tmp_path, capsys):
    cfg, raw, out_dir, diag = build(tmp_path, make_spec())
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    out = out_dir / "figure_selection.json"
    argv = ["--config", str(cfg_path), "--raw", str(raw), "--out", str(out)]
    assert SF.main(argv, fetch=Stub(), sleep=lambda s: None) == 0
    text = capsys.readouterr().out
    assert f"FIGURE_SELECT_OK figure_selection.json sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}" in text
    assert "FIGURE_SELECT_STRATUM melanoma complete main 2 supplement 2 n_eligible 4" in text
    FG.check_record(out, RULE, FG.load_train_sources(cfg, raw), diag)
    stub = Stub()
    assert SF.main(argv, fetch=stub, sleep=lambda s: None) == 2 and stub.calls == []
    assert "FIGURE_SELECT_STOP" in capsys.readouterr().out
    argv2 = ["--config", str(cfg_path), "--raw", str(raw), "--out", str(out_dir / "b.json"), "--interval", "0.2"]
    assert SF.main(argv2, fetch=stub, sleep=lambda s: None) == 2 and stub.calls == []
    argv3 = ["--config", str(CFG_PATH), "--raw", str(raw), "--out", str(out_dir / "c.json")]   # real pins (c287ecf)
    assert SF.main(argv3, fetch=stub) == 2 and "bytes, pinned 44040" in capsys.readouterr().out   # synthetic != pin
    assert stub.calls == []


# ------------------------------------------------------------------- the validator (review R-M1b): walk controls
def _url(i: str) -> str:
    return f"https://api.isic-archive.com/api/v2/images/{i}/"


def _q(rec, stratum):
    return [q for q in rec["queried"] if q["stratum"] == stratum]


def _image(q) -> dict:
    return {k: q[k] for k in FG.IMAGE_KEYS}


@pytest.fixture
def walked(tmp_path):
    """A produced record: melanoma complete (4 of 8 candidates walked), seborrheic keratosis a supported shortfall
    (all 5 walked, 3 eligible), nevus complete; each stratum also has 2 pattern-absent images (never candidates)."""
    rows = make_spec(n_sk=5)
    o = cands(rows, "seborrheic_keratosis")
    r = run(tmp_path, rows, {o[1]: {"lic": "CC-BY-NC"}, o[3]: {"lic": "CC-BY-NC"}})
    r["src"] = sources(r)
    assert FG.validate(json.loads(r["data"]), RULE, r["src"])["seborrheic_keratosis"]["disposition"] == "shortfall"
    return r


def _refused(r, mutate, match):
    rec = json.loads(r["data"])
    mutate(rec)
    with pytest.raises(FG.FigureRecordError, match=match):
        FG.validate(rec, RULE, r["src"])


def test_validator_refuses_a_selected_pattern_absent_image(walked):
    plain = next(i for i, d, has in walked["rows"] if d == "melanoma" and not has)

    def swap(rec):                                      # the queried entry and the selection both name it
        q = _q(rec, "melanoma")[0]
        q.update(isic_id=plain, url=_url(plain))
        rec["strata"]["melanoma"]["main"][0]["isic_id"] = plain
    _refused(walked, swap, f"{plain} .*pattern-absent.*not an A.8 candidate")

    def swap_selection_only(rec):
        rec["strata"]["melanoma"]["main"][0]["isic_id"] = plain
    _refused(walked, swap_selection_only, "differs from its queried entry")


def test_validator_refuses_an_omitted_earlier_eligible_candidate(walked):
    o = cands(walked["rows"], "melanoma")

    def skip_first(rec):                                # a consistent-looking walk over candidates 2-5
        mel = _q(rec, "melanoma")
        new = []
        for k, i in enumerate(o[1:5]):
            q = dict(mel[0], isic_id=i, url=_url(i), outcome="main" if k < 2 else "supplement")
            new.append(q)
        rec["queried"] = new + [q for q in rec["queried"] if q["stratum"] != "melanoma"]
        rec["strata"]["melanoma"].update(main=[_image(q) for q in new[:2]], supplement=[_image(q) for q in new[2:]])
    _refused(walked, skip_first, f"candidate {o[0]} \\(position 1\\) is omitted or out of order")

    def reorder(rec):
        mel = _q(rec, "melanoma")
        mel[0]["isic_id"], mel[1]["isic_id"] = mel[1]["isic_id"], mel[0]["isic_id"]
        mel[0]["url"], mel[1]["url"] = mel[1]["url"], mel[0]["url"]
    _refused(walked, reorder, "omitted or out of order")


@pytest.mark.parametrize("hole", ["no_sha", "null_sha", "no_time", "null_time", "bad_url", "null_status",
                                  "no_queried", "empty_walk"])
def test_validator_refuses_missing_retrieval_evidence(walked, hole):
    def mutate(rec):
        q = _q(rec, "melanoma")[1]
        if hole == "no_sha":
            q.pop("response_sha256")
        elif hole == "null_sha":
            q["response_sha256"] = None
        elif hole == "no_time":
            q.pop("retrieved_utc")
        elif hole == "null_time":
            q["retrieved_utc"] = None
        elif hole == "bad_url":
            q["url"] = "https://example.org/x"
        elif hole == "null_status":
            q["http_status"] = None
        elif hole == "no_queried":
            rec.pop("queried")
        else:                                           # selections without any query behind them
            rec["queried"] = [x for x in rec["queried"] if x["stratum"] != "melanoma"]
    match = {"no_queried": "keys differ", "empty_walk": "unsupported stop"}.get(hole, "missing retrieval evidence")
    _refused(walked, mutate, match)


def test_validator_refuses_unsupported_shortfall_or_empty_declarations(walked):
    def mel_short(rec):                                 # 3 walked of 8, no refusal: not a shortfall
        rec["queried"] = [q for q in rec["queried"] if q is not _q(rec, "melanoma")[3]]
        rec["strata"]["melanoma"].update(supplement=rec["strata"]["melanoma"]["supplement"][:1], n_eligible=3,
                                         disposition="shortfall", walk_end="exhausted", reason="only 3")
    _refused(walked, mel_short, "melanoma: unsupported stop")

    def mel_empty(rec):                                 # nothing walked, candidates exist: not empty
        rec["queried"] = [q for q in rec["queried"] if q["stratum"] != "melanoma"]
        rec["strata"]["melanoma"].update(main=[], supplement=[], n_eligible=0, disposition="empty",
                                         walk_end="no_candidates", reason="none")
    _refused(walked, mel_empty, "melanoma: unsupported stop")

    def sk_empty(rec):                                  # a walked shortfall relabelled empty
        rec["strata"]["seborrheic_keratosis"].update(main=[], supplement=[], n_eligible=0, disposition="empty")
    _refused(walked, sk_empty, "unsupported disposition 'empty'")

    def sk_unreachable(rec):                            # no refusal in the walk
        rec["strata"]["seborrheic_keratosis"].update(main=[], supplement=[], disposition="unreachable")
    _refused(walked, sk_unreachable, "unsupported disposition 'unreachable'")

    def sk_no_reason(rec):
        rec["strata"]["seborrheic_keratosis"]["reason"] = " "
    _refused(walked, sk_no_reason, "needs a reason")

    def sk_walk_end(rec):
        rec["strata"]["seborrheic_keratosis"]["walk_end"] = "four_eligible"
    _refused(walked, sk_walk_end, "walk_end")


def test_validator_refuses_other_inconsistencies(walked):
    def extra_query(rec):                               # the walk went on after the fourth eligible image
        o = cands(walked["rows"], "melanoma")
        k = len(_q(rec, "melanoma"))
        extra = dict(_q(rec, "melanoma")[0], isic_id=o[4], url=_url(o[4]), outcome="skipped",
                     copyright_license="CC-BY-NC", reason="x")
        rec["queried"].insert(k, extra)
    _refused(walked, extra_query, "went on after the fourth eligible")
    _refused(walked, lambda rec: _q(rec, "melanoma")[0].update(copyright_license="CC-BY-NC"), "outcome main needs")
    _refused(walked, lambda rec: _q(rec, "seborrheic_keratosis")[1].update(outcome="main", reason=None),
             "outcome main needs|eligible image")
    _refused(walked, lambda rec: rec["strata"]["nevus"].update(n_candidates=3), "candidates")
    _refused(walked, lambda rec: rec["strata"]["nevus"].update(candidates_sha256="0" * 64), "candidates")
    _refused(walked, lambda rec: rec["sources"]["part2"].update(sha256="0" * 64), "part2 source identity differs")
    _refused(walked, lambda rec: rec.update(created_utc="2000-01-01T00:00:00Z"), "after the record's created_utc")
    _refused(walked, lambda rec: rec["strata"]["melanoma"].update(reason="x"), "complete stratum has no reason")
    _refused(walked, lambda rec: rec.update(schema="isic2017.figure_selection/1"), "another schema")
    _refused(walked, lambda rec: rec["queried"].reverse(), "walk order")
    diag = dict(walked["diag"])
    diag[next(iter(diag))] = "nevus" if diag[next(iter(diag))] != "nevus" else "melanoma"
    with pytest.raises(FG.FigureRecordError, match="cache index"):
        FG.validate(json.loads(walked["data"]), RULE, walked["src"], diag)
    FG.validate(json.loads(walked["data"]), RULE, walked["src"], walked["diag"])


# ------------------------------------------------------------------------------------------------ integrator 141310Z
def test_fixcheck_l1_a_float_member_in_the_part2_zip_stops_the_sources(tmp_path):
    """Fix-check L1 (review 20261119-133807Z): one end-to-end ZIP case; a member with [0, 1.0] stops
    load_train_sources with FigureRecordError (part2_requirement_from_zip must not swallow the AdapterError)."""
    rows = make_spec(2, 2, 2, 0)
    bad = {"pigment_network": [0, 1.0], "negative_network": [0, 0], "streaks": [0, 0], "milia_like_cyst": [0, 0]}
    cfg, raw, _, _ = build(tmp_path, rows, part2_member={1: json.dumps(bad).encode("utf-8")})
    with pytest.raises(FG.FigureRecordError, match="integers 0 and 1"):
        FG.load_train_sources(cfg, raw)


def _member_offsets(data: bytes, name: str) -> tuple[int, int, int]:
    """(local header offset, data offset, central directory entry offset) of one ZIP member."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        info = z.getinfo(name)
    loc = info.header_offset
    start = loc + 30 + int.from_bytes(data[loc + 26:loc + 28], "little") + int.from_bytes(data[loc + 28:loc + 30],
                                                                                            "little")
    cen = data.index(b"PK\x01\x02")
    while data[cen + 46:cen + 46 + len(name)] != name.encode("ascii"):
        cen = data.index(b"PK\x01\x02", cen + 4)
    return loc, start, cen


@pytest.mark.parametrize("damage", ["deflate_stream", "encrypted_flag", "compression_method"])
def test_l2_a_corrupt_or_encrypted_part2_member_is_the_modules_own_error(tmp_path, damage):
    """Review 20261119-133543Z L2: zlib.error (a corrupt deflate stream) and RuntimeError (an encrypted member) on a
    member read are mapped to AdapterError, and to FigureRecordError by load_train_sources. Review 20261119-143820Z
    L1: so is NotImplementedError (an unsupported compression method)."""
    rows = make_spec(2, 2, 2, 0)
    cfg, raw, _, _ = build(tmp_path, rows)
    data = bytearray((raw / P2).read_bytes())
    name = f"ISIC-2017_Training_Part2_GroundTruth/{rows[1][0]}_features.json"
    loc, start, cen = _member_offsets(bytes(data), name)
    if damage == "deflate_stream":
        size = int.from_bytes(data[cen + 20:cen + 24], "little")
        data[start:start + size] = b"\xff" * size                    # BTYPE 11: an invalid deflate block
    elif damage == "encrypted_flag":
        data[loc + 6] |= 1
        data[cen + 8] |= 1                                           # general purpose bit 0: encrypted
    else:
        data[loc + 8:loc + 10] = (99).to_bytes(2, "little")
        data[cen + 10:cen + 12] = (99).to_bytes(2, "little")         # method 99: zipfile raises NotImplementedError
    with pytest.raises(FG.AD.AdapterError, match="unreadable ZIP member"):
        FG.part2_requirement_from_zip(bytes(data), P2)
    (raw / P2).write_bytes(bytes(data))
    cfg["data"]["files"]["train"]["part2"].update(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
    with pytest.raises(FG.FigureRecordError, match="unreadable ZIP member"):
        FG.load_train_sources(cfg, raw)
