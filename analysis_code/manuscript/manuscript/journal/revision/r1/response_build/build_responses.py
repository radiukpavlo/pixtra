"""Fill the response templates with the verbatim review text and check the result.

Usage: python -I -B build_responses.py <template dir> <r1 dir> [<submitted main.tex>] [--check]

Generate mode (the default) builds <r1 dir>/response_reviewer{1,2,3}.tex in memory and runs every audit on all
three letters before it writes anything. It prints the checks: verbatim coverage, sentence lengths, forbidden
strings, the two-way tag audit against main.tex and supply.tex, the slot names against the article, the
\\msquote and \\subquote quotations, the counts of \\loc markers by kind and of the keyed \\lockey and
\\pagecount markers (their key text is masked in the sentence and forbidden-string checks), a warning (not a
failure) for old \\loc{page, lines} and \\loc{page count} placeholders, and the counts of R1-REVISIT and
R1-FALLBACK. Every failed check is listed under "== audit ==". If any check fails, the script writes and
changes no file and exits 1. Otherwise it writes the letters (a letter whose bytes would not change is left
as it is) and exits 0.

Check mode (--check) writes nothing. It runs every audit on the letters already in <r1 dir> and on the letters
the templates generate now. It also fails when a letter on disk differs from what the templates generate now
(a stale letter). It exits 1 on any failure and 0 otherwise.

The optional third argument is a copy of the submitted main.tex, for the \\subquote check; without it that
check is skipped with a warning. Exit status 2 means a usage error.
"""
import os
import re
import sys
import unicodedata
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

LABELS = ["Yes", "Can be improved", "Must be improved", "Not applicable"]
LIMIT = 35  # longest allowed sentence of the authors' own prose, in words


def sections(md):
    """Split a numbered Markdown file into (heading, body) pairs, in order."""
    out, head, buf = [], None, []
    for line in md.splitlines():
        if line.startswith("## "):
            if head is not None:
                out.append((head, "\n".join(buf)))
            head, buf = line[3:].strip(), []
        else:
            buf.append(line)
    if head is not None:
        out.append((head, "\n".join(buf)))
    return out


def strip_fences(body):
    return re.sub(r"```.*?```", "", body, flags=re.S)


def paragraphs(body):
    body = strip_fences(body).strip()
    return [re.sub(r"\s*\n\s*", " ", p).strip() for p in re.split(r"\n\s*\n", body) if p.strip()]


def parse_form(md):
    block = re.search(r"```text\n(.*?)```", md, flags=re.S).group(1)
    lines = [l for l in block.splitlines()]
    qs = []
    for i, l in enumerate(lines):
        s = l.strip()
        if s.endswith("?") and i + 1 < len(lines):
            marks = re.findall(r"\((x| )\)", lines[i + 1])
            if len(marks) == 4:
                qs.append((s, LABELS[marks.index("x")]))
    eng = [l.strip()[4:].strip() for l in lines if l.strip().startswith("(x) The English")]
    assert len(qs) == 6, qs
    assert len(eng) == 1, eng
    return qs, eng[0]


def escape(text):
    t = text.replace("\\", "\x00")
    for a, b in [("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")]:
        t = t.replace(a, b)
    t = t.replace("\x00", r"\textbackslash{}")
    # Straight double quotes alternate between opening and closing.
    parts = t.split('"')
    t = parts[0]
    for k, p in enumerate(parts[1:]):
        t += ("``" if k % 2 == 0 else "''") + p
    for a, b in [("\u201c", "``"), ("\u201d", "''"), ("\u2018", "`"), ("\u2019", "'"),
                 ("\u03c1", r"$\rho$"), ("\u00d7", r"$\times$"), ("\u2013", "--"), ("\u2014", "---")]:
        t = t.replace(a, b)
    left = sorted({c for c in t if ord(c) > 127})
    return t, left


def latex_block(paras):
    """Heading text: paragraphs joined by a line break (a heading cannot hold a blank line)."""
    out, bad = [], []
    for p in paras:
        e, left = escape(p)
        out.append(e)
        bad += left
    return " \\\\[0.8ex] ".join(out), bad


def unescape(t):
    t = t.replace(" \\\\[0.8ex] ", " ")
    for a, b in [(r"$\rho$", "\u03c1"), (r"$\times$", "\u00d7"), (r"\textasciitilde{}", "~"),
                 (r"\textasciicircum{}", "^"), (r"\textbackslash{}", "\\"), (r"\&", "&"), (r"\%", "%"),
                 (r"\$", "$"), (r"\#", "#"), (r"\_", "_"), (r"\{", "{"), (r"\}", "}"),
                 ("---", "\u2014"), ("--", "\u2013"), ("``", '"'), ("''", '"'), ("`", "'")]:
        t = t.replace(a, b)
    return t


def norm(t):
    t = unicodedata.normalize("NFC", t)
    for a, b in [("\u201c", '"'), ("\u201d", '"'), ("\u2018", "'"), ("\u2019", "'")]:
        t = t.replace(a, b)
    return re.sub(r"\s+", " ", t).strip()


def sentences(text, ends=".!?:"):
    return [s.strip() for s in re.split(r"(?<=[" + ends + r"])\s+", norm(text)) if s.strip()]


# Keyed location markers (tools/README.md, "Location export"). Their key text is no letter text: it is
# masked like a \loc placeholder, as one word, before the sentence and forbidden-string checks.
LOCKEY_RE = r"\\lockey\{([^{}]*)\}\{([^{}]*)\}\{([^{}]*)\}"
PAGECOUNT_RE = r"\\pagecount\{([^{}]*)\}"
OLD_LOC = ("page, lines", "page count")


def mask_keys(t):
    return re.sub(LOCKEY_RE + "|" + PAGECOUNT_RE, "LOCATION", t)


def prose_stats(tex):
    """Sentence lengths of the authors' own prose: no verbatim headings, tables, comments or preamble."""
    body = tex.split("\\maketitle", 1)[1] if "\\maketitle" in tex else ""
    body = re.sub(r"(?<!\\)%.*", "", body)
    body = re.sub(r"\\begin\{(evidence|table)\}.*?\\end\{\1\}", " ", body, flags=re.S)
    body = "\n".join(l for l in body.splitlines() if not l.lstrip().startswith("\\subsection*"))
    body = mask_keys(body)
    body = re.sub(r"\\(loc|pending)\{[^{}]*\}", "LOCATION", body)
    body = re.sub(r"\\resultslot\{[^{}]*\}", "VALUE", body)
    body = re.sub(r"\\revtag\{[^{}]*\}\{[^{}]*\}", "", body)
    body = re.sub(r"\\section\{[^{}]*\}", "\n\n", body)
    body = re.sub(r"\\[A-Za-z]+\*?", " ", body)
    body = body.replace("{", " ").replace("}", " ").replace("\\\\", " ").replace("$", "").replace("~", " ")
    sents = [s for s in sentences(body, ".!?") if re.search(r"[A-Za-z]", s)]
    lens = [len(s.split()) for s in sents]
    return sents, lens


def brace_balance(tex):
    t = re.sub(r"(?<!\\)%.*", "", tex)
    t = t.replace(r"\{", "").replace(r"\}", "")
    return t.count("{") - t.count("}")


FORBIDDEN = [("E" + ":/"), ("C" + ":/"), "PH-", " lane", "agent", "Claude", "Codex", "coordination", "MeluXina",
             "validated", "R1_", "rp_out", "integrator", "Zenodo", "OSF view", "GPT", "Gemini", "Opus",
             "Fable", "Grammarly", "labelled", "colour", "favour", "requested in review"]


def uncomment(t):
    return re.sub(r"(?<!\\)%.*", "", t)


def flat(t):
    """LaTeX to comparable plain text: revision macros, wrappers and braces removed, case folded."""
    t = re.sub(r"\\revtag\{\d+\}\{\d+\}|\\revtagX", "", t)
    t = re.sub(r"\\(Rone|Rtwo|Rthree|RX|tier|mbox|emph|textit|textbf|msquote|subquote)\b", "", t)
    t = t.replace("~", " ").replace(r"\%", "%").replace("``", '"').replace("''", '"')
    t = t.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", t).strip().casefold()


def quotes(tex, macro):
    """Contents of \\macro{...} in uncommented text (one brace level inside is allowed)."""
    return re.findall(r"\\" + macro + r"\{((?:[^{}]|\{[^{}]*\})*)\}", tex)


def load_sources(r1, submitted):
    """Article sources: the tags, slot names and quotable text the responses must match."""
    art = r1.resolve().parents[1] / "article"
    src = {name: uncomment((art / name).read_text(encoding="utf-8")) for name in ("main.tex", "supply.tex")}
    tags = {}
    for name, t in src.items():
        for r, c in re.findall(r"\\revtag\{(\d+)\}\{(\d+)\}", t):
            tags.setdefault((int(r), int(c)), set()).add(name)
    slots = set()
    for t in src.values():
        slots.update(re.findall(r"\\(?:resultslot|tabslot)\{([^{}]*)\}", t))
    # Optional: a copy of the submitted main.tex, for the \subquote check.
    sub_flat = flat(uncomment(submitted.read_text(encoding="utf-8"))) if submitted is not None else None
    return SimpleNamespace(src=src, tags=tags, slots=slots, flat=flat(" ".join(src.values())), sub_flat=sub_flat)


def read_review(num, n):
    """The numbered review text of Reviewer n: opening, comments, attachment points and the form."""
    md = (num / f"R1_reviewer{n}_numbered.md").read_text(encoding="utf-8")
    secs = sections(md)
    openings = [b for h, b in secs if h.startswith("Opening")]
    comments, attach = {}, {}
    for h, b in secs:
        m = re.match(r"Comment (\d+)\.(\d+)$", h)
        if m:
            key = f"{m.group(1)}.{m.group(2)}"
            if n == 3 and int(m.group(2)) >= 12:
                attach[key] = b
            else:
                comments[key] = b
    qs, eng = parse_form(md)
    op_paras = paragraphs(openings[0])
    excluded = op_paras[2:] if n == 1 else []
    return SimpleNamespace(n=n, comments=comments, attach=attach, qs=qs, eng=eng, op_paras=op_paras,
                           excluded=excluded)


def fill(tpl, rv):
    """The letter from its template, the non-ASCII left in the review text, and fill-key failures."""
    n = rv.n
    nonascii, fills, fails = [], {}, []
    if n == 1:
        fills["<<OPEN:1:1>>"], b1 = latex_block(rv.op_paras[:1])
        fills["<<OPEN:1:2>>"], b2 = latex_block(rv.op_paras[1:2])
        nonascii += b1 + b2
    else:
        fills[f"<<OPEN:{n}:1>>"], b = latex_block(rv.op_paras)
        nonascii += b
    for key, body in rv.comments.items():
        fills[f"<<C:{key}>>"], b = latex_block(paragraphs(body))
        nonascii += b
    for i, (q, r) in enumerate(rv.qs, 1):
        fills[f"<<FQ:{i}>>"] = escape(q)[0]
        fills[f"<<FR:{i}>>"] = escape(r)[0]
    fills["<<FQ:E>>"] = "Quality of English Language"
    fills["<<FR:E>>"] = escape(rv.eng)[0]
    out = tpl
    for k, v in fills.items():
        c = out.count(k)
        if c != 1:
            fails.append(f"template fill key {k} appears {c} times; it must appear exactly once")
        out = out.replace(k, v)
    return out, sorted(set(nonascii)), fails


def audit(rv, out, nonascii, ctx):
    """Every check on one letter: the report text as before, plus the failures and warnings."""
    n = rv.n
    fails, warns = [], []
    left = re.findall(r"<<[^>]*>>", out)

    # Sentence coverage: every sentence of the review text must appear in the response (after unescaping).
    hay = norm(unescape(out))
    units = ([("opening", p) for p in rv.op_paras if p not in rv.excluded]
             + [(f"Comment {k}", paragraphs(b)) for k, b in rv.comments.items()])
    total = found = 0
    missing = []
    for name, ps in units:
        for p in (ps if isinstance(ps, list) else [ps]):
            for s in sentences(p):
                total += 1
                if s in hay:
                    found += 1
                else:
                    missing.append((name, s))
    att_total = att_found = 0
    att_missing = []
    for k, b in rv.attach.items():
        txt = re.sub(r"^\d+\.\s+", "", " ".join(paragraphs(b)))
        for s in sentences(txt):
            att_total += 1
            att_found += s in hay
            if s not in hay:
                att_missing.append((f"Comment {k}", s))
    sents, lens = prose_stats(out)
    long = [(l, s) for l, s in zip(lens, sents) if l > LIMIT]
    mean = sum(lens) / len(lens) if lens else 0.0
    plain = re.sub(r"(?<!\\)%.*", "", out)
    hits = [f for f in FORBIDDEN if f in mask_keys(plain)]
    slots = sorted(set(re.findall(r"\\resultslot\{([^{}]*)\}", plain)))
    unknown_slots = [s for s in slots if s not in ctx.slots]
    ntags = len(re.findall(r"\\revtag\{", plain))
    cited = {(int(r), int(c)) for r, c in re.findall(r"\\revtag\{(\d+)\}\{(\d+)\}", plain)}
    tag_not_in_sources = sorted(t for t in cited if t not in ctx.tags)
    tag_not_cited = sorted(t for t in ctx.tags if t[0] == n and t not in cited)
    xtag_ok = ("\\revtagX" in plain) == any("\\revtagX" in t for t in ctx.src.values())
    msq = quotes(plain, "msquote")
    msq_missing = [q for q in msq if flat(q) not in ctx.flat]
    subq = quotes(plain, "subquote")
    subq_missing = [q for q in subq if ctx.sub_flat is not None and flat(q) not in ctx.sub_flat]
    body = out.split("\\begin{document}", 1)[1] if "\\begin{document}" in out else ""
    locs = {}
    for m in re.findall(r"\\loc\{([^{}]*)\}", plain):
        locs[m] = locs.get(m, 0) + 1
    keys, pcs = {}, {}
    for d, _, _ in re.findall(LOCKEY_RE, plain):
        keys[d.strip()] = keys.get(d.strip(), 0) + 1
    for d in re.findall(PAGECOUNT_RE, plain):
        pcs[d.strip()] = pcs.get(d.strip(), 0) + 1
    old = {k: locs[k] for k in OLD_LOC if k in locs}
    bb = brace_balance(out)
    revisit, fallback = body.count("R1-REVISIT"), body.count("R1-FALLBACK")
    report = (
        f"== Reviewer {n} ==\n"
        f"comments filled: {len(rv.comments)}; form rows: {len(rv.qs)} + English ({rv.eng[:40]}...)\n"
        f"placeholders left: {left}\n"
        f"non-ASCII left after escaping: {nonascii}\n"
        f"excluded opening lines: {rv.excluded}\n"
        f"coverage: {found}/{total} sentences found; missing: {missing}\n"
        + (f"attachment coverage (Comments 3.12-3.21, point numbers removed): {att_found}/{att_total}\n" if n == 3 else "")
        + f"own prose: {len(lens)} sentences, mean {mean:.1f} words, max {max(lens, default=0)}; over 35: {long}\n"
        f"brace balance: {bb}; forbidden strings outside comments: {hits}\n"
        f"manuscript quotes (\\msquote): {len(msq)}, not found in main.tex or supply.tex: {msq_missing}\n"
        f"submitted-text quotes (\\subquote): {len(subq)}, "
        + (f"not found in the submitted copy: {subq_missing}\n" if ctx.sub_flat is not None else "not checked (no submitted copy given)\n")
        + f"slots quoted: {len(slots)} ({sum(s.startswith('r1-') for s in slots)} r1-); not in article sources: {unknown_slots}\n"
        f"revtags: {ntags}; cited tags missing from sources: {tag_not_in_sources}; "
        f"source tags of Reviewer {n} not cited: {tag_not_cited}; [X] tag used on both sides: {xtag_ok}\n"
        f"loc by kind: {locs}; R1-REVISIT: {revisit}; R1-FALLBACK: {fallback}\n"
        f"location markers: \\loc {sum(locs.values())}; \\lockey {sum(keys.values())} by document {keys}; "
        f"\\pagecount {sum(pcs.values())} by document {pcs}\n"
        + (f"WARNING (not a failure): old location placeholders left: {sum(old.values())} {old}\n" if old
           else "old location placeholders left: 0\n")
    )

    # Failures: every check except the warnings below.
    if "\\begin{document}" not in out or "\\maketitle" not in out:
        fails.append("the letter has no \\begin{document} or no \\maketitle")
    if not lens:
        fails.append("no sentence of own prose found")
    if left:
        fails.append(f"placeholders left: {left}")
    if nonascii:
        fails.append(f"non-ASCII left after escaping: {nonascii}")
    for name, s in missing:
        fails.append(f"sentence of the reviewer not found ({name}): {s}")
    for name, s in att_missing:
        fails.append(f"attachment sentence of the reviewer not found ({name}): {s}")
    for l, s in long:
        fails.append(f"sentence over {LIMIT} words ({l} words): {s}")
    if bb:
        fails.append(f"brace balance is {bb}, not 0")
    if hits:
        fails.append(f"forbidden strings outside comments: {hits}")
    for q in msq_missing:
        fails.append(f"\\msquote not found in main.tex or supply.tex: {q}")
    for q in subq_missing:
        fails.append(f"\\subquote not found in the submitted copy: {q}")
    if unknown_slots:
        fails.append(f"slots not in article sources: {unknown_slots}")
    if tag_not_in_sources:
        fails.append(f"cited tags missing from sources: {tag_not_in_sources}")
    if tag_not_cited:
        fails.append(f"source tags of Reviewer {n} not cited: {tag_not_cited}")
    if not xtag_ok:
        fails.append("[X] tag used on one side only (letter or article sources)")

    # Warnings, not failures.
    if subq and ctx.sub_flat is None:
        warns.append(f"{len(subq)} \\subquote quotation(s) not checked (no submitted copy given)")
    if old:
        warns.append(f"old location placeholders left: {sum(old.values())} {old}")
    if revisit or fallback:
        warns.append(f"R1-REVISIT comments: {revisit}; R1-FALLBACK comments: {fallback}")
    return SimpleNamespace(report=report, fails=fails, warns=warns, slots=slots)


def main(argv):
    check = "--check" in argv
    pos = [a for a in argv if a != "--check"]
    if len(pos) not in (2, 3) or any(a.startswith("--") for a in pos):
        print(__doc__, file=sys.stderr)
        return 2
    scr, r1 = Path(pos[0]), Path(pos[1])
    ctx = load_sources(r1, Path(pos[2]) if len(pos) == 3 else None)
    num = r1 / "comments_numbered"

    reports, extra, fails, warns, all_slots, outputs = [], [], [], [], set(), {}
    for n in (1, 2, 3):
        tag = f"Reviewer {n}"
        rv = read_review(num, n)
        tpl = (scr / f"tpl_r{n}.tex").read_text(encoding="utf-8")
        out, nonascii, fill_fails = fill(tpl, rv)
        gen = audit(rv, out, nonascii, ctx)
        target = r1 / f"response_reviewer{n}.tex"
        data = out.encode("utf-8")
        outputs[n] = (target, data)
        fails += [f"{tag} [template]: {f}" for f in fill_fails]
        shown = gen
        if not check:
            fails += [f"{tag}: {f}" for f in gen.fails]
        else:
            stale = True
            if not target.is_file():
                fails.append(f"{tag}: the generated letter {target.name} is missing")
            else:
                disk_bytes = target.read_bytes()
                stale = disk_bytes != data
                shown = audit(rv, disk_bytes.decode("utf-8").replace("\r\n", "\n"), nonascii, ctx)
                fails += [f"{tag} [letter on disk]: {f}" for f in shown.fails]
                if stale:
                    fails.append(f"{tag}: stale letter: {target.name} differs from what the templates generate now")
            if stale:
                fails += [f"{tag} [templates now]: {f}" for f in gen.fails]
                extra.append(gen.report.replace(f"== {tag} ==", f"== {tag}, as the templates generate it now ==", 1))
        reports.append(shown.report)
        warns += [f"{tag}: {w}" for w in shown.warns]
        all_slots.update(shown.slots)

    print("\n".join(reports))
    print("== source tags (count of files) ==")
    print(sorted((f"{r}.{c}", len(v)) for (r, c), v in ctx.tags.items()))
    print("== all slots quoted ==")
    for s in sorted(all_slots):
        print(s)

    print("== audit ==")
    if extra:
        print("\n".join(extra))
    for w in warns:
        print(f"WARNING (not a failure): {w}")
    for f in fails:
        print(f"FAILURE: {f}")
    mode = "check mode, nothing written" if check else "generate mode"
    if fails:
        msg = f"RESULT: FAIL ({mode}): {len(fails)} failure(s), {len(warns)} warning(s)"
        if not check:
            msg += "; no output file written or changed"
        print(msg)
        print(msg, file=sys.stderr)
        return 1
    if not check:
        # Every audit passed: write each changed letter to a temporary file, then move them into place.
        todo = []
        for n, (target, data) in outputs.items():
            if target.is_file() and target.read_bytes() == data:
                print(f"{target.name}: unchanged; sha256 {sha256(data).hexdigest()}")
                continue
            tmp = target.with_name(target.name + ".tmp")
            tmp.write_bytes(data)
            todo.append((tmp, target, data))
        for tmp, target, data in todo:
            os.replace(tmp, target)
            print(f"{target.name}: written; sha256 {sha256(data).hexdigest()}")
    print(f"RESULT: PASS ({mode}): 0 failures, {len(warns)} warning(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
