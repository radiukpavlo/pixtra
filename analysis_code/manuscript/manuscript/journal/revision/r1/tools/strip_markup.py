"""Strip comments and change markup from a LaTeX source, then check the result.

Usage: python -I -B strip_markup.py <in.tex> <out.tex> [--report <file>]

Standard library only. Deterministic: the same input gives the same output byte for byte.
Literal spans (verbatim-type environments, \\verb and \\verb*, and the braced argument of \\url, \\href,
\\path, \\nolinkurl and \\detokenize) are found first and kept exactly in every pass; the guard still reads them.
Exit codes: 0 clean; 1 written, but the guard found markup, a covered stem outside the fixed
exceptions, or a covered phrase; 2 the input has a form this tool does not handle (nothing written).
See README.md beside this file for the rules and the test commands.
"""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path

# Change markup. Wrappers are unwrapped (their argument is kept exactly); tags and the color
# macro are deleted with their arguments; the switch names lose their definitions and conditionals.
WRAPPERS = ("Rone", "Rtwo", "Rthree", "RX")
TAGS = {"revtag": 2, "revtagX": 0, "revcolor": 1}
SWITCHES = ("CLEANPROOF", "SHOWREVISIONMARKUP")
MARKUP = WRAPPERS + tuple(TAGS) + SWITCHES

# Literal forms. Inside them nothing is removed or unwrapped, and a percent sign is not a comment.
VERBATIM_ENVS = ("verbatim", "verbatim*", "Verbatim", "Verbatim*", "lstlisting", "minted")
LITERAL_ARGS = ("url", "href", "path", "nolinkurl", "detokenize")  # the first braced argument only
NEED_BRACES = ("url", "nolinkurl", "detokenize")  # any other form of these is refused
# Literal forms this tool does not handle: it refuses the input (exit 2) instead of guessing.
REFUSED_CMDS = ("lstinline", "mintinline", "Verb", "DefineShortVerb", "MakeShortVerb", "lstMakeShortInline",
                "verbatim", "Verbatim", "lstlisting", "minted", "VerbatimEnvironment",
                "DefineVerbatimEnvironment", "lstnewenvironment", "newminted", "newmintinline")
REFUSED_ENVS = ("filecontents", "filecontents*")

# Guard: stems and phrases of PI FINAL 20261211-1933 (items 2 and 8a) and its fixed exceptions (item 4).
STEMS = re.compile(r"revis|review|rebuttal|referee|resubmi", re.IGNORECASE)
PHRASES = ("previous version", "original submission", "in response to", "as requested",
           "new in this version", "added after submission", "first version", "point-by-point")
EXCEPTIONS = {
    "institutionalreview macro (4a)": re.compile(r"\\institutionalreview(?![A-Za-z@])"),
    "CRediT role 'writing---review and editing' (4b)": re.compile(r"[Ww]riting---review and editing"),
    "MDPI AI-disclosure sentence (4c)": re.compile(
        r"The\s+authors\s+have\s+reviewed\s+and\s+edited\s+the\s+output\s+and\s+take\s+full\s+responsibility"
        r"\s+for\s+the\s+content\s+of\s+this\s+publication\."),
    # PI FINAL 20261211-2115: the empty date field is no longer an exception (it is commented out in the
    # sources); the fourth exception is the publisher name of one reference.
    "publisher OpenReview.net (4d)": re.compile(r"OpenReview\.net"),
}
MARKUP_RE = re.compile(r"\\(?:" + "|".join(sorted(WRAPPERS + tuple(TAGS), key=len, reverse=True))
                       + r")(?![A-Za-z@])|" + "|".join(SWITCHES))

SENT = "\x00"  # marks a removed span until line clean-up
PH_OPEN, PH_CLOSE = "\x01", "\x02"  # enclose the placeholder of one line of a literal span
PH_RE = re.compile(PH_OPEN + r"(\d+):(\d+)" + PH_CLOSE)
ENV_RE = re.compile(r"\\begin[ \t]*\{(" + "|".join(re.escape(e) for e in VERBATIM_ENVS + REFUSED_ENVS) + r")\}")
DOC_RE = re.compile(r"\\begin[ \t]*\{document\}")
KIND_LABEL = {"env": "verbatim-type environments",
              "verb": "\\verb calls",
              "arg": "braced arguments of \\url, \\href, \\path, \\nolinkurl, \\detokenize"}


class Unsupported(Exception):
    pass


# ---------------------------------------------------------------- literal spans

def has_unescaped(s, ch):
    i = 0
    while i < len(s):
        if s[i] == "\\":
            i += 2
            continue
        if s[i] == ch:
            return True
        i += 1
    return False


class Literal:
    """One literal span, text[start:end], kept exactly in every pass. kind 'env' is a whole verbatim-type
    environment, 'verb' a whole \\verb call, 'arg' the inside of the braced argument of a LITERAL_ARGS name."""

    def __init__(self, kind, name, start, end, text):
        self.kind, self.name, self.start, self.end = kind, name, start, end
        self.line = line_no(text, start)
        body = text[start:end]
        self.segs = body.split("\n")
        self.pct = has_unescaped(body, "%")
        self.cond = bool(re.search(r"\\(?:if[A-Za-z@]*|fi)(?![A-Za-z@])", body))

    def describe(self):
        if self.kind == "env":
            return "%s environment at line %d" % (self.name, self.line)
        if self.kind == "verb":
            return "\\%s at line %d" % (self.name, self.line)
        return "argument of \\%s at line %d" % (self.name, self.line)


def find_literals(text):
    """Find the literal spans, in order. The scan skips comments and escaped characters, so a literal
    form inside a comment is not one. Raise Unsupported for a literal form that cannot be kept safely."""
    spans = []
    body = "\\begin{document}" not in text  # a fragment (an input file) is body text
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "%":
            e = text.find("\n", i)
            i = n if e < 0 else e
            continue
        if c != "\\":
            i += 1
            continue
        j = i + 1
        if j >= n or not text[j].isalpha():
            i = j + 1
            continue
        while j < n and text[j].isalpha():
            j += 1
        if not body and j < n and text[j] == "@":
            while j < n and (text[j].isalpha() or text[j] == "@"):
                j += 1  # in the preamble '@' may be a letter (\makeatletter): an internal name
            i = j
            continue
        name = text[i + 1:j]
        if name == "begin":
            m = ENV_RE.match(text, i)
            if m:
                env = m.group(1)
                if env in REFUSED_ENVS:
                    raise Unsupported("the %s environment at line %d is a literal form this tool does not handle"
                                      % (env, line_no(text, i)))
                tag = "\\end{%s}" % env
                e = text.find(tag, m.end())
                if e < 0:
                    raise Unsupported("no %s for the environment at line %d" % (tag, line_no(text, i)))
                spans.append(Literal("env", env, i, e + len(tag), text))
                i = e + len(tag)
                continue
            if DOC_RE.match(text, i):
                body = True
        elif name == "verb":
            k = j + 1 if j < n and text[j] == "*" else j
            cmd = text[i + 1:k]
            if k >= n or text[k] in " \t\n":
                raise Unsupported("\\%s without a delimiter at line %d" % (cmd, line_no(text, i)))
            e = text.find(text[k], k + 1)
            eol = text.find("\n", k + 1)
            if e < 0 or 0 <= eol < e:
                raise Unsupported("unterminated \\%s at line %d: no closing %r on the same line"
                                  % (cmd, line_no(text, i), text[k]))
            spans.append(Literal("verb", cmd, i, e + 1, text))
            i = e + 1
            continue
        elif name in REFUSED_CMDS:
            raise Unsupported("\\%s at line %d is a literal form this tool does not handle" % (name, line_no(text, i)))
        elif name in LITERAL_ARGS:
            k = skip_spaces(text, j)
            if k < n and text[k] == "{":
                try:
                    e = group_end(text, k)
                except Unsupported:
                    raise Unsupported("unbalanced braces in the argument of \\%s at line %d"
                                      % (name, line_no(text, i))) from None
                lit = Literal("arg", name, k + 1, e - 1, text)
                if name == "detokenize" and lit.pct:
                    raise Unsupported("a percent sign inside \\detokenize at line %d: TeX reads it as a comment start"
                                      % lit.line)
                spans.append(lit)
                i = e
                continue
            if name in NEED_BRACES:
                raise Unsupported("\\%s without a braced argument at line %d" % (name, line_no(text, i)))
        i = j
    return spans


def mask(text, spans):
    """Replace each line of each literal span by a placeholder that no pass reads; the line ends stay."""
    parts = []
    pos = 0
    for idx, sp in enumerate(spans):
        parts.append(text[pos:sp.start])
        parts.append("\n".join("%s%d:%d%s" % (PH_OPEN, idx, k, PH_CLOSE) for k in range(len(sp.segs))))
        pos = sp.end
    parts.append(text[pos:])
    return "".join(parts)


def unmask(s, spans, lit):
    """Put the literal spans back. Each span is kept whole, or it was deleted whole with the markup around it."""
    found = {}
    for m in PH_RE.finditer(s):
        found.setdefault(int(m.group(1)), []).append(m)
    for idx, ms in found.items():
        sp = spans[idx]
        if [int(m.group(2)) for m in ms] != list(range(len(sp.segs))) or any(
                s[a.end():b.start()] != "\n" for a, b in zip(ms, ms[1:])):
            raise Unsupported("the %s was split by a markup removal" % sp.describe())
    out = PH_RE.sub(lambda m: spans[int(m.group(1))].segs[int(m.group(2))], s)
    if PH_OPEN in out or PH_CLOSE in out:
        raise Unsupported("a markup removal cut into a literal span")
    for idx, sp in enumerate(spans):
        lit[KIND_LABEL[sp.kind] + (", kept" if idx in found else ", deleted with the markup around them")] += 1
    return out


def check_inside(s, a, b, spans, where, conditional=False):
    """Refuse when markup that this tool removes or unwraps holds a literal span that TeX reads in another way
    there: a verbatim form inside a macro argument, or a percent sign that is a comment start there."""
    for m in PH_RE.finditer(s, a, b):
        sp = spans[int(m.group(1))]
        if sp.kind != "arg":
            raise Unsupported("the %s lies inside %s, where TeX cannot read it as verbatim" % (sp.describe(), where))
        if sp.pct:
            raise Unsupported("the percent sign in the %s lies inside %s, where TeX reads it as a comment start"
                              % (sp.describe(), where))
        if conditional and sp.cond:
            raise Unsupported("the %s holds \\if or \\fi and lies inside %s" % (sp.describe(), where))


# ---------------------------------------------------------------- comments

def strip_comments(text, stats):
    """Remove every comment. Run it on masked text: literal spans are placeholders, so no '%' in them is seen.
    A line that is only a comment goes away with its line end. A comment after code keeps a bare percent
    sign when the code does not end in white space, so no space is added."""
    out = []
    for line in text.split("\n"):
        cut = None
        i = 0
        n = len(line)
        while i < n:
            c = line[i]
            if c == "\\":
                i += 2  # an escaped character; letters of a control word are never '%'
                continue
            if c == "%":
                cut = i
                break
            i += 1
        if cut is None:
            out.append(line)
            continue
        code = line[:cut]
        if line[cut + 1:].strip():
            stats["comments with text"] += 1
        if code.strip() == "":
            stats["comment lines removed"] += 1
            continue
        if code[-1] in " \t":
            out.append(code.rstrip(" \t"))
            stats["trailing comments removed"] += 1
        else:
            out.append(code + "%")
            stats["trailing comments reduced to a bare percent sign"] += 1
    return "\n".join(out)


# ---------------------------------------------------------------- brace helpers

def group_end(s, i):
    """s[i] is '{'; return the index just after its matching '}'."""
    if s[i] != "{":
        raise Unsupported("expected '{' at offset %d" % i)
    depth = 0
    j = i
    while j < len(s):
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    raise Unsupported("unbalanced braces from offset %d" % i)


def bracket_end(s, i):
    """s[i] is '['; return the index just after the matching ']' (braces inside are skipped)."""
    j = i + 1
    while j < len(s):
        if s[j] == "{":
            j = group_end(s, j)
            continue
        if s[j] == "]":
            return j + 1
        j += 1
    raise Unsupported("unbalanced '[' at offset %d" % i)


def skip_spaces(s, i):
    while i < len(s) and s[i] in " \t":
        i += 1
    return i


def line_no(s, i):
    return s.count("\n", 0, i) + 1


# ---------------------------------------------------------------- markup

def remove_conditionals(s, stats, spans):
    """Remove each \\ifdefined\\CLEANPROOF ... \\fi and \\ifdefined\\SHOWREVISIONMARKUP ... \\fi block."""
    pat = re.compile(r"\\if(?:defined|x)?\s*\\(" + "|".join(SWITCHES) + r")(?![A-Za-z@])")
    while True:
        m = pat.search(s)
        if not m:
            return s
        depth = 1
        j = m.end()
        tok = re.compile(r"\\([A-Za-z@]+)")
        while depth:
            t = tok.search(s, j)
            if not t:
                raise Unsupported("no \\fi for the conditional at line %d" % line_no(s, m.start()))
            name = t.group(1)
            if name.startswith("if"):
                depth += 1
            elif name == "fi":
                depth -= 1
            j = t.end()
        check_inside(s, m.start(), j, spans, "a \\%s conditional" % m.group(1), conditional=True)
        s = s[:m.start()] + SENT * (j - m.start()) + s[j:]
        stats["switch conditionals removed"] += 1


def remove_definitions(s, stats, spans):
    """Remove the definitions of the markup macros and every \\let of them."""
    names = "|".join(sorted(MARKUP, key=len, reverse=True))
    defcmd = re.compile(r"\\(?:DeclareRobustCommand|newcommand|renewcommand|providecommand)\*?\s*"
                        r"(?:\{\s*\\(" + names + r")\s*\}|\\(" + names + r")(?![A-Za-z@]))")
    tex_def = re.compile(r"\\(?:def|gdef|edef|xdef)\s*\\(" + names + r")(?![A-Za-z@])")
    let = re.compile(r"\\let\s*\\(" + names + r")(?![A-Za-z@])\s*=?\s*(?:\\[A-Za-z@]+|\\.|[^\\\s\x01\x02])")
    for kind, pat in (("definitions removed", defcmd), ("definitions removed", tex_def)):
        while True:
            m = pat.search(s)
            if not m:
                break
            j = skip_spaces(s, m.end())
            if pat is defcmd:
                while j < len(s) and s[j] == "[":
                    j = skip_spaces(s, bracket_end(s, j))
            else:
                while j < len(s) and s[j] != "{":
                    j += 1
            j = group_end(s, skip_spaces(s, j))
            check_inside(s, m.start(), j, spans, "the definition of \\%s" % next(g for g in m.groups() if g))
            s = s[:m.start()] + SENT * (j - m.start()) + s[j:]
            stats[kind] += 1
    while True:
        m = let.search(s)
        if not m:
            break
        s = s[:m.start()] + SENT * (m.end() - m.start()) + s[m.end():]
        stats["\\let of a markup macro removed"] += 1
    # Wrappers that held only markup and are now empty.
    for pat in (r"\\pdfstringdefDisableCommands\s*\{" + SENT + r"*\}",
                r"\\AddToHook\s*\{[^{}]*\}\s*\{" + SENT + r"*\}",
                r"\\makeatletter" + SENT + r"*\\makeatother"):
        s = re.sub(pat, lambda mm: SENT * len(mm.group(0)), s)
    return s


def remove_calls(s, stats, spans):
    """Unwrap the wrappers and delete the tags and color calls, everywhere after the definitions."""
    call = re.compile(r"\\(" + "|".join(sorted(WRAPPERS + tuple(TAGS), key=len, reverse=True)) + r")(?![A-Za-z@])")
    pos = 0
    while True:
        m = call.search(s, pos)
        if not m:
            return s
        name = m.group(1)
        run = 0
        while m.start() - run - 1 >= 0 and s[m.start() - run - 1] == "\\":
            run += 1
        if run % 2:
            pos = m.end()  # the backslash is the second half of \\, so this is text, not a call
            continue
        if name in WRAPPERS:
            k = skip_spaces(s, m.end())
            if k >= len(s) or s[k] != "{":
                raise Unsupported("\\%s without a braced argument at line %d" % (name, line_no(s, m.start())))
            e = group_end(s, k)
            check_inside(s, k, e, spans, "the argument of \\%s" % name)
            s = s[:m.start()] + SENT * (k + 1 - m.start()) + s[k + 1:e - 1] + SENT + s[e:]
            stats["\\" + name + " unwrapped"] += 1
            pos = m.start()
            continue
        nargs = TAGS[name]
        j = m.end()
        if nargs == 0:
            j = skip_spaces(s, j)
            if j < len(s) and s[j] == "\n":
                nxt = s.find("\n", j + 1)
                following = s[j + 1:] if nxt < 0 else s[j + 1:nxt]
                if following.strip(" \t" + SENT):
                    j = skip_spaces(s, j + 1)  # TeX ignores the line end after a control word
        else:
            for _ in range(nargs):
                k = skip_spaces(s, j)
                if k >= len(s) or s[k] != "{":
                    raise Unsupported("\\%s without %d braced arguments at line %d" % (name, nargs, line_no(s, m.start())))
                j = group_end(s, k)
            check_inside(s, m.start(), j, spans, "the arguments of \\%s" % name)
        s = s[:m.start()] + SENT * (j - m.start()) + s[j:]
        stats["\\" + name + " deleted"] += 1
        pos = m.start()


def clean_lines(s, stats):
    """Drop lines that held only removed markup (never leaving a new blank line); then remove the marks,
    keeping a space where a control word would otherwise run into a following letter."""
    keep = []
    for line in s.split("\n"):
        if SENT in line and not line.replace(SENT, "").strip(" \t"):
            stats["lines that held only markup, dropped"] += 1
            continue
        keep.append(line)
    s = "\n".join(keep)

    def joint(m):
        before = s[max(0, m.start() - 80):m.start()]
        after = s[m.end():m.end() + 1]
        if re.search(r"\\[A-Za-z@]+$", before) and after[:1].isalpha():
            stats["spaces kept after a control word"] += 1
            return " "
        return ""

    return re.sub(SENT + "+", joint, s)


def strip(text):
    """Return (output, removal counts, literal-span counts) for a source with '\\n' line ends."""
    for ch, what in ((SENT, "a NUL character"), (PH_OPEN, "a U+0001 character"), (PH_CLOSE, "a U+0002 character")):
        if ch in text:
            raise Unsupported("the input holds " + what)
    stats, lit = Counter(), Counter()
    spans = find_literals(text)
    s = strip_comments(mask(text, spans), stats)
    b = s.find("\\begin{document}")
    b = 0 if b < 0 else b  # a fragment (an input file) has no preamble
    pre, body = s[:b], s[b:]
    pre = remove_conditionals(pre, stats, spans)
    pre = remove_definitions(pre, stats, spans)
    s = remove_calls(pre + body, stats, spans)
    s = clean_lines(s, stats)
    return unmask(s, spans, lit), stats, lit


# ---------------------------------------------------------------- guard

def guard(s):
    """Check the output. Literal spans are read too: what they hold still prints."""
    hits = []
    exempt_spans = []
    exempt_counts = Counter()
    for label, pat in EXCEPTIONS.items():
        for m in pat.finditer(s):
            exempt_spans.append((m.start(), m.end(), label))
    left = Counter()
    strip_comments(mask(s, find_literals(s)), left)
    if left["comments with text"]:
        hits.append(("comment", 0, "%d comment(s) with text left" % left["comments with text"]))
    for m in MARKUP_RE.finditer(s):
        hits.append(("markup", line_no(s, m.start()), m.group(0)))
    for m in STEMS.finditer(s):
        lab = next((x[2] for x in exempt_spans if x[0] <= m.start() < x[1]), None)
        if lab:
            exempt_counts[lab] += 1
        else:
            w = re.search(r"[A-Za-z@\\-]*$", s[max(0, m.start() - 30):m.start()]).group(0)
            w += re.match(r"[A-Za-z-]*", s[m.start():]).group(0)
            hits.append(("stem", line_no(s, m.start()), w))
    for p in PHRASES:
        for m in re.finditer(r"(?i)" + r"\s+".join(map(re.escape, p.split(" "))), s):
            hits.append(("phrase", line_no(s, m.start()), p))
    hits.sort(key=lambda h: (h[1], h[0]))
    return hits, exempt_counts


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--report")
    a = ap.parse_args()
    raw = Path(a.src).read_bytes().decode("utf-8")
    nl = "\r\n" if "\r\n" in raw else "\n"
    text = raw.replace("\r\n", "\n")
    try:
        text, stats, lit = strip(text)
        hits, exempt = guard(text)
    except Unsupported as e:
        print("UNSUPPORTED: %s; nothing written" % e, file=sys.stderr)
        return 2
    Path(a.dst).write_bytes(text.replace("\n", nl).encode("utf-8"))
    kinds = Counter(h[0] for h in hits)
    lines = ["strip_markup: %s -> %s" % (a.src, a.dst), "", "Removed:"]
    lines += ["  %s: %d" % (k, v) for k, v in sorted(stats.items())]
    lines += ["", "Literal spans (kept exactly; the guard reads them):"]
    lines += ["  %s: %d" % (k, v) for k, v in sorted(lit.items())] or ["  none"]
    lines += ["", "Guard (output file line numbers):",
              "  comments with text left: %d" % kinds["comment"],
              "  markup macro names left: %d" % kinds["markup"],
              "  covered stems outside the fixed exceptions: %d" % kinds["stem"],
              "  covered phrases: %d" % kinds["phrase"]]
    lines += ["  exempt (%s): %d" % (k, v) for k, v in sorted(exempt.items())]
    lines += ["  %s L%d: %s" % h for h in hits]
    status = "CLEAN" if not hits else "FAIL"
    lines += ["", "RESULT: %s" % status]
    report = "\n".join(lines) + "\n"
    if a.report:
        Path(a.report).write_text(report, encoding="utf-8", newline="\n")
    sys.stdout.write(report)
    return 0 if not hits else 1


if __name__ == "__main__":
    sys.exit(main())
