"""Count the five required stems in the two approved sets of Python string literals."""

import ast
from pathlib import Path
import tokenize

ARTICLE = Path("__R1_MANUSCRIPT_ROOT__/manuscript/journal/article")
FOLDERS = (
    ARTICLE / "schematics/chest_radiograph_schematic",
    ARTICLE / "schematics/outside_radiograph",
)
STEMS = ("revis", "review", "rebuttal", "referee", "resubmi")


def count_literals():
    counts = dict.fromkeys(STEMS, 0)
    for folder in FOLDERS:
        if folder.resolve(strict=True) != folder or not folder.is_dir():
            raise ValueError("schematic folder does not match the approved path")
        sources = sorted(folder.glob("*.py"))
        for source in sources:
            if source.suffix.lower() != ".py" or source.resolve(strict=True) != source or not source.is_file():
                raise ValueError("unexpected Python source")
            with tokenize.open(source) as stream:
                tree = ast.parse(stream.read())
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    value = node.value.casefold()
                    for stem in STEMS:
                        counts[stem] += value.count(stem)
    return counts


if __name__ == "__main__":
    try:
        totals = count_literals()
    except (OSError, SyntaxError, UnicodeError, ValueError):
        raise SystemExit(1) from None
    for stem in STEMS:
        print(stem, totals[stem])
