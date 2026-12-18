"""Every method page states its MATLAB status and its comparison-harness status.

Each page in ``docs/methods/`` (except ``index.md``) has a ``## Status`` section with two
lines, so that no method lands with either step silently left out:

- ``- MATLAB: ported ...``, ``- MATLAB: partly ported ...``,
  ``- MATLAB: planned (...)`` or ``- MATLAB: Python only because ...``;
- ``- Comparison: registered (`<entry>`, ...)``, ``- Comparison: planned (...)`` or
  ``- Comparison: not comparable because ...``.

Every entry named on a ``registered`` line must be a method of the comparison harness
(:func:`ddma.comparison.methods`). Run ``python tests/test_method_pages_status.py`` to print
the inventory (one row per page, then the harness entries no page names), e.g. for a retro.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

METHODS_DIR = Path(__file__).resolve().parents[1] / "docs" / "methods"

MATLAB_FORMS = ("ported", "partly ported", "planned (", "Python only because ")
COMPARISON_FORMS = ("registered (", "planned (", "not comparable because ")

_LINE = re.compile(r"^- (MATLAB|Comparison): (.+)$", re.MULTILINE)
_ENTRY = re.compile(r"`([^`]+)`")


@dataclass
class PageStatus:
    """The two status lines of one method page (``None`` where a line is missing)."""

    page: str
    matlab: str | None
    comparison: str | None
    matlab_count: int
    comparison_count: int

    @property
    def registered(self) -> list[str]:
        """Harness entries named on a ``registered`` comparison line (inside its first
        parentheses), in order."""
        if not self.comparison or not self.comparison.startswith("registered ("):
            return []
        inner = self.comparison[len("registered (") :].split(")", 1)[0]
        return _ENTRY.findall(inner)


def method_pages() -> list[Path]:
    """Every method page of the docs, ``index.md`` left out."""
    return sorted(p for p in METHODS_DIR.glob("*.md") if p.name != "index.md")


def read_status(path: Path) -> PageStatus:
    """The status lines of the method page at ``path``."""
    found: dict[str, list[str]] = {"MATLAB": [], "Comparison": []}
    for kind, value in _LINE.findall(path.read_text(encoding="utf-8")):
        found[kind].append(value.strip())
    return PageStatus(
        page=path.stem,
        matlab=found["MATLAB"][0] if found["MATLAB"] else None,
        comparison=found["Comparison"][0] if found["Comparison"] else None,
        matlab_count=len(found["MATLAB"]),
        comparison_count=len(found["Comparison"]),
    )


def _short(value: str | None, words: int = 3) -> str:
    if value is None:
        return "MISSING"
    head = value.split("(", 1)[0].split(":", 1)[0].split(";", 1)[0].strip()
    return " ".join(head.split()[:words])


def inventory() -> str:
    """A Markdown table of every page's MATLAB and comparison status, then the harness
    entries that no page names and the totals."""
    from ddma.comparison import methods

    statuses = [read_status(p) for p in method_pages()]
    rows = ["| page | MATLAB | comparison | entries |", "|---|---|---|---|"]
    named: set[str] = set()
    for s in statuses:
        named.update(s.registered)
        rows.append(
            f"| {s.page} | {_short(s.matlab)} | {_short(s.comparison)} | {len(s.registered)} |"
        )
    unnamed = sorted({m.name for m in methods()} - named)
    count = lambda field, prefix: sum(  # noqa: E731
        1 for s in statuses if (getattr(s, field) or "").startswith(prefix)
    )
    rows += [
        "",
        f"{len(statuses)} pages. MATLAB: {count('matlab', 'ported')} ported, "
        f"{count('matlab', 'partly ported')} partly, {count('matlab', 'planned')} planned, "
        f"{count('matlab', 'Python only')} Python only by choice. Comparison: "
        f"{count('comparison', 'registered')} registered, "
        f"{count('comparison', 'planned')} planned, "
        f"{count('comparison', 'not comparable')} not comparable.",
        "",
        f"Harness entries named on no method page ({len(unnamed)}): " + ", ".join(unnamed),
    ]
    return "\n".join(rows)


PAGES = method_pages()


def test_there_are_method_pages():
    assert len(PAGES) >= 30


@pytest.mark.parametrize("path", PAGES, ids=[p.stem for p in PAGES])
def test_page_states_matlab_status(path):
    s = read_status(path)
    assert s.matlab_count == 1, (
        f"{path.name}: needs exactly one line '- MATLAB: ...' in its '## Status' section "
        f"(found {s.matlab_count}); forms: {MATLAB_FORMS}"
    )
    assert s.matlab.startswith(MATLAB_FORMS), f"{path.name}: MATLAB line {s.matlab!r}"
    if s.matlab.startswith("Python only because "):
        assert len(s.matlab) > len("Python only because ") + 5, f"{path.name}: give the reason"


@pytest.mark.parametrize("path", PAGES, ids=[p.stem for p in PAGES])
def test_page_states_comparison_status(path):
    s = read_status(path)
    assert s.comparison_count == 1, (
        f"{path.name}: needs exactly one line '- Comparison: ...' in its '## Status' section "
        f"(found {s.comparison_count}); forms: {COMPARISON_FORMS}"
    )
    assert s.comparison.startswith(COMPARISON_FORMS), (
        f"{path.name}: Comparison line {s.comparison!r}"
    )
    if s.comparison.startswith("registered ("):
        assert s.registered, f"{path.name}: name the entries, in backticks, inside (...)"
    if s.comparison.startswith("not comparable because "):
        assert len(s.comparison) > len("not comparable because ") + 5, (
            f"{path.name}: give the reason"
        )


@pytest.mark.parametrize("path", PAGES, ids=[p.stem for p in PAGES])
def test_registered_entries_exist(path):
    from ddma.comparison import methods

    known = {m.name for m in methods()}
    missing = [e for e in read_status(path).registered if e not in known]
    assert not missing, f"{path.name}: not in the comparison harness: {missing}"


def test_status_lines_sit_in_a_status_section():
    for path in PAGES:
        text = path.read_text(encoding="utf-8")
        assert "\n## Status\n" in text, f"{path.name}: no '## Status' section"
        section = text.split("\n## Status\n", 1)[1].split("\n## ", 1)[0]
        assert "- MATLAB: " in section and "- Comparison: " in section, path.name


def test_inventory_prints():
    table = inventory()
    assert table.count("\n| ") == len(PAGES)
    assert "MISSING" not in table


def test_reader_catches_a_page_without_lines(tmp_path):
    page = tmp_path / "new_method.md"
    page.write_text("# A new method\n\n## System class\n", encoding="utf-8")
    s = read_status(page)
    assert (s.matlab, s.comparison) == (None, None)
    page.write_text(
        "# A\n\n## Status\n\n- MATLAB: ported.\n"
        "- Comparison: registered (`a.b`, `c.d`); a CT entry is planned (`e.f`).\n",
        encoding="utf-8",
    )
    assert read_status(page).registered == ["a.b", "c.d"]


if __name__ == "__main__":  # pragma: no cover
    print(inventory())
    sys.exit(0)
