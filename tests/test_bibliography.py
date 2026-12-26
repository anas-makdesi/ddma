"""docs/references.bib is well formed: unique keys, required fields, and the citation
printed in the README is one of its entries."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BIB = ROOT / "docs" / "references.bib"

# fields BibTeX requires for each entry type used here
REQUIRED = {
    "techreport": {"author", "title", "institution", "year"},
    "article": {"author", "title", "journal", "year"},
    "inproceedings": {"author", "title", "booktitle", "year"},
    "incollection": {"author", "title", "booktitle", "publisher", "year"},
    "phdthesis": {"author", "title", "school", "year"},
    "mastersthesis": {"author", "title", "school", "year"},
    "book": {"author", "title", "publisher", "year"},
    "misc": {"author", "title", "year"},
    "unpublished": {"author", "title", "note"},
}


def parse_bib(text):
    """Return ``[(type, key, fields)]`` for the entries of a BibTeX file.

    Enough for files written one field per line as ``name = {value},``; comment lines
    start with ``%``.
    """
    text = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("%"))
    entries = []
    for block in re.split(r"\n(?=@)", text):
        head = re.match(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", block)
        if not head:
            continue
        fields = dict(re.findall(r"^\s*(\w+)\s*=\s*\{(.*)\},?\s*$", block, flags=re.M))
        entries.append((head.group(1).lower(), head.group(2), fields))
    return entries


ENTRIES = parse_bib(BIB.read_text(encoding="utf-8")) if BIB.exists() else []


def test_file_has_entries():
    assert len(ENTRIES) >= 6
    assert BIB.read_text(encoding="utf-8").count("\n@") == len(ENTRIES)  # nothing skipped


def test_braces_are_closed():
    """A merge easily drops the closing brace of the entry before the new one."""
    text = BIB.read_text(encoding="utf-8")
    text = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("%"))
    blocks = re.split(r"\n(?=@)", text)
    assert not [b.split(",")[0] for b in blocks if b.count("{") != b.count("}")]


def test_keys_unique():
    keys = [key for _, key, _ in ENTRIES]
    assert len(keys) == len(set(keys))


@pytest.mark.parametrize("kind, key, fields", ENTRIES, ids=[key for _, key, _ in ENTRIES])
def test_required_fields(kind, key, fields):
    assert kind in REQUIRED, f"{key}: add the entry type @{kind} to REQUIRED"
    missing = REQUIRED[kind] - {name.lower() for name in fields}
    assert not missing, f"{key}: missing {sorted(missing)}"
    assert all(value.strip() for value in fields.values()), f"{key}: empty field"


def test_readme_citations_are_in_the_bibliography():
    keys = {key for _, key, _ in ENTRIES}
    for doc in ("README.md", "docs/about/citing.md"):
        for _, key, _ in parse_bib((ROOT / doc).read_text(encoding="utf-8")):
            assert key in keys, f"{doc} cites {key}, which is not in docs/references.bib"
