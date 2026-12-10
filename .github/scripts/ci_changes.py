"""Which CI jobs a pull request needs, from the files it changes (job "changes" of ci.yml).

Writes ``code``, ``docs`` and ``pythons`` to ``$GITHUB_OUTPUT``:

- ``code``: ``false`` when the pull request only changes documentation text (``docs/`` and
  Markdown files at the top level). Then the Python tests run on one Python version only
  (the tests also read ``docs/``: bibliography, theory register, method pages) and the jobs
  that cannot be affected (other Python versions, no-OpenMP build, reported numbers) are
  skipped.
- ``docs``: ``false`` when the pull request only changes files the site does not read
  (tests, reproductions, benchmark scripts, outside-tool workflows and scripts). Then the
  documentation build is skipped.
- ``pythons``: the Python versions of the test matrix, as JSON.

Anything other than a pull request (push to main, nightly, manual run) runs everything.
Usage: ``python .github/scripts/ci_changes.py`` (reads ``GITHUB_EVENT_NAME``,
``BASE_SHA``, ``HEAD_SHA``); ``--files a b ...`` prints the decision for a list of paths.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

PYTHONS = ["3.10", "3.12", "3.13"]
ONE_PYTHON = ["3.12"]

#: paths the site never reads (prefixes)
NOT_READ_BY_DOCS = (
    "tests/",
    "reproductions/",
    "benchmarks/",
    ".github/scripts/",
    ".github/workflows/outside-tools",
    ".github/workflows/packages.yml",
)


def is_doc_text(path: str) -> bool:
    """True for documentation text: anything under ``docs/`` or a top-level Markdown file."""
    return path.startswith("docs/") or ("/" not in path and path.endswith(".md"))


def decide(files: list[str]) -> dict[str, str]:
    """The outputs for a pull request that changes ``files``."""
    if not files:  # nothing to compare against: run everything
        return {"code": "true", "docs": "true", "pythons": json.dumps(PYTHONS)}
    code = not all(is_doc_text(f) for f in files)
    docs = not all(f.startswith(NOT_READ_BY_DOCS) for f in files)
    return {
        "code": str(code).lower(),
        "docs": str(docs).lower(),
        "pythons": json.dumps(PYTHONS if code else ONE_PYTHON),
    }


def changed_files(base: str, head: str) -> list[str]:
    """Files changed between the merge base of ``base`` and ``head``, and ``head`` (a moved
    file counts with its old and its new path)."""
    out = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", f"{base}...{head}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [line for line in out.splitlines() if line]


def main(argv: list[str]) -> int:
    """Print the decision; on Actions also write it to ``$GITHUB_OUTPUT``."""
    if argv[:1] == ["--files"]:
        result = decide(argv[1:])
    elif os.environ.get("GITHUB_EVENT_NAME") == "pull_request":
        files = changed_files(os.environ["BASE_SHA"], os.environ["HEAD_SHA"])
        print("\n".join(files))
        result = decide(files)
    else:
        result = decide([])
    for k, v in result.items():
        print(f"{k}={v}")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as fh:
            for k, v in result.items():
                fh.write(f"{k}={v}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
