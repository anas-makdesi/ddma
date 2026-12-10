"""The CI job selection of .github/scripts/ci_changes.py (which jobs a pull request needs)."""

import importlib.util
import json
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "ci_changes.py"
_spec = importlib.util.spec_from_file_location("ci_changes", _PATH)
ci = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ci)


def test_code_change_runs_everything():
    d = ci.decide(["src/ddma/core/system.py", "docs/api/core.md"])
    assert d["code"] == "true" and d["docs"] == "true"
    assert json.loads(d["pythons"]) == ci.PYTHONS


def test_docs_only_change_runs_one_python_and_the_docs():
    d = ci.decide(["docs/methods/foo.md", "docs/references.bib", "CHANGELOG.md"])
    assert d["code"] == "false" and d["docs"] == "true"
    assert json.loads(d["pythons"]) == ci.ONE_PYTHON


def test_tests_only_change_skips_the_docs():
    d = ci.decide(["tests/test_x.py", "reproductions/foo.py", ".github/scripts/a.py"])
    assert d["code"] == "true" and d["docs"] == "false"


def test_files_the_site_reads_build_the_docs():
    for f in [
        "matlab/+ddma/fit.m",
        "examples/scalar_map.py",
        "pyproject.toml",
        ".github/workflows/ci.yml",
    ]:
        assert ci.decide([f])["docs"] == "true", f
    # a Markdown file below the top level is not documentation text
    assert ci.decide(["matlab/README.md"])["code"] == "true"


def test_no_files_runs_everything():
    d = ci.decide([])
    assert d["code"] == "true" and d["docs"] == "true"
