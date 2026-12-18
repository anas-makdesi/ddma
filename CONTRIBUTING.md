# Contributing to ddma

## Set up and check

```bash
pip install -e ".[dev]"    # builds the C++ kernel; needs a C++17 compiler
ruff check .               # lint (configuration in pyproject.toml)
ruff format .              # format; CI fails on unformatted code (ruff format --check .)
pytest -q                  # whole Python test suite (CI: in parallel, see below)
```

The ruff version is pinned in `pyproject.toml` so that everyone formats the same way.
To run the tests in parallel as CI does (about 4 minutes on 4 cores):
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE pytest -q -n auto --dist loadscope`.

CI (`.github/workflows/ci.yml`) runs these once per pull request (a newer push cancels the
older run), on `main` and nightly, together with the examples, the documentation build, the
MATLAB tests under Octave and the reported numbers (`python reproductions/check_numbers.py`;
all reproductions nightly). A pull request that changes only documentation text tests on one
Python version; one that the site cannot see (tests, reproductions) skips the documentation
build (`.github/scripts/ci_changes.py`). The job `ci-ok` passes only when every other job
passed or was skipped on purpose. The outside-tool workflows run when their code changes and
nightly. [How it's tested](docs/guides/testing.md) says what the tests cover.

## Rules

1. **Pull requests only.** Work on a branch and open a pull request; nothing is pushed to
   `main` directly. Anas Makdesi reviews and merges.
2. **Tests and CI.** Every pull request comes with tests for what it changes and passes CI.
   A test is never skipped or disabled to get a green run.
3. **Docstrings.** Every public function, class and method has a docstring (the API
   reference is generated from them; `tests/test_docs.py` enforces it for Python). Public
   MATLAB functions have a help block.
4. **Sources.** Every mathematical claim or method cites its source in the docstring or the
   documentation, down to the theorem, proposition or section where possible: one of the
   papers behind ddma, the thesis, or any other published work. Give the full reference by
   adding it to [`docs/references.bib`](docs/references.bib) and citing its key. Anything
   without a published source is marked clearly as **new and unproven**.
5. **Notation.** Use the same symbols and names in code, documentation and papers. The
   table "Notation and code" in [Concepts](docs/getting-started/concepts.md) is the
   reference: extend it when a new symbol is introduced instead of inventing a second name.
6. **Python and MATLAB agree.** A feature present in both languages gives the same results
   in both ([parity](docs/guides/parity.md)); CI checks it.
7. **User-visible changes** get an entry in [`docs/CHANGELOG.md`](docs/CHANGELOG.md).
8. **Roadmap status.** A pull request for a roadmap item (its identifier, such as `M1.2`, is
   in the title) updates that item's row in the Status column of
   [`docs/ROADMAP.md`](docs/ROADMAP.md): *in progress* with its link while open, *done* with
   its link before it merges.
9. **Method pages state their status.** Every page in [`docs/methods/`](docs/methods/) has a
   `## Status` section with two lines: `- MATLAB: ...` (ported, partly ported, `planned (...)`
   or `Python only because ...`) and `- Comparison: ...` (`registered (...)` with the entry
   names in backticks, `planned (...)` or `not comparable because ...`).
   `tests/test_method_pages_status.py` fails when a line is missing or names an entry the
   comparison harness does not have; `python tests/test_method_pages_status.py` prints the
   inventory.

## Theory register and what stays private

Every result the code relies on has an ID (`R-0001`, ...) in the
[theory register](docs/theory/index.md), one page per result with its status: *published*
(with its source), *new, reviewed* or *new, unproven*. Add a result when code first needs it,
using the [page template](docs/theory/template.md), and cite its ID in the docstring or the
guarantee's note.

New, unpublished results and methods are possible papers. Their statements and proofs stay in
private notes, and their code in the private repository `ddma-private`, until the paper is
accepted; public ddma names them only by ID with the label **new, unproven** (or
**new, reviewed** once the proof has been checked by an independent review). When the paper
is accepted, the code, its reproduction and its theory pages move here under the same IDs.

## Bibliography

`docs/references.bib` holds one BibTeX entry per source. Keys have the form
`<firstauthor><year><firstword>` (for example `makdesi2024datadriven`); add a DOI, arXiv or
HAL identifier whenever one exists. `tests/test_bibliography.py` checks that keys are unique
and that the required fields are present.
