"""Cross-check the stored automata and the game solver with Spot (run in CI, see
.github/workflows/spot-crosscheck.yml). Needs Spot's command-line tools on PATH."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reproductions"))

import hscc2015_coogan_synthesis as m  # noqa: E402

from ddma.core import read_hoa  # noqa: E402
from ddma.synthesis.omega import synthesize_omega  # noqa: E402


def run(*args: str, ok=(0,)) -> str:
    out = subprocess.run(args, capture_output=True, text=True)
    if out.returncode not in ok:
        raise RuntimeError(f"{args[0]} failed: {out.stderr}")
    return out.stdout


def main() -> int:
    print(run("ltl2tgba", "--version").splitlines()[0])
    hoa = m.HOA_PATH
    # 1. language equivalence with the formula (autfilt prints the automaton iff it matches)
    # --equivalent-to reads an automaton file: translate the formula first;
    # autfilt exits 1 when no automaton passes the filter
    with tempfile.TemporaryDirectory() as tmp:
        ref = Path(tmp) / "formula.hoa"
        ref.write_text(run("ltl2tgba", "-H", "-f", m.FORMULA))
        eq = run("autfilt", f"--equivalent-to={ref}", str(hoa), ok=(0, 1))
    if not eq.strip():
        print(f"FAIL: {hoa.name} is not equivalent to {m.FORMULA}")
        return 1
    print(f"ok: {hoa.name} accepts exactly the words of {m.FORMULA}")
    # 2. Spot's deterministic parity automaton gives the same winning cells
    dpa_text = run("ltl2tgba", "-H", "-D", "-P", "-f", m.FORMULA)
    dpa = read_hoa(dpa_text)
    print(f"Spot DPA: {dpa.n_states} states, acceptance {dpa.acceptance}")
    abst = m.abstraction()
    props, inputs = m.propositions(), m.input_labels()
    mine = synthesize_omega(abst, m.traffic_automaton(), props, inputs).winning_cells()
    spot = synthesize_omega(abst, dpa, props, inputs).winning_cells()
    print(f"winning cells: stored automaton {int(mine.sum())}, Spot DPA {int(spot.sum())}")
    if not np.array_equal(mine, spot):
        print("FAIL: winning cells differ")
        return 1
    print("ok: same winning cells")
    return 0


if __name__ == "__main__":
    sys.exit(main())
