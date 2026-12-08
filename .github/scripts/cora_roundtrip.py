"""CORA through ddma's file protocol on GitHub Actions, where MATLAB is licensed only
inside matlab-actions/run-command (not for matlab-batch called from Python).

    python .github/scripts/cora_roundtrip.py prepare DIR   # write the requests
    (run-command: ddma_cora_cli on every DIR/*.in.json)
    python .github/scripts/cora_roundtrip.py check DIR     # read the answers, check

The same CORAOracle calls run in both steps; a recording session writes each request in
``prepare`` and a replaying session reads the answer in ``check``, so the requests are
exactly the ones ddma sends and the answers go through ddma's parser. Checks: the linear
case contains the exact box, the bicycle boxes and zonotopes contain sampled flows, and the
ARCH-COMP23 Laub-Loomis widths (reproductions/archcomp2023_laub_loomis.py) are within a factor 2 of
Table 4.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from ddma.reach_tools import CORAOracle, VectorFieldExpression, oracle_from_system
from ddma.reach_tools.cora import _BatchSession

ROOT = Path(__file__).resolve().parents[2]


class Recorder:
    def __init__(self, folder: Path, mode: str):
        self.folder, self.mode, self.i = folder, mode, 0

    def box_images(self, name, fun, n, m, lo, hi, ulo, uhi, tau, options):
        self.i += 1
        stem = self.folder / f"r{self.i:03d}"
        req = _BatchSession.request(name, fun, n, m, lo, hi, ulo, uhi, tau, options)
        if self.mode == "prepare":
            Path(f"{stem}.in.json").write_text(json.dumps(req))
            k = len(lo)
            out = (np.zeros((k, n)), np.zeros((k, n)), np.ones(k, bool), "")
            if "ddma_set_order" in options:  # dummy sets (the answers come in check)
                out += ([[{"c": [0.0] * n, "G": []}] for _ in range(k)],)
            return out
        if json.loads(Path(f"{stem}.in.json").read_text()) != json.loads(json.dumps(req)):
            raise SystemExit(f"request {stem} changed between prepare and check")
        out = json.loads(Path(f"{stem}.out.json").read_text())
        print(f"{stem.name}: CORA {out.get('version')}, msg {out.get('msg')!r}")
        return _BatchSession.parse(out, len(lo), n)


def main(mode: str, folder: str) -> int:
    d = Path(folder)
    d.mkdir(parents=True, exist_ok=True)
    rec = Recorder(d, mode)
    bad = 0

    # 1. x' = -x + u: exact box e^-tau [lo, hi] + (1 - e^-tau) u
    lin = VectorFieldExpression(("-x1 + u1",), n_u=1)
    o = CORAOracle(lin, 0.5, session=rec)
    lo, u = np.array([[0.0], [1.0]]), np.array([[1.0], [-1.0]])
    ylo, yhi = o.box_image(lo, lo + 0.5, u)
    if mode == "check":
        a = np.exp(-0.5)
        elo, ehi = a * lo + (1 - a) * u, a * (lo + 0.5) + (1 - a) * u
        ok = o.failures == 0 and np.all(ylo <= elo + 1e-9) and np.all(yhi >= ehi - 1e-9)
        ok = ok and np.allclose(ylo, elo, atol=1e-3) and np.allclose(yhi, ehi, atol=1e-3)
        print("linear:", ylo.ravel(), yhi.ravel(), "exact", elo.ravel(), ehi.ravel(), ok)
        bad += not ok

    # 2. bicycle (vehicle maze entries), two cells
    from ddma.benchmarks import get, vehicle_maze

    o = oracle_from_system(get("vehicle_reach_course").system, "cora", 0.3, session=rec)
    lo = np.array([[1.0, 1.0, 0.0], [2.0, 0.5, -1.0]])
    hi = lo + np.array([0.3, 0.3, 0.2])
    u = np.array([[0.9, 0.45], [-0.45, -0.9]])
    ylo, yhi = o.box_image(lo, hi, u)
    if mode == "check":
        rng = np.random.default_rng(1)
        ok = o.failures == 0
        for k in range(2):
            x = lo[k] + (hi[k] - lo[k]) * rng.random((500, 3))
            y = vehicle_maze.flow(x, u[k], 0.3)
            ok = ok and np.all(y >= ylo[k] - 1e-9) and np.all(y <= yhi[k] + 1e-9)
        ok = ok and bool(np.all(yhi - ylo < 1.0))
        print("bicycle widths:", (yhi - ylo).round(4).tolist(), ok)
        bad += not ok

    # 2b. the same cells with the zonotopes (set_image): sampled flows lie in a zonotope
    o = oracle_from_system(
        get("vehicle_reach_course").system, "cora", 0.3, session=rec, set_order=5
    )
    zlo, zhi, sets = o.set_image(lo, hi, u)
    if mode == "check":
        rng = np.random.default_rng(2)
        ok = o.failures == 0
        for k in range(2):
            ok = ok and bool(sets[k]) and all(Z.n_generators <= 15 for Z in sets[k])
            x = lo[k] + (hi[k] - lo[k]) * rng.random((500, 3))
            y = vehicle_maze.flow(x, u[k], 0.3)
            inside = np.zeros(len(y), bool)
            for Z in sets[k]:
                inside |= Z.contains(y)
            ok = ok and bool(inside.all())
        print("bicycle zonotopes:", [[Z.n_generators for Z in s] for s in sets], ok)
        bad += not ok

    # 3. ARCH-COMP23 Laub-Loomis
    spec = importlib.util.spec_from_file_location(
        "lalo", ROOT / "reproductions" / "archcomp2023_laub_loomis.py"
    )
    lalo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lalo)
    for W in (0.01, 0.05, 0.1):
        o = CORAOracle(lalo.laub_loomis(1.5), lalo.T, options=lalo.cora_options(W), session=rec)
        w, *_ = lalo.width_x4(o, W)
        if mode == "check":
            c = lalo.check("CORA", W, w) if o.failures == 0 else "FAILED"
            print(f"CORA W={W:g}: width {w:.4g} (Table 4: {lalo.TABLE4['CORA'][W]:g}; {c})")
            bad += c == "FAILED" or "OUTSIDE" in c
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
