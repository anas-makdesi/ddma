"""CORA's grid-free tubes (ddma.reach_tools.tubes) through ddma's file protocol on GitHub
Actions, where MATLAB is licensed only inside matlab-actions/run-command.

    python .github/scripts/cora_tube_roundtrip.py prepare DIR   # write the requests
    (run-command: ddma_cora_linear_tube on every DIR/t*.in.json)
    python .github/scripts/cora_tube_roundtrip.py check DIR     # replay, run the checks

Both steps run the comparison method ``ddma.reach_tools.cora.tube`` on ddma's ARCH linear
entries with a recording session (``tube_session``): ``prepare`` writes each request and
answers with a placeholder, ``check`` reads CORA's answer to the same request, so the
requests are exactly the ones the method sends and the answers go through ddma's parser and
the harness. The checks are those of reproductions/archcomp_linear_tubes.py, plus a scalar
system with a known range.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

from ddma.core import Box
from ddma.reach_tools.tubes import TubeError, cora_linear_tube, tube_session

ROOT = Path(__file__).resolve().parents[2]


class Recorder:
    def __init__(self, folder: Path, mode: str):
        self.folder, self.mode = folder, mode

    def tube(self, req):
        key = hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()[:16]
        stem = self.folder / f"t{req['n']:04d}_{key}"  # by size: small systems run first
        if self.mode == "prepare":
            Path(f"{stem}.in.json").write_text(json.dumps(req))
            # placeholder answer: one set over [0, T] (results are ignored in prepare)
            z = [0.0] * req["p"]
            return {"ok": True, "t0": [0.0], "t1": [req["T"]], "lo": z, "hi": z}
        f = Path(f"{stem}.out.json")
        if not f.exists():
            print(f"{stem.name}: no answer (CORA did not run it, or did not finish)")
            return {"ok": False, "msg": "no answer from CORA (run did not finish)"}
        out = json.loads(f.read_text())
        print(f"{stem.name}: CORA {out.get('version')}, ok {out.get('ok')}, "
              f"time {out.get('time')}, msg {out.get('msg')!r}")  # fmt: skip
        return out


def main(mode: str, folder: str) -> int:
    if mode not in ("prepare", "check"):
        raise SystemExit("usage: cora_tube_roundtrip.py prepare|check DIR")
    d = Path(folder)
    d.mkdir(parents=True, exist_ok=True)
    rec = Recorder(d, mode)
    spec = importlib.util.spec_from_file_location(
        "tubes_repro", ROOT / "reproductions" / "archcomp_linear_tubes.py"
    )
    repro = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(repro)
    bad = 0
    with tube_session("cora", rec):
        # 1. x' = -x + u from [0, 1], u(t) in [0, 1]: y(t) in [0, 1] for all t, both ends
        #    attained (x0 = 0, u = 0 and x0 = 1, u = 1)
        try:
            tube = cora_linear_tube([[-1.0]], [[1.0]], [[1.0]], Box([0.0], [1.0]),
                                    Box([0.0], [1.0]), 1.0, error=1e-4)  # fmt: skip
        except TubeError as err:
            tube = None
            print("scalar:", err)
        if mode == "check":
            ok = tube is not None
            if ok:
                lo, hi = tube.overall()
                ok = lo[0] <= 1e-9 and hi[0] >= 1 - 1e-9 and lo[0] > -0.01 and hi[0] < 1.01
                print("scalar:", tube.n_sets, "sets, bounds", lo, hi, ok)
            bad += not ok
        # 2. the ARCH linear entries through the comparison method
        runs = repro.run_entries("cora")
    if mode == "check":
        bad += repro.report("cora", runs)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
