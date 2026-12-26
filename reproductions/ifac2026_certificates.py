"""The invariant sets of the two IFAC 2026 papers, read as certificates.

Sources: A. Makdesi, M. Zamani, "Data-driven synthesis of controlled invariant sets for monotone
systems" [makdesi2026synthesis], Sec. 6.1; A. Makdesi, M. Zamani, S. Jafarpour, "Data-driven
controlled invariance via monotone embeddings" [makdesi2026embeddings], Secs. 7.1 and 7.2.

The runs are those of ``ifac2026_acc_invariant.py``, ``ifac_embeddings_lv.py`` and
``ifac_embeddings_chain.py``; their numbers do not change.

- Monotone paper: the published 61 points with their inputs. The check does not use how they
  were found. It takes every monotone system that agrees with the 1,000 transitions
  [makdesi2024datadriven, Thm. 1] and does the corner test of [saoud2023characterization],
  Prop. 6. So this is a second proof of the published set, for the W = [-0.01, 0.01] of the
  published run. It is not a statement about the leader force of the paper (see
  ``ifac2026_acc_invariant.py``).
- Embedding paper: each box with the bound of its next box from the paper's own cones
  (Props. 1 to 3). A new reading of the result, no second proof.

Run:  python reproductions/ifac2026_certificates.py
"""

import ifac2026_acc_invariant as acc
import ifac_embeddings_chain as chain
import ifac_embeddings_lv as lv
import numpy as np
from common import Timer, save

from ddma.core import CertificateNotProven
from ddma.methods.monotone_invariants import box_envelope_certificate, envelope_certificate


def largest_disturbance(check, start, stop, steps=24):
    """The largest w for which ``check(w)`` proves the same set, by halving; ``check`` holds at
    ``start`` and not at ``stop``."""
    for _ in range(steps):
        mid = 0.5 * (start + stop)
        try:
            check(mid)
            start = mid
        except CertificateNotProven:
            stop = mid
    return start


def main():
    X, U, _, Xn = acc.published_data()
    env = acc.envelope(X, U, Xn, -0.01, 0.01)

    def check(w):
        return envelope_certificate(env, X, Xn, U, -w, w, x_hi=acc.SAFE_HI)

    with Timer() as t:
        c = check(0.01)
    print(f"Monotone paper, Sec. 6.1: {env.n_corners} corners, all pass the independent check with "
          f"every input allowed there ({t.dt:.2f}s)")  # fmt: skip
    print(f"  least room at a corner: {c.slacks['decrease']:.4f} (state units: m/s, m)")
    w = largest_disturbance(check, 0.01, 0.1)
    print(f"  the same set and inputs pass up to W = [-{w:.4f}, {w:.4f}]; the run used 0.01")

    out = {"corners": env.n_corners, "room": c.slacks["decrease"], "w": w}
    eye = np.eye(chain.N)
    for name, mod, (lo, hi, b) in (
        ("Sec. 7.1, two species", lv, lv.jacobian_bounds()),
        ("Sec. 7.2, chain of ten", chain, (*chain.jacobian_bounds(), eye)),
    ):
        X, U, Xn = mod.published_data()
        env = mod.envelope(X, U, Xn)
        c = box_envelope_certificate(env, X, Xn, U, lo, hi, b, b)
        print(f"Embedding paper, {name}: {env.n_boxes} boxes, each keeps itself; least room "
              f"{c.slacks['decrease']:.5f}")  # fmt: skip
        out[name] = {"boxes": env.n_boxes, "room": c.slacks["decrease"]}
    save("ifac2026_certificates", out)


if __name__ == "__main__":
    main()
