"""Write reference_transition_data.json: TransitionData records (roadmap M1.4) of small examples.

Run from the repository root:  python matlab/tests/make_reference_transition_data.py
The MATLAB struct of ddma.transition_data built from the same arrays must hold the same fields,
and ddma.transitions_to_data the same (Z, Y) (run_transition_data_tests.m).
"""

import json
from pathlib import Path

import numpy as np

from ddma import TransitionData


def reference() -> dict:
    """The examples: exact states with noisy outputs, a static map, output-only data."""
    k = np.arange(6.0)
    X = np.stack([np.sin(k), np.cos(2 * k)], axis=1)
    U = (0.1 * k - 0.2)[:, None]
    Xn = np.stack([0.9 * X[:, 0] + 0.1 * X[:, 1], 0.8 * X[:, 1] + 0.3 * U[:, 0]], axis=1)
    v = 0.01 * np.sin(5 * k)[:, None]
    noisy = TransitionData(X, U, Xn, outputs=X[:, :1] + v, successor_outputs=Xn[:, :1] - v)
    Z, Y = noisy.regression(lambda X, U: 0.5 * X)  # g(x, u) = 0.5 x
    static = TransitionData(np.zeros((4, 0)), k[:4, None], (k[:4] ** 2)[:, None])
    only = TransitionData(
        None, U, None, outputs=noisy.outputs, successor_outputs=noisy.successor_outputs
    )
    return {
        "noisy": noisy.to_dict(),
        "regression_half_x": {"Z": Z.tolist(), "Y": Y.tolist()},
        "static": static.to_dict(),
        "output_only": only.to_dict(),
    }


if __name__ == "__main__":
    out = Path(__file__).with_name("reference_transition_data.json")
    out.write_text(json.dumps(reference(), indent=1) + "\n")
    print(f"wrote {out}")
