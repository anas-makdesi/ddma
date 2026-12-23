# Soudjani et al. 2015: dynamic Bayesian networks

**Source:** `soudjani2015dynamic` (CONCUR 2015; read as arXiv:1507.00509v1); journal version `soudjani2017dynamic` (Acta Informatica 2017, not opened: the
site of its open copy is blocked for us). **Code:** {mod}`ddma.methods.bayesian_network`; tests `tests/test_bayesian_network.py`; reproduction
`reproductions/concur2015_soudjani.py`. **Theory:** [R-0144](../theory/R-0144.md), item 8.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (the harness has no task yet whose answer is a probability).

## System class

$x_j^+ = f_j(x) + \sigma_j \varsigma_j$ without inputs, with independent standard normal noise and bounds on the partial derivatives of $f$ on a box. The question
is the probability to stay in the box for $N$ steps.

## Idea

Take one point in each cell and store one table per coordinate: the probability of each slice, given only the coordinates that $f_j$ depends on. That is a small
dynamic Bayesian network. The error is bounded by $N \sum_i O_i \delta_i$, where $\delta_i$ is the width of the slices and $O_i$ measures how strongly other coordinates depend on $x_i$. It grows
with the number of dependencies, not exponentially with the dimension.

```python
import numpy as np
from ddma.methods.bayesian_network import slices_needed

chain = np.eye(4) + np.eye(4, k=-1)  # each coordinate depends on itself and the one before
slices_needed(chain, sigma=[0.2] * 4, widths=[2] * 4, horizon=10, error=0.2)  # about 8,500 each
```

## What ddma found when checking the source

- The theorem is right. With the centres of the cells as points the error is half as large (R-0144, item 8).
- The bound is safe but loose. For a system with two coordinates and 61 slices in each it is 0.40, the largest error seen 0.0001. The
  [interval model per coordinate](mathiesen2025scalable.md) on the same grid leaves a gap of 0.055, and it covers inputs and other goals.

## Reproduction

`reproductions/concur2015_soudjani.py` regenerates all of Table 1 (slices, stored numbers and operations for 1 to 8 coordinates). It differs in one entry by one unit in the last printed digit
(4.7e28 for 4.8e28). The paper computes no probabilities.

## Complexity

With $m$ slices and at most $d$ coordinates that a coordinate depends on: $n\,m^{d + 1}$ stored numbers instead of $m^{2n}$. The solver still needs a value for each of the $m^n$ cells.

## When to use it

To know before any computation how fine a grid suffices, or to compare. For bounds use [the interval model per coordinate](mathiesen2025scalable.md).
