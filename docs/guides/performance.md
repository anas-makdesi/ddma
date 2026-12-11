# Speed: threads in the learning kernels and the abstraction

The kernels that learn models from data, and the one that builds the abstraction, run on
several threads (OpenMP) in both Python and MATLAB, because both use the same C++ core
(`cpp/`):

| Kernel | Used by |
|---|---|
| `fit_sigma` (`cpp/ddma_core.hpp`) | monotone maps: `PartitionedSimulatingMap`, `BoundedDerivativeModel` (`two_matrix`, `all_matrix`, `lin_mono`); MATLAB `ddma.fit`, `ddma.bd_fit` |
| `growth_vertices`, `growth_local` (`cpp/ddma_growth.hpp`) | growth cones: `GrowthMap`, `BoundedDerivativeModel` (`growth`, `lin_growth`, `local=`); MATLAB `ddma.growth_map`, `ddma.bd_fit` |
| abstraction (`cpp/ddma_abstraction.hpp`, since v0.11) | `SymbolicAbstraction` (eager, lazy and `refresh`); MATLAB `ddma.methods.data_abstraction`, `ddma.abstraction_refresh`, lazy transitions |

**Results are bit-identical for any number of threads.** The tests check this for 1, 2 and
all threads (`tests/test_threads.py`, `tests/test_abstraction_backends.py`,
`matlab/tests/run_threads_tests.m`, `matlab/tests/run_abstraction_tests.m`).

## Setting the number of threads

Default: the value of `OMP_NUM_THREADS` if it is set, otherwise all cores.

```python
import ddma

ddma.set_num_threads(4)  # 4 threads
ddma.set_num_threads(None)  # back to the default
ddma.get_num_threads(), ddma.openmp_available()
```

```matlab
ddma.set_num_threads(4);          % 4 threads
ddma.set_num_threads();           % back to the default
[n, openmp] = ddma.get_num_threads();
```

OpenMP is optional. Where the compiler has no OpenMP, the kernel is built without it and
runs on one thread, with the same results. `DDMA_NO_OPENMP=1 pip install .` forces such a
build; in MATLAB, `build_mex(false)`.

**macOS.** Apple's compiler needs the OpenMP library from Homebrew. Install it once, then
install ddma (or run `build_mex` in MATLAB):

```
brew install libomp
pip install .        # finds libomp by itself; another folder: LIBOMP_PREFIX=/path pip install .
```

Without `libomp` the build still works, on one thread, and prints a note.

## Linear-algebra (BLAS) threads

NumPy and SciPy do their matrix work in a BLAS library (OpenBLAS, MKL or Apple
Accelerate), which by default uses all cores. For ddma's small matrices this is slower, not
faster, and much slower when several processes run at once, because their threads fight
for the cores. Unlike ddma's kernels, BLAS can round differently with another number of
threads, in the last digits only (relative 2e-8 seen).

ddma therefore uses **one BLAS thread** where it runs many small problems:

- **Comparison runs** (`compare`, `run_method`, `python -m ddma.comparison`, and the
  profiler, which calls `run_method`): each method runs with one BLAS thread. The budget
  option `blas_threads` changes this (`None`: the library's own setting), and so does
  `python -m ddma.comparison --blas-threads N` (0: the library's setting). It is an
  execution option, so it is not part of a stored run's key.
- **Worker processes** (`build_growth_bound_abstraction(workers=...)`, used by the
  growth-bound comparison methods with `workers`): every worker limits BLAS
  and ddma's kernels to one thread when it starts (`init_worker_threads`).
  The workers of `compare(workers=...)` get their share of the cores the same way
  (cores / workers threads each for ddma's kernels; BLAS still one thread per run). Set `DDMA_WORKER_THREADS=N` to give each worker `N` threads.

In your own code:

```python
from concurrent.futures import ProcessPoolExecutor
from ddma.threads import blas_threads, get_blas_threads, init_worker_threads, worker_threads

with blas_threads(1):  # NumPy/SciPy linear algebra on one thread in this block
    ...
# each worker limits its own pools to one thread when it starts
pool = ProcessPoolExecutor(4, initializer=init_worker_threads, initargs=(1,))
with worker_threads(1):  # or: processes started here read one thread from the environment
    ...
get_blas_threads()  # e.g. {'openblas:libscipy_openblas64_....so': 4}
```

**Long batches** (one process after another, e.g. overnight runs on a laptop) are covered
by the comparison default. Scripts that do their own linear algebra outside `run_method`
should start Python with one thread, which also covers Apple Accelerate (it cannot be
changed once loaded):

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python script.py
```

**Measured effect** (4-core cloud VM, OpenBLAS 0.3.34, quick preset, profiler
`benchmarks/profile_methods.py`): approximate bisimulation on the ISS entries 10.7-11.8 s
-> 4.8-6.9 s (about 2x; re-timed 12.4-12.8 s -> 5.9-6.2 s), balanced truncation
6.3-6.6 s -> 5.4-5.6 s; CPU time of the whole profile 15.9 -> 9.4 min. Runs that do not
use BLAS much (HiGHS linear programs, the linear-symbolic checking) did not change beyond
noise. Growth-bound abstraction with 4 workers (small course, 12 x 12 x 10 cells; its time is
in HiGHS, not BLAS): no change beyond noise (two pairs: 54.2 -> 51.4 s, 60.8 -> 63.0 s),
bit-identical. These timings were taken before the reuse of Schur forms (PR 113); on top
of it, method run time on ISS (order 10, two runs each): approximate bisimulation
2.2-2.4 s -> 2.1 s, balanced truncation 2.0-2.7 s -> 1.3-1.5 s. All 2,088 runs of `python -m ddma.comparison --preset quick` kept
their status; the largest change of a result was relative 1.7e-8 (balanced truncation
k10 looseness on ISS: 531.36299354 -> 531.36298460).

## How the kernels work (in short)

Each kernel has two phases.

1. **Scatter.** Every data point writes a few numbers into a large grid array. A cell
   keeps the smallest (upper bounds) or largest (lower bounds) number written to it.
2. **Sweeps.** A running minimum or maximum along each axis of the grid spreads these
   numbers to the other cells.

Why threads cannot change the result: a minimum or maximum is exact (no rounding) and does
not depend on the order of its inputs, so it does not matter which thread writes first;
and in the sweeps every grid line is handled by one thread, with the same operations in
the same order as on one thread.

How the scatter is shared among threads (`cpp/ddma_parallel.hpp`, chosen automatically):

- **bucketed** (`fit_sigma` on grids larger than a few MB, also on one thread): the values
  are first sorted by block of the grid (a block fits in the processor's cache), then each
  block is filled by one thread. Writing into a block that sits in cache is much faster
  than writing all over a big array.
- **owned parts** (growth cones on large grids, which write many values per point): the
  grid is cut into parts; points are listed under the parts they write to; each thread
  fills whole parts, so no two threads write to the same cell.
- **private copies** (small grids): each thread fills its own copy of the grid with its
  share of the points; the copies are then merged.
- **direct** (growth cones on one thread, and small updates): each value is written
  straight into the grid, as in v0.8. Online updates with a few points always use this
  path.

The sweeps visit memory contiguously: all outputs of a monotone map in one pass, and, for
`growth_local`, all patterns of a cell together. This alone makes some kernels faster on
one thread.

## The abstraction kernel

For every state-input cell pair the abstraction needs the successor box (the map's bounds
at the pair, plus the bounds of the known part g), clipped to an assumption box if there is
one, then the range of cells the box meets. In NumPy this goes through several arrays of
the size of all pairs; the kernel does it pair by pair without building them:

- the map's bounds are read at `offq[q] + offp[p]`, two small offset tables computed once
  from the coordinates the map depends on (`features`, per-output features);
- g from `affine_bounds` is kept as a state part and an input part (`AffineBounds.parts`),
  added per pair with the same operations as `affine_bounds` itself; any other `g_bounds`
  function is evaluated in Python per block of pairs and passed in;
- for the two-matrix bounded-derivative model, both maps and both affine parts are combined
  per pair (`max(gm + sigma_minus, gp - sigma_plus)`); other models compute their boxes in
  Python and the kernel does the rest;
- the cell range on each axis comes from a table of equal-width buckets plus a short exact
  scan, so the cost does not grow with the number of cells (and uneven partitions cost the
  same as uniform ones).

Pairs do not depend on each other: threads split the state cells and write to disjoint
parts of the output. The arithmetic is that of the NumPy code (same operations, same
order), so both backends give identical abstractions; `backend="numpy"` (MATLAB
`'matlab'`) keeps the old code.

Measured in a 2-core cloud VM (`python benchmarks/abstraction.py`; best of 3, rounded):

| Workload | NumPy | C++, 1 thread | C++, 2 threads |
|---|---:|---:|---:|
| monotone map, uneven 301² states × 301 inputs (27 M pairs) | 6.7 s | 0.55 s | 0.36 s |
| two-matrix model with features (Lorenz), 51³ × 51 (6.8 M pairs) | 4.0 s | 0.32 s | 0.17 s |
| map + affine g + assumption, uneven 60³ × 12 (2.6 M pairs) | 1.1 s | 0.18 s | 0.10 s |

In MATLAB (Octave, 150² × 150 = 3.4 M pairs) the MEX kernel takes 0.2 s on one thread
against 0.9 s for the `.m` code. With a `g_bounds` function, evaluating g in MATLAB takes
most of the time (0.4 s against 0.6 s).

## Measuring

```
python benchmarks/kernels.py               # all threads
python benchmarks/kernels.py --threads 1   # one thread
python benchmarks/kernels.py --threads 1 --mode direct   # the v0.8 scatter
```

The script splits each kernel's time into scatter and sweeps. Gains depend on the machine
(cores, cache sizes, memory bandwidth): the scatter is limited by memory access, so it
gains less from threads than the sweeps.

For the abstraction:

```
python benchmarks/abstraction.py              # C++ on all threads, and NumPy
python benchmarks/abstraction.py --threads 1
```

## Where the time goes in the comparison methods

`benchmarks/profile_methods.py` runs every registered comparison method on every benchmark
entry it applies to (each run in a fresh process) and splits the time into stages by
sampling the Python stack every 2 ms: drawing and simulating data, estimation from data,
building transitions, synthesis, certificates (Lyapunov and simulation functions, model
reduction), the method's other code, and the comparison's own checking of the result.
It also records the peak extra memory (resident set size) of each run and the functions
with the most time.

```
python benchmarks/profile_methods.py --json prof.json --markdown prof.md   # quick preset
python benchmarks/profile_methods.py --preset full --benchmarks lorenz_tac --timeout 150
python benchmarks/profile_methods.py --methods ddma.symbolic.monotone --in-process
```

It only measures; no result is changed or stored. Compiled kernels release the GIL, so
their time is charged to the Python function that called them.

Quick preset, 4-core cloud VM, 9 Dec 2026 (179 runs that apply, 418 s in total; outside
tools such as CORA and JuliaReach do not run there):

| Stage | Seconds | Share |
|---|---:|---:|
| certificates and model reduction | 162 | 39 % |
| checking by the comparison (not the method's cost) | 137 | 33 % |
| estimation from data | 60 | 14 % |
| building transitions | 29 | 7 % |
| data and simulation | 20 | 5 % |
| other method code | 7 | 2 % |
| synthesis | 4 | 1 % |

Hot spots found:

- the comparison asks most results for a safe input one state at a time (20,000 states
  per run): `ddma.linear_symbolic.safety` takes 2 s, its checking 83 s;
  since PR 116 results with `safe_inputs` are checked for all states at once (quick preset,
  one BLAS thread: checking 99.8 s to 23.6 s, this run 56 s to 6 s, metrics identical);
- `ddma.symbolic.growth_bound` (Ajeleye et al. 2023): 14 of 20 s are spent inside HiGHS on
  8,000 linear programs with 2 unknowns each (start-up cost per program);
  since PR 119 they go to ddma's own small simplex (`ddma.numerics._small_lp`, C++): the run takes
  6.4 s instead of 19.9 s, the programs about 0.9 s instead of 15 s; the rest is the
  entry's Python simulator;
- `ddma.approximate_bisimulation.k*` and `ddma.reduction.balanced_truncation.k*` repeat the
  same eigenvalue and Lyapunov computations for each of 12 decay rates and each order;
- `ddma.jacobian_image.*`: the cone bounds (NumPy temporaries per state-input pair) take
  90 % of the run (67 s for Lorenz at the full preset);
  since PR 122 they run in C++ on all cores with identical boxes (Lorenz full 67 s to 17 s,
  vehicle quick 6.1 s to 1.6 s); the next cost there is collecting the shared evaluation
  points (`_eval_shared`, 7 of 17 s on Lorenz);
- `ddma.symbolic.scenario_growth.reach` (Kazemi et al. 2024): per-cell sampling and
  simulation take 5 of 8 s;
- at the full preset the bounded-derivative methods on Lorenz need 3.6 GB.

**BLAS threads.** NumPy and SciPy use all cores for matrix operations by default. For the
medium-sized matrices of the model-reduction methods this is slower than one core
(ISS entry, approximate bisimulation of order 10: 11 s with 4 threads, 4.6 s with
`OPENBLAS_NUM_THREADS=1`), and much slower when another process runs at the same time
(69 s next to one single-threaded job on 4 cores). Comparison runs and growth-bound
workers now use one BLAS thread by themselves (see "Linear-algebra (BLAS) threads" above);
for `pytest -n` and scripts outside the comparison set `OMP_NUM_THREADS=1` and
`OPENBLAS_NUM_THREADS=1` per process. The BLAS thread count can change results in the last
digits (ISS entry, balanced truncation of order 10: looseness 531.36299354 with one thread,
531.36298460 with four), so pinned numbers must be compared with the same setting.

The ranked plan of speed-ups built on these numbers is kept on the project map
(performance line); each speed-up that changes computed numbers, even in the last digits,
is flagged before it lands.
