# Markov chains with memory from output signals (Banse, Romao, Abate and Jungers 2023)

**Source:** `banse2023datadriven` (Banse, Romao, Abate and Jungers, "Data-driven memory-dependent
abstractions of dynamical systems", L4DC 2023, PMLR 211, pp. 891-902), read in full in the preprint
arXiv:2212.01926v1 on 2026-12-22; the definitions, Proposition 6, Theorem 8 and Algorithm 1 of
the published version through a text extraction. Theory register:
[R-0106](../theory/R-0106.md).
**Code:** {mod}`ddma.methods.memory_markov`
({func}`~ddma.methods.memory_markov.memory_markov_model`,
{func}`~ddma.methods.memory_markov.behaviour_distance`,
{func}`~ddma.methods.memory_markov.choose_memory`); reproduction
`reproductions/l4dc2023_banse.py`; tests `tests/test_memory_markov.py`.

Catalogue entry #42 of the abstraction-methods plan, wave 7, roadmap M2.21.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the method takes a system without inputs and gives no
  guarantee; every task of the harness scores a controller, a certified set or a sound model.

## Problem

A system can only be watched: it has no input, and each step shows one of finitely many outputs, for
example the region the state is in. How likely is each sequence of outputs?

## Method

1. Record signals from the initial states of interest.
2. For a memory $\ell$, take the words of the last $\ell$ outputs as states of a Markov chain. Its
   probabilities are frequencies: how often a word is followed by each output.
3. Increase $\ell$ until the chain is close to the one with a large memory $h$. The distance
   $d$ is the probability that one chain gives to words the other cannot produce, added over both.

```python
from ddma.core import Signal
from ddma.methods.memory_markov import behaviour_distance, choose_memory, memory_markov_model

signals = [
    Signal([0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0]),
    Signal([1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1]),
]
m1, m3 = memory_markov_model(signals, 1), memory_markov_model(signals, 3)
m1.word_probability([1, 1, 1, 1])  # 0.122, though four 1s in a row were never seen
m3.word_probability([1, 1, 1, 1])  # 0.0
behaviour_distance(m1, m3, 6).value  # 0.78
choose_memory(signals, horizon=6, threshold=0.15).model.length  # 4
m3.transitions  # a ddma.core.MarkovTransitions, for the solvers of finite random models
```

Every output must be one of finitely many labels, compared exactly. The signals need more outputs
than the memory.

## What it does and does not tell

- **No guarantee.** The probabilities are frequencies in the data, and the outputs are in general
  not a Markov chain of any order. ddma attaches no relation and no confidence.
- With stationary outputs and exact probabilities the chain is right for words of up to
  $\ell + 1$ outputs (R-0106, item 1).
- Every word that starts a signal is possible in the chain; words that never occur may be possible
  too (item 2). Without its probabilities the chain is the $\ell$-complete abstraction of the
  {doc}`behaviours guide </guides/behaviours>`.
- The distance compares which words are possible, not how likely they are. It is not a metric,
  though the source calls it one (item 6).
- A word seen only at the end of a signal has no next output, and a chain that runs into it loses
  that probability. `behaviour_distance` reports it (`lost_a`, `lost_b`) and `choose_memory` adds
  it to the distance, which the source does not discuss.
- With few signals the distance to a long memory measures mostly what was not seen. In Example 2 two
  independent sets of 100,000 signals give chains with memory 10 that are 0.019 apart.

## Reproduction (`reproductions/l4dc2023_banse.py`)

The source prints no horizon, number or length of signals and no initial law. They were read from
the preprint's figures; the figures of the published version were not compared.

| | source (read off) | recomputed |
|---|---|---|
| Fig. 4, rotation, distance to memory $h$ | 0.089, 0.065, 0.035, 0.011, 0 on the five plateaus | the same, exactly computed with $h = 20$ and a uniform start |
| Fig. 4, step between memories | 0.0445, 0.038, 0.0275, 0.011 at 6, 10, 14, 18, else 0 | 0.0445, 0.0382, 0.0275, 0.0108, else 0 |
| Fig. 5, random switching, memory 3 to 8 | 0.302, 0.198, 0.133, 0.072, 0.040, 0.023 | 0.300, 0.196, 0.132, 0.071, 0.039, 0.024 |
| Fig. 5, memory 9 and 10 | 0.014, 0.010 | 0.018, 0.019 |
| Fig. 6, cells for memory 10 | 11 | 11, ends within 0.02 |
| Fig. 7, cells for memory 2 | picture | same borders; cells overlap, so the colours depend on the drawing order |

The set-up for Example 2 is a reconstruction: start uniform on the circle of radius 2 (as in the
runs of Fig. 3), sector borders at $\pm 36°$ (Fig. 7), $h = 10$, 100,000 signals of 100 outputs,
new signals for each memory. The values at memory 9 and 10 depend on the number of signals: 150,000
signals of 50 outputs give 0.011 and 0.010, but lower values at small memory.

## Known issues in the source

- **Proposition 6** ($d_h(\Sigma_h, \Sigma) = 0$ for every system) needs outputs that are
  stationary. For outputs $a\,b\,a\,a\,a \dots$ and $h = 1$ the distance is $(L-3)/(L-2)$ for signals of
  $L$ outputs, close to 1 (item 4). This counts words anywhere in the signals, as its eq. (2) does.
- **Theorem 8** (the chain behaves like the system with a small disturbance that vanishes with
  longer memory) fails for a system that starts from an interval: two copies of one system, far
  apart, that look alike for a while. The chain can start in one copy and end in the other for every
  memory. For a single starting point it is open (item 8). In its proof the largest cell need not
  shrink with the memory. $F(x) = x^2$ on $[0, 1]$ with
  the outputs $a$ below $1/2$ and $b$ from $1/2$ on is observable in the source's sense, and the cell of
  $b \dots b$ is $[1/2, 1]$ for every memory.
- **Algorithm 1 of the preprint** stops when two consecutive memories are close. In the source's own
  Example 1 it stops at memory 4, 0.089 away from memory 20 (item 7, visible in Fig. 4). The
  published version compares with memory $h$ instead, and ddma follows it.
- **Def. 3 and the figures** differ by one output: horizon $h$ means words of $h + 1$ outputs in the
  definition, and the figures fit words of $h$ outputs. ddma asks for the number of outputs.
- **Fig. 3 and the printed $A_1$** turn in opposite directions. The distances are the same for both.
