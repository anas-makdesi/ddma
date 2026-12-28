# Roadmap

ddma is growing from a toolbox for data-driven abstractions of monotone systems into a
general framework for **systems and the relations between them**: state-space models in
discrete and continuous time, transfer functions, stochastic systems and finite
abstractions, related by (alternating, approximate, stochastic) simulation, bisimulation
and feedback refinement. Today's box-partition methods become one instance of that core,
next to methods from other authors.

This page orders the work into milestones. Each item is sized as **one pull request with one
goal**; its identifier (for example `M1.2`) goes in the pull request title and any
discussion about it (branch names are set by the tooling). The order is a plan, not a promise: items move when a result shows a
better order, and this page is updated in the same pull request that changes the plan.

The **Status** column says where each item stands: *planned* (not started), *in progress*
(a pull request is open; it is linked) or *done* (merged; the pull requests that delivered
the item are linked). Each pull request for a roadmap item updates its own status row: it
sets *in progress* with its link when it opens and *done* in the same pull request before it
merges. Pull requests that only reword the plan (such as
[#14](https://github.com/anas-makdesi/ddma/pull/14) for M1) do not change a status.

## Milestones and waves

Since 7 December 2026 the methods of other authors are taken in **waves** (seven at first,
fourteen since 22 December 2026) from a catalogue of abstraction methods (numbers such as #13
below are catalogue numbers). A wave groups methods that need the same new machinery: (1)
model-based parents of the data-driven methods ddma already had, (2) cheap continuous
abstractions and successor oracles, (3) simulation functions and approximate bisimulation, (4)
scaling methods, (5) linear, piecewise-affine and descriptor systems, (6) stochastic methods,
(7) the remaining data-driven methods, (8) neural networks, (9) models learned from noisy data,
(10) more grid methods, (11) data-driven methods without a grid, (12) networks of systems, (13)
model reduction beyond linear systems, and partial differential equations, (14) hybrid systems
and timing. Of the methods left in waves 9 to 14 a shortlist is built; close variants are only
noted in the catalogue. Waves set the **order of work**; milestones say **what the core can do**
when they are done. Every wave method therefore has an item in the milestone whose machinery it
uses (most finite abstractions in M2, relations without cells in M5, polytope methods in M3,
stochastic methods in M4); the table [Waves](#waves) maps one to the other, and [Pull requests
by item](#pull-requests-by-item) lists every merged pull request from #40 on with its item.

## Where we are (26 December 2026)

Waves 1 to 14 are built, except one parked method (wave 8). Now come the core parts that belong
to no wave, then the comparison of all methods. What is left on finished methods is in
[Open follow-ups per method](about/follow-ups.md).

| Milestone | State | Waves in it |
|---|---|---|
| M0 Foundations | done; follow-ups mostly done | — |
| M1 Core records and contracts | done (MATLAB help-text names left) | — |
| M2 External methods, deterministic | 89 of 89 items done (M2.1 to M2.31, M2.33 to M2.90); M2.2 in Python, its MATLAB twin later | waves 1 to 4, 7 to 14 |
| MS Specifications and synthesis | MS.1 done; games for any automaton acceptance in Python ([#109](https://github.com/anas-makdesi/ddma/pull/109)); patrol problem of Reissig et al. (MS.6) and which goals carry over (MS.3, [#341](https://github.com/anas-makdesi/ddma/pull/341)) done; next: MS.4, MS.5 | — |
| M3 Sets beyond boxes | wave 5 done, M3.2 done in Python; left: MATLAB | wave 4 (partition core), wave 5 |
| M4 Stochastic systems | M4.2, M4.4 to M4.11, M4.13 to M4.33, M4.35 to M4.43 done, M4.1 and M4.3 done in Python | waves 6, 9 and 12 |
| M5 Relations without a partition | 9 of 11 items done (M5.1, M5.2, M5.5 to M5.11); M5.3 done but for its data-driven part, M5.4 in progress | waves 2, 3, 5 |
| M6 Breadth | switched systems ([#94](https://github.com/anas-makdesi/ddma/pull/94)), networks (waves 3 and 12), stochastic differential equations (wave 6), neural networks (wave 8), time delays ([#292](https://github.com/anas-makdesi/ddma/pull/292)) and one reaction-diffusion method ([#306](https://github.com/anas-makdesi/ddma/pull/306)) are in | waves 3, 6, 8, 10, 12, 13 |
| Long-term targets | hybrid automata and timed automata are built in Python (wave 14); partial differential equations: one method in, the general route is kept open by every design choice | wave 14 |

## Principles

- **Build concrete, test, then generalize.** A concept enters the core only together with
  two working instances of it (for example a set protocol with boxes *and* zonotopes).
- **Leave room to grow.** When two designs both work, pick the one that closes fewer doors.
  The long-term targets at the end of this page are constraints on every earlier milestone.
- **No silent change of results.** Milestones M0 and M1 change no number that ddma
  computes; the reproduction numbers, the tests and the MATLAB reference files stay valid.
  Any pull request that changes a computed result or a mathematical behaviour says so and
  waits for the maintainer's go-ahead. One M1 exception, approved:
  [#34](https://github.com/anas-makdesi/ddma/pull/34) changed the confidence of estimated
  derivative bounds (and the numbers that depend on it), because the old one did not hold.
- **Python and MATLAB together.** The end goal is every feature in both languages with the same
  results, checked in CI ([parity](guides/parity.md)). Most methods and core parts added since
  11 December 2026 come in Python first; their MATLAB versions follow at a later stage. Shared
  numerical work goes into the C++ core.

## What every pull request brings

Every item below is done only when its pull request has:

1. tests for what it adds, passing CI, and docstrings (Python) or help blocks (MATLAB) on
   every public name;
2. a citation for every mathematical claim, down to the theorem or section, with the full
   reference in `docs/references.bib`; anything without a published source is marked
   **new and unproven**;
3. the notation of the "Notation" section of the Concepts page, extended there when a
   new symbol is needed;
4. for a method taken from a paper, additionally:
   - a **reproduction test** that recomputes the results the paper reports (numbers,
     tables or figures) within a stated tolerance, recorded like the existing ones in
     `reproductions/`;
   - a **comparison** with the methods already in ddma on the shared benchmarks wherever the
     comparison is meaningful, run by the comparison harness (`M0.6`), with the result
     added to the comparison page;
   - a record of the **guarantee** the method gives and the **relation** it establishes,
     once those records exist (`M1.1`).

## Waves

The order in which methods are taken. Status and pull requests are in each milestone's table.
Waves 1 to 14 are done, except one parked method (wave 8). Methods found later join
the wave whose machinery they need.

| Wave | # | Method | Item | Status |
|---|---|---|---|---|
| 1 Parents | 13 | Reissig, Weber, Rungger 2017, growth bounds | M2.6 | done |
| 1 Parents | 15 | Coogan, Arcak 2015, mixed-monotone | M2.7 | done |
| 1 Parents | 16 | Bounded derivatives, model track (thesis Ch. 3) | M2.8 | done |
| 2 Cheap continuous | 7 | Embedding systems (immrax) | M5.7 | done |
| 2 Cheap continuous | 3 | Balanced truncation with error bound | M5.8 | done |
| 2 Cheap continuous | 18 | Interval reachability successors (TIRA) | M2.9 | done |
| 2 Cheap continuous | 17 | Set-based reachability successors (CORA, JuliaReach) | M2.10 | done |
| 3 Approximate bisimulation | 1 | Girard, Pappas 2007 | M5.6 | done |
| 3 Approximate bisimulation | 2 | Girard, Pappas 2009, hierarchical control | M5.1 | done |
| 3 Approximate bisimulation | 19 | Pola, Girard, Tabuada 2008 | M2.11 | done |
| 3 Approximate bisimulation | 20 | Pola, Tabuada 2009 | M2.12 | done |
| 3 Approximate bisimulation | 21 | Girard, Pola, Tabuada 2010, switched | M2.13 | done |
| 3 Approximate bisimulation | 22 | Zamani, Pola, Mazo, Tabuada 2012 | M2.14 | done |
| 3 Approximate bisimulation | 6 | Zamani, Arcak 2018, compositional | M5.9 | done |
| 4 Scaling | — | Partition core (adaptive cells, layers) | M3.2 | done in Python [#97](https://github.com/anas-makdesi/ddma/pull/97), [#337](https://github.com/anas-makdesi/ddma/pull/337), [#345](https://github.com/anas-makdesi/ddma/pull/345) |
| 4 Scaling | 26 | Hsu et al. 2018, multi-layered | M2.15 | done |
| 4 Scaling | 14 | Weber, Rungger, Reissig 2017, cell shapes | M2.16 | done |
| 4 Scaling | 27 | Ivanova, Saoud, Girard 2022, lazy monotone | M2.17 | done |
| 5 Linear, PWA, DAE | — | Polytopes in the core | M3.1b | done |
| 5 Linear, PWA, DAE | 4 | van der Schaft 2004 | M5.10 | done [#199](https://github.com/anas-makdesi/ddma/pull/199), [#201](https://github.com/anas-makdesi/ddma/pull/201) |
| 5 Linear, PWA, DAE | 5 | Megawati, van der Schaft 2018 | M5.11 | done [#200](https://github.com/anas-makdesi/ddma/pull/200) |
| 5 Linear, PWA, DAE | 23 | Tabuada, Pappas 2006 | M3.4 | done [#198](https://github.com/anas-makdesi/ddma/pull/198) |
| 5 Linear, PWA, DAE | 24 | Kloetzer, Belta 2008 | M3.5 | done |
| 5 Linear, PWA, DAE | 25 | Yordanov et al. 2012 | M3.6 | done |
| 5 Linear, PWA, DAE | 12 | Alanwar et al. 2023 (compared with wave 5) | M3.3 | linear part done [#206](https://github.com/anas-makdesi/ddma/pull/206); measurement noise and Alg. 2 in the harness done [#217](https://github.com/anas-makdesi/ddma/pull/217); polynomial and Lipschitz parts done [#214](https://github.com/anas-makdesi/ddma/pull/214) |
| 6 Stochastic | — | Markov systems, interval MDPs | M4.2, M4.3 | M4.2 done [#212](https://github.com/anas-makdesi/ddma/pull/212), [#234](https://github.com/anas-makdesi/ddma/pull/234) (continuous time); M4.3 done in Python [#209](https://github.com/anas-makdesi/ddma/pull/209), [#216](https://github.com/anas-makdesi/ddma/pull/216), [#218](https://github.com/anas-makdesi/ddma/pull/218), [#226](https://github.com/anas-makdesi/ddma/pull/226), [#236](https://github.com/anas-makdesi/ddma/pull/236), [#231](https://github.com/anas-makdesi/ddma/pull/231) |
| 6 Stochastic | 29 | Soudjani, Abate 2013 | M4.6 | done [#223](https://github.com/anas-makdesi/ddma/pull/223), random mode switches [#356](https://github.com/anas-makdesi/ddma/pull/356) |
| 6 Stochastic | 30 | Lahijanian, Andersson, Belta 2015 | M4.7 | done [#238](https://github.com/anas-makdesi/ddma/pull/238) |
| 6 Stochastic | 31 | Dutreix, Coogan 2021 | M4.8 | done [#240](https://github.com/anas-makdesi/ddma/pull/240) |
| 6 Stochastic | 33 | Badings et al. 2023 | M4.9 | done [#227](https://github.com/anas-makdesi/ddma/pull/227) (without the merged scheme of Sec. 5.3) |
| 6 Stochastic | 8 | Julius, Pappas 2009 | M4.10 | done [#237](https://github.com/anas-makdesi/ddma/pull/237) (without inputs) |
| 6 Stochastic | 9 | Haesaert, Soudjani, Abate 2017 | M4.5 | done [#219](https://github.com/anas-makdesi/ddma/pull/219) (core part), [#224](https://github.com/anas-makdesi/ddma/pull/224) |
| 6 Stochastic | 32 | Zamani et al. 2014 | M4.11 | done [#239](https://github.com/anas-makdesi/ddma/pull/239) |
| 7 Data-driven | 39 | Devonport, Saoud, Arcak 2021 | M2.18 | done [#215](https://github.com/anas-makdesi/ddma/pull/215), [#221](https://github.com/anas-makdesi/ddma/pull/221) |
| 7 Data-driven | 40 | Lavaei, Frazzoli 2023 | M2.19 | done [#220](https://github.com/anas-makdesi/ddma/pull/220) |
| 7 Data-driven | 41 | Coppola, Peruffo, Mazo 2026 | M2.20 | done [#233](https://github.com/anas-makdesi/ddma/pull/233) |
| 7 Data-driven | 42 | Banse et al. 2023 | M2.21 | done [#232](https://github.com/anas-makdesi/ddma/pull/232) |
| 8 Neural networks | 147 (methods catalogue) | Mathiesen et al. 2025 | M2.23 | done [#222](https://github.com/anas-makdesi/ddma/pull/222) |
| 8 Neural networks | methods catalogue | Adams, Lahijanian, Laurenti 2022 | M2.24 | done [#242](https://github.com/anas-makdesi/ddma/pull/242) |
| 8 Neural networks | 155 (methods catalogue) | Majumdar, Salamati, Soudjani 2023 | M2.25 | done [#243](https://github.com/anas-makdesi/ddma/pull/243) |
| 8 Neural networks | 52, part of 214 (methods catalogue) | Abate, Edwards, Giacobbe 2022 | M2.26 | done [#244](https://github.com/anas-makdesi/ddma/pull/244) |
| 8 Neural networks | 214 (methods catalogue) | Edwards, Giacobbe, Abate 2023 | M2.27 | done [#245](https://github.com/anas-makdesi/ddma/pull/245) |
| 8 Neural networks | 137 (methods catalogue) | Nadali, Zhong, Trivedi, Zamani 2024 | M2.28 | done [#251](https://github.com/anas-makdesi/ddma/pull/251) |
| 8 Neural networks | 146 (methods catalogue) | Nadali, Trivedi, Zamani 2025 | M2.29 | done [#252](https://github.com/anas-makdesi/ddma/pull/252) |
| 8 Neural networks | 87 (methods catalogue) | Abate, Giacobbe, Schnitzer 2024 | M2.30 | done [#248](https://github.com/anas-makdesi/ddma/pull/248) |
| 8 Neural networks | 177 (methods catalogue) | Yang, Mo, Tran, Xiang 2024 | M2.31 | done [#247](https://github.com/anas-makdesi/ddma/pull/247) |
| 8 Neural networks | 253 (methods catalogue) | Reed, Laurenti, Lahijanian 2025 | M2.33 | done [#249](https://github.com/anas-makdesi/ddma/pull/249) |
| 8 Neural networks | 240 (methods catalogue) | Delgrange, Nowé, Pérez 2022 | M2.34 | done [#250](https://github.com/anas-makdesi/ddma/pull/250) |
| 8 Neural networks | 115 (methods catalogue) | Abate, Giacobbe, Micheletti, Schnitzer 2025 | M2.35 | done [#256](https://github.com/anas-makdesi/ddma/pull/256) |
| 8 Neural networks | 240 (methods catalogue), follow-up | Delgrange, Nowé, Pérez 2023 | M2.36 | done [#268](https://github.com/anas-makdesi/ddma/pull/268) |
| 8 Neural networks | 199 (methods catalogue) | Habeeb, Gupta, Prabhakar 2024 | M2.67 | done [#343](https://github.com/anas-makdesi/ddma/pull/343) |
| before waves | 35 | Ajeleye, Lavaei, Zamani 2023 | M2.1 | done |
| before waves | 36 | Kazemi et al. 2024 | M2.3 | done |
| 9 Models learned from noisy data | 37 | Hashimoto, Saoud, Kishida, Ushio, Dimarogonas 2022 | M2.5 (with M2.4) | done [#253](https://github.com/anas-makdesi/ddma/pull/253) |
| 9 Models learned from noisy data | 38 | Skovbekk, Laurenti, Frew, Lahijanian 2025 | M4.4 | done [#260](https://github.com/anas-makdesi/ddma/pull/260) |
| 9 Models learned from noisy data | 109 (methods catalogue) | Badings, Romao, Abate, Jansen 2023 (uncertain matrices) | M4.14 | done [#258](https://github.com/anas-makdesi/ddma/pull/258) |
| 9 Models learned from noisy data | 103 (methods catalogue) | van Huijgevoort, Haesaert 2022 | M4.15 | done [#259](https://github.com/anas-makdesi/ddma/pull/259) |
| 9 Models learned from noisy data | 168 (methods catalogue) | Skovbekk, Laurenti, Frew, Lahijanian 2023 (known model, general noise) | M4.13 | done [#261](https://github.com/anas-makdesi/ddma/pull/261) |
| 9 Models learned from noisy data | 84 (methods catalogue) | Gracia, Boskos, Laurenti, Mazo 2023 (extended with Lahijanian 2025) | M4.16 | done [#263](https://github.com/anas-makdesi/ddma/pull/263) |
| 9 Models learned from noisy data | 125 (methods catalogue) | Majumdar, Mallik, Schmuck, Soudjani 2024 | M4.18 | done [#264](https://github.com/anas-makdesi/ddma/pull/264) |
| 9 Models learned from noisy data | 85 (methods catalogue) | Coppola, Peruffo, Romao, Abate, Mazo 2024 | M4.21 | done [#266](https://github.com/anas-makdesi/ddma/pull/266) |
| 9 Models learned from noisy data | 86 (methods catalogue) | Lavaei, Soudjani, Frazzoli, Zamani 2023 | M4.17 | done [#262](https://github.com/anas-makdesi/ddma/pull/262) |
| 9 Models learned from noisy data | 105 (methods catalogue) | Nazeri, Badings, Soudjani, Abate 2025 | M4.19 | done [#269](https://github.com/anas-makdesi/ddma/pull/269) |
| 9 Models learned from noisy data | 205 (methods catalogue) | Reed, Laurenti, Lahijanian 2023 | M4.20 | done [#272](https://github.com/anas-makdesi/ddma/pull/272) |
| 9 Models learned from noisy data | 210 (methods catalogue) | Rickard, Badings, Romao, Abate 2023 | M4.22 | done [#271](https://github.com/anas-makdesi/ddma/pull/271) |
| 9 Models learned from noisy data | 176 (methods catalogue) | Delimpaltadakis, Lahijanian, Mazo, Laurenti 2023 | M4.23 | done [#270](https://github.com/anas-makdesi/ddma/pull/270) |
| 9 Models learned from noisy data | core change | input vectors for finite random models | M4.24 | done for goals within N steps [#274](https://github.com/anas-makdesi/ddma/pull/274) |
| 9 Models learned from noisy data | 167, with 166 (methods catalogue) | Gracia, Laurenti, Mazo, Abate, Lahijanian 2025; Gracia, Lahijanian 2025, 2026 | M4.25 | done [#283](https://github.com/anas-makdesi/ddma/pull/283) |
| 9 Models learned from noisy data | A3 (shortlist of waves 9 to 14) | Nazeri, Badings, Katoen, Trimpe, Soudjani, Schmuck, Abate 2026 | M4.26 | done [#284](https://github.com/anas-makdesi/ddma/pull/284) |
| 9 Models learned from noisy data | 207 (methods catalogue) | Riccardi, Badings, Laurenti, Abate, De Schutter 2026 | M4.27 | done [#279](https://github.com/anas-makdesi/ddma/pull/279) |
| 9 Models learned from noisy data | 267 (methods catalogue) | Jafarpour, Liu, Chen 2025 | M4.28 | done [#277](https://github.com/anas-makdesi/ddma/pull/277) |
| 9 Models learned from noisy data | core change | input vectors without a time limit | M4.29 | done [#287](https://github.com/anas-makdesi/ddma/pull/287) |
| 9 Models learned from noisy data | 108 (methods catalogue) | Laurenti, Lahijanian, Abate, Cardelli, Kwiatkowska 2021 | M4.30 | done [#285](https://github.com/anas-makdesi/ddma/pull/285) |
| 9 Models learned from noisy data | 175, with 133 and 193 (methods catalogue) | Mathiesen, Haesaert, Laurenti 2025 | M4.31 | done [#286](https://github.com/anas-makdesi/ddma/pull/286) |
| 9 Models learned from noisy data | 130 (methods catalogue) | Schön, van Huijgevoort, Haesaert, Soudjani 2024 | M4.32 | done [#288](https://github.com/anas-makdesi/ddma/pull/288) |
| 10 More grid methods | 60 | Pola, Pepe, Di Benedetto, Tabuada 2010 | M2.41 | done [#292](https://github.com/anas-makdesi/ddma/pull/292) |
| 10 More grid methods | 61 | Zamani, Mazo, Khaled, Abate 2018 | M2.39 | done [#295](https://github.com/anas-makdesi/ddma/pull/295) |
| 10 More grid methods | 119 (methods catalogue) | Calbert, Mattenet, Girard, Jungers 2024 | M2.37 | done [#294](https://github.com/anas-makdesi/ddma/pull/294) |
| 10 More grid methods | 136 (methods catalogue) | Coppola, Schnitzer, Giacobbe, Abate, Mazo 2025 | M2.42 | done [#296](https://github.com/anas-makdesi/ddma/pull/296) |
| 10 More grid methods | 203 (methods catalogue) | Ait Si, Girard, Saoud 2026 | M2.38 | done [#293](https://github.com/anas-makdesi/ddma/pull/293) |
| 10 More grid methods | 246 (methods catalogue) | Zamani, Tkachev, Abate 2017; Girard, Gössler 2020 | M2.40 | done [#321](https://github.com/anas-makdesi/ddma/pull/321) |
| 11 Data-driven without a grid | 229 (methods catalogue) | Lützow, Kochenderfer, Althoff 2026; Lützow, Althoff 2026 | M2.43 | done [#301](https://github.com/anas-makdesi/ddma/pull/301) |
| 11 Data-driven without a grid | 104 (methods catalogue) | Samari, Zaker, Lavaei 2025 | M2.44 | done [#299](https://github.com/anas-makdesi/ddma/pull/299) |
| 11 Data-driven without a grid | 143 (methods catalogue) | Samari, Nejati, Lavaei 2025; Samari, Sandberg, Johansson, Lavaei 2026 | M2.45 | done [#300](https://github.com/anas-makdesi/ddma/pull/300) |
| 11 Data-driven without a grid | 122 (methods catalogue) | Aspeel, Özay 2024 | M2.46 | done [#297](https://github.com/anas-makdesi/ddma/pull/297) |
| 12 Networks of systems | 70, with 264 (methods catalogue) | Swikir, Zamani 2019; Saoud, Jagtap, Zamani, Girard 2021 | M2.47 | done [#311](https://github.com/anas-makdesi/ddma/pull/311) |
| 12 Networks of systems | 71 (methods catalogue) | Meyer, Girard, Witrant 2018 | M2.48 | done [#308](https://github.com/anas-makdesi/ddma/pull/308) |
| 12 Networks of systems | 72, first part (methods catalogue) | Saoud, Girard, Fribourg 2021 | M2.49 | done [#303](https://github.com/anas-makdesi/ddma/pull/303) |
| 12 Networks of systems | 72, second part (methods catalogue) | Ghasemi, Sadraddini, Belta 2020 | M2.55 | done [#313](https://github.com/anas-makdesi/ddma/pull/313) |
| 12 Networks of systems | 263 (methods catalogue) | Kim, Arcak, Zamani 2018; Kim, Arcak 2018; Kim, Arcak, Seshia 2019 | M2.50 | done [#312](https://github.com/anas-makdesi/ddma/pull/312) |
| 12 Networks of systems | 178 (methods catalogue) | Samari, Nejati, Lavaei 2026 | M2.51 | done [#307](https://github.com/anas-makdesi/ddma/pull/307) |
| 12 Networks of systems | 247 (methods catalogue) | Nilsson, Ozay 2020 | M2.52 | done [#309](https://github.com/anas-makdesi/ddma/pull/309) |
| 12 Networks of systems | 225 (methods catalogue) | Lavaei, Soudjani, Zamani 2021 | M4.33 | done [#305](https://github.com/anas-makdesi/ddma/pull/305) |
| 13 Reduction beyond linear systems | 158 (methods catalogue) | Pirastehzad, van der Schaft, Besselink 2024, 2026 | M2.53 | core part [#304](https://github.com/anas-makdesi/ddma/pull/304) and method of 2024 [#319](https://github.com/anas-makdesi/ddma/pull/319) done; method of 2026: M2.61 |
| 13 Reduction beyond linear systems | 286 (methods catalogue) | Reis, Virnik 2009 | M2.56 | done [#323](https://github.com/anas-makdesi/ddma/pull/323) |
| 13 Reduction beyond linear systems | 266 (methods catalogue) | Kawano, Besselink, Scherpen, Cao 2020 | M2.57 | done [#318](https://github.com/anas-makdesi/ddma/pull/318) |
| 13 Reduction beyond linear systems | 259 (methods catalogue) | Burohman, Besselink, Scherpen, Camlibel 2023 | M2.58 | done [#316](https://github.com/anas-makdesi/ddma/pull/316) |
| 13 Reduction beyond linear systems | 280 (methods catalogue) | Besselink, van de Wouw, Nijmeijer 2009, 2012 | M2.59 | done [#314](https://github.com/anas-makdesi/ddma/pull/314) |
| 13 Reduction beyond linear systems | 160 (methods catalogue) | Niu, Girard, Scarciotti 2026; Niu, Shakib, Scarciotti 2025 | M2.60 | done [#317](https://github.com/anas-makdesi/ddma/pull/317) |
| 13 Reduction beyond linear systems | 158, second part (methods catalogue) | Pirastehzad, van der Schaft, Besselink 2026 | M2.61 | done [#322](https://github.com/anas-makdesi/ddma/pull/322) |
| 13 Reduction beyond linear systems | 268 (methods catalogue) | Le Coënt, Fribourg 2020 | M2.54 | done [#306](https://github.com/anas-makdesi/ddma/pull/306) |
| 14 Hybrid systems and timing | 76 (methods catalogue) | Gleizer, Mazo 2021 (HSCC and L-CSS) | M2.62 | done [#329](https://github.com/anas-makdesi/ddma/pull/329) |
| 14 Hybrid systems and timing | 66 (methods catalogue) | Girard, Martin 2012 | M2.63 | done [#333](https://github.com/anas-makdesi/ddma/pull/333) |
| 14 Hybrid systems and timing | 43 (methods catalogue) | Alur, Dill 1994 | M2.64 | done [#335](https://github.com/anas-makdesi/ddma/pull/335) |
| 14 Hybrid systems and timing | 44 (methods catalogue) | Behrmann, Bouyer, Larsen, Pelánek 2006 | M2.66 | done [#338](https://github.com/anas-makdesi/ddma/pull/338) |
| 14 Hybrid systems and timing | 50 (methods catalogue) | Asarin, Dang, Girard 2007 | M2.65 | done [#339](https://github.com/anas-makdesi/ddma/pull/339) |
| before wave 5 | 28 | Saoud et al. 2026, complete abstractions | M5.3 | done but for the data-driven part [#178](https://github.com/anas-makdesi/ddma/pull/178), [#184](https://github.com/anas-makdesi/ddma/pull/184) |

## M0: Foundations

Goal: references, notation, definitions and benchmarks in place before the core changes.
Docs and additive code only; no computed result changes.

| Item | Pull request | Done when | Status |
|---|---|---|---|
| M0.1 | **References.** Add the verified references of the landscape survey, the theory note, the method notes and the benchmark catalogue to `docs/references.bib` (systems and relations, the shortlisted data-driven methods, the tools ddma interoperates with, the benchmark sources). | Every entry checked at the source (DOI, arXiv or publisher page); the bibliography test passes. | done [#7](https://github.com/anas-makdesi/ddma/pull/7) |
| M0.2 | **Notation.** Settle the symbols for the general core and write them into the notation table: `y` is reserved for outputs and the data target $x^+ - g$ gets its own name; $\Delta$ is a transition map and $F$ only a learned set-valued model; relations are sets of (concrete, abstract) pairs; one name each for derivative bounds and for the disturbance. Docs only; the code keywords follow in `M1.6`. | The table covers every symbol used by M1 and by the five shortlisted methods; the docs build. | done [#8](https://github.com/anas-makdesi/ddma/pull/8), [#11](https://github.com/anas-makdesi/ddma/pull/11), [#12](https://github.com/anas-makdesi/ddma/pull/12) |
| M0.3 | **Benchmark suite skeleton.** A `ddma.benchmarks` package: a `Benchmark` record (dynamics, sets, noise, specification, tags, source, reported numbers) and the first entries taken from the existing reproductions (cruise control in its three paper variants, the controlled Lorenz system, the scalar maps). Concrete types for now (callables and boxes); they become core objects in M1. | Each entry cites its source down to the equation, simulates, and agrees with the reproduction scripts; MATLAB has the same entries. | done [#9](https://github.com/anas-makdesi/ddma/pull/9), [#10](https://github.com/anas-makdesi/ddma/pull/10) |
| M0.4 | **Concepts page: definitions.** System, simulation, alternating simulation, feedback refinement and their approximate versions, copied from the sources with definition numbers, and the statement of which relation today's abstraction satisfies (thesis, Theorem 3). | Every definition cites its source and number; open questions (is today's abstraction a feedback refinement relation?) are listed as open. | done [#13](https://github.com/anas-makdesi/ddma/pull/13), [#15](https://github.com/anas-makdesi/ddma/pull/15) |
| M0.5 | **Benchmark entries, deterministic.** Add the remaining deterministic entries of the catalogue (vehicle following, Lotka–Volterra, nonlinear chain, thermal cell, DC-DC boost converter, path planning) and record the open gaps of the others. | As M0.3; a value not stated in the source may be entered only as an inferred value, flagged as inferred in the entry's notes, and gaps that cannot be filled are recorded. | done [#18](https://github.com/anas-makdesi/ddma/pull/18) |
| M0.6 | **Comparison harness.** A script and a docs page that run several methods on the same benchmark and report the same metrics: samples used, model and abstraction size, size of the safe or reach set, run time, and the guarantee. First comparison: the models already in ddma (simulating maps, bounded-derivative models, growth maps, envelopes) on the M0.3 entries. | The page is generated in CI from the harness output; adding a method is one registration call. | done [#19](https://github.com/anas-makdesi/ddma/pull/19) |

Follow-ups from M0, each a small pull request of its own:

- **MATLAB entry point for the comparison harness.** `ddma.comparison` runs in Python only
  so far; MATLAB gets a way to run it and read its results, as the parity rule asks.
- **Assume-guarantee entries in the comparison.** The `acc3d_*` benchmark entries are not
  compared yet; they need a task for assume-guarantee (contract) results.
- **Method prior knowledge into benchmark records.** The prior knowledge the compared
  methods use (monotonicity signs, Jacobian bounds, the disturbance set) lives in
  `ddma.comparison` for now. It moves into the benchmark records once those carry
  assumptions with their origin (M1.1, M1.5), not earlier.
- **Embedding envelope on Lotka–Volterra.** Resolved: the paper's code ran an Euler step
  0.1 (`lotka_volterra_2d_euler`), on which `embedding_envelope` certifies boxes; on the
  printed model (`lotka_volterra_2d`) it certifies none, as the reproduction shows.

Follow-ups from M1:

- **MATLAB names (rest of M1.6).** Done for the struct fields (`w_lo`, `w_hi`, `J_lo`,
  `J_hi`, `R`, old names kept for one release). Left: the positional argument names in the
  MATLAB help text (`Y`, `d_lo`, `d_hi`, `g_lo`, `g_hi`). Smaller leftovers on the Python side: the
  dictionary that `AssumptionMonitor.quarantine()` returns keeps its key `"Y"`, and tutorial
  code still uses local variables named `Y`, `d_lo`, `d_hi` (positional, so it runs unchanged).
- **Relation falsifier in the comparison harness.** `check_relation` (M1.1b) does not run in
  `ddma.comparison` yet. It needs a benchmark simulator with sampled disturbances, an
  `Abstraction` record from each method that states a relation, and a metric for counts of
  refuted moves; too large for the model-contract pull request (M1.2), so a pull request of
  its own.
- **Proven status for the minimal simulating map's abstraction.** Its abstraction equals the
  one of the partitioned simulating map on the same grid (TAC 2024, Sec. II-C, eq. (11)), so
  the published chain of thesis Thm. 3 should carry over with $T_{\text{data}}$ built from the
  partitioned map $\sigma \circ \phi$ (not from $S_m$, for which item 2, the bisimulation,
  does not hold); today the record reports the single
  step $T_{\text{symb}} \preceq_{AS} T_{\text{sys}}$, new and unproven, until that argument is
  written out and reviewed.
- **Finite inputs: a source or a proof, and the switched benchmark.** The record of an
  abstraction with a finite input set (M1.3) is new and unproven: it applies the proof of
  thesis Thm. 3 to singleton input cells. A published statement for finite inputs, or a
  reviewed write-up of that argument, would make it published. The boost DC-DC converter
  (`dcdc_boost`, two modes) can then be abstracted with `FinitePointPartition` and enter the
  comparison harness; `ddma.benchmarks.FiniteSet` becomes an alias of `ddma.core.FiniteSet`
  in M1.5. The bisimulation of Thm. 3, item 2 should carry over to finite inputs when g = 0;
  it is not claimed yet.
- **Closed input cells in `CellInputs`.** For grid inputs the interface returns the closed
  cell, but an input on a shared upper face belongs to the neighbouring half-open cell in
  $T_{\text{data}}$, so the step $T_{\text{symb}} \preceq_{AS} T_{\text{data}}$ needs the
  half-open cell (sound towards $T_{\text{sys}}$). Found by the M1.3 math review; finite
  inputs are not affected.

Follow-ups from the M1 milestone review (2026-12-06; small fixes landed in
[#38](https://github.com/anas-makdesi/ddma/pull/38) and
[#39](https://github.com/anas-makdesi/ddma/pull/39)):

- **Harness soundness.** The one-step invariance check draws test states uniformly, so a
  method that ignores the disturbance can pass (the failures sit near the set's boundary): add
  a boundary-focused check. Also: an empty or vacuous result (infinite bounds, empty set)
  still shows a full guarantee; `mu` can be lowered by bounding fewer points; tables use one
  seed; there is no task-level applicability check; `monotone_envelope` runs on no entry and
  no test pins the number of runs per method; the harness writes its guarantee summaries by
  hand instead of deriving them from the core records, and they disagree in places.
  **Done** in [#40](https://github.com/anas-makdesi/ddma/pull/40) (boundary check and
  disturbance-margin search; vacuous/refuted labels; task-level applicability; capability
  checks) and [#42](https://github.com/anas-makdesi/ddma/pull/42) (summaries from the core
  records; `seeds=`; linear entries get exact knowledge, `acc_force_ifac` excluded with its
  erratum as reason; pinned run counts). Decided by the maintainer (2026-12-07) and done
  in [#44](https://github.com/anas-makdesi/ddma/pull/44): the safe set of a well-posed
  safety specification lies inside X (successors are tested against it as specified; the
  task refuses an ill-posed entry: `acc_force_ifac`, and the two `vehicle_*` entries have
  the same shape), and every safety result has the one claim key `specification_satisfied`.
  Done in [#45](https://github.com/anas-makdesi/ddma/pull/45) (maintainer's decision):
  a lower-closed safe set inside a lower-closed X is accepted and measured on the entry's
  evaluation box, so `monotone_envelope` can run (no shipped entry has such a safe set
  yet). Done in the next PR: methods get a view without the true system or the test seed
  (data track), model-based methods register on a model track that sees the true system
  and is marked in the results (maintainer: tests may serve only one track), and the
  three entries whose safe set is invariant under a constant input are flagged in their
  runs. Still open: a common-region `mu` (criteria decision doc, own thread); why
  `embedding_envelope` is empty on four entries; a shipped entry for `monotone_envelope`.
- **Core extensibility.** Capability checks by `isinstance` answer wrongly for
  `LinearSystem` and for continuous-time `sample(tau)`, which shares its name with set
  sampling; benchmark records accept a closed list of system classes and specification
  kinds; per-kind behaviour (δ > 0, refinement, falsifier) sits in module tables outside the
  relation registry; the cell-membership witness does not use the partition protocol (see
  M3.2). **Done** in [#41](https://github.com/anas-makdesi/ddma/pull/41) (`has()` and
  `capabilities()`, `discretize(tau)`, relation-kind hooks for δ, refinement and the
  falsifier, the partition protocol in the cell witness, open benchmark records).
- **Theory labels** (maintainer's answers, 2026-12-07). **Done** in
  [#48](https://github.com/anas-makdesi/ddma/pull/48): reach-avoid on
  ddma's cells and static refinement through ddma's cells rest on published results (thesis
  Thm. 3 and Prop. 15, Tabuada 2009 Thm. 6.10) with elementary steps; R-0013 and R-0014
  stay new only for other witnesses; R-0015 and R-0016 are retired as known or elementary
  facts; the lower abstraction of Saoud et al. 2026 states its conditions (inputs in the
  abstraction's input set, $\Omega_\varepsilon(\varphi)$).
- **Results that change behaviour:** done (approved by the maintainer): `n_w_pairs` is
  refused with an explanation, and `LinearSystem.successor_box` handles infinite bounds.

## M1: Core records and contracts

Goal: lay the general core under the existing code. Each concept arrives with two working
instances. No computed result changes; every existing call keeps working.

| Item | Pull request | Done when | Status |
|---|---|---|---|
| M1.1 | **Guarantee, relation and abstraction records.** A `Guarantee` record (one claim, its assumptions with their origin, a confidence level, citations; it attaches to any result). A `Relation` record (kind from an open registry, the system written on the left, an output-matching rule, a precision record with $\varepsilon$ and $\delta$, a witness for $R$, an optional interface from abstract to concrete inputs). An `Abstraction` (concrete system, abstract system, an **optional** relation, guarantees, method), so that results that state no system relation fit the same record. The minimal system signature these need (state, input and output spaces, initial set, output map, time-domain object) and the set protocol with `Box` come with this item. Today's `SymbolicAbstraction` becomes the first abstraction: the chain $T_{\text{symb}} \preceq_{AS} T_{\text{data}} \preceq_{AS} T_{\text{sys}}$ of the thesis (Prop. 15, Thm. 3) gives the two relation instances. | The four existing models report their guarantee; the chain of an existing example reports its kind, direction, witness and assumptions; confidence levels combine by the union bound, with the source cited, and a chain with an uncertified estimated assumption reports that it is conditional (precisions such as ε and δ follow the composition rule of their own relation). | done [#23](https://github.com/anas-makdesi/ddma/pull/23) (refine and the relation falsifier follow in M1.1b) |
| M1.1b | **Controller refinement and the relation falsifier.** `refine(controller, abstraction)`, sound per the kind and direction of the relation (refuses kinds and sides that do not transfer controllers, such as a lower abstraction); a static controller through a functional witness, a dynamic one (carrying the abstract state) otherwise. `check_relation(abstraction, simulator, ...)`: a sampling falsifier that plays the conditions of a relation against a simulator and reports counterexamples. Python and MATLAB. | The refined controller of today's abstraction equals `Controller`; a lower abstraction is refused; the falsifier finds no counterexample for the true system of an example and refutes a wrong one; MATLAB gives the same inputs and counts. | done [#24](https://github.com/anas-makdesi/ddma/pull/24) |
| M1.2 | **Model contract.** A written protocol for set-valued models (one successor set per state and input set, with a box form), so that any model reaches `SymbolicAbstraction` through the generic kernel path; grid models keep their fast paths. | An abstraction built from a minimal simulating map equals the one from a partitioned simulating map on the same partition. | done [#25](https://github.com/anas-makdesi/ddma/pull/25) |
| M1.3 | **Finite input sets.** A minimal partition protocol with two instances, the rectangular grid and a finite set of points, and a `FiniteSet`; abstractions accept either for the inputs. (A point is not a degenerate grid cell in today's code, so this is a new type, not a special case.) | For a model constant in the input inside each cell, the cell centres give the same abstraction as the cells. | done [#26](https://github.com/anas-makdesi/ddma/pull/26) |
| M1.4 | **Data container.** A `TransitionData` record (states, inputs, successors, optional measured outputs) from which today's arrays are derived. Every function still accepts plain arrays. | Round trip with the existing array formats; MATLAB struct counterpart. | done [#27](https://github.com/anas-makdesi/ddma/pull/27) |
| M1.5 | **System classes.** Discrete-time and continuous-time state-space systems (with sampling), linear systems, and conversion from python-control (transfer functions through a realization), on the system signature of M1.1: outputs and an output map, an initial set, a time-domain object, and the disturbance and the measurement noise each as a set, a distribution or both. Dynamics are capabilities (point evaluation, set-valued successors, finite transitions), and sets need no box hull. A known system can produce data and can be abstracted from its model. The `Benchmark` record of M0.3 switches to these classes; its `System` and `Box` are provisional until then. | Two instances of a system: one known from a model, one known only from data, abstracted by the same code. | done: system classes [#28](https://github.com/anas-makdesi/ddma/pull/28) (done-when test passes); benchmark records on the core classes [#29](https://github.com/anas-makdesi/ddma/pull/29) |
| M1.6 | **Names in code.** The keywords for derivative bounds, the disturbance and the data target follow the M0.2 notation, with the old names kept as deprecated aliases for at least one minor release. | No test or example changes its output; deprecation warnings are tested. | done for Python [#30](https://github.com/anas-makdesi/ddma/pull/30); MATLAB struct fields done [#37](https://github.com/anas-makdesi/ddma/pull/37); MATLAB help-text argument names are a follow-up (below) |

## M2: External methods (deterministic and data-driven finite abstractions)

Goal: methods of other authors, each reproduced from its paper and compared with
ddma's own. M2.1 to M2.5 were the first order, chosen so that each method brings at most one
new kind of machinery; M2.6 onwards are the finite-abstraction methods of waves 1 to 4 and 7,
in wave order. MATLAB parity of each method is tracked on the [parity](guides/parity.md) page.

| Item | Pull request | Why here | Status |
|---|---|---|---|
| M2.1 | **Ajeleye, Lavaei, Zamani (L-CSS 2023)**: growth bounds from samples with Lipschitz bounds, deterministic guarantee. | Closest relative of `GrowthMap`; uses M1.2 and M1.3, and its experiments sample per cell, so the sampling interface (M2.2) lands before or with it. The cleanest first test of the method template, the reproduction rule and the comparison harness. | done: Python [#50](https://github.com/anas-makdesi/ddma/pull/50), harness registration [#55](https://github.com/anas-makdesi/ddma/pull/55), MATLAB [#53](https://github.com/anas-makdesi/ddma/pull/53), corrected bias R-0027 [#58](https://github.com/anas-makdesi/ddma/pull/58), exact constraints [#62](https://github.com/anas-makdesi/ddma/pull/62), maze benchmark and reach-avoid task [#56](https://github.com/anas-makdesi/ddma/pull/56), [#61](https://github.com/anas-makdesi/ddma/pull/61), grid optimisation (16) [#107](https://github.com/anas-makdesi/ddma/pull/107); Table I and Figs. 2 and 4 are in REPRODUCTION.md, "Not yet reproduced" |
| M2.2 | **Sampling interface.** Methods that choose their own samples (per cell and input) take a system instead of a fixed data set. | Needed by M2.3 and already used by M2.1's experiments. | harness part done [#55](https://github.com/anas-makdesi/ddma/pull/55) (`access="simulator"`, `view.simulate(x, u)`); done: Python core, one sample limit for every method [#342](https://github.com/anas-makdesi/ddma/pull/342) (`ddma.core.SampleMeter`, `compare(max_samples=)`); MATLAB planned |
| M2.3 | **Kazemi, Majumdar, Salamati, Soudjani, Wooding (NAHS 2024)**: scenario growth bounds with confidence $1-\beta$. | The first guarantee with a confidence level and an estimated quantity, which M1.1 must represent. Needs a linear-programming solver in both languages (decision in the thread). | Python done [#54](https://github.com/anas-makdesi/ddma/pull/54); corrected variant with a reviewed proof (R-0028) [#57](https://github.com/anas-makdesi/ddma/pull/57), [#59](https://github.com/anas-makdesi/ddma/pull/59); MATLAB open; Tables I to IV in REPRODUCTION.md, "Not yet reproduced" |
| M2.4 | **Gaussian-process regression** in ddma (posterior mean and a deterministic error bound), with MATLAB parity, without a heavy dependency. | Shared by M2.5 and M4.4. | done: Python [#253](https://github.com/anas-makdesi/ddma/pull/253) (`ddma.numerics.rkhs_regression`); MATLAB planned |
| M2.5 | **Hashimoto, Saoud, Kishida, Ushio, Dimarogonas (Automatica 2022)**: Gaussian-process symbolic abstraction with deterministic bounds. | Fits ddma's data model with a known part $g$; adds a learned model class that is not on a grid. | done: Python [#253](https://github.com/anas-makdesi/ddma/pull/253) (`ddma.methods.gp_abstraction`, R-0123); the example's printed settings admit no safe set, the control experiments run with corrected ones; MATLAB planned |
| M2.6 | **Reissig, Weber, Rungger (TAC 2017)**: growth-bound abstraction on a grid, feedback refinement. Wave 1, #13. | Model-based parent of M2.1 and M2.3, so the price of data can be measured. | done [#67](https://github.com/anas-makdesi/ddma/pull/67); SCOTS cross-check [#106](https://github.com/anas-makdesi/ddma/pull/106); patrol problem waits for MS.6 |
| M2.7 | **Coogan, Arcak (HSCC 2015)**: mixed-monotone abstraction, two evaluations per cell. Wave 1, #15. | Model-based parent of ddma's monotone data models. | done [#68](https://github.com/anas-makdesi/ddma/pull/68); traffic controller of Sec. 5.2 reproduced [#109](https://github.com/anas-makdesi/ddma/pull/109) |
| M2.8 | **Bounded-derivative abstraction of a known system** (Makdesi thesis 2023, Ch. 3; TAC 2024): the model track as a method of its own. Wave 1, #16. | Model-based parent of ddma's data models. | done [#69](https://github.com/anas-makdesi/ddma/pull/69), [#70](https://github.com/anas-makdesi/ddma/pull/70); Jacobian bounds for `dcdc_boost` and finite inputs [#95](https://github.com/anas-makdesi/ddma/pull/95) |
| M2.9 | **Successors from interval reachability** (Harapanahalli, Jafarpour, Coogan 2024; Meyer, Devonport, Arcak 2021; TIRA). Wave 2, #18. | Successor oracles reuse the grid kernel with another reachability tool. | done [#78](https://github.com/anas-makdesi/ddma/pull/78); MATLAB [#85](https://github.com/anas-makdesi/ddma/pull/85) |
| M2.10 | **Successors from set-based reachability** (CORA, JuliaReach). Wave 2, #17. | As M2.9, with outside tools and zonotopes. | done [#83](https://github.com/anas-makdesi/ddma/pull/83); zonotope transitions [#88](https://github.com/anas-makdesi/ddma/pull/88); grid-free verifiers [#89](https://github.com/anas-makdesi/ddma/pull/89) |
| M2.11 | **Pola, Girard, Tabuada (Automatica 2008)**: symbolic models of incrementally stable systems. Wave 3, #19. | First finite abstraction with an approximate bisimulation. | done [#92](https://github.com/anas-makdesi/ddma/pull/92) |
| M2.12 | **Pola, Tabuada (SICON 2009)**: alternating approximate bisimulation with disturbances. Wave 3, #20. | Adds disturbances to M2.11. | done [#93](https://github.com/anas-makdesi/ddma/pull/93) |
| M2.13 | **Girard, Pola, Tabuada (TAC 2010)**: switched systems. Wave 3, #21. | First switched systems (M6). | done [#94](https://github.com/anas-makdesi/ddma/pull/94) |
| M2.14 | **Zamani, Pola, Mazo, Tabuada (TAC 2012)**: symbolic models without stability assumptions. Wave 3, #22. | Drops the stability assumption of M2.11. | done [#96](https://github.com/anas-makdesi/ddma/pull/96) |
| M2.15 | **Hsu, Majumdar, Mallik, Schmuck (2018)**: multi-layered and lazy synthesis. Wave 4, #26. | Needs the partition core of M3.2. | done [#99](https://github.com/anas-makdesi/ddma/pull/99) |
| M2.16 | **Weber, Rungger, Reissig (TAC 2017)**: optimized cell shapes. Wave 4, #14. | Changes the grid, not the relation. | done [#100](https://github.com/anas-makdesi/ddma/pull/100) |
| M2.17 | **Ivanova, Saoud, Girard (2022)**: lazy synthesis for monotone systems. Wave 4, #27. | On-demand successors for monotone systems. | done [#101](https://github.com/anas-makdesi/ddma/pull/101) |
| M2.18 | **Devonport, Saoud, Arcak (CDC 2021)**: PAC-learned abstractions. Wave 7, #39. | Data-driven child of M2.6. | done: Python, the relation in [#215](https://github.com/anas-makdesi/ddma/pull/215), the method in [#221](https://github.com/anas-makdesi/ddma/pull/221); "more than 92 %" of the example not reproduced; MATLAB planned |
| M2.19 | **Lavaei, Frazzoli (L-CSS 2023)**: abstractions with guaranteed confidence. Wave 7, #40. | Data-driven child of M2.6. | done: Python [#220](https://github.com/anas-makdesi/ddma/pull/220), with a corrected version because the printed case studies do not hold; MATLAB planned |
| M2.20 | **Coppola, Peruffo, Mazo (Automatica 2026)**: abstractions by random exploration. Wave 7, #41. | Data-driven; no grid in the state space, states are recent outputs and inputs; relation kind `sampled_run_alternating_simulation` (right for most starts, whole runs). | done: Python [#233](https://github.com/anas-makdesi/ddma/pull/233) (`ddma.methods.random_exploration`, R-0105), mountain car within 8 %; the linear example's counts and the two-stage design not reproduced; Props. 24 and 27 of the source are false as printed, corrected versions are new and unproven; MATLAB planned |
| M2.21 | **Banse et al. (L4DC 2023)**: memory-dependent abstractions from output trajectories. Wave 7, #42. | Data-driven, no model-based parent; no relation (the source gives no guarantee). | done: Python [#232](https://github.com/anas-makdesi/ddma/pull/232) (`ddma.methods.memory_markov`, R-0106), Figs. 4 to 6 reproduced; Prop. 6 and Thm. 8 of the source are false as written; not in the comparison; MATLAB planned |
| M2.22 | **Other estimators of Jacobian, Lipschitz and disturbance bounds** from data, each with its stated confidence. Not a wave item. | Inputs of M2.1, M2.3 and the data models; measures where the price of data comes from. | done [#71](https://github.com/anas-makdesi/ddma/pull/71), [#82](https://github.com/anas-makdesi/ddma/pull/82) |
| M2.23 | **Mathiesen, Vertovec, Fabiano, Laurenti, Abate (2025)**: certified neural approximations of nonlinear dynamics. Wave 8, first method. | A network with a proven error replaces the dynamics; its bounds on boxes serve the later neural methods. | done: Python [#222](https://github.com/anas-makdesi/ddma/pull/222); dReal columns, the authors' own networks and the compression example not reproduced; MATLAB planned |
| M2.24 | **Adams, Lahijanian, Laurenti (L-CSS 2022)**: networks with Gaussian noise as dynamics, goals on finite runs. Wave 8. | Interval models of a random system whose dynamics are networks; reuses the network bounds of M2.23 and the interval models of M4.3. | done: Python [#242](https://github.com/anas-makdesi/ddma/pull/242) (`ddma.methods.stochastic_network`, `ddma.synthesis.finite_traces`, R-0113); Experiment 2 regenerated with own networks and the printed covariance read as a standard deviation; Experiments 1 and 3, numbers of states and run times not reproduced; not in the comparison harness yet; MATLAB planned |
| M2.25 | **Majumdar, Salamati, Soudjani (ACM TECS 2023)**: networks that store a grid abstraction and its controller. Wave 8. | The network replaces the table of transitions, not the dynamics; it is compared with the abstraction at every pair, so no transition of an enabled pair is lost. | done: Python [#243](https://github.com/anas-makdesi/ddma/pull/243) (`ddma.methods.network_compression`, R-0111); Tables 2 to 4 regenerated with own, smaller networks; very small errors of Table 3 for the larger cars and exact controllers of Table 4 not reproduced ([REPRODUCTION.md](REPRODUCTION.md)). MATLAB: planned. |
| M2.26 | **Abate, Edwards, Giacobbe (NeurIPS 2022)**: neural abstractions as piecewise affine systems, with the error per piece of Edwards, Giacobbe, Abate (QEST 2023). Wave 8. | Linear pieces of a network with proven errors, and sets over a time horizon from affine bounds, also usable without a network. | done: Python [#244](https://github.com/anas-makdesi/ddma/pull/244) (`ddma.methods.neural_regions`, `ddma.methods.inclusion_tube`, R-0112); SpaceEx, Flow\* and dReal runs not reproduced; MATLAB planned |
| M2.27 | **Edwards, Giacobbe, Abate (QEST 2023)**: neural abstractions with constant pieces and with a sigmoid layer. Wave 8. | Three network shapes with proven errors, compared on the systems of the source. | done: Python [#245](https://github.com/anas-makdesi/ddma/pull/245) (`fit_step_network`, `grid_regions`, R-0112); PHAVer, SpaceEx, Flow\* and dReal runs and times not reproduced; MATLAB planned |
| M2.28 | **Nadali, Zhong, Trivedi, Zamani (arXiv 2024)**: networks that move a controller from one system to another. Wave 8. | One network relates the states of two given systems, a second one turns the inputs of one into inputs of the other; the theorem is corrected, and a proof with checked multipliers replaces samples when the equations are known. | done: Python [#251](https://github.com/anas-makdesi/ddma/pull/251) (`ddma.methods.neural_simulation`, `ddma.methods.network_training`, R-0114); vehicle example not reproduced; not in the comparison; MATLAB planned |
| M2.29 | **Nadali, Trivedi, Zamani (NeuS 2025)**: networks that move a controller from one random system to another. Wave 8. | The printed conditions exclude each other; the corrected version bounds the probability that the outputs stay close for a set number of steps, proven over all states with the exact average over Gaussian noise. | done: Python [#252](https://github.com/anas-makdesi/ddma/pull/252) (`ddma.methods.stochastic_neural_simulation`, R-0115; relation kind `stochastic_simulation_function` now also in discrete time); printed probabilities, 3D-5D vehicle and marine vessel not reproduced; not in the comparison; MATLAB planned |
| M2.30 | **Abate, Giacobbe, Schnitzer (CAV 2024)**: bisimulations of integer programs, learned as decision trees and proven by a solver. Wave 8. | Runs may stutter: a program that needs many steps to leave a class still gets a small finite model, with ranking functions that show it leaves. | done: Python [#248](https://github.com/anas-makdesi/ddma/pull/248) (`ddma.methods.bisimulation_learning`, `ddma.methods.integer_program`, R-0117), optional solver Z3; nuXmv, CPAChecker and Ultimate runs not reproduced; programs with choices: M2.35; MATLAB planned |
| M2.31 | **Yang, Mo, Tran, Xiang (ACC 2024)**: a finite graph of cells for a network model, with cells from the samples. Wave 8. | Formulas of computation tree logic on finite abstractions, with the answers yes, no and undecided, and proofs that no run stays in a set of cells; both usable by every grid method. | done: Python [#247](https://github.com/anas-makdesi/ddma/pull/247) (`ddma.methods.network_transitions`, `ddma.synthesis.ctl`, R-0118); training of the networks and runs of the NNV toolbox not reproduced; MATLAB planned |
| M2.33 | **Reed, Laurenti, Lahijanian (arXiv 2025)**: verification of a system with many states on a grid of the latent space of a convex encoder. Wave 8. | The first abstraction whose cells are preimages of a learned map, and proven error bounds for Gaussian process regression, which M2.4 and M2.5 can reuse. | done: Python [#249](https://github.com/anas-makdesi/ddma/pull/249) (`ddma.methods.latent_abstraction`, `ddma.numerics.gaussian_process`, R-0120), with corrected goal regions; the learned kernels, the controller of the 26-state example and all times not reproduced; MATLAB planned |
| M2.34 | **Delgrange, Nowé, Pérez (AAAI 2022)**: a small random model learned from a reinforcement learning controller, with a new controller on it. Wave 8. | The first finite random model of a learned controller, with checks of how far its answers can be from those of the system; the learning part runs without a deep learning library and can be reused. | done: Python [#250](https://github.com/anas-makdesi/ddma/pull/250) (`ddma.methods.latent_model`, `ddma.methods.latent_training`, R-0121), with a corrected constant for rewards; LunarLander, the collapse with a plain memory and the Pendulum with the printed settings not reproduced; the 2023 paper of the same authors is M2.36; MATLAB planned |
| M2.35 | **Abate, Giacobbe, Micheletti, Schnitzer (CAV 2025)**: M2.30 for programs with several possible next states. Wave 8. | Formulas that speak of some run or of every run (CTL* without next), answered for all integers; conditions on one state at a time instead of pairs. The checker works on any finite graph. | done: Python [#256](https://github.com/anas-makdesi/ddma/pull/256) (`ddma.methods.branching_bisimulation`, `ddma.synthesis.ctl_star`, R-0122); all programs of Tables 3 to 5 proven, one formula of three programs open; nuXmv, Ultimate, CPAChecker and T2 runs not reproduced; MATLAB planned |
| M2.36 | **Delgrange, Nowé, Pérez (ICLR 2023)**: the model of M2.34 learned with transport costs. Wave 8. | Learns good controllers for CartPole and MountainCar with fewer steps, and transition probabilities without counting; the checks of M2.34 apply unchanged. | done: Python [#268](https://github.com/anas-makdesi/ddma/pull/268) (`ddma.methods.latent_transport`, R-0131), with own settings; the learned probabilities answer questions badly, counted ones do better; LunarLander, the Pendulum's good return, CartPole's small loss and the printed settings not reproduced; MATLAB planned |
| M2.37 | **Calbert, Mattenet, Girard, Jungers (HSCC 2024)**: controllers that need only the measured state, also when it lies in several cells. Wave 10, methods catalogue #119. | An abstract input may be a feedback inside a cell, not only a constant input; cells may overlap. | done: Python [#294](https://github.com/anas-makdesi/ddma/pull/294) (`ddma.methods.memoryless_concretization`, R-0147), no core change; Theorem 4 of the source is false as printed, corrected; both examples reproduced; in the comparison; MATLAB planned |
| M2.38 | **Ait Si, Girard, Saoud (preprint 2026)**: how much extra disturbance a finished grid controller tolerates. Wave 10, methods catalogue #203. | One number per cell and input, for safety, reachability, persistence and recurrence; the controller stays as it is. | done: Python [#293](https://github.com/anas-makdesi/ddma/pull/293) (`ddma.methods.robustness_margins`, R-0148), no core change; Propositions 5 and 7 of the source hold only for the inputs that the controller uses, corrected; Table II reproduced for the new margins, not for the older ones, the robot in part; MATLAB planned |
| M2.39 | **Zamani, Mazo, Khaled, Abate (TCNS 2018)**: control over a network with delays and lost packets. Wave 10, methods catalogue #61. | Any grid model of a plant can be used behind a network; the controller works from late packets. | done: Python [#295](https://github.com/anas-makdesi/ddma/pull/295) (`ddma.methods.networked_control`, comparison method `ddma.networked.reach`, R-0149), no core change; the source uses state packets one period too early and its Theorem 5.1 is false in general, both corrected; robot of Table 1 and its run reproduced, double integrator, vehicles, run times and OMNeT++ simulations not; MATLAB planned |
| M2.40 | **Zamani, Tkachev, Abate (DEDS 2017); Girard, Gössler (Acta Informatica 2020)**: finite models without a grid, whose states are the last modes. Wave 10, methods catalogue #246. | The size depends on the number of modes and on how fast the system forgets, not on its dimension; sequences are only as long as the goal needs. | done: Python [#321](https://github.com/anas-makdesi/ddma/pull/321) (`ddma.methods.input_sequences`, `ddma.methods.adaptive_sequences`, comparison method `ddma.adaptive_sequences.safety`, R-0150), no core change; Algorithm 2 of the 2020 paper can miss start states as printed, corrected; Fig. 6 and the printed schedules reproduced, Table 1 not; the tool QUEST (Jagtap, Zamani 2017) not built, no open copy; MATLAB planned |
| M2.41 | **Pola, Pepe, Di Benedetto, Tabuada (SCL 2010)**: finite models of systems with time delays. Wave 10, methods catalogue #60. | A finite model whose states are pieces of trajectory, with a computed precision, on which ddma's controllers work. | done: Python [#292](https://github.com/anas-makdesi/ddma/pull/292) (`ddma.methods.time_delay`, R-0151), no core change; explicit stability bounds from Jacobian bounds, unknown and varying delays; Theorem 5.2 of the source is false as stated, its algorithm is right; example of the authors' 2015 follow-up reproduced in part; MATLAB planned |
| M2.42 | **Coppola, Schnitzer, Giacobbe, Abate, Mazo (arXiv 2025)**: finite models of known systems without inputs, with an error bound per state. Wave 10, methods catalogue #136. | The user says how large the error may be at each place; every model is proven by Z3 on exact numbers. | done: Python [#296](https://github.com/anas-makdesi/ddma/pull/296) (`ddma.methods.multiresolution_bisimulation`, R-0152), no core change; Theorem 2 of the source is too general as printed, corrected; Examples 1 to 3 exactly, 30, 200, 300 and 400 states as printed, 162 against 171; not reproduced: the column of Tazaki and Imura in Table I, Figs. 5 to 8, times; not in the comparison (no inputs); MATLAB planned |
| M2.43 | **Lützow, Kochenderfer, Althoff (arXiv 2026)** and **Lützow, Althoff (TAC 2026)**: the smallest uncertainty sets with which a model explains all recorded runs. Wave 11, methods catalogue #229. | Models with sets learned from runs, without a noise bound, and a probability for new runs. | done: Python [#301](https://github.com/anas-makdesi/ddma/pull/301) (`ddma.methods.conformant_identification`, R-0153), no core change; three conformance relations, linear, nonlinear and input-output models, unknown linear models for single steps; not reproduced: genetic programming, robot and vehicle data, run times; MATLAB planned |
| M2.44 | **Samari, Zaker, Lavaei (L4DC 2025)**: control of an unknown polynomial system from one short recording. Wave 11, methods catalogue #104. | A feedback, a simulation function and a finite model from a few transitions without noise, on which ddma's controllers work with inputs that stay in the allowed set. | done: Python [#299](https://github.com/anas-makdesi/ddma/pull/299) (`ddma.methods.data_interface`, R-0154), no core change; Theorem 2 of the source is false as stated (input set) and corrected; the second trajectory and the experiments at every lattice point are not needed; the source's recordings and runs not reproduced; MATLAB planned |
| M2.45 | **Samari, Nejati, Lavaei (CDC 2025)** and **Samari, Sandberg, Johansson, Lavaei (TAC 2026, CDC 2026)**: reduced models found from recorded data, with a proven error bound. Wave 11, methods catalogue #143. | A small model, a feedback that makes the real system follow it, and a bound that holds for every system that fits the noisy data. | done: Python [#300](https://github.com/anas-makdesi/ddma/pull/300) (`ddma.methods.data_reduced_models`, R-0155), no core change; the error bound of the first source (Theorem 2.5) misses a square root and is corrected; the example with 25 states and the SCOTS controllers not reproduced; MATLAB planned |
| M2.46 | **Aspeel, Özay (IFAC-PapersOnLine 2024)**: affine models with extra states (Koopman-like) and which one covers which. Wave 11, methods catalogue #122. | Models of different dimensions can be compared, with a proof for every yes and no; controllers carry over. | done: Python [#297](https://github.com/anas-makdesi/ddma/pull/297) (`ddma.methods.lifted_systems`, `ddma.numerics.polynomials`, R-0156), no core change; the "only if" of the source's Theorem 7 needs a bounded error set; MATLAB planned |
| M2.47 | **Swikir, Zamani (Automatica 2019)** and **Saoud, Jagtap, Zamani, Girard (TCNS 2021)**: finite abstractions of a network, one small one per part. Wave 12, methods catalogue #70 with #264. | Networks far too large for one grid are controlled part by part, with one error bound for the whole network. | done: Python [#311](https://github.com/anas-makdesi/ddma/pull/311) (`ddma.methods.small_gain`, `ddma.methods.approximate_composition`, R-0157), no core change; Theorem 4.1 of the second source is false and Theorem 5.6 fails for a positive tolerance, the gain of the rooms and the second feedback of the first source are wrong, all corrected; in the comparison; not reproduced: DC microgrid (data not printed), traffic at the printed grid size, dissipativity surfaces of Figs. 2 and 4, curves of Fig. 3, run times; MATLAB planned |
| M2.48 | **Meyer, Girard, Witrant (IEEE TAC 2018)**: safety control by parts that may model some states of their neighbours. Wave 12, methods catalogue #71. | Parts that see their neighbours keep far more of the safe set than parts that do not, at a cost that grows with the size of a part only. | done: Python [#308](https://github.com/anas-makdesi/ddma/pull/308) (`ddma.methods.overlapping`, R-0158), no core change; Table I reproduced except one entry (145,200 cells, printed 145,180); MATLAB planned |
| M2.49 | **Saoud, Girard, Fribourg (Automatica 2021)**: contracts between the parts of a network in continuous time. Wave 12, methods catalogue #72 (first part). | Large continuous-time networks are proven safe by checking one part at a time. | done: Python [#303](https://github.com/anas-makdesi/ddma/pull/303) (`ddma.methods.continuous_contracts`, R-0159), no core change; Theorem 3 and Proposition 4 of the source's preprint are false for state sets that contain boundary points, corrected; not built: small-gain results (Thms. 4, 5), contracts on whole signals, search for the boxes; not in the comparison; MATLAB planned |
| M2.50 | **Kim, Arcak, Zamani (HSCC 2018)**, read in **Kim, Arcak (arXiv 2018)** and **Kim, Arcak, Seshia (CAV 2019)**: finite abstractions built from modules. Wave 12, methods catalogue #263. | A system is taken apart into small pieces that are gridded one by one and joined again, so that grids with $10^{14}$ transitions and more can be used for control. | done: Python [#312](https://github.com/anas-makdesi/ddma/pull/312) (`ddma.methods.modular_abstraction`, `ddma.numerics.decision_diagrams`, R-0160), no core change; a quantity that several states share is hidden once, which leaves fewer transitions than in the source; the HSCC paper was not openly available, so its two examples are not reproduced; MATLAB planned |
| M2.51 | **Samari, Nejati, Lavaei (IEEE TAC 2026)**: one symbolic model per agent of a large network with unknown agents and couplings. Wave 12, methods catalogue #178. | Networks of thousands of agents are controlled from runs of single agents, without a small-gain condition. | done: Python [#307](https://github.com/anas-makdesi/ddma/pull/307) (`ddma.methods.sampled_network`, R-0161), no core change; the condition of the source says nothing about the precision, so ddma computes it itself; rooms in closed loop not reproduced (coefficients not printed); MATLAB planned |
| M2.52 | **Nilsson, Ozay (IEEE TAC 2020)**: many identical systems that share limits on how many of them are in a mode or a place. Wave 12, methods catalogue #247. | Thousands of systems are planned together through the numbers of systems per state, with a proof for every yes and no; the effort does not grow with their number. | done: Python [#309](https://github.com/anas-makdesi/ddma/pull/309) (`ddma.methods.counting_control`, R-0163), no core change; the claim of the source that all numbers can be divided by a common factor is false for whole numbers in one direction, two proofs are repaired; not built: a feedback version; MATLAB planned |
| M2.53 | **Pirastehzad, van der Schaft, Besselink (TAC 2024 and TAC 2026)**: two linear systems compared by an error that is measured against the energy of the inputs. Wave 13, methods catalogue #158. | Abstractions whose error grows with the input instead of being one fixed distance. | core part and method of 2024 done: Python [#304](https://github.com/anas-makdesi/ddma/pull/304), [#319](https://github.com/anas-makdesi/ddma/pull/319) (`ddma.core.EnergyBound`, relation kinds `energy_similarity` and `energy_abstraction`, R-0164); `ddma.methods.energy_similarity`; the method of the 2026 paper is M2.61; MATLAB: table of the kinds only |
| M2.54 | **Le Coënt, Fribourg (CyPhy 2019)**: plans for reaction-diffusion equations, such as heat along a rod, on a grid of space points. Wave 13, methods catalogue #268. | A partial differential equation reduced to a system ddma can plan for, and a proof for one plan on a much finer space grid. | done: Python [#306](https://github.com/anas-makdesi/ddma/pull/306) (`ddma.methods.reaction_diffusion`, R-0165), no core change; Theorem 3 of the source is false and corrected; the distance to the equation itself is not bounded; Tables 1 and 2 not reproduced number by number; MATLAB planned |
| M2.55 | **Ghasemi, Sadraddini, Belta (HSCC 2020)**, with the longer version (Automatica 2024): search for contracts between the parts of a linear network in discrete time. Wave 12, methods catalogue #72 (second part). | The sets that the parts promise each other, and one controller per part that reads its own state only, are found by linear programs. | done: Python [#313](https://github.com/anas-makdesi/ddma/pull/313) (`ddma.methods.contract_search`, R-0167), no core change; Theorem 2 of the 2020 paper scales the centres of the sets, corrected; boxes for what a part receives keep the single program linear; in the comparison; not reproduced: the upper edge of Fig. 1, run times of Table 1, set shapes of Fig. 2, the largest networks, Case Studies 1, 2 and 4 of the 2024 version; MATLAB planned |
| M2.56 | **Reis, Virnik (SICON 2009)**: balanced truncation that keeps a positive system positive. Wave 13, methods catalogue #286. | A small model of water levels, concentrations or numbers of animals that is never negative, with a proven bound of the output error, also when some equations are algebraic. | done: Python [#323](https://github.com/anas-makdesi/ddma/pull/323) (`ddma.methods.positive_reduction`); MATLAB planned |
| M2.57 | **Kawano, Besselink, Scherpen, Cao (IEEE TAC 2020)**: smaller models of monotone systems from their steady states for constant inputs. Wave 13, methods catalogue #266. | A small model that stays monotone, from a few runs of the system; the states that matter are found from data. | done: Python [#318](https://github.com/anas-makdesi/ddma/pull/318) (`ddma.methods.dc_gain_reduction`, R-0169), no core change; Theorem 3.5 "only if" of the source is false, corrected; deleting states is in the comparison of reduced controllers; not reproduced: Figs. 6 and 7 (neural network) and the heights in Fig. 8; no error bound for joined states; MATLAB planned |
| M2.58 | **Burohman, Besselink, Scherpen, Camlibel (IEEE TAC 2023)**: balanced truncation of a linear system known only from noisy data. Wave 13, methods catalogue #259. | A small model, and bounds of its distance to the real system that hold for every system that fits the data; plans computed on the small model. | done: Python [#316](https://github.com/anas-makdesi/ddma/pull/316) (`ddma.methods.data_balanced_truncation`, R-0170); MATLAB planned |
| M2.59 | **Besselink, van de Wouw, Nijmeijer (CDC 2009, IEEE TAC 2012)**, read in Besselink's thesis (2012): reduced models of large linear systems with a small nonlinear part. Wave 13, methods catalogue #280. | A small model of a system such as a beam on a nonlinear support, with a proven bound of the output error. | done: Python [#314](https://github.com/anas-makdesi/ddma/pull/314) (`ddma.methods.lure_reduction`, R-0171), no core change; Theorem 4.9, Table 4.1 and eq. (3.34) of the thesis corrected; the examples of the papers and the beam with a gap (Sec. 5.7) not reproduced; MATLAB planned |
| M2.60 | **Niu, Girard, Scarciotti (arXiv 2026)** and **Niu, Shakib, Scarciotti (CDC 2025)**: a nonlinear system controlled through a smaller one. Wave 13, methods catalogue #160. | A controller for few states runs a system with many, with a proven bound on the output error. | done: Python [#317](https://github.com/anas-makdesi/ddma/pull/317) (`ddma.methods.nonlinear_hierarchical_control`, R-0172), no core change; equation (40) and Remark 10 of the source are wrong, its theorems are right; bounds smaller by a factor of the square root of 2, and for one planned motion; not reproduced: the input of Fig. 7 as printed, the gains and Fig. 10 of the 2025 paper; not in the comparison (no task for following an output in continuous time); MATLAB planned |
| M2.61 | **Pirastehzad, van der Schaft, Besselink (IEEE TAC 2026)**: a large linear system controlled through a small one, with the error measured against the energy of the signals. Wave 13, methods catalogue #158 (second part). | A controller for one or two states runs a circuit with 21, with a proven bound on the energy of the output error. | done: Python [#322](https://github.com/anas-makdesi/ddma/pull/322) (`ddma.methods.energy_abstraction`, R-0164), no core change; the source's definition also accepts useless small models, ddma's search avoids them by default; MATLAB planned |
| M2.62 | **Gleizer, Mazo (HSCC 2021 and IEEE L-CSS 2021)**: when an event-triggered controller samples, and how often on average. Wave 14, methods catalogue #76. | Finite models of sampling times, where the length of a step is decided by the state. | done: Python [#329](https://github.com/anas-makdesi/ddma/pull/329) (`ddma.methods.event_triggered_traffic`, `ddma.synthesis.mean_cycle`, R-0182), no core change; small errors in the sources corrected; not reproduced: one count of states (84, printed 109), five of the nine columns with three states of the journal version; not in the comparison (computes no controller); MATLAB planned |
| M2.63 | **Girard, Martin (IEEE TAC 2012)**: reach a target and stay in it with a controller that changes at cell borders. Wave 14, methods catalogue #66. | The first controller built on the hybrid part of the core, with steps that end at an event. | done: Python [#333](https://github.com/anas-makdesi/ddma/pull/333) (`ddma.methods.simplex_control`, R-0183), no core change; the pendulum's table reproduced with another choice of one matrix than printed; not in the comparison yet (needs a closed loop in continuous time); MATLAB planned |
| M2.64 | **Alur, Dill (TCS 1994)**: timed automata, checked on the finite automaton of clock regions. Wave 14, methods catalogue #43. | The first finite model that keeps the order of events and forgets the times. | done: Python [#335](https://github.com/anas-makdesi/ddma/pull/335) (`ddma.methods.timed_automata`, `ddma.synthesis.emptiness`, R-0184); core: relation kind `time_abstract_simulation`; two figures of the source corrected; not in the comparison (computes no controller); zones not built; MATLAB planned |
| M2.65 | **Asarin, Dang, Girard (Acta Informatica 2007)**: a nonlinear system replaced by simple ones on a mesh, and its reachable set for all times. Wave 14, methods catalogue #50. | The approximation behind the controllers on simplices (M2.63), here for analysis without control. | done: Python [#339](https://github.com/anas-makdesi/ddma/pull/339) (`ddma.methods.hybridization`, R-0218), no core change; three statements of the source corrected; one figure only roughly reproduced (an input voltage is not printed); in the comparison; MATLAB planned |
| M2.66 | **Behrmann, Bouyer, Larsen, Pelánek (STTT 2006)**: which locations of a timed automaton can be reached, with sets of clock readings (zones). Wave 14, methods catalogue #44. | The same exact answer as with clock regions from far fewer states, whatever the size of the constants. | done: Python [#338](https://github.com/anas-makdesi/ddma/pull/338) (`ddma.methods.clock_zones`, R-0220), no core change; reachability only, endless runs stay with M2.64; one printed procedure of the source corrected (not used by ddma); Table 2 only in its order (its models are not printed); not in the comparison (computes no controller); MATLAB planned |
| M2.67 | **Habeeb, Gupta, Prabhakar (IEEE TCAD 2024)**: do two neural controllers of one plant behave almost the same? Wave 8, methods catalogue #199. | A checked controller can be retrained or made smaller without a new analysis of the loop. | done: Python [#343](https://github.com/anas-makdesi/ddma/pull/343) (`ddma.methods.controller_conformance`, R-0222, R-0223); the condition that both runs stay where the controllers were compared is checked; six printed bounds of the source corrected; not in the comparison (compares two given controllers); MATLAB planned |
| M2.68 | **Core: several jumps in one step.** A hybrid system may change its mode more than once within one step of fixed length, up to a limit the user sets. | A heater that its thermostat turns off and on again within a step of two minutes. | done: Python [#344](https://github.com/anas-makdesi/ddma/pull/344) (`StepRule(max_jumps=)`, `inside="tubes"`, R-0230); the controller still orders at most one jump per step; step lengths decided by the system: M2.73; MATLAB planned |
| M2.69 | **Core: distances that forgive small delays.** A real system that does the same as its model, only a little late or early, is compared event with event, with separate limits for late and early. | A gate that must close within 5 s after the alarm and may be 0.3 s late has to close within 4.7 s in the model; ddma computes such deadlines. | done: Python [#348](https://github.com/anas-makdesi/ddma/pull/348) (`ddma.core.with_clock`, `ddma.core.TimeTolerance`, `ddma.core.TimedFormula`, R-0236 to R-0238); first method on it: M2.76; open: one clock per part, events that change their order; MATLAB planned |
| M2.70 | **Core: contracts with a time limit.** The parts of a network promise each other a timetable, a deadline, or "back within 10 minutes each time". With the method of Apaza-Perez, Girard (CDC 2021), which finds such timetables. | Two rooms that start cold can rely on each other: each promises to be warm in time. | done: Python [#349](https://github.com/anas-makdesi/ddma/pull/349) (`ddma.core.Promise`, `ddma.methods.promise_control`, `ddma.methods.attractivity_contracts`, R-0239); contracts made of boxes as before; "some day" without a limit is refused; nothing is owed after a broken promise; Fig. 1 reproduced when every room is a part of its own; promises with a probability: M2.72; promises found by a search: M2.74; MATLAB planned |
| M2.71 | **Core: readings that come late or never.** A controller that is proven safe although its sensor has an error and a reading arrives a few steps late, or is lost in a known pattern such as "never two in a row". With the method of Yang, Ozay (ADHS 2021) for lost readings. | A car that follows another one: 85.3 % of the starts are proven safe with every reading at once, 59.5 % with readings up to 1 s late. | done: Python [#351](https://github.com/anas-makdesi/ddma/pull/351) (`ddma.methods.late_readings`, `ddma.core.ReadingLosses`, `ddma.methods.late_readings.LostReadings`, R-0266); delays count in whole steps; reach goals with lost readings are sufficient only; delays shorter than a step: M2.77; Example 4 of Yang, Ozay not reproduced; MATLAB planned |
| M2.72 | **Core: promises with a probability.** Each random part of a network promises something for a whole run with a probability, for example "comfortable all day on 99 of 100 days", and ddma computes with which probability all parts keep their promises together. After Lavaei et al. (IEEE OJCSYS 2023) and Kazemi et al. (AAAI 2024). | 100 rooms in a ring from the model of one room: all stay comfortable for 10 steps with probability at least 0.92. | done: Python [#353](https://github.com/anas-makdesi/ddma/pull/353) (`Contract(probability=, horizon=)`, `ddma.core.joint_probability`, `ddma.methods.random_promise_control`, R-0241); a product when the noise of the parts is independent, one minus the sum of the failures when it may be shared; whole runs of known length only; the learned controllers of both papers not reproduced; no entry in the comparison yet; Hampus, Nyberg 2026 not read; MATLAB planned |
| M2.73 | **Core: steps whose length the system decides.** A step ends when a condition on the state holds, not after a fixed time. The finite model knows the shortest and the longest duration of each step, so a time to the target can still be proven. | A thermometer reports only after a change of 1 °C: a room gets from 16 °C to between 19.5 and 21 °C with at most 4 readings, in at most 8.0 minutes. | done: Python [#352](https://github.com/anas-makdesi/ddma/pull/352) (`ddma.core.EventRule`, `ddma.core.event_system`, `ddma.methods.event_steps`, R-0275); results count readings, goals in minutes do not carry over; the example of Ding, Hashimoto, Takai 2023 and an entry in the comparison: M2.78; the example of Sharifi Kolarijani, Mazo 2018: M2.86; MATLAB planned |
| M2.74 | **Core: promises found by a search.** The user gives one goal per part of a network; ddma finds promises inside the goals that fit together, a controller for each part and the proof for the network. After Eqtami, Girard (ECC 2019) and, for one pass, Saoud, Girard, Fribourg (IEEE TAC 2021). | Two parts that disturb each other cannot both use their whole goal; ddma finds 80 % for each, or 100 % and 50 % when the first counts twice. | done: Python [#354](https://github.com/anas-makdesi/ddma/pull/354) (`ddma.methods.promise_search`, `sees` in `ddma.methods.promise_control`, R-0240); equal shares by default; one row of a table of the 2021 paper not reproduced (98 % printed, 83 % in ddma); next: negotiated promises that are no sizes, sizes for promises with a probability; MATLAB planned |
| M2.75 | **Core: controllers that see only noisy readings.** The state is hidden; the controller sees after each step a reading that is wrong with a known probability, or one known only as a range. ddma finds a small table (which input, which line next) and proves for each starting state how often it succeeds. | A robot that thinks it is in room A with 70 % and reads the door sign right in 85 % of the looks takes the right exit in 90.1 % of the runs when it looks twice. | done for finite models: Python [#357](https://github.com/anas-makdesi/ddma/pull/357) (`ddma.core.ReadingModel`, `ddma.synthesis.noisy_readings`, PRISM check, R-0234); goals within N steps only; real systems: M2.80; next: goals without a time limit; MATLAB planned |
| M2.76 | **Switches that come late.** Kido, Sedwards, Hasuo (ADHS 2018): how far a switched system drifts from its model when it changes its mode a little late, and a controller that allows for it. With Kader, Girard, Saoud (ADHS 2018) for goals with deadlines. | A voltage converter whose switch may react 0.0002 late (period 0.5): the total error is 0.024, half of it from the delay, and ddma finds a controller that keeps the converter in its safe set. | done: Python [#358](https://github.com/anas-makdesi/ddma/pull/358) (`ddma.methods.late_switches`, `ddma.late_switches.safety`, R-0292); one common Lyapunov function and affine modes; the converter controller of the paper cannot exist with its numbers, a constant and a formula corrected; next: tighter bounds for slowly decaying systems; MATLAB planned |
| M2.77 | **Core: delays shorter than a step.** A new input starts to act an unknown moment after the reading, within the same step; until then the old one goes on. The controller remembers its last input. With the method of Liu, Ozay (NAHS 2016) for comparison. | The car that follows another one: 83.5 % of the starts are proven safe with inputs up to 0.1 s late; before, every delay counted as a full second, 59.5 %. | done: Python [#359](https://github.com/anas-makdesi/ddma/pull/359) (`ddma.methods.short_delays`, R-0267); works with sensor errors, lost readings and whole steps of delay; needs a model in continuous time; the largest delay of the paper (0.15 s) not reproduced, ddma reaches 0.125 s with its form and 0.255 s with memory; MATLAB planned |
| M2.78 | **Measures against an epidemic, decided again when the state has changed.** Ding, Hashimoto, Takai (NAHS 2024): a finite model whose steps end when the infected share has changed by a threshold, and a controller that chooses the measure and the threshold. With an entry in the comparison for steps that end at an event. | With 55 x 50 cells, 36.8 % of the starts are proven to reach the target with a new decision every day, and 95.4 % with a decision when the state has changed. | done: Python [#360](https://github.com/anas-makdesi/ddma/pull/360) (`ddma.methods.event_lines`, `ddma.event_steps.reach`, benchmark C12, R-0276); from the five starts of the paper the target is reached and kept; a gap in Theorem 1 of the paper closed; its comparison with optimal control not reproduced; MATLAB planned |
| M2.79 | **Core: a common base for certificates.** A set of states, or of pairs of states, that is never left, proven by one inequality on one step. Lyapunov, barrier and simulation functions are cases of it; relations and the safe cells of a grid are read in the same way. | For x⁺ = 2x + u + w with \|u\| ≤ 5 and \|w\| ≤ 1, some input always keeps \|x\| ≤ 4, and none keeps \|x\| ≤ 5; ddma proves both. | done: Python [#362](https://github.com/anas-makdesi/ddma/pull/362) (`ddma.core.check_certificate`, `ddma.core.Decrease`, `ddma.core.invariant_set`, R-0295); it checks a given function and does not search for one; monotone systems: M4.42; matrix inequalities: M2.84; polynomials: M4.43; open: continuous time and averages in the check; MATLAB planned |
| M2.80 | **Core: real systems seen through noisy readings.** The state and the reading are real numbers and the reading has a random error. ddma cuts the state into cells, finds a controller that uses only the readings, and proves how often it succeeds on the real system, from every state of a cell. With the heated room of Lesser, Oishi (IEEE TAC 2017). | A room that should stay between 17.5 and 22 °C for five steps, with a thermometer that is off by about 1 °C: at least 90.4 % proven, 90.8 % in simulation. | done: Python [#361](https://github.com/anas-makdesi/ddma/pull/361) (`ddma.core.NoisySensor`, `ddma.core.sensed_abstraction`, `ddma.synthesis.noisy_systems`, R-0233); goals within N steps, few state coordinates; how often the heater of the paper obeys is fitted to its Fig. 1(a), its second method not reproduced; larger linear systems: M2.85; MATLAB planned |
| M2.81 | **Core: how far two random systems are apart.** One number for a whole run of N steps: the chance that the outputs ever differ by more than a limit, the average of the largest gap, or a cost of your own. Exact for two small finite models; three kinds of relation in ddma are read as the same number. | Two fans that fail with 1.2 % and 1.0 % per step behave differently at some point of 60 steps with a chance of 11 %. | done for finite models: Python [#363](https://github.com/anas-makdesi/ddma/pull/363) (`ddma.core.random_distance`, `ddma.core.gap_chances`, `ddma.core.relation_distance`, R-0242, R-0243); known in the literature without inputs, new only with inputs and disturbances; no entry in the comparison; linear systems with Gaussian noise and goals carried over: M2.87; chains of distances: M2.89; MATLAB planned |
| M2.82 | **Core: one class for what the controller sees, one meaning of "reached".** Sensors with a hard limit on the error, random errors, lost and late readings are parts of one class, and a method refuses a part it cannot handle. "Reached" means that the system was in the target, in every method. "Reached and known" is a goal of its own: the controller can also name the moment, from what it has read up to then. | A thermometer off by at most 0.3 °C shows 19.9 °C, and the target is 20 °C or more: a room at 20.1 °C has reached it, but the controller does not know. | done: Python [#367](https://github.com/anas-makdesi/ddma/pull/367) (`ddma.core.Observation`, `ddma.core.REACHED_AND_KNOWN`, R-0303); no recorded result changed; lead: a game that remembers that the target was surely visited, for lost readings; MATLAB planned |
| M2.83 | **Core: every solver asks whether its goal carries over.** Before it answers, a solver asks whether the relation between the finite model and the real system keeps the goal, also for "stay" and "reach" and for the numbers of random systems. "No" means that no result is known, and the message says so. | A model built from sampled runs covers most states, not all. A controller for "always stay" is refused, because the run may start in a state the model missed; `model_only=True` solves the model alone. | done: Python [#366](https://github.com/anas-makdesi/ddma/pull/366) (`ddma.core.ask_carry_over`); no recorded result changed; methods with a solver of their own and no relation at hand do not ask yet; MATLAB planned |
| M2.84 | **Core: certificates by matrix inequalities.** For a linear system and a quadratic function V(x) = xᵀPx, one matrix decides for all states at once whether V shrinks or stays below a level, also with a bounded disturbance and for two systems side by side. ddma also searches for P and a linear feedback. A solver proposes, exact arithmetic proves. With the examples of Dogadin et al. (ACC 2024) and Dinh et al. (2026). | x₁⁺ = 0.5x₁ + x₂, x₂⁺ = 0.5x₂ and V = x₁² + 4x₂²: V shrinks by the factor 0.75, because the matrix with rows (0.5, −0.5) and (−0.5, 1) has determinant 0.25. With 50 states the check takes about a second. | done: Python [#370](https://github.com/anas-makdesi/ddma/pull/370) (`ddma.core.check_certificate` with the rule `"matrix"`, `ddma.core.Ellipsoid`, `ddma.methods.invariant_ellipsoids`, R-0307, R-0308); in the comparison; one ellipsoid around 0, discrete time only; MATLAB later |
| M2.85 | **Core: controllers that act on the estimate of a Kalman filter.** For linear systems with normal noise and a noisy sensor, also with more state coordinates than a grid can handle. The filter turns the readings into one estimate; ddma puts a grid on the estimate, finds a controller and proves how often the real system reaches a target and avoids obstacles. With the examples of Badings, Poonawala, Stoelinga, Jansen (2023). | A drone among obstacles with much noise: 96.9 % proven and 98.6 % in simulation; with the paper's way of counting the error of the estimate, 78.2 % proven. | done: Python [#375](https://github.com/anas-makdesi/ddma/pull/375) (`ddma.core.GaussianFilter`, `ddma.methods.kalman_abstraction.kalman_bounds`, R-0235, R-0281); goals within N steps, up to six coordinates; the paper's spacecraft is not reproduced; goals without a time limit: M2.88; MATLAB planned |
| M2.86 | **How long until an event-triggered controller measures again.** For a linear system with a given feedback, only the direction of the state decides how long the wait is. So the cells are cones that meet at the origin; each has a shortest and a longest wait and the cones that can come next, also as a timed automaton. With the example of Sharifi Kolarijani and Mazo (IEEE TCNS 2018). | With 20 cones the wait is known up to 0.113 s, 0.119 s in the paper. From the state (1, −0.05) the next measurement comes after 0.181 s; ddma proves between 0.173 and 0.242 s. | done: Python [#372](https://github.com/anas-makdesi/ddma/pull/372) (`ddma.methods.event_cones`, R-0277); two figures and two formulas of the paper corrected; not in the comparison, because it computes no controller; open: several loops on one network, disturbances; MATLAB planned |
| M2.87 | **Core: how far two linear systems with Gaussian noise are apart, and goals carried over.** A proven bound on the chance that a real system and its model ever differ by more than a limit within N steps, with inputs, a disturbance and a smaller model. Subtracting it from a probability on the model gives one for the real system; average costs work in the same way. With two examples of Gunasingam and Wong (2025). | A room x⁺ = 0.9x + 0.25ξ and its model with 0.20 are ever more than 0.4 apart in 60 steps with a chance of at most 1.31 %. The model stays within 1.6 with 98.69 %, so the room stays within 2 with at least 97.38 %. | done: Python [#373](https://github.com/anas-makdesi/ddma/pull/373) (`ddma.core.GaussianPair`, `ddma.core.certificate_chance`, `ddma.core.carry_probability`, `ddma.core.carry_cost`, R-0312, R-0313); rounding is not bounded; no entry in the comparison; chains of distances: M2.89; open: nonlinear systems; MATLAB planned |
| M2.88 | **Core: noisy readings without a time limit.** The controller tries for as long as it needs, and ddma proves how often it succeeds, for controllers that follow a table and for controllers that act on the estimate of a Kalman filter. With an example of Andriushchenko, Češka, Junges, Katoen (UAI 2022). | A package delivery with 16 × 16 cells: 43.4 % proven within the time of the paper, 99.97 % without a limit; about 15 % of the simulated runs were still going after 300 steps. | done: Python [#381](https://github.com/anas-makdesi/ddma/pull/381) (`horizon=None` in `ddma.synthesis.noisy_readings`, `ddma.synthesis.noisy_systems.plan_bounds`, `ddma.methods.kalman_abstraction.kalman_bounds`, R-0282, R-0283); the search for a plan is a heuristic, only the check is a proof; staying safe for ever is refused for the filter; not in the comparison, whose tasks give the controller the exact state; open: a cost for waiting; MATLAB planned |
| M2.89 | **Core: distances between random systems along a chain.** From a real system to a model and on to a smaller model: the distances of the steps add up to a proven distance between the two ends, if the middle system is the same in both steps. ddma refuses the chain if it cannot tell. A real system may now also be known only up to ranges of probabilities. | Fans that fail with 1.2 %, 1.0 % and 0 % per step: 0.2 % + 1.0 % = 1.2 % for one step, which is exact. Over 60 steps the sum is 56.4 %, the direct distance 51.5 %. | done: Python [#380](https://github.com/anas-makdesi/ddma/pull/380) (`ddma.core.chain_distances`, `ddma.core.ChainedRun`, `ddma.core.convert_distance`, R-0244); for chances and three systems known (Lavaei, Soudjani and Zamani 2020); no entry in the comparison; open: chains through a grid model; MATLAB planned |
| M2.90 | **Core: one description of a network.** Four methods for networks each had their own way to say which part reads which. They now all read the common one, which can also take one large system apart into its parts. | Two rooms that warm each other are described once, x₁⁺ = 0.9x₁ + 0.1x₂ + u₁ and x₂⁺ = 0.1x₁ + 0.9x₂ + u₂; each method learns from it that both parts read each other. | done: Python [#377](https://github.com/anas-makdesi/ddma/pull/377) (`ddma.core.Network`, `ddma.core.split_system`, `ddma.core.finest_parts`); no recorded result changed; open: a sparse form for networks with more than about 5000 parts; MATLAB planned |

Before each method's pull request, a short reading thread checks the suspected errors noted in
the method notes against the published version.

Follow-ups of M2.1's harness registration:

- **A shipped benchmark for the growth-bound method.** Done: the vehicle maze entries
  [#56](https://github.com/anas-makdesi/ddma/pull/56) and the reach-avoid task [#61](https://github.com/anas-makdesi/ddma/pull/61). Its own case study (the vehicle of
  Reissig et al. 2017, Sec. IX-A, with the target and obstacles of Ajeleye et al. 2023,
  Fig. 2) needed a benchmark entry (obstacle coordinates are only drawn in both papers) and
  a reach-avoid task in the harness. The vehicle-following entry `vehicle_ct_saoud` has flow
  bounds, but its safe set is unbounded in the distance; how to bound it is a modelling
  question for the maintainer (with $h \le 70$ as a hard bound even a fine model-based
  abstraction certifies nothing, since a leader at full speed pushes the distance up).
- **Conservatism of the growth bound with large disturbances.** The pairs $l = \bar l$ of
  program (13) force $\Theta \bar w \tau \ge \varrho$, so the reach radius is at least
  $\varrho \ge 4 L_w \|\bar w\|$ (both biases) in every coordinate; on
  `vehicle_ct_saoud`, $\varrho > 15$ makes the reach box wider than the velocity range,
  so the method certifies nothing there whatever the grid.

## MS: Specifications and controller synthesis

Goal: synthesise controllers for specifications beyond safety and reach-avoid (co-safe,
safety and full LTL, specifications given by automata) on every finite abstraction whose
relation transfers controllers, and compare methods on them. Route: the specification
becomes a deterministic automaton, the product with the abstraction is solved as a game
(Belta, Yordanov, Aydin Gol 2017, Ch. 5); today's safety and reach-avoid solvers (Tabuada
2009, Thm. 6.6 and 6.10) are its first two instances. Which specifications a relation
transfers is recorded per relation kind and side (Reissig, Weber, Rungger 2017, Thm. VI.3
for feedback refinement; Tabuada 2009, Prop. 8.7 for alternating simulation). Outside tools
(Spot for formulas, PRISM and Storm as cross-checks) are optional and exchange files only;
games run in the C++ core for Python and MATLAB alike. Design and the maintainer's
decisions (7 Dec 2026): regions are labelled on cells conservatively (a cell is in a region
only if it lies inside it, outside only if it lies outside), and results can also show the
cells only partly inside a region, as information that never enters a guarantee. Runs in
parallel with the remaining M2 methods.

| Item | Pull request | Done when | Status |
|---|---|---|---|
| MS.1 | **Specification records.** Propositions as named sets, LTL formulas, automaton records (finite, Büchi, parity) with a reader for the HOA automaton format in both languages, the conservative cell labelling and the partly-inside region, and a docs math page with the specification classes and their sources. | Safety and reach-avoid written as specifications give exactly today's results on every test and reproduction; the labelling argument is on the math page. | done [#65](https://github.com/anas-makdesi/ddma/pull/65) |
| MS.2 | **Product and finite-automaton games.** Safety and co-safe games on the product of an abstraction and an automaton, in the C++ core (the box kernel run once per automaton state); controllers that remember the automaton state; guarantees with their sources. Needs MS.1. | Belta et al. 2017, Example 5.11 reproduced as a test; MATLAB gives the same winning sets. | in progress: product synthesis with any deterministic automaton, in Python [#109](https://github.com/anas-makdesi/ddma/pull/109); solver speed-ups [#110](https://github.com/anas-makdesi/ddma/pull/110); left: C++ core, MATLAB, the Example 5.11 test |
| MS.3 | **Transfer by relation kind.** Each relation kind states, per side, which specification classes its controllers transfer; synthesis refuses or reports "not applicable" with the reason; controllers with memory refine through ddma's cells and through feedback refinement relations. Needs MS.2; ddma's own cells beyond reach-avoid rest on R-0029 (new, reviewed). | Each refusal tested; a co-safe controller on a growth-bound abstraction refines and passes a closed-loop check. | done in Python [#341](https://github.com/anas-makdesi/ddma/pull/341): `carry_over` in `ddma.core.goals`, `synthesize_omega` refuses with the reason, controllers with memory refine on ddma's cells and through feedback refinement; left: MATLAB check, goals on inputs through chains, goals with a probability |
| MS.4 | **Spot adapter and stored automata.** Formulas to deterministic automata through Spot as an optional outside program; benchmark automata stored as HOA files with their formula and Spot version. Needs MS.1. | The unicycle task's automaton is generated, stored and read in both languages; ddma runs without Spot installed. | in progress: stored HOA automata and a Spot cross-check in CI [#109](https://github.com/anas-makdesi/ddma/pull/109); left: the adapter that calls Spot, MATLAB |
| MS.5 | **Synthesis task in the comparison.** Winning share on the common region, specification enforced, closed-loop check as the soundness gate, synthesis time as a soft criterion; builds on the reach-avoid task. Needs MS.3 and MS.4; changes outputs, so a sample table goes to the maintainer first. | ddma's abstraction and a growth-bound abstraction compared on at least two specification benchmarks; the table is generated in CI. | planned |
| MS.6 | **Büchi, then parity games** for full LTL, cross-checked against Spot in tests. Needs MS.2 (and MS.4 for the cross-check). | Reissig et al. 2017, Sec. IX-A (patrolling the maze, entry `vehicle_patrol_reissig`) reproduced within a stated tolerance. | done: Büchi, Rabin, Streett and parity games by one Emerson-Lei solver [#109](https://github.com/anas-makdesi/ddma/pull/109), checked against Oink [#110](https://github.com/anas-makdesi/ddma/pull/110); patrol reproduced (solvable with L(u), not with sup L) with periodic grids and the generalized Büchi fixed point [#121](https://github.com/anas-makdesi/ddma/pull/121) |

Later, outside MS: M4.3 extends the product to interval MDPs. Adapters for abstraction
toolboxes (SCOTS, IMPaCT, or CORA as a one-step successor computation) arrive one at a
time, when a reproduction needs them.

## M3: Sets beyond boxes

| Item | Pull request | Done when | Status |
|---|---|---|---|
| M3.1 | **Set protocol** with two instances, boxes and zonotopes, on the core set protocol of M1.1 (`contains` only, with optional capabilities); a box hull is one such capability, used by the existing kernels where a set has it, not a requirement on every set. | Box results unchanged; zonotope operations tested against exact cases. | in progress: `Zonotope` in the core with a box-meeting test [#88](https://github.com/anas-makdesi/ddma/pull/88) (tested against linear programs); left: MATLAB |
| M3.2 | **Second partition**: a non-uniform or adaptive partition on the partition protocol of M1.3 (`ddma.core.Partition`); the cell-membership witness, `FiniteSystem` and `SymbolicAbstraction` then use the protocol instead of `RectangularPartition`. | The partition-optimization results (Makdesi and Zamani, CCTA 2026) reproduced through it. | done in Python: core part [#97](https://github.com/anas-makdesi/ddma/pull/97) (`AdaptiveBoxPartition`, `PartitionHierarchy` for the layers of Hsu et al.); grid and hybrid models without noise on any partition into boxes (`BoxPartition`) [#345](https://github.com/anas-makdesi/ddma/pull/345); optimised grid lines [#337](https://github.com/anas-makdesi/ddma/pull/337) (`ddma.methods.partition_optimization`, R-0210; Figs. 1 to 3 reproduced, the costs of Table I and Example 3 not, see docs/REPRODUCTION.md; harness entries `ddma.optimized_partition.map` and `.symbolic`); left: MATLAB. Wave 4 (M2.15 to M2.17) builds on it |
| M3.1b | **Polytopes** as a third set instance (intersection, affine image, both representations), on the set protocol of M3.1; needed by wave 5. | Polytope operations tested against exact cases; box and zonotope results unchanged. | done [#120](https://github.com/anas-makdesi/ddma/pull/120) (H- and V-representations, lower-dimensional and unbounded sets, the operations of the sets guide, `docs/guides/sets.md`); left: strict inequalities, MATLAB |
| M3.3 | **Alanwar, Koch, Allgöwer, Johansson (TAC 2023)**: matrix-zonotope sets of consistent models and data-driven reachability, linear part first, then the Lipschitz and polynomial parts. | Paper results reproduced; one-step version compared with ddma's abstractions on the linear benchmarks. | linear part done [#206](https://github.com/anas-makdesi/ddma/pull/206) (`ddma.methods.matrix_zonotope_reachability`, R-0088; Algs. 1-3, Fig. 2(a) reproduced; harness entries `ddma.matrix_zonotope.lti` and `.lti.safety`); measurement noise (Props. 3-4, Alg. 4, Fig. 3(a), R-0093) and harness entry `ddma.matrix_zonotope.lti.constrained.safety` done [#217](https://github.com/anas-makdesi/ddma/pull/217); polynomial part (Alg. 5, Fig. 3(b), R-0092; harness entries `ddma.matrix_zonotope.polynomial.safety` and `.mean_value.safety`) and Lipschitz part (Alg. 6 with a corrected Theorem 5, Fig. 3(c), R-0099) done [#214](https://github.com/anas-makdesi/ddma/pull/214); left: MATLAB, Fig. 2(b)-(c), Fig. 5 (data unpublished) |
| M3.4 | **Tabuada, Pappas (TAC 2006)**: finite bisimulation quotients of controllable linear systems. Wave 5, #23. | Paper results reproduced; compared with M2.11 on linear benchmarks. | done [#198](https://github.com/anas-makdesi/ddma/pull/198) (`ddma.methods.linear_bisimulation`, R-0085; paper Exs. 2.13, 2.14, 3.7, 4.4 and book Exs. 8.11-8.13 reproduced; comparison with M2.11 open: the two methods need different problems, see the method page) |
| M3.5 | **Kloetzer, Belta (TAC 2008)**: polytopic partitions and control to facets for affine systems. Wave 5, #24. | Paper results reproduced; relation stated from the full text. | done (`ddma.methods.facet_control`, R-0084; 2-D example reproduced with $c_{10}$ corrected; the 4-D example's data are not printed; harness entry planned) |
| M3.6 | **Yordanov et al. (TAC 2012)**: temporal-logic control of piecewise-affine systems through a control transition system with robust and stuttering inputs (no state refinement: the book version, Ch. 9, keeps the regions fixed). Wave 5, #25. | Paper results reproduced; relation stated from the full text. | done [#123](https://github.com/anas-makdesi/ddma/pull/123) (`ddma.methods.pwa_control`, R-0048; Ex. 9.2 and the toggle counts not reproduced, see docs/REPRODUCTION.md) |

## M4: Stochastic systems and interval MDPs

| Item | Pull request | Done when | Status |
|---|---|---|---|
| M4.1 | **Measurement noise** in systems and data: an output map with noise, and data with measured outputs. Today's models are the case of exact state measurement. | Existing results unchanged; a test where noisy data still give a sound model. | done: Python [#340](https://github.com/anas-makdesi/ddma/pull/340): data read by a sensor with a bounded error, for the monotone and the bounded-derivative models (R-0206); left: bounds estimated from readings, an entry in the comparison, MATLAB |
| M4.2 | **Markov systems.** A discrete-time stochastic system with a transition kernel, sampled from the stochastic benchmarks of the catalogue (ARCH-COMP entries). | Two instances: a linear Gaussian system and a nonlinear one. | done [#212](https://github.com/anas-makdesi/ddma/pull/212) (`ddma.core.StochasticSystem`, noise laws, landing probabilities and their range over a cell, R-0090; benchmarks from Lahijanian et al. 2015, Dutreix and Coogan 2021, Soudjani and Abate 2013 instead of ARCH-COMP entries); continuous time [#234](https://github.com/anas-makdesi/ddma/pull/234) (`ddma.core.JumpDiffusionSystem`, `ddma.core.supermartingale`, R-0107); random mode switches: M4.37 |
| M4.3 | **Interval MDP** as a second kind of abstract system: robust value iteration for safety and reach-avoid in the C++ core (Givan, Leach, Dean 2000), and export to the PRISM format for richer specifications; the product with the automata of MS extends to interval MDPs here. | Values checked against a published example and against an external solver on the same file. | in progress: finite models and horizons of $N$ steps [#209](https://github.com/anas-makdesi/ddma/pull/209) (`ddma.core.finite_stochastic`, R-0089: one distribution, intervals, or fixed probabilities of clusters per state and input; safety and reach-avoid in Python and C++; same values as IntervalMDP.jl [#205](https://github.com/anas-makdesi/ddma/pull/205); PRISM files [#207](https://github.com/anas-makdesi/ddma/pull/207)); expected total cost over $N$ steps [#216](https://github.com/anas-makdesi/ddma/pull/216) (`ddma.core.expected_cost`, R-0094); safety and reach-avoid without a time limit [#218](https://github.com/anas-makdesi/ddma/pull/218) (`horizon=None`, R-0095); guarantees for a concrete system within $N$ steps [#219](https://github.com/anas-makdesi/ddma/pull/219) (M4.5, R-0096); temporal logic [#226](https://github.com/anas-makdesi/ddma/pull/226) (`ddma.synthesis.stochastic`, the product with the automata of MS, solved as a stochastic parity game with checked bounds, R-0103); goals without a time limit and temporal logic for a concrete system [#236](https://github.com/anas-makdesi/ddma/pull/236) (`ddma.synthesis.random_goals`, R-0096 item 10); left: MATLAB |
| M4.4 | **Skovbekk, Laurenti, Frew, Lahijanian (TAC 2025)**: Gaussian-process interval-MDP abstraction. | Paper results reproduced; compared with M2.5 and ddma's models on shared benchmarks. | done: Python [#260](https://github.com/anas-makdesi/ddma/pull/260) (`ddma.numerics.gp_confidence`, `ddma.methods.gp_verification`, R-0124), with one confidence for all steps in place of the interval model, because Thms. 1 and 2 of the source are false; the Dubins car, the barrier functions, times and interval widths not reproduced; MATLAB planned |
| M4.5 | **Stochastic relations**: the $(\varepsilon, \delta)$ approximate simulation relations of Haesaert, Soudjani and Abate (2017) as a relation kind with its guarantee. Wave 6, #9. | One abstraction with a stated $(\varepsilon, \delta)$ and a test of the transferred bound. | done: the relation kinds, their checks, bounds on a probability within $N$ steps and the chain with a $\delta$ on a grid [#219](https://github.com/anas-makdesi/ddma/pull/219) (`ddma.core.probability_bounds`, `ddma.core.markov_abstraction`, R-0096); the method of the source with a smaller random model ($\varepsilon > 0$) and its results [#224](https://github.com/anas-makdesi/ddma/pull/224) (`ddma.methods.linear_gaussian_reduction`, `ddma.core.RememberingPolicy`, R-0100); left: comparison with other methods, $\delta$ charged only until the goal is decided, MATLAB |
| M4.6 | **Soudjani, Abate (SIADS 2013)**: Markov-chain abstraction by gridding with an explicit error. Wave 6, #29; AMYTISS as cross-check. | Paper results reproduced; error bound checked against the source. | done [#223](https://github.com/anas-makdesi/ddma/pull/223) (`ddma.methods.density_gridding`, R-0102): bounds and grids of the source for Gaussian noise; Tables 6.2, 6.3 and Fig. 6.6 reproduced with the discrepancies listed in REPRODUCTION.md. Random mode switches (Secs. 4, 6.2.2): M4.37. Open: the harness (waits for the rule for comparing probabilities), AMYTISS as cross-check |
| M4.7 | **Lahijanian, Andersson, Belta (TAC 2015)**: interval MDP abstraction. Wave 6, #30; IMPaCT or IntervalMDP.jl as cross-check. | Paper results reproduced on M4.3. | done [#238](https://github.com/anas-makdesi/ddma/pull/238) (`ddma.synthesis.pctl`, `ddma.methods.formula_refinement`, R-0108), on models with split cells [#231](https://github.com/anas-makdesi/ddma/pull/231): Examples 3, 4, 6 and Figs. 4 to 6 reproduced with boxes instead of polytopes; numbers of states not reproduced. Open: the harness (waits for the rule for comparing probabilities), IMPaCT or IntervalMDP.jl as cross-check |
| M4.8 | **Dutreix, Coogan (TAC 2021)**: interval Markov chains for mixed-monotone systems. Wave 6, #31. | Paper results reproduced; compared with M2.7. | done [#240](https://github.com/anas-makdesi/ddma/pull/240) (`ddma.methods.goal_refinement`), on models with split cells [#231](https://github.com/anas-makdesi/ddma/pull/231): pictures of Figs. 6 and 7 reproduced, numbers of cells not. Open: the harness (waits for the rule for comparing probabilities) |
| M4.9 | **Badings et al. (2023)**: scenario interval MDPs for unknown noise. Wave 6, #33. | Paper results reproduced with the stated confidence. | done [#227](https://github.com/anas-makdesi/ddma/pull/227) (`ddma.methods.target_point_abstraction`, R-0101): model sizes of Table 2 equal, Table 3 and the drone reproduced up to two values; cells without samples keep an upper bound, because Thm. 2 is false as printed; not in the comparison harness yet (needs a task whose answer is a probability); Sec. 5.3 and the satellite example left out |
| M4.10 | **Julius, Pappas (TAC 2009)**: stochastic simulation functions. Wave 6, #8. | Error bound of the source reproduced on its example. | done: Python [#234](https://github.com/anas-makdesi/ddma/pull/234) (core part), [#237](https://github.com/anas-makdesi/ddma/pull/237) (`ddma.methods.stochastic_bisimulation`, R-0110, relation kind `stochastic_simulation_function`); Fig. 7 reproduced, the levels of Figs. 2 to 4 not; inputs, one matrix per location and MATLAB are left |
| M4.11 | **Zamani et al. (2014)**: approximate bisimulation of stochastic systems in moments. Wave 6, #32. | Paper results reproduced. | done: Python [#234](https://github.com/anas-makdesi/ddma/pull/234) (core part), [#239](https://github.com/anas-makdesi/ddma/pull/239) (`ddma.methods.moment_symbolic`, R-0109, relation kind `moment_simulation`), with corrected constants; precision of both examples reached on coarser grids, some printed probabilities not (see REPRODUCTION.md); MATLAB later |
| M4.13 | **Skovbekk, Laurenti, Frew, Lahijanian (L-CSS 2023)**: interval Markov chains by cutting the noise into pieces. Wave 9, methods catalogue #168. | Interval models for noise that multiplies the state or has several peaks, and better bounds without a finer grid. | done: Python [#261](https://github.com/anas-makdesi/ddma/pull/261) (`ddma.methods.noise_partitioning`, R-0125): the pictures of Figs. 2(a), 3, 4(d) and 5 reproduced (89 to 99.5 % of the points equal); the learned example (Figs. 4(a) to 4(c)), Fig. 6 and the printed accuracy of Fig. 2 not; not in the comparison harness yet (needs a task whose answer is a probability); MATLAB planned |
| M4.14 | **Badings, Romao, Abate, Jansen (AAAI 2023)**: linear systems with uncertain matrices and noise known from samples. Wave 9. | Guarantees that hold for every matrix in a set, on top of the noise from samples of M4.9; its counting of boxes can be reused by methods for nonlinear systems. | done: Python [#258](https://github.com/anas-makdesi/ddma/pull/258) (`ddma.methods.target_set_abstraction`, R-0126): Figs. 5 and 10 and the sizes of Table 1 reproduced, Figs. 7 and 11 not; cells without samples keep an upper bound, which the authors' code leaves out; not in the comparison harness yet (needs a task whose answer is a probability); MATLAB planned |
| M4.15 | **van Huijgevoort, Haesaert (Automatica 2022)**: coupling compensator for $(\varepsilon, \delta)$ simulation relations. Wave 9, methods catalogue #103. | Paper results reproduced on M4.5. | done: Python [#259](https://github.com/anas-makdesi/ddma/pull/259) (`ddma.methods.coupling_compensator`, R-0127); Fig. 1 and all $(\varepsilon, \delta)$ reproduced, Fig. 2 within 0.05. Open: MATLAB; the harness (no measure for probabilities yet) |
| M4.16 | **Gracia et al. (HSCC 2023, NAHS 2025)**: noise laws within a Wasserstein distance of a nominal one. Wave 9, methods catalogue #84. | Paper results reproduced. | done: Python [#263](https://github.com/anas-makdesi/ddma/pull/263) (`ddma.methods.wasserstein_abstraction`, R-0128), no core change: maps of Experiments 1 to 6 and 11 to 13 agree with the figures, 7 and 8 roughly, 9 and 10 not (reason unknown); not in the comparison harness yet (needs a task whose answer is a probability); MATLAB planned |
| M4.17 | **Lavaei, Soudjani, Frazzoli, Zamani (L-CSS 2023)**: finite random models of an unknown system from simulated runs, with a function that bounds the gap. Wave 9, methods catalogue #86. | Paper results reproduced; a bound on the gap that is proven from data. | done: Python [#262](https://github.com/anas-makdesi/ddma/pull/262) (`ddma.methods.sampled_random_bisimulation`, R-0129), no core change: sample sizes, optimal value and Fig. 2 reproduced; the function printed for the jet engine proves nothing (its bound is 3.9), a function without a constant does; Lipschitz constant and AMYTISS runs not reproduced; only noise that is added; not in the comparison harness yet (needs a task whose answer is a probability); MATLAB planned |
| M4.18 | **Majumdar, Mallik, Schmuck, Soudjani (NAHS 2024)**: temporal goals met with probability 1, from the set of values of the noise. Wave 9, #125. | Paper results reproduced; the solver agrees with a direct search on small random models. | done: Python [#264](https://github.com/anas-makdesi/ddma/pull/264) (`ddma.synthesis.almost_sure`, `ddma.methods.support_games`, R-0130); all ten errors of Table 1, run times and memory not compared (see REPRODUCTION.md); MATLAB later |
| M4.19 | **Nazeri, Badings, Soudjani, Abate (L4DC 2025)**: nonlinear systems known from noise-free samples and bounds on their derivatives, noise known from samples. Wave 9, methods catalogue #105. | Paper results reproduced on M4.14; guarantees that hold with the stated confidence. | done: Python [#269](https://github.com/anas-makdesi/ddma/pull/269) (`ddma.methods.sampled_target_abstraction`, R-0132), no core change: maps of the car, the pendulum and the oscillator at low speeds reproduced with settings partly guessed; the oscillator at high speeds and its row of Table 1, model sizes and run times not; the source's scaling formula (eq. (10)) and its probability 0 for cells without samples corrected; not in the comparison harness yet (needs a task whose answer is a probability); MATLAB planned |
| M4.20 | **Reed, Laurenti, Lahijanian (L-CSS 2023)**: systems learned with Gaussian processes on network features, goals on finite runs. Wave 9, methods catalogue #205. | Paper results reproduced; a guarantee for runs of any length. | done: Python [#272](https://github.com/anas-makdesi/ddma/pull/272) (`ddma.methods.deep_kernel`, `ddma.methods.sparse_traces`, R-0133), no core change: first abstractions of Table III and of the planar example roughly reproduced, the gain from refinement only in part; Thms. 1 and 2 false as printed, corrected with one confidence for the whole run; not in the comparison harness yet (needs a task whose answer is a probability); MATLAB planned |
| M4.21 | **Coppola, Peruffo, Romao, Abate, Mazo (L-CSS 2024)**: inputs that aim at one of several target points, noise known from samples. Wave 9, methods catalogue #85. | Paper results reproduced on M4.9; bundles compared with other choices of target points. | done: Python [#266](https://github.com/anas-makdesi/ddma/pull/266) (`ddma.methods.target_bundle_abstraction`, R-0134): Fig. 6 and the model sizes of Table I reproduced (0.86 to 1.18 of the printed sizes), the advantage of pairs on fine grids not; only linear dynamics; not in the comparison harness yet (needs a task whose answer is a probability); MATLAB planned |
| M4.22 | **Rickard, Badings, Romao, Abate (QEST 2023)**: interval models of linear systems whose mode jumps at random, noise from samples. Wave 9, methods catalogue #210. | Averages of the room example reproduced; one controller for all parts of a goal. | done: Python [#271](https://github.com/anas-makdesi/ddma/pull/271) (`ddma.methods.jump_abstraction`, R-0135): averages of Figs. 5, 7 and 9 with four fitted settings; one controller per part of a goal, two joined steps of the drone and the input formula corrected; not reproduced: Fig. 3, numbers of transitions, run times; MATLAB planned |
| M4.23 | **Delimpaltadakis, Lahijanian, Mazo, Laurenti (HSCC 2023)**: finite random models whose input is a vector from a continuous set. Wave 9, methods catalogue #176. | Loss of sampled inputs against the whole set reproduced; numbers with a proof of what the optimiser can have missed. | done: Python [#270](https://github.com/anas-makdesi/ddma/pull/270) (`ddma.methods.continuous_inputs`, R-0136), for finite models and a fixed number of steps, no core change: same order of losses as Table 1 on own random models; not reproduced: Fig. 1 and Table 1 as printed, the comparison of times; input vectors in the core, for goals without a time limit and for real systems, come separately; not in the comparison harness (its answers are probabilities or rewards); MATLAB planned |
| M4.24 | **Core: input vectors for finite random models.** The N-step solvers ask a model for its best input, so inputs can come from a continuous set. | Numbered inputs give the same results to the last bit; a bound on what an inexact best input can lose. | done: Python [#274](https://github.com/anas-makdesi/ddma/pull/274) (`ddma.core.StochasticModel`, R-0137), goals within N steps. Goals without a time limit: M4.29, guarantees for a real system: M4.36, temporal logic: M4.38, expected costs: M4.39. MATLAB planned. |
| M4.25 | **Gracia, Laurenti, Mazo, Abate, Lahijanian (L4DC 2025)** with **Gracia, Lahijanian (2025, 2026)**: bounds for clusters of cells, and noise cut into pieces that keep their probability. Wave 9, methods catalogue #167 and #166. | Paper results reproduced; the bounds hold for noise samples with one confidence for all steps. | done: Python [#283](https://github.com/anas-makdesi/ddma/pull/283) (`ddma.methods.polytopic_abstraction`, R-0138), no core change: the order of the models and the trends of Table 1 agree, most gaps are smaller than printed; the multi-interval model is not built; not in the comparison harness yet (needs a task whose answer is a probability); MATLAB later |
| M4.26 | **Nazeri, Badings, Katoen, Trimpe, Soudjani, Schmuck, Abate (ICLR 2027)**: a finite model only on the cells and inputs near a learned controller. Wave 9, shortlist A3. | Paper results reproduced; the guarantee holds for every tube, with boxes that contain all next states. | done: Python [#284](https://github.com/anas-makdesi/ddma/pull/284) (`ddma.methods.guided_abstraction`, `ddma.methods.policy_training`, R-0139): Tables 1, 2, 4 and 5 for the systems that fit into memory; two own controllers below the paper's range; controllers trained with SAC, CartPole, Quadcopter6D, Crossroads and the figures not reproduced; not in the comparison harness (no task with probabilities there yet); MATLAB planned |
| M4.27 | **Riccardi, Badings, Laurenti, Abate, De Schutter (2026)**: a box of inputs per cell with one proven probability, the input picked online by predicted cost. Wave 9, methods catalogue #207. | The paper's three examples run with their settings; best boxes checked against the solver without a time limit. | done: Python [#279](https://github.com/anas-makdesi/ddma/pull/279) (`ddma.methods.verified_input_sets`, R-0140), no core change: higher probabilities than printed in 11 of 12 rows; not reproduced: the printed probabilities, several costs, the cost curve of Fig. 3, run times; not in the comparison harness yet (needs a task whose answer is a probability); MATLAB planned |
| M4.28 | **Jafarpour, Liu, Chen (TAC 2025)**: gap between a random system and its noise-free copy, with high probability. Wave 9, methods catalogue #267. | Paper results reproduced; compared with the bounds of M4.11. | done: Python [#277](https://github.com/anas-makdesi/ddma/pull/277) (`ddma.methods.stochastic_deviation`, R-0141): Figs. 3 to 5; Fig. 6 not reproduced (its reference trajectory is not printed). MATLAB open |
| M4.29 | **Core: input vectors for goals without a time limit.** Safe for ever and reached at any time, with inputs from a continuous set. | Numbered inputs give the same results to the last bit; every number is proven by a check of one step, else trivial. | done: Python [#287](https://github.com/anas-makdesi/ddma/pull/287) (`ddma.core.unlimited_inputs`, R-0142). Real systems: M4.36, temporal logic: M4.38, expected costs: M4.39. MATLAB planned. |
| M4.30 | **Laurenti, Lahijanian, Abate, Cardelli, Kwiatkowska (TAC 2021)**: linear random systems in continuous time with switched modes that must stay in a set at all times. Wave 9, methods catalogue #108. | Paper results reproduced; the bound for the time between two sampling instants proven. | done: Python [#285](https://github.com/anas-makdesi/ddma/pull/285) (`ddma.methods.switched_diffusion`, R-0143): the three case studies rerun with sharper, proven bounds; Theorem 3 and the upper bound for other durations corrected; not reproduced: the constants, maps cell by cell, smallest upper bounds, numbers of refined cells, run times; MATLAB planned |
| M4.31 | **Mathiesen, Haesaert, Laurenti (HSCC 2025)**: one probability interval per coordinate instead of one per cell, with Nazeri et al. 2026 (the same from recorded transitions) and Esmaeil Zadeh Soudjani et al. 2015 (dynamic Bayesian networks). Wave 9, methods catalogue #175, #133, #193. | Paper results reproduced; bounds never worse than those of the interval model on the same grid. | done: Python [#286](https://github.com/anas-makdesi/ddma/pull/286) (`ddma.methods.product_form`, `ddma.methods.sampled_product`, `ddma.methods.bayesian_network`, R-0144), no core change. Four of ten benchmarks match every printed digit, the linear systems and Van der Pol are close, the switched system differs, two need the authors' models; the numbers of Nazeri et al. 2026 are not reproduced; MATLAB planned |
| M4.32 | **Schön, van Huijgevoort, Haesaert, Soudjani (TAC 2024)**: systems learned by Bayesian linear regression, one finite model for a credible set of parameters. Wave 9, methods catalogue #130. | Paper results reproduced; the credible set has the stated probability. | done: Python [#288](https://github.com/anas-makdesi/ddma/pull/288) (`ddma.numerics.bayesian_regression`, `ddma.methods.credible_set_abstraction`, R-0145), no core change; package delivery and Van der Pol reproduced in part, the building not; not in the comparison harness yet (needs a task whose answer is a probability); MATLAB planned |
| M4.33 | **Lavaei, Soudjani, Zamani (NAHS 2021)**: networks of random systems, one smaller model per part. Wave 12, methods catalogue #225. | How far every part can drift from its model, all parts together, with the failure probability per step; both examples of the paper checked. | done: Python [#305](https://github.com/anas-makdesi/ddma/pull/305) (`ddma.methods.lifted_network`, R-0162), no core change; the error bounds of both examples confirmed with another proof, two probabilities and one matrix corrected; the finite model of a network was written out in full, so only a few parts (more parts: M4.35); not reproduced: three numbers of two older methods (87.94, 0.0117, 0.8911); not in the comparison harness yet (needs a task whose answer is a probability); MATLAB planned |
| M4.35 | **Core: larger networks of random systems.** The finite model of a network stays a product of small tables, one per part, instead of one full table. | Same guarantees as with the full table where both fit in memory; a network with four parts solved. | done: Python [#346](https://github.com/anas-makdesi/ddma/pull/346) (`ddma.core.FactoredTransitions`, R-0227), goals within N steps; four parts with 40 cells each in about 100 s, five rooms (`examples/five_rooms.py`); left: goals without a time limit and temporal logic (they need the full table), more than about five parts, MATLAB |
| M4.36 | **Core: random systems whose input can take any value in a box.** The finite model keeps the input vectors of the system. | Guarantees for the real system, with an upper number for every controller; a proof of what the search for the best input can have missed; more than a list of inputs reaches. | done: Python [#350](https://github.com/anas-makdesi/ddma/pull/350) (`ddma.core.vector_input_abstraction`, R-0269), staying safe and reaching a goal, with and without a time limit; 10 steps in [-1, 1]: at least 0.985, with three inputs 0.846. Temporal logic: M4.38, expected costs: M4.39. Open: noise known only from samples; MATLAB planned |
| M4.37 | **Core: random modes for every method for random systems.** A part fails or switches by chance, and the chance may depend on the state. Every method that abstracts a random system on cells is called once per mode and the finite models are put together. After Abate et al. (Automatica 2008); the two-mode example of Soudjani, Abate (SIADS 2013). | A fan that fails more often when it is hot: below 35 °C for 10 steps with probability at least 0.955, and 0.837 with one range of the chance for all temperatures. | done: Python [#356](https://github.com/anas-makdesi/ddma/pull/356) (`ddma.core.JumpSystem`, `ddma.core.random_mode_abstraction`, `ddma.methods.density_gridding.mode_density_abstraction`, R-0284 to R-0286); 18 of 20 numbers of Tables 6.4 and 6.5 met with three assumed slips, bound E4 of Table 6.5 and adaptive grids per mode not; open: cells of its own per mode, output errors; goals without a time limit: M4.41; MATLAB planned |
| M4.38 | **Core: goals with an order when the input can take any value in a box.** Temporal logic ("first the gate, then the train") for the models of M4.36. | A proven number for the controller and a proven number that no controller exceeds, without a list of inputs; more than a list reaches. | done: Python [#355](https://github.com/anas-makdesi/ddma/pull/355) (`ddma.synthesis.vector_inputs`, `ddma.core.input_vectors.InputPieces`, R-0288); gate then train on 40 cells: at least 0.805, with three inputs 0.597, with five 0.725; the refinement of cells of Dutreix, Huh, Coogan 2022 not built, so its results are not reproduced; expected costs: M4.39; open: propositions about the input, models with random modes and input vectors, MATLAB |
| M4.39 | **Core: expected costs when the input can take any value in a box.** What a run costs on average, for the models of M4.36, within N steps or until a target is reached. | A proven number for the controller and a proven number that no controller undercuts, also for the real system; cheaper than a list of inputs. | done: Python [#368](https://github.com/anas-makdesi/ddma/pull/368) (`ddma.core.expected_cost_bounds`, `ddma.core.InputCosts`, R-0289); a room heater where a miss costs 10: 1.542 with a free input, 4.71 with a switch, and no input below 1.540; costs quadratic or linear in each coordinate; no paper's method, so nothing to reproduce; open: models with random modes or with own bounds, infinite prices, a sharper number for the model with a disturbance; MATLAB planned |
| M4.40 | **Core: a smaller proven error for Markov chains with one distribution per cell.** What some cells lose in probability, others gain; the error per step now uses this. | Never larger than before; x⁺ = 0.8x + noise on [-1, 1] with 80 cells: 0.0136 instead of 0.0266, the true value is 0.0133. | done: Python [#364](https://github.com/anas-makdesi/ddma/pull/364) (`ddma.core.total_variation_bound`, `ddma.core.markov_abstraction`, R-0285); no recorded result of a paper changes; open: for added Gaussian noise the smaller of this and the closed formula; MATLAB planned |
| M4.41 | **Core: random modes and goals without a time limit.** The chance of the next mode and the landing are kept apart also when a goal has no last step. | A room at 34 °C with a fan that can fail and be repaired reaches 20 to 24 °C without passing 35 °C with probability at least 0.610, and 0.446 with multiplied intervals; no upper number that is too low because a rare move is lost by rounding. | done: Python [#365](https://github.com/anas-makdesi/ddma/pull/365) (`ddma.core.ModeTransitions`, `StochasticTransitions.excess`, R-0300); no recorded result changes; open: input vectors with random modes, target bundles, target points and sets without pilot samples; MATLAB planned |
| M4.42 | **Certificates for monotone systems.** Listed here with the other late core parts, although no chance is involved. If the next state grows with the state, the corner of a set decides whether the set can be kept, in any dimension; a search by halving boxes finds the largest such set (Saoud and Arcak 2023). | x⁺ = 0.5x + 1: the corner 4 goes to 3, so all x ≤ 4 stay for ever. Both examples of the source reproduced; the invariant sets of the two IFAC 2026 papers pass the same check. | done: Python [#369](https://github.com/anas-makdesi/ddma/pull/369) (`ddma.core.BoxUnion`, `ddma.methods.monotone_invariants`, R-0309); in the comparison; the source's search needs one largest disturbance, which it does not say; no recorded result changes; open: safe sets with lower limits, several disturbances none of which is the largest; MATLAB planned |
| M4.43 | **Certificates given by polynomials, also from noisy data.** Listed here with the other certificates, although no chance is involved. For a polynomial system, sums of squares show for all states at once that a set is never left or that an unsafe set is never reached. All systems that explain noisy transitions become one system with an error that is small where the data were. ddma also searches for the function and for a controller. A solver proposes, exact arithmetic proves. With the examples of Samari et al. (2024) and Oumer et al. (2025). | x⁺ = 0.5x + 0.125x³ + w with \|w\| ≤ 0.25: from x = 1 the next state is at most 0.875, so [-1, 1] is never left. A jet engine and a Lorenz system are kept out of unsafe boxes from noisy data. | done: Python [#376](https://github.com/anas-makdesi/ddma/pull/376) (`ddma.core.check_certificate` with the rule `"sos"`, `ddma.core.PolynomialSystem`, `ddma.methods.polynomial_certificates`, R-0314 to R-0316, new result R-0317); in the comparison; the certificates printed for the four examples do not hold; no recorded result changes; open: continuous time, several ellipsoids for a controller; MATLAB planned |

## M5: Relations without a partition, and ddma's own unpackaged results

| Item | Pull request | Done when | Status |
|---|---|---|---|
| M5.1 | **Simulation functions**: one linear system abstracting another, with an interface (Girard and Pappas 2009). The second instance of a relation, with no cells anywhere. Wave 3, #2. | Error bound of the source reproduced on its example. | done [#91](https://github.com/anas-makdesi/ddma/pull/91) |
| M5.2 | **Hierarchical control with monotone embeddings** (Makdesi, Zamani and Jafarpour, CDC 2026) on top of M5.1. | Results of the paper reproduced. | done (all printed margins; the area of the certified set with a network trained by ddma, page `makdesi_hierarchical`) [#379](https://github.com/anas-makdesi/ddma/pull/379) |
| M5.3 | **Complete abstractions** (Saoud et al. 2026): a pair of upper and lower abstractions that can also prove that no controller exists. Catalogue #28. | Paper results reproduced; the pair is one `Abstraction` with a completeness guarantee. | done in Python [#178](https://github.com/anas-makdesi/ddma/pull/178), [#184](https://github.com/anas-makdesi/ddma/pull/184) (`ddma.methods.sparse_monotone`); left: the data-driven part (Sec. V), the 3-D example (Sec. VI-C), MATLAB |
| M5.4 | **Composition of relations**: chains such as true system, data model, finite abstraction, with the guarantee of the chain computed from its links, each rule cited. | The existing pipeline reports its chain; one chain mixes an approximate and an exact link. | in progress: chain rules, each cited, and refusal of every other chain in `ddma.core.compose` ([Chaining relations](getting-started/chaining.md); repaired in [#320](https://github.com/anas-makdesi/ddma/pull/320)); left: the methods' own pipelines report their chain |
| M5.5 | **Layout.** Methods live in `ddma.methods` (one module per method family, Anas Makdesi's and other groups' alike), each with its catalogue recipe next to it (`<module>_recipe`); the method catalogue is `ddma.catalogue`; synthesis, numerics and outside tools have their own packages (core change 7). No aliases for moved names while ddma has no outside users (Anas: no deprecation needed yet); stored results keep loading through `ddma._moved`. | Every computed result and stored-run key unchanged. | done [#137](https://github.com/anas-makdesi/ddma/pull/137), [#138](https://github.com/anas-makdesi/ddma/pull/138), [#140](https://github.com/anas-makdesi/ddma/pull/140) |
| M5.6 | **Girard, Pappas (Automatica 2007)**: approximate bisimulation of constrained linear systems, with the certificate machinery (semidefinite programs) shared by wave 3. Wave 3, #1. | Paper examples reproduced. | done [#90](https://github.com/anas-makdesi/ddma/pull/90); own-data reproduction [#108](https://github.com/anas-makdesi/ddma/pull/108) |
| M5.7 | **Embedding systems from inclusion functions** (Harapanahalli, Jafarpour, Coogan 2024, immrax), and on the data side the monotone embeddings of Makdesi, Zamani, Jafarpour (#11). Wave 2, #7. | immrax examples reproduced; data side compared. | done [#72](https://github.com/anas-makdesi/ddma/pull/72); MATLAB [#86](https://github.com/anas-makdesi/ddma/pull/86); embeddings paper chain [#105](https://github.com/anas-makdesi/ddma/pull/105); #11 in part |
| M5.8 | **Balanced truncation as an abstraction** with an a-priori peak error bound (Antoulas 2005; Tran et al. 2017), and control through the reduced model. Wave 2, #3. | Source bounds reproduced; reduced model compared on the model-reduction track. | done [#73](https://github.com/anas-makdesi/ddma/pull/73), [#75](https://github.com/anas-makdesi/ddma/pull/75); MATLAB [#74](https://github.com/anas-makdesi/ddma/pull/74), [#87](https://github.com/anas-makdesi/ddma/pull/87); model-reduction track [#76](https://github.com/anas-makdesi/ddma/pull/76), [#79](https://github.com/anas-makdesi/ddma/pull/79), [#84](https://github.com/anas-makdesi/ddma/pull/84) |
| M5.9 | **Zamani, Arcak (TCNS 2018)**: compositional abstraction of networks with storage functions. Wave 3, #6 (also M6, compositional). | Paper example reproduced. | done [#98](https://github.com/anas-makdesi/ddma/pull/98) |
| M5.10 | **van der Schaft (2004)**: exact bisimulation of continuous linear systems. Wave 5, #4. | Quotient computed for the source's examples. | done: `ddma.methods.subspace_bisimulation` (check, largest bisimulation and simulation, bisimilarity, abstraction on $z = Hx$; R-0086), from the restatement in Megawati and van der Schaft 2018; open: reading the 2004 paper, its examples, the quotient |
| M5.11 | **Megawati, van der Schaft (2018)**: bisimulation of linear differential-algebraic systems. Wave 5, #5. | Quotient computed for the source's examples. | done (pending PR): `ddma.methods.subspace_bisimulation` takes `LinearDescriptorSystem` records (consistent subspaces in the conditions, largest relation, bisimilarity, the abstraction of Sec. 5 with the graph restricted to the consistent subspace; R-0087); Example 1 reproduced in full; errors found: eq. (55) typo, Sec. 5 graph needs the restriction; open: the quotient (not in the source), a relation kind for continuous-time linear relations |

## M6: Breadth

Added when a method or a user needs them, each fitting the M1 to M5 core: switched and
piecewise-affine systems, time-delay systems (augmented state), stochastic differential
equations (sampled into Markov systems), neural-network models abstracted to interval MDPs,
behavioural (Willems) data models of linear systems, and compositional abstraction of
interconnected systems (small-gain and dissipativity conditions, assume-guarantee
contracts). Already in through wave 3: switched systems (M2.13, [#94](https://github.com/anas-makdesi/ddma/pull/94)) and compositional
networks with dissipativity conditions (M5.9, [#98](https://github.com/anas-makdesi/ddma/pull/98)).

## Long-term targets

These are not scheduled, but every design choice above must keep them possible. Each one
names what the core must not rule out.

- **Partial differential equations.** Route: a model reduction to a finite-dimensional
  system with a proven error bound, then the usual abstraction. The core must allow a
  concrete system that is known only through a reduced model and an error bound, and
  relations that compose along such chains (M5.4). State spaces must not be assumed to be
  boxes in $\mathbb{R}^n$ at the level of the `System` protocol.
- **Hybrid automata.** A state is a discrete mode together with a continuous state; guards
  restrict transitions and resets map states between modes. The core must allow product
  state spaces with a mode index, mode-dependent dynamics, and transitions that are enabled
  only on a set. **The general part is built** (24 Dec 2026, R-0181,
  [#330](https://github.com/anas-makdesi/ddma/pull/330)): modes, guards, resets, jumps chosen
  by the controller or by the surroundings, and steps of fixed length with both orders of jump
  and flow. Girard and Martin 2012 (#66)
  is the first method on it, Alur and Dill 1994 (#43), with a relation without time, the second. Several jumps in one step: M2.68. Not covered yet: several jumps ordered by the controller in one step.
- **Timed automata.** Built with regions (M2.64, `ddma.methods.timed_automata`) and, for reachability, with zones (M2.66, `ddma.methods.clock_zones`). Clocks as continuous states with rate one, clock constraints as guards,
  zone abstractions as a further abstract system type. The core must not assume a single
  sampling period for every system, and the abstract-system type must stay open beyond
  finite transition systems and interval MDPs.

## Ongoing tracks

Work that runs next to the milestones, in its own small pull requests:

- **Applications.** Safe learning-based MPC with the compatible-models approach, developed in
  a separate package that uses `GrowthMap`; the online scheme of ADHS 2024 (compatible
  estimate, Alg. 1, MPC of Thm. 1) is in ddma since 2026-12-18
  (`ddma.methods.compatible_mpc`, {doc}`/methods/makdesi2024online`); the gridless envelopes as the safe set of the RL
  safety filter and of the safe MPC.
- **Specifications.** Moved into milestone MS (above).
- **Performance.** Streaming fit with constant memory for any number of samples; adaptive
  partitions that refine where the specification is decided (with M3.2). A profiler for
  every comparison method is in [#112](https://github.com/anas-makdesi/ddma/pull/112).
- **Outside tools.** Tools that a reproduction needs are added one per pull request and run
  outside the process (files) where their licence asks for it: CORA, JuliaReach (M2.10), SCOTS
  [#106](https://github.com/anas-makdesi/ddma/pull/106), Spot in CI and Oink [#109](https://github.com/anas-makdesi/ddma/pull/109), [#110](https://github.com/anas-makdesi/ddma/pull/110). IntervalMDP.jl [#205](https://github.com/anas-makdesi/ddma/pull/205), PRISM for Markov models and interval Markov decision processes [#207](https://github.com/anas-makdesi/ddma/pull/207). Still needed include
  IMPaCT (wave 6).
- **Distribution.** Wheels for macOS 14 on Apple silicon, for musl-based Linux and for
  free-threaded Python.

## Pull requests by item

Every merged pull request from #40 on, with the item it belongs to. Earlier pull requests are
linked in the M0 and M1 tables.

| Pull requests | Item |
|---|---|
| [#40](https://github.com/anas-makdesi/ddma/pull/40), [#42](https://github.com/anas-makdesi/ddma/pull/42), [#43](https://github.com/anas-makdesi/ddma/pull/43), [#44](https://github.com/anas-makdesi/ddma/pull/44), [#45](https://github.com/anas-makdesi/ddma/pull/45), [#46](https://github.com/anas-makdesi/ddma/pull/46), [#47](https://github.com/anas-makdesi/ddma/pull/47), [#49](https://github.com/anas-makdesi/ddma/pull/49), [#52](https://github.com/anas-makdesi/ddma/pull/52) | M0.6 follow-ups from the M1 review (harness soundness, criteria, tracks, complexity) |
| [#41](https://github.com/anas-makdesi/ddma/pull/41) | M1 review follow-up: core extensibility |
| [#48](https://github.com/anas-makdesi/ddma/pull/48) | M1 review follow-up: theory labels |
| [#50](https://github.com/anas-makdesi/ddma/pull/50), [#53](https://github.com/anas-makdesi/ddma/pull/53), [#55](https://github.com/anas-makdesi/ddma/pull/55), [#58](https://github.com/anas-makdesi/ddma/pull/58), [#62](https://github.com/anas-makdesi/ddma/pull/62), [#107](https://github.com/anas-makdesi/ddma/pull/107) | M2.1 (and M2.2, harness part, in #55) |
| [#54](https://github.com/anas-makdesi/ddma/pull/54), [#57](https://github.com/anas-makdesi/ddma/pull/57), [#59](https://github.com/anas-makdesi/ddma/pull/59) | M2.3 |
| [#56](https://github.com/anas-makdesi/ddma/pull/56), [#60](https://github.com/anas-makdesi/ddma/pull/60), [#61](https://github.com/anas-makdesi/ddma/pull/61), [#64](https://github.com/anas-makdesi/ddma/pull/64), [#66](https://github.com/anas-makdesi/ddma/pull/66) | M0.6: benchmarks, tasks, head-to-head and result store (M2.1 follow-up for #56, #61) |
| [#63](https://github.com/anas-makdesi/ddma/pull/63) | MS (plan) |
| [#65](https://github.com/anas-makdesi/ddma/pull/65) | MS.1 |
| [#67](https://github.com/anas-makdesi/ddma/pull/67) | M2.6 |
| [#68](https://github.com/anas-makdesi/ddma/pull/68) | M2.7 |
| [#69](https://github.com/anas-makdesi/ddma/pull/69), [#70](https://github.com/anas-makdesi/ddma/pull/70), [#95](https://github.com/anas-makdesi/ddma/pull/95) | M2.8 |
| [#71](https://github.com/anas-makdesi/ddma/pull/71), [#82](https://github.com/anas-makdesi/ddma/pull/82) | M2.22 |
| [#72](https://github.com/anas-makdesi/ddma/pull/72), [#86](https://github.com/anas-makdesi/ddma/pull/86), [#105](https://github.com/anas-makdesi/ddma/pull/105) | M5.7 |
| [#73](https://github.com/anas-makdesi/ddma/pull/73), [#74](https://github.com/anas-makdesi/ddma/pull/74), [#75](https://github.com/anas-makdesi/ddma/pull/75), [#76](https://github.com/anas-makdesi/ddma/pull/76), [#79](https://github.com/anas-makdesi/ddma/pull/79), [#84](https://github.com/anas-makdesi/ddma/pull/84), [#87](https://github.com/anas-makdesi/ddma/pull/87) | M5.8 |
| [#77](https://github.com/anas-makdesi/ddma/pull/77), [#80](https://github.com/anas-makdesi/ddma/pull/80), [#81](https://github.com/anas-makdesi/ddma/pull/81) | M1 follow-ups: grid methods give the core `Abstraction` record (MATLAB in #81) |
| [#78](https://github.com/anas-makdesi/ddma/pull/78), [#85](https://github.com/anas-makdesi/ddma/pull/85) | M2.9 |
| [#83](https://github.com/anas-makdesi/ddma/pull/83), [#88](https://github.com/anas-makdesi/ddma/pull/88), [#89](https://github.com/anas-makdesi/ddma/pull/89) | M2.10 (and M3.1 for the `Zonotope` of #88) |
| [#90](https://github.com/anas-makdesi/ddma/pull/90), [#108](https://github.com/anas-makdesi/ddma/pull/108) | M5.6 (#108 also own-data reproductions for M5.8 and M2.9) |
| [#91](https://github.com/anas-makdesi/ddma/pull/91) | M5.1 |
| [#92](https://github.com/anas-makdesi/ddma/pull/92) | M2.11 |
| [#93](https://github.com/anas-makdesi/ddma/pull/93) | M2.12 |
| [#94](https://github.com/anas-makdesi/ddma/pull/94) | M2.13 |
| [#96](https://github.com/anas-makdesi/ddma/pull/96) | M2.14 |
| [#97](https://github.com/anas-makdesi/ddma/pull/97) | M3.2 |
| [#120](https://github.com/anas-makdesi/ddma/pull/120) | M3.1b |
| [#123](https://github.com/anas-makdesi/ddma/pull/123) | M3.6 |
| [#98](https://github.com/anas-makdesi/ddma/pull/98) | M5.9 |
| [#99](https://github.com/anas-makdesi/ddma/pull/99) | M2.15 |
| [#100](https://github.com/anas-makdesi/ddma/pull/100) | M2.16 |
| [#101](https://github.com/anas-makdesi/ddma/pull/101) | M2.17 |
| [#103](https://github.com/anas-makdesi/ddma/pull/103) | Reproduction rule: audit of results not yet reproduced |
| [#104](https://github.com/anas-makdesi/ddma/pull/104) | Reproduction of ddma's own papers (IFAC 2026 cruise control) |
| [#106](https://github.com/anas-makdesi/ddma/pull/106) | Outside tools: SCOTS (cross-check of M2.6) |
| [#109](https://github.com/anas-makdesi/ddma/pull/109) | MS.2, MS.4, MS.6 (and M2.7, the traffic controller) |
| [#110](https://github.com/anas-makdesi/ddma/pull/110) | MS.2, MS.6: solver speed and the Oink cross-check |
| [#112](https://github.com/anas-makdesi/ddma/pull/112) | Ongoing: performance (profiling) |
| [#208](https://github.com/anas-makdesi/ddma/pull/208) | M4: references for the wave 6 core |
| [#209](https://github.com/anas-makdesi/ddma/pull/209) | M4.3 (finite models, $N$ steps) |
| [#212](https://github.com/anas-makdesi/ddma/pull/212) | M4.2 |
| [#215](https://github.com/anas-makdesi/ddma/pull/215) | M2.18 (the relation) |
| [#216](https://github.com/anas-makdesi/ddma/pull/216) | M4.3 (expected cost, $N$ steps) |
| [#218](https://github.com/anas-makdesi/ddma/pull/218) | M4.3 (safety and reach-avoid, no time limit) |
| [#219](https://github.com/anas-makdesi/ddma/pull/219) | M4.5 (guarantees for random systems, core part) |
| [#220](https://github.com/anas-makdesi/ddma/pull/220) | M2.19 |
| [#221](https://github.com/anas-makdesi/ddma/pull/221) | M2.18 (the method) |
| [#222](https://github.com/anas-makdesi/ddma/pull/222) | M2.23 |
| [#224](https://github.com/anas-makdesi/ddma/pull/224) | M4.5 (control through a smaller random model) |
| [#226](https://github.com/anas-makdesi/ddma/pull/226) | M4.3 (temporal logic) |
| [#231](https://github.com/anas-makdesi/ddma/pull/231) | M4.7, M4.8 (models of random systems with split cells, core part) |
| [#232](https://github.com/anas-makdesi/ddma/pull/232) | M2.21 |
| [#233](https://github.com/anas-makdesi/ddma/pull/233) | M2.20 |
| [#234](https://github.com/anas-makdesi/ddma/pull/234) | M4.10, M4.11 (random systems in continuous time, core part) |
| [#237](https://github.com/anas-makdesi/ddma/pull/237) | M4.10 |
| [#239](https://github.com/anas-makdesi/ddma/pull/239) | M4.11 |
| [#236](https://github.com/anas-makdesi/ddma/pull/236) | M4.3 (no time limit for a concrete system) |
| [#240](https://github.com/anas-makdesi/ddma/pull/240) | M4.8 |
| [#242](https://github.com/anas-makdesi/ddma/pull/242) | M2.24 |
| [#243](https://github.com/anas-makdesi/ddma/pull/243) | M2.25 |
| [#244](https://github.com/anas-makdesi/ddma/pull/244) | M2.26 |
| [#245](https://github.com/anas-makdesi/ddma/pull/245) | M2.27 |
| [#248](https://github.com/anas-makdesi/ddma/pull/248) | M2.30 |
| [#247](https://github.com/anas-makdesi/ddma/pull/247) | M2.31 |
| [#249](https://github.com/anas-makdesi/ddma/pull/249) | M2.33 |
| [#250](https://github.com/anas-makdesi/ddma/pull/250) | M2.34 |
| [#268](https://github.com/anas-makdesi/ddma/pull/268) | M2.36 |
| [#253](https://github.com/anas-makdesi/ddma/pull/253) | M2.4, M2.5 |
| [#251](https://github.com/anas-makdesi/ddma/pull/251) | M2.28 |
| [#252](https://github.com/anas-makdesi/ddma/pull/252) | M2.29 |
| [#256](https://github.com/anas-makdesi/ddma/pull/256) | M2.35 |
| [#258](https://github.com/anas-makdesi/ddma/pull/258) | M4.14 |
| [#259](https://github.com/anas-makdesi/ddma/pull/259) | M4.15 |
| [#261](https://github.com/anas-makdesi/ddma/pull/261) | M4.13 |
| [#263](https://github.com/anas-makdesi/ddma/pull/263) | M4.16 |
| [#264](https://github.com/anas-makdesi/ddma/pull/264) | M4.18 |
| [#266](https://github.com/anas-makdesi/ddma/pull/266) | M4.21 |
| [#260](https://github.com/anas-makdesi/ddma/pull/260) | M4.4 |
| [#262](https://github.com/anas-makdesi/ddma/pull/262) | M4.17 |
| [#269](https://github.com/anas-makdesi/ddma/pull/269) | M4.19 |
| [#272](https://github.com/anas-makdesi/ddma/pull/272) | M4.20 |
| [#271](https://github.com/anas-makdesi/ddma/pull/271) | M4.22 |
| [#270](https://github.com/anas-makdesi/ddma/pull/270) | M4.23 |
| [#274](https://github.com/anas-makdesi/ddma/pull/274) | M4.24 |
| [#283](https://github.com/anas-makdesi/ddma/pull/283) | M4.25 |
| [#284](https://github.com/anas-makdesi/ddma/pull/284) | M4.26 |
| [#279](https://github.com/anas-makdesi/ddma/pull/279) | M4.27 |
| [#277](https://github.com/anas-makdesi/ddma/pull/277) | M4.28 |
| [#287](https://github.com/anas-makdesi/ddma/pull/287) | M4.29 |
| [#285](https://github.com/anas-makdesi/ddma/pull/285) | M4.30 |
| [#286](https://github.com/anas-makdesi/ddma/pull/286) | M4.31 |
| [#288](https://github.com/anas-makdesi/ddma/pull/288) | M4.32 |
| [#292](https://github.com/anas-makdesi/ddma/pull/292) | M2.41 |
| [#294](https://github.com/anas-makdesi/ddma/pull/294) | M2.37 |
| [#296](https://github.com/anas-makdesi/ddma/pull/296) | M2.42 |
| [#293](https://github.com/anas-makdesi/ddma/pull/293) | M2.38 |
| [#295](https://github.com/anas-makdesi/ddma/pull/295) | M2.39 |
| [#299](https://github.com/anas-makdesi/ddma/pull/299) | M2.44 |
| [#297](https://github.com/anas-makdesi/ddma/pull/297) | M2.46 |
| [#301](https://github.com/anas-makdesi/ddma/pull/301) | M2.43 |
| [#300](https://github.com/anas-makdesi/ddma/pull/300) | M2.45 |
| [#304](https://github.com/anas-makdesi/ddma/pull/304) | M2.53 |
| [#319](https://github.com/anas-makdesi/ddma/pull/319) | M2.53 |
| [#329](https://github.com/anas-makdesi/ddma/pull/329) | M2.62 |
| [#333](https://github.com/anas-makdesi/ddma/pull/333) | M2.63 |
| [#335](https://github.com/anas-makdesi/ddma/pull/335) | M2.64 |
| [#338](https://github.com/anas-makdesi/ddma/pull/338) | M2.66 |
| [#343](https://github.com/anas-makdesi/ddma/pull/343) | M2.67 |
| [#342](https://github.com/anas-makdesi/ddma/pull/342) | M2.2 (sample limit) |
| [#345](https://github.com/anas-makdesi/ddma/pull/345) | M3.2 (cells of any size without noise) |
| [#337](https://github.com/anas-makdesi/ddma/pull/337) | M3.2 (grid lines where they help most) |
| [#341](https://github.com/anas-makdesi/ddma/pull/341) | MS.3 |
| [#339](https://github.com/anas-makdesi/ddma/pull/339) | M2.65 |
| [#344](https://github.com/anas-makdesi/ddma/pull/344) | M2.68 |
| [#348](https://github.com/anas-makdesi/ddma/pull/348) | M2.69 |
| [#349](https://github.com/anas-makdesi/ddma/pull/349) | M2.70 |
| [#351](https://github.com/anas-makdesi/ddma/pull/351) | M2.71 |
| [#353](https://github.com/anas-makdesi/ddma/pull/353) | M2.72 |
| [#352](https://github.com/anas-makdesi/ddma/pull/352) | M2.73 |
| [#354](https://github.com/anas-makdesi/ddma/pull/354) | M2.74 |
| [#357](https://github.com/anas-makdesi/ddma/pull/357) | M2.75 |
| [#358](https://github.com/anas-makdesi/ddma/pull/358) | M2.76 |
| [#359](https://github.com/anas-makdesi/ddma/pull/359) | M2.77 |
| [#360](https://github.com/anas-makdesi/ddma/pull/360) | M2.78 |
| [#362](https://github.com/anas-makdesi/ddma/pull/362) | M2.79 |
| [#361](https://github.com/anas-makdesi/ddma/pull/361) | M2.80 |
| [#363](https://github.com/anas-makdesi/ddma/pull/363) | M2.81 |
| [#367](https://github.com/anas-makdesi/ddma/pull/367) | M2.82 |
| [#366](https://github.com/anas-makdesi/ddma/pull/366) | M2.83 |
| [#370](https://github.com/anas-makdesi/ddma/pull/370) | M2.84 |
| [#322](https://github.com/anas-makdesi/ddma/pull/322) | M2.61 |
| [#316](https://github.com/anas-makdesi/ddma/pull/316) | M2.58 |
| [#314](https://github.com/anas-makdesi/ddma/pull/314) | M2.59 |
| [#317](https://github.com/anas-makdesi/ddma/pull/317) | M2.60 |
| [#318](https://github.com/anas-makdesi/ddma/pull/318) | M2.57 |
| [#303](https://github.com/anas-makdesi/ddma/pull/303) | M2.49 |
| [#313](https://github.com/anas-makdesi/ddma/pull/313) | M2.55 |
| [#311](https://github.com/anas-makdesi/ddma/pull/311) | M2.47 |
| [#308](https://github.com/anas-makdesi/ddma/pull/308) | M2.48 |
| [#307](https://github.com/anas-makdesi/ddma/pull/307) | M2.51 |
| [#305](https://github.com/anas-makdesi/ddma/pull/305) | M4.33 |
| [#346](https://github.com/anas-makdesi/ddma/pull/346) | M4.35 |
| [#350](https://github.com/anas-makdesi/ddma/pull/350) | M4.36 |
| [#356](https://github.com/anas-makdesi/ddma/pull/356) | M4.37 |
| [#355](https://github.com/anas-makdesi/ddma/pull/355) | M4.38 |
| [#364](https://github.com/anas-makdesi/ddma/pull/364) | M4.40 |
| [#369](https://github.com/anas-makdesi/ddma/pull/369) | M4.42 |
| [#365](https://github.com/anas-makdesi/ddma/pull/365) | M4.41 |
| [#368](https://github.com/anas-makdesi/ddma/pull/368) | M4.39 |
| [#309](https://github.com/anas-makdesi/ddma/pull/309) | M2.52 |
| [#312](https://github.com/anas-makdesi/ddma/pull/312) | M2.50 |
| [#306](https://github.com/anas-makdesi/ddma/pull/306) | M2.54 |
| [#323](https://github.com/anas-makdesi/ddma/pull/323) | M2.56 |
| [#321](https://github.com/anas-makdesi/ddma/pull/321) | M2.40 |
| [#372](https://github.com/anas-makdesi/ddma/pull/372) | M2.86 |
| [#373](https://github.com/anas-makdesi/ddma/pull/373) | M2.87 |
| [#375](https://github.com/anas-makdesi/ddma/pull/375) | M2.85 |
| [#376](https://github.com/anas-makdesi/ddma/pull/376) | M4.43 |
| [#377](https://github.com/anas-makdesi/ddma/pull/377) | M2.90 |
| [#380](https://github.com/anas-makdesi/ddma/pull/380) | M2.89 |
| [#381](https://github.com/anas-makdesi/ddma/pull/381) | M2.88 |
