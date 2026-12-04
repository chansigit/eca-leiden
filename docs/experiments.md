# Experiments

Every experiment, kept or dropped, with its numbers and the reason. Run directory
`$GROUP_SCRATCH/chensj16/eca/runs/eca-leiden-20261204/` (scripts and raw output). Timings on a dev-partition node
(`srun -p dev -c 4`, a shared node: four CPUs of it) unless said; "core" = the C++ call alone (Stats.seconds).

## Before eca-leiden (2026-12-04, eca-rsi docs/history/PERF_20261204.md)

What the design starts from, measured on PBMC68k's 67,588-cell cross-sample graph (scanpy's connectivities):

- scanpy's `sc.tl.leiden(flavor="igraph", n_iterations=2)`: 3.6-4.1 s per call. scanpy builds the igraph graph from
  every stored entry of the symmetric matrix, so each edge is in it twice (twice the work, same objective); its
  random numbers come from Python, one callback per number (0.15-0.25 s).
- igraph's `community_leiden` on the upper triangle, two iterations: 1.3-1.5 s.
- GVE-Leiden (Sahu 2023) on one thread: 0.35-0.47 s, but its quality falls behind as the resolution grows (r 10:
  0.472 against igraph's 0.490-0.492). The cause is that it runs once where scanpy asks igraph for two iterations
  (igraph with one iteration: 0.474-0.476), and that it starts each aggregate graph from singletons instead of the
  partition the local moving found (r 1: -0.009). With both changed, on one thread, deterministic: inside igraph's
  three-seed range at r 0.3-5 and 0.0003 below it at r 10, 0.41-0.54 s.
- The original Leiden's randomised refinement and well-connectedness checks changed nothing measurable there.
- graspologic-native (the CWTS algorithm in Rust) spends a third of its time in hash maps; slower than igraph.

## 1. First version: Jones-Plassmann colouring costs 40 % (dropped)

The first version coloured each level's graph in parallel by Jones-Plassmann rounds (a vertex takes a colour when its
priority beats all uncoloured neighbours). PBMC68k (`first.py`, `one.py`; session node, busy): labels identical at
1, 2, 4 and 8 threads for r 0.3, 1, 2 and 10, quality as igraph's score of the same labels, but 1.04-1.09 s on one
thread. Per level (r 1, one thread): colouring 0.43 s of 1.05 s, because the rounds were many: 84 at level 0, 163
and 270 at the next two (random priorities leave long chains of decreasing priority).

Replaced by greedy colouring in seed-priority order on one thread (one pass over the edges): 0.012-0.024 s per
level, 16-54 colours as before. Kept.

## 2. Refinement scans each vertex's edges twice, not three times (kept)

A vertex's weight to the rest of its community is already the sum of its candidate scan, and when it joins a part,
that part's weight to the rest of the community changes by (its weight to the rest) - 2 (its weight to the part),
so the third scan (over the edges again, to update the part) goes. Measured together with change 1 (it was the same
build): r 1, one thread, 1.07 s -> 0.66 s core on the busy session node.

## 3. Colouring in one pass; level 0's colouring reused by every iteration (kept)

The colour marks are reset once per colouring instead of once per vertex (a second pass over the edges), and level
0 (the input graph, the same in every iteration) is coloured once per call. PBMC68k r 1 (dev node, best of 2):
one thread 0.514 -> 0.478 s, four threads 0.268 -> 0.198 s.

Where four threads still spend their time (r 1): colouring 0.016 s (one thread by design), the serial counting
sorts of refinement and aggregation, and refinement of iteration 2's 16 large communities, one thread each.

## 4. Speed against igraph (dev node; best of 3 core seconds; igraph direct = one run, two iterations)

PBMC68k cross-sample, 67,588 cells, after change 1 (`speed.py`, `speed-1.txt`):

| r | eca-leiden 1 thread | 2 threads | 4 threads | igraph direct | RB eca / igraph seed 0 |
|---|---|---|---|---|---|
| 0.3 | 0.506 s | 0.386 s | 0.276 s | 1.074 s | 0.8800 / 0.8827 |
| 1 | 0.500 s | 0.311 s | 0.252 s | 1.150 s | 0.7753 / 0.7725 |
| 2 | 0.519 s | 0.375 s | 0.250 s | 1.250 s | 0.6882 / 0.6865 |
| 10 | 0.584 s | 0.380 s | 0.312 s | 1.200 s | 0.4906 / 0.4909 |

The input checks in Python (canonical CSR, finite, non-negative, symmetric) take 0.019 s.

## 5. Quality against igraph, first defaults (tolerance 1e-2) (`quality.py`, `quality-1.tsv`)

Six graphs exported from finished runs (`export.py`; one request folder each): an OSP sample (9,007 cells), a lung
zoom-in lineage (17,756), PBMC68k T cells (57,592), lung and PBMC68k cross-sample (58,712; 67,573), a lymph-node
cross-sample (122,695). Resolutions 0.1-10; igraph's `community_leiden` on the upper triangle, two iterations, beta
0.01, seeds 0-2; eca-leiden with 2, 3, 4 iterations, seeds 0-2, four threads. The number is eca's mean RB minus
igraph's mean RB, in 1e-4:

| graph | r 0.1 | 0.3 | 0.5 | 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|---|---|---|
| osp_sample 2 it / 3 it | -1 / 0 | -1 / +2 | -34 / -32 | +32 / +39 | -27 / +1 | -14 / +5 | -11 / +7 | +3 / +19 |
| lung_zoom | -6 / -4 | -12 / -9 | -2 / +13 | -13 / +10 | +3 / +28 | -4 / +19 | +5 / +26 | -15 / +11 |
| pbmc_T | +19 / +22 | +5 / +20 | +139 / +145 | +13 / +22 | -13 / +7 | +10 / +34 | +25 / +54 | -11 / +18 |
| lung_cross | +2 / +4 | +2 / +5 | -5 / +1 | -8 / +1 | -13 / +3 | -11 / +9 | -6 / +18 | -13 / +7 |
| pbmc_cross | -14 / -11 | -19 / -10 | -49 / -19 | -3 / +4 | -13 / +6 | +4 / +22 | +1 / +27 | -9 / +22 |
| lymph | -7 / -4 | -5 / +3 | -3 / +25 | -23 / -7 | -20 / -2 | -28 / -3 | -27 / +5 | -5 / +20 |

Mean core seconds, two iterations (three): osp_sample 0.03 (0.04), lung_zoom 0.04 (0.05), pbmc_T 0.16-0.23
(0.21-0.29), lung_cross 0.11 (0.14), pbmc_cross 0.19-0.23 (0.24-0.29), lymph 0.34-0.37 (0.43-0.47); igraph 0.07-0.09,
0.13-0.14, 0.86-1.08, 0.62-0.66, 1.05-1.27, 2.17-2.44 s. ARI against igraph's seed 0 is within igraph's own seed to
seed range everywhere (e.g. pbmc_cross r 1: eca 0.81-0.92, igraph 0.84-0.87).

With two iterations eca-leiden was 0.001-0.003 below igraph's mean in about half the cells, most at r >= 2; with
three it was above igraph at r >= 1 on every graph but lymph. Three igraph seeds is a thin sample (osp_sample r 0.5:
igraph 0.7780-0.7875), so the low-r cells were repeated with ten seeds (section 7).

## 6. Options against each other (`variants.py`, `variants-1.tsv`)

Mean RB over seeds 0-4 and mean core seconds, four threads; osp_sample, lung_zoom, pbmc_cross at r 0.3, 0.5, 1, 2,
10. The variants: the default (tolerance 1e-2); tolerance 1e-3; 1e-4; 1e-6 with 100 sweeps per level; graphs up to
32,768 vertices moved one vertex at a time; greedy refinement (randomness 0). RB minus the default's, in 1e-4, two
iterations:

| graph, r | tol 1e-3 | tol 1e-4 | tol 1e-6, 100 sweeps | serial < 32768 | greedy refine | default 3 it |
|---|---|---|---|---|---|---|
| osp_sample 0.3 | +4 | +7 | +6 | +5 | 0 | +3 |
| osp_sample 0.5 | +1 | +3 | +3 | +52 | 0 | +3 |
| osp_sample 1 | +3 | +5 | +4 | -26 | -1 | +7 |
| osp_sample 2 | +24 | +16 | +21 | +17 | +7 | +25 |
| osp_sample 10 | +2 | +5 | +2 | -8 | -4 | +16 |
| lung_zoom 0.3 | +6 | +7 | +11 | +17 | +4 | +3 |
| lung_zoom 0.5 | +7 | +10 | -5 | 0 | +3 | +14 |
| lung_zoom 1 | +9 | +7 | +6 | +8 | +8 | +23 |
| lung_zoom 2 | +19 | +17 | +20 | +2 | +2 | +24 |
| lung_zoom 10 | +16 | +21 | +18 | +4 | +4 | +29 |
| pbmc_cross 0.3 | +8 | +3 | +10 | +3 | +6 | +8 |
| pbmc_cross 0.5 | +33 | +35 | +20 | +14 | +23 | +23 |
| pbmc_cross 1 | +10 | +7 | +11 | +2 | +2 | +11 |
| pbmc_cross 2 | +20 | +26 | +23 | +8 | +2 | +23 |
| pbmc_cross 10 | +7 | +7 | +11 | -2 | 0 | +32 |

Seconds, pbmc_cross two iterations: default 0.204-0.249, tolerance 1e-3 0.207-0.272, 1e-4 0.206-0.274, 1e-6
0.208-0.278, serial 0.201-0.321, greedy refinement 0.191-0.249. On the two small graphs every variant is within
0.003 s of the default.

- A tighter tolerance gains about as much as a third iteration at r <= 2 and costs almost nothing (the extra sweeps
  are on small aggregate graphs); 1e-4 and 1e-6 are the same, so the tolerance is not the limit below 1e-4. A third
  iteration still adds 0.0007-0.003 at r 10 on top of 1e-4 (pbmc_cross 0.49368 -> 0.49665).
- Moving graphs up to 32,768 vertices one vertex at a time is a coin toss (osp_sample r 0.5 +52, r 1 -26).
- Greedy refinement is no worse than the randomised one here and 5-10 % faster; kept randomised (Traag's guarantee,
  igraph's beta) since it costs little.

## 7. Low resolutions, ten seeds (`lowr.py`, `lowr-1.tsv`)

pbmc_cross, the graph where eca-leiden fell behind at r 0.1-0.5; tolerance 1e-4; ten seeds each; four threads.
Mean (min-max) RB and mean seconds:

| r | igraph 2 it | eca 2 it | eca 3 it | eca 4 it | eca 6 it | eca serial 2 it | eca serial 3 it |
|---|---|---|---|---|---|---|---|
| 0.1 | 0.9436 (0.9401-0.9445) 1.06 s | 0.9433 0.23 s | 0.9434 0.31 s | 0.9435 0.39 s | 0.9435 0.55 s | 0.9440 0.38 s | 0.9442 0.46 s |
| 0.3 | 0.8806 (0.8695-0.8863) 1.08 s | 0.8792 (0.8742-0.8867) 0.21 s | 0.8800 0.27 s | 0.8805 0.34 s | 0.8810 0.47 s | 0.8832 0.36 s | 0.8835 0.43 s |
| 0.5 | 0.8524 (0.8423-0.8547) 1.10 s | 0.8537 (0.8515-0.8547) 0.20 s | 0.8541 0.26 s | 0.8543 0.31 s | 0.8545 0.42 s | 0.8540 0.37 s | 0.8543 0.43 s |

With ten seeds the low-r gap of section 5 is mostly the thin sample: two iterations with tolerance 1e-4 are at
igraph's mean at r 0.1 and 0.5 and 0.0014 below it at r 0.3, where igraph's own seeds span 0.017. More iterations
add 0.0001-0.0004 each; moving every vertex one at a time (every level serial) adds 0.004 at r 0.3 for 75 % more
time. So two iterations are enough at low r; what is left at r 0.3 comes from moving a whole colour at once.

## 8. Moving a colour in batches (dropped) (`batch.py`, `batch-1.tsv`)

Section 7 left 0.004 at pbmc_cross r 0.3 between moving a whole colour at once and moving one vertex at a time. A
middle way keeps the determinism: cut each colour into pieces of at most B vertices, each piece deciding on the state
the pieces before it left. Tolerance 1e-4, two iterations, ten seeds, four threads; mean RB (seconds):

| graph, r | whole colour | B 4096 | B 1024 | B 256 | one at a time |
|---|---|---|---|---|---|
| pbmc_cross 0.1 | 0.9433 (0.23) | 0.9439 | 0.9436 | 0.9439 (0.25) | 0.9440 (0.39) |
| pbmc_cross 0.3 | 0.8792 (0.22) | 0.8788 | 0.8828 | 0.8788 (0.24) | 0.8832 (0.38) |
| pbmc_cross 0.5 | 0.8537 (0.20) | 0.8522 | 0.8514 | 0.8535 (0.22) | 0.8540 (0.38) |
| pbmc_cross 1 | 0.7762 (0.20) | 0.7764 | 0.7764 | 0.7759 (0.23) | 0.7761 (0.40) |
| pbmc_cross 2 | 0.6890 (0.21) | 0.6892 | 0.6891 | 0.6892 (0.24) | 0.6885 (0.44) |
| lung_cross 0.1 | 0.9785 (0.12) | 0.9786 | 0.9786 | 0.9784 (0.14) | 0.9786 (0.25) |
| lung_cross 0.3 | 0.9574 (0.12) | 0.9573 | 0.9577 | 0.9575 (0.14) | 0.9572 (0.25) |
| lung_cross 0.5 | 0.9409 (0.12) | 0.9409 | 0.9408 | 0.9405 (0.14) | 0.9407 (0.25) |
| lung_cross 1 | 0.9093 (0.12) | 0.9094 | 0.9088 | 0.9089 (0.14) | 0.9095 (0.25) |
| lung_cross 2 | 0.8689 (0.12) | 0.8693 | 0.8692 | 0.8691 (0.14) | 0.8695 (0.25) |

No order: B 1024 gets pbmc_cross r 0.3 to 0.8828 but B 4096 and B 256 do not, and on lung_cross even one vertex at a
time is no better. The r 0.3 difference is which of a few basins a seed lands in (min 0.865-0.875, max 0.886-0.887
for every variant), not a cost of moving a colour at once. The option was removed; tolerance 1e-4 became the default.

## 9. Two iterations or three: the boundary is resolution 1 (`quality2.py`, `quality2-1.tsv`, `summary2.py`)

Tolerance 1e-4 (the new default); all six graphs; r 0.1-10; igraph direct with two iterations and eca-leiden with two
and three, seeds 0-4 each, four threads. eca's mean RB minus igraph's mean, in 1e-4, two iterations / three:

| graph | r 0.1 | 0.3 | 0.5 | 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|---|---|---|
| osp_sample | -1 / 0 | -1 / +1 | -60 / -60 | +20 / +23 | -6 / +7 | -5 / +10 | 0 / +13 | +5 / +17 |
| lung_zoom | -2 / -1 | -11 / -9 | +13 / +16 | -12 / +5 | +10 / +26 | -11 / +3 | -2 / +22 | +2 / +21 |
| pbmc_T | -12 / -11 | -46 / +1 | +87 / +92 | +7 / +12 | +2 / +17 | -15 / +12 | -2 / +21 | -3 / +24 |
| lung_cross | +4 / +5 | -1 / +3 | +3 / +6 | -3 / +3 | +2 / +11 | 0 / +11 | +2 / +17 | -8 / +10 |
| pbmc_cross | -9 / -7 | -21 / -13 | +7 / +12 | +3 / +10 | +11 / +23 | +11 / +29 | +10 / +33 | +2 / +32 |
| lymph | -6 / +2 | -2 / +3 | +7 / +15 | 0 / +17 | -4 / +7 | -14 / 0 | -5 / +11 | 0 / +20 |

Mean core seconds, two / three iterations (igraph): osp_sample 0.03 / 0.04 (0.07-0.09), lung_zoom 0.04 / 0.05
(0.13-0.14), pbmc_T 0.18-0.27 / 0.23-0.33 (0.85-1.21), lung_cross 0.12 / 0.15 (0.62-0.78), pbmc_cross 0.19-0.26 /
0.24-0.32 (1.05-1.27), lymph 0.35-0.39 / 0.44-0.48 (2.15-2.43).

- From r 1 on, three iterations are above igraph's mean in all 30 cells (+0.3 to +33); two are below it in nine, by
  up to 15 (lung_zoom r 1 and 3, pbmc_T r 3, lymph r 3).
- Below r 1, two and three iterations are within igraph's own seed spread (igraph's min-max there spans 2-130); the
  third adds +5 on average, mostly one seed out of a poor basin (pbmc_T r 0.3: one seed at 0.8313 with two, none
  with three). osp_sample r 0.5 (-60 with either) is basins too: igraph's five seeds span 0.7780-0.7893, all of
  eca's ten are at 0.7778-0.7784, and section 7 showed more iterations do not leave such a basin.
- A third iteration costs 25-35 % more time.

So `default_iterations(r)` = 2 below r 1, 3 from r 1 on (owner: "小resolution两轮就够").

## 10. A resolution sweep: several resolutions at once (`sweep.py`, `overhead.py`)

Owner 2026-12-04: sweeps of many resolutions are common; can they be faster than one call per resolution? Twenty
resolutions (0.1-2.0 by 0.1, default iterations, seed 0) on four CPUs of a dev node: one after another at four
threads (pinned), against two at a time with two threads each and four at a time with one thread each (Python
threads, each restricted to its own CPUs; the C++ call releases the GIL). Seconds for the twenty, two repeats:

| graph | 1 x 4 threads | 2 x 2 threads | 4 x 1 thread | gain |
|---|---|---|---|---|
| osp_sample, 9,007 | 0.97 / 0.97 | 0.47 / 0.47 | 0.34 / 0.34 | 2.9x |
| lung_zoom, 17,756 | 1.34 / 1.31 | 0.68 / 0.69 | 0.54 / 0.55 | 2.4x |
| pbmc_cross, 67,573 | 6.27 / 6.08 | 4.01 / 3.88 | 3.61 / 3.53 | 1.7x |
| lymph, 122,695 | 10.19 / 9.92 | 7.45 / 7.62 | 6.94 / 7.20 | 1.4x |

The labels of every resolution are identical in all three ways (they do not depend on the number of threads). One
run uses four threads only partly (pbmc_cross r 0.5: 0.53 s on one thread, 0.23 s on four), the more so the
smaller the graph; separate runs share nothing and scale almost fully. The large graph gains least, likely because
four runs share the memory bandwidth.

The first version of this test left the threads unpinned: lung_zoom one after another took 3.0 s instead of 1.3 s,
and a single call at four threads once took 0.94 s instead of 0.06 s (`overhead.py`), the stacked-threads effect
eca-umap found. Outside the C++ call a call costs 0.003-0.017 s (input checks 0.008 s at 17,756 vertices, 0.019 s
at 67,573), so checking the graph once per sweep saves little.

`leiden_many` (kept; owner: do it): the graph is checked once, the threads are shared out among the resolutions
(highest resolution first, as it runs more iterations), and with pinning each group of threads gets its own CPUs.
`many.py`, four CPUs, the same twenty resolutions, against `leiden` one by one at four threads; labels identical:

| graph | one by one | leiden_many |
|---|---|---|
| osp_sample | 0.96 s | 0.33 s |
| lung_zoom | 1.31 s | 0.55 s |
| pbmc_cross | 6.20 s | 3.36 s |
| lymph | 10.58 s | 6.69 s |

Starting a resolution from a neighbouring resolution's result (like iteration 2 starts from iteration 1) was not
tried: a resolution's labels would then depend on which other resolutions the sweep holds (owner: not wanted).
