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

## 11. Where one resolution spends its time; sweeps per level 20 -> 6 (kept) (`prof.py`, `single.py`, `sweeps.py`)

Owner 2026-12-04: one resolution still has much room. PBMC68k cross-sample r 0.5, one thread, 0.533 s
(ECA_LEIDEN_VERBOSE=1): local moving 0.245 s, of which level 0 of the first iteration 0.214 s; refinement 0.146 s
(level 0: 0.041 s per iteration); aggregation 0.10 s; colouring 0.032 s (one thread by design, so its share grows
with the threads: 13 % of the 0.246 s at four). Iterations 2 and 3 cost 0.09 s each, mostly refinement and
aggregation of level 0, whose local moving takes 3-5 sweeps.

Level 0 of the first iteration ran into the cap of 20 sweeps: after four sweeps (49,117, 14,202, 6,337, 3,336
moves) the moves grew again, 2,810 to 11,817 per sweep in sweeps 5-14 and 561 in sweep 20, with real gains (the
sum of the sweeps' gains matches the partition's modularity): communities merging into each other one vertex at a
time, which the aggregate graph does in one move.

Two things that did not help:

- Stopping level 0 earlier by tolerance (1e-2 at level 0, 1e-4 at level 1): no time saved, as every sweep's gain
  is above both (pbmc_cross r 0.5 0.207 -> 0.208 s; lymph 0.377 -> 0.377 s).
- Renumbering the vertices by reverse Cuthill-McKee so neighbours sit close in memory (mean |i - j| of an edge
  22,513 -> 6,480 on pbmc_cross): one thread 0.526 -> 0.471 s, four 0.199 -> 0.189 s, but the renumbering itself
  (scipy) takes 0.070 s (lymph 0.130 s). Dropped.

The sweep cap, mean RB over seeds 0-4 (four threads; seconds at four threads and at one):

| graph, r | 4 sweeps | 6 | 10 | 20 (before) |
|---|---|---|---|---|
| pbmc_cross 0.3 | 0.88360 0.194/0.436 s | 0.88372 0.200/0.456 | 0.88365 0.209/0.474 | 0.88082 0.226/0.530 |
| pbmc_cross 0.5 | 0.85379 0.189/0.433 | 0.85452 0.192/0.459 | 0.85438 0.200/0.476 | 0.85363 0.212/0.538 |
| pbmc_cross 1 | 0.77734 0.244/0.590 | 0.77756 0.250/0.610 | 0.77696 0.255/0.630 | 0.77730 0.267/0.693 |
| pbmc_cross 2 | 0.69146 0.249/0.608 | 0.69110 0.258/0.637 | 0.69101 0.265/0.661 | 0.69009 0.286/0.746 |
| pbmc_cross 5 | 0.57208 0.272/0.632 | 0.57266 0.291/0.673 | 0.57328 0.308/0.718 | 0.57287 0.327/0.782 |
| lymph 0.3 | 0.91696 0.327/0.819 | 0.91683 0.346/0.893 | 0.91667 0.369/0.996 | 0.91733 0.393/1.098 |
| lymph 0.5 | 0.88738 0.320/0.827 | 0.88893 0.337/0.891 | 0.88893 0.362/0.996 | 0.88881 0.389/1.106 |
| lymph 1 | 0.84397 0.410/1.094 | 0.84446 0.430/1.159 | 0.84457 0.455/1.263 | 0.84424 0.485/1.376 |
| lymph 2 | 0.79157 0.414/1.101 | 0.79160 0.434/1.174 | 0.79008 0.458/1.280 | 0.78897 0.490/1.404 |
| lymph 5 | 0.70870 0.420/1.119 | 0.70868 0.442/1.192 | 0.70755 0.467/1.302 | 0.70627 0.507/1.461 |
| lung_cross 0.3 | 0.95676 0.102/0.263 | 0.95755 0.108/0.287 | 0.95745 0.114/0.311 | 0.95722 0.121/0.340 |
| lung_cross 0.5 | 0.94070 0.102/0.264 | 0.94104 0.108/0.287 | 0.94104 0.114/0.310 | 0.94089 0.121/0.338 |
| lung_cross 1 | 0.90991 0.132/0.348 | 0.91010 0.139/0.375 | 0.90997 0.145/0.397 | 0.90966 0.152/0.422 |
| lung_cross 2 | 0.86966 0.133/0.350 | 0.87023 0.140/0.375 | 0.87033 0.146/0.401 | 0.87018 0.153/0.422 |
| lung_cross 5 | 0.80855 0.133/0.354 | 0.80882 0.139/0.379 | 0.80843 0.148/0.405 | 0.80862 0.153/0.420 |
| osp_sample 0.3 | 0.84947 0.025/0.042 | 0.84902 0.026/0.044 | 0.84957 0.026/0.046 | 0.84962 0.027/0.046 |
| osp_sample 0.5 | 0.78165 0.025/0.043 | 0.77743 0.026/0.046 | 0.77820 0.027/0.048 | 0.77815 0.027/0.049 |
| osp_sample 1 | 0.69458 0.030/0.059 | 0.69469 0.033/0.063 | 0.69490 0.035/0.068 | 0.69496 0.036/0.071 |
| osp_sample 2 | 0.58051 0.033/0.061 | 0.58035 0.036/0.066 | 0.58062 0.039/0.071 | 0.58018 0.043/0.076 |
| osp_sample 5 | 0.45497 0.037/0.064 | 0.45615 0.040/0.068 | 0.45599 0.042/0.072 | 0.45578 0.044/0.073 |

Fewer sweeps are no worse: 6 against 20 is +5e-4 on average over the 20 rows (from -7e-4 to +29e-4), and 10-25 %
faster on one thread (lymph r 0.5 1.106 -> 0.891 s). Six became the default; 4 is a little faster again but less
even (lymph r 0.5 -1.5e-3, osp_sample r 0.5 +3.5e-3).

## 12. Sweep cap: the input graph only (kept) (`quality2.py` -> `quality2-2.tsv`; `upper.py` -> `upper-1.tsv`)

Section 9's comparison with igraph repeated with every level capped at 6 sweeps (`quality2-2.tsv`): the three
large graphs gained (pbmc_cross -1 to +36 against igraph's mean, lymph -7 to +35, in 1e-4), but small graphs lost at
low resolutions (lung_zoom r 0.3 -24 with all five seeds at 0.9062-0.9065, below igraph's 0.9083-0.9090; osp_sample
r 0.3 -7). Capping only the input graph's level and leaving the aggregate levels at 20 (mean RB, seeds 0-4, default
iterations, four threads; seconds):

| graph, r | all levels 6 | input graph 6, others 20 | all levels 20 |
|---|---|---|---|
| osp_sample 0.1 / 0.3 / 0.5 | 0.93461 / 0.84902 / 0.77743 | 0.93460 / 0.84916 / 0.77794 | 0.93496 / 0.84962 / 0.77815 |
| osp_sample 1 / 2 / 5 | 0.69469 / 0.58035 / 0.45615 | 0.69498 / 0.57998 / 0.45547 | 0.69496 / 0.58018 / 0.45578 |
| lung_zoom 0.1 / 0.3 / 0.5 | 0.96191 / 0.90631 / 0.87738 | 0.96229 / 0.90844 / 0.87732 | 0.96218 / 0.90760 / 0.87716 |
| lung_zoom 1 / 2 / 5 | 0.82800 / 0.77503 / 0.70141 | 0.82880 / 0.77571 / 0.70163 | 0.82829 / 0.77573 / 0.70135 |
| pbmc_T 0.1 / 0.3 / 0.5 | 0.92697 / 0.85419 / 0.81242 | 0.92786 / 0.85571 / 0.81301 | 0.92589 / 0.84819 / 0.80951 |
| pbmc_T 1 / 2 / 5 | 0.71542 / 0.61799 / 0.49124 | 0.71584 / 0.61923 / 0.49205 | 0.71702 / 0.61759 / 0.48998 |
| pbmc_cross 0.1 / 0.3 / 0.5 | 0.94415 / 0.88372 / 0.85452 | 0.94331 / 0.88448 / 0.85280 | 0.94301 / 0.88082 / 0.85363 |
| pbmc_cross 1 / 2 / 5 | 0.77756 / 0.69110 / 0.57266 | 0.77777 / 0.69179 / 0.57337 | 0.77730 / 0.69009 / 0.57287 |
| lymph 0.1 / 0.3 / 0.5 | 0.96283 / 0.91683 / 0.88893 | 0.96264 / 0.91679 / 0.88927 | 0.96212 / 0.91733 / 0.88881 |
| lymph 1 / 2 / 5 | 0.84446 / 0.79160 / 0.70868 | 0.84481 / 0.79136 / 0.70854 | 0.84424 / 0.78897 / 0.70627 |

Seconds, input graph 6 / others 20 against all 6: the same within 0.004 s up to r 2, +0.02 s at r 5 on the 58,000-
and 67,000-cell graphs. Against all 6 it gains +3e-4 on average (lung_zoom r 0.3 +21, pbmc_T +4 to +15, pbmc_cross
r 0.5 -17); against all 20 it is ahead on every large graph and 2-5e-4 behind on osp_sample below r 1. Kept:
`max_sweeps` (6) is the input graph's cap, the aggregate levels have 20.

## 13. Colouring on several threads (dropped)

Greedy colouring in priority order on several threads, giving the same colours as one thread: each vertex counts its
earlier neighbours and is coloured once the last of them is. First with rounds (a barrier per round): PBMC68k level
0 at four threads 0.016 -> 0.009 s (lymph 0.031 -> 0.015 s), but the first aggregate level 0.007 -> 0.012 s, its
rounds being many and short. Then without rounds: the thread whose decrement makes a vertex ready colours it at once
(its earlier neighbours' colours were written before their decrements, which it has acquired). Labels are identical
at 1-16 threads (tests; `speed2.py`).

Dropped after the 16-CPU timings (`prof16.py`, job 54732945, AMD EPYC 9384X; colour seconds summed over the levels,
pbmc_cross r 0.5): 0.025 on one thread (the serial code), 0.037-0.041 on 2-16 pinned threads; lymph r 0.5 0.043
against 0.051-0.063. On this node's Xeon Gold 5118 the same: PBMC68k r 0.5 0.040 serial against 0.082-0.088 at 4
and 16 threads. The ready-counting costs more than one thread spends on the whole graph, so colouring is serial
again; level 0's colouring is still computed once per call (section 3).

## 14. Where 16 threads wait (kept: three changes that keep every label) (`phases.py`, `ab.py`, `same.py`)

On 16 threads a call is barely faster than on 4 (PBMC68k r 0.5, Xeon Gold 5118: 0.274 s at 4, 0.312 s at 16). A
`perf` profile at 16 threads puts about 65 % of the samples in libgomp's spin-wait: threads wait at barriers for
serial stretches and for the one thread with the largest piece. Per-level timings (`ECA_LEIDEN_VERBOSE=1`) show
which:

- move: an aggregate level has 27-54 colours and up to 20 sweeps, each colour two barriers, many colours with no
  vertex left to revisit;
- refine: one thread per community; in the second iteration PBMC68k has 13 communities, the largest 18,224 of
  67,573 vertices, so one thread refines 27 % of the graph while the others wait (0.021 s of iteration 2's level 0
  at 16 threads, 0.057 s at one);
- aggregate: at level 0 on 16 threads 0.0096 s allocating the 1.6 million-entry edge buffers and 0.0072 s the output
  graph against 0.0024 s merging the edges: the time is one thread zeroing fresh memory and taking its page faults.

Changes, all giving the same labels as before at 1, 4 and 16 threads on five graphs at r 0.5 and 2 (`same.py`):

1. move skips colours with nothing to revisit, and a sweep with fewer than 1,024 vertices to revisit runs on one
   thread (no barriers);
2. refine's per-vertex setup (singleton part, its weight to the rest of its community) runs over all vertices in
   parallel, outside the per-community tasks; aggregate's per-part sums and the level's bookkeeping (community
   totals, counts of distinct labels) are parallel loops;
3. the edge buffers are kept from level to level and never zeroed (an allocator whose resize leaves elements unset),
   so only the first level maps new memory and the threads that fill it fault it in.

Best of 3 seconds on this node (16 CPUs, threads pinned to the first T); before = section 12's code, (1) alone
measured separately: PBMC68k r 0.5 T16 0.300 -> 0.261, lymph r 2 T16 0.476 -> 0.432:

| graph, r | T1 before / after | T4 before / after | T8 before / after | T16 before / after |
|---|---|---|---|---|
| pbmc_cross 0.5 | 0.551 / 0.532 | 0.380 / 0.322 | 0.313 / 0.250 | 0.305 / 0.226 |
| pbmc_cross 2 | 0.791 / 0.767 | 0.466 / 0.409 | 0.397 / 0.324 | 0.359 / 0.282 |
| lymph 0.5 | 1.066 / 1.042 | 0.585 / 0.511 | 0.472 / 0.397 | 0.422 / 0.346 |
| lymph 2 | 1.461 / 1.413 | 0.796 / 0.698 | 0.560 / 0.485 | 0.490 / 0.402 |
| lung_cross 0.5 | 0.358 / 0.344 | 0.210 / 0.199 | 0.155 / 0.145 | 0.139 / 0.131 |
| lung_cross 2 | 0.458 / 0.446 | 0.243 / 0.227 | 0.191 / 0.180 | 0.203 / 0.157 |

(2) alone was within noise (PBMC68k r 0.5 T16 0.262 with it, 0.261 without); (3) gave most of the rest (aggregate at
level 0, 16 threads, 0.022 -> 0.006 s). What is left at 16 threads is mostly refine's largest community.

## 15. Refinement by colour classes (dropped) (`rbq.py` -> `rbq-1.tsv`, `rbsum.py`, `phases.py`)

To take the largest community off one thread: refinement over the whole graph one colour class at a time (the move
step's colouring), each class deciding against the state at its start and then applying (same-colour vertices are
not adjacent, so none joins a part another is leaving), part totals in fixed point added atomically, each vertex's
random number by name. Labels were the same at 1, 4 and 16 threads. Against refinement per community (seeds 0-4,
default iterations, four threads, six graphs, r 0.1-10, 48 rows): mean RB -0.4e-4 (from -18.6e-4, lung_zoom r 0.3,
below igraph's five-seed range but inside its spread over 20 seeds, section 17, to +20.8e-4). It was not faster: refine at four threads PBMC68k r 0.5 0.087 -> 0.130 s, lymph
r 0.5 0.137 -> 0.194 s; at 16 threads 0.078 -> 0.079 s and 0.099 -> 0.110 s; the whole call 5-20 % slower at four
threads. A class-by-class pass scales no better than the per-community tasks, and it costs barriers and a second
scan of each moving vertex's edges.

## 16. One socket or two (`numa.py`)

This node's 16 CPUs are 12 on one socket (0, 2, .., 22) and 4 on the other (1, 3, 5, 7), so "the first T CPUs" in
sections 11-15 spans both sockets from T = 2 on. Same build, best of 3 seconds:

| graph, r | 4 one / two sockets | 8 one / two sockets | 12 one socket | 16 (12 + 4) |
|---|---|---|---|---|
| pbmc_cross 0.5 | 0.253 / 0.321 | 0.206 / 0.252 | 0.212 | 0.232 |
| pbmc_cross 2 | 0.336 / 0.431 | 0.261 / 0.318 | 0.245 | 0.272 |
| lymph 0.5 | 0.423 / 0.547 | 0.339 / 0.397 | 0.314 | 0.346 |
| lymph 2 | 0.549 / 0.709 | 0.399 / 0.476 | 0.405 | 0.379 |

The same threads on one socket are 20-25 % faster: the community arrays and totals the threads share cross the
socket link. On one socket a call still stops gaining past about 8 threads (PBMC68k r 0.5 on one thread 0.53 s:
2.1x at 4, 2.6x at 8). The serial parts bound it: colouring (0.040 s of the call on any number of threads), the
largest community's refinement, the bookkeeping outside the phases (about 0.01 s).

## 17. Colouring in vertex order (kept) (`rbq.py` -> `col-1.tsv`, `rbsum.py`, `lz.py`)

After sections 13-16 colouring was the largest serial step (PBMC68k r 0.5: 0.040 s of the call on any number of
threads, lymph 0.068 s). It visited the vertices in an order from the seed, so each row of the graph was a random
memory access. Now it colours in vertex order (rows in memory order) and the seed puts the colour classes in order
instead (the order the local moving visits them). Colour time: PBMC68k r 0.5 0.040 -> 0.018 s, r 2 0.050 -> 0.024
s, lymph r 0.5 0.068 -> 0.029 s, r 2 0.086 -> 0.038 s. Labels change; the same at 1, 4 and 16 threads.

Quality against the seed-order colouring (seeds 0-4, default iterations, four threads, six graphs, r 0.1-10, 48
rows): mean RB +1.0e-4, from -20.2e-4 (pbmc_T r 3) to +84.3e-4 (osp_sample r 0.5), seed noise both ways; four-thread
seconds 5-14 % lower. One row fell below igraph's five-seed range (lung_zoom r 0.3, -18.7e-4; section 15 too), so
lung_zoom at r 0.1/0.3/0.5 got 20 seeds each (mean RB, its standard deviation over seeds in 1e-4):

| r | igraph (2 iterations) | seed-order colouring | vertex-order colouring |
|---|---|---|---|
| 0.1 | 0.96236 (1.7) | 0.96230 (3.0) | 0.96231 (3.4) |
| 0.3 | 0.90874 (15.7) | 0.90789 (17.7) | 0.90799 (17.8) |
| 0.5 | 0.87708 (14.7) | 0.87686 (20.4) | 0.87750 (18.7) |

Inside igraph's spread at all three: five seeds made its range look narrower than it is.

## 18. Input check in C++ on the call's threads (kept)

The Python wrapper checked symmetry with scipy's `a != a.T`, on one thread, at every call: 0.047 s for PBMC68k's
1.6 million edges and 0.112 s for lymph's 2.8 million, a fifth to a third of a 16-thread call, outside the time
the C++ code reports. The check (index range, finite, non-negative, every edge's mirror present with the same
weight, by binary search in the sorted rows) is now one C++ pass on the call's threads; leiden_many runs it once.
Looking up the mirror of every edge took 0.088 s on one thread for PBMC68k, more than scipy; looking up only the
edges above the diagonal and comparing the counts above and below (rows have no duplicates, so equal counts make
every edge below a mirror) takes 0.049 s on one thread, 0.014 s on four, 0.004 s on 16 (lymph 0.078 / 0.029 /
0.009 s, scipy 0.112 s).

Whole-call wall seconds (`abw.py`, best of 3, threads pinned to this node's first T CPUs; start = section 12's
code, then section 14, then sections 17-18):

| graph, r | T1 | T4 start / 14 / now | T8 start / 14 / now | T16 start / 14 / now |
|---|---|---|---|---|
| pbmc_cross 0.5 | 0.61 | 0.447 / 0.404 / 0.344 | 0.384 / 0.323 / 0.256 | 0.399 / 0.344 / 0.238 |
| pbmc_cross 2 | 0.83-0.86 | 0.528 / 0.450 / 0.389 | 0.441 / 0.376 / 0.301 | 0.433 / 0.358 / 0.255 |
| lymph 0.5 | 1.20-1.22 | 0.688 / 0.617 / 0.509 | 0.587 / 0.515 / 0.374 | 0.522 / 0.460 / 0.308 |
| lymph 2 | 1.52-1.54 | 0.856 / 0.753 / 0.636 | 0.675 / 0.597 / 0.459 | 0.592 / 0.508 / 0.346 |
| lung_cross 0.5 | 0.37-0.38 | 0.225 / 0.214 / 0.182 | 0.184 / 0.177 / 0.140 | 0.168 / 0.159 / 0.116 |
| lung_cross 2 | 0.47-0.48 | 0.276 / 0.257 / 0.227 | 0.228 / 0.214 / 0.178 | 0.191 / 0.184 / 0.142 |

## 19. The first aggregate level converges slowly; serial_below (unchanged)

`ECA_LEIDEN_VERBOSE=2` now prints each sweep's vertices to revisit and its seconds. On PBMC68k r 0.5 the first
aggregate level (21,795 vertices, 1.09 million edges, 27 colours) is the largest single cost on 16 threads (0.067 s
of about 0.21, its local moving 0.047 s against 0.072 s on one thread): it runs all 20 sweeps, the later ones
revisiting 900-2,000 vertices and moving 60-400, a few microseconds of work per colour against two barriers. The
quality computed after each sweep (temporary code) rises by twice the reported gain every sweep, 368,565 after sweep
7 to 385,165 after sweep 20 (edge-weight units, both directions): the moves are real, not vertices going back and
forth, so fewer sweeps would lose quality (as section 12 found).

Moving such a level one vertex at a time instead (`serial_below` above its size), best of 3 seconds, mean RB of seeds
0-4 at 16 threads:

| graph, r | serial_below 2048: T1 / T4 / T16, RB | 8192 | 32768 |
|---|---|---|---|
| pbmc_cross 0.5 | 0.522 / 0.292 / 0.246, 0.85422 | 0.520 / 0.285 / 0.201, 0.85423 | 0.508 / 0.302 / 0.246, 0.85387 |
| pbmc_cross 2 | 0.712 / 0.358 / 0.245, 0.69196 | 0.714 / 0.353 / 0.236, 0.69199 | 0.721 / 0.418 / 0.318, 0.69186 |
| lymph 0.5 | 1.018 / 0.457 / 0.295, 0.88849 | 1.028 / 0.458 / 0.283, 0.88849 | 1.037 / 0.479 / 0.282, 0.88944 |
| lymph 2 | 1.365 / 0.621 / 0.326, 0.79145 | 1.370 / 0.624 / 0.328, 0.79145 | 1.375 / 0.618 / 0.326, 0.79182 |

No consistent gain; 2048 stays.
