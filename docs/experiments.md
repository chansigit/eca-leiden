# Experiments

Every experiment, kept or dropped, with its numbers and the reason. The scripts and raw output named below are in
the authors' run directory, not in this repository. Timings on a dev-partition node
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

## 20. Two modes, integer weights, one build per CPU family (kept) (`ab2.py` -> `ab2-1.txt`, `same2.py`)

Owner 2026-12-04: a switch for "same seed, same labels", off by default for speed. `deterministic=True` is the
algorithm of sections 1-19. The fast mode (default) moves vertices on all threads at once, each as soon as it has
decided (community totals by atomic integer additions), and refines all vertices at once: a vertex leaves its
singleton part only by turning its size 1 -> 0 (fails if somebody joined meanwhile), and joins part r only by turning
r's size s -> s + 1 for s > 0 (fails if r's own vertex left meanwhile; then it stays), so every part keeps the vertex
it was founded on and stays connected. One thread: the same labels for a seed.

At the same time every weight became a 64-bit integer: the input's float or double weights times 2^shift (2m just
below 2^61), the fraction cut off. Integer sums do not depend on the order of the additions, so vector code gives the
scalar code's bytes and every CPU gives the same labels. src/leiden.cpp is compiled six times (x86-64, x86-64-v3,
znver2, x86-64-v4, skylake-avx512, znver4; each -O3 -ffp-contract=off, its own namespace) and src/dispatch.cpp picks
one at load time (`eca_leiden.build()`, `ECA_LEIDEN_ARCH=<name>` forces one), as eca-umap and eca-deg do.

Deterministic labels identical to 9e779b9 at 1, 4 and 16 threads (pbmc_cross, lung_zoom, osp_sample, r 0.5 and 2), and
identical across the builds runnable here (test_same_labels_on_every_build). Best of 3 wall seconds of the call,
modularity (dev node, Zen4: the znver4 build):

| graph, r | old T1 / T4 | det T1 / T4 | fast T1 / T4 | RB old = det / fast |
|---|---|---|---|---|
| pbmc_cross 0.5 | 0.476 / 0.177 | 0.477 / 0.173 | 0.400 / 0.116 | 0.8533 / 0.8550 |
| pbmc_cross 2 | 0.649 / 0.235 | 0.653 / 0.235 | 0.566 / 0.164 | 0.6921 / 0.6892 |
| lymph 0.5 | 0.955 / 0.308 | 0.954 / 0.307 | 0.750 / 0.212 | 0.8856 / 0.8863 |
| lymph 2 | 1.236 / 0.402 | 1.251 / 0.404 | 0.996 / 0.282 | 0.7940 / 0.7893 |
| lung_cross 0.5 | 0.303 / 0.105 | 0.305 / 0.105 | 0.255 / 0.075 | 0.9411 / 0.9401 |

The fast mode saves the colouring and both barriers per colour: 16-21 % on one thread, 29-34 % on four.

## 21. Input check by a hash; edges printed per level (kept) (`ab2-2.txt`)

The symmetry check looked each entry's mirror up (section 18). Now one pass: every entry above the diagonal adds
mix(row, column, weight bits) to a 64-bit sum, every entry below subtracts mix(column, row, weight bits); a symmetric
matrix sums to 0 (a non-symmetric one passes with probability 2^-64). A row not strictly increasing returns code 5 and
Python then sorts and sums duplicates and checks again (test_unsorted_rows). Whole call, det, T1: pbmc_cross r 0.5
0.477 -> 0.453 s (two dev jobs on the same node).

## 22. Scans, batched exp, aggregate rows written in place (kept) (`edits/e1_scan.py`, `e2.py`; `ab2-2.txt`)

Per level on PBMC68k r 0.5, fast, one thread (`lv2.py` -> `lv2-1.txt`): iteration 0 level 0 moving 0.091 s,
refinement 0.020, aggregation 0.033; the first aggregate level (1.08 million edges) runs 20 sweeps; refinement 0.12 s
in all, of which exp about 30 %. Changes: the graph passed by value with restrict pointers; one Acc struct per scan
kept in registers; the refinement's exp for all of a vertex's choices at once (AVX-512 8 lanes / AVX2 4 lanes, the
scalar exp_neg's bits exactly: Horner without FMA, 2^k added to the exponent bits); the aggregate graph's rows left
with gaps (CSR with a row end per row) instead of being copied into a packed graph. Labels identical.

| graph, r | det T1 / T4 before -> after | fast T1 / T4 before -> after |
|---|---|---|
| pbmc_cross 0.5 | 0.453 / 0.195 -> 0.366 / 0.170 | 0.373 / 0.132 -> 0.299 / 0.117 |
| pbmc_cross 2 | 0.630 / 0.263 -> 0.525 / 0.240 | 0.540 / 0.187 -> 0.460 / 0.169 |
| lymph 0.5 | 0.905 / 0.333 -> 0.752 / 0.298 | 0.694 / 0.236 -> 0.582 / 0.212 |
| lymph 2 | 1.195 / 0.434 -> 1.010 / 0.393 | 0.939 / 0.316 -> 0.802 / 0.287 |
| lung_cross 0.5 | 0.288 / 0.123 -> 0.244 / 0.112 | 0.238 / 0.089 -> 0.205 / 0.082 |

## 23. Vector gathers in the scans (dropped, except the refinement's own-community sum) (`edits/e3_simd.py`; `ab2-3.txt`)

After local moving most of a vertex's neighbours are in its own community. Tried: gather 16 (AVX-512) or 8 (AVX2)
neighbours' labels, compare with the vertex's own, add the matching weights with masked integer adds, and send only
the others through the scalar table. Labels identical. Best of 3 (dev, Zen4), fast T1:

| graph, r | no gather (p3) | gather, znver4 build | gather, AVX2 build | scalar build (sse2) |
|---|---|---|---|---|
| pbmc_cross 0.5 | 0.297 | 0.302 | 0.348 | 0.335 |
| pbmc_cross 2 | 0.460 | 0.425 | 0.496 | 0.506 |
| lymph 0.5 | 0.580 | 0.571 | 0.698 | 0.641 |
| lymph 2 | 0.799 | 0.764 | 0.929 | 0.883 |

Neutral to 8 % on Zen4's AVX-512, and the AVX2 build was slower than plain scalar code (Zen4's AVX2 gathers are slow);
on the session node's Skylake, pbmc_cross r 0.5 T1 0.380 (p3) against 0.412 s. Dropped for the move and refinement
scans (section 24 does better without vectors); kept only for refine_init's sum of a vertex's weight to its own
community, which has no table behind it.

## 24. Branch-free scans; bookkeeping on all threads (kept) (`edits/e4_book.py`, `e5_branchless.py`; `perfmode.py`, `ab2-4.txt`)

perf stat on the session node (Xeon 5118, skx build, PBMC68k r 0.5 and 2, fast, one thread): 6.5 % of branches
mispredicted, about one per two edges: "is this neighbour's community new?" and "is it the own one?" cannot be
predicted. Now Acc::add has no branch: a label's slot is either its old one or the next free one (a conditional
move), the weight array is kept zero past the used part, and an edge to leave out is added with weight 0. Cycles
36.6 -> 31.4 billion, branch misses 440 -> 204 million, instructions per cycle 1.09 -> 1.45. Also: the aggregation's
renumbering, counting and grouping run on the team (block prefix sums; atomic counts then a sort per group). Labels
identical. Best of 3 (dev, Zen4):

| graph, r | fast T1 p3 -> p5 | fast T4 p3 -> p5 | det T1 p3 -> p5 | det T4 p3 -> p5 |
|---|---|---|---|---|
| pbmc_cross 0.5 | 0.296 -> 0.262 | 0.117 -> 0.106 | 0.367 -> 0.330 | 0.169 -> 0.159 |
| pbmc_cross 2 | 0.459 -> 0.368 | 0.168 -> 0.149 | 0.525 -> 0.442 | 0.239 -> 0.212 |
| lymph 0.5 | 0.583 -> 0.504 | 0.211 -> 0.196 | 0.762 -> 0.699 | 0.298 -> 0.285 |
| lymph 2 | 0.801 -> 0.674 | 0.282 -> 0.262 | 1.010 -> 0.903 | 0.389 -> 0.366 |
| heart360 0.5 | 2.083 -> 1.999 | 0.696 -> 0.692 | 2.921 -> 2.889 | 1.038 -> 1.056 |
| heart360 2 | 3.019 -> 2.739 | 0.970 -> 0.939 | 3.957 -> 3.781 | 1.360 -> 1.338 |

The p5 builds compared on the same node (fast T1, pbmc_cross r 0.5): znver4 0.262, AVX2 0.269, x86-64 0.307 s:
the per-CPU builds are worth 15 %.

heart360 is the heart_male release of parse-5M (360,570 cells, 8,348,016 stored entries, scanpy connectivities;
`data/heart360.npz`). There the branches matter less: memory does.

## 25. Large graph: prefetch and 2 MB pages (kept) (`perf-tlb-heart.txt`; `edits/e6_pf_huge.py`, `buildvar.sh`; `ab2-5.txt`)

perf stat, heart360, one call at r 0.5 and one at 2, one thread (session node, skx build; the counts include Python
and loading): fast 28.5 billion cycles, 42 million page walks, 29 million last-level misses; det 33.6 billion, 62
million, 57 million. At about 30 cycles per walk and 200 per miss: address translation about 5 % of the cycles,
waiting for memory about 20 % (fast) and 34 % (det). Three switches, each built separately (labels identical):

- EL_PF: in every scan, prefetch the label of the edge 8 ahead (`map[idx[e + 8]]`, bounded by the array);
- EL_PFR: in the deterministic mode's orders (colour classes, a community's shuffled vertices), prefetch the row
  of the vertex 8 ahead, and its part and outside weight;
- EL_HUGE: arrays of 1 MB and more on 2 MB pages (aligned_alloc + madvise(MADV_HUGEPAGE); the nodes run THP in
  madvise mode), the scan tables and the per-vertex arrays included; the input arrays are numpy's.

Best of 3 seconds (dev, Zen4):

| | base | edges 8 ahead | 16 ahead | rows 8 ahead | 2 MB pages | all three |
|---|---|---|---|---|---|---|
| heart360 0.5 fast T1 | 1.952 | 1.884 | 1.896 | 1.958 | 1.851 | 1.768 |
| heart360 0.5 fast T4 | 0.559 | 0.545 | 0.546 | 0.559 | 0.534 | 0.521 |
| heart360 2 fast T1 | 2.678 | 2.579 | 2.594 | 2.681 | 2.547 | 2.449 |
| heart360 0.5 det T1 | 2.838 | 2.811 | | 2.635 | 2.710 | 2.503 |
| heart360 0.5 det T4 | 0.948 | 0.939 | | 0.890 | 0.920 | 0.865 |
| heart360 2 det T1 | 3.712 | 3.671 | | 3.445 | 3.584 | 3.313 |
| pbmc_cross 0.5 fast T1 | 0.261 | 0.262 | 0.263 | 0.262 | 0.250 | 0.250 |
| pbmc_cross 0.5 det T1 | 0.331 | 0.333 | | 0.319 | 0.317 | 0.305 |
| pbmc_cross 2 det T1 | 0.446 | 0.449 | | 0.428 | 0.428 | 0.416 |

All three kept: 9-12 % on the large graph, 4-8 % on PBMC68k, never slower. Row prefetch does nothing in the fast mode
(its rows come in id order already).

## 26. Fast mode: quality, and blocks in seed order (kept) (`qmode.py` -> `qmode-1.tsv`, `qmode-2.tsv`; `qout.py`, `rbsum.py`)

Quality line of the plan: the fast mode within igraph's seed spread, else not the default. Six graphs, r 0.1-10,
seeds 0-4, default iterations, against igraph's two iterations (quality2-2.tsv); per arm the mean over the 48 cells
of (mean RB - igraph's mean RB), the cells above igraph's mean, and the cells whose mean lies below igraph's lowest
seed:

| arm | vs igraph's mean | above | below igraph's lowest |
|---|---|---|---|
| det, 4 threads | +18.1e-4 | 40 | 2 (lung_zoom 0.1 -2.2, 0.3 -18.7) |
| fast, id order, 1 thread | +15.4e-4 | 38 | 2 (osp_sample 0.3 -20.2, pbmc_cross 0.1 -20.4) |
| fast, id order, 4 threads | +14.0e-4 | 36 | 2 (lung_zoom 0.3 -17.4, pbmc_cross 1 -15.6) |
| fast, moving blocks shuffled, 1 | +16.5e-4 | 42 | 1 |
| fast, refinement blocks shuffled, 1 | +14.8e-4 | 39 | 5 |
| fast, both shuffled, 1 thread | +19.0e-4 | 41 | 0 |
| fast, both shuffled, 4 threads | +18.8e-4 | 42 | 1 (lymph 0.3 -10.4) |

The fast mode passed already, 3-4e-4 below the deterministic mode on average (pbmc_cross r 2: 0.6892 against
0.6921; lymph r 2 0.7893 against 0.7940). The cause is the order: every sweep and every refinement walked the vertices
in id order. Now the vertices go to the threads in blocks of 256 consecutive ids, the blocks in an order from the seed
(a new one per sweep, level and iteration; and per refinement): the memory access stays sequential inside a block, and
the mean rises to the deterministic mode's. Only both together help. Kept.

What the shuffled blocks cost (`ab2-7.txt`, best of 5, dev Zen4, id order -> shuffled): heart360 r 0.5 T1 1.794 ->
1.847, T4 0.529 -> 0.539; r 2 T1 2.499 -> 2.474; pbmc_cross r 0.5 T1 0.267 -> 0.270; lymph r 0.5 T1 0.506 -> 0.514:
0-3 %, paid for the quality.

## 27. Aggregate graph numbered community by community (dropped) (`edits/e8_aggcom.py`; `qmode-3.tsv`, `ab2-7.txt`)

The aggregate graph's vertices were numbered by their parts' founder vertices, so a community's parts lie scattered
over the next level's arrays. EL_AGG_COM numbered them community by community (group the vertices by community, a
part's place = its first member's), so the next level's scans stay near. Labels change; deterministic labels still
identical at 1, 2 and 4 threads. Quality as before within noise (mean against the unchanged code: fast T1 -1.2e-4,
T4 -0.9e-4, det +0.7e-4). Best of 5 seconds (dev, Zen4):

| graph, r | fast T1 | fast T4 | det T1 | det T4 |
|---|---|---|---|---|
| heart360 0.5 | 1.847 -> 1.775 | 0.539 -> 0.564 | 2.523 -> 2.449 | 0.873 -> 0.879 |
| heart360 2 | 2.474 -> 2.391 | 0.792 -> 0.830 | 3.331 -> 3.264 | 1.188 -> 1.236 |
| pbmc_cross 0.5 | 0.270 -> 0.264 | 0.080 -> 0.086 | 0.348 -> 0.339 | 0.131 -> 0.131 |
| lymph 0.5 | 0.514 -> 0.513 | 0.146 -> 0.160 | 0.746 -> 0.714 | 0.237 -> 0.245 |

3-4 % faster on one thread, 4-10 % slower on four (the extra grouping sorts each community's members, and a few large
communities leave threads idle). Dropped.

## 28. Vertex order (`reorder.py`, `reorder2.py` -> `reorder-1..4.txt`; `edits/e9_renumber.py`; `ab2-7.txt`, `lv2-ro.txt`, `qmode-4.tsv`)

scanpy's cell order has nothing to do with the graph: the median |u - v| / n over the edges is 0.293 on heart360 and
0.292 on PBMC68k, as for a random permutation (0.293). The same graphs renumbered beforehand (in Python, outside the
timing), best of 3 (dev, Zen4; this node was busy for `reorder-3/4`, so compare within a column only):

| order (median abs(u - v) / n) | heart360 0.5 fast T1 / T4 | det T1 / T4 | pbmc_cross 0.5 fast T1 / T4 | det T1 / T4 |
|---|---|---|---|---|
| stored (0.293 / 0.292) | 2.343 / 0.732 | 3.267 / 1.072 | 0.282 / 0.118 | 0.356 / 0.169 |
| reverse Cuthill-McKee (0.041 / 0.069) | 1.883 / 0.570 | 2.556 / 0.927 | 0.244 / 0.094 | 0.307 / 0.151 |
| by r 20 labels (0.004 / 0.065) | 1.773 / 0.544 | 2.542 / 0.876 | 0.238 / 0.086 | 0.328 / 0.152 |
| by r 0.5 labels (0.043 / 0.041) | 1.996 / 0.592 | 2.653 / 0.888 | 0.254 / 0.097 | 0.296 / 0.143 |
| by r 0.5, then r 20 (0.004 / 0.018) | 1.823 / 0.529 | 2.624 / 0.888 | 0.235 / 0.084 | 0.314 / 0.144 |

So a good order is worth about 20 % on the large graph and 10-15 % on PBMC68k (scipy's RCM itself took 0.165 s on
heart360). In the library (EL_REORDER_MIN): a breadth-first order from vertex 0 (neighbours in row order), the graph
copied in it, the labels mapped back, the canonical labelling on the original numbers; deterministic labels identical
at 1, 3 and 4 threads. But the renumbering costs 0.173 s on one thread and 0.09 s on four (serial breadth-first walk,
then the copy), so the whole call (best of 5): heart360 r 0.5 fast T1 1.847 -> 1.638, T4 0.539 -> 0.526; det T1 2.523
-> 2.350, T4 0.873 -> 0.896; pbmc_cross r 0.5 fast T1 0.270 -> 0.265, T4 0.080 -> 0.084. Quality slightly lower
(mean against unchanged: fast T1 -2.5e-4, T4 -1.3e-4, det -1.3e-4; cells below igraph's lowest seed 5 / 3 / 3, the
largest pbmc_T r 0.1 -41.5e-4). Off: worth it only with a renumbering that costs tens of milliseconds on the call's
threads.

## 29. scanpy's connectivities, and their communities in a vector register (dropped) (`fuzzy_stats.py`; `edits/e10_small.py`; `ab2-8.txt`)

Owner 2026-12-04: the weights are UMAP's fuzzy graph (scanpy's connectivities); anything special for it, without
losing generality? What these graphs look like (`fuzzy_stats.py`, PBMC68k / heart360 / lung_zoom): rows of median
19 entries (k = 15 neighbours, both directions), 98 % at most 64, a few hubs up to 280-297; weights in (0, 1], 6.9 %
exactly 1 (each cell's nearest neighbour), 0.2 % below 0.01; weighted degrees median 5.6 with the lower bound log2(15)
= 3.91 the construction sets; no diagonal. A row touches very few communities: at r 0.5 a median of 1 (at most 5-6),
at r 20 a median of 5-9. Agreed with the owner: no separate function, the fast paths inside leiden() chosen per row.

Tried: the communities of a row in one vector register while there are at most 16 (AVX-512) or 8 (AVX2), the
weights in a 16-entry array, first-met order as the table's (so the same labels; checked on every build here, both
modes); a row with more spilled into the table. No per-thread table of n entries touched, nothing to clear. Best of
5 seconds (dev, Zen4):

| graph, r | fast T1 table / AVX-512 / AVX2 | fast T4 table / AVX-512 | det T1 table / AVX-512 / AVX2 |
|---|---|---|---|
| heart360 0.5 | 1.904 / 2.253 / 2.224 | 0.536 / 0.613 | 2.531 / 2.803 / 2.812 |
| heart360 2 | 2.462 / 2.921 / 2.888 | 0.715 / 0.818 | 3.323 / 3.667 / 3.677 |
| pbmc_cross 0.5 | 0.260 / 0.327 / 0.315 | 0.075 / 0.093 | 0.303 / 0.366 / 0.356 |
| pbmc_cross 2 | 0.366 / 0.471 / 0.445 | 0.107 / 0.133 | 0.408 / 0.495 / 0.475 |
| lymph 0.5 | 0.492 / 0.602 / 0.590 | 0.142 / 0.166 | 0.624 / 0.714 / 0.708 |
| lung_zoom 0.5 | 0.048 / 0.063 / 0.060 | 0.016 / 0.021 | 0.051 / 0.067 / 0.064 |

10-29 % slower everywhere. Each edge waits for the last: compare with the register, turn the match into a lane,
insert the label (about 10 cycles in a chain), where the table's loads of consecutive edges overlap and their cache
misses with them. Dropped; the table stays.

The other fuzzy-graph property that pays is order (section 28); the one that would pay more, dropping the 0.2 % of
weights below 0.01 or storing weights in 16 or 32 bits, changes the objective and is not done.

## 30. Sixteen CPUs: a slow row, and 2 MB pages taken out again (`speed4.sh` -> `speed4-54765845.log`; `diag16.sh` -> `diag16-54767035.log`)

The speed table on a 16-CPU Xeon 5118 job (sh02-08n43) had one row out of line: lung_cross r 2 at 16 threads 0.531 s
deterministic and 0.201 s fast, against 0.167 / 0.159 s at 4 threads and 0.127 s for the pre-phase-2 build. A second
job on the same node (`diag16.py`: 7 calls each, all times; /proc/vmstat around each block) did not see it: 0.145-0.147
s deterministic, 0.079-0.081 s fast, and no compaction stall or huge-page fallback anywhere. The node has 24 cores and
the job 16: someone else's work on the other 8 is the likely cause. The same job compared, at 16 threads (best of 7,
pinned):

| graph, r, mode | no prefetch, 4 kB pages | 2 MB pages | prefetch | both | both + shuffled blocks |
|---|---|---|---|---|---|
| lung_cross 2 det | 0.144 | 0.148 | 0.142 | 0.145 | 0.145 |
| lung_cross 2 fast | 0.078 | 0.080 | 0.076 | 0.079 | 0.079 |
| lung_cross 0.5 fast | 0.057 | 0.062 | 0.058 | 0.061 | 0.061 |
| pbmc_cross 2 fast | 0.110 | 0.114 | 0.109 | 0.113 | 0.113 |
| pbmc_cross 0.5 fast | 0.074 | 0.079 | 0.076 | 0.079 | 0.083 |
| pbmc_cross 0.5 det | 0.200 | 0.202 | 0.197 | 0.200 | 0.201 |

2 MB pages cost up to 5 % here at 16 threads in the fast mode (on the dev node's Zen 4, one thread, they saved 4-5 %),
and on a pool worker whose memory is fragmented a huge-page fault may stop for compaction (these nodes run THP defrag
`always`). Taken out; prefetch stays.

The deterministic mode hardly gains from 4 to 16 threads (lung_cross r 2, levels at 16 threads): the colouring of every
aggregate graph runs on one thread (0.020 of 0.146 s) and the first aggregate level's 20 sweeps over 22 colours, two
barriers per colour, take 0.026-0.034 s at 4 and at 16 threads alike (about 30 microseconds per barrier across the
two sockets). The fast mode has neither.

## 31. The final speed table (`speed5.sh` -> `speed5-54767613.log`, `mkspeed.py`)

b26f20e on one 16-CPU Xeon 5118 job, every column in the same job (README, Speed). On 16 threads the fast mode takes
33-54 % of 9e779b9's time on the five graphs of 57,592 cells and more; against GVE-Leiden (one iteration) it is faster
on PBMC68k and the lymph node (PBMC68k r 0.5: 0.075 against 0.133 s), level on the heart at r 0.5 (0.403 / 0.407 s),
slower at r 2 (0.532 / 0.397 s, three iterations against one), with higher modularity everywhere (heart r 2: 0.762
against 0.735-0.741; igraph 0.759). The plan's target (16 threads, PBMC68k r 0.5 faster than GVE at igraph's quality)
is met. Deterministic labels identical at 1-16 threads on all 14 graph-resolution pairs. Single runs on a shared node
move by 10-20 % (PBMC68k r 2 det T4: 0.248 s in `speed4`, 0.341 s here), so compare within one table only.

## 32. Outside the levels: memory per call (`prof5.sh`, `prof6.sh`, `prof7.sh`, `t12.py`, `faults.py`; `keep-dev.txt`)

Per level on 16 CPUs (Xeon 5118, heart360 r 0.5, fast mode, `prof5`): local moving 0.159 s, refinement 0.117 s,
aggregation 0.091 s, each 6-7 times faster than on one thread; the input check (Python + C++) 0.008 s of 0.420 s
(2 %; sharing it among calls is not worth an API). About 0.05 s lay outside the levels on one thread and on 16 alike.
Verbose timing marks around the levels (kept: `weights / arrays / levels / between levels` and `partition /
canonical` lines) split it (`prof6`, 16 threads, three calls): weights 0.004, arrays 0.009-0.016, between levels
0.004-0.006, canonical 0.002, and 0.028-0.029 s after the last level: the destructors giving the call's memory back
(0.019 s on one thread, 0.026 s on four). Each call takes and touches 180-215 MB fresh on heart360 (45,000-63,000
minor page faults; 25-38 MB, 6,300-9,600 faults on PBMC68k), and a first write to a 4 KB page costs 2.2 us on this
Xeon (1.06 us on dev Zen4). At 16 threads 46 MB of it is the threads' own label tables (slot and mark, n entries
each per thread).

What keeping the memory between calls would gain, measured without touching the code: glibc told not to give memory
back (`GLIBC_TUNABLES=glibc.malloc.mmap_max=0:glibc.malloc.trim_threshold=2^40`), five calls in a row. dev, best of
4: heart360 T1 1.947 -> 1.890 s, T4 0.553 -> 0.529 s; PBMC68k T1 0.266 -> 0.256 s, T4 0.080 -> 0.077 s, page faults 0
from the second call on. Xeon 5118, 16 CPUs, two passes each: heart360 T16 0.406 -> 0.366-0.369 s when the faults
were gone (glibc's heap still faulted 11,000-73,000 pages in some calls there, so those calls gained less), T1
2.544 -> 2.448 s; PBMC68k T16 0.073 -> 0.069 s, T4 0.179 -> 0.174 s. So about 10 % at 16 threads on the large graph
and 3-5 % on PBMC68k, from the second call on the same graph only; the first call gains nothing. Not done (yet): a
work area kept by the library for the calls of one `leiden_many` (and one passed in by a caller for a search) is the
way to get it without glibc settings; the process-wide glibc setting is not for a library to make.

## 33. Workspace: a call's memory kept for the next (`edits/e12_work.py`; `faults2.py` -> `work-dev*.txt`, `prof8-54772294.log`)

Owner 2026-12-04: do it (section 32). Every array of a call (the threads' label tables, the per-vertex arrays, the two
aggregate levels, the canonical labelling's) now lives in one `Work`; `leiden()` makes one per call unless the caller
passes `eca_leiden.Workspace()`, which keeps it until deleted; `leiden_many` uses one per group of threads. Kept arrays
only grow; none needs zeroing (each is written before it is read, or zeroed where it is used); the deterministic
mode's level-0 colouring cache is cleared per call; a call that did not finish leaves the label tables rebuilt by the
next. A work area belongs to the build that made it (a build switch makes a new one). One call at a time (a second
raises RuntimeError). Labels identical with and without, on every build (dev Zen4: 6 builds x 3 graphs; Xeon: 5 x 2,
`builds_same.py` against b26f20e) and in the test (one Workspace across three graphs, thread counts, both modes, three
builds).

Calls alternating without / with one Workspace, 8 pairs, fast mode r 0.5, median (best):

| graph | dev Zen4 T1 | dev T4 | Xeon 5118 T1 | Xeon T4 | Xeon T16 |
|---|---|---|---|---|---|
| heart360 | 1.999 -> 1.913 (1.978 -> 1.898) | 0.562 -> 0.543 (0.543 -> 0.533) | 3.219 -> 3.140 | 1.325 -> 1.252 | 0.453 -> 0.407 (0.433 -> 0.384) |
| PBMC68k | 0.269 -> 0.257 | 0.083 -> 0.076 | 0.469 -> 0.455 | 0.211 -> 0.201 | 0.091 -> 0.079 (0.086 -> 0.076) |
| lymph | | | 0.805 -> 0.781 | 0.370 -> 0.361 | 0.142 -> 0.120 (0.135 -> 0.118) |

So 10-15 % at 16 threads, 2-7 % at 4, 3-4 % at 1 (this Xeon node was busier than `speed5`'s: heart T1 3.2 s
against 2.6 s; the pairs compare within it). On dev the calls with a Workspace take no page faults from the second
on (some 12,000 when an aggregate level outgrows its array once). On the two-socket Xeon they still take 0-68,000
minor faults per call: the kernel's NUMA balancing unmaps pages to sample where they are used (hinting faults, no
zeroing); the single-socket dev node shows none.
