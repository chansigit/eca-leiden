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

## 34. GPU baselines: cuGraph and rapids-singlecell's new engine (`gpu-base.sh`: `bench_cugraph.py`, `bench_rsc.py`)

Owner 2026-12-04: a GPU version, to beat cuGraph, then (after the survey) rapids-singlecell's native CUDA Leiden
(PR #837 by Intron7, head 42328b8, unmerged; its own numbers: 100,000 cells 0.008 s, 1,000,000 0.034 s on an RTX PRO
6000). cuGraph 25.12.2 installed beside the science image (`--no-deps` into its own folder, with the dask packages its
import needs); rsc built from the PR as a cp313 wheel (CUDA 12.8, sm 80/89/90) in its own Python 3.13 environment
(cupy 14, cuml/cuvs for its package import). Calls: cuGraph `leiden(G, resolution, random_state)` on a graph built
beforehand from a CuPy CSR (build not timed: 0.002-0.02 s); rsc's engine call `_leiden_rsc` from a CuPy CSR on the
GPU, n_iterations as eca-leiden's default (2 below r 1, 3 from 1). Seeds 0-2, best of 3 per seed after a warm-up,
mean over seeds; modularity by `eca_leiden.quality`. eca-leiden's CPU fast mode on the GPU node's 16 CPUs (Xeon
6426Y with the L40S) for reference.

| graph (cells) | r | cuGraph L40S | cuGraph H100 | rsc L40S | rsc H100 | eca CPU T16 | modularity cuGraph / rsc / eca CPU |
|---|---|---|---|---|---|---|---|
| osp_sample (9,007) | 0.5 | 0.049 | 0.062 | 0.0072 | 0.0083 | 0.0070 | 0.7851 / 0.7854 / 0.7811 |
| | 2 | 0.059 | 0.079 | 0.0105 | 0.0123 | 0.0101 | 0.5716 / 0.5821 / 0.5803 |
| lung_zoom (17,756) | 0.5 | 0.102 | 0.121 | 0.0074 | 0.0088 | 0.0109 | 0.8702 / 0.8756 / 0.8777 |
| | 2 | 0.098 | 0.120 | 0.0103 | 0.0122 | 0.0144 | 0.7588 / 0.7768 / 0.7750 |
| pbmc_T (57,592) | 0.5 | 0.098 | 0.113 | 0.0109 | 0.0120 | 0.0350 | 0.7927 / 0.8088 / 0.8128 |
| | 2 | 0.174 | 0.205 | 0.0164 | 0.0181 | 0.0501 | 0.5980 / 0.6214 / 0.6199 |
| lung_cross (58,712) | 0.5 | 0.152 | 0.178 | 0.0094 | 0.0107 | 0.0284 | 0.9390 / 0.9413 / 0.9404 |
| | 2 | 0.153 | 0.176 | 0.0137 | 0.0155 | 0.0364 | 0.8640 / 0.8714 / 0.8696 |
| pbmc_cross (67,573) | 0.5 | 0.122 | 0.135 | 0.0109 | 0.0122 | 0.0374 | 0.8190 / 0.8532 / 0.8531 |
| | 2 | 0.203 | 0.229 | 0.0162 | 0.0181 | 0.0535 | 0.6748 / 0.6927 / 0.6921 |
| lymph (122,695) | 0.5 | 0.171 | 0.181 | 0.0134 | 0.0143 | 0.0631 | 0.8805 / 0.8901 / 0.8880 |
| | 2 | 0.180 | 0.193 | 0.0188 | 0.0203 | 0.0839 | 0.7822 / 0.7943 / 0.7921 |
| heart360 (360,570) | 0.5 | 0.619 | 0.478 | 0.0261 | 0.0233 | 0.207 | 0.8743 / 0.8735 / 0.8780 |
| | 2 | 0.495 | 0.395 | 0.0388 | 0.0343 | 0.269 | 0.7527 / 0.7633 / 0.7616 |

- cuGraph is slower than eca-leiden's CPU fast mode on 16 CPUs on every graph, and its modularity is lower by up to
  0.035 (pbmc_cross r 0.5): one Leiden iteration, greedy refinement.
- rsc's engine is the real target: modularity level with eca-leiden's CPU, 3-8 times faster than it. It is not faster
  on the H100 than on the L40S below 360,000 cells: its time is mostly per-step overhead (launches, host round trips),
  not arithmetic. Two iterations instead of three at r 2: 25-30 % less time. A scipy matrix on the host costs it
  0.001-0.009 s more (the copy).
- Its labels are the same on both GPUs (same modularity to the last digit per seed): deterministic.

Targets for eca-leiden on a GPU (plan, phase 0): the fast mode faster than rsc's engine on the L40S and the H100 with
the same iterations, at the CPU version's quality line (section 26's comparison with igraph).

## 35. A first GPU fast mode (`src/gpu/leiden.cu`, `eca_leiden/gpu.py`; `t_gpu.py`, `t_q.py`, `t_vb.py`)

The CPU algorithm on a GPU, one call = one stream, all levels on the device, labels made canonical on the host:

- Local moving: one warp per vertex up to degree 128 (communities merged in a shared-memory hash of 256 slots), one
  block of 256 threads up to 1,024 (2,048 slots), longer rows a hash in global memory; vertices binned by degree once
  per level. Asynchronous like the CPU fast mode: a vertex reads the community totals as they are. The CPU's rules:
  6 sweeps on the input graph, 20 above; igraph's tolerance; only vertices next to a move are rescanned.
- Refinement in rounds: every singleton still free draws its target (Gumbel-max over exp(gain / theta), the random
  numbers named by seed, iteration, level and vertex), then a move stands when its target does not move in the same
  round (pairs that choose each other: the larger id moves). Up to 32 rounds; stops when a round accepts nothing.
- Aggregation: flags and a CUB scan number the parts, a radix sort groups vertices by part, each new row merged by
  the same hashes; the next level starts from the parts' communities (the CPU's choice).
- Weights in 64-bit fixed point as on the CPU; `--fmad=false`. Buffers grow only, kept in a `Workspace` across calls.

The first version collapsed on one call (pbmc_cross r 2 seed 1: 2 communities, modularity -0.03): with tens of
thousands of vertices deciding at once, many joined the same community on gains computed before the others arrived.
Fix kept: a move adds the vertex's degree to its target's total with one atomic and recomputes the gain with the
total it gets back; a gain no longer positive undoes the move. A singleton moves into another singleton only towards
the smaller label (the pairs that swapped forever). After that, five seeds on six graphs at r 0.5/2 (`t_q-2.log`):
modularity within the CPU fast mode's seed spread everywhere. On a 1/4 A30 (14 SMs, dev partition) PBMC68k's
cross-sample graph r 0.5 took 0.038 s, r 2 0.055 s; heart360 0.21/0.29 s.

Where a call goes (`t_vb.py`, pbmc_cross r 0.5, 1/4 A30, synchronised after each step): 0.037 s = moving 0.013,
refinement 0.016, aggregation 0.008; 13 levels, 70 sweeps, 51 refinement rounds. Level 0 of each iteration: 7-8
refinement rounds; level 1 of iteration 0 hits the 20-sweep cap.

## 36. GPU quality: who decides at once (`t_line.py`, `arms.sh`; `line-*.tsv`, `arms-s1..s6.log`)

Section 26's quality line (six graphs x r 0.1-10 x five seeds, mean modularity minus igraph's mean in 1e-4, cells
above igraph's mean, cells below igraph's lowest seed) on the 1/4 A30. The CPU fast mode on 4 threads gives +19.5 to
+20.2, 39-43 above, 0-3 below. Switches compiled in for these arms only (environment variables, read once):

| arm | vs igraph | above | below |
|---|---|---|---|
| as above, four repeats (no seed fixes the GPU's order) | +14.8, +16.2, +15.9, +15.8 | 37-41 | 1-6 |
| moving one vertex at a time below 2,048 vertices | +16.1 | 41 | 3 |
| refinement one vertex at a time below 2,048 | +14.4 | 37 | 2 |
| both below 2,048 | +15.5 | 38 | 4 |
| moving one at a time on every level | +16.1 | 41 | 2 |
| refinement one at a time on every level | +16.6 | 37 | 5 |
| both one at a time everywhere, vertices in blocks of 256 by seed (the CPU's order) | +18.3 | 40 | 3 |
| both one at a time everywhere, random vertex order | +18.0 | 42 | 0 |
| refinement as a forest: every free vertex joins its best target, the trees merged at once | +11.6 | 37 | 4 |
| vertices split by their random key into 4 waves per sweep (moving) | +15.8 | 41 | 3 |
| 4 waves per refinement round | +18.1 | 39 | 4 |
| 4 waves in both | **+19.9** | **42** | **1** |

- The GPU code is Leiden as the CPU runs it: one vertex at a time everywhere comes back to +18. The 4-5 points lost
  are the price of deciding at once, in moving and in refinement alike; no single level is to blame.
- Forest refinement (the trees of best targets, as greedy GPU codes do): rejected, worst of all (pbmc_T r 0.3 -53).
- 4 waves in both: as good as the CPU fast mode. Each wave sees the moves of the waves before. Cost: up to 4 times
  the launches per sweep and round, measured next.

## 37. GPU speed: worklists (`prof-dev.sh`, `prof-dev2.sh` with nsys, `prof-arms.sh`; `prof-*.log`, `prof-arms-1.log`, `job-p.log`)

Where heart360 r 0.5 spends a call on the 1/4 A30 (0.21 s): refinement 46 %, moving 36 %, aggregation 16 %. nsys over
three calls: `k_move_warp` 33 %, `k_decide_warp` 32 %, `k_apply` 8 %, the aggregation kernels 15 %. Every sweep and
every refinement round launched over all the level's vertices, each warp first asking whether its vertex had anything
to do; after the first sweep or round most had not (level 0, iteration 0: rounds of 359,186, 90,965, 17,391, 2,388,
323, 111, 88, 85 deciders; level 1's sweeps 10-20 moved 3,000-300 vertices). `k_apply` ran over all vertices too.

Kept: worklists. After each sweep one pass over the flags bins the flagged vertices by row length (appends counted
per warp); after each refinement round the round's deciders that are still free make the next round's list (that set
only shrinks), and apply and the reset of targets run over the round's list only. The counts come back in the fetch the
sweep or round already had. Two seeds, 1/4 A30:

| | heart360 r 0.5 | heart360 r 2 | pbmc_cross r 0.5 | pbmc_cross r 2 |
|---|---|---|---|---|
| before | 0.209 | 0.291 | 0.038 | 0.055 |
| worklists | 0.161 | 0.219 | 0.032 | 0.044 |
| + P and R side by side (one 8-byte load per edge when deciding) | 0.157 | 0.215 | 0.032 | 0.044 |
| worklists + 4 waves in both (in-kernel wave test) | 0.255 | 0.340 | 0.051 | 0.072 |

Kept also: P and R side by side (2-3 % on heart360, nothing lost). The waves as first written cost 60 %: each wave
launched over the whole list, three warps in four only to learn they were not in it; the moving part 2.4 times.

Quality line again (worklists, P and R packed; one run each): no waves +15.8 (41 above, 4 below), 4 refinement waves
+18.8 (38, 6), 2 waves in both +17.1 (41, 3), 4 waves in both +18.3 (40, 2). With section 36: refinement waves are
worth about 3 points (+18.1, +18.8); waves in moving add 0-1, inside the noise of repeats (1.4 between four repeats).

## 38. GPU waves with their own lists (`job-v.sh`, `job-r.sh`; `job-v.log`, `job-r.log`)

The worklists binned by row length and wave in one pass (list (bin, wave) in one buffer, stride n; the wave of a
vertex from the seed, per sweep in moving, per level in refinement), so a wave's launches hold only its vertices.
Two seeds, 1/4 A30:

| | heart360 r 0.5 | heart360 r 2 | pbmc_cross r 0.5 | pbmc_cross r 2 |
|---|---|---|---|---|
| no waves | 0.157 | 0.212 | 0.031 | 0.043 |
| 4 waves in moving | 0.168 | 0.224 | 0.035 | 0.048 |
| 4 waves in refinement (in-kernel test) | 0.173 | 0.236 | 0.036 | 0.051 |
| 4 waves in refinement (own lists) | **0.150** | **0.201** | 0.032 | 0.046 |
| 2 waves in refinement (own lists) | 0.149 | 0.204 | 0.031 | 0.044 |
| 4 waves in both (own lists in moving, in-kernel in refinement) | 0.180 | 0.247 | 0.040 | 0.056 |

Refinement with waves in their own lists is cheaper than without waves on heart360 (refinement 0.063 -> 0.052 s): a
wave's movers mostly target vertices of other waves, which stay put, so few moves are refused and redone. The rounds
go up 2.5 times (pbmc_cross 44 -> 110 per call): each is a few launches and a fetch.

Quality line (one run each): waves in both 4/4 +17.9 (40 above, 2 below); 8 refinement waves +18.6 (40, 4); 4 in
moving with 8 in refinement +17.4 (40, 3); refinement 4 with own lists +17.6 (36, 4); refinement 2 +18.1 (40, 4).
All refinement-wave runs so far: +17.1 to +19.9, mean about 18.2; without: +14.8 to +16.2. Moving waves: no gain.

Kept: 4 refinement waves by default (`REFINE_WAVES`), no waves in moving. Still about 2 points below the CPU fast mode.

The singleton rule in moving (a singleton joins another singleton only towards the smaller label) checked once more
with the worklists and refinement waves (`job-m.log`): without it +3.4 (32 above, 10 below igraph's lowest; pbmc_T
r 0.1 -92, pbmc_cross 0.1 -58, lung_cross 0.1 -45): singletons swap and the low resolutions collapse. Kept.

Where the 2 points to the CPU fast mode go (per cell, mean of ten refinement-wave runs minus the CPU run of
`line-1.tsv`): spread over the table, no graph or resolution carries it; the largest gaps pbmc_T r 0.1 -26 and r 0.3
-12, pbmc_cross r 2 -18, lymph r 0.3 -10, lung_zoom r 2 -10; gains up to +19 (pbmc_T r 2). The one-at-a-time GPU runs
of section 36 (+18.0, +18.3) sit at the same level, so it is not only simultaneity; the code paths were compared
with the CPU's (gain, tie rule, tolerance, sweeps, iterations, theta, refinement sampling, aggregation start): no
difference found yet besides ties (CPU: first met; GPU: smallest label).

## 39. On the L40S: the rounds' fixed cost decides (`gpu-time2.sh` -> `gpu-time2-54802472.log`, `sum_time.py`)

Section 34's job again with worklists, P and R packed, 4 refinement waves (`eca-gpu`) and 2 (`rw2`), rsc's engine in the
same job; seeds 0-2, best of 3, GPU input, mean seconds:

| graph | r | section 35's version | 4 waves | 2 waves | rsc |
|---|---|---|---|---|---|
| osp_sample | 0.5 | 0.0051 | 0.0069 | 0.0057 | 0.0071 |
| | 2 | 0.0094 | 0.0120 | 0.0100 | 0.0104 |
| lung_zoom | 0.5 | 0.0065 | 0.0085 | 0.0073 | 0.0074 |
| | 2 | 0.0090 | 0.0121 | 0.0103 | 0.0103 |
| pbmc_T | 0.5 | 0.0115 | 0.0132 | 0.0116 | 0.0107 |
| | 2 | 0.0168 | 0.0196 | 0.0172 | 0.0161 |
| lung_cross | 0.5 | 0.0107 | 0.0119 | 0.0112 | 0.0093 |
| | 2 | 0.0146 | 0.0167 | 0.0152 | 0.0135 |
| pbmc_cross | 0.5 | 0.0121 | 0.0140 | 0.0122 | 0.0108 |
| | 2 | 0.0179 | 0.0200 | 0.0176 | 0.0160 |
| lymph | 0.5 | 0.0187 | 0.0183 | 0.0176 | 0.0131 |
| | 2 | 0.0252 | 0.0253 | 0.0235 | 0.0185 |
| heart360 | 0.5 | 0.0476 | 0.0406 | 0.0394 | 0.0257 |
| | 2 | 0.0665 | 0.0560 | 0.0544 | 0.0380 |

What the 1/4 A30 showed as savings is a loss on the L40S below 100,000 cells: there the work is small and every
sweep and round costs its launches and a wait for the host. Step times (synchronised): pbmc_cross r 0.5 0.0149 s =
moving 0.0045 (106 sweeps), refinement 0.0075 (114 rounds, about 65 us each), aggregation 0.0025; heart360 0.0404 s =
0.0109 / 0.0202 (152 rounds) / 0.0076. The waves multiply the rounds; 2 waves cost less than 4 on every graph.
Decisions go by L40S / H100 numbers from here; the dev slice only for correctness and quality.

Next: the sweeps of a level and the refinement rounds as loops inside one resident kernel each (grid-wide barriers,
counters on the device), no host round trip between them.

## 40. Resident kernels on the L40S and the H100 (`gpu-time3.sh` -> `gpu-time3-54804873.log` L40S, `gpu-time3-54804875.log` H100; `gaps.py`)

The sweeps of a level loop inside one cooperative kernel (`k_move_level`), the refinement rounds inside another
(`k_refine_level`): grid-wide barriers, counters in 3 sets used in turn, worklists on the device; the host waits
once per level for the counts. Dev slice first: heart360 r 0.5 0.138 s against 0.149, pbmc_cross 0.028 against
0.032; quality line +17.1, 36 above, 4 below (as before).

Same job as section 39 (seeds 0-2, best of 3, GPU input, mean seconds), `pre` = section 39's package, `res` = resident
kernels; 4 / 2 refinement waves; rsc with the same iterations (2 below r 1, else 3):

| graph | r | L40S pre 4 | pre 2 | res 4 | res 2 | rsc | H100 pre 4 | pre 2 | res 4 | res 2 | rsc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| osp_sample | 0.5 | 0.0069 | 0.0057 | 0.0059 | 0.0052 | 0.0070 | 0.0077 | 0.0064 | 0.0059 | 0.0052 | 0.0089 |
| | 2 | 0.0120 | 0.0100 | 0.0089 | 0.0079 | 0.0103 | 0.0137 | 0.0121 | 0.0093 | 0.0085 | 0.0124 |
| lung_zoom | 0.5 | 0.0085 | 0.0073 | 0.0069 | 0.0063 | 0.0073 | 0.0094 | 0.0082 | 0.0069 | 0.0063 | 0.0088 |
| | 2 | 0.0121 | 0.0103 | 0.0097 | 0.0086 | 0.0101 | 0.0125 | 0.0114 | 0.0098 | 0.0088 | 0.0126 |
| pbmc_T | 0.5 | 0.0132 | 0.0116 | 0.0121 | 0.0109 | 0.0107 | 0.0123 | 0.0106 | 0.0102 | 0.0090 | 0.0122 |
| | 2 | 0.0196 | 0.0172 | 0.0183 | 0.0162 | 0.0160 | 0.0183 | 0.0157 | 0.0148 | 0.0131 | 0.0182 |
| lung_cross | 0.5 | 0.0119 | 0.0112 | 0.0105 | 0.0097 | 0.0093 | 0.0122 | 0.0108 | 0.0094 | 0.0085 | 0.0114 |
| | 2 | 0.0167 | 0.0152 | 0.0147 | 0.0131 | 0.0134 | 0.0164 | 0.0149 | 0.0127 | 0.0111 | 0.0155 |
| pbmc_cross | 0.5 | 0.0140 | 0.0122 | 0.0125 | 0.0114 | 0.0107 | 0.0130 | 0.0112 | 0.0106 | 0.0093 | 0.0123 |
| | 2 | 0.0200 | 0.0176 | 0.0179 | 0.0166 | 0.0159 | 0.0180 | 0.0155 | 0.0147 | 0.0133 | 0.0182 |
| lymph | 0.5 | 0.0183 | 0.0176 | 0.0164 | 0.0157 | 0.0130 | 0.0166 | 0.0139 | 0.0131 | 0.0118 | 0.0143 |
| | 2 | 0.0253 | 0.0235 | 0.0224 | 0.0215 | 0.0183 | 0.0218 | 0.0191 | 0.0175 | 0.0155 | 0.0214 |
| heart360 | 0.5 | 0.0406 | 0.0394 | 0.0374 | 0.0374 | 0.0255 | 0.0301 | 0.0270 | 0.0266 | 0.0251 | 0.0235 |
| | 2 | 0.0560 | 0.0544 | 0.0526 | 0.0524 | 0.0376 | 0.0391 | 0.0351 | 0.0355 | 0.0326 | 0.0363 |

(rsc's own runs vary between jobs by a few percent: its H100 column here against section 39's job, e.g. osp_sample
0.0089 / 0.0084.) Modularity of the 2-wave arm stays within the seeds' spread of rsc's on both GPUs.

- H100, 2 waves: faster than rsc on 13 of 14 (heart360 r 2 0.0326 against 0.0363); heart360 r 0.5 0.0251 against 0.0235.
- L40S, 2 waves: faster on osp_sample and lung_zoom (all 4), within 4 % on pbmc_T and lung_cross, behind on
  pbmc_cross, lymph and heart360 (0.0374 against 0.0255). rsc is nearly as fast on the L40S as on the H100; we
  are not.
- Where (heart360 r 0.5, 3 calls in nsys): `k_refine_level` 55.8 ms on the L40S against 23.1 ms on the H100,
  `k_move_level` 24.4 against 22.7. Only the refinement depends on the GPU: its Gumbel noise takes two double
  logarithms per candidate, and the L40S runs double precision at 1/64 of single. Step times heart360 r 0.5 (verbose,
  synchronised): L40S move 9.4 ms, refine 19.4, aggregate 7.9; H100 8.6 / 8.6 / 6.9.
- Per launch (one H100 call of heart360 r 0.5, 27.7 ms): `k_agg_global` (rows longer than 1,024 edges, one block
  each) 5.0 ms in 8 launches, up to 1.9 ms for one launch of 112 rows: a row is one block's atomics one after another,
  most on the row's own slot. Small upper levels still cost 40-90 us of refinement each (rounds' barriers, 4 waves
  need 4 idle rounds to stop). The host's labelling at the end (`canonical`) 0.7-0.9 ms.
- 2 waves beat 4 on every graph and GPU, quality the same (section 38): 2 is the default from here.

Next: Gumbel noise in single precision; long aggregate rows filled by all their members' warps at once with the
row's own edges summed first; the host's three other waits per level gone (one wait: sweeps, rounds, communities,
parts).

## 41. One host wait per level, single-precision Gumbel noise, long aggregate rows by all members, labels on the GPU (`job-s.sh`, `job-g.sh`, `job-q.sh`, `job-cell.sh` with `t_cell.py`, `t_canon.py`)

- One wait per level (`pkg-s`): the counts the host needs come back together after refinement (communities counted at
  the end of `k_move_level`, parts by the renumbering scan); `k_refine_level` returns at once when nothing moved; the
  worklist counts stay on the device (`cb`); aggregation launches grid-stride over device counts. Quality line +17.3,
  38 above, 3 below. Dev slice timing unchanged (compute-bound there).
- Gumbel noise from 23-bit uniforms in single precision, 1/theta multiplied, cut at 20 theta (noise in [-2.9, 16.7]);
  2 refinement waves the default; rows longer than 1,024 edges in aggregation cleared one block per row, filled by
  every member's warp at once (the row's own edges summed in registers first), compacted one block per row (`pkg-g`).
  Quality line 3 runs: +17.3 / +16.2 / +17.3, above 36 / 41 / 40, below 4 / 4 / 3; double noise with 2 waves 2 runs:
  +16.0 / +16.5, above 38 / 39, below 4 / 3. lung_zoom r 0.3 was below igraph's lowest by 12-20e-4 in all three
  single-precision runs (4-5e-4 with double), so 60 seeds on the weak cells, twice each (mean, SD):

| cell | single | single | double | double | igraph mean (lowest) |
|---|---|---|---|---|---|
| lung_zoom 0.3 | 0.90753 (0.00135) | 0.90754 (0.00140) | 0.90795 (0.00147) | 0.90775 (0.00147) | 0.90874 (0.90831) |
| pbmc_cross 0.1 | 0.94382 (0.00122) | 0.94399 (0.00107) | 0.94345 (0.00162) | 0.94344 (0.00178) | 0.94393 (0.94373) |
| lung_zoom 0.1 | 0.96204 (0.00059) | 0.96200 (0.00056) | 0.96214 (0.00051) | 0.96203 (0.00062) | 0.96240 (0.96221) |
| lymph 0.3 | 0.91629 (0.00082) | 0.91659 (0.00083) | 0.91661 (0.00107) | 0.91654 (0.00092) | 0.91750 (0.91675) |

  Differences within about one standard error of the difference (0.00026 at SD 0.0014, 60 seeds): the 5-seed misses were
  the cells' two modes (pbmc_cross r 0.1: 0.944 or 0.940). Kept. The GPU's low-resolution gap to igraph (lung_zoom 0.3
  about 1e-3) is there with either noise.
- Labels made canonical on the GPU (`pkg-k`; size and lowest vertex per label by atomics, the labels present, a radix
  sort of 62-bit keys, ranks): every graph, r 0.5 / 2, seeds 0-2 canonical (`t_canon.py`); quality line +18.6, 42 above,
  2 below. Its census kernel takes 0.22 ms on the dev slice for heart360 (360,570 atomics on 17 labels).

## 42. L40S / H100 after section 41; an independent review by Codex (`gpu-time4.sh` -> `gpu-time4-54835475.log` L40S, `gpu-time4-54835476.log` H100; `codex-review-1.md`; `t_review.py`, `job-v.sh`)

Section 40's job with `pkg-s3` (one host wait per level, 2 waves) and `pkg-g3` (+ single-precision Gumbel noise and
long aggregate rows by all members; labels still on the host), rsc in the same job; mean seconds:

| graph | r | L40S one wait | + noise, rows | rsc | H100 one wait | + noise, rows | rsc |
|---|---|---|---|---|---|---|---|
| osp_sample | 0.5 | 0.0048 | 0.0040 | 0.0071 | 0.0045 | 0.0043 | 0.0083 |
| | 2 | 0.0074 | 0.0065 | 0.0104 | 0.0073 | 0.0074 | 0.0123 |
| lung_zoom | 0.5 | 0.0056 | 0.0051 | 0.0074 | 0.0053 | 0.0053 | 0.0087 |
| | 2 | 0.0080 | 0.0070 | 0.0103 | 0.0072 | 0.0076 | 0.0122 |
| pbmc_T | 0.5 | 0.0104 | 0.0084 | 0.0108 | 0.0082 | 0.0080 | 0.0119 |
| | 2 | 0.0158 | 0.0132 | 0.0162 | 0.0122 | 0.0126 | 0.0181 |
| lung_cross | 0.5 | 0.0090 | 0.0076 | 0.0094 | 0.0077 | 0.0077 | 0.0107 |
| | 2 | 0.0123 | 0.0105 | 0.0136 | 0.0103 | 0.0099 | 0.0154 |
| pbmc_cross | 0.5 | 0.0110 | 0.0090 | 0.0108 | 0.0087 | 0.0087 | 0.0121 |
| | 2 | 0.0158 | 0.0129 | 0.0161 | 0.0122 | 0.0124 | 0.0181 |
| lymph | 0.5 | 0.0153 | 0.0121 | 0.0131 | 0.0114 | 0.0113 | 0.0142 |
| | 2 | 0.0210 | 0.0167 | 0.0186 | 0.0150 | 0.0151 | 0.0201 |
| heart360 | 0.5 | 0.0369 | 0.0279 | 0.0257 | 0.0249 | 0.0231 | 0.0234 |
| | 2 | 0.0520 | 0.0389 | 0.0378 | 0.0330 | 0.0318 | 0.0343 |

- H100: faster than rsc on all 14 (heart360 r 0.5 by 1 %). L40S: on 12 of 14; heart360 4 % / 3 % behind.
- The single-precision noise is what the L40S needed: `k_refine_level` 10.2 ms per heart360 call (18.6 before), the
  H100 5.8 (7.7). Long aggregate rows on the H100: 2.5 ms per call in the three `k_agg_big_*` kernels against 5.0 in
  `k_agg_global`; per launch the filling still ran on few blocks at the upper levels (`blocks(nl, 256)`: 23 blocks for
  5,758 vertices, 273 us) and the compaction one block per row (353 us): spread over all blocks next.
- One host wait per level: 0.0002-0.0007 s on the small graphs (osp_sample, pbmc_cross), little on heart360.

**Codex's review** (gpt-6.2-astra, xhigh, read-only, 11 min; `codex-review-1.md` in the run directory). Checked one by
one against the code; what was done:

1. Block-wide decisions through a shared flag (`deciding_block` in refinement, `claim_block` in moving): with a 0 the
   block's thread 0 could go on and write the next row's flag before a slower warp had read this one, so threads of
   one block could work on different rows and meet different barriers. Real (latent); both now `__syncthreads_or`.
2. Two singletons choosing each other could swap labels: 1 joins 0, then 0 (no longer alone, so the smaller-label
   rule lets it go) moves into 1, now empty, on its old weights. Real; the commit now follows the CPU refinement's
   protocol: alone, u leaves only by CAS 1 -> 0 (nobody joined it since), and joins b only if b still has a member
   (size taken by atomicAdd, given back if b was empty or the gain check fails). 300 of 300 calls on the two-vertex
   graph now give one community.
3. A randomness so small that 1 / theta overflows (1e-310) gave 0 * inf = NaN and an out-of-range target. Real; the
   best part then, and the draw can only return a candidate.
4. `volatile` loads next to atomics on the same words: kept. On sm_70 and later PTX treats `ld.volatile` as a relaxed
   load at system scope, so these are relaxed atomic reads in practice; noted, not changed.
5. CuPy input was not checked (NaN weights gave singletons and no error; bad indices could read out of range). Real;
   a device check with the CPU build's codes and its symmetry hash (`k_check`, `elg_check`: one warp per row, indptr
   too); unsorted rows are sorted and summed, then checked again, as for host input.
6. `deterministic=True` was accepted and ignored: now refused until the deterministic mode exists.
7. All eligible parts at gain exactly 0: the CPU draws (stay or join), the GPU stayed. Aligned: the draw whenever
   there is a part with gain >= 0, without randomness only a positive gain moves.
8. The fixed-point scale from a parallel sum can differ from the CPU's sequential sum by one power of two in
   constructed cases: matters only for CPU / GPU identity, left for the deterministic mode (phase 2, which takes the
   scale from an exact number). A sum that overflows to infinity is now an error.
9. 32-bit table sizes and loop counters: the GPU build now refuses more than 2**30 vertices or edges (about the H100's
   memory anyway), and int64 CuPy indices are range-checked before narrowing.
10. A failed first use of a Workspace leaked its stream and pinned memory; an error return did not wait for queued
    work that may read the caller's arrays. Both fixed (`ready()` asks the GPU first; the error path synchronises a
    caller's Workspace stream).
11. Python ints wrapping in `c_int` (`n_iterations=2**32` ran once): ranges checked.

Also from the review: a ring of three or more singletons choosing each other in refinement was rejected identically
every turn of their wave (the draws were named by seed, vertex and part only); the draws now also take the round, so
the next turn draws again. Its optimisation list: the winner's weight carried through the argmax instead of a second
table scan (moving), short tables' candidates kept in registers between the two refinement passes, block barriers
instead of grid barriers on tiny levels, worklists built from the newly flagged vertices instead of a scan of all,
`nR` from the accepted moves; to measure one by one.

After items 1-3, 5-7, 9-11 and the per-round draws (`pkg-v`), dev slice: the review's cases pass (`t_review.py`),
labels canonical, quality line twice +16.8 / +15.8, above 39 / 37, below 5 / 3 (within the run-to-run spread of
section 41).

## 43. Long rows over all blocks, the winner's weight carried, label census in shared memory (`job-a.sh`, `job-b.sh`, `gpu-time5.sh` -> `gpu-time5-54838063.log` L40S, `gpu-time5-54838064.log` H100; `per_launch.py`)

Three packages after section 42: `pkg-v` (the review's fixes), `pkg-a` (+ the long aggregate rows' clearing and
compaction in chunks of 4,096 slots spread over all blocks, their filling one warp per member over all blocks, a row's
edges into itself summed in registers first), `pkg-b` (+ moving carries the winner's weight through the argmax instead
of a second table scan; the label census in shared memory when there are at most 4,096 labels).

Dev slice: the review's cases pass for both, labels canonical; quality line `pkg-a` +17.8 / +17.6, above 37 / 39,
below 4 / 4; `pkg-b` +16.4 / +16.1, above 38 / 38, below 5 / 3 (inside the run-to-run spread). Dev timing, heart360
r 0.5: 0.135-0.137 s for all three; pbmc_cross 0.026 s.

L40S and H100, rsc in the same job, mean seconds:

| graph | r | L40S review | + long rows | + weight, census | rsc | H100 review | + long rows | + weight, census | rsc |
|---|---|---|---|---|---|---|---|---|---|
| osp_sample | 0.5 | 0.0041 | 0.0039 | 0.0040 | 0.0072 | 0.0044 | 0.0043 | 0.0043 | 0.0084 |
|  | 2 | 0.0064 | 0.0063 | 0.0063 | 0.0104 | 0.0069 | 0.0069 | 0.0069 | 0.0124 |
| lung_zoom | 0.5 | 0.0049 | 0.0049 | 0.0049 | 0.0074 | 0.0053 | 0.0053 | 0.0053 | 0.0088 |
|  | 2 | 0.0067 | 0.0066 | 0.0066 | 0.0103 | 0.0071 | 0.0073 | 0.0071 | 0.0123 |
| pbmc_T | 0.5 | 0.0083 | 0.0081 | 0.0081 | 0.0107 | 0.0084 | 0.0078 | 0.0080 | 0.0120 |
|  | 2 | 0.0129 | 0.0125 | 0.0126 | 0.0162 | 0.0123 | 0.0121 | 0.0122 | 0.0182 |
| lung_cross | 0.5 | 0.0074 | 0.0073 | 0.0072 | 0.0093 | 0.0074 | 0.0074 | 0.0072 | 0.0108 |
|  | 2 | 0.0098 | 0.0097 | 0.0099 | 0.0136 | 0.0098 | 0.0098 | 0.0099 | 0.0155 |
| pbmc_cross | 0.5 | 0.0088 | 0.0086 | 0.0085 | 0.0107 | 0.0087 | 0.0084 | 0.0083 | 0.0122 |
|  | 2 | 0.0127 | 0.0126 | 0.0126 | 0.0160 | 0.0124 | 0.0121 | 0.0122 | 0.0182 |
| lymph | 0.5 | 0.0116 | 0.0119 | 0.0116 | 0.0131 | 0.0108 | 0.0111 | 0.0110 | 0.0142 |
|  | 2 | 0.0164 | 0.0160 | 0.0160 | 0.0186 | 0.0148 | 0.0147 | 0.0148 | 0.0203 |
| heart360 | 0.5 | 0.0272 | 0.0267 | 0.0264 | 0.0258 | 0.0228 | 0.0228 | 0.0226 | 0.0234 |
|  | 2 | 0.0379 | 0.0380 | 0.0379 | 0.0379 | 0.0315 | 0.0318 | 0.0319 | 0.0343 |

- `pkg-b`: H100 faster than rsc on all 14 (heart360 r 0.5 0.0226 / 0.0234, r 2 0.0319 / 0.0343); L40S on 12, heart360
  r 0.5 2 % behind (0.0264 / 0.0258), r 2 level (0.0379 / 0.0379). The three packages differ by less than the
  seed-to-seed noise on every graph except the L40S's heart360 r 0.5 (0.0272 -> 0.0267 -> 0.0264).
- Labels on the GPU: 0.0001 s on heart360 (was 0.0005-0.0011 on the host).
- Kernel totals for one H100 heart360 r 0.5 call (`nsys5-heart360-0.5-54838064.sqlite`, `per_launch.py`): moving
  8.27 ms, refinement 6.02, `k_agg_block` 2.02, `k_agg_big_out` 0.88, `k_agg_warp` 0.85, `k_agg_big_clear` 0.69,
  `k_refine_init` 0.59, `k_agg_big_add` 0.58, the input check `k_check` 0.28 (once per call).
- Per launch, the long-row kernels cost most where there are many long rows: at the levels with 117 and 103 long rows,
  clearing 232 / 229 us, filling 120 / 148, compaction 275 / 278; at 23 / 19 rows 46 / 32, 94 / 78, 80 / 64. Every
  block walked every long row to find its chunks, so the walk grew with the number of rows, not with the work.
  `k_agg_block` 375-480 us at levels 0-1: one member at a time per block, so for a row of 20-edge members 20 of 256
  threads were busy.

## 44. Aggregation rows by member warps and (row, chunk) pairs, buffers sized before the levels, more blocks on small levels (rejected) (`job-d.sh`, `job-e.sh`, `gaps2.py`; `gpu-time6.sh` -> `gpu-time6-54839541.log` L40S)

`pkg-c` after section 43:

- `k_agg_block`: a block's warps take a row's members side by side (one member at a time kept 20 of 256 threads busy on
  rows of 20-edge members).
- Long rows: `k_agg_big_pairs` lists the (row, chunk) pairs once; the clearing and compaction kernels take pairs
  instead of every block walking every long row.
- The input check (`k_check`): rows grid-stride by warps, one atomic per block (0.28 ms per heart360 call on the H100
  with one per warp on one word).
- The buffers sized by a level's count (`bl`, cub's scratch) at their largest before the first level. `gaps2.py` on
  section 43's H100 capture: one idle stretch of 220-280 us per heart360 call after `k_agg_init`, in the calls whose
  seed's level 0 kept more parts than any call before (a `cudaFree` and `cudaMalloc` mid-call, which wait for the GPU);
  `t_time.py`'s best of three hid it, a resolution search on one Workspace would pay it.

Dev slice (`job-d.sh`): review cases pass, labels canonical, quality line +17.7 / +17.4, above 39 / 40, below 5 / 2;
aggregation per heart360 r 0.5 call 0.035 -> 0.028 s, pbmc_cross 0.0067 -> 0.0054.

`pkg-e` (+ the resident kernels on up to one block per vertex instead of one warp per vertex, so that the small upper
levels' long rows, one block each, spread over more blocks: heart360's 586-vertex level ran on 74 blocks): review cases
pass, quality line +15.5, above 36, below 2. Dev timing shows nothing (the slice has few SMs).

L40S (`gpu-time6-54839541.log`), mean seconds:

| graph | r | b (section 43) | c | e | rsc |
|---|---|---|---|---|---|
| osp_sample | 0.5 | 0.0039 | 0.0039 | 0.0041 | 0.0071 |
|  | 2 | 0.0061 | 0.0060 | 0.0067 | 0.0103 |
| lung_zoom | 0.5 | 0.0048 | 0.0048 | 0.0052 | 0.0073 |
|  | 2 | 0.0066 | 0.0066 | 0.0071 | 0.0102 |
| pbmc_T | 0.5 | 0.0081 | 0.0075 | 0.0079 | 0.0106 |
|  | 2 | 0.0124 | 0.0122 | 0.0121 | 0.0160 |
| lung_cross | 0.5 | 0.0072 | 0.0070 | 0.0072 | 0.0093 |
|  | 2 | 0.0096 | 0.0093 | 0.0099 | 0.0135 |
| pbmc_cross | 0.5 | 0.0083 | 0.0080 | 0.0084 | 0.0107 |
|  | 2 | 0.0123 | 0.0119 | 0.0122 | 0.0159 |
| lymph | 0.5 | 0.0114 | 0.0110 | 0.0113 | 0.0131 |
|  | 2 | 0.0161 | 0.0153 | 0.0155 | 0.0184 |
| heart360 | 0.5 | 0.0263 | 0.0250 | 0.0252 | 0.0255 |
|  | 2 | 0.0376 | 0.0358 | 0.0361 | 0.0373 |

- `pkg-c`: faster than rsc on all 14 on the L40S; heart360 r 0.5 0.0250 / 0.0255, r 2 0.0358 / 0.0373 (`pkg-b` 0.0263,
  0.0376). Aggregation per heart360 call on the L40S 4.2 ms (5.7 before), `k_agg_block` 1.13 ms.
- `pkg-e` rejected: slower on the small graphs (osp_sample r 2 0.0067 against 0.0060, lung_zoom r 0.5 0.0052 against
  0.0048); a grid barrier over more blocks costs more than the small levels' long rows gain.
- The L40S capture works with a temporary directory per job (two jobs sharing one left the L40S's empty in section 43).
  Kernel totals for one heart360 r 0.5 call (`pkg-e3`, whose levels 0-3 run as `pkg-c3`'s): refinement 10.42 ms, moving 8.84, `k_agg_block` 1.13, `k_agg_warp` 1.00,
  `k_refine_init` 0.70, `k_agg_big_add` 0.50, `k_level_init` 0.44. Per level against the H100 (section 43):
  refinement 1814 / 955 us at level 0, 1324 / 695 at level 1, 1049 / 547 at level 2 (1.9 times), moving 2754 / 2376,
  2909 / 2727, 1040 / 855 (1.1-1.2 times). The L40S runs doubles at 1/64 of its floats (the H100 at 1/2); a refinement
  candidate cost about 25 double operations (the well-connectedness test and the gain in both passes, five
  integer-to-double conversions each), a moving candidate about 5.

## 45. Refinement reads each part's total and well-connectedness; few labels summed per block first (`job-f.sh`, `job-h.sh`; `gpu-time7.sh` -> `gpu-time7-54847730.log` L40S, `gpu-time7-54847734.log` H100)

- `pkg-f` (after `pkg-c`): a part's total as a double, or -1 when the part is not well connected (`kw`, `part_kw`),
  set by `k_refine_init` and, after each round's moves, for the parts that grew (in the round's keep pass, after the
  barrier that follows the moves, so the totals are final); a decision reads one value per candidate instead of the
  part's total and outside weight and the test (three integer-to-double conversions and two multiplications, in both
  passes). Same expression, evaluated once per change instead of once per candidate: the same decisions.
- `pkg-h` (+): the level's community totals and sizes (`k_level_init_few`) and the lowest new id per community
  (`k_low_few`, for `k_agg_init`) summed per block in a shared-memory table first when the host knows there are at most
  1,024 labels and at least 256 vertices per label (the second iteration's lower levels). Section 44's captures: at the
  second iteration's level 0, 360,570 atomics on 18 communities took 210 us on the H100 and 293 on the L40S
  (`k_level_init`), 124 / 183 the lowest ids (`k_agg_prep`); 3.5-4 us at the first iteration's.

Dev slice: review cases pass for both, labels canonical. Quality line `pkg-f` +15.1 / +17.1, above 38 / 39, below
1 / 3; `pkg-h` +15.6 / +17.7, above 37 / 39, below 5 / 6 (lung_zoom 0.3 -16.5 / -11.0, the rest -0.3 to -3.6). `pkg-h`
computes the same totals, sizes and lowest ids as before (integer sums in another order), so its draws are the run's
scheduling noise. Dev timing: refinement per heart360 r 0.5 call 0.0485 -> 0.0463 s with `pkg-f` (the A30 runs doubles
at half speed); `pkg-h` level with `pkg-f` there.

L40S and H100, rsc in the same job, mean seconds:

| graph | r | L40S c | f | h | rsc | H100 c | f | h | rsc |
|---|---|---|---|---|---|---|---|---|---|
| osp_sample | 0.5 | 0.0037 | 0.0037 | 0.0037 | 0.0071 | 0.0041 | 0.0040 | 0.0042 | 0.0084 |
|  | 2 | 0.0062 | 0.0061 | 0.0059 | 0.0103 | 0.0066 | 0.0067 | 0.0069 | 0.0123 |
| lung_zoom | 0.5 | 0.0047 | 0.0047 | 0.0047 | 0.0073 | 0.0051 | 0.0053 | 0.0052 | 0.0088 |
|  | 2 | 0.0067 | 0.0064 | 0.0064 | 0.0102 | 0.0071 | 0.0070 | 0.0071 | 0.0122 |
| pbmc_T | 0.5 | 0.0077 | 0.0075 | 0.0072 | 0.0107 | 0.0075 | 0.0073 | 0.0072 | 0.0120 |
|  | 2 | 0.0120 | 0.0116 | 0.0114 | 0.0160 | 0.0114 | 0.0114 | 0.0115 | 0.0182 |
| lung_cross | 0.5 | 0.0069 | 0.0069 | 0.0068 | 0.0093 | 0.0070 | 0.0069 | 0.0070 | 0.0108 |
|  | 2 | 0.0094 | 0.0090 | 0.0089 | 0.0134 | 0.0092 | 0.0093 | 0.0094 | 0.0156 |
| pbmc_cross | 0.5 | 0.0084 | 0.0077 | 0.0075 | 0.0107 | 0.0079 | 0.0077 | 0.0078 | 0.0122 |
|  | 2 | 0.0119 | 0.0114 | 0.0114 | 0.0159 | 0.0112 | 0.0113 | 0.0114 | 0.0183 |
| lymph | 0.5 | 0.0112 | 0.0106 | 0.0105 | 0.0131 | 0.0101 | 0.0102 | 0.0103 | 0.0143 |
|  | 2 | 0.0151 | 0.0145 | 0.0143 | 0.0184 | 0.0137 | 0.0137 | 0.0136 | 0.0204 |
| heart360 | 0.5 | 0.0251 | 0.0235 | 0.0231 | 0.0258 | 0.0203 | 0.0205 | 0.0200 | 0.0236 |
|  | 2 | 0.0364 | 0.0335 | 0.0327 | 0.0381 | 0.0285 | 0.0290 | 0.0278 | 0.0345 |

- `pkg-h`: faster than rsc on all 14 on both GPUs. heart360: L40S r 0.5 0.0231 / 0.0258, r 2 0.0327 / 0.0381; H100
  0.0200 / 0.0236, 0.0278 / 0.0345. The smaller graphs 1.25-1.9 times faster than rsc on the L40S, 1.4-2.0 on the H100.
- `pkg-f` is the L40S's step: heart360 0.0251 -> 0.0235 (r 0.5), 0.0364 -> 0.0335 (r 2); refinement kernels per
  heart360 r 0.5 call 10.42 -> 8.35 ms (`pkg-h3`'s capture; moving 8.50). On the H100 level with `pkg-c` (5.71 ms of
  refinement against 6.02 in section 43).
- `pkg-h` takes another 2-4 % off heart360 on both GPUs (L40S 0.0235 -> 0.0231, 0.0335 -> 0.0327; H100 0.0205 ->
  0.0200, 0.0290 -> 0.0278); `k_level_init` and `k_agg_prep` drop out of the kernel totals' top 11.
- Modularity: at r 2 rsc's is higher on every graph by 0.0003-0.0025 (heart360 0.7618 / 0.7633), as against the CPU
  build in section 34 (0.7616 / 0.7633): the GPU fast mode is at the CPU build's level, the quality line's target;
  at r 0.5 level or above rsc's (heart360 0.8789 / 0.8735, pbmc_T 0.8126 / 0.8088).
- H100 heart360 r 0.5 kernel totals now: moving 8.39 ms, refinement 5.71, `k_agg_block` 1.34, `k_agg_warp` 0.85,
  `k_refine_init` 0.78, `k_agg_big_add` 0.60.

## 46. A colouring the CPU and the GPU can both compute (`col_exp.py` -> `col-exp-1.log`)

The deterministic mode moves colour class by colour class. For GPU labels equal to the CPU's, both builds need the same
colouring. Compared on the seven graphs and on one aggregate-like graph per graph (the graph summed over a
high-resolution partition, up to n / 4 parts), each method depending on the graph and a hash of the vertex only:

| method | input graphs: colours | rounds | aggregate-like: colours | rounds |
|---|---|---|---|---|
| greedy in vertex order (the CPU build's), as parallel rounds: a vertex once all its lower neighbours are coloured | 15-19 | 79-167 (its longest chain) | 25-87 | 92-651 |
| Jones-Plassmann (hash priorities) | 15-19 | 52-86 | 26-94 | 90-599 |
| speculation (propose, keep unless a higher-hash neighbour proposed the same) | 15-17 | 15-17 | 24-95 | 24-95 |
| speculation avoiding last round's higher-hash proposals | 15-18 | 16-19 | 26-95 | 26-96 |

Speculation needs the fewest rounds (one per colour) but visits every edge 8-9 times on the input graphs and 13-44 times
on the aggregate-like ones. Kept: the CPU's greedy colouring in vertex order, unchanged (so the CPU deterministic mode's
colouring stays as it is); the GPU computes the same colouring without rounds: each warp takes vertices in a fixed
order and waits for its lower neighbours' colours (`k_colour`, section 48).

## 47. The CPU deterministic mode the GPU can follow (`edits/det2_cpu.py`; `t_det2.py`; `t_line.py` ARMS=det -> `line-det-d2.log`, `line-det-h.log`)

Changes, all in the deterministic mode only (the fast mode is as before):

1. Fixed-point scale from nnz times the largest weight (exact) instead of 2m summed in floating point (the GPU sums
   in another order: near a power of two its last bit could change the scale).
2. Local moving: ties to the smaller community id instead of the first met (the GPU's rows list their neighbours
   in another order); no serial path below `serial_below` (always colour by colour).
3. Refinement: the GPU's (sections 36-41) instead of one community per thread in a random order of its vertices:
   rounds, round t letting one of 2 waves of vertices decide on the state before the round; Gumbel-max choice
   (noise from (key, round, vertex, part)); a pair choosing each other: the larger joins the smaller; a move counts
   only if its target stays; at most 32 turns per wave, stop after 2 rounds without a move.
4. Our own float logarithm (`log_det`: s = f / (2 + f), series to s^9, e ln 2 in two parts) for the Gumbel noise, the
   same operations on the GPU (`__fadd_rn` etc.).

Labels at 1, 2, 4, 8 and 16 threads identical on osp_sample, lung_zoom, pbmc_cross x r 0.5, 2, 10 x seeds 0, 1.
Quality line (six graphs x r 0.1-10 x seeds 0-4, 4 threads), against the previous deterministic mode (`pkg-h`'s
build):

| | vs igraph's mean | above igraph's mean | below igraph's lowest |
|---|---|---|---|
| new | +18.4e-4 | 41/48 | 2: lung_zoom 0.3 -12.0, lymph 0.3 -0.6 |
| previous | +18.1e-4 | 40/48 | 2: lung_zoom 0.1 -0.2, lung_zoom 0.3 -14.4 |

Per cell the new mode's mean differs from the previous one's by -7.2 to +12.0 (1e-4), seed noise. Time for the whole
line 94.2 s against 94.0 s on the session node (loaded by other jobs: a clean timing is still to do).

## 48. The GPU deterministic mode (`edits/det2_gpu.py`; `t_det_gpu.py`, `vcmp.sh`; `gpu-det1.sh` -> `gpu-det1-54873811.log` L40S)

The CPU deterministic mode of section 47, step by step on the GPU:

- **Scale:** the largest weight by an integer `atomicMax` on its bits (`k_maxw`), times nnz on the host.
- **Colouring** (`k_colour`, cooperative launch): warp w colours vertices w, w + W, w + 2W, ... in turn, each
  waiting (spinning, `__nanosleep`) until its lower neighbours have their colours, then taking the smallest colour
  none of them has (a bit set of 1024 colours per warp, more windows if needed). With every warp resident, the
  lowest vertex not yet coloured can always go on. This is the CPU's greedy colouring in vertex order exactly. The
  classes are ranked by `mix(key ^ c)` (`k_class_rank`, O(ncol^2); a greedy colouring with k classes has an edge
  between every two classes, so k(k - 1) / 2 <= m / 2). The vertices are then sorted by (class, row-length bin), and
  the offsets of each class and bin are filled.
- **Local moving** (`k_move_det`, cooperative): for each class in order, the flagged vertices decide on the state
  before the class (`decide_move`: the fast mode's `best_of`, ties to the smaller id), grid barrier, then all move
  (integer atomics on the totals) and flag their neighbours outside the new community, barrier. A class without
  flagged vertices is skipped (`cflag`: written only while classes move, so every block reads the same).
- **Refinement:** the fast mode's kernel with 2 waves; the Gumbel noise from `log_det` (the CPU's operations with
  `__fadd_rn` etc.). The fast mode now uses `log_det` too.

First run on the L40S (pbmc_cross, r 0.5, seed 0, per level): the colours, sweeps, communities, refinement rounds and
parts are the CPU's on all 15 levels of both iterations. Labels: osp_sample, lung_zoom and pbmc_cross x r 0.5, 2 and 10
x seeds 0 and 1 give the CPU's labels in all 18 cases, and the same labels when called again. Time per call
(including the input check): pbmc_cross r 0.5 0.031 s, r 2 0.041 s, r 10 0.062 s. On 4 CPU threads of the same node
the CPU deterministic mode takes 0.130, 0.18 and 0.20 s. Section 45's fast mode took 0.0075 s for r 0.5.

Other GPUs (`gpu-det2.sh` MODE=check: all seven graphs x r 0.5, 2 and 10 x seeds 0 and 1, against the CPU
deterministic mode on 4 threads of the same node): RTX 2080 Ti (sm_75, `gpu-det2-54875708.log`) and RTX 3090 (sm_86,
`gpu-det2-54875711.log`) both give the CPU's labels in 42 of 42 cases, and the same labels when called again. Time per
call on the 3090 node (AMD EPYC 7502P), r 0.5 / 2 / 10, seed 0:

| graph | GPU deterministic | CPU deterministic, 4 threads |
|---|---|---|
| heart360 | 0.099 / 0.121 / 0.186 s | 1.135 / 1.493 / 1.663 s |
| lymph | 0.046 / 0.055 / 0.064 s | 0.316 / 0.407 / 0.425 s |
| pbmc_cross | 0.038 / 0.056 / 0.075 s | 0.176 / 0.239 / 0.268 s |

On the 2080 Ti heart360 takes 0.129 / 0.170 / 0.272 s. The first call in a process includes starting CUDA (1.1-1.5 s).

L40S (`gpu-det2.sh` MODE=full -> `gpu-det2-54875701.log`; node CPU Intel Xeon Gold 6426Y): the CPU's labels in 42 of
42 cases. Median of seeds 0-2 per call, the whole call with CuPy input:

| graph, r | GPU fast | GPU deterministic | ELG_DET_V 64 / 256 / 1024 | CPU deterministic 16 threads: section 47 / previous |
|---|---|---|---|---|
| osp_sample, 0.5 | 0.0037 | 0.0113 | | 0.0194 / 0.0187 |
| osp_sample, 2 | 0.0061 | 0.0234 | | 0.0303 / 0.0270 |
| lung_zoom, 0.5 | 0.0047 | 0.0146 | | 0.0301 / 0.0266 |
| lung_zoom, 2 | 0.0064 | 0.0186 | | 0.0385 / 0.0325 |
| pbmc_T, 0.5 | 0.0072 | 0.0263 | | 0.0912 / 0.0947 |
| pbmc_T, 2 | 0.0115 | 0.0460 | | 0.1413 / 0.1376 |
| lung_cross, 0.5 | 0.0070 | 0.0190 | | 0.0658 / 0.0638 |
| lung_cross, 2 | 0.0090 | 0.0241 | | 0.0842 / 0.0805 |
| pbmc_cross, 0.5 | 0.0077 | 0.0282 | 0.0268 / 0.0268 / 0.0375 | 0.0996 / 0.1049 |
| pbmc_cross, 2 | 0.0114 | 0.0409 | 0.0388 / 0.0394 / 0.0567 | 0.1393 / 0.1351 |
| lymph, 0.5 | 0.0106 | 0.0365 | | 0.1461 / 0.1496 |
| lymph, 2 | 0.0145 | 0.0436 | | 0.1914 / 0.1890 |
| heart360, 0.5 | 0.0231 | 0.0628 | 0.0615 / 0.0615 / 0.0729 | 0.4440 / 0.5459 |
| heart360, 2 | 0.0332 | 0.0860 | 0.0835 / 0.0837 / 0.1009 | 0.5971 / 0.6314 |

The GPU deterministic mode takes 2.6-4.0 times the fast mode's time. Fewer blocks per level (`ELG_DET_V`: at most one
block per V vertices) gain 2-5 % at 64 or 256 and lose at 1024. The CPU deterministic mode of section 47 on 16
threads against the previous one: heart360 19 % faster at r 0.5 and 5 % at r 2 (refinement in rounds instead of one
community per thread), the four middle graphs within -5 to +5 %, osp_sample and lung_zoom 4-18 % slower (3-6 ms: the
previous mode moved graphs under 2,048 vertices one vertex at a time, faster on the small aggregate levels).

Where the deterministic mode's time goes (`gpu-det3.sh` -> `gpu-det3-54876375.log`, L40S, `pkg-d4`):

- **Per level** (`ECA_LEIDEN_VERBOSE=1`, r 0.5, seed 0): pbmc_cross's call (0.029 s) spends 0.021 s moving, 0.003 s
  colouring, 0.0033 s refining and 0.0014 s aggregating. Moving costs 7-9 us per colour class and sweep on the small
  aggregate levels (946 vertices, 74 colours, 3 sweeps: 1.6 ms) and 17-26 us on the large ones; iteration 0's level 1
  (21,506 vertices, 27 colours, 20 sweeps: the aggregate levels' limit) alone takes 0.0095 s. heart360 (0.063 s):
  0.049 s moving and colouring, 0.0097 s refining, 0.0041 s aggregating.
- **Kernels** (nsys, heart360 r 0.5): `k_move_det` 44.2 ms, `k_refine_level` 8.4 ms, `k_colour` 7.9 ms (most of it
  on the aggregate levels with 60-132 colours: 1.3-1.9 ms each), aggregation about 3 ms, of 65.9 ms of kernels.
- **One block for small sweeps (`ELG_DET_SMALL`, rejected).** A sweep after one that moved fewer than S vertices ran
  on block 0 alone (block barriers instead of grid barriers). Same labels, but 2.5-10 times slower (median, seeds
  0-2):

| graph, r | S 0 | 256 | 1024 | 4096 | 1024 and ELG_DET_V 256 |
|---|---|---|---|---|---|
| pbmc_cross, 0.5 | 0.0288 | 0.0732 | 0.0992 | 0.1532 | 0.0876 |
| pbmc_cross, 2 | 0.0418 | 0.1111 | 0.1492 | 0.2240 | 0.1364 |
| lymph, 0.5 | 0.0369 | 0.1059 | 0.1571 | 0.1989 | 0.1473 |
| lymph, 2 | 0.0441 | 0.1284 | 0.1961 | 0.2567 | 0.1832 |
| heart360, 0.5 | 0.0632 | 0.1485 | 0.2656 | 0.4249 | 0.2480 |
| heart360, 2 | 0.0862 | 0.1935 | 0.4535 | 0.6994 | 0.4404 |

  A few moved vertices still flag many neighbours, and the one block has to look at every vertex of the level for
  its flag (iteration 1's level 0 went from 0.0009 to 0.0116 s on pbmc_cross). Removed.

## 49. The GPU deterministic mode with one grid barrier per colour class (`edits/fuse_gpu.py`; `gpu-det5.sh` -> `gpu-det5-54878465.log` L40S, `line-gdet-54878465.tsv`)

Section 48's kernel waits twice per colour class: after all its vertices have decided, and after all have moved. Now a
vertex moves as soon as it has decided, and the class's other vertices still read the totals as they were before the
class: the totals are kept twice; a class reads one copy and moves its vertices' weights in the other; the next class
reads that one and adds the previous class's moves (kept per vertex: new and old community) to the first copy while
moving its own vertices there; at the end of a sweep the last class's moves go into the copy it read, so the copies are
equal between sweeps. Class flags become sweep stamps (a moving vertex stamps a neighbour's class with this sweep if
that class comes later in it, else with the next; a class runs in sweep s if its stamp is >= s), so no block clears a
flag another may still read. The one-block path of section 48 (`ELG_DET_SMALL`) is removed. Every decision reads the
same state as before: the labels do not change.

- Labels: the CPU's in 42 of 42 cases (seven graphs x r 0.5, 2, 10 x seeds 0, 1) and in all 240 cases of the quality
  line (six graphs x r 0.1-10 x seeds 0-4, `t_line.py` with ARMS="gpu det gdet"). The quality line of the GPU fast
  mode with the `log_det` noise: +18.5e-4 against igraph's mean, above it in 41 of 48 cells, below igraph's lowest
  seed in 1 (lung_zoom 0.1 -3.7); section 45's was +18.1e-4, 40, 4.
- Time (L40S, median of seeds 0-2): 3-6 % less than section 48's on every graph; `k_move_det` on heart360 r 0.5
  40.3 ms against 44.2 ms (nsys). Halving the barriers saves little: a colour class takes as long as its slowest
  vertex's chain of dependent reads (its row, its neighbours' communities, the candidates' totals), 15 us on average
  over heart360's roughly 2,600 class turns.
- At most one block per 64 vertices (`ELG_DET_V`) saves another 2-6 % (256: the same); 64 is now the default:

| graph, r | section 48 | one barrier | + 64 vertices per block | 256 | GPU fast |
|---|---|---|---|---|---|
| osp_sample, 0.5 | 0.0113 | 0.0110 | | | 0.0037 |
| osp_sample, 2 | 0.0234 | 0.0228 | | | 0.0061 |
| lung_zoom, 0.5 | 0.0146 | 0.0138 | | | 0.0047 |
| lung_zoom, 2 | 0.0186 | 0.0176 | | | 0.0064 |
| pbmc_T, 0.5 | 0.0263 | 0.0248 | | | 0.0072 |
| pbmc_T, 2 | 0.0460 | 0.0431 | | | 0.0115 |
| lung_cross, 0.5 | 0.0190 | 0.0179 | | | 0.0070 |
| lung_cross, 2 | 0.0241 | 0.0229 | | | 0.0090 |
| pbmc_cross, 0.5 | 0.0282 | 0.0269 | 0.0254 | 0.0254 | 0.0077 |
| pbmc_cross, 2 | 0.0409 | 0.0394 | 0.0371 | 0.0378 | 0.0114 |
| lymph, 0.5 | 0.0365 | 0.0346 | 0.0324 | 0.0316 | 0.0106 |
| lymph, 2 | 0.0436 | 0.0417 | 0.0399 | 0.0393 | 0.0145 |
| heart360, 0.5 | 0.0628 | 0.0596 | 0.0583 | 0.0581 | 0.0231 |
| heart360, 2 | 0.0860 | 0.0815 | 0.0791 | 0.0794 | 0.0332 |

The deterministic mode stays 2.4-3.6 times slower than the fast mode and, on heart360, 2.3 times slower than rsc's
engine (section 45: 0.0258 s at r 0.5).

## 50. Hash buckets instead of colour classes (rejected; `edits/bucket_cpu.py` -> `pkg-s1`, `line-bucket.sh` -> `line-bucket-{4,8,16}.tsv`; `edits/bucket_gpu.py` -> `pkg-b1`, not run)

The plan's other way of moving deterministically without the colouring: each level's vertices in B buckets by a hash
of (seed, level, vertex), the buckets in turn, a bucket's flagged vertices deciding on the state before it and moving
together. No colouring, and B turns per sweep instead of 16-132 colours. Neighbours in one bucket move at the same
time; a mover flags its neighbours of its own bucket whatever their community (theirs may be changing at that moment:
reading it made the labels depend on the threads), and they are revisited in the next sweep. CPU only (4 threads; labels
at 1 and 4 threads identical), the quality line against the colouring (section 47's `line-det-d2.tsv`):

| | vs igraph's mean | above igraph's mean | below igraph's lowest | per cell against the colouring: mean / lowest |
|---|---|---|---|---|
| colouring | +18.4e-4 | 41/48 | 2 | |
| 4 buckets | -1.7e-4 | 39/48 | 2: pbmc_T 10 -894.9, lung_zoom 0.3 -4.6 | -20.1 / -921.7 |
| 8 buckets | +16.5e-4 | 37/48 | 3: osp_sample 0.3 -4.3, lung_zoom 0.3 -1.4, lymph 0.3 -0.8 | -1.9 / -70.8 |
| 16 buckets | +18.2e-4 | 38/48 | 4: osp_sample 0.1 -5.8, lung_zoom 0.1 -2.6, lung_zoom 0.3 -6.9, pbmc_cross 0.1 -4.5 | -0.2 / -21.4 |

With 4 buckets two of pbmc_T's five seeds at r 10 collapse (17 and 30 communities, modularity 0.095 and 0.290,
against 283-286 and 0.423 for the colouring): neighbours moving together pile into the same communities, as the GPU
fast mode's first version did before its commit-time check (section 35). 8 and 16 buckets did not collapse here, but
the cause is the same and nothing rules it out; the colouring rules it out (no two neighbours ever move together).
Kept: the colouring.

## 51. Release 0.2.0: the final checks (`pkg-r1`; `gpu-final.sh` -> `gpu-final-54880659.log` V100, `-54880660` RTX 2080 Ti, `-54880661` RTX 3090, `-54880657` L40S; `wheel-gpu.sh` -> `wheel-gpu-54881457.log`; `t_fastcmp.py`; `speed6.sh` -> `speed6-54880725.log`)

The release candidate is the working tree: the CPU core, the GPU library for compute capability 7.0-9.0 with PTX, and
section 49's kernels with 64 vertices per block.

- **Tests:** 14 passed without a GPU, the GPU tests skipped. On a V100 24 passed, before the CuPy-input test was
  added; on the RTX 2080 Ti, RTX 3090 and L40S 26 passed.
- **Deterministic labels against the CPU's** (`t_det_gpu.py`: seven graphs x r 0.5, 2, 10 x seeds 0, 1): identical
  in 42 of 42 cases on each of the four GPUs (sm_70, sm_75, sm_86, sm_89), and the same when repeated. The H100
  (sm_90) was not checked: its job had not started after two hours in the queue, and the owner released without it.
- **Review cases and canonical labels:** `t_review.py` and `t_canon.py` pass on all four. A CuPy matrix with unsorted
  rows gives the deterministic labels of the sorted host matrix; this check was added during these runs and ran on
  the RTX 2080 Ti.
- **Fast mode on the CPU:** on one thread the labels are identical to 0.1.0's release wheel in 18 of 18 cases
  (osp_sample, lung_zoom, pbmc_cross x r 0.5, 2, 10 x seeds 0, 1). The fast-mode quality tables of 0.1.0 still
  hold.
- **`bench/isa_check.py`:** no function outside the newer CPU builds' cores uses instructions beyond baseline x86-64.
- **Wheels:** built with `tools/build-wheels.sh` from a throwaway copy of the tree, committed only there. The general
  wheels took 4 min 52 s, the image wheel 2 min 50 s; each holds `libeca_leiden_gpu.so` (8,987,392 bytes).
  - New venv (manylinux image, cp312, numpy 2.5.5 and scipy 1.18.1 from PyPI): 12 passed and 14 skipped without a GPU
    (2 of them need igraph). On a V100: 22 passed, 4 skipped (igraph, CuPy).
  - The wheel's files in the science image, which has CuPy: `test_gpu.py` 12 passed, and the deterministic labels on
    the seven graphs match the CPU's.
  - The image wheel in the science image: 14 passed, 12 skipped (no GPU).

**GPU speed** (L40S, `gpu-final.sh` MODE=full; the README's table):

- **Fast mode:** 52-89 % of rapids-singlecell #837's time, 4-10 % of cuGraph's, and 1/2.1 to 1/11.1 of the CPU fast
  mode's on 16 threads.
- **Fast-mode modularity** (mean of three seeds): above rapids-singlecell's in 4 of the 14 rows, by up to 0.0057, and
  below it in 10 by 0.0005-0.0036, including every r 2 row. Above cuGraph's in 13, by up to 0.035.
- **Deterministic mode:** 2.3-3.6 times the fast mode's time, 1.5-2.5 times rapids-singlecell's, and 1/1.4 to 1/7.4
  of the CPU deterministic mode's on 16 threads.

**CPU speed** (`speed6.sh`: 16 CPUs of a Xeon 5118 node, the README's table): the node was shared with other jobs.
Against section 31's job:

- igraph was 13-30 % slower and scanpy 6-25 %.
- On one thread, the fast mode was 1-46 % slower and the build before the modes 8-20 %.
- On four threads, the fast mode was -5 to +56 %, the build before the modes 0-37 % and GVE 42-52 %.
- On 16 threads the fast mode was within +0 to +14 %.

Ratios within the job hold, so the table stands, marked as from a shared node. A second job on a whole node
(`speed7.sh`: all 24 CPUs, the same 12 + 4 CPUs as section 31 by `taskset`) had not run by the release.

The deterministic mode against the build before the modes (9e779b9, same job), on the five large graphs:

| | 16 threads | one thread |
|---|---|---|
| 0.2.0 | 0.58-1.06 | 0.78-0.89 |
| 0.1.0 (section 31) | 0.82-1.05 | 0.69-0.77 |

The refinement's rounds over all vertices scale with the threads, where one community per thread did not. On one
thread they cost 10-15 % more.

## 52. The CPU speed table on a whole node (`speed7.sh` -> `speed7-54881979.log`, `mkspeed.py`)

Section 51's table came from a shared node. This job had a whole Xeon 5118 node (sh02-08n46, all 24 CPUs allocated;
`--exclusive` is refused in this partition) and ran `speed4.py` on 16 of its CPUs, 12 on one socket and 4 on the
other, by `taskset`: `pkg-r1` (0.2.0's source) against the build before the modes (9e779b9), igraph, scanpy, then
GVE-Leiden. Its numbers are the README's table now. Deterministic labels identical at 1, 2, 4, 8 and 16 threads on
all 14 graph-resolution pairs.

Against section 31's job (b26f20e on a 16-CPU allocation of another 5118 node, the same script):

- igraph -4 to +6 %, scanpy 0 to +7 %.
- 16 threads: the fast mode -8 to +4 %, the build before the modes -3 to +7 %, GVE -10 to +1 %.
- One thread: the build before the modes -3 to +8 %, GVE -6 to +2 %. The fast mode -1 to +7 % on pbmc_T, lung_cross,
  lymph and heart360, pbmc_cross +12 % at r 0.5 and -8 % at r 2, the two small graphs -16 to +16 %; not looked into.
- Four threads, five large graphs: the build before the modes +11 to +38 %, the fast mode -2 to +48 %, GVE +40 to
  +44 % (its three graphs). The two small graphs -7 to +13 %.

Four threads: eca-leiden pins its threads only when they match the process's CPUs (16 here, as in a pool task), and
GVE never pins, so four threads go where the kernel puts them, on one socket or both. Section 16 measured four
threads on two sockets at 1.27-1.29 times their time on one. Both jobs ran the same script, so the placement is the
likely difference, not the code; not checked further. The README said since 0.1.0 that every column ran pinned ("the
process's CPU set is the T CPUs"), which held only for 16 threads; corrected, and the four-thread column is marked
as comparable within the table only.

Within this job, on the five large graphs:

- **16 threads:** the fast mode takes 31-52 % of the time of the build before the modes. Against GVE it is faster on
  PBMC68k at both resolutions (r 0.5: 0.074 against 0.119 s) and on the lymph node at r 0.5, level on the lymph node
  at r 2 (0.155 / 0.160 s) and the heart at r 0.5 (0.389 / 0.381 s), slower on the heart at r 2 (0.509 / 0.403 s,
  three iterations against one). GVE's modularity over its nine runs is below the fast mode's mean on 16 threads in
  five of the six rows; on the lymph node at r 0.5 it spans 0.8825-0.8877 around the fast mode's 0.8849.
- **One thread:** the fast mode takes 15-29 % of igraph's time (40-53 % on the two small graphs) and 7-10 % of
  scanpy's.
- **The deterministic mode** against the fast mode: 1.8-2.4 times on 16 threads, 1.3-1.4 on four, 1.2-1.5 on one.
  Against the build before the modes: 0.57-0.97 on 16 threads, 0.81-0.96 on four, 0.76-0.85 on one (section 51's
  shared node: 0.58-1.06 on 16 threads, 0.78-0.89 on one).

## 53. The H100 (`gpu-final.sh` MODE=full -> `gpu-final-54880658.log`; `final_table.py`)

Section 51's job on the H100 (80 GB HBM3, driver 550; 16 CPUs of a Xeon Platinum 8462Y+ node) started seven hours
after it was submitted, after the release; `pkg-r1`, 0.2.0's source, as on the other four GPUs.

- **Tests:** 26 passed.
- **Deterministic labels against the CPU's:** identical in 42 of 42 cases (sm_90 machine code), and the same when
  repeated. They now match on five GPUs: V100, RTX 2080 Ti, RTX 3090, L40S and H100.
- **Review cases and canonical labels** pass; a CuPy matrix with unsorted rows gives the deterministic labels of the
  sorted host matrix.

**Speed** (the README's GPU table, now L40S / H100 in each cell):

- **Fast mode:** 47-85 % of rapids-singlecell #837's time (L40S 52-89 %), 4-8 % of cuGraph's, 1/1.6 to 1/10.4 of
  the CPU fast mode's on 16 threads of this node.
- **Fast-mode modularity** (mean of three seeds): above rapids-singlecell's in 4 of the 14 rows, by up to 0.0044, and
  below it in 10 by 0.0006-0.0045, including every r 2 row. Above cuGraph's in 13 by up to 0.035; on osp_sample at
  r 0.5 0.0037 below it.
- **Deterministic mode:** 2.5-3.8 times the fast mode's time, 1.4-2.6 times rapids-singlecell's, 1/1.2 to 1/7.0 of
  the CPU deterministic mode's on 16 threads.
- **H100 against L40S:** the fast mode 14-16 % faster on the heart and -5 to +9 % on the other graphs;
  rapids-singlecell 11-12 % faster on the heart and 5-19 % slower on the rest; cuGraph 18-22 % faster on the heart
  and 10-37 % slower on the rest. The deterministic mode is no faster (+0 to +15 %).

## 54. Why rapids-singlecell #837 scores higher at r 2 (`q_iter.py`, `q_rand.py`, `edits/vcycle_cpu.py` -> `pkg-vc`, `q_vc.py`, `run_vc.sh`, `cc_check.py`; `q_iter-1.tsv`, `q_rand-1.tsv`, `vc-r2.tsv`, `vc-r2b.tsv`, `vc-r05.tsv`)

Owner 2026-12-06: how much lower is our quality than rapids-singlecell #837's, and why. From sections 51 and 53 (mean
of seeds 0-2 per row): at r 0.5 every mode of ours is level with it (+0.0005 to +0.0016 on average, both signs
row by row, inside the seed-to-seed spread, which is 0.0002-0.013 for rsc itself); at r 2 every mode is below it on
average by 0.0015-0.0019 (at most 0.0036, the lymph node; about 0.2-0.5 % of the value), the deterministic mode in 7
of 7 graphs. rsc is above igraph's mean at r 2 by 0.002-0.0065, ours by 0.001-0.004. The CPU shows the same gap as
the GPU, so all tests here ran on the CPU (one node shared with other work: the times below are rough).

Deterministic mode (0.2.0's source), 7 graphs x seeds 0-2 at r 2, mean modularity minus rsc's (3 iterations):

| change | mean | graphs below rsc | time |
|---|---|---|---|
| none (3 iterations) | -0.0018 | 7 | 1 |
| 2 / 4 / 5 / 6 / 8 iterations | -0.0031 / -0.0014 / -0.0011 / -0.0009 / -0.0008 | 7 / 7 / 7 / 7 / 6 | 8: about 2 |
| up to 20 sweeps per level (3 / 8 iterations) | -0.0030 / -0.0018 | 7 / 7 | |
| refinement randomness 0 / 0.001 / 0.05 (default 0.01) | -0.0019 / -0.0019 / -0.0021 | 7 | |
| randomness 0, 8 iterations | -0.0011 | 7 | |

rsc with two iterations instead of three (section 34's job) is still above our three. More work of our kind closes
the gap slowly, and not on the lymph node and the heart (-0.0023 and -0.0016 after 8 iterations).

What rsc does beyond the original Leiden (read in its `driver.cuh`; its code not copied): after the levels of an
iteration it takes the partition back down level by level and runs up to 4 local-moving sweeps at each level (a
V-cycle; in every iteration but the last); each iteration ends by splitting communities that are not connected into
their pieces; very small graphs run up to 4 replicas and keep the best (under 2^19 stored edges and 2^17 vertices:
here at most osp_sample). Its refinement is greedy (each vertex's heaviest edge, a spanning forest).

**A V-cycle in our CPU code** (`edits/vcycle_cpu.py`, experiment only: every level's graph kept; `ELD_VCYCLE` sweeps
per level on the way down; off = 0.2.0's labels exactly):

| V-cycle | r 2 mean | below rsc | r 0.5 mean | below rsc |
|---|---|---|---|---|
| off (0.2.0) | -0.0018 | 7 | +0.0014 | 3 |
| 4 sweeps, not in the last iteration (as rsc) | -0.0008 | 6 | +0.0021 | 2 |
| 2 / 8 sweeps | -0.0009 / -0.0007 | 6 / 6 | | |
| 4 sweeps, also in the last iteration | -0.0006 | 6 | | |
| 4 sweeps + refinement randomness 0 | -0.0010 | 6 | | |
| 4 sweeps + 4 iterations | -0.0005 | 6 | | |

The V-cycle closes about half the gap at r 2 and adds about as much at r 0.5; the lymph node stays 0.0017-0.0023
below rsc and PBMC68k T cells 0.0004-0.0015 in every variant, so something else of rsc's counts there (not found).
Cost, undisturbed runs only: heart r 2 2.1-2.2 s against 1.7 s, lymph node 0.57 against 0.48 s (4 threads, 20-25 %
more); a clean timing needs an idle node.

**Disconnected communities:** 0.2.0's deterministic labels had one community that is not connected in 2 of 42 runs
(pbmc_cross r 2 seed 0: 129 cells in pieces of 66 and 63; heart r 0.5 seed 0: 863 cells, 507 and 356). Splitting
them raises the modularity by 0.000003 and 0.000002: nothing for the score, but two groups of cells with no edge
between them carry one label. Probably from aggregating on the local-moving partition when the refinement merged
nothing (as igraph does), which keeps such a community as one vertex; not checked. No V-cycle run had one.

## 55. 0.2.1: communities split into their connected pieces (`cmp_pieces.py` -> `cmp_pieces-1.log`, `probe_knn.py`, `t_pieces_cost.py` -> `pieces_cost16.log`, `pieces_cost1.log`; GPU: `check-r2.sh` -> `check-r2-1.log` (A30), `check-r2-54925766.log` (L40S), `check-r4-1.log`; `t_vb_gpu.py`, `vb_cmp.sh`; `pieces-l40s.sh` -> `pieces-l40s-54926927.log`; `check-oldgpu.sh` -> `check-oldgpu-54926091.log`)

Owner 2026-12-06, after section 54: no V-cycle, but no community in pieces either. At the end of a call, before the
labels are ranked, every community is split into its connected pieces (edges of weight > 0 inside it): union-find
over those edges, a root only ever hooked under a smaller root (compare-and-swap), so each piece ends as its smallest
vertex whatever the order of the threads, and the CPU and the GPU find the same pieces. Labels change only where a
community was not connected; the deterministic mode stays identical on the CPU and the GPU.

**Against 0.2.0 on the CPU** (seven graphs x r 0.5, 2, 10 x seeds 0, 1; deterministic on 4 threads and fast on one:
84 runs): 81 identical, 3 split exactly (0.2.0's labels with one community cut in two), none changed otherwise:

| run | modularity 0.2.0 | 0.2.1 |
|---|---|---|
| PBMC68k cross-sample, r 2, seed 0, deterministic | 0.690883 | 0.690886 |
| lymph node, r 10, seed 0, fast | 0.641473 | 0.641474 |
| parse-5M heart, r 0.5, seed 0, deterministic | 0.879983 | 0.879985 |

The fast mode on 4 threads (run to run different) left no community in pieces either. On the suite's synthetic kNN
graphs (3,000, 1,500 and 800 vertices with k 10, 3,000 with k 5; three graph seeds, r 0.5-20, five seeds, both modes:
720 runs) 0.2.0 never left one, so `test_communities_connected` guards the property but would not have caught 0.2.0.

**CPU cost** (`ECA_LEIDEN_VERBOSE` prints partition / pieces / canonical seconds; Xeon 5118 node, other sessions'
load on it): 16 threads 2-5 ms on PBMC68k and the lymph node (calls of 0.08-0.38 s), 7-26 ms on the heart (0.56-1.54
s); one thread 1.2-3.3 % of a call. 1-3 % either way.

**GPU.** On an A30 (MIG 1g.6gb, dev partition) and an L40S: the suite (30 passed, the new connectivity tests among
them), deterministic labels as the CPU's in 42 of 42 cases, the review and canonical cases as before. Communities in
pieces, the same 42 runs in each mode: 0.2.0 deterministic 2 (the CPU's two cases), fast 0 on one run and 1 on two
others (heart r 0.5 seed 0 on the L40S, r 2 seed 1 on the A30; the fast mode differs from run to run); 0.2.1 none.

GPU time, whole calls against 0.2.0 in the same job (`t_time.py`, CuPy input unless said):

| version of the pieces step | A30 slice fast | L40S fast (host input) | L40S deterministic |
|---|---|---|---|
| one thread per vertex, ranks over n bins | +1.7-11.9 %, median 3.7 % | +3.5-13.6 %, median 9.0 % (7.1 %) | +1.3-5.1 %, median 3.2 % |
| pieces numbered 0..k-1 before ranking | median 3.3 % | +0-12.7 %, median 7.7 % (7.0 %) | median 3.0 % |
| a warp per vertex | | +0-8.2 %, median 4.2 % (3.7 %) | median 1.5 % |
| a warp per vertex, u's root kept between its edges (0.2.1) | | -1.5-7.0 %, median 3.9 % (3.7 %) | +0.8-3.0 %, median 1.5 % |

The step itself (A30 slice, `ECA_LEIDEN_VERBOSE`), osp sample (9,007 vertices) / PBMC68k / heart: one thread per
vertex 0.60 / 0.88 / 2.9 ms; a warp per vertex 0.12 / 0.60 / 3.15 ms; with the root kept 0.10 / 0.60 / 3.10 ms. One
thread per vertex waited on its longest row (up to about 300 edges, each a chain of dependent loads); a warp per
vertex removes that on small graphs. Rejected: starting the union-find from each vertex's smallest neighbour in its
community (shallower trees, but one more pass over the edges: heart 3.4 ms), and ranking only k numbered pieces
instead of n bins (no gain: the radix sort over n keys was not the cost). On large graphs the step is the edges inside
communities, each a random read of the neighbour's community and its root: heart on the L40S 24.5 against 22.9 ms at
r 0.5, 34.3 against 33.0 ms at r 2. The README's tables stay 0.2.0's, with this cost stated under them.

**GPUs without code in the build.** 0.2.0 on a TITAN Xp (compute capability 6.1; Sherlock's gpu partition has them
and P100s) said `available()` True and every call failed with CUDA's "no kernel image is available". 0.2.1 checks the
current GPU for the kernels' code (`cudaFuncGetAttributes`) when the library is asked (`gpu.available()`, now False
there) and before the first call on a Workspace, whose error now reads "GPU 0 has compute capability 6.1, this build
has no code for it (the wheels: 7.0 and newer); use eca_leiden.leiden on the CPU". On the TITAN Xp: the GPU tests
skipped, 16 passed, the CPU call fine.

## 56. Divide and conquer: quality prototype, not pursued (`runs/eca-leiden-dc-20261206`: `dc_proto.py`, `dc_sum.py`, `dc.sbatch` -> `dc-*.jsonl`, `local-*.jsonl`, `notes.md`)

2026-12-06, toward multi-GPU and very large graphs: split the graph into p parts, run Leiden on each part alone (cut
edges dropped), aggregate the whole graph by the parts' communities, run Leiden on the aggregate; compare modularity
with whole-graph Leiden (0.2.1 CPU fast mode, mean of seeds 0-2). Graphs: PBMC68k cross-sample, lymph node, parse-5M
heart, Tahoe smoke (155,296 cells). The owner then made clear that the plan's "divide and conquer" means different
strategies for graphs of different sizes, not cutting a graph; this line stopped here and only informs how a
multi-GPU call should assign vertices to GPUs.

- The split decides everything. A split along the communities of a whole-graph Leiden at r 0.05 (packed by edges)
  cuts 0.0-0.8 % of the edge weight and stays within the seed spread (heart r 0.5-2: dQ -0.0037..+0.0015 against a
  spread of 0.001-0.005; smoke -0.0003..+0.0001, spread 0.0001). Ranges of an RCM order cut 14-52 % (dQ
  -0.008..-0.11), a random split 50-88 % (-0.015..-0.17), a median cut of the widest PC 26-42 % (-0.006..-0.034).
- Each part needs the whole graph's null model (a self-loop of its cut weight per vertex, the resolution scaled by
  the part's share of the weight); without it a part runs at an effectively higher resolution: heart r 2 dQ
  -0.011..-0.018, with it -0.0015..-0.0037.
- A cheap structure split (k-means into 1,024 cells on the PCs, coarse Leiden on the k-means cells' graph, packed)
  cuts 0.6-1.0 % but loses dQ 0.0017-0.0031 on smoke (spread 0.0001), ten times the whole-graph split's loss;
  k-means cells packed without the graph cut 23-41 %.
- An igraph polish (2 iterations on the whole graph from the D&C labels) recovers everything, but it is a whole-graph
  Leiden.

Consequence: a split that keeps the quality costs a whole-graph pass. Contiguous row ranges of a graph in arbitrary
cell order (rapids-singlecell #893's split) cut about (p-1)/p of the edges, so a multi-GPU call that exchanges
boundary vertices every sweep wants a structure-aligned vertex order first.

## 57. Where a GPU call spends its time, by level (`runs/eca-leiden-tiers-20261206`: `breakdown_gpu.py`, `gpu-l40s.sbatch` -> `gpu-l40s-54939416.log`, `gpu-quiet-54939416.jsonl`, `gpu-verbose-54939416.jsonl`)

0.2.1 on an L40S, seven graphs (9,007-360,570 vertices), r 0.5 / 1 / 2, seed 0; quiet calls best of 3, the level
split from `ECA_LEIDEN_VERBOSE` (which synchronises after every level). Level 0 is the input graph of the first
iteration; "upper" is every other level of every iteration.

| graph (vertices) | mode | r | call ms | level 0 ms | upper ms | upper share |
|---|---|---|---|---|---|---|
| osp sample (9,007) | fast | 0.5 | 4.5 | 1.3 | 2.7 | 67 % |
| osp sample | det | 2 | 20.5 | 4.7 | 15.3 | 76 % |
| PBMC68k cross (67,573) | fast | 1 | 11.8 | 3.3 | 7.5 | 69 % |
| PBMC68k cross | det | 1 | 34.6 | 6.0 | 28.0 | 82 % |
| Tahoe smoke (155,296) | fast | 1 | 14.7 | 6.0 | 7.9 | 57 % |
| heart (360,570) | fast | 1 | 33.9 | 13.0 | 18.5 | 59 % |
| heart | det | 1 | 82.6 | 17.2 | 63.3 | 79 % |

Over all 42 cases the upper levels take 56-75 % of the fast mode's time and 67-86 % of the deterministic mode's.
Three causes (heart r 1):

- Level 1 is still large: 115,894 vertices (a third of the input) with 5.75 M of the 8.35 M edges, and it runs the
  full 20 sweeps (fast 4.9 ms, deterministic 14.9 ms of which 13.0 move). Level 2 (30,212 vertices) also hits 20
  sweeps. The CPU shows the same (level 1 0.22 s against level 0 0.33 s on 4 threads).
- Dense middle levels in the deterministic mode: level 3 has 5,912 vertices and about a million edges (170 per
  vertex); its colouring needs 59-122 colours per level, one launch per colour per sweep; levels 1-3 together 33 ms
  against level 0's 8 ms of moves.
- Twenty-odd tiny levels (hundreds of vertices or fewer) at 0.1-0.3 ms each, almost all launch latency.

Fixed costs: input on the host instead of the device adds 0.4 ms (osp sample) to 14 ms (heart, 24.7 -> 38.8 ms);
a cold Workspace adds 1.3-16 ms (a third of the call on the smallest graph); pieces + canonical 0.1-1.7 ms.

Per-level strategies these point to (to be confirmed on the 1-100 M cell ladder): sweeps and tolerance by level size;
a deterministic move for small dense levels that does not go through colours; tiny levels in one launch (one block,
or a CUDA graph) or on the CPU. CPU breakdowns so far ran on a shared node (noise up to 2x) and will be redone on a
dedicated one.

## 58. Wheels for glibc 2.17 (CentOS 7) (`runs/eca-manylinux2014-20261206`: `build-leiden.sh`, `build2014.sh` -> `build2014b.log`, `ab.sbatch` -> `ab-54971750.jsonl`, `rel-0.2.1/` (`build.log`, `test2014.sh` -> `test2014.log`, `gpu2014.sbatch`), `ab2.sbatch` -> `ab2-54976012.jsonl`, `cmp_run.py`)

Owner 2026-12-06, after a user on CentOS 7: wheels for glibc 2.17 next to the manylinux_2_28 ones, nothing else
changed, no loss of speed. The 0.2.1 wheels already ask glibc for nothing newer than 2.17; what stops them is
libstdc++ (GLIBCXX_3.4.21, CXXABI_1.3.9 against CentOS 7's 3.4.19 / 1.3.7: std::string, sized delete,
bad_array_new_length).

- Rejected: libstdc++ linked statically in the release image (manylinux_2_28, gcc-toolset-14). That libstdc++.a was
  built for glibc 2.28: `getentropy` (GLIBC_2.25, pulled in through cow-string-inst.o -> random.o) and
  `__cxa_thread_atexit_impl` (2.18, the GPU part's `thread_local std::string`); auditwheel gives manylinux_2_26 at best.
- Rejected: the manylinux2014 image's own compiler, GCC 10.2: it does not know `-march=znver4` (one of the six CPU
  builds).
- Kept: the manylinux2014 image with a GCC 14 built for glibc 2.17, libstdc++ and libgcc static. A proof with
  Sherlock's GCC 14.2.0 gave manylinux2014 at once, and on the AMD EPYC 9384X (Zen 4: the znver4 build) against
  the release wheel, the same Python, alternating, five rounds: time ratio 0.986-1.023 over 1 / 16 threads x lymph
  node, heart, Tahoe 1M x r 1, 2 x both modes; deterministic labels identical.
- Trap (found by the eca-umap session, reproduced here): the static libstdc++'s STB_GNU_UNIQUE symbols were exported
  (5 in `_core`, 106 in the GPU library) and merged with the system libstdc++ that scipy loads later: in the
  manylinux2014 image `import eca_leiden; from scipy.spatial import cKDTree` died with free(): invalid pointer (rc
  134); Sherlock's own Python 3.12 on the CentOS 7 host did not show it. `-Wl,--exclude-libs,ALL` (nvcc: `-Xlinker
  --exclude-libs,ALL`): 0 UNIQUE symbols, both import orders fine.
- The release recipe (`tools/build-wheels.sh manylinux2014`) takes conda-forge's GCC 14.4.0 with sysroot 2.17
  (micromamba), as eca-deg does, so the build does not depend on Sherlock. 0.2.1's five (031acf1): every .so
  GLIBC_2.17 at most, no libstdc++ needed, 0 UNIQUE; the ISA check as the release's. On glibc 2.17 (the image),
  `pip install --only-binary=:all:` picks numpy 2.0.2 / scipy 1.13.1 (CPython 3.9), 2.2.6 / 1.15.3 (3.10), 2.2.6 /
  1.16.3 (3.11-3.13); the suite passes on each (16 passed with igraph, GPU tests skipped), both import orders fine.
  Against the release wheel on a Xeon Gold 5118 (the skx build), same Python, alternating, five rounds: time ratio
  0.992-1.015, median 1.004 (20 cases as above); deterministic labels identical in every case.
- pip ranks manylinux_2_28 above manylinux_2_17 (48th against 59th of CPython 3.12's tags in the science image), so
  wherever glibc allows it keeps installing the release's wheel; the new wheels go into 0.2.1 as extra files.
- GPUs, in the image (`gpu2014.sbatch`): the GPU tests on scipy input passed on an RTX 3090 and an L40S. CuPy input
  failed in CuPy, not here: cupy-cuda12x 14.2.0's wheel is tagged manylinux2014 but needs GLIBCXX_3.4.21; 13.6.0
  imports but needs the CUDA libraries (libcusparse.so.12) and CUDA_PATH. With 13.6.0, CUDA 12.8's lib64 on
  LD_LIBRARY_PATH and CUDA_PATH set, on the L40S (job 54986241): 28 passed (CPU = GPU deterministic labels among
  them), 2 skipped (igraph), then cKDTree fine. README says so for CentOS 7.

## 59. 0.2.2: a race in the connected pieces (0.2.1): one vertex left under a non-root (`runs/eca-leiden-scale-20261206`: `det_rep.py`, `det-rep.sbatch` -> `det-rep-55019397.jsonl`; `pkg/src-dbg/leiden.cu` (`ELG_DBG=1`: order-free hashes after every step), `det-dbg.sbatch` -> `det-dbg-55020178.jsonl`, `det-dbg-55020178-1.err`; `pkg/v022rc` (0.2.1 + the fix alone), `det-rel.sbatch` -> `det-rel-55022314.jsonl`; `mem/check9.sh`)

- Found on the L40S: the deterministic mode gave LiveJournal two label sets, 2,491 communities (Q 0.76773069) or
  2,492 (Q 0.76773055), from one call to the next. On a dev A30 (MIG, 14 SMs) 24 of 24 calls gave the same.
- Every level's counts (colours, sweeps, communities, rounds, parts, edges) were the same in both sets. A debug
  build hashed each step's state (colour classes, communities and their totals after moving, refined parts, the new
  rows and their weights, the final labels q, the pieces): 8 calls, all 181 hashes up to q the same, then the pieces
  differ (1,317 communities into 2,491 or 2,492 pieces).
- Cause: the last step of the union-find (section 55) sets every vertex to its root with the same find as the
  hooking, path halving included. A thread reads x's parent p and grandparent gp, another thread sets x to its root,
  then the first writes gp into x: x ends under a vertex that is not a root, and counts as a piece of its own. The
  CPU's last step (an OpenMP loop with the same find) has the same window; no CPU run showed it.
- Fix (GPU `k_pieces_flat`, CPU `pieces`): the last step only reads (the parents up to the root), then writes the
  vertex's own entry; the other threads write only roots meanwhile, so every read is an ancestor and the walk ends at
  the root. The hooking keeps its halving (writing back an older ancestor there loses nothing). A call the race did
  not hit gets 0.2.1's labels.
- Checks, on one L40S (`det-rel-55022314`), 0.2.1 against 0.2.1 + the fix, LiveJournal deterministic: 0.2.1's GPU
  gave 2,492 in 1 of 12 calls, its CPU (8 threads) 10 of 10 right; with the fix 12 of 12 and 10 of 10, CPU and GPU
  the same labels. Dev A30: the whole suite passes, deterministic labels on heart360, t1m and LiveJournal as before
  (`mem/check9.sh`).
- The scale branch had the same fix (`pkg/k16`, `det-fix.sbatch` -> `det-fix-55021027`): 12 GPU calls on LiveJournal
  on one L40S, all 2,491 communities with the same labels, and the CPU build at 8 and 3 threads the same labels.

## 60. Scale, step 0: the graph ladder and the single-GPU baselines on the L40S (`runs/eca-leiden-scale-20261206`: `tahoe_fit.py`, `tahoe_project.py`, `tahoe_graph.py`, `graphs-*.sbatch`, `snap_npz.py`; `ladder_gpu.py`, `ladder-gpu.sbatch` -> `ladder-gpu-54970386.jsonl` (eca-leiden 0.2.1, cuGraph 25.12), `ladder-gpu-54975634.jsonl` (rsc #837 f36aa03), `mem-<job>.csv`)

Owner 2026-12-06: eca-leiden at 1 to 100 million cells, then several GPUs (plan `lucky-crafting-axolotl`). Step 0 is
the graphs and where everyone stands on one GPU.

- Graphs (`data/<tag>.npz`: int64 ptr, int32 idx, float32 w, symmetric, no diagonal; "stored" counts both
  directions). Tahoe-100M: each file normalised + log1p, 2,000 HVGs and eca-pca's 50 PCs fitted on 2 million random
  cells, every cell projected; files in a fixed random order until the size is reached (each size holds the smaller
  ones); k = 15 counting the cell (scanpy's n_neighbors); exact (cuVS brute force) up to 5.5 million cells, IVF-Flat
  above (4 sqrt(n) lists, 64 probes, recall against exact on 20,000 random cells); connectivities by eca_umap's
  fuzzy_graph (sc.pp.neighbors' weights).

  | graph | vertices | stored edges | kNN |
  |---|---|---|---|
  | heart360 (section 31) | 360,570 | 8,348,016 | exact |
  | t1m | 1,067,882 | 25,818,928 | exact, 31 s |
  | t5m | 5,018,300 | 123,595,478 | exact, 728 s |
  | t10m | 10,014,612 | 248,418,648 | IVF-Flat, recall 0.9975, 147 s |
  | t20m | 20,048,586 | 500,634,024 | IVF-Flat, recall 0.9961, 455 s on an L40S |
  | t50m | 50,065,894 | 1,259,161,664 | IVF-Flat, recall 0.9922, 1,796 s on an L40S |
  | tall | 95,624,334 | 2,415,262,794 | IVF-Flat on an 80 GB H100 (the L40S's 46 GB ran out: list growth), recall 0.9890, 1,271 s; fuzzy_graph 103 s on the CPU (section 67) |
  | SNAP com-LiveJournal | 3,997,962 | 69,362,378 | |
  | SNAP com-Orkut | 3,072,441 | 234,370,166 | |
  | SNAP com-Friendster | 65,608,366 | 3,612,134,270 | (above 2^31 stored edges) |

- L40S, input already on the GPU (CuPy CSR; cuGraph: its Graph built once, apart), seed 0, a warm-up then best of 3,
  synchronised. eca-leiden 0.2.1 runs its default_iterations (2 below r 1, 3 from r 1); rsc #837 is timed at the
  same count ("it3" at r 1 and 2, "it2" at r 0.5) and at its own default 2. Seconds, modularity Q:

  | graph, r 1 | eca fast | eca det | rsc it3 | rsc it2 | cuGraph |
  |---|---|---|---|---|---|
  | heart360 | 0.034 (0.8241) | 0.081 (0.8219) | 0.030 (0.8220) | 0.022 (0.8217) | 0.533 (0.8149) |
  | t1m | 0.075 (0.9632) | 0.121 (0.9632) | 0.058 (0.9633) | 0.042 (0.9633) | 1.525 (0.9618) |
  | t5m | 0.434 (0.9656) | 0.583 (0.9656) | 0.318 (0.9656) | 0.233 (0.9656) | 7.249 (0.9649) |
  | t10m | 1.137 (0.9661) | 1.405 (0.9661) | 0.875 (0.9661) | 0.651 (0.9661) | 16.32 (0.9639) |
  | LiveJournal | 0.318 (0.7713) | 1.591 (0.7677) | 0.255 (0.7733) | 0.186 (0.7730) | 4.326 (0.7476) |
  | Orkut | 1.062 (0.6927) | 5.659 (0.6919) | 0.647 (0.6847) | 0.470 (0.6845) | 12.53 (0.6609) |

  At r 0.5 (both 2 iterations): t10m eca fast 0.841 against rsc 0.660, Orkut 0.725 (Q 0.7573) against 0.458
  (0.7789; eca det 0.7788). At equal iterations rsc #837 is 1.13-1.64 times faster than our fast mode on every graph;
  the gap grows with the graph (t1m 1.29, t10m 1.30, Orkut 1.64). Quality is the same on the cell graphs; on Orkut
  r 0.5 our fast mode is 0.02 below (its deterministic mode is level). cuGraph is 14-20 times slower than either,
  with lower Q.
- Peak GPU memory (nvidia-smi every 100 ms over each graph's window, the input included; cuGraph's RMM pool only
  grows, so its figure is the high-water mark so far): t10m eca 18,879 MiB, rsc 10,959, cuGraph <= 33,211; Orkut
  15,763 / 12,191 / 33,211; t5m 9,645 / 5,735 / 16,825; LiveJournal 6,003 / 4,427 / 8,631; t1m 2,453 / 1,949 /
  2,487. Ours: 56 B per stored edge in the Workspace (fixed-point copy of the weights 8, global aggregation tables
  24 sized at 2 slots per edge, the two coarse-level buffers 24 sized at level 0) + about 262 B per vertex, then the
  caller's input (8 B/edge with float32 weights). rsc's reads the input in place, sizes coarse levels as int32 + float32 (8 B/edge),
  aliases its vertex arrays by phase (~135 B/vertex).
- rsc #837's design, read for the comparison (not copied): short rows (<= 32) with `__match_any_sync` instead of a
  table, 4 sub-rounds per sweep, sweep caps by level, CUDA graphs with while nodes, a one-pass greedy-forest
  refinement with beta 0 (our section 36 rejected forest refinement on quality), a V-cycle, connected pieces by
  ECL-CC.
- Where our time goes (dev A30 slice, t1m fast, ECA_LEIDEN_VERBOSE): 0.634 s = move 0.208, refinement 0.248 (40 %),
  aggregation 0.136; in iterations 1-2 the level-0 refinement takes 0.056 s against its move's 0.012. Level 1 keeps
  0.68 of the input's edges.

## 61. Scale, step 1: device memory (`runs/eca-leiden-scale-20261206/mem`: `memstat.py`, `lean_check.py`, `lean.sh` -> `lean-1.log`, `check2.sh` -> `check2-1.log`, `check2-2.log`, `check2-3.log`, `check3.sh` -> `check3-1.log`; snapshots `pkg/s1`, `s2`, `s3` with `changes.diff`)

Before (0.2.1): the Workspace held 56 B per stored input edge + about 262 B per vertex, then the caller's input.
Every change below gives the same deterministic labels as before it (heart360, t1m, LiveJournal at r 1, seed 0;
labels compared byte for byte with `lab-lean0-*`) and the GPU suite passes with the new sizes forced on and off;
memory is the Workspace's device memory after a call on host input (so the input's device copy, 8 B per edge with
float32 weights, is in it), on the dev A30 slice.

| change | heart360 fast / det | t1m fast / det | LiveJournal fast / det |
|---|---|---|---|
| 0.2.1 (lean0) | 81.4 / 84.2 B/edge | 79.0 / 81.4 | 81.1 / 83.5 |
| aggregate sizes read back per level (lean1) | 57.5 / 60.3 | 55.0 / 57.5 | 56.7 / 59.1 |
| + level 0 read in place, rowsum scratch shared, worklists by bin size (prune) | 47.5 / 50.7 | 45.2 / 48.2 | 46.4 / 49.3 |
| + aggregation arrays in the refinement's (alias) | 45.5 / 48.7 | 43.5 / 46.4 | 44.4 / 47.3 |

- Lean sizes (from 2^26 input edges by default, `ELG_LEAN=0/1` forces): the global aggregation tables were set aside
  at 2 slots per input edge (24 B/edge) and both coarse-level buffers at the input's size (24 B/edge). Now the
  input's long rows (over BLOCK_DEG) get table slots by a scan once per iteration, and each aggregation reads back
  its upper-bound row total and its long rows' slot total (one host round trip per level) and sizes the level's
  arrays and the tables to them. Time unchanged on the A30 (t1m fast 0.652 -> 0.656 s, det 0.784 -> 0.786).
- Level 0 read in place: the fixed-point copy of the input's weights (8 B/edge) is gone; the kernels are templates
  on the weight type and convert each weight as they read it (`G<W>::wt`, the same integer `k_fixed` made). Short
  rows (<= 32 edges, one per lane) go by `__match_any_sync` instead of a warp table in moving and refinement, the
  sums, gains, draws and ties as before (time -2 to -4 % on the A30, labels identical). A stay bound skips the slot
  scan when no move can gain: (weight out of the own community - weight to it) - gamma k_u (0 - K_d) <= 0 bounds
  every candidate's gain from above (the rounding of each step is monotone). The row-sum scratch of the fast mode
  and the deterministic mode's largest-weight cell live in `kfn` (free until the first aggregation).
- Worklists: the two sets held 3 bins x waves lists of n entries each (48 B/vertex); a bin's list never outgrows its
  first one (every row of the level of that length), and a refinement list (bin, wave) never outgrows the bin, so
  bins now sit one after the other: (waves, 2) x n + 2 entries per set (16 B/vertex), the aggregation's table
  offsets (N + 1 int64) still fitting in the second set.
- The aggregation's arrays (members, first members, offsets, upper bounds, the new numbering, the start labels) and
  the final numbering's live in the refinement's (pairs, part totals, part weights, weights to the target), dead from
  the aggregation on: `k_refine_init` sets them again at the next level and the weight to the target is written
  before it is read. -32 to -43 B/vertex.
- Exact sizes (`check3-1.log`): the coarse levels were sized at the upper bound of their rows (the sum of the members'
  degrees), so level 1 held room for all input edges though 0.68 of them remain (t1m: 25.8 M -> 17.6 M). With
  `ELG_EXACT=1` the aggregation first counts each new row's entries (the short rows' tables are made twice; the long
  rows' global tables are filled once and counted), scans the counts and writes at the exact places: heart360 fast /
  det 38.7 / 42.0 B/edge, t1m 35.0 / 38.1, LiveJournal 35.9 / 38.9 (-8 to -9 B/edge), labels identical, but time
  +12 to +16 % (t1m fast 0.645 -> 0.748 s, det 0.773 -> 0.868; LiveJournal fast 2.17 -> 2.53). So it is a capacity
  mode: by default (lean sizes only) an aggregation takes it only when its upper-bound arrays would not fit in the
  free device memory plus what the level's buffer already holds (256 MiB kept spare); `ELG_EXACT=0` never.

## 62. Scale, step 1: resident blocks per SM (`runs/eca-leiden-scale-20261206`: `build_variants.sh` -> `pkg/k<N>/` with `ptxas.log`; `mem/check4.sh` -> `mem/check4-1.log`, `check4-2.log`; `ab-gpu.sbatch` with `PKGS`)

The A30's time split (section 60) left move and refinement each about a third, and their kernels latency-bound. ptxas
(CUDA 12.4, sm_89): `k_move_level` 74 registers and 25.2 KB of shared memory per 256-thread block, `k_refine_level`
63 and 25.7 KB, the aggregation kernels 30-34 and 24.6 KB. On an L40S (64 K registers, 100 KB shared memory per SM)
that is 3 resident blocks of the move kernel (registers and shared memory both), 3 of refinement and 4 of
aggregation, out of 6 the threads allow; on an H100 (228 KB) the registers alone hold it at 3. Build-time knobs
(defaults unchanged): `ELG_WARP_DEG` / `ELG_BLOCK_DEG` (row lengths of the warp and block paths), `ELG_WARP_CAP` /
`ELG_BLOCK_CAP` (their tables' slots, a row's table being the smallest power of 2 from twice its length, capped there;
ties go to the smallest community, so the size never changes a result), `ELG_MIN_BLOCKS` (`__launch_bounds__` of the
move, deterministic move and refinement kernels: registers capped so that many blocks fit).

- Row lengths (stored edges per row): the cell graphs are 83-85 % rows of <= 32 (short path, no table), 13 % of
  33-64, 3-3.5 % of 65-128 (8-11 % of the edges), 0.4-0.6 % longer; LiveJournal and Orkut have long tails (Orkut: 48 %
  of its edges in rows over 128).
- Dev A30 slice (1g.6gb), input on the GPU, r 1, best of 3 over two rounds; every variant: GPU suite 17 passed,
  deterministic labels identical to 0.2.1's on heart360, t1m and LiveJournal. Fast / det seconds:

  | build | WARP_DEG/CAP, BLOCK_DEG/CAP, MIN | ptxas sm_89 move / refine | heart360 | t1m | LiveJournal |
  |---|---|---|---|---|---|
  | k8 (= k0, defaults) | 128/256, 1024/2048, 1 | 74 r / 63 r, no spill | 0.210 / 0.279 | 0.646 / 0.742 | 2.249 / 3.430 |
  | k1 | 64/128, 512/1024, 1 | as k0, 12.3 KB | 0.254 / 0.323 | 0.769 / 0.866 | 2.604 / 3.640 |
  | k3 | 64/128, 512/1024, 4 | 64 r / 64 r, no spill | 0.221 / 0.314 | 0.691 / 0.839 | 2.367 / 3.576 |
  | k4 | 64/128, 512/1024, 5 | 48 r / 48 r, <= 76 B spill | 0.202 / 0.301 | 0.628 / 0.800 | 2.158 / 3.452 |
  | k2 | 64/128, 512/1024, 6 | 40 r / 40 r, 100 / 28 B spill | 0.190 / 0.294 | 0.600 / 0.779 | 2.057 / 3.393 |
  | k7 | 96/128, 768/1024, 1 | 74 r / 63 r, 12.3 KB | 0.217 / 0.286 | 0.674 / 0.765 | 2.331 / 3.459 |
  | k6 | 96/128, 768/1024, 5 | 48 r / 48 r, 76 / 0 B spill | 0.176 / 0.267 | 0.559 / 0.708 | 1.973 / 3.253 |
  | k5 | 96/128, 768/1024, 6 | 40 r / 40 r, 100 / 28 B spill | 0.166 / 0.261 | 0.537 / 0.692 | 1.874 / 3.200 |

  More resident blocks pay even with spills (k1 -> k3 -> k4 -> k2). Halving the thresholds with the tables (k1)
  lost 15-19 %: the 65-128-edge rows (a tenth of the edges) went to a whole block each. Keeping rows up to 96 on a
  warp with a 128-slot table (load <= 0.75; k7) costs little, and with 6 blocks (k5) the fast mode is 17-21 % and the
  deterministic mode 7 % faster on the A30. The A30 has 164 KB of shared memory per SM, so the table size alone
  (k7) does not help there; the L40S and H100 (below) decide.

## 63. Scale, step 2a: `gpu.leiden_many` over several GPUs (`runs/eca-leiden-scale-20261206`: `mgpu.py`, `mgpu.sbatch` -> `mgpu-55007753.log`, `mgpu-55007753.jsonl`, `mem-55007753.csv`; package `pkg/s2`)

`leiden_many(adjacency, resolutions, devices=...)`: the graph checked once on its home GPU, copied once to each other
device, one thread per device with its own Workspace taking resolutions from a shared queue (highest first).

- L40S, 8 resolutions (0.25-2.0) per call, seed 0, the time of the whole call after a warm-up. Slurm split the
  `-G 4` request over two nodes (3 + 1 GPUs: the scripts now ask `-N 1`), so 1 and 2 GPUs only. GPU suite with all
  GPUs visible: 16 passed. Every resolution's deterministic labels equal the single call's.

  | graph, input | 1 GPU fast / det | 2 GPUs fast / det | speed-up |
  |---|---|---|---|
  | t1m, CuPy | 0.563 / 0.882 | 0.328 / 0.488 | 1.72 / 1.81 |
  | t5m, CuPy | 3.187 / 4.255 | 1.732 / 2.256 | 1.84 / 1.89 |
  | t10m, CuPy | 8.117 / 10.17 | 4.339 / 5.396 | 1.87 / 1.88 |
  | t10m, host | 12.00 / 13.03 | 6.171 / 7.009 | 1.94 / 1.86 |

  Below 2: the resolutions differ in cost and one GPU finishes last; the copy to the second GPU is in the time.

## 64. Scale, step 1: the L40S's kernel split, and long aggregation rows summed in shared memory (`runs/eca-leiden-scale-20261206/prof`: `nsys-l40s.sbatch` -> `nsys-l40s-55010674.log`, `ncu-l40s.sbatch` -> `ncu-l40s-55013378.log`, `ncu-k8-55013378.csv`, `ncu-k9-55013378.csv`; `mem/verbose1.py` -> `mem/verbose-t5m.log`, `mem/check5.sh` -> `mem/check5-1.log`; package `pkg/k11`)

- nsys on the L40S (package s4, r 1, one call after a warm-up; rsc #837 at 3 iterations; rsc's moving runs inside
  CUDA-graph conditional nodes that nsys does not list, so its kernel sum misses it). Kernel time per call, ms:

  | | t1m eca fast | t1m rsc | t10m eca fast | t10m rsc | LiveJournal eca fast | LiveJournal rsc |
  |---|---|---|---|---|---|---|
  | span / kernels | 73.5 / 70.3 | 62.1 / 36.9 | 1103 / 1086 | 881 / 527 | 313 / 304 | 262 / 150 |
  | refinement (+ set-up / tree) | 25.6 + 4.0 | 11.8 + 0.9 | 390.8 + 45.5 | 195.6 + 31.7 | 102.7 + 15.1 | 47.4 + 2.7 |
  | moving | 20.8 | (not listed) | 262.2 | (not listed) | 77.3 | (not listed) |
  | aggregation (ours: short + long rows) | 9.2 + 3.7 | 15.1 | 110.0 + 211.2 | 199.7 | 25.8 + 63.1 | 68.8 |
  | connected pieces | 3.7 | 4.4 | 34.6 | 36.2 | 8.4 | 7.3 |

  The deterministic mode adds its colouring: 41 ms at t10m, but 988 ms of LiveJournal's 1,731 (hubs: colour
  chains). Our refinement takes twice rsc's; our long-row aggregation (`k_agg_big_add` 177.5 ms at t10m, 2.3 at t1m)
  is what grows with the graph.
- ncu on the L40S (t1m, the first four launches of each kernel; ncu holds the clocks at 1.07 GHz, so relative only):
  move and refinement at level 0 are not memory-bound (DRAM 7-10 % of peak, L2 hit 88-96 %) and use 38-53 % of the
  SMs' issue rate with 20-23 of 32 threads active. Raising the resident blocks to 6 (k9) doubles the achieved
  occupancy (50 -> 100 %) but the cycles per issued instruction go from 50 to 86 and the time stays (move 32.8 ->
  35.2 ms, refinement 17.8 -> 18.2); only aggregation gains (warp 1.80 -> 1.27, block 3.01 -> 2.24). So on the L40S
  the A30's gain from occupancy may not hold: the timing job decides (section 62).
- Where the long rows come from (t5m, dev A30, `ECA_LEIDEN_VERBOSE=1`): a new vertex whose members' degrees sum past
  BLOCK_DEG gets a global hash table at 2 slots per upper-bound edge, and each of its members' edges made one global
  atomic (two with the key's insertion). Level 1: 25 M table slots for 91 M edges; level 2: 40 M slots, nearly all of
  its 51 M edges, which sum into only 6.8 M new edges (about 170 distinct neighbours per new row).
- Change (`k_agg_big_fill`, replaces the per-member-warp `k_agg_big_add`; `ELG_BIG_SMEM=0` restores the old path for
  comparison): a block takes one (row, chunk) pair's share of the row's members (the members split evenly over the
  row's table chunks, about AGG_CHUNK / 2 edges each), sums their edges in a shared table of BLOCK_CAP slots (a key
  finding no slot within 16 probes goes straight to the global table; edges into the row itself summed per warp),
  then adds the table's entries to the global table: about one global atomic per distinct key and chunk. Integer
  sums, so the same totals. Dev A30 (k9 knobs): GPU suite 17 passed, deterministic labels identical; t5m aggregation
  1.38 -> 1.165 s (partition 4.52 -> 4.33); LiveJournal fast / det 1.871 / 3.062 -> 1.741 / 2.930, t1m 0.538 /
  0.658 -> 0.519 / 0.639.
- Fewer double-precision instructions per decision (package `pkg/k12`, k9 knobs + the long-row fill; dev
  `mem/check4-4.log`): 1 / theta comes from the host (a double division per refinement decision before; host and
  device divisions are both correctly rounded, so the same value), and the warp's best-gain reduction compares an
  order-preserving 64-bit integer image of the gain instead of doubles (-0 mapped to +0, as a double comparison
  treats them; no gain is NaN), and its two-value form no longer shuffles an unused int64. GPU suite 17 passed,
  deterministic labels identical; the A30 (full-rate FP64) unchanged as expected (t1m 0.519 / 0.639 -> 0.516 /
  0.637); the L40S decides.
- Where doubles are slow (`ELG_SLOW_FP64`: compute capability 7.5, 8.6, 8.7, 8.9, 12.x, decided per compiled
  architecture; 7.0, 8.0, 9.0, 10.0 keep the double code), from ncu on the L40S (`ncu-full.sbatch` ->
  `ncu-full-55014033.ncu-rep`, kL = defaults with `-lineinfo`): the FP64 pipe is the busiest unit of move (77 %),
  refinement set-up (85 %) and refinement (64 %). SASS counts of the level-0 move: 68 M int64->double
  conversions, 135 M double comparisons, 52 M multiplications, 28 M additions, 27 M float->double->int64 weight
  conversions (warp instructions; each occupies the 1/64-rate pipe for 16 cycles).
  - k13: the input's weights to fixed point in integer operations (significand shifted by exponent + shift: the
    product with 2^shift is exact, so the same integers). Dev A30 with the integer path forced on every
    architecture: suite passed, deterministic labels identical, the A30 1.5 % slower (its doubles are full rate:
    hence the per-architecture choice).
  - k14: the fast mode's moving compares its candidates in floats (int64 to float by count-leading-zeros and shifts,
    no 64-bit conversion instruction; the commit still checks the gain in doubles). The fast mode has no fixed result
    (asynchronous), so the test is quality: dev A30 with `ELG_FORCE_SLOW_FP64` (`mem/check6.sh` -> `check6-1.log`,
    `qual-55018240.jsonl`), 5 seeds x r 0.5 / 1 / 2, mean modularity k13 -> k14f: heart360 0.878706 / 0.823776 /
    0.760409 -> 0.878849 / 0.824086 / 0.759941; t1m 0.975999 / 0.963234 / 0.938746 -> 0.976002 / 0.963238 /
    0.938672; LiveJournal 0.808627 / 0.770618 / 0.721214 -> 0.807351 / 0.770791 / 0.721348 (every difference within
    about one seed standard deviation: LiveJournal r 0.5 -0.0013 against sd 0.0011). Deterministic labels identical.
  - k15: the fast mode's refinement in floats too (decisions generic over the arithmetic R; kw holds floats in the
    same array; the deterministic mode instantiates R = double, the code as before).
    Quality, dev A30 with `ELG_FORCE_SLOW_FP64` (`mem/check7.sh` -> `check7-1.log`, `qual20-55019072.jsonl`): 20
    seeds, the three builds in turn twice (40 calls per build and setting), mean modularity (sd) k13 / k14f / k15f:
    heart360 r 0.5 0.87908 (0.00222) / 0.87946 (0.00174) / 0.87911 (0.00206); r 1 0.82372 (0.00056) / 0.82340
    (0.00079) / 0.82367 (0.00068); r 2 0.76026 (0.00098) / 0.76010 (0.00116) / 0.76054 (0.00096); t1m r 0.5 0.97601 /
    0.97601 / 0.97601, r 1 0.96323 / 0.96324 / 0.96323, r 2 0.93867 / 0.93866 / 0.93867 (sd 0.00002-0.00023). Every
    difference is within the seed spread; k14f's heart360 r 1 dip (-0.0003, its two rounds 0.00019 apart) is not in
    k15f, which moves in floats too. Kept.

## 65. Scale, step 1: build knobs per architecture, and the L40S against rapids-singlecell (`runs/eca-leiden-scale-20261206`: `ab-gpu.sbatch` -> `ab-gpu-55011222.jsonl`, `ab-gpu-55013319.jsonl`, `ab-gpu-55020197.jsonl`, `ab-gpu-55022676.jsonl` (L40S), `ab-gpu-55013362.jsonl` (H100); `mem/check4.sh` -> `mem/ab4-55022678.jsonl`, `mem/ab4-55023253.jsonl` (dev A30); `prof/ncu-full.sbatch` -> `prof/ncu-full-55014033.ncu-rep`, `prof/ncu-full-55023368.ncu-rep`, `prof/sass_ops.py`; `mgpu-base.sbatch` -> `mgpu-base-55010164.jsonl`; packages `pkg/k<N>`)

Knobs as in section 62 (WARP_DEG/BLOCK_DEG/MIN_BLOCKS/WARP_CAP/BLOCK_CAP). r 1, seed 0, input on the GPU, best of 3,
two rounds; fast / deterministic seconds; every build's deterministic labels equal 0.2.1's (after the fix of
section 59; LiveJournal's two sets before it).

- L40S, the knobs on the step-1 memory code (k0 = k8 = defaults 128/1024/1/256/2048):

  | build | knobs | t1m | t5m | t10m | LiveJournal | Orkut |
  |---|---|---|---|---|---|---|
  | 0.2.1 | defaults | 0.075 / 0.123 | 0.436 / 0.587 | 1.143 / 1.415 | 0.317 / 1.622 | 1.050 / 5.799 |
  | k8 | 128/1024/1/256/2048 | 0.072 / 0.113 | 0.421 / 0.551 | 1.111 / 1.365 | 0.306 / 1.519 | 1.009 / 5.535 |
  | k7 | 96/768/1/128/1024 | 0.076 / 0.115 | 0.451 / 0.572 | 1.185 / 1.416 | 0.322 / 1.538 | 1.071 / 5.547 |
  | k6 | 96/768/5/128/1024 | 0.076 / 0.114 | 0.449 / 0.571 | 1.178 / 1.417 | 0.330 / 1.582 | 1.119 / 5.597 |
  | k9 | 96/768/6/128/1024 | 0.077 / 0.121 | 0.454 / 0.585 | 1.206 / 1.444 | 0.338 / 1.609 | 1.136 / 5.824 |
  | k1 | 64/512/1/128/1024 | 0.089 / 0.128 | 0.530 / 0.645 | 1.341 / 1.559 | 0.369 / 1.615 | 1.175 / 5.666 |
  | k4 | 64/512/5/128/1024 | 0.087 / 0.126 | 0.519 / 0.643 | 1.315 / 1.562 | 0.374 / 1.558 | 1.221 / 5.697 |

  The opposite of the A30 (section 62): on the L40S more resident blocks lose (k9 against k7: +2-6 %; ncu in section
  63: the occupancy doubles, the cycles per issued instruction go from 50 to 86) and the smaller tables lose (k7
  against k8: +5-7 %).
- The float path on the L40S (k9 knobs, `ab-gpu-55020197`): k12 (1/theta from the host, integer gain keys) ->
  k13 (integer weight conversion) -> k14 (moving in floats) -> k15 (refinement in floats), fast seconds: t1m 0.066 ->
  0.064 -> 0.063 -> 0.058; t5m 0.348 -> 0.348 -> 0.348 -> 0.312; t10m 0.980 -> 0.982 -> 0.972 -> 0.900; LiveJournal
  0.270 -> 0.263 -> 0.266 -> 0.242; Orkut 0.761 -> 0.735 -> 0.750 -> 0.686. The deterministic mode keeps doubles
  (t10m 1.221 in all four). ncu (`ncu-full-55014033` kL = defaults, against `ncu-full-55023368` kL17 = k17 with
  `-lineinfo`; t1m, level-0 move, first launch): FP64 and conversion warp instructions 313 M -> 13.7 M, duration 21.6
  -> 10.7 ms, IPC 0.66 -> 1.74. The move gained only once the knobs were right: k14 alone under k9's 6 blocks hid it.
  Refinement (`ncu-full-55027420`, kL17, the first launch of each kernel): set-up FP64 and conversions 20.2 M -> 0
  (all warp instructions 369 M -> 530 M: the integer conversions take more, at full rate), 1.26 -> 1.03 ms, IPC 0.97
  -> 1.70; the refinement sweep 103.4 M -> 0.24 M of 1.64 G, 8.50 -> 4.01 ms, IPC 0.63 -> 1.34, cycles per issued
  instruction 37 -> 18. The short-row aggregation (`k_agg_warp`, no doubles) unchanged, 1.54 ms, as a control.
- Per-architecture defaults (k17, `src/gpu/leiden.cu`): WARP_DEG/BLOCK_DEG 128/1024 everywhere, MIN_BLOCKS 6 on
  compute capability 8.0 and 1 elsewhere. Dev A30 (`mem/ab4-55022678`, `ab4-55023253`):

  | build | knobs | heart360 | t1m | LiveJournal |
  |---|---|---|---|---|
  | k16g | 96/768/6/128/1024 | 0.159 / 0.240 | 0.512 / 0.637 | 1.739 / 2.926 |
  | k16m6 | 128/1024/6/256/2048 | 0.165 / 0.248 | 0.530 / 0.656 | 1.741 / 3.026 |
  | k16d | 128/1024/1/256/2048 | 0.209 / 0.279 | 0.641 / 0.738 | 2.206 / 3.398 |
  | k17 | per architecture (= k16m6 here) | 0.165 / 0.248 | 0.529 / 0.655 | 1.738 / 3.024 |

  One pair of thresholds for every architecture: the A30 loses 3 % with the longer warp rows, the L40S gains 3-5 %
  (below). GPU suite 17 passed with k17; deterministic labels identical on heart360, t1m and LiveJournal.
- L40S, the same job (`ab-gpu-55022676`), against rapids-singlecell #837 (f36aa03) at 3 iterations and at its default 2:

  | graph | 0.2.1 (section 60) | k16g | k16d (= k17 here) | rsc it3 | rsc it2 |
  |---|---|---|---|---|---|
  | heart360 | 0.034 / 0.081 | 0.027 / 0.076 | 0.026 / 0.072 | 0.030 | 0.022 |
  | t1m | 0.075 / 0.121 | 0.058 / 0.109 | 0.057 / 0.104 | 0.058 | 0.042 |
  | t5m | 0.434 / 0.583 | 0.312 / 0.488 | 0.311 / 0.478 | 0.315 | 0.232 |
  | t10m | 1.137 / 1.405 | 0.896 / 1.219 | 0.867 / 1.194 | 0.879 | 0.653 |
  | LiveJournal | 0.318 / 1.591 | 0.238 / 1.519 | 0.233 / 1.453 | 0.255 | 0.186 |
  | Orkut | 1.062 / 5.659 | 0.692 / 5.367 | 0.656 / 5.170 | 0.645 | 0.464 |

  At the same iteration count the fast mode is now level with rsc #837 (0.97-1.09 x its time; it was 1.13-1.64 x).
  Its default of 2 iterations is still 25-30 % faster than our 3 at r 1. The deterministic mode on the social graphs
  stays 6-8 times the fast mode (the colouring, section 64).
- rapids-singlecell #893 (multi-GPU draft, built from its branch; 4 x L40S on one node, PCIe, every pair SYS),
  one call over 1 / 2 / 4 GPUs, seconds at 3 iterations: t5m 0.316 / 0.620 / 0.786, Orkut 0.658 / 1.397 / 1.659,
  t10m 0.883 / 1.432 / 1.671 (2 iterations, 1 GPU: 0.232, 0.482, 0.664). The same Q on every count. On PCIe,
  splitting one call doubles its time or worse; the multi-GPU single call (plan step 4) has to be measured on the
  H100's NVLink first, as planned. On 4 x H100 SXM, every pair NV18 (`mgpu-base-55010251`), 1 / 2 / 4 GPUs at 3
  iterations: t5m 0.247 / 0.347 / 0.435, Orkut 0.615 / 1.038 / 1.251, t10m 0.611 / 0.782 / 0.813 (2 iterations: t5m
  0.188 / 0.274 / 0.333, Orkut 0.467 / 0.726 / 0.869, t10m 0.466 / 0.611 / 0.627), the same Q on every count. NVLink
  narrows the loss (t10m 1.3 times one GPU's time on 4, against 1.9 on the L40S) but every split is still slower:
  up to 10M cells one call gains nothing from a second GPU, only room.
- H100 (SXM, 80 GB; full-rate doubles, so no float path). First job (`ab-gpu-55013362`): every later build was 4-7 %
  slower than 0.2.1 in the fast mode (t10m 0.653 -> k8 0.701), the 96/768 knobs with 5 blocks (k6) 0.676. Second job
  (`ab-gpu-55036968`), the memory steps of section 61 against the per-architecture knobs, fast / deterministic:

  | build | t1m | t5m | t10m | LiveJournal | Orkut |
  |---|---|---|---|---|---|
  | 0.2.1 | 0.057 / 0.111 | 0.290 / 0.447 | 0.653 / 0.892 | 0.230 / 1.386 | 0.508 / 4.297 |
  | s1 (lean sizes) | 0.055 / 0.110 | 0.282 / 0.441 | 0.639 / 0.879 | 0.217 / 1.363 | 0.505 / 4.038 |
  | s2 (+ level 0 in place, match_any) | 0.053 / 0.113 | 0.278 / 0.441 | 0.633 / 0.876 | 0.219 / 1.284 | 0.494 / 3.821 |
  | k17 (128/1024/1) | 0.060 / 0.115 | 0.307 / 0.451 | 0.690 / 0.895 | 0.240 / 1.298 | 0.526 / 3.817 |
  | k17m5 (128/1024/5) | 0.055 / 0.115 | 0.277 / 0.441 | 0.624 / 0.868 | 0.224 / 1.301 | 0.492 / 3.807 |
  | k17m6 (128/1024/6) | 0.055 / 0.116 | 0.278 / 0.443 | 0.626 / 0.872 | 0.224 / 1.303 | 0.485 / 3.816 |
  | k16g (96/768/6) | 0.056 / 0.114 | 0.291 / 0.453 | 0.655 / 0.899 | 0.235 / 1.290 | 0.525 / 3.815 |
  | rsc #837 it3 / it2 | 0.048 / 0.036 | 0.246 / 0.187 | 0.612 / 0.467 | 0.231 / 0.168 | 0.614 / 0.461 |

  (s1's and s2's LiveJournal deterministic labels are the two sets of section 59, before the fix.) The memory steps
  did not slow the H100; one block per SM did, once the later kernels grew (the shared-memory fill, the integer
  weights). With 5 or 6 blocks the H100 is 4 % faster than 0.2.1 and 10 % faster than with 1; 5 and 6 are level, so
  9.0 takes 6 as 8.0 does (`src/gpu/leiden.cu`). Against rsc #837 at 3 iterations on the H100: Orkut 21 % faster,
  LiveJournal 3 %, t10m 2 % slower, t1m and t5m 13-15 % slower; its 2 iterations stay 25-35 % ahead on the cell
  graphs.
- Above 2^31 stored edges, the fixed build (k17, `big-test.sbatch` -> `big-test-55036864.log`, H100): 3.9 M vertices
  in 1,950 rings of 2,000 with 280 neighbours each side, 2.18 G stored edges, host input: fast 4.23 s, deterministic
  5.88 s, the CPU's deterministic mode (16 threads) 31.0 s with the GPU's labels. The earlier run on package s2
  (`big-test-55013401.log`, 90 M vertices, 2.16 G edges) gave the GPU's deterministic mode 45,002 communities against
  the CPU's 45,000: the race of section 59. The same graph on k17 (RING_H=12, `big-test-55045978.log`): fast 5.42 s,
  deterministic 19.46 s, both 45,000 communities, the CPU's deterministic mode (16 threads, 67.4 s) the same labels;
  peak device memory 64,294 MiB (the host input copied in: about 31 B per stored edge in all).
- The 20 M and 50 M cell graphs (`ladder-gpu.sbatch` with `ECA=pkg/k19`, `G`: H100 `ladder-gpu-55046707.jsonl`, L40S
  `ladder-gpu-55046712.jsonl`, `mem-<job>.csv`; k19 = k18 with 6 blocks on 9.0; seed 0, warm-up then best of 3, input
  on the GPU). Seconds at r 0.5 / 1 / 2 (eca: 2 / 3 / 3 iterations), modularity at r 1, peak device memory with the
  input:

  | graph, GPU | eca fast | eca det | rsc #837 it2 | rsc #837 it3 (r 1 / 2) | Q r 1 eca / rsc | peak MiB eca / rsc |
  |---|---|---|---|---|---|---|
  | t20m, H100 | 1.065 / 1.393 / 1.397 | 1.452 / 1.835 / 1.844 | 1.139 / 1.135 / 1.142 | 1.505 / 1.503 | 0.96595 / 0.96599 | 24,174 / 26,216 |
  | t50m, H100 | 3.003 / 3.967 / 3.978 | 3.837 / 4.911 / 4.925 | 3.426 / 3.452 / 3.447 | 4.556 / 4.548 | 0.96661 / 0.96664 | 61,892 / 60,040 |
  | t20m, L40S | 1.897 / 2.468 / 2.477 | 2.406 / 3.081 / 3.096 | 1.966 / 1.966 / 1.971 | 2.611 / 2.612 | 0.96592 / 0.96599 | 24,079 / 25,847 |
  | t50m, L40S | out of memory | out of memory | out of memory | out of memory | | 42,297 / 45,495 when they stopped |

  At equal iterations the fast mode is now ahead at this size: 4-5 % on the L40S, 7-13 % on the H100 (t50m 3.97
  against 4.55 s at 3 iterations, 3.00 against 3.43 at 2). Memory is level with rsc (0.2.1 used 1.7 times rsc's at
  t10m, section 60). Neither fits t50m (1.26 G stored edges) on the 46 GB L40S; our message: "out of GPU memory: 6264
  MiB asked for, 5614 MiB free of 45589; a call takes about 40 B per stored edge besides its input, here 46.9 GiB".
  What remains of rsc's lead is its default of 2 iterations at r >= 1 (ours 3): t50m r 1 3.45 against 3.97 s.
- The CPU on the same ladder (0.2.1, `cpu-ladder.sbatch` -> `cpu-ladder-55008071.jsonl`; AMD EPYC 7502, 32 cores,
  one call each, r 1), fast / deterministic seconds at 1, 16 and 32 threads, and the peak resident memory:

  | graph | 1 thread | 16 threads | 32 threads | RSS |
  |---|---|---|---|---|
  | t1m | 12.93 / 17.31 | 1.24 / 2.19 | 0.79 / 1.67 | 1.5 GB |
  | t5m | 121.1 / 152.8 | 10.31 / 15.78 | 6.07 / 11.35 | 5.7 GB |
  | t10m | 304.6 / 371.4 | 24.57 / 37.99 | 14.63 / 27.07 | 11.7 GB |
  | LiveJournal | 31.55 / 52.34 | 2.80 / 7.50 | 1.68 / 5.80 | 5.7 GB |
  | Orkut | 77.93 / 126.8 | 6.72 / 17.24 | 4.03 / 13.77 | 11.7 GB |

  32 threads are 16-21 times one; the L40S (k17) is 14-20 times 32 threads in the fast mode on the cell graphs (t10m
  0.867 against 14.63 s), 7 on LiveJournal and 6 on Orkut. The deterministic labels at 1, 16 and 32 threads are the same (Q equal on each
  graph); LiveJournal's 2,491 communities as the GPU's.
- Out of device memory (package `pkg/k18`, `mem/check10.sh` -> `mem/check10-1.log`, `mem/oom.py`): a failed
  allocation now says its size and the GPU's free and total memory, and the Python side adds the estimate from the
  Workspace sizes above (about 40 B per stored edge besides the input from 2^26 edges, 60 below). Dev A30 slice
  (5,952 MiB), t10m from the host: "out of GPU memory: 1502 MiB more needed, 1360 MiB free of 5952; a call takes
  about 40 B per stored edge besides its input, here 9.3 GiB: a larger GPU, or eca_leiden.leiden on the CPU" (the
  L40S measured 8.9 GiB); the next call in the same process runs. "more needed" then became "asked for": it is the one
  allocation that failed, not the call's total. Whole suite 33 passed, deterministic labels identical.

## 66. OMP_PROC_BIND: importing eca_leiden left the process on one CPU (reported by the eca-harmony session 12-07; `pkg/k20`)

- With `OMP_PROC_BIND=close` (or true / spread), libgomp, loaded with `_core`, binds the loading thread (Python's
  main thread) to its first place, one CPU. Science image 20261206-1, 0.2.1: `os.sched_getaffinity(0)` 16 before
  `import eca_leiden`, 1 after (16 and 16 with `OMP_PROC_BIND=false`; `import numpy` alone kept 16 there). `leiden`
  takes `num_threads` from the caller, but `leiden_many` shares out `os.sched_getaffinity(0)`, our pinning compares
  the mask with the thread count, and every thread the process starts later inherits the one-CPU mask.
- Fix (`eca_leiden/__init__.py`, as eca-harmony's): the mask is read before `from . import _core` and set back
  after. `pkg/k20` (k19 + this): 16 and 16 with `close`. Test: a subprocess with `OMP_PROC_BIND=close` sees the same
  mask before and after the import. Not fixable here: an OpenMP library loaded before us (a numpy on an OpenMP
  OpenBLAS) has already narrowed the mask; README says to leave `OMP_PROC_BIND` unset there. ECA-RSI does not set it.

## 67. Scale: the 95.6 million cell graph, device memory by buffer, and a hang in the CPU's deterministic moves (`runs/eca-leiden-scale-20261206`: `graphs-fuzzy.sbatch` -> `graphs-fuzzy-55062266.log`; `tall_run.py`, `tall-run.sbatch` -> `tall-run-55077266.log`, `mem-55077266.csv`; `mem_trace.py`, `mem-trace.sbatch` -> `mem-trace-55087569.log` (package `pkg/k21`); `pkg/k20t/rep/*.log`, `stress_det.py`, `stress-det.sh` -> `stress-det-1.log`; fix `pkg/k22`)

- The graph (`data/tall.npz`): all Tahoe-100M cells, 95,624,334 vertices, 2,415,262,794 stored edges (above 2^31);
  kNN on an H100 (IVF-Flat, recall 0.9890 on 20,000 cells, 1,271 s), fuzzy_graph on the CPU (103 s, 58 GB).
- H100 80 GB, 0.2.2 + scale work (`pkg/k20`), the input as a host (indptr, indices, data) tuple, r 1: both GPU modes
  ran out of memory ("12788 MiB asked for, 4807 MiB free of 80994"; nvidia-smi peak 80,582 MiB). The CPU on the
  job's 16 cores (the same node): deterministic 414.9 s, 47 communities, Q 0.966925; fast 229.2 s,
  48 communities, Q 0.966962; process peak 100.6 GB. rapids-singlecell cannot take the graph at all (CuPy's sparse
  matrices hold 32-bit indices).
- Where the device memory goes (`ECA_LEIDEN_VERBOSE=2`, new: every buffer's growth with its source line and the
  running total; `pkg/k21`). t50m (50.1 M vertices, 1.259 G edges), fast mode, 58.6 GB in all at its peak:

  | buffers | t50m | tall |
  |---|---|---|
  | input (int64 ptr, int32 idx, float32 w) | 10.0 GB | 19.2 GB |
  | per vertex (174 B: 26 arrays) | 8.4 GB | 15.9 GB |
  | level 1, sized at its upper bound m (12 B per edge: int32 idx + int64 w) | 14.4 GB (1.062 G edges used, 84 %) | 27.6 GB (2.076 G used, 86 %) |
  | level 2, upper bound | 12.2 GB (822 M used) | 19.2 GB, exact sizes: it did not fit at its bound |
  | long rows' tables (2 slots of 12 B per upper-bound edge, every long row at once) | 13.4 GB at level 2 (1.17 G slots) | 5.9 GB at level 1, then out of memory |

  The deterministic mode adds 48 B per vertex (61.1 GB for t50m). Level 2's tables are sized for level 3's long rows
  by their upper bounds (2 x 1.4 K edges each on average) while those rows hold 480 edges each; the moves at level 3
  use 2 slots per edge of their actual rows.
- CPU suite hang (`pkg/k20`, 13:35): pytest sat for 3 hours at 6 s of CPU, four threads of one OpenMP team waiting on
  one futex (the main thread and three workers: a team barrier). Rerun: 17 passed in 4 s, then 40 runs in a row all
  passed. Cause, by reading `move_colours`: each sweep every thread sums naff (the vertices to revisit) and takes the
  one-thread branch below SMALL_SWEEP; the comment said naff is not written between the last barrier and the sum, but
  in the one-thread branch the thread that enters the single starts writing naff at once, while a slower thread may
  still be summing: it can see another total, take the other branch, and the team's barriers no longer match. Fix
  (`src/leiden.cpp`): a barrier after the sum. Only the CPU's deterministic mode on 2+ threads (ECA-RSI runs the fast
  mode); since 0.1.0. Not reproduced on purpose: `stress_det.py` (6 processes x 4 threads on a 4-CPU dev slice,
  150 s each) made only about 90 calls per build, all with the labels of one thread, k20 and k22 alike.

## 68. Scale: device memory, step 2: long-row tables in batches and capped, no kept level-0 arrays, the input off the GPU above level 0 (`runs/eca-leiden-scale-20261206`: `mem/check12.sh` -> `mem/check12-55090021.log`, `mem/trace-k24-55090021.log` (package `pkg/k24`), `mem/check12-55100515.log`, `mem/trace-k27-55100515.log` (`pkg/k27`); `ab-gpu.sbatch` -> `ab-gpu-55094152.jsonl` (L40S, k20 against k26); `cpu-tall-det.sbatch` -> `cpu-tall-det-55093777.log`, `data/tall-cpu-det.npy`)

Section 67's sizes are thousands of MiB as the trace prints them (its 58.6 GB = 58,787 MiB = 57.4 GiB); here
everything is in MiB or GiB (2^30 B). An 80 GB H100 has 80,994 MiB = 79.1 GiB.

- What changed, in the order of the packages (each holds the ones before):
  - k23, long rows' tables in batches: the rows whose tables start within `tbatch` slots of the batch's first table
    are paired, cleared and filled together; `tbatch` = the larger of `ELG_AGG_SLOTS` (default 2^27 slots, 1.5 GiB)
    and the largest table; the buffer holds `tbatch` plus the largest table, not every long row's table at once. The
    exact-size pass counts per batch and fills again per batch. The move tables of the next level are sized from
    the rows the aggregation wrote (2 slots per edge), not from the rows' upper bounds (t50m level 2: 13.4 GB for
    1.17 G slots before).
  - k24, no kept level-0 arrays: the vertex weights of level 0 (`kf0`, 8 B per vertex) are summed again from the
    input at each iteration's start, and level 0's degree bins (`l0`) are built again each level 0 (both cost a
    kernel). 174 -> 154 B per vertex. And the input off the GPU: with a host input, after each iteration's level 0
    the input's indices and weights are freed and copied in again before the next iteration and before the
    connected pieces. Not up front: a call that runs out of memory is run again from the start with the input
    released (verbose: "again with the input off the GPU above level 0"); the Workspace remembers the edge count
    that needed it and releases from the start for that size or more. `ELG_RELEASE_INPUT=1` forces it, `=0` stops
    it. A device input (CuPy) is never released.
  - k25: the copy back frees both levels' aggregate buffers first (k24's reload failed for that, below).
  - k26: a long row's table holds at most 2 x the new vertex count slots (a row's distinct keys are new vertices),
    not 2 x its upper-bound edge count.
  - k27, exact sizes when the next level would not fit: a level's aggregate is written at its upper bound unless that
    bound, plus what the next level must add to the other buffer for its own bound, plus 256 MiB, is more than the
    free memory and the two buffers' capacity together; then both passes count first. Before, only this level's
    bound was checked, so level 1 took 27,638 MiB at its bound and left level 2 short.
- t50m on the H100 (k21 against k24, peak of all buffers): fast 58,787 -> 46,712 MiB, deterministic
  61,111 -> 49,060 MiB; 6.79 -> 6.59 s and 7.09 -> 7.11 s a call (k24: 48 communities in both modes).
- tall on the H100, k24 (`mem/trace-k24-55090021.log`), fast mode: input 19,156 MiB; per-vertex arrays, level 0's
  move tables and scratch to 33,453 MiB; level 0's aggregate at its bound (9,213 + 18,426 MiB; 2,075,644,042 of
  2,415,262,794 edges used); level 1's aggregate, already at its exact size (about 1.68 G edges: 6,393 + 12,786 MiB),
  asked for 12,786 MiB with 11,051 MiB free. Run again with the input released after level 0: level 1's aggregate fit
  at its bound (7,918 + 15,836 MiB); level 2's tables took 2,464 + 4,928 MiB, 646 M slots (a batch of 323 M plus the
  largest table, 323 M slots for one row of 161 M upper-bound edges) while level 2 makes 1,493,807 new vertices
  (k26's cap: 3.0 M slots a table); iteration 0's 11 levels ran (4.1 s by the levels' own timers); copying the input
  back then asked for 9,213 MiB with 6,259 MiB free: both aggregate buffers (27,639 + 23,754 MiB) were still held
  (k25).
- L40S, k20 against k26 (same job; fast s, deterministic s, Workspace MiB fast/deterministic; deterministic labels
  equal on all 7 graphs): heart360 0.026 0.072 484/508 -> 0.026 0.072 474/498; t1m 0.058 0.105 1,450/1,520 ->
  0.058 0.105 1,426/1,496; snap-lj 0.238 1.472 2,376/2,568 -> 0.237 1.455 2,298/2,490; t5m 0.317 0.481
  4,306/4,548 -> 0.314 0.482 4,186/4,432; snap-orkut 0.646 5.195 8,236/8,382 -> 0.649 5.201 6,552/6,694; t10m 0.865
  1.198 8,944/9,428 -> 0.872 1.198 8,258/8,742. The times are the same to noise; Orkut's long rows saved the most.
- Checks of k24 on the H100: GPU suite 34 passed; deterministic labels equal to lean-0's on heart360, t1m and
  snap-lj with the lean path forced and 4,096-slot batches (many batches), also with exact sizes, with the input
  released from the start, and by default.
- k27 on an L40S (46,068 MiB; `mem/check13.sh` -> `mem/check13-55137505.log`, `mem/trace13-k27-55137505.log`,
  `mem-55137505.csv`): GPU suite 34 passed; deterministic labels equal to lean-0's in all four variants (as k24's
  above). t20m (fast / deterministic): 3.32 / 3.86 s, peak of all buffers 19,070 / 20,000 MiB. t50m now fits an
  L40S without releasing the input: 11.71 / 13.84 s, 47 / 48 communities, peak 44,470 / 44,100 MiB (nvidia-smi
  44,927 MiB); level 0's and level 1's aggregates were written at their exact sizes (fast: 4,051 + 8,103 MiB for
  1,062,183,329 edges where the bound is 14,409 MiB); later levels fit in those two buffers. Before k23 t50m needed 58,787 MiB.
- k27 on the H100 (`mem/check12-55100515.log`, `mem/trace-k27-55100515.log`, `mem-55100515.csv`; 5 min 25 s):
  GPU suite 34 passed; deterministic labels equal to lean-0's in all four variants. t50m 6.63 / 6.82 s (fast /
  deterministic), peak 46,705 / 49,060 MiB (memory to spare: at the bounds). **tall runs on one H100**: on a new
  Workspace both modes first ran out with the input kept (fast: level 0 and 1 at exact sizes, 78,877 MiB, then level
  3's move tables asked for 2,456 MiB with 2,261 free; deterministic, 48 B more a vertex: level 1's exact aggregate
  asked for 12,824 MiB with 10,491 free) and went again with the input released: fast 23.86 s, deterministic 24.94 s,
  47 communities. `tall_run.py` on one Workspace (the calls after the first release from the start): fast 24.44 s
  and 19.94 s (48 and 49 communities, Q 0.966943 and 0.966939), deterministic 19.26 s and 20.92 s (47 communities,
  Q 0.9669253722370597); **the GPU's deterministic labels equal the CPU's** (`data/tall-cpu-det.npy`), 20 to 25 x
  faster than the CPU's 415 to 483 s. nvidia-smi peak 79,454 MiB. The first attempt costs 4 to 5 s; copying the
  input back (2 x 9,213 MiB before iterations 1 and 2 and the connected pieces) is in every released call.
- After this (k28): the edge count that needed the release is kept per GPU in the process, not per Workspace (a call
  without a Workspace makes a new one and paid the first attempt every time); the out-of-memory message says about
  30 B per stored edge besides the input for lean sizes (t50m at its bounds 36,717 MiB besides the input = 30.6 B,
  on the L40S under pressure 28.7 B), not 40.
- k28 and k29 on a dev A30 MIG slice (1g.6gb: 5,952 MiB; `mem/check14.sh` -> `mem/check14-k28.log`,
  `mem/check14-k29.log`; `mem/retry_once.py`, `mem/retry-once.sh` -> `mem/retry-once-k28.log`, `mem/retry-v2-k28.log`;
  science image 20261208-2 from k29 on, 20261204-3 is gone): GPU suite 34 passed and deterministic labels equal to
  lean-0's in all four variants, both builds. Retry once: t5m (5.0 M vertices, 124 M edges), deterministic, 3 calls
  in one process without a Workspace, after CuPy took part of the slice. k28: 1,500 MiB taken: 7.85 s (out of
  memory at level 2, again released), then 5.34 and 5.33 s (released from the start), 47 communities each; 2,000 and
  2,500 MiB: every call failed, also released (2,000: level 1 written at its bound, 361 + 723 MiB where 218 + 436
  were used, then level 2's aggregation tables, 286 + 573 MiB in one batch, did not fit; the rule for exact sizes
  does not count the next level's tables). k29: with the input released, every level is written at its exact size and
  the aggregation tables come in batches of a 16th of `ELG_AGG_SLOTS`: 1,500 / 2,000 / 2,500 MiB taken all run, the
  first call 8.0-8.3 s, the next two 5.6-5.7 s; 3,000 MiB still fails at level 0's aggregate (723 MiB asked, 466
  free), where the input must be on the GPU.
- The CPU's labels of tall for the CPU = GPU check (k22's core, 32 threads, AMD EPYC 7502): deterministic 482.8 s,
  47 communities, Q 0.9669253722370597 (the same Q as section 67's two runs on 16 threads), process peak 107 GiB.

## 69. Scale: a call larger than the GPU, its input and aggregate graphs read in host memory (`runs/eca-leiden-scale-20261206`: `spill/p2p_bw.cu`, `spill/p2p.sbatch` -> `spill/p2p-55185056.log`; `mem/check14.sh` -> `mem/check14-k30.log`, `mem/check14-k31.log`; packages `pkg/k30`, `pkg/k31`)

The multi-GPU single call of the plan splits level 0 over the GPUs and exchanges each sweep's moves; its first value
is room (section 65: rsc #893's split is slower than one GPU). Before building it: what room costs when the call stays
on one GPU and its largest buffers, which are read as rows, live elsewhere.

- Read bandwidth from a kernel on GPU 0 (uint4 grid-stride loads over 4 GiB, 2 x L40S of one node, PCIe 4.0 x16,
  the pair SYS: across the two sockets; peer access available): its own memory 739.1 GB/s, the other GPU's 20.6 GB/s,
  pinned mapped host memory 24.9 GB/s (cudaHostAlloc, and malloc + cudaHostRegister alike; registering 4 GiB took
  146 ms); copies host -> GPU 24.9 GB/s from registered memory, 10.3 GB/s from pageable memory. On the L40S the host
  is the better place, and the copies back of a released input ran at the pageable rate. (H100 NVLink: not measured
  yet, the H100s are booked.)
- k30: a host input is registered (pinned) for the call when it is released (copies at the bus's speed). A third
  tier: when the call with the input released still runs out, the input stays on the host and level 0 reads it there
  (mapped); the GPU's copy and the aggregate buffers are freed first. The tier reached is kept per GPU per process like
  the release (section 68). `ELG_RELEASE_INPUT=2` starts there. If the input cannot be registered (a read-only memory
  map), the call stays at the release tier.
- k31: in that tier the aggregate graphs' idx and w go to pinned mapped host memory when `cudaMalloc` fails
  (`ELG_SPILL=1`: always, for tests); host buffers are freed at the call's end so the next call does not inherit them.
  Every per-vertex array (read at random) stays on the GPU.
- Dev A30 MIG slice (5,952 MiB): GPU suite 34 passed and deterministic labels equal to lean-0's on heart360, t1m and
  snap-lj in six variants (k31: batches, exact, released, mapped input, mapped input with every aggregate on the host,
  default). t5m deterministic, 3 calls in one process without a Workspace, after CuPy took part of the slice:

  | taken (free) | k29 | k30 | k31 first / next two calls |
  |---|---|---|---|
  | 2,500 MiB (3,358) | 8.0 / 5.6 s | 7.62 / 5.46 s | - |
  | 3,000 MiB (2,858) | level 0 out of memory | level 1 out of memory | 9.75 / 7.2 s |
  | 3,500 MiB (2,358) | - | out of memory | 10.59 / 8.1 s |
  | 4,000 MiB (1,858) | - | out of memory | 8.82 / 8.7 s |

  47 communities in every run. With 1.86 GB free, t5m (4.2 GB on the GPU otherwise) runs 1.6 x slower than with
  room (5.4 s).

- Tall (95.6 M vertices, 2.415 G stored edges) on one L40S (46,068 MiB), k31 (`tall-l40s.sbatch` ->
  `tall-l40s-55193825.log`): level 0 went out twice (15,826 MiB asked for, 3.4 GB free), then ran with the input read
  on the host (23.2 s); level 1 put its output (1.67 G edges, 6,387 + 12,775 MiB) on the host (10.1 s); level 2 went
  out at its tables (4,907 MiB asked for, 3,472 free), and the deterministic call after it at once (178 MiB free).
  The cause: the aggregate buffer level 2 writes to still held level 1's input (2.07 G edges, 23.7 GB, spent since
  level 1), and the exact output is sized only after the tables.
- k32: released, that buffer gives its memory back before the tables are made; the output is then allocated at its
  exact size (on the host if the GPU has no room). Dev: GPU suite 37 passed (with the three tiers forced in
  `test_memory_tiers_same_labels`, each in its own process), deterministic labels as before in the six variants; t5m
  with 3,000 MiB taken 9.21 / 6.67 / 6.66 s, with 4,000 MiB taken 9.44 / 9.27 / 9.24 s (k31 8.8 / 8.7: the buffers
  allocated again at every level).
- Tall on one L40S with k32 (`tall-l40s-55209467.log`, `mem-55209467.csv`; job 10 min 57 s, host peak 47.2 GiB,
  GPU peak 44,643 MiB):

  | call | s | communities | Q |
  |---|---|---|---|
  | fast 1 (the two failed tries included) | 136.7 | 48 | 0.9668406 |
  | fast 2 | 130.95 | 48 | 0.9669354 |
  | det 1 / 2 | 133.98 / 133.36 | 47 | 0.9669253722370597 |

  The deterministic labels equal the CPU's (`data/tall-cpu-det.npy`: 414.9 s on 16 cores, 482.8 s on 32). The H100
  80 GB ran the same calls in 19-24 s with everything on the GPU (section 68): here each iteration's level 0 takes
  23.5 s (aggregation 17 s, its output written to host memory), level 1 8-13 s, level 2 5 s, and a fast call makes
  three iterations. Where those seconds go (reads of the input over the bus, writes of the aggregates, the buffers
  allocated again) is not measured yet; the per-vertex arrays sized at 95.6 M stay on the GPU at every level.

## 70. A C interface without Python: libeca_leiden.so (asked by the eca-olap session 12-08 for its Rust service; `runs/eca-leiden-scale-20261206/capi`: `build.sh`, `test.sh`, `xbuild.py`, `xbuild.sh`)

- `eca_leiden/eca_leiden.h` and `src/capi.cpp`: `eca_leiden_abi` (1), `eca_leiden_version`, `eca_leiden_init`,
  `eca_leiden_run` (float32 CSR, resolution, n_iterations <= 0 for default_iterations, seed, threads, deterministic;
  the package's other defaults) and `eca_leiden_quality` (labels numbered by rank as `eca_leiden.quality` does). The
  input check of `_graph` runs inside every call (plus ptr[0] = 0 and ptr non-decreasing, which the package gets from
  scipy); rows not strictly increasing are an error here (the package sorts and sums them). Exceptions become return
  code 2 with the message.
- setup.py builds it next to `_core` from the same six objects of leiden.cpp and dispatch.cpp, libstdc++ and libgcc
  linked in, only `eca_leiden_*` exported (`src/capi.map`: without it, nine std::vector instantiations were exported
  as weak symbols); auditwheel bundles libgomp and sets RPATH `$ORIGIN/../eca_leiden.libs`. NEEDED: libm, libgomp,
  libpthread, libc, ld-linux.
- Dev (EPYC 8224P), a cp312 manylinux_2_28 wheel of the worktree (`0.2.1+ga2d31ad.dirty`): `tests/test_capi.py` (via
  ctypes: deterministic labels at 1 and 4 threads and fast-mode labels at 1 thread equal to the package's for
  resolutions 0.5, 1, 5 and two seeds; quality equal bit for bit with labels renamed; each check's message) and the
  CPU suite, 22 passed. Each of the six builds forced (`ECA_LEIDEN_ARCH`, a process each) gives through the C
  library, at 1 and 4 threads, the package's znver4 deterministic labels on a 20,000-vertex kNN graph at r 0.5 and 2:
  24 of 24 equal.

## 71. Where a memory tier's seconds go, and the H100's peer link (`runs/eca-leiden-scale-20261206/spill`: `modes.py`, `modes.sh` -> `modes-k32.log`; `p2p_bw2.cu`, `p2p-h100.sbatch` -> `p2p-h100-55211890.log`)

- t5m, deterministic, 0.3.0's GPU code (k32), on a whole A30 of the dev node (24,576 MiB); three calls with one
  Workspace, the tier forced by environment, `ECA_LEIDEN_VERBOSE=1`. The labels of all four tiers are the same.

  | tier | s (3 calls) | x |
  |---|---|---|
  | all on the GPU (`ELG_RELEASE_INPUT=0`) | 4.93 / 4.90 / 4.89 | 1 |
  | input released above level 0 (=1; aggregates of exact size, long-row batches /16) | 5.45 / 5.39 / 5.37 | 1.10 |
  | input read in host memory (=2) | 6.26 / 6.16 / 6.10 | 1.25 |
  | and every aggregate in host memory (=2, `ELG_SPILL=1`) | 12.77 / 12.69 / 12.70 | 2.6 |

  Released input: the aggregation of levels >= 1 counts then writes (iteration 0's level 1 aggregate 0.078 -> 0.140
  s). Input on the host: level 0's aggregation reads it over the bus (0.23 -> 0.49 s per iteration); level 0's moves
  are not slower (0.79 -> 0.78 s). Aggregates on the host: written over the bus (iteration 0's level 0 aggregate 0.49
  -> 1.41 s) and read by the levels above (level 1 move 0.62 -> 0.81 s, aggregate 0.14 -> 0.82 s). So the aggregates
  in host memory cost most, the input there little.
- The link to the other GPU, two H100 SXM5 80 GB (sh04-01n05, NV6 between them, PCIe gen 5 x16), `p2p_bw2.cu` (the
  probe of section 69 plus streaming writes and the native-atomics attribute), GB/s:

  | memory | read | write |
  |---|---|---|
  | own | 3,186.6 | 3,062.1 |
  | the other GPU's (peer access) | 125.5 | 124.4 |
  | mapped host memory (cudaHostAlloc) | 39.3 | 52.6 |

  Native peer atomics both ways. cudaHostRegister of 4 GiB took 163 ms (then 39.4 read); copies host -> GPU 55.3
  GB/s registered, 12.3 pageable. On the H100 node the other GPU is 3.2 x the host for reads and can hold the
  aggregation tables (atomics); on the L40S node (SYS, section 69) the host was faster (24.9 against 20.6 GB/s).
  Next: on NVLink, aggregates that do not fit go to another GPU's memory before the host's.

## 72. The input and the aggregate graphs on another GPU (`runs/eca-leiden-scale-20261206/spill`: `peer.py`, `peer-h100.sbatch` -> `peer-h100-55255093.log` (package `pkg/k33`), `peer2-h100.sbatch` -> `peer2-h100-55258789.log` (`pkg/k34`), `peer-mem-*.csv`)

- When a call's own GPU has no room for a buffer read as rows (an aggregate graph's idx and w; section 69), it goes
  to another GPU's memory (cudaMalloc there, peer access from the computing GPU) before pinned host memory; in mode 2
  the host input's idx and w are copied there too, instead of being read in host memory. Peer buffers, like host
  ones, are freed at the end of the call. Interface: `gpu.leiden(..., devices=[0, 1])`, the first GPU computes
  (`elg_work_peers`); a CuPy input never leaves its GPU, so more than one device is an error there.
- Two H100 SXM5 80 GB with NV6 (sh04-01n07), deterministic, r 1, one Workspace; mode 2 forced
  (`ELG_RELEASE_INPUT=2 ELG_SPILL=1`: every aggregate away from GPU 0) against a call that fits:

  | graph | on GPU 0 | input on the host, aggregates on the host | input on the host, aggregates on GPU 1 (k33) | input and aggregates on GPU 1 (k34) |
  |---|---|---|---|---|
  | t5m (calls 2, 3) | 0.64 / 0.64 s (no tier) | 4.61 / 4.61 | 2.07 / 1.99 | 1.05 / 1.03 |
  | tall (call 2) | 17.11 s (input released above level 0) | 159.94 | 74.9 | 22.66 |

  Labels: every column equal; tall's equal to the CPU's (`data/tall-cpu-det.npy`). Tall with all on GPU 0 and no
  tier (`ELG_RELEASE_INPUT=0`) runs out (12,824 MiB asked for, 10,488 free). Tall, k34, aggregates and input on GPU
  1: GPU 0 peaks at 28.2 GB, GPU 1 at 62.0 GB; move 6.3 s, refinement 5.1, aggregation 7.4 (3 iterations). With
  the input on the host (k33) each iteration's level 0 took 18 s (aggregation 12 s reading it at 39 GB/s); with
  the aggregates on the host, level 1 took 10.8 s (1.5 on GPU 1).
- So, on NVLink, a call that does not fit one GPU runs at 1.3 x the time of one that just fits, against 9.3 x with
  host memory, and one GPU's capacity is no longer the limit for the edges (the per-vertex arrays and the tables stay
  on the computing GPU: 28 GB for 95.6 M vertices).
- Tests: `tests/test_gpu_tiers.py` (the tiers forced, now with `devices=[0, 1]`: the input and every aggregate on
  GPU 1, the CPU's labels, the caller's current GPU back), each case in a process of its own. Sherlock's gpu
  partition sets its GPUs to exclusive-process mode: a test process holding GPU 0 (test_gpu.py's checks) makes
  every child process fail (first run 55287269: 4 failed, "busy or unavailable"), so the module creates no CUDA
  context itself and skips in that case; it runs in a pytest process of its own. A busy GPU was reported as "this
  build has no code for it" (cudaFuncGetAttributes' error taken for a missing image): now its own message.
- Package `pkg/k36` (`spill/suite-2gpu.sbatch` -> `suite-2gpu-55324284.log`, `spill/suite-dev.sh`): two L40S
  (exclusive-process), the suite 35 passed (C interface and the tier module skipped), then `test_gpu_tiers.py` alone
  5 passed; dev A30 (default mode), the suite 38 passed (C interface and the two-GPU case skipped).
