# eca-leiden

Leiden clustering (Traag, Waltman & van Eck 2019) of a weighted graph for modularity with a resolution parameter,
the objective scanpy's `sc.tl.leiden(flavor="igraph")` optimises, written in C++ and multithreaded. Two modes: the
default is the fastest; `deterministic=True` gives labels that depend on the seed only, not on the number of threads,
on which thread runs first, or on the CPU.

It was written for ECA-RSI, which clusters the same kNN graph many times (QC, annotation, integration, doublet
searches over many resolutions).

## Install

```bash
pip install eca-leiden -f https://github.com/chansigit/eca-leiden/releases/expanded_assets/v0.1.0
```

The release has wheels for Linux on x86-64 with glibc 2.28 or newer (RHEL 8, Ubuntu 20.04 and later), CPython 3.9
to 3.13. Elsewhere build from source (below).

## Use

```python
import eca_leiden

labels = eca_leiden.leiden(
    adata.obsp["connectivities"],   # symmetric, non-negative, scipy sparse
    resolution=1.0,
    seed=0,
    num_threads=8,                  # required
    deterministic=False,            # True: same seed, same labels on any thread count and CPU
)                                   # int32, 0 = the largest community
eca_leiden.quality(adata.obsp["connectivities"], labels, resolution=1.0)   # igraph's modularity(resolution=)
```

`eca_leiden.build()` names the compiled version in use (below). `n_iterations` (full Leiden runs, each starting from the previous result, igraph's `n_iterations`) defaults to 2
below resolution 1 and 3 from resolution 1 on (`default_iterations`). `randomness` is igraph's `beta` (0.01).
`tolerance` (1e-4, modularity units, divided by `tolerance_drop` at each further level) and `max_sweeps` (6 on the input graph;
20 on the aggregate graphs) bound each level's local moving.

Calls in a row on one graph (a search over resolutions) can share a work area, so that each call after the first
finds its arrays already in memory instead of taking new memory and giving it back:

```python
ws = eca_leiden.Workspace()     # holds about the largest call's memory until deleted; one call at a time
for r in (0.5, 1.0, 2.0):
    labels = eca_leiden.leiden(adata.obsp["connectivities"], r, num_threads=8, workspace=ws)
```

The labels are the same with or without it. `leiden_many` uses one per group of threads by itself.

## The algorithm

Original Leiden as igraph runs it: local moving, refinement (only well-connected vertices move, into a part chosen
at random with weight exp(gain / randomness)), aggregation of the refined partition with the aggregate graph
starting from the unrefined one, igraph's stopping rule, `n_iterations` runs. The data layout (CSR, one dense
scratch array per thread instead of hash maps, only affected vertices revisited) follows GVE-Leiden (Sahu 2023);
the code is our own.

Every weight is a 64-bit integer: the input's float or double weights times a power of two that keeps the total just
below 2^61, the fraction cut off. Integer sums do not depend on the order of the additions, so vector instructions,
threads and CPUs all give the same sums.

## Two modes

**Fast (default).** All threads move vertices at once, each vertex as soon as it has decided, community totals
changed by atomic integer additions; refinement runs over all vertices at once (a vertex leaves its singleton part
only if nobody has joined it, and joins a part only if that part's founding vertex is still in it, so every part
stays connected). Vertices go to the threads in blocks of 256 consecutive ids, the blocks in an order drawn from the
seed, new every sweep. With one thread the labels depend on the seed only; with several they can differ from run
to run, with the same quality (below).

**Deterministic (`deterministic=True`).** Three things make threaded results differ from run to run; each has a
rule:

- **Who goes first.** Local moving runs colour by colour (a greedy colouring in vertex order, no two neighbours
  sharing a colour; the seed draws the order of the colours). Within a colour every vertex first decides where to go from the same state, then all
  move. Graphs under 2,048 vertices move one vertex at a time in a seed-drawn order.
- **Floating-point sums.** Integer weights (above).
- **Random numbers.** Each is computed from (seed, iteration, level, vertex) by a hash, not drawn from a shared
  stream; refinement runs one community per thread with that community's own sequence. `exp` is our own, so libm
  does not decide.

The tests check identical labels at 1-4 threads and on every compiled version the test machine can run; the timing
run checks 1, 2, 4, 8 and 16 threads. Another seed gives another partition of the same quality, as another igraph
seed does. When `num_threads` equals the CPUs the process may run
on, each thread is pinned to one CPU for the call (as eca-umap; `pin_threads=False` turns it off).

## Quality

Modularity with resolution, eca-leiden (default iterations) minus igraph's `community_leiden` with two iterations,
mean of five seeds each, in 1e-4, on six graphs from ECA-RSI runs (9,007 to 122,695 cells). Deterministic mode:

| graph | r 0.1 | 0.3 | 0.5 | 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|---|---|---|
| OSP sample, 9,007 | -1 | -1 | +22 | +20 | +9 | +6 | +11 | +16 |
| lung zoom-in, 17,756 | -2 | -19 | +12 | +20 | +16 | +16 | +26 | +24 |
| PBMC68k T cells, 57,592 | -10 | +9 | +120 | +20 | +46 | +32 | +41 | +24 |
| lung cross-sample, 58,712 | +2 | -1 | +1 | +3 | +14 | +17 | +12 | +21 |
| PBMC68k cross-sample, 67,573 | +4 | +22 | +13 | +5 | +41 | +39 | +39 | +34 |
| lymph node cross-sample, 122,695 | -5 | -6 | +4 | +24 | +32 | +36 | +37 | +24 |

Fast mode, four threads:

| graph | r 0.1 | 0.3 | 0.5 | 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|---|---|---|
| OSP sample, 9,007 | +0 | +1 | +19 | +20 | +9 | +7 | +8 | +11 |
| lung zoom-in, 17,756 | -0 | -2 | +14 | +12 | +24 | +15 | +25 | +21 |
| PBMC68k T cells, 57,592 | +9 | +29 | +121 | +20 | +30 | +34 | +43 | +20 |
| lung cross-sample, 58,712 | +3 | -2 | +3 | +4 | +18 | +14 | +15 | +15 |
| PBMC68k cross-sample, 67,573 | +2 | +29 | +15 | +14 | +43 | +38 | +42 | +30 |
| lymph node cross-sample, 122,695 | -1 | -10 | -15 | +30 | +37 | +32 | +38 | +21 |

Over the 48 cells: deterministic +18.1 on average, 40 above igraph's mean, 2 below igraph's lowest seed; fast on one
thread +19.0, 41, 0; fast on four +18.8, 42, 1.

Below resolution 1 the differences are within igraph's own seed-to-seed spread (one seed landing in a poorer local
optimum moves a mean of five by 10-60 there, for either program; lung zoom-in at r 0.3 over 20 seeds: igraph 0.90874,
eca-leiden 0.90799, standard deviation 16-18 for both). Details and every other experiment:
[docs/experiments.md](docs/experiments.md).

## Speed

Seconds per call on one 16-CPU allocation (Intel Xeon Gold 5118, 2.3 GHz; its 16 CPUs are 12 on one socket and 4 on
the other, and 4 CPUs here span both), all columns in the same job: eca-leiden as a pool task runs it (the process's
CPU set is the T CPUs, so the threads are pinned), best of 3, the whole call including the input check, in both modes
and as it was before them (0.1.0 at 9e779b9, deterministic); igraph's `community_leiden` called directly (two
iterations, mean of seeds 0-2); scanpy's `sc.tl.leiden(flavor="igraph", n_iterations=2)`; GVE-Leiden as published
(one iteration; threads race, so its result changes from run to run), best of 3.

| graph, r | fast 1 / 4 / 16 threads | deterministic 1 / 4 / 16 | before (9e779b9) 1 / 4 / 16 | igraph | scanpy | GVE-Leiden 1 / 4 / 16 |
|---|---|---|---|---|---|---|
| OSP sample (9,007), 0.5 | 0.043 / 0.032 / 0.019 | 0.040 / 0.038 / 0.041 | 0.054 / 0.050 / 0.044 | 0.098 |  |  |
| OSP sample, 2 | 0.049 / 0.042 / 0.028 | 0.050 / 0.050 / 0.051 | 0.073 / 0.053 / 0.054 | 0.108 |  |  |
| lung zoom-in (17,756), 0.5 | 0.083 / 0.047 / 0.026 | 0.063 / 0.057 / 0.050 | 0.092 / 0.066 / 0.052 | 0.174 |  |  |
| lung zoom-in, 2 | 0.073 / 0.057 / 0.033 | 0.080 / 0.054 / 0.061 | 0.120 / 0.067 / 0.059 | 0.169 |  |  |
| PBMC68k T cells (57,592), 0.5 | 0.273 / 0.116 / 0.069 | 0.335 / 0.184 / 0.191 | 0.485 / 0.198 / 0.200 | 1.358 |  |  |
| PBMC68k T cells, 2 | 0.401 / 0.163 / 0.100 | 0.457 / 0.231 / 0.239 | 0.650 / 0.275 / 0.248 | 1.566 |  |  |
| lung cross-sample (58,712), 0.5 | 0.205 / 0.085 / 0.057 | 0.238 / 0.114 / 0.111 | 0.345 / 0.133 / 0.114 | 0.893 |  |  |
| lung cross-sample, 2 | 0.269 / 0.116 / 0.068 | 0.308 / 0.151 / 0.133 | 0.444 / 0.176 / 0.127 | 0.870 |  |  |
| PBMC68k cross-sample (67,573), 0.5 | 0.322 / 0.136 / 0.075 | 0.379 / 0.206 / 0.196 | 0.545 / 0.222 / 0.202 | 1.638 | 4.731 | 0.425 / 0.158 / 0.133 |
| PBMC68k cross-sample, 2 | 0.506 / 0.241 / 0.103 | 0.542 / 0.341 / 0.241 | 0.754 / 0.286 / 0.233 | 1.957 | 4.962 | 0.452 / 0.173 / 0.131 |
| lymph node cross-sample (122,695), 0.5 | 0.615 / 0.225 / 0.112 | 0.793 / 0.315 / 0.263 | 1.052 / 0.374 / 0.281 | 3.702 | 8.843 | 0.805 / 0.266 / 0.157 |
| lymph node cross-sample, 2 | 0.825 / 0.326 / 0.156 | 1.016 / 0.394 / 0.311 | 1.402 / 0.479 / 0.301 | 3.862 | 9.231 | 0.837 / 0.277 / 0.168 |
| parse-5M heart (360,570), 0.5 | 2.618 / 0.912 / 0.403 | 3.315 / 1.273 / 1.006 | 4.291 / 1.559 / 1.227 | 17.303 | 35.431 | 2.225 / 0.763 / 0.407 |
| parse-5M heart, 2 | 3.443 / 1.144 / 0.532 | 4.311 / 1.633 / 1.079 | 5.639 / 1.890 / 1.107 | 18.410 | 38.031 | 2.342 / 0.796 / 0.397 |

On 16 threads the fast mode takes 33-54 % of the time it took before on the five graphs of 57,592 cells and more; it is faster than GVE
on PBMC68k and the lymph node (0.075 against 0.133 s on PBMC68k r 0.5), level with it on the heart at r 0.5 and
slower at r 2 (0.532 against 0.397 s), where it runs three iterations and GVE one. GVE's modularity is lower
(PBMC68k r 0.5 0.846-0.849 against 0.854 for the fast mode on 16 threads and 0.853 for igraph; heart r 2
0.735-0.741 against 0.762 and 0.759). On one thread the fast mode takes 15-31 % of igraph's time on those five
(heart: 2.6 against 17.3 s) and 43-48 % on the two small ones (scanpy's: 7-10 %). The deterministic
mode stops gaining past 4 threads on the large graphs: it colours each aggregate graph on one thread and its threads
meet at a barrier per colour (docs/experiments.md, sections 14-19 and 30). Several resolutions at once: `leiden_many`
(section 10).

## Build and test

```bash
pip install .        # C++17 compiler with OpenMP, Cython >= 3
pytest tests         # the igraph comparisons need python-igraph; they are skipped without it
```

The release wheels come from `tools/build-wheels.sh` (apptainer): `general` builds them in the manylinux_2_28
image for CPython 3.9 to 3.13; `image` builds one CPython 3.12 wheel in python:3.12-trixie for ECA-RSI's compute
image, its version marked with the commit (`0.1.0+g<commit>`).

The C++ core is compiled six times, for x86-64 (any 64-bit x86 CPU), x86-64-v3 (AVX2), AMD Zen 2, x86-64-v4
(AVX-512), Intel Skylake-SP and AMD Zen 4, each with `-O3 -ffp-contract=off` and without `-ffast-math`; the newest
the CPU can run is picked when the module loads (`ECA_LEIDEN_ARCH=<name>` forces one: sse2, avx2, znver2, avx512,
skx, znver4). All six give the same labels in the deterministic mode.

## References

- V. A. Traag, L. Waltman, N. J. van Eck. From Louvain to Leiden: guaranteeing well-connected communities.
  Scientific Reports 9, 5233 (2019).
- S. Sahu. GVE-Leiden: Fast Leiden Algorithm for Community Detection in Shared Memory Setting. arXiv:2312.13936
  (2023).

## License

BSD-3-Clause.
