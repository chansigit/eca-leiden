# eca-leiden

Leiden clustering (Traag, Waltman & van Eck 2019) of a weighted graph for modularity with a resolution parameter,
the objective scanpy's `sc.tl.leiden(flavor="igraph")` optimises, written in C++ and multithreaded, and in CUDA for
NVIDIA GPUs. Two modes: the default is the fastest; `deterministic=True` gives labels that depend on the seed only,
not on the number of threads, on which thread runs first, on the CPU or on the GPU: the CPU and the GPU give the same
labels.

It was written for ECA-RSI, which clusters the same kNN graph many times (QC, annotation, integration, doublet
searches over many resolutions).

## Install

```bash
pip install eca-leiden
```

PyPI has wheels for Linux on x86-64 with glibc 2.28 or newer (RHEL 8, Ubuntu 20.04 and later), CPython 3.9 to
3.13; the GitHub releases carry the same wheels. Elsewhere build from source (below).

The wheels hold the GPU part too: machine code for NVIDIA GPUs of compute capability 7.0 to 9.0 (V100, T4 and the
RTX 20 series, A100 and A30, the RTX 30 series, L40S and the RTX 40 series, H100) and PTX, which newer GPUs compile
on first use. It needs only the NVIDIA driver (one for CUDA 12; tested with 550): the CUDA runtime is linked in, and
CuPy is needed only to pass a matrix that is already on the GPU.

## Use

```python
import eca_leiden

labels = eca_leiden.leiden(
    adata.obsp["connectivities"],   # symmetric, non-negative, scipy sparse
    resolution=1.0,
    seed=0,
    num_threads=8,                  # required
    deterministic=False,            # True: same seed, same labels on any thread count, CPU and GPU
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

On an NVIDIA GPU:

```python
from eca_leiden import gpu

gpu.available()                      # False without a GPU or its driver (the import itself never fails)
labels = gpu.leiden(
    adata.obsp["connectivities"],    # scipy sparse (copied to the GPU), or CuPy sparse already there (not copied)
    resolution=1.0,
    seed=0,
    deterministic=False,             # True: the same labels as eca_leiden.leiden(..., deterministic=True)
)                                    # numpy int32, 0 = the largest community
```

The arguments are `eca_leiden.leiden`'s without `num_threads`, and `gpu.Workspace()` keeps a call's GPU memory for
the next call as `eca_leiden.Workspace` does. It runs on the current CUDA device; graphs up to 2^30 vertices and 2^30
edges.

## The algorithm

Original Leiden as igraph runs it: local moving, refinement (only well-connected vertices move, into a part chosen
at random with weight exp(gain / randomness)), aggregation of the refined partition with the aggregate graph
starting from the unrefined one, igraph's stopping rule, `n_iterations` runs. The data layout (CSR, one dense
scratch array per thread instead of hash maps, only affected vertices revisited) follows GVE-Leiden (Sahu 2023);
the code is our own.

Every weight is a 64-bit integer: the input's float or double weights times a power of two that keeps the total just
below 2^61, the fraction cut off. Integer sums do not depend on the order of the additions, so vector instructions,
threads, CPUs and GPUs all give the same sums.

On the GPU the same steps are spread over warps: a vertex with up to 128 edges is one warp's, the communities of its
neighbours summed in a hash table in shared memory; a vertex with up to 1,024 edges takes a block, a longer one a
block with its table in GPU memory. The sweeps of a level and the refinement's rounds each loop inside one resident
kernel (grid-wide barriers, worklists kept on the GPU), so the host waits once per level; the aggregate graphs and
the final labels are made on the GPU too.

## Two modes

**Fast (default).** All threads move vertices at once, each vertex as soon as it has decided, community totals
changed by atomic integer additions; refinement runs over all vertices at once (a vertex leaves its singleton part
only if nobody has joined it, and joins a part only if that part's founding vertex is still in it, so every part
stays connected). Vertices go to the threads in blocks of 256 consecutive ids, the blocks in an order drawn from the
seed, new every sweep. With one thread the labels depend on the seed only; with several they can differ from run
to run, with the same quality (below). On the GPU, too, every vertex moves as soon as it has decided (a vertex alone
in its community moves into another such community only if that one's label is smaller, so two of them do not swap);
its refinement goes in rounds, each deciding on the state before it. Its labels can differ from run to run, with the
same quality.

**Deterministic (`deterministic=True`).** Three things make threaded results differ from run to run; each has a
rule:

- **Who goes first.** Local moving runs colour by colour (a greedy colouring in vertex order, no two neighbours
  sharing a colour; the seed draws the order of the colours). Within a colour every vertex first decides where to
  go from the same state, then all move; of two equally good communities the one with the smaller id wins.
  Refinement goes in rounds: in each, one of two random halves of the vertices decides on the state before the
  round (a pair choosing each other: the larger vertex joins the smaller; a move counts only if its target stays),
  until two rounds in a row move nothing.
- **Floating-point sums.** Integer weights (above); the power of two comes from an exact bound (the number of edges
  times the largest weight), not from a sum whose last bit depends on the order of the additions.
- **Random numbers.** Each is computed from (seed, iteration, level, round, vertex, part) by a hash, not drawn from a
  shared stream. Refinement picks a part with weight exp(gain / randomness) as the one with the largest gain plus
  Gumbel noise; the logarithm is our own and neither build fuses multiply-adds, so no maths library or compiler
  decides.

The GPU runs these same steps, so it gives the CPU's labels. The tests check identical labels at 1-4 threads, on
every compiled version the test machine can run and, when it has a GPU, on the GPU; the timing run checks 1, 2, 4, 8
and 16 threads. On the seven graphs of the speed tables (r 0.5, 2 and 10, seeds 0 and 1) the GPU's labels equal the
CPU's on a V100, an RTX 2080 Ti, an RTX 3090 and an L40S, and so do all 240 runs of the quality table below
(on the L40S). Another seed gives another partition of the same quality, as another igraph seed does. When
`num_threads` equals the CPUs the process may run on, each thread is pinned to one CPU for the call (as eca-umap;
`pin_threads=False` turns it off).

## Quality

Modularity with resolution, eca-leiden (default iterations) minus igraph's `community_leiden` with two iterations,
mean of five seeds each, in 1e-4, on six graphs from ECA-RSI runs (9,007 to 122,695 cells). Deterministic mode
(CPU and GPU: the same labels):

| graph | r 0.1 | 0.3 | 0.5 | 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|---|---|---|
| OSP sample, 9,007 | -0 | +1 | +20 | +21 | +18 | +7 | +8 | +15 |
| lung zoom-in, 17,756 | -0 | -16 | +7 | +16 | +25 | +16 | +25 | +23 |
| PBMC68k T cells, 57,592 | -7 | +14 | +121 | +13 | +45 | +44 | +42 | +21 |
| lung cross-sample, 58,712 | +0 | -3 | +3 | +1 | +13 | +14 | +15 | +15 |
| PBMC68k cross-sample, 67,573 | +5 | +20 | +12 | +8 | +41 | +39 | +40 | +35 |
| lymph node cross-sample, 122,695 | -2 | -8 | +16 | +23 | +28 | +34 | +31 | +23 |

Fast mode, four threads:

| graph | r 0.1 | 0.3 | 0.5 | 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|---|---|---|
| OSP sample, 9,007 | +0 | +1 | +19 | +20 | +9 | +7 | +8 | +11 |
| lung zoom-in, 17,756 | -0 | -2 | +14 | +12 | +24 | +15 | +25 | +21 |
| PBMC68k T cells, 57,592 | +9 | +29 | +121 | +20 | +30 | +34 | +43 | +20 |
| lung cross-sample, 58,712 | +3 | -2 | +3 | +4 | +18 | +14 | +15 | +15 |
| PBMC68k cross-sample, 67,573 | +2 | +29 | +15 | +14 | +43 | +38 | +42 | +30 |
| lymph node cross-sample, 122,695 | -1 | -10 | -15 | +30 | +37 | +32 | +38 | +21 |

Fast mode on the GPU (L40S):

| graph | r 0.1 | 0.3 | 0.5 | 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|---|---|---|
| OSP sample, 9,007 | -0 | -2 | -3 | +13 | +20 | +14 | +10 | +15 |
| lung zoom-in, 17,756 | -6 | +5 | +14 | +11 | +14 | +16 | +23 | +21 |
| PBMC68k T cells, 57,592 | -3 | +26 | +116 | +12 | +27 | +40 | +43 | +23 |
| lung cross-sample, 58,712 | +1 | +1 | +2 | +6 | +14 | +26 | +23 | +15 |
| PBMC68k cross-sample, 67,573 | +4 | +14 | +11 | +6 | +38 | +46 | +35 | +35 |
| lymph node cross-sample, 122,695 | -1 | -4 | +23 | +25 | +37 | +29 | +31 | +25 |

Over the 48 cells: deterministic +18.4 on average, 41 above igraph's mean, 2 below igraph's lowest seed; fast on one
thread +19.0, 41, 0; fast on four +18.8, 42, 1; fast on the GPU +18.5, 41, 1.

Below resolution 1 the differences are within igraph's own seed-to-seed spread (one seed landing in a poorer local
optimum moves a mean of five by 10-60 there, for either program; lung zoom-in at r 0.3 over 20 seeds: igraph 0.90874,
eca-leiden 0.90799, standard deviation 16-18 for both). Details and every other experiment:
[docs/experiments.md](docs/experiments.md).

## Speed

Seconds per call on one 16-CPU allocation of a Xeon Gold 5118 node (2.3 GHz) that other jobs shared, all columns in
the same job: eca-leiden 0.2.0 as a pool task runs it (the process's CPU set is the T CPUs, so the threads are
pinned), best of 3, the whole call including the input check, in both modes and as it was before them (commit
9e779b9); igraph's `community_leiden` called directly (two iterations, mean of seeds 0-2); scanpy's
`sc.tl.leiden(flavor="igraph", n_iterations=2)`; GVE-Leiden as published (one iteration; threads race, so its result
changes from run to run), best of 3. The other jobs slowed every program's runs on one and four threads
(docs/experiments.md, section 51).

| graph, r | fast 1 / 4 / 16 threads | deterministic 1 / 4 / 16 | before (9e779b9) 1 / 4 / 16 | igraph | scanpy | GVE-Leiden 1 / 4 / 16 |
|---|---|---|---|---|---|---|
| OSP sample (9,007), 0.5 | 0.047 / 0.031 / 0.020 | 0.050 / 0.038 / 0.037 | 0.062 / 0.050 / 0.045 | 0.111 |  |  |
| OSP sample, 2 | 0.064 / 0.040 / 0.028 | 0.068 / 0.064 / 0.052 | 0.084 / 0.071 / 0.053 | 0.132 |  |  |
| lung zoom-in (17,756), 0.5 | 0.084 / 0.047 / 0.028 | 0.084 / 0.067 / 0.058 | 0.105 / 0.069 / 0.053 | 0.213 |  |  |
| lung zoom-in, 2 | 0.104 / 0.060 / 0.036 | 0.113 / 0.087 / 0.068 | 0.136 / 0.088 / 0.060 | 0.201 |  |  |
| PBMC68k T cells (57,592), 0.5 | 0.385 / 0.172 / 0.072 | 0.416 / 0.219 / 0.157 | 0.537 / 0.267 / 0.202 | 1.769 |  |  |
| PBMC68k T cells, 2 | 0.577 / 0.247 / 0.107 | 0.610 / 0.321 / 0.239 | 0.757 / 0.354 / 0.261 | 2.010 |  |  |
| lung cross-sample (58,712), 0.5 | 0.300 / 0.110 / 0.058 | 0.328 / 0.169 / 0.108 | 0.396 / 0.181 / 0.113 | 1.098 |  |  |
| lung cross-sample, 2 | 0.386 / 0.177 / 0.076 | 0.429 / 0.222 / 0.139 | 0.515 / 0.233 / 0.131 | 1.094 |  |  |
| PBMC68k cross-sample (67,573), 0.5 | 0.449 / 0.194 / 0.079 | 0.492 / 0.243 / 0.164 | 0.633 / 0.285 / 0.207 | 2.057 | 5.929 | 0.469 / 0.236 / 0.121 |
| PBMC68k cross-sample, 2 | 0.646 / 0.276 / 0.112 | 0.678 / 0.340 / 0.231 | 0.834 / 0.372 / 0.236 | 2.339 | 5.609 | 0.492 / 0.263 / 0.118 |
| lymph node cross-sample (122,695), 0.5 | 0.830 / 0.352 / 0.128 | 1.066 / 0.441 / 0.240 | 1.239 / 0.513 / 0.301 | 4.520 | 10.056 | 0.858 / 0.401 / 0.170 |
| lymph node cross-sample, 2 | 1.104 / 0.449 / 0.173 | 1.333 / 0.476 / 0.330 | 1.684 / 0.615 / 0.313 | 4.544 | 10.291 | 0.897 / 0.418 / 0.172 |
| parse-5M heart (360,570), 0.5 | 3.392 / 1.215 / 0.445 | 4.047 / 1.600 / 0.744 | 4.644 / 1.876 / 1.286 | 20.403 | 37.525 | 2.408 / 1.132 / 0.417 |
| parse-5M heart, 2 | 4.668 / 1.601 / 0.563 | 5.741 / 2.108 / 1.024 | 6.424 / 2.017 / 1.149 | 23.913 | 43.865 | 2.500 / 1.135 / 0.459 |

On 16 threads the fast mode takes 35-58 % of the time it took before on the five graphs of 57,592 cells and more; it
is faster than GVE on PBMC68k and the lymph node at r 0.5 (0.079 against 0.121 s on PBMC68k), level with it at r 2,
and slower on the heart (0.445 against 0.417 s at r 0.5, 0.563 against 0.459 s at r 2), where it runs two and three
iterations and GVE one. GVE's modularity is lower (PBMC68k r 0.5 0.8473-0.8534 against 0.8545 for the fast mode on 16
threads and 0.8534 for igraph; heart r 2 0.7331-0.7420 against 0.7613 and 0.7585). On one thread the fast mode takes
17-35 % of igraph's time on those five (heart: 3.4 against 20.4 s) and 39-52 % on the two small ones (scanpy's:
8-12 %). The deterministic mode takes 1.7-2.2 times the fast mode's time on 16 threads and 1.0-1.3 times on one. Several
resolutions at once: `leiden_many` (docs/experiments.md, section 10).

On a GPU: seconds per call on one NVIDIA L40S (driver 550) and 16 CPUs of its node (Intel Xeon Gold 6426Y), all
columns in the same job, mean over seeds 0-2 of the best of 3 calls after a first call: eca-leiden's two GPU modes on
a CuPy matrix already on the GPU, the fast mode also on a scipy matrix (copied to the GPU in the call); the native
CUDA engine of rapids-singlecell's pull request #837 (commit 42328b8, not merged; the engine call `rsc.tl.leiden`
makes, on the CuPy matrix, with eca-leiden's number of iterations); cuGraph 25.12's `leiden` on a graph built
beforehand (building it takes another 2-21 ms; one iteration); eca-leiden on the CPU with 16 threads.

| graph, r | GPU fast | GPU fast, scipy input | GPU deterministic | rapids-singlecell #837 | cuGraph | CPU fast, 16 threads | CPU deterministic, 16 threads |
|---|---|---|---|---|---|---|---|
| OSP sample (9,007), 0.5 | 0.0038 | 0.0042 | 0.010 | 0.0072 | 0.049 | 0.0090 | 0.020 |
| OSP sample, 2 | 0.0061 | 0.0064 | 0.021 | 0.011 | 0.059 | 0.013 | 0.030 |
| lung zoom-in (17,756), 0.5 | 0.0050 | 0.0053 | 0.012 | 0.0074 | 0.101 | 0.014 | 0.030 |
| lung zoom-in, 2 | 0.0065 | 0.0070 | 0.016 | 0.010 | 0.097 | 0.019 | 0.038 |
| PBMC68k T cells (57,592), 0.5 | 0.0073 | 0.0083 | 0.023 | 0.011 | 0.098 | 0.044 | 0.090 |
| PBMC68k T cells, 2 | 0.012 | 0.013 | 0.042 | 0.017 | 0.174 | 0.063 | 0.139 |
| lung cross-sample (58,712), 0.5 | 0.0070 | 0.0080 | 0.017 | 0.0097 | 0.152 | 0.038 | 0.066 |
| lung cross-sample, 2 | 0.0092 | 0.010 | 0.021 | 0.014 | 0.151 | 0.048 | 0.083 |
| PBMC68k cross-sample (67,573), 0.5 | 0.0080 | 0.0091 | 0.026 | 0.011 | 0.121 | 0.049 | 0.099 |
| PBMC68k cross-sample, 2 | 0.012 | 0.013 | 0.037 | 0.017 | 0.202 | 0.067 | 0.137 |
| lymph node cross-sample (122,695), 0.5 | 0.011 | 0.013 | 0.032 | 0.014 | 0.170 | 0.082 | 0.145 |
| lymph node cross-sample, 2 | 0.015 | 0.017 | 0.040 | 0.019 | 0.179 | 0.108 | 0.190 |
| parse-5M heart (360,570), 0.5 | 0.023 | 0.032 | 0.060 | 0.026 | 0.616 | 0.259 | 0.441 |
| parse-5M heart, 2 | 0.033 | 0.041 | 0.081 | 0.039 | 0.492 | 0.334 | 0.597 |

The GPU fast mode takes 52-89 % of rapids-singlecell's time (the gap narrows as graphs grow), 4-10 % of cuGraph's,
and a half to a tenth of the CPU fast mode's on 16 threads. Its modularity, mean of the three seeds, is above
rapids-singlecell's in 4 of the 14 rows (by up to 0.0057) and below it in 10 (by 0.0005-0.0036; at r 2 in every
row), above cuGraph's in 13 (by up to 0.035). The GPU deterministic mode takes 2.3-3.6 times the GPU fast mode's time
(1.5-2.5 times rapids-singlecell's) and 1/1.4 to 1/7.4 of the CPU deterministic mode's on 16 threads, for the same
labels.

## Build and test

```bash
sh tools/build-gpu.sh   # the GPU part, if wanted, before installing: a CUDA 12 toolkit (CUDA_HOME, default /usr/local/cuda)
pip install .           # C++17 compiler with OpenMP, Cython >= 3
pytest tests            # the igraph comparisons need python-igraph, the GPU tests a GPU; skipped without
```

`tools/build-gpu.sh` builds machine code for compute capability 7.0 to 9.0 and PTX; `ECA_LEIDEN_CUDA_ARCH="80 90"`
builds for those only (PTX for the highest), which is quicker. Every build uses `--fmad=false`, as the CPU build
uses `-ffp-contract=off`.

The release wheels come from `tools/build-wheels.sh` (apptainer; CUDA_HOME names the CUDA toolkit for the GPU part,
built once for all wheels in the manylinux_2_28 image): `general` builds them in the manylinux_2_28 image for
CPython 3.9 to 3.13; `image` builds one CPython 3.12 wheel in python:3.12-trixie for ECA-RSI's compute image, its
version marked with the commit (`0.2.0+g<commit>`).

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
