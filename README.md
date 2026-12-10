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

PyPI has wheels for Linux on x86-64, CPython 3.9 to 3.13, for glibc 2.28 or newer (RHEL 8, Ubuntu 20.04 and later)
and, from 0.2.1, for glibc 2.17 (CentOS 7); the GitHub releases carry the same wheels. Both give the same labels at
the same speed, and pip takes the first kind where glibc allows. On CentOS 7 the newest numpy and scipy have no
wheels, so let pip choose versions that have:

```bash
pip install --only-binary=:all: eca-leiden    # CentOS 7, CPython 3.11-3.13: numpy 2.2.6, scipy 1.16.3
```

To pass CuPy matrices on CentOS 7, use CuPy 13 (`cupy-cuda12x<14`; 14's wheel needs a newer libstdc++ than its
tag says) with a CUDA 12 toolkit's libraries on `LD_LIBRARY_PATH` and `CUDA_PATH` set; scipy input needs neither.
Elsewhere build from source (below).

The wheels hold the GPU part too: machine code for NVIDIA GPUs of compute capability 7.0 to 9.0 (V100, T4 and the
RTX 20 series, A100 and A30, the RTX 30 series, L40S and the RTX 40 series, H100) and PTX, which newer GPUs compile
on first use. It needs only the NVIDIA driver (one for CUDA 12; tested with 550): the CUDA runtime is linked in, and
CuPy is needed only to pass a matrix that is already on the GPU. On an older GPU (compute capability 6.x: P100, TITAN
Xp) `gpu.available()` is False and a call says to use the CPU.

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
the next call as `eca_leiden.Workspace` does. It runs on the current CUDA device, on graphs up to 2^30 vertices and
any number of edges: more than 2^31 edges, which CuPy's sparse matrices cannot hold, go in as the CSR arrays,
`gpu.leiden((indptr, indices, data), ...)` (NumPy or CuPy; int64 indptr, rows sorted without duplicates).

A call takes about 30 bytes per stored edge on the GPU besides its input. When the GPU runs out, the call goes again
with less on it, and later calls of that size in the process start there: first the input leaves the GPU above level
0 (copied back from pinned host memory when needed); then the input is read from host memory where it is, and the
aggregate graphs that do not fit go there too. The labels are the same at every step; host memory is read over the
bus (25 GB/s on an L40S against 740 GB/s for its own memory), so such a call is slower. Tahoe-100M's 95.6 million
cells (2.4 billion stored edges, 29 GB of input) take 19-24 s per call on one H100 (80 GB, all on the GPU) and
131-137 s on one L40S (48 GB, input and two aggregate graphs in host memory); the deterministic labels are the CPU's
(415 s on 16 Sapphire Rapids cores).

With GPUs joined by NVLink, `gpu.leiden(..., devices=[0, 1])` computes on the first and puts what does not fit there
(a host input, the aggregate graphs) in the others' memory before host memory: on two H100 SXM the 95.6 million cells
take 22.7 s with all of it on the second GPU, against 160 s with it in host memory and 17.1 s when one GPU holds the
call; the labels do not change. On an L40S node, whose GPUs reach each other through the host, the other GPU's
memory reads no faster than host memory (20.6 against 24.9 GB/s).

Several resolutions of one graph over several GPUs, each GPU with its own copy, taking the next resolution until
none is left (deterministic: each resolution's labels are `gpu.leiden`'s):

```python
gpu.leiden_many(adata.obsp["connectivities"], [0.5, 1.0, 2.0], devices="all")   # {resolution: labels}
```

From C (no Python), the CPU build: `eca_leiden/libeca_leiden.so` and its header `eca_leiden/eca_leiden.h` are in the
wheel. `eca_leiden_run(n, ptr, idx, w, resolution, n_iterations, seed, threads, deterministic, labels, err, errlen)`
on a float32 CSR gives the labels `eca_leiden.leiden` gives with the same arguments, bit for bit, and checks the
input first; `eca_leiden_quality` is `eca_leiden.quality`. libstdc++ is linked in and only the `eca_leiden_*`
functions are exported; libgomp comes with the wheel (`eca_leiden.libs/`). The header states the contract.

## The algorithm

Original Leiden as igraph runs it: local moving, refinement (only well-connected vertices move, into a part chosen
at random with weight exp(gain / randomness)), aggregation of the refined partition with the aggregate graph
starting from the unrefined one, igraph's stopping rule, `n_iterations` runs. At the end every community is split
into its connected pieces (edges of weight > 0 inside it): the levels can leave one in pieces (3 of 84 runs on our
graphs), and two groups of cells with no edge between them should not share a label. The data layout (CSR, one dense
scratch array per thread instead of hash maps, only affected vertices revisited) follows GVE-Leiden (Sahu 2023); the
code is our own.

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
CPU's on a V100, an RTX 2080 Ti, an RTX 3090, an L40S and an H100, and so do all 240 runs of the quality table
below (on the L40S). Another seed gives another partition of the same quality, as another igraph seed does. When
`num_threads` equals the CPUs the process may run on, each thread is pinned to one CPU for the call (as eca-umap;
`pin_threads=False` turns it off). With `OMP_PROC_BIND` set, loading OpenMP binds the loading thread to one CPU;
`import eca_leiden` puts the process's CPU mask back as it found it, but cannot undo a library that loaded OpenMP
before it (a numpy built on an OpenMP OpenBLAS, say): there, leave `OMP_PROC_BIND` unset.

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

Seconds per call on 16 CPUs of a Xeon Gold 5118 node (2.3 GHz; 12 of the CPUs on one socket, 4 on the other) that
ran nothing else, all columns in the same job: eca-leiden 0.2.0, best of 3, the whole call including the input check,
in both modes and as it was before them (commit 9e779b9); igraph's `community_leiden` called directly (two
iterations, mean of seeds 0-2); scanpy's `sc.tl.leiden(flavor="igraph", n_iterations=2)`; GVE-Leiden as published
(one iteration; threads race, so its result changes from run to run), best of 3. eca-leiden pins its threads when
they match the process's CPUs, as in a pool task: here on 16 threads. Four threads run unpinned, wherever the kernel
puts them, and their times differ between jobs (by up to 1.5 times for every program, GVE's too; docs/experiments.md,
section 52): compare that column within the table only.

| graph, r | fast 1 / 4 / 16 threads | deterministic 1 / 4 / 16 | before (9e779b9) 1 / 4 / 16 | igraph | scanpy | GVE-Leiden 1 / 4 / 16 |
|---|---|---|---|---|---|---|
| OSP sample (9,007), 0.5 | 0.050 / 0.032 / 0.019 | 0.046 / 0.040 / 0.037 | 0.054 / 0.047 / 0.043 | 0.094 |  |  |
| OSP sample, 2 | 0.046 / 0.041 / 0.027 | 0.056 / 0.053 / 0.051 | 0.073 / 0.060 / 0.058 | 0.108 |  |  |
| lung zoom-in (17,756), 0.5 | 0.070 / 0.049 / 0.024 | 0.073 / 0.062 / 0.052 | 0.094 / 0.063 / 0.052 | 0.177 |  |  |
| lung zoom-in, 2 | 0.073 / 0.053 / 0.033 | 0.095 / 0.076 / 0.064 | 0.119 / 0.076 / 0.057 | 0.171 |  |  |
| PBMC68k T cells (57,592), 0.5 | 0.271 / 0.159 / 0.071 | 0.360 / 0.217 / 0.151 | 0.472 / 0.267 / 0.202 | 1.390 |  |  |
| PBMC68k T cells, 2 | 0.406 / 0.222 / 0.096 | 0.525 / 0.314 / 0.229 | 0.653 / 0.333 / 0.250 | 1.604 |  |  |
| lung cross-sample (58,712), 0.5 | 0.206 / 0.126 / 0.053 | 0.282 / 0.164 / 0.103 | 0.346 / 0.183 / 0.113 | 0.924 |  |  |
| lung cross-sample, 2 | 0.271 / 0.149 / 0.071 | 0.372 / 0.204 / 0.131 | 0.447 / 0.231 / 0.136 | 0.920 |  |  |
| PBMC68k cross-sample (67,573), 0.5 | 0.360 / 0.169 / 0.074 | 0.425 / 0.240 / 0.159 | 0.542 / 0.274 / 0.201 | 1.647 | 5.042 | 0.399 / 0.224 / 0.119 |
| PBMC68k cross-sample, 2 | 0.463 / 0.237 / 0.101 | 0.598 / 0.329 / 0.222 | 0.747 / 0.355 / 0.237 | 1.974 | 5.103 | 0.445 / 0.247 / 0.132 |
| lymph node cross-sample (122,695), 0.5 | 0.633 / 0.317 / 0.116 | 0.889 / 0.428 / 0.234 | 1.098 / 0.481 / 0.284 | 3.824 | 9.127 | 0.825 / 0.382 / 0.155 |
| lymph node cross-sample, 2 | 0.840 / 0.405 / 0.155 | 1.222 / 0.560 / 0.312 | 1.511 / 0.584 / 0.320 | 4.085 | 9.726 | 0.831 / 0.389 / 0.160 |
| parse-5M heart (360,570), 0.5 | 2.697 / 1.064 / 0.389 | 3.644 / 1.487 / 0.701 | 4.379 / 1.726 / 1.238 | 17.555 | 35.374 | 2.172 / 1.078 / 0.381 |
| parse-5M heart, 2 | 3.676 / 1.411 / 0.509 | 4.931 / 1.998 / 0.922 | 5.827 / 2.392 / 1.096 | 19.382 | 38.009 | 2.288 / 1.111 / 0.403 |

On 16 threads the fast mode takes 31-52 % of the time it took before on the five graphs of 57,592 cells and more. It
is faster than GVE on PBMC68k at both resolutions (r 0.5: 0.074 against 0.119 s) and on the lymph node at r 0.5, level
with it on the lymph node at r 2 and on the heart at r 0.5 (0.389 against 0.381 s), and slower on the heart at r 2
(0.509 against 0.403 s), where it runs three iterations and GVE one. GVE's modularity is lower in five of these six
rows (PBMC68k r 0.5: 0.8479-0.8535 over its nine runs against 0.8544 for the fast mode on 16 threads and 0.8534 for
igraph; heart r 2: 0.7329-0.7425 against 0.7615 and 0.7585); on the lymph node at r 0.5 its runs span 0.8825-0.8877
around the fast mode's 0.8849 (igraph 0.8883). On one thread the fast mode takes 15-29 % of igraph's time on those
five (heart r 0.5: 2.7 against 17.6 s) and 40-53 % on the two small ones (scanpy's: 7-10 %). On those five the
deterministic mode takes 1.8-2.4 times the fast mode's time on 16 threads and 1.2-1.5 times on one. Several
resolutions at once: `leiden_many` (docs/experiments.md, section 10).

On a GPU: seconds per call on one NVIDIA L40S and one H100 (driver 550), each cell L40S / H100, and 16 CPUs of each
GPU's node (Intel Xeon Gold 6426Y; Xeon Platinum 8462Y+), all columns of a GPU in the same job, mean over seeds 0-2 of
the best of 3 calls after a first call: eca-leiden's two GPU modes on a CuPy matrix already on the GPU, the fast mode
also on a scipy matrix (copied to the GPU in the call); the native CUDA engine of rapids-singlecell's pull request #837
(commit 42328b8, not merged; the engine call `rsc.tl.leiden` makes, on the CuPy matrix, with eca-leiden's number of
iterations); cuGraph 25.12's `leiden` on a graph built beforehand (building it takes another 2-21 ms; one iteration);
eca-leiden on the CPU with 16 threads.

| graph, r | GPU fast | GPU fast, scipy input | GPU deterministic | rapids-singlecell #837 | cuGraph | CPU fast, 16 threads | CPU deterministic, 16 threads |
|---|---|---|---|---|---|---|---|
| OSP sample (9,007), 0.5 | 0.0038 / 0.0040 | 0.0042 / 0.0046 | 0.010 / 0.012 | 0.0072 / 0.0086 | 0.049 / 0.063 | 0.0090 / 0.0081 | 0.020 / 0.018 |
| OSP sample, 2 | 0.0061 / 0.0065 | 0.0064 / 0.0072 | 0.021 / 0.023 | 0.011 / 0.012 | 0.059 / 0.081 | 0.013 / 0.011 | 0.030 / 0.027 |
| lung zoom-in (17,756), 0.5 | 0.0050 / 0.0052 | 0.0053 / 0.0057 | 0.012 / 0.014 | 0.0074 / 0.0088 | 0.101 / 0.124 | 0.014 / 0.010 | 0.030 / 0.028 |
| lung zoom-in, 2 | 0.0065 / 0.0071 | 0.0070 / 0.0077 | 0.016 / 0.018 | 0.010 / 0.012 | 0.097 / 0.124 | 0.019 / 0.013 | 0.038 / 0.035 |
| PBMC68k T cells (57,592), 0.5 | 0.0073 / 0.0073 | 0.0083 / 0.0085 | 0.023 / 0.025 | 0.011 / 0.012 | 0.098 / 0.115 | 0.044 / 0.033 | 0.090 / 0.086 |
| PBMC68k T cells, 2 | 0.012 / 0.011 | 0.013 / 0.012 | 0.042 / 0.043 | 0.017 / 0.018 | 0.174 / 0.209 | 0.063 / 0.047 | 0.139 / 0.130 |
| lung cross-sample (58,712), 0.5 | 0.0070 / 0.0071 | 0.0080 / 0.0080 | 0.017 / 0.018 | 0.0097 / 0.011 | 0.152 / 0.181 | 0.038 / 0.026 | 0.066 / 0.059 |
| lung cross-sample, 2 | 0.0092 / 0.0092 | 0.010 / 0.010 | 0.021 / 0.023 | 0.014 / 0.016 | 0.151 / 0.180 | 0.048 / 0.034 | 0.083 / 0.075 |
| PBMC68k cross-sample (67,573), 0.5 | 0.0080 / 0.0077 | 0.0091 / 0.0090 | 0.026 / 0.027 | 0.011 / 0.012 | 0.121 / 0.138 | 0.049 / 0.037 | 0.099 / 0.091 |
| PBMC68k cross-sample, 2 | 0.012 / 0.011 | 0.013 / 0.013 | 0.037 / 0.038 | 0.017 / 0.018 | 0.202 / 0.235 | 0.067 / 0.050 | 0.137 / 0.124 |
| lymph node cross-sample (122,695), 0.5 | 0.011 / 0.010 | 0.013 / 0.012 | 0.032 / 0.034 | 0.014 / 0.014 | 0.170 / 0.188 | 0.082 / 0.060 | 0.145 / 0.129 |
| lymph node cross-sample, 2 | 0.015 / 0.014 | 0.017 / 0.016 | 0.040 / 0.041 | 0.019 / 0.020 | 0.179 / 0.197 | 0.108 / 0.080 | 0.190 / 0.168 |
| parse-5M heart (360,570), 0.5 | 0.023 / 0.020 | 0.032 / 0.028 | 0.060 / 0.061 | 0.026 / 0.023 | 0.616 / 0.482 | 0.259 / 0.208 | 0.441 / 0.401 |
| parse-5M heart, 2 | 0.033 / 0.028 | 0.041 / 0.035 | 0.081 / 0.081 | 0.039 / 0.034 | 0.492 / 0.403 | 0.334 / 0.263 | 0.597 / 0.569 |

The GPU fast mode takes 52-89 % (L40S) and 47-85 % (H100) of rapids-singlecell's time, the gap narrowing as graphs
grow; 4-10 % and 4-8 % of cuGraph's; 1/2.1 to 1/11.1 and 1/1.6 to 1/10.4 of the CPU fast mode's on 16 threads of the
same node. Its modularity, mean of the three seeds, is above rapids-singlecell's in 4 of the 14 rows on each GPU (by
up to 0.0057 and 0.0044) and below it in 10 (by 0.0005-0.0036 and 0.0006-0.0045; at r 2 in every row), and above
cuGraph's in 13 (by up to 0.035). The GPU deterministic mode takes 2.3-3.6 and 2.5-3.8 times the GPU fast mode's time
(1.5-2.5 and 1.4-2.6 times rapids-singlecell's) and 1/1.4 to 1/7.4 and 1/1.2 to 1/7.0 of the CPU deterministic
mode's on 16 threads, for the same labels.

The tables are 0.2.0's. 0.2.1 splits the communities into their connected pieces at the end of a call (above), which
takes 1-3 % of a call on the CPU; on the L40S the fast mode takes 0-7 % more time than 0.2.0's (median 4 %; the
parse-5M heart 24.5 against 22.9 ms at r 0.5), the deterministic mode 1-3 % (docs/experiments.md, section 55).
0.2.2 fixes a race in the last step of that split: now and then (on an L40S 1 or 2 of 8-12 calls on LiveJournal,
never seen on the CPU) one vertex was left as a community of its own; a call the race did not hit gets 0.2.1's
labels (section 59). 0.3.0 adds a barrier the CPU's deterministic local moving lacked: a thread could still be
summing a count the sweep had started rewriting, and the team hung once in the test suite (section 67); the labels
do not change. The GPU code of 0.3.0 keeps less on the GPU (about 30 instead of 56 bytes per stored edge besides
the input; sections 61 and 68) and is faster on large graphs: on the L40S the fast mode takes 0.31 instead of 0.43 s
on t5m (5 million Tahoe cells), 0.87 instead of 1.14 s on t10m and 0.65 instead of 1.06 s on Orkut (sections 65
and 68); the tables above are not redone. 0.3.1 adds `gpu.leiden(..., devices=)`: what does not fit the computing
GPU goes to the other GPUs' memory before host memory (section 72); nothing else changes.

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
built once for all wheels of a kind in its manylinux image): `general` builds them in the manylinux_2_28 image for
CPython 3.9 to 3.13; `manylinux2014` the same for glibc 2.17 in the manylinux2014 image, with conda-forge's GCC 14
(micromamba) and libstdc++ linked in; `image` builds one CPython 3.12 wheel in python:3.12-trixie for ECA-RSI's
compute image, its version marked with the commit (`0.3.1+g<commit>`).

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
