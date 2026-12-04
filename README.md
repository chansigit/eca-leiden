# eca-leiden

Leiden clustering (Traag, Waltman & van Eck 2019) of a weighted graph for modularity with a resolution parameter,
the objective scanpy's `sc.tl.leiden(flavor="igraph")` optimises, written in C++: multithreaded, and the labels
depend on the seed only, not on the number of threads or on which thread runs first.

It was written for ECA-RSI, which clusters the same kNN graph many times (QC, annotation, integration, doublet
searches over many resolutions).

## Use

```python
import eca_leiden

labels = eca_leiden.leiden(
    adata.obsp["connectivities"],   # symmetric, non-negative, scipy sparse
    resolution=1.0,
    seed=0,
    num_threads=8,                  # required
)                                   # int32, 0 = the largest community
eca_leiden.quality(adata.obsp["connectivities"], labels, resolution=1.0)   # igraph's modularity(resolution=)
```

`n_iterations` (full Leiden runs, each starting from the previous result, igraph's `n_iterations`) defaults to 2
below resolution 1 and 3 from resolution 1 on (`default_iterations`). `randomness` is igraph's `beta` (0.01).
`tolerance` (1e-4, modularity units, divided by `tolerance_drop` at each further level) and `max_sweeps` (6 on the input graph;
20 on the aggregate graphs) bound each level's local moving.

## The algorithm

Original Leiden as igraph runs it: local moving, refinement (only well-connected vertices move, into a part chosen
at random with weight exp(gain / randomness)), aggregation of the refined partition with the aggregate graph
starting from the unrefined one, igraph's stopping rule, `n_iterations` runs. The data layout (CSR, one dense
scratch array per thread instead of hash maps, only affected vertices revisited) follows GVE-Leiden (Sahu 2023);
the code is our own.

## Threads and the seed

Three things make threaded results differ from run to run; each has a rule:

- **Who goes first.** Local moving runs colour by colour (a greedy colouring in vertex order, no two neighbours
  sharing a colour; the seed draws the order of the colours). Within a colour every vertex first decides where to go from the same state, then all
  move. Graphs under 2,048 vertices move one vertex at a time in a seed-drawn order.
- **Floating-point sums.** Community totals and the stop criterion are summed in 64-bit fixed point (scaled from the
  graph's total weight), so the order of the additions does not matter.
- **Random numbers.** Each is computed from (seed, iteration, level, vertex) by a hash, not drawn from a shared
  stream; refinement runs one community per thread with that community's own sequence. `exp` is our own, so libm
  does not decide.

The tests check identical labels at 1-4 threads; the timing run checks 1, 2, 4, 8 and 16. Another seed gives another
partition of the same quality, as another igraph seed does. When `num_threads` equals the CPUs the process may run
on, each thread is pinned to one CPU for the call (as eca-umap; `pin_threads=False` turns it off).

## Quality

Modularity with resolution, eca-leiden (default iterations) minus igraph's `community_leiden` with two iterations,
mean of five seeds each, in 1e-4, on six graphs from ECA-RSI runs (9,007 to 122,695 cells):

| graph | r 0.1 | 0.3 | 0.5 | 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|---|---|---|
| OSP sample, 9,007 | -1 | -1 | +22 | +20 | +9 | +6 | +11 | +16 |
| lung zoom-in, 17,756 | -2 | -19 | +12 | +20 | +16 | +16 | +26 | +24 |
| PBMC68k T cells, 57,592 | -10 | +9 | +120 | +20 | +46 | +32 | +41 | +24 |
| lung cross-sample, 58,712 | +3 | -1 | +1 | +4 | +14 | +17 | +13 | +21 |
| PBMC68k cross-sample, 67,573 | +4 | +22 | +13 | +5 | +41 | +39 | +39 | +34 |
| lymph node cross-sample, 122,695 | -5 | -6 | +4 | +24 | +32 | +36 | +37 | +24 |

Below resolution 1 the differences are within igraph's own seed-to-seed spread (one seed landing in a poorer local
optimum moves a mean of five by 10-60 there, for either program; lung zoom-in at r 0.3 over 20 seeds: igraph 0.90874,
eca-leiden 0.90799, standard deviation 16-18 for both). Details and every other experiment:
[docs/experiments.md](docs/experiments.md).

## Speed

Seconds per call on one 16-CPU allocation (Intel Xeon Gold 5118, 2.3 GHz; its 16 CPUs are 12 on one socket and 4 on
the other, and 4 CPUs here span both): eca-leiden as a pool task runs it (the process's CPU set is the T CPUs, so
the threads are pinned), best of 3, the whole call including the input check; igraph's `community_leiden` called
directly (two iterations, mean of seeds 0-2); scanpy's `sc.tl.leiden(flavor="igraph", n_iterations=2)`;
GVE-Leiden as published (one iteration; threads race, so its result changes from run to run), best of 3.

| graph, r | eca-leiden 1 / 4 / 16 threads | igraph | scanpy | GVE-Leiden 1 / 4 / 16 threads |
|---|---|---|---|---|
| OSP sample (9,007), 0.5 | 0.056 / 0.049 / 0.043 | 0.100 | | |
| OSP sample, 2 | 0.081 / 0.062 / 0.060 | 0.108 | | |
| lung zoom-in (17,756), 0.5 | 0.095 / 0.066 / 0.051 | 0.179 | | |
| lung zoom-in, 2 | 0.125 / 0.082 / 0.057 | 0.196 | | |
| PBMC68k T cells (57,592), 0.5 | 0.475 / 0.278 / 0.201 | 1.389 | | |
| PBMC68k T cells, 2 | 0.690 / 0.379 / 0.261 | 1.608 | | |
| lung cross-sample (58,712), 0.5 | 0.349 / 0.191 / 0.116 | 0.893 | | |
| lung cross-sample, 2 | 0.453 / 0.240 / 0.137 | 0.941 | | |
| PBMC68k cross-sample (67,573), 0.5 | 0.561 / 0.299 / 0.206 | 1.648 | 4.569 | 0.411 / 0.163 / 0.130 |
| PBMC68k cross-sample, 2 | 0.754 / 0.387 / 0.244 | 1.912 | 4.825 | 0.550 / 0.179 / 0.128 |
| lymph node cross-sample (122,695), 0.5 | 1.087 / 0.500 / 0.300 | 3.691 | 8.900 | 0.811 / 0.267 / 0.169 |
| lymph node cross-sample, 2 | 1.433 / 0.640 / 0.338 | 3.787 | 9.172 | 0.902 / 0.279 / 0.161 |

On one thread eca-leiden takes 29-48 % of igraph's time on the four large graphs and 53-75 % on the two small ones
(scanpy's: 12-16 %), running three iterations at r 2 where igraph runs two and GVE one; GVE's modularity on these graphs is lower (PBMC68k r 0.5 0.842-0.847 at 16 threads against 0.853, lymph
r 2 0.777-0.779 against 0.794). Past 4-8 threads the gain flattens: the colour-by-colour steps meet at a barrier
per colour, the largest community's refinement is one thread's job, and the threads share the community arrays
across the socket link (docs/experiments.md, sections 14-19). Several resolutions at once: `leiden_many`
(section 10).

## Build and test

```bash
pip install .        # C++17 compiler with OpenMP, Cython >= 3
pytest tests
```

Compiled for x86-64-v3 without `-ffast-math` and with `-ffp-contract=off`.

## References

- V. A. Traag, L. Waltman, N. J. van Eck. From Louvain to Leiden: guaranteeing well-connected communities.
  Scientific Reports 9, 5233 (2019).
- S. Sahu. GVE-Leiden: Fast Leiden Algorithm for Community Detection in Shared Memory Setting. arXiv:2312.13936
  (2023).

## License

BSD-3-Clause.
