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

- **Who goes first.** Local moving runs colour by colour (a greedy colouring in an order drawn from the seed; no two
  neighbours share a colour). Within a colour every vertex first decides where to go from the same state, then all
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
| OSP sample, 9,007 | -1 | -1 | -60 | +23 | +7 | +10 | +13 | +17 |
| lung zoom-in, 17,756 | -2 | -11 | +13 | +5 | +26 | +3 | +22 | +21 |
| PBMC68k T cells, 57,592 | -12 | -46 | +87 | +12 | +17 | +12 | +21 | +24 |
| lung cross-sample, 58,712 | +4 | -1 | +3 | +3 | +11 | +11 | +17 | +10 |
| PBMC68k cross-sample, 67,573 | -9 | -21 | +7 | +10 | +23 | +29 | +33 | +32 |
| lymph node cross-sample, 122,695 | -6 | -2 | +7 | +17 | +7 | 0 | +11 | +20 |

Below resolution 1 the differences are within igraph's own seed-to-seed spread (one seed landing in a poorer local
optimum moves a mean by 10-60 there, for either program). Details and every other experiment:
[docs/experiments.md](docs/experiments.md).

## Speed

SPEED_TABLE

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
