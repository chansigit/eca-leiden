"""eca-leiden: Leiden clustering (modularity with a resolution parameter) on a weighted graph, multithreaded.

    labels = eca_leiden.leiden(connectivities, resolution=1.0, seed=0, num_threads=16)

deterministic=True: the labels depend on the seed only, not on the number of threads or on the CPU. The default
(False) is faster; with one thread its labels depend on the seed only too.
"""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp

# Loading libgomp with OMP_PROC_BIND set binds the loading thread to one CPU, so the process would see one CPU from
# here on (os.sched_getaffinity: leiden_many's sharing out, and every thread anything starts later): keep its mask
_mask = os.sched_getaffinity(0) if hasattr(os, "sched_setaffinity") else None
from . import _core  # noqa: E402

if _mask is not None and os.sched_getaffinity(0) != _mask:
    os.sched_setaffinity(0, _mask)

__version__ = "0.3.1"
__all__ = ["leiden", "leiden_many", "quality", "default_iterations", "build", "Workspace"]

build = _core.build  # the C++ core's build in use (one per CPU family; ECA_LEIDEN_ARCH=<name> forces one)
Workspace = _core.Workspace


def default_iterations(resolution):
    """Full Leiden runs for a resolution when n_iterations is None: 2 below resolution 1, 3 from 1 on
    (docs/experiments.md, section 9: a third run adds 0.001-0.003 from r 1 on, next to nothing below)."""
    return 2 if resolution < 1 else 3


_BAD = {5: "adjacency rows are not sorted", 4: "adjacency has indices out of range", 3: "adjacency has non-finite weights",
        2: "adjacency has negative weights", 1: "adjacency must be symmetric"}


def _graph(adjacency, threads=1):
    """(indptr int64, indices int32, data float32/float64, n) of a square, symmetric, finite, non-negative matrix;
    checked in C++ on `threads` (scipy's a != a.T took 0.05-0.11 s on one thread for 1.6-2.8 million edges; the check
    also finds rows not sorted or with duplicates, which only then are sorted and summed here)."""
    a = adjacency if sp.issparse(adjacency) else sp.csr_matrix(adjacency)
    a = sp.csr_matrix(a)
    if a.shape[0] != a.shape[1]:
        raise ValueError(f"adjacency must be square, got {a.shape}")
    if a.shape[0] >= 2**31 - 1:
        raise ValueError("at most 2**31 - 2 vertices")
    if a.dtype not in (np.float32, np.float64):
        a = a.astype(np.float64)
    for sort in (False, True):
        if sort:
            a = a.copy()
            a.has_sorted_indices = a.has_canonical_format = False  # sum_duplicates trusts these flags
            a.sum_duplicates()
        g = (np.ascontiguousarray(a.indptr, dtype=np.int64), np.ascontiguousarray(a.indices, dtype=np.int32),
             np.ascontiguousarray(a.data), a.shape[0])
        bad = _core.verify(*g, int(threads))
        if bad != 5:
            break
    if bad:
        raise ValueError(_BAD[bad])
    return g


def leiden(adjacency, resolution=1.0, *, n_iterations=None, seed=0, num_threads, randomness=0.01,
           tolerance=1e-4, tolerance_drop=10.0, max_sweeps=6, serial_below=2048, pin_threads=True,
           deterministic=False, workspace=None, return_stats=False):
    """Leiden communities of a symmetric weighted graph (scipy sparse; scanpy's obsp["connectivities"]).

    Optimises modularity with a resolution parameter, as scanpy's sc.tl.leiden(flavor="igraph") and
    igraph's community_leiden(objective_function="modularity") do. Labels are int32, 0 = the largest community.

    n_iterations: full Leiden runs, each starting from the previous one's result (None: default_iterations).
    randomness: refinement randomness (igraph's beta), edge-weight units; 0 = always the best part.
    max_sweeps: local-moving sweeps on the input graph (the aggregate graphs: up to 20).
    num_threads: required.
    deterministic: True: same seed, same labels, whatever the number of threads and the CPU, and the same labels as
    eca_leiden.gpu's deterministic mode (local moving colour by colour, refinement in rounds, each deciding on the
    state before it). False (default): faster; threads move vertices as soon as they have decided, and refine all
    vertices at once, so several threads may give other labels from run to run (one thread: same seed, same labels).
    serial_below: fast mode: graphs with fewer vertices are moved one vertex at a time.
    workspace: a Workspace to keep this call's memory for the next calls given the same one (calls in a row on one
    graph: a search over resolutions); the labels are the same with or without.
    """
    opt = _options(resolution, n_iterations, num_threads, seed, randomness, tolerance, tolerance_drop, max_sweeps,
                   serial_below, deterministic)
    labels, stats = _run(_graph(adjacency, num_threads), resolution, int(num_threads), bool(pin_threads), opt,
                         workspace)
    return (labels, dict(zip(("levels", "sweeps", "seconds"), stats))) if return_stats else labels


def leiden_many(adjacency, resolutions, *, n_iterations=None, seed=0, num_threads, randomness=0.01, tolerance=1e-4,
                tolerance_drop=10.0, max_sweeps=6, serial_below=2048, pin_threads=True, deterministic=False):
    """{resolution: labels} for several resolutions of one graph, computed side by side: with deterministic=True
    (or one thread per resolution) the labels leiden() gives for each. The threads are shared out among the resolutions (one each when there are at least as many
    resolutions as threads), so they run at once; a single run uses many threads only partly (docs/experiments.md,
    section 10). With pinning (num_threads == the caller's CPUs) each group of threads gets its own CPUs.
    Memory: one run's working arrays (about 150 bytes per vertex) per resolution running at once, each group's
    kept for its next resolution (Workspace)."""
    rs = [float(r) for r in resolutions]
    opts = {r: _options(r, n_iterations, num_threads, seed, randomness, tolerance, tolerance_drop, max_sweeps,
                        serial_below, deterministic) for r in rs}
    g = _graph(adjacency, num_threads)
    T = int(num_threads)
    k = max(1, min(len(set(rs)), T))
    sizes = [T // k + (i < T % k) for i in range(k)]
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    pin = bool(pin_threads) and len(cpus) == T
    todo = iter(sorted(set(rs), reverse=True))  # higher resolutions run more iterations: start them first
    out = {}

    def work(i):
        if pin:  # this thread only (Linux): the run pins its threads inside these CPUs
            os.sched_setaffinity(0, cpus[sum(sizes[:i]):sum(sizes[:i + 1])])
        ws = Workspace()
        for r in todo:  # next() on a shared iterator is atomic under the GIL
            out[r] = _run(g, r, sizes[i], pin, opts[r], ws)[0]

    with ThreadPoolExecutor(k) as ex:
        for f in [ex.submit(work, i) for i in range(k)]:
            f.result()
    return {r: out[r] for r in rs}


def _options(resolution, n_iterations, num_threads, seed, randomness, tolerance, tolerance_drop, max_sweeps,
             serial_below, deterministic):
    if not resolution > 0:
        raise ValueError("resolution must be > 0")
    if int(num_threads) < 1:
        raise ValueError("num_threads must be >= 1")
    it = default_iterations(resolution) if n_iterations is None else int(n_iterations)
    if it < 1:
        raise ValueError("n_iterations must be >= 1")
    return (it, int(seed) & (2**64 - 1), float(randomness), float(tolerance), float(tolerance_drop), int(max_sweeps),
            int(serial_below), bool(deterministic))


def _run(g, resolution, threads, pin, opt, workspace=None):
    it, seed, randomness, tolerance, tolerance_drop, max_sweeps, serial_below, det = opt
    ptr, idx, w, n = g
    return _core.run(ptr, idx, w, n, float(resolution), it, seed, threads, randomness, tolerance, tolerance_drop,
                     max_sweeps, serial_below, pin, det, workspace)


def quality(adjacency, labels, resolution=1.0):
    """Modularity with a resolution parameter: (1/2m) sum_ij (A_ij - resolution k_i k_j / 2m) [c_i == c_j]."""
    ptr, idx, w, n = _graph(adjacency)
    lab = np.unique(np.asarray(labels), return_inverse=True)[1].astype(np.int32).ravel()
    if lab.shape[0] != n:
        raise ValueError(f"{lab.shape[0]} labels for {n} vertices")
    return _core.score(ptr, idx, w, n, lab, float(resolution))
