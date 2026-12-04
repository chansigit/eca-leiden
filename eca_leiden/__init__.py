"""eca-leiden: Leiden clustering (modularity with a resolution parameter) on a weighted graph, multithreaded.

    labels = eca_leiden.leiden(connectivities, resolution=1.0, seed=0, num_threads=16)

The result depends on the seed, not on the number of threads.
"""

import numpy as np
import scipy.sparse as sp

from . import _core

__version__ = "0.1.0"
__all__ = ["leiden", "quality", "default_iterations"]


def default_iterations(resolution):
    """Full Leiden runs for a resolution when n_iterations is None: 2 below resolution 1, 3 from 1 on
    (docs/experiments.md, section 9: a third run adds 0.001-0.003 from r 1 on, next to nothing below)."""
    return 2 if resolution < 1 else 3


def _graph(adjacency):
    """(indptr int64, indices int32, data float32/float64, n) of a square, symmetric, finite, non-negative matrix."""
    a = adjacency if sp.issparse(adjacency) else sp.csr_matrix(adjacency)
    a = sp.csr_matrix(a)
    if a.shape[0] != a.shape[1]:
        raise ValueError(f"adjacency must be square, got {a.shape}")
    if a.shape[0] >= 2**31 - 1:
        raise ValueError("at most 2**31 - 2 vertices")
    if not a.has_canonical_format:
        a = a.copy()
        a.sum_duplicates()
    if a.dtype not in (np.float32, np.float64):
        a = a.astype(np.float64)
    if not np.isfinite(a.data).all():
        raise ValueError("adjacency has non-finite weights")
    if (a.data < 0).any():
        raise ValueError("adjacency has negative weights")
    if (a != a.T).nnz:
        raise ValueError("adjacency must be symmetric")
    return (np.ascontiguousarray(a.indptr, dtype=np.int64), np.ascontiguousarray(a.indices, dtype=np.int32),
            np.ascontiguousarray(a.data), a.shape[0])


def leiden(adjacency, resolution=1.0, *, n_iterations=None, seed=0, num_threads, randomness=0.01,
           tolerance=1e-4, tolerance_drop=10.0, max_sweeps=20, serial_below=2048, pin_threads=True,
           return_stats=False):
    """Leiden communities of a symmetric weighted graph (scipy sparse; scanpy's obsp["connectivities"]).

    Optimises modularity with a resolution parameter, as scanpy's sc.tl.leiden(flavor="igraph") and
    igraph's community_leiden(objective_function="modularity") do. Labels are int32, 0 = the largest community.

    n_iterations: full Leiden runs, each starting from the previous one's result (None: default_iterations).
    randomness: refinement randomness (igraph's beta), edge-weight units; 0 = always the best part.
    num_threads: required. Same seed, same labels, whatever the number of threads.
    """
    if not resolution > 0:
        raise ValueError("resolution must be > 0")
    if int(num_threads) < 1:
        raise ValueError("num_threads must be >= 1")
    it = default_iterations(resolution) if n_iterations is None else int(n_iterations)
    if it < 1:
        raise ValueError("n_iterations must be >= 1")
    ptr, idx, w, n = _graph(adjacency)
    labels, stats = _core.run(ptr, idx, w, n, float(resolution), it, int(seed) & (2**64 - 1), int(num_threads),
                              float(randomness), float(tolerance), float(tolerance_drop), int(max_sweeps),
                              int(serial_below), bool(pin_threads))
    return (labels, dict(zip(("levels", "sweeps", "seconds"), stats))) if return_stats else labels


def quality(adjacency, labels, resolution=1.0):
    """Modularity with a resolution parameter: (1/2m) sum_ij (A_ij - resolution k_i k_j / 2m) [c_i == c_j]."""
    ptr, idx, w, n = _graph(adjacency)
    lab = np.unique(np.asarray(labels), return_inverse=True)[1].astype(np.int32).ravel()
    if lab.shape[0] != n:
        raise ValueError(f"{lab.shape[0]} labels for {n} vertices")
    return _core.score(ptr, idx, w, n, lab, float(resolution))
