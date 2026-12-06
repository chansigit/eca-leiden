"""eca-leiden on an NVIDIA GPU (CUDA): the same Leiden as eca_leiden.leiden, its work spread over the GPU.

    from eca_leiden import gpu
    labels = gpu.leiden(connectivities, resolution=1.0, seed=0)

The adjacency may be a scipy sparse matrix (copied to the GPU) or a CuPy sparse matrix already there (no copy). Needs
only the NVIDIA driver (the CUDA runtime is linked into libeca_leiden_gpu.so); CuPy only for CuPy input. One call at a
time per Workspace.
"""

import ctypes
import os
import threading

import numpy as np

from . import _BAD, _graph, default_iterations

__all__ = ["leiden", "Workspace", "available"]

_lib = None
_load_lock = threading.Lock()


def _load():
    global _lib
    with _load_lock:
        if _lib is None:
            lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libeca_leiden_gpu.so"))
            c = ctypes
            lib.elg_error.restype = c.c_char_p
            lib.elg_device_count.restype = c.c_int
            lib.elg_usable.restype = c.c_int
            lib.elg_work_new.restype = c.c_void_p
            lib.elg_work_free.argtypes = [c.c_void_p]
            lib.elg_leiden.restype = c.c_int
            lib.elg_leiden.argtypes = [c.c_int, c.c_void_p, c.c_void_p, c.c_void_p, c.c_int, c.c_int, c.c_double,
                                       c.c_int, c.c_uint64, c.c_double, c.c_double, c.c_double, c.c_int, c.c_int,
                                       c.c_void_p, c.c_void_p, c.c_void_p]
            lib.elg_check.restype = c.c_int
            lib.elg_check.argtypes = [c.c_int, c.c_void_p, c.c_void_p, c.c_void_p, c.c_int, c.c_void_p]
            _lib = lib
    return _lib


def available():
    """True when the library loads and the current GPU can run it (compute capability 7.0 or newer in the wheels)."""
    try:
        lib = _load()
        return lib.elg_device_count() > 0 and lib.elg_usable() == 1
    except OSError:
        return False


class Workspace:
    """The GPU memory of one call kept for the next (calls in a row on one graph). Belongs to the GPU of its first
    call. One call at a time."""

    def __init__(self):
        self._p = _load().elg_work_new()
        if not self._p:
            raise MemoryError("eca_leiden.gpu.Workspace")
        self._lock = threading.Lock()

    def __del__(self):
        p, self._p = getattr(self, "_p", None), None
        if p and _lib is not None:
            _lib.elg_work_free(p)


_LIMIT = 2**30  # vertices and edges: 32-bit table sizes and loop counters in the kernels (and about the H100's memory)


def _device_graph(a, ws):
    """(ptr int64, idx int32, w float32/64, n) of a CuPy sparse matrix on the device, checked there as _graph checks a
    host matrix (rows not strictly increasing: sorted and summed, then checked again)."""
    import cupy as cp
    import cupyx.scipy.sparse as cpx

    a = cpx.csr_matrix(a)
    n = a.shape[0]
    if a.shape[1] != n:
        raise ValueError(f"adjacency must be square, got {a.shape}")
    if n > _LIMIT or a.nnz > _LIMIT:
        raise ValueError("the GPU build takes at most 2**30 vertices and 2**30 edges")
    if a.indices.dtype != cp.int32 and a.nnz and (int(a.indices.min()) < 0 or int(a.indices.max()) >= n):
        raise ValueError(_BAD[4])  # before narrowing to int32
    for sort in (False, True):
        if sort:
            a = a.copy()
            a.has_canonical_format = False
            a.sum_duplicates()
        ptr = cp.ascontiguousarray(a.indptr, dtype=cp.int64)
        idx = cp.ascontiguousarray(a.indices, dtype=cp.int32)
        w = cp.ascontiguousarray(a.data if a.data.dtype in (cp.float32, cp.float64) else a.data.astype(cp.float64))
        cp.cuda.get_current_stream().synchronize()  # the library's stream waits for the legacy default stream only
        bad = _lib.elg_check(n, ptr.data.ptr, idx.data.ptr, w.data.ptr, int(w.dtype == cp.float64), ws._p)
        if bad < 0:
            raise RuntimeError("eca_leiden.gpu: " + _lib.elg_error().decode())
        if bad != 5:
            break
    if bad:
        raise ValueError("adjacency indptr is not 0 rising to nnz" if bad == 6 else _BAD[bad])
    return ptr, idx, w, n


def leiden(adjacency, resolution=1.0, *, n_iterations=None, seed=0, randomness=0.01, tolerance=1e-4,
           tolerance_drop=10.0, max_sweeps=6, deterministic=False, workspace=None, return_stats=False):
    """Leiden communities of a symmetric weighted graph on the current CUDA device; arguments as eca_leiden.leiden
    (no threads). Labels: numpy int32, 0 = the largest community."""
    if not resolution > 0:
        raise ValueError("resolution must be > 0")
    it = default_iterations(resolution) if n_iterations is None else int(n_iterations)
    if not 1 <= it < 2**31:
        raise ValueError("n_iterations must be >= 1 (and below 2**31)")
    if not 0 <= int(max_sweeps) < 2**31:
        raise ValueError("max_sweeps must be >= 0 (and below 2**31)")
    lib = _load()
    on_device = type(adjacency).__module__.startswith("cupyx")
    ws = workspace if workspace is not None else Workspace()
    if not ws._lock.acquire(blocking=False):
        raise RuntimeError("this Workspace is in use by another call")
    try:
        if on_device:
            ptr, idx, w, n = _device_graph(adjacency, ws)
            pp, pi, pw = ptr.data.ptr, idx.data.ptr, w.data.ptr
        else:
            ptr, idx, w, n = _graph(adjacency, os.cpu_count() or 1)
            if n > _LIMIT or ptr[-1] > _LIMIT:
                raise ValueError("the GPU build takes at most 2**30 vertices and 2**30 edges")
            pp, pi, pw = ptr.ctypes.data, idx.ctypes.data, w.ctypes.data
        out = np.empty(n, dtype=np.int32)
        stats = np.zeros(4, dtype=np.float64)
        rc = lib.elg_leiden(int(n), pp, pi, pw, int(w.dtype == np.float64), int(on_device), float(resolution), it,
                            int(seed) & (2**64 - 1), float(randomness), float(tolerance), float(tolerance_drop),
                            int(max_sweeps), int(bool(deterministic)), out.ctypes.data, ws._p, stats.ctypes.data)
    finally:
        ws._lock.release()
    if rc != 0:
        raise RuntimeError("eca_leiden.gpu: " + lib.elg_error().decode())
    if return_stats:
        return out, dict(levels=int(stats[0]), sweeps=int(stats[1]), rounds=int(stats[2]), seconds=stats[3])
    return out
