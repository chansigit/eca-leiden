"""eca-leiden on an NVIDIA GPU (CUDA): the same Leiden as eca_leiden.leiden, its work spread over the GPU.

    from eca_leiden import gpu
    labels = gpu.leiden(connectivities, resolution=1.0, seed=0)

The adjacency may be a scipy sparse matrix (copied to the GPU), a CuPy sparse matrix already there (no copy), or its
CSR arrays as a tuple (any size). Needs
only the NVIDIA driver (the CUDA runtime is linked into libeca_leiden_gpu.so); CuPy only for CuPy input. One call at a
time per Workspace.
"""

import ctypes
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import _BAD, _core, _graph, default_iterations

__all__ = ["leiden", "leiden_many", "Workspace", "available"]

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
            lib.elg_set_device.restype = c.c_int
            lib.elg_set_device.argtypes = [c.c_int]
            lib.elg_get_device.restype = c.c_int
            lib.elg_usable.restype = c.c_int
            lib.elg_work_new.restype = c.c_void_p
            lib.elg_work_free.argtypes = [c.c_void_p]
            lib.elg_work_peers.argtypes = [c.c_void_p, c.c_void_p, c.c_int]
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


_LIMIT = 2**30  # vertices: 32-bit loop counters in the kernels; edges: as many as the GPU's memory holds


def _device_graph(a, ws):
    """(ptr int64, idx int32, w float32/64, n) of a CuPy sparse matrix on the device, checked there as _graph checks a
    host matrix (rows not strictly increasing: sorted and summed, then checked again)."""
    import cupy as cp
    import cupyx.scipy.sparse as cpx

    a = cpx.csr_matrix(a)
    n = a.shape[0]
    if a.shape[1] != n:
        raise ValueError(f"adjacency must be square, got {a.shape}")
    if n > _LIMIT:
        raise ValueError("the GPU build takes at most 2**30 vertices")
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


def _iterations(resolution, n_iterations, max_sweeps):
    if not resolution > 0:
        raise ValueError("resolution must be > 0")
    it = default_iterations(resolution) if n_iterations is None else int(n_iterations)
    if not 1 <= it < 2**31:
        raise ValueError("n_iterations must be >= 1 (and below 2**31)")
    if not 0 <= int(max_sweeps) < 2**31:
        raise ValueError("max_sweeps must be >= 0 (and below 2**31)")
    return it


def _on_device(adjacency):
    return type(adjacency).__module__.startswith("cupyx")


def _arrays(t, ws):
    """(ptr, idx, w, n) of an (indptr, indices, data) tuple of NumPy or CuPy arrays, checked; True when on the GPU"""
    ptr, idx, w = t
    n = len(ptr) - 1
    if n < 0:
        raise ValueError("indptr is empty")
    if n > _LIMIT:
        raise ValueError("the GPU build takes at most 2**30 vertices")
    gpu = type(ptr).__module__.startswith("cupy")
    if gpu:
        import cupy as xp
    else:
        xp = np
    if not (len(idx) == len(w) == int(ptr[-1]) and int(ptr[0]) == 0):
        raise ValueError("adjacency indptr is not 0 rising to nnz")
    if idx.dtype != np.int32 and len(idx) and (int(idx.min()) < 0 or int(idx.max()) >= n):
        raise ValueError(_BAD[4])  # before narrowing to int32
    ptr = xp.ascontiguousarray(ptr, dtype=xp.int64)
    idx = xp.ascontiguousarray(idx, dtype=xp.int32)
    w = xp.ascontiguousarray(w if w.dtype in (xp.float32, xp.float64) else w.astype(xp.float64))
    if gpu:
        xp.cuda.get_current_stream().synchronize()
        bad = _lib.elg_check(n, ptr.data.ptr, idx.data.ptr, w.data.ptr, int(w.dtype == xp.float64), ws._p)
        if bad < 0:
            raise RuntimeError("eca_leiden.gpu: " + _lib.elg_error().decode())
    else:
        bad = 6 if n and (np.diff(ptr) < 0).any() else _core.verify(ptr, idx, w, n, os.cpu_count() or 1)
    if bad:
        raise ValueError("adjacency indptr is not 0 rising to nnz" if bad == 6 else
                         _BAD[bad] + (" (rows of an (indptr, indices, data) tuple must be sorted, without duplicates)"
                                      if bad == 5 else ""))
    return (ptr, idx, w, n), gpu


def _input(adjacency, ws):
    """the checked graph (ptr, idx, w, n) and True when it is on the GPU"""
    if isinstance(adjacency, tuple):
        return _arrays(adjacency, ws)
    if _on_device(adjacency):
        return _device_graph(adjacency, ws), True
    return _host_graph(adjacency), False


def _host_graph(adjacency):
    g = _graph(adjacency, os.cpu_count() or 1)
    if g[3] > _LIMIT:
        raise ValueError("the GPU build takes at most 2**30 vertices")
    return g


def _call(g, on_device, resolution, it, seed, randomness, tolerance, tolerance_drop, max_sweeps, deterministic, ws,
          device=None):
    """one run on the checked graph g = (ptr, idx, w, n), host or device arrays; device: made current first"""
    lib = _lib
    ptr, idx, w, n = g
    if device is not None and lib.elg_set_device(device) != 0:
        raise RuntimeError("eca_leiden.gpu: " + lib.elg_error().decode())
    pp, pi, pw = (ptr.data.ptr, idx.data.ptr, w.data.ptr) if on_device else (ptr.ctypes.data, idx.ctypes.data,
                                                                             w.ctypes.data)
    out = np.empty(n, dtype=np.int32)
    stats = np.zeros(4, dtype=np.float64)
    if not ws._lock.acquire(blocking=False):
        raise RuntimeError("this Workspace is in use by another call")
    try:
        rc = lib.elg_leiden(int(n), pp, pi, pw, int(w.dtype == np.float64), int(on_device), float(resolution), it,
                            int(seed) & (2**64 - 1), float(randomness), float(tolerance), float(tolerance_drop),
                            int(max_sweeps), int(bool(deterministic)), out.ctypes.data, ws._p, stats.ctypes.data)
    finally:
        ws._lock.release()
    if rc != 0:
        msg = lib.elg_error().decode()
        if msg.startswith("out of GPU memory"):  # Workspace sizes measured in docs/experiments.md 65, 68
            m = int(ptr[-1])
            per = 30 if m >= 2**26 else 60
            msg += (f"; a call takes about {per} B per stored edge besides its input, here {m * per / 2**30:.1f} GiB:"
                    " a larger GPU, or eca_leiden.leiden on the CPU")
        raise RuntimeError("eca_leiden.gpu: " + msg)
    return out, stats


def leiden(adjacency, resolution=1.0, *, n_iterations=None, seed=0, randomness=0.01, tolerance=1e-4,
           tolerance_drop=10.0, max_sweeps=6, deterministic=False, workspace=None, return_stats=False, devices=None):
    """Leiden communities of a symmetric weighted graph on the current CUDA device; arguments as eca_leiden.leiden
    (no threads). Labels: numpy int32, 0 = the largest community.

    adjacency: a scipy sparse matrix (copied to the GPU), a CuPy sparse matrix (used where it is), or the CSR arrays
    as an (indptr, indices, data) tuple of NumPy or CuPy arrays, rows sorted without duplicates: the way in for more
    than 2**31 edges, which CuPy's sparse matrices cannot hold (and scipy's hold with 64-bit indices only).

    devices: GPU numbers or None (the current GPU). The first one computes (the current GPU for the call); when a
    host input does not fit on it, the input and the aggregate graphs go to the others' memory (peer access) before
    host memory. Labels as on one GPU; worth it with fast links between the GPUs (two H100 SXM: the 95.6 million cell
    graph 22.7 s against 160 s with host memory, docs/experiments.md 72)."""
    it = _iterations(resolution, n_iterations, max_sweeps)
    lib = _load()
    devs = None
    if devices is not None:
        count = lib.elg_device_count()
        devs = [int(d) for d in devices]
        if not devs or len(set(devs)) < len(devs) or not all(0 <= d < count for d in devs):
            raise ValueError(f"devices must be distinct GPU numbers below {count} or None; got {devices!r}")
        if len(devs) > 1 and _on_device(adjacency):
            raise ValueError("devices: more than one GPU for a host input only (a CuPy input stays where it is)")
    ws = workspace if workspace is not None else Workspace()
    peers = np.array(devs[1:] if devs else [], dtype=np.int32)
    home = lib.elg_get_device() if devs else None
    if devs and (home < 0 or lib.elg_set_device(devs[0]) != 0):
        raise RuntimeError("eca_leiden.gpu: " + lib.elg_error().decode())
    try:
        if not ws._lock.acquire(blocking=False):
            raise RuntimeError("this Workspace is in use by another call")
        try:
            lib.elg_work_peers(ws._p, peers.ctypes.data, len(peers))
            g, on_device = _input(adjacency, ws)
        finally:
            ws._lock.release()
        out, stats = _call(g, on_device, resolution, it, seed, randomness, tolerance, tolerance_drop, max_sweeps,
                           deterministic, ws)
    finally:
        if devs:
            lib.elg_set_device(home)  # the caller's current GPU back
    if return_stats:
        return out, dict(levels=int(stats[0]), sweeps=int(stats[1]), rounds=int(stats[2]), seconds=stats[3])
    return out


def leiden_many(adjacency, resolutions, *, devices=None, n_iterations=None, seed=0, randomness=0.01, tolerance=1e-4,
                tolerance_drop=10.0, max_sweeps=6, deterministic=False):
    """{resolution: labels} for several resolutions of one graph, shared out among GPUs: one thread per GPU, each with
    its own copy of the graph (CuPy input: copied to the other GPUs once) and its own Workspace, takes the next
    resolution until none is left. devices: GPU numbers, "all", or None (the current GPU). Arguments otherwise as
    leiden(); each resolution's labels are leiden()'s: the same in deterministic mode on every GPU, of the same
    quality in the fast mode."""
    rs = [float(r) for r in resolutions]
    its = {r: _iterations(r, n_iterations, max_sweeps) for r in rs}
    lib = _load()
    count = lib.elg_device_count()
    devs = [None] if devices is None else list(range(count)) if devices == "all" else [int(d) for d in devices]
    if not devs or len(set(devs)) < len(devs) or any(d is not None and not 0 <= d < count for d in devs):
        raise ValueError(f"devices must be distinct GPU numbers below {count}, 'all' or None; got {devices!r}")
    first = adjacency[0] if isinstance(adjacency, tuple) else getattr(adjacency, "data", None)
    home = None
    if type(first).__module__.startswith("cupy"):
        import cupy as cp

        home = first.device.id
        with cp.cuda.Device(home):
            lib.elg_set_device(home)
            g, on_device = _input(adjacency, Workspace())
            cp.cuda.get_current_stream().synchronize()
    else:
        g, on_device = _input(adjacency, None)
    todo = iter(sorted(set(rs), reverse=True))  # higher resolutions run more iterations: start them first
    out = {}

    def work(d):
        gd = g
        if on_device and d is not None and d != home:
            with cp.cuda.Device(d):
                gd = tuple(cp.asarray(x) for x in g[:3]) + (g[3],)
                cp.cuda.get_current_stream().synchronize()
        ws = Workspace()
        for r in todo:  # next() on a shared iterator is atomic under the GIL; ctypes calls run without it
            out[r] = _call(gd, on_device, r, its[r], seed, randomness, tolerance, tolerance_drop, max_sweeps,
                           deterministic, ws, device=home if on_device and d is None else d)[0]

    with ThreadPoolExecutor(len(devs)) as ex:
        for f in [ex.submit(work, d) for d in devs]:
            f.result()
    return {r: out[r] for r in rs}
