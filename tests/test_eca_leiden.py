import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import eca_leiden as el


def ring_of_cliques(cliques=12, size=6):
    """cliques of `size` vertices, clique i joined to clique i+1 by one edge."""
    rows, cols = [], []
    for c in range(cliques):
        b = c * size
        for i in range(size):
            for j in range(i + 1, size):
                rows.append(b + i), cols.append(b + j)
        rows.append(b), cols.append(((c + 1) % cliques) * size + 1)
    n = cliques * size
    a = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    return (a + a.T).tocsr()


def knn_graph(n=3000, k=10, seed=0):
    """A symmetric weighted kNN graph of a Gaussian mixture (weights exp(-d), max of the two directions)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(scale=5, size=(8, 10))[rng.integers(0, 8, n)] + rng.normal(size=(n, 10))
    d, i = cKDTree(x).query(x, k + 1)
    a = sp.csr_matrix((np.exp(-d[:, 1:]).ravel(), i[:, 1:].ravel(), np.arange(0, n * k + 1, k)), shape=(n, n))
    return a.maximum(a.T).tocsr().astype(np.float32)


def connected(a, labels):
    """Every community's vertices are joined by edges inside it."""
    c = a.tocoo()
    m = labels[c.row] == labels[c.col]
    inside = sp.csr_matrix((np.ones(m.sum()), (c.row[m], c.col[m])), shape=a.shape)
    return connected_components(inside, directed=False)[0] == labels.max() + 1


def test_ring_of_cliques():
    a = ring_of_cliques()
    lab = el.leiden(a, 1.0, num_threads=2)
    assert lab.max() + 1 == 12
    assert all(len(set(lab[c * 6 : (c + 1) * 6])) == 1 for c in range(12))


def test_labels_by_size_and_dtype():
    a = knn_graph(800)
    lab = el.leiden(a, 1.0, num_threads=1)
    assert lab.dtype == np.int32 and lab.shape == (800,)
    sizes = np.bincount(lab)
    assert (np.diff(sizes) <= 0).all()


@pytest.mark.parametrize("serial_below", [0, 2048])
def test_same_labels_for_any_thread_count(serial_below):
    a = knn_graph()
    for r in (0.5, 2.0):
        ref = el.leiden(a, r, seed=3, num_threads=1, serial_below=serial_below, deterministic=True)
        for t in (2, 3, 4):
            assert np.array_equal(el.leiden(a, r, seed=3, num_threads=t, serial_below=serial_below, deterministic=True), ref)


def test_same_labels_on_every_build():
    """Deterministic mode: every build this CPU runs gives the same labels (integer weights, no FMA contraction)."""
    from eca_leiden import _core

    a = knn_graph()
    here = _core.build()
    runs = [b for b in ("sse2", "avx2", "znver2", "avx512", "skx", "znver4") if _core.use_build(b)]
    try:
        assert "sse2" in runs and len(runs) >= 2
        for r in (0.5, 2.0):
            _core.use_build("sse2")
            ref = el.leiden(a, r, seed=5, num_threads=1, deterministic=True)
            for b in runs:
                _core.use_build(b)
                for t in (1, 3):
                    assert np.array_equal(el.leiden(a, r, seed=5, num_threads=t, deterministic=True), ref), (b, t)
    finally:
        _core.use_build(here)


def test_fast_mode():
    """One thread: the same labels for a seed. Several: about the deterministic mode's quality."""
    a = knn_graph()
    for r in (0.5, 2.0):
        one = el.leiden(a, r, seed=2, num_threads=1)
        assert np.array_equal(el.leiden(a, r, seed=2, num_threads=1), one)
        det = el.quality(a, el.leiden(a, r, seed=2, num_threads=4, deterministic=True), r)
        for lab in (one, el.leiden(a, r, seed=2, num_threads=4)):
            assert el.quality(a, lab, r) >= det - 0.005, (r, el.quality(a, lab, r), det)


def test_unsorted_rows():
    """Rows out of order (or with duplicates) are sorted and summed, as scipy's canonical form."""
    a = knn_graph(800)
    ref = el.leiden(a, 1.0, num_threads=1)
    b = a.copy()
    for u in range(0, 800, 7):  # reverse some rows
        s, e = b.indptr[u], b.indptr[u + 1]
        b.indices[s:e], b.data[s:e] = b.indices[s:e][::-1].copy(), b.data[s:e][::-1].copy()
    b = sp.csr_matrix((b.data, b.indices, b.indptr), shape=b.shape)
    assert np.array_equal(el.leiden(b, 1.0, num_threads=2, deterministic=True), el.leiden(a, 1.0, num_threads=2, deterministic=True))
    assert np.array_equal(el.leiden(b, 1.0, num_threads=1), ref)


def test_quality_matches_igraph():
    ig = pytest.importorskip("igraph")
    a = knn_graph(1500)
    lab = el.leiden(a, 1.5, num_threads=2)
    u = sp.triu(a).tocoo()
    g = ig.Graph(n=a.shape[0], edges=list(zip(u.row.tolist(), u.col.tolist())))
    want = g.modularity(lab.tolist(), weights=u.data.astype(float).tolist(), resolution=1.5)
    assert abs(el.quality(a, lab, 1.5) - want) < 1e-6


def test_quality_against_igraph_leiden():
    """At least igraph's two-iteration Leiden's quality, within its own seed spread."""
    ig = pytest.importorskip("igraph")
    import random

    a = knn_graph(3000)
    u = sp.triu(a).tocoo()
    g = ig.Graph(n=a.shape[0], edges=list(zip(u.row.tolist(), u.col.tolist())))
    g.es["weight"] = u.data.astype(float).tolist()
    for r in (0.5, 1.0, 3.0):
        q = []
        for s in range(3):
            ig.set_random_number_generator(random.Random(s))
            p = g.community_leiden(objective_function="modularity", weights="weight", resolution=r, beta=0.01, n_iterations=2)
            q.append(g.modularity(p.membership, weights="weight", resolution=r))
        ours = el.quality(a, el.leiden(a, r, num_threads=2), r)
        assert ours >= min(q) - 0.002, (r, ours, q)


def test_edgeless_and_empty():
    assert np.array_equal(el.leiden(sp.csr_matrix((5, 5)), num_threads=1), np.arange(5))
    assert el.leiden(sp.csr_matrix((0, 0)), num_threads=1).shape == (0,)


def test_bad_input():
    a = ring_of_cliques()
    with pytest.raises(ValueError):
        el.leiden(sp.csr_matrix(np.ones((3, 4))), num_threads=1)
    for T in (1, 4):
        for half in (sp.triu, sp.tril):  # mirrors missing above, or below the diagonal
            with pytest.raises(ValueError, match="symmetric"):
                el.leiden(half(a).tocsr(), num_threads=T)
        b = a.copy()
        b.data[0] *= 2  # the mirror edge keeps its weight
        with pytest.raises(ValueError, match="symmetric"):
            el.leiden(b, num_threads=T)
        b.data[0] = -1
        with pytest.raises(ValueError, match="negative"):
            el.leiden(b, num_threads=T)
        b.data[0] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            el.leiden(b, num_threads=T)
        b = a.copy()
        b.indices[0] = a.shape[0] + 5
        with pytest.raises(ValueError, match="out of range"):
            el.leiden(sp.csr_matrix((b.data, b.indices, b.indptr), shape=a.shape), num_threads=T)
    with pytest.raises(ValueError):
        el.leiden(a, 0.0, num_threads=1)
    with pytest.raises(TypeError):
        el.leiden(a)  # num_threads is required


def test_default_iterations():
    assert [el.default_iterations(r) for r in (0.1, 0.5, 0.99, 1.0, 2.0, 10.0)] == [2, 2, 2, 3, 3, 3]


def test_leiden_many_is_leiden_one_by_one():
    a = knn_graph(3000)
    rs = [2.0, 0.3, 1.0, 0.3, 5.0]
    for threads in (1, 3, 8):
        many = el.leiden_many(a, rs, seed=4, num_threads=threads, deterministic=True)
        assert list(many) == [2.0, 0.3, 1.0, 5.0]
        for r, lab in many.items():
            assert (lab == el.leiden(a, r, seed=4, num_threads=1, deterministic=True)).all()
    for r, lab in el.leiden_many(a, rs, seed=4, num_threads=4).items():  # fast: one thread per resolution
        assert (lab == el.leiden(a, r, seed=4, num_threads=1)).all()
    with pytest.raises(ValueError):
        el.leiden_many(a, [1.0, 0.0], num_threads=2)


def test_workspace_same_labels():
    """A Workspace kept across calls (other graphs, sizes, threads, modes, builds) changes no label."""
    from eca_leiden import _core

    big, small, ring = knn_graph(3000), knn_graph(500, seed=1), ring_of_cliques()
    ws = el.Workspace()
    here = _core.build()
    runs = [b for b in ("sse2", "avx2", "avx512") if _core.use_build(b)]
    try:
        for b in runs:
            _core.use_build(b)
            for a, r, t, det in [(big, 2.0, 3, True), (small, 0.5, 1, False), (ring, 1.0, 2, True), (big, 0.5, 1, False),
                                 (big, 1.0, 4, True), (small, 3.0, 2, True)]:
                ref = el.leiden(a, r, seed=6, num_threads=t, deterministic=det)
                assert np.array_equal(el.leiden(a, r, seed=6, num_threads=t, deterministic=det, workspace=ws), ref), (b, r, t)
    finally:
        _core.use_build(here)
    with pytest.raises(TypeError):
        el.leiden(small, 1.0, num_threads=1, workspace=object())


@pytest.mark.parametrize("det", [True, False])
def test_communities_connected(det):
    """A community the levels leave in pieces is split into them (docs/experiments.md 55)."""
    a = knn_graph(3000, 5)
    for r in (0.5, 2.0, 10.0, 50.0):
        assert connected(a, el.leiden(a, r, num_threads=4, deterministic=det)), r


def test_import_keeps_cpu_mask():
    """OMP_PROC_BIND set: loading the core (libgomp) must not leave the process on one CPU"""
    import os
    import subprocess
    import sys
    if not hasattr(os, "sched_getaffinity") or len(os.sched_getaffinity(0)) < 2:
        pytest.skip("needs two CPUs")
    code = "import os; a = os.sched_getaffinity(0); import eca_leiden; print(a == os.sched_getaffinity(0))"
    env = dict(os.environ, OMP_PROC_BIND="close")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "True"
