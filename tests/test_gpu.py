"""eca_leiden.gpu: skipped without a CUDA GPU of compute capability 7.0 or newer."""
import numpy as np
import pytest
import scipy.sparse as sp

import eca_leiden as el
from eca_leiden import gpu
from test_eca_leiden import connected, knn_graph, ring_of_cliques

pytestmark = pytest.mark.skipif(not gpu.available(), reason="no CUDA GPU this build runs on")


@pytest.mark.parametrize("det", [False, True])
def test_ring_of_cliques(det):
    lab = gpu.leiden(ring_of_cliques(), 1.0, deterministic=det)
    assert lab.dtype == np.int32 and lab.max() + 1 == 12
    assert all(len(set(lab[c * 6 : (c + 1) * 6])) == 1 for c in range(12))


@pytest.mark.parametrize("r", [0.5, 2.0, 10.0])
def test_deterministic_as_cpu(r):
    """The deterministic mode gives the CPU build's deterministic labels, on every call."""
    a = knn_graph()
    ws = gpu.Workspace()
    for seed in (0, 3):
        ref = el.leiden(a, r, seed=seed, num_threads=2, deterministic=True)
        assert np.array_equal(gpu.leiden(a, r, seed=seed, deterministic=True), ref)
        assert np.array_equal(gpu.leiden(a, r, seed=seed, deterministic=True, workspace=ws), ref)


def test_fast_mode_quality():
    """The fast mode's modularity is at the CPU build's level (seed noise aside)."""
    a = knn_graph()
    for r in (0.5, 2.0):
        q = np.mean([el.quality(a, gpu.leiden(a, r, seed=s), r) for s in range(4)])
        q0 = np.mean([el.quality(a, el.leiden(a, r, seed=s, num_threads=2, deterministic=True), r) for s in range(4)])
        assert q > q0 - 3e-3


def test_two_singletons_do_not_swap():
    a = sp.csr_matrix(np.array([[0, 1.0], [1.0, 0]]))
    for s in range(50):
        assert gpu.leiden(a, 1.0, seed=s, n_iterations=1, max_sweeps=1).max() == 0


@pytest.mark.parametrize("randomness", [1e-310, 0.0])
def test_tiny_randomness(randomness):
    a = sp.csr_matrix(np.array([[0, 2.0**59], [2.0**59, 0]]))
    for det in (False, True):
        assert gpu.leiden(a, 1.0, randomness=randomness, deterministic=det).tolist() == [0, 0]


def test_bad_input():
    c = knn_graph(300)
    for change, what in ((lambda m: m.data.__setitem__(3, np.nan), "finite"), (lambda m: m.data.__setitem__(3, -1), "negative")):
        m = c.copy()
        change(m)
        with pytest.raises(ValueError):
            gpu.leiden(m, 1.0)
    with pytest.raises(ValueError):
        gpu.leiden(sp.triu(c).tocsr(), 1.0)
    with pytest.raises(ValueError):
        gpu.leiden(c, 1.0, max_sweeps=-1)
    assert gpu.leiden(c, 1.0).max() >= 0  # still works after the errors


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cupy_input(dtype):
    """A CuPy matrix already on the GPU gives the labels its scipy copy gives."""
    cpx = pytest.importorskip("cupyx.scipy.sparse")
    a = knn_graph().astype(dtype)
    ref = gpu.leiden(a, 1.0, deterministic=True)
    assert np.array_equal(gpu.leiden(cpx.csr_matrix(a), 1.0, deterministic=True), ref)


def test_tuple_input():
    """CSR arrays as a tuple, on the host or the GPU: the matrix's labels; unsorted rows refused."""
    a = knn_graph()
    ref = gpu.leiden(a, 1.0, deterministic=True)
    t = (a.indptr, a.indices, a.data)
    assert np.array_equal(gpu.leiden(t, 1.0, deterministic=True), ref)
    assert np.array_equal(gpu.leiden_many(t, [1.0], deterministic=True)[1.0], ref)
    bad = a.indices.copy()
    bad[a.indptr[0]:a.indptr[1]] = bad[a.indptr[0]:a.indptr[1]][::-1]
    with pytest.raises(ValueError, match="sorted"):
        gpu.leiden((a.indptr, bad, a.data), 1.0)
    with pytest.raises(ValueError, match="indptr"):
        gpu.leiden((a.indptr[:-1], a.indices, a.data), 1.0)
    cp = pytest.importorskip("cupy")
    assert np.array_equal(gpu.leiden(tuple(cp.asarray(x) for x in t), 1.0, deterministic=True), ref)


def test_leiden_many():
    """leiden_many gives leiden()'s deterministic labels on the current GPU, on GPU 0 and on all GPUs at once."""
    a = knn_graph()
    rs = [0.5, 2.0, 1.0]
    ref = {r: gpu.leiden(a, r, seed=2, deterministic=True) for r in rs}
    for devices in (None, [0], "all"):
        got = gpu.leiden_many(a, rs, devices=devices, seed=2, deterministic=True)
        assert list(got) == rs and all(np.array_equal(got[r], ref[r]) for r in rs), devices
    with pytest.raises(ValueError):
        gpu.leiden_many(a, rs, devices=[0, 0])


def test_leiden_many_cupy():
    """CuPy input: copied to the other GPUs, same labels."""
    cpx = pytest.importorskip("cupyx.scipy.sparse")
    a = knn_graph()
    got = gpu.leiden_many(cpx.csr_matrix(a), [0.5, 2.0], devices="all", deterministic=True)
    assert all(np.array_equal(got[r], gpu.leiden(a, r, deterministic=True)) for r in got)


@pytest.mark.parametrize("det", [True, False])
def test_communities_connected(det):
    a = knn_graph(3000, 5)
    for r in (0.5, 2.0, 10.0, 50.0):
        assert connected(a, gpu.leiden(a, r, deterministic=det)), r


@pytest.mark.parametrize("env", [{"ELG_RELEASE_INPUT": "1"}, {"ELG_RELEASE_INPUT": "2"}, {"ELG_RELEASE_INPUT": "2", "ELG_SPILL": "1"}])
def test_memory_tiers_same_labels(env):
    """Input released above level 0, input read on the host, aggregates on the host: the CPU's labels.
    The tier is read once per process, so each runs in its own."""
    import os
    import subprocess
    import sys

    code = (
        "import sys, numpy as np, eca_leiden as el; from eca_leiden import gpu; sys.path.insert(0, sys.argv[1]);"
        "from test_eca_leiden import knn_graph; a = knn_graph()\n"
        "for r in (0.5, 2.0): assert np.array_equal(gpu.leiden(a, r, deterministic=True),"
        " el.leiden(a, r, num_threads=2, deterministic=True)), r"
    )
    here = os.path.dirname(os.path.abspath(__file__))
    subprocess.run([sys.executable, "-c", code, here], env={**os.environ, **env}, check=True)
