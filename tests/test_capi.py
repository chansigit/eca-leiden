"""libeca_leiden.so (eca_leiden.h) through ctypes: the Python package's labels and quality bit for bit, its checks."""

import ctypes as C
import os

import numpy as np
import pytest
import scipy.sparse as sp

import eca_leiden as el
from test_eca_leiden import knn_graph

LIB = os.path.join(os.path.dirname(el.__file__), "libeca_leiden.so")
pytestmark = pytest.mark.skipif(
    not os.path.exists(LIB), reason="no libeca_leiden.so in this build"
)
P = np.ctypeslib.ndpointer


@pytest.fixture(scope="module")
def lib():
    L = C.CDLL(LIB)
    L.eca_leiden_version.restype = L.eca_leiden_init.restype = C.c_char_p
    L.eca_leiden_run.argtypes = [
        C.c_int32,
        P(np.int64),
        P(np.int32),
        P(np.float32),
        C.c_double,
        C.c_int,
        C.c_uint64,
        C.c_int,
        C.c_int,
        P(np.int32),
        C.c_char_p,
        C.c_int,
    ]
    L.eca_leiden_quality.argtypes = [
        C.c_int32,
        P(np.int64),
        P(np.int32),
        P(np.float32),
        P(np.int32),
        C.c_double,
        C.POINTER(C.c_double),
        C.c_char_p,
        C.c_int,
    ]
    return L


def run(lib, a, r=1.0, it=0, seed=0, threads=1, det=1):
    out, err = np.full(a.shape[0], -1, np.int32), C.create_string_buffer(200)
    rc = lib.eca_leiden_run(
        a.shape[0],
        a.indptr.astype(np.int64),
        a.indices.astype(np.int32),
        a.data.astype(np.float32),
        r,
        it,
        seed,
        threads,
        det,
        out,
        err,
        200,
    )
    return rc, out, err.value.decode()


def test_identity(lib):
    assert lib.eca_leiden_abi() == 1 and lib.eca_leiden_init() is None
    assert lib.eca_leiden_version().decode().split("+")[0] == el.__version__


@pytest.mark.parametrize("r", [0.5, 1.0, 5.0])
def test_as_python(lib, r):
    a = knn_graph()
    for seed in (0, 7):
        for threads in (
            1,
            4,
        ):  # deterministic: any threads; fast: one thread is reproducible
            ref = el.leiden(a, r, seed=seed, num_threads=threads, deterministic=True)
            rc, lab, _ = run(lib, a, r, seed=seed, threads=threads, det=1)
            assert rc == 0 and np.array_equal(lab, ref)
        rc, lab, _ = run(lib, a, r, it=2, seed=seed, det=0)
        assert rc == 0 and np.array_equal(
            lab, el.leiden(a, r, n_iterations=2, seed=seed, num_threads=1)
        )
        q = C.c_double()
        assert (
            lib.eca_leiden_quality(
                a.shape[0],
                a.indptr.astype(np.int64),
                a.indices,
                a.data,
                lab * 3 + 5,
                r,
                C.byref(q),
                None,
                0,
            )
            == 0
        )
        assert q.value == el.quality(a, lab, r)


def test_checks(lib):
    a = knn_graph(200, 5)
    b = a.copy()
    b.data[0] = -b.data[0]
    assert run(lib, b)[0] == 1 and "negative" in run(lib, b)[2]
    b = a.copy()
    b.data[0] = np.nan
    assert "non-finite" in run(lib, b)[2]
    b = a.copy()
    b.data[0] *= 2
    assert "symmetric" in run(lib, b)[2]
    b = a.copy()
    b.indices[:2] = b.indices[1::-1]
    assert "sorted" in run(lib, b)[2]
    b = a.copy()
    b.indices[0] = 10**6
    assert run(lib, b)[0] == 1
    b = a.copy()
    b.indptr[1] = b.indptr[2] + 1
    assert "non-decreasing" in run(lib, b)[2]
    assert (
        "resolution" in run(lib, a, r=0)[2] and "threads" in run(lib, a, threads=0)[2]
    )
    e = sp.csr_matrix((3, 3), dtype=np.float32)  # no edges: every vertex alone
    rc, lab, _ = run(lib, e)
    assert rc == 0 and sorted(lab) == [0, 1, 2]
