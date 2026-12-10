"""eca_leiden.gpu's memory tiers, each in its own process (the tier is read once per process). This module creates no
CUDA context itself: GPUs in exclusive-process mode (Sherlock's gpu partition) serve one process at a time, and
test_gpu.py's checks hold one; there these tests skip in a whole-suite run, run this module alone."""

import os
import subprocess
import sys

import pytest

from eca_leiden import gpu
from test_eca_leiden import knn_graph

HERE = os.path.dirname(os.path.abspath(__file__))
COUNT = (
    gpu._load().elg_device_count()
    if os.path.exists(
        os.path.join(os.path.dirname(gpu.__file__), "libeca_leiden_gpu.so")
    )
    else 0
)
pytestmark = pytest.mark.skipif(COUNT < 1, reason="no CUDA GPU")
HEAD = (
    "import sys, numpy as np, eca_leiden as el; from eca_leiden import gpu; sys.path.insert(0, sys.argv[1]);"
    "from test_eca_leiden import knn_graph; a = knn_graph()\n"
)


def run(code, env):
    p = subprocess.run(
        [sys.executable, "-c", HEAD + code, HERE],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
    )
    if "busy or unavailable" in p.stderr:
        pytest.skip(
            "the GPU is held by another process (exclusive-process mode): run this module alone"
        )
    assert p.returncode == 0, p.stderr[-2000:]
    return p.stderr


@pytest.mark.parametrize(
    "env",
    [
        {"ELG_RELEASE_INPUT": "1"},
        {"ELG_RELEASE_INPUT": "2"},
        {"ELG_RELEASE_INPUT": "2", "ELG_SPILL": "1"},
    ],
)
def test_memory_tiers_same_labels(env):
    """Input released above level 0, input read on the host, aggregates on the host: the CPU's labels."""
    run(
        "for r in (0.5, 2.0): assert np.array_equal(gpu.leiden(a, r, deterministic=True),"
        " el.leiden(a, r, num_threads=2, deterministic=True)), r",
        env,
    )


def test_devices_peer_memory():
    """devices=[0, 1]: the input and every aggregate on GPU 1 (forced), the CPU's labels; the caller's current GPU
    back after the call."""
    if COUNT < 2:
        pytest.skip("one GPU")
    err = run(
        "for r in (0.5, 2.0): assert np.array_equal(gpu.leiden(a, r, deterministic=True, devices=[0, 1]),"
        " el.leiden(a, r, num_threads=2, deterministic=True)), r\n"
        "assert gpu._lib.elg_get_device() == 0",
        {"ELG_RELEASE_INPUT": "2", "ELG_SPILL": "1", "ECA_LEIDEN_VERBOSE": "1"},
    )
    assert "on GPU 1" in err and "on the host" not in err


def test_devices_checked():
    with pytest.raises(ValueError):
        gpu.leiden(knn_graph(200, 5), devices=[0, 0])
    with pytest.raises(ValueError):
        gpu.leiden(knn_graph(200, 5), devices=[COUNT])
