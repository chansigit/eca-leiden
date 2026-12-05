# cython: language_level=3, boundscheck=False, wraparound=False
# distutils: language = c++
from libc.stdint cimport int32_t, int64_t, uint64_t
from libcpp cimport bool as cbool

import numpy as np


cdef extern from "eca_leiden.hpp" namespace "el":
    cdef cppclass Params:
        double resolution
        int iterations
        uint64_t seed
        int threads
        double randomness
        double tolerance
        double tolerance_drop
        int max_sweeps
        int32_t serial_below
        cbool pin
        cbool deterministic

    cdef cppclass Stats:
        int levels, sweeps
        double seconds

    Stats leiden[W](int32_t n, const int64_t* ptr, const int32_t* idx, const W* w, const Params& p, int32_t* out) nogil
    int check[W](int32_t n, const int64_t* ptr, const int32_t* idx, const W* w, int threads) nogil
    double quality[W](int32_t n, const int64_t* ptr, const int32_t* idx, const W* w, const int32_t* labels,
                      double resolution) nogil
    const char* arch()
    cbool use_arch(const char* name)


def run(const int64_t[::1] ptr, const int32_t[::1] idx, w, int32_t n, double resolution, int iterations,
        uint64_t seed, int threads, double randomness, double tolerance, double tolerance_drop, int max_sweeps,
        int32_t serial_below, bint pin, bint deterministic):
    """Labels (int32, 0 = largest community) and (levels, sweeps, seconds). w: float32 or float64, C-contiguous."""
    cdef Params p
    p.resolution = resolution
    p.iterations = iterations
    p.seed = seed
    p.threads = threads
    p.randomness = randomness
    p.tolerance = tolerance
    p.tolerance_drop = tolerance_drop
    p.max_sweeps = max_sweeps
    p.serial_below = serial_below
    p.pin = pin
    p.deterministic = deterministic
    out = np.empty(n, dtype=np.int32)
    cdef int32_t[::1] o = out
    cdef const float[::1] wf
    cdef const double[::1] wd
    cdef Stats st
    cdef int32_t* op = &o[0] if n > 0 else NULL
    if w.dtype == np.float32:
        wf = w
        with nogil:
            st = leiden[float](n, &ptr[0], &idx[0] if idx.shape[0] else NULL, &wf[0] if wf.shape[0] else NULL, p, op)
    else:
        wd = w
        with nogil:
            st = leiden[double](n, &ptr[0], &idx[0] if idx.shape[0] else NULL, &wd[0] if wd.shape[0] else NULL, p, op)
    return out, (st.levels, st.sweeps, st.seconds)


def score(const int64_t[::1] ptr, const int32_t[::1] idx, w, int32_t n, const int32_t[::1] labels, double resolution):
    cdef const float[::1] wf
    cdef const double[::1] wd
    cdef double q
    if n == 0:
        return 0.0
    if w.dtype == np.float32:
        wf = w
        with nogil:
            q = quality[float](n, &ptr[0], &idx[0] if idx.shape[0] else NULL, &wf[0] if wf.shape[0] else NULL,
                               &labels[0], resolution)
    else:
        wd = w
        with nogil:
            q = quality[double](n, &ptr[0], &idx[0] if idx.shape[0] else NULL, &wd[0] if wd.shape[0] else NULL,
                                &labels[0], resolution)
    return q


def build():
    """The build of the C++ core in use (one per CPU family)."""
    return arch().decode()


def use_build(str name):
    """Switch to another build (tests, benchmarks); False when unknown or not runnable on this CPU."""
    return bool(use_arch(name.encode()))


def verify(const int64_t[::1] ptr, const int32_t[::1] idx, w, int32_t n, int threads):
    """0 fine; 5 a row not strictly increasing; 4 an index out of range, 3 a weight not finite, 2 a negative weight, 1 not symmetric."""
    cdef const float[::1] wf
    cdef const double[::1] wd
    cdef int bad
    if n == 0 or idx.shape[0] == 0:
        return 0
    if w.dtype == np.float32:
        wf = w
        with nogil:
            bad = check[float](n, &ptr[0], &idx[0], &wf[0], threads)
    else:
        wd = w
        with nogil:
            bad = check[double](n, &ptr[0], &idx[0], &wd[0], threads)
    return bad
