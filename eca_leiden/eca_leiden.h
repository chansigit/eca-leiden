/* eca-leiden's C interface (since 0.3.0): eca_leiden.leiden and eca_leiden.quality on the CPU, without Python.
 *
 * libeca_leiden.so, in the wheel's eca_leiden/ directory next to this header. Load it with dlopen, check
 * eca_leiden_abi() == ECA_LEIDEN_ABI, then eca_leiden_init() (NULL: it runs on this CPU). Inside, the build for the
 * CPU family is picked at the first call, as in the Python package (ECA_LEIDEN_ARCH=<name> forces one; every build
 * gives the same deterministic labels). libstdc++ and libgcc are linked in; libgomp comes with the wheel
 * (eca_leiden.libs/, found through the library's RUNPATH). Load it with OMP_PROC_BIND and OMP_PLACES unset, or
 * keep the thread's CPU mask around dlopen: libgomp, loaded with them set, binds the loading thread to one CPU.
 *
 * Results: bit for bit those of the Python package of the same version, eca_leiden.leiden(csr, resolution,
 * n_iterations=, seed=, num_threads=threads, deterministic=) with its other defaults (randomness 0.01, tolerance
 * 1e-4, tolerance_drop 10, max_sweeps 6, serial_below 2048, pin_threads True), on the same canonical CSR. With
 * deterministic = 1 the labels depend on the input, resolution, n_iterations and seed only: not on threads, not on
 * the CPU or its build. The functions read the graph only (a read-only memory map is fine), write only their outputs
 * and err, and may run in several threads at once (each call its own OpenMP team; a call from inside an OpenMP
 * parallel region runs on one thread). No environment variable changes a result (ECA_LEIDEN_ARCH picks a build,
 * ECA_LEIDEN_VERBOSE prints timings to stderr). When threads equals the number of CPUs in the calling thread's
 * affinity mask, the team's threads are pinned one per CPU for the call and get the mask back before it returns.
 *
 * The graph: n vertices, symmetric CSR with ptr (n + 1 int64, ptr[0] = 0, non-decreasing), idx (int32) and w
 * (float32), ptr[n] edges. Checked on every call, else a non-zero return and the reason in err: ptr as said, each row
 * strictly increasing (sorted, no duplicates), indices in [0, n), weights finite and >= 0, symmetric (every edge's
 * mirror with the same weight; a 64-bit hash test, wrong with probability 2^-64). The check is one pass over the
 * edges on `threads`.
 *
 * Returns: ECA_LEIDEN_OK; ECA_LEIDEN_ARG an argument out of range or a graph that fails the check; ECA_LEIDEN_RUNTIME
 * out of memory or another failure. */
#ifndef ECA_LEIDEN_H
#define ECA_LEIDEN_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ECA_LEIDEN_ABI 1 /* raised when a signature or a contract above changes */

enum { ECA_LEIDEN_OK = 0, ECA_LEIDEN_ARG = 1, ECA_LEIDEN_RUNTIME = 2 };

int eca_leiden_abi(void);

/* the package version ("0.3.0"); a build from an unreleased commit adds it ("0.3.0+g1234567") */
const char *eca_leiden_version(void);

/* NULL when this library runs on this CPU (any x86-64 does), else why not (an ECA_LEIDEN_ARCH this CPU cannot run) */
const char *eca_leiden_init(void);

/* the labels of the communities, n int32 in `labels` (allocated by the caller): 0 = the largest community, then by
 * size. resolution > 0; n_iterations: full Leiden runs, <= 0 for the package's default_iterations(resolution) (2
 * below resolution 1, 3 from 1 on); threads >= 1; deterministic 0 (faster; with one thread also the same labels for a
 * seed) or 1. n = 0: nothing to do. */
int eca_leiden_run(int32_t n, const int64_t *ptr, const int32_t *idx, const float *w, double resolution,
                   int n_iterations, uint64_t seed, int threads, int deterministic, int32_t *labels, char *err,
                   int errlen);

/* eca_leiden.quality(csr, labels, resolution): (1 / 2m) sum_ij (A_ij - resolution k_i k_j / 2m) [c_i == c_j] into
 * *q; labels: n int32, any values (numbered by rank as the package does). The graph is checked as above, on one
 * thread. */
int eca_leiden_quality(int32_t n, const int64_t *ptr, const int32_t *idx, const float *w, const int32_t *labels,
                       double resolution, double *q, char *err, int errlen);

#ifdef __cplusplus
}
#endif

#endif
