// eca_leiden.h's functions: el::check, el::leiden<float> and el::quality<float> as the Python package calls them
// (eca_leiden/__init__.py, _core.pyx), with its defaults. Built by setup.py into libeca_leiden.so with dispatch.cpp
// and the six builds of leiden.cpp; ECA_LEIDEN_VERSION is the package's version. Only these functions are exported
// (-fvisibility=hidden).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <new>
#include <vector>

#include "../eca_leiden/eca_leiden.h"
#include "eca_leiden.hpp"

#define API extern "C" __attribute__((visibility("default")))

namespace {
int bad(char* err, int errlen, int code, const char* why) {
    if (err && errlen > 0) std::snprintf(err, (size_t)errlen, "eca_leiden: %s", why);
    return code;
}

// the package's _graph checks; 0 fine, else ECA_LEIDEN_ARG with the reason in err
int graph(int32_t n, const int64_t* ptr, const int32_t* idx, const float* w, int threads, char* err, int errlen) {
    if (n < 0 || n >= INT32_MAX) return bad(err, errlen, ECA_LEIDEN_ARG, "n must be 0 to 2^31 - 2");
    if (!ptr) return bad(err, errlen, ECA_LEIDEN_ARG, "ptr is NULL");
    if (ptr[0] != 0) return bad(err, errlen, ECA_LEIDEN_ARG, "ptr[0] must be 0");
    for (int32_t u = 0; u < n; ++u)
        if (ptr[u + 1] < ptr[u]) return bad(err, errlen, ECA_LEIDEN_ARG, "ptr must be non-decreasing");
    if (n == 0 || ptr[n] == 0) return 0;
    if (!idx || !w) return bad(err, errlen, ECA_LEIDEN_ARG, "idx or w is NULL");
    static const char* const why[] = {nullptr,
                                      "adjacency must be symmetric",
                                      "adjacency has negative weights",
                                      "adjacency has non-finite weights",
                                      "adjacency has indices out of range",
                                      "adjacency rows are not sorted (or have duplicates)"};
    const int b = el::check<float>(n, ptr, idx, w, threads);
    return b ? bad(err, errlen, ECA_LEIDEN_ARG, why[b]) : 0;
}
}  // namespace

API int eca_leiden_abi(void) { return ECA_LEIDEN_ABI; }

API const char* eca_leiden_version(void) { return ECA_LEIDEN_VERSION; }

API const char* eca_leiden_init(void) {
    static char why[200];
    try {
        el::arch();  // picks the build; throws for an ECA_LEIDEN_ARCH this CPU cannot run
    } catch (const std::exception& e) {
        std::snprintf(why, sizeof why, "eca_leiden: %s", e.what());
        return why;
    }
    return nullptr;
}

API int eca_leiden_run(int32_t n, const int64_t* ptr, const int32_t* idx, const float* w, double resolution,
                       int n_iterations, uint64_t seed, int threads, int deterministic, int32_t* labels, char* err,
                       int errlen) {
    if (!(resolution > 0)) return bad(err, errlen, ECA_LEIDEN_ARG, "resolution must be > 0");
    if (threads < 1) return bad(err, errlen, ECA_LEIDEN_ARG, "threads must be >= 1");
    if (deterministic != 0 && deterministic != 1) return bad(err, errlen, ECA_LEIDEN_ARG, "deterministic must be 0 or 1");
    if (n > 0 && !labels) return bad(err, errlen, ECA_LEIDEN_ARG, "labels is NULL");
    try {
        if (int b = graph(n, ptr, idx, w, threads, err, errlen)) return b;
        if (n == 0) return 0;
        el::Params p;  // the package's defaults (eca_leiden.leiden)
        p.resolution = resolution;
        p.iterations = n_iterations > 0 ? n_iterations : resolution < 1 ? 2 : 3;  // default_iterations
        p.seed = seed;
        p.threads = threads;
        p.deterministic = deterministic == 1;
        el::leiden<float>(n, ptr, ptr[n] ? idx : nullptr, ptr[n] ? w : nullptr, p, labels);
    } catch (const std::bad_alloc&) {
        return bad(err, errlen, ECA_LEIDEN_RUNTIME, "out of memory");
    } catch (const std::exception& e) {
        return bad(err, errlen, ECA_LEIDEN_RUNTIME, e.what());
    } catch (...) {
        return bad(err, errlen, ECA_LEIDEN_RUNTIME, "unknown error");
    }
    return 0;
}

API int eca_leiden_quality(int32_t n, const int64_t* ptr, const int32_t* idx, const float* w, const int32_t* labels,
                           double resolution, double* q, char* err, int errlen) {
    if (!q) return bad(err, errlen, ECA_LEIDEN_ARG, "q is NULL");
    if (n > 0 && !labels) return bad(err, errlen, ECA_LEIDEN_ARG, "labels is NULL");
    try {
        if (int b = graph(n, ptr, idx, w, 1, err, errlen)) return b;
        *q = 0;
        if (n == 0) return 0;
        std::vector<int32_t> v(labels, labels + n), lab(n);  // numbered by rank (np.unique's inverse)
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        for (int32_t u = 0; u < n; ++u) lab[u] = (int32_t)(std::lower_bound(v.begin(), v.end(), labels[u]) - v.begin());
        *q = el::quality<float>(n, ptr, ptr[n] ? idx : nullptr, ptr[n] ? w : nullptr, lab.data(), resolution);
    } catch (const std::bad_alloc&) {
        return bad(err, errlen, ECA_LEIDEN_RUNTIME, "out of memory");
    } catch (const std::exception& e) {
        return bad(err, errlen, ECA_LEIDEN_RUNTIME, e.what());
    }
    return 0;
}
