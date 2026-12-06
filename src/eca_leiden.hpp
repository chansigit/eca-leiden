// eca-leiden: the Leiden algorithm (Traag, Waltman & van Eck 2019) for modularity with a resolution parameter
// (Reichardt-Bornholdt), multithreaded; in the deterministic mode the result depends on the seed only, not on the
// number of threads or on the CPU.
#pragma once
#include <cstdint>

namespace el {

using i32 = std::int32_t;
using i64 = std::int64_t;
using u64 = std::uint64_t;

struct Params {
    double resolution = 1.0;
    int iterations = 2;         // full Leiden runs, each starting from the previous one's partition (igraph's n_iterations)
    u64 seed = 0;
    int threads = 1;
    double randomness = 0.01;   // refinement: P(join C) ~ exp(gain / randomness), gain in edge-weight units (igraph's beta)
    double tolerance = 1e-4;    // a level's local moving stops when a sweep gains less than tolerance (modularity units)
    double tolerance_drop = 10; // ... divided by this at each further level
    int max_sweeps = 6;         // local-moving sweeps on the input graph (20 on the aggregate graphs)
    i32 serial_below = 2048;    // fast mode: graphs with fewer vertices than this are moved one vertex at a time
    bool pin = true;            // pin one thread per CPU when threads == the caller's CPU count
    bool deterministic = false; // true: the same labels for a seed whatever the threads (and as the GPU build's
                                // deterministic mode); false: faster (one thread: the same labels for a seed too)
};

struct Stats {
    int levels = 0, sweeps = 0;
    double seconds = 0;
};

// A work area: the arrays of a call, kept for the next one (no new memory to map, nothing given back in between;
// about 10 % on a 360,000-vertex graph at 16 threads, docs/experiments.md 32). Holds the largest call's memory until
// work_free. One call at a time.
struct Work;
Work* work_new();
void work_free(Work* w);

// n vertices, symmetric CSR (ptr: n+1 offsets, idx, w >= 0). out: n labels, 0 = largest community. work: nullptr
// (the call's own arrays) or a work area.
template <class W>
Stats leiden(i32 n, const i64* ptr, const i32* idx, const W* w, const Params& p, i32* out, Work* work = nullptr);

// Input check, on threads: 0 fine, 5 a row not strictly increasing (unsorted or duplicates), 4 an index out of
// [0, n), 3 a weight not finite, 2 a negative weight, 1 not symmetric (an edge whose mirror is missing or has another
// weight).
template <class W>
int check(i32 n, const i64* ptr, const i32* idx, const W* w, int threads);

// (1 / 2m) sum_ij (A_ij - resolution k_i k_j / 2m) [c_i == c_j]; labels in [0, n).
template <class W>
double quality(i32 n, const i64* ptr, const i32* idx, const W* w, const i32* labels, double resolution);

// The build in use (dispatch.cpp: one per CPU family), and a switch to another one (tests, benchmarks; false when
// unknown or not runnable on this CPU). ECA_LEIDEN_ARCH=<name> picks one at load time.
const char* arch();
bool use_arch(const char* name);

}  // namespace el
