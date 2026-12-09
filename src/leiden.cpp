// The Leiden algorithm as igraph runs it (local moving; refinement of each community into well-connected parts with
// randomised choices; aggregation of the refined parts, the aggregate graph starting from the unrefined partition;
// stop when every community is one vertex; `iterations` full runs, each starting from the last one's partition),
// on GVE-Leiden's data layout (CSR, per-thread scan arrays, only affected vertices revisited).
//
// Compiled once per CPU family (setup.py defines EL_NS and -march); dispatch.cpp picks one at run time. Every weight
// is a 64-bit integer (fixed point: the input's weights times a power of two that keeps 2m below 2^61, the
// fraction cut off), so sums do not depend on the order of the additions, and every build gives the same bytes.
//
// Two modes. Fast (Params::deterministic false): local moving runs on all threads at once, each vertex moving as soon
// as it has decided (community totals added atomically), and refinement runs over all vertices at once (a vertex
// leaves its singleton part only if nobody joined it, and joins a part only if that part's vertex has not left);
// one thread gives the same labels for a seed, several may not. Deterministic: the result depends on the seed only,
// not on the number of threads, on which thread is faster, or on the CPU:
//   1. local moving goes colour by colour (adjacent vertices never share a colour, so a colour's vertices can move
//      together); the colour classes' order comes from the seed;
//   2. every vertex of a colour first decides on the state before the colour, then all of them move;
//   3. integer weights (above): the totals do not depend on which thread adds first;
//   4. random numbers are computed from (seed, iteration, level, round, vertex, part), not drawn in turn; the
//      refinement goes in rounds, each deciding on the state before it (refine_waves);
//   5. no libm call decides anything: log is ours (log_det), and no FMA contraction (-ffp-contract=off);
//   6. ties go to the smaller id, and the fixed-point scale comes from an exact bound (nnz times the largest weight).
// The GPU build's deterministic mode does the same steps, so both give the same labels.
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <numeric>
#include <type_traits>
#include <vector>

#include <omp.h>
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#include "eca_leiden.hpp"

#ifndef EL_NS
#define EL_NS k_sse2
#endif

namespace el {
namespace EL_NS {

namespace {

// ---- threads: eca-umap's rule --------------------------------------------------------------------------------------
// When the team has one thread per CPU of the caller's CPU set (a pool task), thread t runs only on the t-th of those
// CPUs during the call, and gets the caller's set back at the end. Unpinned threads spinning at the barriers get
// stacked on one core by the scheduler now and then (eca-umap docs/experiments.md). While pinned, every parallel
// region uses the whole team or one thread (team()), so libgomp keeps the same pinned threads.
thread_local int pinned_team = 0;
inline int team(int T) { return T > 1 && pinned_team > 1 ? pinned_team : T; }

class Pin {
#if defined(__linux__)
    cpu_set_t set_;
    int T_ = 0;

public:
    explicit Pin(int threads) {
        if (threads < 2 || omp_in_parallel() || sched_getaffinity(0, sizeof set_, &set_) != 0) return;
        if (CPU_COUNT(&set_) != threads) return;
        std::vector<int> cpus;
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &set_)) cpus.push_back(c);
        int full = 0;
#pragma omp parallel num_threads(threads)
        {
            if (omp_get_num_threads() == threads) {
                cpu_set_t one;
                CPU_ZERO(&one);
                CPU_SET(cpus[omp_get_thread_num()], &one);
                pthread_setaffinity_np(pthread_self(), sizeof one, &one);
            }
#pragma omp master
            full = omp_get_num_threads() == threads;
        }
        if (full) T_ = pinned_team = threads;
    }
    ~Pin() {
        if (T_ == 0) return;
#pragma omp parallel num_threads(T_)
        pthread_setaffinity_np(pthread_self(), sizeof set_, &set_);
        pinned_team = 0;
    }
#else
public:
    explicit Pin(int) {}
#endif
    Pin(const Pin&) = delete;
    Pin& operator=(const Pin&) = delete;
};

// relaxed atomic access: the fast mode's shared arrays (on x86 a plain load or store)
template <class T>
inline T ld(const T& x) {
    return __atomic_load_n(&x, __ATOMIC_RELAXED);
}
template <class T>
inline void st(T& x, T v) {
    __atomic_store_n(&x, v, __ATOMIC_RELAXED);
}

// ---- random numbers by name ----------------------------------------------------------------------------------------
inline u64 mix(u64 x) {  // splitmix64's finaliser (a bijection)
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
inline u64 name(u64 seed, u64 iteration, u64 level, u64 stream) {
    return mix(mix(mix(mix(seed) ^ iteration) ^ level) ^ stream);
}
enum : u64 { COLOUR = 1, REFINE = 2, ORDER = 3 };
// Fast mode: vertices go to the threads in blocks of BLOCK consecutive ids, the blocks in an order from `key` (id order
// costs quality: docs/experiments.md, section 26)
constexpr i32 BLOCK = 256;
inline void blocks(i32 n, u64 key, std::vector<i32>& b) {
    const i32 nb = (n + BLOCK - 1) / BLOCK;
    b.resize(nb);
    std::iota(b.begin(), b.end(), 0);
    u64 x = key;
    for (i32 i = nb - 1; i > 0; --i) {
        x = mix(x);
        std::swap(b[i], b[x % (u64)(i + 1)]);
    }
}
// Sweeps per level above the input graph's (Params::max_sweeps): communities merging there move as whole vertices,
// and cutting them short costs quality on small graphs (docs/experiments.md, section 12)
constexpr int UPPER_SWEEPS = 20;
// Prefetch distances (docs/experiments.md, section 25): every scan the label of the edge PF ahead, the deterministic
// mode's orders the row of the vertex PFR ahead
constexpr i64 PF = 8;
constexpr size_t PFR = 8;
constexpr i64 SMALL_SWEEP = 1024;  // fewer vertices to revisit than this: the sweep runs on one thread
// Deterministic refinement (refine_waves), as the GPU build: rounds take turns between REFINE_WAVES random halves of
// the vertices, at most REFINE_ROUNDS turns each; a choice GUMBEL_CUT theta below the best never wins (Gumbel noise
// from 23-bit uniforms lies in [-2.9, 16.7])
constexpr int REFINE_WAVES = 2;
constexpr int REFINE_ROUNDS = 32;
constexpr double GUMBEL_CUT = 20.0;

struct Seq {  // splitmix64 sequence: one per community being refined (per vertex in the fast mode)
    u64 s;
    u64 next() { return mix(s += 0x9e3779b97f4a7c15ULL); }
    double unit() { return (double)(next() >> 11) * 0x1.0p-53; }
};

// e^x for x <= 0 in program-order arithmetic, so every machine draws the same refinement moves (libm's exp may pick
// another code path, and another last bit, on another CPU). Relative error below 1e-13.
double exp_neg(double x) {
    if (x < -700) return 0;
    const double t = x * 1.4426950408889634;  // log2(e)
    const double k = std::floor(t);
    const double y = (t - k) * 0.6931471805599453;  // [0, ln 2)
    double r = 1.0 / 6227020800.0;  // Taylor series of e^y to y^13, Horner
    for (double d : {479001600.0, 39916800.0, 3628800.0, 362880.0, 40320.0, 5040.0, 720.0, 120.0, 24.0, 6.0, 2.0, 1.0,
                     1.0})
        r = r * y + 1.0 / d;
    return std::ldexp(r, (int)k);
}

// y[i] = exp_neg(y[i]), i < m, 4 or 8 at a time: the same operations in the same order on each lane (no FMA),
// and ldexp as an addition to the exponent field (exact: the results here are normal numbers), so every lane gets
// exp_neg's bits. The Horner chain is 26 dependent operations: one at a time it waits on itself.
inline void exp_neg_batch(double* y, i32 m) {
    [[maybe_unused]] constexpr double C[14] = {1.0 / 6227020800.0, 1.0 / 479001600.0, 1.0 / 39916800.0, 1.0 / 3628800.0,
                              1.0 / 362880.0,     1.0 / 40320.0,     1.0 / 5040.0,      1.0 / 720.0,
                              1.0 / 120.0,        1.0 / 24.0,        1.0 / 6.0,         1.0 / 2.0,
                              1.0 / 1.0,          1.0 / 1.0};
    i32 i = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    for (; i < m; i += 8) {
        const __mmask8 in = m - i >= 8 ? (__mmask8)0xff : (__mmask8)((1u << (m - i)) - 1);
        const __m512d x = _mm512_maskz_loadu_pd(in, y + i);
        const __m512d t = _mm512_mul_pd(x, _mm512_set1_pd(1.4426950408889634));
        const __m512d k = _mm512_roundscale_pd(t, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
        const __m512d z = _mm512_mul_pd(_mm512_sub_pd(t, k), _mm512_set1_pd(0.6931471805599453));
        __m512d r = _mm512_set1_pd(C[0]);
        for (int j = 1; j < 14; ++j) r = _mm512_add_pd(_mm512_mul_pd(r, z), _mm512_set1_pd(C[j]));
        const __m512i e = _mm512_slli_epi64(_mm512_cvtpd_epi64(k), 52);
        r = _mm512_castsi512_pd(_mm512_add_epi64(_mm512_castpd_si512(r), e));
        const __mmask8 keep = _mm512_cmp_pd_mask(x, _mm512_set1_pd(-700.0), _CMP_NLT_UQ);  // not x < -700
        _mm512_mask_storeu_pd(y + i, in, _mm512_maskz_mov_pd(keep, r));
    }
#elif defined(__AVX2__)
    for (; i + 4 <= m; i += 4) {
        const __m256d x = _mm256_loadu_pd(y + i);
        const __m256d t = _mm256_mul_pd(x, _mm256_set1_pd(1.4426950408889634));
        const __m256d k = _mm256_floor_pd(t);
        const __m256d z = _mm256_mul_pd(_mm256_sub_pd(t, k), _mm256_set1_pd(0.6931471805599453));
        __m256d r = _mm256_set1_pd(C[0]);
        for (int j = 1; j < 14; ++j) r = _mm256_add_pd(_mm256_mul_pd(r, z), _mm256_set1_pd(C[j]));
        const __m256i e = _mm256_slli_epi64(_mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(k)), 52);
        r = _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(r), e));
        const __m256d keep = _mm256_cmp_pd(x, _mm256_set1_pd(-700.0), _CMP_NLT_UQ);
        _mm256_storeu_pd(y + i, _mm256_and_pd(keep, r));
    }
#endif
    for (; i < m; ++i) y[i] = exp_neg(y[i]);
}

// log x for a positive normal float in program-order float arithmetic: the GPU build does the same operations
// (__fadd_rn, __fmul_rn, __fdiv_rn), so both get the same bits (libm's and CUDA's logf may differ in the last one).
// x = 2^e m, m in [sqrt(1/2), sqrt(2)); with f = m - 1 and s = f / (2 + f), log m = 2 atanh s = 2s (1 + s^2/3 + ...)
// to s^9 (|s| < 0.172: the next term is 2e-9 of the sum); e ln 2 in two parts, the first exact.
inline float log_det(float x) {
    std::uint32_t b;
    std::memcpy(&b, &x, sizeof b);
    int e = (int)(b >> 23) - 127;
    b = (b & 0x7fffffu) | 0x3f800000u;  // m in [1, 2)
    if (b >= 0x3fb504f3u) {             // m >= sqrt(2): m / 2
        b -= 0x00800000u;
        ++e;
    }
    float m;
    std::memcpy(&m, &b, sizeof m);
    const float f = m - 1.0f;
    const float s = f / (2.0f + f);
    const float s2 = s * s;
    const float r = s2 * (0.6666666666666666f + s2 * (0.4f + s2 * (0.2857142857142857f + s2 * 0.2222222222222222f)));
    const float lm = (s + s) + s * r;
    const float fe = (float)e;
    return fe * 0.693145751953125f + (fe * 1.42860677e-06f + lm);
}
// Gumbel noise for vertex u and choice r under key (refine_waves): a 23-bit uniform in (0, 1), exact, then
// -log(-log U)
inline float gumbel(u64 key, i32 u, i32 r) {
    const u64 x = mix(key ^ mix((u64)(std::uint32_t)u ^ ((u64)(std::uint32_t)r << 32)));
    const float U = ((float)(std::uint32_t)(x >> 41) + 0.5f) * 0x1.0p-23f;
    return -log_det(-log_det(U));
}

double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
int verbosity() {
    static const int v = [] {
        const char* e = std::getenv("ECA_LEIDEN_VERBOSE");
        return e && *e ? std::atoi(e) : 0;
    }();
    return v;
}
bool verbose() { return verbosity() > 0; }

// ---- graphs --------------------------------------------------------------------------------------------------------
// wt(e): edge e's weight in fixed point. The input's float or double weights are scaled on the fly (a power of two:
// exact; the cast cuts the fraction off the same way on every CPU); the aggregate graphs store integers.
template <class W>
struct G {  // row u: edges ptr[u] .. end[u] (the input: end = ptr + 1; the aggregate graphs leave gaps)
    i32 n;
    const i64* ptr;
    const i64* end;
    const i32* idx;
    const W* w;
    double scale;  // 2^shift
    int shift;
    i64 cap;  // entries in idx / w
    i64 wt(i64 e) const {
        if constexpr (std::is_same_v<W, i64>)
            return w[e];
        else
            return (i64)((double)w[e] * scale);
    }
};

// A vector whose resize leaves new elements unset: the big edge arrays are first written by the threads that fill
// them, in parallel, instead of being zeroed (and faulted in) by one thread
template <class T>
struct NoInit : std::allocator<T> {
    template <class U>
    struct rebind {
        using other = NoInit<U>;
    };
    template <class U>
    void construct(U* p) noexcept {
        ::new ((void*)p) U;
    }
    template <class U, class... A>
    void construct(U* p, A&&... a) {
        ::new ((void*)p) U(std::forward<A>(a)...);
    }
};
template <class T>
using Buf = std::vector<T, NoInit<T>>;

struct Level {  // an aggregate graph; the diagonal holds each part's internal weight, both directions
    i32 n = 0;
    std::vector<i64> ptr, end;
    Buf<i32> idx;
    Buf<i64> w;
    G<i64> view() const { return {n, ptr.data(), end.data(), idx.data(), w.data(), 1.0, 0, (i64)idx.size()}; }
};

// Per-thread scan of the communities around a vertex: slot[c] is c's place in cand/cw, -1 when not met; k of them.
// cand and cw hold n entries (a row has at most n distinct labels) but only the first few are ever touched; cw is 0
// past k (calloc, then clear() zeroes what was used), so a new label just adds to its zero.
struct Scratch {
    struct Free {
        void operator()(void* p) const { std::free(p); }
    };
    std::vector<i32> slot, mark, perm, cc;
    Buf<i32> cand;
    std::unique_ptr<i64[], Free> cwb;
    i64* cw = nullptr;
    size_t ncw = 0;
    i32 k = 0;
    std::vector<double> cg, cum;
    // Room for labels < n. A kept Scratch (Work) only grows: slot is -1 and cw 0 everywhere between scans (clear()),
    // and colour() fills mark itself; fresh: after a call that did not finish, which may have left a scan open.
    void init(i32 n, bool fresh) {
        const size_t m = (size_t)n + 1;
        if (fresh) {
            slot.assign(std::max(slot.size(), m), -1);
            ncw = 0;
        } else if (slot.size() < m)
            slot.resize(m, -1);
        if (mark.size() < m) mark.resize(m, -1);
        if (cand.size() < m) cand.resize(m);
        if (ncw < m) {
            cwb.reset((i64*)std::calloc(m, sizeof(i64)));
            if (!cwb) throw std::bad_alloc();
            ncw = m;
        }
        cw = cwb.get();
        k = 0;
    }
    struct Acc {  // a scan's working copy: local, so the compiler keeps it in registers
        i32* __restrict slot;
        i32* __restrict cand;
        i64* __restrict cw;
        i32 k;
        void add(i32 c, i64 x) {  // no branch: a new label takes place k (whose weight is 0), an old one its own
            const i32 s = slot[c];
            const bool fresh = s < 0;
            const i32 j = fresh ? k : s;
            cw[j] += x;
            cand[k] = c;  // past the used part when not fresh: overwritten later
            slot[c] = j;
            k += fresh;
        }
    };
    Acc acc() { return {slot.data(), cand.data(), cw, 0}; }
    void put(const Acc& a) { k = a.k; }
    void add(i32 c, i64 x) {
        Acc a{slot.data(), cand.data(), cw, k};
        a.add(c, x);
        k = a.k;
    }
    void clear() {
        for (i32 i = 0; i < k; ++i) {
            slot[cand[i]] = -1;
            cw[i] = 0;
        }
        k = 0;
    }
};

// ---- edge scans ----------------------------------------------------------------------------------------------------
// The scans run over every edge many times, and what costs there is not arithmetic but branches the CPU cannot predict
// (is this neighbour's community new? its own? in the community being refined?): 6.5 % of all branches mispredicted,
// about one miss per two edges (perf stat, docs/experiments.md). So the loops below have no branch inside:
// Scratch::Acc::add selects with conditional moves, and an edge to leave out is added with weight 0 under a label the
// caller skips anyway.
//   scan:    a.add(map[v], weight) for every edge, the edge to `skip` (u: the aggregate graphs' diagonal) weight 0
//   pick:    edges with map[v] == own, v != skip: a.add(map2[v], weight); the others a.add(skip, 0)
//   own_sum: the weight of the edges with map[v] == own, v != skip; AVX-512 / AVX2 builds 16 / 8 edges at a time
//            (gather the labels, compare, masked integer adds: the same sum)
template <class W>
inline void pf(const G<W>& g, i64 e, const i32* map) {  // PF edges ahead: the label the scan will look up
    __builtin_prefetch(&map[g.idx[std::min(e + PF, g.cap - 1)]]);
}
template <class W>
inline void pf_row(const G<W>& g, i32 u) {  // u's row: its first edges
    __builtin_prefetch(&g.idx[g.ptr[u]]);
    __builtin_prefetch(&g.w[g.ptr[u]]);
}
template <bool Racy, class W>
inline void scan(const G<W>& g, i64 e, i64 e1, const i32* map, i32 skip, Scratch::Acc& a) {
    for (; e < e1; ++e) {
        pf(g, e, map);
        const i32 v = g.idx[e];
        const i64 x = g.wt(e);
        a.add(Racy ? ld(map[v]) : map[v], v != skip ? x : 0);
    }
}
template <bool Racy, class W>
inline void pick(const G<W>& g, i64 e, i64 e1, const i32* map, i32 own, i32 skip, const i32* map2, Scratch::Acc& a) {
    for (; e < e1; ++e) {
        pf(g, e, map2);
        const i32 v = g.idx[e];
        const bool in = (v != skip) & (map[v] == own);
        const i32 r = Racy ? ld(map2[v]) : map2[v];
        const i64 x = g.wt(e);
        a.add(in ? r : skip, in ? x : 0);
    }
}
#if defined(__AVX512F__) && defined(__AVX512DQ__)
#define EL_V 16
template <class W>
inline __mmask16 lanes(const G<W>& g, i64 e, i64 e1, const i32* map, __m512i& vi, __m512i& vm, __m512i& w0,
                       __m512i& w1) {
    const i64 r = e1 - e;
    const __mmask16 in = r >= 16 ? (__mmask16)0xffff : (__mmask16)((1u << r) - 1);
    vi = _mm512_maskz_loadu_epi32(in, g.idx + e);
    vm = _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), in, vi, map, 4);
    if constexpr (std::is_same_v<W, i64>) {
        w0 = _mm512_maskz_loadu_epi64((__mmask8)in, g.w + e);
        w1 = _mm512_maskz_loadu_epi64((__mmask8)(in >> 8), g.w + e + 8);
    } else if constexpr (std::is_same_v<W, float>) {
        const __m512 f = _mm512_maskz_loadu_ps(in, g.w + e);
        const __m512d sc = _mm512_set1_pd(g.scale);
        w0 = _mm512_cvttpd_epi64(_mm512_mul_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(f)), sc));
        w1 = _mm512_cvttpd_epi64(
            _mm512_mul_pd(_mm512_cvtps_pd(_mm256_castsi256_ps(_mm512_extracti64x4_epi64(_mm512_castps_si512(f), 1))), sc));
    } else {
        const __m512d sc = _mm512_set1_pd(g.scale);
        w0 = _mm512_cvttpd_epi64(_mm512_mul_pd(_mm512_maskz_loadu_pd((__mmask8)in, g.w + e), sc));
        w1 = _mm512_cvttpd_epi64(_mm512_mul_pd(_mm512_maskz_loadu_pd((__mmask8)(in >> 8), g.w + e + 8), sc));
    }
    return in;
}
template <class W>
inline i64 own_sum(const G<W>& g, i64 e, i64 e1, const i32* map, i32 own, i32 skip) {
    __m512i s0 = _mm512_setzero_si512(), s1 = _mm512_setzero_si512();
    const __m512i vo = _mm512_set1_epi32(own), vs = _mm512_set1_epi32(skip);
    for (; e < e1; e += 16) {
        __m512i vi, vm, w0, w1;
        const __mmask16 in = lanes(g, e, e1, map, vi, vm, w0, w1);
        const __mmask16 sum = _mm512_mask_cmpeq_epi32_mask(in, vm, vo) & ~_mm512_cmpeq_epi32_mask(vi, vs);
        s0 = _mm512_mask_add_epi64(s0, (__mmask8)sum, s0, w0);
        s1 = _mm512_mask_add_epi64(s1, (__mmask8)(sum >> 8), s1, w1);
    }
    return _mm512_reduce_add_epi64(_mm512_add_epi64(s0, s1));
}
#elif defined(__AVX2__)
#define EL_V 8
// float weights to fixed point with integer instructions (AVX2 has no double -> int64 conversion): the float is
// m 2^(E-150) (E the biased exponent, m with its leading bit; subnormals E 1), so w 2^shift is m shifted by
// E - 150 + shift, the fraction cut off: what (int64)((double)w * 2^shift) gives.
inline __m256i fixed4(__m128i bits, __m256i sh) {
    const __m256i b = _mm256_cvtepu32_epi64(bits);
    const __m256i E = _mm256_and_si256(_mm256_srli_epi64(b, 23), _mm256_set1_epi64x(0xff));
    const __m256i nz = _mm256_cmpgt_epi64(E, _mm256_setzero_si256());
    const __m256i m = _mm256_or_si256(_mm256_and_si256(b, _mm256_set1_epi64x(0x7fffff)),
                                      _mm256_and_si256(nz, _mm256_set1_epi64x(0x800000)));
    const __m256i s = _mm256_add_epi64(_mm256_blendv_epi8(_mm256_set1_epi64x(1), E, nz), sh);
    const __m256i left = _mm256_sllv_epi64(m, s);
    const __m256i right = _mm256_srlv_epi64(m, _mm256_sub_epi64(_mm256_setzero_si256(), s));
    return _mm256_blendv_epi8(left, right, _mm256_cmpgt_epi64(_mm256_setzero_si256(), s));
}
template <class W>
inline unsigned lanes(const G<W>& g, i64 e, i64 e1, const i32* map, __m256i& vi, __m256i& vm, __m256i& w0,
                      __m256i& w1) {
    const i64 r = e1 - e;
    const int k = r >= 8 ? 8 : (int)r;
    const __m256i in = _mm256_cmpgt_epi32(_mm256_set1_epi32(k), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    vi = _mm256_maskload_epi32(g.idx + e, in);
    vm = _mm256_mask_i32gather_epi32(_mm256_setzero_si256(), map, vi, in, 4);
    if constexpr (std::is_same_v<W, i64>) {
        w0 = _mm256_maskload_epi64((const long long*)(g.w + e), _mm256_cvtepi32_epi64(_mm256_castsi256_si128(in)));
        w1 = _mm256_maskload_epi64((const long long*)(g.w + e + 4),
                                   _mm256_cvtepi32_epi64(_mm256_extracti128_si256(in, 1)));
    } else {
        const __m256i f = _mm256_castps_si256(_mm256_maskload_ps(g.w + e, in));
        const __m256i sh = _mm256_set1_epi64x((long long)g.shift - 150);
        w0 = fixed4(_mm256_castsi256_si128(f), sh);
        w1 = fixed4(_mm256_extracti128_si256(f, 1), sh);
    }
    return (1u << k) - 1;
}
inline unsigned bits8(__m256i x) { return (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(x)); }
inline __m256i expand4(unsigned b) {  // lanes of 4 bits as 4 x 64-bit masks
    const __m256i v = _mm256_set1_epi64x(b);
    const __m256i bit = _mm256_setr_epi64x(1, 2, 4, 8);
    return _mm256_cmpeq_epi64(_mm256_and_si256(v, bit), bit);
}
template <class W>
inline i64 own_sum(const G<W>& g, i64 e, i64 e1, const i32* map, i32 own, i32 skip) {
    if constexpr (std::is_same_v<W, double>) {
        i64 sum = 0;
        for (; e < e1; ++e) {
            const i32 v = g.idx[e];
            const bool in = (v != skip) & (map[v] == own);
            const i64 x = g.wt(e);
            sum += in ? x : 0;
        }
        return sum;
    } else {
        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        const __m256i vo = _mm256_set1_epi32(own), vs = _mm256_set1_epi32(skip);
        for (; e < e1; e += 8) {
            __m256i vi, vm, w0, w1;
            const unsigned in = lanes(g, e, e1, map, vi, vm, w0, w1);
            const unsigned sum = bits8(_mm256_cmpeq_epi32(vm, vo)) & in & ~bits8(_mm256_cmpeq_epi32(vi, vs));
            s0 = _mm256_add_epi64(s0, _mm256_and_si256(expand4(sum & 15), w0));
            s1 = _mm256_add_epi64(s1, _mm256_and_si256(expand4(sum >> 4), w1));
        }
        alignas(32) i64 t[4];
        _mm256_store_si256((__m256i*)t, _mm256_add_epi64(s0, s1));
        return t[0] + t[1] + t[2] + t[3];
    }
}
#else
#define EL_V 1
template <class W>
inline i64 own_sum(const G<W>& g, i64 e, i64 e1, const i32* map, i32 own, i32 skip) {
    i64 sum = 0;
    for (; e < e1; ++e) {
        const i32 v = g.idx[e];
        const bool in = (v != skip) & (map[v] == own);
        const i64 x = g.wt(e);
        sum += in ? x : 0;
    }
    return sum;
}
#endif

// ---- colouring (deterministic mode) --------------------------------------------------------------------------------
// Greedy in vertex order: each takes the smallest colour none of its neighbours has; then the classes are put in an
// order from the seed (the order the local moving visits them). One pass over the edges in memory order, on one
// thread: Jones-Plassmann's parallel rounds took 80 to 270 rounds and 40 % of a run, the same colouring on several
// threads without rounds was slower than one thread, and colouring in an order from the seed (random access) took
// twice as long for the same quality (docs/experiments.md, sections 1, 13 and 17). order = vertices by class, then
// by id.
template <class W>
i32 colour(const G<W> g, u64 key, std::vector<i32>& col, std::vector<i32>& order, std::vector<i64>& cstart,
           Scratch& s) {
    const i32 n = g.n;
    std::fill(col.begin(), col.begin() + n, -1);
    std::fill(s.mark.begin(), s.mark.begin() + n + 1, -1);  // mark[c] == u: a neighbour of u has colour c
    i32 ncol = 0;
    for (i32 u = 0; u < n; ++u) {
        for (i64 e = g.ptr[u]; e < g.end[u]; ++e) {
            const i32 v = g.idx[e];
            if (col[v] >= 0) s.mark[col[v]] = u;
        }
        i32 c = 0;
        while (s.mark[c] == u) ++c;
        col[u] = c;
        ncol = std::max(ncol, c + 1);
    }
    std::vector<std::pair<u64, i32>> cp(ncol);  // the classes in an order from the seed
    for (i32 c = 0; c < ncol; ++c) cp[c] = {mix(key ^ (u64)c), c};
    std::sort(cp.begin(), cp.end());
    std::vector<i32> rank(ncol);
    for (i32 c = 0; c < ncol; ++c) rank[cp[c].second] = c;
    for (i32 u = 0; u < n; ++u) col[u] = rank[col[u]];
    cstart.assign((size_t)ncol + 1, 0);
    for (i32 u = 0; u < n; ++u) ++cstart[col[u] + 1];
    for (i32 c = 0; c < ncol; ++c) cstart[c + 1] += cstart[c];
    std::vector<i64> pos(cstart.begin(), cstart.end() - 1);
    for (i32 u = 0; u < n; ++u) order[pos[col[u]]++] = u;
    return ncol;
}

// ---- local moving --------------------------------------------------------------------------------------------------
// Best community for u: gain = w(u,c) - w(u,d-u) - gf k_u (K_c - K_d + k_u), fixed-point units (gf = resolution/2m);
// d itself (gain 0) unless some gain is > 0; a tie: the first one met, Tie (deterministic mode): the smaller id (the
// order of a row's edges decides nothing). Racy: other threads move at the same time (fast mode), so their labels
// and totals are read atomically.
template <bool Racy, bool Tie, class W>
inline i32 best(const G<W> g, i32 u, const i32* com, const i64* K, const i64* kf, double gf, Scratch& s,
                double& gain) {
    const i32 d = com[u];  // written by u's own moves only
    Scratch::Acc a = s.acc();
    scan<Racy>(g, g.ptr[u], g.end[u], com, u, a);
    s.put(a);
    const i32 sd = s.slot[d];
    const i64 wd = sd >= 0 ? s.cw[sd] : 0;
    const double gk = gf * (double)kf[u];
    const i64 Kd = (Racy ? ld(K[d]) : K[d]) - kf[u];
    i32 b = d;
    double bg = 0;
    for (i32 i = 0; i < s.k; ++i) {  // d itself gains -gk k_u <= 0: never more than bg
        const i32 c = s.cand[i];
        const i64 Kc = c == d ? Kd + kf[u] : Racy ? ld(K[c]) : K[c];
        const double x = (double)(s.cw[i] - wd) - gk * (double)(Kc - Kd);
        const bool more = x > bg || (Tie && x == bg && x > 0 && c < b);
        bg = more ? x : bg;
        b = more ? c : b;
    }
    s.clear();
    gain = bg;
    return b;
}

// Sweeps until a sweep gains no more than tol (fixed point) or L sweeps. Serial (fast mode, graphs below
// Params::serial_below): one vertex at a time in `order`. Otherwise (deterministic mode) colour by colour, decide then
// move.
template <class W>
int move_nodes(const G<W> g, const i64* kf, double gf, double tol, int L, bool serial, const i32* col, i32* com,
               i64* K, char* aff, i32* tgt, double* gv, const std::vector<i32>& order, const std::vector<i64>& cstart,
               int T, std::vector<Scratch>& sc, double inv_s) {
    const i32 n = g.n;
    int sweeps = 0;
    auto mark_neighbours = [&](i32 u, i32 c) {
        for (i64 e = g.ptr[u]; e < g.end[u]; ++e) {
            const i32 v = g.idx[e];
            if (v != u && com[v] != c && !ld(aff[v]))  // read first: fewer shared writes
                st(aff[v], (char)1);
        }
    };
    if (serial) {
        Scratch& s = sc[0];
        while (sweeps < L) {
            ++sweeps;
            i64 moved = 0;
            i64 sum = 0;
            for (i32 i = 0; i < n; ++i) {
                const i32 u = order[i];
                if (!aff[u]) continue;
                aff[u] = 0;
                double x;
                const i32 c = best<false, false>(g, u, com, K, kf, gf, s, x);
                const i32 d = com[u];
                if (c == d) continue;
                K[d] -= kf[u];
                K[c] += kf[u];
                com[u] = c;
                ++moved;
                sum += std::llround(x);
                mark_neighbours(u, c);
            }
            if (verbosity() > 1)
                std::fprintf(stderr, "  sweep %d: %lld moved, gain %.4g (tol %.4g)\n", sweeps, (long long)moved,
                             (double)sum * inv_s, tol * inv_s);
            if (moved == 0 || (double)sum <= tol) break;
        }
        return sweeps;
    }
    // Colour by colour, decide then move. naff[c] counts the vertices of colour c to revisit: a colour with none is
    // skipped, and a sweep with fewer than SMALL_SWEEP runs on one thread. Both keep every decision as it is (a
    // colour still decides on the state before it) and save the two barriers per colour that otherwise dominate
    // the later sweeps on many threads (docs/experiments.md, section 14).
    const i32 ncol = (i32)cstart.size() - 1;
    std::fill(tgt, tgt + n, -1);
    std::vector<i64> naff(ncol);
    for (i32 c = 0; c < ncol; ++c) naff[c] = cstart[c + 1] - cstart[c];
    auto decide = [&](i64 i, Scratch& s) {
        if (i + (i64)PFR < n) pf_row(g, order[i + PFR]);
        const i32 u = order[i];  // tgt[u] is -1 here (set below, reset when applied)
        if (!aff[u]) return;
        aff[u] = 0;
        double x;
        const i32 b = best<false, true>(g, u, com, K, kf, gf, s, x);
        if (b != com[u]) {
            tgt[u] = b;
            gv[u] = x;
        }
    };
    auto apply = [&](i64 i, i64& mv, i64& sm, i64* cnt) {  // cnt[c]: colour-c vertices this made to revisit
        const i32 u = order[i];
        const i32 b = tgt[u];
        if (b < 0) return;
        tgt[u] = -1;
        const i32 d = com[u];
        __atomic_fetch_sub(&K[d], kf[u], __ATOMIC_RELAXED);
        __atomic_fetch_add(&K[b], kf[u], __ATOMIC_RELAXED);
        com[u] = b;
        ++mv;
        sm += std::llround(gv[u]);
        for (i64 e = g.ptr[u]; e < g.end[u]; ++e) {
            const i32 v = g.idx[e];
            if (v != u && com[v] != b && !ld(aff[v]) && __atomic_exchange_n(&aff[v], (char)1, __ATOMIC_RELAXED) == 0)
                ++cnt[col[v]];
        }
    };
    i64 moved = 0, sum = 0;
    bool stop = false;
    double tsw = verbosity() > 1 ? now() : 0;
#pragma omp parallel num_threads(team(T)) if (T > 1)
    {
        Scratch& s = sc[omp_get_thread_num()];
        std::vector<i64> cnt(ncol, 0);
        for (int sw = 0; sw < L; ++sw) {
            i64 total = 0;  // naff is not written between the last barrier and here: every thread sees the same
            for (i32 c = 0; c < ncol; ++c) total += naff[c];
            // ... once all have read it: the single-thread sweep below starts writing naff at once, and a thread still
            // summing could see another total and take the other branch (mismatched barriers: the team hung in the
            // CPU suite once, docs/experiments.md 67)
#pragma omp barrier
            if (total < SMALL_SWEEP) {
#pragma omp single
                for (i32 c = 0; c < ncol; ++c) {
                    if (naff[c] == 0) continue;
                    naff[c] = 0;
                    for (i64 i = cstart[c]; i < cstart[c + 1]; ++i) decide(i, s);
                    for (i64 i = cstart[c]; i < cstart[c + 1]; ++i) apply(i, moved, sum, naff.data());
                }
            } else {
                for (i32 c = 0; c < ncol; ++c) {
                    if (naff[c] == 0) continue;  // the same value for every thread (written only in apply phases)
#pragma omp for schedule(dynamic, 256)
                    for (i64 i = cstart[c]; i < cstart[c + 1]; ++i) decide(i, s);
#pragma omp for schedule(dynamic, 256) reduction(+ : moved, sum) nowait
                    for (i64 i = cstart[c]; i < cstart[c + 1]; ++i) apply(i, moved, sum, cnt.data());
                    for (i32 k = 0; k < ncol; ++k)  // colour c's moves mark other colours only
                        if (cnt[k]) {
                            __atomic_fetch_add(&naff[k], cnt[k], __ATOMIC_RELAXED);
                            cnt[k] = 0;
                        }
                    if (omp_get_thread_num() == 0) naff[c] = 0;  // every thread read it before the last barrier
#pragma omp barrier
                }
            }
#pragma omp single
            {
                ++sweeps;
                stop = moved == 0 || (double)sum <= tol;
                if (verbosity() > 1) {
                    const double t = now();
                    std::fprintf(stderr, "  sweep %d: %lld to revisit, %lld moved, gain %.4g (tol %.4g), %.4fs\n", sweeps,
                                 (long long)total, (long long)moved, (double)sum * inv_s, tol * inv_s, t - tsw);
                    tsw = t;
                }
                moved = 0;
                sum = 0;
            }
            if (stop) break;
        }
    }
    return sweeps;
}

// Fast mode: every thread takes blocks of vertices (blocks(): a new order per sweep) and moves each vertex as soon as it
// has decided, on the state it reads at that moment; community totals change by atomic integer additions. One thread:
// a serial sweep, the same for a seed.
template <class W>
int move_async(const G<W> g, const i64* kf, double gf, double tol, int L, i32* com, i64* K, char* aff, int T,
               std::vector<Scratch>& sc, double inv_s, u64 key) {
    const i32 n = g.n;
    int sweeps = 0;
    std::vector<i32> blk;
    i64 moved = 0, sum = 0;
    bool stop = false;
    double tsw = verbosity() > 1 ? now() : 0;
#pragma omp parallel num_threads(team(T)) if (T > 1)
    {
        Scratch& s = sc[omp_get_thread_num()];
        for (int sw = 0; sw < L; ++sw) {
#pragma omp single
            blocks(n, mix(key ^ (u64)sw), blk);
#pragma omp for schedule(dynamic, 1) reduction(+ : moved, sum)
            for (size_t q = 0; q < blk.size(); ++q)
            for (i32 u = blk[q] * BLOCK, u1 = std::min(n, u + BLOCK); u < u1; ++u) {
                if (!ld(aff[u])) continue;
                st(aff[u], (char)0);
                double x;
                const i32 b = best<true, false>(g, u, com, K, kf, gf, s, x);
                const i32 d = com[u];
                if (b == d) continue;
                __atomic_fetch_sub(&K[d], kf[u], __ATOMIC_RELAXED);
                __atomic_fetch_add(&K[b], kf[u], __ATOMIC_RELAXED);
                st(com[u], b);
                ++moved;
                sum += std::llround(x);
                for (i64 e = g.ptr[u]; e < g.end[u]; ++e) {
                    const i32 v = g.idx[e];
                    if (v != u && ld(com[v]) != b && !ld(aff[v])) st(aff[v], (char)1);
                }
            }
#pragma omp single
            {
                ++sweeps;
                stop = moved == 0 || (double)sum <= tol;
                if (verbosity() > 1) {
                    const double t = now();
                    std::fprintf(stderr, "  sweep %d: %lld moved, gain %.4g (tol %.4g), %.4fs\n", sweeps, (long long)moved,
                                 (double)sum * inv_s, tol * inv_s, t - tsw);
                    tsw = t;
                }
                moved = 0;
                sum = 0;
            }
            if (stop) break;
        }
    }
    return sweeps;
}

// ---- refinement ----------------------------------------------------------------------------------------------------
// Each community of P (labels P, totals K) splits into parts, all singletons at first. A vertex still alone and well
// connected to its community joins a well-connected part of it (or stays), with probability ~ exp(gain / theta) over
// the choices with gain >= 0 (theta 0: the best one). gf, theta: fixed-point units.
//
// Every vertex a singleton part, with its weight to the rest of its community (cext)
template <class W>
void refine_init(const G<W> g, const i64* kf, const i32* P, i32* R, i64* Kr, i32* size, i64* cext, int T) {
#pragma omp parallel for schedule(dynamic, 1024) num_threads(team(T)) if (T > 1)
    for (i32 u = 0; u < g.n; ++u) {
        const i32 c = P[u];
        R[u] = u;
        Kr[u] = kf[u];
        size[u] = 1;
        cext[u] = own_sum(g, g.ptr[u], g.end[u], P, c, u);
    }
}

// out = the x of in[0, m) (in null: 0 .. m - 1) with f(x) true, in order; f runs once per x, on the team. in may be
// out's data.
template <class F>
void filter(const i32* in, i64 m, std::vector<i32>& out, std::vector<i32>& tmp, int T, F f) {
    if (tmp.size() < (size_t)m) tmp.resize(m);
    const int nt = m < 8 * SMALL_SWEEP ? 1 : team(T);
    std::vector<i64> cnt((size_t)nt + 1, 0);
#pragma omp parallel num_threads(nt) if (nt > 1)
    {
        const int t = omp_get_thread_num(), k = omp_get_num_threads();
        const i64 a = m * t / k, z = m * (t + 1) / k;
        i64 c = a;
        for (i64 i = a; i < z; ++i) {
            const i32 x = in ? in[i] : (i32)i;
            if (f(x)) tmp[c++] = x;
        }
        cnt[t + 1] = c - a;
#pragma omp barrier
#pragma omp single
        {
            for (int j = 0; j < k; ++j) cnt[j + 1] += cnt[j];
            out.resize(cnt[k]);
        }
        std::copy(tmp.begin() + a, tmp.begin() + c, out.begin() + cnt[t]);
    }
}

// Deterministic mode, the GPU build's refinement (both give the same parts): rounds, round t letting wave
// t % REFINE_WAVES decide (a vertex's wave from wkey), every decision on the state before the round. A singleton u
// well connected to its community picks a well-connected part of it with gain >= 0, or stays: the largest
// gain / theta plus Gumbel noise from (key, t, u, part), staying counted as gain 0 (theta 0: the best gain, if > 0);
// ties to the smaller id. Then the accepted moves apply: u moves unless it is the smaller end of a pair that chose
// each other, and only if its target stays; joiners of one part also turn their edges to each other internal. A
// vertex that stayed or moved decides no more; one whose move was not accepted tries again at its wave's next turn,
// unless somebody joined it. Stops when REFINE_WAVES rounds in a row moved nothing, after REFINE_ROUNDS turns of each
// wave, or when nobody is left. Returns the rounds.
template <class W>
int refine_waves(const G<W> g, const i64* kf, double gf, double theta, u64 key, u64 wkey, const i32* P, const i64* K,
                 i32* R, i64* Kr, i32* size, i64* cext, double* kw, char* act, i32* tgt, i64* wtr,
                 std::vector<i32> (&lst)[REFINE_WAVES], std::vector<i32>& tmp, int T, std::vector<Scratch>& sc) {
    const i32 n = g.n;
    refine_init(g, kf, P, R, Kr, size, cext, T);
    auto part_kw = [&](i64 St, i32 p) {  // p's total, -1 when p is not well connected (St: its community's)
        const i64 kr = Kr[p];
        return (double)cext[p] < gf * (double)kr * (double)(St - kr) ? -1.0 : (double)kr;
    };
#pragma omp parallel for schedule(static) num_threads(team(T)) if (T > 1)
    for (i32 u = 0; u < n; ++u) {
        act[u] = 1;
        tgt[u] = -1;
        kw[u] = part_kw(K[P[u]], u);
    }
    for (int v = 0; v < REFINE_WAVES; ++v)
        filter(nullptr, n, lst[v], tmp, T, [&](i32 u) { return mix(wkey ^ (u64)u) % REFINE_WAVES == (u64)v; });
    const double inv = 1.0 / theta;
    const bool rnd = theta > 0 && inv < INFINITY;  // theta so small that 1 / theta overflows: the best part
    auto decide = [&](i32 u, u64 rkey, Scratch& s) {  // tgt[u] and wtr[u], or act[u] = 0 (stays)
        if (kw[u] < 0) {  // u not well connected
            act[u] = 0;
            return;
        }
        Scratch::Acc a = s.acc();
        pick<false>(g, g.ptr[u], g.end[u], P, P[u], u, R, a);  // edges out of u's community: under u, skipped below
        s.put(a);
        const double gk = gf * (double)kf[u];
        double top = -1;  // the best gain >= 0 (-1: none)
        i32 b = u;
        for (i32 i = 0; i < s.k; ++i) {
            const i32 p = s.cand[i];
            const double kr = kw[p];
            if (p == u || kr < 0) continue;  // part not well connected
            const double x = (double)s.cw[i] - gk * kr;
            if (x >= 0 && (x > top || (x == top && p < b))) {
                top = x;
                b = p;
            }
        }
        if (top <= 0) b = u;  // without randomness only a positive gain moves u
        if (rnd && top >= 0) {
            double bs = -INFINITY;
            i32 bp = INT_MAX;
            if (-top * inv > -GUMBEL_CUT) {
                bs = -top * inv + (double)gumbel(rkey, u, u);
                bp = u;
            }
            for (i32 i = 0; i < s.k; ++i) {
                const i32 p = s.cand[i];
                const double kr = kw[p];
                if (p == u || kr < 0) continue;
                const double x = (double)s.cw[i] - gk * kr;
                if (x < 0) continue;
                const double z = (x - top) * inv;
                if (z <= -GUMBEL_CUT) continue;
                const double sc = z + (double)gumbel(rkey, u, p);
                if (sc > bs || (sc == bs && p < bp)) {
                    bs = sc;
                    bp = p;
                }
            }
            if (bp != INT_MAX) b = bp;  // always: the best part's z is 0
        }
        if (b == u)
            act[u] = 0;
        else {
            tgt[u] = b;
            wtr[u] = s.cw[s.slot[b]];
        }
        s.clear();
    };
    auto moving = [&](i32 u) {  // u moves unless it is the smaller end of a pair that chose each other
        const i32 t = tgt[u];
        return t >= 0 && !(tgt[t] == u && u < t);
    };
    auto accepted = [&](i32 u) { return moving(u) && !moving(tgt[u]); };  // ... and its target stays
    auto apply = [&](i32 u) -> i64 {
        if (!accepted(u)) return 0;
        const i32 p = tgt[u];
        i64 co = 0;  // edges to others joining p now
        for (i64 e = g.ptr[u]; e < g.end[u]; ++e) {
            const i32 v = g.idx[e];
            if (v != u && tgt[v] == p && accepted(v)) co += g.wt(e);
        }
        R[u] = p;
        __atomic_fetch_add(&Kr[p], kf[u], __ATOMIC_RELAXED);
        __atomic_fetch_add(&size[p], 1, __ATOMIC_RELAXED);
        __atomic_fetch_add(&cext[p], cext[u] - 2 * wtr[u] - co, __ATOMIC_RELAXED);
        size[u] = 0;
        Kr[u] = 0;
        act[u] = 0;
        return 1;
    };
    auto keep = [&](i32 u) {  // after the round: clear u's choice; refresh the part u joined; u to decide again?
        tgt[u] = -1;
        const i32 p = R[u];
        if (p != u) {
            const double x = part_kw(K[P[u]], p);  // the same value from every vertex that joined p
            __atomic_store(&kw[p], &x, __ATOMIC_RELAXED);
        }
        return act[u] && size[u] == 1 && p == u;
    };
    i64 left = 0;
    for (auto& l : lst) left += (i64)l.size();
    int t = 0, idle = 0;
    while (t < REFINE_ROUNDS * REFINE_WAVES && left > 0) {
        std::vector<i32>& L = lst[t % REFINE_WAVES];
        const u64 rkey = mix(key ^ (u64)t);  // this round's draws
        const i64 m = (i64)L.size();
        i64 moved = 0;
#pragma omp parallel num_threads(team(T)) if (T > 1 && m >= SMALL_SWEEP)
        {
            Scratch& s = sc[omp_get_thread_num()];
#pragma omp for schedule(dynamic, 256)
            for (i64 i = 0; i < m; ++i) {
                if (i + (i64)PFR < m) pf_row(g, L[i + PFR]);
                const i32 u = L[i];
                if (act[u] && size[u] == 1 && R[u] == u) decide(u, rkey, s);
            }
#pragma omp for schedule(dynamic, 256) reduction(+ : moved)
            for (i64 i = 0; i < m; ++i) moved += apply(L[i]);
        }
        filter(L.data(), m, L, tmp, T, keep);
        left = 0;
        for (auto& l : lst) left += (i64)l.size();
        ++t;
        idle = moved == 0 ? idle + 1 : 0;
        if (idle >= REFINE_WAVES) break;
    }
    return t;
}

// Fast mode: all vertices at once, in blocks (blocks()), each with its own random sequence. u's part is u until u
// moves (only u moves u). Leaving: size[u] 1 -> 0, which fails when somebody joined u meanwhile; joining: size[r]
// s -> s + 1 for s > 0, which fails when r's own vertex left meanwhile (then u goes back). So a part never loses its
// founder after it was joined, and every part stays connected. Totals of parts change by atomic integer additions.
template <class W>
void refine_async(const G<W> g, const i64* kf, double gf, double theta, u64 key, const i32* P, const i64* K,
                  i32* R, i64* Kr, i32* size, i64* cext, int T, std::vector<Scratch>& sc) {
    const i32 n = g.n;
    refine_init(g, kf, P, R, Kr, size, cext, T);
    std::vector<i32> blk;
    blocks(n, mix(key ^ ORDER), blk);
#pragma omp parallel num_threads(team(T)) if (T > 1)
    {
        Scratch& s = sc[omp_get_thread_num()];
#pragma omp for schedule(dynamic, 1)
        for (size_t q = 0; q < blk.size(); ++q)
        for (i32 u = blk[q] * BLOCK, u1 = std::min(n, u + BLOCK); u < u1; ++u) {
            if (ld(size[u]) != 1) continue;
            const i32 c = P[u];
            const i64 St = K[c];
            const i64 ku = kf[u];
            const i64 eu = ld(cext[u]);
            if ((double)eu < gf * (double)ku * (double)(St - ku)) continue;  // u not well connected
            Scratch::Acc a = s.acc();
            pick<true>(g, g.ptr[u], g.end[u], P, c, u, R, a);  // edges out of c: under u, skipped below
            s.put(a);
            s.cc.assign(1, u);  // staying alone: gain 0
            s.cg.assign(1, 0.0);
            double top = 0;
            i32 pick = u;
            const double gk = gf * (double)ku;
            for (i32 i = 0; i < s.k; ++i) {
                const i32 r = s.cand[i];
                if (r == u) continue;
                const i64 kr = ld(Kr[r]);
                if ((double)ld(cext[r]) < gf * (double)kr * (double)(St - kr)) continue;  // part not well connected
                const double x = (double)s.cw[i] - gk * (double)kr;
                if (x < 0) continue;
                s.cc.push_back(r);
                s.cg.push_back(x);
                if (x > top) {
                    top = x;
                    pick = r;
                }
            }
            if (theta > 0 && s.cc.size() > 1) {
                Seq rng{mix(key ^ (u64)u)};
                s.cum.resize(s.cc.size());
                for (size_t i = 0; i < s.cc.size(); ++i) s.cum[i] = (s.cg[i] - top) / theta;
                exp_neg_batch(s.cum.data(), (i32)s.cc.size());
                double t = 0;
                for (size_t i = 0; i < s.cc.size(); ++i) s.cum[i] = t += s.cum[i];
                const double x = rng.unit() * t;
                size_t i = std::upper_bound(s.cum.begin(), s.cum.end(), x) - s.cum.begin();
                pick = s.cc[std::min(i, s.cc.size() - 1)];
            }
            if (pick != u) {
                i32 one = 1;
                if (__atomic_compare_exchange_n(&size[u], &one, 0, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
                    i32 sz = ld(size[pick]);
                    bool in = false;
                    while (sz > 0 && !(in = __atomic_compare_exchange_n(&size[pick], &sz, sz + 1, true,
                                                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED))) {
                    }
                    if (in) {
                        st(R[u], pick);
                        __atomic_fetch_add(&Kr[pick], ku, __ATOMIC_RELAXED);
                        __atomic_fetch_add(&cext[pick], eu - 2 * s.cw[s.slot[pick]], __ATOMIC_RELAXED);
                    } else
                        st(size[u], 1);  // pick's vertex left: stay (nobody could join u while its size was 0)
                }
            }
            s.clear();
        }
    }
}

// ---- bookkeeping on the team -----------------------------------------------------------------------------------------
// Exclusive prefix sums of x[0 .. m) in place; returns the total. Two passes over one static block per thread when
// the team has several threads and m is large, else one pass.
template <class X>
i64 prefix(X* x, i64 m, int T) {
    const int nt = team(T);
    if (nt == 1 || m < 32768) {
        i64 s = 0;
        for (i64 i = 0; i < m; ++i) {
            const i64 v = x[i];
            x[i] = (X)s;
            s += v;
        }
        return s;
    }
    std::vector<i64> part((size_t)nt + 1, 0);
    int used = nt;
#pragma omp parallel num_threads(nt)
    {
        const int t = omp_get_thread_num(), k = omp_get_num_threads();
        const i64 a = m * t / k, b = m * (t + 1) / k;
        i64 s = 0;
        for (i64 i = a; i < b; ++i) s += x[i];
        part[t + 1] = s;
#pragma omp barrier
#pragma omp single
        {
            for (int i = 0; i < k; ++i) part[i + 1] += part[i];
            used = k;
        }
        s = part[t];
        for (i64 i = a; i < b; ++i) {
            const i64 v = x[i];
            x[i] = (X)s;
            s += v;
        }
    }
    return part[used];
}

// Vertices grouped by label (lab[u] in [0, N)): group c is mem[off[c] .. off[c + 1]), in vertex order. On the team:
// counts and places by atomic additions, then sorts each group (for labels with many small groups: the parts).
void group(i32 n, const i32* lab, i32 N, std::vector<i64>& off, std::vector<i32>& mem, int T) {
    off.resize((size_t)N + 1);
    if (team(T) == 1 || n < 32768) {
        std::fill(off.begin(), off.end(), 0);
        for (i32 u = 0; u < n; ++u) ++off[lab[u] + 1];
        for (i32 c = 0; c < N; ++c) off[c + 1] += off[c];
        std::vector<i64> pos(off.begin(), off.end() - 1);
        for (i32 u = 0; u < n; ++u) mem[pos[lab[u]]++] = u;
        return;
    }
#pragma omp parallel num_threads(team(T))
    {
#pragma omp for schedule(static)
        for (i32 c = 0; c <= N; ++c) off[c] = 0;
#pragma omp for schedule(static)
        for (i32 u = 0; u < n; ++u) __atomic_fetch_add(&off[lab[u]], (i64)1, __ATOMIC_RELAXED);
    }
    prefix(off.data(), (i64)N + 1, T);
    std::vector<i64> pos(N);
#pragma omp parallel num_threads(team(T))
    {
#pragma omp for schedule(static)
        for (i32 c = 0; c < N; ++c) pos[c] = off[c];
#pragma omp for schedule(static)
        for (i32 u = 0; u < n; ++u) mem[__atomic_fetch_add(&pos[lab[u]], (i64)1, __ATOMIC_RELAXED)] = u;
#pragma omp for schedule(dynamic, 256)
        for (i32 c = 0; c < N; ++c)
            if (off[c + 1] - off[c] > 1) std::sort(mem.begin() + off[c], mem.begin() + off[c + 1]);
    }
}

// ---- aggregation ---------------------------------------------------------------------------------------------------
// One vertex per part of R, numbered in label order; weights summed over the parts' members (vertex order) and their
// edges (CSR order), so every row comes out the same whichever thread builds it. init: each new vertex starts in the
// community of P its members are in (labelled by the community's lowest new vertex).
template <class W>
void aggregate(const G<W> g, const i64* kf, const i32* R, const i32* P, i32* newid, Level& out,
               std::vector<i64>& kf_out, i32* init, std::vector<i32>& ren, std::vector<i64>& off,
               std::vector<i32>& mem, int T, std::vector<Scratch>& sc) {
    const i32 n = g.n;
    ren.resize(n);
#pragma omp parallel num_threads(team(T)) if (T > 1)
    {
#pragma omp for schedule(static)
        for (i32 c = 0; c < n; ++c) ren[c] = 0;
#pragma omp for schedule(static)
        for (i32 u = 0; u < n; ++u) st(ren[R[u]], 1);
    }
    const i32 N = (i32)prefix(ren.data(), n, T);  // ren[c]: c's number among the parts, when c is one
#pragma omp parallel for schedule(static) num_threads(team(T)) if (T > 1)
    for (i32 u = 0; u < n; ++u) newid[u] = ren[R[u]];
    group(n, newid, N, off, mem, T);
#pragma omp parallel num_threads(team(T)) if (T > 1)
    {
#pragma omp for schedule(static)
        for (i32 c = 0; c < n; ++c) ren[c] = INT_MAX;  // now: community of P -> its lowest new vertex
#pragma omp for schedule(static)
        for (i32 u = 0; u < n; ++u) {
            i32 cur = ld(ren[P[u]]);
            while (newid[u] < cur &&
                   !__atomic_compare_exchange_n(&ren[P[u]], &cur, newid[u], true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            }
        }
    }
    kf_out.resize(N);
    std::vector<i64> ub((size_t)N + 1);
    ub[N] = 0;
#pragma omp parallel for schedule(dynamic, 256) num_threads(team(T)) if (T > 1)
    for (i32 C = 0; C < N; ++C) {
        i64 deg = 0, k = 0;
        for (i64 i = off[C]; i < off[C + 1]; ++i) {
            const i32 u = mem[i];
            deg += g.end[u] - g.ptr[u];
            k += kf[u];
        }
        ub[C] = deg;
        kf_out[C] = k;
        init[C] = ren[P[mem[off[C]]]];
    }
    prefix(ub.data(), (i64)N + 1, T);
    // Row C gets room for all its members' edges and keeps the gap after its distinct neighbours (no copy into a
    // packed graph). The two levels' arrays are kept from level to level and never zeroed: only the first, largest
    // level maps new memory, faulted in by the threads that fill it.
    out.n = N;
    out.ptr.swap(ub);
    out.end.resize(N);
    out.idx.resize(out.ptr[N]);
    out.w.resize(out.ptr[N]);
#pragma omp parallel num_threads(team(T)) if (T > 1)
    {
        Scratch& s = sc[omp_get_thread_num()];
#pragma omp for schedule(dynamic, 16)
        for (i32 C = 0; C < N; ++C) {
            Scratch::Acc a = s.acc();
            for (i64 i = off[C]; i < off[C + 1]; ++i) {
                const i32 u = mem[i];
                scan<false>(g, g.ptr[u], g.end[u], newid, -1, a);
            }
            s.put(a);
            const i64 b = out.ptr[C];
            std::copy(s.cand.begin(), s.cand.begin() + s.k, out.idx.begin() + b);
            std::copy(s.cw, s.cw + s.k, out.w.begin() + b);
            out.end[C] = b + s.k;
            s.clear();
        }
    }
}

template <class W>
i64 edges(const G<W> g) {
    i64 m = 0;
    for (i32 u = 0; u < g.n; ++u) m += g.end[u] - g.ptr[u];
    return m;
}

i32 distinct(i32 n, const i32* lab, std::vector<char>& seen, int T) {
    seen.resize(n);
    i32 k = 0;
#pragma omp parallel num_threads(team(T)) if (T > 1)
    {
#pragma omp for schedule(static)
        for (i32 u = 0; u < n; ++u) seen[u] = 0;
#pragma omp for schedule(static)
        for (i32 u = 0; u < n; ++u)
            if (!ld(seen[lab[u]])) st(seen[lab[u]], (char)1);
#pragma omp for schedule(static) reduction(+ : k)
        for (i32 u = 0; u < n; ++u) k += seen[u];
    }
    return k;
}

}  // namespace

// Every array of a call. leiden() makes one per call unless the caller passes one to keep (work_new): then the next
// call finds the memory mapped, and resize() only grows it (no array here needs zeroing: each is written before it is
// read, or zeroed where it is used). One call at a time.
struct Work {
    std::vector<Scratch> sc;
    std::vector<double> k, gv, kw;
    std::vector<i64> kf0, K, Kr, cext, cstart, cstart0, off, kf, kf_next, cnt, wtr;
    std::vector<i32> q, com, P, R, size, newid, map, init, tgt, col, order, mem, ren, order0, col0, first, ids, lab,
        rtmp, piece, rl[REFINE_WAVES];
    std::vector<char> aff, seen, act;
    Level lv[2];
    bool done = true;  // false while a call runs: one that did not finish (bad_alloc) may have left a scan open
};

void* work_new() { return new Work; }
void work_free(void* w) { delete static_cast<Work*>(w); }

namespace {
// The communities of a graph (wk.q: a label < n per vertex); the caller has pinned the threads
template <class W>
void partition(i32 n, const i64* ptr, const i32* idx, const W* w, const Params& p, Work& wk, Stats& st) {
    const int T = std::max(1, p.threads);
    const bool det = p.deterministic;
    const double t0 = now();
    double tw = 0, ta = 0, tlv = 0;
    auto& q = wk.q;

    // fixed point: the largest power of two that keeps 2m below 2^61; deterministic mode: that keeps 2m's bound
    // nnz * (largest weight) below 2^61, exact (the GPU build sums 2m in another order: its last bits may differ)
    double two_m_d = 0;
    if (det) {
        double mw = 0;
#pragma omp parallel for schedule(static) num_threads(team(T)) if (T > 1) reduction(max : mw)
        for (i64 e = ptr[0]; e < ptr[n]; ++e) mw = std::max(mw, (double)w[e]);
        two_m_d = (double)(ptr[n] - ptr[0]) * mw;
    } else {
        auto& k = wk.k;
        k.resize(n);
#pragma omp parallel for schedule(static) num_threads(team(T)) if (T > 1)
        for (i32 u = 0; u < n; ++u) {
            double x = 0;
            for (i64 e = ptr[u]; e < ptr[u + 1]; ++e) x += (double)w[e];
            k[u] = x;
        }
        for (i32 u = 0; u < n; ++u) two_m_d += k[u];
    }
    q.resize(n);
    std::iota(q.begin(), q.end(), 0);
    if (two_m_d > 0) {
        int e2;
        std::frexp(two_m_d, &e2);
        const int shift = std::min(1000, std::max(-1000, 61 - e2));  // G::shift; scale = 2^shift
        const double scale = std::ldexp(1.0, shift), inv_s = std::ldexp(1.0, -shift);
        const G<W> g0{n, ptr, ptr + 1, idx, w, scale, shift, ptr[n]};
        auto& kf0 = wk.kf0;
        kf0.resize(n);
#pragma omp parallel for schedule(static) num_threads(team(T)) if (T > 1)
        for (i32 u = 0; u < n; ++u) {
            i64 x = 0;
            for (i64 e = ptr[u]; e < ptr[u + 1]; ++e) x += g0.wt(e);
            kf0[u] = x;
        }
        i64 two_m = 0;
        for (i32 u = 0; u < n; ++u) two_m += kf0[u];
        tw = now();
        if (two_m > 0) {
            const double gf = p.resolution / (double)two_m;
            const double theta = p.randomness * scale;

            auto& sc = wk.sc;
            if (sc.size() < (size_t)T) sc.resize(T);
            const bool fresh = !wk.done;
            wk.done = false;
#pragma omp parallel for schedule(static, 1) num_threads(team(T)) if (T > 1)
            for (int t = 0; t < T; ++t) sc[t].init(n, fresh);  // each thread touches its own arrays first
            auto &com = wk.com, &P = wk.P, &R = wk.R, &size = wk.size, &newid = wk.newid, &map = wk.map,
                 &init = wk.init, &tgt = wk.tgt, &col = wk.col, &order = wk.order, &mem = wk.mem, &ren = wk.ren,
                 &order0 = wk.order0, &col0 = wk.col0;
            auto &K = wk.K, &Kr = wk.Kr, &cext = wk.cext, &cstart = wk.cstart, &cstart0 = wk.cstart0, &off = wk.off,
                 &kf = wk.kf, &kf_next = wk.kf_next;
            auto& aff = wk.aff;
            auto& seen = wk.seen;
            auto& gv = wk.gv;
            auto& lv = wk.lv;
            for (auto* x : {&com, &P, &R, &size, &newid, &map, &init, &order, &mem}) x->resize(n);
            for (auto* x : {&K, &Kr, &cext}) x->resize(n);
            aff.resize(n);
            cstart0.clear();  // level 0's colouring: this graph's, made in the first iteration
            if (det) {
                tgt.resize(n);
                col.resize(n);
                gv.resize(n);
                wk.kw.resize(n);
                wk.wtr.resize(n);
                wk.act.resize(n);
            }
            ta = now();

            for (int it = 0; it < std::max(1, p.iterations); ++it) {
                kf = kf0;
                std::iota(map.begin(), map.end(), 0);
                std::copy(q.begin(), q.end(), com.begin());
                double tol = p.tolerance * (double)two_m / 2;
                // One level on graph g (membership com): returns true when every community is one vertex.
                auto level = [&](const auto& g, int lvl, Level& dst) -> bool {
                    const i32 nl = g.n;
                    const double tl = now();
                    const bool serial = !det && nl < p.serial_below;
                    const u64 key = name(p.seed, lvl ? (u64)it : 0, (u64)lvl, COLOUR);  // level 0: same every iteration
                    i32 ncol = 1;
                    if (serial) {
                        std::iota(order.begin(), order.begin() + nl, 0);
                        std::sort(order.begin(), order.begin() + nl,
                                  [key](i32 a, i32 b) { return mix(key ^ (u64)a) < mix(key ^ (u64)b); });
                        cstart.assign({0, (i64)nl});
                    } else if (det) {
                        if (lvl == 0 && !cstart0.empty()) {
                            std::copy(order0.begin(), order0.end(), order.begin());
                            std::copy(col0.begin(), col0.end(), col.begin());
                            cstart = cstart0;
                            ncol = (i32)cstart.size() - 1;
                        } else {
                            ncol = colour(g, key, col, order, cstart, sc[0]);
                            if (lvl == 0) {
                                order0.assign(order.begin(), order.begin() + nl);
                                col0.assign(col.begin(), col.begin() + nl);
                                cstart0 = cstart;
                            }
                        }
                    }
                    const double tc = now();
#pragma omp parallel num_threads(team(T)) if (T > 1)
                    {
#pragma omp for schedule(static)
                        for (i32 u = 0; u < nl; ++u) {
                            K[u] = 0;
                            aff[u] = 1;
                        }
#pragma omp for schedule(static)
                        for (i32 u = 0; u < nl; ++u) __atomic_fetch_add(&K[com[u]], kf[u], __ATOMIC_RELAXED);
                    }
                    const int L = lvl == 0 ? p.max_sweeps : UPPER_SWEEPS;
                    const int sw = det || serial
                                       ? move_nodes(g, kf.data(), gf, tol, L, serial, col.data(), com.data(), K.data(),
                                                    aff.data(), tgt.data(), gv.data(), order, cstart, T, sc, inv_s)
                                       : move_async(g, kf.data(), gf, tol, L, com.data(), K.data(), aff.data(), T, sc,
                                                    inv_s, name(p.seed, (u64)it, (u64)lvl, ORDER));
                    st.sweeps += sw;
                    ++st.levels;
                    const double tm = now();
                    const i32 nP = distinct(nl, com.data(), seen, T);
                    if (verbose())
                        std::fprintf(stderr,
                                     "eca-leiden: it %d level %d: %d vertices, %lld edges, %d colours, %d sweeps, %d communities",
                                     it, lvl, nl, (long long)edges(g), ncol, sw, nP);
                    if (nP == nl) {
                        tlv += now() - tl;
                        if (verbose()) std::fprintf(stderr, ", %.3fs\n", now() - tl);
                        return true;
                    }
                    std::copy(com.begin(), com.begin() + nl, P.begin());
                    const u64 rkey = name(p.seed, (u64)it, (u64)lvl, REFINE);
                    int rounds = 0;
                    if (det)
                        rounds = refine_waves(g, kf.data(), gf, theta, rkey, name(p.seed, (u64)it, (u64)lvl, ORDER) ^ REFINE,
                                              P.data(), K.data(), R.data(), Kr.data(), size.data(), cext.data(),
                                              wk.kw.data(), wk.act.data(), tgt.data(), wk.wtr.data(), wk.rl, wk.rtmp, T,
                                              sc);
                    else
                        refine_async(g, kf.data(), gf, theta, rkey, P.data(), K.data(), R.data(), Kr.data(),
                                     size.data(), cext.data(), T, sc);
                    const double tr = now();
                    i32 nR = distinct(nl, R.data(), seen, T);
                    if (nR == nl) {  // refinement merged nothing: aggregate on P (igraph)
                        std::copy(P.begin(), P.begin() + nl, R.begin());
                        nR = nP;
                    }
                    aggregate(g, kf.data(), R.data(), P.data(), newid.data(), dst, kf_next, init.data(), ren, off, mem,
                              T, sc);
#pragma omp parallel for schedule(static) num_threads(team(T)) if (T > 1)
                    for (i32 u = 0; u < n; ++u) map[u] = newid[map[u]];
                    std::copy(init.begin(), init.begin() + dst.n, com.begin());
                    kf.swap(kf_next);
                    tol /= p.tolerance_drop;
                    tlv += now() - tl;
                    if (verbose())
                        std::fprintf(stderr,
                                     ", %d rounds, %d parts, %.3fs (colour %.3f, move %.3f, refine %.3f, aggregate %.3f)\n",
                                     rounds, nR, now() - tl, tc - tl, tm - tc, tr - tm, now() - tr);
                    return false;
                };
                bool done = level(g0, 0, lv[0]);
                for (int lvl = 1, cur = 0; !done && lvl < 100; ++lvl, cur ^= 1)
                    done = level(lv[cur].view(), lvl, lv[cur ^ 1]);
#pragma omp parallel for schedule(static) num_threads(team(T)) if (T > 1)
                for (i32 u = 0; u < n; ++u) q[u] = com[map[u]];
            }
            if (verbose())
                std::fprintf(stderr, "eca-leiden: weights %.3f, arrays %.3f, levels %.3f, between levels %.3f\n", tw - t0,
                             ta - tw, tlv, now() - ta - tlv);
        }
    }
    wk.done = true;
}

// The communities split into their connected pieces (edges of weight > 0 inside a community): the levels can leave a
// community that is not connected (2 of 42 deterministic runs of 0.2.0, docs/experiments.md 54), and two groups of
// vertices with no edge between them should not share a label; splitting one only raises the modularity. Union-find
// on the team: a root is only ever hooked under a smaller one, so each piece ends as its smallest vertex whatever the
// threads' order (the GPU build: the same pieces).
template <class W>
void pieces(i32 n, const i64* ptr, const i32* idx, const W* w, const i32* q, i32* par, int T) {
    auto find = [par](i32 x) {
        for (;;) {
            const i32 p = ld(par[x]);
            if (p == x) return x;
            const i32 gp = ld(par[p]);
            if (gp != p) st(par[x], gp);  // halving: gp stays an ancestor of x
            x = p;
        }
    };
#pragma omp parallel num_threads(team(T)) if (T > 1)
    {
#pragma omp for schedule(static)
        for (i32 u = 0; u < n; ++u) par[u] = u;
#pragma omp for schedule(dynamic, 1024)
        for (i32 u = 0; u < n; ++u)
            for (i64 e = ptr[u]; e < ptr[u + 1]; ++e) {
                i32 a = u, b = idx[e];
                if (b >= a || q[b] != q[a] || !(w[e] > 0)) continue;  // each edge once, from its larger end
                for (;;) {
                    a = find(a);
                    b = find(b);
                    if (a == b) break;
                    if (a < b) std::swap(a, b);
                    i32 x = a;
                    if (__atomic_compare_exchange_n(&par[a], &x, b, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) break;
                }
            }
        // every vertex to its root by reads only (halving here could write back an ancestor read before another
        // thread set that vertex to its root; the others only write roots meanwhile)
#pragma omp for schedule(static)
        for (i32 u = 0; u < n; ++u) {
            i32 x = u;
            for (i32 a; (a = ld(par[x])) != x;) x = a;
            st(par[u], x);
        }
    }
}

// labels by community size, largest first; ties by lowest vertex
void canonical(i32 n, const i32* q, i32* out, Work& wk) {
    auto& cnt = wk.cnt;
    auto &first = wk.first, &ids = wk.ids, &lab = wk.lab;
    cnt.assign(n, 0);
    first.assign(n, n);
    ids.clear();
    lab.resize(n);
    for (i32 u = 0; u < n; ++u) {
        ++cnt[q[u]];
        first[q[u]] = std::min(first[q[u]], u);
    }
    for (i32 c = 0; c < n; ++c)
        if (cnt[c]) ids.push_back(c);
    std::sort(ids.begin(), ids.end(),
              [&](i32 a, i32 b) { return cnt[a] != cnt[b] ? cnt[a] > cnt[b] : first[a] < first[b]; });
    for (size_t i = 0; i < ids.size(); ++i) lab[ids[i]] = (i32)i;
    for (i32 u = 0; u < n; ++u) out[u] = lab[q[u]];
}

}  // namespace

template <class W>
Stats leiden(i32 n, const i64* ptr, const i32* idx, const W* w, const Params& p, i32* out, void* work) {
    const double t0 = now();
    const int T = std::max(1, p.threads);
    const Pin pin(p.pin ? T : 1);
    Stats st;
    if (n <= 0) return st;
    std::unique_ptr<Work> own(work ? nullptr : new Work);
    Work& wk = work ? *static_cast<Work*>(work) : *own;
    partition(n, ptr, idx, w, p, wk, st);
    const double tp = now();
    wk.piece.resize(n);
    pieces(n, ptr, idx, w, wk.q.data(), wk.piece.data(), T);
    const double tc = now();
    canonical(n, wk.piece.data(), out, wk);
    st.seconds = now() - t0;
    if (verbose())
        std::fprintf(stderr, "eca-leiden: partition %.3f, pieces %.3f, canonical %.3f\n", tp - t0, tc - tp,
                     st.seconds - (tc - t0));
    return st;
}

template <class W>
double quality(i32 n, const i64* ptr, const i32* idx, const W* w, const i32* labels, double resolution) {
    std::vector<double> K(n, 0), in(n, 0);
    double two_m = 0;
    for (i32 u = 0; u < n; ++u)
        for (i64 e = ptr[u]; e < ptr[u + 1]; ++e) {
            const double x = (double)w[e];
            two_m += x;
            K[labels[u]] += x;
            if (labels[idx[e]] == labels[u]) in[labels[u]] += x;
        }
    if (!(two_m > 0)) return 0;
    double q = 0;
    for (i32 c = 0; c < n; ++c) q += in[c] - resolution * K[c] * K[c] / two_m;
    return q / two_m;
}

template <class W>
int check(i32 n, const i64* ptr, const i32* idx, const W* w, int threads) {
    const int T = std::max(1, threads);
    const Pin pin(T);
    // Rows must be strictly increasing (sorted, no duplicates; 5 otherwise: the caller sorts and sums them, then asks
    // again). Symmetry in one pass in memory order: every edge {u, v} with weight x adds a 64-bit hash of (min, max,
    // x) above the diagonal and subtracts it below, so the total is 0 when every edge has its mirror with the same
    // weight, and a missing or different mirror leaves it 0 with probability 2^-64. (Looking up each mirror by
    // binary search, random access, took 0.049 s for PBMC68k's 1.6 million edges on one thread: docs/experiments.md.)
    int bad = 0;
    u64 sum = 0;
#pragma omp parallel for schedule(dynamic, 1024) num_threads(team(T)) if (T > 1) reduction(max : bad) reduction(+ : sum)
    for (i32 u = 0; u < n; ++u)
        for (i64 e = ptr[u]; e < ptr[u + 1]; ++e) {
            const i32 v = idx[e];
            const W x = w[e];
            int b = 0;
            if (e > ptr[u] && v <= idx[e - 1])
                b = 5;
            else if (v < 0 || v >= n)
                b = 4;
            else if (!std::isfinite(x))
                b = 3;
            else if (x < 0)
                b = 2;
            else if (v != u) {
                const W y = x == 0 ? W(0) : x;  // -0 and 0: the same weight
                u64 bits = 0;
                std::memcpy(&bits, &y, sizeof y);
                const u64 lo = (u64)(std::uint32_t)std::min(u, v), hi = (u64)(std::uint32_t)std::max(u, v);
                const u64 h = mix(((hi << 32) | lo) ^ (bits * 0x9e3779b97f4a7c15ULL));
                sum += v > u ? h : 0 - h;
            }
            bad = std::max(bad, b);
        }
    return bad ? bad : sum != 0 ? 1 : 0;
}

template int check<float>(i32, const i64*, const i32*, const float*, int);
template int check<double>(i32, const i64*, const i32*, const double*, int);
template Stats leiden<float>(i32, const i64*, const i32*, const float*, const Params&, i32*, void*);
template Stats leiden<double>(i32, const i64*, const i32*, const double*, const Params&, i32*, void*);
template double quality<float>(i32, const i64*, const i32*, const float*, const i32*, double);
template double quality<double>(i32, const i64*, const i32*, const double*, const i32*, double);

}  // namespace EL_NS
}  // namespace el
