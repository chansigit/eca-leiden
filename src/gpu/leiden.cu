// eca-leiden on a GPU: the Leiden algorithm as the CPU build runs it (src/leiden.cpp: local moving, refinement into
// well-connected parts, aggregation of the parts, the aggregate graph starting from the unrefined partition;
// `iterations` full runs), with every weight a 64-bit integer (the same fixed point as the CPU build).
//
// Work is spread over warps (a row of up to WARP_DEG edges: one warp, its communities summed in a hash table in shared
// memory), blocks (up to BLOCK_DEG edges: one block, a larger table in shared memory) and, for longer rows, a block with
// its table in global memory (2 slots per edge). The sweeps of a level, and the refinement rounds, loop inside one
// resident kernel each (cooperative launch, grid-wide barriers, counters and worklists on the device); the host waits
// once per level (for its counts: sweeps, rounds, communities, parts).
//
// Fast mode: local moving lets every vertex move as soon as it has decided (community totals by atomic integer
// additions); a singleton community only moves into a singleton community with a smaller label, so two singletons do
// not swap. Refinement goes in rounds, each deciding on the state before it: every still-singleton, well-connected
// vertex picks a part (the best, or by exp(gain / theta) through Gumbel noise named by seed, vertex and part); a move
// whose target is moving too waits for the next round (a pair choosing each other: the larger vertex joins the
// smaller); so a part's founder never leaves once joined, and every part stays connected.
//
// Deterministic mode: the CPU build's deterministic mode step by step, so both give the same labels: the fixed-point
// scale from nnz times the largest weight (exact); local moving colour class by colour class (k_colour: the CPU
// build's greedy colouring in vertex order; the classes in the seed's order), a class's vertices all deciding on the
// state before it and moving at once, the class's other vertices still reading the totals before it (k_move_det: two
// copies of the totals); refinement in 2 waves; ties to the smaller id; every float and double operation rounded as the
// CPU's (--fmad=false; log_det).
//
// C interface for ctypes (eca_leiden/gpu.py): elg_*.

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <cooperative_groups.h>
#include <cub/cub.cuh>

namespace {

namespace cg = cooperative_groups;
using i32 = std::int32_t;
using i64 = std::int64_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using ull = unsigned long long;

// ---- errors --------------------------------------------------------------------------------------------------------
thread_local std::string last_error;

struct CudaError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
#define CK(x)                                                                                                    \
    do {                                                                                                         \
        cudaError_t e_ = (x);                                                                                    \
        if (e_ != cudaSuccess)                                                                                   \
            throw CudaError(std::string(#x) + ": " + cudaGetErrorString(e_) + " (" + std::to_string(__LINE__) + ")"); \
    } while (0)

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int verbosity() {
    static const int v = [] {
        const char* e = std::getenv("ECA_LEIDEN_VERBOSE");
        return e && *e ? std::atoi(e) : 0;
    }();
    return v;
}

// ---- sizes ---------------------------------------------------------------------------------------------------------
constexpr int WARPS = 8;              // warps per block in the warp kernels
constexpr int WARP_DEG = 128;         // rows up to this many edges: one warp, table of up to 256 slots
constexpr int WARP_CAP = 256;
constexpr int BLOCK_T = 256;          // threads per block in the block kernels
constexpr int BLOCK_DEG = 1024;       // rows up to this many edges: one block, table of up to 2048 slots
constexpr int BLOCK_CAP = 2048;
constexpr int UPPER_SWEEPS = 20;      // as the CPU build
constexpr int REFINE_ROUNDS = 32;     // cap on refinement rounds (each needs a move whose target stays)
constexpr int REFINE_WAVES = 2;      // refinement rounds take turns between 2 random halves of the vertices
constexpr double GUMBEL_CUT = 20.0;   // a choice this many theta below the best never wins: Gumbel noise lies in
                                      // [-2.9, 16.7] for 23-bit uniforms
enum : u64 { COLOUR = 1, REFINE = 2, ORDER = 3 };

// ---- random numbers by name (as the CPU build) ---------------------------------------------------------------------
__host__ __device__ inline u64 mix(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
inline u64 name(u64 seed, u64 iteration, u64 level, u64 stream) {
    return mix(mix(mix(mix(seed) ^ iteration) ^ level) ^ stream);
}
// log x for a positive normal float: the CPU build's log_det (src/leiden.cpp), its operations one by one, each rounded
// to nearest, so both get the same bits (CUDA's logf and libm's may differ in the last one)
__device__ inline float log_det(float x) {
    u32 b = __float_as_uint(x);
    int e = (int)(b >> 23) - 127;
    b = (b & 0x7fffffu) | 0x3f800000u;  // m in [1, 2)
    if (b >= 0x3fb504f3u) {             // m >= sqrt(2): m / 2
        b -= 0x00800000u;
        ++e;
    }
    const float f = __fsub_rn(__uint_as_float(b), 1.0f);
    const float s = __fdiv_rn(f, __fadd_rn(2.0f, f));
    const float s2 = __fmul_rn(s, s);
    const float r = __fmul_rn(
        s2, __fadd_rn(0.6666666666666666f,
                      __fmul_rn(s2, __fadd_rn(0.4f, __fmul_rn(s2, __fadd_rn(0.2857142857142857f,
                                                                           __fmul_rn(s2, 0.2222222222222222f)))))));
    const float lm = __fadd_rn(__fadd_rn(s, s), __fmul_rn(s, r));
    const float fe = __int2float_rn(e);
    return __fadd_rn(__fmul_rn(fe, 0.693145751953125f), __fadd_rn(__fmul_rn(fe, 1.42860677e-06f), lm));
}
// single precision: double logarithms cost most of the refinement where double precision runs at 1/64 (L40S)
__device__ inline float gumbel(u64 key, i32 u, i32 r) {
    const u64 x = mix(key ^ mix((u64)(u32)u ^ ((u64)(u32)r << 32)));
    const float U = ((float)(u32)(x >> 41) + 0.5f) * 0x1.0p-23f;  // (0, 1), exact
    return -log_det(-log_det(U));
}

// ---- device helpers ------------------------------------------------------------------------------------------------
template <class T>
__device__ inline T ldv(const T* p) {
    return *(const volatile T*)p;
}
template <class T>
__device__ inline void stv(T* p, T v) {
    *(volatile T*)p = v;
}
__device__ inline void add64(i64* p, i64 x) { atomicAdd((ull*)p, (ull)x); }

// lane-aggregated append of u to out (every lane of the warp calls it)
__device__ inline void append(bool keep, i32 u, i32* out, ull* c) {
    const unsigned b = __ballot_sync(0xffffffffu, keep);
    if (!b) return;
    const int l = threadIdx.x & 31, first = __ffs(b) - 1;
    ull base = 0;
    if (l == first) base = atomicAdd(c, (ull)__popc(b));
    base = __shfl_sync(0xffffffffu, base, first);
    if (keep) out[base + __popc(b & ((1u << l) - 1))] = u;
}
struct G {  // row u: edges ptr[u] .. end[u]
    i32 n;
    const i64* ptr;
    const i64* end;
    const i32* idx;
    const i64* w;
};

__device__ inline u32 hash32(i32 k) { return (u32)k * 2654435761u; }

// Table of (key, weight): keys -1 when free. P2: capacity a power of two (mask), else modulo.
template <bool P2>
struct Tab {
    i32* key;
    i64* val;
    u32 cap;
    __device__ u32 slot(u32 h) const { return P2 ? (h & (cap - 1)) : (h % cap); }
    __device__ void add(i32 k, i64 w) const {
        u32 s = slot(hash32(k));
        for (;;) {
            const i32 prev = atomicCAS(&key[s], -1, k);
            if (prev == -1 || prev == k) {
                atomicAdd((ull*)&val[s], (ull)w);
                return;
            }
            s = s + 1 == cap ? 0 : s + 1;
        }
    }
};

// A group of threads working on one row: a warp or a block.
struct WarpG {
    __device__ int rank() const { return threadIdx.x & 31; }
    __device__ int count() const { return 32; }
    __device__ void sync() const { __syncwarp(); }
    __device__ i64 sum(i64 x) const {
        for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
        return x;
    }
    __device__ int bcast(int x) const { return __shfl_sync(0xffffffffu, x, 0); }  // rank 0's x
    // the largest g, ties by the smallest c; every rank gets it (and the winner's v)
    __device__ void best(double& g, i32& c) const {
        i64 v = 0;
        best(g, c, v);
    }
    __device__ void best(double& g, i32& c, i64& v) const {
        for (int o = 16; o; o >>= 1) {
            const double og = __shfl_xor_sync(0xffffffffu, g, o);
            const i32 oc = __shfl_xor_sync(0xffffffffu, c, o);
            const i64 ov = __shfl_xor_sync(0xffffffffu, v, o);
            if (og > g || (og == g && oc < c)) {
                g = og;
                c = oc;
                v = ov;
            }
        }
    }
};

struct BlockRed {
    i64 s[32];
    double g[32];
    i32 c[32];
    int b;
};
struct BlockG {
    BlockRed* r;
    __device__ int rank() const { return threadIdx.x; }
    __device__ int count() const { return blockDim.x; }
    __device__ void sync() const { __syncthreads(); }
    __device__ i64 sum(i64 x) const {
        x = WarpG().sum(x);
        const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
        if ((threadIdx.x & 31) == 0) r->s[w] = x;
        __syncthreads();
        if (w == 0) {
            x = (threadIdx.x < nw) ? r->s[threadIdx.x] : 0;
            x = WarpG().sum(x);
            if (threadIdx.x == 0) r->s[0] = x;
        }
        __syncthreads();
        x = r->s[0];
        __syncthreads();
        return x;
    }
    __device__ int bcast(int x) const {
        if (threadIdx.x == 0) r->b = x;
        __syncthreads();
        x = r->b;
        __syncthreads();
        return x;
    }
    __device__ void best(double& g, i32& c) const {
        i64 v = 0;
        best(g, c, v);
    }
    __device__ void best(double& g, i32& c, i64& v) const {
        WarpG().best(g, c, v);
        const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
        if ((threadIdx.x & 31) == 0) {
            r->g[w] = g;
            r->c[w] = c;
            r->s[w] = v;
        }
        __syncthreads();
        if (w == 0) {
            double gg = -INFINITY;
            i32 cc = INT_MAX;
            i64 vv = 0;
            if (threadIdx.x < nw) {
                gg = r->g[threadIdx.x];
                cc = r->c[threadIdx.x];
                vv = r->s[threadIdx.x];
            }
            WarpG().best(gg, cc, vv);
            if (threadIdx.x == 0) {
                r->g[0] = gg;
                r->c[0] = cc;
                r->s[0] = vv;
            }
        }
        __syncthreads();
        g = r->g[0];
        c = r->c[0];
        v = r->s[0];
        __syncthreads();
    }
};

// ---- local moving --------------------------------------------------------------------------------------------------
struct MoveArgs {
    G g;
    const i64* kf;
    i32* com;
    i64* K;
    i32* sz;
    unsigned char* aff;
    double gf;
    i32* gkey;
    i64* gval;
};

// Best community b for u (in d) on the state as read now, as the CPU build's best(): gain bg, ties to the smaller
// label, d unless some gain is > 0; u's weights to b (wb) and to the rest of d (wd). Every rank gets them.
template <class Grp, bool P2>
__device__ void best_of(Grp grp, Tab<P2> t, const MoveArgs& a, i32 u, i32 d, i32& b, double& bg, i64& wb, i64& wd) {
    const int r = grp.rank(), T = grp.count();
    for (u32 s = r; s < t.cap; s += T) {
        t.key[s] = -1;
        t.val[s] = 0;
    }
    grp.sync();
    const i64 e0 = a.g.ptr[u], e1 = a.g.end[u];
    wd = 0;
    for (i64 e = e0 + r; e < e1; e += T) {
        const i32 v = a.g.idx[e];
        if (v == u) continue;
        const i32 c = ldv(a.com + v);
        const i64 w = a.g.w[e];
        if (c == d)
            wd += w;
        else
            t.add(c, w);
    }
    grp.sync();
    wd = grp.sum(wd);
    const i64 ku = a.kf[u];
    const i64 Kd = ldv(a.K + d) - ku;
    const double gk = a.gf * (double)ku;
    bg = 0;
    b = d;
    wb = 0;
    for (u32 s = r; s < t.cap; s += T) {
        const i32 c = t.key[s];
        if (c < 0) continue;
        const double x = (double)(t.val[s] - wd) - gk * (double)(ldv(a.K + c) - Kd);
        if (x > bg || (x == bg && x > 0 && c < b)) {
            bg = x;
            b = c;
            wb = t.val[s];
        }
    }
    grp.best(bg, b, wb);
}

// Best community for u on the state as read now; move there (fast mode). Returns 1 if moved; rank 0's gain in *gain.
template <class Grp, bool P2>
__device__ int move_one(Grp grp, Tab<P2> t, const MoveArgs& a, i32 u, i64* gain) {
    const int r = grp.rank(), T = grp.count();
    const i32 d = ldv(a.com + u);
    const i64 e0 = a.g.ptr[u], e1 = a.g.end[u];
    i32 b;
    double bg;
    i64 wb, wd;
    best_of(grp, t, a, u, d, b, bg, wb, wd);
    if (b == d) return 0;
    const i64 ku = a.kf[u];
    const double gk = a.gf * (double)ku;
    // Commit on rank 0, the gain checked again against b's total as it is when u's weight goes in (atomically): of many
    // vertices moving into one community at once, the later ones see the earlier ones there and stay if it no longer
    // pays (without this, r 2 collapsed into a few giant communities). A singleton moves into a singleton only if that
    // one's label is smaller (no swaps). Sizes as the CPU build's refinement: u alone leaves only if nobody joined it
    // since (its weights would be old), and joins b only if b still has a member (else two singletons choosing each
    // other could swap labels: Codex review 2026-12-05).
    int go = 0;
    if (r == 0 && !(b > d && ldv(a.sz + d) == 1 && ldv(a.sz + b) == 1)) {
        bool left = true;
        if (ldv(a.sz + d) == 1)
            left = atomicCAS(a.sz + d, 1, 0) == 1;
        else
            atomicSub(a.sz + d, 1);
        if (left) {
            if (atomicAdd(a.sz + b, 1) > 0) {
                const i64 Kb = (i64)atomicAdd((ull*)(a.K + b), (ull)ku);
                const double x = (double)(wb - wd) - gk * (double)(Kb - (ldv(a.K + d) - ku));
                if (x > 0) {
                    add64(a.K + d, -ku);
                    stv(a.com + u, b);
                    *gain = llround(x);
                    go = 1;
                } else
                    add64(a.K + b, -ku);
            }
            if (!go) {
                atomicSub(a.sz + b, 1);
                atomicAdd(a.sz + d, 1);
            }
        }
    }
    if (!grp.bcast(go)) return 0;
    for (i64 e = e0 + r; e < e1; e += T) {
        const i32 v = a.g.idx[e];
        if (v != u && ldv(a.com + v) != b && !ldv(a.aff + v)) stv(a.aff + v, (unsigned char)1);
    }
    return 1;
}

// rank 0 reads the flag and clears it; the whole block gets what it read (a barrier that returns it: a shared flag
// could be overwritten for the next row before every warp had read it, Codex review 2026-12-05)
__device__ int claim_block(unsigned char* f) {
    int go = 0;
    if (threadIdx.x == 0) {
        go = ldv(f);
        if (go) stv(f, (unsigned char)0);
    }
    return __syncthreads_or(go);
}

// One block's tables: its warps' (one each) or the block's own; a phase uses one or the other
struct Tables {
    union {
        struct {
            i32 key[WARPS][WARP_CAP];
            i64 val[WARPS][WARP_CAP];
        } w;
        struct {
            i32 key[BLOCK_CAP];
            i64 val[BLOCK_CAP];
        } b;
    };
};
__device__ inline u32 table_cap(i64 deg) {
    u32 cap = 32;
    while (cap < 2 * deg) cap <<= 1;
    return cap;
}
__device__ inline i32 thread_id() { return (i32)(blockIdx.x * blockDim.x + threadIdx.x); }

// The sweeps of one level (cooperative launch). A sweep: the listed vertices (rows up to WARP_DEG edges one per warp,
// longer ones one per block), barrier, the vertices flagged since go into the next lists by row length, barrier, every
// thread reads the counts and decides on the next sweep. Counters: 3 sets of 8 in turn (sweep s uses s % 3 and clears
// (s + 1) % 3, read two barriers before); lists: buf[s & 1]. At the end the communities are counted (np, zeroed
// before; seen: n scratch).
struct MoveLoop {
    const i32* l[3];  // sweep 1: the level's rows by length
    const ull* c;     // their counts (device)
    i32* buf[2];  // later sweeps: bin b at buf + b * n
    i32 n;
    ull* cnt;
    double tol;
    int L;
    int* sweeps;  // out
    i32* seen;
    int* np;      // out: communities
};

__global__ void __launch_bounds__(BLOCK_T) k_move_level(MoveArgs a, MoveLoop lp) {
    cg::grid_group grid = cg::this_grid();
    __shared__ Tables tb;
    __shared__ BlockRed red;
    __shared__ ull bm, bgain;
    const i32* l[3] = {lp.l[0], lp.l[1], lp.l[2]};
    i32 c[3] = {(i32)lp.c[0], (i32)lp.c[1], (i32)lp.c[2]};
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const i32 n = lp.n;
    for (i32 u = thread_id(); u < n; u += gridDim.x * blockDim.x) lp.seen[u] = 0;
    int sw = 0;
    while (sw < lp.L) {
        ull* acc = lp.cnt + 8 * (sw % 3);
        if (blockIdx.x == 0 && threadIdx.x < 8) lp.cnt[8 * ((sw + 1) % 3) + threadIdx.x] = 0;
        if (threadIdx.x == 0) bm = bgain = 0;
        __syncthreads();
        for (i32 i = blockIdx.x * WARPS + w; i < c[0]; i += gridDim.x * WARPS) {
            const i32 u = l[0][i];
            int go = 0;
            if (lane == 0) {
                go = ldv(a.aff + u);
                if (go) stv(a.aff + u, (unsigned char)0);
            }
            if (!__shfl_sync(0xffffffffu, go, 0)) continue;
            i64 gain = 0;
            const Tab<true> t{tb.w.key[w], tb.w.val[w], table_cap(a.g.end[u] - a.g.ptr[u])};
            if (move_one(WarpG(), t, a, u, &gain) && lane == 0) {
                atomicAdd(&bm, 1ull);
                atomicAdd(&bgain, (ull)gain);
            }
        }
        __syncthreads();
        for (i32 i = blockIdx.x; i < c[1]; i += gridDim.x) {
            const i32 u = l[1][i];
            if (!claim_block(a.aff + u)) continue;
            i64 gain = 0;
            const Tab<true> t{tb.b.key, tb.b.val, table_cap(a.g.end[u] - a.g.ptr[u])};
            if (move_one(BlockG{&red}, t, a, u, &gain) && threadIdx.x == 0) {
                bm += 1;
                bgain += (ull)gain;
            }
        }
        for (i32 i = blockIdx.x; i < c[2]; i += gridDim.x) {
            const i32 u = l[2][i];
            if (!claim_block(a.aff + u)) continue;
            const i64 e0 = a.g.ptr[u], deg = a.g.end[u] - e0;
            i64 gain = 0;
            const Tab<false> t{a.gkey + 2 * e0, a.gval + 2 * e0, (u32)(2 * deg)};
            if (move_one(BlockG{&red}, t, a, u, &gain) && threadIdx.x == 0) {
                bm += 1;
                bgain += (ull)gain;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0 && bm) {
            atomicAdd(acc, bm);
            atomicAdd(acc + 1, bgain);
        }
        grid.sync();
        i32* nx = lp.buf[sw & 1];
        for (i32 base = thread_id() - lane; base < n; base += gridDim.x * blockDim.x) {
            const i32 u = base + lane;
            int j = -1;
            if (u < n && ldv(a.aff + u)) {
                const i64 d = a.g.end[u] - a.g.ptr[u];
                j = d <= WARP_DEG ? 0 : d <= BLOCK_DEG ? 1 : 2;
            }
            for (int k = 0; k < 3; ++k) append(j == k, u, nx + (size_t)k * n, acc + 2 + k);
        }
        grid.sync();
        const i64 moved = (i64)ldv(acc), gsum = (i64)ldv(acc + 1);
        for (int k = 0; k < 3; ++k) {
            l[k] = nx + (size_t)k * n;
            c[k] = (i32)ldv(acc + 2 + k);
        }
        ++sw;
        if (moved == 0 || (double)gsum <= lp.tol) break;
    }
    if (sw == 0) grid.sync();
    for (i32 base = thread_id() - lane; base < n; base += gridDim.x * blockDim.x) {
        const i32 u = base + lane;
        const bool fresh = u < n && atomicExch(lp.seen + ldv(a.com + u), 1) == 0;
        const unsigned b = __ballot_sync(0xffffffffu, fresh);
        if (lane == 0 && b) atomicAdd(lp.np, __popc(b));
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) *lp.sweeps = sw;
}

// ---- deterministic mode: colouring and local moving -----------------------------------------------------------------
// Greedy colouring in vertex order, as the CPU build's colour(): u takes the smallest colour none of its lower
// neighbours has (they are the ones coloured before u there). Warp w colours vertices w, w + W, w + 2W, ... (W warps,
// all resident: cooperative launch), each waiting for its lower neighbours' colours; the lowest vertex not coloured
// yet always can go on. Colours 1024 at a time in a bit set per warp. col: -1 on entry; ncol: the colours.
struct ColOut {
    i32* col;
    int* ncol;
};
__global__ void __launch_bounds__(BLOCK_T) k_colour(G g, ColOut o) {
    __shared__ u32 bits[WARPS][32];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const i32 W = (i32)gridDim.x * WARPS;
    int most = 0;
    for (i32 u = blockIdx.x * WARPS + w; u < g.n; u += W) {
        const i64 e0 = g.ptr[u], e1 = g.end[u];
        for (int base = 0;; base += 1024) {
            bits[w][lane] = 0;
            __syncwarp();
            for (i64 e = e0 + lane; e < e1; e += 32) {
                const i32 v = g.idx[e];
                if (v >= u) continue;
                int c;
                while ((c = ldv(o.col + v)) < 0) __nanosleep(64);
                c -= base;
                if (c >= 0 && c < 1024) atomicOr(&bits[w][c >> 5], 1u << (c & 31));
            }
            __syncwarp();
            const u32 fr = ~bits[w][lane];
            const unsigned any = __ballot_sync(0xffffffffu, fr != 0);
            __syncwarp();
            if (any) {
                const int l = __ffs(any) - 1;
                const int c = base + 32 * l + __ffs(__shfl_sync(0xffffffffu, fr, l)) - 1;
                if (lane == 0) stv(o.col + u, (i32)c);
                most = max(most, c + 1);
                break;
            }
        }
    }
    if (lane == 0 && most) atomicMax(o.ncol, most);
}
// each colour class's rank among the classes ordered by mix(key ^ c) (the CPU build's order of the classes);
// O(ncol^2), ncol(ncol - 1) / 2 <= m for a greedy colouring
__global__ void k_class_rank(const int* ncol, u64 key, i32* rank) {
    const int k = *ncol;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < k; c += gridDim.x * blockDim.x) {
        const u64 x = mix(key ^ (u64)c);
        int r = 0;
        for (int d = 0; d < k; ++d) r += mix(key ^ (u64)d) < x;
        rank[c] = r;
    }
}
// cls: colour -> its class's rank; key: 3 rank + row-length bin, val: the vertex
__global__ void k_det_keys(G g, const i32* rank, i32* cls, i32* key, i32* val) {
    const i32 u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= g.n) return;
    const i32 c = rank[cls[u]];
    const i64 d = g.end[u] - g.ptr[u];
    cls[u] = c;
    key[u] = 3 * c + (d <= WARP_DEG ? 0 : d <= BLOCK_DEG ? 1 : 2);
    val[u] = u;
}
// cs[k], k <= 3 ncol: the first place in the n sorted keys with key >= k
__global__ void k_det_offsets(i32 n, const i32* key, const int* ncol, i32* cs) {
    const i32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (i32 k = i == 0 ? 0 : key[i - 1] + 1; k <= key[i]; ++k) cs[k] = i;
    if (i == n - 1)
        for (i32 k = key[i] + 1; k <= 3 * *ncol; ++k) cs[k] = n;
}
// the largest weight's bits (weights >= 0: their bits order as the numbers; -0 counts as 0)
template <class W>
__global__ void k_maxw(i64 m, const W* w, ull* out) {
    ull best = 0;
    for (i64 e = blockIdx.x * (i64)blockDim.x + threadIdx.x; e < m; e += (i64)gridDim.x * blockDim.x) {
        const double x = (double)w[e];
        if (x > 0) best = max(best, (ull)__double_as_longlong(x));
    }
    for (int o = 16; o; o >>= 1) best = max(best, __shfl_xor_sync(0xffffffffu, best, o));
    if ((threadIdx.x & 31) == 0 && best) atomicMax(out, best);
}

// The sweeps of one level in the deterministic mode (cooperative launch), as the CPU build's move_nodes: the colour
// classes in order (order: the vertices by class and row-length bin, cs: where each starts), each class's flagged
// vertices deciding on the state before the class and moving at once, a grid barrier after each class. The totals are
// kept twice (K, K2): a class reads one and moves its vertices' weights in the other; the next class reads that one,
// and adds the previous class's moves (tgt, frm) to the first while moving its own there; at the end of a sweep the
// last class's moves go into the copy it read, so the two are equal between sweeps. Class flags are sweep stamps: a
// moving vertex stamps its neighbours' classes with this sweep if they come later in it, else the next; a class runs
// in sweep s if its stamp is >= s (stamped only by other classes, so every block reads the same at its turn). A sweep
// that moved nothing or gained no more than tol ends the level. Then the communities are counted, as k_move_level.
struct DetLoop {
    const i32* order;
    const i32* cs;
    const int* ncol;
    const i32* cls;
    i32* cflag;
    i32* tgt;  // a moved vertex's new community until the next class has added the move to the other copy; else -1
    i32* frm;  // its old one
    i64* K2;
    i32 n;
    ull* cnt;
    double tol;
    int L;
    int* sweeps;  // out
    i32* seen;
    int* np;      // out: communities
};

// u's best community on the state before its class q (a.K: the copy the class reads); if not its own, u moves: its
// neighbours outside the new community flagged and their classes stamped, its weight moved in kw (the other copy), the
// move kept for the next class (tgt, frm), counted in bm and bgain (rank 0)
template <class Grp, bool P2>
__device__ void decide_apply(Grp grp, Tab<P2> t, const MoveArgs& a, i64* kw, const DetLoop& lp, i32 u, int q, int sw,
                             ull* bm, ull* bgain) {
    const i32 d = a.com[u];
    i32 b;
    double bg;
    i64 wb, wd;
    best_of(grp, t, a, u, d, b, bg, wb, wd);
    if (b == d) return;
    const int r = grp.rank(), T = grp.count();
    for (i64 e = a.g.ptr[u] + r; e < a.g.end[u]; e += T) {
        const i32 v = a.g.idx[e];
        if (v != u && a.com[v] != b) {  // v is of another class: its community stays during this one
            a.aff[v] = 1;
            const i32 c = lp.cls[v];
            lp.cflag[c] = c > q ? sw : sw + 1;
        }
    }
    if (r == 0) {
        const i64 ku = a.kf[u];
        add64(kw + d, -ku);
        add64(kw + b, ku);
        a.com[u] = b;
        lp.tgt[u] = b;
        lp.frm[u] = d;
        atomicAdd(bm, 1ull);
        atomicAdd(bgain, (ull)llround(bg));
    }
}

// class q's moves (one thread per vertex of its range) added to k
__device__ void replay(const DetLoop& lp, const i64* kf, i64* k, int q) {
    const i32 c0 = lp.cs[3 * q], c3 = lp.cs[3 * q + 3];
    for (i32 i = c0 + thread_id(); i < c3; i += gridDim.x * blockDim.x) {
        const i32 u = lp.order[i];
        const i32 b = ldv(lp.tgt + u);
        if (b < 0) continue;
        const i64 ku = kf[u];
        add64(k + ldv(lp.frm + u), -ku);
        add64(k + b, ku);
        lp.tgt[u] = -1;
    }
}

__global__ void __launch_bounds__(BLOCK_T) k_move_det(MoveArgs a, DetLoop lp) {
    cg::grid_group grid = cg::this_grid();
    auto gsync = [&] {  // one block: its own barrier
        if (gridDim.x == 1)
            __syncthreads();
        else
            grid.sync();
    };
    __shared__ Tables tb;
    __shared__ BlockRed red;
    __shared__ ull bm, bgain;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const i32 n = lp.n;
    const int nc = *lp.ncol;
    i64* const kb[2] = {a.K, lp.K2};
    for (i32 u = thread_id(); u < n; u += gridDim.x * blockDim.x) {
        lp.seen[u] = 0;
        lp.tgt[u] = -1;
        lp.K2[u] = a.K[u];
    }
    for (i32 q = thread_id(); q < nc; q += gridDim.x * blockDim.x) lp.cflag[q] = 0;
    if (threadIdx.x == 0) bm = bgain = 0;
    gsync();
    const int nb = (int)gridDim.x;
    int sw = 0;
    while (sw < lp.L) {
        ull* acc = lp.cnt + 8 * (sw % 3);
        if (blockIdx.x == 0 && threadIdx.x < 8) lp.cnt[8 * ((sw + 1) % 3) + threadIdx.x] = 0;
        int k = 0, qp = -1;  // classes run in this sweep, the last of them
        for (int q = 0; q < nc; ++q) {
            if (ldv(lp.cflag + q) < sw) continue;
            MoveArgs ar = a;
            ar.K = kb[k & 1];
            i64* const kw = kb[(k + 1) & 1];
            const i32 c0 = lp.cs[3 * q], c1 = lp.cs[3 * q + 1], c2 = lp.cs[3 * q + 2], c3 = lp.cs[3 * q + 3];
            for (i32 i = c0 + blockIdx.x * WARPS + w; i < c1; i += nb * WARPS) {
                const i32 u = lp.order[i];
                int go = 0;
                if (lane == 0) {
                    go = ldv(a.aff + u);
                    if (go) a.aff[u] = 0;
                }
                if (!__shfl_sync(0xffffffffu, go, 0)) continue;
                const Tab<true> t{tb.w.key[w], tb.w.val[w], table_cap(a.g.end[u] - a.g.ptr[u])};
                decide_apply(WarpG(), t, ar, kw, lp, u, q, sw, &bm, &bgain);
            }
            __syncthreads();
            for (i32 i = c1 + blockIdx.x; i < c2; i += nb) {
                const i32 u = lp.order[i];
                if (!claim_block(a.aff + u)) continue;
                const Tab<true> t{tb.b.key, tb.b.val, table_cap(a.g.end[u] - a.g.ptr[u])};
                decide_apply(BlockG{&red}, t, ar, kw, lp, u, q, sw, &bm, &bgain);
            }
            for (i32 i = c2 + blockIdx.x; i < c3; i += nb) {
                const i32 u = lp.order[i];
                if (!claim_block(a.aff + u)) continue;
                const i64 e0 = a.g.ptr[u], deg = a.g.end[u] - e0;
                const Tab<false> t{a.gkey + 2 * e0, a.gval + 2 * e0, (u32)(2 * deg)};
                decide_apply(BlockG{&red}, t, ar, kw, lp, u, q, sw, &bm, &bgain);
            }
            if (qp >= 0) replay(lp, a.kf, kw, qp);  // nothing reads kw during the class
            gsync();
            qp = q;
            ++k;
        }
        if (qp >= 0) replay(lp, a.kf, kb[(k - 1) & 1], qp);  // the last class's moves into the copy it read
        __syncthreads();
        if (threadIdx.x == 0) {
            if (bm) {
                atomicAdd(acc, bm);
                atomicAdd(acc + 1, bgain);
            }
            bm = bgain = 0;
        }
        gsync();
        const i64 moved = (i64)ldv(acc), gsum = (i64)ldv(acc + 1);
        ++sw;
        if (moved == 0 || (double)gsum <= lp.tol) break;
    }
    for (i32 base = thread_id() - lane; base < n; base += gridDim.x * blockDim.x) {
        const i32 u = base + lane;
        const bool fresh = u < n && atomicExch(lp.seen + ldv(a.com + u), 1) == 0;
        const unsigned b = __ballot_sync(0xffffffffu, fresh);
        if (lane == 0 && b) atomicAdd(lp.np, __popc(b));
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) *lp.sweeps = sw;
}

// ---- refinement ----------------------------------------------------------------------------------------------------
struct RefArgs {
    G g;
    const i64* kf;
    const i32* P;
    const i64* K;  // community totals (of P)
    i32* R;
    int2* pr;      // (P, R) side by side: one load per edge when deciding
    i64* Kr;
    double* kw;    // a part's total as a double, -1 if the part is not well connected: set when the part changes, read
                   // by every decision that sees it (the test once per part, not once per candidate: on the L40S, whose
                   // doubles run at 1/64 of its floats, refinement took 1.9 times the H100's time, moving 1.1)
    i32* size;
    i64* cext;     // a part's weight to the rest of its community
    unsigned char* act;  // still to decide
    i32* tgt;      // chosen part, -1: none
    i64* wtr;      // weight to the chosen part
    double gf, theta;
    u64 key;
    i32* gkey;
    i64* gval;
};

// part p's kw (its community's total St): the well-connectedness test of the CPU build
__device__ inline double part_kw(const RefArgs& a, i64 St, i32 p) {
    const i64 kr = a.Kr[p];
    return (double)a.cext[p] < a.gf * (double)kr * (double)(St - kr) ? -1.0 : (double)kr;
}

// R = u, Kr = k_u, size 1, cext = weight to the rest of u's community, kw; one warp per vertex
__global__ void k_refine_init(RefArgs a, i32 n) {
    const i32 u = (i32)((blockIdx.x * (u64)blockDim.x + threadIdx.x) >> 5);
    if (u >= n) return;
    const int l = threadIdx.x & 31;
    const i32 c = a.P[u];
    i64 s = 0;
    for (i64 e = a.g.ptr[u] + l; e < a.g.end[u]; e += 32) {
        const i32 v = a.g.idx[e];
        if (v != u && a.P[v] == c) s += a.g.w[e];
    }
    s = WarpG().sum(s);
    if (l == 0) {
        a.R[u] = u;
        a.pr[u] = make_int2(c, u);
        a.Kr[u] = a.kf[u];
        a.size[u] = 1;
        a.cext[u] = s;
        a.act[u] = 1;
        a.tgt[u] = -1;
        a.kw[u] = part_kw(a, a.K[c], u);
    }
}

template <class Grp, bool P2>
__device__ int decide_one(Grp grp, Tab<P2> t, const RefArgs& a, i32 u, u64 key) {
    const int r = grp.rank(), T = grp.count();
    const i32 c = a.P[u];
    const i64 ku = a.kf[u];
    if (a.kw[u] < 0) {  // u (a singleton) not well connected
        if (r == 0) a.act[u] = 0;
        return 0;
    }
    for (u32 s = r; s < t.cap; s += T) {
        t.key[s] = -1;
        t.val[s] = 0;
    }
    grp.sync();
    for (i64 e = a.g.ptr[u] + r; e < a.g.end[u]; e += T) {
        const i32 v = a.g.idx[e];
        const int2 q = a.pr[v];
        if (v != u && q.x == c) t.add(q.y, a.g.w[e]);
    }
    grp.sync();
    const double gk = a.gf * (double)ku;
    double top = -1;  // the best gain >= 0 (-1: no part with gain >= 0)
    i32 pick = u;
    for (u32 s = r; s < t.cap; s += T) {
        const i32 p = t.key[s];
        if (p < 0 || p == u) continue;
        const double kr = a.kw[p];
        if (kr < 0) continue;  // part not well connected
        const double x = (double)t.val[s] - gk * kr;
        if (x < 0) continue;
        if (x > top || (x == top && p < pick)) {
            top = x;
            pick = p;
        }
    }
    grp.best(top, pick);
    const bool any = top >= 0;
    if (top <= 0) pick = u;  // without randomness only a positive gain moves u
    const double inv = 1.0 / a.theta;
    // P(p) ~ exp(gain / theta) over the parts with gain >= 0 and staying (gain 0), as the CPU build, whenever there is
    // such a part; theta so small that 1 / theta overflows: the best part (else 0 * inf)
    if (a.theta > 0 && any && inv < INFINITY) {
        double bs = -INFINITY;
        i32 bp = INT_MAX;
        if (r == 0 && -top * inv > -GUMBEL_CUT) {
            bs = -top * inv + (double)gumbel(key, u, u);
            bp = u;
        }
        for (u32 s = r; s < t.cap; s += T) {
            const i32 p = t.key[s];
            if (p < 0 || p == u) continue;
            const double kr = a.kw[p];
            if (kr < 0) continue;
            const double x = (double)t.val[s] - gk * kr;
            if (x < 0) continue;
            const double z = (x - top) * inv;
            if (z <= -GUMBEL_CUT) continue;
            const double sc = z + (double)gumbel(key, u, p);
            if (sc > bs || (sc == bs && p < bp)) {
                bs = sc;
                bp = p;
            }
        }
        grp.best(bs, bp);
        if (bp != INT_MAX) pick = bp;
    }
    if (pick == u) {
        if (r == 0) a.act[u] = 0;
        return 0;
    }
    for (u32 s = r; s < t.cap; s += T)
        if (t.key[s] == pick) a.wtr[u] = t.val[s];
    if (r == 0) a.tgt[u] = pick;
    return 1;
}

__device__ inline int deciding(const RefArgs& a, i32 u) {
    return a.act[u] && a.size[u] == 1 && a.R[u] == u;
}
__device__ int deciding_block(const RefArgs& a, i32 u) { return __syncthreads_or(threadIdx.x == 0 && deciding(a, u)); }

// u moves unless it is the smaller end of a pair that chose each other
__device__ inline bool moving(const i32* tgt, i32 u) {
    const i32 t = tgt[u];
    return t >= 0 && !(tgt[t] == u && u < t);
}
// u moves and its target stays
__device__ inline bool accepted(const i32* tgt, i32 u) { return moving(tgt, u) && !moving(tgt, tgt[u]); }
// u's accepted move (one warp; every lane reads the same targets): edges to others joining the same part this round
// turn internal too
__device__ int apply_one(const RefArgs& a, i32 u) {
    if (!accepted(a.tgt, u)) return 0;
    const int l = threadIdx.x & 31;
    const i32 p = a.tgt[u];
    i64 co = 0;
    for (i64 e = a.g.ptr[u] + l; e < a.g.end[u]; e += 32) {
        const i32 v = a.g.idx[e];
        if (v != u && a.tgt[v] == p && accepted(a.tgt, v)) co += a.g.w[e];
    }
    co = WarpG().sum(co);
    if (l == 0) {
        const i64 ku = a.kf[u];
        a.R[u] = p;
        a.pr[u].y = p;
        add64(a.Kr + p, ku);
        atomicAdd(a.size + p, 1);
        a.size[u] = 0;
        a.Kr[u] = 0;
        add64(a.cext + p, a.cext[u] - 2 * a.wtr[u] - co);
        a.act[u] = 0;
    }
    return 1;
}

// The refinement rounds of one level (cooperative launch). Rows by length and wave (W waves, the wave from wkey and the
// vertex): round t lets wave t % W decide; list k = bin * W + wave alternates between buf[0] and buf[1] at slot k
// (stride n). A round: decide, barrier, apply the accepted moves, barrier, clear the deciders' targets and keep the
// still-free ones for the wave's next turn (a set that only shrinks: a vertex that moved, stayed or was joined never
// decides again), barrier. Stops when W rounds in a row moved nothing. Counters as k_move_level's; the first
// binning's counts after them (cnt + 24). Returns at once when the communities are the vertices (np == n).
struct RefLoop {
    const i32* l[3];  // W == 1: the level's rows by length
    const ull* c;     // their counts (device)
    const int* np;
    i32* buf[2];
    i32 n;
    u32 W;
    u64 wkey;
    ull* cnt;
    int* rounds;  // out
};

__global__ void __launch_bounds__(BLOCK_T) k_refine_level(RefArgs a, RefLoop lp) {
    cg::grid_group grid = cg::this_grid();
    __shared__ Tables tb;
    __shared__ BlockRed red;
    __shared__ ull bm;
    __shared__ const i32* rl[24];
    __shared__ i32 rc[24];
    __shared__ u32 rb;  // bit k: list k's next goes to buf[1]
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const u32 W = lp.W;
    const i32 n = lp.n;
    if (*lp.np == n) {
        if (blockIdx.x == 0 && threadIdx.x == 0) *lp.rounds = 0;
        return;
    }
    if (W == 1) {
        if (threadIdx.x < 3) {
            rl[threadIdx.x] = lp.l[threadIdx.x];
            rc[threadIdx.x] = (i32)lp.c[threadIdx.x];
        }
        if (threadIdx.x == 0) rb = 0;
    } else {
        ull* c0 = lp.cnt + 24;
        for (i32 base = thread_id() - lane; base < n; base += gridDim.x * blockDim.x) {
            const i32 u = base + lane;
            int j = -1;
            if (u < n) {
                const i64 d = a.g.end[u] - a.g.ptr[u];
                j = (d <= WARP_DEG ? 0 : d <= BLOCK_DEG ? 1 : 2) * (int)W + (int)(mix(lp.wkey ^ (u64)u) % W);
            }
            for (int k = 0; k < 3 * (int)W; ++k) append(j == k, u, lp.buf[0] + (size_t)k * n, c0 + k);
        }
        grid.sync();
        if (threadIdx.x < 3 * W) {
            rl[threadIdx.x] = lp.buf[0] + (size_t)threadIdx.x * n;
            rc[threadIdx.x] = (i32)ldv(c0 + threadIdx.x);
        }
        if (threadIdx.x == 0) rb = (1u << (3 * W)) - 1;
    }
    __syncthreads();
    i64 left = 0;
    for (u32 k = 0; k < 3 * W; ++k) left += rc[k];
    int t = 0, idle = 0;
    while (t < REFINE_ROUNDS * (int)W && left > 0) {
        const u32 wv = (u32)t % W;
        const u64 rkey = mix(a.key ^ (u64)t);  // this round's draws
        const u32 ks[3] = {wv, W + wv, 2 * W + wv};
        ull* acc = lp.cnt + 8 * (t % 3);
        if (blockIdx.x == 0 && threadIdx.x < 8) lp.cnt[8 * ((t + 1) % 3) + threadIdx.x] = 0;
        if (threadIdx.x == 0) bm = 0;
        __syncthreads();
        // decide
        {
            const i32* L0 = rl[ks[0]];
            const i32 C0 = rc[ks[0]];
            for (i32 i = blockIdx.x * WARPS + w; i < C0; i += gridDim.x * WARPS) {
                const i32 u = L0[i];
                int go = 0;
                if (lane == 0) go = deciding(a, u);
                if (!__shfl_sync(0xffffffffu, go, 0)) continue;
                const Tab<true> tt{tb.w.key[w], tb.w.val[w], table_cap(a.g.end[u] - a.g.ptr[u])};
                if (decide_one(WarpG(), tt, a, u, rkey) && lane == 0) atomicAdd(&bm, 1ull);
            }
        }
        __syncthreads();
        for (i32 i = blockIdx.x; i < rc[ks[1]]; i += gridDim.x) {
            const i32 u = rl[ks[1]][i];
            if (!deciding_block(a, u)) continue;
            const Tab<true> tt{tb.b.key, tb.b.val, table_cap(a.g.end[u] - a.g.ptr[u])};
            if (decide_one(BlockG{&red}, tt, a, u, rkey) && threadIdx.x == 0) bm += 1;
        }
        for (i32 i = blockIdx.x; i < rc[ks[2]]; i += gridDim.x) {
            const i32 u = rl[ks[2]][i];
            if (!deciding_block(a, u)) continue;
            const i64 e0 = a.g.ptr[u], deg = a.g.end[u] - e0;
            const Tab<false> tt{a.gkey + 2 * e0, a.gval + 2 * e0, (u32)(2 * deg)};
            if (decide_one(BlockG{&red}, tt, a, u, rkey) && threadIdx.x == 0) bm += 1;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            if (bm) atomicAdd(acc, bm);
            bm = 0;
        }
        grid.sync();
        // apply
        const i32 n0 = rc[ks[0]], n1 = rc[ks[1]], n2 = rc[ks[2]];
        for (i32 i = blockIdx.x * WARPS + w; i < n0 + n1 + n2; i += gridDim.x * WARPS) {
            const i32 u = i < n0 ? rl[ks[0]][i] : i < n0 + n1 ? rl[ks[1]][i - n0] : rl[ks[2]][i - n0 - n1];
            if (apply_one(a, u) && lane == 0) atomicAdd(&bm, 1ull);
        }
        __syncthreads();
        if (threadIdx.x == 0 && bm) atomicAdd(acc + 1, bm);
        grid.sync();
        // keep
        for (int b = 0; b < 3; ++b) {
            const u32 k = ks[b];
            const i32* in = rl[k];
            const i32 cnt = rc[k];
            i32* out = lp.buf[(rb >> k) & 1] + (size_t)k * n;
            for (i32 base = thread_id() - lane; base < cnt; base += gridDim.x * blockDim.x) {
                const i32 i = base + lane;
                bool keep = false;
                i32 u = 0;
                if (i < cnt) {
                    u = in[i];
                    a.tgt[u] = -1;
                    const i32 p = a.R[u];
                    if (p != u) a.kw[p] = part_kw(a, a.K[a.P[u]], p);  // u joined p this round: p's totals are final
                    keep = a.act[u] && a.size[u] == 1 && p == u;
                }
                append(keep, u, out, acc + 2 + b);
            }
        }
        grid.sync();
        const ull moved = ldv(acc + 1);
        __syncthreads();  // every thread has read this round's lists before thread 0 swaps them
        if (threadIdx.x == 0) {
            for (int b = 0; b < 3; ++b) {
                const u32 k = ks[b];
                rl[k] = lp.buf[(rb >> k) & 1] + (size_t)k * n;
                rc[k] = (i32)ldv(acc + 2 + b);
                rb ^= 1u << k;
            }
        }
        __syncthreads();
        left = 0;
        for (u32 k = 0; k < 3 * W; ++k) left += rc[k];
        ++t;
        idle = moved == 0 ? idle + 1 : 0;
        if (idle >= (int)W) break;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) *lp.rounds = t;
}

// ---- aggregation ---------------------------------------------------------------------------------------------------
struct AggArgs {
    G g;
    const i64* off;   // members of new vertex C: mem[off[C] .. off[C+1])
    const i32* mem;
    const i32* newid;
    const i64* optr;  // output rows
    i64* oend;
    i32* oidx;
    i64* ow;
    i32* gkey;
    i64* gval;
};

template <class Grp, bool P2>
__device__ void agg_one(Grp grp, Tab<P2> t, const AggArgs& a, i32 C, i32* cnt) {
    const int r = grp.rank(), T = grp.count();
    for (u32 s = r; s < t.cap; s += T) {
        t.key[s] = -1;
        t.val[s] = 0;
    }
    if (r == 0) *cnt = 0;
    grp.sync();
    i64 self = 0;  // edges into C itself (most of them: one slot), summed per warp first
    const int nw = T >> 5, lane = r & 31;  // a block: its warps on members side by side
    for (i64 i = a.off[C] + (r >> 5); i < a.off[C + 1]; i += nw) {
        const i32 u = a.mem[i];
        for (i64 e = a.g.ptr[u] + lane; e < a.g.end[u]; e += 32) {
            const i32 k = a.newid[a.g.idx[e]];
            if (k == C)
                self += a.g.w[e];
            else
                t.add(k, a.g.w[e]);
        }
    }
    self = WarpG().sum(self);
    if ((threadIdx.x & 31) == 0 && self) t.add(C, self);
    grp.sync();
    const i64 b = a.optr[C];
    for (u32 s = r; s < t.cap; s += T) {
        const i32 k = t.key[s];
        if (k < 0) continue;
        const i32 j = atomicAdd(cnt, 1);
        a.oidx[b + j] = k;
        a.ow[b + j] = t.val[s];
    }
    grp.sync();
    if (r == 0) a.oend[C] = b + *cnt;
}

// the rows of one list (count on the device), grid-stride
__global__ void k_agg_warp(AggArgs a, const i32* list, const ull* cnt, const i64* ub) {
    __shared__ i32 skey[WARPS][WARP_CAP];
    __shared__ i64 sval[WARPS][WARP_CAP];
    __shared__ i32 scnt[WARPS];
    const int w = threadIdx.x >> 5;
    const i32 c = (i32)*cnt;
    for (i32 i = blockIdx.x * WARPS + w; i < c; i += gridDim.x * WARPS) {
        const i32 C = list[i];
        u32 cap = 32;
        while (cap < 2 * ub[C]) cap <<= 1;
        agg_one(WarpG(), Tab<true>{skey[w], sval[w], cap}, a, C, &scnt[w]);
    }
}
__global__ void k_agg_block(AggArgs a, const i32* list, const ull* cnt, const i64* ub) {
    __shared__ i32 skey[BLOCK_CAP];
    __shared__ i64 sval[BLOCK_CAP];
    __shared__ i32 scnt;
    const i32 c = (i32)*cnt;
    for (i32 i = blockIdx.x; i < c; i += gridDim.x) {
        const i32 C = list[i];
        u32 cap = 32;
        while (cap < 2 * ub[C]) cap <<= 1;
        agg_one(BlockG{nullptr}, Tab<true>{skey, sval, cap}, a, C, &scnt);
    }
}
// Rows longer than BLOCK_DEG (one block each was the slowest part of aggregation: a block's atomics one after another,
// most of them on the row's own slot): tables in global memory (2 slots per edge at 2 * optr[C]); cleared and
// compacted in chunks of AGG_CHUNK slots spread over all blocks, filled by one warp per member vertex (edges into C
// itself summed first). Positions in a row by atomics on oend[C] (from optr[C]): the order of a row's entries is free.
constexpr i64 AGG_CHUNK = 4096;
// (row, chunk) pairs of the long rows (every block walking every row cost more than the work: thousands of rows at
// heart360's level 2)
__global__ void k_agg_big_pairs(const i32* list, const ull* cnt, const i64* ub, int2* pairs, ull* np) {
    const i32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (i32)*cnt) return;
    const i32 C = list[i];
    const i32 k = (i32)((2 * ub[C] + AGG_CHUNK - 1) / AGG_CHUNK);
    const ull b = atomicAdd(np, (ull)k);
    for (i32 j = 0; j < k; ++j) pairs[b + j] = make_int2(C, j);
}
// f(C, optr[C], first slot, end slot) for the pairs, one block each in turn
template <class F>
__device__ void big_chunks(const AggArgs& a, const int2* pairs, const ull* np, const i64* ub, F f) {
    const i64 c = (i64)*np;
    for (i64 p = blockIdx.x; p < c; p += gridDim.x) {
        const int2 q = pairs[p];
        const i64 cap = 2 * ub[q.x], s0 = (i64)q.y * AGG_CHUNK;
        f(q.x, a.optr[q.x], s0, min(cap, s0 + AGG_CHUNK));
    }
}
__global__ void __launch_bounds__(BLOCK_T) k_agg_big_clear(AggArgs a, const int2* pairs, const ull* np, const i64* ub) {
    big_chunks(a, pairs, np, ub, [&](i32 C, i64 b, i64 s0, i64 s1) {
        for (i64 s = s0 + threadIdx.x; s < s1; s += blockDim.x) {
            a.gkey[2 * b + s] = -1;
            a.gval[2 * b + s] = 0;
        }
        if (s0 == 0 && threadIdx.x == 0) a.oend[C] = b;
    });
}
// the member vertices of the long rows
__global__ void k_agg_big_list(i32 n, const i32* newid, const i64* ub, i32* list, ull* cnt) {
    const i32 u = blockIdx.x * blockDim.x + threadIdx.x;
    append(u < n && ub[newid[u]] > BLOCK_DEG, u, list, cnt);
}
__global__ void k_agg_big_add(AggArgs a, const i32* list, const ull* cnt, const i64* ub) {
    const int lane = threadIdx.x & 31;
    const i32 c = (i32)*cnt;
    for (i32 i = (i32)((blockIdx.x * blockDim.x + threadIdx.x) >> 5); i < c; i += (i32)((gridDim.x * blockDim.x) >> 5)) {
        const i32 u = list[i];
        const i32 C = a.newid[u];
        const i64 tb = 2 * a.optr[C];
        const Tab<false> t{a.gkey + tb, a.gval + tb, (u32)(2 * ub[C])};
        i64 self = 0;
        for (i64 e = a.g.ptr[u] + lane; e < a.g.end[u]; e += 32) {
            const i32 k = a.newid[a.g.idx[e]];
            if (k == C)
                self += a.g.w[e];
            else
                t.add(k, a.g.w[e]);
        }
        self = WarpG().sum(self);
        if (lane == 0 && self) t.add(C, self);
    }
}
// a chunk's entries counted, its place taken from oend[C] at once, then written
__global__ void __launch_bounds__(BLOCK_T) k_agg_big_out(AggArgs a, const int2* pairs, const ull* np, const i64* ub) {
    __shared__ i32 m;
    __shared__ i64 base;
    const int lane = threadIdx.x & 31;
    if (threadIdx.x == 0) m = 0;
    __syncthreads();
    big_chunks(a, pairs, np, ub, [&](i32 C, i64 b, i64 s0, i64 s1) {
        const i32* key = a.gkey + 2 * b;
        const i64* val = a.gval + 2 * b;
        for (i64 s = s0 + threadIdx.x; s - threadIdx.x < s1; s += blockDim.x) {
            const unsigned bl = __ballot_sync(0xffffffffu, s < s1 && key[s] >= 0);
            if (lane == 0 && bl) atomicAdd(&m, __popc(bl));
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            base = m ? (i64)atomicAdd((ull*)(a.oend + C), (ull)m) : 0;
            m = 0;
        }
        __syncthreads();
        for (i64 s = s0 + threadIdx.x; s - threadIdx.x < s1; s += blockDim.x) {
            const bool f = s < s1 && key[s] >= 0;
            const unsigned bl = __ballot_sync(0xffffffffu, f);
            int j = 0;
            if (lane == 0 && bl) j = atomicAdd(&m, __popc(bl));
            j = __shfl_sync(0xffffffffu, j, 0) + __popc(bl & ((1u << lane) - 1));
            if (f) {
                a.oidx[base + j] = key[s];
                a.ow[base + j] = val[s];
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) m = 0;
    });
}

// ---- small kernels -------------------------------------------------------------------------------------------------
template <class W>
__global__ void k_rowsum(i32 n, const i64* ptr, const W* w, double* k) {
    const i32 u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n) return;
    double x = 0;
    for (i64 e = ptr[u]; e < ptr[u + 1]; ++e) x += (double)w[e];
    k[u] = x;
}
template <class W>
__global__ void k_fixed(i64 m, const W* w, double scale, i64* out) {
    const i64 e = blockIdx.x * (i64)blockDim.x + threadIdx.x;
    if (e < m) out[e] = (i64)((double)w[e] * scale);
}
__global__ void k_kf(i32 n, const i64* ptr, const i64* w, i64* kf) {  // one warp per vertex
    const i32 u = (i32)((blockIdx.x * (u64)blockDim.x + threadIdx.x) >> 5);
    if (u >= n) return;
    i64 s = 0;
    for (i64 e = ptr[u] + (threadIdx.x & 31); e < ptr[u + 1]; e += 32) s += w[e];
    s = WarpG().sum(s);
    if ((threadIdx.x & 31) == 0) kf[u] = s;
}
__global__ void k_iota(i32 n, i32* x) {
    const i32 u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u < n) x[u] = u;
}
// the communities' connected pieces, as the CPU build's pieces(): union-find over the edges of weight > 0 inside a
// community, a root only ever hooked under a smaller one, so each piece ends as its smallest vertex; volatile reads
// (other blocks hook and halve meanwhile)
__device__ __forceinline__ i32 uf_find(i32* par, i32 x) {
    volatile i32* p = par;
    for (;;) {
        const i32 a = p[x];
        if (a == x) return x;
        const i32 b = p[a];
        if (b != a) p[x] = b;  // halving: b stays an ancestor of x
        x = a;
    }
}
// A warp per vertex (one thread per vertex waited on its longest row: 0.6 ms on 9,000 vertices, docs/experiments.md 55)
template <class W>
__global__ void k_pieces(i32 n, const i64* ptr, const i32* idx, const W* w, const i32* q, i32* par) {
    const i64 th = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    const i32 u = (i32)(th >> 5);
    if (u >= n) return;
    const i32 qu = q[u];
    i32 ru = u;  // u's root as last found: still an ancestor of u, so the next find starts there
    for (i64 e = ptr[u] + (th & 31); e < ptr[u + 1]; e += 32) {
        i32 a = ru, b = idx[e];
        if (b >= u || q[b] != qu || !(w[e] > 0)) continue;  // each edge once, from its larger end
        for (;;) {
            a = uf_find(par, a);
            b = uf_find(par, b);
            if (a == b) break;
            if (a < b) {
                const i32 t = a;
                a = b;
                b = t;
            }
            if (atomicCAS(par + a, a, b) == a) break;
        }
        ru = a < b ? a : b;  // the root u's tree reached (the smaller after a hook)
    }
}
// every vertex to its root, by reads only: halving here could write an ancestor read before another thread set that
// vertex to its root, leaving it under a non-root (a piece of its own: 1 call in 4 on LiveJournal on the L40S); the
// other threads only write roots meanwhile, so every read is an ancestor and the walk ends at the root
__global__ void k_pieces_flat(i32 n, i32* par) {
    const i32 u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n) return;
    volatile i32* p = par;
    i32 x = u;
    for (i32 a; (a = p[x]) != x;) x = a;
    p[u] = x;
}
__global__ void k_level_init(i32 n, const i32* com, const i64* kf, i64* K, i32* sz, unsigned char* aff) {
    const i32 u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n) return;
    add64(K + com[u], kf[u]);
    atomicAdd(sz + com[u], 1);
    aff[u] = 1;
}
// rows into lists by length (bin 0: <= WARP_DEG, 1: <= BLOCK_DEG, 2: longer) and wave (mix(wkey ^ u) % waves):
// list (b, w) at out + (b * waves + w) * stride, its count in cnt[b * waves + w]; len, else end - ptr; only keep[u]
// if keep
__global__ void k_bins(i32 n, const i64* ptr, const i64* end, const i64* len, const unsigned char* keep, u32 waves,
                       u64 wkey, i32* out, i64 stride, ull* cnt) {
    const i32 u = blockIdx.x * blockDim.x + threadIdx.x;
    int j = -1;
    if (u < n && (!keep || keep[u])) {
        const i64 d = len ? len[u] : end[u] - ptr[u];
        const int b = d <= WARP_DEG ? 0 : d <= BLOCK_DEG ? 1 : 2;
        j = b * (int)waves + (waves > 1 ? (int)(mix(wkey ^ (u64)u) % waves) : 0);
    }
    for (int k = 0; k < 3 * (int)waves; ++k) append(j == k, u, out + k * stride, cnt + k);
}
__global__ void k_flag(i32 n, const i32* R, i32* f) {
    const i32 u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u < n) f[R[u]] = 1;
}
__global__ void k_newid(i32 n, const i32* R, const i32* ren, i32* newid) {
    const i32 u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u < n) newid[u] = ren[R[u]];
}
__global__ void k_offsets(i32 n, const i32* key, i32 N, i64* off) {
    const i32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (i == 0 || key[i] != key[i - 1]) off[key[i]] = i;
    if (i == n - 1) off[N] = n;
}
__global__ void k_fill32(i32 n, i32* x, i32 v) {
    const i32 u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u < n) x[u] = v;
}
__global__ void k_agg_prep(i32 n, const i32* P, const i32* newid, const G g, const i64* kf, i32* low, i64* ub,
                           i64* kfo) {
    const i32 u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n) return;
    if (low) atomicMin(low + P[u], newid[u]);
    add64(ub + newid[u], g.end[u] - g.ptr[u]);
    add64(kfo + newid[u], kf[u]);
}
// Few labels over many vertices (the second iteration's lower levels: heart360's 360,570 vertices in 18 communities):
// one atomic per vertex on a few words took 210 us on the H100, 293 on the L40S for the level's totals and 124 / 183
// for the lowest new ids. The same per block in a shared-memory table first, then one atomic per block and label.
// The host takes this path when it knows the labels are at most FEW and the vertices many per label.
constexpr int FEW = 1024, FEW_CAP = 2 * FEW;
__device__ inline int few_slot(i32* key, i32 c) {  // c's slot (at most FEW labels in FEW_CAP slots: always one free)
    u32 h = (u32)mix((u64)(u32)c) & (FEW_CAP - 1);
    for (;;) {
        const i32 k = atomicCAS(key + h, -1, c);
        if (k == -1 || k == c) return (int)h;
        h = (h + 1) & (FEW_CAP - 1);
    }
}
__global__ void __launch_bounds__(BLOCK_T) k_level_init_few(i32 n, const i32* com, const i64* kf, i64* K, i32* sz,
                                                            unsigned char* aff) {
    __shared__ i32 key[FEW_CAP], cnt[FEW_CAP];
    __shared__ ull val[FEW_CAP];
    for (int h = threadIdx.x; h < FEW_CAP; h += blockDim.x) {
        key[h] = -1;
        cnt[h] = 0;
        val[h] = 0;
    }
    __syncthreads();
    for (i32 u = blockIdx.x * blockDim.x + threadIdx.x; u < n; u += gridDim.x * blockDim.x) {
        const int h = few_slot(key, com[u]);
        atomicAdd(val + h, (ull)kf[u]);
        atomicAdd(cnt + h, 1);
        aff[u] = 1;
    }
    __syncthreads();
    for (int h = threadIdx.x; h < FEW_CAP; h += blockDim.x)
        if (key[h] >= 0) {
            add64(K + key[h], (i64)val[h]);
            atomicAdd(sz + key[h], cnt[h]);
        }
}
__global__ void __launch_bounds__(BLOCK_T) k_low_few(i32 n, const i32* P, const i32* newid, i32* low) {
    __shared__ i32 key[FEW_CAP], lo[FEW_CAP];
    for (int h = threadIdx.x; h < FEW_CAP; h += blockDim.x) {
        key[h] = -1;
        lo[h] = INT_MAX;
    }
    __syncthreads();
    for (i32 u = blockIdx.x * blockDim.x + threadIdx.x; u < n; u += gridDim.x * blockDim.x)
        atomicMin(lo + few_slot(key, P[u]), newid[u]);
    __syncthreads();
    for (int h = threadIdx.x; h < FEW_CAP; h += blockDim.x)
        if (key[h] >= 0) atomicMin(low + key[h], lo[h]);
}
// few labels for n vertices: the shared-memory path pays (many vertices per label)
inline bool few(i32 n, i64 labels) { return labels <= FEW && (i64)n >= 256 * labels; }
__global__ void k_agg_init(i32 N, const i64* off, const i32* mem, const i32* P, const i32* low, i32* init) {
    const i32 C = blockIdx.x * blockDim.x + threadIdx.x;
    if (C < N) init[C] = low[P[mem[off[C]]]];
}
__global__ void k_map(i32 n, i32* map, const i32* newid) {
    const i32 u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u < n) map[u] = newid[map[u]];
}
__global__ void k_gather(i32 n, const i32* com, const i32* map, i32* q) {
    const i32 u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u < n) q[u] = com[map[u]];
}
// Input check as the CPU build's (its codes): one warp per row; 6 indptr not from 0 rising to m, 5 a row not strictly
// increasing (unsorted or duplicates), 4 an index out of [0, n), 3 a weight not finite, 2 a negative weight; the
// largest in bad[0]; symmetry by the CPU build's hash sum (sum: 0 when every edge has its mirror with its weight)
template <class W>
__global__ void __launch_bounds__(BLOCK_T) k_check(i32 n, const i64* ptr, const i32* idx, const W* w, i64 m, int* bad,
                                                   ull* sum) {
    __shared__ int sb;
    __shared__ ull sh;
    if (threadIdx.x == 0) {
        sb = 0;
        sh = 0;
    }
    __syncthreads();
    const int l = threadIdx.x & 31;
    int b = 0;
    u64 h = 0;  // one atomic per block (one per warp on one word took 0.28 ms for heart360 on the H100)
    for (i32 u = (i32)((blockIdx.x * blockDim.x + threadIdx.x) >> 5); u < n; u += (i32)((gridDim.x * blockDim.x) >> 5)) {
    const i64 e0 = ptr[u], e1 = ptr[u + 1];
    if (e0 < 0 || e0 > e1 || e1 > m || (u == 0 && e0 != 0))
        b = 6;
    else
        for (i64 e = e0 + l; e < e1; e += 32) {
            const i32 v = idx[e];
            const W x = w[e];
            if (e > e0 && v <= idx[e - 1])
                b = max(b, 5);
            else if (v < 0 || v >= n)
                b = max(b, 4);
            else if (!isfinite((double)x))
                b = max(b, 3);
            else if (x < 0)
                b = max(b, 2);
            else if (v != u) {
                const W y = x == 0 ? W(0) : x;  // -0 and 0: the same weight
                u64 bits = 0;
                if constexpr (sizeof(W) == 8)
                    bits = (u64)__double_as_longlong((double)y);
                else
                    bits = (u64)__float_as_uint((float)y);
                const u64 lo = (u64)(u32)min(u, v), hi = (u64)(u32)max(u, v);
                const u64 k = mix(((hi << 32) | lo) ^ (bits * 0x9e3779b97f4a7c15ULL));
                h += v > u ? k : 0 - k;
            }
        }
    }
    for (int o = 16; o; o >>= 1) {
        b = max(b, __shfl_xor_sync(0xffffffffu, b, o));
        h += __shfl_xor_sync(0xffffffffu, h, o);
    }
    if (l == 0) {
        if (b) atomicMax(&sb, b);
        if (h) atomicAdd(&sh, (ull)h);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (sb) atomicMax(bad, sb);
        if (sh) atomicAdd(sum, sh);
    }
}
// final labels: size and lowest vertex of each label, the labels present, their sort keys (larger first, then lower
// first vertex), rank by key
__global__ void k_census(i32 n, const i32* q, i32* cnt, i32* first) {
    const i32 u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n) return;
    atomicAdd(cnt + q[u], 1);
    atomicMin(first + q[u], u);
}
constexpr i32 CENSUS_SMALL = 4096;  // labels below this: counted in shared memory first (360,570 atomics on 17
                                    // labels took 0.22 ms on the 1/4 A30)
__global__ void __launch_bounds__(BLOCK_T) k_census_small(i32 n, i32 k, const i32* q, i32* cnt, i32* first) {
    __shared__ i32 sc[CENSUS_SMALL], sf[CENSUS_SMALL];
    for (i32 i = threadIdx.x; i < k; i += blockDim.x) {
        sc[i] = 0;
        sf[i] = INT_MAX;
    }
    __syncthreads();
    for (i32 u = blockIdx.x * blockDim.x + threadIdx.x; u < n; u += gridDim.x * blockDim.x) {
        const i32 c = q[u];
        atomicAdd(sc + c, 1);
        atomicMin(sf + c, u);
    }
    __syncthreads();
    for (i32 i = threadIdx.x; i < k; i += blockDim.x)
        if (sc[i]) {
            atomicAdd(cnt + i, sc[i]);
            atomicMin(first + i, sf[i]);
        }
}
// label c's key: larger first, then lower first vertex; a label nobody has (n - 0, INT_MAX) sorts after all
__global__ void k_keys(i32 k, i32 n, const i32* cnt, const i32* first, u64* key, i32* lab) {
    const i32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= k) return;
    key[c] = ((u64)(n - cnt[c]) << 31) | (u64)first[c];
    lab[c] = c;
}
__global__ void k_rank(i32 L, const i32* list, i32* rank) {
    const i32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < L) rank[list[i]] = i;
}
__global__ void k_label(i32 n, const i32* q, const i32* rank, i32* lab) {
    const i32 u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u < n) lab[u] = rank[q[u]];
}

template <class A, class B>
void coop(void (*k)(A, B), int grid, A a, B b, cudaStream_t s) {
    void* args[] = {&a, &b};
    CK(cudaLaunchCooperativeKernel((const void*)k, dim3(grid), dim3(BLOCK_T), args, 0, s));
}

inline unsigned blocks(i64 n, int t) { return (unsigned)std::max<i64>(1, (n + t - 1) / t); }

// ---- device memory: grow-only buffers ------------------------------------------------------------------------------
struct Buf {
    void* p = nullptr;
    size_t cap = 0;
    template <class T>
    T* get(size_t count) {
        const size_t b = std::max<size_t>(count, 1) * sizeof(T);
        if (b > cap) {
            if (p) CK(cudaFree(p));
            p = nullptr;
            cap = 0;
            CK(cudaMalloc(&p, b));
            cap = b;
        }
        return (T*)p;
    }
    ~Buf() {
        if (p) cudaFree(p);
    }
};

struct Lv {
    Buf ptr, end, idx, w;
};

}  // namespace

// Everything a call needs on the device, kept for the next call (Workspace)
struct ElgWork {
    int device = -1;
    cudaStream_t s = nullptr;
    int* hstat = nullptr;  // pinned: a level's sweeps, rounds, communities, parts
    int coop_move = 0, coop_ref = 0, coop_det = 0, coop_col = 0;  // resident kernels: blocks that fit at once
    Buf in_ptr, in_idx, in_w, w0, k, kf0, kf, kfn, com, q, map, sz, K, aff, R, Kr, kw, size, cext, act, tgt, wtr, pr,
        seen, ren, newid, keys2, mem, off, low, ub, init, l0, bl, cnt, gkey, gval, tmp, wl[2], lcnt, dstat, chk, piece;
    Buf dcls[2], dorder[2], dcs[2], dncol, drank, dkey1, dkey2, dval, cflag, dfrm, dk2;  // deterministic mode (0: level 0's)
    Lv lv[2];
    ~ElgWork() {
        if (hstat) cudaFreeHost(hstat);
        if (s) cudaStreamDestroy(s);
    }
};

namespace {

// the Workspace on the current GPU: its stream, pinned counts and the resident kernels' grids; the GPU is asked first,
// so a GPU that cannot run them leaves nothing behind (Codex review 2026-12-05)
// The current GPU has code in this build (machine code for it, or PTX it can compile), else a plain error: the wheels
// carry compute capability 7.0 and newer, and a TITAN Xp or P100 (6.x) would fail at the first kernel.
void kernel_image() {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, k_move_level) == cudaSuccess) return;
    cudaGetLastError();
    int dev = 0, ma = 0, mi = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev);
    cudaGetLastError();
    throw std::runtime_error("GPU " + std::to_string(dev) + " has compute capability " + std::to_string(ma) + "." +
                             std::to_string(mi) + ", this build has no code for it (the wheels: 7.0 and newer); " +
                             "use eca_leiden.leiden on the CPU");
}

void ready(ElgWork& wk) {
    int dev = 0;
    CK(cudaGetDevice(&dev));
    if (wk.device >= 0) {
        if (wk.device != dev)
            throw std::runtime_error("this Workspace belongs to GPU " + std::to_string(wk.device) + ", not " +
                                     std::to_string(dev));
        return;
    }
    kernel_image();
    int coop = 0, sms = 0, bm = 0, br = 0, bd = 0, bc = 0;
    CK(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bm, k_move_level, BLOCK_T, 0));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&br, k_refine_level, BLOCK_T, 0));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bd, k_move_det, BLOCK_T, 0));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bc, k_colour, BLOCK_T, 0));
    if (!coop || bm < 1 || br < 1 || bd < 1 || bc < 1) throw std::runtime_error("this GPU cannot run the resident kernels");
    cudaStream_t s = nullptr;  // a blocking stream: it waits for work on the legacy default stream (CuPy's default)
    CK(cudaStreamCreate(&s));
    int* h = nullptr;
    if (cudaMallocHost(&h, 8 * sizeof(int)) != cudaSuccess) {
        cudaGetLastError();
        cudaStreamDestroy(s);
        throw std::runtime_error("cannot allocate pinned host memory");
    }
    wk.s = s;
    wk.hstat = h;
    wk.coop_move = bm * sms;
    wk.coop_ref = br * sms;
    wk.coop_det = bd * sms;
    wk.coop_col = bc * sms;
    wk.device = dev;
}

struct Stats {
    int levels = 0, sweeps = 0, rounds = 0;
    i32 top = -1;  // the labels lie in [0, top) (the last level's vertices; -1: [0, n))
    double seconds = 0;
};

struct Run {
    ElgWork& W;
    cudaStream_t s;
    explicit Run(ElgWork& w) : W(w), s(w.s) {}
    i64 sum_double_to_host(const double* x, i32 n, double* out) {
        size_t tb = 0;
        CK(cub::DeviceReduce::Sum(nullptr, tb, x, (double*)nullptr, n, s));
        char* t = W.tmp.get<char>(tb + 64);
        double* res = (double*)(t + ((tb + 15) / 16) * 16);
        CK(cub::DeviceReduce::Sum(t, tb, x, res, n, s));
        CK(cudaMemcpyAsync(out, res, sizeof(double), cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        return 0;
    }
    template <class T>
    void exclusive_scan(T* x, i64 m) {
        size_t tb = 0;
        CK(cub::DeviceScan::ExclusiveSum(nullptr, tb, x, x, m, s));
        void* t = W.tmp.get<char>(tb);
        CK(cub::DeviceScan::ExclusiveSum(t, tb, x, x, m, s));
    }
    // three row lists by length, their counts in cnt[0..3) on the device
    void bins(i32 n, const i64* ptr, const i64* end, const i64* len, Buf& b, ull* cnt, i32* lw[3]) {
        i32* o = b.get<i32>(3 * (size_t)n);
        CK(cudaMemsetAsync(cnt, 0, 3 * sizeof(ull), s));
        k_bins<<<blocks(n, 256), 256, 0, s>>>(n, ptr, end, len, nullptr, 1, 0, o, n, cnt);
        CK(cudaGetLastError());
        for (int i = 0; i < 3; ++i) lw[i] = o + (size_t)i * n;
    }
    // q's communities split into their connected pieces, numbered 0 .. k-1 in the order of their smallest vertex into
    // par; returns k (union-find leaves par[u] = the smallest vertex of u's piece; numbered, canonical sorts k keys, not n)
    template <class Wt>
    i32 pieces(i32 n, const i64* ptr, const i32* idx, const Wt* w, const i32* q, i32* par) {
        k_iota<<<blocks(n, 256), 256, 0, s>>>(n, par);
        k_pieces<<<blocks((i64)n * 32, 256), 256, 0, s>>>(n, ptr, idx, w, q, par);
        k_pieces_flat<<<blocks(n, 256), 256, 0, s>>>(n, par);
        CK(cudaGetLastError());
        i32* ren = W.ren.get<i32>((size_t)n + 1);
        number(n, par, ren);
        k_newid<<<blocks(n, 256), 256, 0, s>>>(n, par, ren, par);  // each thread reads and writes only par[u]
        CK(cudaGetLastError());
        CK(cudaMemcpyAsync(W.hstat + 6, ren + n, sizeof(int), cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        return W.hstat[6];
    }
    // q's labels (in [0, k)) by community size, largest first, ties by lowest vertex, into out (host)
    void canonical(i32 n, i32 k, const i32* q, i32* out) {
        i32* cnt = W.seen.get<i32>(n);
        i32* first = W.low.get<i32>(n);
        i32* list = W.mem.get<i32>(n);  // the labels 0 .. k, then by key
        i32* list2 = W.keys2.get<i32>(n);
        u64* key = (u64*)W.ub.get<i64>((size_t)n + 1);
        u64* key2 = (u64*)W.off.get<i64>((size_t)n + 1);
        i32* rank = W.newid.get<i32>(n);
        i32* lab = W.init.get<i32>(n);
        CK(cudaMemsetAsync(cnt, 0, k * sizeof(i32), s));
        k_fill32<<<blocks(k, 256), 256, 0, s>>>(k, first, INT_MAX);
        if (k <= CENSUS_SMALL)
            k_census_small<<<std::min<int>(W.coop_move, blocks(n, BLOCK_T)), BLOCK_T, 0, s>>>(n, k, q, cnt, first);
        else
            k_census<<<blocks(n, 256), 256, 0, s>>>(n, q, cnt, first);
        k_keys<<<blocks(k, 256), 256, 0, s>>>(k, n, cnt, first, key, list);
        size_t tb = 0;
        CK(cub::DeviceRadixSort::SortPairs(nullptr, tb, key, key2, list, list2, k, 0, 62, s));
        void* t = W.tmp.get<char>(tb);
        CK(cub::DeviceRadixSort::SortPairs(t, tb, key, key2, list, list2, k, 0, 62, s));
        k_rank<<<blocks(k, 256), 256, 0, s>>>(k, list2, rank);
        k_label<<<blocks(n, 256), 256, 0, s>>>(n, q, rank, lab);
        CK(cudaGetLastError());
        CK(cudaMemcpyAsync(out, lab, n * sizeof(i32), cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
    }
    // parts of R numbered in label order (ren, n + 1), their number in ren[n]
    void number(i32 n, const i32* R, i32* ren) {
        CK(cudaMemsetAsync(ren, 0, ((size_t)n + 1) * sizeof(i32), s));
        k_flag<<<blocks(n, 256), 256, 0, s>>>(n, R, ren);
        exclusive_scan(ren, (i64)n + 1);
    }
    // a resident kernel's blocks for n vertices: one warp per vertex at most, all of them resident
    static int grid(i32 n, int most) { return (int)std::max<i64>(1, std::min<i64>(most, ((i64)n + WARPS - 1) / WARPS)); }
    // Deterministic mode: graph g's colouring as the CPU build's colour(): greedy in vertex order (k_colour), the
    // classes ranked by mix(key ^ c), the vertices sorted by (class, row-length bin) into order with the offsets cs
    // (3 per class); cls: each vertex's class; ncol: the classes (device), at most cmax
    void colour(const G& g, u64 key, i64 cmax, i32* cls, i32* order, i32* cs, int* ncol) {
        const i32 n = g.n;
        i32* rank = W.drank.get<i32>(n);
        i32* k1 = W.dkey1.get<i32>(n);
        i32* k2 = W.dkey2.get<i32>(n);
        i32* val = W.dval.get<i32>(n);
        k_fill32<<<blocks(n, 256), 256, 0, s>>>(n, cls, -1);
        CK(cudaMemsetAsync(ncol, 0, sizeof(int), s));
        coop(k_colour, grid(n, W.coop_col), g, ColOut{cls, ncol}, s);
        k_class_rank<<<std::min<unsigned>(64, blocks(n, 256)), 256, 0, s>>>(ncol, key, rank);
        k_det_keys<<<blocks(n, 256), 256, 0, s>>>(g, rank, cls, k1, val);
        int bits = 1;
        while (bits < 31 && ((i64)1 << bits) < 3 * cmax) ++bits;
        size_t tb = 0;
        CK(cub::DeviceRadixSort::SortPairs(nullptr, tb, k1, k2, val, order, n, 0, bits, s));
        void* t = W.tmp.get<char>(tb);
        CK(cub::DeviceRadixSort::SortPairs(t, tb, k1, k2, val, order, n, 0, bits, s));
        k_det_offsets<<<blocks(n, 256), 256, 0, s>>>(n, k2, ncol, cs);
        CK(cudaGetLastError());
    }
};

template <class W>
void partition(Run& run, i32 n, const i64* ptr, const i32* idx, const W* w, i64 m, double resolution, int iterations,
               u64 seed, double randomness, double tolerance, double tolerance_drop, int max_sweeps, bool det,
               Stats& st) {
    ElgWork& wk = run.W;
    cudaStream_t s = run.s;
    const bool vb = verbosity() > 0;
    double tmove = 0, tref = 0, tagg = 0;
    static const u32 ref_waves =
        std::min(8, std::max(1, std::getenv("ELG_REFINE_WAVES") ? std::atoi(std::getenv("ELG_REFINE_WAVES")) : REFINE_WAVES));
    const u32 waves = det ? REFINE_WAVES : ref_waves;  // the deterministic mode's are the CPU build's
    // deterministic local moving: at most one block per det_v vertices (docs/experiments.md, section 49: 64 and 256
    // 2-6 % faster than a full grid on the small levels, 1024 slower)
    static const i64 det_v = std::max(1, std::getenv("ELG_DET_V") ? std::atoi(std::getenv("ELG_DET_V")) : 64);
    i32* q = wk.q.get<i32>(n);
    k_iota<<<blocks(n, 256), 256, 0, s>>>(n, q);
    // fixed point: the largest power of two that keeps 2m below 2^61; deterministic mode: that keeps 2m's bound
    // nnz * (largest weight) below 2^61, exact (as the CPU build's; a sum's last bits depend on its order)
    double two_m_d = 0;
    if (det) {
        ull* mx = (ull*)wk.k.get<double>(1);
        CK(cudaMemsetAsync(mx, 0, sizeof(ull), s));
        k_maxw<<<std::min<unsigned>(blocks(m, 256), 1024), 256, 0, s>>>(m, w, mx);
        CK(cudaGetLastError());
        ull bits = 0;
        CK(cudaMemcpyAsync(&bits, mx, sizeof bits, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        double mw;
        std::memcpy(&mw, &bits, sizeof mw);
        two_m_d = (double)m * mw;
    } else {
        double* k = wk.k.get<double>(n);
        k_rowsum<<<blocks(n, 256), 256, 0, s>>>(n, ptr, w, k);
        CK(cudaGetLastError());
        run.sum_double_to_host(k, n, &two_m_d);
    }
    if (!std::isfinite(two_m_d)) throw std::runtime_error("the edge weights sum to more than a double holds");
    if (!(two_m_d > 0)) return;
    int e2;
    std::frexp(two_m_d, &e2);
    const int shift = std::min(1000, std::max(-1000, 61 - e2));
    const double scale = std::ldexp(1.0, shift);
    i64* w0 = wk.w0.get<i64>(m);
    k_fixed<<<blocks(m, 256), 256, 0, s>>>(m, w, scale, w0);
    i64* kf0 = wk.kf0.get<i64>(n);
    k_kf<<<blocks((i64)n * 32, 256), 256, 0, s>>>(n, ptr, w0, kf0);
    CK(cudaGetLastError());
    i64 two_m = 0;
    {
        size_t tb = 0;
        CK(cub::DeviceReduce::Sum(nullptr, tb, kf0, (i64*)nullptr, n, s));
        char* t = wk.tmp.get<char>(tb + 64);
        i64* res = (i64*)(t + ((tb + 15) / 16) * 16);
        CK(cub::DeviceReduce::Sum(t, tb, kf0, res, n, s));
        CK(cudaMemcpyAsync(&two_m, res, sizeof(i64), cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
    }
    if (two_m <= 0) return;
    const double gf = resolution / (double)two_m;
    const double theta = randomness * scale;

    i64* kf = wk.kf.get<i64>(n);
    i64* kfn = wk.kfn.get<i64>(n);
    i32* com = wk.com.get<i32>(n);
    i32* map = wk.map.get<i32>(n);
    i32* sz = wk.sz.get<i32>(n);
    i64* K = wk.K.get<i64>(n);
    unsigned char* aff = wk.aff.get<unsigned char>(n);
    i32* R = wk.R.get<i32>(n);
    int2* pr = wk.pr.get<int2>(n);
    i64* Kr = wk.Kr.get<i64>(n);
    double* kw = wk.kw.get<double>(n);
    i32* size = wk.size.get<i32>(n);
    i64* cext = wk.cext.get<i64>(n);
    unsigned char* act = wk.act.get<unsigned char>(n);
    i32* tgt = wk.tgt.get<i32>(n);
    i64* wtr = wk.wtr.get<i64>(n);
    i32* ren = wk.ren.get<i32>((size_t)n + 1);
    i32* newid = wk.newid.get<i32>(n);
    i32* keys2 = wk.keys2.get<i32>(n);
    i32* mem = wk.mem.get<i32>(n);
    i64* off = wk.off.get<i64>((size_t)n + 1);
    i32* low = wk.low.get<i32>(n);
    i64* ub = wk.ub.get<i64>((size_t)n + 1);
    i32* init = wk.init.get<i32>(n);
    i32* gkey = wk.gkey.get<i32>(2 * (size_t)m);
    i64* gval = wk.gval.get<i64>(2 * (size_t)m);
    i32* wl[2];  // two sets of worklists (moving sweeps: 3 bins, refinement rounds: 3 bins x waves), stride n
    for (int i = 0; i < 2; ++i) wl[i] = wk.wl[i].get<i32>(3 * (size_t)waves * n);
    ull* lcnt = wk.lcnt.get<ull>(64);  // the resident kernels' counters
    int* dstat = wk.dstat.get<int>(3);  // their sweeps, rounds and communities
    i32* seen = wk.seen.get<i32>(n);
    ull* cb = wk.cnt.get<ull>(12);  // list counts: level 0's (kept), this level's, the aggregation's
    for (auto& L : wk.lv) {
        L.ptr.get<i64>((size_t)n + 1);
        L.end.get<i64>(n);
        L.idx.get<i32>(m);
        L.w.get<i64>(m);
    }
    // the buffers sized by a level's count, at their largest now: growing one mid-call (cudaFree waits for the GPU)
    // left the H100 idle 220-280 us per heart360 call whenever a seed's level 0 kept more parts than any call before
    wk.bl.get<i32>(3 * (size_t)n);
    {  // cub's scratch: sorts of n pairs (31-bit and 62-bit keys), scans of n + 1
        size_t a = 0, b = 0, c = 0, d = 0;
        CK(cub::DeviceRadixSort::SortPairs(nullptr, a, (const i32*)nullptr, (i32*)nullptr, (const i32*)nullptr,
                                           (i32*)nullptr, n, 0, 31, s));
        CK(cub::DeviceRadixSort::SortPairs(nullptr, b, (const u64*)nullptr, (u64*)nullptr, (const i32*)nullptr,
                                           (i32*)nullptr, n, 0, 62, s));
        CK(cub::DeviceScan::ExclusiveSum(nullptr, c, (i64*)nullptr, (i64*)nullptr, (i64)n + 1, s));
        CK(cub::DeviceScan::ExclusiveSum(nullptr, d, (i32*)nullptr, (i32*)nullptr, (i64)n + 1, s));
        wk.tmp.get<char>(std::max(std::max(a, b), std::max(c, d)));
    }
    // deterministic mode: the colourings (level 0's: made once, its key does not depend on the iteration), the class
    // stamps, the moves' old communities, the second copy of the totals
    i32 *dcls[2] = {}, *dorder[2] = {}, *dcs[2] = {};
    int* dncol = nullptr;
    i32 *cflag = nullptr, *dfrm = nullptr;
    i64* dk2 = nullptr;
    bool have0 = false;
    // a greedy colouring's k classes have an edge between every two of them: k (k - 1) / 2 <= m / 2 at every level
    const i64 cmax = std::min<i64>(n, (i64)((1 + std::sqrt(1 + 4.0 * (double)m)) / 2) + 1);
    if (det) {
        for (int i = 0; i < 2; ++i) {
            dcls[i] = wk.dcls[i].get<i32>(n);
            dorder[i] = wk.dorder[i].get<i32>(n);
            dcs[i] = wk.dcs[i].get<i32>(3 * (size_t)cmax + 1);
        }
        dncol = wk.dncol.get<int>(2);
        wk.drank.get<i32>(n);
        wk.dkey1.get<i32>(n);
        wk.dkey2.get<i32>(n);
        wk.dval.get<i32>(n);
        cflag = wk.cflag.get<i32>(n);
        dfrm = wk.dfrm.get<i32>(n);
        dk2 = wk.dk2.get<i64>(n);
    }
    const G g0{n, ptr, ptr + 1, idx, w0};
    i32* l0[3];
    run.bins(n, ptr, ptr + 1, nullptr, wk.l0, cb, l0);  // level 0's lists: kept for every iteration

    i32 kc = n;  // labels in com at a level's start (the host knows: n, then each level's communities)
    for (int it = 0; it < std::max(1, iterations); ++it) {
        CK(cudaMemcpyAsync(kf, kf0, n * sizeof(i64), cudaMemcpyDeviceToDevice, s));
        k_iota<<<blocks(n, 256), 256, 0, s>>>(n, map);
        CK(cudaMemcpyAsync(com, q, n * sizeof(i32), cudaMemcpyDeviceToDevice, s));
        double tol = tolerance * (double)two_m / 2;
        G g = g0;
        int cur = 0;
        for (int lvl = 0; lvl < 100; ++lvl) {
            const i32 nl = g.n;
            const double t0 = now();
            i32* lists[3];
            const ull* lc = lvl == 0 ? cb : cb + 4;
            if (lvl == 0)
                for (int i = 0; i < 3; ++i) lists[i] = l0[i];
            else
                run.bins(nl, g.ptr, g.end, nullptr, wk.bl, cb + 4, lists);
            CK(cudaMemsetAsync(dstat, 0, 3 * sizeof(int), s));
            CK(cudaMemsetAsync(K, 0, nl * sizeof(i64), s));
            CK(cudaMemsetAsync(sz, 0, nl * sizeof(i32), s));
            if (few(nl, kc))
                k_level_init_few<<<std::min<int>(wk.coop_move, blocks(nl, BLOCK_T)), BLOCK_T, 0, s>>>(nl, com, kf, K,
                                                                                                    sz, aff);
            else
                k_level_init<<<blocks(nl, 256), 256, 0, s>>>(nl, com, kf, K, sz, aff);
            CK(cudaGetLastError());
            MoveArgs ma{g, kf, com, K, sz, aff, gf, gkey, gval};
            const int L = lvl == 0 ? max_sweeps : UPPER_SWEEPS;
            CK(cudaMemsetAsync(lcnt, 0, 64 * sizeof(ull), s));
            const int z = lvl == 0 ? 0 : 1;
            double tc = t0;  // verbose: the colouring's end
            if (det) {
                if (z == 1 || !have0)
                    run.colour(g, name(seed, lvl ? (u64)it : 0, (u64)lvl, COLOUR), cmax, dcls[z], dorder[z], dcs[z],
                               dncol + z);
                have0 = true;
                if (vb) {
                    CK(cudaStreamSynchronize(s));
                    tc = now();
                }
                DetLoop dlp{dorder[z], dcs[z], dncol + z, dcls[z], cflag, tgt, dfrm, dk2, nl, lcnt, tol, L, dstat, seen,
                            dstat + 2};
                coop(k_move_det, std::max<int>(1, std::min<i64>(run.grid(nl, wk.coop_det), (nl + det_v - 1) / det_v)), ma,
                     dlp, s);
            } else {
                MoveLoop mlp{{lists[0], lists[1], lists[2]}, lc, {wl[0], wl[1]}, nl, lcnt, tol, L, dstat, seen, dstat + 2};
                coop(k_move_level, run.grid(nl, wk.coop_move), ma, mlp, s);
            }
            if (vb) CK(cudaStreamSynchronize(s));
            const double tm = now();
            // refinement (nothing to do, and the iteration ends, when no vertex moved: P has nl communities)
            i32* P = keys2;  // P: the communities (a copy of com)
            CK(cudaMemcpyAsync(P, com, nl * sizeof(i32), cudaMemcpyDeviceToDevice, s));
            RefArgs ra{g, kf, P, K, R, pr, Kr, kw, size, cext, act, tgt, wtr, gf, theta,
                       name(seed, (u64)it, (u64)lvl, REFINE), gkey, gval};
            k_refine_init<<<blocks((i64)nl * 32, 256), 256, 0, s>>>(ra, nl);
            CK(cudaGetLastError());
            RefLoop rlp{{lists[0], lists[1], lists[2]}, lc, dstat + 2, {wl[0], wl[1]}, nl, waves,
                        name(seed, (u64)it, (u64)lvl, ORDER) ^ REFINE, lcnt, dstat + 1};
            CK(cudaMemsetAsync(lcnt, 0, 64 * sizeof(ull), s));
            coop(k_refine_level, run.grid(nl, wk.coop_ref), ra, rlp, s);
            run.number(nl, R, ren);
            // the level's one wait: sweeps, rounds, communities, parts
            CK(cudaMemcpyAsync(wk.hstat, dstat, 3 * sizeof(int), cudaMemcpyDeviceToHost, s));
            CK(cudaMemcpyAsync(wk.hstat + 3, ren + nl, sizeof(int), cudaMemcpyDeviceToHost, s));
            if (det && vb) CK(cudaMemcpyAsync(wk.hstat + 4, dncol + z, sizeof(int), cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            const double tr = now();
            tmove += tm - t0;
            tref += tr - tm;
            const int sw = wk.hstat[0], rounds = wk.hstat[1];
            const i32 nP = wk.hstat[2];
            i32 nR = wk.hstat[3];
            ++st.levels;
            st.sweeps += sw;
            st.rounds += rounds;
            if (vb)
                std::fprintf(stderr, "eca-leiden-gpu: it %d level %d: %d vertices, %d colours, %d sweeps, %d communities",
                             it, lvl, nl, det ? wk.hstat[4] : 0, sw, nP);
            if (nP == nl) {
                if (vb) std::fprintf(stderr, ", %.4fs\n", now() - t0);
                break;
            }
            if (nR == nl) {  // refinement merged nothing: aggregate on P (igraph)
                CK(cudaMemcpyAsync(R, P, nl * sizeof(i32), cudaMemcpyDeviceToDevice, s));
                run.number(nl, R, ren);
                nR = nP;
            }
            // aggregation: parts numbered in label order
            k_newid<<<blocks(nl, 256), 256, 0, s>>>(nl, R, ren, newid);
            CK(cudaGetLastError());
            const i32 N = nR;
            {  // members grouped by new vertex, in vertex order
                i32* vin = init;  // scratch: iota as values
                k_iota<<<blocks(nl, 256), 256, 0, s>>>(nl, vin);
                int bits = 1;
                while (bits < 31 && (1 << bits) < N) ++bits;
                size_t tb = 0;
                CK(cub::DeviceRadixSort::SortPairs(nullptr, tb, newid, ren, vin, mem, nl, 0, bits, s));
                void* t = wk.tmp.get<char>(tb);
                CK(cub::DeviceRadixSort::SortPairs(t, tb, newid, ren, vin, mem, nl, 0, bits, s));
                k_offsets<<<blocks(nl, 256), 256, 0, s>>>(nl, ren, N, off);  // ren: the sorted keys
            }
            k_fill32<<<blocks(nl, 256), 256, 0, s>>>(nl, low, INT_MAX);
            CK(cudaMemsetAsync(ub, 0, ((size_t)N + 1) * sizeof(i64), s));
            CK(cudaMemsetAsync(kfn, 0, N * sizeof(i64), s));
            const bool fp = few(nl, nP);
            if (fp) k_low_few<<<std::min<int>(wk.coop_move, blocks(nl, BLOCK_T)), BLOCK_T, 0, s>>>(nl, P, newid, low);
            k_agg_prep<<<blocks(nl, 256), 256, 0, s>>>(nl, P, newid, g, kf, fp ? nullptr : low, ub, kfn);
            k_agg_init<<<blocks(N, 256), 256, 0, s>>>(N, off, mem, P, low, init);
            CK(cudaGetLastError());
            Lv& out = wk.lv[cur];
            i64* optr = out.ptr.get<i64>((size_t)n + 1);
            i64* oend = out.end.get<i64>(n);
            i32* oidx = out.idx.get<i32>(m);
            i64* ow = out.w.get<i64>(m);
            // the new rows by their members' edges
            i32* al[3];
            run.bins(N, nullptr, nullptr, ub, wk.bl, cb + 8, al);
            CK(cudaMemcpyAsync(optr, ub, ((size_t)N + 1) * sizeof(i64), cudaMemcpyDeviceToDevice, s));
            run.exclusive_scan(optr, (i64)N + 1);
            AggArgs aa{g, off, mem, newid, optr, oend, oidx, ow, gkey, gval};
            const int ga = (int)std::min<i64>(wk.coop_move, N);  // grid-stride over the lists
            k_agg_warp<<<std::min<int>(ga, blocks(N, WARPS)), WARPS * 32, 0, s>>>(aa, al[0], cb + 8, ub);
            k_agg_block<<<ga, BLOCK_T, 0, s>>>(aa, al[1], cb + 9, ub);
            // long rows: (row, chunk) pairs in wl[0] (count cb[7]; at most N + 2m / AGG_CHUNK of them, wl holds 6n
            // ints), member vertices in seen (count cb[3])
            int2* pairs = (int2*)wl[0];
            CK(cudaMemsetAsync(cb + 3, 0, sizeof(ull), s));
            CK(cudaMemsetAsync(cb + 7, 0, sizeof(ull), s));
            k_agg_big_pairs<<<blocks(N, 256), 256, 0, s>>>(al[2], cb + 10, ub, pairs, cb + 7);
            k_agg_big_clear<<<wk.coop_move, BLOCK_T, 0, s>>>(aa, pairs, cb + 7, ub);
            i32* bigm = wk.seen.get<i32>(n);
            k_agg_big_list<<<blocks(nl, 256), 256, 0, s>>>(nl, newid, ub, bigm, cb + 3);
            k_agg_big_add<<<std::min<int>(wk.coop_move, blocks(nl, WARPS)), BLOCK_T, 0, s>>>(aa, bigm, cb + 3, ub);
            k_agg_big_out<<<wk.coop_move, BLOCK_T, 0, s>>>(aa, pairs, cb + 7, ub);
            k_map<<<blocks(n, 256), 256, 0, s>>>(n, map, newid);
            CK(cudaMemcpyAsync(com, init, N * sizeof(i32), cudaMemcpyDeviceToDevice, s));
            std::swap(kf, kfn);
            CK(cudaGetLastError());
            if (vb) CK(cudaStreamSynchronize(s));
            tol /= tolerance_drop;
            const double ta = now();
            tagg += ta - tr;
            if (vb)
                std::fprintf(stderr, ", %d rounds, %d parts, %.4fs (colour %.4f, move %.4f, refine %.4f, aggregate %.4f)\n",
                             rounds, nR, ta - t0, tc - t0, tm - tc, tr - tm, ta - tr);
            g = G{N, optr, oend, oidx, ow};
            kc = nP;
            cur ^= 1;
        }
        k_gather<<<blocks(n, 256), 256, 0, s>>>(n, com, map, q);
        CK(cudaGetLastError());
        st.top = g.n;
    }
    if (vb) std::fprintf(stderr, "eca-leiden-gpu: move %.4f, refine %.4f, aggregate %.4f\n", tmove, tref, tagg);
}

}  // namespace

extern "C" {

__attribute__((visibility("default"))) const char* elg_error() { return last_error.c_str(); }

__attribute__((visibility("default"))) int elg_device_count() {
    int c = 0;
    if (cudaGetDeviceCount(&c) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return c;
}

// 1 when the current GPU can run this build's kernels, else 0 (the reason in elg_error())
__attribute__((visibility("default"))) int elg_usable() {
    try {
        kernel_image();
        return 1;
    } catch (const std::exception& e) {
        last_error = e.what();
    }
    return 0;
}

__attribute__((visibility("default"))) void* elg_work_new() {
    try {
        return new ElgWork;
    } catch (...) {
        return nullptr;
    }
}
__attribute__((visibility("default"))) void elg_work_free(void* w) { delete static_cast<ElgWork*>(w); }

// n vertices, symmetric CSR (ptr: n+1 int64 offsets, idx int32, w float32 (wdouble 0) or float64 (1)); on_device:
// the three arrays are device pointers (else host). out: n int32 labels on the host, 0 = the largest community.
// stats: levels, sweeps, refinement rounds, seconds. Returns 0, or -1 with elg_error().
__attribute__((visibility("default"))) int elg_leiden(int n, const std::int64_t* ptr, const std::int32_t* idx,
                                                      const void* w, int wdouble, int on_device, double resolution,
                                                      int iterations, std::uint64_t seed, double randomness,
                                                      double tolerance, double tolerance_drop, int max_sweeps,
                                                      int deterministic, std::int32_t* out, void* work,
                                                      double* stats) {
    cudaStream_t live = nullptr;  // a caller's Workspace: on an error, wait for its queued work (it may read the
                                  // caller's arrays) before returning
    try {
        const double t0 = now();
        if (n <= 0) return 0;
        std::unique_ptr<ElgWork> own(work ? nullptr : new ElgWork);
        ElgWork& wk = work ? *static_cast<ElgWork*>(work) : *own;
        ready(wk);
        if (work) live = wk.s;
        cudaStream_t s = wk.s;
        const i64* dptr = ptr;
        const i32* didx = idx;
        const void* dw = w;
        i64 m;
        if (on_device)
            CK(cudaMemcpy(&m, ptr + n, sizeof(i64), cudaMemcpyDeviceToHost));
        else
            m = ptr[n];
        const size_t ws = wdouble ? sizeof(double) : sizeof(float);
        if (!on_device) {
            i64* a = wk.in_ptr.get<i64>((size_t)n + 1);
            i32* b = wk.in_idx.get<i32>(m);
            char* c = wk.in_w.get<char>(m * ws);
            CK(cudaMemcpyAsync(a, ptr, ((size_t)n + 1) * sizeof(i64), cudaMemcpyHostToDevice, s));
            CK(cudaMemcpyAsync(b, idx, m * sizeof(i32), cudaMemcpyHostToDevice, s));
            CK(cudaMemcpyAsync(c, w, m * ws, cudaMemcpyHostToDevice, s));
            dptr = a;
            didx = b;
            dw = c;
        }
        Run run(wk);
        Stats st;
        if (wdouble)
            partition(run, n, dptr, didx, (const double*)dw, m, resolution, iterations, seed, randomness, tolerance,
                      tolerance_drop, max_sweeps, deterministic != 0, st);
        else
            partition(run, n, dptr, didx, (const float*)dw, m, resolution, iterations, seed, randomness, tolerance,
                      tolerance_drop, max_sweeps, deterministic != 0, st);
        if (verbosity() > 0) CK(cudaStreamSynchronize(s));
        const double tp = now();
        i32* pc = wk.piece.get<i32>(n);
        const i32 k = wdouble ? run.pieces(n, dptr, didx, (const double*)dw, wk.q.get<i32>(n), pc)
                              : run.pieces(n, dptr, didx, (const float*)dw, wk.q.get<i32>(n), pc);
        const double tc = now();
        run.canonical(n, k, pc, out);
        st.seconds = now() - t0;
        if (verbosity() > 0)
            std::fprintf(stderr, "eca-leiden-gpu: partition %.4f, pieces %.4f, canonical %.4f\n", tp - t0, tc - tp,
                         st.seconds - (tc - t0));
        if (stats) {
            stats[0] = st.levels;
            stats[1] = st.sweeps;
            stats[2] = st.rounds;
            stats[3] = st.seconds;
        }
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
    } catch (...) {
        last_error = "unknown error";
    }
    if (live) {
        cudaStreamSynchronize(live);
        cudaGetLastError();
    }
    return -1;
}

// The input check (k_check) on device arrays: 0 fine, else the CPU build's codes (6: indptr), -1 an error
__attribute__((visibility("default"))) int elg_check(int n, const std::int64_t* ptr, const std::int32_t* idx,
                                                     const void* w, int wdouble, void* work) {
    try {
        ElgWork& wk = *static_cast<ElgWork*>(work);
        ready(wk);
        cudaStream_t s = wk.s;
        i64 m = 0;
        CK(cudaMemcpy(&m, ptr + n, sizeof(i64), cudaMemcpyDeviceToHost));
        if (m < 0) return 6;
        int* bad = wk.chk.get<int>(4);  // bad[0]; the hash sum at bad + 2
        CK(cudaMemsetAsync(bad, 0, 4 * sizeof(int), s));
        const int gc = (int)std::min<i64>(4 * (i64)wk.coop_move, blocks((i64)n * 32, BLOCK_T));
        if (wdouble)
            k_check<<<gc, BLOCK_T, 0, s>>>(n, ptr, idx, (const double*)w, m, bad, (ull*)(bad + 2));
        else
            k_check<<<gc, BLOCK_T, 0, s>>>(n, ptr, idx, (const float*)w, m, bad, (ull*)(bad + 2));
        CK(cudaGetLastError());
        CK(cudaMemcpyAsync(wk.hstat, bad, 4 * sizeof(int), cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        ull sum = 0;
        std::memcpy(&sum, wk.hstat + 2, sizeof sum);
        return wk.hstat[0] ? wk.hstat[0] : sum ? 1 : 0;
    } catch (const std::exception& e) {
        last_error = e.what();
    } catch (...) {
        last_error = "unknown error";
    }
    return -1;
}

}  // extern "C"
