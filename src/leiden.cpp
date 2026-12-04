// The Leiden algorithm as igraph runs it (local moving; refinement of each community into well-connected parts with
// randomised choices; aggregation of the refined parts, the aggregate graph starting from the unrefined partition;
// stop when every community is one vertex; `iterations` full runs, each starting from the last one's partition),
// on GVE-Leiden's data layout (CSR, per-thread scan arrays, only affected vertices revisited).
//
// The result depends on the seed only, not on the number of threads or on which thread is faster:
//   1. local moving goes colour by colour (adjacent vertices never share a colour, so a colour's vertices can move
//      together); the colouring's priorities come from the seed;
//   2. every vertex of a colour first decides on the state before the colour, then all of them move;
//   3. community totals are 64-bit integers (fixed point), whose sums do not depend on the order of the additions;
//   4. random numbers are computed from (seed, iteration, level, vertex or community), not drawn in turn; the
//      refinement of one community runs on one thread with its own sequence;
//   5. no libm call decides anything: exp is ours (exp_neg), and no FMA contraction (-ffp-contract=off).
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#include <omp.h>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#include "eca_leiden.hpp"

namespace el {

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
enum : u64 { COLOUR = 1, REFINE = 2 };
// Sweeps per level above the input graph's (Params::max_sweeps): communities merging there move as whole vertices,
// and cutting them short costs quality on small graphs (docs/experiments.md, section 12)
constexpr int UPPER_SWEEPS = 20;
constexpr i64 SMALL_SWEEP = 1024;  // fewer vertices to revisit than this: the sweep runs on one thread

struct Seq {  // splitmix64 sequence: one per community being refined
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
template <class W>
struct G {
    i32 n;
    const i64* ptr;
    const i32* idx;
    const W* w;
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
    std::vector<i64> ptr;
    Buf<i32> idx;
    Buf<double> w;
    G<double> view() const { return {n, ptr.data(), idx.data(), w.data()}; }
};

// Per-thread scan of the communities around a vertex: slot[c] is c's place in cand/cw, -1 when not met.
struct Scratch {
    std::vector<i32> slot, cand, mark, perm, cc;
    std::vector<double> cw, cg, cum;
    void init(i32 n) {
        slot.assign(n, -1);
        mark.assign((size_t)n + 1, -1);
    }
    void add(i32 c, double x) {
        i32& s = slot[c];
        if (s < 0) {
            s = (i32)cand.size();
            cand.push_back(c);
            cw.push_back(x);
        } else
            cw[s] += x;
    }
    void clear() {
        for (i32 c : cand) slot[c] = -1;
        cand.clear();
        cw.clear();
    }
};

// ---- colouring ----------------------------------------------------------------------------------------------------
// Greedy in vertex order: each takes the smallest colour none of its neighbours has; then the classes are put in an
// order from the seed (the order the local moving visits them). One pass over the edges in memory order, on one
// thread: Jones-Plassmann's parallel rounds took 80 to 270 rounds and 40 % of a run, the same colouring on several
// threads without rounds was slower than one thread, and colouring in an order from the seed (random access) took
// twice as long for the same quality (docs/experiments.md, sections 1, 13 and 17). order = vertices by class, then
// by id.
template <class W>
i32 colour(const G<W>& g, u64 key, std::vector<i32>& col, std::vector<i32>& order, std::vector<i64>& cstart,
           Scratch& s) {
    const i32 n = g.n;
    std::fill(col.begin(), col.begin() + n, -1);
    std::fill(s.mark.begin(), s.mark.begin() + n + 1, -1);  // mark[c] == u: a neighbour of u has colour c
    i32 ncol = 0;
    for (i32 u = 0; u < n; ++u) {
        for (i64 e = g.ptr[u]; e < g.ptr[u + 1]; ++e) {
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
// Best community for u: gain = w(u,c) - w(u,d-u) - gam k_u (K_c - K_d + k_u), edge-weight units (gam = resolution/2m);
// the first one met wins a tie; d itself (gain 0) unless some gain is > 0.
template <class W>
inline i32 best(const G<W>& g, i32 u, const i32* com, const i64* K, const i64* kf, double inv_s, double gam,
                Scratch& s, double& gain) {
    for (i64 e = g.ptr[u]; e < g.ptr[u + 1]; ++e) {
        const i32 v = g.idx[e];
        if (v != u) s.add(com[v], (double)g.w[e]);
    }
    const i32 d = com[u];
    const i32 sd = s.slot[d];
    const double wd = sd >= 0 ? s.cw[sd] : 0.0;
    const double ku = (double)kf[u] * inv_s;
    const i64 Kd = K[d] - kf[u];
    i32 b = d;
    double bg = 0;
    for (size_t i = 0; i < s.cand.size(); ++i) {
        const i32 c = s.cand[i];
        if (c == d) continue;
        const double x = s.cw[i] - wd - gam * ku * ((double)(K[c] - Kd) * inv_s);
        if (x > bg) {
            bg = x;
            b = c;
        }
    }
    s.clear();
    gain = bg;
    return b;
}

// Sweeps until a sweep gains no more than tol (edge-weight units) or L sweeps. Serial (graphs below
// Params::serial_below): one vertex at a time in `order`. Otherwise colour by colour, decide then move.
template <class W>
int move_nodes(const G<W>& g, const i64* kf, double scale, double gam, double tol, int L, bool serial, const i32* col, i32* com,
               i64* K, char* aff, i32* tgt, double* gv, const std::vector<i32>& order, const std::vector<i64>& cstart,
               int T, std::vector<Scratch>& sc) {
    const i32 n = g.n;
    const double inv_s = 1.0 / scale;
    int sweeps = 0;
    auto mark_neighbours = [&](i32 u, i32 c) {
        for (i64 e = g.ptr[u]; e < g.ptr[u + 1]; ++e) {
            const i32 v = g.idx[e];
            if (v != u && com[v] != c && !__atomic_load_n(&aff[v], __ATOMIC_RELAXED))  // read first: fewer shared writes
                __atomic_store_n(&aff[v], (char)1, __ATOMIC_RELAXED);
        }
    };
    if (serial) {
        Scratch& s = sc[0];
        while (sweeps < L) {
            ++sweeps;
            i64 moved = 0;
            double sum = 0;
            for (i32 i = 0; i < n; ++i) {
                const i32 u = order[i];
                if (!aff[u]) continue;
                aff[u] = 0;
                double x;
                const i32 c = best(g, u, com, K, kf, inv_s, gam, s, x);
                const i32 d = com[u];
                if (c == d) continue;
                K[d] -= kf[u];
                K[c] += kf[u];
                com[u] = c;
                ++moved;
                sum += x;
                mark_neighbours(u, c);
            }
            if (verbosity() > 1) std::fprintf(stderr, "  sweep %d: %lld moved, gain %.4g (tol %.4g)\n", sweeps, (long long)moved, sum, tol);
            if (moved == 0 || sum <= tol) break;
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
        const i32 u = order[i];  // tgt[u] is -1 here (set below, reset when applied)
        if (!aff[u]) return;
        aff[u] = 0;
        double x;
        const i32 b = best(g, u, com, K, kf, inv_s, gam, s, x);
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
        sm += (i64)std::llround(gv[u] * scale);
        for (i64 e = g.ptr[u]; e < g.ptr[u + 1]; ++e) {
            const i32 v = g.idx[e];
            if (v != u && com[v] != b && !__atomic_load_n(&aff[v], __ATOMIC_RELAXED) &&
                __atomic_exchange_n(&aff[v], (char)1, __ATOMIC_RELAXED) == 0)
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
                stop = moved == 0 || (double)sum * inv_s <= tol;
                if (verbosity() > 1) {
                    const double t = now();
                    std::fprintf(stderr, "  sweep %d: %lld to revisit, %lld moved, gain %.4g (tol %.4g), %.4fs\n", sweeps,
                                 (long long)total, (long long)moved, (double)sum * inv_s, tol, t - tsw);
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
// Each community of P (labels P, totals K) splits into parts, all singletons at first. In a random order, a vertex
// still alone and well connected to its community joins a well-connected part of it (or stays), with probability
// ~ exp(gain / theta) over the choices with gain >= 0 (theta 0: the best one). Communities are independent: each is
// refined by one thread with its own random sequence, so the result does not depend on the threads.
template <class W>
void refine(const G<W>& g, const i64* kf, double inv_s, double gam, double theta, u64 key, const i32* P,
            const i64* K, i32* R, double* Kr, i32* size, double* cext, std::vector<i64>& off, std::vector<i32>& mem,
            std::vector<i32>& comms, int T, std::vector<Scratch>& sc) {
    const i32 n = g.n;
    off.assign((size_t)n + 1, 0);
    for (i32 u = 0; u < n; ++u) ++off[P[u] + 1];
    comms.clear();
    for (i32 c = 0; c < n; ++c) {
        if (off[c + 1] > 0) comms.push_back(c);
        off[c + 1] += off[c];
    }
    {
        std::vector<i64> pos(off.begin(), off.end() - 1);
        for (i32 u = 0; u < n; ++u) mem[pos[P[u]]++] = u;
    }
    std::stable_sort(comms.begin(), comms.end(),
                     [&](i32 a, i32 b) { return off[a + 1] - off[a] > off[b + 1] - off[b]; });  // load balance only
#pragma omp parallel num_threads(team(T)) if (T > 1)
    {
        Scratch& s = sc[omp_get_thread_num()];
        // every vertex a singleton part, with its weight to the rest of its community: over all vertices at once,
        // so the largest community's task (one thread) holds only the merging below
#pragma omp for schedule(dynamic, 1024)
        for (i32 u = 0; u < n; ++u) {
            const i32 c = P[u];
            R[u] = u;
            Kr[u] = (double)kf[u] * inv_s;
            size[u] = 1;
            double e = 0;
            for (i64 j = g.ptr[u]; j < g.ptr[u + 1]; ++j) {
                const i32 v = g.idx[j];
                if (v != u && P[v] == c) e += (double)g.w[j];
            }
            cext[u] = e;
        }
#pragma omp for schedule(dynamic, 1)
        for (size_t q = 0; q < comms.size(); ++q) {
            const i32 c = comms[q];
            const i64 a = off[c], z = off[c + 1];
            const double St = (double)K[c] * inv_s;
            if (z - a == 1) continue;
            Seq rng{mix(key ^ (u64)c)};
            s.perm.assign(mem.begin() + a, mem.begin() + z);
            for (i64 i = (i64)s.perm.size() - 1; i > 0; --i) std::swap(s.perm[i], s.perm[rng.next() % (u64)(i + 1)]);
            for (const i32 u : s.perm) {
                const i32 d = R[u];
                if (size[d] != 1) continue;
                const double ku = Kr[d];
                if (cext[d] < gam * ku * (St - ku)) continue;  // u not well connected to its community
                for (i64 j = g.ptr[u]; j < g.ptr[u + 1]; ++j) {
                    const i32 v = g.idx[j];
                    if (v != u && P[v] == c) s.add(R[v], (double)g.w[j]);
                }
                const double eu = cext[d];  // u's weight to the rest of its community
                Kr[d] = 0;
                size[d] = 0;
                s.cc.assign(1, d);  // staying alone: gain 0
                s.cg.assign(1, 0.0);
                double top = 0;
                i32 pick = d;
                for (size_t i = 0; i < s.cand.size(); ++i) {
                    const i32 r = s.cand[i];
                    if (r == d || cext[r] < gam * Kr[r] * (St - Kr[r])) continue;  // part not well connected
                    const double x = s.cw[i] - gam * ku * Kr[r];
                    if (x < 0) continue;
                    s.cc.push_back(r);
                    s.cg.push_back(x);
                    if (x > top) {
                        top = x;
                        pick = r;
                    }
                }
                if (theta > 0 && s.cc.size() > 1) {
                    s.cum.resize(s.cc.size());
                    double t = 0;
                    for (size_t i = 0; i < s.cc.size(); ++i) s.cum[i] = t += exp_neg((s.cg[i] - top) / theta);
                    const double x = rng.unit() * t;
                    size_t i = std::upper_bound(s.cum.begin(), s.cum.end(), x) - s.cum.begin();
                    pick = s.cc[std::min(i, s.cc.size() - 1)];
                }
                R[u] = pick;
                Kr[pick] += ku;
                size[pick] += 1;
                if (pick != d) cext[pick] += eu - 2 * s.cw[s.slot[pick]];  // u's edges into pick turn internal
                s.clear();
            }
        }
    }
}

// ---- aggregation ---------------------------------------------------------------------------------------------------
// One vertex per part of R, numbered in label order; weights summed over the parts' members (vertex order) and their
// edges (CSR order), so every row comes out the same whichever thread builds it. init: each new vertex starts in the
// community of P its members are in (labelled by the community's lowest new vertex).
template <class W>
void aggregate(const G<W>& g, const i64* kf, const i32* R, const i32* P, i32* newid, Level& out,
               std::vector<i64>& kf_out, i32* init, std::vector<i32>& ren, std::vector<i64>& off,
               std::vector<i32>& mem, Buf<i32>& bidx, Buf<double>& bw, int T, std::vector<Scratch>& sc) {
    const i32 n = g.n;
    ren.assign(n, -1);
    for (i32 u = 0; u < n; ++u) ren[R[u]] = 0;
    i32 N = 0;
    for (i32 c = 0; c < n; ++c)
        if (ren[c] == 0) ren[c] = N++;
#pragma omp parallel for schedule(static) num_threads(team(T)) if (T > 1)
    for (i32 u = 0; u < n; ++u) newid[u] = ren[R[u]];
    off.assign((size_t)N + 1, 0);
    for (i32 u = 0; u < n; ++u) ++off[newid[u] + 1];
    for (i32 c = 0; c < N; ++c) off[c + 1] += off[c];
    {
        std::vector<i64> pos(off.begin(), off.end() - 1);
        for (i32 u = 0; u < n; ++u) mem[pos[newid[u]]++] = u;
    }
    ren.assign(n, INT_MAX);  // now: community of P -> its lowest new vertex
    for (i32 u = 0; u < n; ++u) ren[P[u]] = std::min(ren[P[u]], newid[u]);
    kf_out.assign(N, 0);
    std::vector<i64> ub((size_t)N + 1, 0);
    std::vector<i32> cnt(N);
#pragma omp parallel for schedule(dynamic, 256) num_threads(team(T)) if (T > 1)
    for (i32 C = 0; C < N; ++C) {
        i64 deg = 0, k = 0;
        for (i64 i = off[C]; i < off[C + 1]; ++i) {
            const i32 u = mem[i];
            deg += g.ptr[u + 1] - g.ptr[u];
            k += kf[u];
        }
        ub[C + 1] = deg;
        kf_out[C] = k;
        init[C] = ren[P[mem[off[C]]]];
    }
    for (i32 C = 0; C < N; ++C) ub[C + 1] += ub[C];
    bidx.resize(ub[N]);  // kept from level to level: only the first, largest level maps new memory
    bw.resize(ub[N]);
#pragma omp parallel num_threads(team(T)) if (T > 1)
    {
        Scratch& s = sc[omp_get_thread_num()];
#pragma omp for schedule(dynamic, 16)
        for (i32 C = 0; C < N; ++C) {
            for (i64 i = off[C]; i < off[C + 1]; ++i) {
                const i32 u = mem[i];
                for (i64 e = g.ptr[u]; e < g.ptr[u + 1]; ++e) s.add(newid[g.idx[e]], (double)g.w[e]);
            }
            const i64 b = ub[C];
            for (size_t i = 0; i < s.cand.size(); ++i) {
                bidx[b + i] = s.cand[i];
                bw[b + i] = s.cw[i];
            }
            cnt[C] = (i32)s.cand.size();
            s.clear();
        }
    }
    out.n = N;
    out.ptr.assign((size_t)N + 1, 0);
    for (i32 C = 0; C < N; ++C) out.ptr[C + 1] = out.ptr[C] + cnt[C];
    out.idx.resize(out.ptr[N]);
    out.w.resize(out.ptr[N]);
#pragma omp parallel for schedule(dynamic, 64) num_threads(team(T)) if (T > 1)
    for (i32 C = 0; C < N; ++C) {
        std::copy(bidx.begin() + ub[C], bidx.begin() + ub[C] + cnt[C], out.idx.begin() + out.ptr[C]);
        std::copy(bw.begin() + ub[C], bw.begin() + ub[C] + cnt[C], out.w.begin() + out.ptr[C]);
    }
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
            if (!__atomic_load_n(&seen[lab[u]], __ATOMIC_RELAXED)) __atomic_store_n(&seen[lab[u]], (char)1, __ATOMIC_RELAXED);
#pragma omp for schedule(static) reduction(+ : k)
        for (i32 u = 0; u < n; ++u) k += seen[u];
    }
    return k;
}

}  // namespace

template <class W>
Stats leiden(i32 n, const i64* ptr, const i32* idx, const W* w, const Params& p, i32* out) {
    const double t0 = now();
    const int T = std::max(1, p.threads);
    const Pin pin(p.pin ? T : 1);
    Stats st;
    if (n <= 0) return st;
    const G<W> g0{n, ptr, idx, w};

    // vertex weights in fixed point: the largest power of two that keeps 2m below 2^61
    std::vector<double> k(n);
#pragma omp parallel for schedule(static) num_threads(team(T)) if (T > 1)
    for (i32 u = 0; u < n; ++u) {
        double x = 0;
        for (i64 e = ptr[u]; e < ptr[u + 1]; ++e) x += (double)w[e];
        k[u] = x;
    }
    double two_m_d = 0;
    for (i32 u = 0; u < n; ++u) two_m_d += k[u];
    std::vector<i32> q(n);
    std::iota(q.begin(), q.end(), 0);
    if (two_m_d > 0) {
        int e2;
        std::frexp(two_m_d, &e2);
        const int shift = std::min(1000, std::max(-1000, 61 - e2));
        const double scale = std::ldexp(1.0, shift), inv_s = std::ldexp(1.0, -shift);
        std::vector<i64> kf0(n);
        for (i32 u = 0; u < n; ++u) kf0[u] = (i64)std::llround(k[u] * scale);
        i64 two_m = 0;
        for (i32 u = 0; u < n; ++u) two_m += kf0[u];
        const double m = (double)two_m * inv_s / 2;
        const double gam = p.resolution / (2 * m);

        std::vector<Scratch> sc(T);
#pragma omp parallel for schedule(static, 1) num_threads(team(T)) if (T > 1)
        for (int t = 0; t < T; ++t) sc[t].init(n);  // each thread touches its own arrays first
        std::vector<i32> com(n), tgt(n), col(n), order(n), P(n), R(n), size(n), newid(n), map(n), init(n),
            mem(n), ren, comms;
        std::vector<i64> K(n), cstart, cstart0, off, kf, kf_next;
        std::vector<i32> order0, col0;
        std::vector<char> aff(n), seen;
        std::vector<double> gv(n), Kr(n), cext(n);
        Level lv[2];
        Buf<i32> bidx;
        Buf<double> bw;

        for (int it = 0; it < std::max(1, p.iterations); ++it) {
            kf = kf0;
            std::iota(map.begin(), map.end(), 0);
            std::copy(q.begin(), q.end(), com.begin());
            double tol = p.tolerance * m;
            // One level on graph g (membership com): returns true when every community is one vertex.
            auto level = [&](const auto& g, int lvl, Level& dst) -> bool {
                const i32 nl = g.n;
                const double tl = now();
                const bool serial = nl < p.serial_below;
                const u64 key = name(p.seed, lvl ? (u64)it : 0, (u64)lvl, COLOUR);  // level 0: the same every iteration
                i32 ncol = 1;
                if (lvl == 0 && !cstart0.empty()) {
                    std::copy(order0.begin(), order0.end(), order.begin());
                    std::copy(col0.begin(), col0.end(), col.begin());
                    cstart = cstart0;
                    ncol = (i32)cstart.size() - 1;
                } else {
                    if (serial) {
                        std::iota(order.begin(), order.begin() + nl, 0);
                        std::sort(order.begin(), order.begin() + nl,
                                  [key](i32 a, i32 b) { return mix(key ^ (u64)a) < mix(key ^ (u64)b); });
                        cstart.assign({0, (i64)nl});
                    } else
                        ncol = colour(g, key, col, order, cstart, sc[0]);
                    if (lvl == 0) {
                        order0.assign(order.begin(), order.begin() + nl);
                        col0.assign(col.begin(), col.begin() + nl);
                        cstart0 = cstart;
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
                const int sw = move_nodes(g, kf.data(), 1.0 / inv_s, gam, tol, L, serial, col.data(), com.data(), K.data(),
                                          aff.data(), tgt.data(), gv.data(), order, cstart, T, sc);
                st.sweeps += sw;
                ++st.levels;
                const double tm = now();
                const i32 nP = distinct(nl, com.data(), seen, T);
                if (verbose())
                    std::fprintf(stderr, "eca-leiden: it %d level %d: %d vertices, %d colours, %d sweeps, %d communities", it, lvl, nl,
                                 ncol, sw, nP);
                if (nP == nl) {
                    if (verbose()) std::fprintf(stderr, ", %.3fs\n", now() - tl);
                    return true;
                }
                std::copy(com.begin(), com.begin() + nl, P.begin());
                refine(g, kf.data(), inv_s, gam, p.randomness, name(p.seed, (u64)it, (u64)lvl, REFINE), P.data(), K.data(),
                       R.data(), Kr.data(), size.data(), cext.data(), off, mem, comms, T, sc);
                const double tr = now();
                i32 nR = distinct(nl, R.data(), seen, T);
                if (nR == nl) {  // refinement merged nothing: aggregate on P (igraph)
                    std::copy(P.begin(), P.begin() + nl, R.begin());
                    nR = nP;
                }
                aggregate(g, kf.data(), R.data(), P.data(), newid.data(), dst, kf_next, init.data(), ren, off, mem, bidx, bw, T, sc);
#pragma omp parallel for schedule(static) num_threads(team(T)) if (T > 1)
                for (i32 u = 0; u < n; ++u) map[u] = newid[map[u]];
                std::copy(init.begin(), init.begin() + dst.n, com.begin());
                kf.swap(kf_next);
                tol /= p.tolerance_drop;
                if (verbose())
                    std::fprintf(stderr, ", %d parts, %.3fs (colour %.3f, move %.3f, refine %.3f, aggregate %.3f)\n", nR,
                                 now() - tl, tc - tl, tm - tc, tr - tm, now() - tr);
                return false;
            };
            bool done = level(g0, 0, lv[0]);
            for (int lvl = 1, cur = 0; !done && lvl < 100; ++lvl, cur ^= 1) done = level(lv[cur].view(), lvl, lv[cur ^ 1]);
#pragma omp parallel for schedule(static) num_threads(team(T)) if (T > 1)
            for (i32 u = 0; u < n; ++u) q[u] = com[map[u]];
        }
    }
    // labels by community size, largest first; ties by lowest vertex
    std::vector<i64> cnt(n, 0);
    std::vector<i32> first(n, n), ids;
    for (i32 u = 0; u < n; ++u) {
        ++cnt[q[u]];
        first[q[u]] = std::min(first[q[u]], u);
    }
    for (i32 c = 0; c < n; ++c)
        if (cnt[c]) ids.push_back(c);
    std::sort(ids.begin(), ids.end(),
              [&](i32 a, i32 b) { return cnt[a] != cnt[b] ? cnt[a] > cnt[b] : first[a] < first[b]; });
    std::vector<i32> lab(n);
    for (size_t i = 0; i < ids.size(); ++i) lab[ids[i]] = (i32)i;
    for (i32 u = 0; u < n; ++u) out[u] = lab[q[u]];
    st.seconds = now() - t0;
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
    // Each edge above the diagonal looks up its mirror; the rows have no duplicates, so equal counts above and below
    // the diagonal then mean every edge below is one of those mirrors (half the lookups of checking every edge)
    int bad = 0;
    i64 up = 0, lo = 0;
#pragma omp parallel for schedule(dynamic, 1024) num_threads(team(T)) if (T > 1) reduction(max : bad) reduction(+ : up, lo)
    for (i32 u = 0; u < n; ++u)
        for (i64 e = ptr[u]; e < ptr[u + 1]; ++e) {
            const i32 v = idx[e];
            const double x = (double)w[e];
            int b = 0;
            if (v < 0 || v >= n)
                b = 4;
            else if (!std::isfinite(x))
                b = 3;
            else if (x < 0)
                b = 2;
            else if (v < u)
                ++lo;
            else if (v > u) {
                ++up;
                const i32* row = idx + ptr[v];
                const i32* end = idx + ptr[v + 1];
                const i32* f = std::lower_bound(row, end, u);
                if (f == end || *f != u || w[ptr[v] + (f - row)] != w[e]) b = 1;
            }
            bad = std::max(bad, b);
        }
    return bad ? bad : up != lo ? 1 : 0;
}

template int check<float>(i32, const i64*, const i32*, const float*, int);
template int check<double>(i32, const i64*, const i32*, const double*, int);
template Stats leiden<float>(i32, const i64*, const i32*, const float*, const Params&, i32*);
template Stats leiden<double>(i32, const i64*, const i32*, const double*, const Params&, i32*);
template double quality<float>(i32, const i64*, const i32*, const float*, const i32*, double);
template double quality<double>(i32, const i64*, const i32*, const double*, const i32*, double);

}  // namespace el
