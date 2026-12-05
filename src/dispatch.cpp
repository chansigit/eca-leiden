// Picks the build of leiden.cpp made for this CPU: Zen 4/5, Skylake-SP and Zen 2 have their own builds, other CPUs
// the generic AVX-512 or AVX2 build, or the baseline x86-64 one. Every build gives the same labels in the
// deterministic mode (integer weights, no FMA contraction, no libm decisions). ECA_LEIDEN_ARCH=<name> forces one.
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "eca_leiden.hpp"

namespace el {
#define EL_DECLARE(ns)                                                                                                \
    namespace ns {                                                                                                    \
    template <class W>                                                                                                \
    Stats leiden(i32, const i64*, const i32*, const W*, const Params&, i32*, void*);                                  \
    void* work_new();                                                                                                 \
    void work_free(void*);                                                                                            \
    template <class W>                                                                                                \
    int check(i32, const i64*, const i32*, const W*, int);                                                            \
    template <class W>                                                                                                \
    double quality(i32, const i64*, const i32*, const W*, const i32*, double);                                        \
    }
EL_DECLARE(k_sse2)
EL_DECLARE(k_avx2)
EL_DECLARE(k_znver2)
EL_DECLARE(k_avx512)
EL_DECLARE(k_skx)
EL_DECLARE(k_znver4)

namespace {
struct Variant {
    const char* name;
    Stats (*lf)(i32, const i64*, const i32*, const float*, const Params&, i32*, void*);
    Stats (*ld)(i32, const i64*, const i32*, const double*, const Params&, i32*, void*);
    int (*cf)(i32, const i64*, const i32*, const float*, int);
    int (*cd)(i32, const i64*, const i32*, const double*, int);
    double (*qf)(i32, const i64*, const i32*, const float*, const i32*, double);
    double (*qd)(i32, const i64*, const i32*, const double*, const i32*, double);
    void* (*wnew)();
    void (*wfree)(void*);
};
#define EL_VARIANT(ns, nm)                                                                                            \
    {nm, ns::leiden<float>, ns::leiden<double>, ns::check<float>, ns::check<double>, ns::quality<float>,             \
     ns::quality<double>, ns::work_new, ns::work_free}
const Variant VARIANTS[] = {EL_VARIANT(k_sse2, "sse2"),     EL_VARIANT(k_avx2, "avx2"), EL_VARIANT(k_znver2, "znver2"),
                            EL_VARIANT(k_avx512, "avx512"), EL_VARIANT(k_skx, "skx"),   EL_VARIANT(k_znver4, "znver4")};

const Variant* runnable(const char* name) {
    __builtin_cpu_init();
    for (const auto& v : VARIANTS) {
        if (std::strcmp(v.name, name) != 0) continue;
        bool ok = true;
        if (!std::strcmp(name, "avx2") || !std::strcmp(name, "znver2")) ok = __builtin_cpu_supports("x86-64-v3");
        if (!std::strcmp(name, "avx512") || !std::strcmp(name, "skx")) ok = __builtin_cpu_supports("x86-64-v4");
        if (!std::strcmp(name, "znver4"))
            ok = __builtin_cpu_supports("x86-64-v4") && __builtin_cpu_supports("avx512bf16");
        return ok ? &v : nullptr;
    }
    return nullptr;
}

const Variant* choose() {
    if (const char* env = std::getenv("ECA_LEIDEN_ARCH"); env && *env) {
        const Variant* v = runnable(env);
        if (!v) throw std::runtime_error(std::string("ECA_LEIDEN_ARCH=") + env + ": unknown or not supported by this CPU");
        return v;
    }
    __builtin_cpu_init();
    const char* name = "sse2";
    if (__builtin_cpu_is("znver4") || __builtin_cpu_is("znver5")) name = "znver4";
    else if (__builtin_cpu_is("skylake-avx512")) name = "skx";
    else if (__builtin_cpu_supports("x86-64-v4")) name = "avx512";
    else if (__builtin_cpu_is("znver2")) name = "znver2";
    else if (__builtin_cpu_supports("x86-64-v3")) name = "avx2";
    const Variant* v = runnable(name);
    return v ? v : &VARIANTS[0];
}

std::atomic<const Variant*> current{nullptr};
const Variant* chosen() {
    const Variant* v = current.load(std::memory_order_acquire);
    if (!v) {
        v = choose();
        current.store(v, std::memory_order_release);
    }
    return v;
}
}  // namespace

const char* arch() { return chosen()->name; }
bool use_arch(const char* name) {
    const Variant* v = runnable(name);
    if (v) current.store(v, std::memory_order_release);
    return v != nullptr;
}

// A work area belongs to the build that made it; after a switch of build (use_arch) the next call makes a new one
struct Work {
    const Variant* v = nullptr;
    void* p = nullptr;
};
Work* work_new() { return new Work; }
void work_free(Work* w) {
    if (!w) return;
    if (w->p) w->v->wfree(w->p);
    delete w;
}

template <class W>
Stats leiden(i32 n, const i64* ptr, const i32* idx, const W* w, const Params& p, i32* out, Work* work) {
    const Variant* v = chosen();
    if (work && work->v != v) {
        if (work->p) work->v->wfree(work->p);
        work->p = nullptr;
        work->p = v->wnew();
        work->v = v;
    }
    void* wp = work ? work->p : nullptr;
    if constexpr (std::is_same_v<W, float>) return v->lf(n, ptr, idx, w, p, out, wp);
    else return v->ld(n, ptr, idx, w, p, out, wp);
}
template <class W>
int check(i32 n, const i64* ptr, const i32* idx, const W* w, int threads) {
    if constexpr (std::is_same_v<W, float>) return chosen()->cf(n, ptr, idx, w, threads);
    else return chosen()->cd(n, ptr, idx, w, threads);
}
template <class W>
double quality(i32 n, const i64* ptr, const i32* idx, const W* w, const i32* labels, double resolution) {
    if constexpr (std::is_same_v<W, float>) return chosen()->qf(n, ptr, idx, w, labels, resolution);
    else return chosen()->qd(n, ptr, idx, w, labels, resolution);
}
template Stats leiden<float>(i32, const i64*, const i32*, const float*, const Params&, i32*, Work*);
template Stats leiden<double>(i32, const i64*, const i32*, const double*, const Params&, i32*, Work*);
template int check<float>(i32, const i64*, const i32*, const float*, int);
template int check<double>(i32, const i64*, const i32*, const double*, int);
template double quality<float>(i32, const i64*, const i32*, const float*, const i32*, double);
template double quality<double>(i32, const i64*, const i32*, const double*, const i32*, double);

}  // namespace el
