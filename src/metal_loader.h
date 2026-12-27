#pragma once

#ifdef __APPLE__
#include <stdatomic.h>

typedef int32_t (*metal_sgemm_fn)(
    const float *, const float *, float *, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t);

static metal_sgemm_fn metal_sgemm;
static int metal_min_dim;
static _Atomic int64_t metal_calls, metal_fallbacks;

// Only an explicit, absolute path can opt into loading third-party code.
// Small synchronous GPU calls tend to lose to Accelerate on Apple silicon.
static void init_metal(void) {
    const char *path = getenv("TENSAIL_METAL");
    if (!path || path[0] != '/') return;
    void *lib = dlopen(path, RTLD_LOCAL | RTLD_NOW | RTLD_FIRST);
    if (!lib) return;
    typedef int32_t (*available_fn)(void);
    available_fn available =
        (available_fn)dlsym(lib, "tensail_metal_available_v1");
    metal_sgemm_fn run = (metal_sgemm_fn)dlsym(lib, "tensail_metal_sgemm_v1");
    if (!run || !available || !available()) {
        dlclose(lib);
        return;
    }
    metal_min_dim = 3072;
    const char *limit = getenv("TENSAIL_METAL_MIN_DIM");
    if (limit) {
        char *end;
        long n = strtol(limit, &end, 10);
        if (!*end && n >= 1 && n <= INT32_MAX) metal_min_dim = (int)n;
    }
    metal_sgemm = run;
}
#endif

MOONBIT_FFI_EXPORT int32_t tensail_metal_threshold(void) {
#ifdef __APPLE__
    return metal_min_dim;
#else
    return 0;
#endif
}

MOONBIT_FFI_EXPORT int64_t tensail_metal_count(int32_t fallback) {
#ifdef __APPLE__
    return fallback ? atomic_load(&metal_fallbacks) : atomic_load(&metal_calls);
#else
    (void)fallback;
    return 0;
#endif
}
