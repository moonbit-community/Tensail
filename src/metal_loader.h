#pragma once
#include "metal_api.h"

static const TensailMetalGraphV1 *metal_graph;
static const TensailMetalCompactV1 *metal_compact;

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
    // Older plugins export only synchronous GEMM. Enable graph execution
    // only when the complete, independently versioned table is available.
    typedef const TensailMetalGraphV1 *(*graph_fn)(void);
    graph_fn graph = (graph_fn)dlsym(lib, "tensail_metal_graph_v1");
    if (graph) {
        const TensailMetalGraphV1 *api = graph();
        if (api && api->release && api->buffer && api->download && api->compute &&
            api->matmul && api->submit && api->wait && api->metrics && api->trim)
            metal_graph = api;
        typedef const TensailMetalCompactV1 *(*compact_fn)(void);
        compact_fn features = (compact_fn)dlsym(lib, "tensail_metal_compact_v1");
        if (metal_graph && features) {
            const TensailMetalCompactV1 *p = features();
            if (p && p->buffer16 && p->download16 && p->simd_matrix)
                metal_compact = p;
        }
    }
}
#endif

// MPS can read past the last row or column of a partial tile, including
// when its recommended row pitch is used. Apply the same rule to eager
// and resident GEMM before calling any version of the plugin.
MOONBIT_FFI_EXPORT int32_t tensail_mps_aligned(int32_t m, int32_t n, int32_t k) {
    return (m % 32 == 0 && n % 32 == 0 && k % 32 == 0);
}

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

MOONBIT_FFI_EXPORT int32_t tensail_graph_available(void) {
    return metal_graph != NULL;
}

// Graph calls are gated by tensail_graph_available in MoonBit. The loader
// keeps the plugin resident until process exit, including during finalization.
static void release_metal_ref(void *payload) {
    TensailMetalRef *ref = (TensailMetalRef *)payload;
    if (ref->object) metal_graph->release(ref->object);
}

static TensailMetalRef *metal_ref(void *object) {
    TensailMetalRef *ref = (TensailMetalRef *)moonbit_make_external_object(
        release_metal_ref, sizeof(TensailMetalRef));
    ref->object = object;
    return ref;
}

MOONBIT_FFI_EXPORT int32_t tensail_graph_valid(TensailMetalRef *ref) {
    return ref->object != NULL;
}

MOONBIT_FFI_EXPORT TensailMetalRef *tensail_graph_upload(
    const float *data, int32_t offset, int32_t n) {
    return metal_ref(metal_graph->buffer(n ? data + offset : NULL, n));
}

MOONBIT_FFI_EXPORT TensailMetalRef *tensail_graph_allocate(int32_t n) {
    return metal_ref(metal_graph->buffer(NULL, n));
}

MOONBIT_FFI_EXPORT int32_t tensail_graph_download(TensailMetalRef *ref, float *out) {
    return metal_graph->download(ref->object, out, Moonbit_array_length(out));
}

/* The graph ABI copies 32-bit words by memcpy. Keep the typed integer
   boundary here so no index passes through a numeric float conversion. */
MOONBIT_FFI_EXPORT TensailMetalRef *tensail_graph_upload_indices(
    const int32_t *indices, int32_t count) {
    return metal_ref(metal_graph->buffer(count ? (const float *)indices : NULL, count));
}

MOONBIT_FFI_EXPORT int32_t tensail_graph_download_indices(
    TensailMetalRef *ref, int32_t *out) {
    return metal_graph->download(ref->object, (float *)out, Moonbit_array_length(out));
}

MOONBIT_FFI_EXPORT TensailMetalRef *tensail_graph_compute(
    uint8_t *source, int32_t *bindings, int32_t groups, int32_t threads, uint8_t *error) {
    return metal_ref(metal_graph->compute(
        source, Moonbit_array_length(source), bindings, Moonbit_array_length(bindings),
        groups, threads, (char *)error, Moonbit_array_length(error)));
}

MOONBIT_FFI_EXPORT int32_t tensail_graph_has_compact(void) {
    return metal_compact != NULL;
}

MOONBIT_FFI_EXPORT int32_t tensail_graph_simd_matrix(void) {
    return metal_compact && metal_compact->simd_matrix();
}

MOONBIT_FFI_EXPORT TensailMetalRef *tensail_graph_upload16(
    const uint16_t *data, int32_t offset, int32_t n) {
    return metal_ref(metal_compact->buffer16(n ? data + offset : NULL, n));
}

MOONBIT_FFI_EXPORT int32_t tensail_graph_download16(TensailMetalRef *ref, uint16_t *out) {
    return metal_compact->download16(ref->object, out, Moonbit_array_length(out));
}

MOONBIT_FFI_EXPORT TensailMetalRef *tensail_graph_matmul(
    int32_t a, int32_t b, int32_t c, int32_t m, int32_t n, int32_t k,
    int32_t batches, int32_t ta, int32_t tb) {
    TensailGemm g = {m, n, k, batches, ta, tb};
    return metal_ref(metal_graph->matmul(a, b, c, g));
}

MOONBIT_FFI_EXPORT TensailMetalRef *tensail_graph_submit(
    TensailMetalRef **steps, TensailMetalRef **buffers) {
    return metal_ref(metal_graph->submit(steps, Moonbit_array_length(steps),
        buffers, Moonbit_array_length(buffers)));
}

MOONBIT_FFI_EXPORT int32_t tensail_graph_wait(TensailMetalRef *cmd, uint8_t *error) {
    return metal_graph->wait(cmd->object, (char *)error, Moonbit_array_length(error));
}

MOONBIT_FFI_EXPORT void tensail_graph_metrics(int64_t *out) {
    TensailMetalMetrics s = metal_graph->metrics();
    out[0] = s.allocations;
    out[1] = s.reuses;
    out[2] = s.cached_bytes;
    out[3] = s.uploaded_bytes;
    out[4] = s.downloaded_bytes;
    out[5] = s.submissions;
    out[6] = s.completed;
    out[7] = s.failed;
    out[8] = s.steps;
}

MOONBIT_FFI_EXPORT void tensail_graph_trim(void) {
    if (metal_graph) metal_graph->trim();
}
