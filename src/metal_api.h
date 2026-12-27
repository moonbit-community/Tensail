#pragma once
#include <stddef.h>
#include <stdint.h>

// Versioned plugin boundary. A non-null return transfers one retained
// Objective-C object to a MoonBit external object. All arrays are borrowed
// for the duration of the call. A plugin must copy the contents it needs.
typedef struct {
    void *object;
} TensailMetalRef;

typedef struct {
    int32_t rows, columns, inner, batches, transpose_left, transpose_right;
} TensailGemm;

typedef struct {
    int64_t allocations, reuses, cached_bytes;
    int64_t uploaded_bytes, downloaded_bytes;
    int64_t submissions, completed, failed, steps;
} TensailMetalMetrics;

typedef struct {
    void (*release)(void *);
    void *(*buffer)(const float *source, int32_t elements);
    int32_t (*download)(void *, float *out, int32_t elements);
    void *(*compute)(const uint8_t *source, size_t length,
                     const int32_t *bindings, int32_t count,
                     int32_t groups, int32_t threads,
                     char *error, size_t capacity);
    void *(*matmul)(int32_t left, int32_t right, int32_t dest, TensailGemm);
    void *(*submit)(TensailMetalRef *const *steps, int32_t count,
                    TensailMetalRef *const *buffers, int32_t slots);
    int32_t (*wait)(void *command, char *error, size_t capacity);
    TensailMetalMetrics (*metrics)(void);
    void (*trim)(void);
} TensailMetalGraphV1;

const TensailMetalGraphV1 *tensail_metal_graph_v1(void);

// Optional precision extension. Keep the original graph table compatible.
// All sizes count elements; even an odd number of 16-bit values is exact.
typedef struct {
    void *(*buffer16)(const uint16_t *source, int32_t elements);
    int32_t (*download16)(void *, uint16_t *out, int32_t elements);
    void *(*matmul_f16)(int32_t, int32_t, int32_t, TensailGemm);
    int32_t (*simd_matrix)(void);
} TensailMetalPrecisionV1;

const TensailMetalPrecisionV1 *tensail_metal_precision_v1(void);
