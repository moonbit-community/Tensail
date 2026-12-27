#include <moonbit.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Keep the dependency optional. glibc 2.34 moved dlopen into libc, so users
// on older systems can still link a native program without extra flags.
#if defined(__linux__) && defined(__GLIBC__)
#if __GLIBC_PREREQ(2, 34)
#define TENSAIL_OPENBLAS
#endif
#endif
#if defined(__APPLE__) || defined(TENSAIL_OPENBLAS)
#include <dlfcn.h>
#endif

#include "metal_loader.h"

// LP64 CBLAS uses 32-bit dimensions. Only the MoonBit module initializer
// resolves these pointers, and no MoonBit memory survives a call.
typedef void (*sgemm_fn)(int, int, int, int, int, int, float, const float *,
                         int, const float *, int, float, float *, int);
typedef void (*dgemm_fn)(int, int, int, int, int, int, double, const double *,
                         int, const double *, int, double, double *, int);
static sgemm_fn sgemm;
static dgemm_fn dgemm;

// LAPACK workspaces are column major. Only call entry points with a known
// LP64 C ABI. In particular, do not guess hidden Fortran string lengths.
typedef void (*getrf_fn)(const int *, const int *, double *, const int *,
                         int *, int *);
typedef void (*potrf_fn)(const char *, const int *, double *, const int *, int *);
typedef void (*trsm_fn)(int, int, int, int, int, int, int, double,
                        const double *, int, double *, int);
static getrf_fn getrf;
static potrf_fn potrf;
static trsm_fn trsm;
#ifdef __APPLE__
static void *accelerate;
#endif

MOONBIT_FFI_EXPORT int32_t tensail_init_blas(void) {
#if defined(__APPLE__) || defined(TENSAIL_OPENBLAS)
    const char *mode = getenv("TENSAIL_BLAS");
    if (mode && strcmp(mode, "off") == 0) return 0;
#ifdef __APPLE__
    void *lib = dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate",
                       RTLD_LOCAL | RTLD_LAZY);
    if (!lib) return 0;
    const int backend = 1;
    accelerate = lib;
    init_metal();
    sgemm = (sgemm_fn)dlsym(lib, "cblas_sgemm$NEWLAPACK");
    dgemm = (dgemm_fn)dlsym(lib, "cblas_dgemm$NEWLAPACK");
    if (sgemm && dgemm) {
        getrf = (getrf_fn)dlsym(lib, "dgetrf$NEWLAPACK");
        potrf = (potrf_fn)dlsym(lib, "dpotrf$NEWLAPACK");
        trsm = (trsm_fn)dlsym(lib, "cblas_dtrsm$NEWLAPACK");
        return backend;
    }
#else
    void *lib = dlopen("libopenblas.so.0", RTLD_LOCAL | RTLD_LAZY);
    if (!lib) return 0;
    const int backend = 2;
    typedef const char *(*config_fn)(void);
    config_fn get_config = (config_fn)dlsym(lib, "openblas_get_config");
    const char *config = get_config ? get_config() : NULL;
    if (!config || strstr(config, "USE64BITINT")) {
        dlclose(lib);
        return 0;
    }
#endif
    sgemm = (sgemm_fn)dlsym(lib, "cblas_sgemm");
    dgemm = (dgemm_fn)dlsym(lib, "cblas_dgemm");
    if (sgemm && dgemm) {
        trsm = (trsm_fn)dlsym(lib, "cblas_dtrsm");
#ifdef TENSAIL_OPENBLAS
        getrf = (getrf_fn)dlsym(lib, "dgetrf_");
#endif
        return backend;
    }
#ifdef __APPLE__
    accelerate = NULL;
#endif
    dlclose(lib);
#endif
    return 0;
}

enum { RowMajor = 101, NoTrans = 111, Trans = 112 };

MOONBIT_FFI_EXPORT void tensail_sgemm(
    const float *a, const float *b, float *c, int32_t ao, int32_t bo,
    int32_t co, int32_t m, int32_t n, int32_t k, int32_t lda, int32_t ldb,
    int32_t ta, int32_t tb) {
#ifdef __APPLE__
    if (metal_sgemm && m >= metal_min_dim && n >= metal_min_dim &&
        k >= metal_min_dim && tensail_mps_aligned(m, n, k)) {
        if (metal_sgemm(a + ao, b + bo, c + co, m, n, k, lda, ldb, ta, tb)) {
            atomic_fetch_add(&metal_calls, 1);
            return;
        }
        atomic_fetch_add(&metal_fallbacks, 1);
    }
#endif
    sgemm(RowMajor, ta ? Trans : NoTrans, tb ? Trans : NoTrans, m, n, k,
          1.0f, a + ao, lda, b + bo, ldb, 0.0f, c + co, n);
}

MOONBIT_FFI_EXPORT void tensail_dgemm(
    const double *a, const double *b, double *c, int32_t ao, int32_t bo,
    int32_t co, int32_t m, int32_t n, int32_t k, int32_t lda, int32_t ldb,
    int32_t ta, int32_t tb) {
    dgemm(RowMajor, ta ? Trans : NoTrans, tb ? Trans : NoTrans, m, n, k,
          1.0, a + ao, lda, b + bo, ldb, 0.0, c + co, n);
}

// Only fixed, NUL-terminated vForce names are passed from cpu_native.mbt.
// The library handle owns the symbols for the lifetime of the process.
MOONBIT_FFI_EXPORT void *tensail_vector_symbol(const uint8_t *name) {
#ifdef __APPLE__
    if (accelerate) return dlsym(accelerate, (const char *)name);
#else
    (void)name;
#endif
    return NULL;
}

MOONBIT_FFI_EXPORT int32_t tensail_vector_f32(
    void *symbol, const float *x, float *out, int32_t offset, int32_t n) {
    if (!symbol) return 0;
    typedef void (*unary_fn)(float *, const float *, const int *);
    ((unary_fn)symbol)(out, x + offset, &n);
    return 1;
}

MOONBIT_FFI_EXPORT int32_t tensail_vector_f64(
    void *symbol, const double *x, double *out, int32_t offset, int32_t n) {
    if (!symbol) return 0;
    typedef void (*unary_fn)(double *, const double *, const int *);
    ((unary_fn)symbol)(out, x + offset, &n);
    return 1;
}

// -1 selects the portable kernel. Nonnegative status uses LAPACK's INFO
// convention with 1-based pivot indices. All arrays are borrowed.
MOONBIT_FFI_EXPORT int32_t tensail_getrf(
    double *a, int32_t ao, int32_t n, int32_t *pivots, int32_t po) {
    if (!getrf) return -1;
    int info;
    getrf(&n, &n, a + ao, &n, pivots + po, &info);
    return info;
}

MOONBIT_FFI_EXPORT int32_t tensail_potrf(double *a, int32_t ao, int32_t n) {
    if (!potrf) return -1;
    int info;
    potrf("L", &n, a + ao, &n, &info);
    return info;
}

MOONBIT_FFI_EXPORT int32_t tensail_trsm(
    const double *a, int32_t ao, int32_t n, double *b, int32_t bo,
    int32_t cols, int32_t upper, int32_t transpose, int32_t unit) {
    if (!trsm) return 0;
    enum { ColMajor = 102, Upper = 121, Lower = 122, NonUnit = 131,
           Unit = 132, Left = 141 };
    trsm(ColMajor, Left, upper ? Upper : Lower, transpose ? Trans : NoTrans,
         unit ? Unit : NonUnit, n, cols, 1.0, a + ao, n, b + bo, n);
    return 1;
}

// Only select the native conversion when the target has an IEEE half
// instruction. memcpy keeps the UInt16 backing storage free of type punning.
// MoonBit builds native stubs for size, so use explicit NEON for full spans.
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
typedef __fp16 tensail_half;
#define TENSAIL_NATIVE_HALF
#elif defined(__F16C__) && defined(__FLT16_MANT_DIG__)
typedef _Float16 tensail_half;
#define TENSAIL_NATIVE_HALF
#endif

MOONBIT_FFI_EXPORT int32_t tensail_pack_half(const float *x, uint16_t *y,
                                            int32_t src, int32_t dst, int32_t n) {
#ifdef TENSAIL_NATIVE_HALF
    int32_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (; i <= n - 8; i += 8) {
        float16x4_t lo = vcvt_f16_f32(vld1q_f32(x + src + i));
        float16x8_t v = vcvt_high_f16_f32(lo, vld1q_f32(x + src + i + 4));
        uint16x8_t bits = vreinterpretq_u16_f16(v);
        uint16x8_t abs = vandq_u16(bits, vdupq_n_u16(0x7fff));
        uint16x8_t nan = vorrq_u16(vandq_u16(bits, vdupq_n_u16(0x8000)), vdupq_n_u16(0x7e00));
        vst1q_u16(y + dst + i, vbslq_u16(vcgtq_u16(abs, vdupq_n_u16(0x7c00)), nan, bits));
    }
#endif
    for (; i < n; i++) {
        tensail_half v = (tensail_half)x[src+i];
        uint16_t bits;
        memcpy(&bits, &v, sizeof(bits));
        if ((bits & 0x7fff) > 0x7c00) bits = (bits & 0x8000) | 0x7e00;
        y[dst+i] = bits;
    }
    return 1;
#else
    (void)x; (void)y; (void)src; (void)dst; (void)n;
    return 0;
#endif
}

MOONBIT_FFI_EXPORT int32_t tensail_unpack_half(const uint16_t *x, float *y,
                                              int32_t src, int32_t dst, int32_t n) {
#ifdef TENSAIL_NATIVE_HALF
    int32_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (; i <= n - 8; i += 8) {
        float16x8_t v = vreinterpretq_f16_u16(vld1q_u16(x + src + i));
        vst1q_f32(y + dst + i, vcvt_f32_f16(vget_low_f16(v)));
        vst1q_f32(y + dst + i + 4, vcvt_high_f32_f16(v));
    }
#endif
    for (; i < n; i++) {
        tensail_half v;
        memcpy(&v, x + src+i, sizeof(v));
        y[dst+i] = (float)v;
    }
    return 1;
#else
    (void)x; (void)y; (void)src; (void)dst; (void)n;
    return 0;
#endif
}

MOONBIT_FFI_EXPORT int32_t tensail_round_half(const float *x, float *y,
                                             int32_t src, int32_t n) {
#ifdef TENSAIL_NATIVE_HALF
    int32_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (; i <= n - 4; i += 4)
        vst1q_f32(y + i, vcvt_f32_f16(vcvt_f16_f32(vld1q_f32(x + src + i))));
#endif
    for (; i < n; i++) y[i] = (float)(tensail_half)x[src+i];
    return 1;
#else
    (void)x; (void)y; (void)src; (void)n;
    return 0;
#endif
}
