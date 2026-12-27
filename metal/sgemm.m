// Optional Apple Metal kernel. Build separately from the portable MoonBit module.
// The calling process owns the library handle for its lifetime.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;

int32_t tensail_metal_available_v1(void) {
    static dispatch_once_t once;
    @autoreleasepool {
        dispatch_once(&once, ^{
            id<MTLDevice> candidate = MTLCreateSystemDefaultDevice();
            if (candidate && MPSSupportsMTLDevice(candidate)) {
                device = candidate;
                queue = [candidate newCommandQueue];
            }
        });
        return queue != nil;
    }
}

// A view may stop at the final logical column of a padded allocation.
// Never copy a full leading dimension beyond that final element.
static void copy_rows(void *dst, size_t dst_pitch, const void *src,
                      size_t src_pitch, size_t rows, size_t width) {
    if (dst_pitch == width && src_pitch == width) {
        memcpy(dst, src, rows * width);
        return;
    }
    for (size_t r = 0; r < rows; ++r)
        memcpy((char *)dst + r * dst_pitch, (const char *)src + r * src_pitch, width);
}

static MPSMatrix *matrix(const float *data, size_t rows, size_t cols, size_t ld) {
    size_t width = cols * sizeof(float);
    size_t pitch = [MPSMatrixDescriptor rowBytesFromColumns:cols
                                                  dataType:MPSDataTypeFloat32];
    if (pitch < width || rows > device.maxBufferLength / pitch) return nil;
    MPSMatrixDescriptor *desc =
        [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols
                                            rowBytes:pitch dataType:MPSDataTypeFloat32];
    id<MTLBuffer> buffer = [device newBufferWithLength:rows * pitch
                                              options:MTLResourceStorageModeShared];
    if (!buffer) return nil;
    if (data) copy_rows(buffer.contents, pitch, data, ld * sizeof(float), rows, width);
    return [[MPSMatrix alloc] initWithBuffer:buffer descriptor:desc];
}

// Synchronous by design. Borrowed inputs never outlive this call. The host
// output is untouched until the GPU reports successful completion.
int32_t tensail_metal_sgemm_v1(
    const float *a, const float *b, float *c, int32_t m, int32_t n, int32_t k,
    int32_t lda, int32_t ldb, int32_t ta, int32_t tb) {
    @autoreleasepool {
        @try {
            MPSMatrix *lhs = matrix(a, ta ? k : m, ta ? m : k, lda);
            MPSMatrix *rhs = matrix(b, tb ? n : k, tb ? k : n, ldb);
            MPSMatrix *out = matrix(NULL, m, n, n);
            if (!lhs || !rhs || !out) return 0;
            MPSMatrixMultiplication *product = [[MPSMatrixMultiplication alloc]
                initWithDevice:device transposeLeft:ta != 0 transposeRight:tb != 0
                resultRows:m resultColumns:n interiorColumns:k alpha:1.0 beta:0.0];
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            if (!product || !cmd) return 0;
            [product encodeToCommandBuffer:cmd leftMatrix:lhs rightMatrix:rhs
                             resultMatrix:out];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return 0;
            size_t width = n * sizeof(float);
            copy_rows(c, width, out.data.contents, out.rowBytes, m, width);
            return 1;
        } @catch (NSException *exception) {
            return 0;
        }
    }
}
