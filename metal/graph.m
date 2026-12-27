#import "runtime.h"

// Hold a lease on a pooled buffer until BOTH the user and every command
// referencing it have released it. Retaining the MTLBuffer alone prevents
// destruction but cannot prevent the pool from handing it to a CPU writer.
@interface TensailBuffer : NSObject
@property(nonatomic, strong) id<MTLBuffer> data;
@end

@implementation TensailBuffer
- (void)dealloc {
    tensail_recycle(_data);
}
@end

static void release_object(void *ptr) {
    @autoreleasepool {
        (void)CFBridgingRelease(ptr);
    }
}

static void *copy_buffer(const void *src, NSUInteger bytes) {
    @autoreleasepool {
        @try {
            TensailBuffer *lease = [TensailBuffer new];
            lease.data = tensail_acquire(MAX(bytes, sizeof(float)));
            if (!lease.data) return NULL;
            if (src && bytes) {
                memcpy(lease.data.contents, src, bytes);
                tensail_upload_bytes(bytes);
            }
            return (__bridge_retained void *)lease;
        } @catch (NSException *exception) {
            return NULL;
        }
    }
}

static void *make_buffer(const float *src, int32_t n) {
    return copy_buffer(src, (NSUInteger)n * sizeof(float));
}

static void *make_buffer16(const uint16_t *src, int32_t n) {
    return copy_buffer(src, (NSUInteger)n * sizeof(uint16_t));
}

static int32_t read_buffer(void *ptr, void *out, NSUInteger bytes) {
    @autoreleasepool {
        TensailBuffer *lease = (__bridge TensailBuffer *)ptr;
        if (bytes > lease.data.length) return 0;
        if (bytes) memcpy(out, lease.data.contents, bytes);
        tensail_download_bytes(bytes);
        return 1;
    }
}

static int32_t download(void *ptr, float *out, int32_t n) {
    return read_buffer(ptr, out, (NSUInteger)n * sizeof(float));
}

static int32_t download16(void *ptr, uint16_t *out, int32_t n) {
    return read_buffer(ptr, out, (NSUInteger)n * sizeof(uint16_t));
}

@protocol TensailStep
- (BOOL)encode:(id<MTLCommandBuffer>)cmd buffers:(NSArray<TensailBuffer *> *)slots;
@end

@interface TensailCompute : NSObject<TensailStep>
@property(nonatomic, strong) id<MTLComputePipelineState> pipeline;
@property(nonatomic, strong) NSData *bindings;
@property(nonatomic) NSUInteger groups;
@property(nonatomic) NSUInteger threads;
@end

@implementation TensailCompute
- (BOOL)encode:(id<MTLCommandBuffer>)cmd buffers:(NSArray<TensailBuffer *> *)slots {
    id<MTLComputeCommandEncoder> encoder = [cmd computeCommandEncoder];
    if (!encoder) return NO;
    [encoder setComputePipelineState:_pipeline];
    const int32_t *ids = _bindings.bytes;
    for (NSUInteger i = 0; i < _bindings.length / sizeof(int32_t); ++i)
        [encoder setBuffer:slots[ids[i]].data offset:0 atIndex:i];
    [encoder dispatchThreadgroups:MTLSizeMake(_groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(_threads, 1, 1)];
    [encoder endEncoding];
    return YES;
}
@end

static void report(char *error, size_t capacity, NSString *message) {
    if (message && capacity) snprintf(error, capacity, "%s", message.UTF8String);
}

// A plan retains its pipelines. Share the compiled pipeline across equivalent
// steps and recently built plans, independently of their slot assignments.
static id<MTLComputePipelineState> compile(NSString *source, char *error, size_t capacity) {
    static NSCache<NSString *, id<MTLComputePipelineState>> *cache;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        cache = [NSCache new];
        cache.countLimit = 64;
    });
    id<MTLComputePipelineState> pipeline = [cache objectForKey:source];
    if (pipeline) return pipeline;
    MTLCompileOptions *opts = [MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
    } else
#endif
    {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
    NSError *err = nil;
    id<MTLLibrary> lib = [tensail_device newLibraryWithSource:source options:opts error:&err];
    id<MTLFunction> fn = [lib newFunctionWithName:@"tensail"];
    if (fn) pipeline = [tensail_device newComputePipelineStateWithFunction:fn error:&err];
    if (pipeline) [cache setObject:pipeline forKey:source];
    else report(error, capacity, err.localizedDescription);
    return pipeline;
}

static void *make_compute(const uint8_t *text, size_t len, const int32_t *bindings,
                          int32_t count, int32_t groups, int32_t threads,
                          char *error, size_t capacity) {
    @autoreleasepool {
        @try {
            NSString *source = [[NSString alloc] initWithBytes:text length:len
                                                     encoding:NSUTF8StringEncoding];
            TensailCompute *step = [TensailCompute new];
            step.pipeline = compile(source, error, capacity);
            if (!step.pipeline) return NULL;
            if (threads <= 0 || (NSUInteger)threads > step.pipeline.maxTotalThreadsPerThreadgroup ||
                step.pipeline.staticThreadgroupMemoryLength > tensail_device.maxThreadgroupMemoryLength) {
                report(error, capacity, @"Kernel exceeds device threadgroup limits");
                return NULL;
            }
            step.bindings = [NSData dataWithBytes:bindings length:count * sizeof(int32_t)];
            step.groups = groups;
            step.threads = threads;
            return (__bridge_retained void *)step;
        } @catch (NSException *exception) {
            report(error, capacity, exception.reason);
            return NULL;
        }
    }
}

@interface TensailMatmul : NSObject<TensailStep> {
@public
    MPSMatrixMultiplication *product;
    MPSMatrixDescriptor *a, *b, *c;
    int32_t left, right, dest;
}
@end

@implementation TensailMatmul
- (BOOL)encode:(id<MTLCommandBuffer>)cmd buffers:(NSArray<TensailBuffer *> *)slots {
    MPSMatrix *x = [[MPSMatrix alloc] initWithBuffer:slots[left].data descriptor:a];
    MPSMatrix *y = [[MPSMatrix alloc] initWithBuffer:slots[right].data descriptor:b];
    MPSMatrix *z = [[MPSMatrix alloc] initWithBuffer:slots[dest].data descriptor:c];
    if (!x || !y || !z) return NO;
    [product encodeToCommandBuffer:cmd leftMatrix:x rightMatrix:y resultMatrix:z];
    return YES;
}
@end

static MPSMatrixDescriptor *dense_matrix(NSUInteger rows, NSUInteger cols, NSUInteger n,
                                          MPSDataType type) {
    NSUInteger width = cols * (type == MPSDataTypeFloat16 ? sizeof(uint16_t) : sizeof(float));
    return [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols matrices:n
        rowBytes:width matrixBytes:rows * width dataType:type];
}

static void *matrix_product(int32_t left, int32_t right, int32_t dest, TensailGemm g,
                            MPSDataType input) {
    @autoreleasepool {
        @try {
            TensailMatmul *op = [TensailMatmul new];
            op->left = left;
            op->right = right;
            op->dest = dest;
            NSUInteger m = g.rows, n = g.columns, k = g.inner;
            op->a = dense_matrix(g.transpose_left ? k : m, g.transpose_left ? m : k, g.batches, input);
            op->b = dense_matrix(g.transpose_right ? n : k, g.transpose_right ? k : n, g.batches, input);
            op->c = dense_matrix(m, n, g.batches, MPSDataTypeFloat32);
            op->product = [[MPSMatrixMultiplication alloc]
                initWithDevice:tensail_device transposeLeft:g.transpose_left != 0
                transposeRight:g.transpose_right != 0 resultRows:m resultColumns:n
                interiorColumns:k alpha:1.0 beta:0.0];
            if (!op->a || !op->b || !op->c || !op->product) return NULL;
            op->product.batchSize = g.batches;
            return (__bridge_retained void *)op;
        } @catch (NSException *exception) {
            return NULL;
        }
    }
}

static void *make_matmul(int32_t left, int32_t right, int32_t dest, TensailGemm g) {
    return matrix_product(left, right, dest, g, MPSDataTypeFloat32);
}

static void *make_matmul_f16(int32_t left, int32_t right, int32_t dest, TensailGemm g) {
    return matrix_product(left, right, dest, g, MPSDataTypeFloat16);
}

static void *submit(TensailMetalRef *const *steps, int32_t count,
                    TensailMetalRef *const *buffers, int32_t slots) {
    @autoreleasepool {
        @try {
            id<MTLCommandBuffer> cmd = [tensail_queue commandBuffer];
            if (!cmd) return NULL;
            NSMutableArray<TensailBuffer *> *leases = [NSMutableArray arrayWithCapacity:slots];
            for (int32_t i = 0; i < slots; ++i)
                [leases addObject:(__bridge TensailBuffer *)buffers[i]->object];
            for (int32_t i = 0; i < count; ++i) {
                id<TensailStep> step = (__bridge id<TensailStep>)steps[i]->object;
                if (![step encode:cmd buffers:leases]) return NULL;
            }
            // Only Objective-C objects cross the submission boundary. Release
            // scratch leases on completion even when nobody waits for this job.
            [cmd addCompletedHandler:^(id<MTLCommandBuffer> finished) {
                [leases removeAllObjects];
                tensail_completed(finished.status == MTLCommandBufferStatusCompleted);
            }];
            [cmd commit];
            tensail_submitted(count);
            return (__bridge_retained void *)cmd;
        } @catch (NSException *exception) {
            return NULL;
        }
    }
}

static int32_t wait_for_command(void *ptr, char *error, size_t capacity) {
    @autoreleasepool {
        @try {
            id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)ptr;
            [cmd waitUntilCompleted];
            if (cmd.status == MTLCommandBufferStatusCompleted) return 1;
            report(error, capacity, cmd.error.localizedDescription);
        } @catch (NSException *exception) {
            report(error, capacity, exception.reason);
        }
        return 0;
    }
}

const TensailMetalGraphV1 *tensail_metal_graph_v1(void) {
    static const TensailMetalGraphV1 graph = {
        release_object, make_buffer, download, make_compute, make_matmul,
        submit, wait_for_command, tensail_metrics, tensail_trim
    };
    return &graph;
}

// The one-SIMD-group kernel targets 32-lane Apple GPUs and uses the
// bfloat matrix type introduced in Metal 3.1.
static int32_t simd_matrix(void) {
    if (@available(macOS 14.0, *))
        return [tensail_device supportsFamily:MTLGPUFamilyApple7];
    return 0;
}

const TensailMetalPrecisionV1 *tensail_metal_precision_v1(void) {
    static const TensailMetalPrecisionV1 precision = {
        make_buffer16, download16, make_matmul_f16, simd_matrix,
    };
    return &precision;
}
