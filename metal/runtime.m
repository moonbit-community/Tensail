#import "runtime.h"

id<MTLDevice> tensail_device;
id<MTLCommandQueue> tensail_queue;

int32_t tensail_metal_available_v1(void) {
    static dispatch_once_t once;
    @autoreleasepool {
        dispatch_once(&once, ^{
            id<MTLDevice> candidate = MTLCreateSystemDefaultDevice();
            if (candidate && MPSSupportsMTLDevice(candidate)) {
                tensail_device = candidate;
                tensail_queue = [candidate newCommandQueue];
            }
        });
        return tensail_queue != nil;
    }
}

// Cache only idle resources. The system may discard their contents. A
// published value is either uploaded in full or written by a completed step.
// A training step can use hundreds of small weights, moments and gradients
// long before hitting the byte limit.
enum { MaxIdle = 256, MaxIdleBytes = 256 * 1024 * 1024 };
static id<MTLBuffer> idle[MaxIdle];
static NSUInteger count;
static TensailMetalMetrics stats;

static id<MTLBuffer> remove_idle(NSUInteger index) {
    id<MTLBuffer> buffer = idle[index];
    stats.cached_bytes -= buffer.length;
    --count;
    idle[index] = idle[count];
    idle[count] = nil;
    return buffer;
}

void tensail_trim(void) {
    @autoreleasepool {
        @synchronized(tensail_queue) {
            while (count) remove_idle(count - 1);
        }
    }
}

id<MTLBuffer> tensail_acquire(NSUInteger bytes) {
    if (!bytes || bytes > tensail_device.maxBufferLength) return nil;
    id<MTLBuffer> result = nil;
    @synchronized(tensail_queue) {
        // Limit slack so small outputs cannot keep a large allocation live.
        NSUInteger best = count, limit = bytes + bytes / 4;
        for (NSUInteger i = 0; i < count; ++i) {
            NSUInteger size = idle[i].length;
            if (size >= bytes && size <= limit) {
                best = i;
                limit = size;
                if (size == bytes) break;
            }
        }
        if (best < count) {
            result = remove_idle(best);
            ++stats.reuses;
        }
    }
    if (result) {
        [result setPurgeableState:MTLPurgeableStateNonVolatile];
        return result;
    }
    result = [tensail_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!result) {
        tensail_trim();
        result = [tensail_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    }
    if (result) {
        @synchronized(tensail_queue) { ++stats.allocations; }
    }
    return result;
}

void tensail_recycle(id<MTLBuffer> buffer) {
    NSUInteger bytes = buffer.length;
    if (!bytes || bytes > MaxIdleBytes) return;
    [buffer setPurgeableState:MTLPurgeableStateVolatile];
    @synchronized(tensail_queue) {
        while (count == MaxIdle || (NSUInteger)stats.cached_bytes + bytes > MaxIdleBytes)
            remove_idle(0);
        idle[count++] = buffer;
        stats.cached_bytes += bytes;
    }
}

TensailMetalMetrics tensail_metrics(void) {
    @synchronized(tensail_queue) { return stats; }
}

void tensail_upload_bytes(NSUInteger bytes) {
    @synchronized(tensail_queue) { stats.uploaded_bytes += bytes; }
}

void tensail_download_bytes(NSUInteger bytes) {
    @synchronized(tensail_queue) { stats.downloaded_bytes += bytes; }
}

void tensail_submitted(NSUInteger steps) {
    @synchronized(tensail_queue) {
        ++stats.submissions;
        stats.steps += steps;
    }
}

void tensail_completed(BOOL success) {
    @synchronized(tensail_queue) {
        if (success) ++stats.completed;
        else ++stats.failed;
    }
}
