#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import "../src/metal_api.h"

extern id<MTLDevice> tensail_device;
extern id<MTLCommandQueue> tensail_queue;

id<MTLBuffer> tensail_acquire(NSUInteger bytes);
void tensail_recycle(id<MTLBuffer> buffer);
void tensail_trim(void);
TensailMetalMetrics tensail_metrics(void);
void tensail_upload_bytes(NSUInteger bytes);
void tensail_download_bytes(NSUInteger bytes);
void tensail_submitted(NSUInteger steps);
void tensail_completed(BOOL success);
