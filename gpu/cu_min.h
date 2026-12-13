/* Minimal, self-contained CUDA Driver API declarations for pktito's
 * zero-SDK, zero-runtime-dependency CUDA compute backend.
 *
 * Covers only the stable Driver API entry points dynamically resolved at
 * runtime via dlopen("libcuda.so.1") / LoadLibraryExW of System32's
 * nvcuda.dll — no CUDA Toolkit headers or libraries are required at build
 * time or runtime.
 *
 * 64-bit targets only (x86_64 / aarch64), matching gpu/vk_min.h.
 */
#ifndef PK_CU_MIN_H
#define PK_CU_MIN_H

#include <stddef.h>
#include <stdint.h>

#if defined(__LP64__) || defined(_WIN64) || defined(__x86_64__) || defined(__aarch64__)
#define PK_CU_PTR64 1
#else
#error "gpu/cu_min.h requires a 64-bit target; build with CUDA=0 on 32-bit platforms"
#endif

#define PK_CU_API

typedef int      CUresult;
typedef int      CUdevice;
typedef uint64_t CUdeviceptr;

typedef struct CUctx_st       *CUcontext;
typedef struct CUmod_st       *CUmodule;
typedef struct CUfunc_st      *CUfunction;
typedef struct CUstream_st    *CUstream;
typedef struct CUevent_st     *CUevent;
typedef struct CUgraph_st     *CUgraph;
typedef struct CUgraphExec_st *CUgraphExec;
typedef struct CUgraphNode_st *CUgraphNode;

/* CUresult error codes */
enum {
    CUDA_SUCCESS                      = 0,
    CUDA_ERROR_INVALID_VALUE          = 1,
    CUDA_ERROR_OUT_OF_MEMORY          = 2,
    CUDA_ERROR_NOT_INITIALIZED        = 3,
    CUDA_ERROR_DEINITIALIZED          = 4,
    CUDA_ERROR_NO_DEVICE              = 100,
    CUDA_ERROR_INVALID_DEVICE         = 101,
    CUDA_ERROR_INVALID_IMAGE          = 200,
    CUDA_ERROR_INVALID_CONTEXT        = 201,
    CUDA_ERROR_NO_BINARY_FOR_GPU      = 209,
    CUDA_ERROR_ECC_UNCORRECTABLE      = 214,
    CUDA_ERROR_UNSUPPORTED_PTX_VERSION = 222,
    CUDA_ERROR_INVALID_PTX            = 218,
    CUDA_ERROR_NOT_FOUND              = 500,
    CUDA_ERROR_NOT_READY              = 600,
    CUDA_ERROR_ILLEGAL_ADDRESS        = 700,
    CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES = 701,
    CUDA_ERROR_LAUNCH_TIMEOUT         = 702,
    CUDA_ERROR_LAUNCH_FAILED          = 719,
    CUDA_ERROR_UNKNOWN                = 999
};

/* CUdevice_attribute values (stable across CUDA 8..13+) */
enum {
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK             = 1,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK       = 8,
    CU_DEVICE_ATTRIBUTE_WARP_SIZE                         = 10,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT              = 16,
    CU_DEVICE_ATTRIBUTE_INTEGRATED                        = 18,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR          = 75,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR          = 76,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97
};

/* Context / stream / event / host alloc / capture flags */
enum {
    CU_CTX_SCHED_AUTO                   = 0x00,
    CU_CTX_SCHED_SPIN                   = 0x01,
    CU_CTX_SCHED_YIELD                  = 0x02,
    CU_CTX_SCHED_BLOCKING_SYNC          = 0x04,
    CU_STREAM_DEFAULT                   = 0x00,
    CU_STREAM_NON_BLOCKING              = 0x01,
    CU_EVENT_DEFAULT                    = 0x00,
    CU_EVENT_DISABLE_TIMING             = 0x02,
    CU_MEMHOSTALLOC_PORTABLE            = 0x01,
    CU_STREAM_CAPTURE_MODE_GLOBAL       = 0,
    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = 1,
    CU_STREAM_CAPTURE_MODE_RELAXED      = 2
};

/* Function pointer typedefs */
typedef CUresult (PK_CU_API *PFN_cuInit)(unsigned int Flags);
typedef CUresult (PK_CU_API *PFN_cuDriverGetVersion)(int *driverVersion);
typedef CUresult (PK_CU_API *PFN_cuDeviceGetCount)(int *count);
typedef CUresult (PK_CU_API *PFN_cuDeviceGet)(CUdevice *device, int ordinal);
typedef CUresult (PK_CU_API *PFN_cuDeviceGetName)(char *name, int len, CUdevice dev);
typedef CUresult (PK_CU_API *PFN_cuDeviceGetAttribute)(int *pi, int attrib, CUdevice dev);
typedef CUresult (PK_CU_API *PFN_cuDeviceTotalMem_v2)(size_t *bytes, CUdevice dev);

typedef CUresult (PK_CU_API *PFN_cuCtxCreate_v2)(CUcontext *pctx, unsigned int flags, CUdevice dev);
typedef CUresult (PK_CU_API *PFN_cuCtxDestroy_v2)(CUcontext ctx);
typedef CUresult (PK_CU_API *PFN_cuCtxSetCurrent)(CUcontext ctx);
typedef CUresult (PK_CU_API *PFN_cuCtxGetCurrent)(CUcontext *pctx);
typedef CUresult (PK_CU_API *PFN_cuCtxSynchronize)(void);

typedef CUresult (PK_CU_API *PFN_cuMemGetInfo_v2)(size_t *free_bytes, size_t *total_bytes);
typedef CUresult (PK_CU_API *PFN_cuMemAlloc_v2)(CUdeviceptr *dptr, size_t bytesize);
typedef CUresult (PK_CU_API *PFN_cuMemFree_v2)(CUdeviceptr dptr);
typedef CUresult (PK_CU_API *PFN_cuMemAllocHost_v2)(void **pp, size_t bytesize);
typedef CUresult (PK_CU_API *PFN_cuMemFreeHost)(void *p);
typedef CUresult (PK_CU_API *PFN_cuMemcpyHtoD_v2)(CUdeviceptr dst, const void *src, size_t bytes);
typedef CUresult (PK_CU_API *PFN_cuMemcpyDtoH_v2)(void *dst, CUdeviceptr src, size_t bytes);
typedef CUresult (PK_CU_API *PFN_cuMemcpyHtoDAsync_v2)(CUdeviceptr dst, const void *src, size_t bytes, CUstream hStream);
typedef CUresult (PK_CU_API *PFN_cuMemcpyDtoHAsync_v2)(void *dst, CUdeviceptr src, size_t bytes, CUstream hStream);
typedef CUresult (PK_CU_API *PFN_cuMemcpyDtoDAsync_v2)(CUdeviceptr dst, CUdeviceptr src, size_t bytes, CUstream hStream);
typedef CUresult (PK_CU_API *PFN_cuMemsetD8Async)(CUdeviceptr dst, unsigned char uc, size_t N, CUstream hStream);
typedef CUresult (PK_CU_API *PFN_cuMemsetD32Async)(CUdeviceptr dst, unsigned int ui, size_t N, CUstream hStream);

typedef CUresult (PK_CU_API *PFN_cuModuleLoadData)(CUmodule *module, const void *image);
typedef CUresult (PK_CU_API *PFN_cuModuleUnload)(CUmodule hmod);
typedef CUresult (PK_CU_API *PFN_cuModuleGetFunction)(CUfunction *hfunc, CUmodule hmod, const char *name);
typedef CUresult (PK_CU_API *PFN_cuLaunchKernel)(
    CUfunction f,
    unsigned int gridDimX,  unsigned int gridDimY,  unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes,
    CUstream hStream,
    void **kernelParams,
    void **extra);

typedef CUresult (PK_CU_API *PFN_cuStreamCreate)(CUstream *phStream, unsigned int Flags);
typedef CUresult (PK_CU_API *PFN_cuStreamDestroy_v2)(CUstream hStream);
typedef CUresult (PK_CU_API *PFN_cuStreamSynchronize)(CUstream hStream);
typedef CUresult (PK_CU_API *PFN_cuEventCreate)(CUevent *phEvent, unsigned int Flags);
typedef CUresult (PK_CU_API *PFN_cuEventDestroy_v2)(CUevent hEvent);
typedef CUresult (PK_CU_API *PFN_cuEventRecord)(CUevent hEvent, CUstream hStream);
typedef CUresult (PK_CU_API *PFN_cuEventSynchronize)(CUevent hEvent);
typedef CUresult (PK_CU_API *PFN_cuEventQuery)(CUevent hEvent);

/* CUDA Graphs (CUDA 10.0+ driver API) */
typedef CUresult (PK_CU_API *PFN_cuStreamBeginCapture_v2)(CUstream hStream, int mode);
typedef CUresult (PK_CU_API *PFN_cuStreamEndCapture)(CUstream hStream, CUgraph *phGraph);
typedef CUresult (PK_CU_API *PFN_cuGraphInstantiate_v2)(
    CUgraphExec *phGraphExec, CUgraph hGraph, CUgraphNode *phErrorNode, char *logBuffer, size_t bufferSize);
typedef CUresult (PK_CU_API *PFN_cuGraphInstantiateWithFlags)(
    CUgraphExec *phGraphExec, CUgraph hGraph, unsigned long long flags);
typedef CUresult (PK_CU_API *PFN_cuGraphLaunch)(CUgraphExec hGraphExec, CUstream hStream);
typedef CUresult (PK_CU_API *PFN_cuGraphExecDestroy)(CUgraphExec hGraphExec);
typedef CUresult (PK_CU_API *PFN_cuGraphDestroy)(CUgraph hGraph);

#endif /* PK_CU_MIN_H */
