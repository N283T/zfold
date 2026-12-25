// Adapted from zprop/src/cuda.zig (N283T/zprop).
//! Self-contained NVIDIA CUDA Driver + NVRTC (+ optional cuBLAS) compute layer
//! loaded via `dlopen` at runtime. Requires no CUDA SDK or `nvcc` at build time
//! and links only libc on GNU Linux. CUDA C++ kernels are compiled to PTX at
//! runtime via NVRTC and cached on disk under `$XDG_CACHE_HOME/zfold` (or
//! `~/.cache/zfold`).

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;

pub const enabled = builtin.os.tag == .linux and builtin.link_libc;

pub const Error = error{
    MetalUnavailable,
    CudaUnavailable,
    ShaderCompileFailed,
    PipelineFailed,
    GpuOutOfMemory,
    GpuCommandFailed,
};

pub const Diag = struct {
    buf: [2048]u8 = undefined,
    len: usize = 0,

    pub fn message(self: *const Diag) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn set(self: *Diag, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(&self.buf, fmt, args) catch self.buf[0..];
        self.len = s.len;
    }
};

pub const Size = extern struct {
    width: usize,
    height: usize = 1,
    depth: usize = 1,
};

const CUresult = c_int;
const CUdevice = c_int;
const CUcontext = *anyopaque;
const CUmodule = *anyopaque;
pub const CUfunction = *anyopaque;
pub const CUstream = *anyopaque;
pub const CUgraph = *anyopaque;
pub const CUgraphExec = *anyopaque;
pub const CUdeviceptr = u64;
const nvrtcProgram = *anyopaque;
const nvrtcResult = c_int;
const cublasHandle_t = *anyopaque;
const cublasStatus_t = c_int;

const CU_SUCCESS: CUresult = 0;
const NVRTC_SUCCESS: nvrtcResult = 0;
const CUBLAS_STATUS_SUCCESS: cublasStatus_t = 0;
const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
const CU_MEMHOSTREGISTER_READ_ONLY: c_uint = 8;
const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 0;
const CU_JIT_ERROR_LOG_BUFFER: c_uint = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_uint = 6;

// Verified against /usr/local/cuda/include/{library_types.h,cublas_api.h}
const CUDA_R_32F: c_int = 0;
const CUDA_R_16BF: c_int = 14;
const CUBLAS_OP_N: c_int = 0;
const CUBLAS_OP_T: c_int = 1;
const CUBLAS_COMPUTE_32F: c_int = 68;
const CUBLAS_GEMM_DEFAULT: c_int = -1;
const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;

const CublasRuntime = struct {
    create: *const fn (*?cublasHandle_t) callconv(.c) cublasStatus_t,
    destroy: *const fn (cublasHandle_t) callconv(.c) cublasStatus_t,
    setStream: *const fn (cublasHandle_t, CUstream) callconv(.c) cublasStatus_t,
    sgemm: *const fn (
        cublasHandle_t,
        c_int, // transa
        c_int, // transb
        c_int, // m
        c_int, // n
        c_int, // k
        *const f32, // alpha
        CUdeviceptr, // A
        c_int, // lda
        CUdeviceptr, // B
        c_int, // ldb
        *const f32, // beta
        CUdeviceptr, // C
        c_int, // ldc
    ) callconv(.c) cublasStatus_t,
    gemmEx: *const fn (
        cublasHandle_t,
        c_int, // transa
        c_int, // transb
        c_int, // m
        c_int, // n
        c_int, // k
        *const anyopaque, // alpha
        CUdeviceptr, // A
        c_int, // Atype
        c_int, // lda
        CUdeviceptr, // B
        c_int, // Btype
        c_int, // ldb
        *const anyopaque, // beta
        CUdeviceptr, // C
        c_int, // Ctype
        c_int, // ldc
        c_int, // computeType
        c_int, // algo
    ) callconv(.c) cublasStatus_t,
    gemmStridedBatchedEx: ?*const fn (
        cublasHandle_t,
        c_int, // transa
        c_int, // transb
        c_int, // m
        c_int, // n
        c_int, // k
        *const anyopaque, // alpha
        CUdeviceptr, // A
        c_int, // Atype
        c_int, // lda
        i64, // strideA
        CUdeviceptr, // B
        c_int, // Btype
        c_int, // ldb
        i64, // strideB
        *const anyopaque, // beta
        CUdeviceptr, // C
        c_int, // Ctype
        c_int, // ldc
        i64, // strideC
        c_int, // batchCount
        c_int, // computeType
        c_int, // algo
    ) callconv(.c) cublasStatus_t,
};

const Runtime = struct {
    // Driver API
    cuInit: *const fn (c_uint) callconv(.c) CUresult,
    cuDeviceGet: *const fn (*CUdevice, c_int) callconv(.c) CUresult,
    cuDeviceGetCount: *const fn (*c_int) callconv(.c) CUresult,
    cuDeviceGetName: *const fn ([*]u8, c_int, CUdevice) callconv(.c) CUresult,
    cuDeviceTotalMem: *const fn (*usize, CUdevice) callconv(.c) CUresult,
    cuDeviceGetAttribute: *const fn (*c_int, c_int, CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRetain: *const fn (*?CUcontext, CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRelease: *const fn (CUdevice) callconv(.c) CUresult,
    cuCtxSetCurrent: *const fn (?CUcontext) callconv(.c) CUresult,
    cuModuleLoadDataEx: *const fn (*?CUmodule, *const anyopaque, c_uint, [*]c_uint, [*]?*anyopaque) callconv(.c) CUresult,
    cuModuleUnload: *const fn (CUmodule) callconv(.c) CUresult,
    cuModuleGetFunction: *const fn (*?CUfunction, CUmodule, [*:0]const u8) callconv(.c) CUresult,
    cuFuncGetAttribute: *const fn (*c_int, c_int, CUfunction) callconv(.c) CUresult,
    cuMemAlloc: *const fn (*CUdeviceptr, usize) callconv(.c) CUresult,
    cuMemFree: *const fn (CUdeviceptr) callconv(.c) CUresult,
    cuMemsetD8Async: *const fn (CUdeviceptr, u8, usize, CUstream) callconv(.c) CUresult,
    cuMemcpyHtoD: *const fn (CUdeviceptr, *const anyopaque, usize) callconv(.c) CUresult,
    cuMemcpyHtoDAsync: *const fn (CUdeviceptr, *const anyopaque, usize, CUstream) callconv(.c) CUresult,
    cuMemcpyDtoH: *const fn (*anyopaque, CUdeviceptr, usize) callconv(.c) CUresult,
    cuMemcpyDtoDAsync: ?*const fn (CUdeviceptr, CUdeviceptr, usize, CUstream) callconv(.c) CUresult,
    cuMemHostRegister: ?*const fn (*anyopaque, usize, c_uint) callconv(.c) CUresult,
    cuMemHostUnregister: ?*const fn (*anyopaque) callconv(.c) CUresult,
    cuStreamCreate: *const fn (*?CUstream, c_uint) callconv(.c) CUresult,
    cuStreamDestroy: *const fn (CUstream) callconv(.c) CUresult,
    cuStreamSynchronize: *const fn (CUstream) callconv(.c) CUresult,
    cuStreamBeginCapture: ?*const fn (CUstream, c_int) callconv(.c) CUresult,
    cuStreamEndCapture: ?*const fn (CUstream, *?CUgraph) callconv(.c) CUresult,
    cuGraphInstantiateWithFlags: ?*const fn (*?CUgraphExec, CUgraph, u64) callconv(.c) CUresult,
    cuGraphLaunch: ?*const fn (CUgraphExec, CUstream) callconv(.c) CUresult,
    cuGraphDestroy: ?*const fn (CUgraph) callconv(.c) CUresult,
    cuGraphExecDestroy: ?*const fn (CUgraphExec) callconv(.c) CUresult,
    cuLaunchKernel: *const fn (CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream, [*]?*anyopaque, ?[*]?*anyopaque) callconv(.c) CUresult,
    cuGetErrorString: *const fn (CUresult, *[*:0]const u8) callconv(.c) CUresult,
    // NVRTC
    nvrtcVersion: ?*const fn (*c_int, *c_int) callconv(.c) nvrtcResult,
    nvrtcCreateProgram: *const fn (*?nvrtcProgram, [*:0]const u8, [*:0]const u8, c_int, ?[*][*:0]const u8, ?[*][*:0]const u8) callconv(.c) nvrtcResult,
    nvrtcDestroyProgram: *const fn (*?nvrtcProgram) callconv(.c) nvrtcResult,
    nvrtcCompileProgram: *const fn (nvrtcProgram, c_int, [*][*:0]const u8) callconv(.c) nvrtcResult,
    nvrtcGetPTXSize: *const fn (nvrtcProgram, *usize) callconv(.c) nvrtcResult,
    nvrtcGetPTX: *const fn (nvrtcProgram, [*]u8) callconv(.c) nvrtcResult,
    nvrtcGetProgramLogSize: *const fn (nvrtcProgram, *usize) callconv(.c) nvrtcResult,
    nvrtcGetProgramLog: *const fn (nvrtcProgram, [*]u8) callconv(.c) nvrtcResult,
    nvrtcGetErrorString: *const fn (nvrtcResult) callconv(.c) [*:0]const u8,
    // Optional cuBLAS
    cublas: ?CublasRuntime,
};

var runtime: ?Runtime = null;
var runtime_once: std.atomic.Value(u8) = .init(0); // 0 not tried, 1 failed, 2 loaded

fn load() ?*const Runtime {
    if (comptime !enabled) return null;
    switch (runtime_once.load(.acquire)) {
        1 => return null,
        2 => return &runtime.?,
        else => {},
    }
    runtime = loadNow();
    runtime_once.store(if (runtime == null) 1 else 2, .release);
    return if (runtime) |*r| r else null;
}

fn dlopenAny(names: []const [:0]const u8) ?*anyopaque {
    for (names) |name| {
        if (std.c.dlopen(name.ptr, .{ .LAZY = true })) |h| return h;
    }
    return null;
}

fn sym(comptime T: type, handle: *anyopaque, name: [:0]const u8) ?T {
    const p = std.c.dlsym(handle, name.ptr) orelse return null;
    return @ptrCast(@alignCast(p));
}

fn loadCublas() ?CublasRuntime {
    const h = dlopenAny(&.{
        "libcublas.so",
        "libcublas.so.13",
        "libcublas.so.12",
        "/usr/local/cuda/lib64/libcublas.so",
        "/usr/local/cuda/lib64/libcublas.so.13",
        "/usr/local/cuda/lib64/libcublas.so.12",
        "/usr/local/cuda/targets/x86_64-linux/lib/libcublas.so",
        "/usr/local/cuda/targets/x86_64-linux/lib/libcublas.so.13",
        "/usr/local/cuda/targets/x86_64-linux/lib/libcublas.so.12",
        "/usr/lib/x86_64-linux-gnu/libcublas.so",
        "/usr/lib/aarch64-linux-gnu/libcublas.so",
    }) orelse return null;
    return .{
        .create = sym(@FieldType(CublasRuntime, "create"), h, "cublasCreate_v2") orelse return null,
        .destroy = sym(@FieldType(CublasRuntime, "destroy"), h, "cublasDestroy_v2") orelse return null,
        .setStream = sym(@FieldType(CublasRuntime, "setStream"), h, "cublasSetStream_v2") orelse return null,
        .sgemm = sym(@FieldType(CublasRuntime, "sgemm"), h, "cublasSgemm_v2") orelse return null,
        .gemmEx = sym(@FieldType(CublasRuntime, "gemmEx"), h, "cublasGemmEx") orelse return null,
        .gemmStridedBatchedEx = sym(@typeInfo(@FieldType(CublasRuntime, "gemmStridedBatchedEx")).optional.child, h, "cublasGemmStridedBatchedEx"),
    };
}

fn loadNow() ?Runtime {
    const cu = dlopenAny(&.{
        "libcuda.so.1",
        "libcuda.so",
        "/usr/lib/wsl/lib/libcuda.so.1",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
    }) orelse return null;
    const nvrtc = dlopenAny(&.{
        "libnvrtc.so",
        "libnvrtc.so.13",
        "libnvrtc.so.12",
        "/usr/local/cuda/lib64/libnvrtc.so",
        "/usr/local/cuda/lib64/libnvrtc.so.13",
        "/usr/local/cuda/lib64/libnvrtc.so.12",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so.13",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so.12",
        "/usr/lib/x86_64-linux-gnu/libnvrtc.so",
        "/usr/lib/aarch64-linux-gnu/libnvrtc.so",
    }) orelse return null;
    // Best-effort global preload of libnvrtc-builtins so NVRTC can resolve it even under non-FHS loaders (e.g. Nix glibc).
    for ([_][:0]const u8{
        "libnvrtc-builtins.so",
        "libnvrtc-builtins.so.13.1",
        "libnvrtc-builtins.so.13",
        "libnvrtc-builtins.so.12",
        "/usr/local/cuda/lib64/libnvrtc-builtins.so",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc-builtins.so",
    }) |bname| {
        if (std.c.dlopen(bname.ptr, .{ .LAZY = true, .GLOBAL = true }) != null) break;
    }
    return .{
        .cuInit = sym(@FieldType(Runtime, "cuInit"), cu, "cuInit") orelse return null,
        .cuDeviceGet = sym(@FieldType(Runtime, "cuDeviceGet"), cu, "cuDeviceGet") orelse return null,
        .cuDeviceGetCount = sym(@FieldType(Runtime, "cuDeviceGetCount"), cu, "cuDeviceGetCount") orelse return null,
        .cuDeviceGetName = sym(@FieldType(Runtime, "cuDeviceGetName"), cu, "cuDeviceGetName") orelse return null,
        .cuDeviceTotalMem = sym(@FieldType(Runtime, "cuDeviceTotalMem"), cu, "cuDeviceTotalMem_v2") orelse return null,
        .cuDeviceGetAttribute = sym(@FieldType(Runtime, "cuDeviceGetAttribute"), cu, "cuDeviceGetAttribute") orelse return null,
        .cuDevicePrimaryCtxRetain = sym(@FieldType(Runtime, "cuDevicePrimaryCtxRetain"), cu, "cuDevicePrimaryCtxRetain") orelse return null,
        .cuDevicePrimaryCtxRelease = sym(@FieldType(Runtime, "cuDevicePrimaryCtxRelease"), cu, "cuDevicePrimaryCtxRelease_v2") orelse return null,
        .cuCtxSetCurrent = sym(@FieldType(Runtime, "cuCtxSetCurrent"), cu, "cuCtxSetCurrent") orelse return null,
        .cuModuleLoadDataEx = sym(@FieldType(Runtime, "cuModuleLoadDataEx"), cu, "cuModuleLoadDataEx") orelse return null,
        .cuModuleUnload = sym(@FieldType(Runtime, "cuModuleUnload"), cu, "cuModuleUnload") orelse return null,
        .cuModuleGetFunction = sym(@FieldType(Runtime, "cuModuleGetFunction"), cu, "cuModuleGetFunction") orelse return null,
        .cuFuncGetAttribute = sym(@FieldType(Runtime, "cuFuncGetAttribute"), cu, "cuFuncGetAttribute") orelse return null,
        .cuMemAlloc = sym(@FieldType(Runtime, "cuMemAlloc"), cu, "cuMemAlloc_v2") orelse return null,
        .cuMemFree = sym(@FieldType(Runtime, "cuMemFree"), cu, "cuMemFree_v2") orelse return null,
        .cuMemsetD8Async = sym(@FieldType(Runtime, "cuMemsetD8Async"), cu, "cuMemsetD8Async") orelse return null,
        .cuMemcpyHtoD = sym(@FieldType(Runtime, "cuMemcpyHtoD"), cu, "cuMemcpyHtoD_v2") orelse return null,
        .cuMemcpyHtoDAsync = sym(@FieldType(Runtime, "cuMemcpyHtoDAsync"), cu, "cuMemcpyHtoDAsync_v2") orelse return null,
        .cuMemcpyDtoH = sym(@FieldType(Runtime, "cuMemcpyDtoH"), cu, "cuMemcpyDtoH_v2") orelse return null,
        .cuMemcpyDtoDAsync = sym(@typeInfo(@FieldType(Runtime, "cuMemcpyDtoDAsync")).optional.child, cu, "cuMemcpyDtoDAsync_v2"),
        .cuMemHostRegister = sym(@typeInfo(@FieldType(Runtime, "cuMemHostRegister")).optional.child, cu, "cuMemHostRegister_v2"),
        .cuMemHostUnregister = sym(@typeInfo(@FieldType(Runtime, "cuMemHostUnregister")).optional.child, cu, "cuMemHostUnregister"),
        .cuStreamCreate = sym(@FieldType(Runtime, "cuStreamCreate"), cu, "cuStreamCreate") orelse return null,
        .cuStreamDestroy = sym(@FieldType(Runtime, "cuStreamDestroy"), cu, "cuStreamDestroy_v2") orelse return null,
        .cuStreamSynchronize = sym(@FieldType(Runtime, "cuStreamSynchronize"), cu, "cuStreamSynchronize") orelse return null,
        .cuStreamBeginCapture = sym(@typeInfo(@FieldType(Runtime, "cuStreamBeginCapture")).optional.child, cu, "cuStreamBeginCapture_v2") orelse
            sym(@typeInfo(@FieldType(Runtime, "cuStreamBeginCapture")).optional.child, cu, "cuStreamBeginCapture"),
        .cuStreamEndCapture = sym(@typeInfo(@FieldType(Runtime, "cuStreamEndCapture")).optional.child, cu, "cuStreamEndCapture"),
        .cuGraphInstantiateWithFlags = sym(@typeInfo(@FieldType(Runtime, "cuGraphInstantiateWithFlags")).optional.child, cu, "cuGraphInstantiateWithFlags"),
        .cuGraphLaunch = sym(@typeInfo(@FieldType(Runtime, "cuGraphLaunch")).optional.child, cu, "cuGraphLaunch"),
        .cuGraphDestroy = sym(@typeInfo(@FieldType(Runtime, "cuGraphDestroy")).optional.child, cu, "cuGraphDestroy"),
        .cuGraphExecDestroy = sym(@typeInfo(@FieldType(Runtime, "cuGraphExecDestroy")).optional.child, cu, "cuGraphExecDestroy"),
        .cuLaunchKernel = sym(@FieldType(Runtime, "cuLaunchKernel"), cu, "cuLaunchKernel") orelse return null,
        .cuGetErrorString = sym(@FieldType(Runtime, "cuGetErrorString"), cu, "cuGetErrorString") orelse return null,
        .nvrtcVersion = sym(*const fn (*c_int, *c_int) callconv(.c) nvrtcResult, nvrtc, "nvrtcVersion"),
        .nvrtcCreateProgram = sym(@FieldType(Runtime, "nvrtcCreateProgram"), nvrtc, "nvrtcCreateProgram") orelse return null,
        .nvrtcDestroyProgram = sym(@FieldType(Runtime, "nvrtcDestroyProgram"), nvrtc, "nvrtcDestroyProgram") orelse return null,
        .nvrtcCompileProgram = sym(@FieldType(Runtime, "nvrtcCompileProgram"), nvrtc, "nvrtcCompileProgram") orelse return null,
        .nvrtcGetPTXSize = sym(@FieldType(Runtime, "nvrtcGetPTXSize"), nvrtc, "nvrtcGetPTXSize") orelse return null,
        .nvrtcGetPTX = sym(@FieldType(Runtime, "nvrtcGetPTX"), nvrtc, "nvrtcGetPTX") orelse return null,
        .nvrtcGetProgramLogSize = sym(@FieldType(Runtime, "nvrtcGetProgramLogSize"), nvrtc, "nvrtcGetProgramLogSize") orelse return null,
        .nvrtcGetProgramLog = sym(@FieldType(Runtime, "nvrtcGetProgramLog"), nvrtc, "nvrtcGetProgramLog") orelse return null,
        .nvrtcGetErrorString = sym(@FieldType(Runtime, "nvrtcGetErrorString"), nvrtc, "nvrtcGetErrorString") orelse return null,
        .cublas = loadCublas(),
    };
}

fn rt() *const Runtime {
    return &runtime.?;
}

fn cuErrText(res: CUresult) []const u8 {
    var s: [*:0]const u8 = "unknown CUDA error";
    _ = rt().cuGetErrorString(res, &s);
    return std.mem.span(s);
}

pub const EncoderState = struct {
    pub const max_args = 24;
    pub const slot_bytes = 128;

    pipe: ?CUfunction = null,
    slots: [max_args][slot_bytes]u8 align(16) = undefined,
    failed: ?Error = null,
    diag: ?*Diag = null,
};

pub const Device = struct {
    gpa: Allocator,
    dev: CUdevice,
    cu_ctx: CUcontext,
    module: CUmodule,
    stream: CUstream,
    cublas_handle: ?cublasHandle_t = null,
    scratch_bf16_ptr: CUdeviceptr = 0,
    scratch_bf16_bytes: usize = 0,
    scratch_bf16_src_id: u64 = 0,
    scratch_bf16_src_ver: u64 = 0,
    scratch_bf16_src_off: usize = 0,
    scratch_bf16_src_n: usize = 0,
    scratch_w_bf16_ptr: CUdeviceptr = 0,
    scratch_w_bf16_bytes: usize = 0,
    scratch_tri_ptr: CUdeviceptr = 0,
    scratch_tri_bytes: usize = 0,
    alloc_bytes: usize = 0,
    name_buf: [128]u8 = undefined,
    name_len: usize = 0,
    sm_count: usize = 1,
    cc_major: c_int = 0,
    cc_minor: c_int = 0,
    max_buffer: usize,
    working_set: usize,
    is_capturing: bool = false,
    enc: EncoderState = .{},

    pub fn open(gpa: Allocator, source: [:0]const u8, diag: *Diag) Error!*Device {
        if (comptime !enabled) {
            diag.set("CUDA requires GNU Linux (x86_64-linux-gnu / aarch64-linux-gnu); this build is {t}-{t}", .{ builtin.cpu.arch, builtin.os.tag });
            return error.CudaUnavailable;
        }
        const r = load() orelse {
            diag.set("cannot load libcuda.so.1 or libnvrtc.so", .{});
            return error.CudaUnavailable;
        };
        var res = r.cuInit(0);
        if (res != CU_SUCCESS) {
            diag.set("cuInit failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        var count: c_int = 0;
        res = r.cuDeviceGetCount(&count);
        if (res != CU_SUCCESS or count <= 0) {
            diag.set("no CUDA device found (cuDeviceGetCount returned {d})", .{count});
            return error.CudaUnavailable;
        }
        var dev: CUdevice = 0;
        res = r.cuDeviceGet(&dev, 0);
        if (res != CU_SUCCESS) {
            diag.set("cuDeviceGet(0) failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        var cu_ctx: ?CUcontext = null;
        res = r.cuDevicePrimaryCtxRetain(&cu_ctx, dev);
        if (res != CU_SUCCESS or cu_ctx == null) {
            diag.set("cuDevicePrimaryCtxRetain failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        errdefer _ = r.cuDevicePrimaryCtxRelease(dev);
        res = r.cuCtxSetCurrent(cu_ctx);
        if (res != CU_SUCCESS) {
            diag.set("cuCtxSetCurrent failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        var total_mem: usize = 0;
        _ = r.cuDeviceTotalMem(&total_mem, dev);
        var sm: c_int = 1;
        _ = r.cuDeviceGetAttribute(&sm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
        var cc_major: c_int = 8;
        var cc_minor: c_int = 0;
        _ = r.cuDeviceGetAttribute(&cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        _ = r.cuDeviceGetAttribute(&cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);

        const ptx = try compilePtx(r, gpa, source, cc_major, cc_minor, diag);
        defer gpa.free(ptx);

        var err_log: [2048]u8 = undefined;
        var opts = [_]c_uint{ CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
        var vals = [_]?*anyopaque{ &err_log, @ptrFromInt(err_log.len) };
        var module: ?CUmodule = null;
        res = r.cuModuleLoadDataEx(&module, ptx.ptr, 2, &opts, &vals);
        if (res != CU_SUCCESS or module == null) {
            const log_len = @min(@intFromPtr(vals[1]), err_log.len);
            const msg = std.mem.sliceTo(err_log[0..log_len], 0);
            diag.set("CUDA PTX load failed ({s}): {s}", .{ cuErrText(res), msg });
            return error.ShaderCompileFailed;
        }
        errdefer _ = r.cuModuleUnload(module.?);

        var stream: ?CUstream = null;
        res = r.cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING);
        if (res != CU_SUCCESS or stream == null) {
            diag.set("cuStreamCreate failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        errdefer _ = r.cuStreamDestroy(stream.?);

        var cb_handle: ?cublasHandle_t = null;
        if (r.cublas) |cb| {
            var h: ?cublasHandle_t = null;
            if (cb.create(&h) == CUBLAS_STATUS_SUCCESS and h != null) {
                if (cb.setStream(h.?, stream.?) == CUBLAS_STATUS_SUCCESS) {
                    cb_handle = h.?;
                } else {
                    _ = cb.destroy(h.?);
                }
            }
        }
        errdefer if (cb_handle) |h| {
            if (r.cublas) |cb| _ = cb.destroy(h);
        };

        const self = gpa.create(Device) catch {
            diag.set("out of memory allocating cuda.Device", .{});
            return error.GpuOutOfMemory;
        };
        const ws = total_mem - total_mem / 16;
        self.* = .{
            .gpa = gpa,
            .dev = dev,
            .cu_ctx = cu_ctx.?,
            .module = module.?,
            .stream = stream.?,
            .cublas_handle = cb_handle,
            .sm_count = @intCast(@max(sm, 1)),
            .cc_major = cc_major,
            .cc_minor = cc_minor,
            .max_buffer = ws,
            .working_set = ws,
        };
        var raw_name: [96]u8 = @splat(0);
        const gpu_name: []const u8 = if (r.cuDeviceGetName(&raw_name, raw_name.len, dev) == CU_SUCCESS)
            std.mem.sliceTo(&raw_name, 0)
        else
            "CUDA GPU";
        const cublas_tag: []const u8 = if (cb_handle != null) "+cuBLAS" else "";
        const label = std.fmt.bufPrint(&self.name_buf, "{s} (CUDA sm_{d}{d}{s})", .{ gpu_name, cc_major, cc_minor, cublas_tag }) catch gpu_name;
        self.name_len = label.len;
        return self;
    }

    pub fn destroy(self: *Device) void {
        if (comptime !enabled) return;
        const r = rt();
        const gpa = self.gpa;
        _ = r.cuStreamSynchronize(self.stream);
        if (self.scratch_bf16_ptr != 0) {
            _ = r.cuMemFree(self.scratch_bf16_ptr);
            self.scratch_bf16_ptr = 0;
            self.scratch_bf16_bytes = 0;
        }
        if (self.scratch_w_bf16_ptr != 0) {
            _ = r.cuMemFree(self.scratch_w_bf16_ptr);
            self.scratch_w_bf16_ptr = 0;
            self.scratch_w_bf16_bytes = 0;
        }
        if (self.scratch_tri_ptr != 0) {
            _ = r.cuMemFree(self.scratch_tri_ptr);
            self.scratch_tri_ptr = 0;
            self.scratch_tri_bytes = 0;
        }
        if (self.cublas_handle) |h| {
            if (r.cublas) |cb| _ = cb.destroy(h);
        }
        _ = r.cuStreamDestroy(self.stream);
        _ = r.cuModuleUnload(self.module);
        _ = r.cuDevicePrimaryCtxRelease(self.dev);
        self.* = undefined;
        gpa.destroy(self);
    }

    pub fn name(self: *const Device) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn hasCublas(self: *const Device) bool {
        if (comptime !enabled) return false;
        return self.cublas_handle != null and rt().cublas != null;
    }

    pub fn hasCublasStridedBatched(self: *const Device) bool {
        if (comptime !enabled) return false;
        const cb = rt().cublas orelse return false;
        return self.cublas_handle != null and cb.gemmStridedBatchedEx != null;
    }

    pub fn invalidateScratchBf16(self: *Device) void {
        self.scratch_bf16_src_id = 0;
        self.scratch_bf16_src_ver = 0;
        self.scratch_bf16_src_off = 0;
        self.scratch_bf16_src_n = 0;
    }

    pub fn pipeline(self: *Device, comptime kernel: [:0]const u8, diag: *Diag) Error!struct { func: CUfunction, max_threads: usize } {
        if (comptime !enabled) return error.CudaUnavailable;
        const r = rt();
        var func: ?CUfunction = null;
        const res = r.cuModuleGetFunction(&func, self.module, kernel.ptr);
        if (res != CU_SUCCESS or func == null) {
            diag.set("CUDA kernel '{s}' not found in module ({s})", .{ kernel, cuErrText(res) });
            return error.PipelineFailed;
        }
        var max_threads: c_int = 1024;
        _ = r.cuFuncGetAttribute(&max_threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, func.?);
        return .{ .func = func.?, .max_threads = @intCast(@max(max_threads, 1)) };
    }

    pub fn allocDevice(self: *Device, len: usize, zeroed: bool, diag: *Diag) Error!CUdeviceptr {
        if (comptime !enabled) return error.CudaUnavailable;
        const r = rt();
        const n = @max(len, 16);
        if (n > self.max_buffer) {
            diag.set("CUDA buffer of {d} bytes exceeds limit ({d} bytes)", .{ n, self.max_buffer });
            return error.GpuOutOfMemory;
        }
        var ptr: CUdeviceptr = 0;
        var res = r.cuMemAlloc(&ptr, n);
        if (res != CU_SUCCESS) {
            diag.set("cuMemAlloc({d} bytes) failed ({d} bytes allocated): {s}", .{ n, self.alloc_bytes, cuErrText(res) });
            return error.GpuOutOfMemory;
        }
        if (zeroed) {
            res = r.cuMemsetD8Async(ptr, 0, n, self.stream);
            if (res != CU_SUCCESS) {
                _ = r.cuMemFree(ptr);
                diag.set("cuMemsetD8Async({d} bytes) failed: {s}", .{ n, cuErrText(res) });
                return error.GpuOutOfMemory;
            }
        }
        self.alloc_bytes += n;
        return ptr;
    }

    pub fn freeDevice(self: *Device, ptr: CUdeviceptr, len: usize) void {
        if (comptime !enabled) return;
        if (ptr == 0) return;
        _ = rt().cuMemFree(ptr);
        self.alloc_bytes -|= @max(len, 16);
    }

    pub fn hasGraphs(self: *const Device) bool {
        _ = self;
        if (comptime !enabled) return false;
        const r = rt();
        return r.cuStreamBeginCapture != null and
            r.cuStreamEndCapture != null and
            r.cuGraphInstantiateWithFlags != null and
            r.cuGraphLaunch != null and
            r.cuGraphDestroy != null and
            r.cuGraphExecDestroy != null;
    }

    pub fn beginCapture(self: *Device, diag: *Diag) Error!void {
        if (comptime !enabled) return error.CudaUnavailable;
        const begin_fn = rt().cuStreamBeginCapture orelse return error.CudaUnavailable;
        self.invalidateScratchBf16();
        const res = begin_fn(self.stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
        if (res != CU_SUCCESS) {
            diag.set("cuStreamBeginCapture failed: {s}", .{cuErrText(res)});
            return error.GpuCommandFailed;
        }
        self.is_capturing = true;
    }

    pub fn endCapture(self: *Device, diag: *Diag) Error!CUgraphExec {
        if (comptime !enabled) return error.CudaUnavailable;
        const r = rt();
        const end_fn = r.cuStreamEndCapture orelse return error.CudaUnavailable;
        const inst_fn = r.cuGraphInstantiateWithFlags orelse return error.CudaUnavailable;
        const destroy_graph_fn = r.cuGraphDestroy orelse return error.CudaUnavailable;
        self.is_capturing = false;
        var graph: ?CUgraph = null;
        const eres = end_fn(self.stream, &graph);
        if (eres != CU_SUCCESS or graph == null) {
            diag.set("cuStreamEndCapture failed: {s}", .{cuErrText(eres)});
            return error.GpuCommandFailed;
        }
        defer _ = destroy_graph_fn(graph.?);
        if (self.enc.failed) |err| {
            self.enc.failed = null;
            return err;
        }
        var exec: ?CUgraphExec = null;
        const ires = inst_fn(&exec, graph.?, 0);
        if (ires != CU_SUCCESS or exec == null) {
            diag.set("cuGraphInstantiateWithFlags failed: {s}", .{cuErrText(ires)});
            return error.GpuCommandFailed;
        }
        self.invalidateScratchBf16();
        return exec.?;
    }

    pub fn launchGraph(self: *Device, exec: CUgraphExec, diag: *Diag) Error!void {
        if (comptime !enabled) return error.CudaUnavailable;
        const launch_fn = rt().cuGraphLaunch orelse return error.CudaUnavailable;
        self.invalidateScratchBf16();
        const res = launch_fn(exec, self.stream);
        if (res != CU_SUCCESS) {
            diag.set("cuGraphLaunch failed: {s}", .{cuErrText(res)});
            return error.GpuCommandFailed;
        }
    }

    pub fn destroyGraph(self: *Device, exec: CUgraphExec) void {
        _ = self;
        if (comptime !enabled) return;
        if (rt().cuGraphExecDestroy) |destroy_fn| {
            _ = destroy_fn(exec);
        }
    }

    pub fn copyDtoDAsync(self: *Device, dst: CUdeviceptr, src: CUdeviceptr, len: usize, diag: *Diag) Error!void {
        if (comptime !enabled) return error.CudaUnavailable;
        if (len == 0) return;
        const f = rt().cuMemcpyDtoDAsync orelse return error.CudaUnavailable;
        const res = f(dst, src, len, self.stream);
        if (res != CU_SUCCESS) {
            diag.set("cuMemcpyDtoDAsync({d} bytes) failed: {s}", .{ len, cuErrText(res) });
            return error.GpuCommandFailed;
        }
    }

    pub fn pinHostMemory(self: *Device, ptr: *anyopaque, len: usize) bool {
        _ = self;
        if (comptime !enabled) return false;
        const f = rt().cuMemHostRegister orelse return false;
        return f(ptr, len, CU_MEMHOSTREGISTER_READ_ONLY) == CU_SUCCESS;
    }

    pub fn unpinHostMemory(self: *Device, ptr: *anyopaque) void {
        _ = self;
        if (comptime !enabled) return;
        if (rt().cuMemHostUnregister) |f| {
            _ = f(ptr);
        }
    }

    pub fn ensureScratchBf16(self: *Device, n_elems: usize, diag: *Diag) Error!CUdeviceptr {
        const need = @max(n_elems * @sizeOf(u16), 16);
        if (need <= self.scratch_bf16_bytes and self.scratch_bf16_ptr != 0) return self.scratch_bf16_ptr;
        if (self.is_capturing) return error.GpuOutOfMemory;
        const alloc_sz = std.mem.alignForward(usize, need, 1024 * 1024);
        if (self.scratch_bf16_ptr != 0) {
            _ = rt().cuStreamSynchronize(self.stream);
            _ = rt().cuMemFree(self.scratch_bf16_ptr);
            self.alloc_bytes -|= self.scratch_bf16_bytes;
            self.scratch_bf16_ptr = 0;
            self.scratch_bf16_bytes = 0;
        }
        const ptr = try self.allocDevice(alloc_sz, false, diag);
        self.scratch_bf16_ptr = ptr;
        self.scratch_bf16_bytes = alloc_sz;
        self.invalidateScratchBf16();
        return ptr;
    }

    pub fn ensureScratchWBf16(self: *Device, n_elems: usize, diag: *Diag) Error!CUdeviceptr {
        const need = @max(n_elems * @sizeOf(u16), 16);
        if (need <= self.scratch_w_bf16_bytes and self.scratch_w_bf16_ptr != 0) return self.scratch_w_bf16_ptr;
        if (self.is_capturing) return error.GpuOutOfMemory;
        const alloc_sz = std.mem.alignForward(usize, need, 1024 * 1024);
        if (self.scratch_w_bf16_ptr != 0) {
            _ = rt().cuStreamSynchronize(self.stream);
            _ = rt().cuMemFree(self.scratch_w_bf16_ptr);
            self.alloc_bytes -|= self.scratch_w_bf16_bytes;
            self.scratch_w_bf16_ptr = 0;
            self.scratch_w_bf16_bytes = 0;
        }
        const ptr = try self.allocDevice(alloc_sz, false, diag);
        self.scratch_w_bf16_ptr = ptr;
        self.scratch_w_bf16_bytes = alloc_sz;
        return ptr;
    }

    pub fn ensureScratchTri(self: *Device, bytes: usize, diag: *Diag) Error!CUdeviceptr {
        const need = @max(bytes, 16);
        if (need <= self.scratch_tri_bytes and self.scratch_tri_ptr != 0) return self.scratch_tri_ptr;
        if (self.is_capturing) return error.GpuOutOfMemory;
        const alloc_sz = std.mem.alignForward(usize, need, 1024 * 1024);
        if (self.scratch_tri_ptr != 0) {
            _ = rt().cuStreamSynchronize(self.stream);
            _ = rt().cuMemFree(self.scratch_tri_ptr);
            self.alloc_bytes -|= self.scratch_tri_bytes;
            self.scratch_tri_ptr = 0;
            self.scratch_tri_bytes = 0;
        }
        const ptr = try self.allocDevice(alloc_sz, false, diag);
        self.scratch_tri_ptr = ptr;
        self.scratch_tri_bytes = alloc_sz;
        return ptr;
    }

    /// Direct synchronous HtoD upload for freshly allocated weight buffers
    /// that have never been touched by `self.stream`.
    pub fn uploadWeightSync(self: *Device, dev_ptr: CUdeviceptr, host_ptr: [*]const u8, len: usize, diag: *Diag) Error!void {
        _ = self;
        if (comptime !enabled) return error.CudaUnavailable;
        if (len == 0) return;
        const res = rt().cuMemcpyHtoD(dev_ptr, host_ptr, len);
        if (res != CU_SUCCESS) {
            diag.set("cuMemcpyHtoD({d} bytes) failed: {s}", .{ len, cuErrText(res) });
            return error.GpuCommandFailed;
        }
    }

    pub fn uploadSync(self: *Device, dev_ptr: CUdeviceptr, host_ptr: [*]const u8, len: usize, diag: *Diag) Error!void {
        if (comptime !enabled) return error.CudaUnavailable;
        if (len == 0) return;
        const r = rt();
        _ = r.cuStreamSynchronize(self.stream);
        const res = r.cuMemcpyHtoD(dev_ptr, host_ptr, len);
        if (res != CU_SUCCESS) {
            diag.set("cuMemcpyHtoD({d} bytes) failed: {s}", .{ len, cuErrText(res) });
            return error.GpuCommandFailed;
        }
    }

    pub fn uploadAsync(self: *Device, dev_ptr: CUdeviceptr, host_ptr: [*]const u8, len: usize, diag: *Diag) Error!void {
        if (comptime !enabled) return error.CudaUnavailable;
        if (len == 0) return;
        const res = rt().cuMemcpyHtoDAsync(dev_ptr, host_ptr, len, self.stream);
        if (res != CU_SUCCESS) {
            diag.set("cuMemcpyHtoDAsync({d} bytes) failed: {s}", .{ len, cuErrText(res) });
            return error.GpuCommandFailed;
        }
    }

    pub fn downloadSync(self: *Device, host_ptr: [*]u8, dev_ptr: CUdeviceptr, len: usize, diag: *Diag) Error!void {
        if (comptime !enabled) return error.CudaUnavailable;
        if (len == 0) return;
        const r = rt();
        const sres = r.cuStreamSynchronize(self.stream);
        if (sres != CU_SUCCESS) {
            diag.set("cuStreamSynchronize before download failed: {s}", .{cuErrText(sres)});
            return error.GpuCommandFailed;
        }
        const res = r.cuMemcpyDtoH(host_ptr, dev_ptr, len);
        if (res != CU_SUCCESS) {
            diag.set("cuMemcpyDtoH({d} bytes) failed: {s}", .{ len, cuErrText(res) });
            return error.GpuCommandFailed;
        }
    }

    pub fn sync(self: *Device, diag: *Diag) Error!void {
        if (comptime !enabled) return error.CudaUnavailable;
        if (self.enc.failed) |err| {
            self.enc.failed = null;
            if (self.enc.diag) |ed| {
                if (ed != diag) {
                    const msg = ed.message();
                    @memcpy(diag.buf[0..msg.len], msg);
                    diag.len = msg.len;
                }
            }
            return err;
        }
        const res = rt().cuStreamSynchronize(self.stream);
        if (res != CU_SUCCESS) {
            diag.set("cuStreamSynchronize failed: {s}", .{cuErrText(res)});
            return error.GpuCommandFailed;
        }
    }

    pub fn launch(self: *Device, func: CUfunction, groups: Size, threads: Size) void {
        if (comptime !enabled) return;
        if (groups.width == 0 or groups.height == 0 or groups.depth == 0) return;
        var ptrs: [EncoderState.max_args]?*anyopaque = undefined;
        for (&ptrs, &self.enc.slots) |*dst, *s| dst.* = s;
        const gy: c_uint = @intCast(@min(groups.height, 65535));
        const gz: c_uint = @intCast(@min(groups.depth, 65535));
        const res = rt().cuLaunchKernel(
            func,
            @intCast(groups.width),
            gy,
            gz,
            @intCast(threads.width),
            @intCast(threads.height),
            @intCast(threads.depth),
            0,
            self.stream,
            &ptrs,
            null,
        );
        if (res != CU_SUCCESS and self.enc.failed == null) {
            if (self.enc.diag) |d| d.set("cuLaunchKernel failed: {s}", .{cuErrText(res)});
            self.enc.failed = error.GpuCommandFailed;
        }
    }

    /// Row-major Y[M, N] = X[M, K] @ W[N, K]^T (+ beta * Y) via cuBLAS SGEMM.
    pub fn gemmSgemm(self: *Device, m: u32, n: u32, k: u32, w_ptr: CUdeviceptr, x_ptr: CUdeviceptr, y_ptr: CUdeviceptr, accumulate: bool) bool {
        if (comptime !enabled) return false;
        const h = self.cublas_handle orelse return false;
        const cb = rt().cublas orelse return false;
        const alpha: f32 = 1.0;
        const beta: f32 = if (accumulate) 1.0 else 0.0;
        const res = cb.sgemm(
            h,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            @intCast(n),
            @intCast(m),
            @intCast(k),
            &alpha,
            w_ptr,
            @intCast(k),
            x_ptr,
            @intCast(k),
            &beta,
            y_ptr,
            @intCast(n),
        );
        return res == CUBLAS_STATUS_SUCCESS;
    }

    /// Row-major C[M, N] = beta * C[M, N] + alpha * A[M, K] @ B[K, N] via cuBLAS SGEMM.
    pub fn gemmSgemmNN(self: *Device, m: u32, n: u32, k: u32, a_ptr: CUdeviceptr, b_ptr: CUdeviceptr, c_ptr: CUdeviceptr, alpha: f32, beta: f32) bool {
        if (comptime !enabled) return false;
        const h = self.cublas_handle orelse return false;
        const cb = rt().cublas orelse return false;
        const res = cb.sgemm(
            h,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            @intCast(n),
            @intCast(m),
            @intCast(k),
            &alpha,
            b_ptr,
            @intCast(n),
            a_ptr,
            @intCast(k),
            &beta,
            c_ptr,
            @intCast(n),
        );
        return res == CUBLAS_STATUS_SUCCESS;
    }

    /// Row-major C[M, N] = beta * C[M, N] + alpha * A[K, M]^T @ B[K, N] via cuBLAS SGEMM.
    pub fn gemmSgemmTN(self: *Device, m: u32, n: u32, k: u32, a_ptr: CUdeviceptr, b_ptr: CUdeviceptr, c_ptr: CUdeviceptr, alpha: f32, beta: f32) bool {
        if (comptime !enabled) return false;
        const h = self.cublas_handle orelse return false;
        const cb = rt().cublas orelse return false;
        const res = cb.sgemm(
            h,
            CUBLAS_OP_N,
            CUBLAS_OP_T,
            @intCast(n),
            @intCast(m),
            @intCast(k),
            &alpha,
            b_ptr,
            @intCast(n),
            a_ptr,
            @intCast(m),
            &beta,
            c_ptr,
            @intCast(n),
        );
        return res == CUBLAS_STATUS_SUCCESS;
    }

    /// Row-major Y_f32[M, N] = X_bf16[M, K] @ W_bf16[N, K]^T (+ beta * Y_f32) via cuBLAS GemmEx (FP32 accum).
    pub fn gemmBf16(self: *Device, m: u32, n: u32, k: u32, w_bf16_ptr: CUdeviceptr, x_bf16_ptr: CUdeviceptr, y_f32_ptr: CUdeviceptr, accumulate: bool) bool {
        if (comptime !enabled) return false;
        const h = self.cublas_handle orelse return false;
        const cb = rt().cublas orelse return false;
        const alpha: f32 = 1.0;
        const beta: f32 = if (accumulate) 1.0 else 0.0;
        var res = cb.gemmEx(
            h,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            @intCast(n),
            @intCast(m),
            @intCast(k),
            &alpha,
            w_bf16_ptr,
            CUDA_R_16BF,
            @intCast(k),
            x_bf16_ptr,
            CUDA_R_16BF,
            @intCast(k),
            &beta,
            y_f32_ptr,
            CUDA_R_32F,
            @intCast(n),
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        );
        if (res != CUBLAS_STATUS_SUCCESS) {
            res = cb.gemmEx(
                h,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                @intCast(n),
                @intCast(m),
                @intCast(k),
                &alpha,
                w_bf16_ptr,
                CUDA_R_16BF,
                @intCast(k),
                x_bf16_ptr,
                CUDA_R_16BF,
                @intCast(k),
                &beta,
                y_f32_ptr,
                CUDA_R_32F,
                @intCast(n),
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT,
            );
        }
        return res == CUBLAS_STATUS_SUCCESS;
    }

    /// Row-major Y_bf16[M, N] = X_bf16[M, K] @ W_bf16[N, K]^T (+ Y_bf16 if accumulate) via cuBLAS GemmEx (FP32 accum, BF16 output).
    pub fn gemmBf16OutBf16(self: *Device, m: u32, n: u32, k: u32, w_bf16_ptr: CUdeviceptr, x_bf16_ptr: CUdeviceptr, y_bf16_ptr: CUdeviceptr, accumulate: bool) bool {
        if (comptime !enabled) return false;
        const h = self.cublas_handle orelse return false;
        const cb = rt().cublas orelse return false;
        const alpha: f32 = 1.0;
        const beta: f32 = if (accumulate) 1.0 else 0.0;
        var res = cb.gemmEx(
            h,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            @intCast(n),
            @intCast(m),
            @intCast(k),
            &alpha,
            w_bf16_ptr,
            CUDA_R_16BF,
            @intCast(k),
            x_bf16_ptr,
            CUDA_R_16BF,
            @intCast(k),
            &beta,
            y_bf16_ptr,
            CUDA_R_16BF,
            @intCast(n),
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        );
        if (res != CUBLAS_STATUS_SUCCESS) {
            res = cb.gemmEx(
                h,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                @intCast(n),
                @intCast(m),
                @intCast(k),
                &alpha,
                w_bf16_ptr,
                CUDA_R_16BF,
                @intCast(k),
                x_bf16_ptr,
                CUDA_R_16BF,
                @intCast(k),
                &beta,
                y_bf16_ptr,
                CUDA_R_16BF,
                @intCast(n),
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT,
            );
        }
        return res == CUBLAS_STATUS_SUCCESS;
    }
    pub fn gemmBf16StridedBatched(
        self: *Device,
        trans_a: bool,
        trans_b: bool,
        m: u32,
        n: u32,
        k: u32,
        a_ptr: CUdeviceptr,
        stride_a: i64,
        b_ptr: CUdeviceptr,
        stride_b: i64,
        c_ptr: CUdeviceptr,
        stride_c: i64,
        batch: u32,
    ) bool {
        if (comptime !enabled) return false;
        const h = self.cublas_handle orelse return false;
        const cb = rt().cublas orelse return false;
        const batched = cb.gemmStridedBatchedEx orelse return false;
        const alpha: f32 = 1.0;
        const beta: f32 = 0.0;
        const ta: c_int = if (trans_a) CUBLAS_OP_T else CUBLAS_OP_N;
        const tb: c_int = if (trans_b) CUBLAS_OP_T else CUBLAS_OP_N;
        const lda: c_int = @intCast(if (trans_a) k else m);
        const ldb: c_int = @intCast(if (trans_b) n else k);
        const ldc: c_int = @intCast(m);
        const res = batched(
            h,
            ta,
            tb,
            @intCast(m),
            @intCast(n),
            @intCast(k),
            &alpha,
            a_ptr,
            CUDA_R_16BF,
            lda,
            stride_a,
            b_ptr,
            CUDA_R_16BF,
            ldb,
            stride_b,
            &beta,
            c_ptr,
            CUDA_R_32F,
            ldc,
            stride_c,
            @intCast(batch),
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        );
        return res == CUBLAS_STATUS_SUCCESS;
    }

    /// Column-major batched C_bf16[m, n] = op(A_bf16) @ op(B_bf16) via cuBLAS GemmStridedBatchedEx (FP32 accum, BF16 out).
    pub fn gemmBf16StridedBatchedOutBf16(
        self: *Device,
        trans_a: bool,
        trans_b: bool,
        m: u32,
        n: u32,
        k: u32,
        a_ptr: CUdeviceptr,
        stride_a: i64,
        b_ptr: CUdeviceptr,
        stride_b: i64,
        c_ptr: CUdeviceptr,
        stride_c: i64,
        batch: u32,
    ) bool {
        if (comptime !enabled) return false;
        const h = self.cublas_handle orelse return false;
        const cb = rt().cublas orelse return false;
        const batched = cb.gemmStridedBatchedEx orelse return false;
        const alpha: f32 = 1.0;
        const beta: f32 = 0.0;
        const ta: c_int = if (trans_a) CUBLAS_OP_T else CUBLAS_OP_N;
        const tb: c_int = if (trans_b) CUBLAS_OP_T else CUBLAS_OP_N;
        const lda: c_int = @intCast(if (trans_a) k else m);
        const ldb: c_int = @intCast(if (trans_b) n else k);
        const ldc: c_int = @intCast(m);
        const res = batched(
            h,
            ta,
            tb,
            @intCast(m),
            @intCast(n),
            @intCast(k),
            &alpha,
            a_ptr,
            CUDA_R_16BF,
            lda,
            stride_a,
            b_ptr,
            CUDA_R_16BF,
            ldb,
            stride_b,
            &beta,
            c_ptr,
            CUDA_R_16BF,
            ldc,
            stride_c,
            @intCast(batch),
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        );
        return res == CUBLAS_STATUS_SUCCESS;
    }

    fn compilePtx(r: *const Runtime, gpa: Allocator, source: [:0]const u8, cc_major: c_int, cc_minor: c_int, diag: *Diag) Error![:0]u8 {
        var nvrtc_maj: c_int = 0;
        var nvrtc_min: c_int = 0;
        if (r.nvrtcVersion) |vf| _ = vf(&nvrtc_maj, &nvrtc_min);
        var cache_dir_buf: [512]u8 = undefined;
        var cache_path_buf: [640]u8 = undefined;
        var cache_dir: ?[:0]const u8 = null;
        var cache_path: ?[:0]const u8 = null;
        if (comptime builtin.link_libc) {
            var hasher = std.hash.Wyhash.init(0);
            hasher.update(source);
            hasher.update(std.mem.asBytes(&cc_major));
            hasher.update(std.mem.asBytes(&cc_minor));
            hasher.update(std.mem.asBytes(&nvrtc_maj));
            hasher.update(std.mem.asBytes(&nvrtc_min));
            const h = hasher.final();
            const dir_slice: ?[]const u8 = blk: {
                if (std.c.getenv("XDG_CACHE_HOME")) |p| {
                    const s = std.mem.span(p);
                    if (s.len > 0) break :blk std.fmt.bufPrint(&cache_dir_buf, "{s}/zfold\x00", .{s}) catch null;
                }
                if (std.c.getenv("HOME")) |p| {
                    const s = std.mem.span(p);
                    if (s.len > 0) break :blk std.fmt.bufPrint(&cache_dir_buf, "{s}/.cache/zfold\x00", .{s}) catch null;
                }
                break :blk null;
            };
            if (dir_slice) |ds| {
                cache_dir = ds[0 .. ds.len - 1 :0];
                if (std.fmt.bufPrint(&cache_path_buf, "{s}/ptx_{x:0>16}_sm{d}{d}.ptx\x00", .{ cache_dir.?, h, cc_major, cc_minor })) |ps| {
                    cache_path = ps[0 .. ps.len - 1 :0];
                    if (readCachedPtx(gpa, cache_path.?)) |cached| return cached;
                } else |_| {}
            }
        }
        var arch_buf: [48]u8 = @splat(0);
        const arch_s = std.fmt.bufPrint(arch_buf[0 .. arch_buf.len - 1], "--gpu-architecture=compute_{d}{d}", .{ cc_major, cc_minor }) catch "--gpu-architecture=compute_80";
        const arch_flag: [*:0]const u8 = @ptrCast(arch_s.ptr);
        const attempts = [_][1][*:0]const u8{
            .{arch_flag},
            .{"--gpu-architecture=compute_80"},
        };
        for (attempts, 0..) |flags, idx| {
            var prog: ?nvrtcProgram = null;
            const cr = r.nvrtcCreateProgram(&prog, source.ptr, "zfold.cu", 0, null, null);
            if (cr != NVRTC_SUCCESS or prog == null) {
                diag.set("nvrtcCreateProgram failed: {s}", .{std.mem.span(r.nvrtcGetErrorString(cr))});
                return error.ShaderCompileFailed;
            }
            defer _ = r.nvrtcDestroyProgram(&prog);
            var flag_ptrs = [_][*:0]const u8{flags[0]};
            const comp = r.nvrtcCompileProgram(prog.?, 1, &flag_ptrs);
            if (comp != NVRTC_SUCCESS) {
                if (idx == 0 and comp == 5) continue; // NVRTC_ERROR_INVALID_OPTION
                var log_sz: usize = 0;
                _ = r.nvrtcGetProgramLogSize(prog.?, &log_sz);
                const log_buf = gpa.alloc(u8, @max(log_sz, 1)) catch {
                    diag.set("CUDA shaders do not compile ({s})", .{std.mem.span(r.nvrtcGetErrorString(comp))});
                    return error.ShaderCompileFailed;
                };
                defer gpa.free(log_buf);
                if (log_sz > 0) _ = r.nvrtcGetProgramLog(prog.?, log_buf.ptr);
                const log_txt = if (log_sz > 0) std.mem.sliceTo(log_buf[0..log_sz], 0) else std.mem.span(r.nvrtcGetErrorString(comp));
                diag.set("CUDA shaders do not compile: {s}", .{log_txt});
                return error.ShaderCompileFailed;
            }
            var ptx_sz: usize = 0;
            if (r.nvrtcGetPTXSize(prog.?, &ptx_sz) != NVRTC_SUCCESS or ptx_sz == 0) {
                diag.set("nvrtcGetPTXSize failed", .{});
                return error.ShaderCompileFailed;
            }
            const ptx = gpa.allocSentinel(u8, ptx_sz - 1, 0) catch {
                diag.set("out of memory allocating PTX buffer", .{});
                return error.GpuOutOfMemory;
            };
            errdefer gpa.free(ptx);
            if (r.nvrtcGetPTX(prog.?, ptx.ptr) != NVRTC_SUCCESS) {
                diag.set("nvrtcGetPTX failed", .{});
                return error.ShaderCompileFailed;
            }
            if (comptime builtin.link_libc) {
                if (cache_dir != null and cache_path != null) writeCachedPtx(cache_dir.?, cache_path.?, ptx);
            }
            return ptx;
        }
        unreachable;
    }

    fn readCachedPtx(gpa: Allocator, path: [:0]const u8) ?[:0]u8 {
        if (comptime !enabled) return null;
        const S = struct {
            extern "c" fn open(p: [*:0]const u8, flags: c_int) c_int;
            extern "c" fn lseek(fd: c_int, offset: isize, whence: c_int) isize;
            extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
            extern "c" fn close(fd: c_int) c_int;
        };
        const fd = S.open(path.ptr, 0);
        if (fd < 0) return null;
        defer _ = S.close(fd);
        const end = S.lseek(fd, 0, 2);
        if (end <= 0 or end > 64 * 1024 * 1024) return null;
        if (S.lseek(fd, 0, 0) != 0) return null;
        const sz: usize = @intCast(end);
        const buf = gpa.allocSentinel(u8, sz, 0) catch return null;
        var off: usize = 0;
        while (off < sz) {
            const n = S.read(fd, buf.ptr + off, sz - off);
            if (n <= 0) {
                gpa.free(buf);
                return null;
            }
            off += @intCast(n);
        }
        return buf;
    }

    fn writeCachedPtx(dir: [:0]const u8, path: [:0]const u8, ptx: [:0]const u8) void {
        if (comptime !enabled) return;
        const S = struct {
            extern "c" fn mkdir(p: [*:0]const u8, mode: c_uint) c_int;
            extern "c" fn open(p: [*:0]const u8, flags: c_int, mode: c_uint) c_int;
            extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
            extern "c" fn close(fd: c_int) c_int;
            extern "c" fn rename(old: [*:0]const u8, new: [*:0]const u8) c_int;
            extern "c" fn unlink(p: [*:0]const u8) c_int;
            extern "c" fn getpid() c_int;
        };
        var parent_buf: [512]u8 = undefined;
        if (std.mem.lastIndexOfScalar(u8, dir, '/')) |slash| if (slash > 0) {
            if (slash < parent_buf.len) {
                @memcpy(parent_buf[0..slash], dir[0..slash]);
                parent_buf[slash] = 0;
                _ = S.mkdir(@ptrCast(&parent_buf), 0o755);
            }
        };
        _ = S.mkdir(dir.ptr, 0o755);
        var tmp_buf: [700]u8 = undefined;
        const tmp_s = std.fmt.bufPrint(&tmp_buf, "{s}.tmp.{d}\x00", .{ path, S.getpid() }) catch return;
        const tmp_z: [:0]const u8 = tmp_s[0 .. tmp_s.len - 1 :0];
        const fd = S.open(tmp_z.ptr, 577, 0o644); // O_WRONLY|O_CREAT|O_TRUNC
        if (fd < 0) return;
        var off: usize = 0;
        var ok = true;
        while (off < ptx.len) {
            const n = S.write(fd, ptx.ptr + off, ptx.len - off);
            if (n <= 0) {
                ok = false;
                break;
            }
            off += @intCast(n);
        }
        _ = S.close(fd);
        if (ok) {
            if (S.rename(tmp_z.ptr, path.ptr) != 0) _ = S.unlink(tmp_z.ptr);
        } else {
            _ = S.unlink(tmp_z.ptr);
        }
    }
};

test "CUDA driver and NVRTC loader smoke test" {
    if (comptime !enabled) return error.SkipZigTest;
    var diag: Diag = .{};
    const dev = Device.open(
        std.testing.allocator,
        "extern \"C\" __global__ void k(float *x) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < 64) x[i] = x[i] * 2.0f + 1.0f; }",
        &diag,
    ) catch |err| {
        if (err == error.CudaUnavailable) return error.SkipZigTest;
        return err;
    };
    defer dev.destroy();

    const p = try dev.pipeline("k", &diag);
    const dptr = try dev.allocDevice(64 * @sizeOf(f32), false, &diag);
    defer dev.freeDevice(dptr, 64 * @sizeOf(f32));

    var host: [64]f32 = undefined;
    for (&host, 0..) |*v, i| v.* = @floatFromInt(i);
    try dev.uploadSync(dptr, @ptrCast(&host), host.len * @sizeOf(f32), &diag);

    dev.enc.diag = &diag;
    dev.enc.failed = null;
    dev.enc.pipe = p.func;
    @memcpy(dev.enc.slots[0][0..@sizeOf(u64)], std.mem.asBytes(&dptr));
    dev.launch(p.func, .{ .width = 2 }, .{ .width = 32 });
    try dev.sync(&diag);

    var out: [64]f32 = undefined;
    try dev.downloadSync(@ptrCast(&out), dptr, out.len * @sizeOf(f32), &diag);
    for (out, 0..) |v, i| {
        try std.testing.expectEqual(@as(f32, @floatFromInt(2 * i + 1)), v);
    }

    // Verify CUDA Graph capture + replay when available
    if (dev.hasGraphs()) {
        try dev.beginCapture(&diag);
        dev.enc.diag = &diag;
        dev.enc.failed = null;
        dev.enc.pipe = p.func;
        @memcpy(dev.enc.slots[0][0..@sizeOf(u64)], std.mem.asBytes(&dptr));
        dev.launch(p.func, .{ .width = 2 }, .{ .width = 32 });
        const exec = try dev.endCapture(&diag);
        defer dev.destroyGraph(exec);

        for (&host, 0..) |*v, i| v.* = @floatFromInt(i + 10);
        try dev.uploadAsync(dptr, @ptrCast(&host), host.len * @sizeOf(f32), &diag);
        try dev.launchGraph(exec, &diag);
        try dev.downloadSync(@ptrCast(&out), dptr, out.len * @sizeOf(f32), &diag);
        for (out, 0..) |v, i| {
            try std.testing.expectEqual(@as(f32, @floatFromInt(2 * (i + 10) + 1)), v);
        }

        // Second replay with different input data
        for (&host, 0..) |*v, i| v.* = @floatFromInt(i + 100);
        try dev.uploadAsync(dptr, @ptrCast(&host), host.len * @sizeOf(f32), &diag);
        try dev.launchGraph(exec, &diag);
        try dev.downloadSync(@ptrCast(&out), dptr, out.len * @sizeOf(f32), &diag);
        for (out, 0..) |v, i| {
            try std.testing.expectEqual(@as(f32, @floatFromInt(2 * (i + 100) + 1)), v);
        }
    }
}
