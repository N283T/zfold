//! High-level Metal GPU compute engine for zfold.
//!
//! Compiles `shaders/ops.metal` once, caches compute pipelines, and exposes
//! ergonomic dispatch helpers for GEMM (F32 & BF16 weights), LayerNorm,
//! RMSNorm, AdaLN modulation, SwiGLU, 1D/ND RoPE, global & block-local SDPA,
//! Fourier encoding, gather, and token pooling.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
pub const metal = @import("metal.zig");
const cpu_ops = @import("cpu_ops.zig");
const st = @import("safetensors.zig");

pub const shader_source: [:0]const u8 = @embedFile("shaders/ops.metal");
pub const mpp_shader_source: [:0]const u8 = @embedFile("shaders/mpp_gemm.metal");
pub const cuda_shader_source: [:0]const u8 =
    @embedFile("shaders/cuda_common.cu") ++ "\n" ++
    @embedFile("shaders/cuda_flash.cu") ++ "\n" ++
    @embedFile("shaders/cuda_pairtrack.cu") ++ "\n" ++
    @embedFile("shaders/cuda_gemm.cu") ++ "\n" ++
    @embedFile("shaders/cuda_core.cu") ++ "\n" ++
    @embedFile("shaders/cuda_models.cu");

pub const GemmParams = extern struct { M: u32, N: u32, K: u32, has_bias: u32 };
pub const GemmAlphaParams = extern struct { M: u32, N: u32, K: u32, flags: u32, alpha: f32, beta: f32 };
pub const SdpaTrainParams = extern struct { L: u32, H: u32, D: u32, n_queries: u32, n_keys: u32, scale: f32 };
pub const RmsNormBwdParams = extern struct { rows: u32, dim: u32, eps: f32, flags: u32 };
pub const ModBwdParams = extern struct { rows: u32, dim: u32, eps: f32, scale_off: u32, dx_accum: u32 };
pub const ScatterRangeParams = extern struct { n_tokens: u32, dim: u32 };
pub const GemmQParams = extern struct { M: u32, N: u32, K: u32, has_bias: u32, n_groups: u32 };
pub const ConvNParams = extern struct { n: u32 };
pub const DequantParams = extern struct { N: u32, K: u32, n_groups: u32 };
pub const TriLayoutParams = extern struct { T: u32, C: u32, c_off: u32, c_chunk: u32 };
pub const TriPgParams = extern struct { T: u32, C: u32, c_off: u32, c_chunk: u32, has_mask: u32 };
pub const TriLnParams = extern struct { T: u32, C: u32, eps: f32, flags: u32 };
pub const TriMulBatchedParams = extern struct { T: u32, outgoing: u32 };
pub const TriAttnV3Params = extern struct { T: u32, H: u32, D: u32, bias_stride: u32, scale_log2e: f32, starting: u32, has_mask: u32 };
pub const TriGateGemmParams = extern struct { M: u32, C: u32, K: u32, has_mask: u32 };
pub const DualAccumLnParams = extern struct { M: u32, K: u32, eps: f32, flags: u32 };
pub const AccumLnParams = extern struct { M: u32, K: u32, eps: f32, flags: u32 };
pub const PairBiasBf16Params = extern struct { T: u32, C: u32, H: u32, stride: u32, swap: u32 };
pub const SdpaPbgV3Params = extern struct { T: u32, H: u32, D: u32, bias_stride: u32, scale_log2e: f32, has_q_bias: u32 };
pub const AdalnApplyParams = extern struct { rows: u32, dim: u32, eps: f32 };
pub const BiasSigSplitParams = extern struct { T: u32, n_blocks: u32, dim: u32 };
pub const ConfPairReduceParams = extern struct { T: u32, d0: f32 };
pub const NormParams = extern struct { rows: u32, dim: u32, eps: f32, flags: u32 };
pub const ModParams = extern struct { rows: u32, dim: u32, eps: f32, shift_off: u32, scale_off: u32 };
pub const SplitParams = extern struct { rows: u32, half_dim: u32 };
pub const GateParams = extern struct { rows: u32, dim: u32, gate_off: u32 };
pub const ScaleAddParams = extern struct { n: u32, alpha: f32 };
pub const ClipParams = extern struct { n: u32, limit: f32 };
pub const Rope1DParams = extern struct { L: u32, H: u32, D: u32 };
pub const RopeNDParams = extern struct { L: u32, H: u32, D: u32, qkv_stride: u32, qkv_off: u32 };
pub const SplitQkvParams = extern struct { L: u32, C: u32 };
pub const SdpaParams = extern struct {
    L: u32,
    H_q: u32,
    H_kv: u32,
    D: u32,
    scale: f32,
    mask_mode: u32,
    n_queries: u32,
    n_keys: u32,
};
pub const GatherParams = extern struct { n_out: u32, dim: u32 };
pub const PoolParams = extern struct { n_tokens: u32, max_atoms: u32, dim: u32 };
pub const FourierParams = extern struct { N: u32, in_dim: u32, num_freqs: u32, out_stride: u32, out_off: u32 };
pub const CopyColsParams = extern struct { rows: u32, cols: u32, src_stride: u32, src_off: u32, dst_stride: u32, dst_off: u32 };
pub const PairOuterParams = extern struct { T: u32, C: u32, mode: u32, dist_stride: u32 };
pub const TriMulParams = extern struct { T: u32, C: u32, outgoing: u32 };
pub const PairSymParams = extern struct { T: u32, C: u32 };
pub const PlddtProjParams = extern struct { N: u32, D: u32, n_bins: u32, max_slots: u32 };
pub const TriAttnParams = extern struct { T: u32, H: u32, D: u32, scale: f32, starting: u32, has_mask: u32 };
pub const PairSoftmaxParams = extern struct { T: u32, H: u32 };
pub const MsaPwaParams = extern struct { S: u32, T: u32, H: u32, D: u32 };
pub const OpmParams = extern struct { S: u32, T: u32, C: u32 };
pub const SdpaBiasGatedParams = extern struct { T: u32, H: u32, D: u32, scale: f32, bias_stride: u32, bias_off: u32 };
pub const AtomPairInitParams = extern struct { N_pad: u32, atom_z: u32 };
pub const AtomPairAddParams = extern struct { N_pad: u32, T: u32, atom_z: u32, has_z: u32 };
pub const AtomWindowSdpaParams = extern struct { N_pad: u32, H: u32, D: u32, scale: f32, bias_stride: u32, bias_off: u32 };
pub const BroadcastAddParams = extern struct { rows: u32, dim: u32, period: u32 };
pub const AdaLnMappedParams = extern struct { rows: u32, dim: u32, cond_stride: u32, alpha_off: u32, beta_off: u32, use_map: u32, eps: f32 };
pub const GatedAddMappedParams = extern struct { rows: u32, dim: u32, cond_stride: u32, gamma_off: u32, use_map: u32 };
pub const GatherColsParams = extern struct { rows: u32, cols: u32, dst_stride: u32, dst_off: u32, use_mask: u32 };
pub const Af2MsaAttnParams = extern struct { S: u32, L: u32, H: u32, D: u32, scale: f32 };
pub const Af2ColMeanParams = extern struct { S: u32, L: u32, C: u32 };
pub const Af2OpmParams = extern struct { S: u32, L: u32, C: u32 };
pub const Af2DivAddParams = extern struct { L: u32, C: u32 };
pub const Af2PtsGlobalParams = extern struct { L: u32, H: u32, P: u32, stride: u32, off: u32, is_multimer: u32 };
pub const Af2IpaAttnParams = extern struct {
    L: u32,
    H: u32,
    Cs: u32,
    Pq: u32,
    q_stride: u32,
    q_head_stride: u32,
    k_stride: u32,
    k_off: u32,
    k_head_stride: u32,
    q_scale: f32,
};
pub const Af2IpaOutParams = extern struct {
    L: u32,
    H: u32,
    Cs: u32,
    Pv: u32,
    Cz: u32,
    v_stride: u32,
    v_off: u32,
    v_head_stride: u32,
};
pub const Af2RigidUpdateParams = extern struct { L: u32 };
pub const Ef2PairJoinParams = extern struct { T: u32, C: u32 };
pub const Ef2RmsModParams = extern struct { rows: u32, dim: u32, mod_stride: u32, shift_off: u32, scale_off: u32, eps: f32 };
pub const Ef2SwaPrepParams = extern struct { A: u32, H: u32, D: u32, eps: f32, round_bf16: u32 };
pub const Ef2SwaAttnParams = extern struct { A: u32, H: u32, D: u32, hw: u32, scale: f32 };
pub const Ef2RowPoolParams = extern struct { T: u32, C: u32 };
pub const Ef2PlddtAtomParams = extern struct { A: u32, D: u32, n_bins: u32 };
pub const ChaiAtomPairInitParams = extern struct { N_pad: u32, T: u32, atom_z: u32, has_z: u32 };
pub const ChaiAdalnParams = extern struct { rows: u32, dim: u32, eps: f32 };
pub const ChaiOpmParams = extern struct { S: u32, T: u32 };
pub const ChaiPairTransParams = extern struct { T: u32, C: u32 };
pub const ChaiAddConstParams = extern struct { n: u32, val: f32 };
pub const ChaiMaskRowsParams = extern struct { rows: u32, dim: u32 };
pub const Af3AtomPairInitParams = extern struct { N_pad: u32, N_real: u32, atom_z: u32 };
pub const Af3AtomPairAddParams = extern struct { N_pad: u32, N_real: u32, T: u32, atom_z: u32, has_z: u32 };
pub const Af3AtomWindowSdpaParams = extern struct { N_pad: u32, N_real: u32, H: u32, D: u32, scale: f32, bias_stride: u32, bias_off: u32 };

pub const SdpaMaskMode = enum(u32) {
    none = 0,
    u8_matrix = 1,
    seq_within = 2,
    seq_causal = 3,
    f32_bias = 4,
};

pub const DeviceMode = enum {
    auto,
    metal,
    cuda,
    cpu,
};

pub const QuantMode = enum {
    none,
    q8,
    q4,
};

pub const WeightKind = enum(u8) {
    f32,
    bf16,
    q8, // buf: [N, K] i8, scales: [N, n_groups] f32 (n_groups = 1 per-row or (K+31)/32 for G=32)
    q4, // buf: [N, K/2] u8, scales: [N, n_groups, 2] f16 (half2(scale, bias) for G=32)
};

pub const WeightBuf = struct {
    buf: metal.Buffer,
    scales: ?metal.Buffer = null,
    kind: WeightKind = .f32,
    n_groups: u32 = 0,

    pub fn deinit(self: WeightBuf) void {
        self.buf.deinit();
        if (self.scales) |s| s.deinit();
    }
};

pub const Fp8Weight = struct {
    buf: metal.Buffer,
    alpha: metal.Buffer,

    pub fn deinit(self: Fp8Weight) void {
        self.buf.deinit();
        self.alpha.deinit();
    }
};

pub const Linear = struct {
    w: WeightBuf,
    b: ?metal.Buffer = null,
    in_dim: u32,
    out_dim: u32,

    pub fn deinit(self: Linear) void {
        self.w.deinit();
        if (self.b) |bias| bias.deinit();
    }
};

pub const MetalScratch = struct {
    x_bf16: ?metal.Buffer = null,
    x_bf16_cap: usize = 0,
    w_bf16: ?metal.Buffer = null,
    w_bf16_cap: usize = 0,
    tri_buf: ?metal.Buffer = null,
    tri_buf_cap: usize = 0,
    /// Retired buffers retained until `Engine.deinit()` so `commandBufferWithUnretainedReferences`
    /// never sees a freed `MTLBuffer` if scratch grows mid-command-buffer.
    retired: std.ArrayListUnmanaged(metal.Buffer) = .empty,

    fn ensureBuf(self: *MetalScratch, dev: *metal.Device, slot: *?metal.Buffer, cap: *usize, needed: usize) ?metal.Buffer {
        const prev_cap = cap.*;
        if (slot.*) |b| {
            if (prev_cap >= needed) return b;
            self.retired.append(std.heap.smp_allocator, b) catch return null;
            slot.* = null;
            cap.* = 0;
        }
        const grown = if (prev_cap == 0) needed else @max(needed, prev_cap * 2);
        const alloc_sz = std.mem.alignForward(usize, @max(grown, 64 * 1024), 4096);
        var d: metal.Diag = .{};
        const b = dev.bufferUninit(alloc_sz, &d) catch return null;
        slot.* = b;
        cap.* = alloc_sz;
        return b;
    }

    pub fn deinit(self: *MetalScratch) void {
        if (self.x_bf16) |b| b.deinit();
        if (self.w_bf16) |b| b.deinit();
        if (self.tri_buf) |b| b.deinit();
        for (self.retired.items) |b| b.deinit();
        self.retired.deinit(std.heap.smp_allocator);
        self.* = .{};
    }
};

pub const CacheHeader = extern struct {
    magic: [8]u8 = "ZFWCH001".*,
    version: u32 = 1,
    flags: u32 = 0, // bit0=bf16, bit1=use_mpp, bits2..3=quant_mode
    src_size: u64 = 0,
    src_mtime_lo: u64 = 0,
    src_mtime_hi: u64 = 0,
    entry_count: u64 = 0,
    table_off: u64 = 0,
    payload_end: u64 = 0,
    pad: [192]u8 = @splat(0),
};

pub const CacheEntry = extern struct {
    tag_hash: u64,
    byte_off: u64,
    byte_len: u64,
    scales_off: u64,
    scales_len: u64,
    kind: u32,
    n_groups: u32,
};

const MappedArena = struct {
    buf: metal.Buffer,
    mapped: []align(std.heap.page_size_min) u8,

    fn deinit(self: MappedArena) void {
        self.buf.deinit();
        if (comptime builtin.os.tag != .windows) std.posix.munmap(self.mapped);
    }
};

const WeightCacheState = struct {
    mode: enum { record, replay },
    cache_path: []u8,
    tmp_path: []u8,
    flags: u32,
    src_size: u64,
    src_mtime_lo: u64,
    src_mtime_hi: u64,
    // Record state
    file: ?std.Io.File = null,
    write_off: u64 = 256,
    entries: std.ArrayListUnmanaged(CacheEntry) = .empty,
    record_failed: bool = false,
    // Replay state
    arena_buf: ?metal.Buffer = null,
    replay_entries: []const CacheEntry = &.{},
    cursor: usize = 0,
    replay_failed: bool = false,

    fn deinit(self: *WeightCacheState) void {
        if (self.file) |f| {
            var threaded: std.Io.Threaded = .init_single_threaded;
            f.close(threaded.io());
            self.file = null;
        }
        self.entries.deinit(std.heap.smp_allocator);
        std.heap.smp_allocator.free(self.cache_path);
        std.heap.smp_allocator.free(self.tmp_path);
        std.heap.smp_allocator.destroy(self);
    }
};

fn wcacheHash(prefix: []const u8, name: []const u8, a: u64, b: u64) u64 {
    var h: u64 = 14695981039346656037;
    for (prefix) |c| {
        h ^= c;
        h *%= 1099511628211;
    }
    h ^= 0xff;
    h *%= 1099511628211;
    for (name) |c| {
        h ^= c;
        h *%= 1099511628211;
    }
    for (std.mem.asBytes(&a)) |c| {
        h ^= c;
        h *%= 1099511628211;
    }
    for (std.mem.asBytes(&b)) |c| {
        h ^= c;
        h *%= 1099511628211;
    }
    return h;
}

const wcache_c = struct {
    extern "c" fn rename(old: [*:0]const u8, new: [*:0]const u8) c_int;
    extern "c" fn unlink(path: [*:0]const u8) c_int;
};

fn wcacheUnlink(path: []const u8) void {
    var zbuf: [4096]u8 = undefined;
    if (path.len >= zbuf.len) return;
    @memcpy(zbuf[0..path.len], path);
    zbuf[path.len] = 0;
    _ = wcache_c.unlink(@ptrCast(&zbuf));
}

fn wcacheRename(old_path: []const u8, new_path: []const u8) bool {
    var obuf: [4096]u8 = undefined;
    var nbuf: [4096]u8 = undefined;
    if (old_path.len >= obuf.len or new_path.len >= nbuf.len) return false;
    @memcpy(obuf[0..old_path.len], old_path);
    obuf[old_path.len] = 0;
    @memcpy(nbuf[0..new_path.len], new_path);
    nbuf[new_path.len] = 0;
    return wcache_c.rename(@ptrCast(&obuf), @ptrCast(&nbuf)) == 0;
}

pub const WeightCacheStatus = enum {
    none,
    hit,
    built,
    skipped,
};

pub const WeightCacheFileInfo = struct {
    valid_header: bool = false,
    version: u32 = 0,
    flags: u32 = 0,
    entry_count: u64 = 0,
    src_size: u64 = 0,
    src_mtime_lo: u64 = 0,
    src_mtime_hi: u64 = 0,
    file_size: u64 = 0,
};

pub fn inspectWeightCacheFile(io: std.Io, path: []const u8) !WeightCacheFileInfo {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const stat = try file.stat(io);
    const fsize: u64 = @intCast(stat.size);
    var info: WeightCacheFileInfo = .{ .file_size = fsize };
    if (fsize < @sizeOf(CacheHeader)) return info;
    var hdr_bytes: [@sizeOf(CacheHeader)]u8 = undefined;
    const n_read = try file.readPositionalAll(io, &hdr_bytes, 0);
    if (n_read < @sizeOf(CacheHeader)) return info;
    const hdr: *const CacheHeader = @ptrCast(@alignCast(&hdr_bytes));
    if (!std.mem.eql(u8, &hdr.magic, "ZFWCH001") or hdr.version != 1) return info;
    const table_bytes = std.math.mul(u64, hdr.entry_count, @sizeOf(CacheEntry)) catch return info;
    const table_end = std.math.add(u64, hdr.table_off, table_bytes) catch return info;
    if (hdr.table_off < @sizeOf(CacheHeader) or (hdr.table_off % 8) != 0 or hdr.payload_end > hdr.table_off or table_end + 65536 > fsize) {
        return info;
    }
    info.valid_header = true;
    info.version = hdr.version;
    info.flags = hdr.flags;
    info.entry_count = hdr.entry_count;
    info.src_size = hdr.src_size;
    info.src_mtime_lo = hdr.src_mtime_lo;
    info.src_mtime_hi = hdr.src_mtime_hi;
    return info;
}

pub const Engine = struct {
    dev: metal.Device,
    diag: metal.Diag = .{},
    dummy: metal.Buffer,
    use_cpu: bool = false,
    cpu_pool: ?*cpu_ops.Pool = null,
    quant_mode: QuantMode = .none,
    bf16_mode: bool = false,
    weight_bytes: usize = 0,
    has_mpp: bool = false,
    mpp_lib: ?metal.Id = null,
    metal_scratch: ?*MetalScratch = null,
    disable_mpp: bool = false,
    disable_fp8: bool = false,
    tri_attn_bm64: bool = false,
    disable_weight_cache: bool = false,
    rebuild_weight_cache: bool = false,
    weight_cache_dir: ?[]const u8 = null,
    last_wcache_status: WeightCacheStatus = .none,
    weight_cache_arenas: std.ArrayListUnmanaged(MappedArena) = .empty,
    wcache: ?*WeightCacheState = null,

    // Cached compute pipelines (unused / null in CPU mode)
    p_gemm_f32_nt: metal.Pipeline = .{},
    p_gemm_bf16_nt: metal.Pipeline = .{},
    p_gemm_f32_nt_small: metal.Pipeline = .{},
    p_gemm_f32_nn: metal.Pipeline = .{},
    p_gemm_f32_nn_small: metal.Pipeline = .{},
    p_gemm_f32_tn: metal.Pipeline = .{},
    p_gemm_f32_tn_small: metal.Pipeline = .{},
    p_sdpa_train_fwd: metal.Pipeline = .{},
    p_sdpa_train_bwd_q: metal.Pipeline = .{},
    p_sdpa_train_bwd_kv: metal.Pipeline = .{},
    p_rms_norm_bwd_dx: metal.Pipeline = .{},
    p_rope_nd_bwd: metal.Pipeline = .{},
    p_pack_dqkv: metal.Pipeline = .{},
    p_silu_mul_bwd: metal.Pipeline = .{},
    p_gated_add_bwd_mul: metal.Pipeline = .{},
    p_modulate_ln_bwd_dx: metal.Pipeline = .{},
    p_layer_norm_bwd_dx: metal.Pipeline = .{},
    p_scatter_add_by_range: metal.Pipeline = .{},
    p_gemm_bf16_nt_small: metal.Pipeline = .{},
    p_gemm_q8_nt: metal.Pipeline = .{},
    p_gemm_q8_nt_small: metal.Pipeline = .{},
    p_gemm_q4_nt: metal.Pipeline = .{},
    p_gemm_q4_nt_small: metal.Pipeline = .{},
    p_layer_norm: metal.Pipeline = .{},
    p_rms_norm: metal.Pipeline = .{},
    p_modulate_ln: metal.Pipeline = .{},
    p_silu_inplace: metal.Pipeline = .{},
    p_silu_mul: metal.Pipeline = .{},
    p_swiglu_split: metal.Pipeline = .{},
    p_gated_add: metal.Pipeline = .{},
    p_add_scaled: metal.Pipeline = .{},
    p_clip_inplace: metal.Pipeline = .{},
    p_rope_1d: metal.Pipeline = .{},
    p_rope_nd: metal.Pipeline = .{},
    p_split_qkv: metal.Pipeline = .{},
    p_sdpa: metal.Pipeline = .{},
    p_gather_rows: metal.Pipeline = .{},
    p_pool_tokens: metal.Pipeline = .{},
    p_fourier_encode: metal.Pipeline = .{},
    p_copy_cols: metal.Pipeline = .{},
    p_sigmoid_mul: metal.Pipeline = .{},
    p_sigmoid_mul_add: metal.Pipeline = .{},
    p_relu_inplace: metal.Pipeline = .{},
    p_pair_outer_sum: metal.Pipeline = .{},
    p_tri_mul_contract: metal.Pipeline = .{},
    p_pair_sym_add: metal.Pipeline = .{},
    p_plddt_project: metal.Pipeline = .{},
    p_tri_mul_packed: metal.Pipeline = .{},
    p_tri_attn: metal.Pipeline = .{},
    p_pair_softmax_j: metal.Pipeline = .{},
    p_msa_pair_avg: metal.Pipeline = .{},
    p_outer_product_mean: metal.Pipeline = .{},
    p_sigmoid_fma: metal.Pipeline = .{},
    p_swiglu_boltz_mul: metal.Pipeline = .{},
    p_sdpa_pair_bias_gated: metal.Pipeline = .{},
    p_atom_pair_init: metal.Pipeline = .{},
    p_atom_pair_add: metal.Pipeline = .{},
    p_atom_window_sdpa: metal.Pipeline = .{},
    p_pair_outer_ops: metal.Pipeline = .{},
    p_add_broadcast_rows: metal.Pipeline = .{},
    p_gather_add_masked: metal.Pipeline = .{},
    p_adaln_zero_mapped: metal.Pipeline = .{},
    p_gated_add_mapped: metal.Pipeline = .{},
    p_gather_cols_masked: metal.Pipeline = .{},
    p_af2_msa_row_attn: metal.Pipeline = .{},
    p_af2_msa_col_attn: metal.Pipeline = .{},
    p_af2_masked_col_mean: metal.Pipeline = .{},
    p_af2_global_col_sdpa: metal.Pipeline = .{},
    p_af2_opm_raw: metal.Pipeline = .{},
    p_af2_div_add_pair: metal.Pipeline = .{},
    p_af2_pts_global: metal.Pipeline = .{},
    p_af2_ipa_attn: metal.Pipeline = .{},
    p_af2_ipa_out: metal.Pipeline = .{},
    p_af2_rigid_update: metal.Pipeline = .{},
    p_gelu_inplace: metal.Pipeline = .{},
    p_ef2_pair_join: metal.Pipeline = .{},
    p_ef2_rms_modulate: metal.Pipeline = .{},
    p_ef2_swa_qk_norm_rope: metal.Pipeline = .{},
    p_ef2_swa_attn: metal.Pipeline = .{},
    p_ef2_row_attn_pool: metal.Pipeline = .{},
    p_ef2_plddt_atom: metal.Pipeline = .{},
    p_px2_atom_pair_init: metal.Pipeline = .{},
    p_chai_atom_pair_init: metal.Pipeline = .{},
    p_chai_adaln_raw: metal.Pipeline = .{},
    p_chai_atom_window_sdpa: metal.Pipeline = .{},
    p_chai_opm_8head: metal.Pipeline = .{},
    p_chai_pair_transpose: metal.Pipeline = .{},
    p_chai_add_const: metal.Pipeline = .{},
    p_chai_mask_rows: metal.Pipeline = .{},
    p_af3_atom_pair_init: metal.Pipeline = .{},
    p_af3_atom_pair_add: metal.Pipeline = .{},
    p_af3_atom_window_sdpa: metal.Pipeline = .{},
    p_add_bias_rows: metal.Pipeline = .{},
    p_f32_to_bf16_vec: metal.Pipeline = .{},
    p_bf16_to_f32_vec: metal.Pipeline = .{},
    p_cuda_f32_to_f16_vec: metal.Pipeline = .{},
    p_cuda_f16_to_f32_vec: metal.Pipeline = .{},
    p_cuda_gemm_bf16_accum_f16_c128: metal.Pipeline = .{},
    p_dequant_q8_to_bf16: metal.Pipeline = .{},
    p_dequant_q4_to_bf16: metal.Pipeline = .{},
    p_tri_packed_to_ch_bf16: metal.Pipeline = .{},
    p_tri_split_to_ch_bf16: metal.Pipeline = .{},
    p_tri_ch_f32_to_row: metal.Pipeline = .{},
    p_layer_norm_vec: metal.Pipeline = .{},
    p_rms_norm_vec: metal.Pipeline = .{},
    p_modulate_ln_vec: metal.Pipeline = .{},
    p_cuda_adaln_presig_f32: metal.Pipeline = .{},
    p_cuda_adaln_apply_f32: metal.Pipeline = .{},
    p_cuda_gated_add_f32: metal.Pipeline = .{},
    p_cuda_bias_sigmoid_split_f32: metal.Pipeline = .{},
    p_cuda_ln_f32_to_bf16: metal.Pipeline = .{},
    p_cuda_pair_bias_bf16: metal.Pipeline = .{},
    p_cuda_fused_pair_transition_bf16_c128: metal.Pipeline = .{},
    p_cuda_fused_tri_mul_in_bf16_c128: metal.Pipeline = .{},
    p_cuda_fused_tri_mul_out_bf16_c128: metal.Pipeline = .{},
    p_cuda_tri_attn_qkvg_bf16_d32: metal.Pipeline = .{},
    p_cuda_tri_attn_qkvg_bf16_d64: metal.Pipeline = .{},
    p_cuda_bf16_to_e4m3_tensor: metal.Pipeline = .{},
    p_cuda_fused_pair_transition_fp8_hybrid_c128: metal.Pipeline = .{},
    p_cuda_fused_tri_mul_in_fp8_c128: metal.Pipeline = .{},
    p_cuda_fused_tri_mul_out_e4m3t2_bf16_c128: metal.Pipeline = .{},
    p_cuda_fused_tri_mul_out_bf16_o16_c128: metal.Pipeline = .{},
    p_cuda_fused_tri_mul_out_e4m3t2_o16_c128: metal.Pipeline = .{},
    p_cuda_fused_tri_mul_out_bf16_o16_zbf16_c128: metal.Pipeline = .{},
    p_cuda_fused_tri_mul_out_e4m3t2_o16_zbf16_c128: metal.Pipeline = .{},
    p_cuda_fused_pair_transition_bf16_zbf16_c128: metal.Pipeline = .{},
    p_cuda_fused_pair_transition_fp8_hybrid_zbf16_c128: metal.Pipeline = .{},
    p_cuda_fused_tri_mul_in_bf16_zbf16_c128: metal.Pipeline = .{},
    p_cuda_fused_tri_mul_in_fp8_zbf16_c128: metal.Pipeline = .{},
    p_cuda_fused_grid_in_bf16_c128_h4d32: metal.Pipeline = .{},
    p_cuda_fused_grid_in_bf16_zbf16_c128_h4d32: metal.Pipeline = .{},
    p_cuda_fused_pair_bias_c128_h16: metal.Pipeline = .{},
    p_cuda_fused_pair_bias_zbf16_c128_h16: metal.Pipeline = .{},
    p_cuda_tri_attn_head_bf16_d32: metal.Pipeline = .{},
    // Metal FlashAttention-2 & MPP conversion / TriMul layout helpers
    p_sdpa_flash_d32: metal.Pipeline = .{},
    p_sdpa_flash_d64: metal.Pipeline = .{},
    p_sdpa_flash_d128: metal.Pipeline = .{},
    p_metal_f32_to_bf16: metal.Pipeline = .{},
    p_metal_dequant_q8_to_bf16: metal.Pipeline = .{},
    p_metal_dequant_q4_to_bf16: metal.Pipeline = .{},
    p_metal_tri_split_to_ch_bf16: metal.Pipeline = .{},
    p_metal_tri_packed_to_ch_bf16: metal.Pipeline = .{},
    p_metal_tri_split_to_ch_f32: metal.Pipeline = .{},
    p_metal_tri_packed_to_ch_f32: metal.Pipeline = .{},
    p_metal_tri_ch_f32_to_row: metal.Pipeline = .{},
    p_layer_norm_f32_to_bf16: metal.Pipeline = .{},
    p_swiglu_split_bf16: metal.Pipeline = .{},
    p_metal_tri_pg_sigmoid_to_ch_bf16: metal.Pipeline = .{},
    p_metal_tri_ch_ln_to_bf16: metal.Pipeline = .{},
    p_sigmoid_mul_add_bf16: metal.Pipeline = .{},
    p_metal_pair_bias_bf16: metal.Pipeline = .{},
    p_metal_tri_ch_bf16_ln_to_bf16: metal.Pipeline = .{},
    p_metal_f32_to_f16: metal.Pipeline = .{},
    p_metal_f16_to_f32: metal.Pipeline = .{},
    p_layer_norm_f16_to_bf16: metal.Pipeline = .{},
    p_metal_adaln_apply_bf16: metal.Pipeline = .{},
    p_metal_adaln_presig_bf16: metal.Pipeline = .{},
    p_metal_bias_sigmoid_split: metal.Pipeline = .{},
    p_boltz2_conf_pair_reduce: metal.Pipeline = .{},
    // Metal 4 TensorOps MPP pipelines (optional; null on older GPUs / CUDA / CPU)
    p_mpp_gemm_f32_nt: metal.Pipeline = .{},
    p_mpp_gemm_f32_64x64_nt: metal.Pipeline = .{},
    p_mpp_gemm_bf16_nt: metal.Pipeline = .{},
    p_mpp_gemm_bf16_64x64_nt: metal.Pipeline = .{},
    p_mpp_gemm_bf16_x16_nt: metal.Pipeline = .{},
    p_mpp_gemm_bf16_64x64_x16_nt: metal.Pipeline = .{},
    p_mpp_gemm_bf16_x16_y16_nt: metal.Pipeline = .{},
    p_mpp_gemm_bf16_64x64_x16_y16_nt: metal.Pipeline = .{},
    p_mpp_gemm_bf16_64x128_x16_y16_nt: metal.Pipeline = .{},
    p_mpp_gemm_bf16_32x256_x16_y16_nt: metal.Pipeline = .{},
    p_mpp_tri_mul_batched_bf16_64x64: metal.Pipeline = .{},
    p_mpp_tri_mul_batched_bf16_64x32: metal.Pipeline = .{},
    p_mpp_tri_mul_batched_f32_64x32: metal.Pipeline = .{},
    p_mpp_tri_mul_batched_bf16_y16_64x128: metal.Pipeline = .{},
    p_mpp_tri_mul_batched_bf16_y16_64x64: metal.Pipeline = .{},
    p_mpp_sdpa_flash_bf16_d64: metal.Pipeline = .{},
    p_mpp_sdpa_flash_bf16_d128: metal.Pipeline = .{},
    p_mpp_gemm_bf16_64x128_x16_nt: metal.Pipeline = .{},
    p_mpp_gemm_f32_64x128_nt: metal.Pipeline = .{},
    p_mpp_tri_attn_bf16_d32: metal.Pipeline = .{},
    p_mpp_tri_attn_bf16_d64: metal.Pipeline = .{},
    p_mpp_tri_attn_qkvg_bf16_d32: metal.Pipeline = .{},
    p_mpp_tri_attn_qkvg_bf16_d32_bm64: metal.Pipeline = .{},
    p_mpp_tri_attn_qkvg_bf16_d64: metal.Pipeline = .{},
    p_mpp_tri_attn_v3_bf16_d32_16x64_nt: metal.Pipeline = .{},
    p_mpp_tri_attn_v3_bf16_d32_16x64_m: metal.Pipeline = .{},
    p_mpp_tri_attn_v3_bf16_d32_32x32_nt: metal.Pipeline = .{},
    p_mpp_tri_attn_v3_bf16_d32_32x32_m: metal.Pipeline = .{},
    p_mpp_tri_attn_v3_bf16_d64_16x64_nt: metal.Pipeline = .{},
    p_mpp_tri_attn_v3_bf16_d64_16x64_m: metal.Pipeline = .{},
    p_mpp_gemm_swiglu_bf16_32x256: metal.Pipeline = .{},
    p_mpp_gemm_swiglu_bf16_64x128: metal.Pipeline = .{},
    p_mpp_gemm_tri_gate_bf16_64x128: metal.Pipeline = .{},
    p_mpp_gemm_tri_dual_add_bf16_64x128: metal.Pipeline = .{},
    p_mpp_gemm_bf16_64x128_x16_accum_ln_nt: metal.Pipeline = .{},
    p_mpp_gemm_tri_dual_add_bf16_halfz_64x128: metal.Pipeline = .{},
    p_mpp_gemm_bf16_64x128_x16_accum_ln_halfz_nt: metal.Pipeline = .{},
    p_mpp_sdpa_pbg_v3_bf16_d48: metal.Pipeline = .{},
    p_mpp_gemm_bf16_32x64_x16_y16_nt: metal.Pipeline = .{},
    p_mpp_gemm_bf16_32x128_x16_y16_nt: metal.Pipeline = .{},
    p_mpp_gemm_bf16_mul_inplace_y16_32x128: metal.Pipeline = .{},
    p_mpp_gemm_bf16_mul_inplace_y16_64x128: metal.Pipeline = .{},
    p_mpp_gemm_bf16_gated_add_32x64: metal.Pipeline = .{},
    p_mpp_gemm_bf16_gated_add_64x128: metal.Pipeline = .{},
    p_mpp_sdpa_pair_bias_gated_bf16_d32: metal.Pipeline = .{},
    p_mpp_sdpa_pair_bias_gated_bf16_d64: metal.Pipeline = .{},

    pub fn init() !Engine {
        return initWithOptions(.auto, 0);
    }

    fn initGpuDevice(dev_in: metal.Device, diag: metal.Diag) !Engine {
        var dev = dev_in;
        errdefer dev.deinit();
        var d = diag;

        const dummy = try dev.buffer(64, &d);
        errdefer dummy.deinit();
        dummy.freezeWeight();

        const is_cuda = dev.isCuda();
        const is_metal = !is_cuda;
        var mpp_lib: ?metal.Id = null;
        var mpp_diag: metal.Diag = .{};
        var p_mpp_gemm_f32_nt: metal.Pipeline = .{};
        var p_mpp_gemm_f32_64x64_nt: metal.Pipeline = .{};
        var p_mpp_gemm_bf16_nt: metal.Pipeline = .{};
        var p_mpp_gemm_bf16_64x64_nt: metal.Pipeline = .{};
        var p_mpp_gemm_bf16_x16_nt: metal.Pipeline = .{};
        var p_mpp_gemm_bf16_64x64_x16_nt: metal.Pipeline = .{};
        var p_mpp_tri_mul_batched_bf16_64x64: metal.Pipeline = .{};
        var p_mpp_tri_mul_batched_bf16_64x32: metal.Pipeline = .{};
        var p_mpp_tri_mul_batched_f32_64x32: metal.Pipeline = .{};
        var p_mpp_sdpa_flash_bf16_d64: metal.Pipeline = .{};
        var p_mpp_sdpa_flash_bf16_d128: metal.Pipeline = .{};
        var p_mpp_gemm_bf16_64x128_x16_nt: metal.Pipeline = .{};
        var p_mpp_gemm_f32_64x128_nt: metal.Pipeline = .{};
        var p_mpp_tri_attn_bf16_d32: metal.Pipeline = .{};
        var p_mpp_tri_attn_bf16_d64: metal.Pipeline = .{};
        var p_mpp_gemm_bf16_x16_y16_nt: metal.Pipeline = .{};
        var p_mpp_gemm_bf16_64x64_x16_y16_nt: metal.Pipeline = .{};
        var p_mpp_gemm_bf16_64x128_x16_y16_nt: metal.Pipeline = .{};
        var p_mpp_tri_attn_qkvg_bf16_d32: metal.Pipeline = .{};
        var p_mpp_tri_attn_qkvg_bf16_d32_bm64: metal.Pipeline = .{};
        var p_mpp_tri_attn_qkvg_bf16_d64: metal.Pipeline = .{};
        var p_mpp_gemm_bf16_32x256_x16_y16_nt: metal.Pipeline = .{};
        var p_mpp_tri_mul_batched_bf16_y16_64x128: metal.Pipeline = .{};
        var p_mpp_tri_mul_batched_bf16_y16_64x64: metal.Pipeline = .{};
        var p_mpp_tri_attn_v3_bf16_d32_16x64_nt: metal.Pipeline = .{};
        var p_mpp_tri_attn_v3_bf16_d32_16x64_m: metal.Pipeline = .{};
        var p_mpp_tri_attn_v3_bf16_d32_32x32_nt: metal.Pipeline = .{};
        var p_mpp_tri_attn_v3_bf16_d32_32x32_m: metal.Pipeline = .{};
        var p_mpp_tri_attn_v3_bf16_d64_16x64_nt: metal.Pipeline = .{};
        var p_mpp_tri_attn_v3_bf16_d64_16x64_m: metal.Pipeline = .{};
        var p_mpp_gemm_swiglu_bf16_32x256: metal.Pipeline = .{};
        var p_mpp_gemm_swiglu_bf16_64x128: metal.Pipeline = .{};
        var p_mpp_gemm_tri_gate_bf16_64x128: metal.Pipeline = .{};
        var p_mpp_gemm_tri_dual_add_bf16_64x128: metal.Pipeline = .{};
        var p_mpp_gemm_bf16_64x128_x16_accum_ln_nt: metal.Pipeline = .{};
        var p_mpp_gemm_tri_dual_add_bf16_halfz_64x128: metal.Pipeline = .{};
        var p_mpp_gemm_bf16_64x128_x16_accum_ln_halfz_nt: metal.Pipeline = .{};
        var p_mpp_sdpa_pbg_v3_bf16_d48: metal.Pipeline = .{};
        var p_mpp_gemm_bf16_32x64_x16_y16_nt: metal.Pipeline = .{};
        var p_mpp_gemm_bf16_32x128_x16_y16_nt: metal.Pipeline = .{};
        var p_mpp_gemm_bf16_mul_inplace_y16_32x128: metal.Pipeline = .{};
        var p_mpp_gemm_bf16_mul_inplace_y16_64x128: metal.Pipeline = .{};
        var p_mpp_gemm_bf16_gated_add_32x64: metal.Pipeline = .{};
        var p_mpp_gemm_bf16_gated_add_64x128: metal.Pipeline = .{};
        var p_mpp_sdpa_pair_bias_gated_bf16_d32: metal.Pipeline = .{};
        var p_mpp_sdpa_pair_bias_gated_bf16_d64: metal.Pipeline = .{};
        var has_mpp = false;
        if (is_metal and comptime metal.enabled) {
            // MTLLanguageVersion4_0 = (4 << 16) = 0x40000
            if (dev.compileLibraryOpt(mpp_shader_source, 0x40000, &mpp_diag)) |lib| {
                const a = dev.pipelineFromLib(lib, "mpp_gemm_f32_nt", &mpp_diag);
                const b = dev.pipelineFromLib(lib, "mpp_gemm_f32_64x64_nt", &mpp_diag);
                const c = dev.pipelineFromLib(lib, "mpp_gemm_bf16_nt", &mpp_diag);
                const e = dev.pipelineFromLib(lib, "mpp_gemm_bf16_64x64_nt", &mpp_diag);
                const f = dev.pipelineFromLib(lib, "mpp_gemm_bf16_x16_nt", &mpp_diag);
                const g = dev.pipelineFromLib(lib, "mpp_gemm_bf16_64x64_x16_nt", &mpp_diag);
                const h = dev.pipelineFromLib(lib, "mpp_tri_mul_batched_bf16_64x64", &mpp_diag);
                const j = dev.pipelineFromLib(lib, "mpp_tri_mul_batched_bf16_64x32", &mpp_diag);
                const k = dev.pipelineFromLib(lib, "mpp_tri_mul_batched_f32_64x32", &mpp_diag);
                const s64 = dev.pipelineFromLib(lib, "mpp_sdpa_flash_bf16_d64", &mpp_diag);
                const s128 = dev.pipelineFromLib(lib, "mpp_sdpa_flash_bf16_d128", &mpp_diag);
                if (a != null and b != null and c != null and e != null and f != null and g != null and h != null and j != null and k != null) {
                    mpp_lib = lib;
                    p_mpp_gemm_f32_nt = a.?;
                    p_mpp_gemm_f32_64x64_nt = b.?;
                    p_mpp_gemm_bf16_nt = c.?;
                    p_mpp_gemm_bf16_64x64_nt = e.?;
                    p_mpp_gemm_bf16_x16_nt = f.?;
                    p_mpp_gemm_bf16_64x64_x16_nt = g.?;
                    p_mpp_tri_mul_batched_bf16_64x64 = h.?;
                    p_mpp_tri_mul_batched_bf16_64x32 = j.?;
                    p_mpp_tri_mul_batched_f32_64x32 = k.?;
                    if (s64) |p| p_mpp_sdpa_flash_bf16_d64 = p;
                    if (s128) |p| p_mpp_sdpa_flash_bf16_d128 = p;
                    if (dev.pipelineFromLib(lib, "mpp_gemm_bf16_64x128_x16_nt", &mpp_diag)) |p| p_mpp_gemm_bf16_64x128_x16_nt = p;
                    if (dev.pipelineFromLib(lib, "mpp_gemm_f32_64x128_nt", &mpp_diag)) |p| p_mpp_gemm_f32_64x128_nt = p;
                    if (dev.pipelineFromLib(lib, "mpp_tri_attn_bf16_d32", &mpp_diag)) |p| p_mpp_tri_attn_bf16_d32 = p;
                    if (dev.pipelineFromLib(lib, "mpp_tri_attn_bf16_d64", &mpp_diag)) |p| p_mpp_tri_attn_bf16_d64 = p;
                    if (dev.pipelineFromLib(lib, "mpp_gemm_bf16_x16_y16_nt", &mpp_diag)) |p| p_mpp_gemm_bf16_x16_y16_nt = p;
                    if (dev.pipelineFromLib(lib, "mpp_gemm_bf16_64x64_x16_y16_nt", &mpp_diag)) |p| p_mpp_gemm_bf16_64x64_x16_y16_nt = p;
                    if (dev.pipelineFromLib(lib, "mpp_gemm_bf16_64x128_x16_y16_nt", &mpp_diag)) |p| p_mpp_gemm_bf16_64x128_x16_y16_nt = p;
                    if (dev.pipelineFromLib(lib, "mpp_tri_attn_qkvg_bf16_d32", &mpp_diag)) |p| p_mpp_tri_attn_qkvg_bf16_d32 = p;
                    if (dev.pipelineFromLib(lib, "mpp_tri_attn_qkvg_bf16_d32_bm64", &mpp_diag)) |p| p_mpp_tri_attn_qkvg_bf16_d32_bm64 = p;
                    if (dev.pipelineFromLib(lib, "mpp_tri_attn_qkvg_bf16_d64", &mpp_diag)) |p| p_mpp_tri_attn_qkvg_bf16_d64 = p;
                    if (dev.pipelineFromLib(lib, "mpp_gemm_bf16_32x256_x16_y16_nt", &mpp_diag)) |p| p_mpp_gemm_bf16_32x256_x16_y16_nt = p;
                    if (dev.pipelineFromLib(lib, "mpp_tri_mul_batched_bf16_y16_64x128", &mpp_diag)) |p| p_mpp_tri_mul_batched_bf16_y16_64x128 = p;
                    if (dev.pipelineFromLib(lib, "mpp_tri_mul_batched_bf16_y16_64x64", &mpp_diag)) |p| p_mpp_tri_mul_batched_bf16_y16_64x64 = p;
                    if (dev.pipelineFromLib(lib, "mpp_tri_attn_v3_bf16_d32_16x64_nt", &mpp_diag)) |p| p_mpp_tri_attn_v3_bf16_d32_16x64_nt = p;
                    if (dev.pipelineFromLib(lib, "mpp_tri_attn_v3_bf16_d32_16x64_m", &mpp_diag)) |p| p_mpp_tri_attn_v3_bf16_d32_16x64_m = p;
                    if (dev.pipelineFromLib(lib, "mpp_tri_attn_v3_bf16_d32_32x32_nt", &mpp_diag)) |p| p_mpp_tri_attn_v3_bf16_d32_32x32_nt = p;
                    if (dev.pipelineFromLib(lib, "mpp_tri_attn_v3_bf16_d32_32x32_m", &mpp_diag)) |p| p_mpp_tri_attn_v3_bf16_d32_32x32_m = p;
                    if (dev.pipelineFromLib(lib, "mpp_tri_attn_v3_bf16_d64_16x64_nt", &mpp_diag)) |p| p_mpp_tri_attn_v3_bf16_d64_16x64_nt = p;
                    if (dev.pipelineFromLib(lib, "mpp_tri_attn_v3_bf16_d64_16x64_m", &mpp_diag)) |p| p_mpp_tri_attn_v3_bf16_d64_16x64_m = p;
                    if (dev.pipelineFromLib(lib, "mpp_gemm_swiglu_bf16_32x256", &mpp_diag)) |p| p_mpp_gemm_swiglu_bf16_32x256 = p;
                    if (dev.pipelineFromLib(lib, "mpp_gemm_swiglu_bf16_64x128", &mpp_diag)) |p| p_mpp_gemm_swiglu_bf16_64x128 = p;
                    if (dev.pipelineFromLib(lib, "mpp_gemm_tri_gate_bf16_64x128", &mpp_diag)) |p| p_mpp_gemm_tri_gate_bf16_64x128 = p;
                    if (dev.pipelineFromLib(lib, "mpp_gemm_tri_dual_add_bf16_64x128", &mpp_diag)) |p| p_mpp_gemm_tri_dual_add_bf16_64x128 = p;
                    if (dev.pipelineFromLib(lib, "mpp_gemm_bf16_64x128_x16_accum_ln_nt", &mpp_diag)) |p| p_mpp_gemm_bf16_64x128_x16_accum_ln_nt = p;
                    if (dev.pipelineFromLib(lib, "mpp_gemm_tri_dual_add_bf16_halfz_64x128", &mpp_diag)) |p| p_mpp_gemm_tri_dual_add_bf16_halfz_64x128 = p;
                    if (dev.pipelineFromLib(lib, "mpp_gemm_bf16_64x128_x16_accum_ln_halfz_nt", &mpp_diag)) |p| p_mpp_gemm_bf16_64x128_x16_accum_ln_halfz_nt = p;
                    if (dev.pipelineFromLib(lib, "mpp_sdpa_pbg_v3_bf16_d48", &mpp_diag)) |p| p_mpp_sdpa_pbg_v3_bf16_d48 = p;
                    if (dev.pipelineFromLib(lib, "mpp_gemm_bf16_32x64_x16_y16_nt", &mpp_diag)) |p| p_mpp_gemm_bf16_32x64_x16_y16_nt = p;
                    if (dev.pipelineFromLib(lib, "mpp_gemm_bf16_32x128_x16_y16_nt", &mpp_diag)) |p| p_mpp_gemm_bf16_32x128_x16_y16_nt = p;
                    if (dev.pipelineFromLib(lib, "mpp_gemm_bf16_mul_inplace_y16_32x128", &mpp_diag)) |p| p_mpp_gemm_bf16_mul_inplace_y16_32x128 = p;
                    if (dev.pipelineFromLib(lib, "mpp_gemm_bf16_mul_inplace_y16_64x128", &mpp_diag)) |p| p_mpp_gemm_bf16_mul_inplace_y16_64x128 = p;
                    if (dev.pipelineFromLib(lib, "mpp_gemm_bf16_gated_add_32x64", &mpp_diag)) |p| p_mpp_gemm_bf16_gated_add_32x64 = p;
                    if (dev.pipelineFromLib(lib, "mpp_gemm_bf16_gated_add_64x128", &mpp_diag)) |p| p_mpp_gemm_bf16_gated_add_64x128 = p;
                    if (dev.pipelineFromLib(lib, "mpp_sdpa_pair_bias_gated_bf16_d32", &mpp_diag)) |p| p_mpp_sdpa_pair_bias_gated_bf16_d32 = p;
                    if (dev.pipelineFromLib(lib, "mpp_sdpa_pair_bias_gated_bf16_d64", &mpp_diag)) |p| p_mpp_sdpa_pair_bias_gated_bf16_d64 = p;
                    has_mpp = true;
                } else {
                    if (a) |p| p.deinit();
                    if (b) |p| p.deinit();
                    if (c) |p| p.deinit();
                    if (e) |p| p.deinit();
                    if (f) |p| p.deinit();
                    if (g) |p| p.deinit();
                    if (h) |p| p.deinit();
                    if (j) |p| p.deinit();
                    if (k) |p| p.deinit();
                    if (s64) |p| p.deinit();
                    if (s128) |p| p.deinit();
                    metal.release(lib);
                }
            }
        }
        var mscratch: ?*MetalScratch = null;
        if (is_metal and comptime metal.enabled) {
            const ms = try std.heap.smp_allocator.create(MetalScratch);
            ms.* = .{};
            mscratch = ms;
        }
        return .{
            .dev = dev,
            .diag = d,
            .dummy = dummy,
            .use_cpu = false,
            .cpu_pool = null,
            .has_mpp = has_mpp,
            .mpp_lib = mpp_lib,
            .metal_scratch = mscratch,
            .p_gemm_f32_nt = try dev.pipeline("gemm_f32_nt", &d),
            .p_gemm_bf16_nt = try dev.pipeline("gemm_bf16_nt", &d),
            .p_gemm_f32_nt_small = try dev.pipeline("gemm_f32_nt_small", &d),
            .p_gemm_f32_nn = try dev.pipeline("gemm_f32_nn", &d),
            .p_gemm_f32_nn_small = try dev.pipeline("gemm_f32_nn_small", &d),
            .p_gemm_f32_tn = try dev.pipeline("gemm_f32_tn", &d),
            .p_gemm_f32_tn_small = try dev.pipeline("gemm_f32_tn_small", &d),
            .p_sdpa_train_fwd = try dev.pipeline("sdpa_train_fwd", &d),
            .p_sdpa_train_bwd_q = try dev.pipeline("sdpa_train_bwd_q", &d),
            .p_sdpa_train_bwd_kv = try dev.pipeline("sdpa_train_bwd_kv", &d),
            .p_rms_norm_bwd_dx = try dev.pipeline("rms_norm_bwd_dx", &d),
            .p_rope_nd_bwd = try dev.pipeline("rope_nd_bwd", &d),
            .p_pack_dqkv = try dev.pipeline("pack_dqkv", &d),
            .p_silu_mul_bwd = try dev.pipeline("silu_mul_bwd", &d),
            .p_gated_add_bwd_mul = try dev.pipeline("gated_add_bwd_mul", &d),
            .p_modulate_ln_bwd_dx = try dev.pipeline("modulate_ln_bwd_dx", &d),
            .p_layer_norm_bwd_dx = try dev.pipeline("layer_norm_bwd_dx", &d),
            .p_scatter_add_by_range = try dev.pipeline("scatter_add_by_range", &d),
            .p_gemm_bf16_nt_small = try dev.pipeline("gemm_bf16_nt_small", &d),
            .p_gemm_q8_nt = try dev.pipeline("gemm_q8_nt", &d),
            .p_gemm_q8_nt_small = try dev.pipeline("gemm_q8_nt_small", &d),
            .p_gemm_q4_nt = try dev.pipeline("gemm_q4_nt", &d),
            .p_gemm_q4_nt_small = try dev.pipeline("gemm_q4_nt_small", &d),
            .p_layer_norm = try dev.pipeline("layer_norm", &d),
            .p_rms_norm = try dev.pipeline("rms_norm", &d),
            .p_modulate_ln = try dev.pipeline("modulate_ln", &d),
            .p_silu_inplace = try dev.pipeline("silu_inplace", &d),
            .p_silu_mul = try dev.pipeline("silu_mul", &d),
            .p_swiglu_split = try dev.pipeline("swiglu_split", &d),
            .p_gated_add = try dev.pipeline("gated_add", &d),
            .p_add_scaled = try dev.pipeline("add_scaled", &d),
            .p_clip_inplace = try dev.pipeline("clip_inplace", &d),
            .p_rope_1d = try dev.pipeline("rope_1d", &d),
            .p_rope_nd = try dev.pipeline("rope_nd", &d),
            .p_split_qkv = try dev.pipeline("split_qkv", &d),
            .p_sdpa = try dev.pipeline("sdpa", &d),
            .p_gather_rows = try dev.pipeline("gather_rows", &d),
            .p_pool_tokens = try dev.pipeline("pool_tokens", &d),
            .p_fourier_encode = try dev.pipeline("fourier_encode", &d),
            .p_copy_cols = try dev.pipeline("copy_cols", &d),
            .p_sigmoid_mul = try dev.pipeline("sigmoid_mul", &d),
            .p_sigmoid_mul_add = try dev.pipeline("sigmoid_mul_add", &d),
            .p_relu_inplace = try dev.pipeline("relu_inplace", &d),
            .p_pair_outer_sum = try dev.pipeline("pair_outer_sum", &d),
            .p_tri_mul_contract = try dev.pipeline("tri_mul_contract", &d),
            .p_pair_sym_add = try dev.pipeline("pair_sym_add", &d),
            .p_plddt_project = try dev.pipeline("plddt_project", &d),
            .p_tri_mul_packed = try dev.pipeline("tri_mul_packed", &d),
            .p_tri_attn = try dev.pipeline("tri_attn", &d),
            .p_pair_softmax_j = try dev.pipeline("pair_softmax_j", &d),
            .p_msa_pair_avg = try dev.pipeline("msa_pair_avg", &d),
            .p_outer_product_mean = try dev.pipeline("outer_product_mean", &d),
            .p_sigmoid_fma = try dev.pipeline("sigmoid_fma", &d),
            .p_swiglu_boltz_mul = try dev.pipeline("swiglu_boltz_mul", &d),
            .p_sdpa_pair_bias_gated = try dev.pipeline("sdpa_pair_bias_gated", &d),
            .p_atom_pair_init = try dev.pipeline("atom_pair_init", &d),
            .p_atom_pair_add = try dev.pipeline("atom_pair_add", &d),
            .p_atom_window_sdpa = try dev.pipeline("atom_window_sdpa", &d),
            .p_pair_outer_ops = try dev.pipeline("pair_outer_ops", &d),
            .p_add_broadcast_rows = try dev.pipeline("add_broadcast_rows", &d),
            .p_gather_add_masked = try dev.pipeline("gather_add_masked", &d),
            .p_adaln_zero_mapped = try dev.pipeline("adaln_zero_mapped", &d),
            .p_gated_add_mapped = try dev.pipeline("gated_add_mapped", &d),
            .p_gather_cols_masked = try dev.pipeline("gather_cols_masked", &d),
            .p_af2_msa_row_attn = try dev.pipeline("af2_msa_row_attn", &d),
            .p_af2_msa_col_attn = try dev.pipeline("af2_msa_col_attn", &d),
            .p_af2_masked_col_mean = try dev.pipeline("af2_masked_col_mean", &d),
            .p_af2_global_col_sdpa = try dev.pipeline("af2_global_col_sdpa", &d),
            .p_af2_opm_raw = try dev.pipeline("af2_opm_raw", &d),
            .p_af2_div_add_pair = try dev.pipeline("af2_div_add_pair", &d),
            .p_af2_pts_global = try dev.pipeline("af2_pts_global", &d),
            .p_af2_ipa_attn = try dev.pipeline("af2_ipa_attn", &d),
            .p_af2_ipa_out = try dev.pipeline("af2_ipa_out", &d),
            .p_af2_rigid_update = try dev.pipeline("af2_rigid_update", &d),
            .p_gelu_inplace = try dev.pipeline("gelu_inplace", &d),
            .p_ef2_pair_join = try dev.pipeline("ef2_pair_join", &d),
            .p_ef2_rms_modulate = try dev.pipeline("ef2_rms_modulate", &d),
            .p_ef2_swa_qk_norm_rope = try dev.pipeline("ef2_swa_qk_norm_rope", &d),
            .p_ef2_swa_attn = try dev.pipeline("ef2_swa_attn", &d),
            .p_ef2_row_attn_pool = try dev.pipeline("ef2_row_attn_pool", &d),
            .p_ef2_plddt_atom = try dev.pipeline("ef2_plddt_atom", &d),
            .p_px2_atom_pair_init = try dev.pipeline("px2_atom_pair_init", &d),
            .p_chai_atom_pair_init = try dev.pipeline("chai_atom_pair_init", &d),
            .p_chai_adaln_raw = try dev.pipeline("chai_adaln_raw", &d),
            .p_chai_atom_window_sdpa = try dev.pipeline("chai_atom_window_sdpa", &d),
            .p_chai_opm_8head = try dev.pipeline("chai_opm_8head", &d),
            .p_chai_pair_transpose = try dev.pipeline("chai_pair_transpose", &d),
            .p_chai_add_const = try dev.pipeline("chai_add_const", &d),
            .p_chai_mask_rows = try dev.pipeline("chai_mask_rows", &d),
            .p_af3_atom_pair_init = try dev.pipeline("af3_atom_pair_init", &d),
            .p_af3_atom_pair_add = try dev.pipeline("af3_atom_pair_add", &d),
            .p_af3_atom_window_sdpa = try dev.pipeline("af3_atom_window_sdpa", &d),
            .p_add_bias_rows = if (is_cuda) try dev.pipeline("add_bias_rows", &d) else .{},
            .p_f32_to_bf16_vec = if (is_cuda) try dev.pipeline("f32_to_bf16_vec", &d) else .{},
            .p_bf16_to_f32_vec = if (is_cuda) try dev.pipeline("bf16_to_f32_vec", &d) else .{},
            .p_cuda_f32_to_f16_vec = if (is_cuda) try dev.pipeline("f32_to_f16_vec", &d) else .{},
            .p_cuda_f16_to_f32_vec = if (is_cuda) try dev.pipeline("f16_to_f32_vec", &d) else .{},
            .p_cuda_gemm_bf16_accum_f16_c128 = if (is_cuda) try dev.pipeline("gemm_bf16_accum_f16_c128", &d) else .{},
            .p_dequant_q8_to_bf16 = if (is_cuda) try dev.pipeline("dequant_q8_to_bf16", &d) else .{},
            .p_dequant_q4_to_bf16 = if (is_cuda) try dev.pipeline("dequant_q4_to_bf16", &d) else .{},
            .p_tri_packed_to_ch_bf16 = if (is_cuda) try dev.pipeline("tri_packed_to_ch_bf16", &d) else .{},
            .p_tri_split_to_ch_bf16 = if (is_cuda) try dev.pipeline("tri_split_to_ch_bf16", &d) else .{},
            .p_tri_ch_f32_to_row = if (is_cuda) try dev.pipeline("tri_ch_f32_to_row", &d) else .{},
            .p_layer_norm_vec = if (is_cuda) try dev.pipeline("layer_norm_vec", &d) else .{},
            .p_rms_norm_vec = if (is_cuda) try dev.pipeline("rms_norm_vec", &d) else .{},
            .p_modulate_ln_vec = if (is_cuda) try dev.pipeline("modulate_ln_vec", &d) else .{},
            .p_cuda_adaln_presig_f32 = if (is_cuda) try dev.pipeline("adaln_presig_f32", &d) else .{},
            .p_cuda_adaln_apply_f32 = if (is_cuda) try dev.pipeline("adaln_apply_f32", &d) else .{},
            .p_cuda_gated_add_f32 = if (is_cuda) try dev.pipeline("gated_add_f32", &d) else .{},
            .p_cuda_bias_sigmoid_split_f32 = if (is_cuda) try dev.pipeline("bias_sigmoid_split_f32", &d) else .{},
            .p_cuda_ln_f32_to_bf16 = if (is_cuda) try dev.pipeline("layer_norm_f32_to_bf16_cuda", &d) else .{},
            .p_cuda_pair_bias_bf16 = if (is_cuda) try dev.pipeline("pair_bias_bf16_cuda", &d) else .{},
            .p_cuda_fused_pair_transition_bf16_c128 = if (is_cuda) try dev.pipeline("fused_pair_transition_bf16_c128", &d) else .{},
            .p_cuda_fused_tri_mul_in_bf16_c128 = if (is_cuda) try dev.pipeline("fused_tri_mul_in_bf16_c128", &d) else .{},
            .p_cuda_fused_tri_mul_out_bf16_c128 = if (is_cuda) try dev.pipeline("fused_tri_mul_out_bf16_c128", &d) else .{},
            .p_cuda_tri_attn_qkvg_bf16_d32 = if (is_cuda) try dev.pipeline("tri_attn_qkvg_bf16_d32", &d) else .{},
            .p_cuda_tri_attn_qkvg_bf16_d64 = if (is_cuda) try dev.pipeline("tri_attn_qkvg_bf16_d64", &d) else .{},
            .p_cuda_bf16_to_e4m3_tensor = if (is_cuda) try dev.pipeline("bf16_to_e4m3_tensor", &d) else .{},
            .p_cuda_fused_pair_transition_fp8_hybrid_c128 = if (is_cuda) try dev.pipeline("fused_pair_transition_fp8_hybrid_c128", &d) else .{},
            .p_cuda_fused_tri_mul_in_fp8_c128 = if (is_cuda) try dev.pipeline("fused_tri_mul_in_fp8_c128", &d) else .{},
            .p_cuda_fused_tri_mul_out_e4m3t2_bf16_c128 = if (is_cuda) try dev.pipeline("fused_tri_mul_out_e4m3t2_bf16_c128", &d) else .{},
            .p_cuda_fused_tri_mul_out_bf16_o16_c128 = if (is_cuda) try dev.pipeline("fused_tri_mul_out_bf16_o16_c128", &d) else .{},
            .p_cuda_fused_tri_mul_out_e4m3t2_o16_c128 = if (is_cuda) try dev.pipeline("fused_tri_mul_out_e4m3t2_o16_c128", &d) else .{},
            .p_cuda_fused_tri_mul_out_bf16_o16_zbf16_c128 = if (is_cuda) try dev.pipeline("fused_tri_mul_out_bf16_o16_zbf16_c128", &d) else .{},
            .p_cuda_fused_tri_mul_out_e4m3t2_o16_zbf16_c128 = if (is_cuda) try dev.pipeline("fused_tri_mul_out_e4m3t2_o16_zbf16_c128", &d) else .{},
            .p_cuda_fused_pair_transition_bf16_zbf16_c128 = if (is_cuda) try dev.pipeline("fused_pair_transition_bf16_zbf16_c128", &d) else .{},
            .p_cuda_fused_pair_transition_fp8_hybrid_zbf16_c128 = if (is_cuda) try dev.pipeline("fused_pair_transition_fp8_hybrid_zbf16_c128", &d) else .{},
            .p_cuda_fused_tri_mul_in_bf16_zbf16_c128 = if (is_cuda) try dev.pipeline("fused_tri_mul_in_bf16_zbf16_c128", &d) else .{},
            .p_cuda_fused_tri_mul_in_fp8_zbf16_c128 = if (is_cuda) try dev.pipeline("fused_tri_mul_in_fp8_zbf16_c128", &d) else .{},
            .p_cuda_fused_grid_in_bf16_c128_h4d32 = if (is_cuda) try dev.pipeline("fused_grid_in_bf16_c128_h4d32", &d) else .{},
            .p_cuda_fused_grid_in_bf16_zbf16_c128_h4d32 = if (is_cuda) try dev.pipeline("fused_grid_in_bf16_zbf16_c128_h4d32", &d) else .{},
            .p_cuda_fused_pair_bias_c128_h16 = if (is_cuda) try dev.pipeline("fused_pair_bias_c128_h16", &d) else .{},
            .p_cuda_fused_pair_bias_zbf16_c128_h16 = if (is_cuda) try dev.pipeline("fused_pair_bias_zbf16_c128_h16", &d) else .{},
            .p_cuda_tri_attn_head_bf16_d32 = if (is_cuda) try dev.pipeline("tri_attn_head_bf16_d32", &d) else .{},
            .p_sdpa_flash_d32 = if (is_metal) try dev.pipeline("sdpa_flash_d32", &d) else .{},
            .p_sdpa_flash_d64 = if (is_metal) try dev.pipeline("sdpa_flash_d64", &d) else .{},
            .p_sdpa_flash_d128 = if (is_metal) try dev.pipeline("sdpa_flash_d128", &d) else .{},
            .p_metal_f32_to_bf16 = if (is_metal) try dev.pipeline("metal_f32_to_bf16", &d) else .{},
            .p_metal_dequant_q8_to_bf16 = if (is_metal) try dev.pipeline("metal_dequant_q8_to_bf16", &d) else .{},
            .p_metal_dequant_q4_to_bf16 = if (is_metal) try dev.pipeline("metal_dequant_q4_to_bf16", &d) else .{},
            .p_metal_tri_split_to_ch_bf16 = if (is_metal) try dev.pipeline("metal_tri_split_to_ch_bf16", &d) else .{},
            .p_metal_tri_packed_to_ch_bf16 = if (is_metal) try dev.pipeline("metal_tri_packed_to_ch_bf16", &d) else .{},
            .p_metal_tri_split_to_ch_f32 = if (is_metal) try dev.pipeline("metal_tri_split_to_ch_f32", &d) else .{},
            .p_metal_tri_packed_to_ch_f32 = if (is_metal) try dev.pipeline("metal_tri_packed_to_ch_f32", &d) else .{},
            .p_metal_tri_ch_f32_to_row = if (is_metal) try dev.pipeline("metal_tri_ch_f32_to_row", &d) else .{},
            .p_layer_norm_f32_to_bf16 = if (is_metal) try dev.pipeline("layer_norm_f32_to_bf16", &d) else .{},
            .p_swiglu_split_bf16 = if (is_metal) try dev.pipeline("swiglu_split_bf16", &d) else .{},
            .p_metal_tri_pg_sigmoid_to_ch_bf16 = if (is_metal) try dev.pipeline("metal_tri_pg_sigmoid_to_ch_bf16", &d) else .{},
            .p_metal_tri_ch_ln_to_bf16 = if (is_metal) try dev.pipeline("metal_tri_ch_ln_to_bf16", &d) else .{},
            .p_sigmoid_mul_add_bf16 = if (is_metal) try dev.pipeline("sigmoid_mul_add_bf16", &d) else .{},
            .p_metal_pair_bias_bf16 = if (is_metal) try dev.pipeline("metal_pair_bias_bf16", &d) else .{},
            .p_metal_tri_ch_bf16_ln_to_bf16 = if (is_metal) try dev.pipeline("metal_tri_ch_bf16_ln_to_bf16", &d) else .{},
            .p_metal_f32_to_f16 = if (is_metal) try dev.pipeline("metal_f32_to_f16", &d) else .{},
            .p_metal_f16_to_f32 = if (is_metal) try dev.pipeline("metal_f16_to_f32", &d) else .{},
            .p_layer_norm_f16_to_bf16 = if (is_metal) try dev.pipeline("layer_norm_f16_to_bf16", &d) else .{},
            .p_metal_adaln_apply_bf16 = if (is_metal) try dev.pipeline("metal_adaln_apply_bf16", &d) else .{},
            .p_metal_adaln_presig_bf16 = if (is_metal) try dev.pipeline("metal_adaln_presig_bf16", &d) else .{},
            .p_metal_bias_sigmoid_split = if (is_metal) try dev.pipeline("metal_bias_sigmoid_split", &d) else .{},
            .p_boltz2_conf_pair_reduce = if (is_metal) try dev.pipeline("boltz2_conf_pair_reduce", &d) else .{},
            .p_mpp_gemm_f32_nt = p_mpp_gemm_f32_nt,
            .p_mpp_gemm_f32_64x64_nt = p_mpp_gemm_f32_64x64_nt,
            .p_mpp_gemm_bf16_nt = p_mpp_gemm_bf16_nt,
            .p_mpp_gemm_bf16_64x64_nt = p_mpp_gemm_bf16_64x64_nt,
            .p_mpp_gemm_bf16_x16_nt = p_mpp_gemm_bf16_x16_nt,
            .p_mpp_gemm_bf16_64x64_x16_nt = p_mpp_gemm_bf16_64x64_x16_nt,
            .p_mpp_gemm_bf16_x16_y16_nt = p_mpp_gemm_bf16_x16_y16_nt,
            .p_mpp_gemm_bf16_64x64_x16_y16_nt = p_mpp_gemm_bf16_64x64_x16_y16_nt,
            .p_mpp_gemm_bf16_64x128_x16_y16_nt = p_mpp_gemm_bf16_64x128_x16_y16_nt,
            .p_mpp_gemm_bf16_32x256_x16_y16_nt = p_mpp_gemm_bf16_32x256_x16_y16_nt,
            .p_mpp_tri_mul_batched_bf16_64x64 = p_mpp_tri_mul_batched_bf16_64x64,
            .p_mpp_tri_mul_batched_bf16_64x32 = p_mpp_tri_mul_batched_bf16_64x32,
            .p_mpp_tri_mul_batched_f32_64x32 = p_mpp_tri_mul_batched_f32_64x32,
            .p_mpp_tri_mul_batched_bf16_y16_64x128 = p_mpp_tri_mul_batched_bf16_y16_64x128,
            .p_mpp_tri_mul_batched_bf16_y16_64x64 = p_mpp_tri_mul_batched_bf16_y16_64x64,
            .p_mpp_sdpa_flash_bf16_d64 = p_mpp_sdpa_flash_bf16_d64,
            .p_mpp_sdpa_flash_bf16_d128 = p_mpp_sdpa_flash_bf16_d128,
            .p_mpp_gemm_bf16_64x128_x16_nt = p_mpp_gemm_bf16_64x128_x16_nt,
            .p_mpp_gemm_f32_64x128_nt = p_mpp_gemm_f32_64x128_nt,
            .p_mpp_tri_attn_bf16_d32 = p_mpp_tri_attn_bf16_d32,
            .p_mpp_tri_attn_bf16_d64 = p_mpp_tri_attn_bf16_d64,
            .p_mpp_tri_attn_qkvg_bf16_d32 = p_mpp_tri_attn_qkvg_bf16_d32,
            .p_mpp_tri_attn_qkvg_bf16_d32_bm64 = p_mpp_tri_attn_qkvg_bf16_d32_bm64,
            .p_mpp_tri_attn_qkvg_bf16_d64 = p_mpp_tri_attn_qkvg_bf16_d64,
            .p_mpp_tri_attn_v3_bf16_d32_16x64_nt = p_mpp_tri_attn_v3_bf16_d32_16x64_nt,
            .p_mpp_tri_attn_v3_bf16_d32_16x64_m = p_mpp_tri_attn_v3_bf16_d32_16x64_m,
            .p_mpp_tri_attn_v3_bf16_d32_32x32_nt = p_mpp_tri_attn_v3_bf16_d32_32x32_nt,
            .p_mpp_tri_attn_v3_bf16_d32_32x32_m = p_mpp_tri_attn_v3_bf16_d32_32x32_m,
            .p_mpp_tri_attn_v3_bf16_d64_16x64_nt = p_mpp_tri_attn_v3_bf16_d64_16x64_nt,
            .p_mpp_tri_attn_v3_bf16_d64_16x64_m = p_mpp_tri_attn_v3_bf16_d64_16x64_m,
            .p_mpp_gemm_swiglu_bf16_32x256 = p_mpp_gemm_swiglu_bf16_32x256,
            .p_mpp_gemm_swiglu_bf16_64x128 = p_mpp_gemm_swiglu_bf16_64x128,
            .p_mpp_gemm_tri_gate_bf16_64x128 = p_mpp_gemm_tri_gate_bf16_64x128,
            .p_mpp_gemm_tri_dual_add_bf16_64x128 = p_mpp_gemm_tri_dual_add_bf16_64x128,
            .p_mpp_gemm_bf16_64x128_x16_accum_ln_nt = p_mpp_gemm_bf16_64x128_x16_accum_ln_nt,
            .p_mpp_gemm_tri_dual_add_bf16_halfz_64x128 = p_mpp_gemm_tri_dual_add_bf16_halfz_64x128,
            .p_mpp_gemm_bf16_64x128_x16_accum_ln_halfz_nt = p_mpp_gemm_bf16_64x128_x16_accum_ln_halfz_nt,
            .p_mpp_sdpa_pbg_v3_bf16_d48 = p_mpp_sdpa_pbg_v3_bf16_d48,
            .p_mpp_gemm_bf16_32x64_x16_y16_nt = p_mpp_gemm_bf16_32x64_x16_y16_nt,
            .p_mpp_gemm_bf16_32x128_x16_y16_nt = p_mpp_gemm_bf16_32x128_x16_y16_nt,
            .p_mpp_gemm_bf16_mul_inplace_y16_32x128 = p_mpp_gemm_bf16_mul_inplace_y16_32x128,
            .p_mpp_gemm_bf16_mul_inplace_y16_64x128 = p_mpp_gemm_bf16_mul_inplace_y16_64x128,
            .p_mpp_gemm_bf16_gated_add_32x64 = p_mpp_gemm_bf16_gated_add_32x64,
            .p_mpp_gemm_bf16_gated_add_64x128 = p_mpp_gemm_bf16_gated_add_64x128,
            .p_mpp_sdpa_pair_bias_gated_bf16_d32 = p_mpp_sdpa_pair_bias_gated_bf16_d32,
            .p_mpp_sdpa_pair_bias_gated_bf16_d64 = p_mpp_sdpa_pair_bias_gated_bf16_d64,
        };
    }

    pub fn initWithOptions(device_mode: DeviceMode, num_threads: usize) !Engine {
        var diag: metal.Diag = .{};

        const try_metal = switch (device_mode) {
            .metal => true,
            .auto => metal.enabled,
            .cuda, .cpu => false,
        };
        const try_cuda = switch (device_mode) {
            .cuda => true,
            .auto => !metal.enabled and metal.cuda.enabled,
            .metal, .cpu => false,
        };

        if (try_metal) {
            if (metal.Device.open(shader_source, &diag)) |opened_dev| {
                return initGpuDevice(opened_dev, diag);
            } else |err| {
                if (device_mode == .metal) {
                    if (!builtin.is_test) std.debug.print("Metal init error: {s}\n", .{diag.message()});
                    return err;
                }
            }
        }

        if (try_cuda) {
            if (metal.Device.openCuda(cuda_shader_source, &diag)) |opened_dev| {
                return initGpuDevice(opened_dev, diag);
            } else |err| {
                if (device_mode == .cuda) {
                    if (!builtin.is_test) std.debug.print("CUDA init error: {s}\n", .{diag.message()});
                    return err;
                }
            }
        }

        var dev = metal.Device.openCpu(num_threads);
        errdefer dev.deinit();
        const dummy = try dev.buffer(64, &diag);
        errdefer dummy.deinit();
        const pool = try cpu_ops.Pool.create(dev.cpu_threads);
        errdefer pool.destroy();
        return .{
            .dev = dev,
            .diag = diag,
            .dummy = dummy,
            .use_cpu = true,
            .cpu_pool = pool,
        };
    }

    pub fn deinit(self: *Engine) void {
        if (self.cpu_pool) |p| {
            p.destroy();
            self.cpu_pool = null;
        }
        self.p_gemm_f32_nt.deinit();
        self.p_gemm_bf16_nt.deinit();
        self.p_gemm_f32_nt_small.deinit();
        self.p_gemm_f32_nn.deinit();
        self.p_gemm_f32_nn_small.deinit();
        self.p_gemm_f32_tn.deinit();
        self.p_gemm_f32_tn_small.deinit();
        self.p_sdpa_train_fwd.deinit();
        self.p_sdpa_train_bwd_q.deinit();
        self.p_sdpa_train_bwd_kv.deinit();
        self.p_rms_norm_bwd_dx.deinit();
        self.p_rope_nd_bwd.deinit();
        self.p_pack_dqkv.deinit();
        self.p_silu_mul_bwd.deinit();
        self.p_gated_add_bwd_mul.deinit();
        self.p_modulate_ln_bwd_dx.deinit();
        self.p_layer_norm_bwd_dx.deinit();
        self.p_scatter_add_by_range.deinit();
        self.p_gemm_bf16_nt_small.deinit();
        self.p_gemm_q8_nt.deinit();
        self.p_gemm_q8_nt_small.deinit();
        self.p_gemm_q4_nt.deinit();
        self.p_gemm_q4_nt_small.deinit();
        self.p_layer_norm.deinit();
        self.p_rms_norm.deinit();
        self.p_modulate_ln.deinit();
        self.p_silu_inplace.deinit();
        self.p_silu_mul.deinit();
        self.p_swiglu_split.deinit();
        self.p_gated_add.deinit();
        self.p_add_scaled.deinit();
        self.p_clip_inplace.deinit();
        self.p_rope_1d.deinit();
        self.p_rope_nd.deinit();
        self.p_split_qkv.deinit();
        self.p_sdpa.deinit();
        self.p_gather_rows.deinit();
        self.p_pool_tokens.deinit();
        self.p_fourier_encode.deinit();
        self.p_copy_cols.deinit();
        self.p_sigmoid_mul.deinit();
        self.p_sigmoid_mul_add.deinit();
        self.p_relu_inplace.deinit();
        self.p_pair_outer_sum.deinit();
        self.p_tri_mul_contract.deinit();
        self.p_pair_sym_add.deinit();
        self.p_plddt_project.deinit();
        self.p_tri_mul_packed.deinit();
        self.p_tri_attn.deinit();
        self.p_pair_softmax_j.deinit();
        self.p_msa_pair_avg.deinit();
        self.p_outer_product_mean.deinit();
        self.p_sigmoid_fma.deinit();
        self.p_swiglu_boltz_mul.deinit();
        self.p_sdpa_pair_bias_gated.deinit();
        self.p_atom_pair_init.deinit();
        self.p_atom_pair_add.deinit();
        self.p_atom_window_sdpa.deinit();
        self.p_pair_outer_ops.deinit();
        self.p_add_broadcast_rows.deinit();
        self.p_gather_add_masked.deinit();
        self.p_adaln_zero_mapped.deinit();
        self.p_gated_add_mapped.deinit();
        self.p_gather_cols_masked.deinit();
        self.p_af2_msa_row_attn.deinit();
        self.p_af2_msa_col_attn.deinit();
        self.p_af2_masked_col_mean.deinit();
        self.p_af2_global_col_sdpa.deinit();
        self.p_af2_opm_raw.deinit();
        self.p_af2_div_add_pair.deinit();
        self.p_af2_pts_global.deinit();
        self.p_af2_ipa_attn.deinit();
        self.p_af2_ipa_out.deinit();
        self.p_af2_rigid_update.deinit();
        self.p_gelu_inplace.deinit();
        self.p_ef2_pair_join.deinit();
        self.p_ef2_rms_modulate.deinit();
        self.p_ef2_swa_qk_norm_rope.deinit();
        self.p_ef2_swa_attn.deinit();
        self.p_ef2_row_attn_pool.deinit();
        self.p_ef2_plddt_atom.deinit();
        self.p_px2_atom_pair_init.deinit();
        self.p_chai_atom_pair_init.deinit();
        self.p_chai_adaln_raw.deinit();
        self.p_chai_atom_window_sdpa.deinit();
        self.p_chai_opm_8head.deinit();
        self.p_chai_pair_transpose.deinit();
        self.p_chai_add_const.deinit();
        self.p_chai_mask_rows.deinit();
        self.p_af3_atom_pair_init.deinit();
        self.p_af3_atom_pair_add.deinit();
        self.p_af3_atom_window_sdpa.deinit();
        self.p_add_bias_rows.deinit();
        self.p_f32_to_bf16_vec.deinit();
        self.p_bf16_to_f32_vec.deinit();
        self.p_cuda_f32_to_f16_vec.deinit();
        self.p_cuda_f16_to_f32_vec.deinit();
        self.p_cuda_gemm_bf16_accum_f16_c128.deinit();
        self.p_dequant_q8_to_bf16.deinit();
        self.p_dequant_q4_to_bf16.deinit();
        self.p_tri_packed_to_ch_bf16.deinit();
        self.p_tri_split_to_ch_bf16.deinit();
        self.p_tri_ch_f32_to_row.deinit();
        self.p_layer_norm_vec.deinit();
        self.p_rms_norm_vec.deinit();
        self.p_modulate_ln_vec.deinit();
        self.p_cuda_adaln_presig_f32.deinit();
        self.p_cuda_adaln_apply_f32.deinit();
        self.p_cuda_gated_add_f32.deinit();
        self.p_cuda_bias_sigmoid_split_f32.deinit();
        self.p_cuda_ln_f32_to_bf16.deinit();
        self.p_cuda_pair_bias_bf16.deinit();
        self.p_cuda_fused_pair_transition_bf16_c128.deinit();
        self.p_cuda_fused_tri_mul_in_bf16_c128.deinit();
        self.p_cuda_fused_tri_mul_out_bf16_c128.deinit();
        self.p_cuda_tri_attn_qkvg_bf16_d32.deinit();
        self.p_cuda_tri_attn_qkvg_bf16_d64.deinit();
        self.p_cuda_bf16_to_e4m3_tensor.deinit();
        self.p_cuda_fused_pair_transition_fp8_hybrid_c128.deinit();
        self.p_cuda_fused_tri_mul_in_fp8_c128.deinit();
        self.p_cuda_fused_tri_mul_out_e4m3t2_bf16_c128.deinit();
        self.p_cuda_fused_tri_mul_out_bf16_o16_c128.deinit();
        self.p_cuda_fused_tri_mul_out_e4m3t2_o16_c128.deinit();
        self.p_cuda_fused_tri_mul_out_bf16_o16_zbf16_c128.deinit();
        self.p_cuda_fused_tri_mul_out_e4m3t2_o16_zbf16_c128.deinit();
        self.p_cuda_fused_pair_transition_bf16_zbf16_c128.deinit();
        self.p_cuda_fused_pair_transition_fp8_hybrid_zbf16_c128.deinit();
        self.p_cuda_fused_tri_mul_in_bf16_zbf16_c128.deinit();
        self.p_cuda_fused_tri_mul_in_fp8_zbf16_c128.deinit();
        self.p_cuda_fused_grid_in_bf16_c128_h4d32.deinit();
        self.p_cuda_fused_grid_in_bf16_zbf16_c128_h4d32.deinit();
        self.p_cuda_fused_pair_bias_c128_h16.deinit();
        self.p_cuda_fused_pair_bias_zbf16_c128_h16.deinit();
        self.p_cuda_tri_attn_head_bf16_d32.deinit();
        self.p_sdpa_flash_d32.deinit();
        self.p_sdpa_flash_d64.deinit();
        self.p_sdpa_flash_d128.deinit();
        self.p_metal_f32_to_bf16.deinit();
        self.p_metal_dequant_q8_to_bf16.deinit();
        self.p_metal_dequant_q4_to_bf16.deinit();
        self.p_metal_tri_split_to_ch_bf16.deinit();
        self.p_metal_tri_packed_to_ch_bf16.deinit();
        self.p_metal_tri_split_to_ch_f32.deinit();
        self.p_metal_tri_packed_to_ch_f32.deinit();
        self.p_metal_tri_ch_f32_to_row.deinit();
        self.p_layer_norm_f32_to_bf16.deinit();
        self.p_swiglu_split_bf16.deinit();
        self.p_metal_tri_pg_sigmoid_to_ch_bf16.deinit();
        self.p_metal_tri_ch_ln_to_bf16.deinit();
        self.p_sigmoid_mul_add_bf16.deinit();
        self.p_metal_pair_bias_bf16.deinit();
        self.p_metal_tri_ch_bf16_ln_to_bf16.deinit();
        self.p_metal_f32_to_f16.deinit();
        self.p_metal_f16_to_f32.deinit();
        self.p_layer_norm_f16_to_bf16.deinit();
        self.p_metal_adaln_apply_bf16.deinit();
        self.p_metal_adaln_presig_bf16.deinit();
        self.p_metal_bias_sigmoid_split.deinit();
        self.p_boltz2_conf_pair_reduce.deinit();
        self.p_mpp_gemm_f32_nt.deinit();
        self.p_mpp_gemm_f32_64x64_nt.deinit();
        self.p_mpp_gemm_bf16_nt.deinit();
        self.p_mpp_gemm_bf16_64x64_nt.deinit();
        self.p_mpp_gemm_bf16_x16_nt.deinit();
        self.p_mpp_gemm_bf16_64x64_x16_nt.deinit();
        self.p_mpp_gemm_bf16_x16_y16_nt.deinit();
        self.p_mpp_gemm_bf16_64x64_x16_y16_nt.deinit();
        self.p_mpp_gemm_bf16_64x128_x16_y16_nt.deinit();
        self.p_mpp_gemm_bf16_32x256_x16_y16_nt.deinit();
        self.p_mpp_tri_mul_batched_bf16_64x64.deinit();
        self.p_mpp_tri_mul_batched_bf16_64x32.deinit();
        self.p_mpp_tri_mul_batched_f32_64x32.deinit();
        self.p_mpp_tri_mul_batched_bf16_y16_64x128.deinit();
        self.p_mpp_tri_mul_batched_bf16_y16_64x64.deinit();
        self.p_mpp_sdpa_flash_bf16_d64.deinit();
        self.p_mpp_sdpa_flash_bf16_d128.deinit();
        self.p_mpp_gemm_bf16_64x128_x16_nt.deinit();
        self.p_mpp_gemm_f32_64x128_nt.deinit();
        self.p_mpp_tri_attn_bf16_d32.deinit();
        self.p_mpp_tri_attn_bf16_d64.deinit();
        self.p_mpp_tri_attn_qkvg_bf16_d32.deinit();
        self.p_mpp_tri_attn_qkvg_bf16_d32_bm64.deinit();
        self.p_mpp_tri_attn_qkvg_bf16_d64.deinit();
        self.p_mpp_tri_attn_v3_bf16_d32_16x64_nt.deinit();
        self.p_mpp_tri_attn_v3_bf16_d32_16x64_m.deinit();
        self.p_mpp_tri_attn_v3_bf16_d32_32x32_nt.deinit();
        self.p_mpp_tri_attn_v3_bf16_d32_32x32_m.deinit();
        self.p_mpp_tri_attn_v3_bf16_d64_16x64_nt.deinit();
        self.p_mpp_tri_attn_v3_bf16_d64_16x64_m.deinit();
        self.p_mpp_gemm_swiglu_bf16_32x256.deinit();
        self.p_mpp_gemm_swiglu_bf16_64x128.deinit();
        self.p_mpp_gemm_tri_gate_bf16_64x128.deinit();
        self.p_mpp_gemm_tri_dual_add_bf16_64x128.deinit();
        self.p_mpp_gemm_bf16_64x128_x16_accum_ln_nt.deinit();
        self.p_mpp_gemm_tri_dual_add_bf16_halfz_64x128.deinit();
        self.p_mpp_gemm_bf16_64x128_x16_accum_ln_halfz_nt.deinit();
        self.p_mpp_sdpa_pbg_v3_bf16_d48.deinit();
        self.p_mpp_gemm_bf16_32x64_x16_y16_nt.deinit();
        self.p_mpp_gemm_bf16_32x128_x16_y16_nt.deinit();
        self.p_mpp_gemm_bf16_mul_inplace_y16_32x128.deinit();
        self.p_mpp_gemm_bf16_mul_inplace_y16_64x128.deinit();
        self.p_mpp_gemm_bf16_gated_add_32x64.deinit();
        self.p_mpp_gemm_bf16_gated_add_64x128.deinit();
        self.p_mpp_sdpa_pair_bias_gated_bf16_d32.deinit();
        self.p_mpp_sdpa_pair_bias_gated_bf16_d64.deinit();
        if (comptime metal.enabled) {
            if (self.mpp_lib) |lib| metal.release(lib);
        }
        if (self.wcache != null) self.abortWeightCache();
        for (self.weight_cache_arenas.items) |a| a.deinit();
        self.weight_cache_arenas.deinit(std.heap.smp_allocator);
        if (self.metal_scratch) |ms| {
            ms.deinit();
            std.heap.smp_allocator.destroy(ms);
            self.metal_scratch = null;
        }
        self.dummy.deinit();
        self.dev.deinit();
    }

    pub fn allocF32(self: *Engine, n: usize) !metal.Buffer {
        return self.dev.buffer(n * @sizeOf(f32), &self.diag);
    }

    pub fn allocU32(self: *Engine, n: usize) !metal.Buffer {
        return self.dev.buffer(n * @sizeOf(u32), &self.diag);
    }

    pub fn allocU8(self: *Engine, n: usize) !metal.Buffer {
        return self.dev.buffer(n, &self.diag);
    }

    pub fn isCudaAmperePlusBf16(self: *const Engine) bool {
        const cdev = self.dev.cuda_dev orelse return false;
        return !self.use_cpu and cdev.cc_major >= 8 and cdev.hasCublas();
    }

    pub fn isCudaFp8(self: *const Engine) bool {
        const cdev = self.dev.cuda_dev orelse return false;
        if (self.use_cpu or self.disable_fp8) return false;
        if (comptime builtin.link_libc) {
            if (std.c.getenv("ZFOLD_NO_FP8") != null) return false;
        }
        return (cdev.cc_major > 8 or (cdev.cc_major == 8 and cdev.cc_minor >= 9)) and cdev.hasCublas();
    }

    pub fn isMetalMppBf16(self: *const Engine) bool {
        return self.has_mpp and !self.disable_mpp and !self.dev.isCuda() and !self.use_cpu and
            (self.bf16_mode or self.quant_mode != .none) and
            self.p_mpp_gemm_bf16_x16_y16_nt.obj != null and
            self.p_layer_norm_f32_to_bf16.obj != null;
    }

    pub fn lastWeightCacheTag(self: *const Engine) []const u8 {
        return switch (self.last_wcache_status) {
            .hit => " [cache hit]",
            .built => " [cache built]",
            .none, .skipped => "",
        };
    }

    pub fn beginWeightCache(self: *Engine, src_path: []const u8, prefer_bf16: bool) void {
        self.last_wcache_status = .none;
        if (comptime builtin.os.tag == .windows) return;
        if (self.wcache != null) return;
        if (self.disable_weight_cache or std.c.getenv("ZFOLD_NO_WEIGHT_CACHE") != null) {
            self.last_wcache_status = .skipped;
            return;
        }

        var threaded: std.Io.Threaded = .init_single_threaded;
        const io = threaded.io();
        const src_file = std.Io.Dir.cwd().openFile(io, src_path, .{}) catch return;
        defer src_file.close(io);
        const src_stat = src_file.stat(io) catch return;
        if (src_stat.kind != .file) return;

        const src_size: u64 = @intCast(src_stat.size);
        const mt_u128: u128 = @bitCast(@as(i128, src_stat.mtime.nanoseconds));
        const mt_lo: u64 = @truncate(mt_u128);
        const mt_hi: u64 = @truncate(mt_u128 >> 64);
        self.beginWeightCacheImpl(src_path, src_size, mt_lo, mt_hi, prefer_bf16);
    }

    pub fn beginWeightCacheStore(self: *Engine, store: *const st.Store, prefer_bf16: bool) void {
        self.last_wcache_status = .none;
        if (comptime builtin.os.tag == .windows) return;
        if (self.wcache != null) return;
        if (self.disable_weight_cache or std.c.getenv("ZFOLD_NO_WEIGHT_CACHE") != null) {
            self.last_wcache_status = .skipped;
            return;
        }
        if (store.cache_base_path.len == 0 or store.fingerprint_size == 0) return;
        self.beginWeightCacheImpl(
            store.cache_base_path,
            store.fingerprint_size,
            store.fingerprint_lo,
            store.fingerprint_hi,
            prefer_bf16,
        );
    }

    fn effectiveWeightCacheDir(self: *const Engine) ?[]const u8 {
        if (self.weight_cache_dir) |d| {
            if (d.len > 0) return d;
        }
        if (std.c.getenv("ZFOLD_WEIGHT_CACHE_DIR")) |p| {
            const s = std.mem.span(p);
            if (s.len > 0) return s;
        }
        return null;
    }

    fn beginWeightCacheImpl(
        self: *Engine,
        cache_base_path: []const u8,
        src_size: u64,
        mt_lo: u64,
        mt_hi: u64,
        prefer_bf16: bool,
    ) void {
        if (comptime builtin.os.tag == .windows) return;
        if (self.wcache != null) return;
        if (self.disable_weight_cache or std.c.getenv("ZFOLD_NO_WEIGHT_CACHE") != null) {
            self.last_wcache_status = .skipped;
            return;
        }

        comptime {
            std.debug.assert(@sizeOf(CacheHeader) == 256);
        }

        var threaded: std.Io.Threaded = .init_single_threaded;
        const io = threaded.io();

        const use_mpp = self.has_mpp and !self.disable_mpp;
        const use_cuda = self.dev.isCuda();
        const use_fp8 = self.isCudaFp8();
        const qmode: u32 = @backingInt(self.quant_mode);
        const flags: u32 = @as(u32, @intFromBool(prefer_bf16)) |
            (@as(u32, @intFromBool(use_mpp)) << 1) |
            (qmode << 2) |
            (@as(u32, @intFromBool(use_cuda)) << 5) |
            (@as(u32, @intFromBool(use_fp8)) << 6);

        const mode_str: []const u8 = switch (self.quant_mode) {
            .q8 => if (use_cuda) "q8_cuda" else if (use_mpp) "q8_mpp" else "q8",
            .q4 => if (use_cuda) "q4_cuda" else if (use_mpp) "q4_mpp" else "q4",
            .none => if (prefer_bf16)
                (if (use_cuda) (if (use_fp8) "bf16_fp8_cuda" else "bf16_cuda") else if (use_mpp) "bf16_mpp" else "bf16")
            else
                (if (use_cuda) "f32_cuda" else if (use_mpp) "f32_mpp" else "f32"),
        };

        const cache_path = if (self.effectiveWeightCacheDir()) |dir| blk: {
            std.Io.Dir.cwd().createDirPath(io, dir) catch return;
            const path_hash = wcacheHash("DIR", cache_base_path, 0, 0);
            const base_name = std.fs.path.basename(cache_base_path);
            break :blk std.fmt.allocPrint(std.heap.smp_allocator, "{s}/{x:0>16}_{s}.zfold_wcache_v1_{s}.bin", .{ dir, path_hash, base_name, mode_str }) catch return;
        } else std.fmt.allocPrint(std.heap.smp_allocator, "{s}.zfold_wcache_v1_{s}.bin", .{ cache_base_path, mode_str }) catch return;
        errdefer std.heap.smp_allocator.free(cache_path);
        const tmp_path = std.fmt.allocPrint(std.heap.smp_allocator, "{s}.tmp", .{cache_path}) catch return;
        errdefer std.heap.smp_allocator.free(tmp_path);

        if (self.rebuild_weight_cache) {
            wcacheUnlink(cache_path);
        }

        // Try replay path first (mmap + zero-copy MTLBuffer)
        replay_blk: {
            if (self.rebuild_weight_cache) break :replay_blk;
            const cfile = std.Io.Dir.cwd().openFile(io, cache_path, .{}) catch break :replay_blk;
            defer cfile.close(io);
            const cstat = cfile.stat(io) catch break :replay_blk;
            const page: usize = @max(std.heap.pageSize(), 16384);
            const fsize: usize = @intCast(cstat.size);
            if (fsize < 256 + 65536 or (fsize % page) != 0 or fsize > self.dev.max_buffer) break :replay_blk;

            const prot: std.posix.PROT = if (self.use_cpu or use_cuda) .{ .READ = true } else .{ .READ = true, .WRITE = true };
            const mapped = std.posix.mmap(
                null,
                fsize,
                prot,
                .{ .TYPE = .PRIVATE },
                cfile.handle,
                0,
            ) catch break :replay_blk;
            var keep_mapped = false;
            defer if (!keep_mapped) std.posix.munmap(mapped);

            const hdr: *const CacheHeader = @ptrCast(@alignCast(mapped.ptr));
            if (!std.mem.eql(u8, &hdr.magic, "ZFWCH001") or
                hdr.version != 1 or
                hdr.flags != flags or
                hdr.src_size != src_size or
                hdr.src_mtime_lo != mt_lo or
                hdr.src_mtime_hi != mt_hi) break :replay_blk;

            const table_bytes = std.math.mul(usize, @intCast(hdr.entry_count), @sizeOf(CacheEntry)) catch break :replay_blk;
            const table_end = std.math.add(usize, @intCast(hdr.table_off), table_bytes) catch break :replay_blk;
            if (hdr.table_off < 256 or (hdr.table_off % 8) != 0 or hdr.payload_end > hdr.table_off or table_end + 65536 > fsize) break :replay_blk;

            const buf: metal.Buffer = if (self.use_cpu)
                .{ .obj = null, .ptr = mapped.ptr, .len = mapped.len, .base_off = 0, .cpu_alloc_len = 0, .is_sub = true }
            else if (self.dev.cuda_dev) |cdev| blk: {
                // Single-slab VRAM allocation + chunked async bulk HtoD upload
                const upload_len: usize = @intCast(@max(hdr.payload_end, 256));
                var d: metal.Diag = .{};
                const slab = self.dev.bufferUninit(upload_len, &d) catch break :replay_blk;
                errdefer slab.deinit();
                const chunk_sz: usize = 64 * 1024 * 1024;
                var off: usize = 0;
                while (off < upload_len) {
                    const n = @min(chunk_sz, upload_len - off);
                    cdev.uploadAsync(slab.cuda_buf.?.dev_ptr + off, mapped.ptr + off, n, &d) catch break :replay_blk;
                    off += n;
                }
                cdev.sync(&d) catch break :replay_blk;
                slab.cuda_buf.?.read_only = true;
                slab.cuda_buf.?.host_dirty = false;
                slab.cuda_buf.?.dev_dirty = false;
                slab.cuda_buf.?.host_ro_ptr = mapped.ptr;
                break :blk slab;
            } else blk: {
                if (comptime !metal.enabled) break :replay_blk;
                var d: metal.Diag = .{};
                break :blk self.dev.bufferNoCopy(mapped.ptr, mapped.len, &d) catch break :replay_blk;
            };
            errdefer buf.deinit();

            const entries_ptr: [*]const CacheEntry = @ptrCast(@alignCast(mapped.ptr + @as(usize, @intCast(hdr.table_off))));
            const state = std.heap.smp_allocator.create(WeightCacheState) catch break :replay_blk;
            state.* = .{
                .mode = .replay,
                .cache_path = cache_path,
                .tmp_path = tmp_path,
                .flags = flags,
                .src_size = src_size,
                .src_mtime_lo = mt_lo,
                .src_mtime_hi = mt_hi,
                .arena_buf = buf,
                .replay_entries = entries_ptr[0..@intCast(hdr.entry_count)],
            };
            self.weight_cache_arenas.append(std.heap.smp_allocator, .{ .buf = buf, .mapped = mapped }) catch {
                std.heap.smp_allocator.destroy(state);
                break :replay_blk;
            };
            keep_mapped = true;
            self.wcache = state;
            return;
        }

        // Fall back to record path
        const tfile = std.Io.Dir.cwd().createFile(io, tmp_path, .{}) catch {
            std.heap.smp_allocator.free(tmp_path);
            std.heap.smp_allocator.free(cache_path);
            return;
        };
        const state = std.heap.smp_allocator.create(WeightCacheState) catch {
            tfile.close(io);
            wcacheUnlink(tmp_path);
            std.heap.smp_allocator.free(tmp_path);
            std.heap.smp_allocator.free(cache_path);
            return;
        };
        state.* = .{
            .mode = .record,
            .cache_path = cache_path,
            .tmp_path = tmp_path,
            .flags = flags,
            .src_size = src_size,
            .src_mtime_lo = mt_lo,
            .src_mtime_hi = mt_hi,
            .file = tfile,
        };
        self.wcache = state;
    }

    pub fn endWeightCache(self: *Engine) void {
        const state = self.wcache orelse return;
        self.wcache = null;
        defer state.deinit();

        if (state.mode == .replay) {
            if (state.replay_failed or state.cursor != state.replay_entries.len) {
                wcacheUnlink(state.cache_path);
                self.last_wcache_status = .skipped;
            } else {
                self.last_wcache_status = .hit;
            }
            return;
        }

        // Record mode finalize
        const f = state.file orelse return;
        var threaded: std.Io.Threaded = .init_single_threaded;
        const io = threaded.io();
        if (state.record_failed) {
            f.close(io);
            state.file = null;
            wcacheUnlink(state.tmp_path);
            self.last_wcache_status = .skipped;
            return;
        }

        const payload_end = state.write_off;
        const table_off = std.mem.alignForward(u64, payload_end, 256);
        const table_bytes = std.mem.sliceAsBytes(state.entries.items);
        f.writePositionalAll(io, table_bytes, table_off) catch {
            f.close(io);
            state.file = null;
            wcacheUnlink(state.tmp_path);
            self.last_wcache_status = .skipped;
            return;
        };

        const page: u64 = @intCast(@max(std.heap.pageSize(), 16384));
        const total_size = std.mem.alignForward(u64, table_off + table_bytes.len + 65536, page);
        if (total_size > self.dev.max_buffer) {
            f.close(io);
            state.file = null;
            wcacheUnlink(state.tmp_path);
            self.last_wcache_status = .skipped;
            return;
        }
        var zoff = table_off + table_bytes.len;
        const zeros: [16384]u8 = @splat(0);
        while (zoff < total_size) {
            const chunk: usize = @intCast(@min(total_size - zoff, zeros.len));
            f.writePositionalAll(io, zeros[0..chunk], zoff) catch {
                f.close(io);
                state.file = null;
                wcacheUnlink(state.tmp_path);
                self.last_wcache_status = .skipped;
                return;
            };
            zoff += chunk;
        }

        const hdr = CacheHeader{
            .flags = state.flags,
            .src_size = state.src_size,
            .src_mtime_lo = state.src_mtime_lo,
            .src_mtime_hi = state.src_mtime_hi,
            .entry_count = state.entries.items.len,
            .table_off = table_off,
            .payload_end = payload_end,
        };
        f.writePositionalAll(io, std.mem.asBytes(&hdr), 0) catch {
            f.close(io);
            state.file = null;
            wcacheUnlink(state.tmp_path);
            self.last_wcache_status = .skipped;
            return;
        };
        f.close(io);
        state.file = null;
        if (!wcacheRename(state.tmp_path, state.cache_path)) {
            wcacheUnlink(state.tmp_path);
            self.last_wcache_status = .skipped;
            return;
        }
        self.last_wcache_status = .built;
    }

    pub fn abortWeightCache(self: *Engine) void {
        const state = self.wcache orelse return;
        self.wcache = null;
        if (state.mode == .record) {
            if (state.file) |f| {
                var threaded: std.Io.Threaded = .init_single_threaded;
                f.close(threaded.io());
                state.file = null;
            }
            wcacheUnlink(state.tmp_path);
        }
        state.deinit();
    }

    fn wcacheReplayNext(self: *Engine, tag: u64) ?CacheEntry {
        const state = self.wcache orelse return null;
        if (state.mode != .replay or state.replay_failed) return null;
        if (state.cursor >= state.replay_entries.len) {
            state.replay_failed = true;
            return null;
        }
        const e = state.replay_entries[state.cursor];
        if (e.tag_hash != tag) {
            state.replay_failed = true;
            return null;
        }
        state.cursor += 1;
        return e;
    }

    fn wcacheRecordBuf(self: *Engine, tag: u64, buf: metal.Buffer, scales: ?metal.Buffer, kind: WeightKind, n_groups: u32) void {
        const state = self.wcache orelse return;
        if (state.mode != .record or state.record_failed) return;
        const f = state.file orelse return;
        var threaded: std.Io.Threaded = .init_single_threaded;
        const io = threaded.io();

        const off = std.mem.alignForward(u64, state.write_off, 256);
        f.writePositionalAll(io, buf.slice(u8)[0..buf.len], off) catch {
            if (self.dev.isCuda()) buf.dropHostShadowReadOnly();
            state.record_failed = true;
            return;
        };
        if (self.dev.isCuda()) buf.dropHostShadowReadOnly();
        var next_off = off + buf.len;
        var sc_off: u64 = 0;
        var sc_len: u64 = 0;
        if (scales) |sb| {
            sc_off = std.mem.alignForward(u64, next_off, 256);
            f.writePositionalAll(io, sb.slice(u8)[0..sb.len], sc_off) catch {
                if (self.dev.isCuda()) sb.dropHostShadowReadOnly();
                state.record_failed = true;
                return;
            };
            if (self.dev.isCuda()) sb.dropHostShadowReadOnly();
            sc_len = sb.len;
            next_off = sc_off + sb.len;
        }
        state.entries.append(std.heap.smp_allocator, .{
            .tag_hash = tag,
            .byte_off = off,
            .byte_len = buf.len,
            .scales_off = sc_off,
            .scales_len = sc_len,
            .kind = @backingInt(kind),
            .n_groups = n_groups,
        }) catch {
            state.record_failed = true;
            return;
        };
        state.write_off = next_off;
    }

    /// Concatenates contiguous `.bf16` weights along output rows into a single GPU buffer
    /// for fused Pairformer / Diffusion projections (`fc1+fc2`, `p_in+g_in`, `q+k+v+g`, `tok_all_gates`).
    /// Does not double-count `self.weight_bytes`.
    pub fn concatBf16Weights(self: *Engine, weights: []const WeightBuf) !?WeightBuf {
        if ((!self.has_mpp and !self.dev.isCuda()) or self.use_cpu or weights.len == 0) return null;
        var total_bytes: usize = 0;
        for (weights) |w| {
            if (w.kind != .bf16) return null;
            total_bytes += w.buf.len;
        }
        if (total_bytes == 0) return null;
        const wtag = wcacheHash("CAT", "", weights.len, total_bytes);
        if (self.wcacheReplayNext(wtag)) |e| {
            const arena = self.wcache.?.arena_buf.?;
            return .{ .buf = arena.sub(@intCast(e.byte_off), @intCast(e.byte_len)), .kind = .bf16 };
        }
        const buf = try self.dev.bufferUninit(total_bytes, &self.diag);
        errdefer buf.deinit();
        if (self.dev.cuda_dev) |cdev| {
            const dst_ptr = buf.cuda_buf.?.dev_ptr + buf.base_off;
            var off: usize = 0;
            var dto_ok = true;
            for (weights) |w| {
                const src_ptr = w.buf.cudaDevicePtr(0, false);
                cdev.copyDtoDAsync(dst_ptr + off, src_ptr, w.buf.len, &self.diag) catch {
                    dto_ok = false;
                    break;
                };
                off += w.buf.len;
            }
            if (dto_ok) {
                try cdev.sync(&self.diag);
                buf.cuda_buf.?.read_only = true;
                buf.cuda_buf.?.host_dirty = false;
                buf.cuda_buf.?.dev_dirty = false;
                self.wcacheRecordBuf(wtag, buf, null, .bf16, 0);
                return .{ .buf = buf, .kind = .bf16 };
            }
        }
        const dst = buf.slice(u8)[0..total_bytes];
        var off: usize = 0;
        for (weights) |w| {
            const src = w.buf.slice(u8)[0..w.buf.len];
            @memcpy(dst[off .. off + src.len], src);
            off += src.len;
        }
        buf.freezeWeight();
        self.wcacheRecordBuf(wtag, buf, null, .bf16, 0);
        return .{ .buf = buf, .kind = .bf16 };
    }

    pub fn adalnPresigF32(
        self: *const Engine,
        enc: *const metal.Encoder,
        a: metal.Buffer,
        scale_sig: metal.Buffer,
        bias: metal.Buffer,
        out: metal.Buffer,
        rows: u32,
        dim: u32,
        eps: f32,
    ) void {
        if (rows == 0 or dim == 0) return;
        enc.setPipeline(self.p_cuda_adaln_presig_f32);
        enc.setBufferRo(a, 0, 0);
        enc.setBufferRo(scale_sig, 0, 1);
        enc.setBufferRo(bias, 0, 2);
        enc.setBuffer(out, 0, 3);
        enc.setValue(rows, 4);
        enc.setValue(dim, 5);
        enc.setValue(eps, 6);
        enc.dispatchGroups(.{ .width = rows }, .{ .width = normThreads(dim) });
    }

    pub fn adalnApplyF32(
        self: *const Engine,
        enc: *const metal.Encoder,
        a: metal.Buffer,
        sb: metal.Buffer,
        out: metal.Buffer,
        rows: u32,
        dim: u32,
        eps: f32,
    ) void {
        if (rows == 0 or dim == 0) return;
        enc.setPipeline(self.p_cuda_adaln_apply_f32);
        enc.setBufferRo(a, 0, 0);
        enc.setBufferRo(sb, 0, 1);
        enc.setBuffer(out, 0, 2);
        enc.setValue(rows, 3);
        enc.setValue(dim, 4);
        enc.setValue(eps, 5);
        enc.dispatchGroups(.{ .width = rows }, .{ .width = normThreads(dim) });
    }

    pub fn gatedAddF32Off(
        self: *const Engine,
        enc: *const metal.Encoder,
        dst: metal.Buffer,
        gate_sig: metal.Buffer,
        gate_byte_off: usize,
        delta: metal.Buffer,
        n: u32,
    ) void {
        if (n == 0) return;
        enc.setPipeline(self.p_cuda_gated_add_f32);
        enc.setBuffer(dst, 0, 0);
        enc.setBufferRo(gate_sig, gate_byte_off, 1);
        enc.setBufferRo(delta, 0, 2);
        enc.setValue(n, 3);
        const dst_ptr = dst.cudaDevicePtr(0, true);
        const gate_ptr = gate_sig.cudaDevicePtr(gate_byte_off, false);
        const del_ptr = delta.cudaDevicePtr(0, false);
        const vec_ok = (n & 3) == 0 and ((dst_ptr | gate_ptr | del_ptr) & 15) == 0;
        const nt: u32 = if (vec_ok) (n >> 2) else n;
        enc.dispatchThreads(.{ .width = nt }, .{ .width = @min(nt, 256) });
    }

    pub fn biasSigmoidSplitF32(
        self: *const Engine,
        enc: *const metal.Encoder,
        raw: metal.Buffer,
        bias: metal.Buffer,
        out_sig: metal.Buffer,
        T: u32,
        n_blocks: u32,
        dim: u32,
    ) void {
        const total: usize = @as(usize, T) * n_blocks * dim;
        if (total == 0) return;
        enc.setPipeline(self.p_cuda_bias_sigmoid_split_f32);
        enc.setBufferRo(raw, 0, 0);
        enc.setBufferRo(bias, 0, 1);
        enc.setBuffer(out_sig, 0, 2);
        enc.setValue(T, 3);
        enc.setValue(n_blocks, 4);
        enc.setValue(dim, 5);
        enc.dispatchThreads(.{ .width = total }, .{ .width = @min(total, 256) });
    }

    pub fn layerNormToBf16Cuda(
        self: *const Engine,
        enc: *const metal.Encoder,
        x: metal.Buffer,
        w: ?metal.Buffer,
        b: ?metal.Buffer,
        y_bf16: metal.Buffer,
        rows: u32,
        dim: u32,
        eps: f32,
    ) void {
        if (rows == 0 or dim == 0) return;
        const flags: u32 = (@as(u32, @intFromBool(w != null))) | (@as(u32, @intFromBool(b != null)) << 1);
        enc.setPipeline(self.p_cuda_ln_f32_to_bf16);
        enc.setBufferRo(x, 0, 0);
        enc.setBufferRo(w orelse self.dummy, 0, 1);
        enc.setBufferRo(b orelse self.dummy, 0, 2);
        enc.setBuffer(y_bf16, 0, 3);
        enc.setValue(NormParams{ .rows = rows, .dim = dim, .eps = eps, .flags = flags }, 4);
        enc.dispatchGroups(.{ .width = rows }, .{ .width = normThreads(dim) });
    }

    pub fn pairBiasBf16Cuda(
        self: *const Engine,
        enc: *const metal.Encoder,
        x_bf16: metal.Buffer,
        w_bf16: WeightBuf,
        out_bf16: metal.Buffer,
        T: u32,
        C: u32,
        H: u32,
        stride: u32,
        swap: bool,
    ) void {
        const tt = T * T;
        if (tt == 0 or H == 0) return;
        enc.setPipeline(self.p_cuda_pair_bias_bf16);
        enc.setBufferRo(x_bf16, 0, 0);
        enc.setBufferRo(w_bf16.buf, 0, 1);
        enc.setBuffer(out_bf16, 0, 2);
        enc.setValue(T, 3);
        enc.setValue(C, 4);
        enc.setValue(H, 5);
        enc.setValue(stride, 6);
        enc.setValue(@as(u32, @intFromBool(swap)), 7);
        enc.dispatchGroups(.{ .width = (tt + 3) / 4 }, .{ .width = 128 });
    }

    pub fn gemmBf16InCuda(
        self: *const Engine,
        x_bf16: metal.Buffer,
        w_bf16: WeightBuf,
        y: metal.Buffer,
        m: u32,
        n: u32,
        k: u32,
        out_bf16: bool,
        accumulate: bool,
    ) bool {
        const cdev = self.dev.cuda_dev orelse return false;
        if (!cdev.hasCublas() or w_bf16.kind != .bf16) return false;
        const x_ptr = x_bf16.cudaDevicePtr(0, false);
        const w_ptr = w_bf16.buf.cudaDevicePtr(0, false);
        const y_ptr = y.cudaDevicePtr(0, true);
        if (out_bf16) {
            return cdev.gemmBf16OutBf16(m, n, k, w_ptr, x_ptr, y_ptr, accumulate);
        }
        return cdev.gemmBf16(m, n, k, w_ptr, x_ptr, y_ptr, accumulate);
    }

    pub fn f32ToF16Cuda(self: *const Engine, enc: *const metal.Encoder, src: metal.Buffer, dst: metal.Buffer, n: u32) void {
        if (n == 0) return;
        const n4 = (n + 3) / 4;
        enc.setPipeline(self.p_cuda_f32_to_f16_vec);
        enc.setBufferRo(src, 0, 0);
        enc.setBuffer(dst, 0, 1);
        enc.setValue(n, 2);
        enc.dispatchGroups(.{ .width = (n4 + 255) / 256 }, .{ .width = 256 });
    }

    pub fn f16ToF32Cuda(self: *const Engine, enc: *const metal.Encoder, src: metal.Buffer, dst: metal.Buffer, n: u32) void {
        if (n == 0) return;
        const n4 = (n + 3) / 4;
        enc.setPipeline(self.p_cuda_f16_to_f32_vec);
        enc.setBufferRo(src, 0, 0);
        enc.setBuffer(dst, 0, 1);
        enc.setValue(n, 2);
        enc.dispatchGroups(.{ .width = (n4 + 255) / 256 }, .{ .width = 256 });
    }

    pub fn gemmBf16AccumF16C128Cuda(
        self: *const Engine,
        enc: *const metal.Encoder,
        x_bf16: metal.Buffer,
        w_bf16: WeightBuf,
        z_f16: metal.Buffer,
        rows: u32,
    ) void {
        if (rows == 0) return;
        enc.setPipeline(self.p_cuda_gemm_bf16_accum_f16_c128);
        enc.setBufferRo(x_bf16, 0, 0);
        enc.setBufferRo(w_bf16.buf, 0, 1);
        enc.setBuffer(z_f16, 0, 2);
        enc.setValue(rows, 3);
        enc.dispatchGroups(.{ .width = (rows + 63) / 64 }, .{ .width = 128 });
    }

    pub fn f32ToBf16Cuda(self: *const Engine, enc: *const metal.Encoder, src: metal.Buffer, dst: metal.Buffer, n: u32) void {
        if (n == 0) return;
        const n4 = (n + 3) / 4;
        enc.setPipeline(self.p_f32_to_bf16_vec);
        enc.setBufferRo(src, 0, 0);
        enc.setBuffer(dst, 0, 1);
        enc.setValue(n, 2);
        enc.dispatchGroups(.{ .width = (n4 + 255) / 256 }, .{ .width = 256 });
    }

    pub fn bf16ToF32Cuda(self: *const Engine, enc: *const metal.Encoder, src: metal.Buffer, dst: metal.Buffer, n: u32) void {
        if (n == 0) return;
        const n4 = (n + 3) / 4;
        enc.setPipeline(self.p_bf16_to_f32_vec);
        enc.setBufferRo(src, 0, 0);
        enc.setBuffer(dst, 0, 1);
        enc.setValue(n, 2);
        enc.dispatchGroups(.{ .width = (n4 + 255) / 256 }, .{ .width = 256 });
    }

    pub fn fusedPairTransitionCuda(
        self: *const Engine,
        enc: *const metal.Encoder,
        x: metal.Buffer,
        ln_w: ?metal.Buffer,
        ln_b: ?metal.Buffer,
        fc1_w: WeightBuf,
        fc2_w: WeightBuf,
        fc3_w: WeightBuf,
        rows: u32,
        hidden: u32,
        eps: f32,
        x_is_bf16: bool,
    ) void {
        if (rows == 0) return;
        const ln_flags: u32 = (@as(u32, @intFromBool(ln_w != null))) | (@as(u32, @intFromBool(ln_b != null)) << 1);
        enc.setPipeline(if (x_is_bf16) self.p_cuda_fused_pair_transition_bf16_zbf16_c128 else self.p_cuda_fused_pair_transition_bf16_c128);
        enc.setBuffer(x, 0, 0);
        enc.setBufferRo(ln_w orelse self.dummy, 0, 1);
        enc.setBufferRo(ln_b orelse self.dummy, 0, 2);
        enc.setBufferRo(fc1_w.buf, 0, 3);
        enc.setBufferRo(fc2_w.buf, 0, 4);
        enc.setBufferRo(fc3_w.buf, 0, 5);
        enc.setValue(rows, 6);
        enc.setValue(hidden, 7);
        enc.setValue(eps, 8);
        enc.setValue(ln_flags, 9);
        enc.dispatchGroups(.{ .width = (rows + 63) / 64 }, .{ .width = 128 });
    }

    pub fn fusedTriMulCuda(
        self: *const Engine,
        enc: *const metal.Encoder,
        z: metal.Buffer,
        pair_mask: ?metal.Buffer,
        ln_in_w: ?metal.Buffer,
        ln_in_b: ?metal.Buffer,
        p_in_w: WeightBuf,
        g_in_w: WeightBuf,
        g_out_w: WeightBuf,
        ln_out_w: ?metal.Buffer,
        ln_out_b: ?metal.Buffer,
        p_out_w: WeightBuf,
        t2_scratch: metal.Buffer,
        T: u32,
        outgoing: bool,
        eps: f32,
        z_is_bf16: bool,
    ) bool {
        const cdev = self.dev.cuda_dev orelse return false;
        if (!cdev.hasCublasStridedBatched() or cdev.cc_major < 8 or T == 0 or T > 1024) return false;
        const Tp = std.mem.alignForward(u32, T, 8);
        const plane_elems: usize = @as(usize, Tp) * Tp;
        const a_ch_bytes: usize = 128 * plane_elems * 2;
        const total_bytes: usize = a_ch_bytes * 4; // 2B a_ch + 2B b_ch + 4B o_ch
        var tmp_diag: metal.Diag = .{};
        const base_ptr = cdev.ensureScratchTri(total_bytes, &tmp_diag) catch return false;
        const a_ch_ptr = base_ptr;
        const b_ch_ptr = base_ptr + a_ch_bytes;
        const o_ch_ptr = base_ptr + 2 * a_ch_bytes;

        const flags_in: u32 = (@as(u32, @intFromBool(ln_in_w != null))) |
            (@as(u32, @intFromBool(ln_in_b != null)) << 1) |
            (@as(u32, @intFromBool(pair_mask != null)) << 2);
        enc.setPipeline(if (z_is_bf16) self.p_cuda_fused_tri_mul_in_bf16_zbf16_c128 else self.p_cuda_fused_tri_mul_in_bf16_c128);
        enc.setBufferRo(z, 0, 0);
        enc.setBufferRo(pair_mask orelse self.dummy, 0, 1);
        enc.setBufferRo(ln_in_w orelse self.dummy, 0, 2);
        enc.setBufferRo(ln_in_b orelse self.dummy, 0, 3);
        enc.setBufferRo(p_in_w.buf, 0, 4);
        enc.setBufferRo(g_in_w.buf, 0, 5);
        enc.setBufferRo(g_out_w.buf, 0, 6);
        @memcpy(cdev.enc.slots[7][0..@sizeOf(u64)], std.mem.asBytes(&a_ch_ptr));
        @memcpy(cdev.enc.slots[8][0..@sizeOf(u64)], std.mem.asBytes(&b_ch_ptr));
        enc.setBuffer(t2_scratch, 0, 9);
        enc.setValue(T, 10);
        enc.setValue(Tp, 11);
        enc.setValue(eps, 12);
        enc.setValue(flags_in, 13);
        enc.dispatchGroups(.{ .width = (Tp * Tp + 63) / 64 }, .{ .width = 128 });

        const stride: i64 = @intCast(plane_elems);
        const use_o16 = cdev.gemmBf16StridedBatchedOutBf16(outgoing, !outgoing, Tp, Tp, Tp, b_ch_ptr, stride, a_ch_ptr, stride, o_ch_ptr, stride, 128);
        if (!use_o16) {
            if (z_is_bf16) return false;
            if (!cdev.gemmBf16StridedBatched(outgoing, !outgoing, Tp, Tp, Tp, b_ch_ptr, stride, a_ch_ptr, stride, o_ch_ptr, stride, 128)) {
                return false;
            }
        }

        const flags_out: u32 = (@as(u32, @intFromBool(ln_out_w != null))) | (@as(u32, @intFromBool(ln_out_b != null)) << 1);
        enc.setPipeline(if (use_o16) (if (z_is_bf16) self.p_cuda_fused_tri_mul_out_bf16_o16_zbf16_c128 else self.p_cuda_fused_tri_mul_out_bf16_o16_c128) else self.p_cuda_fused_tri_mul_out_bf16_c128);
        @memcpy(cdev.enc.slots[0][0..@sizeOf(u64)], std.mem.asBytes(&o_ch_ptr));
        enc.setBufferRo(ln_out_w orelse self.dummy, 0, 1);
        enc.setBufferRo(ln_out_b orelse self.dummy, 0, 2);
        enc.setBufferRo(p_out_w.buf, 0, 3);
        enc.setBufferRo(t2_scratch, 0, 4);
        enc.setBuffer(z, 0, 5);
        enc.setValue(T, 6);
        enc.setValue(Tp, 7);
        enc.setValue(eps, 8);
        enc.setValue(flags_out, 9);
        const out_rows: u32 = if (use_o16) Tp * Tp else T * T;
        enc.dispatchGroups(.{ .width = (out_rows + 63) / 64 }, .{ .width = 128 });
        return true;
    }

    pub fn quantizeBf16ToFp8(self: *Engine, w_bf16: WeightBuf) !?Fp8Weight {
        if (!self.isCudaFp8() or w_bf16.kind != .bf16) return null;
        const n_elems: usize = w_bf16.buf.len / 2;
        if (n_elems == 0 or n_elems > std.math.maxInt(u32)) return null;
        const wtag = wcacheHash("FP8", "", n_elems, 0);
        if (self.wcacheReplayNext(wtag)) |e| {
            const arena = self.wcache.?.arena_buf.?;
            return .{
                .buf = arena.sub(@intCast(e.byte_off), @intCast(e.byte_len)),
                .alpha = arena.sub(@intCast(e.scales_off), @intCast(e.scales_len)),
            };
        }
        const buf = try self.dev.bufferUninit(n_elems, &self.diag);
        errdefer buf.deinit();
        const alpha = try self.dev.bufferUninit(@sizeOf(f32), &self.diag);
        errdefer alpha.deinit();
        const cb = try self.dev.commandBuffer(&self.diag);
        const enc = try cb.encoder(&self.diag);
        enc.setPipeline(self.p_cuda_bf16_to_e4m3_tensor);
        enc.setBufferRo(w_bf16.buf, 0, 0);
        enc.setBuffer(buf, 0, 1);
        enc.setBuffer(alpha, 0, 2);
        enc.setValue(@as(u32, @intCast(n_elems)), 3);
        enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
        enc.end();
        cb.commit();
        if (self.wcache != null) try cb.wait(&self.diag);
        if (buf.cuda_buf) |b| b.read_only = true;
        if (alpha.cuda_buf) |a| a.read_only = true;
        self.wcacheRecordBuf(wtag, buf, alpha, .f32, 0);
        return .{ .buf = buf, .alpha = alpha };
    }

    pub fn fusedPairTransitionFp8HybridCuda(
        self: *const Engine,
        enc: *const metal.Encoder,
        x: metal.Buffer,
        ln_w: ?metal.Buffer,
        ln_b: ?metal.Buffer,
        fc1_fp8: Fp8Weight,
        fc2_fp8: Fp8Weight,
        fc3_w: WeightBuf,
        rows: u32,
        hidden: u32,
        eps: f32,
        x_is_bf16: bool,
    ) void {
        if (rows == 0) return;
        const ln_flags: u32 = (@as(u32, @intFromBool(ln_w != null))) | (@as(u32, @intFromBool(ln_b != null)) << 1);
        enc.setPipeline(if (x_is_bf16) self.p_cuda_fused_pair_transition_fp8_hybrid_zbf16_c128 else self.p_cuda_fused_pair_transition_fp8_hybrid_c128);
        enc.setBuffer(x, 0, 0);
        enc.setBufferRo(ln_w orelse self.dummy, 0, 1);
        enc.setBufferRo(ln_b orelse self.dummy, 0, 2);
        enc.setBufferRo(fc1_fp8.buf, 0, 3);
        enc.setBufferRo(fc1_fp8.alpha, 0, 4);
        enc.setBufferRo(fc2_fp8.buf, 0, 5);
        enc.setBufferRo(fc2_fp8.alpha, 0, 6);
        enc.setBufferRo(fc3_w.buf, 0, 7);
        enc.setValue(rows, 8);
        enc.setValue(hidden, 9);
        enc.setValue(eps, 10);
        enc.setValue(ln_flags, 11);
        enc.dispatchGroups(.{ .width = (rows + 63) / 64 }, .{ .width = 128 });
    }

    pub fn fusedTriMulFp8Cuda(
        self: *const Engine,
        enc: *const metal.Encoder,
        z: metal.Buffer,
        pair_mask: ?metal.Buffer,
        ln_in_w: ?metal.Buffer,
        ln_in_b: ?metal.Buffer,
        p_in_fp8: Fp8Weight,
        g_in_fp8: Fp8Weight,
        g_out_fp8: Fp8Weight,
        ln_out_w: ?metal.Buffer,
        ln_out_b: ?metal.Buffer,
        p_out_w: WeightBuf,
        t2_scratch: metal.Buffer,
        T: u32,
        outgoing: bool,
        eps: f32,
        z_is_bf16: bool,
    ) bool {
        const cdev = self.dev.cuda_dev orelse return false;
        if (!cdev.hasCublasStridedBatched() or T == 0 or T > 1024) return false;
        const Tp = std.mem.alignForward(u32, T, 8);
        const plane_elems: usize = @as(usize, Tp) * Tp;
        const a_ch_bytes: usize = 128 * plane_elems * 2;
        const total_bytes: usize = a_ch_bytes * 4;
        var tmp_diag: metal.Diag = .{};
        const base_ptr = cdev.ensureScratchTri(total_bytes, &tmp_diag) catch return false;
        const a_ch_ptr = base_ptr;
        const b_ch_ptr = base_ptr + a_ch_bytes;
        const o_ch_ptr = base_ptr + 2 * a_ch_bytes;

        const flags_in: u32 = (@as(u32, @intFromBool(ln_in_w != null))) |
            (@as(u32, @intFromBool(ln_in_b != null)) << 1) |
            (@as(u32, @intFromBool(pair_mask != null)) << 2);
        enc.setPipeline(if (z_is_bf16) self.p_cuda_fused_tri_mul_in_fp8_zbf16_c128 else self.p_cuda_fused_tri_mul_in_fp8_c128);
        enc.setBufferRo(z, 0, 0);
        enc.setBufferRo(pair_mask orelse self.dummy, 0, 1);
        enc.setBufferRo(ln_in_w orelse self.dummy, 0, 2);
        enc.setBufferRo(ln_in_b orelse self.dummy, 0, 3);
        enc.setBufferRo(p_in_fp8.buf, 0, 4);
        enc.setBufferRo(p_in_fp8.alpha, 0, 5);
        enc.setBufferRo(g_in_fp8.buf, 0, 6);
        enc.setBufferRo(g_in_fp8.alpha, 0, 7);
        enc.setBufferRo(g_out_fp8.buf, 0, 8);
        enc.setBufferRo(g_out_fp8.alpha, 0, 9);
        @memcpy(cdev.enc.slots[10][0..@sizeOf(u64)], std.mem.asBytes(&a_ch_ptr));
        @memcpy(cdev.enc.slots[11][0..@sizeOf(u64)], std.mem.asBytes(&b_ch_ptr));
        enc.setBuffer(t2_scratch, 0, 12);
        enc.setValue(T, 13);
        enc.setValue(Tp, 14);
        enc.setValue(eps, 15);
        enc.setValue(flags_in, 16);
        enc.dispatchGroups(.{ .width = (Tp * Tp + 63) / 64 }, .{ .width = 128 });

        const stride: i64 = @intCast(plane_elems);
        const use_o16 = cdev.gemmBf16StridedBatchedOutBf16(outgoing, !outgoing, Tp, Tp, Tp, b_ch_ptr, stride, a_ch_ptr, stride, o_ch_ptr, stride, 128);
        if (!use_o16) {
            if (z_is_bf16) return false;
            if (!cdev.gemmBf16StridedBatched(outgoing, !outgoing, Tp, Tp, Tp, b_ch_ptr, stride, a_ch_ptr, stride, o_ch_ptr, stride, 128)) {
                return false;
            }
        }

        const flags_out: u32 = (@as(u32, @intFromBool(ln_out_w != null))) | (@as(u32, @intFromBool(ln_out_b != null)) << 1);
        enc.setPipeline(if (use_o16) (if (z_is_bf16) self.p_cuda_fused_tri_mul_out_e4m3t2_o16_zbf16_c128 else self.p_cuda_fused_tri_mul_out_e4m3t2_o16_c128) else self.p_cuda_fused_tri_mul_out_e4m3t2_bf16_c128);
        @memcpy(cdev.enc.slots[0][0..@sizeOf(u64)], std.mem.asBytes(&o_ch_ptr));
        enc.setBufferRo(ln_out_w orelse self.dummy, 0, 1);
        enc.setBufferRo(ln_out_b orelse self.dummy, 0, 2);
        enc.setBufferRo(p_out_w.buf, 0, 3);
        enc.setBufferRo(t2_scratch, 0, 4);
        enc.setBuffer(z, 0, 5);
        enc.setValue(T, 6);
        enc.setValue(Tp, 7);
        enc.setValue(eps, 8);
        enc.setValue(flags_out, 9);
        const out_rows: u32 = if (use_o16) Tp * Tp else T * T;
        enc.dispatchGroups(.{ .width = (out_rows + 63) / 64 }, .{ .width = 128 });
        return true;
    }

    pub fn fusedGridInCudaH4D32(
        self: *const Engine,
        enc: *const metal.Encoder,
        z: metal.Buffer,
        ln_w: ?metal.Buffer,
        ln_b: ?metal.Buffer,
        qkvg_w: WeightBuf,
        bias_w: WeightBuf,
        qkvg_h_out: metal.Buffer,
        bias_h_out: metal.Buffer,
        T: u32,
        stride: u32,
        starting: bool,
        eps: f32,
        z_is_bf16: bool,
    ) void {
        const tt = T * T;
        if (tt == 0) return;
        const ln_flags: u32 = (@as(u32, @intFromBool(ln_w != null))) | (@as(u32, @intFromBool(ln_b != null)) << 1);
        enc.setPipeline(if (z_is_bf16) self.p_cuda_fused_grid_in_bf16_zbf16_c128_h4d32 else self.p_cuda_fused_grid_in_bf16_c128_h4d32);
        enc.setBufferRo(z, 0, 0);
        enc.setBufferRo(ln_w orelse self.dummy, 0, 1);
        enc.setBufferRo(ln_b orelse self.dummy, 0, 2);
        enc.setBufferRo(qkvg_w.buf, 0, 3);
        enc.setBufferRo(bias_w.buf, 0, 4);
        enc.setBuffer(qkvg_h_out, 0, 5);
        enc.setBuffer(bias_h_out, 0, 6);
        enc.setValue(T, 7);
        enc.setValue(stride, 8);
        enc.setValue(@as(u32, @intFromBool(starting)), 9);
        enc.setValue(eps, 10);
        enc.setValue(ln_flags, 11);
        enc.dispatchGroups(.{ .width = (tt + 63) / 64 }, .{ .width = 128 });
    }

    pub fn fusedPairBiasCudaH16(
        self: *const Engine,
        enc: *const metal.Encoder,
        z: metal.Buffer,
        ln_w: ?metal.Buffer,
        ln_b: ?metal.Buffer,
        w_bias: WeightBuf,
        b_bias: ?metal.Buffer,
        out_f32: metal.Buffer,
        rows: u32,
        eps: f32,
        z_is_bf16: bool,
    ) void {
        if (rows == 0) return;
        const flags: u32 = (@as(u32, @intFromBool(ln_w != null))) |
            (@as(u32, @intFromBool(ln_b != null)) << 1) |
            (@as(u32, @intFromBool(b_bias != null)) << 2);
        enc.setPipeline(if (z_is_bf16) self.p_cuda_fused_pair_bias_zbf16_c128_h16 else self.p_cuda_fused_pair_bias_c128_h16);
        enc.setBufferRo(z, 0, 0);
        enc.setBufferRo(ln_w orelse self.dummy, 0, 1);
        enc.setBufferRo(ln_b orelse self.dummy, 0, 2);
        enc.setBufferRo(w_bias.buf, 0, 3);
        enc.setBufferRo(b_bias orelse self.dummy, 0, 4);
        enc.setBuffer(out_f32, 0, 5);
        enc.setValue(rows, 6);
        enc.setValue(eps, 7);
        enc.setValue(flags, 8);
        enc.dispatchGroups(.{ .width = (rows + 63) / 64 }, .{ .width = 128 });
    }

    pub fn triAttnHeadBf16D32Cuda(
        self: *const Engine,
        enc: *const metal.Encoder,
        qkvg_h: metal.Buffer,
        bias_h: metal.Buffer,
        pair_mask: ?metal.Buffer,
        out_bf16: metal.Buffer,
        T: u32,
        H: u32,
        stride: u32,
        starting: bool,
    ) void {
        if (T == 0 or H == 0) return;
        const scale: f32 = 1.0 / @sqrt(32.0);
        enc.setPipeline(self.p_cuda_tri_attn_head_bf16_d32);
        enc.setBufferRo(qkvg_h, 0, 0);
        enc.setBufferRo(bias_h, 0, 1);
        enc.setBufferRo(pair_mask orelse self.dummy, 0, 2);
        enc.setBuffer(out_bf16, 0, 3);
        enc.setValue(T, 4);
        enc.setValue(H, 5);
        enc.setValue(stride, 6);
        enc.setValue(@as(u32, @intFromBool(starting)), 7);
        enc.setValue(@as(u32, @intFromBool(pair_mask != null)), 8);
        enc.setValue(scale, 9);
        enc.dispatchGroups(.{ .width = (T + 63) / 64, .height = T, .depth = H }, .{ .width = 128 });
    }

    pub fn triAttnQkvgBf16Cuda(
        self: *const Engine,
        enc: *const metal.Encoder,
        qkvg_bf16: metal.Buffer,
        bias_bf16: metal.Buffer,
        pair_mask: ?metal.Buffer,
        out_bf16: metal.Buffer,
        T: u32,
        H: u32,
        D: u32,
        stride: u32,
        starting: bool,
    ) bool {
        if (T == 0 or H == 0 or D == 0 or D > 64) return false;
        const pipe = if (D <= 32) self.p_cuda_tri_attn_qkvg_bf16_d32 else self.p_cuda_tri_attn_qkvg_bf16_d64;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        enc.setPipeline(pipe);
        enc.setBufferRo(qkvg_bf16, 0, 0);
        enc.setBufferRo(bias_bf16, 0, 1);
        enc.setBufferRo(pair_mask orelse self.dummy, 0, 2);
        enc.setBuffer(out_bf16, 0, 3);
        enc.setValue(T, 4);
        enc.setValue(H, 5);
        enc.setValue(D, 6);
        enc.setValue(stride, 7);
        enc.setValue(@as(u32, @intFromBool(starting)), 8);
        enc.setValue(@as(u32, @intFromBool(pair_mask != null)), 9);
        enc.setValue(scale, 10);
        enc.dispatchGroups(.{ .width = (T + 63) / 64, .height = T, .depth = H }, .{ .width = 128 });
        return true;
    }

    pub fn layerNormToBf16(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, w: ?metal.Buffer, b: ?metal.Buffer, y: metal.Buffer, rows: u32, dim: u32, eps: f32) void {
        const flags: u32 = (@as(u32, @intFromBool(w != null))) | (@as(u32, @intFromBool(b != null)) << 1);
        enc.setPipeline(self.p_layer_norm_f32_to_bf16);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(w orelse self.dummy, 0, 1);
        enc.setBuffer(b orelse self.dummy, 0, 2);
        enc.setBuffer(y, 0, 3);
        enc.setValue(NormParams{ .rows = rows, .dim = dim, .eps = eps, .flags = flags }, 4);
        enc.dispatchGroups(.{ .width = rows }, .{ .width = normThreads(dim) });
    }

    pub fn gemmBf16X16(
        self: *const Engine,
        enc: *const metal.Encoder,
        x_bf16: metal.Buffer,
        w_bf16: WeightBuf,
        bias: ?metal.Buffer,
        y: metal.Buffer,
        m: u32,
        n: u32,
        k: u32,
        out_bf16: bool,
        accumulate: bool,
    ) void {
        const mode: u32 = (@as(u32, @intFromBool(bias != null))) | (@as(u32, @intFromBool(accumulate)) << 1);
        if (out_bf16 and !accumulate and bias == null and m >= 1024 and n >= 512 and self.p_mpp_gemm_bf16_32x256_x16_y16_nt.obj != null) {
            enc.setPipeline(self.p_mpp_gemm_bf16_32x256_x16_y16_nt);
            enc.setBuffer(x_bf16, 0, 0);
            enc.setBuffer(w_bf16.buf, 0, 1);
            enc.setBuffer(self.dummy, 0, 2);
            enc.setBuffer(y, 0, 3);
            enc.setValue(GemmParams{ .M = m, .N = n, .K = k, .has_bias = mode }, 4);
            enc.dispatchGroups(.{ .width = (n + 255) / 256, .height = (m + 31) / 32 }, .{ .width = 128 });
            return;
        }
        if (out_bf16 and !accumulate and bias == null and m <= 128 and n >= 256 and self.p_mpp_gemm_bf16_32x128_x16_y16_nt.obj != null) {
            enc.setPipeline(self.p_mpp_gemm_bf16_32x128_x16_y16_nt);
            enc.setBuffer(x_bf16, 0, 0);
            enc.setBuffer(w_bf16.buf, 0, 1);
            enc.setBuffer(self.dummy, 0, 2);
            enc.setBuffer(y, 0, 3);
            enc.setValue(GemmParams{ .M = m, .N = n, .K = k, .has_bias = mode }, 4);
            enc.dispatchGroups(.{ .width = (n + 127) / 128, .height = (m + 31) / 32 }, .{ .width = 128 });
            return;
        }
        if (out_bf16 and !accumulate and bias == null and m <= 128 and n >= 64 and self.p_mpp_gemm_bf16_32x64_x16_y16_nt.obj != null) {
            enc.setPipeline(self.p_mpp_gemm_bf16_32x64_x16_y16_nt);
            enc.setBuffer(x_bf16, 0, 0);
            enc.setBuffer(w_bf16.buf, 0, 1);
            enc.setBuffer(self.dummy, 0, 2);
            enc.setBuffer(y, 0, 3);
            enc.setValue(GemmParams{ .M = m, .N = n, .K = k, .has_bias = mode }, 4);
            enc.dispatchGroups(.{ .width = (n + 63) / 64, .height = (m + 31) / 32 }, .{ .width = 128 });
            return;
        }
        const use_64x128 = (m >= 2048 and n >= 512) and
            (if (out_bf16) self.p_mpp_gemm_bf16_64x128_x16_y16_nt.obj != null else self.p_mpp_gemm_bf16_64x128_x16_nt.obj != null);
        const use_64x64 = !use_64x128 and (m >= 128 and (n >= 1024 or (m >= 2048 and n >= 128))) and
            (if (out_bf16) self.p_mpp_gemm_bf16_64x64_x16_y16_nt.obj != null else self.p_mpp_gemm_bf16_64x64_x16_nt.obj != null);
        const bn_w: u32 = if (use_64x128) 128 else if (use_64x64) 64 else 32;
        const pipe = if (out_bf16)
            (if (use_64x128) self.p_mpp_gemm_bf16_64x128_x16_y16_nt else if (use_64x64) self.p_mpp_gemm_bf16_64x64_x16_y16_nt else self.p_mpp_gemm_bf16_x16_y16_nt)
        else
            (if (use_64x128) self.p_mpp_gemm_bf16_64x128_x16_nt else if (use_64x64) self.p_mpp_gemm_bf16_64x64_x16_nt else self.p_mpp_gemm_bf16_x16_nt);
        enc.setPipeline(pipe);
        enc.setBuffer(x_bf16, 0, 0);
        enc.setBuffer(w_bf16.buf, 0, 1);
        enc.setBuffer(bias orelse self.dummy, 0, 2);
        enc.setBuffer(y, 0, 3);
        enc.setValue(GemmParams{ .M = m, .N = n, .K = k, .has_bias = mode }, 4);
        enc.dispatchGroups(.{ .width = (n + bn_w - 1) / bn_w, .height = (m + 63) / 64 }, .{ .width = 128 });
    }

    pub fn swigluSplitBf16(self: *const Engine, enc: *const metal.Encoder, x_bf16: metal.Buffer, o_bf16: metal.Buffer, rows: u32, half_dim: u32) void {
        enc.setPipeline(self.p_swiglu_split_bf16);
        enc.setBuffer(x_bf16, 0, 0);
        enc.setBuffer(o_bf16, 0, 1);
        enc.setValue(SplitParams{ .rows = rows, .half_dim = half_dim }, 2);
        enc.dispatchThreads(.{ .width = half_dim, .height = rows }, .{ .width = @min(half_dim, 64), .height = @min(rows, 4) });
    }

    pub fn canTriMulFusedBf16(self: *const Engine, T: u32, C: u32) bool {
        if (T < 32 or C == 0 or C > 128) return false;
        if (self.p_metal_tri_pg_sigmoid_to_ch_bf16.obj == null or self.p_metal_tri_ch_ln_to_bf16.obj == null) return false;
        const plane_elems: usize = @as(usize, T) * T;
        const per_ch_bytes: usize = plane_elems * 8;
        return @as(usize, C) * per_ch_bytes <= 256 * 1024 * 1024;
    }

    pub fn triMulFusedBf16(
        self: *const Engine,
        enc: *const metal.Encoder,
        pg_bf16: metal.Buffer,
        pair_mask: ?metal.Buffer,
        norm_w: ?metal.Buffer,
        norm_b: ?metal.Buffer,
        out_bf16: metal.Buffer,
        T: u32,
        C: u32,
        outgoing: bool,
        eps: f32,
    ) bool {
        if (!self.canTriMulFusedBf16(T, C)) return false;
        const ms = self.metal_scratch orelse return false;
        const dev_mut: *metal.Device = @constCast(&self.dev);
        const plane_elems: usize = @as(usize, T) * T;
        const per_ch_bytes: usize = plane_elems * 8; // 2B a_ch + 2B b_ch + 4B o_ch
        const need_bytes = @as(usize, C) * per_ch_bytes;
        const base_buf = ms.ensureBuf(dev_mut, &ms.tri_buf, &ms.tri_buf_cap, need_bytes) orelse return false;
        const a_off: usize = 0;
        const b_off: usize = @as(usize, C) * plane_elems * 2;
        const o_off: usize = b_off * 2;
        const a_view = base_buf.sub(a_off, b_off);
        const b_view = base_buf.sub(b_off, b_off);
        const o_view = base_buf.sub(o_off, @as(usize, C) * plane_elems * 4);
        const total_p: u32 = T * T;

        enc.setPipeline(self.p_metal_tri_pg_sigmoid_to_ch_bf16);
        enc.setBuffer(pg_bf16, 0, 0);
        enc.setBuffer(pair_mask orelse self.dummy, 0, 1);
        enc.setBuffer(a_view, 0, 2);
        enc.setBuffer(b_view, 0, 3);
        enc.setValue(TriPgParams{ .T = T, .C = C, .c_off = 0, .c_chunk = C, .has_mask = @intFromBool(pair_mask != null) }, 4);
        enc.dispatchGroups(.{ .width = (total_p + 31) / 32, .height = (C + 31) / 32 }, .{ .width = 32, .height = 8 });

        const use_64x64 = T >= 128;
        const bn: u32 = if (use_64x64) 64 else 32;
        enc.setPipeline(if (use_64x64) self.p_mpp_tri_mul_batched_bf16_64x64 else self.p_mpp_tri_mul_batched_bf16_64x32);
        enc.setBuffer(a_view, 0, 0);
        enc.setBuffer(b_view, 0, 1);
        enc.setBuffer(o_view, 0, 2);
        enc.setValue(TriMulBatchedParams{ .T = T, .outgoing = @intFromBool(outgoing) }, 3);
        enc.dispatchGroups(.{ .width = (T + bn - 1) / bn, .height = (T + 63) / 64, .depth = C }, .{ .width = 128 });

        const flags: u32 = (@as(u32, @intFromBool(norm_w != null))) | (@as(u32, @intFromBool(norm_b != null)) << 1);
        enc.setPipeline(self.p_metal_tri_ch_ln_to_bf16);
        enc.setBuffer(o_view, 0, 0);
        enc.setBuffer(norm_w orelse self.dummy, 0, 1);
        enc.setBuffer(norm_b orelse self.dummy, 0, 2);
        enc.setBuffer(out_bf16, 0, 3);
        enc.setValue(TriLnParams{ .T = T, .C = C, .eps = eps, .flags = flags }, 4);
        enc.dispatchGroups(.{ .width = (total_p + 31) / 32 }, .{ .width = 32, .height = 8 });
        return true;
    }

    pub fn sigmoidMulAddBf16(self: *const Engine, enc: *const metal.Encoder, dst: metal.Buffer, gate_bf16: metal.Buffer, val_bf16: metal.Buffer, n: u32) void {
        enc.setPipeline(self.p_sigmoid_mul_add_bf16);
        enc.setBuffer(dst, 0, 0);
        enc.setBuffer(gate_bf16, 0, 1);
        enc.setBuffer(val_bf16, 0, 2);
        enc.setValue(n, 3);
        enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn triAttnQkvgBf16(
        self: *const Engine,
        enc: *const metal.Encoder,
        qkvg_bf16: metal.Buffer,
        b: metal.Buffer,
        pair_mask: ?metal.Buffer,
        out_bf16: metal.Buffer,
        T: u32,
        H: u32,
        D: u32,
        starting: bool,
    ) bool {
        const use_bm64 = (D == 32 and self.tri_attn_bm64 and self.p_mpp_tri_attn_qkvg_bf16_d32_bm64.obj != null);
        const mp = if (use_bm64)
            self.p_mpp_tri_attn_qkvg_bf16_d32_bm64
        else if (D == 32)
            self.p_mpp_tri_attn_qkvg_bf16_d32
        else if (D == 64)
            self.p_mpp_tri_attn_qkvg_bf16_d64
        else
            return false;
        if (mp.obj == null) return false;
        const bm: u32 = if (use_bm64) 64 else 32;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        const params = TriAttnParams{ .T = T, .H = H, .D = D, .scale = scale, .starting = @intFromBool(starting), .has_mask = @intFromBool(pair_mask != null) };
        enc.setPipeline(mp);
        enc.setBuffer(qkvg_bf16, 0, 0);
        enc.setBuffer(b, 0, 1);
        enc.setBuffer(out_bf16, 0, 2);
        enc.setValue(params, 3);
        enc.setBuffer(pair_mask orelse self.dummy, 0, 4);
        enc.dispatchGroups(.{ .width = (T + bm - 1) / bm, .height = T, .depth = H }, .{ .width = 128 });
        return true;
    }

    // ---- Metal 4 v4 Weight Packers & Fused Pairformer Dispatchers ----

    /// Packs `fc1 [hidden, dim]` and `fc2 [hidden, dim]` BF16 weights into blocks of 8 rows:
    /// `[fc1[8g..+8], fc2[8g..+8]]` for `mpp_gemm_swiglu_bf16_*`. Does not double-count `weight_bytes`.
    pub fn packSwigluBf16Weights(self: *Engine, fc1_w: WeightBuf, fc2_w: WeightBuf, hidden: u32, dim: u32) !?WeightBuf {
        if (!self.has_mpp or self.dev.isCuda() or self.use_cpu) return null;
        if (fc1_w.kind != .bf16 or fc2_w.kind != .bf16 or (hidden & 7) != 0) return null;
        if (self.p_mpp_gemm_swiglu_bf16_32x256.obj == null and self.p_mpp_gemm_swiglu_bf16_64x128.obj == null) return null;
        const wtag = wcacheHash("SWG", "", hidden, dim);
        if (self.wcacheReplayNext(wtag)) |e| {
            const arena = self.wcache.?.arena_buf.?;
            return .{ .buf = arena.sub(@intCast(e.byte_off), @intCast(e.byte_len)), .kind = .bf16 };
        }
        const row_bytes = @as(usize, dim) * 2;
        const total_bytes = @as(usize, hidden) * 2 * row_bytes;
        const buf = try self.dev.bufferUninit(total_bytes, &self.diag);
        errdefer buf.deinit();
        const s1 = fc1_w.buf.slice(u8);
        const s2 = fc2_w.buf.slice(u8);
        const dst = buf.slice(u8);
        const groups = hidden / 8;
        for (0..groups) |g| {
            const src_off = g * 8 * row_bytes;
            const dst_off = g * 16 * row_bytes;
            @memcpy(dst[dst_off .. dst_off + 8 * row_bytes], s1[src_off .. src_off + 8 * row_bytes]);
            @memcpy(dst[dst_off + 8 * row_bytes .. dst_off + 16 * row_bytes], s2[src_off .. src_off + 8 * row_bytes]);
        }
        buf.freezeWeight();
        self.wcacheRecordBuf(wtag, buf, null, .bf16, 0);
        return .{ .buf = buf, .kind = .bf16 };
    }

    /// Packs `p_in [2*C, C]` and `g_in [2*C, C]` BF16 weights into quartered 32-channel blocks:
    /// `[pa[32q..+32], ga[32q..+32], pb[32q..+32], gb[32q..+32]]` for `mpp_gemm_tri_gate_bf16_64x128`.
    /// Does not double-count `weight_bytes`.
    pub fn packTriGateBf16Weights(self: *Engine, p_in_w: WeightBuf, g_in_w: WeightBuf, C: u32) !?WeightBuf {
        if (!self.has_mpp or self.dev.isCuda() or self.use_cpu) return null;
        if (p_in_w.kind != .bf16 or g_in_w.kind != .bf16 or C == 0 or (C & 31) != 0) return null;
        if (self.p_mpp_gemm_tri_gate_bf16_64x128.obj == null) return null;
        const wtag = wcacheHash("TRG", "", C, C);
        if (self.wcacheReplayNext(wtag)) |e| {
            const arena = self.wcache.?.arena_buf.?;
            return .{ .buf = arena.sub(@intCast(e.byte_off), @intCast(e.byte_len)), .kind = .bf16 };
        }
        const row_bytes = @as(usize, C) * 2;
        const blk_bytes = 32 * row_bytes;
        const total_bytes = @as(usize, C) * 4 * row_bytes;
        const buf = try self.dev.bufferUninit(total_bytes, &self.diag);
        errdefer buf.deinit();
        const sp = p_in_w.buf.slice(u8);
        const sg = g_in_w.buf.slice(u8);
        const dst = buf.slice(u8);
        const nq = C / 32;
        for (0..nq) |q| {
            const a_off = q * blk_bytes;
            const b_off = @as(usize, C) * row_bytes + q * blk_bytes;
            const d_off = q * 4 * blk_bytes;
            @memcpy(dst[d_off + 0 * blk_bytes .. d_off + 1 * blk_bytes], sp[a_off .. a_off + blk_bytes]);
            @memcpy(dst[d_off + 1 * blk_bytes .. d_off + 2 * blk_bytes], sg[a_off .. a_off + blk_bytes]);
            @memcpy(dst[d_off + 2 * blk_bytes .. d_off + 3 * blk_bytes], sp[b_off .. b_off + blk_bytes]);
            @memcpy(dst[d_off + 3 * blk_bytes .. d_off + 4 * blk_bytes], sg[b_off .. b_off + blk_bytes]);
        }
        buf.freezeWeight();
        self.wcacheRecordBuf(wtag, buf, null, .bf16, 0);
        return .{ .buf = buf, .kind = .bf16 };
    }

    pub fn pairBiasBf16(
        self: *const Engine,
        enc: *const metal.Encoder,
        x_bf16: metal.Buffer,
        w_bf16: WeightBuf,
        out_bf16: metal.Buffer,
        T: u32,
        C: u32,
        H: u32,
        stride: u32,
        swap: bool,
    ) void {
        self.pairBiasBf16Off(enc, x_bf16, w_bf16, out_bf16, 0, T, C, H, stride, swap);
    }

    pub fn pairBiasBf16Off(
        self: *const Engine,
        enc: *const metal.Encoder,
        x_bf16: metal.Buffer,
        w_bf16: WeightBuf,
        out_bf16: metal.Buffer,
        out_byte_off: usize,
        T: u32,
        C: u32,
        H: u32,
        stride: u32,
        swap: bool,
    ) void {
        enc.setPipeline(self.p_metal_pair_bias_bf16);
        enc.setBuffer(x_bf16, 0, 0);
        enc.setBuffer(w_bf16.buf, 0, 1);
        enc.setBuffer(out_bf16, out_byte_off, 2);
        enc.setValue(PairBiasBf16Params{ .T = T, .C = C, .H = H, .stride = stride, .swap = @intFromBool(swap) }, 3);
        enc.dispatchGroups(.{ .width = (stride + 7) / 8, .height = (T + 7) / 8 }, .{ .width = 256 });
    }

    pub fn triAttnV3Bf16(
        self: *const Engine,
        enc: *const metal.Encoder,
        qkvg_bf16: metal.Buffer,
        bias_bf16: metal.Buffer,
        pair_mask: ?metal.Buffer,
        out_bf16: metal.Buffer,
        T: u32,
        H: u32,
        D: u32,
        bias_stride: u32,
        starting: bool,
    ) bool {
        const use_32x32 = (D == 32 and T >= 320 and ((T + 127) / 128) * T * H >= 1000 and
            self.p_mpp_tri_attn_v3_bf16_d32_32x32_nt.obj != null);
        const nt = (pair_mask == null);
        const mp = if (D == 32)
            (if (use_32x32)
                (if (nt) self.p_mpp_tri_attn_v3_bf16_d32_32x32_nt else self.p_mpp_tri_attn_v3_bf16_d32_32x32_m)
            else
                (if (nt) self.p_mpp_tri_attn_v3_bf16_d32_16x64_nt else self.p_mpp_tri_attn_v3_bf16_d32_16x64_m))
        else if (D == 64)
            (if (nt) self.p_mpp_tri_attn_v3_bf16_d64_16x64_nt else self.p_mpp_tri_attn_v3_bf16_d64_16x64_m)
        else
            return false;
        if (mp.obj == null) return false;
        const q_per_tg: u32 = if (use_32x32) 128 else 64;
        const scale_log2e: f32 = (1.0 / @sqrt(@as(f32, @floatFromInt(D)))) * std.math.log2e;
        const params = TriAttnV3Params{
            .T = T,
            .H = H,
            .D = D,
            .bias_stride = bias_stride,
            .scale_log2e = scale_log2e,
            .starting = @intFromBool(starting),
            .has_mask = @intFromBool(pair_mask != null),
        };
        enc.setPipeline(mp);
        enc.setBuffer(qkvg_bf16, 0, 0);
        enc.setBuffer(bias_bf16, 0, 1);
        enc.setBuffer(out_bf16, 0, 2);
        enc.setValue(params, 3);
        enc.setBuffer(pair_mask orelse self.dummy, 0, 4);
        enc.dispatchGroups(.{ .width = (T + q_per_tg - 1) / q_per_tg, .height = T, .depth = H }, .{ .width = 128 });
        return true;
    }

    pub fn gemmSwigluBf16(
        self: *const Engine,
        enc: *const metal.Encoder,
        x_bf16: metal.Buffer,
        w_interleaved: WeightBuf,
        out_bf16: metal.Buffer,
        rows: u32,
        hidden: u32,
        dim: u32,
    ) void {
        const n2 = 2 * hidden;
        const use_32x256 = (n2 >= 256 and rows >= 32 and self.p_mpp_gemm_swiglu_bf16_32x256.obj != null);
        const bm: u32 = if (use_32x256) 32 else 64;
        const bn: u32 = if (use_32x256) 256 else 128;
        enc.setPipeline(if (use_32x256) self.p_mpp_gemm_swiglu_bf16_32x256 else self.p_mpp_gemm_swiglu_bf16_64x128);
        enc.setBuffer(x_bf16, 0, 0);
        enc.setBuffer(w_interleaved.buf, 0, 1);
        enc.setBuffer(out_bf16, 0, 2);
        enc.setValue(GemmParams{ .M = rows, .N = n2, .K = dim, .has_bias = 0 }, 3);
        enc.dispatchGroups(.{ .width = (n2 + bn - 1) / bn, .height = (rows + bm - 1) / bm }, .{ .width = 128 });
    }

    pub fn canTriMulFusedV4Bf16(self: *const Engine, T: u32, C: u32) bool {
        if (T < 32 or C == 0 or C > 128 or (C & 31) != 0) return false;
        if (self.p_mpp_gemm_tri_gate_bf16_64x128.obj == null or
            self.p_mpp_tri_mul_batched_bf16_y16_64x128.obj == null or
            self.p_metal_tri_ch_bf16_ln_to_bf16.obj == null) return false;
        const plane_elems: usize = @as(usize, T) * T;
        return @as(usize, C) * plane_elems * 6 <= 256 * 1024 * 1024;
    }

    pub fn triMulFusedV4Bf16(
        self: *const Engine,
        enc: *const metal.Encoder,
        z_norm_bf16: metal.Buffer,
        w_tri_gate_q: WeightBuf,
        pair_mask: ?metal.Buffer,
        norm_out_w: ?metal.Buffer,
        norm_out_b: ?metal.Buffer,
        z_mid_bf16: metal.Buffer,
        T: u32,
        C: u32,
        outgoing: bool,
        eps: f32,
    ) bool {
        if (!self.canTriMulFusedV4Bf16(T, C)) return false;
        const ms = self.metal_scratch orelse return false;
        const dev_mut: *metal.Device = @constCast(&self.dev);
        const total_p: u32 = T * T;
        const plane_bytes: usize = @as(usize, total_p) * @as(usize, C) * 2;
        const need_bytes = plane_bytes * 3; // a_ch, b_ch, o_ch all bfloat
        const base_buf = ms.ensureBuf(dev_mut, &ms.tri_buf, &ms.tri_buf_cap, need_bytes) orelse return false;
        const a_view = base_buf.sub(0, plane_bytes);
        const b_view = base_buf.sub(plane_bytes, plane_bytes);
        const o_view = base_buf.sub(plane_bytes * 2, plane_bytes);

        enc.setPipeline(self.p_mpp_gemm_tri_gate_bf16_64x128);
        enc.setBuffer(z_norm_bf16, 0, 0);
        enc.setBuffer(w_tri_gate_q.buf, 0, 1);
        enc.setBuffer(pair_mask orelse self.dummy, 0, 2);
        enc.setBuffer(a_view, 0, 3);
        enc.setBuffer(b_view, 0, 4);
        enc.setValue(TriGateGemmParams{ .M = total_p, .C = C, .K = C, .has_mask = @intFromBool(pair_mask != null) }, 5);
        enc.dispatchGroups(.{ .width = (C * 4 + 127) / 128, .height = (total_p + 63) / 64 }, .{ .width = 128 });

        const use_64x128 = (T >= 128 and self.p_mpp_tri_mul_batched_bf16_y16_64x128.obj != null);
        const bn: u32 = if (use_64x128) 128 else 64;
        enc.setPipeline(if (use_64x128) self.p_mpp_tri_mul_batched_bf16_y16_64x128 else self.p_mpp_tri_mul_batched_bf16_y16_64x64);
        enc.setBuffer(a_view, 0, 0);
        enc.setBuffer(b_view, 0, 1);
        enc.setBuffer(o_view, 0, 2);
        enc.setValue(TriMulBatchedParams{ .T = T, .outgoing = @intFromBool(outgoing) }, 3);
        enc.dispatchGroups(.{ .width = (T + bn - 1) / bn, .height = (T + 63) / 64, .depth = C }, .{ .width = 128 });

        const flags: u32 = (@as(u32, @intFromBool(norm_out_w != null))) | (@as(u32, @intFromBool(norm_out_b != null)) << 1);
        enc.setPipeline(self.p_metal_tri_ch_bf16_ln_to_bf16);
        enc.setBuffer(o_view, 0, 0);
        enc.setBuffer(norm_out_w orelse self.dummy, 0, 1);
        enc.setBuffer(norm_out_b orelse self.dummy, 0, 2);
        enc.setBuffer(z_mid_bf16, 0, 3);
        enc.setValue(TriLnParams{ .T = T, .C = C, .eps = eps, .flags = flags }, 4);
        enc.dispatchGroups(.{ .width = (total_p + 31) / 32 }, .{ .width = 32, .height = 8 });
        return true;
    }

    pub fn gemmTriDualAddBf16(
        self: *const Engine,
        enc: *const metal.Encoder,
        z_norm_bf16: metal.Buffer,
        g_out_w: WeightBuf,
        z_mid_bf16: metal.Buffer,
        p_out_w: WeightBuf,
        z_f32: metal.Buffer,
        rows: u32,
        C: u32,
        ln_out: ?metal.Buffer,
        ln_w: ?metal.Buffer,
        ln_b: ?metal.Buffer,
        eps: f32,
    ) void {
        const flags: u32 = @as(u32, @intFromBool(ln_out != null)) |
            (@as(u32, @intFromBool(ln_w != null)) << 1) |
            (@as(u32, @intFromBool(ln_b != null)) << 2);
        enc.setPipeline(self.p_mpp_gemm_tri_dual_add_bf16_64x128);
        enc.setBuffer(z_norm_bf16, 0, 0);
        enc.setBuffer(g_out_w.buf, 0, 1);
        enc.setBuffer(z_mid_bf16, 0, 2);
        enc.setBuffer(p_out_w.buf, 0, 3);
        enc.setBuffer(z_f32, 0, 4);
        enc.setBuffer(ln_out orelse self.dummy, 0, 5);
        enc.setBuffer(ln_w orelse self.dummy, 0, 6);
        enc.setBuffer(ln_b orelse self.dummy, 0, 7);
        enc.setValue(DualAccumLnParams{ .M = rows, .K = C, .eps = eps, .flags = flags }, 8);
        enc.dispatchGroups(.{ .width = 1, .height = (rows + 63) / 64 }, .{ .width = 128 });
    }

    pub fn gemmAccumLnBf16(
        self: *const Engine,
        enc: *const metal.Encoder,
        x_bf16: metal.Buffer,
        w_bf16: WeightBuf,
        z_f32: metal.Buffer,
        rows: u32,
        C: u32,
        K: u32,
        ln_out1: ?metal.Buffer,
        ln_w1: ?metal.Buffer,
        ln_b1: ?metal.Buffer,
        ln_out2: ?metal.Buffer,
        ln_w2: ?metal.Buffer,
        ln_b2: ?metal.Buffer,
        eps: f32,
    ) void {
        _ = C;
        const emit1 = (ln_out1 != null);
        const emit2 = (emit1 and ln_out2 != null);
        const flags: u32 = @as(u32, @intFromBool(emit1)) |
            (@as(u32, @intFromBool(emit2)) << 1) |
            (@as(u32, @intFromBool(ln_w1 != null)) << 2) |
            (@as(u32, @intFromBool(ln_b1 != null)) << 3) |
            (@as(u32, @intFromBool(ln_w2 != null)) << 4) |
            (@as(u32, @intFromBool(ln_b2 != null)) << 5);
        enc.setPipeline(self.p_mpp_gemm_bf16_64x128_x16_accum_ln_nt);
        enc.setBuffer(x_bf16, 0, 0);
        enc.setBuffer(w_bf16.buf, 0, 1);
        enc.setBuffer(z_f32, 0, 2);
        enc.setBuffer(ln_out1 orelse self.dummy, 0, 3);
        enc.setBuffer(ln_w1 orelse self.dummy, 0, 4);
        enc.setBuffer(ln_b1 orelse self.dummy, 0, 5);
        enc.setBuffer(ln_out2 orelse self.dummy, 0, 6);
        enc.setBuffer(ln_w2 orelse self.dummy, 0, 7);
        enc.setBuffer(ln_b2 orelse self.dummy, 0, 8);
        enc.setValue(AccumLnParams{ .M = rows, .K = K, .eps = eps, .flags = flags }, 9);
        enc.dispatchGroups(.{ .width = 1, .height = (rows + 63) / 64 }, .{ .width = 128 });
    }

    // ---- Metal 4 v5 Weight Packer & Helpers ----

    /// Packs Boltz-2 `swish_gate [2*inner, dim]` BF16 weight with swapped 8-row blocks:
    /// `[second[8g..+8], first[8g..+8]]` so `mpp_gemm_swiglu_bf16_*` computes
    /// `silu(swish_in[inner + j]) * swish_in[j]`. Does not double-count `weight_bytes`.
    pub fn packSwigluBoltzBf16Weights(self: *Engine, swish_gate_w: WeightBuf, inner: u32, dim: u32) !?WeightBuf {
        if (!self.has_mpp or self.dev.isCuda() or self.use_cpu) return null;
        if (swish_gate_w.kind != .bf16 or (inner & 7) != 0) return null;
        if (self.p_mpp_gemm_swiglu_bf16_32x256.obj == null and self.p_mpp_gemm_swiglu_bf16_64x128.obj == null) return null;
        const wtag = wcacheHash("SWB", "", inner, dim);
        if (self.wcacheReplayNext(wtag)) |e| {
            const arena = self.wcache.?.arena_buf.?;
            return .{ .buf = arena.sub(@intCast(e.byte_off), @intCast(e.byte_len)), .kind = .bf16 };
        }
        const row_bytes = @as(usize, dim) * 2;
        const total_bytes = @as(usize, inner) * 2 * row_bytes;
        const buf = try self.dev.bufferUninit(total_bytes, &self.diag);
        errdefer buf.deinit();
        const src = swish_gate_w.buf.slice(u8);
        const s_first = src[0 .. @as(usize, inner) * row_bytes];
        const s_second = src[@as(usize, inner) * row_bytes .. total_bytes];
        const dst = buf.slice(u8);
        const groups = inner / 8;
        for (0..groups) |g| {
            const src_off = g * 8 * row_bytes;
            const dst_off = g * 16 * row_bytes;
            @memcpy(dst[dst_off .. dst_off + 8 * row_bytes], s_second[src_off .. src_off + 8 * row_bytes]);
            @memcpy(dst[dst_off + 8 * row_bytes .. dst_off + 16 * row_bytes], s_first[src_off .. src_off + 8 * row_bytes]);
        }
        buf.freezeWeight();
        self.wcacheRecordBuf(wtag, buf, null, .bf16, 0);
        return .{ .buf = buf, .kind = .bf16 };
    }

    pub fn f32ToF16(self: *const Engine, enc: *const metal.Encoder, src: metal.Buffer, dst: metal.Buffer, n: u32) void {
        if (n == 0) return;
        const nt: usize = (n + 3) / 4;
        enc.setPipeline(self.p_metal_f32_to_f16);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(dst, 0, 1);
        enc.setValue(n, 2);
        enc.dispatchThreads(.{ .width = nt }, .{ .width = @min(nt, 256) });
    }

    pub fn f32ToBf16(self: *const Engine, enc: *const metal.Encoder, src: metal.Buffer, dst: metal.Buffer, n: u32) void {
        if (n == 0) return;
        const nt: usize = if ((n & 3) == 0) (n >> 2) else n;
        enc.setPipeline(self.p_metal_f32_to_bf16);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(dst, 0, 1);
        enc.setValue(ConvNParams{ .n = n }, 2);
        enc.dispatchThreads(.{ .width = nt }, .{ .width = @min(nt, 256) });
    }

    pub fn f16ToF32(self: *const Engine, enc: *const metal.Encoder, src: metal.Buffer, dst: metal.Buffer, n: u32) void {
        if (n == 0) return;
        const nt: usize = (n + 3) / 4;
        enc.setPipeline(self.p_metal_f16_to_f32);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(dst, 0, 1);
        enc.setValue(n, 2);
        enc.dispatchThreads(.{ .width = nt }, .{ .width = @min(nt, 256) });
    }

    pub fn layerNormF16ToBf16(self: *const Engine, enc: *const metal.Encoder, x_f16: metal.Buffer, w: ?metal.Buffer, b: ?metal.Buffer, y_bf16: metal.Buffer, rows: u32, dim: u32, eps: f32) void {
        if (rows == 0 or dim == 0) return;
        const flags: u32 = (@as(u32, @intFromBool(w != null))) | (@as(u32, @intFromBool(b != null)) << 1);
        enc.setPipeline(self.p_layer_norm_f16_to_bf16);
        enc.setBuffer(x_f16, 0, 0);
        enc.setBuffer(w orelse self.dummy, 0, 1);
        enc.setBuffer(b orelse self.dummy, 0, 2);
        enc.setBuffer(y_bf16, 0, 3);
        enc.setValue(NormParams{ .rows = rows, .dim = dim, .eps = eps, .flags = flags }, 4);
        enc.dispatchGroups(.{ .width = rows }, .{ .width = normThreads(dim) });
    }

    pub fn gemmTriDualAddBf16HalfZ(
        self: *const Engine,
        enc: *const metal.Encoder,
        z_norm_bf16: metal.Buffer,
        g_out_w: WeightBuf,
        z_mid_bf16: metal.Buffer,
        p_out_w: WeightBuf,
        z_half: metal.Buffer,
        rows: u32,
        C: u32,
        ln_out: ?metal.Buffer,
        ln_w: ?metal.Buffer,
        ln_b: ?metal.Buffer,
        eps: f32,
    ) void {
        const flags: u32 = @as(u32, @intFromBool(ln_out != null)) |
            (@as(u32, @intFromBool(ln_w != null)) << 1) |
            (@as(u32, @intFromBool(ln_b != null)) << 2);
        enc.setPipeline(self.p_mpp_gemm_tri_dual_add_bf16_halfz_64x128);
        enc.setBuffer(z_norm_bf16, 0, 0);
        enc.setBuffer(g_out_w.buf, 0, 1);
        enc.setBuffer(z_mid_bf16, 0, 2);
        enc.setBuffer(p_out_w.buf, 0, 3);
        enc.setBuffer(z_half, 0, 4);
        enc.setBuffer(ln_out orelse self.dummy, 0, 5);
        enc.setBuffer(ln_w orelse self.dummy, 0, 6);
        enc.setBuffer(ln_b orelse self.dummy, 0, 7);
        enc.setValue(DualAccumLnParams{ .M = rows, .K = C, .eps = eps, .flags = flags }, 8);
        enc.dispatchGroups(.{ .width = 1, .height = (rows + 63) / 64 }, .{ .width = 128 });
    }

    pub fn gemmAccumLnBf16HalfZ(
        self: *const Engine,
        enc: *const metal.Encoder,
        x_bf16: metal.Buffer,
        w_bf16: WeightBuf,
        z_half: metal.Buffer,
        rows: u32,
        C: u32,
        K: u32,
        ln_out1: ?metal.Buffer,
        ln_w1: ?metal.Buffer,
        ln_b1: ?metal.Buffer,
        ln_out2: ?metal.Buffer,
        ln_w2: ?metal.Buffer,
        ln_b2: ?metal.Buffer,
        eps: f32,
    ) void {
        _ = C;
        const emit1 = (ln_out1 != null);
        const emit2 = (emit1 and ln_out2 != null);
        const flags: u32 = @as(u32, @intFromBool(emit1)) |
            (@as(u32, @intFromBool(emit2)) << 1) |
            (@as(u32, @intFromBool(ln_w1 != null)) << 2) |
            (@as(u32, @intFromBool(ln_b1 != null)) << 3) |
            (@as(u32, @intFromBool(ln_w2 != null)) << 4) |
            (@as(u32, @intFromBool(ln_b2 != null)) << 5);
        enc.setPipeline(self.p_mpp_gemm_bf16_64x128_x16_accum_ln_halfz_nt);
        enc.setBuffer(x_bf16, 0, 0);
        enc.setBuffer(w_bf16.buf, 0, 1);
        enc.setBuffer(z_half, 0, 2);
        enc.setBuffer(ln_out1 orelse self.dummy, 0, 3);
        enc.setBuffer(ln_w1 orelse self.dummy, 0, 4);
        enc.setBuffer(ln_b1 orelse self.dummy, 0, 5);
        enc.setBuffer(ln_out2 orelse self.dummy, 0, 6);
        enc.setBuffer(ln_w2 orelse self.dummy, 0, 7);
        enc.setBuffer(ln_b2 orelse self.dummy, 0, 8);
        enc.setValue(AccumLnParams{ .M = rows, .K = K, .eps = eps, .flags = flags }, 9);
        enc.dispatchGroups(.{ .width = 1, .height = (rows + 63) / 64 }, .{ .width = 128 });
    }

    pub fn sdpaPbgV3Bf16D48(
        self: *const Engine,
        enc: *const metal.Encoder,
        qkvg_bf16: metal.Buffer,
        q_bias_f32: ?metal.Buffer,
        bias_bf16: metal.Buffer,
        bias_byte_off: usize,
        out_bf16: metal.Buffer,
        T: u32,
        H: u32,
        bias_stride: u32,
    ) void {
        const scale_log2e: f32 = (1.0 / @sqrt(48.0)) * std.math.log2e;
        enc.setPipeline(self.p_mpp_sdpa_pbg_v3_bf16_d48);
        enc.setBuffer(qkvg_bf16, 0, 0);
        enc.setBuffer(q_bias_f32 orelse self.dummy, 0, 1);
        enc.setBuffer(bias_bf16, bias_byte_off, 2);
        enc.setBuffer(out_bf16, 0, 3);
        enc.setValue(SdpaPbgV3Params{
            .T = T,
            .H = H,
            .D = 48,
            .bias_stride = bias_stride,
            .scale_log2e = scale_log2e,
            .has_q_bias = @intFromBool(q_bias_f32 != null),
        }, 4);
        enc.dispatchGroups(.{ .width = (T + 63) / 64, .height = H }, .{ .width = 128 });
    }

    pub fn gemmMulInplaceBf16(
        self: *const Engine,
        enc: *const metal.Encoder,
        x_bf16: metal.Buffer,
        w_bf16: WeightBuf,
        y_bf16: metal.Buffer,
        m: u32,
        n: u32,
        k: u32,
    ) void {
        const use_32 = (m <= 128 and self.p_mpp_gemm_bf16_mul_inplace_y16_32x128.obj != null);
        const bm: u32 = if (use_32) 32 else 64;
        enc.setPipeline(if (use_32) self.p_mpp_gemm_bf16_mul_inplace_y16_32x128 else self.p_mpp_gemm_bf16_mul_inplace_y16_64x128);
        enc.setBuffer(x_bf16, 0, 0);
        enc.setBuffer(w_bf16.buf, 0, 1);
        enc.setBuffer(y_bf16, 0, 2);
        enc.setValue(GemmParams{ .M = m, .N = n, .K = k, .has_bias = 0 }, 3);
        enc.dispatchGroups(.{ .width = (n + 127) / 128, .height = (m + bm - 1) / bm }, .{ .width = 128 });
    }

    pub fn gemmGatedAddBf16(
        self: *const Engine,
        enc: *const metal.Encoder,
        x_bf16: metal.Buffer,
        w_bf16: WeightBuf,
        gate_sig_f32: metal.Buffer,
        gate_byte_off: usize,
        a_f32: metal.Buffer,
        m: u32,
        n: u32,
        k: u32,
    ) void {
        const use_32x64 = (m <= 128 and self.p_mpp_gemm_bf16_gated_add_32x64.obj != null);
        const bm: u32 = if (use_32x64) 32 else 64;
        const bn: u32 = if (use_32x64) 64 else 128;
        enc.setPipeline(if (use_32x64) self.p_mpp_gemm_bf16_gated_add_32x64 else self.p_mpp_gemm_bf16_gated_add_64x128);
        enc.setBuffer(x_bf16, 0, 0);
        enc.setBuffer(w_bf16.buf, 0, 1);
        enc.setBuffer(gate_sig_f32, gate_byte_off, 2);
        enc.setBuffer(a_f32, 0, 3);
        enc.setValue(GemmParams{ .M = m, .N = n, .K = k, .has_bias = 0 }, 4);
        enc.dispatchGroups(.{ .width = (n + bn - 1) / bn, .height = (m + bm - 1) / bm }, .{ .width = 128 });
    }

    pub fn adalnApplyBf16(
        self: *const Engine,
        enc: *const metal.Encoder,
        a_f32: metal.Buffer,
        sb_f32: metal.Buffer,
        out_bf16: metal.Buffer,
        rows: u32,
        dim: u32,
        eps: f32,
    ) void {
        enc.setPipeline(self.p_metal_adaln_apply_bf16);
        enc.setBuffer(a_f32, 0, 0);
        enc.setBuffer(sb_f32, 0, 1);
        enc.setBuffer(out_bf16, 0, 2);
        enc.setValue(AdalnApplyParams{ .rows = rows, .dim = dim, .eps = eps }, 3);
        enc.dispatchGroups(.{ .width = rows }, .{ .width = normThreads(dim) });
    }

    pub fn adalnPresigBf16(
        self: *const Engine,
        enc: *const metal.Encoder,
        a_f32: metal.Buffer,
        scale_sig_f32: metal.Buffer,
        bias_f32: metal.Buffer,
        out_bf16: metal.Buffer,
        rows: u32,
        dim: u32,
        eps: f32,
    ) void {
        enc.setPipeline(self.p_metal_adaln_presig_bf16);
        enc.setBuffer(a_f32, 0, 0);
        enc.setBuffer(scale_sig_f32, 0, 1);
        enc.setBuffer(bias_f32, 0, 2);
        enc.setBuffer(out_bf16, 0, 3);
        enc.setValue(AdalnApplyParams{ .rows = rows, .dim = dim, .eps = eps }, 4);
        enc.dispatchGroups(.{ .width = rows }, .{ .width = normThreads(dim) });
    }

    pub fn biasSigmoidSplit(
        self: *const Engine,
        enc: *const metal.Encoder,
        in_bf16: metal.Buffer,
        bias_f32: metal.Buffer,
        out_f32: metal.Buffer,
        T: u32,
        n_blocks: u32,
        dim: u32,
    ) void {
        enc.setPipeline(self.p_metal_bias_sigmoid_split);
        enc.setBuffer(in_bf16, 0, 0);
        enc.setBuffer(bias_f32, 0, 1);
        enc.setBuffer(out_f32, 0, 2);
        enc.setValue(BiasSigSplitParams{ .T = T, .n_blocks = n_blocks, .dim = dim }, 3);
        enc.dispatchThreads(.{ .width = dim, .height = T, .depth = n_blocks }, .{ .width = @min(dim, 64), .height = @min(T, 4), .depth = 1 });
    }

    pub fn boltz2ConfPairReduce(
        self: *const Engine,
        enc: *const metal.Encoder,
        pae_in: metal.Buffer,
        pae_ex: metal.Buffer,
        pde_in: metal.Buffer,
        pde_ex: metal.Buffer,
        pdist: metal.Buffer,
        asym_id: metal.Buffer,
        tm_out: metal.Buffer,
        pde_out: metal.Buffer,
        probc_out: metal.Buffer,
        T: u32,
        d0: f32,
    ) void {
        const TT = T * T;
        enc.setPipeline(self.p_boltz2_conf_pair_reduce);
        enc.setBuffer(pae_in, 0, 0);
        enc.setBuffer(pae_ex, 0, 1);
        enc.setBuffer(pde_in, 0, 2);
        enc.setBuffer(pde_ex, 0, 3);
        enc.setBuffer(pdist, 0, 4);
        enc.setBuffer(asym_id, 0, 5);
        enc.setBuffer(tm_out, 0, 6);
        enc.setBuffer(pde_out, 0, 7);
        enc.setBuffer(probc_out, 0, 8);
        enc.setValue(ConfPairReduceParams{ .T = T, .d0 = d0 }, 9);
        enc.dispatchGroups(.{ .width = TT }, .{ .width = 32 });
    }

    pub fn loadF32(self: *Engine, store: *const st.Store, name: []const u8) !metal.Buffer {
        const info = store.get(name) orelse {
            std.debug.print("Missing tensor: {s}\n", .{name});
            return error.MissingTensor;
        };
        const n = info.numel();
        const wtag = wcacheHash("F32", name, n * @sizeOf(f32), 0);
        if (self.wcacheReplayNext(wtag)) |e| {
            const arena = self.wcache.?.arena_buf.?;
            return arena.sub(@intCast(e.byte_off), @intCast(e.byte_len));
        }
        const buf = try self.dev.bufferUninit(n * @sizeOf(f32), &self.diag);
        errdefer buf.deinit();
        try store.copyAsF32(name, buf.slice(f32)[0..n]);
        buf.freezeWeight();
        self.wcacheRecordBuf(wtag, buf, null, .f32, 0);
        return buf;
    }

    /// Load a 2D weight matrix:
    ///   - Auto-detects pre-quantized `I8` (`<name>__q_scale`) or `U8` (`<name>__q_scale_bias`) tensors directly from `.safetensors`
    ///   - When `self.quant_mode` is `.q8`/`.q4` and `prefer_bf16` is true on eligible bulk matrices (`N >= 64`, `K >= 64`, `K % 32 == 0`),
    ///     quantizes on-the-fly in parallel into fused Q8 (G=32 symmetric) or Q4 (G=32 affine) GPU buffers
    ///   - Otherwise keeps BF16 when `prefer_bf16` or stored as BF16, else FP32.
    pub fn loadWeight(self: *Engine, store: *const st.Store, name: []const u8, prefer_bf16: bool) !WeightBuf {
        const info = store.get(name) orelse {
            std.debug.print("Missing tensor: {s}\n", .{name});
            return error.MissingTensor;
        };
        const n = info.numel();
        const wtag = wcacheHash("WGT", name, @intFromBool(prefer_bf16), n);
        if (self.wcacheReplayNext(wtag)) |e| {
            const arena = self.wcache.?.arena_buf.?;
            self.weight_bytes += @as(usize, @intCast(e.byte_len)) + @as(usize, @intCast(e.scales_len));
            return .{
                .buf = arena.sub(@intCast(e.byte_off), @intCast(e.byte_len)),
                .scales = if (e.scales_len > 0) arena.sub(@intCast(e.scales_off), @intCast(e.scales_len)) else null,
                .kind = @fromBackingInt(@intCast(e.kind)),
                .n_groups = e.n_groups,
            };
        }

        // 1. Pre-quantized I8 tensor (`<name>__q_scale`, shape [N] or [N, n_groups], F32)
        if (info.dtype == .i8 and info.ndim == 2) {
            var sc_buf_name: [320]u8 = undefined;
            const sc_name = try std.fmt.bufPrint(&sc_buf_name, "{s}__q_scale", .{name});
            const sc_info = store.get(sc_name) orelse return error.MissingTensor;
            const rows = info.shape[0];
            if (sc_info.ndim != 1 and sc_info.ndim != 2) return error.InvalidSafetensors;
            if (sc_info.shape[0] != rows) return error.InvalidSafetensors;
            const n_groups: u32 = if (sc_info.ndim == 1) 1 else @intCast(sc_info.shape[1]);
            const q_buf = try self.dev.bufferUninit(n, &self.diag);
            errdefer q_buf.deinit();
            try store.copyRawBytes(name, q_buf.slice(u8)[0..n]);
            const sc_n = rows * n_groups;
            const sc_buf = try self.dev.bufferUninit(sc_n * @sizeOf(f32), &self.diag);
            errdefer sc_buf.deinit();
            try store.copyAsF32(sc_name, sc_buf.slice(f32)[0..sc_n]);
            q_buf.freezeWeight();
            sc_buf.freezeWeight();
            self.weight_bytes += n + sc_n * @sizeOf(f32);
            self.wcacheRecordBuf(wtag, q_buf, sc_buf, .q8, n_groups);
            return .{ .buf = q_buf, .scales = sc_buf, .kind = .q8, .n_groups = n_groups };
        }

        // 2. Pre-quantized U8 Q4 tensor (`<name>__q_scale_bias`, shape [N, n_groups, 2], F16)
        if (info.dtype == .u8 and info.ndim == 2) {
            var sc_buf_name: [320]u8 = undefined;
            const sc_name = try std.fmt.bufPrint(&sc_buf_name, "{s}__q_scale_bias", .{name});
            const sc_info = store.get(sc_name) orelse return error.MissingTensor;
            const rows = info.shape[0];
            if (sc_info.ndim != 3 or sc_info.shape[0] != rows or sc_info.shape[2] != 2 or sc_info.dtype != .f16) {
                return error.InvalidSafetensors;
            }
            const n_groups: u32 = @intCast(sc_info.shape[1]);
            const q_buf = try self.dev.bufferUninit(n, &self.diag);
            errdefer q_buf.deinit();
            try store.copyRawBytes(name, q_buf.slice(u8)[0..n]);
            const sc_bytes = rows * n_groups * 2 * @sizeOf(f16);
            const sc_buf = try self.dev.bufferUninit(sc_bytes, &self.diag);
            errdefer sc_buf.deinit();
            try store.copyRawBytes(sc_name, sc_buf.slice(u8)[0..sc_bytes]);
            q_buf.freezeWeight();
            sc_buf.freezeWeight();
            self.weight_bytes += n + sc_bytes;
            self.wcacheRecordBuf(wtag, q_buf, sc_buf, .q4, n_groups);
            return .{ .buf = q_buf, .scales = sc_buf, .kind = .q4, .n_groups = n_groups };
        }

        // 3. On-the-fly quantization for eligible bulk 2D matrices when `quant_mode != .none`
        if (prefer_bf16 and self.quant_mode != .none and info.ndim == 2) {
            const rows = info.shape[0];
            const cols = info.shape[1];
            if (rows >= 64 and cols >= 64 and cols % 32 == 0) {
                const n_groups: u32 = @intCast(cols / 32);
                if (self.quant_mode == .q8) {
                    const q_buf = try self.dev.bufferUninit(n, &self.diag);
                    errdefer q_buf.deinit();
                    const sc_n = rows * n_groups;
                    const sc_buf = try self.dev.bufferUninit(sc_n * @sizeOf(f32), &self.diag);
                    errdefer sc_buf.deinit();
                    try store.copyAsQ8(name, rows, cols, q_buf.slice(i8)[0..n], sc_buf.slice(f32)[0..sc_n]);
                    q_buf.freezeWeight();
                    sc_buf.freezeWeight();
                    self.weight_bytes += n + sc_n * @sizeOf(f32);
                    self.wcacheRecordBuf(wtag, q_buf, sc_buf, .q8, n_groups);
                    return .{ .buf = q_buf, .scales = sc_buf, .kind = .q8, .n_groups = n_groups };
                } else if (self.quant_mode == .q4) {
                    const q_bytes = rows * (cols / 2);
                    const q_buf = try self.dev.bufferUninit(q_bytes, &self.diag);
                    errdefer q_buf.deinit();
                    const sc_n = rows * n_groups * 2;
                    const sc_buf = try self.dev.bufferUninit(sc_n * @sizeOf(f16), &self.diag);
                    errdefer sc_buf.deinit();
                    try store.copyAsQ4(name, rows, cols, q_buf.slice(u8)[0..q_bytes], sc_buf.slice(f16)[0..sc_n]);
                    q_buf.freezeWeight();
                    sc_buf.freezeWeight();
                    self.weight_bytes += q_bytes + sc_n * @sizeOf(f16);
                    self.wcacheRecordBuf(wtag, q_buf, sc_buf, .q4, n_groups);
                    return .{ .buf = q_buf, .scales = sc_buf, .kind = .q4, .n_groups = n_groups };
                }
            }
        }

        if (prefer_bf16 or info.dtype == .bf16) {
            const buf = try self.dev.bufferUninit(n * @sizeOf(u16), &self.diag);
            errdefer buf.deinit();
            try store.copyAsBf16(name, buf.slice(u16)[0..n]);
            buf.freezeWeight();
            self.weight_bytes += n * @sizeOf(u16);
            self.wcacheRecordBuf(wtag, buf, null, .bf16, 0);
            return .{ .buf = buf, .kind = .bf16 };
        }
        const buf = try self.dev.bufferUninit(n * @sizeOf(f32), &self.diag);
        errdefer buf.deinit();
        try store.copyAsF32(name, buf.slice(f32)[0..n]);
        buf.freezeWeight();
        self.weight_bytes += n * @sizeOf(f32);
        self.wcacheRecordBuf(wtag, buf, null, .f32, 0);
        return .{ .buf = buf, .kind = .f32 };
    }

    pub fn loadLinear(self: *Engine, store: *const st.Store, prefix: []const u8, has_bias: bool, prefer_bf16: bool) !Linear {
        var name_buf: [256]u8 = undefined;
        const w_name = try std.fmt.bufPrint(&name_buf, "{s}.weight", .{prefix});
        const info = store.get(w_name) orelse {
            std.debug.print("Missing linear weight: {s}\n", .{w_name});
            return error.MissingTensor;
        };
        if (info.ndim != 2) return error.ShapeMismatch;
        const w = try self.loadWeight(store, w_name, prefer_bf16);
        errdefer w.deinit();
        var b: ?metal.Buffer = null;
        if (has_bias) {
            const b_name = try std.fmt.bufPrint(&name_buf, "{s}.bias", .{prefix});
            b = try self.loadF32(store, b_name);
        }
        const in_dim: u32 = if (w.kind == .q4 and info.dtype == .u8)
            @intCast(info.shape[1] * 2)
        else
            @intCast(info.shape[1]);
        return .{
            .w = w,
            .b = b,
            .out_dim = @intCast(info.shape[0]),
            .in_dim = in_dim,
        };
    }

    /// Create a Linear layer directly from an F32 weight slice `[out_dim, in_dim]` and optional bias `[out_dim]`.
    pub fn createLinearFromF32(
        self: *Engine,
        w_f32: []const f32,
        out_dim: u32,
        in_dim: u32,
        bias_f32: ?[]const f32,
        prefer_bf16: bool,
    ) !Linear {
        const n = @as(usize, out_dim) * in_dim;
        std.debug.assert(w_f32.len == n);
        const wtag = wcacheHash(
            "CLW",
            "",
            (@as(u64, out_dim) << 32) | in_dim,
            (@as(u64, @intFromBool(bias_f32 != null)) << 1) | @intFromBool(prefer_bf16),
        );
        const w: WeightBuf = if (self.wcacheReplayNext(wtag)) |e| blk: {
            const arena = self.wcache.?.arena_buf.?;
            self.weight_bytes += @as(usize, @intCast(e.byte_len)) + @as(usize, @intCast(e.scales_len));
            break :blk .{
                .buf = arena.sub(@intCast(e.byte_off), @intCast(e.byte_len)),
                .scales = if (e.scales_len > 0) arena.sub(@intCast(e.scales_off), @intCast(e.scales_len)) else null,
                .kind = @fromBackingInt(@intCast(e.kind)),
                .n_groups = e.n_groups,
            };
        } else if (prefer_bf16 and self.quant_mode != .none and out_dim >= 64 and in_dim >= 64 and in_dim % 32 == 0) blk: {
            const n_groups: u32 = in_dim / 32;
            if (self.quant_mode == .q8) {
                const q_buf = try self.dev.bufferUninit(n, &self.diag);
                errdefer q_buf.deinit();
                const sc_n = @as(usize, out_dim) * n_groups;
                const sc_buf = try self.dev.bufferUninit(sc_n * @sizeOf(f32), &self.diag);
                errdefer sc_buf.deinit();
                st.Store.quantizeF32ToQ8(w_f32, out_dim, in_dim, q_buf.slice(i8)[0..n], sc_buf.slice(f32)[0..sc_n]);
                q_buf.freezeWeight();
                sc_buf.freezeWeight();
                self.weight_bytes += n + sc_n * @sizeOf(f32);
                self.wcacheRecordBuf(wtag, q_buf, sc_buf, .q8, n_groups);
                break :blk .{ .buf = q_buf, .scales = sc_buf, .kind = .q8, .n_groups = n_groups };
            } else {
                const q_bytes = @as(usize, out_dim) * (in_dim / 2);
                const q_buf = try self.dev.bufferUninit(q_bytes, &self.diag);
                errdefer q_buf.deinit();
                const sc_n = @as(usize, out_dim) * n_groups * 2;
                const sc_buf = try self.dev.bufferUninit(sc_n * @sizeOf(f16), &self.diag);
                errdefer sc_buf.deinit();
                st.Store.quantizeF32ToQ4(w_f32, out_dim, in_dim, q_buf.slice(u8)[0..q_bytes], sc_buf.slice(f16)[0..sc_n]);
                q_buf.freezeWeight();
                sc_buf.freezeWeight();
                self.weight_bytes += q_bytes + sc_n * @sizeOf(f16);
                self.wcacheRecordBuf(wtag, q_buf, sc_buf, .q4, n_groups);
                break :blk .{ .buf = q_buf, .scales = sc_buf, .kind = .q4, .n_groups = n_groups };
            }
        } else if (prefer_bf16) blk: {
            const buf = try self.dev.bufferUninit(n * @sizeOf(u16), &self.diag);
            errdefer buf.deinit();
            const dst = buf.slice(u16)[0..n];
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                const vf: @Vector(8, f32) = w_f32[i..][0..8].*;
                const v: @Vector(8, u32) = @bitCast(vf);
                const lsb = (v >> @splat(16)) & @as(@Vector(8, u32), @splat(1));
                const rounded = v +% @as(@Vector(8, u32), @splat(0x7fff)) +% lsb;
                const out_v: @Vector(8, u16) = @intCast(rounded >> @splat(16));
                dst[i..][0..8].* = out_v;
            }
            while (i < n) : (i += 1) {
                const bits: u32 = @bitCast(w_f32[i]);
                const rounding: u32 = 0x7fff + ((bits >> 16) & 1);
                dst[i] = @truncate((bits +% rounding) >> 16);
            }
            buf.freezeWeight();
            self.weight_bytes += n * @sizeOf(u16);
            self.wcacheRecordBuf(wtag, buf, null, .bf16, 0);
            break :blk .{ .buf = buf, .kind = .bf16 };
        } else blk: {
            const buf = try self.dev.bufferUninit(n * @sizeOf(f32), &self.diag);
            errdefer buf.deinit();
            @memcpy(buf.slice(f32)[0..n], w_f32);
            buf.freezeWeight();
            self.weight_bytes += n * @sizeOf(f32);
            self.wcacheRecordBuf(wtag, buf, null, .f32, 0);
            break :blk .{ .buf = buf, .kind = .f32 };
        };
        errdefer w.deinit();
        var b: ?metal.Buffer = null;
        if (bias_f32) |bs| {
            std.debug.assert(bs.len == out_dim);
            const btag = wcacheHash("CLB", "", out_dim, in_dim);
            if (self.wcacheReplayNext(btag)) |e| {
                const arena = self.wcache.?.arena_buf.?;
                b = arena.sub(@intCast(e.byte_off), @intCast(e.byte_len));
            } else {
                const bbuf = try self.dev.bufferUninit(@as(usize, out_dim) * @sizeOf(f32), &self.diag);
                @memcpy(bbuf.slice(f32)[0..out_dim], bs);
                bbuf.freezeWeight();
                self.wcacheRecordBuf(btag, bbuf, null, .f32, 0);
                b = bbuf;
            }
        }
        return .{ .w = w, .b = b, .in_dim = in_dim, .out_dim = out_dim };
    }

    // ---- Command encoding helpers (all encode onto a single serial compute encoder) ----

    pub fn linear(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, lin: Linear, y: metal.Buffer, m: u32) void {
        self.gemmNT(enc, x, lin.w, lin.b, y, m, lin.out_dim, lin.in_dim, false);
    }

    /// Row-major `C[M, N] = beta * C[M, N] + alpha * A[M, K] @ B[K, N] (+ bias[N])` in FP32.
    pub fn gemmNN(
        self: *const Engine,
        enc: *const metal.Encoder,
        a: metal.Buffer,
        b: metal.Buffer,
        bias: ?metal.Buffer,
        c: metal.Buffer,
        m: u32,
        n: u32,
        k: u32,
        alpha: f32,
        beta: f32,
    ) void {
        if (m == 0 or n == 0) return;
        if (k == 0) {
            const out = c.slice(f32)[0 .. @as(usize, m) * n];
            if (beta == 0.0) {
                @memset(out, 0.0);
            } else if (beta != 1.0) {
                for (out) |*v| v.* *= beta;
            }
            return;
        }
        if (self.cpu_pool != null) {
            const as = a.slice(f32)[0 .. @as(usize, m) * k];
            const bs = b.slice(f32)[0 .. @as(usize, k) * n];
            const cs = c.slice(f32)[0 .. @as(usize, m) * n];
            for (0..m) |i| {
                const c_row = cs[i * n ..][0..n];
                if (beta == 0.0) {
                    @memset(c_row, 0.0);
                } else if (beta != 1.0) {
                    for (c_row) |*v| v.* *= beta;
                }
                for (0..k) |p| {
                    const sa = alpha * as[i * k + p];
                    const b_row = bs[p * n ..][0..n];
                    for (c_row, b_row) |*cv, bv| cv.* += sa * bv;
                }
                if (bias) |bb| {
                    const bsl = bb.slice(f32)[0..n];
                    for (c_row, bsl) |*cv, bv| cv.* += bv;
                }
            }
            return;
        }
        if (self.dev.cuda_dev) |cdev| {
            if (cdev.hasCublas()) {
                const a_ptr = a.cudaDevicePtr(0, false);
                const b_ptr = b.cudaDevicePtr(0, false);
                const c_ptr = c.cudaDevicePtr(0, true);
                if (cdev.gemmSgemmNN(m, n, k, a_ptr, b_ptr, c_ptr, alpha, beta)) {
                    if (bias) |b_buf| self.launchAddBiasRowsCuda(enc, c, b_buf, m, n);
                    return;
                }
            }
        }
        const gx64 = (n + 63) / 64;
        const gy64 = (m + 63) / 64;
        const params = GemmAlphaParams{ .M = m, .N = n, .K = k, .flags = @intFromBool(bias != null), .alpha = alpha, .beta = beta };
        if (self.dev.isCuda()) {
            enc.setPipeline(self.p_gemm_f32_nn);
            enc.setBufferRo(a, 0, 0);
            enc.setBufferRo(b, 0, 1);
            enc.setBufferRo(bias orelse self.dummy, 0, 2);
            enc.setBuffer(c, 0, 3);
            enc.setValue(params, 4);
            enc.dispatchGroups(.{ .width = gx64, .height = gy64 }, .{ .width = 128 });
            return;
        }
        const use_small = (m <= 48) or (m <= 128 and gx64 * gy64 < 48);
        if (use_small) {
            enc.setPipeline(self.p_gemm_f32_nn_small);
            enc.setBufferRo(a, 0, 0);
            enc.setBufferRo(b, 0, 1);
            enc.setBufferRo(bias orelse self.dummy, 0, 2);
            enc.setBuffer(c, 0, 3);
            enc.setValue(params, 4);
            enc.dispatchGroups(.{ .width = (n + 31) / 32, .height = (m + 15) / 16 }, .{ .width = 64 });
        } else {
            enc.setPipeline(self.p_gemm_f32_nn);
            enc.setBufferRo(a, 0, 0);
            enc.setBufferRo(b, 0, 1);
            enc.setBufferRo(bias orelse self.dummy, 0, 2);
            enc.setBuffer(c, 0, 3);
            enc.setValue(params, 4);
            enc.dispatchGroups(.{ .width = gx64, .height = gy64 }, .{ .width = 128 });
        }
    }

    /// Row-major `C[M, N] = beta * C[M, N] + alpha * A[K, M]^T @ B[K, N]` in FP32.
    pub fn gemmTN(
        self: *const Engine,
        enc: *const metal.Encoder,
        a: metal.Buffer,
        b: metal.Buffer,
        c: metal.Buffer,
        m: u32,
        n: u32,
        k: u32,
        alpha: f32,
        beta: f32,
    ) void {
        if (m == 0 or n == 0) return;
        if (k == 0) {
            const out = c.slice(f32)[0 .. @as(usize, m) * n];
            if (beta == 0.0) {
                @memset(out, 0.0);
            } else if (beta != 1.0) {
                for (out) |*v| v.* *= beta;
            }
            return;
        }
        if (self.cpu_pool != null) {
            const as = a.slice(f32)[0 .. @as(usize, k) * m];
            const bs = b.slice(f32)[0 .. @as(usize, k) * n];
            const cs = c.slice(f32)[0 .. @as(usize, m) * n];
            if (beta == 0.0) {
                @memset(cs, 0.0);
            } else if (beta != 1.0) {
                for (cs) |*v| v.* *= beta;
            }
            for (0..k) |p| {
                const a_row = as[p * m ..][0..m];
                const b_row = bs[p * n ..][0..n];
                for (0..m) |i| {
                    const sa = alpha * a_row[i];
                    const c_row = cs[i * n ..][0..n];
                    for (c_row, b_row) |*cv, bv| cv.* += sa * bv;
                }
            }
            return;
        }
        if (self.dev.cuda_dev) |cdev| {
            if (cdev.hasCublas()) {
                const a_ptr = a.cudaDevicePtr(0, false);
                const b_ptr = b.cudaDevicePtr(0, false);
                const c_ptr = c.cudaDevicePtr(0, true);
                if (cdev.gemmSgemmTN(m, n, k, a_ptr, b_ptr, c_ptr, alpha, beta)) return;
            }
        }
        const gx64 = (n + 63) / 64;
        const gy64 = (m + 63) / 64;
        const params = GemmAlphaParams{ .M = m, .N = n, .K = k, .flags = 0, .alpha = alpha, .beta = beta };
        if (self.dev.isCuda()) {
            enc.setPipeline(self.p_gemm_f32_tn);
            enc.setBufferRo(a, 0, 0);
            enc.setBufferRo(b, 0, 1);
            enc.setBuffer(c, 0, 2);
            enc.setValue(params, 3);
            enc.dispatchGroups(.{ .width = gx64, .height = gy64 }, .{ .width = 128 });
            return;
        }
        const use_small = (m <= 48) or (m <= 128 and gx64 * gy64 < 48);
        if (use_small) {
            enc.setPipeline(self.p_gemm_f32_tn_small);
            enc.setBufferRo(a, 0, 0);
            enc.setBufferRo(b, 0, 1);
            enc.setBuffer(c, 0, 2);
            enc.setValue(params, 3);
            enc.dispatchGroups(.{ .width = (n + 31) / 32, .height = (m + 15) / 16 }, .{ .width = 64 });
        } else {
            enc.setPipeline(self.p_gemm_f32_tn);
            enc.setBufferRo(a, 0, 0);
            enc.setBufferRo(b, 0, 1);
            enc.setBuffer(c, 0, 2);
            enc.setValue(params, 3);
            enc.dispatchGroups(.{ .width = gx64, .height = gy64 }, .{ .width = 128 });
        }
    }

    pub fn gemmNT(
        self: *const Engine,
        enc: *const metal.Encoder,
        x: metal.Buffer,
        w: WeightBuf,
        bias: ?metal.Buffer,
        y: metal.Buffer,
        m: u32,
        n: u32,
        k: u32,
        accumulate: bool,
    ) void {
        if (m == 0 or n == 0 or k == 0) return;
        if (self.cpu_pool) |pool| {
            cpu_ops.gemmNT(pool, x, w, bias, y, m, n, k, accumulate);
            return;
        }
        // CUDA cuBLAS fast path:
        //   - F32: cuBLAS SGEMM always
        //   - BF16 (M >= 16): cached BF16 activation conversion + cuBLAS GemmEx (Tensor Cores, FP32 accum)
        //   - Q8 / Q4 (M >= 16): cached BF16 activation + GPU vectorized dequant to BF16 + cuBLAS GemmEx
        if (self.dev.cuda_dev) |cdev| {
            if (cdev.hasCublas()) {
                if (w.kind == .f32) {
                    const x_ptr = x.cudaDevicePtr(0, false);
                    const w_ptr = w.buf.cudaDevicePtr(0, false);
                    const y_ptr = y.cudaDevicePtr(0, true);
                    if (cdev.gemmSgemm(m, n, k, w_ptr, x_ptr, y_ptr, accumulate)) {
                        if (bias) |b_buf| self.launchAddBiasRowsCuda(enc, y, b_buf, m, n);
                        return;
                    }
                } else if (m >= 16 and (w.kind == .bf16 or w.kind == .q8 or w.kind == .q4)) {
                    const mk: usize = @as(usize, m) * k;
                    var tmp_diag: metal.Diag = .{};
                    if (cdev.ensureScratchBf16(mk, &tmp_diag)) |x_bf16_ptr| {
                        const x_ptr = x.cudaDevicePtr(0, false);
                        const xcb = x.cuda_buf.?;
                        const cache_hit = (cdev.scratch_bf16_src_id == xcb.id and
                            cdev.scratch_bf16_src_ver == xcb.version and
                            cdev.scratch_bf16_src_off == x.base_off and
                            cdev.scratch_bf16_src_n == mk);
                        if (!cache_hit) {
                            const mk_u32: u32 = @intCast(mk);
                            const vec_ok = (mk_u32 & 3) == 0 and ((x_ptr | x_bf16_ptr) & 15) == 0;
                            const n_threads: u32 = if (vec_ok) (mk_u32 >> 2) else mk_u32;
                            enc.setPipeline(self.p_f32_to_bf16_vec);
                            @memcpy(cdev.enc.slots[0][0..@sizeOf(u64)], std.mem.asBytes(&x_ptr));
                            @memcpy(cdev.enc.slots[1][0..@sizeOf(u64)], std.mem.asBytes(&x_bf16_ptr));
                            enc.setValue(mk_u32, 2);
                            enc.dispatchThreads(.{ .width = n_threads }, .{ .width = @min(n_threads, 256) });
                            cdev.scratch_bf16_src_id = xcb.id;
                            cdev.scratch_bf16_src_ver = xcb.version;
                            cdev.scratch_bf16_src_off = x.base_off;
                            cdev.scratch_bf16_src_n = mk;
                        }
                        const w_bf16_opt: ?u64 = switch (w.kind) {
                            .bf16 => w.buf.cudaDevicePtr(0, false),
                            .q8 => blk: {
                                const nk: usize = @as(usize, n) * k;
                                const wp = cdev.ensureScratchWBf16(nk, &tmp_diag) catch break :blk null;
                                const w_raw_ptr = w.buf.cudaDevicePtr(0, false);
                                const sc_ptr = w.scales.?.cudaDevicePtr(0, false);
                                const vec_ok = (k & 3) == 0 and (wp & 7) == 0 and (w_raw_ptr & 3) == 0;
                                const total_t: usize = if (vec_ok) (@as(usize, n) * (k >> 2)) else nk;
                                enc.setPipeline(self.p_dequant_q8_to_bf16);
                                @memcpy(cdev.enc.slots[0][0..@sizeOf(u64)], std.mem.asBytes(&w_raw_ptr));
                                @memcpy(cdev.enc.slots[1][0..@sizeOf(u64)], std.mem.asBytes(&sc_ptr));
                                @memcpy(cdev.enc.slots[2][0..@sizeOf(u64)], std.mem.asBytes(&wp));
                                enc.setValue(n, 3);
                                enc.setValue(k, 4);
                                enc.setValue(w.n_groups, 5);
                                enc.dispatchThreads(.{ .width = total_t }, .{ .width = @min(total_t, 256) });
                                break :blk wp;
                            },
                            .q4 => blk: {
                                const nk: usize = @as(usize, n) * k;
                                const wp = cdev.ensureScratchWBf16(nk, &tmp_diag) catch break :blk null;
                                const w_raw_ptr = w.buf.cudaDevicePtr(0, false);
                                const sc_ptr = w.scales.?.cudaDevicePtr(0, false);
                                const vec_ok = (k & 7) == 0 and (wp & 15) == 0 and (w_raw_ptr & 3) == 0;
                                const total_t: usize = if (vec_ok) (@as(usize, n) * (k >> 3)) else nk;
                                enc.setPipeline(self.p_dequant_q4_to_bf16);
                                @memcpy(cdev.enc.slots[0][0..@sizeOf(u64)], std.mem.asBytes(&w_raw_ptr));
                                @memcpy(cdev.enc.slots[1][0..@sizeOf(u64)], std.mem.asBytes(&sc_ptr));
                                @memcpy(cdev.enc.slots[2][0..@sizeOf(u64)], std.mem.asBytes(&wp));
                                enc.setValue(n, 3);
                                enc.setValue(k, 4);
                                enc.setValue(w.n_groups, 5);
                                enc.dispatchThreads(.{ .width = total_t }, .{ .width = @min(total_t, 256) });
                                break :blk wp;
                            },
                            .f32 => null,
                        };
                        if (w_bf16_opt) |w_bf16_ptr| {
                            const y_ptr = y.cudaDevicePtr(0, true);
                            if (cdev.gemmBf16(m, n, k, w_bf16_ptr, x_bf16_ptr, y_ptr, accumulate)) {
                                if (bias) |b_buf| self.launchAddBiasRowsCuda(enc, y, b_buf, m, n);
                                return;
                            }
                        }
                    } else |_| {}
                }
            }
        }
        const gx64 = (n + 63) / 64;
        const gy64 = (m + 63) / 64;
        const use_small = (m <= 48) or (m <= 128 and gx64 * gy64 < 48);
        const mode: u32 = (@as(u32, @intFromBool(bias != null))) | (@as(u32, @intFromBool(accumulate)) << 1);

        // Metal 4 TensorOps MPP Neural Accelerator fast path (empirically tuned via --bench-kernels).
        if (self.has_mpp and !self.disable_mpp and !self.dev.isCuda() and m >= 64 and n >= 32 and k >= 32) {
            const dev_mut: *metal.Device = @constCast(&self.dev);
            switch (w.kind) {
                .f32 => {
                    const use_64x128 = (self.p_mpp_gemm_f32_64x128_nt.obj != null and m >= 2048 and n >= 512);
                    const use_64x64 = !use_64x128 and (m >= 256 and n >= 512);
                    const bn_w: u32 = if (use_64x128) 128 else if (use_64x64) 64 else 32;
                    enc.setPipeline(if (use_64x128) self.p_mpp_gemm_f32_64x128_nt else if (use_64x64) self.p_mpp_gemm_f32_64x64_nt else self.p_mpp_gemm_f32_nt);
                    enc.setBuffer(x, 0, 0);
                    enc.setBuffer(w.buf, 0, 1);
                    enc.setBuffer(bias orelse self.dummy, 0, 2);
                    enc.setBuffer(y, 0, 3);
                    enc.setValue(GemmParams{ .M = m, .N = n, .K = k, .has_bias = mode }, 4);
                    enc.dispatchGroups(.{ .width = (n + bn_w - 1) / bn_w, .height = gy64 }, .{ .width = 128 });
                    return;
                },
                .bf16 => {
                    // Pairformer tall-skinny layers (M = T^2, K/N = 128..512) MUST hit bfloat x bfloat x16!
                    const use_x16 = (m >= 64 and ((n >= 256 and k >= 256) or (m >= 1024 and n >= 64 and k >= 64)));
                    if (use_x16) {
                        if (self.metal_scratch) |ms| {
                            const mk: usize = @as(usize, m) * k;
                            if (ms.ensureBuf(dev_mut, &ms.x_bf16, &ms.x_bf16_cap, mk * 2)) |xb| {
                                const mk_u32: u32 = @intCast(mk);
                                const nt: u32 = if ((mk_u32 & 3) == 0) (mk_u32 >> 2) else mk_u32;
                                enc.setPipeline(self.p_metal_f32_to_bf16);
                                enc.setBuffer(x, 0, 0);
                                enc.setBuffer(xb, 0, 1);
                                enc.setValue(ConvNParams{ .n = mk_u32 }, 2);
                                enc.dispatchThreads(.{ .width = nt }, .{ .width = @min(nt, 256) });
                                const use_64x128 = (self.p_mpp_gemm_bf16_64x128_x16_nt.obj != null and m >= 2048 and n >= 512);
                                const use_64x64 = !use_64x128 and (m >= 128 and (n >= 1024 or (m >= 2048 and n >= 128)));
                                const bn_w: u32 = if (use_64x128) 128 else if (use_64x64) 64 else 32;
                                enc.setPipeline(if (use_64x128) self.p_mpp_gemm_bf16_64x128_x16_nt else if (use_64x64) self.p_mpp_gemm_bf16_64x64_x16_nt else self.p_mpp_gemm_bf16_x16_nt);
                                enc.setBuffer(xb, 0, 0);
                                enc.setBuffer(w.buf, 0, 1);
                                enc.setBuffer(bias orelse self.dummy, 0, 2);
                                enc.setBuffer(y, 0, 3);
                                enc.setValue(GemmParams{ .M = m, .N = n, .K = k, .has_bias = mode }, 4);
                                enc.dispatchGroups(.{ .width = (n + bn_w - 1) / bn_w, .height = gy64 }, .{ .width = 128 });
                                return;
                            }
                        }
                    }
                    const use_64x64 = (m >= 128 and n >= 512);
                    enc.setPipeline(if (use_64x64) self.p_mpp_gemm_bf16_64x64_nt else self.p_mpp_gemm_bf16_nt);
                    enc.setBuffer(x, 0, 0);
                    enc.setBuffer(w.buf, 0, 1);
                    enc.setBuffer(bias orelse self.dummy, 0, 2);
                    enc.setBuffer(y, 0, 3);
                    enc.setValue(GemmParams{ .M = m, .N = n, .K = k, .has_bias = mode }, 4);
                    enc.dispatchGroups(.{ .width = (n + (if (use_64x64) @as(u32, 63) else 31)) / (if (use_64x64) @as(u32, 64) else 32), .height = gy64 }, .{ .width = 128 });
                    return;
                },
                .q8, .q4 => {
                    if (m >= 64 and ((n >= 256 and k >= 256) or (m >= 1024 and n >= 64 and k >= 64))) {
                        if (self.metal_scratch) |ms| {
                            const mk: usize = @as(usize, m) * k;
                            const nk: usize = @as(usize, n) * k;
                            const xb_opt = ms.ensureBuf(dev_mut, &ms.x_bf16, &ms.x_bf16_cap, mk * 2);
                            const wb_opt = ms.ensureBuf(dev_mut, &ms.w_bf16, &ms.w_bf16_cap, nk * 2);
                            if (xb_opt != null and wb_opt != null) {
                                const xb = xb_opt.?;
                                const wb = wb_opt.?;
                                const mk_u32: u32 = @intCast(mk);
                                const nt_x: u32 = if ((mk_u32 & 3) == 0) (mk_u32 >> 2) else mk_u32;
                                enc.setPipeline(self.p_metal_f32_to_bf16);
                                enc.setBuffer(x, 0, 0);
                                enc.setBuffer(xb, 0, 1);
                                enc.setValue(ConvNParams{ .n = mk_u32 }, 2);
                                enc.dispatchThreads(.{ .width = nt_x }, .{ .width = @min(nt_x, 256) });

                                const nt_w: usize = if (w.kind == .q8)
                                    (if ((k & 3) == 0) (@as(usize, n) * (k >> 2)) else nk)
                                else
                                    (if ((k & 7) == 0) (@as(usize, n) * (k >> 3)) else nk);
                                enc.setPipeline(if (w.kind == .q8) self.p_metal_dequant_q8_to_bf16 else self.p_metal_dequant_q4_to_bf16);
                                enc.setBuffer(w.buf, 0, 0);
                                enc.setBuffer(w.scales.?, 0, 1);
                                enc.setBuffer(wb, 0, 2);
                                enc.setValue(DequantParams{ .N = n, .K = k, .n_groups = w.n_groups }, 3);
                                enc.dispatchThreads(.{ .width = nt_w }, .{ .width = @min(nt_w, 256) });

                                const use_64x128 = (self.p_mpp_gemm_bf16_64x128_x16_nt.obj != null and m >= 2048 and n >= 512);
                                const use_64x64 = !use_64x128 and (m >= 128 and (n >= 1024 or (m >= 2048 and n >= 128)));
                                const bn_w: u32 = if (use_64x128) 128 else if (use_64x64) 64 else 32;
                                enc.setPipeline(if (use_64x128) self.p_mpp_gemm_bf16_64x128_x16_nt else if (use_64x64) self.p_mpp_gemm_bf16_64x64_x16_nt else self.p_mpp_gemm_bf16_x16_nt);
                                enc.setBuffer(xb, 0, 0);
                                enc.setBuffer(wb, 0, 1);
                                enc.setBuffer(bias orelse self.dummy, 0, 2);
                                enc.setBuffer(y, 0, 3);
                                enc.setValue(GemmParams{ .M = m, .N = n, .K = k, .has_bias = mode }, 4);
                                enc.dispatchGroups(.{ .width = (n + bn_w - 1) / bn_w, .height = gy64 }, .{ .width = 128 });
                                return;
                            }
                        }
                    }
                },
            }
        }
        switch (w.kind) {
            .f32, .bf16 => {
                if (use_small) {
                    enc.setPipeline(if (w.kind == .bf16) self.p_gemm_bf16_nt_small else self.p_gemm_f32_nt_small);
                    enc.setBuffer(x, 0, 0);
                    enc.setBuffer(w.buf, 0, 1);
                    enc.setBuffer(bias orelse self.dummy, 0, 2);
                    enc.setBuffer(y, 0, 3);
                    enc.setValue(GemmParams{ .M = m, .N = n, .K = k, .has_bias = mode }, 4);
                    enc.dispatchGroups(.{ .width = (n + 31) / 32, .height = (m + 15) / 16 }, .{ .width = 64 });
                } else {
                    enc.setPipeline(if (w.kind == .bf16) self.p_gemm_bf16_nt else self.p_gemm_f32_nt);
                    enc.setBuffer(x, 0, 0);
                    enc.setBuffer(w.buf, 0, 1);
                    enc.setBuffer(bias orelse self.dummy, 0, 2);
                    enc.setBuffer(y, 0, 3);
                    enc.setValue(GemmParams{ .M = m, .N = n, .K = k, .has_bias = mode }, 4);
                    enc.dispatchGroups(.{ .width = gx64, .height = gy64 }, .{ .width = 128 });
                }
            },
            .q8, .q4 => {
                if (use_small) {
                    enc.setPipeline(if (w.kind == .q8) self.p_gemm_q8_nt_small else self.p_gemm_q4_nt_small);
                    enc.setBuffer(x, 0, 0);
                    enc.setBuffer(w.buf, 0, 1);
                    enc.setBuffer(w.scales.?, 0, 2);
                    enc.setBuffer(bias orelse self.dummy, 0, 3);
                    enc.setBuffer(y, 0, 4);
                    enc.setValue(GemmQParams{ .M = m, .N = n, .K = k, .has_bias = mode, .n_groups = w.n_groups }, 5);
                    enc.dispatchGroups(.{ .width = (n + 31) / 32, .height = (m + 15) / 16 }, .{ .width = 64 });
                } else {
                    enc.setPipeline(if (w.kind == .q8) self.p_gemm_q8_nt else self.p_gemm_q4_nt);
                    enc.setBuffer(x, 0, 0);
                    enc.setBuffer(w.buf, 0, 1);
                    enc.setBuffer(w.scales.?, 0, 2);
                    enc.setBuffer(bias orelse self.dummy, 0, 3);
                    enc.setBuffer(y, 0, 4);
                    enc.setValue(GemmQParams{ .M = m, .N = n, .K = k, .has_bias = mode, .n_groups = w.n_groups }, 5);
                    enc.dispatchGroups(.{ .width = gx64, .height = gy64 }, .{ .width = 128 });
                }
            },
        }
    }

    fn launchAddBiasRowsCuda(self: *const Engine, enc: *const metal.Encoder, y: metal.Buffer, b_buf: metal.Buffer, m: u32, n: u32) void {
        const y_ptr = y.cudaDevicePtr(0, true);
        const b_ptr = b_buf.cudaDevicePtr(0, false);
        const vec_ok = (n & 3) == 0 and ((y_ptr | b_ptr) & 15) == 0;
        const total_t: usize = if (vec_ok) (@as(usize, m) * (n >> 2)) else (@as(usize, m) * n);
        enc.setPipeline(self.p_add_bias_rows);
        enc.setBuffer(y, 0, 0);
        enc.setBufferRo(b_buf, 0, 1);
        enc.setValue(m, 2);
        enc.setValue(n, 3);
        enc.dispatchThreads(.{ .width = total_t }, .{ .width = @min(total_t, 256) });
    }

    fn normThreads(dim: u32) usize {
        if (dim <= 256) return 32;
        return 256;
    }

    pub fn layerNorm(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, w: ?metal.Buffer, b: ?metal.Buffer, y: metal.Buffer, rows: u32, dim: u32, eps: f32) void {
        if (rows == 0 or dim == 0) return;
        if (self.cpu_pool) |pool| {
            cpu_ops.layerNorm(pool, x, w, b, y, rows, dim, eps);
            return;
        }
        const flags: u32 = (@as(u32, @intFromBool(w != null))) | (@as(u32, @intFromBool(b != null)) << 1);
        if (self.dev.isCuda() and dim >= 128 and dim <= 512 and (dim & 3) == 0 and
            (x.base_off & 15) == 0 and (y.base_off & 15) == 0 and
            (if (w) |wb| (wb.base_off & 15) == 0 else true) and
            (if (b) |bb| (bb.base_off & 15) == 0 else true))
        {
            enc.setPipeline(self.p_layer_norm_vec);
            enc.setBufferRo(x, 0, 0);
            enc.setBufferRo(w orelse self.dummy, 0, 1);
            enc.setBufferRo(b orelse self.dummy, 0, 2);
            enc.setBuffer(y, 0, 3);
            enc.setValue(NormParams{ .rows = rows, .dim = dim, .eps = eps, .flags = flags }, 4);
            enc.dispatchGroups(.{ .width = (rows + 7) / 8 }, .{ .width = 256 });
            return;
        }
        enc.setPipeline(self.p_layer_norm);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(w orelse self.dummy, 0, 1);
        enc.setBuffer(b orelse self.dummy, 0, 2);
        enc.setBuffer(y, 0, 3);
        enc.setValue(NormParams{ .rows = rows, .dim = dim, .eps = eps, .flags = flags }, 4);
        enc.dispatchGroups(.{ .width = rows }, .{ .width = normThreads(dim) });
    }

    pub fn rmsNorm(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, w: ?metal.Buffer, y: metal.Buffer, rows: u32, dim: u32, eps: f32, eps_outside_sqrt: bool) void {
        if (rows == 0 or dim == 0) return;
        if (self.cpu_pool) |pool| {
            cpu_ops.rmsNorm(pool, x, w, y, rows, dim, eps, eps_outside_sqrt);
            return;
        }
        const flags: u32 = (@as(u32, @intFromBool(w != null))) | (@as(u32, @intFromBool(eps_outside_sqrt)) << 1);
        if (self.dev.isCuda() and dim >= 128 and dim <= 512 and (dim & 3) == 0 and
            (x.base_off & 15) == 0 and (y.base_off & 15) == 0 and
            (if (w) |wb| (wb.base_off & 15) == 0 else true))
        {
            enc.setPipeline(self.p_rms_norm_vec);
            enc.setBufferRo(x, 0, 0);
            enc.setBufferRo(w orelse self.dummy, 0, 1);
            enc.setBuffer(y, 0, 2);
            enc.setValue(NormParams{ .rows = rows, .dim = dim, .eps = eps, .flags = flags }, 3);
            enc.dispatchGroups(.{ .width = (rows + 7) / 8 }, .{ .width = 256 });
            return;
        }
        enc.setPipeline(self.p_rms_norm);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(w orelse self.dummy, 0, 1);
        enc.setBuffer(y, 0, 2);
        enc.setValue(NormParams{ .rows = rows, .dim = dim, .eps = eps, .flags = flags }, 3);
        enc.dispatchGroups(.{ .width = rows }, .{ .width = normThreads(dim) });
    }

    pub fn modulateLN(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, mod: metal.Buffer, y: metal.Buffer, rows: u32, dim: u32, eps: f32, shift_off: u32, scale_off: u32) void {
        if (rows == 0 or dim == 0) return;
        if (self.cpu_pool) |pool| {
            cpu_ops.modulateLN(pool, x, mod, y, rows, dim, eps, shift_off, scale_off);
            return;
        }
        if (self.dev.isCuda() and dim >= 128 and dim <= 512 and (dim & 3) == 0 and
            (x.base_off & 15) == 0 and (y.base_off & 15) == 0 and (mod.base_off & 15) == 0 and
            (shift_off & 3) == 0 and (scale_off & 3) == 0)
        {
            enc.setPipeline(self.p_modulate_ln_vec);
            enc.setBufferRo(x, 0, 0);
            enc.setBufferRo(mod, 0, 1);
            enc.setBuffer(y, 0, 2);
            enc.setValue(ModParams{ .rows = rows, .dim = dim, .eps = eps, .shift_off = shift_off, .scale_off = scale_off }, 3);
            enc.dispatchGroups(.{ .width = (rows + 7) / 8 }, .{ .width = 256 });
            return;
        }
        enc.setPipeline(self.p_modulate_ln);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(mod, 0, 1);
        enc.setBuffer(y, 0, 2);
        enc.setValue(ModParams{ .rows = rows, .dim = dim, .eps = eps, .shift_off = shift_off, .scale_off = scale_off }, 3);
        enc.dispatchGroups(.{ .width = rows }, .{ .width = normThreads(dim) });
    }

    pub fn siluInplace(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, n: u32) void {
        if (n == 0) return;
        if (self.cpu_pool) |pool| {
            cpu_ops.siluInplace(pool, x, n);
            return;
        }
        enc.setPipeline(self.p_silu_inplace);
        enc.setBuffer(x, 0, 0);
        enc.setValue(n, 1);
        enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn siluMul(self: *const Engine, enc: *const metal.Encoder, a: metal.Buffer, b: metal.Buffer, o: metal.Buffer, n: u32) void {
        if (n == 0) return;
        if (self.cpu_pool) |pool| {
            cpu_ops.siluMul(pool, a, b, o, n);
            return;
        }
        enc.setPipeline(self.p_silu_mul);
        enc.setBuffer(a, 0, 0);
        enc.setBuffer(b, 0, 1);
        enc.setBuffer(o, 0, 2);
        enc.setValue(n, 3);
        enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn swigluSplit(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, o: metal.Buffer, rows: u32, half_dim: u32) void {
        if (rows == 0 or half_dim == 0) return;
        if (self.cpu_pool) |pool| {
            cpu_ops.swigluSplit(pool, x, o, rows, half_dim);
            return;
        }
        enc.setPipeline(self.p_swiglu_split);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(o, 0, 1);
        enc.setValue(SplitParams{ .rows = rows, .half_dim = half_dim }, 2);
        enc.dispatchThreads(.{ .width = half_dim, .height = rows }, .{ .width = @min(half_dim, 64), .height = @min(rows, 4) });
    }

    pub fn gatedAdd(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, y: metal.Buffer, mod: metal.Buffer, rows: u32, dim: u32, gate_off: u32) void {
        if (rows == 0 or dim == 0) return;
        if (self.cpu_pool) |pool| {
            cpu_ops.gatedAdd(pool, x, y, mod, rows, dim, gate_off);
            return;
        }
        enc.setPipeline(self.p_gated_add);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(y, 0, 1);
        enc.setBuffer(mod, 0, 2);
        enc.setValue(GateParams{ .rows = rows, .dim = dim, .gate_off = gate_off }, 3);
        enc.dispatchThreads(.{ .width = dim, .height = rows }, .{ .width = @min(dim, 64), .height = @min(rows, 4) });
    }

    pub fn addScaled(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, y: metal.Buffer, n: u32, alpha: f32) void {
        if (n == 0) return;
        if (self.cpu_pool) |pool| {
            cpu_ops.addScaled(pool, x, y, n, alpha);
            return;
        }
        enc.setPipeline(self.p_add_scaled);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(y, 0, 1);
        enc.setValue(ScaleAddParams{ .n = n, .alpha = alpha }, 2);
        enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn clipInplace(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, n: u32, limit: f32) void {
        if (n == 0) return;
        if (self.cpu_pool) |pool| {
            cpu_ops.clipInplace(pool, x, n, limit);
            return;
        }
        enc.setPipeline(self.p_clip_inplace);
        enc.setBuffer(x, 0, 0);
        enc.setValue(ClipParams{ .n = n, .limit = limit }, 1);
        enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn rope1D(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, cos_tab: metal.Buffer, sin_tab: metal.Buffer, L: u32, H: u32, D: u32) void {
        if (L == 0 or H == 0 or D < 2) return;
        if (self.cpu_pool) |pool| {
            cpu_ops.rope1D(pool, x, cos_tab, sin_tab, L, H, D);
            return;
        }
        enc.setPipeline(self.p_rope_1d);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(cos_tab, 0, 1);
        enc.setBuffer(sin_tab, 0, 2);
        enc.setValue(Rope1DParams{ .L = L, .H = H, .D = D }, 3);
        const half_d = D / 2;
        enc.dispatchThreads(.{ .width = half_d, .height = H, .depth = L }, .{ .width = @min(half_d, 32), .height = @min(H, 4), .depth = 1 });
    }

    pub fn ropeND(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, cos_tab: metal.Buffer, sin_tab: metal.Buffer, L: u32, H: u32, D: u32) void {
        if (L == 0 or H == 0 or D < 2) return;
        if (self.cpu_pool) |pool| {
            cpu_ops.ropeND(pool, x, cos_tab, sin_tab, L, H, D);
            return;
        }
        enc.setPipeline(self.p_rope_nd);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(cos_tab, 0, 1);
        enc.setBuffer(sin_tab, 0, 2);
        enc.setValue(RopeNDParams{ .L = L, .H = H, .D = D, .qkv_stride = H * D, .qkv_off = 0 }, 3);
        const half_d = D / 2;
        enc.dispatchThreads(.{ .width = half_d, .height = H, .depth = L }, .{ .width = @min(half_d, 32), .height = @min(H, 4), .depth = 1 });
    }

    pub fn splitQkv(self: *const Engine, enc: *const metal.Encoder, qkv: metal.Buffer, q: metal.Buffer, k: metal.Buffer, v: metal.Buffer, L: u32, C: u32) void {
        if (L == 0 or C == 0) return;
        if (self.cpu_pool) |pool| {
            cpu_ops.splitQkv(pool, qkv, q, k, v, L, C);
            return;
        }
        enc.setPipeline(self.p_split_qkv);
        enc.setBuffer(qkv, 0, 0);
        enc.setBuffer(q, 0, 1);
        enc.setBuffer(k, 0, 2);
        enc.setBuffer(v, 0, 3);
        enc.setValue(SplitQkvParams{ .L = L, .C = C }, 4);
        enc.dispatchThreads(.{ .width = C, .height = L }, .{ .width = @min(C, 64), .height = @min(L, 4) });
    }

    pub fn sdpa(
        self: *const Engine,
        enc: *const metal.Encoder,
        q: metal.Buffer,
        k: metal.Buffer,
        v: metal.Buffer,
        mask: ?metal.Buffer,
        o: metal.Buffer,
        L: u32,
        H_q: u32,
        H_kv: u32,
        D: u32,
        n_queries: u32,
        n_keys: u32,
    ) void {
        self.sdpaEx(enc, q, k, v, if (mask != null) .u8_matrix else .none, mask, o, L, H_q, H_kv, D, n_queries, n_keys);
    }

    pub fn sdpaEx(
        self: *const Engine,
        enc: *const metal.Encoder,
        q: metal.Buffer,
        k: metal.Buffer,
        v: metal.Buffer,
        mask_mode: SdpaMaskMode,
        mask_buf: ?metal.Buffer,
        o: metal.Buffer,
        L: u32,
        H_q: u32,
        H_kv: u32,
        D: u32,
        n_queries: u32,
        n_keys: u32,
    ) void {
        if (L == 0 or H_q == 0 or H_kv == 0 or D == 0) return;
        if (self.cpu_pool) |pool| {
            cpu_ops.sdpaEx(pool, q, k, v, mask_mode, mask_buf, o, L, H_q, H_kv, D, n_queries, n_keys);
            return;
        }
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        const params = SdpaParams{
            .L = L,
            .H_q = H_q,
            .H_kv = H_kv,
            .D = D,
            .scale = scale,
            .mask_mode = @backingInt(mask_mode),
            .n_queries = n_queries,
            .n_keys = n_keys,
        };
        if (!self.dev.isCuda() and (D == 32 or D == 64 or D == 128) and L >= 32) {
            const use_mpp_sdpa = self.has_mpp and !self.disable_mpp and self.bf16_mode and mask_mode == .none and
                ((D == 64 and L >= 192) or (D == 128 and L >= 320));
            if (use_mpp_sdpa) {
                const mp = if (D == 64) self.p_mpp_sdpa_flash_bf16_d64 else self.p_mpp_sdpa_flash_bf16_d128;
                if (mp.obj != null) {
                    enc.setPipeline(mp);
                    enc.setBuffer(q, 0, 0);
                    enc.setBuffer(k, 0, 1);
                    enc.setBuffer(v, 0, 2);
                    enc.setBuffer(o, 0, 3);
                    enc.setValue(params, 4);
                    enc.dispatchGroups(.{ .width = (L + 31) / 32, .height = H_q }, .{ .width = 128 });
                    return;
                }
            }
            const fp = switch (D) {
                32 => self.p_sdpa_flash_d32,
                64 => self.p_sdpa_flash_d64,
                128 => self.p_sdpa_flash_d128,
                else => unreachable,
            };
            enc.setPipeline(fp);
            enc.setBuffer(q, 0, 0);
            enc.setBuffer(k, 0, 1);
            enc.setBuffer(v, 0, 2);
            enc.setBuffer(mask_buf orelse self.dummy, 0, 3);
            enc.setBuffer(o, 0, 4);
            enc.setValue(params, 5);
            enc.dispatchGroups(.{ .width = (L + 31) / 32, .height = H_q }, .{ .width = 128 });
            return;
        }
        enc.setPipeline(self.p_sdpa);
        enc.setBuffer(q, 0, 0);
        enc.setBuffer(k, 0, 1);
        enc.setBuffer(v, 0, 2);
        enc.setBuffer(mask_buf orelse self.dummy, 0, 3);
        enc.setBuffer(o, 0, 4);
        enc.setValue(params, 5);
        if (self.dev.isCuda() and D <= 128) {
            enc.dispatchGroups(.{ .width = (L + 63) / 64, .height = H_q }, .{ .width = 128 });
        } else {
            enc.dispatchGroups(.{ .width = L, .height = H_q }, .{ .width = 32 });
        }
    }

    pub fn gatherRows(self: *const Engine, enc: *const metal.Encoder, src: metal.Buffer, idx: metal.Buffer, out: metal.Buffer, n_out: u32, dim: u32) void {
        if (n_out == 0 or dim == 0) return;
        if (self.cpu_pool) |pool| {
            cpu_ops.gatherRows(pool, src, idx, out, n_out, dim);
            return;
        }
        enc.setPipeline(self.p_gather_rows);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(idx, 0, 1);
        enc.setBuffer(out, 0, 2);
        enc.setValue(GatherParams{ .n_out = n_out, .dim = dim }, 3);
        enc.dispatchThreads(.{ .width = dim, .height = n_out }, .{ .width = @min(dim, 64), .height = @min(n_out, 4) });
    }

    pub fn poolTokens(self: *const Engine, enc: *const metal.Encoder, src: metal.Buffer, pool_idx: metal.Buffer, pool_w: metal.Buffer, out: metal.Buffer, n_tokens: u32, max_atoms: u32, dim: u32) void {
        if (n_tokens == 0 or max_atoms == 0 or dim == 0) return;
        if (self.cpu_pool) |pool| {
            cpu_ops.poolTokens(pool, src, pool_idx, pool_w, out, n_tokens, max_atoms, dim);
            return;
        }
        enc.setPipeline(self.p_pool_tokens);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(pool_idx, 0, 1);
        enc.setBuffer(pool_w, 0, 2);
        enc.setBuffer(out, 0, 3);
        enc.setValue(PoolParams{ .n_tokens = n_tokens, .max_atoms = max_atoms, .dim = dim }, 4);
        enc.dispatchThreads(.{ .width = dim, .height = n_tokens }, .{ .width = @min(dim, 64), .height = @min(n_tokens, 4) });
    }

    pub fn sdpaTrainFwd(self: *const Engine, enc: *const metal.Encoder, q: metal.Buffer, k: metal.Buffer, v: metal.Buffer, out: metal.Buffer, lse: metal.Buffer, L: u32, H: u32, D: u32, n_queries: u32, n_keys: u32) void {
        if (L == 0 or H == 0 or D == 0) return;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        enc.setPipeline(self.p_sdpa_train_fwd);
        enc.setBufferRo(q, 0, 0);
        enc.setBufferRo(k, 0, 1);
        enc.setBufferRo(v, 0, 2);
        enc.setBuffer(out, 0, 3);
        enc.setBuffer(lse, 0, 4);
        enc.setValue(SdpaTrainParams{ .L = L, .H = H, .D = D, .n_queries = n_queries, .n_keys = n_keys, .scale = scale }, 5);
        enc.dispatchGroups(.{ .width = L, .height = H }, .{ .width = 32 });
    }

    pub fn sdpaTrainBwdQ(self: *const Engine, enc: *const metal.Encoder, q: metal.Buffer, k: metal.Buffer, v: metal.Buffer, o: metal.Buffer, do_buf: metal.Buffer, lse: metal.Buffer, dq: metal.Buffer, delta: metal.Buffer, L: u32, H: u32, D: u32, n_queries: u32, n_keys: u32) void {
        if (L == 0 or H == 0 or D == 0) return;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        enc.setPipeline(self.p_sdpa_train_bwd_q);
        enc.setBufferRo(q, 0, 0);
        enc.setBufferRo(k, 0, 1);
        enc.setBufferRo(v, 0, 2);
        enc.setBufferRo(o, 0, 3);
        enc.setBufferRo(do_buf, 0, 4);
        enc.setBufferRo(lse, 0, 5);
        enc.setBuffer(dq, 0, 6);
        enc.setBuffer(delta, 0, 7);
        enc.setValue(SdpaTrainParams{ .L = L, .H = H, .D = D, .n_queries = n_queries, .n_keys = n_keys, .scale = scale }, 8);
        enc.dispatchGroups(.{ .width = L, .height = H }, .{ .width = 32 });
    }

    pub fn sdpaTrainBwdKV(self: *const Engine, enc: *const metal.Encoder, q: metal.Buffer, k: metal.Buffer, v: metal.Buffer, do_buf: metal.Buffer, lse: metal.Buffer, delta: metal.Buffer, dk: metal.Buffer, dv: metal.Buffer, L: u32, H: u32, D: u32, n_queries: u32, n_keys: u32) void {
        if (L == 0 or H == 0 or D == 0) return;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        enc.setPipeline(self.p_sdpa_train_bwd_kv);
        enc.setBufferRo(q, 0, 0);
        enc.setBufferRo(k, 0, 1);
        enc.setBufferRo(v, 0, 2);
        enc.setBufferRo(do_buf, 0, 3);
        enc.setBufferRo(lse, 0, 4);
        enc.setBufferRo(delta, 0, 5);
        enc.setBuffer(dk, 0, 6);
        enc.setBuffer(dv, 0, 7);
        enc.setValue(SdpaTrainParams{ .L = L, .H = H, .D = D, .n_queries = n_queries, .n_keys = n_keys, .scale = scale }, 8);
        enc.dispatchGroups(.{ .width = L, .height = H }, .{ .width = 32 });
    }

    pub fn rmsNormBwdDx(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, w: metal.Buffer, dy: metal.Buffer, dx: metal.Buffer, rows: u32, dim: u32, eps: f32, eps_outside: bool, accum: bool) void {
        if (rows == 0 or dim == 0) return;
        const flags: u32 = @as(u32, @intFromBool(eps_outside)) | (@as(u32, @intFromBool(accum)) << 1);
        enc.setPipeline(self.p_rms_norm_bwd_dx);
        enc.setBufferRo(x, 0, 0);
        enc.setBufferRo(w, 0, 1);
        enc.setBufferRo(dy, 0, 2);
        enc.setBuffer(dx, 0, 3);
        enc.setValue(RmsNormBwdParams{ .rows = rows, .dim = dim, .eps = eps, .flags = flags }, 4);
        enc.dispatchGroups(.{ .width = rows }, .{ .width = 32 });
    }

    pub fn ropeNDBwd(self: *const Engine, enc: *const metal.Encoder, dx: metal.Buffer, cos_tab: metal.Buffer, sin_tab: metal.Buffer, L: u32, H: u32, D: u32) void {
        if (L == 0 or H == 0 or D < 2) return;
        const half_d = D / 2;
        enc.setPipeline(self.p_rope_nd_bwd);
        enc.setBuffer(dx, 0, 0);
        enc.setBufferRo(cos_tab, 0, 1);
        enc.setBufferRo(sin_tab, 0, 2);
        enc.setValue(RopeNDParams{ .L = L, .H = H, .D = D, .qkv_stride = 0, .qkv_off = 0 }, 3);
        enc.dispatchThreads(.{ .width = half_d, .height = H, .depth = L }, .{ .width = @min(half_d, 32), .height = 1, .depth = 1 });
    }

    pub fn packDqkv(self: *const Engine, enc: *const metal.Encoder, dq: metal.Buffer, dk: metal.Buffer, dv: metal.Buffer, dqkv: metal.Buffer, L: u32, C: u32) void {
        if (L == 0 or C == 0) return;
        enc.setPipeline(self.p_pack_dqkv);
        enc.setBufferRo(dq, 0, 0);
        enc.setBufferRo(dk, 0, 1);
        enc.setBufferRo(dv, 0, 2);
        enc.setBuffer(dqkv, 0, 3);
        enc.setValue(SplitQkvParams{ .L = L, .C = C }, 4);
        enc.dispatchThreads(.{ .width = C, .height = L }, .{ .width = @min(C, 64), .height = 1 });
    }

    pub fn siluMulBwd(self: *const Engine, enc: *const metal.Encoder, u: metal.Buffer, v: metal.Buffer, dz: metal.Buffer, du: metal.Buffer, dv: metal.Buffer, n: u32) void {
        if (n == 0) return;
        enc.setPipeline(self.p_silu_mul_bwd);
        enc.setBufferRo(u, 0, 0);
        enc.setBufferRo(v, 0, 1);
        enc.setBufferRo(dz, 0, 2);
        enc.setBuffer(du, 0, 3);
        enc.setBuffer(dv, 0, 4);
        enc.setValue(n, 5);
        enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn gatedAddBwdMul(self: *const Engine, enc: *const metal.Encoder, dy: metal.Buffer, mod6: metal.Buffer, dproj: metal.Buffer, rows: u32, dim: u32, gate_off: u32) void {
        if (rows == 0 or dim == 0) return;
        enc.setPipeline(self.p_gated_add_bwd_mul);
        enc.setBufferRo(dy, 0, 0);
        enc.setBufferRo(mod6, 0, 1);
        enc.setBuffer(dproj, 0, 2);
        enc.setValue(GateParams{ .rows = rows, .dim = dim, .gate_off = gate_off }, 3);
        enc.dispatchThreads(.{ .width = dim, .height = rows }, .{ .width = @min(dim, 64), .height = 1 });
    }

    pub fn modulateLNBwdDx(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, mod6: metal.Buffer, dy: metal.Buffer, dx: metal.Buffer, rows: u32, dim: u32, eps: f32, scale_off: u32, accum: bool) void {
        if (rows == 0 or dim == 0) return;
        enc.setPipeline(self.p_modulate_ln_bwd_dx);
        enc.setBufferRo(x, 0, 0);
        enc.setBufferRo(mod6, 0, 1);
        enc.setBufferRo(dy, 0, 2);
        enc.setBuffer(dx, 0, 3);
        enc.setValue(ModBwdParams{ .rows = rows, .dim = dim, .eps = eps, .scale_off = scale_off, .dx_accum = @intFromBool(accum) }, 4);
        enc.dispatchGroups(.{ .width = rows }, .{ .width = normThreads(dim) });
    }

    pub fn layerNormBwdDx(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, gamma: ?metal.Buffer, dy: metal.Buffer, dx: metal.Buffer, rows: u32, dim: u32, eps: f32, accum: bool) void {
        if (rows == 0 or dim == 0) return;
        const flags: u32 = @as(u32, @intFromBool(gamma != null)) | (@as(u32, @intFromBool(accum)) << 1);
        enc.setPipeline(self.p_layer_norm_bwd_dx);
        enc.setBufferRo(x, 0, 0);
        enc.setBufferRo(gamma orelse self.dummy, 0, 1);
        enc.setBufferRo(dy, 0, 2);
        enc.setBuffer(dx, 0, 3);
        enc.setValue(NormParams{ .rows = rows, .dim = dim, .eps = eps, .flags = flags }, 4);
        enc.dispatchGroups(.{ .width = rows }, .{ .width = normThreads(dim) });
    }

    pub fn scatterAddByRange(self: *const Engine, enc: *const metal.Encoder, d_atom: metal.Buffer, tok_start: metal.Buffer, tok_end: metal.Buffer, d_tok: metal.Buffer, n_tokens: u32, dim: u32) void {
        if (n_tokens == 0 or dim == 0) return;
        enc.setPipeline(self.p_scatter_add_by_range);
        enc.setBufferRo(d_atom, 0, 0);
        enc.setBufferRo(tok_start, 0, 1);
        enc.setBufferRo(tok_end, 0, 2);
        enc.setBuffer(d_tok, 0, 3);
        enc.setValue(ScatterRangeParams{ .n_tokens = n_tokens, .dim = dim }, 4);
        enc.dispatchThreads(.{ .width = dim, .height = n_tokens }, .{ .width = @min(dim, 64), .height = 1 });
    }

    pub fn fourierEncode(self: *const Engine, enc: *const metal.Encoder, pos: metal.Buffer, freqs: metal.Buffer, out: metal.Buffer, N: u32, in_dim: u32, num_freqs: u32, out_stride: u32, out_off: u32) void {
        if (N == 0 or in_dim == 0 or num_freqs == 0) return;
        if (self.cpu_pool) |pool| {
            cpu_ops.fourierEncode(pool, pos, freqs, out, N, in_dim, num_freqs, out_stride, out_off);
            return;
        }
        enc.setPipeline(self.p_fourier_encode);
        enc.setBuffer(pos, 0, 0);
        enc.setBuffer(freqs, 0, 1);
        enc.setBuffer(out, 0, 2);
        enc.setValue(FourierParams{ .N = N, .in_dim = in_dim, .num_freqs = num_freqs, .out_stride = out_stride, .out_off = out_off }, 3);
        enc.dispatchThreads(.{ .width = num_freqs, .height = in_dim, .depth = N }, .{ .width = @min(num_freqs, 32), .height = in_dim, .depth = 1 });
    }

    pub fn copyCols(self: *const Engine, enc: *const metal.Encoder, src: metal.Buffer, dst: metal.Buffer, rows: u32, cols: u32, src_stride: u32, src_off: u32, dst_stride: u32, dst_off: u32) void {
        if (rows == 0 or cols == 0) return;
        if (self.cpu_pool) |pool| {
            cpu_ops.copyCols(pool, src, dst, rows, cols, src_stride, src_off, dst_stride, dst_off);
            return;
        }
        enc.setPipeline(self.p_copy_cols);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(dst, 0, 1);
        enc.setValue(CopyColsParams{ .rows = rows, .cols = cols, .src_stride = src_stride, .src_off = src_off, .dst_stride = dst_stride, .dst_off = dst_off }, 2);
        enc.dispatchThreads(.{ .width = cols, .height = rows }, .{ .width = @min(cols, 64), .height = @min(rows, 4) });
    }

    pub fn sigmoidMul(self: *const Engine, enc: *const metal.Encoder, gate: metal.Buffer, val: metal.Buffer, out: metal.Buffer, n: u32) void {
        if (n == 0) return;
        if (self.cpu_pool) |pool| {
            cpu_ops.sigmoidMul(pool, gate, val, out, n);
            return;
        }
        enc.setPipeline(self.p_sigmoid_mul);
        enc.setBuffer(gate, 0, 0);
        enc.setBuffer(val, 0, 1);
        enc.setBuffer(out, 0, 2);
        enc.setValue(n, 3);
        enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn sigmoidMulAdd(self: *const Engine, enc: *const metal.Encoder, dst: metal.Buffer, gate: metal.Buffer, val: metal.Buffer, n: u32) void {
        if (n == 0) return;
        if (self.cpu_pool) |pool| {
            cpu_ops.sigmoidMulAdd(pool, dst, gate, val, n);
            return;
        }
        enc.setPipeline(self.p_sigmoid_mul_add);
        enc.setBuffer(dst, 0, 0);
        enc.setBuffer(gate, 0, 1);
        enc.setBuffer(val, 0, 2);
        enc.setValue(n, 3);
        enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn reluInplace(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, n: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.reluInplace(pool, x, n);
            return;
        }
        enc.setPipeline(self.p_relu_inplace);
        enc.setBuffer(x, 0, 0);
        enc.setValue(n, 1);
        enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn pairInit(self: *const Engine, enc: *const metal.Encoder, z: metal.Buffer, a: metal.Buffer, b: metal.Buffer, dist_bin: metal.Buffer, dist_w: metal.Buffer, T: u32, C: u32, n_bins: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.pairInit(pool, z, a, b, dist_bin, dist_w, T, C, n_bins);
            return;
        }
        enc.setPipeline(self.p_pair_outer_sum);
        enc.setBuffer(z, 0, 0);
        enc.setBuffer(a, 0, 1);
        enc.setBuffer(b, 0, 2);
        enc.setBuffer(dist_bin, 0, 3);
        enc.setBuffer(dist_w, 0, 4);
        enc.setValue(PairOuterParams{ .T = T, .C = C, .mode = 0, .dist_stride = n_bins }, 5);
        enc.dispatchThreads(.{ .width = C, .height = T, .depth = T }, .{ .width = @min(C, 32), .height = @min(T, 8), .depth = 1 });
    }

    pub fn pairOuterAdd(self: *const Engine, enc: *const metal.Encoder, z: metal.Buffer, p12: metal.Buffer, T: u32, C: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.pairOuterAdd(pool, z, p12, T, C);
            return;
        }
        enc.setPipeline(self.p_pair_outer_sum);
        enc.setBuffer(z, 0, 0);
        enc.setBuffer(p12, 0, 1);
        enc.setBuffer(self.dummy, 0, 2);
        enc.setBuffer(self.dummy, 0, 3);
        enc.setBuffer(self.dummy, 0, 4);
        enc.setValue(PairOuterParams{ .T = T, .C = C, .mode = 1, .dist_stride = 0 }, 5);
        enc.dispatchThreads(.{ .width = C, .height = T, .depth = T }, .{ .width = @min(C, 32), .height = @min(T, 8), .depth = 1 });
    }

    fn metalTriMulBatched(
        self: *const Engine,
        enc: *const metal.Encoder,
        a: metal.Buffer,
        b: metal.Buffer,
        out: metal.Buffer,
        T: u32,
        C: u32,
        outgoing: bool,
        packed_ab: bool,
        use_bf16: bool,
    ) bool {
        const ms = self.metal_scratch orelse return false;
        const dev_mut: *metal.Device = @constCast(&self.dev);
        const elem_in: usize = if (use_bf16) 2 else 4;
        const plane_elems: usize = @as(usize, T) * T;
        const per_ch_bytes: usize = plane_elems * (2 * elem_in + 4);
        const max_chunk: u32 = @intCast(@max(@as(usize, 1), @min(@as(usize, C), (128 * 1024 * 1024) / @max(per_ch_bytes, 1))));
        const need_bytes = @as(usize, max_chunk) * per_ch_bytes;
        const base_buf = ms.ensureBuf(dev_mut, &ms.tri_buf, &ms.tri_buf_cap, need_bytes) orelse return false;
        const a_off: usize = 0;
        const b_off: usize = @as(usize, max_chunk) * plane_elems * elem_in;
        const o_off: usize = b_off * 2;
        const a_view = base_buf.sub(a_off, b_off);
        const b_view = base_buf.sub(b_off, b_off);
        const o_view = base_buf.sub(o_off, @as(usize, max_chunk) * plane_elems * 4);
        const use_64x64 = use_bf16 and T >= 128;
        const bm: u32 = 64;
        const bn: u32 = if (use_64x64) 64 else 32;
        const total_p: u32 = T * T;

        var c_off: u32 = 0;
        while (c_off < C) : (c_off += max_chunk) {
            const chunk: u32 = @min(max_chunk, C - c_off);
            const lp = TriLayoutParams{ .T = T, .C = C, .c_off = c_off, .c_chunk = chunk };
            if (packed_ab) {
                enc.setPipeline(if (use_bf16) self.p_metal_tri_packed_to_ch_bf16 else self.p_metal_tri_packed_to_ch_f32);
                enc.setBuffer(a, 0, 0);
                enc.setBuffer(a_view, 0, 1);
                enc.setBuffer(b_view, 0, 2);
                enc.setValue(lp, 3);
            } else {
                enc.setPipeline(if (use_bf16) self.p_metal_tri_split_to_ch_bf16 else self.p_metal_tri_split_to_ch_f32);
                enc.setBuffer(a, 0, 0);
                enc.setBuffer(b, 0, 1);
                enc.setBuffer(a_view, 0, 2);
                enc.setBuffer(b_view, 0, 3);
                enc.setValue(lp, 4);
            }
            enc.dispatchGroups(.{ .width = (total_p + 31) / 32, .height = (chunk + 31) / 32 }, .{ .width = 32, .height = 8 });

            const mp = if (use_bf16)
                (if (use_64x64) self.p_mpp_tri_mul_batched_bf16_64x64 else self.p_mpp_tri_mul_batched_bf16_64x32)
            else
                self.p_mpp_tri_mul_batched_f32_64x32;
            enc.setPipeline(mp);
            enc.setBuffer(a_view, 0, 0);
            enc.setBuffer(b_view, 0, 1);
            enc.setBuffer(o_view, 0, 2);
            enc.setValue(TriMulBatchedParams{ .T = T, .outgoing = @intFromBool(outgoing) }, 3);
            enc.dispatchGroups(.{ .width = (T + bn - 1) / bn, .height = (T + bm - 1) / bm, .depth = chunk }, .{ .width = 128 });

            enc.setPipeline(self.p_metal_tri_ch_f32_to_row);
            enc.setBuffer(o_view, 0, 0);
            enc.setBuffer(out, 0, 1);
            enc.setValue(lp, 2);
            enc.dispatchGroups(.{ .width = (total_p + 31) / 32, .height = (chunk + 31) / 32 }, .{ .width = 32, .height = 8 });
        }
        return true;
    }

    pub fn benchKernels(self: *Engine) !void {
        if (self.use_cpu or self.dev.isCuda()) {
            std.debug.print("bench-kernels currently supports Apple Metal only (device: {s})\n", .{self.dev.name()});
            return;
        }
        std.debug.print("zfold Metal kernel microbenchmarks on {s} (has_mpp={})\n", .{ self.dev.name(), self.has_mpp });

        const Bench = struct {
            fn run(eng: *Engine, comptime iters: usize, ctx: anytype, comptime encodeFn: anytype) !f64 {
                for (0..2) |_| {
                    const cb = try eng.dev.commandBuffer(&eng.diag);
                    const enc = try cb.encoder(&eng.diag);
                    encodeFn(eng, &enc, ctx);
                    enc.end();
                    cb.commit();
                    try cb.wait(&eng.diag);
                }
                var times: [iters]f64 = undefined;
                for (0..iters) |i| {
                    const cb = try eng.dev.commandBuffer(&eng.diag);
                    const enc = try cb.encoder(&eng.diag);
                    encodeFn(eng, &enc, ctx);
                    enc.end();
                    cb.commit();
                    try cb.wait(&eng.diag);
                    times[i] = cb.gpuTimeUs();
                }
                std.mem.sort(f64, &times, {}, std.sort.asc(f64));
                return times[iters / 2];
            }
        };

        var rng = std.Random.DefaultPrng.init(12345);
        const r = rng.random();

        const gemm_shapes = [_]struct { m: u32, n: u32, k: u32 }{
            .{ .m = 128, .n = 384, .k = 1536 },
            .{ .m = 128, .n = 2560, .k = 2560 },
            .{ .m = 256, .n = 2560, .k = 2560 },
            .{ .m = 256, .n = 6912, .k = 2560 },
            .{ .m = 384, .n = 1024, .k = 4096 },
            .{ .m = 512, .n = 2560, .k = 2560 },
        };
        std.debug.print("\n--- GEMM (median GPU us / TFLOP/s) ---\n", .{});
        for (gemm_shapes) |sh| {
            const flops: f64 = 2.0 * @as(f64, sh.m) * sh.n * sh.k;
            const x = try self.allocF32(@as(usize, sh.m) * sh.k);
            defer x.deinit();
            const wf = try self.allocF32(@as(usize, sh.n) * sh.k);
            defer wf.deinit();
            const y = try self.allocF32(@as(usize, sh.m) * sh.n);
            defer y.deinit();
            for (x.slice(f32)) |*v| v.* = r.float(f32) - 0.5;
            for (wf.slice(f32)) |*v| v.* = r.float(f32) - 0.5;
            const saved_q = self.quant_mode;
            const saved_b = self.bf16_mode;
            self.quant_mode = .none;
            const lin_f32 = try self.createLinearFromF32(wf.slice(f32), sh.n, sh.k, null, false);
            defer lin_f32.deinit();
            const lin_bf16 = try self.createLinearFromF32(wf.slice(f32), sh.n, sh.k, null, true);
            defer lin_bf16.deinit();
            self.quant_mode = saved_q;
            self.bf16_mode = saved_b;

            const Ctx = struct { x: metal.Buffer, lin: Linear, y: metal.Buffer, m: u32 };
            const fn_lin = struct {
                fn f(e: *Engine, enc: *const metal.Encoder, c: Ctx) void {
                    e.linear(enc, c.x, c.lin, c.y, c.m);
                }
            }.f;

            const prev_dis = self.disable_mpp;
            self.disable_mpp = true;
            const us_f32_msl = try Bench.run(self, 5, Ctx{ .x = x, .lin = lin_f32, .y = y, .m = sh.m }, fn_lin);
            const us_bf_msl = try Bench.run(self, 5, Ctx{ .x = x, .lin = lin_bf16, .y = y, .m = sh.m }, fn_lin);
            self.disable_mpp = false;
            const us_f32_mpp = try Bench.run(self, 5, Ctx{ .x = x, .lin = lin_f32, .y = y, .m = sh.m }, fn_lin);
            const us_bf_mpp = try Bench.run(self, 5, Ctx{ .x = x, .lin = lin_bf16, .y = y, .m = sh.m }, fn_lin);
            self.disable_mpp = prev_dis;

            std.debug.print("  [{d:3}x{d:4}]x[{d:4}x{d:4}]^T | f32: msl={d:6.1} ({d:4.1}T) mpp={d:6.1} ({d:4.1}T) | bf16: msl={d:6.1} ({d:4.1}T) mpp={d:6.1} ({d:4.1}T)\n", .{
                sh.m,       sh.k,                       sh.n,       sh.k,
                us_f32_msl, flops / (us_f32_msl * 1e6), us_f32_mpp, flops / (us_f32_mpp * 1e6),
                us_bf_msl,  flops / (us_bf_msl * 1e6),  us_bf_mpp,  flops / (us_bf_mpp * 1e6),
            });
        }

        std.debug.print("\n--- TriMul (median GPU us) ---\n", .{});
        for ([_]u32{ 128, 256 }) |T| {
            const C: u32 = 128;
            const a = try self.allocF32(@as(usize, T) * T * C);
            defer a.deinit();
            const b = try self.allocF32(@as(usize, T) * T * C);
            defer b.deinit();
            const o = try self.allocF32(@as(usize, T) * T * C);
            defer o.deinit();
            for (a.slice(f32)) |*v| v.* = r.float(f32) - 0.5;
            for (b.slice(f32)) |*v| v.* = r.float(f32) - 0.5;
            const CtxT = struct { a: metal.Buffer, b: metal.Buffer, o: metal.Buffer, T: u32, C: u32 };
            const fn_tri = struct {
                fn f(e: *Engine, enc: *const metal.Encoder, c: CtxT) void {
                    e.triMulContract(enc, c.a, c.b, c.o, c.T, c.C, true);
                }
            }.f;
            const prev_dis = self.disable_mpp;
            const prev_bf = self.bf16_mode;
            self.disable_mpp = true;
            const us_msl = try Bench.run(self, 3, CtxT{ .a = a, .b = b, .o = o, .T = T, .C = C }, fn_tri);
            self.disable_mpp = false;
            self.bf16_mode = false;
            const us_mpp_f32 = try Bench.run(self, 3, CtxT{ .a = a, .b = b, .o = o, .T = T, .C = C }, fn_tri);
            self.bf16_mode = true;
            const us_mpp_bf16 = try Bench.run(self, 3, CtxT{ .a = a, .b = b, .o = o, .T = T, .C = C }, fn_tri);
            self.disable_mpp = prev_dis;
            self.bf16_mode = prev_bf;
            std.debug.print("  T={d:3} C={d:3} | msl={d:7.1} us | mpp_f32={d:7.1} us | mpp_bf16={d:7.1} us\n", .{ T, C, us_msl, us_mpp_f32, us_mpp_bf16 });
        }

        if (self.has_mpp and self.p_metal_tri_pg_sigmoid_to_ch_bf16.obj != null and self.p_metal_tri_ch_ln_to_bf16.obj != null) {
            std.debug.print("\n--- TriMul Fused BF16 (pg+sig+tr+BM+tr+LN, median GPU us) ---\n", .{});
            for ([_]u32{ 128, 238, 384 }) |T| {
                const C: u32 = 128;
                const pg = try self.dev.bufferUninit(@as(usize, T) * T * 4 * C * 2, &self.diag);
                defer pg.deinit();
                const nw = try self.allocF32(C);
                defer nw.deinit();
                const nb = try self.allocF32(C);
                defer nb.deinit();
                const ab_f = try self.allocF32(@as(usize, T) * T * 2 * C);
                defer ab_f.deinit();
                const o_f = try self.allocF32(@as(usize, T) * T * C);
                defer o_f.deinit();
                const o_b = try self.dev.bufferUninit(@as(usize, T) * T * C * 2, &self.diag);
                defer o_b.deinit();
                for (nw.slice(f32)) |*v| v.* = 1.0;
                for (nb.slice(f32)) |*v| v.* = 0.0;
                for (pg.slice(u16)) |*v| v.* = 0x3C00;
                for (ab_f.slice(f32)) |*v| v.* = r.float(f32) - 0.5;
                const prev_d = self.disable_mpp;
                const prev_b = self.bf16_mode;
                self.disable_mpp = false;
                self.bf16_mode = true;
                const CtxU = struct { ab: metal.Buffer, o: metal.Buffer, T: u32, C: u32 };
                const us_unfused = try Bench.run(self, 3, CtxU{ .ab = ab_f, .o = o_f, .T = T, .C = C }, struct {
                    fn f(e: *Engine, enc: *const metal.Encoder, c: CtxU) void {
                        e.triMulPacked(enc, c.ab, c.o, c.T, c.C, true);
                    }
                }.f);
                const CtxF = struct { pg: metal.Buffer, nw: metal.Buffer, nb: metal.Buffer, o: metal.Buffer, T: u32, C: u32 };
                const us_fused = try Bench.run(self, 3, CtxF{ .pg = pg, .nw = nw, .nb = nb, .o = o_b, .T = T, .C = C }, struct {
                    fn f(e: *Engine, enc: *const metal.Encoder, c: CtxF) void {
                        _ = e.triMulFusedBf16(enc, c.pg, null, c.nw, c.nb, c.o, c.T, c.C, true, 1e-5);
                    }
                }.f);
                self.disable_mpp = prev_d;
                self.bf16_mode = prev_b;
                std.debug.print("  T={d:3} C={d:3} | unfused_no_ln={d:7.1} us | fused_with_ln={d:7.1} us ({d:.2}x)\n", .{ T, C, us_unfused, us_fused, us_unfused / us_fused });
            }
        }

        std.debug.print("\n--- SDPA (median GPU us) ---\n", .{});
        const sdpa_shapes = [_]struct { L: u32, H: u32, D: u32 }{
            .{ .L = 128, .H = 16, .D = 64 },
            .{ .L = 256, .H = 40, .D = 64 },
            .{ .L = 512, .H = 16, .D = 64 },
            .{ .L = 256, .H = 20, .D = 128 },
            .{ .L = 512, .H = 20, .D = 128 },
        };
        for (sdpa_shapes) |sh| {
            const n = @as(usize, sh.L) * sh.H * sh.D;
            const q = try self.allocF32(n);
            defer q.deinit();
            const k = try self.allocF32(n);
            defer k.deinit();
            const v = try self.allocF32(n);
            defer v.deinit();
            const o = try self.allocF32(n);
            defer o.deinit();
            for (q.slice(f32)) |*x| x.* = r.float(f32) - 0.5;
            for (k.slice(f32)) |*x| x.* = r.float(f32) - 0.5;
            for (v.slice(f32)) |*x| x.* = r.float(f32) - 0.5;
            const params = SdpaParams{ .L = sh.L, .H_q = sh.H, .H_kv = sh.H, .D = sh.D, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(sh.D))), .mask_mode = 0, .n_queries = 0, .n_keys = 0 };
            const CtxS = struct { q: metal.Buffer, k: metal.Buffer, v: metal.Buffer, o: metal.Buffer, p: SdpaParams };
            const us_sc = try Bench.run(self, 5, CtxS{ .q = q, .k = k, .v = v, .o = o, .p = params }, struct {
                fn f(e: *Engine, enc: *const metal.Encoder, c: CtxS) void {
                    enc.setPipeline(e.p_sdpa);
                    enc.setBuffer(c.q, 0, 0);
                    enc.setBuffer(c.k, 0, 1);
                    enc.setBuffer(c.v, 0, 2);
                    enc.setBuffer(e.dummy, 0, 3);
                    enc.setBuffer(c.o, 0, 4);
                    enc.setValue(c.p, 5);
                    enc.dispatchGroups(.{ .width = c.p.L, .height = c.p.H_q }, .{ .width = 32 });
                }
            }.f);
            const us_fa = try Bench.run(self, 5, CtxS{ .q = q, .k = k, .v = v, .o = o, .p = params }, struct {
                fn f(e: *Engine, enc: *const metal.Encoder, c: CtxS) void {
                    enc.setPipeline(if (c.p.D == 64) e.p_sdpa_flash_d64 else e.p_sdpa_flash_d128);
                    enc.setBuffer(c.q, 0, 0);
                    enc.setBuffer(c.k, 0, 1);
                    enc.setBuffer(c.v, 0, 2);
                    enc.setBuffer(e.dummy, 0, 3);
                    enc.setBuffer(c.o, 0, 4);
                    enc.setValue(c.p, 5);
                    enc.dispatchGroups(.{ .width = (c.p.L + 31) / 32, .height = c.p.H_q }, .{ .width = 128 });
                }
            }.f);
            var us_mpp: f64 = 0.0;
            const mp = if (sh.D == 64) self.p_mpp_sdpa_flash_bf16_d64 else self.p_mpp_sdpa_flash_bf16_d128;
            if (mp.obj != null) {
                us_mpp = try Bench.run(self, 5, CtxS{ .q = q, .k = k, .v = v, .o = o, .p = params }, struct {
                    fn f(e: *Engine, enc: *const metal.Encoder, c: CtxS) void {
                        enc.setPipeline(if (c.p.D == 64) e.p_mpp_sdpa_flash_bf16_d64 else e.p_mpp_sdpa_flash_bf16_d128);
                        enc.setBuffer(c.q, 0, 0);
                        enc.setBuffer(c.k, 0, 1);
                        enc.setBuffer(c.v, 0, 2);
                        enc.setBuffer(c.o, 0, 3);
                        enc.setValue(c.p, 4);
                        enc.dispatchGroups(.{ .width = (c.p.L + 31) / 32, .height = c.p.H_q }, .{ .width = 128 });
                    }
                }.f);
            }
            std.debug.print("  L={d:3} H={d:2} D={d:3} | scalar={d:6.1} us | msl_fa2={d:6.1} us | mpp_bf16_fa2={d:6.1} us\n", .{ sh.L, sh.H, sh.D, us_sc, us_fa, us_mpp });
        }

        // 4. Pairformer tall-skinny GEMM tile sweep (64x32 vs 64x64 vs 64x128 bfloat x bfloat)
        if (self.has_mpp and self.p_mpp_gemm_bf16_64x128_x16_nt.obj != null) {
            std.debug.print("\n--- Pairformer BF16 GEMM Tiles (median GPU us: conv + matmul2d) ---\n", .{});
            const pf_shapes = [_]struct { m: u32, n: u32, k: u32 }{
                .{ .m = 56644, .n = 128, .k = 512 },
                .{ .m = 56644, .n = 512, .k = 128 },
                .{ .m = 147456, .n = 128, .k = 128 },
                .{ .m = 147456, .n = 256, .k = 128 },
            };
            for (pf_shapes) |sh| {
                const x = try self.allocF32(@as(usize, sh.m) * sh.k);
                defer x.deinit();
                const xb = try self.dev.bufferUninit(@as(usize, sh.m) * sh.k * 2, &self.diag);
                defer xb.deinit();
                const wb = try self.dev.bufferUninit(@as(usize, sh.n) * sh.k * 2, &self.diag);
                defer wb.deinit();
                const y = try self.allocF32(@as(usize, sh.m) * sh.n);
                defer y.deinit();
                for (x.slice(f32)) |*v| v.* = r.float(f32) - 0.5;
                for (wb.slice(u16)) |*v| v.* = 0x3C00;
                const CtxP = struct { x: metal.Buffer, xb: metal.Buffer, wb: metal.Buffer, y: metal.Buffer, m: u32, n: u32, k: u32, bn: u32 };
                const runTile = struct {
                    fn f(e: *Engine, enc: *const metal.Encoder, c: CtxP) void {
                        const mk_u32: u32 = c.m * c.k;
                        const nt: u32 = if ((mk_u32 & 3) == 0) (mk_u32 >> 2) else mk_u32;
                        enc.setPipeline(e.p_metal_f32_to_bf16);
                        enc.setBuffer(c.x, 0, 0);
                        enc.setBuffer(c.xb, 0, 1);
                        enc.setValue(ConvNParams{ .n = mk_u32 }, 2);
                        enc.dispatchThreads(.{ .width = nt }, .{ .width = @min(nt, 256) });
                        enc.setPipeline(if (c.bn == 128) e.p_mpp_gemm_bf16_64x128_x16_nt else if (c.bn == 64) e.p_mpp_gemm_bf16_64x64_x16_nt else e.p_mpp_gemm_bf16_x16_nt);
                        enc.setBuffer(c.xb, 0, 0);
                        enc.setBuffer(c.wb, 0, 1);
                        enc.setBuffer(e.dummy, 0, 2);
                        enc.setBuffer(c.y, 0, 3);
                        enc.setValue(GemmParams{ .M = c.m, .N = c.n, .K = c.k, .has_bias = 0 }, 4);
                        enc.dispatchGroups(.{ .width = (c.n + c.bn - 1) / c.bn, .height = (c.m + 63) / 64 }, .{ .width = 128 });
                    }
                }.f;
                const u32t = try Bench.run(self, 3, CtxP{ .x = x, .xb = xb, .wb = wb, .y = y, .m = sh.m, .n = sh.n, .k = sh.k, .bn = 32 }, runTile);
                const u64t = try Bench.run(self, 3, CtxP{ .x = x, .xb = xb, .wb = wb, .y = y, .m = sh.m, .n = sh.n, .k = sh.k, .bn = 64 }, runTile);
                const u128t = try Bench.run(self, 3, CtxP{ .x = x, .xb = xb, .wb = wb, .y = y, .m = sh.m, .n = sh.n, .k = sh.k, .bn = 128 }, runTile);
                const prev_d = self.disable_mpp;
                self.disable_mpp = true;
                const lin_b = try self.createLinearFromF32(y.slice(f32)[0 .. @as(usize, sh.n) * sh.k], sh.n, sh.k, null, true);
                defer lin_b.deinit();
                const umsl = try Bench.run(self, 3, struct { x: metal.Buffer, lin: Linear, y: metal.Buffer, m: u32 }{ .x = x, .lin = lin_b, .y = y, .m = sh.m }, struct {
                    fn f(e: *Engine, enc: *const metal.Encoder, c: anytype) void {
                        e.linear(enc, c.x, c.lin, c.y, c.m);
                    }
                }.f);
                self.disable_mpp = prev_d;
                std.debug.print("  [{d:6}x{d:3}]x[{d:3}x{d:3}]^T | msl={d:6.1} | 64x32={d:6.1} | 64x64={d:6.1} | 64x128={d:6.1} us\n", .{ sh.m, sh.k, sh.n, sh.k, umsl, u32t, u64t, u128t });
            }
        }

        // 5. TriAttn & sdpa_pair_bias_gated (MSL 3.1 FP32 vs MPP BF16)
        std.debug.print("\n--- TriAttn (H=4, D=32, median GPU us) ---\n", .{});
        for ([_]u32{ 128, 238, 384 }) |T| {
            const H: u32 = 4;
            const D: u32 = 32;
            const n = @as(usize, T) * T * H * D;
            const q = try self.allocF32(n);
            defer q.deinit();
            const g = try self.allocF32(n);
            defer g.deinit();
            const o = try self.allocF32(n);
            defer o.deinit();
            const b = try self.allocF32(@as(usize, T) * T * H);
            defer b.deinit();
            for (q.slice(f32)) |*v| v.* = r.float(f32) - 0.5;
            for (g.slice(f32)) |*v| v.* = r.float(f32) - 0.5;
            for (b.slice(f32)) |*v| v.* = r.float(f32) - 0.5;
            const CtxTA = struct { q: metal.Buffer, g: metal.Buffer, b: metal.Buffer, o: metal.Buffer, T: u32, H: u32, D: u32 };
            const prev_d = self.disable_mpp;
            const prev_b = self.bf16_mode;
            self.disable_mpp = true;
            const us_msl = try Bench.run(self, 3, CtxTA{ .q = q, .g = g, .b = b, .o = o, .T = T, .H = H, .D = D }, struct {
                fn f(e: *Engine, enc: *const metal.Encoder, c: CtxTA) void {
                    e.triAttnMasked(enc, c.q, c.q, c.q, c.g, c.b, null, c.o, c.T, c.H, c.D, true);
                }
            }.f);
            self.disable_mpp = false;
            self.bf16_mode = true;
            const us_mpp = try Bench.run(self, 3, CtxTA{ .q = q, .g = g, .b = b, .o = o, .T = T, .H = H, .D = D }, struct {
                fn f(e: *Engine, enc: *const metal.Encoder, c: CtxTA) void {
                    e.triAttnMasked(enc, c.q, c.q, c.q, c.g, c.b, null, c.o, c.T, c.H, c.D, true);
                }
            }.f);
            self.disable_mpp = prev_d;
            self.bf16_mode = prev_b;
            std.debug.print("  T={d:3} | msl={d:7.1} us | mpp_bf16={d:7.1} us ({d:.2}x)\n", .{ T, us_msl, us_mpp, us_msl / us_mpp });
        }

        if (self.has_mpp and self.p_mpp_tri_attn_qkvg_bf16_d32.obj != null and self.p_mpp_tri_attn_qkvg_bf16_d32_bm64.obj != null) {
            std.debug.print("\n--- TriAttn QKVG BF16 (BM=32 vs BM=64 vs f32-in, H=4, D=32, median GPU us) ---\n", .{});
            for ([_]u32{ 128, 238, 384 }) |T| {
                const H: u32 = 4;
                const D: u32 = 32;
                const n = @as(usize, T) * T * H * D;
                const q = try self.allocF32(n);
                defer q.deinit();
                const g = try self.allocF32(n);
                defer g.deinit();
                const o = try self.allocF32(n);
                defer o.deinit();
                const qkvg = try self.dev.bufferUninit(n * 4 * 2, &self.diag);
                defer qkvg.deinit();
                const ob = try self.dev.bufferUninit(n * 2, &self.diag);
                defer ob.deinit();
                const b = try self.allocF32(@as(usize, T) * T * H);
                defer b.deinit();
                for (q.slice(f32)) |*v| v.* = r.float(f32) - 0.5;
                for (g.slice(f32)) |*v| v.* = r.float(f32) - 0.5;
                for (b.slice(f32)) |*v| v.* = r.float(f32) - 0.5;
                for (qkvg.slice(u16)) |*v| v.* = 0x3C00;
                const prev_d = self.disable_mpp;
                const prev_b = self.bf16_mode;
                const prev_bm = self.tri_attn_bm64;
                self.disable_mpp = false;
                self.bf16_mode = true;
                const CtxQ1 = struct { q: metal.Buffer, g: metal.Buffer, b: metal.Buffer, o: metal.Buffer, T: u32, H: u32, D: u32 };
                const us_f32in = try Bench.run(self, 3, CtxQ1{ .q = q, .g = g, .b = b, .o = o, .T = T, .H = H, .D = D }, struct {
                    fn f(e: *Engine, enc: *const metal.Encoder, c: CtxQ1) void {
                        e.triAttnMasked(enc, c.q, c.q, c.q, c.g, c.b, null, c.o, c.T, c.H, c.D, true);
                    }
                }.f);
                const CtxQ2 = struct { qkvg: metal.Buffer, b: metal.Buffer, ob: metal.Buffer, T: u32, H: u32, D: u32 };
                self.tri_attn_bm64 = false;
                const us_bm32 = try Bench.run(self, 3, CtxQ2{ .qkvg = qkvg, .b = b, .ob = ob, .T = T, .H = H, .D = D }, struct {
                    fn f(e: *Engine, enc: *const metal.Encoder, c: CtxQ2) void {
                        _ = e.triAttnQkvgBf16(enc, c.qkvg, c.b, null, c.ob, c.T, c.H, c.D, true);
                    }
                }.f);
                self.tri_attn_bm64 = true;
                const us_bm64 = try Bench.run(self, 3, CtxQ2{ .qkvg = qkvg, .b = b, .ob = ob, .T = T, .H = H, .D = D }, struct {
                    fn f(e: *Engine, enc: *const metal.Encoder, c: CtxQ2) void {
                        _ = e.triAttnQkvgBf16(enc, c.qkvg, c.b, null, c.ob, c.T, c.H, c.D, true);
                    }
                }.f);
                self.disable_mpp = prev_d;
                self.bf16_mode = prev_b;
                self.tri_attn_bm64 = prev_bm;
                std.debug.print("  T={d:3} | f32_in={d:7.1} us | qkvg_bm32={d:7.1} us ({d:.2}x) | qkvg_bm64={d:7.1} us ({d:.2}x)\n", .{ T, us_f32in, us_bm32, us_f32in / us_bm32, us_bm64, us_f32in / us_bm64 });
            }
        }

        std.debug.print("\n--- sdpa_pair_bias_gated (H=16, D=32, median GPU us) ---\n", .{});
        for ([_]u32{ 128, 238, 384 }) |T| {
            const H: u32 = 16;
            const D: u32 = 32;
            const n = @as(usize, T) * H * D;
            const q = try self.allocF32(n);
            defer q.deinit();
            const g = try self.allocF32(n);
            defer g.deinit();
            const o = try self.allocF32(n);
            defer o.deinit();
            const b = try self.allocF32(@as(usize, T) * T * H);
            defer b.deinit();
            for (q.slice(f32)) |*v| v.* = r.float(f32) - 0.5;
            for (g.slice(f32)) |*v| v.* = r.float(f32) - 0.5;
            for (b.slice(f32)) |*v| v.* = r.float(f32) - 0.5;
            const CtxPB = struct { q: metal.Buffer, g: metal.Buffer, b: metal.Buffer, o: metal.Buffer, T: u32, H: u32, D: u32 };
            const prev_d = self.disable_mpp;
            const prev_b = self.bf16_mode;
            self.disable_mpp = true;
            const us_msl = try Bench.run(self, 3, CtxPB{ .q = q, .g = g, .b = b, .o = o, .T = T, .H = H, .D = D }, struct {
                fn f(e: *Engine, enc: *const metal.Encoder, c: CtxPB) void {
                    e.sdpaPairBiasGated(enc, c.q, c.q, c.q, c.g, c.b, c.o, c.T, c.H, c.D, c.H, 0);
                }
            }.f);
            self.disable_mpp = false;
            self.bf16_mode = true;
            const us_mpp = try Bench.run(self, 3, CtxPB{ .q = q, .g = g, .b = b, .o = o, .T = T, .H = H, .D = D }, struct {
                fn f(e: *Engine, enc: *const metal.Encoder, c: CtxPB) void {
                    e.sdpaPairBiasGated(enc, c.q, c.q, c.q, c.g, c.b, c.o, c.T, c.H, c.D, c.H, 0);
                }
            }.f);
            self.disable_mpp = prev_d;
            self.bf16_mode = prev_b;
            std.debug.print("  T={d:3} | msl={d:7.1} us | mpp_bf16={d:7.1} us ({d:.2}x)\n", .{ T, us_msl, us_mpp, us_msl / us_mpp });
        }

        if (self.has_mpp and self.p_mpp_tri_attn_v3_bf16_d32_16x64_nt.obj != null and self.p_metal_pair_bias_bf16.obj != null) {
            std.debug.print("\n--- v4 TriAttn (qkvg_bm32 vs v3_16x64 vs v3_32x32, H=4, D=32, median GPU us) ---\n", .{});
            for ([_]u32{ 128, 238, 384 }) |T| {
                const H: u32 = 4;
                const D: u32 = 32;
                const stride = std.mem.alignForward(u32, T, 64);
                const n = @as(usize, T) * T * H * D;
                const qkvg = try self.dev.bufferUninit(n * 4 * 2, &self.diag);
                defer qkvg.deinit();
                const bf = try self.allocF32(@as(usize, T) * T * H);
                defer bf.deinit();
                const bb = try self.dev.bufferUninit(@as(usize, H) * T * stride * 2, &self.diag);
                defer bb.deinit();
                const ob = try self.dev.bufferUninit(n * 2, &self.diag);
                defer ob.deinit();
                for (qkvg.slice(u16)) |*v| v.* = 0x3C00;
                for (bf.slice(f32)) |*v| v.* = r.float(f32) - 0.5;
                for (bb.slice(u16)) |*v| v.* = 0x3C00;
                const CtxV3 = struct { qkvg: metal.Buffer, bf: metal.Buffer, bb: metal.Buffer, ob: metal.Buffer, T: u32, H: u32, D: u32, stride: u32, pipe: metal.Pipeline, qptg: u32 };
                const prev_bm = self.tri_attn_bm64;
                self.tri_attn_bm64 = false;
                const us_bm32 = try Bench.run(self, 3, CtxV3{ .qkvg = qkvg, .bf = bf, .bb = bb, .ob = ob, .T = T, .H = H, .D = D, .stride = stride, .pipe = self.p_mpp_tri_attn_qkvg_bf16_d32, .qptg = 32 }, struct {
                    fn f(e: *Engine, enc: *const metal.Encoder, c: CtxV3) void {
                        _ = e.triAttnQkvgBf16(enc, c.qkvg, c.bf, null, c.ob, c.T, c.H, c.D, true);
                    }
                }.f);
                self.tri_attn_bm64 = prev_bm;
                const runV3 = struct {
                    fn f(e: *Engine, enc: *const metal.Encoder, c: CtxV3) void {
                        enc.setPipeline(c.pipe);
                        enc.setBuffer(c.qkvg, 0, 0);
                        enc.setBuffer(c.bb, 0, 1);
                        enc.setBuffer(c.ob, 0, 2);
                        enc.setValue(TriAttnV3Params{ .T = c.T, .H = c.H, .D = c.D, .bias_stride = c.stride, .scale_log2e = (1.0 / @sqrt(32.0)) * std.math.log2e, .starting = 1, .has_mask = 0 }, 3);
                        enc.setBuffer(e.dummy, 0, 4);
                        enc.dispatchGroups(.{ .width = (c.T + c.qptg - 1) / c.qptg, .height = c.T, .depth = c.H }, .{ .width = 128 });
                    }
                }.f;
                const us_16x64 = try Bench.run(self, 3, CtxV3{ .qkvg = qkvg, .bf = bf, .bb = bb, .ob = ob, .T = T, .H = H, .D = D, .stride = stride, .pipe = self.p_mpp_tri_attn_v3_bf16_d32_16x64_nt, .qptg = 64 }, runV3);
                const us_32x32 = try Bench.run(self, 3, CtxV3{ .qkvg = qkvg, .bf = bf, .bb = bb, .ob = ob, .T = T, .H = H, .D = D, .stride = stride, .pipe = self.p_mpp_tri_attn_v3_bf16_d32_32x32_nt, .qptg = 128 }, runV3);
                std.debug.print("  T={d:3} | qkvg_bm32={d:7.1} us | v3_16x64={d:7.1} us ({d:.2}x) | v3_32x32={d:7.1} us ({d:.2}x)\n", .{ T, us_bm32, us_16x64, us_bm32 / us_16x64, us_32x32, us_bm32 / us_32x32 });
            }

            std.debug.print("\n--- v4 TriMul Full (v3 vs v4 gate+bm_y16+bf16_ln+dual_add_ln, C=128) ---\n", .{});
            for ([_]u32{ 128, 238, 384 }) |T| {
                const C: u32 = 128;
                const TT = T * T;
                const zn = try self.dev.bufferUninit(@as(usize, TT) * C * 2, &self.diag);
                defer zn.deinit();
                const zm = try self.dev.bufferUninit(@as(usize, TT) * C * 2, &self.diag);
                defer zm.deinit();
                const pg = try self.dev.bufferUninit(@as(usize, TT) * 4 * C * 2, &self.diag);
                defer pg.deinit();
                const zf = try self.allocF32(@as(usize, TT) * C);
                defer zf.deinit();
                const nw = try self.allocF32(C);
                defer nw.deinit();
                const nb = try self.allocF32(C);
                defer nb.deinit();
                const wq = try self.dev.bufferUninit(@as(usize, C) * 4 * C * 2, &self.diag);
                defer wq.deinit();
                const wo = try self.dev.bufferUninit(@as(usize, C) * C * 2, &self.diag);
                defer wo.deinit();
                for (nw.slice(f32)) |*v| v.* = 1.0;
                for (nb.slice(f32)) |*v| v.* = 0.0;
                for (zn.slice(u16)) |*v| v.* = 0x3C00;
                for (pg.slice(u16)) |*v| v.* = 0x3C00;
                for (wq.slice(u16)) |*v| v.* = 0x3C00;
                for (wo.slice(u16)) |*v| v.* = 0x3C00;
                const wqb = WeightBuf{ .buf = wq, .kind = .bf16 };
                const wob = WeightBuf{ .buf = wo, .kind = .bf16 };
                const CtxTM = struct { zn: metal.Buffer, zm: metal.Buffer, pg: metal.Buffer, zf: metal.Buffer, nw: metal.Buffer, nb: metal.Buffer, wq: WeightBuf, wo: WeightBuf, T: u32, C: u32 };
                const us_v3 = try Bench.run(self, 3, CtxTM{ .zn = zn, .zm = zm, .pg = pg, .zf = zf, .nw = nw, .nb = nb, .wq = wqb, .wo = wob, .T = T, .C = C }, struct {
                    fn f(e: *Engine, enc: *const metal.Encoder, c: CtxTM) void {
                        _ = e.triMulFusedBf16(enc, c.pg, null, c.nw, c.nb, c.zm, c.T, c.C, true, 1e-5);
                    }
                }.f);
                const us_v4 = try Bench.run(self, 3, CtxTM{ .zn = zn, .zm = zm, .pg = pg, .zf = zf, .nw = nw, .nb = nb, .wq = wqb, .wo = wob, .T = T, .C = C }, struct {
                    fn f(e: *Engine, enc: *const metal.Encoder, c: CtxTM) void {
                        _ = e.triMulFusedV4Bf16(enc, c.zn, c.wq, null, c.nw, c.nb, c.zm, c.T, c.C, true, 1e-5);
                        e.gemmTriDualAddBf16(enc, c.zn, c.wo, c.zm, c.wo, c.zf, c.T * c.T, c.C, c.zn, c.nw, c.nb, 1e-5);
                    }
                }.f);
                std.debug.print("  T={d:3} C={d:3} | v3_mid_only={d:7.1} us | v4_full_incl_out_ln={d:7.1} us\n", .{ T, C, us_v3, us_v4 });
            }

            std.debug.print("\n--- v4 Transition SwiGLU (fc12+split vs fused mpp_gemm_swiglu) ---\n", .{});
            for ([_]u32{ 56644, 147456 }) |M| {
                const K: u32 = 128;
                const H: u32 = 512;
                const xb = try self.dev.bufferUninit(@as(usize, M) * K * 2, &self.diag);
                defer xb.deinit();
                const wb = try self.dev.bufferUninit(@as(usize, 2 * H) * K * 2, &self.diag);
                defer wb.deinit();
                const h1 = try self.dev.bufferUninit(@as(usize, M) * 2 * H * 2, &self.diag);
                defer h1.deinit();
                const h2 = try self.dev.bufferUninit(@as(usize, M) * H * 2, &self.diag);
                defer h2.deinit();
                for (xb.slice(u16)) |*v| v.* = 0x3C00;
                for (wb.slice(u16)) |*v| v.* = 0x3C00;
                const wbf = WeightBuf{ .buf = wb, .kind = .bf16 };
                const CtxSW = struct { xb: metal.Buffer, w: WeightBuf, h1: metal.Buffer, h2: metal.Buffer, M: u32, H: u32, K: u32 };
                const us_v3 = try Bench.run(self, 3, CtxSW{ .xb = xb, .w = wbf, .h1 = h1, .h2 = h2, .M = M, .H = H, .K = K }, struct {
                    fn f(e: *Engine, enc: *const metal.Encoder, c: CtxSW) void {
                        e.gemmBf16X16(enc, c.xb, c.w, null, c.h1, c.M, 2 * c.H, c.K, true, false);
                        e.swigluSplitBf16(enc, c.h1, c.h2, c.M, c.H);
                    }
                }.f);
                const us_v4 = try Bench.run(self, 3, CtxSW{ .xb = xb, .w = wbf, .h1 = h1, .h2 = h2, .M = M, .H = H, .K = K }, struct {
                    fn f(e: *Engine, enc: *const metal.Encoder, c: CtxSW) void {
                        e.gemmSwigluBf16(enc, c.xb, c.w, c.h2, c.M, c.H, c.K);
                    }
                }.f);
                std.debug.print("  M={d:6} K={d:3} H={d:3} | v3_fc12+split={d:6.1} us | v4_swiglu={d:6.1} us ({d:.2}x)\n", .{ M, K, H, us_v3, us_v4, us_v3 / us_v4 });
            }
        }
    }

    pub fn triMulContract(self: *const Engine, enc: *const metal.Encoder, a: metal.Buffer, b: metal.Buffer, out: metal.Buffer, T: u32, C: u32, outgoing: bool) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.triMulContract(pool, a, b, out, T, C, outgoing);
            return;
        }
        if (self.dev.cuda_dev) |cdev| {
            if (T >= 32 and cdev.hasCublasStridedBatched() and cdev.cc_major >= 8) {
                const Tp = std.mem.alignForward(u32, T, 8);
                const plane_elems: usize = @as(usize, Tp) * Tp;
                const plane_bytes: usize = plane_elems * 8; // 2B a_ch + 2B b_ch + 4B o_ch
                const max_chunk: u32 = @intCast(@max(@as(usize, 1), @min(@as(usize, C), (128 * 1024 * 1024) / plane_bytes)));
                var tmp_diag: metal.Diag = .{};
                if (cdev.ensureScratchTri(@as(usize, max_chunk) * plane_bytes, &tmp_diag)) |base_ptr| {
                    const a_ptr = a.cudaDevicePtr(0, false);
                    const b_ptr = b.cudaDevicePtr(0, false);
                    const o_ptr = out.cudaDevicePtr(0, true);
                    const a_ch_bytes = @as(usize, max_chunk) * plane_elems * 2;
                    const a_ch_ptr = base_ptr;
                    const b_ch_ptr = base_ptr + a_ch_bytes;
                    const o_ch_ptr = base_ptr + 2 * a_ch_bytes;
                    const stride: i64 = @intCast(plane_elems);
                    var c_off: u32 = 0;
                    while (c_off < C) : (c_off += max_chunk) {
                        const chunk: u32 = @min(max_chunk, C - c_off);
                        enc.setPipeline(self.p_tri_split_to_ch_bf16);
                        @memcpy(cdev.enc.slots[0][0..@sizeOf(u64)], std.mem.asBytes(&a_ptr));
                        @memcpy(cdev.enc.slots[1][0..@sizeOf(u64)], std.mem.asBytes(&b_ptr));
                        @memcpy(cdev.enc.slots[2][0..@sizeOf(u64)], std.mem.asBytes(&a_ch_ptr));
                        @memcpy(cdev.enc.slots[3][0..@sizeOf(u64)], std.mem.asBytes(&b_ch_ptr));
                        enc.setValue(T, 4);
                        enc.setValue(Tp, 5);
                        enc.setValue(C, 6);
                        enc.setValue(c_off, 7);
                        enc.setValue(chunk, 8);
                        enc.dispatchGroups(.{ .width = (Tp * Tp + 31) / 32, .height = (chunk + 31) / 32 }, .{ .width = 32, .height = 8 });

                        if (!cdev.gemmBf16StridedBatched(outgoing, !outgoing, Tp, Tp, Tp, b_ch_ptr, stride, a_ch_ptr, stride, o_ch_ptr, stride, chunk)) break;

                        enc.setPipeline(self.p_tri_ch_f32_to_row);
                        @memcpy(cdev.enc.slots[0][0..@sizeOf(u64)], std.mem.asBytes(&o_ch_ptr));
                        @memcpy(cdev.enc.slots[1][0..@sizeOf(u64)], std.mem.asBytes(&o_ptr));
                        enc.setValue(T, 2);
                        enc.setValue(Tp, 3);
                        enc.setValue(C, 4);
                        enc.setValue(c_off, 5);
                        enc.setValue(chunk, 6);
                        enc.dispatchGroups(.{ .width = (T * T + 31) / 32, .height = (chunk + 31) / 32 }, .{ .width = 32, .height = 8 });
                    }
                    if (c_off >= C) return;
                } else |_| {}
            }
        }
        if (self.has_mpp and !self.disable_mpp and !self.dev.isCuda() and T >= 32) {
            if (self.metalTriMulBatched(enc, a, b, out, T, C, outgoing, false, self.bf16_mode or self.quant_mode != .none)) return;
        }
        enc.setPipeline(self.p_tri_mul_contract);
        enc.setBuffer(a, 0, 0);
        enc.setBuffer(b, 0, 1);
        enc.setBuffer(out, 0, 2);
        enc.setValue(TriMulParams{ .T = T, .C = C, .outgoing = @intFromBool(outgoing) }, 3);
        enc.dispatchGroups(.{ .width = (C + 15) / 16, .height = (T + 15) / 16, .depth = (T + 15) / 16 }, .{ .width = 256 });
    }

    pub fn pairSymAdd(self: *const Engine, enc: *const metal.Encoder, src: metal.Buffer, out: metal.Buffer, T: u32, C: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.pairSymAdd(pool, src, out, T, C);
            return;
        }
        enc.setPipeline(self.p_pair_sym_add);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(out, 0, 1);
        enc.setValue(PairSymParams{ .T = T, .C = C }, 2);
        enc.dispatchThreads(.{ .width = C, .height = T, .depth = T }, .{ .width = @min(C, 32), .height = @min(T, 8), .depth = 1 });
    }

    pub fn plddtProject(self: *const Engine, enc: *const metal.Encoder, a: metal.Buffer, w: metal.Buffer, slot_idx: metal.Buffer, out: metal.Buffer, N: u32, D: u32, n_bins: u32, max_slots: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.plddtProject(pool, a, w, slot_idx, out, N, D, n_bins, max_slots);
            return;
        }
        enc.setPipeline(self.p_plddt_project);
        enc.setBuffer(a, 0, 0);
        enc.setBuffer(w, 0, 1);
        enc.setBuffer(slot_idx, 0, 2);
        enc.setBuffer(out, 0, 3);
        enc.setValue(PlddtProjParams{ .N = N, .D = D, .n_bins = n_bins, .max_slots = max_slots }, 4);
        enc.dispatchGroups(.{ .width = n_bins, .height = N }, .{ .width = 32 });
    }

    // ---- AF3 / Boltz-2 dispatch helpers ----

    pub fn triMulPacked(self: *const Engine, enc: *const metal.Encoder, ab: metal.Buffer, out: metal.Buffer, T: u32, C: u32, outgoing: bool) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.triMulPacked(pool, ab, out, T, C, outgoing);
            return;
        }
        if (self.dev.cuda_dev) |cdev| {
            if (T >= 32 and cdev.hasCublasStridedBatched() and cdev.cc_major >= 8) {
                const Tp = std.mem.alignForward(u32, T, 8);
                const plane_elems: usize = @as(usize, Tp) * Tp;
                const plane_bytes: usize = plane_elems * 8;
                const max_chunk: u32 = @intCast(@max(@as(usize, 1), @min(@as(usize, C), (128 * 1024 * 1024) / plane_bytes)));
                var tmp_diag: metal.Diag = .{};
                if (cdev.ensureScratchTri(@as(usize, max_chunk) * plane_bytes, &tmp_diag)) |base_ptr| {
                    const ab_ptr = ab.cudaDevicePtr(0, false);
                    const o_ptr = out.cudaDevicePtr(0, true);
                    const a_ch_bytes = @as(usize, max_chunk) * plane_elems * 2;
                    const a_ch_ptr = base_ptr;
                    const b_ch_ptr = base_ptr + a_ch_bytes;
                    const o_ch_ptr = base_ptr + 2 * a_ch_bytes;
                    const stride: i64 = @intCast(plane_elems);
                    var c_off: u32 = 0;
                    while (c_off < C) : (c_off += max_chunk) {
                        const chunk: u32 = @min(max_chunk, C - c_off);
                        enc.setPipeline(self.p_tri_packed_to_ch_bf16);
                        @memcpy(cdev.enc.slots[0][0..@sizeOf(u64)], std.mem.asBytes(&ab_ptr));
                        @memcpy(cdev.enc.slots[1][0..@sizeOf(u64)], std.mem.asBytes(&a_ch_ptr));
                        @memcpy(cdev.enc.slots[2][0..@sizeOf(u64)], std.mem.asBytes(&b_ch_ptr));
                        enc.setValue(T, 3);
                        enc.setValue(Tp, 4);
                        enc.setValue(C, 5);
                        enc.setValue(c_off, 6);
                        enc.setValue(chunk, 7);
                        enc.dispatchGroups(.{ .width = (Tp * Tp + 31) / 32, .height = (chunk + 31) / 32 }, .{ .width = 32, .height = 8 });

                        if (!cdev.gemmBf16StridedBatched(outgoing, !outgoing, Tp, Tp, Tp, b_ch_ptr, stride, a_ch_ptr, stride, o_ch_ptr, stride, chunk)) break;

                        enc.setPipeline(self.p_tri_ch_f32_to_row);
                        @memcpy(cdev.enc.slots[0][0..@sizeOf(u64)], std.mem.asBytes(&o_ch_ptr));
                        @memcpy(cdev.enc.slots[1][0..@sizeOf(u64)], std.mem.asBytes(&o_ptr));
                        enc.setValue(T, 2);
                        enc.setValue(Tp, 3);
                        enc.setValue(C, 4);
                        enc.setValue(c_off, 5);
                        enc.setValue(chunk, 6);
                        enc.dispatchGroups(.{ .width = (T * T + 31) / 32, .height = (chunk + 31) / 32 }, .{ .width = 32, .height = 8 });
                    }
                    if (c_off >= C) return;
                } else |_| {}
            }
        }
        if (self.has_mpp and !self.disable_mpp and !self.dev.isCuda() and T >= 32) {
            if (self.metalTriMulBatched(enc, ab, ab, out, T, C, outgoing, true, self.bf16_mode or self.quant_mode != .none)) return;
        }
        enc.setPipeline(self.p_tri_mul_packed);
        enc.setBuffer(ab, 0, 0);
        enc.setBuffer(out, 0, 1);
        enc.setValue(TriMulParams{ .T = T, .C = C, .outgoing = @intFromBool(outgoing) }, 2);
        enc.dispatchGroups(.{ .width = (C + 15) / 16, .height = (T + 15) / 16, .depth = (T + 15) / 16 }, .{ .width = 256 });
    }

    pub fn triAttn(self: *const Engine, enc: *const metal.Encoder, q: metal.Buffer, k: metal.Buffer, v: metal.Buffer, g: metal.Buffer, b: metal.Buffer, out: metal.Buffer, T: u32, H: u32, D: u32, starting: bool) void {
        self.triAttnMasked(enc, q, k, v, g, b, null, out, T, H, D, starting);
    }

    pub fn triAttnMasked(self: *const Engine, enc: *const metal.Encoder, q: metal.Buffer, k: metal.Buffer, v: metal.Buffer, g: metal.Buffer, b: metal.Buffer, pair_mask: ?metal.Buffer, out: metal.Buffer, T: u32, H: u32, D: u32, starting: bool) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.triAttnMasked(pool, q, k, v, g, b, pair_mask, out, T, H, D, starting);
            return;
        }
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        const params = TriAttnParams{ .T = T, .H = H, .D = D, .scale = scale, .starting = @intFromBool(starting), .has_mask = @intFromBool(pair_mask != null) };
        if (self.has_mpp and !self.disable_mpp and !self.dev.isCuda() and (self.bf16_mode or self.quant_mode != .none) and (D == 32 or D == 64) and T >= 32) {
            const mp = if (D == 32) self.p_mpp_tri_attn_bf16_d32 else self.p_mpp_tri_attn_bf16_d64;
            if (mp.obj != null) {
                enc.setPipeline(mp);
                enc.setBuffer(q, 0, 0);
                enc.setBuffer(k, 0, 1);
                enc.setBuffer(v, 0, 2);
                enc.setBuffer(g, 0, 3);
                enc.setBuffer(b, 0, 4);
                enc.setBuffer(out, 0, 5);
                enc.setValue(params, 6);
                enc.setBuffer(pair_mask orelse self.dummy, 0, 7);
                enc.dispatchGroups(.{ .width = (T + 31) / 32, .height = T, .depth = H }, .{ .width = 128 });
                return;
            }
        }
        enc.setPipeline(self.p_tri_attn);
        enc.setBuffer(q, 0, 0);
        enc.setBuffer(k, 0, 1);
        enc.setBuffer(v, 0, 2);
        enc.setBuffer(g, 0, 3);
        enc.setBuffer(b, 0, 4);
        enc.setBuffer(out, 0, 5);
        enc.setValue(params, 6);
        enc.setBuffer(pair_mask orelse self.dummy, 0, 7);
        if (self.dev.isCuda() and D <= 64) {
            enc.dispatchGroups(.{ .width = (T + 63) / 64, .height = T, .depth = H }, .{ .width = 128 });
        } else {
            enc.dispatchGroups(.{ .width = (T + 31) / 32, .height = T, .depth = H }, .{ .width = 128 });
        }
    }

    pub fn pairSoftmaxJ(self: *const Engine, enc: *const metal.Encoder, b: metal.Buffer, T: u32, H: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.pairSoftmaxJ(pool, b, T, H);
            return;
        }
        enc.setPipeline(self.p_pair_softmax_j);
        enc.setBuffer(b, 0, 0);
        enc.setValue(PairSoftmaxParams{ .T = T, .H = H }, 1);
        enc.dispatchGroups(.{ .width = T, .height = H }, .{ .width = 32 });
    }

    pub fn msaPairAvg(self: *const Engine, enc: *const metal.Encoder, v: metal.Buffer, g: metal.Buffer, w: metal.Buffer, out: metal.Buffer, S: u32, T: u32, H: u32, D: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.msaPairAvg(pool, v, g, w, out, S, T, H, D);
            return;
        }
        enc.setPipeline(self.p_msa_pair_avg);
        enc.setBuffer(v, 0, 0);
        enc.setBuffer(g, 0, 1);
        enc.setBuffer(w, 0, 2);
        enc.setBuffer(out, 0, 3);
        enc.setValue(MsaPwaParams{ .S = S, .T = T, .H = H, .D = D }, 4);
        enc.dispatchGroups(.{ .width = (D + 31) / 32, .height = (T + 7) / 8, .depth = S * H }, .{ .width = 256 });
    }

    pub fn outerProductMean(self: *const Engine, enc: *const metal.Encoder, a: metal.Buffer, b: metal.Buffer, mask: metal.Buffer, out: metal.Buffer, S: u32, T: u32, C: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.outerProductMean(pool, a, b, mask, out, S, T, C);
            return;
        }
        enc.setPipeline(self.p_outer_product_mean);
        enc.setBuffer(a, 0, 0);
        enc.setBuffer(b, 0, 1);
        enc.setBuffer(mask, 0, 2);
        enc.setBuffer(out, 0, 3);
        enc.setValue(OpmParams{ .S = S, .T = T, .C = C }, 4);
        enc.dispatchGroups(.{ .width = T, .height = T }, .{ .width = 128 });
    }

    pub fn sigmoidFma(self: *const Engine, enc: *const metal.Encoder, scale: metal.Buffer, a_norm: metal.Buffer, bias: metal.Buffer, out: metal.Buffer, n: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.sigmoidFma(pool, scale, a_norm, bias, out, n);
            return;
        }
        enc.setPipeline(self.p_sigmoid_fma);
        enc.setBuffer(scale, 0, 0);
        enc.setBuffer(a_norm, 0, 1);
        enc.setBuffer(bias, 0, 2);
        enc.setBuffer(out, 0, 3);
        enc.setValue(n, 4);
        enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn swigluBoltzMul(self: *const Engine, enc: *const metal.Encoder, swish_in: metal.Buffer, ab: metal.Buffer, out: metal.Buffer, rows: u32, half_dim: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.swigluBoltzMul(pool, swish_in, ab, out, rows, half_dim);
            return;
        }
        enc.setPipeline(self.p_swiglu_boltz_mul);
        enc.setBuffer(swish_in, 0, 0);
        enc.setBuffer(ab, 0, 1);
        enc.setBuffer(out, 0, 2);
        enc.setValue(SplitParams{ .rows = rows, .half_dim = half_dim }, 3);
        enc.dispatchThreads(.{ .width = half_dim, .height = rows }, .{ .width = @min(half_dim, 64), .height = @min(rows, 4) });
    }

    pub fn sdpaPairBiasGated(self: *const Engine, enc: *const metal.Encoder, q: metal.Buffer, k: metal.Buffer, v: metal.Buffer, g: metal.Buffer, bias: metal.Buffer, out: metal.Buffer, T: u32, H: u32, D: u32, bias_stride: u32, bias_off: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.sdpaPairBiasGated(pool, q, k, v, g, bias, out, T, H, D, bias_stride, bias_off);
            return;
        }
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        const params = SdpaBiasGatedParams{ .T = T, .H = H, .D = D, .scale = scale, .bias_stride = bias_stride, .bias_off = bias_off };
        if (self.has_mpp and !self.disable_mpp and !self.dev.isCuda() and (self.bf16_mode or self.quant_mode != .none) and (D == 32 or D == 64) and T >= 64) {
            const mp = if (D == 32) self.p_mpp_sdpa_pair_bias_gated_bf16_d32 else self.p_mpp_sdpa_pair_bias_gated_bf16_d64;
            if (mp.obj != null) {
                enc.setPipeline(mp);
                enc.setBuffer(q, 0, 0);
                enc.setBuffer(k, 0, 1);
                enc.setBuffer(v, 0, 2);
                enc.setBuffer(g, 0, 3);
                enc.setBuffer(bias, 0, 4);
                enc.setBuffer(out, 0, 5);
                enc.setValue(params, 6);
                enc.dispatchGroups(.{ .width = (T + 31) / 32, .height = H }, .{ .width = 128 });
                return;
            }
        }
        enc.setPipeline(self.p_sdpa_pair_bias_gated);
        enc.setBuffer(q, 0, 0);
        enc.setBuffer(k, 0, 1);
        enc.setBuffer(v, 0, 2);
        enc.setBuffer(g, 0, 3);
        enc.setBuffer(bias, 0, 4);
        enc.setBuffer(out, 0, 5);
        enc.setValue(params, 6);
        if (self.dev.isCuda() and D <= 64) {
            enc.dispatchGroups(.{ .width = (T + 31) / 32, .height = H }, .{ .width = 64 });
        } else {
            enc.dispatchGroups(.{ .width = (T + 31) / 32, .height = H }, .{ .width = 128 });
        }
    }

    pub fn atomPairInit(self: *const Engine, enc: *const metal.Encoder, ref_pos: metal.Buffer, atom_mask: metal.Buffer, atom_uid: metal.Buffer, w_pos: metal.Buffer, w_dist: metal.Buffer, w_mask: metal.Buffer, out_p: metal.Buffer, N_pad: u32, atom_z: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.atomPairInit(pool, ref_pos, atom_mask, atom_uid, w_pos, w_dist, w_mask, out_p, N_pad, atom_z);
            return;
        }
        enc.setPipeline(self.p_atom_pair_init);
        enc.setBuffer(ref_pos, 0, 0);
        enc.setBuffer(atom_mask, 0, 1);
        enc.setBuffer(atom_uid, 0, 2);
        enc.setBuffer(w_pos, 0, 3);
        enc.setBuffer(w_dist, 0, 4);
        enc.setBuffer(w_mask, 0, 5);
        enc.setBuffer(out_p, 0, 6);
        enc.setValue(AtomPairInitParams{ .N_pad = N_pad, .atom_z = atom_z }, 7);
        enc.dispatchThreads(.{ .width = atom_z, .height = 128, .depth = N_pad }, .{ .width = @min(atom_z, 16), .height = 16, .depth = 1 });
    }

    pub fn px2AtomPairInit(self: *const Engine, enc: *const metal.Encoder, ref_pos: metal.Buffer, atom_mask: metal.Buffer, atom_uid: metal.Buffer, w_pos: metal.Buffer, w_dist: metal.Buffer, w_mask: metal.Buffer, out_p: metal.Buffer, N_pad: u32, atom_z: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.px2AtomPairInit(pool, ref_pos, atom_mask, atom_uid, w_pos, w_dist, w_mask, out_p, N_pad, atom_z);
            return;
        }
        enc.setPipeline(self.p_px2_atom_pair_init);
        enc.setBuffer(ref_pos, 0, 0);
        enc.setBuffer(atom_mask, 0, 1);
        enc.setBuffer(atom_uid, 0, 2);
        enc.setBuffer(w_pos, 0, 3);
        enc.setBuffer(w_dist, 0, 4);
        enc.setBuffer(w_mask, 0, 5);
        enc.setBuffer(out_p, 0, 6);
        enc.setValue(AtomPairInitParams{ .N_pad = N_pad, .atom_z = atom_z }, 7);
        enc.dispatchThreads(.{ .width = atom_z, .height = 128, .depth = N_pad }, .{ .width = @min(atom_z, 16), .height = 16, .depth = 1 });
    }

    pub fn chaiAtomPairInit(self: *const Engine, enc: *const metal.Encoder, ref_pos: metal.Buffer, atom_mask: metal.Buffer, atom_uid: metal.Buffer, w_ap: metal.Buffer, b_ap: metal.Buffer, c_q: metal.Buffer, c_k: metal.Buffer, z_p: ?metal.Buffer, atom_tok: metal.Buffer, out_p: metal.Buffer, N_pad: u32, T: u32, atom_z: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.chaiAtomPairInit(pool, ref_pos, atom_mask, atom_uid, w_ap, b_ap, c_q, c_k, z_p, atom_tok, out_p, N_pad, T, atom_z);
            return;
        }
        enc.setPipeline(self.p_chai_atom_pair_init);
        enc.setBuffer(ref_pos, 0, 0);
        enc.setBuffer(atom_mask, 0, 1);
        enc.setBuffer(atom_uid, 0, 2);
        enc.setBuffer(w_ap, 0, 3);
        enc.setBuffer(b_ap, 0, 4);
        enc.setBuffer(c_q, 0, 5);
        enc.setBuffer(c_k, 0, 6);
        enc.setBuffer(z_p orelse self.dummy, 0, 7);
        enc.setBuffer(atom_tok, 0, 8);
        enc.setBuffer(out_p, 0, 9);
        enc.setValue(ChaiAtomPairInitParams{ .N_pad = N_pad, .T = T, .atom_z = atom_z, .has_z = @intFromBool(z_p != null) }, 10);
        enc.dispatchThreads(.{ .width = atom_z, .height = 128, .depth = N_pad }, .{ .width = @min(atom_z, 16), .height = 16, .depth = 1 });
    }

    pub fn chaiAdalnRaw(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, ss: metal.Buffer, y: metal.Buffer, rows: u32, dim: u32, eps: f32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.chaiAdalnRaw(pool, x, ss, y, rows, dim, eps);
            return;
        }
        enc.setPipeline(self.p_chai_adaln_raw);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(ss, 0, 1);
        enc.setBuffer(y, 0, 2);
        enc.setValue(ChaiAdalnParams{ .rows = rows, .dim = dim, .eps = eps }, 3);
        const tpg: u32 = if (dim >= 256) 256 else if (dim >= 128) 128 else 64;
        enc.dispatchGroups(.{ .width = rows }, .{ .width = tpg });
    }

    pub fn chaiAtomWindowSdpa(self: *const Engine, enc: *const metal.Encoder, q: metal.Buffer, k: metal.Buffer, v: metal.Buffer, g: metal.Buffer, bias: metal.Buffer, atom_mask: metal.Buffer, atom_uid: metal.Buffer, out: metal.Buffer, N_pad: u32, H: u32, D: u32, bias_stride: u32, bias_off: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.chaiAtomWindowSdpa(pool, q, k, v, g, bias, atom_mask, atom_uid, out, N_pad, H, D, bias_stride, bias_off);
            return;
        }
        enc.setPipeline(self.p_chai_atom_window_sdpa);
        enc.setBuffer(q, 0, 0);
        enc.setBuffer(k, 0, 1);
        enc.setBuffer(v, 0, 2);
        enc.setBuffer(g, 0, 3);
        enc.setBuffer(bias, 0, 4);
        enc.setBuffer(atom_mask, 0, 5);
        enc.setBuffer(atom_uid, 0, 6);
        enc.setBuffer(out, 0, 7);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        enc.setValue(AtomWindowSdpaParams{ .N_pad = N_pad, .H = H, .D = D, .scale = scale, .bias_stride = bias_stride, .bias_off = bias_off }, 8);
        const tw: usize = if (self.dev.isCuda() and D <= 32) 64 else 128;
        enc.dispatchGroups(.{ .width = (N_pad + 31) / 32, .height = H }, .{ .width = tw });
    }

    pub fn chaiOpm8Head(self: *const Engine, enc: *const metal.Encoder, a: metal.Buffer, b: metal.Buffer, out: metal.Buffer, S: u32, T: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.chaiOpm8Head(pool, a, b, out, S, T);
            return;
        }
        enc.setPipeline(self.p_chai_opm_8head);
        enc.setBuffer(a, 0, 0);
        enc.setBuffer(b, 0, 1);
        enc.setBuffer(out, 0, 2);
        enc.setValue(ChaiOpmParams{ .S = S, .T = T }, 3);
        enc.dispatchGroups(.{ .width = T, .height = T }, .{ .width = 256 });
    }

    pub fn chaiPairTranspose(self: *const Engine, enc: *const metal.Encoder, src: metal.Buffer, dst: metal.Buffer, T: u32, C: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.chaiPairTranspose(pool, src, dst, T, C);
            return;
        }
        enc.setPipeline(self.p_chai_pair_transpose);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(dst, 0, 1);
        enc.setValue(ChaiPairTransParams{ .T = T, .C = C }, 2);
        enc.dispatchThreads(.{ .width = C, .height = T, .depth = T }, .{ .width = @min(C, 32), .height = @min(T, 8), .depth = 1 });
    }

    pub fn chaiAddConst(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, n: u32, val: f32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.chaiAddConst(pool, x, n, val);
            return;
        }
        enc.setPipeline(self.p_chai_add_const);
        enc.setBuffer(x, 0, 0);
        enc.setValue(ChaiAddConstParams{ .n = n, .val = val }, 1);
        enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn chaiMaskRows(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, mask: metal.Buffer, rows: u32, dim: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.chaiMaskRows(pool, x, mask, rows, dim);
            return;
        }
        enc.setPipeline(self.p_chai_mask_rows);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(mask, 0, 1);
        enc.setValue(ChaiMaskRowsParams{ .rows = rows, .dim = dim }, 2);
        enc.dispatchThreads(.{ .width = dim, .height = rows }, .{ .width = @min(dim, 64), .height = @min(rows, 4) });
    }

    pub fn atomPairAdd(self: *const Engine, enc: *const metal.Encoder, p_buf: metal.Buffer, c_q: metal.Buffer, c_k: metal.Buffer, z_p: ?metal.Buffer, atom_tok: metal.Buffer, atom_mask: metal.Buffer, N_pad: u32, T: u32, atom_z: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.atomPairAdd(pool, p_buf, c_q, c_k, z_p, atom_tok, atom_mask, N_pad, T, atom_z);
            return;
        }
        enc.setPipeline(self.p_atom_pair_add);
        enc.setBuffer(p_buf, 0, 0);
        enc.setBuffer(c_q, 0, 1);
        enc.setBuffer(c_k, 0, 2);
        enc.setBuffer(z_p orelse self.dummy, 0, 3);
        enc.setBuffer(atom_tok, 0, 4);
        enc.setBuffer(atom_mask, 0, 5);
        enc.setValue(AtomPairAddParams{ .N_pad = N_pad, .T = T, .atom_z = atom_z, .has_z = @intFromBool(z_p != null) }, 6);
        enc.dispatchThreads(.{ .width = atom_z, .height = 128, .depth = N_pad }, .{ .width = @min(atom_z, 16), .height = 16, .depth = 1 });
    }

    pub fn atomWindowSdpa(self: *const Engine, enc: *const metal.Encoder, q: metal.Buffer, k: metal.Buffer, v: metal.Buffer, g: metal.Buffer, bias: metal.Buffer, atom_mask: metal.Buffer, out: metal.Buffer, N_pad: u32, H: u32, D: u32, bias_stride: u32, bias_off: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.atomWindowSdpa(pool, q, k, v, g, bias, atom_mask, out, N_pad, H, D, bias_stride, bias_off);
            return;
        }
        enc.setPipeline(self.p_atom_window_sdpa);
        enc.setBuffer(q, 0, 0);
        enc.setBuffer(k, 0, 1);
        enc.setBuffer(v, 0, 2);
        enc.setBuffer(g, 0, 3);
        enc.setBuffer(bias, 0, 4);
        enc.setBuffer(atom_mask, 0, 5);
        enc.setBuffer(out, 0, 6);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        enc.setValue(AtomWindowSdpaParams{ .N_pad = N_pad, .H = H, .D = D, .scale = scale, .bias_stride = bias_stride, .bias_off = bias_off }, 7);
        const tw: usize = if (self.dev.isCuda() and D <= 32) 64 else 128;
        enc.dispatchGroups(.{ .width = (N_pad + 31) / 32, .height = H }, .{ .width = tw });
    }

    pub fn pairOuterAddPair(self: *const Engine, enc: *const metal.Encoder, z: metal.Buffer, a: metal.Buffer, b: metal.Buffer, T: u32, C: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.pairOuterOps(pool, z, a, b, null, T, C, 0);
            return;
        }
        enc.setPipeline(self.p_pair_outer_ops);
        enc.setBuffer(z, 0, 0);
        enc.setBuffer(a, 0, 1);
        enc.setBuffer(b, 0, 2);
        enc.setBuffer(self.dummy, 0, 3);
        enc.setValue(PairOuterParams{ .T = T, .C = C, .mode = 0, .dist_stride = 0 }, 4);
        enc.dispatchThreads(.{ .width = C, .height = T, .depth = T }, .{ .width = @min(C, 32), .height = @min(T, 8), .depth = 1 });
    }

    pub fn pairOuterProd(self: *const Engine, enc: *const metal.Encoder, out: metal.Buffer, a: metal.Buffer, b: metal.Buffer, T: u32, C: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.pairOuterOps(pool, out, a, b, null, T, C, 1);
            return;
        }
        enc.setPipeline(self.p_pair_outer_ops);
        enc.setBuffer(out, 0, 0);
        enc.setBuffer(a, 0, 1);
        enc.setBuffer(b, 0, 2);
        enc.setBuffer(self.dummy, 0, 3);
        enc.setValue(PairOuterParams{ .T = T, .C = C, .mode = 1, .dist_stride = 0 }, 4);
        enc.dispatchThreads(.{ .width = C, .height = T, .depth = T }, .{ .width = @min(C, 32), .height = @min(T, 8), .depth = 1 });
    }

    pub fn pairAddEmbed(self: *const Engine, enc: *const metal.Encoder, z: metal.Buffer, embed_w: metal.Buffer, bins: metal.Buffer, T: u32, C: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.pairOuterOps(pool, z, embed_w, null, bins, T, C, 2);
            return;
        }
        enc.setPipeline(self.p_pair_outer_ops);
        enc.setBuffer(z, 0, 0);
        enc.setBuffer(embed_w, 0, 1);
        enc.setBuffer(self.dummy, 0, 2);
        enc.setBuffer(bins, 0, 3);
        enc.setValue(PairOuterParams{ .T = T, .C = C, .mode = 2, .dist_stride = 0 }, 4);
        enc.dispatchThreads(.{ .width = C, .height = T, .depth = T }, .{ .width = @min(C, 32), .height = @min(T, 8), .depth = 1 });
    }

    pub fn pairAddConst(self: *const Engine, enc: *const metal.Encoder, z: metal.Buffer, vec: metal.Buffer, T: u32, C: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.pairOuterOps(pool, z, vec, null, null, T, C, 3);
            return;
        }
        enc.setPipeline(self.p_pair_outer_ops);
        enc.setBuffer(z, 0, 0);
        enc.setBuffer(vec, 0, 1);
        enc.setBuffer(self.dummy, 0, 2);
        enc.setBuffer(self.dummy, 0, 3);
        enc.setValue(PairOuterParams{ .T = T, .C = C, .mode = 3, .dist_stride = 0 }, 4);
        enc.dispatchThreads(.{ .width = C, .height = T, .depth = T }, .{ .width = @min(C, 32), .height = @min(T, 8), .depth = 1 });
    }

    pub fn addBroadcastRows(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, v: metal.Buffer, rows: u32, dim: u32, period: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.addBroadcastRows(pool, x, v, rows, dim, period);
            return;
        }
        enc.setPipeline(self.p_add_broadcast_rows);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(v, 0, 1);
        enc.setValue(BroadcastAddParams{ .rows = rows, .dim = dim, .period = period }, 2);
        enc.dispatchThreads(.{ .width = dim, .height = rows }, .{ .width = @min(dim, 64), .height = @min(rows, 4) });
    }

    pub fn gatherAddMasked(self: *const Engine, enc: *const metal.Encoder, dst: metal.Buffer, src: metal.Buffer, idx: metal.Buffer, mask: metal.Buffer, n_out: u32, dim: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.gatherAddMasked(pool, dst, src, idx, mask, n_out, dim);
            return;
        }
        enc.setPipeline(self.p_gather_add_masked);
        enc.setBuffer(dst, 0, 0);
        enc.setBuffer(src, 0, 1);
        enc.setBuffer(idx, 0, 2);
        enc.setBuffer(mask, 0, 3);
        enc.setValue(GatherParams{ .n_out = n_out, .dim = dim }, 4);
        enc.dispatchThreads(.{ .width = dim, .height = n_out }, .{ .width = @min(dim, 64), .height = @min(n_out, 4) });
    }

    pub fn adalnZeroMapped(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, cond: metal.Buffer, map: ?metal.Buffer, y: metal.Buffer, rows: u32, dim: u32, cond_stride: u32, alpha_off: u32, beta_off: u32, eps: f32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.adalnZeroMapped(pool, x, cond, map, y, rows, dim, cond_stride, alpha_off, beta_off, eps);
            return;
        }
        enc.setPipeline(self.p_adaln_zero_mapped);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(cond, 0, 1);
        enc.setBuffer(map orelse self.dummy, 0, 2);
        enc.setBuffer(y, 0, 3);
        enc.setValue(AdaLnMappedParams{
            .rows = rows,
            .dim = dim,
            .cond_stride = cond_stride,
            .alpha_off = alpha_off,
            .beta_off = beta_off,
            .use_map = @intFromBool(map != null),
            .eps = eps,
        }, 4);
        enc.dispatchGroups(.{ .width = rows }, .{ .width = normThreads(dim) });
    }

    pub fn gatedAddMapped(self: *const Engine, enc: *const metal.Encoder, dst: metal.Buffer, src: metal.Buffer, cond: metal.Buffer, map: ?metal.Buffer, rows: u32, dim: u32, cond_stride: u32, gamma_off: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.gatedAddMapped(pool, dst, src, cond, map, rows, dim, cond_stride, gamma_off);
            return;
        }
        enc.setPipeline(self.p_gated_add_mapped);
        enc.setBuffer(dst, 0, 0);
        enc.setBuffer(src, 0, 1);
        enc.setBuffer(cond, 0, 2);
        enc.setBuffer(map orelse self.dummy, 0, 3);
        enc.setValue(GatedAddMappedParams{
            .rows = rows,
            .dim = dim,
            .cond_stride = cond_stride,
            .gamma_off = gamma_off,
            .use_map = @intFromBool(map != null),
        }, 4);
        enc.dispatchThreads(.{ .width = dim, .height = rows }, .{ .width = @min(dim, 64), .height = @min(rows, 4) });
    }

    pub fn gatherColsMasked(self: *const Engine, enc: *const metal.Encoder, src: metal.Buffer, idx: metal.Buffer, mask: ?metal.Buffer, dst: metal.Buffer, rows: u32, cols: u32, dst_stride: u32, dst_off: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.gatherColsMasked(pool, src, idx, mask, dst, rows, cols, dst_stride, dst_off);
            return;
        }
        enc.setPipeline(self.p_gather_cols_masked);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(idx, 0, 1);
        enc.setBuffer(mask orelse self.dummy, 0, 2);
        enc.setBuffer(dst, 0, 3);
        enc.setValue(GatherColsParams{
            .rows = rows,
            .cols = cols,
            .dst_stride = dst_stride,
            .dst_off = dst_off,
            .use_mask = @intFromBool(mask != null),
        }, 4);
        enc.dispatchThreads(.{ .width = cols, .height = rows }, .{ .width = @min(cols, 64), .height = @min(rows, 4) });
    }

    pub fn af2MsaRowAttn(self: *const Engine, enc: *const metal.Encoder, q: metal.Buffer, k: metal.Buffer, v: metal.Buffer, g: metal.Buffer, bias: metal.Buffer, mask: metal.Buffer, o: metal.Buffer, S: u32, L: u32, H: u32, D: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.af2MsaRowAttn(pool, q, k, v, g, bias, mask, o, S, L, H, D);
            return;
        }
        enc.setPipeline(self.p_af2_msa_row_attn);
        enc.setBuffer(q, 0, 0);
        enc.setBuffer(k, 0, 1);
        enc.setBuffer(v, 0, 2);
        enc.setBuffer(g, 0, 3);
        enc.setBuffer(bias, 0, 4);
        enc.setBuffer(mask, 0, 5);
        enc.setBuffer(o, 0, 6);
        enc.setValue(Af2MsaAttnParams{ .S = S, .L = L, .H = H, .D = D, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D))) }, 7);
        if (self.dev.isCuda() and D <= 64) {
            enc.dispatchGroups(.{ .width = (L + 63) / 64, .height = S, .depth = H }, .{ .width = 128 });
        } else {
            enc.dispatchGroups(.{ .width = (L + 31) / 32, .height = S, .depth = H }, .{ .width = 128 });
        }
    }

    pub fn af2MsaColAttn(self: *const Engine, enc: *const metal.Encoder, q: metal.Buffer, k: metal.Buffer, v: metal.Buffer, g: metal.Buffer, mask: metal.Buffer, o: metal.Buffer, S: u32, L: u32, H: u32, D: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.af2MsaColAttn(pool, q, k, v, g, mask, o, S, L, H, D);
            return;
        }
        enc.setPipeline(self.p_af2_msa_col_attn);
        enc.setBuffer(q, 0, 0);
        enc.setBuffer(k, 0, 1);
        enc.setBuffer(v, 0, 2);
        enc.setBuffer(g, 0, 3);
        enc.setBuffer(mask, 0, 4);
        enc.setBuffer(o, 0, 5);
        enc.setValue(Af2MsaAttnParams{ .S = S, .L = L, .H = H, .D = D, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D))) }, 6);
        if (self.dev.isCuda() and D <= 64) {
            enc.dispatchGroups(.{ .width = (S + 63) / 64, .height = L, .depth = H }, .{ .width = 128 });
        } else {
            enc.dispatchGroups(.{ .width = (S + 31) / 32, .height = L, .depth = H }, .{ .width = 128 });
        }
    }

    pub fn af2MaskedColMean(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, mask: metal.Buffer, y: metal.Buffer, S: u32, L: u32, C: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.af2MaskedColMean(pool, x, mask, y, S, L, C);
            return;
        }
        enc.setPipeline(self.p_af2_masked_col_mean);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(mask, 0, 1);
        enc.setBuffer(y, 0, 2);
        enc.setValue(Af2ColMeanParams{ .S = S, .L = L, .C = C }, 3);
        enc.dispatchThreads(.{ .width = C, .height = L }, .{ .width = @min(C, 64), .height = @min(L, 4) });
    }

    pub fn af2GlobalColSdpa(self: *const Engine, enc: *const metal.Encoder, q: metal.Buffer, k: metal.Buffer, v: metal.Buffer, g: metal.Buffer, mask: metal.Buffer, o: metal.Buffer, S: u32, L: u32, H: u32, D: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.af2GlobalColSdpa(pool, q, k, v, g, mask, o, S, L, H, D);
            return;
        }
        enc.setPipeline(self.p_af2_global_col_sdpa);
        enc.setBuffer(q, 0, 0);
        enc.setBuffer(k, 0, 1);
        enc.setBuffer(v, 0, 2);
        enc.setBuffer(g, 0, 3);
        enc.setBuffer(mask, 0, 4);
        enc.setBuffer(o, 0, 5);
        enc.setValue(Af2MsaAttnParams{ .S = S, .L = L, .H = H, .D = D, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D))) }, 6);
        enc.dispatchGroups(.{ .width = L, .height = H }, .{ .width = 32 });
    }

    pub fn af2OpmRaw(self: *const Engine, enc: *const metal.Encoder, a: metal.Buffer, b: metal.Buffer, mask: metal.Buffer, o: metal.Buffer, norm: metal.Buffer, S: u32, L: u32, C: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.af2OpmRaw(pool, a, b, mask, o, norm, S, L, C);
            return;
        }
        enc.setPipeline(self.p_af2_opm_raw);
        enc.setBuffer(a, 0, 0);
        enc.setBuffer(b, 0, 1);
        enc.setBuffer(mask, 0, 2);
        enc.setBuffer(o, 0, 3);
        enc.setBuffer(norm, 0, 4);
        enc.setValue(Af2OpmParams{ .S = S, .L = L, .C = C }, 5);
        enc.dispatchGroups(.{ .width = L, .height = L }, .{ .width = 128 });
    }

    pub fn af2DivAddPair(self: *const Engine, enc: *const metal.Encoder, z: metal.Buffer, y: metal.Buffer, norm: metal.Buffer, L: u32, C: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.af2DivAddPair(pool, z, y, norm, L, C);
            return;
        }
        enc.setPipeline(self.p_af2_div_add_pair);
        enc.setBuffer(z, 0, 0);
        enc.setBuffer(y, 0, 1);
        enc.setBuffer(norm, 0, 2);
        enc.setValue(Af2DivAddParams{ .L = L, .C = C }, 3);
        const pairs = L * L;
        enc.dispatchThreads(.{ .width = C, .height = pairs }, .{ .width = @min(C, 64), .height = @min(pairs, 4) });
    }

    pub fn af2PtsGlobal(self: *const Engine, enc: *const metal.Encoder, proj: metal.Buffer, rig: metal.Buffer, out: metal.Buffer, L: u32, H: u32, P: u32, stride: u32, off: u32, is_multimer: bool) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.af2PtsGlobal(pool, proj, rig, out, L, H, P, stride, off, is_multimer);
            return;
        }
        enc.setPipeline(self.p_af2_pts_global);
        enc.setBuffer(proj, 0, 0);
        enc.setBuffer(rig, 0, 1);
        enc.setBuffer(out, 0, 2);
        enc.setValue(Af2PtsGlobalParams{ .L = L, .H = H, .P = P, .stride = stride, .off = off, .is_multimer = @intFromBool(is_multimer) }, 3);
        enc.dispatchThreads(.{ .width = P, .height = H, .depth = L }, .{ .width = @min(P, 8), .height = @min(H, 12), .depth = 1 });
    }

    pub fn af2IpaAttn(self: *const Engine, enc: *const metal.Encoder, q_sc: metal.Buffer, k_sc: metal.Buffer, q_pt: metal.Buffer, k_pt: metal.Buffer, b2d: metal.Buffer, pw: metal.Buffer, seq_mask: metal.Buffer, attn: metal.Buffer, params: Af2IpaAttnParams) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.af2IpaAttn(pool, q_sc, k_sc, q_pt, k_pt, b2d, pw, seq_mask, attn, params);
            return;
        }
        enc.setPipeline(self.p_af2_ipa_attn);
        enc.setBuffer(q_sc, 0, 0);
        enc.setBuffer(k_sc, 0, 1);
        enc.setBuffer(q_pt, 0, 2);
        enc.setBuffer(k_pt, 0, 3);
        enc.setBuffer(b2d, 0, 4);
        enc.setBuffer(pw, 0, 5);
        enc.setBuffer(seq_mask, 0, 6);
        enc.setBuffer(attn, 0, 7);
        enc.setValue(params, 8);
        enc.dispatchGroups(.{ .width = params.L, .height = params.H }, .{ .width = 32 });
    }

    pub fn af2IpaOut(self: *const Engine, enc: *const metal.Encoder, attn: metal.Buffer, v_sc: metal.Buffer, v_pt: metal.Buffer, z: metal.Buffer, rig: metal.Buffer, fin: metal.Buffer, params: Af2IpaOutParams) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.af2IpaOut(pool, attn, v_sc, v_pt, z, rig, fin, params);
            return;
        }
        enc.setPipeline(self.p_af2_ipa_out);
        enc.setBuffer(attn, 0, 0);
        enc.setBuffer(v_sc, 0, 1);
        enc.setBuffer(v_pt, 0, 2);
        enc.setBuffer(z, 0, 3);
        enc.setBuffer(rig, 0, 4);
        enc.setBuffer(fin, 0, 5);
        enc.setValue(params, 6);
        const fw = params.H * params.Cs + 4 * params.H * params.Pv + params.H * params.Cz;
        enc.dispatchThreads(.{ .width = fw, .height = params.L }, .{ .width = @min(fw, 64), .height = @min(params.L, 4) });
    }

    pub fn af2RigidUpdate(self: *const Engine, enc: *const metal.Encoder, rig: metal.Buffer, upd: metal.Buffer, L: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.af2RigidUpdate(pool, rig, upd, L);
            return;
        }
        enc.setPipeline(self.p_af2_rigid_update);
        enc.setBuffer(rig, 0, 0);
        enc.setBuffer(upd, 0, 1);
        enc.setValue(Af2RigidUpdateParams{ .L = L }, 2);
        enc.dispatchThreads(.{ .width = L }, .{ .width = @min(L, 64) });
    }

    pub fn geluInplace(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, n: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.geluInplace(pool, x, n);
            return;
        }
        enc.setPipeline(self.p_gelu_inplace);
        enc.setBuffer(x, 0, 0);
        enc.setValue(n, 1);
        enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn ef2PairJoin(self: *const Engine, enc: *const metal.Encoder, s: metal.Buffer, out: metal.Buffer, T: u32, C: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.ef2PairJoin(pool, s, out, T, C);
            return;
        }
        enc.setPipeline(self.p_ef2_pair_join);
        enc.setBuffer(s, 0, 0);
        enc.setBuffer(out, 0, 1);
        enc.setValue(Ef2PairJoinParams{ .T = T, .C = C }, 2);
        enc.dispatchThreads(.{ .width = C, .height = T, .depth = T }, .{ .width = @min(C, 32), .height = @min(T, 8), .depth = 1 });
    }

    pub fn ef2RmsModulate(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, mod: metal.Buffer, y: metal.Buffer, rows: u32, dim: u32, mod_stride: u32, shift_off: u32, scale_off: u32, eps: f32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.ef2RmsModulate(pool, x, mod, y, rows, dim, mod_stride, shift_off, scale_off, eps);
            return;
        }
        enc.setPipeline(self.p_ef2_rms_modulate);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(mod, 0, 1);
        enc.setBuffer(y, 0, 2);
        enc.setValue(Ef2RmsModParams{
            .rows = rows,
            .dim = dim,
            .mod_stride = mod_stride,
            .shift_off = shift_off,
            .scale_off = scale_off,
            .eps = eps,
        }, 3);
        enc.dispatchGroups(.{ .width = rows }, .{ .width = normThreads(dim) });
    }

    pub fn ef2SwaQkNormRope(self: *const Engine, enc: *const metal.Encoder, qkv: metal.Buffer, cos_t: metal.Buffer, sin_t: metal.Buffer, A: u32, H: u32, D: u32, eps: f32, round_bf16: bool) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.ef2SwaQkNormRope(pool, qkv, cos_t, sin_t, A, H, D, eps, round_bf16);
            return;
        }
        enc.setPipeline(self.p_ef2_swa_qk_norm_rope);
        enc.setBuffer(qkv, 0, 0);
        enc.setBuffer(cos_t, 0, 1);
        enc.setBuffer(sin_t, 0, 2);
        enc.setValue(Ef2SwaPrepParams{ .A = A, .H = H, .D = D, .eps = eps, .round_bf16 = @intFromBool(round_bf16) }, 3);
        enc.dispatchGroups(.{ .width = A, .height = H }, .{ .width = D });
    }

    pub fn ef2SwaAttn(self: *const Engine, enc: *const metal.Encoder, qkv: metal.Buffer, atom_mask: metal.Buffer, atom_rank: metal.Buffer, out: metal.Buffer, A: u32, H: u32, D: u32, hw: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.ef2SwaAttn(pool, qkv, atom_mask, atom_rank, out, A, H, D, hw);
            return;
        }
        enc.setPipeline(self.p_ef2_swa_attn);
        enc.setBuffer(qkv, 0, 0);
        enc.setBuffer(atom_mask, 0, 1);
        enc.setBuffer(atom_rank, 0, 2);
        enc.setBuffer(out, 0, 3);
        enc.setValue(Ef2SwaAttnParams{ .A = A, .H = H, .D = D, .hw = hw, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D))) }, 4);
        enc.dispatchGroups(.{ .width = A, .height = H }, .{ .width = D });
    }

    pub fn ef2RowAttnPool(self: *const Engine, enc: *const metal.Encoder, scores: metal.Buffer, z: metal.Buffer, pooled: metal.Buffer, T: u32, C: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.ef2RowAttnPool(pool, scores, z, pooled, T, C);
            return;
        }
        enc.setPipeline(self.p_ef2_row_attn_pool);
        enc.setBuffer(scores, 0, 0);
        enc.setBuffer(z, 0, 1);
        enc.setBuffer(pooled, 0, 2);
        enc.setValue(Ef2RowPoolParams{ .T = T, .C = C }, 3);
        enc.dispatchGroups(.{ .width = T }, .{ .width = normThreads(C) });
    }

    pub fn af3AtomPairInit(self: *const Engine, enc: *const metal.Encoder, ref_pos: metal.Buffer, atom_mask: metal.Buffer, atom_uid: metal.Buffer, w_pos: metal.Buffer, w_dist: metal.Buffer, w_mask: metal.Buffer, p_buf: metal.Buffer, N_pad: u32, N_real: u32, atom_z: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.af3AtomPairInit(pool, ref_pos, atom_mask, atom_uid, w_pos, w_dist, w_mask, p_buf, N_pad, N_real, atom_z);
            return;
        }
        enc.setPipeline(self.p_af3_atom_pair_init);
        enc.setBuffer(ref_pos, 0, 0);
        enc.setBuffer(atom_mask, 0, 1);
        enc.setBuffer(atom_uid, 0, 2);
        enc.setBuffer(w_pos, 0, 3);
        enc.setBuffer(w_dist, 0, 4);
        enc.setBuffer(w_mask, 0, 5);
        enc.setBuffer(p_buf, 0, 6);
        enc.setValue(Af3AtomPairInitParams{ .N_pad = N_pad, .N_real = N_real, .atom_z = atom_z }, 7);
        enc.dispatchThreads(.{ .width = atom_z, .height = 128, .depth = N_pad }, .{ .width = @min(atom_z, 16), .height = 16, .depth = 1 });
    }

    pub fn af3AtomPairAdd(self: *const Engine, enc: *const metal.Encoder, p_buf: metal.Buffer, c_q: metal.Buffer, c_k: metal.Buffer, z_p: ?metal.Buffer, atom_tok: metal.Buffer, atom_mask: metal.Buffer, N_pad: u32, N_real: u32, T: u32, atom_z: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.af3AtomPairAdd(pool, p_buf, c_q, c_k, z_p, atom_tok, atom_mask, N_pad, N_real, T, atom_z);
            return;
        }
        enc.setPipeline(self.p_af3_atom_pair_add);
        enc.setBuffer(p_buf, 0, 0);
        enc.setBuffer(c_q, 0, 1);
        enc.setBuffer(c_k, 0, 2);
        enc.setBuffer(z_p orelse self.dummy, 0, 3);
        enc.setBuffer(atom_tok, 0, 4);
        enc.setBuffer(atom_mask, 0, 5);
        enc.setValue(Af3AtomPairAddParams{ .N_pad = N_pad, .N_real = N_real, .T = T, .atom_z = atom_z, .has_z = @intFromBool(z_p != null) }, 6);
        enc.dispatchThreads(.{ .width = atom_z, .height = 128, .depth = N_pad }, .{ .width = @min(atom_z, 16), .height = 16, .depth = 1 });
    }

    pub fn af3AtomWindowSdpa(self: *const Engine, enc: *const metal.Encoder, q: metal.Buffer, k: metal.Buffer, v: metal.Buffer, g: metal.Buffer, bias: metal.Buffer, atom_mask: metal.Buffer, out: metal.Buffer, N_pad: u32, N_real: u32, H: u32, D: u32, bias_stride: u32, bias_off: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.af3AtomWindowSdpa(pool, q, k, v, g, bias, atom_mask, out, N_pad, N_real, H, D, bias_stride, bias_off);
            return;
        }
        enc.setPipeline(self.p_af3_atom_window_sdpa);
        enc.setBuffer(q, 0, 0);
        enc.setBuffer(k, 0, 1);
        enc.setBuffer(v, 0, 2);
        enc.setBuffer(g, 0, 3);
        enc.setBuffer(bias, 0, 4);
        enc.setBuffer(atom_mask, 0, 5);
        enc.setBuffer(out, 0, 6);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        enc.setValue(Af3AtomWindowSdpaParams{ .N_pad = N_pad, .N_real = N_real, .H = H, .D = D, .scale = scale, .bias_stride = bias_stride, .bias_off = bias_off }, 7);
        const tw: usize = if (self.dev.isCuda() and D <= 32) 64 else 128;
        enc.dispatchGroups(.{ .width = (N_pad + 31) / 32, .height = H }, .{ .width = tw });
    }

    pub fn ef2PlddtAtom(self: *const Engine, enc: *const metal.Encoder, single_ln: metal.Buffer, atom_to_token: metal.Buffer, atom_slot: metal.Buffer, plddt_w: metal.Buffer, out_plddt: metal.Buffer, A: u32, D: u32, n_bins: u32) void {
        if (self.cpu_pool) |pool| {
            cpu_ops.ef2PlddtAtom(pool, single_ln, atom_to_token, atom_slot, plddt_w, out_plddt, A, D, n_bins);
            return;
        }
        enc.setPipeline(self.p_ef2_plddt_atom);
        enc.setBuffer(single_ln, 0, 0);
        enc.setBuffer(atom_to_token, 0, 1);
        enc.setBuffer(atom_slot, 0, 2);
        enc.setBuffer(plddt_w, 0, 3);
        enc.setBuffer(out_plddt, 0, 4);
        enc.setValue(Ef2PlddtAtomParams{ .A = A, .D = D, .n_bins = n_bins }, 5);
        enc.dispatchGroups(.{ .width = A }, .{ .width = 64 });
    }
};

fn runKernelParitySuite(eng: *Engine) !void {
    const pool = metal.AutoreleasePool.push();
    defer pool.pop();

    // 1. Test GEMM F32 and BF16 on non-multiple-of-64 dimensions (M=37, K=95, N=71)
    const M: u32 = 37;
    const K: u32 = 95;
    const N: u32 = 71;
    const x_buf = try eng.allocF32(M * K);
    defer x_buf.deinit();
    const w_f32 = try eng.allocF32(N * K);
    defer w_f32.deinit();
    const w_bf16 = try eng.dev.buffer(N * K * 2, &eng.diag);
    defer w_bf16.deinit();
    const b_buf = try eng.allocF32(N);
    defer b_buf.deinit();
    const y_f32 = try eng.allocF32(M * N);
    defer y_f32.deinit();
    const y_bf16 = try eng.allocF32(M * N);
    defer y_bf16.deinit();

    var prng = std.Random.DefaultPrng.init(12345);
    const rng = prng.random();
    for (x_buf.slice(f32)[0 .. M * K]) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
    for (w_f32.slice(f32)[0 .. N * K], w_bf16.slice(u16)[0 .. N * K]) |*wf, *wb| {
        // Choose exact bf16-representable values so f32 and bf16 match closely
        const raw: f32 = (rng.float(f32) - 0.5) * 2.0;
        const bits: u32 = @bitCast(raw);
        const bf: u16 = @intCast(bits >> 16);
        wb.* = bf;
        wf.* = @bitCast(@as(u32, bf) << 16);
    }
    for (b_buf.slice(f32)[0..N]) |*v| v.* = (rng.float(f32) - 0.5);

    const cb = try eng.dev.commandBuffer(&eng.diag);
    const enc = try cb.encoder(&eng.diag);
    eng.gemmNT(&enc, x_buf, .{ .buf = w_f32, .kind = .f32 }, b_buf, y_f32, M, N, K, false);
    eng.gemmNT(&enc, x_buf, .{ .buf = w_bf16, .kind = .bf16 }, b_buf, y_bf16, M, N, K, false);
    enc.end();
    cb.commit();
    try cb.wait(&eng.diag);

    const xs = x_buf.slice(f32);
    const ws = w_f32.slice(f32);
    const bs = b_buf.slice(f32);
    const yf = y_f32.slice(f32);
    const yb = y_bf16.slice(f32);
    for (0..M) |m| {
        for (0..N) |n| {
            var ref: f32 = bs[n];
            var ref_bf: f32 = bs[n];
            for (0..K) |k| {
                const x_v = xs[m * K + k];
                const w_v = ws[n * K + k];
                ref += x_v * w_v;
                // Hardware simdgroup_bfloat8x8 rounds X to BF16 on tile load (round-to-nearest-even)
                const xb: u32 = @bitCast(x_v);
                const x_bf_u16: u16 = @truncate((xb +% 0x7fff +% ((xb >> 16) & 1)) >> 16);
                const x_bf: f32 = @bitCast(@as(u32, x_bf_u16) << 16);
                ref_bf += x_bf * w_v;
            }
            // Verify BF16 GEMM (CPU computes exact F32*BF16 while Metal MMA rounds X to BF16)
            try std.testing.expectApproxEqAbs(ref, yf[m * N + n], 1e-4);
            try std.testing.expectApproxEqAbs(if (eng.use_cpu) ref else ref_bf, yb[m * N + n], 2e-3);
        }
    }

    // 2. Test SDPA (global) on L=19, H=4, D=64 vs CPU exact softmax
    const L: u32 = 19;
    const H: u32 = 4;
    const D: u32 = 64;
    const q_b = try eng.allocF32(L * H * D);
    defer q_b.deinit();
    const k_b = try eng.allocF32(L * H * D);
    defer k_b.deinit();
    const v_b = try eng.allocF32(L * H * D);
    defer v_b.deinit();
    const o_b = try eng.allocF32(L * H * D);
    defer o_b.deinit();
    for (q_b.slice(f32)[0 .. L * H * D]) |*x| x.* = (rng.float(f32) - 0.5) * 1.5;
    for (k_b.slice(f32)[0 .. L * H * D]) |*x| x.* = (rng.float(f32) - 0.5) * 1.5;
    for (v_b.slice(f32)[0 .. L * H * D]) |*x| x.* = (rng.float(f32) - 0.5) * 1.5;

    const cb2 = try eng.dev.commandBuffer(&eng.diag);
    const enc2 = try cb2.encoder(&eng.diag);
    eng.sdpa(&enc2, q_b, k_b, v_b, null, o_b, L, H, H, D, 0, 0);
    enc2.end();
    cb2.commit();
    try cb2.wait(&eng.diag);

    const qs = q_b.slice(f32);
    const ks = k_b.slice(f32);
    const vs = v_b.slice(f32);
    const os = o_b.slice(f32);
    const scale: f32 = 1.0 / @sqrt(@as(f32, D));
    for (0..L) |l| {
        for (0..H) |h| {
            var scores: [L]f32 = undefined;
            var max_s: f32 = -std.math.inf(f32);
            for (0..L) |k| {
                var dot: f32 = 0.0;
                for (0..D) |d| dot += qs[(l * H + h) * D + d] * ks[(k * H + h) * D + d];
                scores[k] = dot * scale;
                max_s = @max(max_s, scores[k]);
            }
            var sum_e: f32 = 0.0;
            for (&scores) |*s| {
                s.* = @exp(s.* - max_s);
                sum_e += s.*;
            }
            for (0..D) |d| {
                var acc: f32 = 0.0;
                for (0..L) |k| acc += (scores[k] / sum_e) * vs[(k * H + h) * D + d];
                try std.testing.expectApproxEqAbs(acc, os[(l * H + h) * D + d], @as(f32, if (eng.dev.isCuda()) 4e-3 else 1e-4));
            }
        }
    }

    // 3. Test LayerNorm (dim=768, affine & non-affine), RMSNorm (dim=64 eps_out=true),
    //    ModulateLN (dim=768), and large-K GEMM (M=20, K=4137, N=768) vs exact f64 CPU ref
    {
        const R: u32 = 20;
        const Dim: u32 = 768;
        const ln_x = try eng.allocF32(R * Dim);
        defer ln_x.deinit();
        const ln_w = try eng.allocF32(Dim);
        defer ln_w.deinit();
        const ln_b = try eng.allocF32(Dim);
        defer ln_b.deinit();
        const ln_y = try eng.allocF32(R * Dim);
        defer ln_y.deinit();
        for (ln_x.slice(f32)[0 .. R * Dim]) |*v| v.* = (rng.float(f32) - 0.5) * 6.0;
        for (ln_w.slice(f32)[0..Dim]) |*v| v.* = 0.5 + rng.float(f32);
        for (ln_b.slice(f32)[0..Dim]) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;

        const mod_buf = try eng.allocF32(6 * Dim);
        defer mod_buf.deinit();
        for (mod_buf.slice(f32)[0 .. 6 * Dim]) |*v| v.* = (rng.float(f32) - 0.5) * 0.4;
        const mod_y = try eng.allocF32(R * Dim);
        defer mod_y.deinit();

        const rms_x = try eng.allocF32(240 * 64);
        defer rms_x.deinit();
        const rms_w = try eng.allocF32(64);
        defer rms_w.deinit();
        const rms_y = try eng.allocF32(240 * 64);
        defer rms_y.deinit();
        for (rms_x.slice(f32)[0 .. 240 * 64]) |*v| v.* = (rng.float(f32) - 0.5) * 4.0;
        for (rms_w.slice(f32)[0..64]) |*v| v.* = 0.5 + rng.float(f32);

        const cb3 = try eng.dev.commandBuffer(&eng.diag);
        const enc3 = try cb3.encoder(&eng.diag);
        eng.layerNorm(&enc3, ln_x, ln_w, ln_b, ln_y, R, Dim, 1e-5);
        eng.modulateLN(&enc3, ln_x, mod_buf, mod_y, R, Dim, 1e-6, 0, Dim);
        eng.rmsNorm(&enc3, rms_x, rms_w, rms_y, 240, 64, 1e-8, true);
        enc3.end();
        cb3.commit();
        try cb3.wait(&eng.diag);

        const lx = ln_x.slice(f32);
        const lw = ln_w.slice(f32);
        const lb = ln_b.slice(f32);
        const ly = ln_y.slice(f32);
        const ms = mod_buf.slice(f32);
        const my = mod_y.slice(f32);
        for (0..R) |r| {
            var sum: f64 = 0;
            for (0..Dim) |c| sum += lx[r * Dim + c];
            const mean = sum / @as(f64, Dim);
            var vs2: f64 = 0;
            for (0..Dim) |c| {
                const d = lx[r * Dim + c] - mean;
                vs2 += d * d;
            }
            const inv1 = 1.0 / @sqrt(vs2 / @as(f64, Dim) + 1e-5);
            const inv2 = 1.0 / @sqrt(vs2 / @as(f64, Dim) + 1e-6);
            for (0..Dim) |c| {
                const ref_ln: f32 = @floatCast(((lx[r * Dim + c] - mean) * inv1) * lw[c] + lb[c]);
                const ref_mod: f32 = @floatCast(((lx[r * Dim + c] - mean) * inv2) * (1.0 + ms[Dim + c]) + ms[c]);
                try std.testing.expectApproxEqAbs(ref_ln, ly[r * Dim + c], 1e-5);
                try std.testing.expectApproxEqAbs(ref_mod, my[r * Dim + c], 1e-5);
            }
        }

        const rx = rms_x.slice(f32);
        const rw = rms_w.slice(f32);
        const ry = rms_y.slice(f32);
        for (0..240) |r| {
            var sq: f64 = 0;
            for (0..64) |c| sq += @as(f64, rx[r * 64 + c]) * @as(f64, rx[r * 64 + c]);
            const inv = 1.0 / (@sqrt(sq) / 8.0 + 1e-8);
            for (0..64) |c| {
                const ref_r: f32 = @floatCast(rx[r * 64 + c] * inv * rw[c]);
                try std.testing.expectApproxEqAbs(ref_r, ry[r * 64 + c], 1e-5);
            }
        }
    }

    // 4. Test block-local SDPA (L=153, H=4, D=64, n_queries=32, n_keys=128) vs CPU
    {
        const L2: u32 = 153;
        const H2: u32 = 4;
        const D2: u32 = 64;
        const q2 = try eng.allocF32(L2 * H2 * D2);
        defer q2.deinit();
        const k2 = try eng.allocF32(L2 * H2 * D2);
        defer k2.deinit();
        const v2 = try eng.allocF32(L2 * H2 * D2);
        defer v2.deinit();
        const o2 = try eng.allocF32(L2 * H2 * D2);
        defer o2.deinit();
        for (q2.slice(f32)[0 .. L2 * H2 * D2]) |*x| x.* = (rng.float(f32) - 0.5) * 1.5;
        for (k2.slice(f32)[0 .. L2 * H2 * D2]) |*x| x.* = (rng.float(f32) - 0.5) * 1.5;
        for (v2.slice(f32)[0 .. L2 * H2 * D2]) |*x| x.* = (rng.float(f32) - 0.5) * 1.5;

        const cb4 = try eng.dev.commandBuffer(&eng.diag);
        const enc4 = try cb4.encoder(&eng.diag);
        eng.sdpa(&enc4, q2, k2, v2, null, o2, L2, H2, H2, D2, 32, 128);
        enc4.end();
        cb4.commit();
        try cb4.wait(&eng.diag);

        const qs2 = q2.slice(f32);
        const ks2 = k2.slice(f32);
        const vs2 = v2.slice(f32);
        const os2 = o2.slice(f32);
        const sc2: f32 = 1.0 / @sqrt(@as(f32, D2));
        for ([_]usize{ 0, 31, 32, 64, 96, 127, 128, 152 }) |l| {
            const bstart: i32 = @intCast((l / 32) * 32);
            const klo: usize = @intCast(@max(0, bstart - 48));
            const khi: usize = @intCast(@min(@as(i32, L2), bstart + 80));
            for (0..H2) |h| {
                var scores: [153]f32 = undefined;
                var max_s: f32 = -std.math.inf(f32);
                for (klo..khi) |k| {
                    var dot: f32 = 0;
                    for (0..D2) |d| dot += qs2[(l * H2 + h) * D2 + d] * ks2[(k * H2 + h) * D2 + d];
                    scores[k] = dot * sc2;
                    max_s = @max(max_s, scores[k]);
                }
                var sum_e: f32 = 0;
                for (klo..khi) |k| {
                    scores[k] = @exp(scores[k] - max_s);
                    sum_e += scores[k];
                }
                for (0..D2) |d| {
                    var acc: f32 = 0;
                    for (klo..khi) |k| acc += (scores[k] / sum_e) * vs2[(k * H2 + h) * D2 + d];
                    try std.testing.expectApproxEqAbs(acc, os2[(l * H2 + h) * D2 + d], @as(f32, if (eng.dev.isCuda()) 4e-3 else 1e-4));
                }
            }
        }
    }

    // 5. Test new kernels: sdpaEx (seq_within, seq_causal, f32_bias), triMulContract (out & in),
    //    pairInit / pairOuterAdd / pairSymAdd, and plddtProject vs exact CPU reference
    {
        const T: u32 = 12;
        const C: u32 = 16;
        const H3: u32 = 4;
        const D3: u32 = 64;
        const q3 = try eng.allocF32(T * H3 * D3);
        defer q3.deinit();
        const k3 = try eng.allocF32(T * H3 * D3);
        defer k3.deinit();
        const v3 = try eng.allocF32(T * H3 * D3);
        defer v3.deinit();
        const o_within = try eng.allocF32(T * H3 * D3);
        defer o_within.deinit();
        const o_causal = try eng.allocF32(T * H3 * D3);
        defer o_causal.deinit();
        const o_bias = try eng.allocF32(T * H3 * D3);
        defer o_bias.deinit();
        const sids = try eng.allocU32(T);
        defer sids.deinit();
        const bias = try eng.allocF32(T * T * H3);
        defer bias.deinit();

        for (q3.slice(f32)[0 .. T * H3 * D3]) |*x| x.* = (rng.float(f32) - 0.5) * 1.2;
        for (k3.slice(f32)[0 .. T * H3 * D3]) |*x| x.* = (rng.float(f32) - 0.5) * 1.2;
        for (v3.slice(f32)[0 .. T * H3 * D3]) |*x| x.* = (rng.float(f32) - 0.5) * 1.2;
        for (bias.slice(f32)[0 .. T * T * H3]) |*x| x.* = (rng.float(f32) - 0.5) * 2.0;
        for (sids.slice(u32)[0..T], 0..) |*s, idx| s.* = @intCast(idx / 4); // 3 sequences of len 4

        const tm_a = try eng.allocF32(T * T * C);
        defer tm_a.deinit();
        const tm_b = try eng.allocF32(T * T * C);
        defer tm_b.deinit();
        const tm_out = try eng.allocF32(T * T * C);
        defer tm_out.deinit();
        const tm_in = try eng.allocF32(T * T * C);
        defer tm_in.deinit();
        for (tm_a.slice(f32)[0 .. T * T * C]) |*x| x.* = (rng.float(f32) - 0.5);
        for (tm_b.slice(f32)[0 .. T * T * C]) |*x| x.* = (rng.float(f32) - 0.5);

        const N_at: u32 = 9;
        const D_pl: u32 = 64;
        const B_pl: u32 = 10;
        const S_pl: u32 = 4;
        const pl_a = try eng.allocF32(N_at * D_pl);
        defer pl_a.deinit();
        const pl_w = try eng.allocF32(S_pl * D_pl * B_pl);
        defer pl_w.deinit();
        const pl_s = try eng.allocU32(N_at);
        defer pl_s.deinit();
        const pl_o = try eng.allocF32(N_at * B_pl);
        defer pl_o.deinit();
        for (pl_a.slice(f32)[0 .. N_at * D_pl]) |*x| x.* = (rng.float(f32) - 0.5);
        for (pl_w.slice(f32)[0 .. S_pl * D_pl * B_pl]) |*x| x.* = (rng.float(f32) - 0.5);
        for (pl_s.slice(u32)[0..N_at], 0..) |*x, idx| x.* = @intCast(idx % S_pl);

        const cb5 = try eng.dev.commandBuffer(&eng.diag);
        const enc5 = try cb5.encoder(&eng.diag);
        eng.sdpaEx(&enc5, q3, k3, v3, .seq_within, sids, o_within, T, H3, H3, D3, 0, 0);
        eng.sdpaEx(&enc5, q3, k3, v3, .seq_causal, sids, o_causal, T, H3, H3, D3, 0, 0);
        eng.sdpaEx(&enc5, q3, k3, v3, .f32_bias, bias, o_bias, T, H3, H3, D3, 0, 0);
        eng.triMulContract(&enc5, tm_a, tm_b, tm_out, T, C, true);
        eng.triMulContract(&enc5, tm_a, tm_b, tm_in, T, C, false);
        eng.plddtProject(&enc5, pl_a, pl_w, pl_s, pl_o, N_at, D_pl, B_pl, S_pl);
        enc5.end();
        cb5.commit();
        try cb5.wait(&eng.diag);

        // Verify sdpaEx modes
        const sc3: f32 = 1.0 / @sqrt(@as(f32, D3));
        const qs3 = q3.slice(f32);
        const ks3 = k3.slice(f32);
        const vs3 = v3.slice(f32);
        const bs3 = bias.slice(f32);
        const ss3 = sids.slice(u32);
        for ([_]SdpaMaskMode{ .seq_within, .seq_causal, .f32_bias }) |mode| {
            const got = switch (mode) {
                .seq_within => o_within.slice(f32),
                .seq_causal => o_causal.slice(f32),
                .f32_bias => o_bias.slice(f32),
                else => unreachable,
            };
            for (0..T) |l| {
                for (0..H3) |h| {
                    var scores: [T]f32 = undefined;
                    var valid_k: [T]bool = undefined;
                    var max_s: f32 = -std.math.inf(f32);
                    for (0..T) |k| {
                        const ok = switch (mode) {
                            .seq_within => ss3[k] == ss3[l],
                            .seq_causal => ss3[k] <= ss3[l],
                            .f32_bias => true,
                            else => unreachable,
                        };
                        valid_k[k] = ok;
                        if (!ok) continue;
                        var dot: f32 = 0;
                        for (0..D3) |d| dot += qs3[(l * H3 + h) * D3 + d] * ks3[(k * H3 + h) * D3 + d];
                        var sc = dot * sc3;
                        if (mode == .f32_bias) sc += bs3[(l * T + k) * H3 + h];
                        scores[k] = sc;
                        max_s = @max(max_s, sc);
                    }
                    var sum_e: f32 = 0;
                    for (0..T) |k| if (valid_k[k]) {
                        scores[k] = @exp(scores[k] - max_s);
                        sum_e += scores[k];
                    };
                    for (0..D3) |d| {
                        var acc: f32 = 0;
                        for (0..T) |k| if (valid_k[k]) {
                            acc += (scores[k] / sum_e) * vs3[(k * H3 + h) * D3 + d];
                        };
                        try std.testing.expectApproxEqAbs(acc, got[(l * H3 + h) * D3 + d], @as(f32, if (eng.dev.isCuda()) 4e-3 else 1e-4));
                    }
                }
            }
        }

        // Verify triMulContract (outgoing & incoming)
        const tma_s = tm_a.slice(f32);
        const tmb_s = tm_b.slice(f32);
        const os_out = tm_out.slice(f32);
        const os_in = tm_in.slice(f32);
        for (0..T) |i| {
            for (0..T) |j| {
                for (0..C) |c| {
                    var ref_out: f32 = 0;
                    var ref_in: f32 = 0;
                    for (0..T) |k| {
                        ref_out += tma_s[(i * T + k) * C + c] * tmb_s[(j * T + k) * C + c];
                        ref_in += tma_s[(k * T + i) * C + c] * tmb_s[(k * T + j) * C + c];
                    }
                    try std.testing.expectApproxEqAbs(ref_out, os_out[(i * T + j) * C + c], 1e-5);
                    try std.testing.expectApproxEqAbs(ref_in, os_in[(i * T + j) * C + c], 1e-5);
                }
            }
        }

        // Verify plddtProject
        const pas = pl_a.slice(f32);
        const pws = pl_w.slice(f32);
        const pss = pl_s.slice(u32);
        const pos = pl_o.slice(f32);
        for (0..N_at) |n| {
            const slot = pss[n];
            for (0..B_pl) |b| {
                var acc: f32 = 0;
                for (0..D_pl) |d| acc += pas[n * D_pl + d] * pws[(slot * D_pl + d) * B_pl + b];
                try std.testing.expectApproxEqAbs(acc, pos[n * B_pl + b], 1e-5);
            }
        }
    }

    // 6. Test AF3 / Boltz-2 kernels: triAttn (start & end), triMulPacked, pairSoftmaxJ + msaPairAvg,
    //    outerProductMean, swigluBoltzMul, atomWindowSdpa vs exact CPU reference
    {
        const T: u32 = 8;
        const H_tri: u32 = 4;
        const D_tri: u32 = 32;
        const C_tri: u32 = H_tri * D_tri;
        const q = try eng.allocF32(T * T * C_tri);
        defer q.deinit();
        const k = try eng.allocF32(T * T * C_tri);
        defer k.deinit();
        const v = try eng.allocF32(T * T * C_tri);
        defer v.deinit();
        const g = try eng.allocF32(T * T * C_tri);
        defer g.deinit();
        const b = try eng.allocF32(T * T * H_tri);
        defer b.deinit();
        const o_st = try eng.allocF32(T * T * C_tri);
        defer o_st.deinit();
        const o_en = try eng.allocF32(T * T * C_tri);
        defer o_en.deinit();
        for (q.slice(f32)[0 .. T * T * C_tri]) |*x| x.* = (rng.float(f32) - 0.5) * 1.2;
        for (k.slice(f32)[0 .. T * T * C_tri]) |*x| x.* = (rng.float(f32) - 0.5) * 1.2;
        for (v.slice(f32)[0 .. T * T * C_tri]) |*x| x.* = (rng.float(f32) - 0.5) * 1.2;
        for (g.slice(f32)[0 .. T * T * C_tri]) |*x| x.* = (rng.float(f32) - 0.5) * 2.0;
        for (b.slice(f32)[0 .. T * T * H_tri]) |*x| x.* = (rng.float(f32) - 0.5) * 1.5;

        const S_msa: u32 = 3;
        const C_opm: u32 = 8;
        const opm_a = try eng.allocF32(S_msa * T * C_opm);
        defer opm_a.deinit();
        const opm_b = try eng.allocF32(S_msa * T * C_opm);
        defer opm_b.deinit();
        const opm_m = try eng.allocF32(S_msa * T);
        defer opm_m.deinit();
        const opm_o = try eng.allocF32(T * T * C_opm * C_opm);
        defer opm_o.deinit();
        for (opm_a.slice(f32)[0 .. S_msa * T * C_opm]) |*x| x.* = (rng.float(f32) - 0.5);
        for (opm_b.slice(f32)[0 .. S_msa * T * C_opm]) |*x| x.* = (rng.float(f32) - 0.5);
        for (opm_m.slice(f32)[0 .. S_msa * T], 0..) |*x, idx| x.* = if (idx % 5 == 0) 0.0 else 1.0;

        const H_pwa: u32 = 4;
        const D_pwa: u32 = 16;
        const pwa_v = try eng.allocF32(S_msa * T * H_pwa * D_pwa);
        defer pwa_v.deinit();
        const pwa_g = try eng.allocF32(S_msa * T * H_pwa * D_pwa);
        defer pwa_g.deinit();
        const pwa_w = try eng.allocF32(T * T * H_pwa);
        defer pwa_w.deinit();
        const pwa_o = try eng.allocF32(S_msa * T * H_pwa * D_pwa);
        defer pwa_o.deinit();
        for (pwa_v.slice(f32)[0 .. S_msa * T * H_pwa * D_pwa]) |*x| x.* = (rng.float(f32) - 0.5);
        for (pwa_g.slice(f32)[0 .. S_msa * T * H_pwa * D_pwa]) |*x| x.* = (rng.float(f32) - 0.5) * 2.0;
        var pwa_b_orig: [T * T * H_pwa]f32 = undefined;
        for (pwa_w.slice(f32)[0 .. T * T * H_pwa], 0..) |*x, idx| {
            x.* = (rng.float(f32) - 0.5) * 2.0;
            pwa_b_orig[idx] = x.*;
        }

        const N_pad: u32 = 96; // 3 windows of 32
        const N_real: u32 = 85;
        const H_at: u32 = 4;
        const D_at: u32 = 32;
        const aq = try eng.allocF32(N_pad * H_at * D_at);
        defer aq.deinit();
        const ak = try eng.allocF32(N_pad * H_at * D_at);
        defer ak.deinit();
        const av = try eng.allocF32(N_pad * H_at * D_at);
        defer av.deinit();
        const ag = try eng.allocF32(N_pad * H_at * D_at);
        defer ag.deinit();
        const abias = try eng.allocF32(N_pad * 128 * 12); // 3 layers * 4 heads
        defer abias.deinit();
        const amask = try eng.allocF32(N_pad);
        defer amask.deinit();
        const ao = try eng.allocF32(N_pad * H_at * D_at);
        defer ao.deinit();
        for (aq.slice(f32)[0 .. N_pad * H_at * D_at]) |*x| x.* = (rng.float(f32) - 0.5);
        for (ak.slice(f32)[0 .. N_pad * H_at * D_at]) |*x| x.* = (rng.float(f32) - 0.5);
        for (av.slice(f32)[0 .. N_pad * H_at * D_at]) |*x| x.* = (rng.float(f32) - 0.5);
        for (ag.slice(f32)[0 .. N_pad * H_at * D_at]) |*x| x.* = (rng.float(f32) - 0.5);
        for (abias.slice(f32)[0 .. N_pad * 128 * 12]) |*x| x.* = (rng.float(f32) - 0.5);
        for (amask.slice(f32)[0..N_pad], 0..) |*x, idx| x.* = if (idx < N_real) 1.0 else 0.0;

        const cb6 = try eng.dev.commandBuffer(&eng.diag);
        const enc6 = try cb6.encoder(&eng.diag);
        eng.triAttn(&enc6, q, k, v, g, b, o_st, T, H_tri, D_tri, true);
        eng.triAttn(&enc6, q, k, v, g, b, o_en, T, H_tri, D_tri, false);
        eng.outerProductMean(&enc6, opm_a, opm_b, opm_m, opm_o, S_msa, T, C_opm);
        eng.pairSoftmaxJ(&enc6, pwa_w, T, H_pwa);
        eng.msaPairAvg(&enc6, pwa_v, pwa_g, pwa_w, pwa_o, S_msa, T, H_pwa, D_pwa);
        eng.atomWindowSdpa(&enc6, aq, ak, av, ag, abias, amask, ao, N_pad, H_at, D_at, 12, 4);
        enc6.end();
        cb6.commit();
        try cb6.wait(&eng.diag);

        // Verify triAttn (starting & ending)
        const qts = q.slice(f32);
        const kts = k.slice(f32);
        const vts = v.slice(f32);
        const gts = g.slice(f32);
        const bts = b.slice(f32);
        const ost = o_st.slice(f32);
        const oen = o_en.slice(f32);
        const sc_t: f32 = 1.0 / @sqrt(@as(f32, D_tri));
        for ([_]bool{ true, false }) |starting| {
            const got = if (starting) ost else oen;
            for (0..T) |i| {
                for (0..T) |j| {
                    for (0..H_tri) |h| {
                        var scores: [T]f32 = undefined;
                        var mx: f32 = -std.math.inf(f32);
                        const qb = (i * T + j) * C_tri + h * D_tri;
                        for (0..T) |kk| {
                            const kvb = if (starting) ((i * T + kk) * C_tri + h * D_tri) else ((kk * T + j) * C_tri + h * D_tri);
                            const bi = if (starting) ((j * T + kk) * H_tri + h) else ((kk * T + i) * H_tri + h);
                            var dot: f32 = 0;
                            for (0..D_tri) |d| dot += qts[qb + d] * kts[kvb + d];
                            scores[kk] = dot * sc_t + bts[bi];
                            mx = @max(mx, scores[kk]);
                        }
                        var se: f32 = 0;
                        for (0..T) |kk| {
                            scores[kk] = @exp(scores[kk] - mx);
                            se += scores[kk];
                        }
                        for (0..D_tri) |d| {
                            var acc: f32 = 0;
                            for (0..T) |kk| {
                                const kvb = if (starting) ((i * T + kk) * C_tri + h * D_tri) else ((kk * T + j) * C_tri + h * D_tri);
                                acc += (scores[kk] / se) * vts[kvb + d];
                            }
                            const gv = 1.0 / (1.0 + @exp(-gts[qb + d]));
                            try std.testing.expectApproxEqAbs(gv * acc, got[qb + d], @as(f32, if (eng.dev.isCuda()) 4e-3 else 1e-4));
                        }
                    }
                }
            }
        }

        // Verify outerProductMean
        const oas = opm_a.slice(f32);
        const obs = opm_b.slice(f32);
        const oms = opm_m.slice(f32);
        const oos = opm_o.slice(f32);
        for (0..T) |i| {
            for (0..T) |j| {
                for (0..C_opm) |c| {
                    for (0..C_opm) |d| {
                        var num: f32 = 0;
                        var den: f32 = 0;
                        for (0..S_msa) |s| {
                            const mi = oms[s * T + i];
                            const mj = oms[s * T + j];
                            num += (oas[(s * T + i) * C_opm + c] * mi) * (obs[(s * T + j) * C_opm + d] * mj);
                            den += mi * mj;
                        }
                        const ref = num / @max(den, 1.0);
                        try std.testing.expectApproxEqAbs(ref, oos[(i * T + j) * (C_opm * C_opm) + c * C_opm + d], 1e-5);
                    }
                }
            }
        }

        // Verify pairSoftmaxJ + msaPairAvg
        const pvs = pwa_v.slice(f32);
        const pgs = pwa_g.slice(f32);
        const pos_p = pwa_o.slice(f32);
        for (0..T) |i| {
            for (0..H_pwa) |h| {
                var w_row: [T]f32 = undefined;
                var mx: f32 = -std.math.inf(f32);
                for (0..T) |j| mx = @max(mx, pwa_b_orig[(i * T + j) * H_pwa + h]);
                var se: f32 = 0;
                for (0..T) |j| {
                    w_row[j] = @exp(pwa_b_orig[(i * T + j) * H_pwa + h] - mx);
                    se += w_row[j];
                }
                for (0..S_msa) |s| {
                    for (0..D_pwa) |d| {
                        var acc: f32 = 0;
                        for (0..T) |j| acc += (w_row[j] / se) * pvs[((s * T + j) * H_pwa + h) * D_pwa + d];
                        const idx = ((s * T + i) * H_pwa + h) * D_pwa + d;
                        const gv = 1.0 / (1.0 + @exp(-pgs[idx]));
                        try std.testing.expectApproxEqAbs(gv * acc, pos_p[idx], @as(f32, if (eng.dev.isCuda()) 4e-3 else 1e-4));
                    }
                }
            }
        }

        // Verify atomWindowSdpa on boundary & padded queries
        const aqs = aq.slice(f32);
        const aks = ak.slice(f32);
        const avs = av.slice(f32);
        const ags = ag.slice(f32);
        const abss = abias.slice(f32);
        const ams = amask.slice(f32);
        const aos = ao.slice(f32);
        const sc_a: f32 = 1.0 / @sqrt(@as(f32, D_at));
        for ([_]usize{ 0, 31, 32, 63, 64, 84, 90 }) |qi| {
            const k0: i32 = @as(i32, @intCast(qi / 32)) * 32 - 48;
            for (0..H_at) |h| {
                var scores: [128]f32 = undefined;
                var valid: [128]bool = undefined;
                var mx: f32 = -std.math.inf(f32);
                const qb = (qi * H_at + h) * D_at;
                for (0..128) |t| {
                    const ki = k0 + @as(i32, @intCast(t));
                    const ok = (ki >= 0 and ki < @as(i32, N_pad) and ams[@intCast(ki)] > 0.5);
                    valid[t] = ok;
                    if (!ok) continue;
                    const kvb = (@as(usize, @intCast(ki)) * H_at + h) * D_at;
                    var dot: f32 = 0;
                    for (0..D_at) |d| dot += aqs[qb + d] * aks[kvb + d];
                    scores[t] = dot * sc_a + abss[(qi * 128 + t) * 12 + 4 + h];
                    mx = @max(mx, scores[t]);
                }
                var se: f32 = 0;
                for (0..128) |t| if (valid[t]) {
                    scores[t] = @exp(scores[t] - mx);
                    se += scores[t];
                };
                for (0..D_at) |d| {
                    var acc: f32 = 0;
                    for (0..128) |t| if (valid[t]) {
                        const kvb = (@as(usize, @intCast(k0 + @as(i32, @intCast(t)))) * H_at + h) * D_at;
                        acc += (scores[t] / se) * avs[kvb + d];
                    };
                    const gv = 1.0 / (1.0 + @exp(-ags[qb + d]));
                    try std.testing.expectApproxEqAbs(gv * acc, aos[qb + d], @as(f32, if (eng.dev.isCuda()) 4e-3 else 1e-4));
                }
            }
        }
    }

    // 7. Test tiled & MMA fast paths on non-tile-multiple dimensions:
    //    triMulPacked (out & in), outerProductMean (C=32 MMA), af2OpmRaw (C=32 MMA),
    //    chaiOpm8Head (8-head MMA), af2MsaRowAttn, af2MsaColAttn, sdpaPairBiasGated.
    {
        const T_m: u32 = 19;
        const C_m: u32 = 21;
        const ab_buf = try eng.allocF32(T_m * T_m * 2 * C_m);
        defer ab_buf.deinit();
        const o_pout = try eng.allocF32(T_m * T_m * C_m);
        defer o_pout.deinit();
        const o_pin = try eng.allocF32(T_m * T_m * C_m);
        defer o_pin.deinit();
        for (ab_buf.slice(f32)[0 .. T_m * T_m * 2 * C_m]) |*x| x.* = (rng.float(f32) - 0.5);

        const S_opm: u32 = 21;
        const T_opm: u32 = 7;
        const C_32: u32 = 32;
        const oa32 = try eng.allocF32(S_opm * T_opm * C_32);
        defer oa32.deinit();
        const ob32 = try eng.allocF32(S_opm * T_opm * C_32);
        defer ob32.deinit();
        const om32 = try eng.allocF32(S_opm * T_opm);
        defer om32.deinit();
        const oo32 = try eng.allocF32(T_opm * T_opm * C_32 * C_32);
        defer oo32.deinit();
        const af_oo = try eng.allocF32(T_opm * T_opm * C_32 * C_32);
        defer af_oo.deinit();
        const af_nm = try eng.allocF32(T_opm * T_opm);
        defer af_nm.deinit();
        for (oa32.slice(f32)[0 .. S_opm * T_opm * C_32]) |*x| x.* = (rng.float(f32) - 0.5);
        for (ob32.slice(f32)[0 .. S_opm * T_opm * C_32]) |*x| x.* = (rng.float(f32) - 0.5);
        for (om32.slice(f32)[0 .. S_opm * T_opm], 0..) |*x, idx| x.* = if (idx % 4 == 0) 0.0 else 1.0;

        const ca64 = try eng.allocF32(S_opm * T_opm * 64);
        defer ca64.deinit();
        const cb64 = try eng.allocF32(S_opm * T_opm * 64);
        defer cb64.deinit();
        const co512 = try eng.allocF32(T_opm * T_opm * 512);
        defer co512.deinit();
        for (ca64.slice(f32)[0 .. S_opm * T_opm * 64]) |*x| x.* = (rng.float(f32) - 0.5);
        for (cb64.slice(f32)[0 .. S_opm * T_opm * 64]) |*x| x.* = (rng.float(f32) - 0.5);

        const S_a: u32 = 19;
        const L_a: u32 = 11;
        const H_a: u32 = 2;
        const D_a: u32 = 32;
        const aq_m = try eng.allocF32(S_a * L_a * H_a * D_a);
        defer aq_m.deinit();
        const ak_m = try eng.allocF32(S_a * L_a * H_a * D_a);
        defer ak_m.deinit();
        const av_m = try eng.allocF32(S_a * L_a * H_a * D_a);
        defer av_m.deinit();
        const ag_m = try eng.allocF32(S_a * L_a * H_a * D_a);
        defer ag_m.deinit();
        const ab_m = try eng.allocF32(L_a * L_a * H_a);
        defer ab_m.deinit();
        const am_m = try eng.allocF32(S_a * L_a);
        defer am_m.deinit();
        const ao_row = try eng.allocF32(S_a * L_a * H_a * D_a);
        defer ao_row.deinit();
        const ao_col = try eng.allocF32(S_a * L_a * H_a * D_a);
        defer ao_col.deinit();
        for (aq_m.slice(f32)[0 .. S_a * L_a * H_a * D_a]) |*x| x.* = (rng.float(f32) - 0.5);
        for (ak_m.slice(f32)[0 .. S_a * L_a * H_a * D_a]) |*x| x.* = (rng.float(f32) - 0.5);
        for (av_m.slice(f32)[0 .. S_a * L_a * H_a * D_a]) |*x| x.* = (rng.float(f32) - 0.5);
        for (ag_m.slice(f32)[0 .. S_a * L_a * H_a * D_a]) |*x| x.* = (rng.float(f32) - 0.5);
        for (ab_m.slice(f32)[0 .. L_a * L_a * H_a]) |*x| x.* = (rng.float(f32) - 0.5);
        for (am_m.slice(f32)[0 .. S_a * L_a], 0..) |*x, idx| x.* = if (idx % 7 == 0) 0.0 else 1.0;

        const cb7 = try eng.dev.commandBuffer(&eng.diag);
        const enc7 = try cb7.encoder(&eng.diag);
        eng.triMulPacked(&enc7, ab_buf, o_pout, T_m, C_m, true);
        eng.triMulPacked(&enc7, ab_buf, o_pin, T_m, C_m, false);
        eng.outerProductMean(&enc7, oa32, ob32, om32, oo32, S_opm, T_opm, C_32);
        eng.af2OpmRaw(&enc7, oa32, ob32, om32, af_oo, af_nm, S_opm, T_opm, C_32);
        eng.chaiOpm8Head(&enc7, ca64, cb64, co512, S_opm, T_opm);
        eng.af2MsaRowAttn(&enc7, aq_m, ak_m, av_m, ag_m, ab_m, am_m, ao_row, S_a, L_a, H_a, D_a);
        eng.af2MsaColAttn(&enc7, aq_m, ak_m, av_m, ag_m, am_m, ao_col, S_a, L_a, H_a, D_a);
        enc7.end();
        cb7.commit();
        try cb7.wait(&eng.diag);

        // Verify triMulPacked
        const abs = ab_buf.slice(f32);
        const pouts = o_pout.slice(f32);
        const pins = o_pin.slice(f32);
        for (0..T_m) |i| {
            for (0..T_m) |j| {
                for (0..C_m) |c| {
                    var ro: f32 = 0;
                    var ri: f32 = 0;
                    for (0..T_m) |k| {
                        ro += abs[(i * T_m + k) * (2 * C_m) + c] * abs[(j * T_m + k) * (2 * C_m) + C_m + c];
                        ri += abs[(k * T_m + i) * (2 * C_m) + c] * abs[(k * T_m + j) * (2 * C_m) + C_m + c];
                    }
                    try std.testing.expectApproxEqAbs(ro, pouts[(i * T_m + j) * C_m + c], 1e-5);
                    try std.testing.expectApproxEqAbs(ri, pins[(i * T_m + j) * C_m + c], 1e-5);
                }
            }
        }

        // Verify C=32 MMA outerProductMean & af2OpmRaw
        const oa32s = oa32.slice(f32);
        const ob32s = ob32.slice(f32);
        const om32s = om32.slice(f32);
        const oo32s = oo32.slice(f32);
        const afoos = af_oo.slice(f32);
        const afnms = af_nm.slice(f32);
        for (0..T_opm) |i| {
            for (0..T_opm) |j| {
                var den: f32 = 0;
                for (0..S_opm) |s| den += om32s[s * T_opm + i] * om32s[s * T_opm + j];
                try std.testing.expectApproxEqAbs(den + 1e-3, afnms[i * T_opm + j], 1e-5);
                for (0..C_32) |c| {
                    for (0..C_32) |d| {
                        var num: f32 = 0;
                        for (0..S_opm) |s| {
                            num += (oa32s[(s * T_opm + i) * C_32 + c] * om32s[s * T_opm + i]) *
                                (ob32s[(s * T_opm + j) * C_32 + d] * om32s[s * T_opm + j]);
                        }
                        try std.testing.expectApproxEqAbs(num / @max(den, 1.0), oo32s[(i * T_opm + j) * 1024 + c * 32 + d], 1e-5);
                        try std.testing.expectApproxEqAbs(num, afoos[(i * T_opm + j) * 1024 + c * 32 + d], 1e-5);
                    }
                }
            }
        }

        // Verify chaiOpm8Head MMA
        const ca64s = ca64.slice(f32);
        const cb64s = cb64.slice(f32);
        const co512s = co512.slice(f32);
        for (0..T_opm) |i| {
            for (0..T_opm) |j| {
                for (0..8) |h| {
                    for (0..8) |a| {
                        for (0..8) |b| {
                            var acc: f32 = 0;
                            for (0..S_opm) |s| {
                                acc += ca64s[(s * T_opm + i) * 64 + h * 8 + a] * cb64s[(s * T_opm + j) * 64 + h * 8 + b];
                            }
                            try std.testing.expectApproxEqAbs(acc, co512s[(i * T_opm + j) * 512 + h * 64 + a * 8 + b], 1e-5);
                        }
                    }
                }
            }
        }

        // Verify af2MsaRowAttn & af2MsaColAttn
        const qms = aq_m.slice(f32);
        const kms = ak_m.slice(f32);
        const vms = av_m.slice(f32);
        const gms = ag_m.slice(f32);
        const bms = ab_m.slice(f32);
        const mms = am_m.slice(f32);
        const orows = ao_row.slice(f32);
        const ocols = ao_col.slice(f32);
        const sc_m: f32 = 1.0 / @sqrt(@as(f32, D_a));
        for ([_]usize{ 0, 5, 18 }) |s| {
            for ([_]usize{ 0, 7, 10 }) |i| {
                for (0..H_a) |h| {
                    const qb = ((s * L_a + i) * H_a + h) * D_a;
                    // Row attn
                    var rsc: [L_a]f32 = undefined;
                    var rmx: f32 = -std.math.inf(f32);
                    for (0..L_a) |k| {
                        const kvb = ((s * L_a + k) * H_a + h) * D_a;
                        var dot: f32 = 0;
                        for (0..D_a) |d| dot += qms[qb + d] * kms[kvb + d];
                        rsc[k] = dot * sc_m + bms[(i * L_a + k) * H_a + h] + (1.0 - mms[s * L_a + k]) * (-1e9);
                        rmx = @max(rmx, rsc[k]);
                    }
                    var rse: f32 = 0;
                    for (0..L_a) |k| {
                        rsc[k] = @exp(rsc[k] - rmx);
                        rse += rsc[k];
                    }
                    for (0..D_a) |d| {
                        var acc: f32 = 0;
                        for (0..L_a) |k| acc += (rsc[k] / rse) * vms[((s * L_a + k) * H_a + h) * D_a + d];
                        const gv = 1.0 / (1.0 + @exp(-gms[qb + d]));
                        try std.testing.expectApproxEqAbs(gv * acc, orows[qb + d], @as(f32, if (eng.dev.isCuda()) 4e-3 else 1e-4));
                    }
                    // Col attn
                    var csc: [S_a]f32 = undefined;
                    var cmx: f32 = -std.math.inf(f32);
                    for (0..S_a) |k| {
                        const kvb = ((k * L_a + i) * H_a + h) * D_a;
                        var dot: f32 = 0;
                        for (0..D_a) |d| dot += qms[qb + d] * kms[kvb + d];
                        csc[k] = dot * sc_m + (1.0 - mms[k * L_a + i]) * (-1e9);
                        cmx = @max(cmx, csc[k]);
                    }
                    var cse: f32 = 0;
                    for (0..S_a) |k| {
                        csc[k] = @exp(csc[k] - cmx);
                        cse += csc[k];
                    }
                    for (0..D_a) |d| {
                        var acc: f32 = 0;
                        for (0..S_a) |k| acc += (csc[k] / cse) * vms[((k * L_a + i) * H_a + h) * D_a + d];
                        const gv = 1.0 / (1.0 + @exp(-gms[qb + d]));
                        try std.testing.expectApproxEqAbs(gv * acc, ocols[qb + d], @as(f32, if (eng.dev.isCuda()) 4e-3 else 1e-4));
                    }
                }
            }
        }

        // Verify D=64 triAttn (Chai-1 FlashAttn-2 MMA path) & D=48 sdpaPairBiasGated (Diffusion Token Transformer)
        const T_64: u32 = 9;
        const H_64: u32 = 2;
        const D_64: u32 = 64;
        const q64 = try eng.allocF32(T_64 * T_64 * H_64 * D_64);
        defer q64.deinit();
        const k64 = try eng.allocF32(T_64 * T_64 * H_64 * D_64);
        defer k64.deinit();
        const v64 = try eng.allocF32(T_64 * T_64 * H_64 * D_64);
        defer v64.deinit();
        const g64 = try eng.allocF32(T_64 * T_64 * H_64 * D_64);
        defer g64.deinit();
        const b64 = try eng.allocF32(T_64 * T_64 * H_64);
        defer b64.deinit();
        const o64_s = try eng.allocF32(T_64 * T_64 * H_64 * D_64);
        defer o64_s.deinit();
        const o64_e = try eng.allocF32(T_64 * T_64 * H_64 * D_64);
        defer o64_e.deinit();
        for (q64.slice(f32)[0 .. T_64 * T_64 * H_64 * D_64]) |*x| x.* = (rng.float(f32) - 0.5);
        for (k64.slice(f32)[0 .. T_64 * T_64 * H_64 * D_64]) |*x| x.* = (rng.float(f32) - 0.5);
        for (v64.slice(f32)[0 .. T_64 * T_64 * H_64 * D_64]) |*x| x.* = (rng.float(f32) - 0.5);
        for (g64.slice(f32)[0 .. T_64 * T_64 * H_64 * D_64]) |*x| x.* = (rng.float(f32) - 0.5);
        for (b64.slice(f32)[0 .. T_64 * T_64 * H_64]) |*x| x.* = (rng.float(f32) - 0.5);

        const T_48: u32 = 35;
        const H_48: u32 = 2;
        const D_48: u32 = 48;
        const q48 = try eng.allocF32(T_48 * H_48 * D_48);
        defer q48.deinit();
        const k48 = try eng.allocF32(T_48 * H_48 * D_48);
        defer k48.deinit();
        const v48 = try eng.allocF32(T_48 * H_48 * D_48);
        defer v48.deinit();
        const g48 = try eng.allocF32(T_48 * H_48 * D_48);
        defer g48.deinit();
        const b48 = try eng.allocF32(T_48 * T_48 * H_48);
        defer b48.deinit();
        const o48 = try eng.allocF32(T_48 * H_48 * D_48);
        defer o48.deinit();
        for (q48.slice(f32)[0 .. T_48 * H_48 * D_48]) |*x| x.* = (rng.float(f32) - 0.5);
        for (k48.slice(f32)[0 .. T_48 * H_48 * D_48]) |*x| x.* = (rng.float(f32) - 0.5);
        for (v48.slice(f32)[0 .. T_48 * H_48 * D_48]) |*x| x.* = (rng.float(f32) - 0.5);
        for (g48.slice(f32)[0 .. T_48 * H_48 * D_48]) |*x| x.* = (rng.float(f32) - 0.5);
        for (b48.slice(f32)[0 .. T_48 * T_48 * H_48]) |*x| x.* = (rng.float(f32) - 0.5);

        const cb8 = try eng.dev.commandBuffer(&eng.diag);
        const enc8 = try cb8.encoder(&eng.diag);
        eng.triAttn(&enc8, q64, k64, v64, g64, b64, o64_s, T_64, H_64, D_64, true);
        eng.triAttn(&enc8, q64, k64, v64, g64, b64, o64_e, T_64, H_64, D_64, false);
        eng.sdpaPairBiasGated(&enc8, q48, k48, v48, g48, b48, o48, T_48, H_48, D_48, H_48, 0);
        enc8.end();
        cb8.commit();
        try cb8.wait(&eng.diag);

        const q64s = q64.slice(f32);
        const k64s = k64.slice(f32);
        const v64s = v64.slice(f32);
        const g64s = g64.slice(f32);
        const b64s = b64.slice(f32);
        const sc64: f32 = 1.0 / @sqrt(@as(f32, D_64));
        for ([_]bool{ true, false }) |st_flag| {
            const got = if (st_flag) o64_s.slice(f32) else o64_e.slice(f32);
            for ([_]usize{ 0, 4, 8 }) |i| {
                for ([_]usize{ 0, 5, 8 }) |j| {
                    for (0..H_64) |h| {
                        var scs: [T_64]f32 = undefined;
                        var mx: f32 = -std.math.inf(f32);
                        const qb = (i * T_64 + j) * (H_64 * D_64) + h * D_64;
                        for (0..T_64) |kk| {
                            const kvb = if (st_flag) ((i * T_64 + kk) * (H_64 * D_64) + h * D_64) else ((kk * T_64 + j) * (H_64 * D_64) + h * D_64);
                            const bi = if (st_flag) ((j * T_64 + kk) * H_64 + h) else ((kk * T_64 + i) * H_64 + h);
                            var dot: f32 = 0;
                            for (0..D_64) |d| dot += q64s[qb + d] * k64s[kvb + d];
                            scs[kk] = dot * sc64 + b64s[bi];
                            mx = @max(mx, scs[kk]);
                        }
                        var se: f32 = 0;
                        for (0..T_64) |kk| {
                            scs[kk] = @exp(scs[kk] - mx);
                            se += scs[kk];
                        }
                        for (0..D_64) |d| {
                            var acc: f32 = 0;
                            for (0..T_64) |kk| {
                                const kvb = if (st_flag) ((i * T_64 + kk) * (H_64 * D_64) + h * D_64) else ((kk * T_64 + j) * (H_64 * D_64) + h * D_64);
                                acc += (scs[kk] / se) * v64s[kvb + d];
                            }
                            const gv = 1.0 / (1.0 + @exp(-g64s[qb + d]));
                            try std.testing.expectApproxEqAbs(gv * acc, got[qb + d], @as(f32, if (eng.dev.isCuda()) 4e-3 else 1e-4));
                        }
                    }
                }
            }
        }

        const q48s = q48.slice(f32);
        const k48s = k48.slice(f32);
        const v48s = v48.slice(f32);
        const g48s = g48.slice(f32);
        const b48s = b48.slice(f32);
        const o48s = o48.slice(f32);
        const sc48: f32 = 1.0 / @sqrt(@as(f32, D_48));
        for ([_]usize{ 0, 17, 31, 34 }) |i| {
            for (0..H_48) |h| {
                var scs: [T_48]f32 = undefined;
                var mx: f32 = -std.math.inf(f32);
                const qb = (i * H_48 + h) * D_48;
                for (0..T_48) |kk| {
                    const kvb = (kk * H_48 + h) * D_48;
                    var dot: f32 = 0;
                    for (0..D_48) |d| dot += q48s[qb + d] * k48s[kvb + d];
                    scs[kk] = dot * sc48 + b48s[(i * T_48 + kk) * H_48 + h];
                    mx = @max(mx, scs[kk]);
                }
                var se: f32 = 0;
                for (0..T_48) |kk| {
                    scs[kk] = @exp(scs[kk] - mx);
                    se += scs[kk];
                }
                for (0..D_48) |d| {
                    var acc: f32 = 0;
                    for (0..T_48) |kk| acc += (scs[kk] / se) * v48s[(kk * H_48 + h) * D_48 + d];
                    const gv = 1.0 / (1.0 + @exp(-g48s[qb + d]));
                    try std.testing.expectApproxEqAbs(gv * acc, o48s[qb + d], @as(f32, if (eng.dev.isCuda()) 4e-3 else 1e-4));
                }
            }
        }
    }
}

test "Metal GPU full kernel suite matches exact reference" {
    var eng = Engine.initWithOptions(.metal, 0) catch |err| {
        if (err == error.MetalUnavailable) return error.SkipZigTest;
        return err;
    };
    defer eng.deinit();
    try runKernelParitySuite(&eng);
}

test "Pure-Zig SIMD CPU full kernel suite matches exact reference" {
    var eng = try Engine.initWithOptions(.cpu, 4);
    defer eng.deinit();
    try runKernelParitySuite(&eng);
}

fn runQuantGemmSuite(eng: *Engine) !void {
    const allocator = std.testing.allocator;

    // Test both small-M (16x32 tile, M=19) and large-M (64x64 tile, M=133) with non-multiple N=131, K=96
    const shapes = [_][3]u32{
        .{ 19, 131, 96 }, // small tile + partial boundary
        .{ 133, 131, 96 }, // 64x64 tile + partial boundary
    };

    var prng = std.Random.DefaultPrng.init(0x9876_5432);
    const rng = prng.random();

    for (shapes) |sh| {
        const M = sh[0];
        const N = sh[1];
        const K = sh[2];

        const x_buf = try eng.allocF32(M * K);
        defer x_buf.deinit();
        const w_raw = try allocator.alloc(f32, N * K);
        defer allocator.free(w_raw);
        const b_raw = try allocator.alloc(f32, N);
        defer allocator.free(b_raw);
        const y_f32 = try eng.allocF32(M * N);
        defer y_f32.deinit();
        const y_q8 = try eng.allocF32(M * N);
        defer y_q8.deinit();
        const y_q8_pc = try eng.allocF32(M * N);
        defer y_q8_pc.deinit();
        const y_q4 = try eng.allocF32(M * N);
        defer y_q4.deinit();

        for (x_buf.slice(f32)[0 .. M * K]) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
        for (w_raw) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;
        for (b_raw) |*v| v.* = (rng.float(f32) - 0.5) * 0.2;

        // Pre-fill outputs to verify accumulate=true as well
        for (y_f32.slice(f32)[0 .. M * N], y_q8.slice(f32)[0 .. M * N], y_q8_pc.slice(f32)[0 .. M * N], y_q4.slice(f32)[0 .. M * N]) |*a, *b, *c, *d| {
            const init_v = (rng.float(f32) - 0.5) * 0.1;
            a.* = init_v;
            b.* = init_v;
            c.* = init_v;
            d.* = init_v;
        }

        eng.quant_mode = .none;
        const lin_f32 = try eng.createLinearFromF32(w_raw, N, K, b_raw, false);
        defer lin_f32.deinit();

        eng.quant_mode = .q8;
        const lin_q8 = try eng.createLinearFromF32(w_raw, N, K, b_raw, true);
        defer lin_q8.deinit();
        try std.testing.expectEqual(WeightKind.q8, lin_q8.w.kind);

        eng.quant_mode = .q4;
        const lin_q4 = try eng.createLinearFromF32(w_raw, N, K, b_raw, true);
        defer lin_q4.deinit();
        try std.testing.expectEqual(WeightKind.q4, lin_q4.w.kind);

        // Also build per-channel INT8 (colabfold-metal style, n_groups = 1)
        const q_pc_buf = try eng.allocU8(N * K);
        defer q_pc_buf.deinit();
        const sc_pc_buf = try eng.allocF32(N);
        defer sc_pc_buf.deinit();
        const q_pc = q_pc_buf.slice(i8);
        const sc_pc = sc_pc_buf.slice(f32);
        for (0..N) |r| {
            var amax: f32 = 0.0;
            for (0..K) |k| amax = @max(amax, @abs(w_raw[r * K + k]));
            const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
            const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
            sc_pc[r] = sc;
            for (0..K) |k| q_pc[r * K + k] = @intFromFloat(std.math.clamp(@round(w_raw[r * K + k] * inv), -127.0, 127.0));
        }
        const w_q8_pc: WeightBuf = .{ .buf = q_pc_buf, .scales = sc_pc_buf, .kind = .q8, .n_groups = 1 };

        const cb = try eng.dev.commandBuffer(&eng.diag);
        const enc = try cb.encoder(&eng.diag);
        eng.gemmNT(&enc, x_buf, lin_f32.w, lin_f32.b, y_f32, M, N, K, true);
        eng.gemmNT(&enc, x_buf, lin_q8.w, lin_q8.b, y_q8, M, N, K, true);
        eng.gemmNT(&enc, x_buf, w_q8_pc, lin_f32.b, y_q8_pc, M, N, K, true);
        eng.gemmNT(&enc, x_buf, lin_q4.w, lin_q4.b, y_q4, M, N, K, true);
        enc.end();
        cb.commit();
        try cb.wait(&eng.diag);

        const rf = y_f32.slice(f32)[0 .. M * N];
        const rq8 = y_q8.slice(f32)[0 .. M * N];
        const rq8pc = y_q8_pc.slice(f32)[0 .. M * N];
        const rq4 = y_q4.slice(f32)[0 .. M * N];

        // Also compute exact CPU reference using dequantized Q4 weights (proves zero unpacking bugs)
        const q4_bytes = lin_q4.w.buf.slice(u8);
        const q4_sc = lin_q4.w.scales.?.slice(f16);
        const n_groups: usize = K / 32;
        const w_q4_deq = try allocator.alloc(f32, N * K);
        defer allocator.free(w_q4_deq);
        for (0..N) |r| {
            for (0..K) |k| {
                const g = k / 32;
                const sc: f32 = @floatCast(q4_sc[(r * n_groups + g) * 2 + 0]);
                const bz: f32 = @floatCast(q4_sc[(r * n_groups + g) * 2 + 1]);
                const byte = q4_bytes[(r * K + k) >> 1];
                const nib: u8 = if ((k & 1) == 0) (byte & 0x0F) else (byte >> 4);
                w_q4_deq[r * K + k] = @as(f32, @floatFromInt(nib)) * sc + bz;
            }
        }
        const lin_q4_deq = blk: {
            eng.quant_mode = .none;
            break :blk try eng.createLinearFromF32(w_q4_deq, N, K, b_raw, false);
        };
        defer lin_q4_deq.deinit();
        const y_q4_ref = try eng.allocF32(M * N);
        defer y_q4_ref.deinit();
        // Recover initial pre-fill value: rf - (X @ W_f32 + b) is not needed, just run fresh accumulate=false
        const y_q4_fresh = try eng.allocF32(M * N);
        defer y_q4_fresh.deinit();
        {
            const cb2 = try eng.dev.commandBuffer(&eng.diag);
            const enc2 = try cb2.encoder(&eng.diag);
            eng.gemmNT(&enc2, x_buf, lin_q4_deq.w, lin_q4_deq.b, y_q4_ref, M, N, K, false);
            eng.gemmNT(&enc2, x_buf, lin_q4.w, lin_q4.b, y_q4_fresh, M, N, K, false);
            enc2.end();
            cb2.commit();
            try cb2.wait(&eng.diag);
        }

        var norm_ref: f64 = 0.0;
        var err_q8: f64 = 0.0;
        var err_q8pc: f64 = 0.0;
        var err_q4: f64 = 0.0;
        var err_q4_exact: f64 = 0.0;
        var norm_q4_ref: f64 = 0.0;
        const rq4_ref = y_q4_ref.slice(f32)[0 .. M * N];
        const rq4_fresh = y_q4_fresh.slice(f32)[0 .. M * N];
        for (rf, rq8, rq8pc, rq4, rq4_ref, rq4_fresh) |a, b, c, d, er, ef| {
            norm_ref += @as(f64, a) * a;
            err_q8 += @as(f64, a - b) * (a - b);
            err_q8pc += @as(f64, a - c) * (a - c);
            err_q4 += @as(f64, a - d) * (a - d);
            norm_q4_ref += @as(f64, er) * er;
            err_q4_exact += @as(f64, er - ef) * (er - ef);
        }
        const rel_q8 = @sqrt(err_q8 / norm_ref);
        const rel_q8pc = @sqrt(err_q8pc / norm_ref);
        const rel_q4 = @sqrt(err_q4 / norm_ref);
        const rel_q4_exact = @sqrt(err_q4_exact / norm_q4_ref);

        try std.testing.expect(rel_q8 < 0.008); // ~0.4% typical
        try std.testing.expect(rel_q8pc < 0.009); // ~0.5% typical
        try std.testing.expect(rel_q4 < 0.08); // uniform [-0.25, 0.25] theoretical 4-bit floor is 1/15 = 6.67%
        try std.testing.expect(rel_q4_exact < 0.004); // exact match to dequantized Q4 up to BF16 MMA rounding!
    }
}

test "Metal fused Q8 and Q4 quantized GEMM (small & large tiles, bias & accumulate)" {
    var eng = Engine.initWithOptions(.metal, 0) catch |err| {
        if (err == error.MetalUnavailable) return error.SkipZigTest;
        return err;
    };
    defer eng.deinit();
    try runQuantGemmSuite(&eng);
}

test "CPU fused Q8 and Q4 quantized GEMM (small & large tiles, bias & accumulate)" {
    var eng = try Engine.initWithOptions(.cpu, 4);
    defer eng.deinit();
    try runQuantGemmSuite(&eng);
}

test "CUDA GPU full kernel suite matches exact reference" {
    var eng = Engine.initWithOptions(.cuda, 0) catch |err| {
        if (err == error.CudaUnavailable) return error.SkipZigTest;
        return err;
    };
    defer eng.deinit();
    try runKernelParitySuite(&eng);
}

test "CUDA fused Q8 and Q4 quantized GEMM (small & large tiles, bias & accumulate)" {
    var eng = Engine.initWithOptions(.cuda, 0) catch |err| {
        if (err == error.CudaUnavailable) return error.SkipZigTest;
        return err;
    };
    defer eng.deinit();
    try runQuantGemmSuite(&eng);
}

test "CUDA all-model kernel parity vs CPU" {
    var gpu_eng = Engine.initWithOptions(.cuda, 0) catch |err| {
        if (err == error.CudaUnavailable) return error.SkipZigTest;
        return err;
    };
    defer gpu_eng.deinit();
    var cpu_eng = try Engine.initWithOptions(.cpu, 4);
    defer cpu_eng.deinit();

    var prng = std.Random.DefaultPrng.init(0xc0da_2026);
    const rng = prng.random();
    const fillF32 = struct {
        fn run(r: std.Random, b: metal.Buffer, scale: f32) void {
            for (b.slice(f32)) |*v| v.* = (r.float(f32) - 0.5) * 2.0 * scale;
        }
    }.run;
    const check = struct {
        fn run(name: []const u8, a: []const f32, b: []const f32, tol: f32) !void {
            var max_e: f32 = 0.0;
            for (a, b) |x, y| max_e = @max(max_e, @abs(x - y));
            if (max_e > tol) {
                std.debug.print("CUDA/CPU mismatch in {s}: max_err={e} (tol={e})\n", .{ name, max_e, tol });
                return error.TestExpectedEqual;
            }
        }
    }.run;

    // 1. BioEmu2: adalnZeroMapped, gatedAddMapped, gatherColsMasked
    {
        const rows: u32 = 17;
        const dim: u32 = 64;
        const cond_rows: u32 = 5;
        const stride: u32 = 3 * dim;
        const xg = try gpu_eng.allocF32(rows * dim);
        defer xg.deinit();
        const xc = try cpu_eng.allocF32(rows * dim);
        defer xc.deinit();
        const cg = try gpu_eng.allocF32(cond_rows * stride);
        defer cg.deinit();
        const cc = try cpu_eng.allocF32(cond_rows * stride);
        defer cc.deinit();
        const yg = try gpu_eng.allocF32(rows * dim);
        defer yg.deinit();
        const yc = try cpu_eng.allocF32(rows * dim);
        defer yc.deinit();
        const mg = try gpu_eng.allocU32(rows);
        defer mg.deinit();
        const mc = try cpu_eng.allocU32(rows);
        defer mc.deinit();
        fillF32(rng, xg, 1.5);
        @memcpy(xc.slice(f32), xg.slice(f32));
        fillF32(rng, cg, 0.5);
        @memcpy(cc.slice(f32), cg.slice(f32));
        for (0..rows) |r| {
            const idx: u32 = @intCast(r % cond_rows);
            mg.slice(u32)[r] = idx;
            mc.slice(u32)[r] = idx;
        }
        const cb = try gpu_eng.dev.commandBuffer(&gpu_eng.diag);
        const enc = try cb.encoder(&gpu_eng.diag);
        gpu_eng.adalnZeroMapped(&enc, xg, cg, mg, yg, rows, dim, stride, 0, dim, 1e-5);
        gpu_eng.gatedAddMapped(&enc, xg, yg, cg, mg, rows, dim, stride, 2 * dim);
        enc.end();
        cb.commit();
        try cb.wait(&gpu_eng.diag);
        const cenc: metal.Encoder = .{};
        cpu_eng.adalnZeroMapped(&cenc, xc, cc, mc, yc, rows, dim, stride, 0, dim, 1e-5);
        cpu_eng.gatedAddMapped(&cenc, xc, yc, cc, mc, rows, dim, stride, 2 * dim);
        try check("adalnZeroMapped", yg.slice(f32)[0 .. rows * dim], yc.slice(f32)[0 .. rows * dim], 1e-4);
        try check("gatedAddMapped", xg.slice(f32)[0 .. rows * dim], xc.slice(f32)[0 .. rows * dim], 1e-4);
    }

    // 2. AF2: msaRowAttn, msaColAttn, maskedColMean, globalColSdpa, opmRaw, divAddPair, ipaAttn, rigidUpdate
    {
        const S: u32 = 12;
        const L: u32 = 11;
        const H: u32 = 4;
        const D: u32 = 32;
        const C: u32 = 32;
        const qg = try gpu_eng.allocF32(S * L * H * D);
        defer qg.deinit();
        const qc = try cpu_eng.allocF32(S * L * H * D);
        defer qc.deinit();
        const kg = try gpu_eng.allocF32(S * L * H * D);
        defer kg.deinit();
        const kc = try cpu_eng.allocF32(S * L * H * D);
        defer kc.deinit();
        const vg = try gpu_eng.allocF32(S * L * H * D);
        defer vg.deinit();
        const vc = try cpu_eng.allocF32(S * L * H * D);
        defer vc.deinit();
        const gg = try gpu_eng.allocF32(S * L * H * D);
        defer gg.deinit();
        const gc = try cpu_eng.allocF32(S * L * H * D);
        defer gc.deinit();
        const bg = try gpu_eng.allocF32(L * L * H);
        defer bg.deinit();
        const bc = try cpu_eng.allocF32(L * L * H);
        defer bc.deinit();
        const mskg = try gpu_eng.allocF32(S * L);
        defer mskg.deinit();
        const mskc = try cpu_eng.allocF32(S * L);
        defer mskc.deinit();
        const og = try gpu_eng.allocF32(S * L * H * D);
        defer og.deinit();
        const oc = try cpu_eng.allocF32(S * L * H * D);
        defer oc.deinit();
        const ag = try gpu_eng.allocF32(S * L * C);
        defer ag.deinit();
        const ac = try cpu_eng.allocF32(S * L * C);
        defer ac.deinit();
        const opmg = try gpu_eng.allocF32(L * L * C * C);
        defer opmg.deinit();
        const opmc = try cpu_eng.allocF32(L * L * C * C);
        defer opmc.deinit();
        const nrmg = try gpu_eng.allocF32(L * L);
        defer nrmg.deinit();
        const nrmc = try cpu_eng.allocF32(L * L);
        defer nrmc.deinit();
        const zg = try gpu_eng.allocF32(L * L * C * C);
        defer zg.deinit();
        const zc = try cpu_eng.allocF32(L * L * C * C);
        defer zc.deinit();

        fillF32(rng, qg, 1.0);
        @memcpy(qc.slice(f32), qg.slice(f32));
        fillF32(rng, kg, 1.0);
        @memcpy(kc.slice(f32), kg.slice(f32));
        fillF32(rng, vg, 1.0);
        @memcpy(vc.slice(f32), vg.slice(f32));
        fillF32(rng, gg, 1.0);
        @memcpy(gc.slice(f32), gg.slice(f32));
        fillF32(rng, bg, 0.5);
        @memcpy(bc.slice(f32), bg.slice(f32));
        fillF32(rng, ag, 0.7);
        @memcpy(ac.slice(f32), ag.slice(f32));
        for (0..S * L) |idx| {
            const mv: f32 = if (idx % 5 == 0) 0.0 else 1.0;
            mskg.slice(f32)[idx] = mv;
            mskc.slice(f32)[idx] = mv;
        }
        const cb = try gpu_eng.dev.commandBuffer(&gpu_eng.diag);
        const enc = try cb.encoder(&gpu_eng.diag);
        const cenc: metal.Encoder = .{};
        gpu_eng.af2MsaRowAttn(&enc, qg, kg, vg, gg, bg, mskg, og, S, L, H, D);
        cpu_eng.af2MsaRowAttn(&cenc, qc, kc, vc, gc, bc, mskc, oc, S, L, H, D);
        gpu_eng.af2OpmRaw(&enc, ag, ag, mskg, opmg, nrmg, S, L, C);
        cpu_eng.af2OpmRaw(&cenc, ac, ac, mskc, opmc, nrmc, S, L, C);
        gpu_eng.af2DivAddPair(&enc, zg, opmg, nrmg, L, C * C);
        cpu_eng.af2DivAddPair(&cenc, zc, opmc, nrmc, L, C * C);
        enc.end();
        cb.commit();
        try cb.wait(&gpu_eng.diag);
        try check("af2MsaRowAttn", og.slice(f32)[0 .. S * L * H * D], oc.slice(f32)[0 .. S * L * H * D], 4e-3);
        try check("af2OpmRaw", opmg.slice(f32)[0 .. L * L * C * C], opmc.slice(f32)[0 .. L * L * C * C], 1e-4);
        try check("af2DivAddPair", zg.slice(f32)[0 .. L * L * C * C], zc.slice(f32)[0 .. L * L * C * C], 1e-4);

        const og2 = try gpu_eng.allocF32(S * L * H * D);
        defer og2.deinit();
        const oc2 = try cpu_eng.allocF32(S * L * H * D);
        defer oc2.deinit();
        const cb2 = try gpu_eng.dev.commandBuffer(&gpu_eng.diag);
        const enc2 = try cb2.encoder(&gpu_eng.diag);
        gpu_eng.af2MsaColAttn(&enc2, qg, kg, vg, gg, mskg, og2, S, L, H, D);
        cpu_eng.af2MsaColAttn(&cenc, qc, kc, vc, gc, mskc, oc2, S, L, H, D);
        enc2.end();
        cb2.commit();
        try cb2.wait(&gpu_eng.diag);
        try check("af2MsaColAttn", og2.slice(f32)[0 .. S * L * H * D], oc2.slice(f32)[0 .. S * L * H * D], 4e-3);
    }

    // 3. ESMFold2: gelu, ef2PairJoin, ef2SwaQkNormRope, ef2SwaAttn, ef2RowAttnPool
    {
        const A: u32 = 16;
        const H: u32 = 2;
        const D: u32 = 32;
        const C: u32 = H * D;
        const qkvg = try gpu_eng.allocF32(A * 3 * C);
        defer qkvg.deinit();
        const qkvc = try cpu_eng.allocF32(A * 3 * C);
        defer qkvc.deinit();
        const cosg = try gpu_eng.allocF32(A * (D / 2));
        defer cosg.deinit();
        const cosc = try cpu_eng.allocF32(A * (D / 2));
        defer cosc.deinit();
        const sing = try gpu_eng.allocF32(A * (D / 2));
        defer sing.deinit();
        const sinc = try cpu_eng.allocF32(A * (D / 2));
        defer sinc.deinit();
        const amg = try gpu_eng.allocF32(A);
        defer amg.deinit();
        const amc = try cpu_eng.allocF32(A);
        defer amc.deinit();
        const arg = try gpu_eng.allocU32(A);
        defer arg.deinit();
        const arc = try cpu_eng.allocU32(A);
        defer arc.deinit();
        const og = try gpu_eng.allocF32(A * C);
        defer og.deinit();
        const oc = try cpu_eng.allocF32(A * C);
        defer oc.deinit();
        fillF32(rng, qkvg, 1.0);
        @memcpy(qkvc.slice(f32), qkvg.slice(f32));
        fillF32(rng, cosg, 1.0);
        @memcpy(cosc.slice(f32), cosg.slice(f32));
        fillF32(rng, sing, 1.0);
        @memcpy(sinc.slice(f32), sing.slice(f32));
        for (0..A) |i| {
            const mv: f32 = if (i == 3) 0.0 else 1.0;
            amg.slice(f32)[i] = mv;
            amc.slice(f32)[i] = mv;
            arg.slice(u32)[i] = @intCast(i);
            arc.slice(u32)[i] = @intCast(i);
        }
        const cb = try gpu_eng.dev.commandBuffer(&gpu_eng.diag);
        const enc = try cb.encoder(&gpu_eng.diag);
        const cenc: metal.Encoder = .{};
        gpu_eng.ef2SwaQkNormRope(&enc, qkvg, cosg, sing, A, H, D, 1e-6, true);
        gpu_eng.ef2SwaAttn(&enc, qkvg, amg, arg, og, A, H, D, 4);
        cpu_eng.ef2SwaQkNormRope(&cenc, qkvc, cosc, sinc, A, H, D, 1e-6, true);
        cpu_eng.ef2SwaAttn(&cenc, qkvc, amc, arc, oc, A, H, D, 4);
        enc.end();
        cb.commit();
        try cb.wait(&gpu_eng.diag);
        try check("ef2SwaAttn", og.slice(f32)[0 .. A * C], oc.slice(f32)[0 .. A * C], 1e-4);
    }

    // 4. Chai-1 OPM 8-head & AdaLN raw + AF3 clamped window SDPA + triAttnMasked
    {
        const S: u32 = 18;
        const T: u32 = 6;
        const ag = try gpu_eng.allocF32(S * T * 64);
        defer ag.deinit();
        const ac = try cpu_eng.allocF32(S * T * 64);
        defer ac.deinit();
        const bg = try gpu_eng.allocF32(S * T * 64);
        defer bg.deinit();
        const bc = try cpu_eng.allocF32(S * T * 64);
        defer bc.deinit();
        const og = try gpu_eng.allocF32(T * T * 512);
        defer og.deinit();
        const oc = try cpu_eng.allocF32(T * T * 512);
        defer oc.deinit();
        fillF32(rng, ag, 0.7);
        @memcpy(ac.slice(f32), ag.slice(f32));
        fillF32(rng, bg, 0.7);
        @memcpy(bc.slice(f32), bg.slice(f32));

        const N_pad: u32 = 64;
        const N_real: u32 = 50;
        const H_a: u32 = 4;
        const D_a: u32 = 32;
        const qag = try gpu_eng.allocF32(N_pad * H_a * D_a);
        defer qag.deinit();
        const qac = try cpu_eng.allocF32(N_pad * H_a * D_a);
        defer qac.deinit();
        const kag = try gpu_eng.allocF32(N_pad * H_a * D_a);
        defer kag.deinit();
        const kac = try cpu_eng.allocF32(N_pad * H_a * D_a);
        defer kac.deinit();
        const vag = try gpu_eng.allocF32(N_pad * H_a * D_a);
        defer vag.deinit();
        const vac = try cpu_eng.allocF32(N_pad * H_a * D_a);
        defer vac.deinit();
        const gag = try gpu_eng.allocF32(N_pad * H_a * D_a);
        defer gag.deinit();
        const gac = try cpu_eng.allocF32(N_pad * H_a * D_a);
        defer gac.deinit();
        const bag = try gpu_eng.allocF32(N_pad * 128 * H_a);
        defer bag.deinit();
        const bac = try cpu_eng.allocF32(N_pad * 128 * H_a);
        defer bac.deinit();
        const mag = try gpu_eng.allocF32(N_pad);
        defer mag.deinit();
        const mac = try cpu_eng.allocF32(N_pad);
        defer mac.deinit();
        const oag = try gpu_eng.allocF32(N_pad * H_a * D_a);
        defer oag.deinit();
        const oac = try cpu_eng.allocF32(N_pad * H_a * D_a);
        defer oac.deinit();
        fillF32(rng, qag, 1.0);
        @memcpy(qac.slice(f32), qag.slice(f32));
        fillF32(rng, kag, 1.0);
        @memcpy(kac.slice(f32), kag.slice(f32));
        fillF32(rng, vag, 1.0);
        @memcpy(vac.slice(f32), vag.slice(f32));
        fillF32(rng, gag, 1.0);
        @memcpy(gac.slice(f32), gag.slice(f32));
        fillF32(rng, bag, 0.5);
        @memcpy(bac.slice(f32), bag.slice(f32));
        for (0..N_pad) |i| {
            const mv: f32 = if (i < N_real) 1.0 else 0.0;
            mag.slice(f32)[i] = mv;
            mac.slice(f32)[i] = mv;
        }
        const cb = try gpu_eng.dev.commandBuffer(&gpu_eng.diag);
        const enc = try cb.encoder(&gpu_eng.diag);
        const cenc: metal.Encoder = .{};
        gpu_eng.chaiOpm8Head(&enc, ag, bg, og, S, T);
        cpu_eng.chaiOpm8Head(&cenc, ac, bc, oc, S, T);
        gpu_eng.af3AtomWindowSdpa(&enc, qag, kag, vag, gag, bag, mag, oag, N_pad, N_real, H_a, D_a, H_a, 0);
        cpu_eng.af3AtomWindowSdpa(&cenc, qac, kac, vac, gac, bac, mac, oac, N_pad, N_real, H_a, D_a, H_a, 0);
        enc.end();
        cb.commit();
        try cb.wait(&gpu_eng.diag);
        try check("chaiOpm8Head", og.slice(f32)[0 .. T * T * 512], oc.slice(f32)[0 .. T * T * 512], 1e-4);
        try check("af3AtomWindowSdpa", oag.slice(f32)[0 .. N_pad * H_a * D_a], oac.slice(f32)[0 .. N_pad * H_a * D_a], 4e-3);

        const pm_g = try gpu_eng.allocF32(T * T);
        defer pm_g.deinit();
        const pm_c = try cpu_eng.allocF32(T * T);
        defer pm_c.deinit();
        const tq_g = try gpu_eng.allocF32(T * T * H_a * D_a);
        defer tq_g.deinit();
        const tq_c = try cpu_eng.allocF32(T * T * H_a * D_a);
        defer tq_c.deinit();
        const tb_g = try gpu_eng.allocF32(T * T * H_a);
        defer tb_g.deinit();
        const tb_c = try cpu_eng.allocF32(T * T * H_a);
        defer tb_c.deinit();
        const to_g = try gpu_eng.allocF32(T * T * H_a * D_a);
        defer to_g.deinit();
        const to_c = try cpu_eng.allocF32(T * T * H_a * D_a);
        defer to_c.deinit();
        fillF32(rng, tq_g, 1.0);
        @memcpy(tq_c.slice(f32), tq_g.slice(f32));
        fillF32(rng, tb_g, 0.5);
        @memcpy(tb_c.slice(f32), tb_g.slice(f32));
        for (0..T * T) |i| {
            const mv: f32 = if (i % 4 == 0) 0.0 else 1.0;
            pm_g.slice(f32)[i] = mv;
            pm_c.slice(f32)[i] = mv;
        }
        const cb2 = try gpu_eng.dev.commandBuffer(&gpu_eng.diag);
        const enc2 = try cb2.encoder(&gpu_eng.diag);
        gpu_eng.triAttnMasked(&enc2, tq_g, tq_g, tq_g, tq_g, tb_g, pm_g, to_g, T, H_a, D_a, true);
        cpu_eng.triAttnMasked(&cenc, tq_c, tq_c, tq_c, tq_c, tb_c, pm_c, to_c, T, H_a, D_a, true);
        enc2.end();
        cb2.commit();
        try cb2.wait(&gpu_eng.diag);
        try check("triAttnMasked(start)", to_g.slice(f32)[0 .. T * T * H_a * D_a], to_c.slice(f32)[0 .. T * T * H_a * D_a], 4e-3);
    }
}

test "CUDA Tensor Core FlashAttention-2, batched TriMul, vec norms, and BF16 cache parity vs CPU" {
    var gpu_eng = Engine.initWithOptions(.cuda, 0) catch |err| {
        if (err == error.CudaUnavailable) return error.SkipZigTest;
        return err;
    };
    defer gpu_eng.deinit();
    var cpu_eng = try Engine.initWithOptions(.cpu, 4);
    defer cpu_eng.deinit();
    const cenc: metal.Encoder = .{};

    var prng = std.Random.DefaultPrng.init(0xFA20_1200);
    const rng = prng.random();
    const fillF32 = struct {
        fn run(r: std.Random, b: metal.Buffer, scale: f32) void {
            for (b.slice(f32)) |*v| v.* = (r.float(f32) - 0.5) * 2.0 * scale;
        }
    }.run;
    const checkFiniteTol = struct {
        fn run(name: []const u8, a: []const f32, b: []const f32, tol: f32) !void {
            var max_e: f32 = 0.0;
            var max_i: usize = 0;
            for (a, b, 0..) |x, y, i| {
                if (!std.math.isFinite(x)) {
                    std.debug.print("Non-finite CUDA value in {s}[{d}]: {d}\n", .{ name, i, x });
                    return error.TestExpectedEqual;
                }
                const e = @abs(x - y);
                if (e > max_e) {
                    max_e = e;
                    max_i = i;
                }
            }
            if (max_e > tol) {
                std.debug.print("CUDA/CPU mismatch in {s}[{d}]: gpu={d} cpu={d} max_err={e} (tol={e})\n", .{ name, max_i, a[max_i], b[max_i], max_e, tol });
                return error.TestExpectedEqual;
            }
        }
    }.run;

    // 1. triAttn & triAttnMasked across D = 16, 32, 48, 64 and T = 17, 65 (with all-masked row!)
    for ([_]u32{ 17, 65 }) |T| {
        for ([_]u32{ 16, 32, 48, 64 }) |D| {
            const H: u32 = 2;
            const TT: usize = @as(usize, T) * T;
            const n_q: usize = TT * H * D;
            const n_b: usize = TT * H;
            const qg = try gpu_eng.allocF32(n_q);
            defer qg.deinit();
            const qc = try cpu_eng.allocF32(n_q);
            defer qc.deinit();
            const kg = try gpu_eng.allocF32(n_q);
            defer kg.deinit();
            const kc = try cpu_eng.allocF32(n_q);
            defer kc.deinit();
            const vg = try gpu_eng.allocF32(n_q);
            defer vg.deinit();
            const vc = try cpu_eng.allocF32(n_q);
            defer vc.deinit();
            const gg = try gpu_eng.allocF32(n_q);
            defer gg.deinit();
            const gc = try cpu_eng.allocF32(n_q);
            defer gc.deinit();
            const bg = try gpu_eng.allocF32(n_b);
            defer bg.deinit();
            const bc = try cpu_eng.allocF32(n_b);
            defer bc.deinit();
            const mg = try gpu_eng.allocF32(TT);
            defer mg.deinit();
            const mc = try cpu_eng.allocF32(TT);
            defer mc.deinit();
            const og = try gpu_eng.allocF32(n_q);
            defer og.deinit();
            const oc = try cpu_eng.allocF32(n_q);
            defer oc.deinit();

            fillF32(rng, qg, 0.8);
            @memcpy(qc.slice(f32), qg.slice(f32));
            fillF32(rng, kg, 0.8);
            @memcpy(kc.slice(f32), kg.slice(f32));
            fillF32(rng, vg, 0.8);
            @memcpy(vc.slice(f32), vg.slice(f32));
            fillF32(rng, gg, 1.0);
            @memcpy(gc.slice(f32), gg.slice(f32));
            fillF32(rng, bg, 0.5);
            @memcpy(bc.slice(f32), bg.slice(f32));
            for (0..T) |i| {
                for (0..T) |j| {
                    // Force row 0 & col 0 all-masked to verify zero NaNs on -inf rows!
                    const mval: f32 = if (i == 0 or j == 0 or ((i * 7 + j * 13) % 5 == 0)) 0.0 else 1.0;
                    mg.slice(f32)[i * T + j] = mval;
                    mc.slice(f32)[i * T + j] = mval;
                }
            }
            for ([_]bool{ true, false }) |starting| {
                for ([_]bool{ false, true }) |masked| {
                    const cb = try gpu_eng.dev.commandBuffer(&gpu_eng.diag);
                    const enc = try cb.encoder(&gpu_eng.diag);
                    gpu_eng.triAttnMasked(&enc, qg, kg, vg, gg, bg, if (masked) mg else null, og, T, H, D, starting);
                    enc.end();
                    cb.commit();
                    try cb.wait(&gpu_eng.diag);
                    cpu_eng.triAttnMasked(&cenc, qc, kc, vc, gc, bc, if (masked) mc else null, oc, T, H, D, starting);
                    if (masked) {
                        // On all-masked rows (i==0 when starting, j==0 when ending), CUDA true -inf masking produces exact 0.0
                        // (finite, zero NaNs), whereas CPU adds -1e9 and averages uniformly.
                        const hd_u: usize = @as(usize, H) * D;
                        const go = og.slice(f32)[0..n_q];
                        const co = oc.slice(f32)[0..n_q];
                        var max_e: f32 = 0.0;
                        for (0..T) |ri| {
                            for (0..T) |rj| {
                                const all_masked = if (starting) (ri == 0) else (rj == 0);
                                const base = (ri * T + rj) * hd_u;
                                for (0..hd_u) |c| {
                                    const x = go[base + c];
                                    try std.testing.expect(std.math.isFinite(x));
                                    if (all_masked) {
                                        try std.testing.expectEqual(@as(f32, 0.0), x);
                                    } else {
                                        max_e = @max(max_e, @abs(x - co[base + c]));
                                    }
                                }
                            }
                        }
                        if (max_e > 6e-3) {
                            std.debug.print("CUDA/CPU mismatch in triAttnMasked T={d} D={d} start={}: max_err={e}\n", .{ T, D, starting, max_e });
                            return error.TestExpectedEqual;
                        }
                    } else {
                        try checkFiniteTol("triAttnMasked", og.slice(f32)[0..n_q], oc.slice(f32)[0..n_q], 6e-3);
                    }
                }
            }
        }
    }

    // 2. sdpaPairBiasGated across D = 24, 32, 48, 64 and T = 35, 73
    for ([_]u32{ 35, 73 }) |T| {
        for ([_]u32{ 24, 32, 48, 64 }) |D| {
            const H: u32 = 4;
            const n_q: usize = @as(usize, T) * H * D;
            const n_b: usize = @as(usize, T) * T * H;
            const qg = try gpu_eng.allocF32(n_q);
            defer qg.deinit();
            const qc = try cpu_eng.allocF32(n_q);
            defer qc.deinit();
            const kg = try gpu_eng.allocF32(n_q);
            defer kg.deinit();
            const kc = try cpu_eng.allocF32(n_q);
            defer kc.deinit();
            const vg = try gpu_eng.allocF32(n_q);
            defer vg.deinit();
            const vc = try cpu_eng.allocF32(n_q);
            defer vc.deinit();
            const gg = try gpu_eng.allocF32(n_q);
            defer gg.deinit();
            const gc = try cpu_eng.allocF32(n_q);
            defer gc.deinit();
            const bg = try gpu_eng.allocF32(n_b);
            defer bg.deinit();
            const bc = try cpu_eng.allocF32(n_b);
            defer bc.deinit();
            const og = try gpu_eng.allocF32(n_q);
            defer og.deinit();
            const oc = try cpu_eng.allocF32(n_q);
            defer oc.deinit();
            fillF32(rng, qg, 0.8);
            @memcpy(qc.slice(f32), qg.slice(f32));
            fillF32(rng, kg, 0.8);
            @memcpy(kc.slice(f32), kg.slice(f32));
            fillF32(rng, vg, 0.8);
            @memcpy(vc.slice(f32), vg.slice(f32));
            fillF32(rng, gg, 1.0);
            @memcpy(gc.slice(f32), gg.slice(f32));
            fillF32(rng, bg, 0.5);
            @memcpy(bc.slice(f32), bg.slice(f32));
            const cb = try gpu_eng.dev.commandBuffer(&gpu_eng.diag);
            const enc = try cb.encoder(&gpu_eng.diag);
            gpu_eng.sdpaPairBiasGated(&enc, qg, kg, vg, gg, bg, og, T, H, D, H, 0);
            enc.end();
            cb.commit();
            try cb.wait(&gpu_eng.diag);
            cpu_eng.sdpaPairBiasGated(&cenc, qc, kc, vc, gc, bc, oc, T, H, D, H, 0);
            try checkFiniteTol("sdpaPairBiasGated", og.slice(f32)[0..n_q], oc.slice(f32)[0..n_q], 6e-3);
        }
    }

    // 3. atomWindowSdpa, af3AtomWindowSdpa, chaiAtomWindowSdpa (N_pad=96, N_real=77)
    {
        const N_pad: u32 = 96;
        const N_real: u32 = 77;
        const H: u32 = 4;
        const D: u32 = 32;
        const n_q: usize = @as(usize, N_pad) * H * D;
        const n_b: usize = @as(usize, N_pad) * 128 * H;
        const qg = try gpu_eng.allocF32(n_q);
        defer qg.deinit();
        const qc = try cpu_eng.allocF32(n_q);
        defer qc.deinit();
        const kg = try gpu_eng.allocF32(n_q);
        defer kg.deinit();
        const kc = try cpu_eng.allocF32(n_q);
        defer kc.deinit();
        const vg = try gpu_eng.allocF32(n_q);
        defer vg.deinit();
        const vc = try cpu_eng.allocF32(n_q);
        defer vc.deinit();
        const gg = try gpu_eng.allocF32(n_q);
        defer gg.deinit();
        const gc = try cpu_eng.allocF32(n_q);
        defer gc.deinit();
        const bg = try gpu_eng.allocF32(n_b);
        defer bg.deinit();
        const bc = try cpu_eng.allocF32(n_b);
        defer bc.deinit();
        const mg = try gpu_eng.allocF32(N_pad);
        defer mg.deinit();
        const mc = try cpu_eng.allocF32(N_pad);
        defer mc.deinit();
        const uidg = try gpu_eng.allocU32(N_pad);
        defer uidg.deinit();
        const uidc = try cpu_eng.allocU32(N_pad);
        defer uidc.deinit();
        const og = try gpu_eng.allocF32(n_q);
        defer og.deinit();
        const oc = try cpu_eng.allocF32(n_q);
        defer oc.deinit();
        fillF32(rng, qg, 0.8);
        @memcpy(qc.slice(f32), qg.slice(f32));
        fillF32(rng, kg, 0.8);
        @memcpy(kc.slice(f32), kg.slice(f32));
        fillF32(rng, vg, 0.8);
        @memcpy(vc.slice(f32), vg.slice(f32));
        fillF32(rng, gg, 1.0);
        @memcpy(gc.slice(f32), gg.slice(f32));
        fillF32(rng, bg, 0.5);
        @memcpy(bc.slice(f32), bg.slice(f32));
        for (0..N_pad) |i| {
            const mv: f32 = if (i < N_real) 1.0 else 0.0;
            mg.slice(f32)[i] = mv;
            mc.slice(f32)[i] = mv;
            const u: u32 = @intCast(i / 24);
            uidg.slice(u32)[i] = u;
            uidc.slice(u32)[i] = u;
        }
        const cb = try gpu_eng.dev.commandBuffer(&gpu_eng.diag);
        const enc = try cb.encoder(&gpu_eng.diag);
        gpu_eng.atomWindowSdpa(&enc, qg, kg, vg, gg, bg, mg, og, N_pad, H, D, H, 0);
        enc.end();
        cb.commit();
        try cb.wait(&gpu_eng.diag);
        cpu_eng.atomWindowSdpa(&cenc, qc, kc, vc, gc, bc, mc, oc, N_pad, H, D, H, 0);
        try checkFiniteTol("atomWindowSdpa(96)", og.slice(f32)[0..n_q], oc.slice(f32)[0..n_q], 6e-3);

        const cb2 = try gpu_eng.dev.commandBuffer(&gpu_eng.diag);
        const enc2 = try cb2.encoder(&gpu_eng.diag);
        gpu_eng.af3AtomWindowSdpa(&enc2, qg, kg, vg, gg, bg, mg, og, N_pad, N_real, H, D, H, 0);
        enc2.end();
        cb2.commit();
        try cb2.wait(&gpu_eng.diag);
        cpu_eng.af3AtomWindowSdpa(&cenc, qc, kc, vc, gc, bc, mc, oc, N_pad, N_real, H, D, H, 0);
        try checkFiniteTol("af3AtomWindowSdpa(96)", og.slice(f32)[0..n_q], oc.slice(f32)[0..n_q], 6e-3);

        const cb3 = try gpu_eng.dev.commandBuffer(&gpu_eng.diag);
        const enc3 = try cb3.encoder(&gpu_eng.diag);
        gpu_eng.chaiAtomWindowSdpa(&enc3, qg, kg, vg, gg, bg, mg, uidg, og, N_pad, H, D, H, 0);
        enc3.end();
        cb3.commit();
        try cb3.wait(&gpu_eng.diag);
        cpu_eng.chaiAtomWindowSdpa(&cenc, qc, kc, vc, gc, bc, mc, uidc, oc, N_pad, H, D, H, 0);
        try checkFiniteTol("chaiAtomWindowSdpa(96)", og.slice(f32)[0..n_q], oc.slice(f32)[0..n_q], 6e-3);
    }

    // 4. Batched cuBLAS BF16 Tensor Core TriMul (packed & contract, outgoing & incoming, odd & even T)
    for ([_]u32{ 37, 76 }) |T| {
        for ([_]u32{ 64, 128 }) |C| {
            const TT: usize = @as(usize, T) * T;
            const abg = try gpu_eng.allocF32(TT * 2 * C);
            defer abg.deinit();
            const abc = try cpu_eng.allocF32(TT * 2 * C);
            defer abc.deinit();
            const ag = try gpu_eng.allocF32(TT * C);
            defer ag.deinit();
            const ac = try cpu_eng.allocF32(TT * C);
            defer ac.deinit();
            const bg = try gpu_eng.allocF32(TT * C);
            defer bg.deinit();
            const bc = try cpu_eng.allocF32(TT * C);
            defer bc.deinit();
            const og = try gpu_eng.allocF32(TT * C);
            defer og.deinit();
            const oc = try cpu_eng.allocF32(TT * C);
            defer oc.deinit();
            fillF32(rng, abg, 0.35);
            @memcpy(abc.slice(f32), abg.slice(f32));
            fillF32(rng, ag, 0.35);
            @memcpy(ac.slice(f32), ag.slice(f32));
            fillF32(rng, bg, 0.35);
            @memcpy(bc.slice(f32), bg.slice(f32));
            for ([_]bool{ true, false }) |outgoing| {
                const cb = try gpu_eng.dev.commandBuffer(&gpu_eng.diag);
                const enc = try cb.encoder(&gpu_eng.diag);
                gpu_eng.triMulPacked(&enc, abg, og, T, C, outgoing);
                enc.end();
                cb.commit();
                try cb.wait(&gpu_eng.diag);
                cpu_eng.triMulPacked(&cenc, abc, oc, T, C, outgoing);
                try checkFiniteTol("triMulPacked(batched)", og.slice(f32)[0 .. TT * C], oc.slice(f32)[0 .. TT * C], 2e-2);

                const cb2 = try gpu_eng.dev.commandBuffer(&gpu_eng.diag);
                const enc2 = try cb2.encoder(&gpu_eng.diag);
                gpu_eng.triMulContract(&enc2, ag, bg, og, T, C, outgoing);
                enc2.end();
                cb2.commit();
                try cb2.wait(&gpu_eng.diag);
                cpu_eng.triMulContract(&cenc, ac, bc, oc, T, C, outgoing);
                try checkFiniteTol("triMulContract(batched)", og.slice(f32)[0 .. TT * C], oc.slice(f32)[0 .. TT * C], 2e-2);
            }
        }
    }

    // 5. Vectorized 8-warp norms (dim = 128, 256, 384, 512)
    for ([_]u32{ 128, 256, 384, 512 }) |dim| {
        const rows: u32 = 37;
        const n: usize = @as(usize, rows) * dim;
        const xg = try gpu_eng.allocF32(n);
        defer xg.deinit();
        const xc = try cpu_eng.allocF32(n);
        defer xc.deinit();
        const wg = try gpu_eng.allocF32(dim);
        defer wg.deinit();
        const wc = try cpu_eng.allocF32(dim);
        defer wc.deinit();
        const bg = try gpu_eng.allocF32(dim);
        defer bg.deinit();
        const bc = try cpu_eng.allocF32(dim);
        defer bc.deinit();
        const mg = try gpu_eng.allocF32(dim * 2);
        defer mg.deinit();
        const mc = try cpu_eng.allocF32(dim * 2);
        defer mc.deinit();
        const yg = try gpu_eng.allocF32(n);
        defer yg.deinit();
        const yc = try cpu_eng.allocF32(n);
        defer yc.deinit();
        fillF32(rng, xg, 1.5);
        @memcpy(xc.slice(f32), xg.slice(f32));
        fillF32(rng, wg, 0.8);
        @memcpy(wc.slice(f32), wg.slice(f32));
        fillF32(rng, bg, 0.3);
        @memcpy(bc.slice(f32), bg.slice(f32));
        fillF32(rng, mg, 0.5);
        @memcpy(mc.slice(f32), mg.slice(f32));

        const cb = try gpu_eng.dev.commandBuffer(&gpu_eng.diag);
        const enc = try cb.encoder(&gpu_eng.diag);
        gpu_eng.layerNorm(&enc, xg, wg, bg, yg, rows, dim, 1e-5);
        enc.end();
        cb.commit();
        try cb.wait(&gpu_eng.diag);
        cpu_eng.layerNorm(&cenc, xc, wc, bc, yc, rows, dim, 1e-5);
        try checkFiniteTol("layerNorm_vec", yg.slice(f32)[0..n], yc.slice(f32)[0..n], 1e-4);

        const cb2 = try gpu_eng.dev.commandBuffer(&gpu_eng.diag);
        const enc2 = try cb2.encoder(&gpu_eng.diag);
        gpu_eng.rmsNorm(&enc2, xg, wg, yg, rows, dim, 1e-5, true);
        enc2.end();
        cb2.commit();
        try cb2.wait(&gpu_eng.diag);
        cpu_eng.rmsNorm(&cenc, xc, wc, yc, rows, dim, 1e-5, true);
        try checkFiniteTol("rmsNorm_vec", yg.slice(f32)[0..n], yc.slice(f32)[0..n], 1e-4);

        const cb3 = try gpu_eng.dev.commandBuffer(&gpu_eng.diag);
        const enc3 = try cb3.encoder(&gpu_eng.diag);
        gpu_eng.modulateLN(&enc3, xg, mg, yg, rows, dim, 1e-5, 0, dim);
        enc3.end();
        cb3.commit();
        try cb3.wait(&gpu_eng.diag);
        cpu_eng.modulateLN(&cenc, xc, mc, yc, rows, dim, 1e-5, 0, dim);
        try checkFiniteTol("modulateLN_vec", yg.slice(f32)[0..n], yc.slice(f32)[0..n], 1e-4);
    }

    // 6. Sound BF16 activation cache invalidation test (GPU mutation + host mutation)
    {
        const M: u32 = 32;
        const N: u32 = 64;
        const K: u32 = 64;
        const x = try gpu_eng.allocF32(M * K);
        defer x.deinit();
        const delta = try gpu_eng.allocF32(M * K);
        defer delta.deinit();
        const w_host = try std.testing.allocator.alloc(f32, N * K);
        defer std.testing.allocator.free(w_host);
        fillF32(rng, x, 1.0);
        fillF32(rng, delta, 0.5);
        for (w_host) |*v| v.* = (rng.float(f32) - 0.5) * 0.4;
        gpu_eng.quant_mode = .none;
        const lin = try gpu_eng.createLinearFromF32(w_host, N, K, null, true);
        defer lin.deinit();
        const y1 = try gpu_eng.allocF32(M * N);
        defer y1.deinit();
        const y2 = try gpu_eng.allocF32(M * N);
        defer y2.deinit();
        const y3 = try gpu_eng.allocF32(M * N);
        defer y3.deinit();

        // Two GEMMs back-to-back (second hits cache), then GPU mutate X, then third GEMM
        {
            const cb = try gpu_eng.dev.commandBuffer(&gpu_eng.diag);
            const enc = try cb.encoder(&gpu_eng.diag);
            gpu_eng.linear(&enc, x, lin, y1, M);
            gpu_eng.linear(&enc, x, lin, y2, M);
            gpu_eng.addScaled(&enc, x, delta, M * K, 1.0);
            gpu_eng.linear(&enc, x, lin, y3, M);
            enc.end();
            cb.commit();
            try cb.wait(&gpu_eng.diag);
        }
        try checkFiniteTol("bf16_cache_hit", y1.slice(f32), y2.slice(f32), 1e-6);
        var max_diff_gpu: f32 = 0.0;
        for (y1.slice(f32), y3.slice(f32)) |a, b| max_diff_gpu = @max(max_diff_gpu, @abs(a - b));
        try std.testing.expect(max_diff_gpu > 0.1);

        // Now verify exact updated result via CPU reference
        const x_cpu = try cpu_eng.allocF32(M * K);
        defer x_cpu.deinit();
        @memcpy(x_cpu.slice(f32), x.slice(f32));
        cpu_eng.quant_mode = .none;
        const lin_cpu = try cpu_eng.createLinearFromF32(w_host, N, K, null, false);
        defer lin_cpu.deinit();
        const yc = try cpu_eng.allocF32(M * N);
        defer yc.deinit();
        cpu_eng.linear(&cenc, x_cpu, lin_cpu, yc, M);
        try checkFiniteTol("bf16_cache_gpu_mutate", y3.slice(f32), yc.slice(f32), 1e-2);

        // Host mutate X and re-run GEMM
        for (x.slice(f32)) |*v| v.* = -v.*;
        @memcpy(x_cpu.slice(f32), x.slice(f32));
        {
            const cb = try gpu_eng.dev.commandBuffer(&gpu_eng.diag);
            const enc = try cb.encoder(&gpu_eng.diag);
            gpu_eng.linear(&enc, x, lin, y3, M);
            enc.end();
            cb.commit();
            try cb.wait(&gpu_eng.diag);
        }
        cpu_eng.linear(&cenc, x_cpu, lin_cpu, yc, M);
        try checkFiniteTol("bf16_cache_host_mutate", y3.slice(f32), yc.slice(f32), 1e-2);
    }
}

test "Metal 4 MPP GEMM, FlashAttention-2 (D=32/64/128, all masks), and Batched TriMul parity" {
    if (comptime !metal.enabled) return error.SkipZigTest;
    const checkFiniteTol = struct {
        fn check(label: []const u8, got: []const f32, ref: []const f32, tol: f32) !void {
            var max_diff: f32 = 0.0;
            for (got, ref) |a, b| {
                if (!std.math.isFinite(a) or !std.math.isFinite(b)) {
                    std.debug.print("Non-finite in {s}: got={d} ref={d}\n", .{ label, a, b });
                    return error.TestExpectedApproxEqAbs;
                }
                max_diff = @max(max_diff, @abs(a - b));
            }
            if (max_diff > tol) {
                std.debug.print("Parity failure in {s}: max_diff={e} > tol={e}\n", .{ label, max_diff, tol });
                return error.TestExpectedApproxEqAbs;
            }
        }
    }.check;
    var eng = Engine.initWithOptions(.metal, 0) catch return error.SkipZigTest;
    defer eng.deinit();
    var cpu_eng = try Engine.initWithOptions(.cpu, 4);
    defer cpu_eng.deinit();

    var prng = std.Random.DefaultPrng.init(20261224);
    const rng = prng.random();
    var ccb = try cpu_eng.dev.commandBuffer(&cpu_eng.diag);
    var cenc = try ccb.encoder(&cpu_eng.diag);

    // 1. MPP GEMM (f32 exact + bf16 x16 + q8 + q4, non-aligned tail M=137, N=263, K=260)
    if (eng.has_mpp) {
        const M: u32 = 137;
        const N: u32 = 263;
        const K: u32 = 260;
        const x = try eng.allocF32(M * K);
        defer x.deinit();
        const xc = try cpu_eng.allocF32(M * K);
        defer xc.deinit();
        const wf = try std.testing.allocator.alloc(f32, N * K);
        defer std.testing.allocator.free(wf);
        const bh = try std.testing.allocator.alloc(f32, N);
        defer std.testing.allocator.free(bh);
        for (x.slice(f32)) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;
        @memcpy(xc.slice(f32), x.slice(f32));
        for (wf) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;
        for (bh) |*v| v.* = (rng.float(f32) - 0.5) * 0.2;

        eng.quant_mode = .none;
        cpu_eng.quant_mode = .none;
        const lf = try eng.createLinearFromF32(wf, N, K, bh, false);
        defer lf.deinit();
        const lb = try eng.createLinearFromF32(wf, N, K, bh, true);
        defer lb.deinit();
        const lc_f = try cpu_eng.createLinearFromF32(wf, N, K, bh, false);
        defer lc_f.deinit();
        const lc_b = try cpu_eng.createLinearFromF32(wf, N, K, bh, true);
        defer lc_b.deinit();

        const yf = try eng.allocF32(M * N);
        defer yf.deinit();
        const yb = try eng.allocF32(M * N);
        defer yb.deinit();
        const ycf = try cpu_eng.allocF32(M * N);
        defer ycf.deinit();
        const ycb = try cpu_eng.allocF32(M * N);
        defer ycb.deinit();

        {
            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);
            eng.linear(&enc, x, lf, yf, M);
            eng.linear(&enc, x, lb, yb, M);
            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }
        cpu_eng.linear(&cenc, xc, lc_f, ycf, M);
        cpu_eng.linear(&cenc, xc, lc_b, ycb, M);
        try checkFiniteTol("mpp_gemm_f32", yf.slice(f32), ycf.slice(f32), 1e-4);
        try checkFiniteTol("mpp_gemm_bf16_x16", yb.slice(f32), ycb.slice(f32), 5e-2);

        // Q8 & Q4 MPP dequant + GEMM
        for ([_]QuantMode{ .q8, .q4 }) |qm| {
            eng.quant_mode = qm;
            cpu_eng.quant_mode = qm;
            const lq = try eng.createLinearFromF32(wf, N, K, bh, true);
            defer lq.deinit();
            const lqc = try cpu_eng.createLinearFromF32(wf, N, K, bh, true);
            defer lqc.deinit();
            const yq = try eng.allocF32(M * N);
            defer yq.deinit();
            const yqc = try cpu_eng.allocF32(M * N);
            defer yqc.deinit();
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                eng.linear(&enc, x, lq, yq, M);
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }
            cpu_eng.linear(&cenc, xc, lqc, yqc, M);
            try checkFiniteTol(if (qm == .q8) "mpp_gemm_q8" else "mpp_gemm_q4", yq.slice(f32), yqc.slice(f32), 5e-2);
        }
        eng.quant_mode = .none;
        cpu_eng.quant_mode = .none;
    }

    // 2. Metal FlashAttention-2 (D=32/64/128, all 5 mask modes + GQA + window)
    for ([_]u32{ 32, 64, 128 }) |D| {
        const L: u32 = 71; // odd length exercising tail tiles
        const H_q: u32 = 4;
        const H_kv: u32 = 2; // GQA
        const q = try eng.allocF32(L * H_q * D);
        defer q.deinit();
        const k = try eng.allocF32(L * H_kv * D);
        defer k.deinit();
        const v = try eng.allocF32(L * H_kv * D);
        defer v.deinit();
        const qc = try cpu_eng.allocF32(L * H_q * D);
        defer qc.deinit();
        const kc = try cpu_eng.allocF32(L * H_kv * D);
        defer kc.deinit();
        const vc = try cpu_eng.allocF32(L * H_kv * D);
        defer vc.deinit();
        for (q.slice(f32)) |*x| x.* = (rng.float(f32) - 0.5) * 1.2;
        for (k.slice(f32)) |*x| x.* = (rng.float(f32) - 0.5) * 1.2;
        for (v.slice(f32)) |*x| x.* = (rng.float(f32) - 0.5) * 1.2;
        @memcpy(qc.slice(f32), q.slice(f32));
        @memcpy(kc.slice(f32), k.slice(f32));
        @memcpy(vc.slice(f32), v.slice(f32));

        const sids = try eng.allocU32(L);
        defer sids.deinit();
        const sidsc = try cpu_eng.allocU32(L);
        defer sidsc.deinit();
        for (sids.slice(u32), 0..) |*s, idx| s.* = @intCast(idx / 17);
        @memcpy(sidsc.slice(u32), sids.slice(u32));

        const bias = try eng.allocF32(L * L * H_q);
        defer bias.deinit();
        const biasc = try cpu_eng.allocF32(L * L * H_q);
        defer biasc.deinit();
        for (bias.slice(f32)) |*x| x.* = (rng.float(f32) - 0.5) * 1.5;
        @memcpy(biasc.slice(f32), bias.slice(f32));

        const u8m = try eng.dev.buffer(L * L, &eng.diag);
        defer u8m.deinit();
        const u8mc = try cpu_eng.dev.buffer(L * L, &cpu_eng.diag);
        defer u8mc.deinit();
        for (0..L) |qi| {
            for (0..L) |kj| {
                const ok: u8 = if ((qi + kj) % 3 != 0 or qi == kj) 1 else 0;
                u8m.bytes()[qi * L + kj] = ok;
                u8mc.bytes()[qi * L + kj] = ok;
            }
        }

        const o = try eng.allocF32(L * H_q * D);
        defer o.deinit();
        const oc = try cpu_eng.allocF32(L * H_q * D);
        defer oc.deinit();

        const modes = [_]struct { m: SdpaMaskMode, mb: ?metal.Buffer, mbc: ?metal.Buffer, nq: u32, nk: u32 }{
            .{ .m = .none, .mb = null, .mbc = null, .nq = 0, .nk = 0 },
            .{ .m = .none, .mb = null, .mbc = null, .nq = 16, .nk = 48 },
            .{ .m = .u8_matrix, .mb = u8m, .mbc = u8mc, .nq = 0, .nk = 0 },
            .{ .m = .seq_within, .mb = sids, .mbc = sidsc, .nq = 0, .nk = 0 },
            .{ .m = .seq_causal, .mb = sids, .mbc = sidsc, .nq = 0, .nk = 0 },
            .{ .m = .f32_bias, .mb = bias, .mbc = biasc, .nq = 0, .nk = 0 },
        };
        for (modes) |tc| {
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                eng.sdpaEx(&enc, q, k, v, tc.m, tc.mb, o, L, H_q, H_kv, D, tc.nq, tc.nk);
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }
            cpu_eng.sdpaEx(&cenc, qc, kc, vc, tc.m, tc.mbc, oc, L, H_q, H_kv, D, tc.nq, tc.nk);
            try checkFiniteTol("sdpa_flash_msl", o.slice(f32), oc.slice(f32), 2e-5);
        }
    }

    // 3. MPP BF16 FlashAttention-2 (D=64 L=200 & D=128 L=330)
    if (eng.has_mpp) {
        eng.bf16_mode = true;
        defer eng.bf16_mode = false;
        for ([_]struct { L: u32, D: u32 }{ .{ .L = 200, .D = 64 }, .{ .L = 330, .D = 128 } }) |sh| {
            const H: u32 = 2;
            const n = sh.L * H * sh.D;
            const q = try eng.allocF32(n);
            defer q.deinit();
            const k = try eng.allocF32(n);
            defer k.deinit();
            const v = try eng.allocF32(n);
            defer v.deinit();
            const o = try eng.allocF32(n);
            defer o.deinit();
            const qc = try cpu_eng.allocF32(n);
            defer qc.deinit();
            const kc = try cpu_eng.allocF32(n);
            defer kc.deinit();
            const vc = try cpu_eng.allocF32(n);
            defer vc.deinit();
            const oc = try cpu_eng.allocF32(n);
            defer oc.deinit();
            for (q.slice(f32)) |*x| x.* = (rng.float(f32) - 0.5) * 1.0;
            for (k.slice(f32)) |*x| x.* = (rng.float(f32) - 0.5) * 1.0;
            for (v.slice(f32)) |*x| x.* = (rng.float(f32) - 0.5) * 1.0;
            @memcpy(qc.slice(f32), q.slice(f32));
            @memcpy(kc.slice(f32), k.slice(f32));
            @memcpy(vc.slice(f32), v.slice(f32));
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                eng.sdpaEx(&enc, q, k, v, .none, null, o, sh.L, H, H, sh.D, 0, 0);
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }
            cpu_eng.sdpaEx(&cenc, qc, kc, vc, .none, null, oc, sh.L, H, H, sh.D, 0, 0);
            try checkFiniteTol("mpp_sdpa_flash_bf16", o.slice(f32), oc.slice(f32), 2e-2);
        }
    }

    // 4. Batched MPP TriMul (split & packed, outgoing & incoming, f32 exact + bf16)
    if (eng.has_mpp) {
        const T: u32 = 41;
        const C: u32 = 35;
        const a = try eng.allocF32(T * T * C);
        defer a.deinit();
        const b = try eng.allocF32(T * T * C);
        defer b.deinit();
        const ab = try eng.allocF32(T * T * 2 * C);
        defer ab.deinit();
        const o = try eng.allocF32(T * T * C);
        defer o.deinit();
        const ac = try cpu_eng.allocF32(T * T * C);
        defer ac.deinit();
        const bc = try cpu_eng.allocF32(T * T * C);
        defer bc.deinit();
        const abc = try cpu_eng.allocF32(T * T * 2 * C);
        defer abc.deinit();
        const oc = try cpu_eng.allocF32(T * T * C);
        defer oc.deinit();
        for (a.slice(f32)) |*x| x.* = (rng.float(f32) - 0.5) * 0.6;
        for (b.slice(f32)) |*x| x.* = (rng.float(f32) - 0.5) * 0.6;
        for (0..T * T) |p| {
            @memcpy(ab.slice(f32)[p * 2 * C .. p * 2 * C + C], a.slice(f32)[p * C .. p * C + C]);
            @memcpy(ab.slice(f32)[p * 2 * C + C .. (p + 1) * 2 * C], b.slice(f32)[p * C .. p * C + C]);
        }
        @memcpy(ac.slice(f32), a.slice(f32));
        @memcpy(bc.slice(f32), b.slice(f32));
        @memcpy(abc.slice(f32), ab.slice(f32));

        for ([_]bool{ false, true }) |bf_mode| {
            eng.bf16_mode = bf_mode;
            const tol: f32 = if (bf_mode) 5e-2 else 1e-4;
            for ([_]bool{ true, false }) |outgoing| {
                {
                    const cb = try eng.dev.commandBuffer(&eng.diag);
                    const enc = try cb.encoder(&eng.diag);
                    eng.triMulContract(&enc, a, b, o, T, C, outgoing);
                    enc.end();
                    cb.commit();
                    try cb.wait(&eng.diag);
                }
                cpu_eng.triMulContract(&cenc, ac, bc, oc, T, C, outgoing);
                try checkFiniteTol("mpp_tri_split", o.slice(f32), oc.slice(f32), tol);

                {
                    const cb = try eng.dev.commandBuffer(&eng.diag);
                    const enc = try cb.encoder(&eng.diag);
                    eng.triMulPacked(&enc, ab, o, T, C, outgoing);
                    enc.end();
                    cb.commit();
                    try cb.wait(&eng.diag);
                }
                cpu_eng.triMulPacked(&cenc, abc, oc, T, C, outgoing);
                try checkFiniteTol("mpp_tri_packed", o.slice(f32), oc.slice(f32), tol);
            }
        }
        eng.bf16_mode = false;
    }

    // 5. Metal 4 MPP Pairformer 64x128 GEMM, TriAttn (D=32/64, starting/ending, masked), & sdpa_pair_bias_gated
    if (eng.has_mpp) {
        eng.bf16_mode = true;
        defer eng.bf16_mode = false;

        // 64x128 BF16 x16 GEMM (M=2048, K=128, N=133)
        if (eng.p_mpp_gemm_bf16_64x128_x16_nt.obj != null) {
            const M: u32 = 2048;
            const N: u32 = 133;
            const K: u32 = 128;
            const x = try eng.allocF32(M * K);
            defer x.deinit();
            const xc = try cpu_eng.allocF32(M * K);
            defer xc.deinit();
            const wf = try std.testing.allocator.alloc(f32, N * K);
            defer std.testing.allocator.free(wf);
            for (x.slice(f32)) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;
            @memcpy(xc.slice(f32), x.slice(f32));
            for (wf) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;
            const lb = try eng.createLinearFromF32(wf, N, K, null, true);
            defer lb.deinit();
            const lbc = try cpu_eng.createLinearFromF32(wf, N, K, null, true);
            defer lbc.deinit();
            const y = try eng.allocF32(M * N);
            defer y.deinit();
            const yc = try cpu_eng.allocF32(M * N);
            defer yc.deinit();
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                eng.linear(&enc, x, lb, y, M);
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }
            cpu_eng.linear(&cenc, xc, lbc, yc, M);
            try checkFiniteTol("mpp_gemm_bf16_64x128_x16", y.slice(f32), yc.slice(f32), 4e-2);
        }

        // TriAttn (odd T=73, D=32/64, starting & ending, unmasked & masked)
        for ([_]u32{ 32, 64 }) |D| {
            const T: u32 = 73;
            const H: u32 = 2;
            const n = T * T * H * D;
            const q = try eng.allocF32(n);
            defer q.deinit();
            const k = try eng.allocF32(n);
            defer k.deinit();
            const v = try eng.allocF32(n);
            defer v.deinit();
            const g = try eng.allocF32(n);
            defer g.deinit();
            const b = try eng.allocF32(T * T * H);
            defer b.deinit();
            const pm = try eng.allocF32(T * T);
            defer pm.deinit();
            const o = try eng.allocF32(n);
            defer o.deinit();
            const qc = try cpu_eng.allocF32(n);
            defer qc.deinit();
            const kc = try cpu_eng.allocF32(n);
            defer kc.deinit();
            const vc = try cpu_eng.allocF32(n);
            defer vc.deinit();
            const gc = try cpu_eng.allocF32(n);
            defer gc.deinit();
            const bc = try cpu_eng.allocF32(T * T * H);
            defer bc.deinit();
            const pmc = try cpu_eng.allocF32(T * T);
            defer pmc.deinit();
            const oc = try cpu_eng.allocF32(n);
            defer oc.deinit();
            for (q.slice(f32)) |*x| x.* = (rng.float(f32) - 0.5) * 0.8;
            for (k.slice(f32)) |*x| x.* = (rng.float(f32) - 0.5) * 0.8;
            for (v.slice(f32)) |*x| x.* = (rng.float(f32) - 0.5) * 0.8;
            for (g.slice(f32)) |*x| x.* = (rng.float(f32) - 0.5) * 1.2;
            for (b.slice(f32)) |*x| x.* = (rng.float(f32) - 0.5) * 0.8;
            for (pm.slice(f32), 0..) |*x, idx| x.* = if (idx % 7 == 0) 0.0 else 1.0;
            @memcpy(qc.slice(f32), q.slice(f32));
            @memcpy(kc.slice(f32), k.slice(f32));
            @memcpy(vc.slice(f32), v.slice(f32));
            @memcpy(gc.slice(f32), g.slice(f32));
            @memcpy(bc.slice(f32), b.slice(f32));
            @memcpy(pmc.slice(f32), pm.slice(f32));

            for ([_]bool{ true, false }) |starting| {
                for ([_]bool{ false, true }) |masked| {
                    {
                        const cb = try eng.dev.commandBuffer(&eng.diag);
                        const enc = try cb.encoder(&eng.diag);
                        eng.triAttnMasked(&enc, q, k, v, g, b, if (masked) pm else null, o, T, H, D, starting);
                        enc.end();
                        cb.commit();
                        try cb.wait(&eng.diag);
                    }
                    cpu_eng.triAttnMasked(&cenc, qc, kc, vc, gc, bc, if (masked) pmc else null, oc, T, H, D, starting);
                    try checkFiniteTol("mpp_tri_attn_bf16", o.slice(f32), oc.slice(f32), 3e-2);
                }
            }
        }

        // sdpa_pair_bias_gated (odd T=73, D=32/64)
        for ([_]u32{ 32, 64 }) |D| {
            const T: u32 = 73;
            const H: u32 = 4;
            const n = T * H * D;
            const q = try eng.allocF32(n);
            defer q.deinit();
            const k = try eng.allocF32(n);
            defer k.deinit();
            const v = try eng.allocF32(n);
            defer v.deinit();
            const g = try eng.allocF32(n);
            defer g.deinit();
            const b = try eng.allocF32(T * T * H);
            defer b.deinit();
            const o = try eng.allocF32(n);
            defer o.deinit();
            const qc = try cpu_eng.allocF32(n);
            defer qc.deinit();
            const kc = try cpu_eng.allocF32(n);
            defer kc.deinit();
            const vc = try cpu_eng.allocF32(n);
            defer vc.deinit();
            const gc = try cpu_eng.allocF32(n);
            defer gc.deinit();
            const bc = try cpu_eng.allocF32(T * T * H);
            defer bc.deinit();
            const oc = try cpu_eng.allocF32(n);
            defer oc.deinit();
            for (q.slice(f32)) |*x| x.* = (rng.float(f32) - 0.5) * 0.8;
            for (k.slice(f32)) |*x| x.* = (rng.float(f32) - 0.5) * 0.8;
            for (v.slice(f32)) |*x| x.* = (rng.float(f32) - 0.5) * 0.8;
            for (g.slice(f32)) |*x| x.* = (rng.float(f32) - 0.5) * 1.2;
            for (b.slice(f32)) |*x| x.* = (rng.float(f32) - 0.5) * 0.8;
            @memcpy(qc.slice(f32), q.slice(f32));
            @memcpy(kc.slice(f32), k.slice(f32));
            @memcpy(vc.slice(f32), v.slice(f32));
            @memcpy(gc.slice(f32), g.slice(f32));
            @memcpy(bc.slice(f32), b.slice(f32));
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                eng.sdpaPairBiasGated(&enc, q, k, v, g, b, o, T, H, D, H, 0);
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }
            cpu_eng.sdpaPairBiasGated(&cenc, qc, kc, vc, gc, bc, oc, T, H, D, H, 0);
            try checkFiniteTol("mpp_sdpa_pair_bias_gated_bf16", o.slice(f32), oc.slice(f32), 3e-2);
        }
    }

    // 6. End-to-End BF16 Pairformer kernels: layer_norm_f32_to_bf16, swiglu_split_bf16,
    //    triMulFusedBf16, sigmoid_mul_add_bf16, gemmBf16X16 (y16 & N=4), triAttnQkvgBf16 (BM=32/64)
    if (eng.has_mpp and eng.p_mpp_gemm_bf16_x16_y16_nt.obj != null and eng.p_layer_norm_f32_to_bf16.obj != null) {
        const BfConv = struct {
            fn toBf16(x: f32) u16 {
                const bits: u32 = @bitCast(x);
                const r_bit: u32 = 0x7fff + ((bits >> 16) & 1);
                return @truncate((bits +% r_bit) >> 16);
            }
            fn toF32(b: u16) f32 {
                return @bitCast(@as(u32, b) << 16);
            }
            fn unpackSlice(alloc: std.mem.Allocator, src: []const u16) ![]f32 {
                const out = try alloc.alloc(f32, src.len);
                for (src, 0..) |b, i| out[i] = toF32(b);
                return out;
            }
        };
        const alloc = std.testing.allocator;
        eng.bf16_mode = true;
        defer eng.bf16_mode = false;

        // 6a. layer_norm_f32_to_bf16 (dim=128 fast path & dim=384 multi-simdgroup)
        for ([_]u32{ 128, 384 }) |dim| {
            const rows: u32 = 17;
            const n = rows * dim;
            const x = try eng.allocF32(n);
            defer x.deinit();
            const w = try eng.allocF32(dim);
            defer w.deinit();
            const b = try eng.allocF32(dim);
            defer b.deinit();
            const yb = try eng.dev.bufferUninit(n * 2, &eng.diag);
            defer yb.deinit();
            const xc = try cpu_eng.allocF32(n);
            defer xc.deinit();
            const wc = try cpu_eng.allocF32(dim);
            defer wc.deinit();
            const bc = try cpu_eng.allocF32(dim);
            defer bc.deinit();
            const yc = try cpu_eng.allocF32(n);
            defer yc.deinit();
            for (x.slice(f32)) |*v| v.* = (rng.float(f32) - 0.5) * 3.0;
            for (w.slice(f32)) |*v| v.* = (rng.float(f32) - 0.5) * 1.5;
            for (b.slice(f32)) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;
            @memcpy(xc.slice(f32), x.slice(f32));
            @memcpy(wc.slice(f32), w.slice(f32));
            @memcpy(bc.slice(f32), b.slice(f32));
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                eng.layerNormToBf16(&enc, x, w, b, yb, rows, dim, 1e-5);
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }
            cpu_eng.layerNorm(&cenc, xc, wc, bc, yc, rows, dim, 1e-5);
            const yf = try BfConv.unpackSlice(alloc, yb.slice(u16)[0..n]);
            defer alloc.free(yf);
            try checkFiniteTol("layer_norm_f32_to_bf16", yf, yc.slice(f32), 2.5e-2);
        }

        // 6b. swiglu_split_bf16
        {
            const rows: u32 = 33;
            const half_d: u32 = 131;
            const xb = try eng.dev.bufferUninit(rows * 2 * half_d * 2, &eng.diag);
            defer xb.deinit();
            const ob = try eng.dev.bufferUninit(rows * half_d * 2, &eng.diag);
            defer ob.deinit();
            const ref = try alloc.alloc(f32, rows * half_d);
            defer alloc.free(ref);
            for (0..rows) |row| {
                for (0..half_d) |j| {
                    const va = (rng.float(f32) - 0.5) * 3.0;
                    const vb = (rng.float(f32) - 0.5) * 3.0;
                    xb.slice(u16)[row * 2 * half_d + j] = BfConv.toBf16(va);
                    xb.slice(u16)[row * 2 * half_d + half_d + j] = BfConv.toBf16(vb);
                    const a_q = BfConv.toF32(xb.slice(u16)[row * 2 * half_d + j]);
                    const b_q = BfConv.toF32(xb.slice(u16)[row * 2 * half_d + half_d + j]);
                    ref[row * half_d + j] = (a_q / (1.0 + @exp(-a_q))) * b_q;
                }
            }
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                eng.swigluSplitBf16(&enc, xb, ob, rows, half_d);
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }
            const of = try BfConv.unpackSlice(alloc, ob.slice(u16)[0 .. rows * half_d]);
            defer alloc.free(of);
            try checkFiniteTol("swiglu_split_bf16", of, ref, 3e-2);
        }

        // 6c. sigmoid_mul_add_bf16
        {
            const n: u32 = 1029;
            const dst = try eng.allocF32(n);
            defer dst.deinit();
            const gb = try eng.dev.bufferUninit(n * 2, &eng.diag);
            defer gb.deinit();
            const vb = try eng.dev.bufferUninit(n * 2, &eng.diag);
            defer vb.deinit();
            const ref = try alloc.alloc(f32, n);
            defer alloc.free(ref);
            for (0..n) |i| {
                const d0 = (rng.float(f32) - 0.5) * 2.0;
                const g0 = (rng.float(f32) - 0.5) * 4.0;
                const v0 = (rng.float(f32) - 0.5) * 2.0;
                dst.slice(f32)[i] = d0;
                gb.slice(u16)[i] = BfConv.toBf16(g0);
                vb.slice(u16)[i] = BfConv.toBf16(v0);
                const gq = BfConv.toF32(gb.slice(u16)[i]);
                const vq = BfConv.toF32(vb.slice(u16)[i]);
                ref[i] = d0 + (1.0 / (1.0 + @exp(-gq))) * vq;
            }
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                eng.sigmoidMulAddBf16(&enc, dst, gb, vb, n);
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }
            try checkFiniteTol("sigmoid_mul_add_bf16", dst.slice(f32)[0..n], ref, 1e-4);
        }

        // 6d. gemmBf16X16 BF16 output + N=4 linear_b shape
        for ([_]struct { M: u32, N: u32, K: u32, out_bf16: bool }{
            .{ .M = 130, .N = 4, .K = 128, .out_bf16 = false },
            .{ .M = 2048, .N = 512, .K = 128, .out_bf16 = true },
        }) |sh| {
            const xb = try eng.dev.bufferUninit(sh.M * sh.K * 2, &eng.diag);
            defer xb.deinit();
            const xc = try cpu_eng.allocF32(sh.M * sh.K);
            defer xc.deinit();
            const wf = try alloc.alloc(f32, sh.N * sh.K);
            defer alloc.free(wf);
            for (0..sh.M * sh.K) |i| {
                const v = (rng.float(f32) - 0.5) * 0.5;
                const b16 = BfConv.toBf16(v);
                xb.slice(u16)[i] = b16;
                xc.slice(f32)[i] = BfConv.toF32(b16);
            }
            for (wf) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;
            const lb = try eng.createLinearFromF32(wf, sh.N, sh.K, null, true);
            defer lb.deinit();
            const lbc = try cpu_eng.createLinearFromF32(wf, sh.N, sh.K, null, true);
            defer lbc.deinit();
            const y = try eng.allocF32(sh.M * sh.N);
            defer y.deinit();
            const yc = try cpu_eng.allocF32(sh.M * sh.N);
            defer yc.deinit();
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                eng.gemmBf16X16(&enc, xb, lb.w, null, y, sh.M, sh.N, sh.K, sh.out_bf16, false);
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }
            cpu_eng.linear(&cenc, xc, lbc, yc, sh.M);
            if (sh.out_bf16) {
                const yf = try BfConv.unpackSlice(alloc, y.slice(u16)[0 .. sh.M * sh.N]);
                defer alloc.free(yf);
                try checkFiniteTol("gemmBf16X16_y16", yf, yc.slice(f32), 4e-2);
            } else {
                try checkFiniteTol("gemmBf16X16_n4", y.slice(f32)[0 .. sh.M * sh.N], yc.slice(f32), 3e-2);
            }
        }

        // 6e. triMulFusedBf16 (outgoing/incoming, unmasked/masked, odd C=37 and C=128)
        for ([_]struct { T: u32, C: u32 }{ .{ .T = 41, .C = 37 }, .{ .T = 64, .C = 128 } }) |tc| {
            const TT = tc.T * tc.T;
            const pg_b = try eng.dev.bufferUninit(TT * 4 * tc.C * 2, &eng.diag);
            defer pg_b.deinit();
            const pm = try eng.allocF32(TT);
            defer pm.deinit();
            const nw = try eng.allocF32(tc.C);
            defer nw.deinit();
            const nb = try eng.allocF32(tc.C);
            defer nb.deinit();
            const out_b = try eng.dev.bufferUninit(TT * tc.C * 2, &eng.diag);
            defer out_b.deinit();

            const p_c = try cpu_eng.allocF32(TT * 2 * tc.C);
            defer p_c.deinit();
            const g_c = try cpu_eng.allocF32(TT * 2 * tc.C);
            defer g_c.deinit();
            const pm_c = try cpu_eng.allocF32(TT);
            defer pm_c.deinit();
            const tmp1_c = try cpu_eng.allocF32(TT * tc.C);
            defer tmp1_c.deinit();
            const out_c = try cpu_eng.allocF32(TT * tc.C);
            defer out_c.deinit();
            const nw_c = try cpu_eng.allocF32(tc.C);
            defer nw_c.deinit();
            const nb_c = try cpu_eng.allocF32(tc.C);
            defer nb_c.deinit();

            for (0..TT) |p| {
                for (0..2 * tc.C) |c| {
                    const vp = (rng.float(f32) - 0.5) * 0.6;
                    const vg = (rng.float(f32) - 0.5) * 1.4;
                    const bp = BfConv.toBf16(vp);
                    const bg = BfConv.toBf16(vg);
                    pg_b.slice(u16)[p * 4 * tc.C + c] = bp;
                    pg_b.slice(u16)[p * 4 * tc.C + 2 * tc.C + c] = bg;
                    p_c.slice(f32)[p * 2 * tc.C + c] = BfConv.toF32(bp);
                    g_c.slice(f32)[p * 2 * tc.C + c] = BfConv.toF32(bg);
                }
                const mval: f32 = if (p % 7 == 0) 0.0 else 1.0;
                pm.slice(f32)[p] = mval;
                pm_c.slice(f32)[p] = mval;
            }
            for (0..tc.C) |c| {
                const wv = (rng.float(f32) - 0.5) * 1.5;
                const bv = (rng.float(f32) - 0.5) * 0.4;
                nw.slice(f32)[c] = wv;
                nb.slice(f32)[c] = bv;
                nw_c.slice(f32)[c] = wv;
                nb_c.slice(f32)[c] = bv;
            }

            for ([_]bool{ true, false }) |outgoing| {
                for ([_]bool{ false, true }) |masked| {
                    const ok = blk: {
                        const cb = try eng.dev.commandBuffer(&eng.diag);
                        const enc = try cb.encoder(&eng.diag);
                        const res = eng.triMulFusedBf16(&enc, pg_b, if (masked) pm else null, nw, nb, out_b, tc.T, tc.C, outgoing, 1e-5);
                        enc.end();
                        cb.commit();
                        try cb.wait(&eng.diag);
                        break :blk res;
                    };
                    try std.testing.expect(ok);
                    cpu_eng.sigmoidMul(&cenc, g_c, p_c, p_c, TT * 2 * tc.C);
                    if (masked) cpu_eng.chaiMaskRows(&cenc, p_c, pm_c, TT, 2 * tc.C);
                    cpu_eng.triMulPacked(&cenc, p_c, tmp1_c, tc.T, tc.C, outgoing);
                    cpu_eng.layerNorm(&cenc, tmp1_c, nw_c, nb_c, out_c, TT, tc.C, 1e-5);
                    // Undo in-place p_c mutation for next iteration by rebuilding p_c
                    for (0..TT) |p| {
                        for (0..2 * tc.C) |c| {
                            p_c.slice(f32)[p * 2 * tc.C + c] = BfConv.toF32(pg_b.slice(u16)[p * 4 * tc.C + c]);
                        }
                    }
                    const of = try BfConv.unpackSlice(alloc, out_b.slice(u16)[0 .. TT * tc.C]);
                    defer alloc.free(of);
                    try checkFiniteTol("triMulFusedBf16", of, out_c.slice(f32), 5e-2);
                }
            }
        }

        // 6f. triAttnQkvgBf16 (BM=32 & BM=64 for D=32, BM=32 for D=64, starting/ending, unmasked/masked)
        const prev_bm = eng.tri_attn_bm64;
        defer eng.tri_attn_bm64 = prev_bm;
        for ([_]struct { D: u32, bm64: bool }{
            .{ .D = 32, .bm64 = false },
            .{ .D = 32, .bm64 = true },
            .{ .D = 64, .bm64 = false },
        }) |cfg| {
            eng.tri_attn_bm64 = cfg.bm64;
            const T: u32 = 73;
            const H: u32 = 2;
            const HD = H * cfg.D;
            const n = T * T * HD;
            const qkvg = try eng.dev.bufferUninit(n * 4 * 2, &eng.diag);
            defer qkvg.deinit();
            const b = try eng.allocF32(T * T * H);
            defer b.deinit();
            const pm = try eng.allocF32(T * T);
            defer pm.deinit();
            const ob = try eng.dev.bufferUninit(n * 2, &eng.diag);
            defer ob.deinit();

            const qc = try cpu_eng.allocF32(n);
            defer qc.deinit();
            const kc = try cpu_eng.allocF32(n);
            defer kc.deinit();
            const vc = try cpu_eng.allocF32(n);
            defer vc.deinit();
            const gc = try cpu_eng.allocF32(n);
            defer gc.deinit();
            const bc = try cpu_eng.allocF32(T * T * H);
            defer bc.deinit();
            const pmc = try cpu_eng.allocF32(T * T);
            defer pmc.deinit();
            const oc = try cpu_eng.allocF32(n);
            defer oc.deinit();

            for (0..T * T) |p| {
                for (0..HD) |j| {
                    const qv = BfConv.toBf16((rng.float(f32) - 0.5) * 0.8);
                    const kv = BfConv.toBf16((rng.float(f32) - 0.5) * 0.8);
                    const vv = BfConv.toBf16((rng.float(f32) - 0.5) * 0.8);
                    const gv = BfConv.toBf16((rng.float(f32) - 0.5) * 1.2);
                    qkvg.slice(u16)[p * 4 * HD + j] = qv;
                    qkvg.slice(u16)[p * 4 * HD + HD + j] = kv;
                    qkvg.slice(u16)[p * 4 * HD + 2 * HD + j] = vv;
                    qkvg.slice(u16)[p * 4 * HD + 3 * HD + j] = gv;
                    qc.slice(f32)[p * HD + j] = BfConv.toF32(qv);
                    kc.slice(f32)[p * HD + j] = BfConv.toF32(kv);
                    vc.slice(f32)[p * HD + j] = BfConv.toF32(vv);
                    gc.slice(f32)[p * HD + j] = BfConv.toF32(gv);
                }
                const mval: f32 = if (p % 7 == 0) 0.0 else 1.0;
                pm.slice(f32)[p] = mval;
                pmc.slice(f32)[p] = mval;
            }
            for (b.slice(f32), 0..) |*x, i| {
                const bv = (rng.float(f32) - 0.5) * 0.8;
                x.* = bv;
                bc.slice(f32)[i] = bv;
            }
            for ([_]bool{ true, false }) |starting| {
                for ([_]bool{ false, true }) |masked| {
                    const ok = blk: {
                        const cb = try eng.dev.commandBuffer(&eng.diag);
                        const enc = try cb.encoder(&eng.diag);
                        const res = eng.triAttnQkvgBf16(&enc, qkvg, b, if (masked) pm else null, ob, T, H, cfg.D, starting);
                        enc.end();
                        cb.commit();
                        try cb.wait(&eng.diag);
                        break :blk res;
                    };
                    try std.testing.expect(ok);
                    cpu_eng.triAttnMasked(&cenc, qc, kc, vc, gc, bc, if (masked) pmc else null, oc, T, H, cfg.D, starting);
                    const of = try BfConv.unpackSlice(alloc, ob.slice(u16)[0..n]);
                    defer alloc.free(of);
                    try checkFiniteTol("triAttnQkvgBf16", of, oc.slice(f32), 4e-2);
                }
            }
        }
    }

    // 7. Metal 4 v4 kernels: pair_bias_bf16, tri_attn_v3 (16x64 & 32x32), gemm_swiglu_bf16,
    //    gemm_tri_gate_bf16, triMulFusedV4Bf16, gemmTriDualAddBf16 (+emit_ln), gemmAccumLnBf16 (dual emit_ln)
    if (eng.has_mpp and eng.p_metal_pair_bias_bf16.obj != null and eng.p_mpp_tri_attn_v3_bf16_d32_16x64_nt.obj != null and
        eng.p_mpp_gemm_swiglu_bf16_32x256.obj != null and eng.p_mpp_gemm_tri_gate_bf16_64x128.obj != null and
        eng.p_mpp_gemm_tri_dual_add_bf16_64x128.obj != null and eng.p_mpp_gemm_bf16_64x128_x16_accum_ln_nt.obj != null)
    {
        const BfConv = struct {
            fn toBf16(x: f32) u16 {
                const bits: u32 = @bitCast(x);
                const r_bit: u32 = 0x7fff + ((bits >> 16) & 1);
                return @truncate((bits +% r_bit) >> 16);
            }
            fn toF32(b: u16) f32 {
                return @bitCast(@as(u32, b) << 16);
            }
            fn unpackSlice(alloc: std.mem.Allocator, src: []const u16) ![]f32 {
                const out = try alloc.alloc(f32, src.len);
                for (src, 0..) |b, i| out[i] = toF32(b);
                return out;
            }
        };
        const alloc = std.testing.allocator;
        eng.bf16_mode = true;
        defer eng.bf16_mode = false;

        // 7a. metal_pair_bias_bf16 (H=4 and H=16, swap=false/true, odd T=73, check -inf padding)
        for ([_]u32{ 4, 16 }) |H| {
            const T: u32 = 73;
            const C: u32 = 128;
            const stride = std.mem.alignForward(u32, T, 64);
            const xb = try eng.dev.bufferUninit(T * T * C * 2, &eng.diag);
            defer xb.deinit();
            const wf = try alloc.alloc(f32, H * C);
            defer alloc.free(wf);
            const xc = try cpu_eng.allocF32(T * T * C);
            defer xc.deinit();
            for (0..T * T * C) |i| {
                const b16 = BfConv.toBf16((rng.float(f32) - 0.5) * 0.6);
                xb.slice(u16)[i] = b16;
                xc.slice(f32)[i] = BfConv.toF32(b16);
            }
            for (wf) |*v| v.* = (rng.float(f32) - 0.5) * 0.6;
            const wlb = try eng.createLinearFromF32(wf, H, C, null, true);
            defer wlb.deinit();
            const wlc = try cpu_eng.createLinearFromF32(wf, H, C, null, true);
            defer wlc.deinit();
            const ob = try eng.dev.bufferUninit(H * T * stride * 2, &eng.diag);
            defer ob.deinit();
            const ref_raw = try cpu_eng.allocF32(T * T * H);
            defer ref_raw.deinit();
            cpu_eng.linear(&cenc, xc, wlc, ref_raw, T * T);

            for ([_]bool{ false, true }) |swap| {
                {
                    const cb = try eng.dev.commandBuffer(&eng.diag);
                    const enc = try cb.encoder(&eng.diag);
                    eng.pairBiasBf16(&enc, xb, wlb.w, ob, T, C, H, stride, swap);
                    enc.end();
                    cb.commit();
                    try cb.wait(&eng.diag);
                }
                const ref = try alloc.alloc(f32, H * T * stride);
                defer alloc.free(ref);
                const got = try alloc.alloc(f32, H * T * stride);
                defer alloc.free(got);
                for (0..H) |h| {
                    for (0..T) |i| {
                        for (0..T) |j| {
                            const sr = if (swap) j else i;
                            const sc_j = if (swap) i else j;
                            const idx = (h * T + i) * stride + j;
                            ref[idx] = ref_raw.slice(f32)[(sr * T + sc_j) * H + h] * std.math.log2e;
                            got[idx] = BfConv.toF32(ob.slice(u16)[idx]);
                        }
                        for (T..stride) |j| {
                            const idx = (h * T + i) * stride + j;
                            const v = BfConv.toF32(ob.slice(u16)[idx]);
                            try std.testing.expect(v == -std.math.inf(f32));
                            ref[idx] = 0.0;
                            got[idx] = 0.0;
                        }
                    }
                }
                try checkFiniteTol("metal_pair_bias_bf16", got, ref, 3e-2);
            }
        }

        // 7b. mpp_tri_attn_v3_bf16 (16x64 and 32x32, D=32/64, starting/ending, unmasked _nt & masked _m)
        for ([_]struct { T: u32, D: u32, force32x32: bool }{
            .{ .T = 73, .D = 32, .force32x32 = false },
            .{ .T = 135, .D = 32, .force32x32 = true },
            .{ .T = 73, .D = 64, .force32x32 = false },
        }) |cfg| {
            const T = cfg.T;
            const H: u32 = 2;
            const HD = H * cfg.D;
            const stride = std.mem.alignForward(u32, T, 64);
            const n = T * T * HD;
            const qkvg = try eng.dev.bufferUninit(n * 4 * 2, &eng.diag);
            defer qkvg.deinit();
            const bias_b = try eng.dev.bufferUninit(H * T * stride * 2, &eng.diag);
            defer bias_b.deinit();
            const pm = try eng.allocF32(T * T);
            defer pm.deinit();
            const ob = try eng.dev.bufferUninit(n * 2, &eng.diag);
            defer ob.deinit();

            const qc = try cpu_eng.allocF32(n);
            defer qc.deinit();
            const kc = try cpu_eng.allocF32(n);
            defer kc.deinit();
            const vc = try cpu_eng.allocF32(n);
            defer vc.deinit();
            const gc = try cpu_eng.allocF32(n);
            defer gc.deinit();
            const bc = try cpu_eng.allocF32(T * T * H);
            defer bc.deinit();
            const pmc = try cpu_eng.allocF32(T * T);
            defer pmc.deinit();
            const oc = try cpu_eng.allocF32(n);
            defer oc.deinit();

            for (0..T * T) |p| {
                for (0..HD) |j| {
                    const qv = BfConv.toBf16((rng.float(f32) - 0.5) * 0.8);
                    const kv = BfConv.toBf16((rng.float(f32) - 0.5) * 0.8);
                    const vv = BfConv.toBf16((rng.float(f32) - 0.5) * 0.8);
                    const gv = BfConv.toBf16((rng.float(f32) - 0.5) * 1.2);
                    qkvg.slice(u16)[p * 4 * HD + j] = qv;
                    qkvg.slice(u16)[p * 4 * HD + HD + j] = kv;
                    qkvg.slice(u16)[p * 4 * HD + 2 * HD + j] = vv;
                    qkvg.slice(u16)[p * 4 * HD + 3 * HD + j] = gv;
                    qc.slice(f32)[p * HD + j] = BfConv.toF32(qv);
                    kc.slice(f32)[p * HD + j] = BfConv.toF32(kv);
                    vc.slice(f32)[p * HD + j] = BfConv.toF32(vv);
                    gc.slice(f32)[p * HD + j] = BfConv.toF32(gv);
                }
                const mval: f32 = if (p % 7 == 0) 0.0 else 1.0;
                pm.slice(f32)[p] = mval;
                pmc.slice(f32)[p] = mval;
            }
            for (bc.slice(f32)) |*v| v.* = (rng.float(f32) - 0.5) * 0.8;

            for ([_]bool{ true, false }) |starting| {
                // Fill bias_b in [H, T, stride] layout (transposed when !starting), -inf padded
                for (0..H) |h| {
                    for (0..T) |i| {
                        for (0..T) |j| {
                            const sr = if (starting) i else j;
                            const sc_j = if (starting) j else i;
                            bias_b.slice(u16)[(h * T + i) * stride + j] = BfConv.toBf16(bc.slice(f32)[(sr * T + sc_j) * H + h] * std.math.log2e);
                        }
                        for (T..stride) |j| {
                            bias_b.slice(u16)[(h * T + i) * stride + j] = BfConv.toBf16(-std.math.inf(f32));
                        }
                    }
                }
                for ([_]bool{ false, true }) |masked| {
                    {
                        const cb = try eng.dev.commandBuffer(&eng.diag);
                        const enc = try cb.encoder(&eng.diag);
                        if (cfg.force32x32) {
                            const mp = if (masked) eng.p_mpp_tri_attn_v3_bf16_d32_32x32_m else eng.p_mpp_tri_attn_v3_bf16_d32_32x32_nt;
                            enc.setPipeline(mp);
                            enc.setBuffer(qkvg, 0, 0);
                            enc.setBuffer(bias_b, 0, 1);
                            enc.setBuffer(ob, 0, 2);
                            enc.setValue(TriAttnV3Params{ .T = T, .H = H, .D = cfg.D, .bias_stride = stride, .scale_log2e = (1.0 / @sqrt(@as(f32, @floatFromInt(cfg.D)))) * std.math.log2e, .starting = @intFromBool(starting), .has_mask = @intFromBool(masked) }, 3);
                            enc.setBuffer(if (masked) pm else eng.dummy, 0, 4);
                            enc.dispatchGroups(.{ .width = (T + 127) / 128, .height = T, .depth = H }, .{ .width = 128 });
                        } else {
                            const ok = eng.triAttnV3Bf16(&enc, qkvg, bias_b, if (masked) pm else null, ob, T, H, cfg.D, stride, starting);
                            try std.testing.expect(ok);
                        }
                        enc.end();
                        cb.commit();
                        try cb.wait(&eng.diag);
                    }
                    cpu_eng.triAttnMasked(&cenc, qc, kc, vc, gc, bc, if (masked) pmc else null, oc, T, H, cfg.D, starting);
                    const of = try BfConv.unpackSlice(alloc, ob.slice(u16)[0..n]);
                    defer alloc.free(of);
                    try checkFiniteTol("mpp_tri_attn_v3_bf16", of, oc.slice(f32), 4e-2);
                }
            }
        }

        // 7c. mpp_gemm_swiglu_bf16 (32x256 and 64x128, odd M=73 and M=2048)
        for ([_]struct { M: u32, H: u32, K: u32 }{
            .{ .M = 73, .H = 512, .K = 128 },
            .{ .M = 2048, .H = 120, .K = 128 },
        }) |sh| {
            const xb = try eng.dev.bufferUninit(sh.M * sh.K * 2, &eng.diag);
            defer xb.deinit();
            const xc = try cpu_eng.allocF32(sh.M * sh.K);
            defer xc.deinit();
            const w1f = try alloc.alloc(f32, sh.H * sh.K);
            defer alloc.free(w1f);
            const w2f = try alloc.alloc(f32, sh.H * sh.K);
            defer alloc.free(w2f);
            for (0..sh.M * sh.K) |i| {
                const b16 = BfConv.toBf16((rng.float(f32) - 0.5) * 0.5);
                xb.slice(u16)[i] = b16;
                xc.slice(f32)[i] = BfConv.toF32(b16);
            }
            for (w1f) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;
            for (w2f) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;
            const l1 = try eng.createLinearFromF32(w1f, sh.H, sh.K, null, true);
            defer l1.deinit();
            const l2 = try eng.createLinearFromF32(w2f, sh.H, sh.K, null, true);
            defer l2.deinit();
            const l1c = try cpu_eng.createLinearFromF32(w1f, sh.H, sh.K, null, true);
            defer l1c.deinit();
            const l2c = try cpu_eng.createLinearFromF32(w2f, sh.H, sh.K, null, true);
            defer l2c.deinit();
            const wp = (try eng.packSwigluBf16Weights(l1.w, l2.w, sh.H, sh.K)).?;
            defer wp.deinit();
            const ob = try eng.dev.bufferUninit(sh.M * sh.H * 2, &eng.diag);
            defer ob.deinit();
            const h1c = try cpu_eng.allocF32(sh.M * sh.H);
            defer h1c.deinit();
            const h2c = try cpu_eng.allocF32(sh.M * sh.H);
            defer h2c.deinit();
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                eng.gemmSwigluBf16(&enc, xb, wp, ob, sh.M, sh.H, sh.K);
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }
            cpu_eng.linear(&cenc, xc, l1c, h1c, sh.M);
            cpu_eng.linear(&cenc, xc, l2c, h2c, sh.M);
            cpu_eng.siluMul(&cenc, h1c, h2c, h1c, sh.M * sh.H);
            const of = try BfConv.unpackSlice(alloc, ob.slice(u16)[0 .. sh.M * sh.H]);
            defer alloc.free(of);
            try checkFiniteTol("mpp_gemm_swiglu_bf16", of, h1c.slice(f32), 4e-2);
        }

        // 7d. mpp_gemm_tri_gate_bf16 + mpp_tri_mul_batched_bf16_y16 + metal_tri_ch_bf16_ln_to_bf16
        for ([_]struct { T: u32, C: u32 }{ .{ .T = 41, .C = 64 }, .{ .T = 64, .C = 128 } }) |tc| {
            const TT = tc.T * tc.T;
            const C = tc.C;
            const znb = try eng.dev.bufferUninit(TT * C * 2, &eng.diag);
            defer znb.deinit();
            const znc = try cpu_eng.allocF32(TT * C);
            defer znc.deinit();
            const wpf = try alloc.alloc(f32, 2 * C * C);
            defer alloc.free(wpf);
            const wgf = try alloc.alloc(f32, 2 * C * C);
            defer alloc.free(wgf);
            for (0..TT * C) |i| {
                const b16 = BfConv.toBf16((rng.float(f32) - 0.5) * 0.5);
                znb.slice(u16)[i] = b16;
                znc.slice(f32)[i] = BfConv.toF32(b16);
            }
            for (wpf) |*v| v.* = (rng.float(f32) - 0.5) * 0.4;
            for (wgf) |*v| v.* = (rng.float(f32) - 0.5) * 0.6;
            const lp = try eng.createLinearFromF32(wpf, 2 * C, C, null, true);
            defer lp.deinit();
            const lg = try eng.createLinearFromF32(wgf, 2 * C, C, null, true);
            defer lg.deinit();
            const lpc = try cpu_eng.createLinearFromF32(wpf, 2 * C, C, null, true);
            defer lpc.deinit();
            const lgc = try cpu_eng.createLinearFromF32(wgf, 2 * C, C, null, true);
            defer lgc.deinit();
            const wq = (try eng.packTriGateBf16Weights(lp.w, lg.w, C)).?;
            defer wq.deinit();
            const pm = try eng.allocF32(TT);
            defer pm.deinit();
            const pmc = try cpu_eng.allocF32(TT);
            defer pmc.deinit();
            for (0..TT) |i| {
                const m: f32 = if (i % 7 == 0) 0.0 else 1.0;
                pm.slice(f32)[i] = m;
                pmc.slice(f32)[i] = m;
            }
            const nw = try eng.allocF32(C);
            defer nw.deinit();
            const nb = try eng.allocF32(C);
            defer nb.deinit();
            const nwc = try cpu_eng.allocF32(C);
            defer nwc.deinit();
            const nbc = try cpu_eng.allocF32(C);
            defer nbc.deinit();
            for (0..C) |c| {
                const wv = (rng.float(f32) - 0.5) * 1.5;
                const bv = (rng.float(f32) - 0.5) * 0.4;
                nw.slice(f32)[c] = wv;
                nb.slice(f32)[c] = bv;
                nwc.slice(f32)[c] = wv;
                nbc.slice(f32)[c] = bv;
            }
            const out_b = try eng.dev.bufferUninit(TT * C * 2, &eng.diag);
            defer out_b.deinit();
            const pc = try cpu_eng.allocF32(TT * 2 * C);
            defer pc.deinit();
            const gc = try cpu_eng.allocF32(TT * 2 * C);
            defer gc.deinit();
            const tmpc = try cpu_eng.allocF32(TT * C);
            defer tmpc.deinit();
            const outc = try cpu_eng.allocF32(TT * C);
            defer outc.deinit();

            for ([_]bool{ true, false }) |outgoing| {
                for ([_]bool{ false, true }) |masked| {
                    const ok = blk: {
                        const cb = try eng.dev.commandBuffer(&eng.diag);
                        const enc = try cb.encoder(&eng.diag);
                        const res = eng.triMulFusedV4Bf16(&enc, znb, wq, if (masked) pm else null, nw, nb, out_b, tc.T, C, outgoing, 1e-5);
                        enc.end();
                        cb.commit();
                        try cb.wait(&eng.diag);
                        break :blk res;
                    };
                    try std.testing.expect(ok);
                    cpu_eng.linear(&cenc, znc, lpc, pc, TT);
                    cpu_eng.linear(&cenc, znc, lgc, gc, TT);
                    cpu_eng.sigmoidMul(&cenc, gc, pc, pc, TT * 2 * C);
                    if (masked) cpu_eng.chaiMaskRows(&cenc, pc, pmc, TT, 2 * C);
                    cpu_eng.triMulPacked(&cenc, pc, tmpc, tc.T, C, outgoing);
                    cpu_eng.layerNorm(&cenc, tmpc, nwc, nbc, outc, TT, C, 1e-5);
                    const of = try BfConv.unpackSlice(alloc, out_b.slice(u16)[0 .. TT * C]);
                    defer alloc.free(of);
                    try checkFiniteTol("triMulFusedV4Bf16", of, outc.slice(f32), 6e-2);
                }
            }
        }

        // 7e. mpp_gemm_tri_dual_add_bf16_64x128 (with & without emit_ln)
        {
            const M: u32 = 135;
            const C: u32 = 128;
            const xgb = try eng.dev.bufferUninit(M * C * 2, &eng.diag);
            defer xgb.deinit();
            const xvb = try eng.dev.bufferUninit(M * C * 2, &eng.diag);
            defer xvb.deinit();
            const xgc = try cpu_eng.allocF32(M * C);
            defer xgc.deinit();
            const xvc = try cpu_eng.allocF32(M * C);
            defer xvc.deinit();
            const wgf = try alloc.alloc(f32, C * C);
            defer alloc.free(wgf);
            const wvf = try alloc.alloc(f32, C * C);
            defer alloc.free(wvf);
            for (0..M * C) |i| {
                const bg = BfConv.toBf16((rng.float(f32) - 0.5) * 0.6);
                const bv = BfConv.toBf16((rng.float(f32) - 0.5) * 0.6);
                xgb.slice(u16)[i] = bg;
                xvb.slice(u16)[i] = bv;
                xgc.slice(f32)[i] = BfConv.toF32(bg);
                xvc.slice(f32)[i] = BfConv.toF32(bv);
            }
            for (wgf) |*v| v.* = (rng.float(f32) - 0.5) * 0.4;
            for (wvf) |*v| v.* = (rng.float(f32) - 0.5) * 0.4;
            const lg = try eng.createLinearFromF32(wgf, C, C, null, true);
            defer lg.deinit();
            const lv = try eng.createLinearFromF32(wvf, C, C, null, true);
            defer lv.deinit();
            const lgc = try cpu_eng.createLinearFromF32(wgf, C, C, null, true);
            defer lgc.deinit();
            const lvc = try cpu_eng.createLinearFromF32(wvf, C, C, null, true);
            defer lvc.deinit();
            const z = try eng.allocF32(M * C);
            defer z.deinit();
            const zc = try cpu_eng.allocF32(M * C);
            defer zc.deinit();
            const nw = try eng.allocF32(C);
            defer nw.deinit();
            const nb = try eng.allocF32(C);
            defer nb.deinit();
            const nwc = try cpu_eng.allocF32(C);
            defer nwc.deinit();
            const nbc = try cpu_eng.allocF32(C);
            defer nbc.deinit();
            const ln_b = try eng.dev.bufferUninit(M * C * 2, &eng.diag);
            defer ln_b.deinit();
            const gc_out = try cpu_eng.allocF32(M * C);
            defer gc_out.deinit();
            const vc_out = try cpu_eng.allocF32(M * C);
            defer vc_out.deinit();
            const lnc = try cpu_eng.allocF32(M * C);
            defer lnc.deinit();
            for (0..M * C) |i| {
                const zv = (rng.float(f32) - 0.5) * 1.5;
                z.slice(f32)[i] = zv;
                zc.slice(f32)[i] = zv;
            }
            for (0..C) |c| {
                const wv = (rng.float(f32) - 0.5) * 1.2;
                const bv = (rng.float(f32) - 0.5) * 0.4;
                nw.slice(f32)[c] = wv;
                nb.slice(f32)[c] = bv;
                nwc.slice(f32)[c] = wv;
                nbc.slice(f32)[c] = bv;
            }
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                eng.gemmTriDualAddBf16(&enc, xgb, lg.w, xvb, lv.w, z, M, C, ln_b, nw, nb, 1e-5);
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }
            cpu_eng.linear(&cenc, xgc, lgc, gc_out, M);
            cpu_eng.linear(&cenc, xvc, lvc, vc_out, M);
            cpu_eng.sigmoidMulAdd(&cenc, zc, gc_out, vc_out, M * C);
            cpu_eng.layerNorm(&cenc, zc, nwc, nbc, lnc, M, C, 1e-5);
            try checkFiniteTol("tri_dual_add_z", z.slice(f32), zc.slice(f32), 3e-2);
            const lnf = try BfConv.unpackSlice(alloc, ln_b.slice(u16)[0 .. M * C]);
            defer alloc.free(lnf);
            try checkFiniteTol("tri_dual_add_ln", lnf, lnc.slice(f32), 4e-2);
        }

        // 7f. mpp_gemm_bf16_64x128_x16_accum_ln_nt (dual emitted LN)
        {
            const M: u32 = 135;
            const C: u32 = 128;
            const K: u32 = 512;
            const xb = try eng.dev.bufferUninit(M * K * 2, &eng.diag);
            defer xb.deinit();
            const xc = try cpu_eng.allocF32(M * K);
            defer xc.deinit();
            const wf = try alloc.alloc(f32, C * K);
            defer alloc.free(wf);
            for (0..M * K) |i| {
                const b16 = BfConv.toBf16((rng.float(f32) - 0.5) * 0.4);
                xb.slice(u16)[i] = b16;
                xc.slice(f32)[i] = BfConv.toF32(b16);
            }
            for (wf) |*v| v.* = (rng.float(f32) - 0.5) * 0.3;
            const lw = try eng.createLinearFromF32(wf, C, K, null, true);
            defer lw.deinit();
            const lwc = try cpu_eng.createLinearFromF32(wf, C, K, null, true);
            defer lwc.deinit();
            const z = try eng.allocF32(M * C);
            defer z.deinit();
            const zc = try cpu_eng.allocF32(M * C);
            defer zc.deinit();
            const nw1 = try eng.allocF32(C);
            defer nw1.deinit();
            const nb1 = try eng.allocF32(C);
            defer nb1.deinit();
            const nw2 = try eng.allocF32(C);
            defer nw2.deinit();
            const nb2 = try eng.allocF32(C);
            defer nb2.deinit();
            const ln1_b = try eng.dev.bufferUninit(M * C * 2, &eng.diag);
            defer ln1_b.deinit();
            const ln2_b = try eng.dev.bufferUninit(M * C * 2, &eng.diag);
            defer ln2_b.deinit();
            const ln1c = try cpu_eng.allocF32(M * C);
            defer ln1c.deinit();
            const ln2c = try cpu_eng.allocF32(M * C);
            defer ln2c.deinit();
            for (0..M * C) |i| {
                const zv = (rng.float(f32) - 0.5) * 1.5;
                z.slice(f32)[i] = zv;
                zc.slice(f32)[i] = zv;
            }
            for (0..C) |c| {
                nw1.slice(f32)[c] = (rng.float(f32) - 0.5) * 1.2;
                nb1.slice(f32)[c] = (rng.float(f32) - 0.5) * 0.4;
                nw2.slice(f32)[c] = (rng.float(f32) - 0.5) * 1.2;
                nb2.slice(f32)[c] = (rng.float(f32) - 0.5) * 0.4;
            }
            const nw1c = try cpu_eng.allocF32(C);
            defer nw1c.deinit();
            const nb1c = try cpu_eng.allocF32(C);
            defer nb1c.deinit();
            const nw2c = try cpu_eng.allocF32(C);
            defer nw2c.deinit();
            const nb2c = try cpu_eng.allocF32(C);
            defer nb2c.deinit();
            @memcpy(nw1c.slice(f32), nw1.slice(f32));
            @memcpy(nb1c.slice(f32), nb1.slice(f32));
            @memcpy(nw2c.slice(f32), nw2.slice(f32));
            @memcpy(nb2c.slice(f32), nb2.slice(f32));
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                eng.gemmAccumLnBf16(&enc, xb, lw.w, z, M, C, K, ln1_b, nw1, nb1, ln2_b, nw2, nb2, 1e-5);
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }
            cpu_eng.gemmNT(&cenc, xc, lwc.w, null, zc, M, C, K, true);
            cpu_eng.layerNorm(&cenc, zc, nw1c, nb1c, ln1c, M, C, 1e-5);
            cpu_eng.layerNorm(&cenc, zc, nw2c, nb2c, ln2c, M, C, 1e-5);
            try checkFiniteTol("accum_ln_z", z.slice(f32), zc.slice(f32), 3e-2);
            const l1f = try BfConv.unpackSlice(alloc, ln1_b.slice(u16)[0 .. M * C]);
            defer alloc.free(l1f);
            const l2f = try BfConv.unpackSlice(alloc, ln2_b.slice(u16)[0 .. M * C]);
            defer alloc.free(l2f);
            try checkFiniteTol("accum_ln_out1", l1f, ln1c.slice(f32), 4e-2);
            try checkFiniteTol("accum_ln_out2", l2f, ln2c.slice(f32), 4e-2);
        }

        // 8. Metal 4 TensorOps v5 unit tests
        // 8a. f32ToF16, f16ToF32, layerNormF16ToBf16
        {
            const rows: u32 = 33;
            const dim: u32 = 128;
            const n: u32 = rows * dim;
            const src = try eng.allocF32(n);
            defer src.deinit();
            const hbuf = try eng.dev.bufferUninit(n * 2, &eng.diag);
            defer hbuf.deinit();
            const rt = try eng.allocF32(n);
            defer rt.deinit();
            const lnb = try eng.dev.bufferUninit(n * 2, &eng.diag);
            defer lnb.deinit();
            const nw = try eng.allocF32(dim);
            defer nw.deinit();
            const nb = try eng.allocF32(dim);
            defer nb.deinit();
            const src_c = try cpu_eng.allocF32(n);
            defer src_c.deinit();
            const nwc = try cpu_eng.allocF32(dim);
            defer nwc.deinit();
            const nbc = try cpu_eng.allocF32(dim);
            defer nbc.deinit();
            const lnc = try cpu_eng.allocF32(n);
            defer lnc.deinit();
            for (0..n) |i| {
                const v = (rng.float(f32) - 0.5) * 3.0;
                src.slice(f32)[i] = v;
                src_c.slice(f32)[i] = @floatCast(@as(f16, @floatCast(v)));
            }
            for (0..dim) |c| {
                const wv = (rng.float(f32) - 0.5) * 1.2;
                const bv = (rng.float(f32) - 0.5) * 0.4;
                nw.slice(f32)[c] = wv;
                nb.slice(f32)[c] = bv;
                nwc.slice(f32)[c] = wv;
                nbc.slice(f32)[c] = bv;
            }
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                eng.f32ToF16(&enc, src, hbuf, n);
                eng.f16ToF32(&enc, hbuf, rt, n);
                eng.layerNormF16ToBf16(&enc, hbuf, nw, nb, lnb, rows, dim, 1e-5);
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }
            try checkFiniteTol("f32_f16_roundtrip", rt.slice(f32), src_c.slice(f32), 1e-5);
            cpu_eng.layerNorm(&cenc, src_c, nwc, nbc, lnc, rows, dim, 1e-5);
            const lnf = try BfConv.unpackSlice(alloc, lnb.slice(u16)[0..n]);
            defer alloc.free(lnf);
            try checkFiniteTol("ln_f16_to_bf16", lnf, lnc.slice(f32), 3e-2);
        }

        // 8b. halfz dual-add + accum-ln
        if (eng.p_mpp_gemm_tri_dual_add_bf16_halfz_64x128.obj != null and
            eng.p_mpp_gemm_bf16_64x128_x16_accum_ln_halfz_nt.obj != null)
        {
            const M: u32 = 135;
            const C: u32 = 128;
            const K: u32 = 512;
            const xgb = try eng.dev.bufferUninit(M * C * 2, &eng.diag);
            defer xgb.deinit();
            const xvb = try eng.dev.bufferUninit(M * C * 2, &eng.diag);
            defer xvb.deinit();
            const xgc = try cpu_eng.allocF32(M * C);
            defer xgc.deinit();
            const xvc = try cpu_eng.allocF32(M * C);
            defer xvc.deinit();
            const wgf = try alloc.alloc(f32, C * C);
            defer alloc.free(wgf);
            const wvf = try alloc.alloc(f32, C * C);
            defer alloc.free(wvf);
            for (0..M * C) |i| {
                const bg = BfConv.toBf16((rng.float(f32) - 0.5) * 0.6);
                const bv = BfConv.toBf16((rng.float(f32) - 0.5) * 0.6);
                xgb.slice(u16)[i] = bg;
                xvb.slice(u16)[i] = bv;
                xgc.slice(f32)[i] = BfConv.toF32(bg);
                xvc.slice(f32)[i] = BfConv.toF32(bv);
            }
            for (wgf) |*v| v.* = (rng.float(f32) - 0.5) * 0.4;
            for (wvf) |*v| v.* = (rng.float(f32) - 0.5) * 0.4;
            const lg = try eng.createLinearFromF32(wgf, C, C, null, true);
            defer lg.deinit();
            const lv = try eng.createLinearFromF32(wvf, C, C, null, true);
            defer lv.deinit();
            const lgc = try cpu_eng.createLinearFromF32(wgf, C, C, null, true);
            defer lgc.deinit();
            const lvc = try cpu_eng.createLinearFromF32(wvf, C, C, null, true);
            defer lvc.deinit();
            const zf = try eng.allocF32(M * C);
            defer zf.deinit();
            const zh = try eng.dev.bufferUninit(M * C * 2, &eng.diag);
            defer zh.deinit();
            const z_out = try eng.allocF32(M * C);
            defer z_out.deinit();
            const zc = try cpu_eng.allocF32(M * C);
            defer zc.deinit();
            const nw = try eng.allocF32(C);
            defer nw.deinit();
            const nb = try eng.allocF32(C);
            defer nb.deinit();
            const nwc = try cpu_eng.allocF32(C);
            defer nwc.deinit();
            const nbc = try cpu_eng.allocF32(C);
            defer nbc.deinit();
            const ln_b = try eng.dev.bufferUninit(M * C * 2, &eng.diag);
            defer ln_b.deinit();
            const gc_out = try cpu_eng.allocF32(M * C);
            defer gc_out.deinit();
            const vc_out = try cpu_eng.allocF32(M * C);
            defer vc_out.deinit();
            const lnc = try cpu_eng.allocF32(M * C);
            defer lnc.deinit();
            for (0..M * C) |i| {
                const zv = (rng.float(f32) - 0.5) * 1.5;
                zf.slice(f32)[i] = zv;
                zc.slice(f32)[i] = zv;
            }
            for (0..C) |c| {
                const wv = (rng.float(f32) - 0.5) * 1.2;
                const bv = (rng.float(f32) - 0.5) * 0.4;
                nw.slice(f32)[c] = wv;
                nb.slice(f32)[c] = bv;
                nwc.slice(f32)[c] = wv;
                nbc.slice(f32)[c] = bv;
            }
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                eng.f32ToF16(&enc, zf, zh, M * C);
                eng.gemmTriDualAddBf16HalfZ(&enc, xgb, lg.w, xvb, lv.w, zh, M, C, ln_b, nw, nb, 1e-5);
                eng.f16ToF32(&enc, zh, z_out, M * C);
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }
            cpu_eng.linear(&cenc, xgc, lgc, gc_out, M);
            cpu_eng.linear(&cenc, xvc, lvc, vc_out, M);
            cpu_eng.sigmoidMulAdd(&cenc, zc, gc_out, vc_out, M * C);
            cpu_eng.layerNorm(&cenc, zc, nwc, nbc, lnc, M, C, 1e-5);
            try checkFiniteTol("tri_dual_add_halfz_z", z_out.slice(f32), zc.slice(f32), 3e-2);
            const lnf = try BfConv.unpackSlice(alloc, ln_b.slice(u16)[0 .. M * C]);
            defer alloc.free(lnf);
            try checkFiniteTol("tri_dual_add_halfz_ln", lnf, lnc.slice(f32), 4e-2);

            const xb2 = try eng.dev.bufferUninit(M * K * 2, &eng.diag);
            defer xb2.deinit();
            const xc2 = try cpu_eng.allocF32(M * K);
            defer xc2.deinit();
            const wf2 = try alloc.alloc(f32, C * K);
            defer alloc.free(wf2);
            for (0..M * K) |i| {
                const b16 = BfConv.toBf16((rng.float(f32) - 0.5) * 0.4);
                xb2.slice(u16)[i] = b16;
                xc2.slice(f32)[i] = BfConv.toF32(b16);
            }
            for (wf2) |*v| v.* = (rng.float(f32) - 0.5) * 0.3;
            const lw2 = try eng.createLinearFromF32(wf2, C, K, null, true);
            defer lw2.deinit();
            const lw2c = try cpu_eng.createLinearFromF32(wf2, C, K, null, true);
            defer lw2c.deinit();
            const ln2_b = try eng.dev.bufferUninit(M * C * 2, &eng.diag);
            defer ln2_b.deinit();
            const ln2c = try cpu_eng.allocF32(M * C);
            defer ln2c.deinit();
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                eng.gemmAccumLnBf16HalfZ(&enc, xb2, lw2.w, zh, M, C, K, ln_b, nw, nb, ln2_b, nw, nb, 1e-5);
                eng.f16ToF32(&enc, zh, z_out, M * C);
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }
            cpu_eng.gemmNT(&cenc, xc2, lw2c.w, null, zc, M, C, K, true);
            cpu_eng.layerNorm(&cenc, zc, nwc, nbc, ln2c, M, C, 1e-5);
            try checkFiniteTol("accum_ln_halfz_z", z_out.slice(f32), zc.slice(f32), 4e-2);
            const l2f = try BfConv.unpackSlice(alloc, ln2_b.slice(u16)[0 .. M * C]);
            defer alloc.free(l2f);
            try checkFiniteTol("accum_ln_halfz_ln", l2f, ln2c.slice(f32), 5e-2);
        }

        // 8c. mpp_sdpa_pbg_v3_bf16_d48 regression test (H=4/16, T=76/238, large magnitudes, q_bias, non-zero bias offset)
        if (eng.p_mpp_sdpa_pbg_v3_bf16_d48.obj != null) {
            const D: u32 = 48;
            const Cfg = struct { T: u32, H: u32, amp: f32, bamp: f32, qb: bool, off: bool };
            const cfgs = [_]Cfg{
                .{ .T = 64, .H = 4, .amp = 8.0, .bamp = 4.0, .qb = false, .off = false },
                .{ .T = 76, .H = 16, .amp = 8.0, .bamp = 4.0, .qb = true, .off = true },
                .{ .T = 238, .H = 16, .amp = 8.0, .bamp = 4.0, .qb = true, .off = true },
            };
            for (cfgs) |cfg| {
                const T = cfg.T;
                const H = cfg.H;
                const HD: u32 = H * D;
                const stride = std.mem.alignForward(u32, T, 64);
                const qkvg_b = try eng.dev.bufferUninit(@as(usize, T) * 4 * HD * 2, &eng.diag);
                defer qkvg_b.deinit();
                const q_bias = try eng.allocF32(HD);
                defer q_bias.deinit();
                const bias_off_bytes: usize = if (cfg.off) (2 * @as(usize, H) * T * stride * 2) else 0;
                const b_v3 = try eng.dev.bufferUninit(bias_off_bytes + @as(usize, H) * T * stride * 2, &eng.diag);
                defer b_v3.deinit();
                const out_b = try eng.dev.bufferUninit(@as(usize, T) * HD * 2, &eng.diag);
                defer out_b.deinit();

                const q_c = try cpu_eng.allocF32(@as(usize, T) * HD);
                defer q_c.deinit();
                const k_c = try cpu_eng.allocF32(@as(usize, T) * HD);
                defer k_c.deinit();
                const v_c = try cpu_eng.allocF32(@as(usize, T) * HD);
                defer v_c.deinit();
                const g_c = try cpu_eng.allocF32(@as(usize, T) * HD);
                defer g_c.deinit();
                const b_c = try cpu_eng.allocF32(@as(usize, T) * T * H);
                defer b_c.deinit();
                const o_c = try cpu_eng.allocF32(@as(usize, T) * HD);
                defer o_c.deinit();

                for (0..HD) |c| q_bias.slice(f32)[c] = if (cfg.qb) (rng.float(f32) - 0.5) * 0.6 else 0.0;
                for (0..T) |t| {
                    for (0..HD) |c| {
                        const qv = BfConv.toBf16((rng.float(f32) - 0.5) * cfg.amp);
                        const kv = BfConv.toBf16((rng.float(f32) - 0.5) * cfg.amp);
                        const vv = BfConv.toBf16((rng.float(f32) - 0.5) * cfg.amp);
                        const gv = BfConv.toBf16((rng.float(f32) - 0.5) * cfg.amp);
                        const base = t * 4 * HD;
                        qkvg_b.slice(u16)[base + c] = qv;
                        qkvg_b.slice(u16)[base + HD + c] = kv;
                        qkvg_b.slice(u16)[base + 2 * HD + c] = vv;
                        qkvg_b.slice(u16)[base + 3 * HD + c] = gv;
                        q_c.slice(f32)[t * HD + c] = if (cfg.qb) BfConv.toF32(BfConv.toBf16(BfConv.toF32(qv) + q_bias.slice(f32)[c])) else BfConv.toF32(qv);
                        k_c.slice(f32)[t * HD + c] = BfConv.toF32(kv);
                        v_c.slice(f32)[t * HD + c] = BfConv.toF32(vv);
                        g_c.slice(f32)[t * HD + c] = BfConv.toF32(gv);
                    }
                }
                const b_slice = b_v3.slice(u16)[bias_off_bytes / 2 ..];
                for (0..H) |h| {
                    for (0..T) |i| {
                        for (0..stride) |j| {
                            const off = (h * T + i) * stride + j;
                            if (j < T) {
                                const bv = (rng.float(f32) - 0.5) * cfg.bamp;
                                b_slice[off] = BfConv.toBf16(bv * std.math.log2e);
                                b_c.slice(f32)[(i * T + j) * H + h] = bv;
                            } else {
                                b_slice[off] = BfConv.toBf16(-std.math.inf(f32));
                            }
                        }
                    }
                }
                {
                    const cb = try eng.dev.commandBuffer(&eng.diag);
                    const enc = try cb.encoder(&eng.diag);
                    eng.sdpaPbgV3Bf16D48(&enc, qkvg_b, if (cfg.qb) q_bias else null, b_v3, bias_off_bytes, out_b, T, H, stride);
                    enc.end();
                    cb.commit();
                    try cb.wait(&eng.diag);
                }
                cpu_eng.sdpaPairBiasGated(&cenc, q_c, k_c, v_c, g_c, b_c, o_c, T, H, D, H, 0);
                const of = try BfConv.unpackSlice(alloc, out_b.slice(u16)[0 .. @as(usize, T) * HD]);
                defer alloc.free(of);
                try checkFiniteTol("sdpa_pbg_v3_d48", of, o_c.slice(f32), 8e-2);
            }
        }

        // 8d. gemmMulInplaceBf16 (32x128 & 64x128)
        if (eng.p_mpp_gemm_bf16_mul_inplace_y16_32x128.obj != null and
            eng.p_mpp_gemm_bf16_mul_inplace_y16_64x128.obj != null)
        {
            for ([_]u32{ 76, 238 }) |M| {
                const N: u32 = 256;
                const K: u32 = 128;
                const xb = try eng.dev.bufferUninit(@as(usize, M) * K * 2, &eng.diag);
                defer xb.deinit();
                const yb = try eng.dev.bufferUninit(@as(usize, M) * N * 2, &eng.diag);
                defer yb.deinit();
                const xc = try cpu_eng.allocF32(@as(usize, M) * K);
                defer xc.deinit();
                const yc = try cpu_eng.allocF32(@as(usize, M) * N);
                defer yc.deinit();
                const mc = try cpu_eng.allocF32(@as(usize, M) * N);
                defer mc.deinit();
                const wf = try alloc.alloc(f32, @as(usize, N) * K);
                defer alloc.free(wf);
                for (0..M * K) |i| {
                    const b16 = BfConv.toBf16((rng.float(f32) - 0.5) * 0.6);
                    xb.slice(u16)[i] = b16;
                    xc.slice(f32)[i] = BfConv.toF32(b16);
                }
                for (0..M * N) |i| {
                    const b16 = BfConv.toBf16((rng.float(f32) - 0.5) * 1.2);
                    yb.slice(u16)[i] = b16;
                    yc.slice(f32)[i] = BfConv.toF32(b16);
                }
                for (wf) |*v| v.* = (rng.float(f32) - 0.5) * 0.4;
                const lw = try eng.createLinearFromF32(wf, N, K, null, true);
                defer lw.deinit();
                const lwc = try cpu_eng.createLinearFromF32(wf, N, K, null, true);
                defer lwc.deinit();
                {
                    const cb = try eng.dev.commandBuffer(&eng.diag);
                    const enc = try cb.encoder(&eng.diag);
                    eng.gemmMulInplaceBf16(&enc, xb, lw.w, yb, M, N, K);
                    enc.end();
                    cb.commit();
                    try cb.wait(&eng.diag);
                }
                cpu_eng.linear(&cenc, xc, lwc, mc, M);
                for (0..M * N) |i| yc.slice(f32)[i] *= mc.slice(f32)[i];
                const yf = try BfConv.unpackSlice(alloc, yb.slice(u16)[0 .. @as(usize, M) * N]);
                defer alloc.free(yf);
                try checkFiniteTol("gemm_mul_inplace", yf, yc.slice(f32), 3e-2);
            }
        }

        // 8e. gemmGatedAddBf16 (32x64 & 64x128)
        if (eng.p_mpp_gemm_bf16_gated_add_32x64.obj != null and
            eng.p_mpp_gemm_bf16_gated_add_64x128.obj != null)
        {
            for ([_]u32{ 76, 238 }) |M| {
                const N: u32 = 128;
                const K: u32 = 256;
                const xb = try eng.dev.bufferUninit(@as(usize, M) * K * 2, &eng.diag);
                defer xb.deinit();
                const g = try eng.allocF32(@as(usize, M) * N);
                defer g.deinit();
                const a = try eng.allocF32(@as(usize, M) * N);
                defer a.deinit();
                const xc = try cpu_eng.allocF32(@as(usize, M) * K);
                defer xc.deinit();
                const ac = try cpu_eng.allocF32(@as(usize, M) * N);
                defer ac.deinit();
                const oc = try cpu_eng.allocF32(@as(usize, M) * N);
                defer oc.deinit();
                const wf = try alloc.alloc(f32, @as(usize, N) * K);
                defer alloc.free(wf);
                for (0..M * K) |i| {
                    const b16 = BfConv.toBf16((rng.float(f32) - 0.5) * 0.5);
                    xb.slice(u16)[i] = b16;
                    xc.slice(f32)[i] = BfConv.toF32(b16);
                }
                for (0..M * N) |i| {
                    const gv = rng.float(f32);
                    const av = (rng.float(f32) - 0.5) * 1.5;
                    g.slice(f32)[i] = gv;
                    a.slice(f32)[i] = av;
                    ac.slice(f32)[i] = av;
                }
                for (wf) |*v| v.* = (rng.float(f32) - 0.5) * 0.3;
                const lw = try eng.createLinearFromF32(wf, N, K, null, true);
                defer lw.deinit();
                const lwc = try cpu_eng.createLinearFromF32(wf, N, K, null, true);
                defer lwc.deinit();
                {
                    const cb = try eng.dev.commandBuffer(&eng.diag);
                    const enc = try cb.encoder(&eng.diag);
                    eng.gemmGatedAddBf16(&enc, xb, lw.w, g, 0, a, M, N, K);
                    enc.end();
                    cb.commit();
                    try cb.wait(&eng.diag);
                }
                cpu_eng.linear(&cenc, xc, lwc, oc, M);
                for (0..M * N) |i| ac.slice(f32)[i] += oc.slice(f32)[i] * g.slice(f32)[i];
                try checkFiniteTol("gemm_gated_add", a.slice(f32), ac.slice(f32), 3e-2);
            }
        }

        // 8f. adalnApplyBf16 (128, 768) & adalnPresigBf16
        {
            for ([_]u32{ 128, 768 }) |dim| {
                const rows: u32 = 17;
                const a = try eng.allocF32(rows * dim);
                defer a.deinit();
                const sb = try eng.allocF32(rows * 2 * dim);
                defer sb.deinit();
                const ss = try eng.allocF32(rows * dim);
                defer ss.deinit();
                const bbuf = try eng.allocF32(rows * dim);
                defer bbuf.deinit();
                const out_b = try eng.dev.bufferUninit(rows * dim * 2, &eng.diag);
                defer out_b.deinit();
                const out_pb = try eng.dev.bufferUninit(rows * dim * 2, &eng.diag);
                defer out_pb.deinit();
                const ac = try cpu_eng.allocF32(rows * dim);
                defer ac.deinit();
                const an = try cpu_eng.allocF32(rows * dim);
                defer an.deinit();
                const ref = try alloc.alloc(f32, rows * dim);
                defer alloc.free(ref);
                for (0..rows) |r| {
                    for (0..dim) |c| {
                        const av = (rng.float(f32) - 0.5) * 2.0;
                        const sv = (rng.float(f32) - 0.5) * 2.0;
                        const bv = (rng.float(f32) - 0.5) * 1.0;
                        a.slice(f32)[r * dim + c] = av;
                        ac.slice(f32)[r * dim + c] = av;
                        sb.slice(f32)[r * 2 * dim + c] = sv;
                        sb.slice(f32)[r * 2 * dim + dim + c] = bv;
                        ss.slice(f32)[r * dim + c] = 1.0 / (1.0 + @exp(-sv));
                        bbuf.slice(f32)[r * dim + c] = bv;
                    }
                }
                {
                    const cb = try eng.dev.commandBuffer(&eng.diag);
                    const enc = try cb.encoder(&eng.diag);
                    eng.adalnApplyBf16(&enc, a, sb, out_b, rows, dim, 1e-5);
                    eng.adalnPresigBf16(&enc, a, ss, bbuf, out_pb, rows, dim, 1e-5);
                    enc.end();
                    cb.commit();
                    try cb.wait(&eng.diag);
                }
                cpu_eng.layerNorm(&cenc, ac, null, null, an, rows, dim, 1e-5);
                for (0..rows * dim) |i| ref[i] = an.slice(f32)[i] * ss.slice(f32)[i] + bbuf.slice(f32)[i];
                const of1 = try BfConv.unpackSlice(alloc, out_b.slice(u16)[0 .. rows * dim]);
                defer alloc.free(of1);
                const of2 = try BfConv.unpackSlice(alloc, out_pb.slice(u16)[0 .. rows * dim]);
                defer alloc.free(of2);
                try checkFiniteTol("adaln_apply_bf16", of1, ref, 2e-2);
                try checkFiniteTol("adaln_presig_bf16", of2, ref, 2e-2);
            }
        }

        // 8g. biasSigmoidSplit
        {
            const T: u32 = 13;
            const nb: u32 = 6;
            const dim: u32 = 64;
            const in_b = try eng.dev.bufferUninit(@as(usize, T) * nb * dim * 2, &eng.diag);
            defer in_b.deinit();
            const bias = try eng.allocF32(nb * dim);
            defer bias.deinit();
            const out = try eng.allocF32(@as(usize, nb) * T * dim);
            defer out.deinit();
            const ref = try alloc.alloc(f32, @as(usize, nb) * T * dim);
            defer alloc.free(ref);
            for (0..nb * dim) |c| bias.slice(f32)[c] = (rng.float(f32) - 0.5) * 1.5;
            for (0..T) |t| {
                for (0..nb) |b| {
                    for (0..dim) |c| {
                        const col = b * dim + c;
                        const b16 = BfConv.toBf16((rng.float(f32) - 0.5) * 2.0);
                        in_b.slice(u16)[t * nb * dim + col] = b16;
                        const v = BfConv.toF32(b16) + bias.slice(f32)[col];
                        ref[(b * T + t) * dim + c] = 1.0 / (1.0 + @exp(-v));
                    }
                }
            }
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                eng.biasSigmoidSplit(&enc, in_b, bias, out, T, nb, dim);
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }
            try checkFiniteTol("bias_sigmoid_split", out.slice(f32), ref, 1e-5);
        }

        // 8h. boltz2ConfPairReduce (< 1e-5)
        {
            const T: u32 = 24;
            const TT: u32 = T * T;
            const d0: f64 = 1.24 * std.math.cbrt(@as(f64, @floatFromInt(T)) - 15.0) - 1.8;
            const pae_in = try eng.allocF32(TT * 64);
            defer pae_in.deinit();
            const pae_ex = try eng.allocF32(TT * 64);
            defer pae_ex.deinit();
            const pde_in = try eng.allocF32(TT * 64);
            defer pde_in.deinit();
            const pde_ex = try eng.allocF32(TT * 64);
            defer pde_ex.deinit();
            const pdist = try eng.allocF32(TT * 64);
            defer pdist.deinit();
            const asym = try eng.allocU32(T);
            defer asym.deinit();
            const tm_out = try eng.allocF32(TT);
            defer tm_out.deinit();
            const pde_out = try eng.allocF32(TT);
            defer pde_out.deinit();
            const probc_out = try eng.allocF32(TT);
            defer probc_out.deinit();

            for (0..T) |i| asym.slice(u32)[i] = if (i < 12) 0 else 1;
            for (0..TT * 64) |i| {
                pae_in.slice(f32)[i] = (rng.float(f32) - 0.5) * 4.0;
                pae_ex.slice(f32)[i] = (rng.float(f32) - 0.5) * 4.0;
                pde_in.slice(f32)[i] = (rng.float(f32) - 0.5) * 4.0;
                pde_ex.slice(f32)[i] = (rng.float(f32) - 0.5) * 4.0;
                pdist.slice(f32)[i] = (rng.float(f32) - 0.5) * 4.0;
            }
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                eng.boltz2ConfPairReduce(&enc, pae_in, pae_ex, pde_in, pde_ex, pdist, asym, tm_out, pde_out, probc_out, T, @floatCast(d0));
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }
            const tm_ref = try alloc.alloc(f32, TT);
            defer alloc.free(tm_ref);
            const pde_ref = try alloc.alloc(f32, TT);
            defer alloc.free(pde_ref);
            const probc_ref = try alloc.alloc(f32, TT);
            defer alloc.free(probc_ref);
            for (0..T) |i| {
                for (0..T) |j| {
                    const p = i * T + j;
                    const same = (asym.slice(u32)[i] == asym.slice(u32)[j]);
                    const pae_r = (if (same) pae_in.slice(f32) else pae_ex.slice(f32))[p * 64 .. (p + 1) * 64];
                    const pde_r = (if (same) pde_in.slice(f32) else pde_ex.slice(f32))[p * 64 .. (p + 1) * 64];
                    const pd_r = pdist.slice(f32)[p * 64 .. (p + 1) * 64];
                    var mx1: f64 = -std.math.inf(f64);
                    var mx2: f64 = -std.math.inf(f64);
                    var mx3: f64 = -std.math.inf(f64);
                    for (0..64) |b| {
                        mx1 = @max(mx1, pae_r[b]);
                        mx2 = @max(mx2, pde_r[b]);
                        mx3 = @max(mx3, pd_r[b]);
                    }
                    var s1: f64 = 0;
                    var n1: f64 = 0;
                    var s2: f64 = 0;
                    var n2: f64 = 0;
                    var s3: f64 = 0;
                    var n3: f64 = 0;
                    for (0..64) |b| {
                        const e1 = @exp(@as(f64, pae_r[b]) - mx1);
                        const ev = (0.5 + @as(f64, @floatFromInt(b))) * 0.5;
                        s1 += e1;
                        n1 += e1 / (1.0 + (ev / d0) * (ev / d0));
                        const e2 = @exp(@as(f64, pde_r[b]) - mx2);
                        s2 += e2;
                        n2 += e2 * ev;
                        const e3 = @exp(@as(f64, pd_r[b]) - mx3);
                        s3 += e3;
                        if (b < 20) n3 += e3;
                    }
                    tm_ref[p] = @floatCast(n1 / s1);
                    pde_ref[p] = @floatCast(n2 / s2);
                    probc_ref[p] = @floatCast(n3 / s3);
                }
            }
            try checkFiniteTol("conf_reduce_tm", tm_out.slice(f32), tm_ref, 1e-5);
            try checkFiniteTol("conf_reduce_pde", pde_out.slice(f32), pde_ref, 1e-5);
            try checkFiniteTol("conf_reduce_probc", probc_out.slice(f32), probc_ref, 1e-5);
        }

        // 8i. packSwigluBoltzBf16Weights + gemmSwigluBf16
        if (eng.p_mpp_gemm_swiglu_bf16_32x256.obj != null) {
            const rows: u32 = 76;
            const dim: u32 = 128;
            const inner: u32 = 256;
            const wf = try alloc.alloc(f32, @as(usize, 2 * inner) * dim);
            defer alloc.free(wf);
            for (wf) |*v| v.* = (rng.float(f32) - 0.5) * 0.4;
            const sg_l = try eng.createLinearFromF32(wf, 2 * inner, dim, null, true);
            defer sg_l.deinit();
            const sg_c = try cpu_eng.createLinearFromF32(wf, 2 * inner, dim, null, true);
            defer sg_c.deinit();
            const packed_w = (try eng.packSwigluBoltzBf16Weights(sg_l.w, inner, dim)).?;
            defer packed_w.deinit();

            const xb = try eng.dev.bufferUninit(@as(usize, rows) * dim * 2, &eng.diag);
            defer xb.deinit();
            const ob = try eng.dev.bufferUninit(@as(usize, rows) * inner * 2, &eng.diag);
            defer ob.deinit();
            const xc = try cpu_eng.allocF32(@as(usize, rows) * dim);
            defer xc.deinit();
            const sc = try cpu_eng.allocF32(@as(usize, rows) * 2 * inner);
            defer sc.deinit();
            const ref = try alloc.alloc(f32, @as(usize, rows) * inner);
            defer alloc.free(ref);
            for (0..rows * dim) |i| {
                const b16 = BfConv.toBf16((rng.float(f32) - 0.5) * 0.8);
                xb.slice(u16)[i] = b16;
                xc.slice(f32)[i] = BfConv.toF32(b16);
            }
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                eng.gemmSwigluBf16(&enc, xb, packed_w, ob, rows, inner, dim);
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }
            cpu_eng.linear(&cenc, xc, sg_c, sc, rows);
            for (0..rows) |r| {
                for (0..inner) |j| {
                    const a = sc.slice(f32)[r * 2 * inner + inner + j];
                    const b = sc.slice(f32)[r * 2 * inner + j];
                    ref[r * inner + j] = (a / (1.0 + @exp(-a))) * b;
                }
            }
            const of = try BfConv.unpackSlice(alloc, ob.slice(u16)[0 .. @as(usize, rows) * inner]);
            defer alloc.free(of);
            try checkFiniteTol("swiglu_boltz_packed", of, ref, 3e-2);
        }
    }
}

test "Metal zero-copy WeightCache record/replay bit-exact parity" {
    if (comptime !metal.enabled) return error.SkipZigTest;
    if (std.c.getenv("ZFOLD_NO_WEIGHT_CACHE") != null) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    var eng1 = Engine.initWithOptions(.metal, 0) catch return error.SkipZigTest;
    defer eng1.deinit();
    if (!eng1.has_mpp) return error.SkipZigTest;
    eng1.bf16_mode = true;

    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();
    const st_path = "/tmp/zfold_test_wcache.safetensors";
    const cache_path = "/tmp/zfold_test_wcache.safetensors.zfold_wcache_v1_bf16_mpp.bin";
    wcacheUnlink(st_path);
    wcacheUnlink(cache_path);
    defer {
        wcacheUnlink(st_path);
        wcacheUnlink(cache_path);
    }

    // Build a small valid safetensors file covering F32, BF16, concat, swiglu, boltz-swiglu, and trigate
    const C: usize = 64;
    const H: usize = 64;
    var rng_state = std.Random.DefaultPrng.init(0xC0FFEE);
    const rng = rng_state.random();
    const vec = try alloc.alloc(f32, C);
    defer alloc.free(vec);
    const mat_cc = try alloc.alloc(f32, C * C);
    defer alloc.free(mat_cc);
    const mat_2cc = try alloc.alloc(f32, 2 * C * C);
    defer alloc.free(mat_2cc);
    for (vec) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;
    for (mat_cc) |*v| v.* = (rng.float(f32) - 0.5) * 0.3;
    for (mat_2cc) |*v| v.* = (rng.float(f32) - 0.5) * 0.3;

    const entries = [_]st.WriteEntry{
        .{ .name = "v", .dtype = .f32, .shape = &.{C}, .f32_data = vec },
        .{ .name = "w1", .dtype = .f32, .shape = &.{ C, C }, .f32_data = mat_cc },
        .{ .name = "w2", .dtype = .f32, .shape = &.{ C, C }, .f32_data = mat_cc },
        .{ .name = "wp", .dtype = .f32, .shape = &.{ 2 * C, C }, .f32_data = mat_2cc },
        .{ .name = "wg", .dtype = .f32, .shape = &.{ 2 * C, C }, .f32_data = mat_2cc },
    };
    try st.writeFile(alloc, io, st_path, &entries, &.{});

    var store = try st.Store.open(alloc, st_path);
    defer store.deinit();

    // 1. Record pass
    eng1.beginWeightCache(st_path, true);
    try std.testing.expect(eng1.wcache != null and eng1.wcache.?.mode == .record);
    const v1 = try eng1.loadF32(&store, "v");
    defer v1.deinit();
    const w1a = try eng1.loadWeight(&store, "w1", true);
    defer w1a.deinit();
    const w1b = try eng1.loadWeight(&store, "w2", true);
    defer w1b.deinit();
    const w1f = try eng1.loadWeight(&store, "w1", false);
    defer w1f.deinit();
    const wp1 = try eng1.loadWeight(&store, "wp", true);
    defer wp1.deinit();
    const wg1 = try eng1.loadWeight(&store, "wg", true);
    defer wg1.deinit();
    const cat1 = (try eng1.concatBf16Weights(&.{ w1a, w1b })).?;
    defer cat1.deinit();
    const swg1 = (try eng1.packSwigluBf16Weights(w1a, w1b, H, C)).?;
    defer swg1.deinit();
    const swb1 = (try eng1.packSwigluBoltzBf16Weights(wp1, C, C)).?;
    defer swb1.deinit();
    const trg1 = (try eng1.packTriGateBf16Weights(wp1, wg1, C)).?;
    defer trg1.deinit();
    const wb1 = eng1.weight_bytes;
    eng1.endWeightCache();

    // 2. Replay pass on a fresh Engine
    var eng2 = try Engine.initWithOptions(.metal, 0);
    defer eng2.deinit();
    eng2.bf16_mode = true;
    eng2.beginWeightCache(st_path, true);
    try std.testing.expect(eng2.wcache != null and eng2.wcache.?.mode == .replay);
    const expected_entries = eng2.wcache.?.replay_entries.len;
    try std.testing.expectEqual(@as(usize, 10), expected_entries);
    const v2 = try eng2.loadF32(&store, "v");
    defer v2.deinit();
    const w2a = try eng2.loadWeight(&store, "w1", true);
    defer w2a.deinit();
    const w2b = try eng2.loadWeight(&store, "w2", true);
    defer w2b.deinit();
    const w2f = try eng2.loadWeight(&store, "w1", false);
    defer w2f.deinit();
    const wp2 = try eng2.loadWeight(&store, "wp", true);
    defer wp2.deinit();
    const wg2 = try eng2.loadWeight(&store, "wg", true);
    defer wg2.deinit();
    const cat2 = (try eng2.concatBf16Weights(&.{ w2a, w2b })).?;
    defer cat2.deinit();
    const swg2 = (try eng2.packSwigluBf16Weights(w2a, w2b, H, C)).?;
    defer swg2.deinit();
    const swb2 = (try eng2.packSwigluBoltzBf16Weights(wp2, C, C)).?;
    defer swb2.deinit();
    const trg2 = (try eng2.packTriGateBf16Weights(wp2, wg2, C)).?;
    defer trg2.deinit();
    try std.testing.expectEqual(expected_entries, eng2.wcache.?.cursor);
    try std.testing.expect(!eng2.wcache.?.replay_failed);
    try std.testing.expectEqual(wb1, eng2.weight_bytes);
    eng2.endWeightCache();

    // 3. Bit-exact byte equality across all replayed buffers + GPU SwiGLU execution
    try std.testing.expectEqualSlices(u8, v1.slice(u8), v2.slice(u8));
    try std.testing.expectEqualSlices(u8, w1a.buf.slice(u8), w2a.buf.slice(u8));
    try std.testing.expectEqualSlices(u8, w1f.buf.slice(u8), w2f.buf.slice(u8));
    try std.testing.expectEqualSlices(u8, cat1.buf.slice(u8), cat2.buf.slice(u8));
    try std.testing.expectEqualSlices(u8, swg1.buf.slice(u8), swg2.buf.slice(u8));
    try std.testing.expectEqualSlices(u8, swb1.buf.slice(u8), swb2.buf.slice(u8));
    try std.testing.expectEqualSlices(u8, trg1.buf.slice(u8), trg2.buf.slice(u8));

    const M: u32 = 64;
    const x1 = try eng1.dev.bufferUninit(M * C * 2, &eng1.diag);
    defer x1.deinit();
    const x2 = try eng2.dev.bufferUninit(M * C * 2, &eng2.diag);
    defer x2.deinit();
    for (0..M * C) |i| {
        const b = @as(u16, @intCast(i & 0x3fff)) | 0x3c00;
        x1.slice(u16)[i] = b;
        x2.slice(u16)[i] = b;
    }
    const o1 = try eng1.dev.bufferUninit(M * H * 2, &eng1.diag);
    defer o1.deinit();
    const o2 = try eng2.dev.bufferUninit(M * H * 2, &eng2.diag);
    defer o2.deinit();
    {
        const cb = try eng1.dev.commandBuffer(&eng1.diag);
        const enc = try cb.encoder(&eng1.diag);
        eng1.gemmSwigluBf16(&enc, x1, swg1, o1, M, H, C);
        enc.end();
        cb.commit();
        try cb.wait(&eng1.diag);
    }
    {
        const cb = try eng2.dev.commandBuffer(&eng2.diag);
        const enc = try cb.encoder(&eng2.diag);
        eng2.gemmSwigluBf16(&enc, x2, swg2, o2, M, H, C);
        enc.end();
        cb.commit();
        try cb.wait(&eng2.diag);
    }
    try std.testing.expectEqualSlices(u16, o1.slice(u16)[0 .. M * H], o2.slice(u16)[0 .. M * H]);
}

test "Metal WeightCache createLinearFromF32 and multi-shard Store parity + invalidation" {
    if (comptime !metal.enabled) return error.SkipZigTest;
    if (std.c.getenv("ZFOLD_NO_WEIGHT_CACHE") != null) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &path_buf);
    const dir_path = path_buf[0..dir_len];
    const s1_path = try std.fs.path.join(alloc, &.{ dir_path, "model-00001-of-00002.safetensors" });
    defer alloc.free(s1_path);
    const s2_path = try std.fs.path.join(alloc, &.{ dir_path, "model-00002-of-00002.safetensors" });
    defer alloc.free(s2_path);

    const N: u32 = 64;
    const K: u32 = 64;
    var rng = std.Random.DefaultPrng.init(0x9e3779b9);
    const r = rng.random();
    const w_f32 = try alloc.alloc(f32, N * K);
    defer alloc.free(w_f32);
    const b_f32 = try alloc.alloc(f32, N);
    defer alloc.free(b_f32);
    for (w_f32) |*v| v.* = (r.float(f32) - 0.5) * 0.4;
    for (b_f32) |*v| v.* = (r.float(f32) - 0.5) * 0.1;

    try st.writeFile(alloc, std.testing.io, s1_path, &.{
        .{ .name = "a", .dtype = .f32, .shape = &.{ N, K }, .f32_data = w_f32 },
    }, &.{});
    try st.writeFile(alloc, std.testing.io, s2_path, &.{
        .{ .name = "b", .dtype = .f32, .shape = &.{N}, .f32_data = b_f32 },
    }, &.{});

    var store = try st.Store.open(alloc, dir_path);
    defer store.deinit();
    try std.testing.expectEqual(@as(usize, 2), store.shards.items.len);
    try std.testing.expect(std.mem.endsWith(u8, store.cache_base_path, "model.safetensors"));

    // Verify all 4 createLinearFromF32 modes (none/bf16, none/f32, q8, q4)
    const modes = [_]struct { q: QuantMode, bf16: bool }{
        .{ .q = .none, .bf16 = true },
        .{ .q = .none, .bf16 = false },
        .{ .q = .q8, .bf16 = true },
        .{ .q = .q4, .bf16 = true },
    };
    for (modes) |m| {
        var eng1 = Engine.initWithOptions(.metal, 0) catch |err| switch (err) {
            error.MetalUnavailable => return error.SkipZigTest,
            else => return err,
        };
        defer eng1.deinit();
        eng1.bf16_mode = m.bf16;
        eng1.quant_mode = m.q;
        eng1.beginWeightCacheStore(&store, m.bf16);
        try std.testing.expect(eng1.wcache != null and eng1.wcache.?.mode == .record);
        const l1a = try eng1.createLinearFromF32(w_f32, N, K, b_f32, m.bf16);
        defer l1a.deinit();
        const l1b = try eng1.createLinearFromF32(w_f32, N, K, null, m.bf16);
        defer l1b.deinit();
        const w1_store = try eng1.loadWeight(&store, "a", m.bf16);
        defer w1_store.deinit();
        const wb1 = eng1.weight_bytes;
        eng1.endWeightCache();

        var eng2 = try Engine.initWithOptions(.metal, 0);
        defer eng2.deinit();
        eng2.bf16_mode = m.bf16;
        eng2.quant_mode = m.q;
        eng2.beginWeightCacheStore(&store, m.bf16);
        try std.testing.expect(eng2.wcache != null and eng2.wcache.?.mode == .replay);
        try std.testing.expectEqual(@as(usize, 4), eng2.wcache.?.replay_entries.len);
        const l2a = try eng2.createLinearFromF32(w_f32, N, K, b_f32, m.bf16);
        defer l2a.deinit();
        const l2b = try eng2.createLinearFromF32(w_f32, N, K, null, m.bf16);
        defer l2b.deinit();
        const w2_store = try eng2.loadWeight(&store, "a", m.bf16);
        defer w2_store.deinit();
        try std.testing.expectEqual(@as(usize, 4), eng2.wcache.?.cursor);
        try std.testing.expect(!eng2.wcache.?.replay_failed);
        try std.testing.expectEqual(wb1, eng2.weight_bytes);
        eng2.endWeightCache();

        try std.testing.expectEqual(l1a.w.kind, l2a.w.kind);
        try std.testing.expectEqual(l1a.w.n_groups, l2a.w.n_groups);
        try std.testing.expectEqualSlices(u8, l1a.w.buf.slice(u8), l2a.w.buf.slice(u8));
        if (l1a.w.scales) |s1| {
            try std.testing.expectEqualSlices(u8, s1.slice(u8), l2a.w.scales.?.slice(u8));
        }
        try std.testing.expectEqualSlices(u8, l1a.b.?.slice(u8), l2a.b.?.slice(u8));
        try std.testing.expectEqualSlices(u8, l1b.w.buf.slice(u8), l2b.w.buf.slice(u8));
        try std.testing.expect(l2b.b == null);
        try std.testing.expectEqualSlices(u8, w1_store.buf.slice(u8), w2_store.buf.slice(u8));
    }

    // Mutate shard 2 size -> multi-shard fingerprint must invalidate the cache (switch back to record)
    const b_big = try alloc.alloc(f32, N * 2);
    defer alloc.free(b_big);
    @memset(b_big, 0.25);
    try st.writeFile(alloc, std.testing.io, s2_path, &.{
        .{ .name = "b", .dtype = .f32, .shape = &.{N * 2}, .f32_data = b_big },
    }, &.{});
    var store_mut = try st.Store.open(alloc, dir_path);
    defer store_mut.deinit();
    var eng3 = try Engine.initWithOptions(.metal, 0);
    defer eng3.deinit();
    eng3.bf16_mode = true;
    eng3.beginWeightCacheStore(&store_mut, true);
    try std.testing.expect(eng3.wcache != null and eng3.wcache.?.mode == .record);
    eng3.abortWeightCache();
}

test "Metal WeightCache flags: disable, rebuild, weight_cache_dir, and inspectWeightCacheFile" {
    if (comptime !metal.enabled) return error.SkipZigTest;
    if (std.c.getenv("ZFOLD_NO_WEIGHT_CACHE") != null) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &path_buf);
    const dir_path = path_buf[0..dir_len];
    const st_path = try std.fs.path.join(alloc, &.{ dir_path, "model.safetensors" });
    defer alloc.free(st_path);
    const custom_dir = try std.fs.path.join(alloc, &.{ dir_path, "custom_cache" });
    defer alloc.free(custom_dir);

    var vec: [64]f32 = undefined;
    for (&vec, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.01;
    try st.writeFile(alloc, std.testing.io, st_path, &.{
        .{ .name = "v", .dtype = .f32, .shape = &.{64}, .f32_data = &vec },
    }, &.{});

    var store = try st.Store.open(alloc, st_path);
    defer store.deinit();

    // 1. disable_weight_cache skips cleanly
    {
        var eng = Engine.initWithOptions(.metal, 0) catch |err| switch (err) {
            error.MetalUnavailable => return error.SkipZigTest,
            else => return err,
        };
        defer eng.deinit();
        eng.bf16_mode = true;
        eng.disable_weight_cache = true;
        eng.beginWeightCacheStore(&store, true);
        try std.testing.expect(eng.wcache == null);
        try std.testing.expectEqual(WeightCacheStatus.skipped, eng.last_wcache_status);
        try std.testing.expectEqualStrings("", eng.lastWeightCacheTag());
    }

    // 2. weight_cache_dir creates hashed cache in custom_dir and reports .built
    {
        var eng = try Engine.initWithOptions(.metal, 0);
        defer eng.deinit();
        eng.bf16_mode = true;
        eng.weight_cache_dir = custom_dir;
        eng.beginWeightCacheStore(&store, true);
        const v = try eng.loadF32(&store, "v");
        defer v.deinit();
        eng.endWeightCache();
        try std.testing.expectEqual(WeightCacheStatus.built, eng.last_wcache_status);
        try std.testing.expectEqualStrings(" [cache built]", eng.lastWeightCacheTag());
    }

    // Verify file exists inside custom_dir and passes inspectWeightCacheFile
    const use_mpp = blk: {
        var eng = try Engine.initWithOptions(.metal, 0);
        defer eng.deinit();
        break :blk eng.has_mpp and !eng.disable_mpp;
    };
    const mode_str: []const u8 = if (use_mpp) "bf16_mpp" else "bf16";
    const h = wcacheHash("DIR", store.cache_base_path, 0, 0);
    const cache_file = try std.fmt.allocPrint(alloc, "{s}/{x:0>16}_model.safetensors.zfold_wcache_v1_{s}.bin", .{ custom_dir, h, mode_str });
    defer alloc.free(cache_file);
    const info = try inspectWeightCacheFile(std.testing.io, cache_file);
    try std.testing.expect(info.valid_header);
    try std.testing.expectEqual(@as(u64, 1), info.entry_count);
    try std.testing.expectEqual(store.fingerprint_size, info.src_size);

    // 3. Replay from custom_dir reports .hit
    {
        var eng = try Engine.initWithOptions(.metal, 0);
        defer eng.deinit();
        eng.bf16_mode = true;
        eng.weight_cache_dir = custom_dir;
        eng.beginWeightCacheStore(&store, true);
        try std.testing.expect(eng.wcache != null and eng.wcache.?.mode == .replay);
        const v = try eng.loadF32(&store, "v");
        defer v.deinit();
        eng.endWeightCache();
        try std.testing.expectEqual(WeightCacheStatus.hit, eng.last_wcache_status);
        try std.testing.expectEqualStrings(" [cache hit]", eng.lastWeightCacheTag());
    }

    // 4. rebuild_weight_cache forces .record -> .built even with valid cache present
    {
        var eng = try Engine.initWithOptions(.metal, 0);
        defer eng.deinit();
        eng.bf16_mode = true;
        eng.weight_cache_dir = custom_dir;
        eng.rebuild_weight_cache = true;
        eng.beginWeightCacheStore(&store, true);
        try std.testing.expect(eng.wcache != null and eng.wcache.?.mode == .record);
        const v = try eng.loadF32(&store, "v");
        defer v.deinit();
        eng.endWeightCache();
        try std.testing.expectEqual(WeightCacheStatus.built, eng.last_wcache_status);
    }
}

test "CPU zero-copy WeightCache record/replay bit-exact parity (Q8/Q4/createLinearFromF32)" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    if (std.c.getenv("ZFOLD_NO_WEIGHT_CACHE") != null) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &path_buf);
    const st_path = try std.fs.path.join(alloc, &.{ path_buf[0..dir_len], "cpu_model.safetensors" });
    defer alloc.free(st_path);

    const N: u32 = 64;
    const K: u32 = 64;
    var rng = std.Random.DefaultPrng.init(0xc0ffee42);
    const r = rng.random();
    const w_f32 = try alloc.alloc(f32, N * K);
    defer alloc.free(w_f32);
    const b_f32 = try alloc.alloc(f32, N);
    defer alloc.free(b_f32);
    for (w_f32) |*v| v.* = (r.float(f32) - 0.5) * 0.4;
    for (b_f32) |*v| v.* = (r.float(f32) - 0.5) * 0.1;

    try st.writeFile(alloc, std.testing.io, st_path, &.{
        .{ .name = "w", .dtype = .f32, .shape = &.{ N, K }, .f32_data = w_f32 },
        .{ .name = "b", .dtype = .f32, .shape = &.{N}, .f32_data = b_f32 },
    }, &.{});

    var store = try st.Store.open(alloc, st_path);
    defer store.deinit();

    for ([_]QuantMode{ .q8, .q4 }) |qm| {
        var eng1 = try Engine.initWithOptions(.cpu, 1);
        defer eng1.deinit();
        eng1.quant_mode = qm;
        eng1.bf16_mode = true;
        eng1.beginWeightCacheStore(&store, true);
        try std.testing.expect(eng1.wcache != null and eng1.wcache.?.mode == .record);
        const w1 = try eng1.loadWeight(&store, "w", true);
        defer w1.deinit();
        const l1 = try eng1.createLinearFromF32(w_f32, N, K, b_f32, true);
        defer l1.deinit();
        eng1.endWeightCache();
        try std.testing.expectEqual(WeightCacheStatus.built, eng1.last_wcache_status);

        var eng2 = try Engine.initWithOptions(.cpu, 1);
        defer eng2.deinit();
        eng2.quant_mode = qm;
        eng2.bf16_mode = true;
        eng2.beginWeightCacheStore(&store, true);
        try std.testing.expect(eng2.wcache != null and eng2.wcache.?.mode == .replay);
        const w2 = try eng2.loadWeight(&store, "w", true);
        defer w2.deinit();
        const l2 = try eng2.createLinearFromF32(w_f32, N, K, b_f32, true);
        defer l2.deinit();
        eng2.endWeightCache();
        try std.testing.expectEqual(WeightCacheStatus.hit, eng2.last_wcache_status);
        try std.testing.expectEqual(w1.kind, w2.kind);
        try std.testing.expectEqualSlices(u8, w1.buf.slice(u8), w2.buf.slice(u8));
        try std.testing.expectEqualSlices(u8, w1.scales.?.slice(u8), w2.scales.?.slice(u8));
        try std.testing.expectEqualSlices(u8, l1.w.buf.slice(u8), l2.w.buf.slice(u8));
        try std.testing.expectEqualSlices(u8, l1.b.?.slice(u8), l2.b.?.slice(u8));
    }
}

test "Metal FP32 gemmNN and gemmTN parity vs CPU (aligned, unaligned, alpha/beta)" {
    if (comptime !metal.enabled) return error.SkipZigTest;
    var eng = Engine.initWithOptions(.metal, 0) catch |err| {
        if (err == error.MetalUnavailable) return error.SkipZigTest;
        return err;
    };
    defer eng.deinit();

    const alloc = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(0x5eed1234);
    const r = rng.random();

    const shapes = [_]struct { m: u32, n: u32, k: u32, alpha: f32, beta: f32, use_bias: bool }{
        .{ .m = 64, .n = 64, .k = 64, .alpha = 1.0, .beta = 0.0, .use_bias = false },
        .{ .m = 129, .n = 256, .k = 768, .alpha = 1.0, .beta = 0.0, .use_bias = false },
        .{ .m = 33, .n = 77, .k = 45, .alpha = 0.5, .beta = 1.0, .use_bias = true },
        .{ .m = 16, .n = 8, .k = 129, .alpha = 2.0, .beta = 1.0, .use_bias = false },
        .{ .m = 768, .n = 256, .k = 129, .alpha = 1.0, .beta = 0.0, .use_bias = false },
    };

    for (shapes) |sh| {
        // Test gemmNN: C[M, N] = beta * C + alpha * A[M, K] @ B[K, N] (+ bias[N])
        const a_buf = try eng.allocF32(@as(usize, sh.m) * sh.k);
        defer a_buf.deinit();
        const b_buf = try eng.allocF32(@as(usize, sh.k) * sh.n);
        defer b_buf.deinit();
        const c_buf = try eng.allocF32(@as(usize, sh.m) * sh.n);
        defer c_buf.deinit();
        const bias_buf = try eng.allocF32(sh.n);
        defer bias_buf.deinit();
        const c_ref = try alloc.alloc(f32, @as(usize, sh.m) * sh.n);
        defer alloc.free(c_ref);

        for (a_buf.slice(f32)) |*v| v.* = (r.float(f32) - 0.5) * 0.5;
        for (b_buf.slice(f32)) |*v| v.* = (r.float(f32) - 0.5) * 0.5;
        for (bias_buf.slice(f32)) |*v| v.* = (r.float(f32) - 0.5) * 0.2;
        for (c_buf.slice(f32), c_ref) |*cg, *cr| {
            const iv = (r.float(f32) - 0.5) * 0.3;
            cg.* = iv;
            cr.* = iv;
        }

        const cb = try eng.dev.commandBuffer(&eng.diag);
        const enc = try cb.encoder(&eng.diag);
        eng.gemmNN(&enc, a_buf, b_buf, if (sh.use_bias) bias_buf else null, c_buf, sh.m, sh.n, sh.k, sh.alpha, sh.beta);
        enc.end();
        cb.commit();
        try cb.wait(&eng.diag);

        const as = a_buf.slice(f32);
        const bs = b_buf.slice(f32);
        const bias_s = bias_buf.slice(f32);
        for (0..sh.m) |i| {
            for (0..sh.n) |j| {
                var acc: f64 = 0.0;
                for (0..sh.k) |p| acc += @as(f64, as[i * sh.k + p]) * @as(f64, bs[p * sh.n + j]);
                var v = @as(f64, sh.alpha) * acc;
                if (sh.use_bias) v += @as(f64, bias_s[j]);
                c_ref[i * sh.n + j] = @floatCast(if (sh.beta == 0.0) v else (@as(f64, sh.beta) * c_ref[i * sh.n + j] + v));
            }
        }
        var max_err: f32 = 0.0;
        for (c_buf.slice(f32), c_ref) |g, ref| max_err = @max(max_err, @abs(g - ref));
        try std.testing.expect(max_err < 1e-4);

        // Test gemmTN: C[M, N] = beta * C + alpha * A[K, M]^T @ B[K, N]
        const at_buf = try eng.allocF32(@as(usize, sh.k) * sh.m);
        defer at_buf.deinit();
        for (at_buf.slice(f32)) |*v| v.* = (r.float(f32) - 0.5) * 0.5;
        for (c_buf.slice(f32), c_ref) |*cg, *cr| {
            const iv = (r.float(f32) - 0.5) * 0.3;
            cg.* = iv;
            cr.* = iv;
        }
        const cb2 = try eng.dev.commandBuffer(&eng.diag);
        const enc2 = try cb2.encoder(&eng.diag);
        eng.gemmTN(&enc2, at_buf, b_buf, c_buf, sh.m, sh.n, sh.k, sh.alpha, sh.beta);
        enc2.end();
        cb2.commit();
        try cb2.wait(&eng.diag);

        const ats = at_buf.slice(f32);
        for (0..sh.m) |i| {
            for (0..sh.n) |j| {
                var acc: f64 = 0.0;
                for (0..sh.k) |p| acc += @as(f64, ats[p * sh.m + i]) * @as(f64, bs[p * sh.n + j]);
                const v = @as(f64, sh.alpha) * acc;
                c_ref[i * sh.n + j] = @floatCast(if (sh.beta == 0.0) v else (@as(f64, sh.beta) * c_ref[i * sh.n + j] + v));
            }
        }
        max_err = 0.0;
        for (c_buf.slice(f32), c_ref) |g, ref| max_err = @max(max_err, @abs(g - ref));
        try std.testing.expect(max_err < 1e-4);
    }
}
