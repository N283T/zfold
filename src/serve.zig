//! Resident multi-model inference server for `zfold`:
//!   - `--serve`                  newline-delimited JSON-over-stdio daemon (sub-ms IPC)
//!   - `--serve-http [HOST:]PORT` pure-Zig HTTP/1.1 REST server (`GET /health`, `GET /v1/models`,
//!                                `POST /v1/{fold,embed,preload,unload,quit}`)
//!
//! Keeps loaded model weights resident in unified GPU memory across requests so consecutive
//! predictions pay **zero** weight load AND **zero** lazy `mmap` page-wiring overhead.

const std = @import("std");
const Allocator = std.mem.Allocator;
const st = @import("safetensors.zig");
const gpu = @import("gpu.zig");
const boltz2 = @import("boltz2.zig");
const affinity = @import("affinity.zig");
const af2 = @import("af2.zig");
const af3 = @import("af3.zig");
const protenix2 = @import("protenix2.zig");
const esmfold2 = @import("esmfold2.zig");
const chai1 = @import("chai1.zig");
const bioemu2 = @import("bioemu2.zig");
const esmc = @import("esmc.zig");
const esm2 = @import("esm2.zig");
const e1 = @import("e1.zig");
const ligand = @import("ligand.zig");
const embeddings = @import("embeddings.zig");
const cif_writer = @import("cif_writer.zig");

pub const max_request_bytes: usize = 16 * 1024 * 1024;

pub const ServePaths = struct {
    boltz2_model: []const u8,
    boltz2_aff: []const u8,
    af3_model: []const u8,
    protenix2_model: []const u8,
    chai1_model: []const u8,
    chai1_esm2: []const u8,
    esmfold2_model: []const u8,
    af2_model: []const u8,
    af2_multimer_model: []const u8,
    openfold_model: []const u8,
    bioemu2_model: []const u8,
    esmc_dir: []const u8,
    e1_dir: []const u8,
    ccd_dir: ?[]const u8 = null,
    home: []const u8 = ".",
};

pub const ServeDefaults = struct {
    version: []const u8 = "0.1.0",
    default_model: []const u8 = "boltz2",
    bf16: bool = false,
    recycles: u32 = 3,
    steps: u32 = 200,
    steps_set: bool = false,
    seed: u64 = 42,
    step_scale: ?f32 = null,
    n_msa: u32 = 8,
    affinity: bool = false,
    affinity_mw_correction: bool = false,
    quiet: bool = false,
};

fn elapsedMs(t0: std.Io.Timestamp, t1: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1_000_000.0;
}

pub const Boltz2Slot = struct {
    store: st.Store,
    model: boltz2.Boltz2,

    pub fn deinit(self: *Boltz2Slot) void {
        self.model.deinit();
        self.store.deinit();
    }
};

pub const AffinitySlot = struct {
    store: st.Store,
    model: affinity.AffinityModel,

    pub fn deinit(self: *AffinitySlot) void {
        self.model.deinit();
        self.store.deinit();
    }
};

pub const Af2Slot = struct {
    store: st.Store,
    model: af2.AlphaFold2,

    pub fn deinit(self: *Af2Slot) void {
        self.model.deinit();
        self.store.deinit();
    }
};

pub const BioEmu2Slot = struct {
    store: st.Store,
    model: bioemu2.BioEmu2,

    pub fn deinit(self: *BioEmu2Slot) void {
        self.model.deinit();
        self.store.deinit();
    }
};

pub const ModelPool = struct {
    gpa: Allocator,
    eng: *gpu.Engine,
    paths: ServePaths,
    bf16: bool,

    boltz2_slot: ?Boltz2Slot = null,
    affinity_slot: ?AffinitySlot = null,
    af3_model: ?af3.Model = null,
    protenix2_model: ?protenix2.Model = null,
    esmfold2_model: ?esmfold2.Model = null,
    chai1_model: ?chai1.Model = null,
    af2_slot: ?Af2Slot = null,
    af2_mm_slot: ?Af2Slot = null,
    openfold_slot: ?Af2Slot = null,
    bioemu2_slot: ?BioEmu2Slot = null,
    esmc_model: ?esmc.Model = null,
    esm2_model: ?esm2.Esm2Model = null,
    e1_model: ?e1.Model = null,

    pub fn deinit(self: *ModelPool) void {
        self.unloadAll();
    }

    pub fn unloadAll(self: *ModelPool) void {
        if (self.boltz2_slot) |*s| s.deinit();
        self.boltz2_slot = null;
        if (self.affinity_slot) |*s| s.deinit();
        self.affinity_slot = null;
        if (self.af3_model) |*m| m.deinit();
        self.af3_model = null;
        if (self.protenix2_model) |*m| m.deinit();
        self.protenix2_model = null;
        if (self.esmfold2_model) |*m| m.deinit();
        self.esmfold2_model = null;
        if (self.chai1_model) |*m| m.deinit();
        self.chai1_model = null;
        if (self.af2_slot) |*s| s.deinit();
        self.af2_slot = null;
        if (self.af2_mm_slot) |*s| s.deinit();
        self.af2_mm_slot = null;
        if (self.openfold_slot) |*s| s.deinit();
        self.openfold_slot = null;
        if (self.bioemu2_slot) |*s| s.deinit();
        self.bioemu2_slot = null;
        if (self.esmc_model) |*m| m.deinit();
        self.esmc_model = null;
        if (self.esm2_model) |*m| m.deinit();
        self.esm2_model = null;
        if (self.e1_model) |*m| m.deinit();
        self.e1_model = null;
    }

    pub fn ensureBoltz2(self: *ModelPool) !*Boltz2Slot {
        if (self.boltz2_slot == null) {
            var store = try st.Store.open(self.gpa, self.paths.boltz2_model);
            errdefer store.deinit();
            const model = try boltz2.Boltz2.load(self.gpa, self.eng, &store, self.bf16);
            self.boltz2_slot = .{ .store = store, .model = model };
        }
        return &self.boltz2_slot.?;
    }

    pub fn ensureAffinity(self: *ModelPool) !*AffinitySlot {
        if (self.affinity_slot == null) {
            var store = try st.Store.open(self.gpa, self.paths.boltz2_aff);
            errdefer store.deinit();
            const model = try affinity.AffinityModel.load(self.gpa, self.eng, &store, false);
            self.affinity_slot = .{ .store = store, .model = model };
        }
        return &self.affinity_slot.?;
    }

    pub fn ensureAf3(self: *ModelPool) !*af3.Model {
        if (self.af3_model == null) {
            self.af3_model = try af3.Model.load(self.gpa, self.eng, self.paths.af3_model, self.bf16);
        }
        return &self.af3_model.?;
    }

    pub fn ensureProtenix2(self: *ModelPool) !*protenix2.Model {
        if (self.protenix2_model == null) {
            self.protenix2_model = try protenix2.Model.load(self.gpa, self.eng, self.paths.protenix2_model, self.bf16);
        }
        return &self.protenix2_model.?;
    }

    pub fn ensureEsmc(self: *ModelPool) !*esmc.Model {
        if (self.esmc_model == null) {
            self.esmc_model = try esmc.Model.load(self.gpa, self.eng, self.paths.esmc_dir, self.bf16);
        }
        return &self.esmc_model.?;
    }

    pub fn ensureEsmfold2(self: *ModelPool) !struct { esmc: *esmc.Model, model: *esmfold2.Model } {
        const em = try self.ensureEsmc();
        if (self.esmfold2_model == null) {
            self.esmfold2_model = try esmfold2.Model.load(self.gpa, self.eng, self.paths.esmfold2_model, self.bf16);
        }
        return .{ .esmc = em, .model = &self.esmfold2_model.? };
    }

    pub fn ensureEsm2(self: *ModelPool) !*esm2.Esm2Model {
        if (self.esm2_model == null) {
            self.esm2_model = try esm2.Esm2Model.load(self.gpa, self.eng, self.paths.chai1_esm2, self.bf16);
        }
        return &self.esm2_model.?;
    }

    pub fn ensureChai1(self: *ModelPool, need_esm2: bool) !struct { esm: ?*esm2.Esm2Model, model: *chai1.Model } {
        if (self.chai1_model == null) {
            self.chai1_model = try chai1.Model.load(self.gpa, self.eng, self.paths.chai1_model, self.bf16);
        }
        const em: ?*esm2.Esm2Model = if (need_esm2) try self.ensureEsm2() else null;
        return .{ .esm = em, .model = &self.chai1_model.? };
    }

    pub fn ensureAf2(self: *ModelPool) !*Af2Slot {
        if (self.af2_slot == null) {
            var store = try st.Store.open(self.gpa, self.paths.af2_model);
            errdefer store.deinit();
            const model = try af2.AlphaFold2.load(self.gpa, self.eng, &store, self.bf16);
            self.af2_slot = .{ .store = store, .model = model };
        }
        return &self.af2_slot.?;
    }

    pub fn ensureAf2Multimer(self: *ModelPool) !*Af2Slot {
        if (self.af2_mm_slot == null) {
            var store = try st.Store.open(self.gpa, self.paths.af2_multimer_model);
            errdefer store.deinit();
            const model = try af2.AlphaFold2.load(self.gpa, self.eng, &store, self.bf16);
            self.af2_mm_slot = .{ .store = store, .model = model };
        }
        return &self.af2_mm_slot.?;
    }

    pub fn ensureOpenFold(self: *ModelPool) !*Af2Slot {
        if (self.openfold_slot == null) {
            var store = try st.Store.open(self.gpa, self.paths.openfold_model);
            errdefer store.deinit();
            const model = try af2.AlphaFold2.load(self.gpa, self.eng, &store, self.bf16);
            self.openfold_slot = .{ .store = store, .model = model };
        }
        return &self.openfold_slot.?;
    }

    pub fn ensureBioEmu2(self: *ModelPool) !*BioEmu2Slot {
        if (self.bioemu2_slot == null) {
            var store = try st.Store.open(self.gpa, self.paths.bioemu2_model);
            errdefer store.deinit();
            const model = try bioemu2.BioEmu2.load(self.gpa, self.eng, &store, self.bf16);
            self.bioemu2_slot = .{ .store = store, .model = model };
        }
        return &self.bioemu2_slot.?;
    }

    pub fn ensureE1(self: *ModelPool) !*e1.Model {
        if (self.e1_model == null) {
            self.e1_model = try e1.Model.load(self.gpa, self.eng, self.paths.e1_dir);
        }
        return &self.e1_model.?;
    }

    pub fn preload(self: *ModelPool, spec: []const u8, with_affinity: bool) !void {
        var it = std.mem.splitScalar(u8, spec, ',');
        while (it.next()) |raw| {
            const name = std.mem.trim(u8, raw, " \t\r\n");
            if (name.len == 0) continue;
            if (std.mem.eql(u8, name, "boltz2")) {
                _ = try self.ensureBoltz2();
            } else if (std.mem.eql(u8, name, "affinity") or std.mem.eql(u8, name, "boltz2_aff")) {
                _ = try self.ensureAffinity();
            } else if (std.mem.eql(u8, name, "af3")) {
                _ = try self.ensureAf3();
            } else if (std.mem.eql(u8, name, "protenix2") or std.mem.eql(u8, name, "px2")) {
                _ = try self.ensureProtenix2();
            } else if (std.mem.eql(u8, name, "esmfold2") or std.mem.eql(u8, name, "ef2")) {
                _ = try self.ensureEsmfold2();
            } else if (std.mem.eql(u8, name, "chai1")) {
                _ = try self.ensureChai1(true);
            } else if (std.mem.eql(u8, name, "af2")) {
                _ = try self.ensureAf2();
            } else if (std.mem.eql(u8, name, "af2-multimer")) {
                _ = try self.ensureAf2Multimer();
            } else if (std.mem.eql(u8, name, "openfold") or std.mem.eql(u8, name, "of")) {
                _ = try self.ensureOpenFold();
            } else if (std.mem.eql(u8, name, "bioemu2")) {
                _ = try self.ensureBioEmu2();
            } else if (std.mem.eql(u8, name, "esmc")) {
                _ = try self.ensureEsmc();
            } else if (std.mem.eql(u8, name, "esm2")) {
                _ = try self.ensureEsm2();
            } else if (std.mem.eql(u8, name, "e1")) {
                _ = try self.ensureE1();
            } else {
                return error.UnknownModel;
            }
        }
        if (with_affinity) {
            _ = try self.ensureAffinity();
        }
    }

    pub fn unload(self: *ModelPool, spec: []const u8) !void {
        var it = std.mem.splitScalar(u8, spec, ',');
        while (it.next()) |raw| {
            const name = std.mem.trim(u8, raw, " \t\r\n");
            if (name.len == 0) continue;
            if (std.mem.eql(u8, name, "all")) {
                self.unloadAll();
            } else if (std.mem.eql(u8, name, "boltz2")) {
                if (self.boltz2_slot) |*s| s.deinit();
                self.boltz2_slot = null;
            } else if (std.mem.eql(u8, name, "affinity") or std.mem.eql(u8, name, "boltz2_aff")) {
                if (self.affinity_slot) |*s| s.deinit();
                self.affinity_slot = null;
            } else if (std.mem.eql(u8, name, "af3")) {
                if (self.af3_model) |*m| m.deinit();
                self.af3_model = null;
            } else if (std.mem.eql(u8, name, "protenix2") or std.mem.eql(u8, name, "px2")) {
                if (self.protenix2_model) |*m| m.deinit();
                self.protenix2_model = null;
            } else if (std.mem.eql(u8, name, "esmfold2") or std.mem.eql(u8, name, "ef2")) {
                if (self.esmfold2_model) |*m| m.deinit();
                self.esmfold2_model = null;
            } else if (std.mem.eql(u8, name, "chai1")) {
                if (self.chai1_model) |*m| m.deinit();
                self.chai1_model = null;
            } else if (std.mem.eql(u8, name, "af2")) {
                if (self.af2_slot) |*s| s.deinit();
                self.af2_slot = null;
            } else if (std.mem.eql(u8, name, "af2-multimer")) {
                if (self.af2_mm_slot) |*s| s.deinit();
                self.af2_mm_slot = null;
            } else if (std.mem.eql(u8, name, "openfold") or std.mem.eql(u8, name, "of")) {
                if (self.openfold_slot) |*s| s.deinit();
                self.openfold_slot = null;
            } else if (std.mem.eql(u8, name, "bioemu2")) {
                if (self.bioemu2_slot) |*s| s.deinit();
                self.bioemu2_slot = null;
            } else if (std.mem.eql(u8, name, "esmc")) {
                if (self.esmc_model) |*m| m.deinit();
                self.esmc_model = null;
            } else if (std.mem.eql(u8, name, "esm2")) {
                if (self.esm2_model) |*m| m.deinit();
                self.esm2_model = null;
            } else if (std.mem.eql(u8, name, "e1")) {
                if (self.e1_model) |*m| m.deinit();
                self.e1_model = null;
            } else {
                return error.UnknownModel;
            }
        }
    }

    pub fn writeLoadedListJson(self: *const ModelPool, w: *std.Io.Writer) !void {
        try w.writeByte('[');
        var first = true;
        const add = struct {
            fn f(wr: *std.Io.Writer, fst: *bool, label: []const u8) !void {
                if (!fst.*) try wr.writeByte(',');
                fst.* = false;
                try writeJsonString(wr, label);
            }
        }.f;
        if (self.boltz2_slot != null) try add(w, &first, "boltz2");
        if (self.affinity_slot != null) try add(w, &first, "affinity");
        if (self.af3_model != null) try add(w, &first, "af3");
        if (self.protenix2_model != null) try add(w, &first, "protenix2");
        if (self.esmfold2_model != null) try add(w, &first, "esmfold2");
        if (self.chai1_model != null) try add(w, &first, "chai1");
        if (self.af2_slot != null) try add(w, &first, "af2");
        if (self.af2_mm_slot != null) try add(w, &first, "af2-multimer");
        if (self.openfold_slot != null) try add(w, &first, "openfold");
        if (self.bioemu2_slot != null) try add(w, &first, "bioemu2");
        if (self.esmc_model != null) try add(w, &first, "esmc");
        if (self.esm2_model != null) try add(w, &first, "esm2");
        if (self.e1_model != null) try add(w, &first, "e1");
        try w.writeByte(']');
    }
};

pub const Response = struct {
    status: u16,
    body: []u8,
    should_quit: bool = false,
};

pub fn writeJsonString(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |ch| {
        switch (ch) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            0x08 => try w.writeAll("\\b"),
            0x0c => try w.writeAll("\\f"),
            else => {
                if (ch < 0x20) {
                    try w.print("\\u{x:0>4}", .{ch});
                } else {
                    try w.writeByte(ch);
                }
            },
        }
    }
    try w.writeByte('"');
}

fn writeJsonError(alloc: Allocator, status: u16, msg: []const u8) !Response {
    var aw: std.Io.Writer.Allocating = .init(alloc);
    errdefer aw.deinit();
    try aw.writer.writeAll("{\"ok\":false,\"error\":");
    try writeJsonString(&aw.writer, msg);
    try aw.writer.writeByte('}');
    return .{ .status = status, .body = try aw.toOwnedSlice(), .should_quit = false };
}

fn getStr(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

fn getBool(obj: std.json.ObjectMap, key: []const u8, default: bool) bool {
    const v = obj.get(key) orelse return default;
    return if (v == .bool) v.bool else default;
}

fn getU32(obj: std.json.ObjectMap, key: []const u8, default: u32) u32 {
    const v = obj.get(key) orelse return default;
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else default,
        else => default,
    };
}

fn getU64(obj: std.json.ObjectMap, key: []const u8, default: u64) u64 {
    const v = obj.get(key) orelse return default;
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else default,
        else => default,
    };
}

fn getF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn collectStrOrArray(alloc: Allocator, obj: std.json.ObjectMap, key: []const u8, out: *std.ArrayList([]const u8)) !void {
    const v = obj.get(key) orelse return;
    switch (v) {
        .string => |s| {
            if (s.len > 0) try out.append(alloc, s);
        },
        .array => |arr| {
            for (arr.items) |it| {
                if (it == .string and it.string.len > 0) try out.append(alloc, it.string);
            }
        },
        else => {},
    }
}

pub const ServerState = struct {
    gpa: Allocator,
    io: std.Io,
    eng: *gpu.Engine,
    paths: ServePaths,
    defaults: ServeDefaults,
    pool: ModelPool,
    requests_served: u64 = 0,

    pub fn init(gpa: Allocator, io: std.Io, eng: *gpu.Engine, paths: ServePaths, defaults: ServeDefaults) ServerState {
        return .{
            .gpa = gpa,
            .io = io,
            .eng = eng,
            .paths = paths,
            .defaults = defaults,
            .pool = .{
                .gpa = gpa,
                .eng = eng,
                .paths = paths,
                .bf16 = defaults.bf16,
            },
        };
    }

    pub fn deinit(self: *ServerState) void {
        self.pool.deinit();
    }

    pub fn handleRequestJson(self: *ServerState, req_bytes: []const u8, out_alloc: Allocator) !Response {
        return self.handleRequestWithOp(req_bytes, null, out_alloc);
    }

    pub fn handleRequestWithOp(
        self: *ServerState,
        req_bytes: []const u8,
        forced_op: ?[]const u8,
        out_alloc: Allocator,
    ) !Response {
        const trimmed = std.mem.trim(u8, req_bytes, " \t\r\n");
        if (trimmed.len == 0) {
            if (forced_op) |op| {
                return self.dispatchOp(op, null, out_alloc) catch |err|
                    writeJsonError(out_alloc, 500, @errorName(err));
            }
            return writeJsonError(out_alloc, 400, "empty_request");
        }
        var parsed = std.json.parseFromSlice(std.json.Value, self.gpa, trimmed, .{}) catch {
            return writeJsonError(out_alloc, 400, "invalid_json");
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            return writeJsonError(out_alloc, 400, "request_must_be_json_object");
        }
        const obj = parsed.value.object;
        const op = forced_op orelse (getStr(obj, "op") orelse "fold");
        return self.dispatchOp(op, obj, out_alloc) catch |err|
            writeJsonError(out_alloc, 500, @errorName(err));
    }

    fn dispatchOp(self: *ServerState, op: []const u8, obj_opt: ?std.json.ObjectMap, out_alloc: Allocator) !Response {
        if (std.mem.eql(u8, op, "ping") or std.mem.eql(u8, op, "health")) {
            var aw: std.Io.Writer.Allocating = .init(out_alloc);
            errdefer aw.deinit();
            const w = &aw.writer;
            const backend: []const u8 = if (self.eng.use_cpu) "cpu" else if (self.eng.dev.isCuda()) "cuda" else "metal";
            try w.writeAll("{\"ok\":true,\"version\":");
            try writeJsonString(w, self.defaults.version);
            try w.writeAll(",\"device\":");
            try writeJsonString(w, self.eng.dev.name());
            try w.writeAll(",\"backend\":");
            try writeJsonString(w, backend);
            try w.print(",\"mpp\":{},\"loaded_models\":", .{self.eng.has_mpp and !self.eng.disable_mpp});
            try self.pool.writeLoadedListJson(w);
            try w.print(",\"weight_mib\":{d:.1},\"requests\":{d}}}", .{
                @as(f64, @floatFromInt(self.eng.weight_bytes)) / (1024.0 * 1024.0),
                self.requests_served,
            });
            return .{ .status = 200, .body = try aw.toOwnedSlice() };
        }
        if (std.mem.eql(u8, op, "models")) {
            var aw: std.Io.Writer.Allocating = .init(out_alloc);
            errdefer aw.deinit();
            const w = &aw.writer;
            try w.writeAll("{\"ok\":true,\"loaded_models\":");
            try self.pool.writeLoadedListJson(w);
            try w.writeAll(",\"supported_fold\":[\"boltz2\",\"af3\",\"protenix2\",\"esmfold2\",\"chai1\",\"af2\",\"af2-multimer\",\"openfold\",\"bioemu2\"],\"supported_embed\":[\"esmc\",\"esm2\",\"e1\"]}");
            return .{ .status = 200, .body = try aw.toOwnedSlice() };
        }
        if (std.mem.eql(u8, op, "quit")) {
            var aw: std.Io.Writer.Allocating = .init(out_alloc);
            errdefer aw.deinit();
            try aw.writer.writeAll("{\"ok\":true,\"bye\":true}");
            return .{ .status = 200, .body = try aw.toOwnedSlice(), .should_quit = true };
        }
        const obj = obj_opt orelse return writeJsonError(out_alloc, 400, "missing_json_body");
        if (std.mem.eql(u8, op, "preload")) {
            const mname = getStr(obj, "model") orelse self.defaults.default_model;
            const with_aff = getBool(obj, "affinity", false);
            const t0 = std.Io.Clock.awake.now(self.io);
            self.pool.preload(mname, with_aff) catch |err| {
                if (err == error.UnknownModel) return writeJsonError(out_alloc, 400, "unknown_model");
                return err;
            };
            const ms = elapsedMs(t0, std.Io.Clock.awake.now(self.io));
            var aw: std.Io.Writer.Allocating = .init(out_alloc);
            errdefer aw.deinit();
            const w = &aw.writer;
            try w.writeAll("{\"ok\":true,\"model\":");
            try writeJsonString(w, mname);
            try w.print(",\"elapsed_ms\":{d:.1},\"cache\":", .{ms});
            try writeJsonString(w, @tagName(self.eng.last_wcache_status));
            try w.writeAll(",\"loaded_models\":");
            try self.pool.writeLoadedListJson(w);
            try w.writeByte('}');
            return .{ .status = 200, .body = try aw.toOwnedSlice() };
        }
        if (std.mem.eql(u8, op, "unload")) {
            const mname = getStr(obj, "model") orelse "all";
            self.pool.unload(mname) catch |err| {
                if (err == error.UnknownModel) return writeJsonError(out_alloc, 400, "unknown_model");
                return err;
            };
            var aw: std.Io.Writer.Allocating = .init(out_alloc);
            errdefer aw.deinit();
            const w = &aw.writer;
            try w.writeAll("{\"ok\":true,\"loaded_models\":");
            try self.pool.writeLoadedListJson(w);
            try w.writeByte('}');
            return .{ .status = 200, .body = try aw.toOwnedSlice() };
        }
        if (std.mem.eql(u8, op, "embed")) {
            return self.handleEmbed(obj, out_alloc);
        }
        if (std.mem.eql(u8, op, "fold")) {
            return self.handleFold(obj, out_alloc);
        }
        return writeJsonError(out_alloc, 400, "unknown_op");
    }

    fn handleEmbed(self: *ServerState, obj: std.json.ObjectMap, out_alloc: Allocator) !Response {
        const mname = getStr(obj, "model") orelse "esmc";
        const raw_seq = getStr(obj, "sequence") orelse return writeJsonError(out_alloc, 400, "missing_sequence");
        var clean: std.ArrayList(u8) = .empty;
        defer clean.deinit(self.gpa);
        for (raw_seq) |ch| {
            if (ch != ':' and !std.ascii.isWhitespace(ch)) try clean.append(self.gpa, std.ascii.toUpper(ch));
        }
        if (clean.items.len == 0) return writeJsonError(out_alloc, 400, "empty_sequence");
        const seq = clean.items;
        const out_path = getStr(obj, "out");
        const return_pooled = getBool(obj, "return_pooled", false);

        const t0 = std.Io.Clock.awake.now(self.io);
        var single: []f32 = undefined;
        var dim: u32 = 0;

        if (std.mem.eql(u8, mname, "esmc")) {
            const m = try self.pool.ensureEsmc();
            const raw = try m.embedSequence(self.gpa, self.eng, seq);
            defer self.gpa.free(raw);
            dim = esmc.d_model;
            single = try self.gpa.alloc(f32, seq.len * dim);
            for (0..seq.len) |pos| {
                @memcpy(single[pos * dim ..][0..dim], raw[(pos * esmc.out_layers + (esmc.out_layers - 1)) * dim ..][0..dim]);
            }
        } else if (std.mem.eql(u8, mname, "esm2")) {
            const m = try self.pool.ensureEsm2();
            single = try m.encodeSequence(self.eng, seq);
            dim = esm2.HIDDEN_DIM;
        } else if (std.mem.eql(u8, mname, "e1")) {
            const m = try self.pool.ensureE1();
            const raw = try m.embedSequence(self.gpa, self.eng, seq);
            defer self.gpa.free(raw);
            dim = e1.hidden_size;
            single = try self.gpa.alloc(f32, seq.len * dim);
            for (0..seq.len) |pos| {
                @memcpy(single[pos * dim ..][0..dim], raw[(pos * e1.out_layers + (e1.out_layers - 1)) * dim ..][0..dim]);
            }
        } else {
            return writeJsonError(out_alloc, 400, "unsupported_embed_model");
        }
        defer self.gpa.free(single);

        const pooled = try embeddings.meanPool(self.gpa, single, seq.len, dim);
        defer self.gpa.free(pooled);

        if (out_path) |op| {
            const s_shape = [_]usize{ seq.len, dim };
            const p_shape = [_]usize{dim};
            const entries = [_]st.WriteEntry{
                .{ .name = "single", .dtype = .f32, .shape = &s_shape, .f32_data = single },
                .{ .name = "pooled", .dtype = .f32, .shape = &p_shape, .f32_data = pooled },
            };
            var lbuf: [32]u8 = undefined;
            const meta = [_]st.MetaKV{
                .{ .key = "format", .val = "zfold_plm_embeddings_v1" },
                .{ .key = "model", .val = mname },
                .{ .key = "length", .val = try std.fmt.bufPrint(&lbuf, "{d}", .{seq.len}) },
            };
            try st.writeFile(self.gpa, self.io, op, &entries, &meta);
        }

        const ms = elapsedMs(t0, std.Io.Clock.awake.now(self.io));
        self.requests_served += 1;

        var aw: std.Io.Writer.Allocating = .init(out_alloc);
        errdefer aw.deinit();
        const w = &aw.writer;
        try w.writeAll("{\"ok\":true,\"model\":");
        try writeJsonString(w, mname);
        try w.print(",\"length\":{d},\"dim\":{d},\"elapsed_ms\":{d:.1}", .{ seq.len, dim, ms });
        if (out_path) |op| {
            try w.writeAll(",\"out\":");
            try writeJsonString(w, op);
        }
        if (return_pooled) {
            try w.writeAll(",\"pooled\":[");
            for (pooled, 0..) |val, idx| {
                if (idx > 0) try w.writeByte(',');
                try w.print("{d:.6}", .{val});
            }
            try w.writeByte(']');
        }
        try w.writeByte('}');
        return .{ .status = 200, .body = try aw.toOwnedSlice() };
    }

    fn handleFold(self: *ServerState, obj: std.json.ObjectMap, out_alloc: Allocator) !Response {
        const mname = getStr(obj, "model") orelse self.defaults.default_model;
        const seq_opt = getStr(obj, "sequence");
        const dna_opt = getStr(obj, "dna");
        const rna_opt = getStr(obj, "rna");
        const recycles = getU32(obj, "recycles", self.defaults.recycles);
        const seed = getU64(obj, "seed", self.defaults.seed);
        const steps_override: ?u32 = if (obj.get("steps")) |sv| (if (sv == .integer and sv.integer > 0) @intCast(sv.integer) else null) else null;
        const steps_eff: u32 = steps_override orelse if (self.defaults.steps_set) self.defaults.steps else 200;
        const step_scale_ov = getF32(obj, "step_scale") orelse self.defaults.step_scale;
        const want_affinity = getBool(obj, "affinity", self.defaults.affinity);
        const out_path = getStr(obj, "out");
        const return_cif = getBool(obj, "return_cif", false);

        var smiles_list: std.ArrayList([]const u8) = .empty;
        defer smiles_list.deinit(self.gpa);
        try collectStrOrArray(self.gpa, obj, "smiles", &smiles_list);

        var ccd_list: std.ArrayList([]const u8) = .empty;
        defer ccd_list.deinit(self.gpa);
        try collectStrOrArray(self.gpa, obj, "ccd", &ccd_list);

        var chains: std.ArrayList(boltz2.ChainInput) = .empty;
        defer chains.deinit(self.gpa);
        var prot_chains: std.ArrayList([]const u8) = .empty;
        defer prot_chains.deinit(self.gpa);

        if (seq_opt) |sp| {
            var it = std.mem.splitScalar(u8, sp, ':');
            while (it.next()) |raw| {
                const s = std.mem.trim(u8, raw, " \t\r\n");
                if (s.len > 0) {
                    try prot_chains.append(self.gpa, s);
                    try chains.append(self.gpa, .{ .protein = s });
                }
            }
        }
        if (dna_opt) |sp| {
            var it = std.mem.splitScalar(u8, sp, ':');
            while (it.next()) |raw| {
                const s = std.mem.trim(u8, raw, " \t\r\n");
                if (s.len > 0) try chains.append(self.gpa, .{ .dna = s });
            }
        }
        if (rna_opt) |sp| {
            var it = std.mem.splitScalar(u8, sp, ':');
            while (it.next()) |raw| {
                const s = std.mem.trim(u8, raw, " \t\r\n");
                if (s.len > 0) try chains.append(self.gpa, .{ .rna = s });
            }
        }

        var ligs: std.ArrayList(ligand.Ligand) = .empty;
        defer {
            for (ligs.items) |*l| l.deinit();
            ligs.deinit(self.gpa);
        }
        try ligs.ensureTotalCapacity(self.gpa, smiles_list.items.len + ccd_list.items.len);
        var lig_chain_idx: ?u32 = null;
        for (smiles_list.items, 0..) |smi, idx| {
            const l = try ligand.fromSmiles(self.gpa, smi, "LIG", seed +% idx);
            ligs.appendAssumeCapacity(l);
            if (lig_chain_idx == null) lig_chain_idx = @intCast(chains.items.len);
            try chains.append(self.gpa, .{ .ligand = &ligs.items[ligs.items.len - 1] });
        }
        for (ccd_list.items, 0..) |code, idx| {
            const l = try ligand.loadCcd(self.gpa, self.io, code, self.paths.ccd_dir, self.paths.home, seed +% 1000 +% idx);
            ligs.appendAssumeCapacity(l);
            if (lig_chain_idx == null) lig_chain_idx = @intCast(chains.items.len);
            try chains.append(self.gpa, .{ .ligand = &ligs.items[ligs.items.len - 1] });
        }

        if (chains.items.len == 0) return writeJsonError(out_alloc, 400, "missing_sequence_or_entities");

        const t0 = std.Io.Clock.awake.now(self.io);
        var mean_plddt: ?f32 = null;
        var ptm: ?f32 = null;
        var iptm: ?f32 = null;
        var score: ?f32 = null;
        var ipsae: ?f32 = null;
        var pdockq2: ?f32 = null;
        var lis: ?f32 = null;
        var n_atoms: usize = 0;
        var aff_res: ?affinity.AffinityResult = null;
        var cif_owned: ?[]u8 = null;
        defer if (cif_owned) |c| out_alloc.free(c);

        if (std.mem.eql(u8, mname, "boltz2")) {
            const slot = try self.pool.ensureBoltz2();
            var inp = try boltz2.Boltz2Input.buildComplex(self.gpa, self.eng, chains.items, null, self.defaults.n_msa, null);
            defer inp.deinit();
            var trunk = try slot.model.runTrunk(self.eng, &inp, recycles);
            defer trunk.deinit();
            var dc = try slot.model.runDiffusionConditioning(self.eng, &inp, &trunk);
            defer dc.deinit();
            const coords = try slot.model.sample(self.eng, &inp, &trunk, &dc, steps_eff, seed, boltz2.default_noise_scale, step_scale_ov orelse boltz2.default_step_scale);
            defer self.gpa.free(coords);
            var conf = try slot.model.runConfidence(self.eng, &inp, &trunk, coords);
            defer conf.deinit();

            mean_plddt = conf.mean_plddt;
            ptm = conf.ptm;
            iptm = conf.iptm;
            score = conf.ranking_score;
            ipsae = conf.ipsae;
            pdockq2 = conf.pdockq2;
            lis = conf.lis;
            n_atoms = inp.n_atoms_real;

            if (want_affinity and lig_chain_idx != null and ligs.items.len > 0) {
                const aslot = try self.pool.ensureAffinity();
                const lidx = lig_chain_idx.?;
                var crop = try affinity.cropPocket(self.gpa, chains.items, inp.atoms, coords, lidx, .{});
                defer crop.deinit();
                if (!crop.was_cropped) {
                    var s_aff_owned: ?gpu.metal.Buffer = null;
                    defer if (s_aff_owned) |b| b.deinit();
                    const s_aff = if (inp.n_msa == 1) trunk.s_inputs else blk: {
                        s_aff_owned = try slot.model.computeInputEmbed(self.eng, &inp, true);
                        break :blk s_aff_owned.?;
                    };
                    aff_res = try aslot.model.predict(self.eng, &inp, s_aff, trunk.z_trunk, coords, lidx, ligs.items[0].mol_weight, self.defaults.affinity_mw_correction, false);
                } else {
                    var cinp = try boltz2.Boltz2Input.buildCropped(self.gpa, self.eng, chains.items, null, self.defaults.n_msa, null, crop.keep_mask, null);
                    defer cinp.deinit();
                    var ctrunk = try slot.model.runTrunk(self.eng, &cinp, recycles);
                    defer ctrunk.deinit();
                    var s_aff_owned: ?gpu.metal.Buffer = null;
                    defer if (s_aff_owned) |b| b.deinit();
                    const s_aff = if (cinp.n_msa == 1) ctrunk.s_inputs else blk: {
                        s_aff_owned = try slot.model.computeInputEmbed(self.eng, &cinp, true);
                        break :blk s_aff_owned.?;
                    };
                    const mc = try affinity.mapCoordsToBoltz2(self.gpa, &cinp, inp.atoms, coords);
                    defer self.gpa.free(mc);
                    aff_res = try aslot.model.predict(self.eng, &cinp, s_aff, ctrunk.z_trunk, mc, lidx, ligs.items[0].mol_weight, self.defaults.affinity_mw_correction, true);
                }
            }

            if (out_path) |op| try cif_writer.writeAtomRecordsStructure(self.io, op, inp.atoms, coords, conf.plddt_atom);
            if (return_cif) {
                var cw: std.Io.Writer.Allocating = .init(out_alloc);
                errdefer cw.deinit();
                try cif_writer.writeAtomRecordsCif(&cw.writer, inp.atoms, coords, conf.plddt_atom);
                cif_owned = try cw.toOwnedSlice();
            }
        } else if (std.mem.eql(u8, mname, "af3")) {
            const m = try self.pool.ensureAf3();
            var inp = try af3.Af3Input.build(self.gpa, self.eng, chains.items, null, self.defaults.n_msa);
            defer inp.deinit();
            var trunk = try m.runTrunk(self.eng, &inp, recycles);
            defer trunk.deinit();
            var prep = try m.prepareDiffusion(self.eng, &inp, &trunk);
            defer prep.deinit();
            const stp = steps_override orelse if (self.defaults.steps_set) self.defaults.steps else af3.default_steps;
            const coords = try m.sample(self.eng, &inp, &prep, stp, seed, step_scale_ov orelse af3.default_step_scale);
            defer self.gpa.free(coords);
            var conf = try m.runConfidence(self.eng, &inp, &trunk, coords);
            defer conf.deinit();
            mean_plddt = conf.mean_plddt;
            ptm = conf.ptm;
            iptm = conf.iptm;
            ipsae = conf.ipsae;
            pdockq2 = conf.pdockq2;
            lis = conf.lis;
            score = 0.8 * conf.iptm + 0.2 * conf.ptm;
            n_atoms = inp.n_atoms_real;
            if (out_path) |op| try cif_writer.writeAtomRecordsStructure(self.io, op, inp.atom_records, coords, conf.plddt_atom);
            if (return_cif) {
                var cw: std.Io.Writer.Allocating = .init(out_alloc);
                errdefer cw.deinit();
                try cif_writer.writeAtomRecordsCif(&cw.writer, inp.atom_records, coords, conf.plddt_atom);
                cif_owned = try cw.toOwnedSlice();
            }
        } else if (std.mem.eql(u8, mname, "protenix2") or std.mem.eql(u8, mname, "px2")) {
            const m = try self.pool.ensureProtenix2();
            var inp = try protenix2.Px2Input.build(self.gpa, self.eng, chains.items, null, self.defaults.n_msa);
            defer inp.deinit();
            var trunk = try m.runTrunk(self.eng, &inp, recycles);
            defer trunk.deinit();
            var prep = try m.prepareDiffusion(self.eng, &inp, &trunk);
            defer prep.deinit();
            const stp = steps_override orelse if (self.defaults.steps_set) self.defaults.steps else protenix2.default_steps;
            const coords = try m.sample(self.eng, &inp, &prep, stp, seed, step_scale_ov orelse protenix2.default_step_scale);
            defer self.gpa.free(coords);
            var conf = try m.runConfidence(self.eng, &inp, &trunk, coords);
            defer conf.deinit();
            mean_plddt = conf.mean_plddt;
            ptm = conf.ptm;
            iptm = conf.iptm;
            ipsae = conf.ipsae;
            pdockq2 = conf.pdockq2;
            lis = conf.lis;
            score = 0.8 * conf.iptm + 0.2 * conf.ptm;
            n_atoms = inp.n_atoms_real;
            if (out_path) |op| try cif_writer.writeAtomRecordsStructure(self.io, op, inp.atom_records, coords, conf.plddt_atom);
            if (return_cif) {
                var cw: std.Io.Writer.Allocating = .init(out_alloc);
                errdefer cw.deinit();
                try cif_writer.writeAtomRecordsCif(&cw.writer, inp.atom_records, coords, conf.plddt_atom);
                cif_owned = try cw.toOwnedSlice();
            }
        } else if (std.mem.eql(u8, mname, "esmfold2") or std.mem.eql(u8, mname, "ef2")) {
            const pair = try self.pool.ensureEsmfold2();
            var inp = try esmfold2.Ef2Input.build(self.gpa, self.eng, chains.items);
            defer inp.deinit();
            var trunk = try pair.model.runTrunk(self.eng, pair.esmc, &inp, recycles);
            defer trunk.deinit();
            var prep = try pair.model.prepareDiffusion(self.eng, &inp, &trunk);
            defer prep.deinit();
            const stp = steps_override orelse if (self.defaults.steps_set) self.defaults.steps else esmfold2.default_steps;
            const coords = try pair.model.sample(self.eng, &inp, &prep, stp, seed, step_scale_ov orelse esmfold2.default_step_scale);
            defer self.gpa.free(coords);
            var conf = try pair.model.runConfidence(self.eng, &inp, &trunk, coords);
            defer conf.deinit();
            mean_plddt = conf.mean_plddt;
            ptm = conf.ptm;
            iptm = conf.iptm;
            ipsae = conf.ipsae;
            pdockq2 = conf.pdockq2;
            lis = conf.lis;
            score = 0.8 * conf.iptm + 0.2 * conf.ptm;
            n_atoms = inp.n_atoms_real;
            if (out_path) |op| try cif_writer.writeAtomRecordsStructure(self.io, op, inp.atom_records, coords, conf.plddt_atom);
            if (return_cif) {
                var cw: std.Io.Writer.Allocating = .init(out_alloc);
                errdefer cw.deinit();
                try cif_writer.writeAtomRecordsCif(&cw.writer, inp.atom_records, coords, conf.plddt_atom);
                cif_owned = try cw.toOwnedSlice();
            }
        } else if (std.mem.eql(u8, mname, "chai1")) {
            const pair = try self.pool.ensureChai1(prot_chains.items.len > 0);
            var inp = try chai1.ChaiInput.build(self.gpa, self.eng, pair.model, pair.esm, chains.items, null, self.defaults.n_msa);
            defer inp.deinit();
            var trunk = try pair.model.runTrunk(self.eng, &inp, recycles);
            defer trunk.deinit();
            var prep = try pair.model.prepareDiffusion(self.eng, &inp, &trunk);
            defer prep.deinit();
            const stp = steps_override orelse if (self.defaults.steps_set) self.defaults.steps else chai1.default_steps;
            const coords = try pair.model.sample(self.eng, &inp, &prep, stp, seed);
            defer self.gpa.free(coords);
            var conf = try pair.model.runConfidence(self.eng, &inp, &trunk, coords);
            defer conf.deinit();
            mean_plddt = conf.mean_plddt;
            ptm = conf.ptm;
            iptm = conf.iptm;
            ipsae = conf.ipsae;
            pdockq2 = conf.pdockq2;
            lis = conf.lis;
            score = 0.8 * conf.iptm + 0.2 * conf.ptm;
            n_atoms = inp.n_atoms_real;
            if (out_path) |op| try cif_writer.writeAtomRecordsStructure(self.io, op, inp.atom_records, coords, conf.plddt_atom);
            if (return_cif) {
                var cw: std.Io.Writer.Allocating = .init(out_alloc);
                errdefer cw.deinit();
                try cif_writer.writeAtomRecordsCif(&cw.writer, inp.atom_records, coords, conf.plddt_atom);
                cif_owned = try cw.toOwnedSlice();
            }
        } else if (std.mem.eql(u8, mname, "af2") or std.mem.eql(u8, mname, "af2-multimer") or std.mem.eql(u8, mname, "openfold") or std.mem.eql(u8, mname, "of")) {
            if (prot_chains.items.len == 0 or dna_opt != null or rna_opt != null or ligs.items.len > 0) {
                return writeJsonError(out_alloc, 400, "af2_openfold_protein_only");
            }
            const is_of = std.mem.eql(u8, mname, "openfold") or std.mem.eql(u8, mname, "of");
            const is_mm = !is_of and (std.mem.eql(u8, mname, "af2-multimer") or prot_chains.items.len > 1);
            const slot = if (is_of) try self.pool.ensureOpenFold() else if (is_mm) try self.pool.ensureAf2Multimer() else try self.pool.ensureAf2();
            var inp = try af2.Af2Input.buildMultiMsa(self.gpa, self.eng, prot_chains.items, null, slot.model.is_multimer, 512, 1024);
            defer inp.deinit();
            var res = try slot.model.predictWithTemplates(&inp, recycles, null, self.io, false, false, false, &.{});
            defer res.deinit();
            mean_plddt = res.mean_plddt;
            ptm = res.ptm;
            n_atoms = inp.L;
            if (out_path) |op| try af2.writeStructure(self.gpa, self.io, op, &inp, &res);
            if (return_cif) {
                var cw: std.Io.Writer.Allocating = .init(out_alloc);
                errdefer cw.deinit();
                try af2.writeCif(&cw.writer, &inp, &res);
                cif_owned = try cw.toOwnedSlice();
            }
        } else if (std.mem.eql(u8, mname, "bioemu2")) {
            const slot = try self.pool.ensureBioEmu2();
            var inp = try boltz2.Boltz2Input.buildComplex(self.gpa, self.eng, chains.items, null, self.defaults.n_msa, null);
            defer inp.deinit();
            var trunk = try slot.model.runTrunk(self.eng, &inp, .equilibrium, recycles);
            defer trunk.deinit();
            var ctx = try slot.model.buildStaticContext(self.eng, &inp, &trunk);
            defer ctx.deinit();
            const coords = try slot.model.sample(self.eng, &inp, &ctx, steps_eff, seed, 1.0, step_scale_ov orelse bioemu2.Mode.equilibrium.defaultStepScale());
            defer self.gpa.free(coords);
            n_atoms = inp.n_atoms_real;
            if (out_path) |op| try cif_writer.writeAtomRecordsStructure(self.io, op, inp.atoms, coords, null);
            if (return_cif) {
                var cw: std.Io.Writer.Allocating = .init(out_alloc);
                errdefer cw.deinit();
                try cif_writer.writeAtomRecordsCif(&cw.writer, inp.atoms, coords, null);
                cif_owned = try cw.toOwnedSlice();
            }
        } else {
            return writeJsonError(out_alloc, 400, "unknown_model");
        }

        const ms = elapsedMs(t0, std.Io.Clock.awake.now(self.io));
        self.requests_served += 1;

        var aw: std.Io.Writer.Allocating = .init(out_alloc);
        errdefer aw.deinit();
        const w = &aw.writer;
        try w.writeAll("{\"ok\":true,\"model\":");
        try writeJsonString(w, mname);
        try w.print(",\"n_chains\":{d},\"n_atoms\":{d},\"elapsed_ms\":{d:.1}", .{ chains.items.len, n_atoms, ms });
        if (mean_plddt) |v| try w.print(",\"pLDDT\":{d:.2}", .{v});
        if (ptm) |v| try w.print(",\"pTM\":{d:.4}", .{v});
        if (iptm) |v| try w.print(",\"ipTM\":{d:.4}", .{v});
        if (score) |v| try w.print(",\"score\":{d:.4}", .{v});
        if (ipsae) |v| try w.print(",\"ipsae\":{d:.4}", .{v});
        if (pdockq2) |v| try w.print(",\"pdockq2\":{d:.4}", .{v});
        if (lis) |v| try w.print(",\"lis\":{d:.4}", .{v});
        if (aff_res) |ar| {
            try w.print(
                ",\"affinity\":{{\"pred_value\":{d:.4},\"ic50_uM\":{d:.4},\"delta_g_kcal_mol\":{d:.3},\"prob_binary\":{d:.4},\"mw\":{d:.2}}}",
                .{ ar.pred_value, ar.ic50_uM, ar.delta_g_kcal_mol, ar.prob_binary, ar.mw },
            );
        }
        if (out_path) |op| {
            try w.writeAll(",\"out\":");
            try writeJsonString(w, op);
        }
        if (cif_owned) |c| {
            try w.writeAll(",\"cif\":");
            try writeJsonString(w, c);
        }
        try w.writeByte('}');
        return .{ .status = 200, .body = try aw.toOwnedSlice() };
    }
};

/// Run newline-delimited JSON-over-stdio resident daemon.
pub fn runStdio(state: *ServerState) !void {
    const stdin = std.Io.File.stdin();
    const stdout = std.Io.File.stdout();
    var acc: std.ArrayList(u8) = .empty;
    defer acc.deinit(state.gpa);
    var chunk: [16384]u8 = undefined;

    while (true) {
        const bufs = [_][]u8{chunk[0..]};
        const n = stdin.readStreaming(state.io, &bufs) catch break;
        if (n == 0) break;
        if (acc.items.len + n > max_request_bytes) {
            acc.clearRetainingCapacity();
            const resp = try writeJsonError(state.gpa, 413, "request_too_large");
            defer state.gpa.free(resp.body);
            try stdout.writeStreamingAll(state.io, resp.body);
            try stdout.writeStreamingAll(state.io, "\n");
            continue;
        }
        try acc.appendSlice(state.gpa, chunk[0..n]);

        while (std.mem.indexOfScalar(u8, acc.items, '\n')) |nl| {
            const line = acc.items[0..nl];
            const trimmed = std.mem.trim(u8, line, " \t\r");
            var should_quit = false;
            if (trimmed.len > 0) {
                const resp = try state.handleRequestJson(trimmed, state.gpa);
                defer state.gpa.free(resp.body);
                should_quit = resp.should_quit;
                try stdout.writeStreamingAll(state.io, resp.body);
                try stdout.writeStreamingAll(state.io, "\n");
            }
            const rem = acc.items.len - (nl + 1);
            if (rem > 0) {
                std.mem.copyForwards(u8, acc.items[0..rem], acc.items[nl + 1 ..]);
            }
            acc.items.len = rem;
            if (should_quit) return;
        }
    }

    // Handle final unterminated line on EOF
    const tail = std.mem.trim(u8, acc.items, " \t\r\n");
    if (tail.len > 0) {
        const resp = try state.handleRequestJson(tail, state.gpa);
        defer state.gpa.free(resp.body);
        try stdout.writeStreamingAll(state.io, resp.body);
        try stdout.writeStreamingAll(state.io, "\n");
    }
}

pub const BindSpec = struct {
    host: []const u8,
    port: u16,
};

pub fn parseBindSpec(spec: []const u8) !BindSpec {
    const s = std.mem.trim(u8, spec, " \t\r\n");
    if (s.len == 0) return error.InvalidBindSpec;
    if (std.mem.lastIndexOfScalar(u8, s, ':')) |colon| {
        const host = s[0..colon];
        const port_s = s[colon + 1 ..];
        if (host.len == 0 or port_s.len == 0) return error.InvalidBindSpec;
        const port = std.fmt.parseInt(u16, port_s, 10) catch return error.InvalidBindSpec;
        if (port == 0) return error.InvalidBindSpec;
        return .{ .host = host, .port = port };
    }
    const port = std.fmt.parseInt(u16, s, 10) catch return error.InvalidBindSpec;
    if (port == 0) return error.InvalidBindSpec;
    return .{ .host = "127.0.0.1", .port = port };
}

pub const ParsedHttpHeader = struct {
    method: []const u8,
    path: []const u8,
    content_length: usize,
};

pub fn parseHttpHeader(raw: []const u8) !ParsedHttpHeader {
    var it = std.mem.splitSequence(u8, raw, "\r\n");
    const req_line = it.next() orelse return error.InvalidHttpRequest;
    var parts = std.mem.splitScalar(u8, req_line, ' ');
    const method = parts.next() orelse return error.InvalidHttpRequest;
    const raw_target = parts.next() orelse return error.InvalidHttpRequest;
    if (method.len == 0 or raw_target.len == 0) return error.InvalidHttpRequest;
    const path = if (std.mem.indexOfScalar(u8, raw_target, '?')) |q| raw_target[0..q] else raw_target;

    var content_length: usize = 0;
    while (it.next()) |line| {
        if (line.len == 0) break;
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        if (std.ascii.eqlIgnoreCase(name, "content-length")) {
            const val = std.mem.trim(u8, line[colon + 1 ..], " \t");
            content_length = std.fmt.parseInt(usize, val, 10) catch return error.InvalidHttpRequest;
        }
    }
    return .{ .method = method, .path = path, .content_length = content_length };
}

fn httpReason(status: u16) []const u8 {
    return switch (status) {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        else => "Internal Server Error",
    };
}

fn writeHttpResponse(stream: std.Io.net.Stream, io: std.Io, status: u16, body: []const u8) !void {
    var wbuf: [16 * 1024]u8 = undefined;
    var sw = stream.writer(io, &wbuf);
    const w = &sw.interface;
    if (status == 204) {
        try w.print(
            "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            .{},
        );
    } else {
        try w.print(
            "HTTP/1.1 {d} {s}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
            .{ status, httpReason(status), body.len },
        );
        try w.writeAll(body);
    }
    try w.flush();
}

/// Run single-GPU sequential HTTP/1.1 REST server on `HOST:PORT` (or `PORT` -> `127.0.0.1:PORT`).
pub fn runHttp(state: *ServerState, bind_spec: []const u8) !void {
    const bs = try parseBindSpec(bind_spec);
    const addr = try std.Io.net.IpAddress.parse(bs.host, bs.port);
    var server = try addr.listen(state.io, .{ .reuse_address = true });
    defer server.deinit(state.io);

    std.debug.print("zfold HTTP server listening on http://{s}:{d}\n", .{ bs.host, bs.port });

    while (true) {
        const stream = server.accept(state.io) catch |err| {
            std.debug.print("[serve-http] accept error: {s}\n", .{@errorName(err)});
            continue;
        };
        defer stream.close(state.io);

        var rbuf: [16 * 1024]u8 = undefined;
        var sr = stream.reader(state.io, &rbuf);
        const r = &sr.interface;

        var req_buf: std.ArrayList(u8) = .empty;
        defer req_buf.deinit(state.gpa);

        var hdr_end: ?usize = null;
        while (hdr_end == null) {
            if (req_buf.items.len > 64 * 1024) break;
            const avail = r.peekGreedy(1) catch break;
            if (avail.len == 0) break;
            try req_buf.appendSlice(state.gpa, avail);
            r.toss(avail.len);
            hdr_end = std.mem.indexOf(u8, req_buf.items, "\r\n\r\n");
        }
        const h_end = hdr_end orelse {
            const resp = try writeJsonError(state.gpa, 400, "invalid_http_header");
            defer state.gpa.free(resp.body);
            writeHttpResponse(stream, state.io, resp.status, resp.body) catch {};
            continue;
        };

        const hdr = parseHttpHeader(req_buf.items[0..h_end]) catch {
            const resp = try writeJsonError(state.gpa, 400, "invalid_http_header");
            defer state.gpa.free(resp.body);
            writeHttpResponse(stream, state.io, resp.status, resp.body) catch {};
            continue;
        };
        if (hdr.content_length > max_request_bytes) {
            const resp = try writeJsonError(state.gpa, 413, "request_too_large");
            defer state.gpa.free(resp.body);
            writeHttpResponse(stream, state.io, resp.status, resp.body) catch {};
            continue;
        }

        const body_start = h_end + 4;
        const need_total = body_start + hdr.content_length;
        while (req_buf.items.len < need_total) {
            const avail = r.peekGreedy(1) catch break;
            if (avail.len == 0) break;
            const take = @min(avail.len, need_total - req_buf.items.len);
            try req_buf.appendSlice(state.gpa, avail[0..take]);
            r.toss(take);
        }
        const body = if (req_buf.items.len >= need_total) req_buf.items[body_start..need_total] else "";

        if (std.mem.eql(u8, hdr.method, "OPTIONS")) {
            writeHttpResponse(stream, state.io, 204, "") catch {};
            continue;
        }

        const resp: Response = if (std.mem.eql(u8, hdr.method, "GET") and std.mem.eql(u8, hdr.path, "/health"))
            try state.dispatchOp("ping", null, state.gpa)
        else if (std.mem.eql(u8, hdr.method, "GET") and std.mem.eql(u8, hdr.path, "/v1/models"))
            try state.dispatchOp("models", null, state.gpa)
        else if (std.mem.eql(u8, hdr.method, "POST") and std.mem.eql(u8, hdr.path, "/v1/fold"))
            try state.handleRequestWithOp(body, "fold", state.gpa)
        else if (std.mem.eql(u8, hdr.method, "POST") and std.mem.eql(u8, hdr.path, "/v1/embed"))
            try state.handleRequestWithOp(body, "embed", state.gpa)
        else if (std.mem.eql(u8, hdr.method, "POST") and std.mem.eql(u8, hdr.path, "/v1/preload"))
            try state.handleRequestWithOp(body, "preload", state.gpa)
        else if (std.mem.eql(u8, hdr.method, "POST") and std.mem.eql(u8, hdr.path, "/v1/unload"))
            try state.handleRequestWithOp(body, "unload", state.gpa)
        else if (std.mem.eql(u8, hdr.method, "POST") and std.mem.eql(u8, hdr.path, "/v1/quit"))
            try state.dispatchOp("quit", null, state.gpa)
        else
            try writeJsonError(state.gpa, 404, "not_found");
        defer state.gpa.free(resp.body);

        writeHttpResponse(stream, state.io, resp.status, resp.body) catch {};
        if (resp.should_quit) return;
    }
}

test "serve helpers: parseBindSpec, parseHttpHeader, writeJsonString" {
    const b1 = try parseBindSpec("8080");
    try std.testing.expectEqualStrings("127.0.0.1", b1.host);
    try std.testing.expectEqual(@as(u16, 8080), b1.port);

    const b2 = try parseBindSpec("0.0.0.0:19001");
    try std.testing.expectEqualStrings("0.0.0.0", b2.host);
    try std.testing.expectEqual(@as(u16, 19001), b2.port);

    try std.testing.expectError(error.InvalidBindSpec, parseBindSpec("0"));
    try std.testing.expectError(error.InvalidBindSpec, parseBindSpec("abc"));

    const h = try parseHttpHeader("POST /v1/fold?x=1 HTTP/1.1\r\nHost: localhost\r\ncontent-length: 42");
    try std.testing.expectEqualStrings("POST", h.method);
    try std.testing.expectEqualStrings("/v1/fold", h.path);
    try std.testing.expectEqual(@as(usize, 42), h.content_length);

    var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw.deinit();
    try writeJsonString(&aw.writer, "a\"b\\c\nd");
    try std.testing.expectEqualStrings("\"a\\\"b\\\\c\\nd\"", aw.written());
}

test "serve ServerState ping, models, error handling on CPU engine" {
    const alloc = std.testing.allocator;
    var eng = try gpu.Engine.initWithOptions(.cpu, 1);
    defer eng.deinit();
    const dummy_paths = ServePaths{
        .boltz2_model = "",
        .boltz2_aff = "",
        .af3_model = "",
        .protenix2_model = "",
        .chai1_model = "",
        .chai1_esm2 = "",
        .esmfold2_model = "",
        .af2_model = "",
        .af2_multimer_model = "",
        .openfold_model = "",
        .bioemu2_model = "",
        .esmc_dir = "",
        .e1_dir = "",
    };
    var state = ServerState.init(alloc, std.testing.io, &eng, dummy_paths, .{ .version = "test" });
    defer state.deinit();

    const r_ping = try state.handleRequestJson("{\"op\":\"ping\"}", alloc);
    defer alloc.free(r_ping.body);
    try std.testing.expectEqual(@as(u16, 200), r_ping.status);
    try std.testing.expect(std.mem.indexOf(u8, r_ping.body, "\"ok\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, r_ping.body, "\"backend\":\"cpu\"") != null);

    const r_models = try state.handleRequestJson("{\"op\":\"models\"}", alloc);
    defer alloc.free(r_models.body);
    try std.testing.expectEqual(@as(u16, 200), r_models.status);
    try std.testing.expect(std.mem.indexOf(u8, r_models.body, "\"boltz2\"") != null);

    const r_bad = try state.handleRequestJson("{not json", alloc);
    defer alloc.free(r_bad.body);
    try std.testing.expectEqual(@as(u16, 400), r_bad.status);
    try std.testing.expect(std.mem.indexOf(u8, r_bad.body, "\"invalid_json\"") != null);

    const r_unk = try state.handleRequestJson("{\"op\":\"nope\"}", alloc);
    defer alloc.free(r_unk.body);
    try std.testing.expectEqual(@as(u16, 400), r_unk.status);
    try std.testing.expect(std.mem.indexOf(u8, r_unk.body, "\"unknown_op\"") != null);

    const r_quit = try state.handleRequestJson("{\"op\":\"quit\"}", alloc);
    defer alloc.free(r_quit.body);
    try std.testing.expect(r_quit.should_quit);
}
