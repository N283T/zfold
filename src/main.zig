const std = @import("std");
const build_options = @import("build_options");
const zfold = @import("zfold");

const usage_text =
    \\zfold {s} — standalone protein structure prediction in Zig + Apple Metal
    \\
    \\Runs Apple SimpleFold2 (E1-600M + ESMC-6B + BioMoleculeFlowTransformer)
    \\directly on Apple silicon Metal GPUs with zero Python/PyTorch runtime.
    \\
    \\USAGE:
    \\  zfold --sequence <SEQ[:SEQ2...]> -o <output.cif|output.pdb> [OPTIONS]
    \\  zfold --fasta <input.fa> -o <output.cif|output.pdb> [OPTIONS]
    \\
    \\OPTIONS:
    \\      --sequence SEQ     Amino-acid sequence (use ':' to separate chains)
    \\      --fasta PATH       Input FASTA file (multiple records become chains)
    \\  -o, --out PATH         Output structure file (.cif or .pdb, default: fold.cif)
    \\      --model NAME       SimpleFold2 variant: 155m, 410m, 850m, 3b (default: 155m)
    \\      --steps N          Sampling steps (default: 200)
    \\      --seed N           Random seed (default: 42)
    \\      --bf16             Store ESMC-6B and SimpleFold2 linear weights in BF16 (half memory)
    \\      --cache-dir DIR    Weight cache root (default: ~/.cache/simplefold2)
    \\      --e1-dir DIR       Override E1-600M safetensors directory
    \\      --esmc-dir DIR     Override ESMC-6B safetensors directory
    \\      --sf2-dir DIR      Override SimpleFold2 safetensors directory
    \\      --dump-plm DIR     Save E1/ESMC raw states (e1.bin, esmc.bin) for oracle checks
    \\      --load-plm DIR     Load precomputed E1/ESMC raw states (skip running PLMs)
    \\      --noise-bin PATH   Load external float32 Gaussian noise stream (oracle parity check)
    \\      --dump-vel0 PATH   Write step-0 predicted velocity float32 binary (oracle parity check)
    \\  -q, --quiet            Suppress progress output
    \\  -h, --help             Show help
    \\  -V, --version          Show version
    \\
;

const Config = struct {
    sequence: ?[]const u8 = null,
    fasta: ?[]const u8 = null,
    out_path: []const u8 = "fold.cif",
    model: []const u8 = "155m",
    steps: u32 = 200,
    seed: u64 = 42,
    bf16: bool = false,
    cache_dir: ?[]const u8 = null,
    e1_dir: ?[]const u8 = null,
    esmc_dir: ?[]const u8 = null,
    sf2_dir: ?[]const u8 = null,
    dump_plm: ?[]const u8 = null,
    load_plm: ?[]const u8 = null,
    noise_bin: ?[]const u8 = null,
    dump_vel0: ?[]const u8 = null,
    quiet: bool = false,
};

fn fail(comptime fmt: []const u8, args: anytype) noreturn {
    std.debug.print("Error: " ++ fmt ++ "\n", args);
    std.process.exit(2);
}

fn parseArgs(args: []const []const u8) Config {
    var c: Config = .{};
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        const nextVal = struct {
            fn get(list: []const []const u8, idx: *usize, flag: []const u8) []const u8 {
                idx.* += 1;
                if (idx.* >= list.len) fail("{s} requires a value", .{flag});
                return list[idx.*];
            }
        }.get;

        if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            std.debug.print(usage_text, .{build_options.version});
            std.process.exit(0);
        } else if (std.mem.eql(u8, a, "-V") or std.mem.eql(u8, a, "--version")) {
            std.debug.print("zfold {s}\n", .{build_options.version});
            std.process.exit(0);
        } else if (std.mem.eql(u8, a, "--sequence")) {
            c.sequence = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--fasta")) {
            c.fasta = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "-o") or std.mem.eql(u8, a, "--out")) {
            c.out_path = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--model")) {
            c.model = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--steps")) {
            const v = nextVal(args, &i, a);
            c.steps = std.fmt.parseInt(u32, v, 10) catch fail("invalid --steps '{s}'", .{v});
            if (c.steps == 0) fail("--steps must be >= 1", .{});
        } else if (std.mem.eql(u8, a, "--seed")) {
            const v = nextVal(args, &i, a);
            c.seed = std.fmt.parseInt(u64, v, 10) catch fail("invalid --seed '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--bf16")) {
            c.bf16 = true;
        } else if (std.mem.eql(u8, a, "--cache-dir")) {
            c.cache_dir = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--e1-dir")) {
            c.e1_dir = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--esmc-dir")) {
            c.esmc_dir = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--sf2-dir")) {
            c.sf2_dir = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--dump-plm")) {
            c.dump_plm = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--load-plm")) {
            c.load_plm = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--noise-bin")) {
            c.noise_bin = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--dump-vel0")) {
            c.dump_vel0 = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "-q") or std.mem.eql(u8, a, "--quiet")) {
            c.quiet = true;
        } else {
            fail("unknown argument '{s}' (see --help)", .{a});
        }
    }
    if (c.sequence == null and c.fasta == null) fail("provide --sequence or --fasta (see --help)", .{});
    return c;
}

fn readFasta(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
    defer allocator.free(raw);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var lines = std.mem.splitScalar(u8, raw, '\n');
    var first_record = true;
    var in_seq = false;
    while (lines.next()) |line_raw| {
        const line = std.mem.trim(u8, line_raw, " \t\r");
        if (line.len == 0) continue;
        if (line[0] == '>') {
            if (!first_record and in_seq) try out.append(allocator, ':');
            first_record = false;
            in_seq = false;
        } else {
            try out.appendSlice(allocator, line);
            in_seq = true;
        }
    }
    return out.toOwnedSlice(allocator);
}

fn readF32File(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![]f32 {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
    defer allocator.free(raw);
    if (raw.len % 4 != 0) return error.InvalidBinarySize;
    const n = raw.len / 4;
    const out = try allocator.alloc(f32, n);
    for (out, 0..) |*dst, i| dst.* = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
    return out;
}

fn writeF32File(io: std.Io, path: []const u8, data: []const f32) !void {
    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, std.mem.sliceAsBytes(data));
}

fn elapsedMs(t0: std.Io.Timestamp, t1: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(arena);
    if (args.len < 2) {
        std.debug.print(usage_text, .{build_options.version});
        return;
    }
    const cfg = parseArgs(args);

    const seq_spec: []const u8 = if (cfg.sequence) |s|
        s
    else
        try readFasta(arena, io, cfg.fasta.?);

    const home = init.environ_map.get("HOME") orelse ".";
    const cache_root = cfg.cache_dir orelse (init.environ_map.get("SIMPLEFOLD2_CACHE") orelse try std.fs.path.join(arena, &.{ home, ".cache", "simplefold2" }));
    const e1_dir = cfg.e1_dir orelse try std.fs.path.join(arena, &.{ cache_root, "e1-600m" });
    const esmc_dir = cfg.esmc_dir orelse try std.fs.path.join(arena, &.{ cache_root, "esmc-6b" });
    const sf2_subdir = try std.fmt.allocPrint(arena, "simplefold2_{s}", .{cfg.model});
    const sf2_dir = cfg.sf2_dir orelse try std.fs.path.join(arena, &.{ cache_root, sf2_subdir });

    var pf = zfold.featurize.buildProtein(gpa, seq_spec) catch |err| fail("featurize: {s}", .{@errorName(err)});
    defer pf.deinit();

    var eng = zfold.gpu.Engine.init() catch |err| fail("Metal GPU init: {s}", .{@errorName(err)});
    defer eng.deinit();

    if (!cfg.quiet) {
        std.debug.print("zfold {s} on {s} ({d:.1} GiB working set)\n", .{
            build_options.version,
            eng.dev.name(),
            @as(f64, @floatFromInt(eng.dev.working_set)) / (1024.0 * 1024.0 * 1024.0),
        });
        std.debug.print("Target: {d} chain(s), {d} residues, {d} heavy atoms\n", .{ pf.chains.len, pf.n_tokens, pf.n_atoms });
    }

    const t_start = std.Io.Clock.awake.now(io);

    // Phase 1 & 2: PLM embeddings (E1-600M and ESMC-6B), run sequentially and freed immediately to minimize peak VRAM!
    var e1_raw: []f32 = undefined;
    var esmc_raw: []f32 = undefined;
    if (cfg.load_plm) |plm_dir| {
        const p_e1 = try std.fs.path.join(arena, &.{ plm_dir, "e1.bin" });
        const p_esmc = try std.fs.path.join(arena, &.{ plm_dir, "esmc.bin" });
        e1_raw = try readF32File(gpa, io, p_e1);
        esmc_raw = try readF32File(gpa, io, p_esmc);
        if (!cfg.quiet) std.debug.print("Loaded cached PLM embeddings from {s}\n", .{plm_dir});
    } else {
        // E1-600M
        {
            const t0 = std.Io.Clock.awake.now(io);
            if (!cfg.quiet) std.debug.print("[1/3] Loading & running E1-600M ({s})...\n", .{e1_dir});
            var m_e1 = zfold.e1.Model.load(gpa, &eng, e1_dir) catch |err| fail("E1 load ({s}): {s}", .{ e1_dir, @errorName(err) });
            defer m_e1.deinit();
            const t1 = std.Io.Clock.awake.now(io);
            e1_raw = try m_e1.embedProtein(gpa, &eng, &pf);
            const t2 = std.Io.Clock.awake.now(io);
            if (!cfg.quiet) std.debug.print("      E1-600M done (load {d:.0} ms, infer {d:.0} ms)\n", .{ elapsedMs(t0, t1), elapsedMs(t1, t2) });
        }
        // ESMC-6B
        {
            const t0 = std.Io.Clock.awake.now(io);
            if (!cfg.quiet) std.debug.print("[2/3] Loading & running ESMC-6B ({s}, bf16={any})...\n", .{ esmc_dir, cfg.bf16 });
            var m_esmc = zfold.esmc.Model.load(gpa, &eng, esmc_dir, cfg.bf16) catch |err| fail("ESMC load ({s}): {s}", .{ esmc_dir, @errorName(err) });
            defer m_esmc.deinit();
            const t1 = std.Io.Clock.awake.now(io);
            esmc_raw = try m_esmc.embedProtein(gpa, &eng, &pf);
            const t2 = std.Io.Clock.awake.now(io);
            if (!cfg.quiet) std.debug.print("      ESMC-6B done (load {d:.0} ms, infer {d:.0} ms)\n", .{ elapsedMs(t0, t1), elapsedMs(t1, t2) });
        }
    }
    defer gpa.free(e1_raw);
    defer gpa.free(esmc_raw);

    if (cfg.dump_plm) |plm_dir| {
        try std.Io.Dir.cwd().createDirPath(io, plm_dir);
        const p_e1 = try std.fs.path.join(arena, &.{ plm_dir, "e1.bin" });
        const p_esmc = try std.fs.path.join(arena, &.{ plm_dir, "esmc.bin" });
        try writeF32File(io, p_e1, e1_raw);
        try writeF32File(io, p_esmc, esmc_raw);
        if (!cfg.quiet) std.debug.print("Saved PLM embeddings to {s}\n", .{plm_dir});
    }

    // Optional external noise & vel0 dump for bit-level oracle parity tests
    var ext_noise: ?[]f32 = null;
    defer if (ext_noise) |n| gpa.free(n);
    if (cfg.noise_bin) |nb| {
        ext_noise = try readF32File(gpa, io, nb);
    }
    var vel0_dump: ?[]f32 = null;
    defer if (vel0_dump) |v| gpa.free(v);
    if (cfg.dump_vel0 != null) {
        vel0_dump = try gpa.alloc(f32, @as(usize, pf.n_atoms) * 3);
    }

    // Phase 3: SimpleFold2 flow-matching denoiser & sampler
    const coords = blk: {
        const t0 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet) std.debug.print("[3/3] Loading & sampling SimpleFold2-{s} ({s}, {d} steps, seed={d})...\n", .{ cfg.model, sf2_dir, cfg.steps, cfg.seed });
        var m_sf2 = zfold.sf2.Model.load(gpa, &eng, sf2_dir, cfg.bf16) catch |err| fail("SimpleFold2 load ({s}): {s}", .{ sf2_dir, @errorName(err) });
        defer m_sf2.deinit();
        const t1 = std.Io.Clock.awake.now(io);
        const out_coords = try m_sf2.sample(gpa, &eng, &pf, e1_raw, esmc_raw, .{
            .num_steps = cfg.steps,
            .seed = cfg.seed,
            .external_noise = ext_noise,
            .dump_step0_vel = vel0_dump,
            .quiet = cfg.quiet,
        });
        const t2 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet) std.debug.print("      SimpleFold2 done (load {d:.0} ms, sample {d:.0} ms)\n", .{ elapsedMs(t0, t1), elapsedMs(t1, t2) });
        break :blk out_coords;
    };
    defer gpa.free(coords);

    if (cfg.dump_vel0) |vp| {
        try writeF32File(io, vp, vel0_dump.?);
    }

    try zfold.cif_writer.writeStructure(io, cfg.out_path, &pf, coords);
    const t_end = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) {
        std.debug.print("Wrote {s} ({d} atoms) in {d:.2} s total.\n", .{ cfg.out_path, pf.n_atoms, elapsedMs(t_start, t_end) / 1000.0 });
    }
}
