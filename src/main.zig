const std = @import("std");
const build_options = @import("build_options");
const zfold = @import("zfold");

const usage_text =
    \\zfold {s} — standalone protein structure prediction in Zig + Apple Metal
    \\
    \\Runs Apple SimpleFold2 (E1-600M + ESMC-6B + BioMoleculeFlowTransformer +
    \\optional Confidence Head & A3M MSA) directly on Apple silicon Metal GPUs
    \\with zero Python/PyTorch/MLX runtime.
    \\
    \\USAGE:
    \\  zfold --sequence <SEQ[:SEQ2...]> -o <output.cif|output.pdb> [OPTIONS]
    \\  zfold --fasta <input.fa> -o <output.cif|output.pdb> [OPTIONS]
    \\
    \\OPTIONS:
    \\      --sequence SEQ       Amino-acid sequence (use ':' to separate chains)
    \\      --fasta PATH         Input FASTA file (multiple records become chains)
    \\      --msa PATH[:PATH2]   Per-chain A3M MSA file(s) for E1-600M context
    \\      --n-msa N            Homologous MSA rows sampled per chain (default: 8)
    \\  -o, --out PATH           Output structure file (.cif or .pdb, default: fold.cif)
    \\      --model NAME         SimpleFold2 variant: 155m, 410m, 850m, 3b (default: 155m)
    \\      --steps N            Sampling steps (default: 200)
    \\      --seed N             Random seed (default: 42)
    \\      --num-samples K      Generate K samples (seeds seed..seed+K-1, default: 1)
    \\      --confidence         Score & rank samples with SimpleFold2-Confidence (writes pLDDT B-factors)
    \\      --confidence-dir DIR Override SimpleFold2-Confidence safetensors directory
    \\      --json-summary PATH  Write run metadata and confidence metrics as JSON
    \\      --bf16               Store ESMC-6B and SimpleFold2 linear weights in BF16 (half memory)
    \\      --cache-dir DIR      Weight cache root (default: ~/.cache/simplefold2)
    \\      --e1-dir DIR         Override E1-600M safetensors directory
    \\      --esmc-dir DIR       Override ESMC-6B safetensors directory
    \\      --sf2-dir DIR        Override SimpleFold2 safetensors directory
    \\      --dump-plm DIR       Save E1/ESMC raw states (e1.bin, esmc.bin) for oracle checks
    \\      --load-plm DIR       Load precomputed E1/ESMC raw states (skip running PLMs)
    \\      --noise-bin PATH     Load external float32 Gaussian noise stream (oracle parity check)
    \\      --dump-vel0 PATH     Write step-0 predicted velocity float32 binary (oracle parity check)
    \\  -q, --quiet              Suppress progress output
    \\  -h, --help               Show help
    \\  -V, --version            Show version
    \\
;

const Config = struct {
    sequence: ?[]const u8 = null,
    fasta: ?[]const u8 = null,
    msa_spec: ?[]const u8 = null,
    n_msa: u32 = 8,
    out_path: []const u8 = "fold.cif",
    model: []const u8 = "155m",
    steps: u32 = 200,
    seed: u64 = 42,
    num_samples: u32 = 1,
    confidence: bool = false,
    confidence_dir: ?[]const u8 = null,
    json_summary: ?[]const u8 = null,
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
        } else if (std.mem.eql(u8, a, "--msa")) {
            c.msa_spec = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--n-msa")) {
            const v = nextVal(args, &i, a);
            c.n_msa = std.fmt.parseInt(u32, v, 10) catch fail("invalid --n-msa '{s}'", .{v});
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
        } else if (std.mem.eql(u8, a, "--num-samples")) {
            const v = nextVal(args, &i, a);
            c.num_samples = std.fmt.parseInt(u32, v, 10) catch fail("invalid --num-samples '{s}'", .{v});
            if (c.num_samples == 0) fail("--num-samples must be >= 1", .{});
        } else if (std.mem.eql(u8, a, "--confidence")) {
            c.confidence = true;
        } else if (std.mem.eql(u8, a, "--confidence-dir")) {
            c.confidence_dir = nextVal(args, &i, a);
            c.confidence = true;
        } else if (std.mem.eql(u8, a, "--json-summary")) {
            c.json_summary = nextVal(args, &i, a);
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

fn sampleOutPath(allocator: std.mem.Allocator, base_path: []const u8, rank: usize) ![]u8 {
    const ext = std.fs.path.extension(base_path);
    const stem = base_path[0 .. base_path.len - ext.len];
    return std.fmt.allocPrint(allocator, "{s}_rank{d}{s}", .{ stem, rank, ext });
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
    const conf_dir = cfg.confidence_dir orelse try std.fs.path.join(arena, &.{ cache_root, "simplefold2_confidence" });

    var pf = zfold.featurize.buildProtein(gpa, seq_spec) catch |err| fail("featurize: {s}", .{@errorName(err)});
    defer pf.deinit();

    // Parse optional per-chain MSA files
    var msa_contexts: ?[][][]u8 = null;
    var msa_const_views: ?[][]const []const u8 = null;
    defer {
        if (msa_contexts) |mc| {
            for (mc) |rows| zfold.msa.freeContext(gpa, rows);
            gpa.free(mc);
        }
        if (msa_const_views) |mv| {
            for (mv) |v| gpa.free(v);
            gpa.free(mv);
        }
    }
    if (cfg.msa_spec) |spec| {
        const mc = try gpa.alloc([][]u8, pf.chains.len);
        for (mc) |*slot| slot.* = try gpa.alloc([]u8, 0);
        msa_contexts = mc;
        const mv = try gpa.alloc([]const []const u8, pf.chains.len);
        for (mv) |*slot| slot.* = try gpa.alloc([]const u8, 0);
        msa_const_views = mv;

        var it = std.mem.splitScalar(u8, spec, ':');
        var ci: usize = 0;
        while (it.next()) |path_raw| : (ci += 1) {
            if (ci >= pf.chains.len) break;
            const path = std.mem.trim(u8, path_raw, " \t\r\n");
            if (path.len == 0) continue;
            var parsed = zfold.msa.Msa.readA3mFile(gpa, io, path, zfold.msa.max_msa_rows) catch |err|
                fail("MSA load ({s}): {s}", .{ path, @errorName(err) });
            defer parsed.deinit();
            gpa.free(mc[ci]);
            mc[ci] = try parsed.sampleContext(gpa, pf.chains[ci].sequence.len, cfg.n_msa, cfg.seed +% ci);
            gpa.free(mv[ci]);
            const view = try gpa.alloc([]const u8, mc[ci].len);
            for (mc[ci], view) |src, *dst| dst.* = src;
            mv[ci] = view;
            if (!cfg.quiet) {
                std.debug.print("Loaded MSA for chain {c}: {d} rows ({d} sampled for E1-600M)\n", .{
                    pf.chains[ci].chain_id,
                    parsed.rows.len,
                    mc[ci].len,
                });
            }
        }
    }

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
    const total_phases: u32 = if (cfg.confidence) 4 else 3;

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
            if (!cfg.quiet) std.debug.print("[1/{d}] Loading & running E1-600M ({s})...\n", .{ total_phases, e1_dir });
            var m_e1 = zfold.e1.Model.load(gpa, &eng, e1_dir) catch |err| fail("E1 load ({s}): {s}", .{ e1_dir, @errorName(err) });
            defer m_e1.deinit();
            const t1 = std.Io.Clock.awake.now(io);
            e1_raw = try m_e1.embedProtein(gpa, &eng, &pf, msa_const_views);
            const t2 = std.Io.Clock.awake.now(io);
            if (!cfg.quiet) std.debug.print("      E1-600M done (load {d:.0} ms, infer {d:.0} ms)\n", .{ elapsedMs(t0, t1), elapsedMs(t1, t2) });
        }
        // ESMC-6B
        {
            const t0 = std.Io.Clock.awake.now(io);
            if (!cfg.quiet) std.debug.print("[2/{d}] Loading & running ESMC-6B ({s}, bf16={any})...\n", .{ total_phases, esmc_dir, cfg.bf16 });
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

    // Phase 3: SimpleFold2 flow-matching denoiser & sampler (K samples, reusing encoding_latent!)
    const K: usize = cfg.num_samples;
    const samples = blk: {
        const t0 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet) std.debug.print("[3/{d}] Loading & sampling SimpleFold2-{s} ({s}, {d} sample(s) x {d} steps, seed={d})...\n", .{
            total_phases, cfg.model, sf2_dir, K, cfg.steps, cfg.seed,
        });
        var m_sf2 = zfold.sf2.Model.load(gpa, &eng, sf2_dir, cfg.bf16) catch |err| fail("SimpleFold2 load ({s}): {s}", .{ sf2_dir, @errorName(err) });
        defer m_sf2.deinit();
        const t1 = std.Io.Clock.awake.now(io);
        const list = try m_sf2.sampleMany(gpa, &eng, &pf, e1_raw, esmc_raw, K, .{
            .num_steps = cfg.steps,
            .seed = cfg.seed,
            .external_noise = ext_noise,
            .dump_step0_vel = vel0_dump,
            .quiet = cfg.quiet,
        });
        const t2 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet) std.debug.print("      SimpleFold2 done (load {d:.0} ms, sample {d:.0} ms)\n", .{ elapsedMs(t0, t1), elapsedMs(t1, t2) });
        break :blk list;
    };
    defer {
        for (samples) |s| gpa.free(s);
        gpa.free(samples);
    }

    if (cfg.dump_vel0) |vp| {
        try writeF32File(io, vp, vel0_dump.?);
    }

    // Phase 4 (optional): SimpleFold2-Confidence scoring & ranking
    var scores: ?[]zfold.confidence.ConfidenceMetrics = null;
    var scores_done: usize = 0;
    defer {
        if (scores) |sc| {
            for (sc[0..scores_done]) |*m| m.deinit();
            gpa.free(sc);
        }
    }

    const order = try gpa.alloc(usize, K);
    defer gpa.free(order);
    for (order, 0..) |*o, i| o.* = i;

    if (cfg.confidence) {
        const t0 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet) std.debug.print("[4/{d}] Loading & running SimpleFold2-Confidence ({s})...\n", .{ total_phases, conf_dir });

        // 4a. Run confidence trunk (SimpleFold2-3B training weights) at t = 1.0, then immediately free trunk VRAM!
        var latents = blk: {
            var conf_trunk = zfold.sf2.Model.load(gpa, &eng, conf_dir, cfg.bf16) catch |err|
                fail("Confidence trunk load ({s}): {s}", .{ conf_dir, @errorName(err) });
            defer conf_trunk.deinit();
            const const_coords = try gpa.alloc([]const f32, K);
            defer gpa.free(const_coords);
            for (samples, const_coords) |s, *d| d.* = s;
            break :blk try conf_trunk.forwardConfidenceLatents(gpa, &eng, &pf, e1_raw, esmc_raw, const_coords);
        };
        defer latents.deinit();

        // 4b. Load ConfidenceHead (confidence.safetensors) and score every sample
        const head_path = try std.fs.path.join(arena, &.{ conf_dir, "confidence.safetensors" });
        var head = zfold.confidence.ConfidenceHead.load(gpa, &eng, head_path) catch |err|
            fail("Confidence head load ({s}): {s}", .{ head_path, @errorName(err) });
        defer head.deinit();

        const sc = try gpa.alloc(zfold.confidence.ConfidenceMetrics, K);
        scores = sc;
        for (0..K) |si| {
            sc[si] = try head.score(gpa, &eng, &pf, latents.s_trunk, latents.flow_latents[si], samples[si]);
            scores_done += 1;
        }

        // Rank descending by AF3 ranking_score
        const SortCtx = struct {
            sc: []const zfold.confidence.ConfidenceMetrics,
            pub fn lessThan(ctx: @This(), a: usize, b: usize) bool {
                return ctx.sc[a].ranking_score > ctx.sc[b].ranking_score;
            }
        };
        std.mem.sort(usize, order, SortCtx{ .sc = sc }, SortCtx.lessThan);

        const t1 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet) {
            std.debug.print("      Confidence done ({d:.0} ms):\n", .{elapsedMs(t0, t1)});
            for (order, 0..) |si, rank| {
                const m = sc[si];
                if (pf.chains.len > 1) {
                    std.debug.print("        rank {d} (seed={d}): score={d:.4} pLDDT={d:.1} pTM={d:.4} ipTM={d:.4} gPDE={d:.2} clash={any}\n", .{
                        rank + 1, cfg.seed +% si, m.ranking_score, m.mean_plddt, m.ptm, m.iptm, m.gpde, m.has_clash,
                    });
                } else {
                    std.debug.print("        rank {d} (seed={d}): score={d:.4} pLDDT={d:.1} pTM={d:.4} gPDE={d:.2}\n", .{
                        rank + 1, cfg.seed +% si, m.ranking_score, m.mean_plddt, m.ptm, m.gpde,
                    });
                }
            }
        }
    }

    // Write best sample to `-o`, and for K > 1 also write `<stem>_rank{1..K}<ext>`
    const best_idx = order[0];
    const best_bf: ?[]const f32 = if (scores) |sc| sc[best_idx].plddt_atom else null;
    try zfold.cif_writer.writeStructure(io, cfg.out_path, &pf, samples[best_idx], best_bf);
    if (K > 1) {
        for (order, 0..) |si, rank| {
            const p = try sampleOutPath(arena, cfg.out_path, rank + 1);
            const bf: ?[]const f32 = if (scores) |sc| sc[si].plddt_atom else null;
            try zfold.cif_writer.writeStructure(io, p, &pf, samples[si], bf);
        }
    }

    if (cfg.json_summary) |jpath| {
        const jfile = try std.Io.Dir.cwd().createFile(io, jpath, .{});
        defer jfile.close(io);
        var jbuf: [16 * 1024]u8 = undefined;
        var jfw = jfile.writerStreaming(io, &jbuf);
        const jw = &jfw.interface;
        const total_s = elapsedMs(t_start, std.Io.Clock.awake.now(io)) / 1000.0;
        try jw.print(
            "{{\n  \"version\": \"{s}\",\n  \"model\": \"simplefold2_{s}\",\n  \"bf16\": {any},\n  \"steps\": {d},\n  \"n_chains\": {d},\n  \"n_tokens\": {d},\n  \"n_atoms\": {d},\n  \"elapsed_s\": {d:.3},\n  \"samples\": [\n",
            .{ build_options.version, cfg.model, cfg.bf16, cfg.steps, pf.chains.len, pf.n_tokens, pf.n_atoms, total_s },
        );
        for (order, 0..) |si, rank| {
            const spath = if (K == 1) cfg.out_path else try sampleOutPath(arena, cfg.out_path, rank + 1);
            const comma: []const u8 = if (rank + 1 < K) "," else "";
            if (scores) |sc| {
                const m = sc[si];
                try jw.print(
                    "    {{\"rank\": {d}, \"seed\": {d}, \"path\": \"{s}\", \"ranking_score\": {d:.5}, \"mean_plddt\": {d:.2}, \"ptm\": {d:.5}, \"iptm\": {d:.5}, \"gpde\": {d:.3}, \"has_clash\": {any}}}{s}\n",
                    .{ rank + 1, cfg.seed +% si, spath, m.ranking_score, m.mean_plddt, m.ptm, m.iptm, m.gpde, m.has_clash, comma },
                );
            } else {
                try jw.print(
                    "    {{\"rank\": {d}, \"seed\": {d}, \"path\": \"{s}\"}}{s}\n",
                    .{ rank + 1, cfg.seed +% si, spath, comma },
                );
            }
        }
        try jw.writeAll("  ]\n}\n");
        try jw.flush();
    }

    const t_end = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) {
        std.debug.print("Wrote {s} ({d} atoms) in {d:.2} s total.\n", .{ cfg.out_path, pf.n_atoms, elapsedMs(t_start, t_end) / 1000.0 });
    }
}
