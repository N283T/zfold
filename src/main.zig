const std = @import("std");
const build_options = @import("build_options");
const zfold = @import("zfold");

const usage_text =
    \\zfold {s} — standalone multi-model protein structure prediction in Zig + Apple Metal
    \\
    \\Supported models (zero Python/PyTorch/MLX runtime):
    \\  - SimpleFold2 (`155m`, `410m`, `850m`, `3b` + E1-600M + ESMC-6B + Confidence)
    \\  - Boltz-2 (`boltz2` — Protein, DNA, RNA, SMILES/CCD Ligands via zchem)
    \\  - BioEmu2 (`bioemu2` — Equilibrium ensembles & structure prediction via PairMixer + Dual-Stream EDM)
    \\  - AlphaFold 2 (`af2`, `af2-multimer` — Evoformer + IPA Structure Module + pLDDT/pTM/ipTM)
    \\  - ESMFold2 (`esmfold2`, `ef2` — Biohub ESMC-6B + 24-block Pair Trunk + 10-step Karras Diffusion + Confidence)
    \\  - Protenix-2 (`protenix2`, `px2` — ByteDance AF3-scaled Protein/DNA/RNA/Ligand + MSA + Confidence)
    \\  - Chai-1 (`chai1` — Chai Discovery ESM2-3B + Protein/DNA/RNA/Ligand + MSA + Heun Diffusion + Confidence)
    \\
    \\USAGE:
    \\  zfold --sequence <SEQ[:SEQ2...]> -o <output.cif|output.pdb> [OPTIONS]
    \\  zfold --fasta <input.fa> -o <output.cif|output.pdb> [OPTIONS]
    \\  zfold --model boltz2 --sequence <PROT> --smiles <SMI> -o complex.cif
    \\  zfold --model bioemu2 --sequence <PROT> --num-samples 5 -o ensemble.cif
    \\  zfold --model af2 --sequence <PROT> -o af2.cif
    \\  zfold --model esmfold2 --sequence <PROT> -o ef2.cif
    \\  zfold --model protenix2 --sequence <PROT> --smiles <SMI> -o px2.cif
    \\  zfold --model chai1 --sequence <PROT> --smiles <SMI> -o chai1.cif
    \\
    \\OPTIONS:
    \\      --sequence SEQ       Protein amino-acid sequence (use ':' to separate chains)
    \\      --fasta PATH         Input protein FASTA file (multiple records become chains)
    \\      --dna SEQ[:SEQ2]     DNA sequence chain(s) for Boltz-2 / BioEmu2 (A/C/G/T, ':' separated)
    \\      --rna SEQ[:SEQ2]     RNA sequence chain(s) for Boltz-2 / BioEmu2 (A/C/G/U, ':' separated)
    \\      --smiles SMILES      Small-molecule ligand SMILES for Boltz-2 / BioEmu2 (repeatable, via zchem)
    \\      --ccd CODE|PATH      Small-molecule ligand CCD code or .cif file (repeatable)
    \\      --ccd-dir DIR        Directory containing <CODE>.cif or components.cif.gz
    \\      --msa PATH[:PATH2]   Per-chain A3M MSA file(s)
    \\      --n-msa N            Homologous MSA rows (E1 default: 8; Boltz-2/BioEmu2 max: 1024)
    \\  -o, --out PATH           Output structure file (.cif or .pdb, default: fold.cif)
    \\      --model NAME         Model: 155m, 410m, 850m, 3b, boltz2, bioemu2, af2, af2-multimer, esmfold2, protenix2, chai1 (default: 155m)
    \\      --recycles N         Trunk recycling iterations for Boltz-2 / BioEmu2 / AF2 / ESMFold2 (default: 3)
    \\      --steps N            Sampling steps (default: 200; ESMFold2 default: 14)
    \\      --seed N             Random seed (default: 42)
    \\      --num-samples K      Generate K samples (seeds seed..seed+K-1, default: 1)
    \\      --bioemu2-mode MODE  BioEmu2 mode: equilibrium (default) or structure
    \\      --step-scale F       Override EDM step scale (BioEmu2 default: 1.0 equilibrium / 1.5 structure)
    \\      --confidence         Score & rank samples (writes pLDDT B-factors; always on for boltz2)
    \\      --confidence-dir DIR Override SimpleFold2-Confidence safetensors directory
    \\      --json-summary PATH  Write run metadata and confidence metrics as JSON
    \\      --bf16               Store linear weights in BF16 (half memory)
    \\      --cache-dir DIR      Weight cache root (default: ~/.cache/simplefold2)
    \\      --boltz2-dir DIR     Override Boltz-2 safetensors directory (default: ~/.cache/zfold/boltz2)
    \\      --boltz2-oracle DIR  Run stage-by-stage Boltz-2 oracle verification dump into DIR
    \\      --bioemu2-dir DIR    Override BioEmu2 safetensors directory (default: ~/.cache/zfold/bioemu2)
    \\      --bioemu2-oracle DIR Run stage-by-stage BioEmu2 oracle verification dump into DIR
    \\      --af2-weights PATH   Override AF2 .safetensors file (default: ~/.cache/zfold/af2/model_1_ptm.safetensors)
    \\      --af2-oracle DIR     Run stage-by-stage AF2 FP32 oracle verification against DIR
    \\      --esmfold2-dir DIR   Override ESMFold2 safetensors directory (default: ~/.cache/zfold/esmfold2)
    \\      --esmfold2-oracle D  Run stage-by-stage ESMFold2 FP32 oracle verification against D
    \\      --protenix2-dir DIR  Override Protenix-2 safetensors directory (default: ~/.cache/zfold/protenix2)
    \\      --protenix2-oracle D Run stage-by-stage Protenix-2 FP32 oracle verification against D
    \\      --chai1-dir DIR      Override Chai-1 safetensors directory (default: ~/.cache/zfold/chai1)
    \\      --chai1-oracle DIR   Run stage-by-stage Chai-1 FP32 oracle verification against DIR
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
    dna: ?[]const u8 = null,
    rna: ?[]const u8 = null,
    smiles_list: []const []const u8 = &.{},
    ccd_list: []const []const u8 = &.{},
    ccd_dir: ?[]const u8 = null,
    msa_spec: ?[]const u8 = null,
    n_msa: u32 = 8,
    n_msa_set: bool = false,
    out_path: []const u8 = "fold.cif",
    model: []const u8 = "155m",
    recycles: u32 = 3,
    steps: u32 = 200,
    steps_set: bool = false,
    seed: u64 = 42,
    num_samples: u32 = 1,
    confidence: bool = false,
    confidence_dir: ?[]const u8 = null,
    json_summary: ?[]const u8 = null,
    bf16: bool = false,
    cache_dir: ?[]const u8 = null,
    boltz2_dir: ?[]const u8 = null,
    boltz2_oracle: ?[]const u8 = null,
    bioemu2_dir: ?[]const u8 = null,
    bioemu2_oracle: ?[]const u8 = null,
    bioemu2_mode: zfold.bioemu2.Mode = .equilibrium,
    af2_weights: ?[]const u8 = null,
    af2_oracle: ?[]const u8 = null,
    esmfold2_dir: ?[]const u8 = null,
    esmfold2_oracle: ?[]const u8 = null,
    protenix2_dir: ?[]const u8 = null,
    protenix2_oracle: ?[]const u8 = null,
    chai1_dir: ?[]const u8 = null,
    chai1_oracle: ?[]const u8 = null,
    step_scale: ?f32 = null,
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

fn parseArgs(arena: std.mem.Allocator, args: []const []const u8) !Config {
    var c: Config = .{};
    var smiles_arr: std.ArrayList([]const u8) = .empty;
    var ccd_arr: std.ArrayList([]const u8) = .empty;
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
        } else if (std.mem.eql(u8, a, "--dna")) {
            c.dna = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--rna")) {
            c.rna = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--smiles")) {
            try smiles_arr.append(arena, nextVal(args, &i, a));
        } else if (std.mem.eql(u8, a, "--ccd")) {
            try ccd_arr.append(arena, nextVal(args, &i, a));
        } else if (std.mem.eql(u8, a, "--ccd-dir")) {
            c.ccd_dir = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--msa")) {
            c.msa_spec = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--n-msa")) {
            const v = nextVal(args, &i, a);
            c.n_msa = std.fmt.parseInt(u32, v, 10) catch fail("invalid --n-msa '{s}'", .{v});
            c.n_msa_set = true;
        } else if (std.mem.eql(u8, a, "-o") or std.mem.eql(u8, a, "--out")) {
            c.out_path = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--model")) {
            c.model = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--recycles")) {
            const v = nextVal(args, &i, a);
            c.recycles = std.fmt.parseInt(u32, v, 10) catch fail("invalid --recycles '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--boltz2-dir")) {
            c.boltz2_dir = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--boltz2-oracle")) {
            c.boltz2_oracle = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--bioemu2-dir")) {
            c.bioemu2_dir = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--bioemu2-oracle")) {
            c.bioemu2_oracle = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--af2-weights")) {
            c.af2_weights = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--af2-oracle")) {
            c.af2_oracle = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--esmfold2-dir")) {
            c.esmfold2_dir = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--esmfold2-oracle")) {
            c.esmfold2_oracle = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--protenix2-dir")) {
            c.protenix2_dir = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--protenix2-oracle")) {
            c.protenix2_oracle = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--chai1-dir")) {
            c.chai1_dir = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--chai1-oracle")) {
            c.chai1_oracle = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--bioemu2-mode")) {
            const v = nextVal(args, &i, a);
            if (std.mem.eql(u8, v, "equilibrium")) {
                c.bioemu2_mode = .equilibrium;
            } else if (std.mem.eql(u8, v, "structure")) {
                c.bioemu2_mode = .structure;
            } else fail("invalid --bioemu2-mode '{s}' (want equilibrium or structure)", .{v});
        } else if (std.mem.eql(u8, a, "--step-scale")) {
            const v = nextVal(args, &i, a);
            c.step_scale = std.fmt.parseFloat(f32, v) catch fail("invalid --step-scale '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--steps")) {
            const v = nextVal(args, &i, a);
            c.steps = std.fmt.parseInt(u32, v, 10) catch fail("invalid --steps '{s}'", .{v});
            if (c.steps == 0) fail("--steps must be >= 1", .{});
            c.steps_set = true;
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
    c.smiles_list = try smiles_arr.toOwnedSlice(arena);
    c.ccd_list = try ccd_arr.toOwnedSlice(arena);
    const has_any = (c.sequence != null or c.fasta != null or c.dna != null or c.rna != null or c.smiles_list.len > 0 or c.ccd_list.len > 0);
    if (!has_any) fail("provide --sequence, --fasta, --dna, --rna, --smiles, or --ccd (see --help)", .{});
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
    const cfg = try parseArgs(arena, args);

    const home = init.environ_map.get("HOME") orelse ".";

    var eng = zfold.gpu.Engine.init() catch |err| fail("Metal GPU init: {s}", .{@errorName(err)});
    defer eng.deinit();

    if (!cfg.quiet) {
        std.debug.print("zfold {s} on {s} ({d:.1} GiB working set)\n", .{
            build_options.version,
            eng.dev.name(),
            @as(f64, @floatFromInt(eng.dev.working_set)) / (1024.0 * 1024.0 * 1024.0),
        });
    }

    const t_start = std.Io.Clock.awake.now(io);
    if (std.mem.eql(u8, cfg.model, "boltz2")) {
        try runBoltz2(arena, gpa, io, &eng, &cfg, home, t_start);
        return;
    }
    if (std.mem.eql(u8, cfg.model, "bioemu2")) {
        try runBioEmu2(arena, gpa, io, &eng, &cfg, home, t_start);
        return;
    }
    if (std.mem.eql(u8, cfg.model, "af2") or std.mem.eql(u8, cfg.model, "af2-multimer")) {
        try runAf2(arena, gpa, io, &eng, &cfg, home, t_start);
        return;
    }
    if (std.mem.eql(u8, cfg.model, "esmfold2") or std.mem.eql(u8, cfg.model, "ef2")) {
        try runEsmfold2(arena, gpa, io, &eng, &cfg, home, t_start);
        return;
    }
    if (std.mem.eql(u8, cfg.model, "protenix2") or std.mem.eql(u8, cfg.model, "px2")) {
        try runProtenix2(arena, gpa, io, &eng, &cfg, home, t_start);
        return;
    }
    if (std.mem.eql(u8, cfg.model, "chai1")) {
        try runChai1(arena, gpa, io, &eng, &cfg, home, t_start);
        return;
    }

    if (cfg.dna != null or cfg.rna != null or cfg.smiles_list.len > 0 or cfg.ccd_list.len > 0) {
        fail("--dna, --rna, --smiles, and --ccd are supported with --model boltz2 or --model bioemu2", .{});
    }

    const seq_spec: []const u8 = if (cfg.sequence) |s|
        s
    else if (cfg.fasta) |fp|
        try readFasta(arena, io, fp)
    else
        fail("SimpleFold2 requires --sequence or --fasta", .{});

    const cache_root = cfg.cache_dir orelse (init.environ_map.get("SIMPLEFOLD2_CACHE") orelse try std.fs.path.join(arena, &.{ home, ".cache", "simplefold2" }));
    const e1_dir = cfg.e1_dir orelse try std.fs.path.join(arena, &.{ cache_root, "e1-600m" });
    const esmc_dir = cfg.esmc_dir orelse try std.fs.path.join(arena, &.{ cache_root, "esmc-6b" });
    const sf2_subdir = try std.fmt.allocPrint(arena, "simplefold2_{s}", .{cfg.model});
    const sf2_dir = cfg.sf2_dir orelse try std.fs.path.join(arena, &.{ cache_root, sf2_subdir });
    const conf_dir = cfg.confidence_dir orelse try std.fs.path.join(arena, &.{ cache_root, "simplefold2_confidence" });

    var pf = zfold.featurize.buildProtein(gpa, seq_spec) catch |err| fail("featurize: {s}", .{@errorName(err)});
    defer pf.deinit();

    if (!cfg.quiet) {
        std.debug.print("Target: {d} chain(s), {d} residues, {d} heavy atoms\n", .{ pf.chains.len, pf.n_tokens, pf.n_atoms });
    }

    // Parse optional per-chain MSA files for SimpleFold2 E1-600M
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

fn runBoltz2(
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    eng: *zfold.gpu.Engine,
    cfg: *const Config,
    home: []const u8,
    t_start: std.Io.Timestamp,
) !void {
    const b2_dir = cfg.boltz2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "boltz2" });
    const st_path = try std.fs.path.join(arena, &.{ b2_dir, "model.safetensors" });

    // Build heterogeneous biomolecular chain list: protein, DNA, RNA, SMILES/CCD ligands
    var chain_inputs: std.ArrayList(zfold.boltz2.ChainInput) = .empty;
    defer chain_inputs.deinit(gpa);
    var ligands: std.ArrayList(zfold.ligand.Ligand) = .empty;
    defer {
        for (ligands.items) |*l| l.deinit();
        ligands.deinit(gpa);
    }

    const prot_spec_opt: ?[]const u8 = if (cfg.sequence) |s|
        s
    else if (cfg.fasta) |fp|
        try readFasta(arena, io, fp)
    else
        null;

    if (prot_spec_opt) |pspec| {
        var it = std.mem.splitScalar(u8, pspec, ':');
        while (it.next()) |raw| {
            const s = std.mem.trim(u8, raw, " \t\r\n");
            if (s.len > 0) try chain_inputs.append(gpa, .{ .protein = s });
        }
    }
    if (cfg.dna) |dspec| {
        var it = std.mem.splitScalar(u8, dspec, ':');
        while (it.next()) |raw| {
            const s = std.mem.trim(u8, raw, " \t\r\n");
            if (s.len > 0) try chain_inputs.append(gpa, .{ .dna = s });
        }
    }
    if (cfg.rna) |rspec| {
        var it = std.mem.splitScalar(u8, rspec, ':');
        while (it.next()) |raw| {
            const s = std.mem.trim(u8, raw, " \t\r\n");
            if (s.len > 0) try chain_inputs.append(gpa, .{ .rna = s });
        }
    }

    // Reserve ligand slots upfront so pointers stay stable
    try ligands.ensureTotalCapacity(gpa, cfg.smiles_list.len + cfg.ccd_list.len);
    for (cfg.smiles_list, 0..) |smi, idx| {
        var cid_buf: [16]u8 = undefined;
        const cid = try std.fmt.bufPrint(&cid_buf, "LIG{d}", .{idx + 1});
        const lig = zfold.ligand.fromSmiles(gpa, smi, cid, cfg.seed +% idx) catch |err|
            fail("SMILES parse/embed ({s}): {s}", .{ smi, @errorName(err) });
        ligands.appendAssumeCapacity(lig);
        try chain_inputs.append(gpa, .{ .ligand = &ligands.items[ligands.items.len - 1] });
    }
    for (cfg.ccd_list, 0..) |code_or_path, idx| {
        const lig = zfold.ligand.loadCcd(gpa, io, code_or_path, cfg.ccd_dir, home, cfg.seed +% 1000 +% idx) catch |err|
            fail("CCD load ({s}): {s}", .{ code_or_path, @errorName(err) });
        ligands.appendAssumeCapacity(lig);
        try chain_inputs.append(gpa, .{ .ligand = &ligands.items[ligands.items.len - 1] });
    }

    // Optional A3M MSA
    var msa_parsed: ?zfold.msa.Msa = null;
    defer if (msa_parsed) |*m| m.deinit();
    const max_msa: u32 = if (cfg.n_msa_set) cfg.n_msa else 1024;
    if (cfg.msa_spec) |spec| {
        const path = std.mem.trim(u8, spec, " \t\r\n");
        if (path.len > 0) {
            msa_parsed = zfold.msa.Msa.readA3mFile(gpa, io, path, max_msa) catch |err|
                fail("MSA load ({s}): {s}", .{ path, @errorName(err) });
        }
    }

    // Optional oracle ref_pos override
    var ref_pos_ov: ?[]f32 = null;
    defer if (ref_pos_ov) |r| gpa.free(r);
    if (cfg.boltz2_oracle) |odir| {
        const rp_path = try std.fs.path.join(arena, &.{ odir, "ref_pos.bin" });
        ref_pos_ov = readF32File(gpa, io, rp_path) catch null;
    }

    var inp = zfold.boltz2.Boltz2Input.buildComplex(
        gpa,
        eng,
        chain_inputs.items,
        if (msa_parsed) |*m| m else null,
        max_msa,
        ref_pos_ov,
    ) catch |err| fail("Boltz-2 featurize: {s}", .{@errorName(err)});
    defer inp.deinit();

    if (!cfg.quiet) {
        std.debug.print("Target: {d} chain(s), {d} tokens, {d} heavy atoms ({d} ligand(s))\n", .{
            inp.n_chains, inp.n_tokens, inp.n_atoms_real, ligands.items.len,
        });
        if (msa_parsed) |m| {
            if (inp.n_msa > 1) {
                std.debug.print("Loaded Boltz-2 MSA: {d} rows (cap {d})\n", .{ inp.n_msa, max_msa });
            } else if (m.rows.len > 1) {
                std.debug.print("Warning: MSA width ({d}) did not match target/first-chain length; using single-sequence mode\n", .{m.rows[0].len});
            }
        }
    }

    const t0 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) std.debug.print("[1/4] Loading Boltz-2 ({s}, bf16={any})...\n", .{ st_path, cfg.bf16 });
    var store = zfold.safetensors.Store.open(gpa, st_path) catch |err| fail("Boltz-2 open ({s}): {s}", .{ st_path, @errorName(err) });
    defer store.deinit();
    var model = zfold.boltz2.Boltz2.load(gpa, eng, &store, cfg.bf16) catch |err| fail("Boltz-2 load: {s}", .{@errorName(err)});
    defer model.deinit();
    const t1 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) std.debug.print("      Boltz-2 loaded in {d:.0} ms\n", .{elapsedMs(t0, t1)});

    if (!cfg.quiet) std.debug.print("[2/4] Running Boltz-2 trunk ({d} recycles, S={d} MSA rows, L={d} tokens)...\n", .{ cfg.recycles, inp.n_msa, inp.n_tokens });
    var trunk = try model.runTrunk(eng, &inp, cfg.recycles);
    defer trunk.deinit();
    const t2 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) std.debug.print("      Trunk done in {d:.0} ms\n", .{elapsedMs(t1, t2)});

    var dc = try model.runDiffusionConditioning(eng, &inp, &trunk);
    defer dc.deinit();
    const t2b = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) std.debug.print("      DiffusionConditioning done in {d:.0} ms\n", .{elapsedMs(t2, t2b)});

    // Stage-by-stage oracle dump mode
    if (cfg.boltz2_oracle) |odir| {
        const T: usize = inp.n_tokens;
        const N_pad: usize = inp.n_atoms_pad;
        try writeF32File(io, try std.fs.path.join(arena, &.{ odir, "zfold_s_inputs.bin" }), trunk.s_inputs.slice(f32)[0 .. T * zfold.boltz2.token_s]);
        try writeF32File(io, try std.fs.path.join(arena, &.{ odir, "zfold_z_init.bin" }), trunk.z_init.slice(f32)[0 .. T * T * zfold.boltz2.token_z]);
        try writeF32File(io, try std.fs.path.join(arena, &.{ odir, "zfold_s_trunk.bin" }), trunk.s_trunk.slice(f32)[0 .. T * zfold.boltz2.token_s]);
        try writeF32File(io, try std.fs.path.join(arena, &.{ odir, "zfold_z_trunk.bin" }), trunk.z_trunk.slice(f32)[0 .. T * T * zfold.boltz2.token_z]);
        try writeF32File(io, try std.fs.path.join(arena, &.{ odir, "zfold_pdistogram.bin" }), trunk.pdistogram.slice(f32)[0 .. T * T * 64]);
        try writeF32File(io, try std.fs.path.join(arena, &.{ odir, "zfold_diff_q.bin" }), dc.q.slice(f32)[0 .. N_pad * zfold.boltz2.atom_s]);
        try writeF32File(io, try std.fs.path.join(arena, &.{ odir, "zfold_diff_c.bin" }), dc.c.slice(f32)[0 .. N_pad * zfold.boltz2.atom_s]);

        // Deterministic step-0 denoiser check
        const rn_path = try std.fs.path.join(arena, &.{ odir, "step0_r_noisy.bin" });
        if (readF32File(gpa, io, rn_path)) |r_noisy0| {
            defer gpa.free(r_noisy0);
            var dsc = try zfold.boltz2.Boltz2.DiffusionScratch.init(eng, inp.n_tokens, inp.n_atoms_pad);
            defer dsc.deinit();
            try model.prepareSingleBase(eng, &trunk, &dsc, inp.n_tokens);
            const den0 = try gpa.alloc(f32, N_pad * 3);
            defer gpa.free(den0);
            const sigma0: f32 = zfold.boltz2.sigma_data * zfold.boltz2.sigma_max * (1.0 + zfold.boltz2.gamma_0);
            try model.denoiseStep(eng, &inp, &dc, &dsc, r_noisy0, sigma0, den0);
            try writeF32File(io, try std.fs.path.join(arena, &.{ odir, "zfold_step0_denoised.bin" }), den0);
        } else |_| {}

        // Confidence check on oracle's sample_coords.bin
        const sc_path = try std.fs.path.join(arena, &.{ odir, "sample_coords.bin" });
        if (readF32File(gpa, io, sc_path)) |ocoords| {
            defer gpa.free(ocoords);
            var oconf = try model.runConfidence(eng, &inp, &trunk, ocoords);
            defer oconf.deinit();
            try writeF32File(io, try std.fs.path.join(arena, &.{ odir, "zfold_plddt.bin" }), oconf.plddt_token);
            std.debug.print("Oracle confidence check: pLDDT={d:.2} pTM={d:.4} ipTM={d:.4} gPDE={d:.4}\n", .{
                oconf.mean_plddt, oconf.ptm, oconf.iptm, oconf.gpde,
            });
        } else |_| {}
    }

    const K: usize = cfg.num_samples;
    if (!cfg.quiet) std.debug.print("[3/4] Sampling Boltz-2 diffusion ({d} sample(s) x {d} steps, seed={d})...\n", .{ K, cfg.steps, cfg.seed });
    const samples = try gpa.alloc([]f32, K);
    var samples_done: usize = 0;
    defer {
        for (samples[0..samples_done]) |s| gpa.free(s);
        gpa.free(samples);
    }
    for (0..K) |si| {
        samples[si] = try model.sample(
            eng,
            &inp,
            &trunk,
            &dc,
            cfg.steps,
            cfg.seed +% si,
            zfold.boltz2.default_noise_scale,
            zfold.boltz2.default_step_scale,
        );
        samples_done += 1;
    }
    const t3 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) std.debug.print("      Diffusion done in {d:.0} ms\n", .{elapsedMs(t2b, t3)});

    if (!cfg.quiet) std.debug.print("[4/4] Running Boltz-2 ConfidenceModule...\n", .{});
    const scores = try gpa.alloc(zfold.boltz2.ConfidenceResult, K);
    var scores_done: usize = 0;
    defer {
        for (scores[0..scores_done]) |*s| s.deinit();
        gpa.free(scores);
    }
    for (0..K) |si| {
        scores[si] = try model.runConfidence(eng, &inp, &trunk, samples[si]);
        scores_done += 1;
    }
    const order = try gpa.alloc(usize, K);
    defer gpa.free(order);
    for (order, 0..) |*o, i| o.* = i;
    const SortCtx = struct {
        sc: []const zfold.boltz2.ConfidenceResult,
        pub fn lessThan(ctx: @This(), a: usize, b: usize) bool {
            return ctx.sc[a].ranking_score > ctx.sc[b].ranking_score;
        }
    };
    std.mem.sort(usize, order, SortCtx{ .sc = scores }, SortCtx.lessThan);
    const t4 = std.Io.Clock.awake.now(io);

    if (!cfg.quiet) {
        std.debug.print("      Confidence done in {d:.0} ms:\n", .{elapsedMs(t3, t4)});
        for (order, 0..) |si, rank| {
            const m = scores[si];
            if (inp.n_chains > 1) {
                if (ligands.items.len > 0) {
                    std.debug.print("        rank {d} (seed={d}): score={d:.4} pLDDT={d:.2} pTM={d:.4} ipTM={d:.4} lig_ipTM={d:.4} gPDE={d:.3}\n", .{
                        rank + 1, cfg.seed +% si, m.ranking_score, m.mean_plddt, m.ptm, m.iptm, m.ligand_iptm, m.gpde,
                    });
                } else {
                    std.debug.print("        rank {d} (seed={d}): score={d:.4} pLDDT={d:.2} pTM={d:.4} ipTM={d:.4} gPDE={d:.3}\n", .{
                        rank + 1, cfg.seed +% si, m.ranking_score, m.mean_plddt, m.ptm, m.iptm, m.gpde,
                    });
                }
            } else {
                std.debug.print("        rank {d} (seed={d}): score={d:.4} pLDDT={d:.2} pTM={d:.4} gPDE={d:.3}\n", .{
                    rank + 1, cfg.seed +% si, m.ranking_score, m.mean_plddt, m.ptm, m.gpde,
                });
            }
        }
    }

    const best = order[0];
    const nr3: usize = @as(usize, inp.n_atoms_real) * 3;
    try zfold.cif_writer.writeBoltz2Structure(io, cfg.out_path, &inp, samples[best][0..nr3], scores[best].plddt_atom);
    if (K > 1) {
        for (order, 0..) |si, rank| {
            const p = try sampleOutPath(arena, cfg.out_path, rank + 1);
            try zfold.cif_writer.writeBoltz2Structure(io, p, &inp, samples[si][0..nr3], scores[si].plddt_atom);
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
            "{{\n  \"version\": \"{s}\",\n  \"model\": \"boltz2\",\n  \"bf16\": {any},\n  \"recycles\": {d},\n  \"steps\": {d},\n  \"n_chains\": {d},\n  \"n_tokens\": {d},\n  \"n_atoms\": {d},\n  \"elapsed_s\": {d:.3},\n  \"samples\": [\n",
            .{ build_options.version, cfg.bf16, cfg.recycles, cfg.steps, inp.n_chains, inp.n_tokens, inp.n_atoms_real, total_s },
        );
        for (order, 0..) |si, rank| {
            const spath = if (K == 1) cfg.out_path else try sampleOutPath(arena, cfg.out_path, rank + 1);
            const comma: []const u8 = if (rank + 1 < K) "," else "";
            const m = scores[si];
            try jw.print(
                "    {{\"rank\": {d}, \"seed\": {d}, \"path\": \"{s}\", \"ranking_score\": {d:.5}, \"mean_plddt\": {d:.2}, \"ptm\": {d:.5}, \"iptm\": {d:.5}, \"ligand_iptm\": {d:.5}, \"gpde\": {d:.3}}}{s}\n",
                .{ rank + 1, cfg.seed +% si, spath, m.ranking_score, m.mean_plddt, m.ptm, m.iptm, m.ligand_iptm, m.gpde, comma },
            );
        }
        try jw.writeAll("  ]\n}\n");
        try jw.flush();
    }

    const t_end = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) {
        std.debug.print("Wrote {s} ({d} atoms) in {d:.2} s total.\n", .{ cfg.out_path, inp.n_atoms_real, elapsedMs(t_start, t_end) / 1000.0 });
    }
}

fn runBioEmu2(
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    eng: *zfold.gpu.Engine,
    cfg: *const Config,
    home: []const u8,
    t_start: std.Io.Timestamp,
) !void {
    const be2_dir = cfg.bioemu2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "bioemu2" });
    const st_path = try std.fs.path.join(arena, &.{ be2_dir, "model.safetensors" });

    var chain_inputs: std.ArrayList(zfold.boltz2.ChainInput) = .empty;
    defer chain_inputs.deinit(gpa);
    var ligands: std.ArrayList(zfold.ligand.Ligand) = .empty;
    defer {
        for (ligands.items) |*l| l.deinit();
        ligands.deinit(gpa);
    }

    const prot_spec_opt: ?[]const u8 = if (cfg.sequence) |s|
        s
    else if (cfg.fasta) |fp|
        try readFasta(arena, io, fp)
    else
        null;

    if (prot_spec_opt) |pspec| {
        var it = std.mem.splitScalar(u8, pspec, ':');
        while (it.next()) |raw| {
            const s = std.mem.trim(u8, raw, " \t\r\n");
            if (s.len > 0) try chain_inputs.append(gpa, .{ .protein = s });
        }
    }
    if (cfg.dna) |dspec| {
        var it = std.mem.splitScalar(u8, dspec, ':');
        while (it.next()) |raw| {
            const s = std.mem.trim(u8, raw, " \t\r\n");
            if (s.len > 0) try chain_inputs.append(gpa, .{ .dna = s });
        }
    }
    if (cfg.rna) |rspec| {
        var it = std.mem.splitScalar(u8, rspec, ':');
        while (it.next()) |raw| {
            const s = std.mem.trim(u8, raw, " \t\r\n");
            if (s.len > 0) try chain_inputs.append(gpa, .{ .rna = s });
        }
    }

    try ligands.ensureTotalCapacity(gpa, cfg.smiles_list.len + cfg.ccd_list.len);
    for (cfg.smiles_list, 0..) |smi, idx| {
        var cid_buf: [16]u8 = undefined;
        const cid = try std.fmt.bufPrint(&cid_buf, "LIG{d}", .{idx + 1});
        const lig = zfold.ligand.fromSmiles(gpa, smi, cid, cfg.seed +% idx) catch |err|
            fail("SMILES parse/embed ({s}): {s}", .{ smi, @errorName(err) });
        ligands.appendAssumeCapacity(lig);
        try chain_inputs.append(gpa, .{ .ligand = &ligands.items[ligands.items.len - 1] });
    }
    for (cfg.ccd_list, 0..) |code_or_path, idx| {
        const lig = zfold.ligand.loadCcd(gpa, io, code_or_path, cfg.ccd_dir, home, cfg.seed +% 1000 +% idx) catch |err|
            fail("CCD load ({s}): {s}", .{ code_or_path, @errorName(err) });
        ligands.appendAssumeCapacity(lig);
        try chain_inputs.append(gpa, .{ .ligand = &ligands.items[ligands.items.len - 1] });
    }

    var msa_parsed: ?zfold.msa.Msa = null;
    defer if (msa_parsed) |*m| m.deinit();
    const max_msa: u32 = if (cfg.n_msa_set) cfg.n_msa else 1024;
    if (cfg.msa_spec) |spec| {
        const path = std.mem.trim(u8, spec, " \t\r\n");
        if (path.len > 0) {
            msa_parsed = zfold.msa.Msa.readA3mFile(gpa, io, path, max_msa) catch |err|
                fail("MSA load ({s}): {s}", .{ path, @errorName(err) });
        }
    }

    var ref_pos_ov: ?[]f32 = null;
    defer if (ref_pos_ov) |r| gpa.free(r);
    if (cfg.bioemu2_oracle) |odir| {
        const rp_path = try std.fs.path.join(arena, &.{ odir, "ref_pos.bin" });
        ref_pos_ov = readF32File(gpa, io, rp_path) catch null;
    }

    var inp = zfold.boltz2.Boltz2Input.buildComplex(
        gpa,
        eng,
        chain_inputs.items,
        if (msa_parsed) |*m| m else null,
        max_msa,
        ref_pos_ov,
    ) catch |err| fail("BioEmu2 featurize: {s}", .{@errorName(err)});
    defer inp.deinit();

    const step_scale = cfg.step_scale orelse cfg.bioemu2_mode.defaultStepScale();
    if (!cfg.quiet) {
        std.debug.print("Target: {d} chain(s), {d} tokens, {d} heavy atoms (mode={s}, step_scale={d:.2})\n", .{
            inp.n_chains, inp.n_tokens, inp.n_atoms_real, @tagName(cfg.bioemu2_mode), step_scale,
        });
    }

    const t0 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) std.debug.print("[1/3] Loading BioEmu2 ({s}, bf16={any})...\n", .{ st_path, cfg.bf16 });
    var store = zfold.safetensors.Store.open(gpa, st_path) catch |err| fail("BioEmu2 open ({s}): {s}", .{ st_path, @errorName(err) });
    defer store.deinit();
    var model = zfold.bioemu2.BioEmu2.load(gpa, eng, &store, cfg.bf16) catch |err| fail("BioEmu2 load: {s}", .{@errorName(err)});
    defer model.deinit();
    const t1 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) std.debug.print("      BioEmu2 loaded in {d:.0} ms\n", .{elapsedMs(t0, t1)});

    if (!cfg.quiet) std.debug.print("[2/3] Running BioEmu2 PairMixer trunk ({d} passes, S={d} MSA rows, L={d} tokens)...\n", .{ cfg.recycles + 1, inp.n_msa, inp.n_tokens });
    var trunk = try model.runTrunk(eng, &inp, cfg.bioemu2_mode, cfg.recycles);
    defer trunk.deinit();
    const t2 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) std.debug.print("      Trunk done in {d:.0} ms\n", .{elapsedMs(t1, t2)});

    var ctx = try model.buildStaticContext(eng, &inp, &trunk);
    defer ctx.deinit();
    const t2b = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) std.debug.print("      StaticContext done in {d:.0} ms\n", .{elapsedMs(t2, t2b)});

    // Stage-by-stage oracle dump mode
    if (cfg.bioemu2_oracle) |odir| {
        const T: usize = inp.n_tokens;
        const N_pad: usize = inp.n_atoms_pad;
        try writeF32File(io, try std.fs.path.join(arena, &.{ odir, "zfold_s_inputs.bin" }), trunk.s_inputs.slice(f32)[0 .. T * zfold.bioemu2.s_input_dim]);
        try writeF32File(io, try std.fs.path.join(arena, &.{ odir, "zfold_s_init.bin" }), trunk.s_init.slice(f32)[0 .. T * zfold.bioemu2.token_s]);
        try writeF32File(io, try std.fs.path.join(arena, &.{ odir, "zfold_z_init.bin" }), trunk.z_init.slice(f32)[0 .. T * T * zfold.bioemu2.token_z]);
        try writeF32File(io, try std.fs.path.join(arena, &.{ odir, "zfold_s_trunk.bin" }), trunk.s_trunk.slice(f32)[0 .. T * zfold.bioemu2.token_s]);
        try writeF32File(io, try std.fs.path.join(arena, &.{ odir, "zfold_z_trunk.bin" }), trunk.z_trunk.slice(f32)[0 .. T * T * zfold.bioemu2.token_z]);
        try writeF32File(io, try std.fs.path.join(arena, &.{ odir, "zfold_pdistogram.bin" }), trunk.pdistogram.slice(f32)[0 .. T * T * 64]);
        try writeF32File(io, try std.fs.path.join(arena, &.{ odir, "zfold_ctx_q0.bin" }), ctx.q0.slice(f32)[0 .. N_pad * zfold.bioemu2.atom_s]);
        try writeF32File(io, try std.fs.path.join(arena, &.{ odir, "zfold_ctx_sc0.bin" }), ctx.sc0.slice(f32)[0 .. T * zfold.bioemu2.a_s]);
        try writeF32File(io, try std.fs.path.join(arena, &.{ odir, "zfold_ctx_a0.bin" }), ctx.a0.slice(f32)[0 .. T * zfold.bioemu2.a_s]);

        const rn_path = try std.fs.path.join(arena, &.{ odir, "step0_r_noisy.bin" });
        if (readF32File(gpa, io, rn_path)) |r_noisy0| {
            defer gpa.free(r_noisy0);
            var dsc = try zfold.bioemu2.BioEmu2.DenoiseScratch.init(eng, inp.n_tokens, inp.n_atoms_pad);
            defer dsc.deinit();
            const den0 = try gpa.alloc(f32, N_pad * 3);
            defer gpa.free(den0);
            const sigma0: f32 = zfold.bioemu2.sigma_data * zfold.bioemu2.sigma_max * (1.0 + zfold.bioemu2.gamma_0);
            try model.denoiseStep(eng, &inp, &ctx, &dsc, r_noisy0, sigma0, den0);
            try writeF32File(io, try std.fs.path.join(arena, &.{ odir, "zfold_step0_denoised.bin" }), den0);
        } else |_| {}
    }

    const K: usize = cfg.num_samples;
    if (!cfg.quiet) std.debug.print("[3/3] Sampling BioEmu2 EDM ({d} sample(s) x {d} steps, seed={d})...\n", .{ K, cfg.steps, cfg.seed });
    const nr3: usize = @as(usize, inp.n_atoms_real) * 3;
    for (0..K) |si| {
        const coords = try model.sample(
            eng,
            &inp,
            &ctx,
            cfg.steps,
            cfg.seed +% si,
            zfold.bioemu2.default_noise_scale,
            step_scale,
        );
        defer gpa.free(coords);
        if (si == 0) {
            try zfold.cif_writer.writeBoltz2Structure(io, cfg.out_path, &inp, coords[0..nr3], null);
        }
        if (K > 1) {
            const p = try sampleOutPath(arena, cfg.out_path, si + 1);
            try zfold.cif_writer.writeBoltz2Structure(io, p, &inp, coords[0..nr3], null);
        }
    }
    const t3 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) {
        std.debug.print("      Diffusion done in {d:.0} ms\n", .{elapsedMs(t2b, t3)});
        std.debug.print("Wrote {s} ({d} atoms, {d} sample(s)) in {d:.2} s total.\n", .{ cfg.out_path, inp.n_atoms_real, K, elapsedMs(t_start, t3) / 1000.0 });
    }
}
fn runAf2(
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    eng: *zfold.gpu.Engine,
    cfg: *const Config,
    home: []const u8,
    t_start: std.Io.Timestamp,
) !void {
    if (cfg.dna != null or cfg.rna != null or cfg.smiles_list.len > 0 or cfg.ccd_list.len > 0) {
        fail("AlphaFold 2 supports protein chains only (use --model boltz2 or --model bioemu2 for nucleic acids/ligands)", .{});
    }
    const seq_spec: []const u8 = if (cfg.sequence) |s|
        s
    else if (cfg.fasta) |fp|
        try readFasta(arena, io, fp)
    else
        fail("AlphaFold 2 requires --sequence or --fasta", .{});

    var chain_list: std.ArrayList([]const u8) = .empty;
    defer chain_list.deinit(arena);
    var sit = std.mem.splitScalar(u8, seq_spec, ':');
    while (sit.next()) |raw| {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (s.len > 0) try chain_list.append(arena, s);
    }
    if (chain_list.items.len == 0) fail("empty sequence", .{});

    const want_multimer = std.mem.eql(u8, cfg.model, "af2-multimer") or chain_list.items.len > 1;
    const default_fname = if (want_multimer) "model_1_multimer_v3.safetensors" else "model_1_ptm.safetensors";
    const weights_path = cfg.af2_weights orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "af2", default_fname });

    var store = try zfold.safetensors.Store.open(gpa, weights_path);
    defer store.deinit();

    const t1 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) std.debug.print("[1/2] Loading AlphaFold 2 weights ({s})...\n", .{weights_path});
    var model = try zfold.af2.AlphaFold2.load(gpa, eng, &store, cfg.bf16);
    defer model.deinit();
    const t2 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) std.debug.print("      AF2 ({s}, {d} extra + {d} evoformer blocks) loaded in {d:.0} ms\n", .{
        if (model.is_multimer) "multimer" else "monomer",
        model.extra_blocks.len,
        model.evo_blocks.len,
        elapsedMs(t1, t2),
    });

    // Optional A3M MSA
    var parsed_msa: ?zfold.msa.Msa = null;
    defer if (parsed_msa) |*m| m.deinit();
    if (cfg.msa_spec) |spec| {
        const path = std.mem.trim(u8, spec, " \t\r\n");
        if (path.len > 0) {
            parsed_msa = zfold.msa.Msa.readA3mFile(gpa, io, path, zfold.msa.max_msa_rows) catch |err|
                fail("MSA load ({s}): {s}", .{ path, @errorName(err) });
        }
    }

    const max_msa: usize = if (cfg.n_msa_set) cfg.n_msa else 512;
    var inp = try zfold.af2.Af2Input.build(
        gpa,
        eng,
        chain_list.items,
        if (parsed_msa) |*m| m else null,
        model.is_multimer,
        max_msa,
        1024,
    );
    defer inp.deinit();

    if (!cfg.quiet) {
        std.debug.print("[2/2] Folding L={d} ({d} chain(s), MSA={d}, extra={d}, recycles={d})...\n", .{
            inp.L, inp.n_chains, inp.S, inp.E, cfg.recycles,
        });
    }

    var res = try model.predict(&inp, cfg.recycles, cfg.af2_oracle, io);
    defer res.deinit();

    try zfold.af2.writeStructure(gpa, io, cfg.out_path, &inp, &res);

    const t3 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) {
        if (res.has_tm and inp.n_chains > 1) {
            std.debug.print("      Done in {d:.0} ms | pLDDT={d:.2}  pTM={d:.4}  ipTM={d:.4}  ranking={d:.4}\n", .{
                elapsedMs(t2, t3), res.mean_plddt, res.ptm, res.iptm, res.ranking_score,
            });
        } else if (res.has_tm) {
            std.debug.print("      Done in {d:.0} ms | pLDDT={d:.2}  pTM={d:.4}\n", .{
                elapsedMs(t2, t3), res.mean_plddt, res.ptm,
            });
        } else {
            std.debug.print("      Done in {d:.0} ms | pLDDT={d:.2}\n", .{
                elapsedMs(t2, t3), res.mean_plddt,
            });
        }
        std.debug.print("Wrote {s} in {d:.2} s total.\n", .{ cfg.out_path, elapsedMs(t_start, t3) / 1000.0 });
    }
}

fn runEsmfold2(
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    eng: *zfold.gpu.Engine,
    cfg: *const Config,
    home: []const u8,
    t_start: std.Io.Timestamp,
) !void {
    var chain_inputs: std.ArrayList(zfold.boltz2.ChainInput) = .empty;
    defer chain_inputs.deinit(gpa);

    const prot_spec: ?[]const u8 = if (cfg.sequence) |s| s else if (cfg.fasta) |fp| try readFasta(arena, io, fp) else null;
    if (prot_spec) |ps| {
        var it = std.mem.splitScalar(u8, ps, ':');
        while (it.next()) |raw| {
            const s = std.mem.trim(u8, raw, " \t\r\n");
            if (s.len > 0) try chain_inputs.append(gpa, .{ .protein = s });
        }
    }
    if (cfg.dna) |ds| {
        var it = std.mem.splitScalar(u8, ds, ':');
        while (it.next()) |raw| {
            const s = std.mem.trim(u8, raw, " \t\r\n");
            if (s.len > 0) try chain_inputs.append(gpa, .{ .dna = s });
        }
    }
    if (cfg.rna) |rs| {
        var it = std.mem.splitScalar(u8, rs, ':');
        while (it.next()) |raw| {
            const s = std.mem.trim(u8, raw, " \t\r\n");
            if (s.len > 0) try chain_inputs.append(gpa, .{ .rna = s });
        }
    }

    var ligands: std.ArrayList(zfold.ligand.Ligand) = .empty;
    defer {
        for (ligands.items) |*l| l.deinit();
        ligands.deinit(gpa);
    }
    try ligands.ensureTotalCapacity(gpa, cfg.smiles_list.len + cfg.ccd_list.len);
    for (cfg.smiles_list, 0..) |smi, idx| {
        var cid_buf: [16]u8 = undefined;
        const cid = try std.fmt.bufPrint(&cid_buf, "LIG{d}", .{idx + 1});
        const lig = zfold.ligand.fromSmiles(gpa, smi, cid, cfg.seed +% idx) catch |err|
            fail("SMILES parse/embed ({s}): {s}", .{ smi, @errorName(err) });
        ligands.appendAssumeCapacity(lig);
        try chain_inputs.append(gpa, .{ .ligand = &ligands.items[ligands.items.len - 1] });
    }
    for (cfg.ccd_list, 0..) |code_or_path, idx| {
        const lig = zfold.ligand.loadCcd(gpa, io, code_or_path, cfg.ccd_dir, home, cfg.seed +% 1000 +% idx) catch |err|
            fail("CCD load ({s}): {s}", .{ code_or_path, @errorName(err) });
        ligands.appendAssumeCapacity(lig);
        try chain_inputs.append(gpa, .{ .ligand = &ligands.items[ligands.items.len - 1] });
    }
    if (chain_inputs.items.len == 0) fail("ESMFold2 requires at least one chain", .{});

    var inp = try zfold.esmfold2.Ef2Input.build(gpa, eng, chain_inputs.items);
    defer inp.deinit();

    const cache_root = cfg.cache_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "simplefold2" });
    const esmc_dir = cfg.esmc_dir orelse try std.fs.path.join(arena, &.{ cache_root, "esmc-6b" });
    const ef2_dir = cfg.esmfold2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "esmfold2" });
    const ef2_path = try std.fs.path.join(arena, &.{ ef2_dir, "model.safetensors" });

    const t0 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) {
        std.debug.print("Target: {d} chain(s), {d} tokens, {d} heavy atoms\n", .{ chain_inputs.items.len, inp.n_tokens, inp.n_atoms_real });
        std.debug.print("[1/4] Loading ESMC-6B ({s}) & ESMFold2 ({s})...\n", .{ esmc_dir, ef2_path });
    }
    var esmc_model = try zfold.esmc.Model.load(gpa, eng, esmc_dir, cfg.bf16);
    defer esmc_model.deinit();
    var model = try zfold.esmfold2.Model.load(gpa, eng, ef2_path, cfg.bf16);
    defer model.deinit();
    const t1 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) std.debug.print("      Loaded in {d:.0} ms\n", .{elapsedMs(t0, t1)});

    if (cfg.esmfold2_oracle) |odir| {
        std.debug.print("[oracle] Verifying ESMFold2 FP32 parity against {s}...\n", .{odir});
        try model.verifyOracle(eng, &esmc_model, &inp, odir, io);
        return;
    }

    if (!cfg.quiet) std.debug.print("[2/4] Running ESMC-6B + FoldingTrunk ({d} passes x 24 blocks)...\n", .{cfg.recycles + 1});
    var trunk = try model.runTrunk(eng, &esmc_model, &inp, cfg.recycles);
    defer trunk.deinit();
    const t2 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) std.debug.print("      Trunk done in {d:.0} ms\n", .{elapsedMs(t1, t2)});

    var prep = try model.prepareDiffusion(eng, &inp, &trunk);
    defer prep.deinit();

    const steps = if (cfg.steps_set) cfg.steps else zfold.esmfold2.default_steps;
    const step_scale = cfg.step_scale orelse zfold.esmfold2.default_step_scale;
    const K: usize = cfg.num_samples;
    if (!cfg.quiet) std.debug.print("[3/4] Sampling ESMFold2 Karras EDM ({d} sample(s), schedule={d}, seed={d})...\n", .{ K, steps, cfg.seed });

    const nr3: usize = @as(usize, inp.n_atoms_real) * 3;
    var best_score: f32 = -1.0;
    var best_coords: ?[]f32 = null;
    defer if (best_coords) |bc| gpa.free(bc);
    var best_conf: ?zfold.esmfold2.ConfidenceResult = null;
    defer if (best_conf) |*bc| bc.deinit();

    for (0..K) |si| {
        const coords = try model.sample(eng, &inp, &prep, steps, cfg.seed +% si, step_scale);
        errdefer gpa.free(coords);
        var conf = try model.runConfidence(eng, &inp, &trunk, coords);
        errdefer conf.deinit();
        const is_multi = chain_inputs.items.len > 1;
        const score = if (is_multi) 0.8 * conf.iptm + 0.2 * conf.ptm else conf.ptm;
        if (!cfg.quiet and K > 1) {
            std.debug.print("      sample {d}: pLDDT={d:.2}  pTM={d:.4}  ipTM={d:.4}\n", .{ si, conf.mean_plddt, conf.ptm, conf.iptm });
        }
        if (K > 1) {
            const p = try sampleOutPath(arena, cfg.out_path, si + 1);
            try zfold.cif_writer.writeAtomRecordsStructure(io, p, inp.atom_records, coords[0..nr3], conf.plddt_atom);
        }
        if (best_coords == null or score > best_score) {
            if (best_coords) |old| gpa.free(old);
            if (best_conf) |*old| old.deinit();
            best_score = score;
            best_coords = coords;
            best_conf = conf;
        } else {
            gpa.free(coords);
            conf.deinit();
        }
    }

    const bc = best_coords.?;
    const bconf = best_conf.?;
    try zfold.cif_writer.writeAtomRecordsStructure(io, cfg.out_path, inp.atom_records, bc[0..nr3], bconf.plddt_atom);
    const t3 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) {
        if (chain_inputs.items.len > 1) {
            std.debug.print("[4/4] Done in {d:.0} ms | pLDDT={d:.2}  pTM={d:.4}  ipTM={d:.4}\n", .{
                elapsedMs(t2, t3), bconf.mean_plddt, bconf.ptm, bconf.iptm,
            });
        } else {
            std.debug.print("[4/4] Done in {d:.0} ms | pLDDT={d:.2}  pTM={d:.4}\n", .{
                elapsedMs(t2, t3), bconf.mean_plddt, bconf.ptm,
            });
        }
        std.debug.print("Wrote {s} ({d} atoms, {d} sample(s)) in {d:.2} s total.\n", .{ cfg.out_path, inp.n_atoms_real, K, elapsedMs(t_start, t3) / 1000.0 });
    }
}
fn runProtenix2(
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    eng: *zfold.gpu.Engine,
    cfg: *const Config,
    home: []const u8,
    t_start: std.Io.Timestamp,
) !void {
    var chain_inputs: std.ArrayList(zfold.boltz2.ChainInput) = .empty;
    defer chain_inputs.deinit(gpa);

    const prot_spec: ?[]const u8 = if (cfg.sequence) |s| s else if (cfg.fasta) |fp| try readFasta(arena, io, fp) else null;
    if (prot_spec) |ps| {
        var it = std.mem.splitScalar(u8, ps, ':');
        while (it.next()) |raw| {
            const s = std.mem.trim(u8, raw, " \t\r\n");
            if (s.len > 0) try chain_inputs.append(gpa, .{ .protein = s });
        }
    }
    if (cfg.dna) |ds| {
        var it = std.mem.splitScalar(u8, ds, ':');
        while (it.next()) |raw| {
            const s = std.mem.trim(u8, raw, " \t\r\n");
            if (s.len > 0) try chain_inputs.append(gpa, .{ .dna = s });
        }
    }
    if (cfg.rna) |rs| {
        var it = std.mem.splitScalar(u8, rs, ':');
        while (it.next()) |raw| {
            const s = std.mem.trim(u8, raw, " \t\r\n");
            if (s.len > 0) try chain_inputs.append(gpa, .{ .rna = s });
        }
    }

    var ligands: std.ArrayList(zfold.ligand.Ligand) = .empty;
    defer {
        for (ligands.items) |*l| l.deinit();
        ligands.deinit(gpa);
    }
    try ligands.ensureTotalCapacity(gpa, cfg.smiles_list.len + cfg.ccd_list.len);
    for (cfg.smiles_list, 0..) |smi, idx| {
        var cid_buf: [16]u8 = undefined;
        const cid = try std.fmt.bufPrint(&cid_buf, "LIG{d}", .{idx + 1});
        const lig = zfold.ligand.fromSmiles(gpa, smi, cid, cfg.seed +% idx) catch |err|
            fail("SMILES parse/embed ({s}): {s}", .{ smi, @errorName(err) });
        ligands.appendAssumeCapacity(lig);
        try chain_inputs.append(gpa, .{ .ligand = &ligands.items[ligands.items.len - 1] });
    }
    for (cfg.ccd_list, 0..) |code_or_path, idx| {
        const lig = zfold.ligand.loadCcd(gpa, io, code_or_path, cfg.ccd_dir, home, cfg.seed +% 1000 +% idx) catch |err|
            fail("CCD load ({s}): {s}", .{ code_or_path, @errorName(err) });
        ligands.appendAssumeCapacity(lig);
        try chain_inputs.append(gpa, .{ .ligand = &ligands.items[ligands.items.len - 1] });
    }
    if (chain_inputs.items.len == 0) fail("Protenix-2 requires at least one chain", .{});

    // Optional per-chain A3M MSA
    const max_msa: u32 = if (cfg.n_msa_set) cfg.n_msa else 1024;
    var parsed_msas = try gpa.alloc(?zfold.msa.Msa, chain_inputs.items.len);
    defer {
        for (parsed_msas) |*om| if (om.*) |*m| m.deinit();
        gpa.free(parsed_msas);
    }
    @memset(parsed_msas, null);
    var msa_ptrs = try gpa.alloc(?*const zfold.msa.Msa, chain_inputs.items.len);
    defer gpa.free(msa_ptrs);
    @memset(msa_ptrs, null);

    if (cfg.msa_spec) |spec| {
        var it = std.mem.splitScalar(u8, spec, ':');
        var ci: usize = 0;
        while (it.next()) |raw_p| : (ci += 1) {
            if (ci >= chain_inputs.items.len) break;
            const p = std.mem.trim(u8, raw_p, " \t\r\n");
            if (p.len == 0) continue;
            const data = try std.Io.Dir.cwd().readFileAlloc(io, p, gpa, .unlimited);
            defer gpa.free(data);
            parsed_msas[ci] = try zfold.msa.Msa.parseA3m(gpa, data, max_msa);
            msa_ptrs[ci] = &parsed_msas[ci].?;
        }
    }

    var inp = try zfold.protenix2.Px2Input.build(
        gpa,
        eng,
        chain_inputs.items,
        if (cfg.msa_spec != null) msa_ptrs else null,
        max_msa,
    );
    defer inp.deinit();

    const px2_dir = cfg.protenix2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "protenix2" });
    const px2_path = try std.fs.path.join(arena, &.{ px2_dir, "model.safetensors" });

    const t0 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) {
        std.debug.print("Target: {d} chain(s), {d} tokens, {d} heavy atoms, {d} MSA row(s)\n", .{
            chain_inputs.items.len, inp.n_tokens, inp.n_atoms_real, inp.n_msa,
        });
        std.debug.print("[1/4] Loading Protenix-2 ({s})...\n", .{px2_path});
    }
    var model = try zfold.protenix2.Model.load(gpa, eng, px2_path, cfg.bf16);
    defer model.deinit();
    const t1 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) std.debug.print("      Loaded in {d:.0} ms\n", .{elapsedMs(t0, t1)});

    if (cfg.protenix2_oracle) |odir| {
        std.debug.print("[oracle] Verifying Protenix-2 FP32 parity against {s} (cycles={d})...\n", .{ odir, cfg.recycles + 1 });
        try model.verifyOracle(eng, &inp, odir, cfg.recycles, io);
        return;
    }

    if (!cfg.quiet) std.debug.print("[2/4] Running Protenix-2 Trunk ({d} cycle(s) x [4 MSA + 48 Pairformer])...\n", .{cfg.recycles + 1});
    var trunk = try model.runTrunk(eng, &inp, cfg.recycles);
    defer trunk.deinit();
    const t2 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) std.debug.print("      Trunk done in {d:.0} ms\n", .{elapsedMs(t1, t2)});

    var prep = try model.prepareDiffusion(eng, &inp, &trunk);
    defer prep.deinit();

    const steps = if (cfg.steps_set) cfg.steps else zfold.protenix2.default_steps;
    const step_scale = cfg.step_scale orelse zfold.protenix2.default_step_scale;
    const K: usize = cfg.num_samples;
    if (!cfg.quiet) std.debug.print("[3/4] Sampling Protenix-2 Karras EDM ({d} sample(s), {d} steps, seed={d})...\n", .{ K, steps, cfg.seed });

    const nr3: usize = @as(usize, inp.n_atoms_real) * 3;
    var best_score: f32 = -1.0;
    var best_coords: ?[]f32 = null;
    defer if (best_coords) |bc| gpa.free(bc);
    var best_conf: ?zfold.protenix2.ConfidenceResult = null;
    defer if (best_conf) |*bc| bc.deinit();

    for (0..K) |si| {
        const coords = try model.sample(eng, &inp, &prep, steps, cfg.seed +% si, step_scale);
        errdefer gpa.free(coords);
        var conf = try model.runConfidence(eng, &inp, &trunk, coords);
        errdefer conf.deinit();
        const is_multi = chain_inputs.items.len > 1;
        const score = if (is_multi) 0.8 * conf.iptm + 0.2 * conf.ptm else conf.ptm;
        if (!cfg.quiet and K > 1) {
            std.debug.print("      sample {d}: pLDDT={d:.2}  pTM={d:.4}  ipTM={d:.4}\n", .{ si, conf.mean_plddt, conf.ptm, conf.iptm });
        }
        if (K > 1) {
            const p = try sampleOutPath(arena, cfg.out_path, si + 1);
            try zfold.cif_writer.writeAtomRecordsStructure(io, p, inp.atom_records, coords[0..nr3], conf.plddt_atom);
        }
        if (best_coords == null or score > best_score) {
            if (best_coords) |old| gpa.free(old);
            if (best_conf) |*old| old.deinit();
            best_score = score;
            best_coords = coords;
            best_conf = conf;
        } else {
            gpa.free(coords);
            conf.deinit();
        }
    }

    const bc = best_coords.?;
    const bconf = best_conf.?;
    try zfold.cif_writer.writeAtomRecordsStructure(io, cfg.out_path, inp.atom_records, bc[0..nr3], bconf.plddt_atom);
    const t3 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) {
        if (chain_inputs.items.len > 1) {
            std.debug.print("[4/4] Done in {d:.0} ms | pLDDT={d:.2}  pTM={d:.4}  ipTM={d:.4}\n", .{
                elapsedMs(t2, t3), bconf.mean_plddt, bconf.ptm, bconf.iptm,
            });
        } else {
            std.debug.print("[4/4] Done in {d:.0} ms | pLDDT={d:.2}  pTM={d:.4}\n", .{
                elapsedMs(t2, t3), bconf.mean_plddt, bconf.ptm,
            });
        }
        std.debug.print("Wrote {s} ({d} atoms, {d} sample(s)) in {d:.2} s total.\n", .{ cfg.out_path, inp.n_atoms_real, K, elapsedMs(t_start, t3) / 1000.0 });
    }
}

fn runChai1(
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    eng: *zfold.gpu.Engine,
    cfg: *const Config,
    home: []const u8,
    t_start: std.Io.Timestamp,
) !void {
    var chain_inputs: std.ArrayList(zfold.boltz2.ChainInput) = .empty;
    defer chain_inputs.deinit(gpa);

    var has_protein = false;
    const prot_spec: ?[]const u8 = if (cfg.sequence) |s| s else if (cfg.fasta) |fp| try readFasta(arena, io, fp) else null;
    if (prot_spec) |ps| {
        var it = std.mem.splitScalar(u8, ps, ':');
        while (it.next()) |raw| {
            const s = std.mem.trim(u8, raw, " \t\r\n");
            if (s.len > 0) {
                try chain_inputs.append(gpa, .{ .protein = s });
                has_protein = true;
            }
        }
    }
    if (cfg.dna) |ds| {
        var it = std.mem.splitScalar(u8, ds, ':');
        while (it.next()) |raw| {
            const s = std.mem.trim(u8, raw, " \t\r\n");
            if (s.len > 0) try chain_inputs.append(gpa, .{ .dna = s });
        }
    }
    if (cfg.rna) |rs| {
        var it = std.mem.splitScalar(u8, rs, ':');
        while (it.next()) |raw| {
            const s = std.mem.trim(u8, raw, " \t\r\n");
            if (s.len > 0) try chain_inputs.append(gpa, .{ .rna = s });
        }
    }

    var ligands: std.ArrayList(zfold.ligand.Ligand) = .empty;
    defer {
        for (ligands.items) |*l| l.deinit();
        ligands.deinit(gpa);
    }
    try ligands.ensureTotalCapacity(gpa, cfg.smiles_list.len + cfg.ccd_list.len);
    for (cfg.smiles_list, 0..) |smi, idx| {
        var cid_buf: [16]u8 = undefined;
        const cid = try std.fmt.bufPrint(&cid_buf, "LIG{d}", .{idx + 1});
        const lig = zfold.ligand.fromSmiles(gpa, smi, cid, cfg.seed +% idx) catch |err|
            fail("SMILES parse/embed ({s}): {s}", .{ smi, @errorName(err) });
        ligands.appendAssumeCapacity(lig);
        try chain_inputs.append(gpa, .{ .ligand = &ligands.items[ligands.items.len - 1] });
    }
    for (cfg.ccd_list, 0..) |code_or_path, idx| {
        const lig = zfold.ligand.loadCcd(gpa, io, code_or_path, cfg.ccd_dir, home, cfg.seed +% 1000 +% idx) catch |err|
            fail("CCD load ({s}): {s}", .{ code_or_path, @errorName(err) });
        ligands.appendAssumeCapacity(lig);
        try chain_inputs.append(gpa, .{ .ligand = &ligands.items[ligands.items.len - 1] });
    }
    if (chain_inputs.items.len == 0) fail("Chai-1 requires at least one chain", .{});

    const max_msa: u32 = if (cfg.n_msa_set) cfg.n_msa else 1024;
    var parsed_msas = try gpa.alloc(?zfold.msa.Msa, chain_inputs.items.len);
    defer {
        for (parsed_msas) |*om| if (om.*) |*m| m.deinit();
        gpa.free(parsed_msas);
    }
    @memset(parsed_msas, null);
    var msa_ptrs = try gpa.alloc(?*const zfold.msa.Msa, chain_inputs.items.len);
    defer gpa.free(msa_ptrs);
    @memset(msa_ptrs, null);

    if (cfg.msa_spec) |spec| {
        var it = std.mem.splitScalar(u8, spec, ':');
        var ci: usize = 0;
        while (it.next()) |raw_p| : (ci += 1) {
            if (ci >= chain_inputs.items.len) break;
            const p = std.mem.trim(u8, raw_p, " \t\r\n");
            if (p.len == 0) continue;
            const data = try std.Io.Dir.cwd().readFileAlloc(io, p, gpa, .unlimited);
            defer gpa.free(data);
            parsed_msas[ci] = try zfold.msa.Msa.parseA3m(gpa, data, max_msa);
            msa_ptrs[ci] = &parsed_msas[ci].?;
        }
    }

    const chai_dir = cfg.chai1_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "chai1" });
    const chai_path = try std.fs.path.join(arena, &.{ chai_dir, "model.safetensors" });
    const esm_path = try std.fs.path.join(arena, &.{ chai_dir, "esm2_3b.safetensors" });

    const t0 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) std.debug.print("[1/4] Loading Chai-1 ({s})...\n", .{chai_path});
    var model = try zfold.chai1.Model.load(gpa, eng, chai_path, cfg.bf16);
    defer model.deinit();

    var esm_opt: ?zfold.esm2.Esm2Model = null;
    defer if (esm_opt) |*em| em.deinit();
    if (has_protein) {
        if (!cfg.quiet) std.debug.print("      Loading ESM2-3B ({s})...\n", .{esm_path});
        esm_opt = try zfold.esm2.Esm2Model.load(gpa, eng, esm_path, cfg.bf16);
    }

    var inp = try zfold.chai1.ChaiInput.build(
        gpa,
        eng,
        &model,
        if (esm_opt) |*em| em else null,
        chain_inputs.items,
        if (cfg.msa_spec != null) msa_ptrs else null,
        max_msa,
    );
    defer inp.deinit();
    // Free ESM2-3B immediately after encoding protein chains (~5.6 GB freed!)
    if (esm_opt) |*em| {
        em.deinit();
        esm_opt = null;
    }

    const t1 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) {
        std.debug.print("      Loaded & encoded ({d} chain(s), {d} tokens, {d} heavy atoms, {d} MSA row(s)) in {d:.0} ms\n", .{
            chain_inputs.items.len, inp.n_tokens, inp.n_atoms_real, inp.n_msa, elapsedMs(t0, t1),
        });
    }

    if (cfg.chai1_oracle) |odir| {
        try model.verifyOracle(eng, &inp, odir, cfg.recycles, io);
        return;
    }

    if (!cfg.quiet) std.debug.print("[2/4] Running Chai-1 Trunk ({d} recycle(s) x [4 MSA + 48 Pairformer])...\n", .{cfg.recycles});
    var trunk = try model.runTrunk(eng, &inp, cfg.recycles);
    defer trunk.deinit();
    const t2 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) std.debug.print("      Trunk done in {d:.0} ms\n", .{elapsedMs(t1, t2)});

    var prep = try model.prepareDiffusion(eng, &inp, &trunk);
    defer prep.deinit();

    const steps = if (cfg.steps_set) cfg.steps else zfold.chai1.default_steps;
    const K: usize = cfg.num_samples;
    if (!cfg.quiet) std.debug.print("[3/4] Sampling Chai-1 Heun EDM ({d} sample(s), {d} steps, seed={d})...\n", .{ K, steps, cfg.seed });

    const nr3: usize = @as(usize, inp.n_atoms_real) * 3;
    var best_score: f32 = -1.0;
    var best_coords: ?[]f32 = null;
    defer if (best_coords) |bc| gpa.free(bc);
    var best_conf: ?zfold.chai1.ConfidenceResult = null;
    defer if (best_conf) |*bc| bc.deinit();

    for (0..K) |si| {
        const coords = try model.sample(eng, &inp, &prep, steps, cfg.seed +% si);
        errdefer gpa.free(coords);
        var conf = try model.runConfidence(eng, &inp, &trunk, coords);
        errdefer conf.deinit();
        const is_multi = chain_inputs.items.len > 1;
        const score = if (is_multi) 0.8 * conf.iptm + 0.2 * conf.ptm else conf.ptm;
        if (!cfg.quiet and K > 1) {
            std.debug.print("      sample {d}: pLDDT={d:.2}  pTM={d:.4}  ipTM={d:.4}\n", .{ si, conf.mean_plddt, conf.ptm, conf.iptm });
        }
        if (K > 1) {
            const p = try sampleOutPath(arena, cfg.out_path, si + 1);
            try zfold.cif_writer.writeAtomRecordsStructure(io, p, inp.atom_records, coords[0..nr3], conf.plddt_atom);
        }
        if (best_coords == null or score > best_score) {
            if (best_coords) |old| gpa.free(old);
            if (best_conf) |*old| old.deinit();
            best_score = score;
            best_coords = coords;
            best_conf = conf;
        } else {
            gpa.free(coords);
            conf.deinit();
        }
    }

    const bc = best_coords.?;
    const bconf = best_conf.?;
    try zfold.cif_writer.writeAtomRecordsStructure(io, cfg.out_path, inp.atom_records, bc[0..nr3], bconf.plddt_atom);
    const t3 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) {
        if (chain_inputs.items.len > 1) {
            std.debug.print("[4/4] Done in {d:.0} ms | pLDDT={d:.2}  pTM={d:.4}  ipTM={d:.4}\n", .{
                elapsedMs(t2, t3), bconf.mean_plddt, bconf.ptm, bconf.iptm,
            });
        } else {
            std.debug.print("[4/4] Done in {d:.0} ms | pLDDT={d:.2}  pTM={d:.4}\n", .{
                elapsedMs(t2, t3), bconf.mean_plddt, bconf.ptm,
            });
        }
        std.debug.print("Wrote {s} ({d} atoms, {d} sample(s)) in {d:.2} s total.\n", .{ cfg.out_path, inp.n_atoms_real, K, elapsedMs(t_start, t3) / 1000.0 });
    }
}
