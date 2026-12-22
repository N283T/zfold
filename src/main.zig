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
    \\      --bf16               Store linear weights in BF16 (2x smaller than FP32)
    \\      --q8                 Quantize bulk linear weights to 8-bit INT8 (G=32, fused Metal GEMM, ~3.5x smaller than FP32)
    \\      --q4                 Quantize bulk linear weights to 4-bit INT4 (G=32 affine, fused Metal GEMM, ~6.4x smaller than FP32)
    \\      --quant MODE         Weight precision: none, bf16, q8, q4 (auto-detects pre-quantized safetensors)
    \\      --cache-dir DIR      Weight cache root (default: ~/.cache/simplefold2)
    \\      --boltz2-dir DIR     Override Boltz-2 safetensors directory (default: ~/.cache/zfold/boltz2)
    \\      --boltz2-aff PATH    Override Boltz-2 affinity safetensors path (default: ~/.cache/zfold/boltz2/affinity.safetensors)
    \\      --boltz2-oracle DIR  Run stage-by-stage Boltz-2 oracle verification dump into DIR
    \\      --boltz2-aff-oracle D Run Boltz-2 affinity FP32 oracle verification against D
    \\      --affinity           Predict protein-ligand binding affinity using Boltz-2 affinity head (works with any ligand-capable model)
    \\      --affinity-pose MODE Affinity 3D pose: input (default, score primary model pose) or rediffuse (Boltz-2 pocket diffusion)
    \\      --affinity-mw-correction Apply Boltz-2 molecular-weight IC50 calibration correction
    \\      --input-structure P  Existing complex structure (.pdb/.cif) for direct --affinity scoring (skips de novo folding)
    \\      --restraints JSON    RGI (Restraint-Guided Inference) JSON config (distance/angle/dihedral/RMSD/conformer; boltz2/protenix2/chai1/esmfold2/bioemu2)
    \\      --inpaint PATH       PATCHR++ partial structure (.pdb/.cif) to complete via Template-Constrained Diffusion + LRD + junction relax
    \\      --inpaint-window N   Stage-2 LRD boundary residue window around each template<->gap edge (default: 3)
    \\      --inpaint-lrd-steps N Stage-2 LRD diffusion steps from sigma=1.5 A (default: 25)
    \\      --inpaint-no-lrd     Disable Stage-2 Local Refinement Diffusion (run Stage-1 TCD only)
    \\      --inpaint-no-relax   Disable PATCHR++ pure-Zig local junction peptide geometry relaxer
    \\      --symmetry GROUP     ShellFold++ symmetric assembly: C<n>, D<n>, T (12), O (24), I (60), or H (helical)
    \\      --sym-copies K       Oligomer crop copies per ShellFold++ pass (default: auto by group, 3-5)
    \\      --sym-rounds R       SymmetryGlue diffusion refinement rounds after axis fitting (default: 1)
    \\      --helix-twist DEG    Helical twist in degrees for --symmetry H (default: 22.03)
    \\      --helix-rise A       Helical rise in Angstroms for --symmetry H (default: 1.41)
    \\      --helix-order N      Cyclic rotational order around helical axis for --symmetry H (default: 1)
    \\      --helix-dyad         Enable perpendicular 2-fold dyad axis for --symmetry H
    \\      --helix-steps N      Helical half-window [-N..+N] copies for --symmetry H (default: 7)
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

const AffinityPoseMode = enum {
    input,
    rediffuse,
};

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
    quant_mode: zfold.gpu.QuantMode = .none,
    cache_dir: ?[]const u8 = null,
    boltz2_dir: ?[]const u8 = null,
    boltz2_aff: ?[]const u8 = null,
    boltz2_oracle: ?[]const u8 = null,
    boltz2_aff_oracle: ?[]const u8 = null,
    affinity: bool = false,
    affinity_pose: AffinityPoseMode = .input,
    affinity_mw_correction: bool = false,
    input_structure: ?[]const u8 = null,
    restraints: ?[]const u8 = null,
    inpaint: ?[]const u8 = null,
    inpaint_window: u32 = 3,
    inpaint_lrd_steps: u32 = 25,
    inpaint_no_lrd: bool = false,
    inpaint_no_relax: bool = false,
    symmetry: ?[]const u8 = null,
    sym_copies: ?u32 = null,
    sym_rounds: u32 = 1,
    helix_twist: f64 = 22.03,
    helix_rise: f64 = 1.41,
    helix_order: u32 = 1,
    helix_dyad: bool = false,
    helix_steps: u32 = 7,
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
        } else if (std.mem.eql(u8, a, "--boltz2-aff")) {
            c.boltz2_aff = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--boltz2-oracle")) {
            c.boltz2_oracle = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--boltz2-aff-oracle")) {
            c.boltz2_aff_oracle = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--affinity")) {
            c.affinity = true;
        } else if (std.mem.eql(u8, a, "--affinity-pose")) {
            const v = nextVal(args, &i, a);
            if (std.mem.eql(u8, v, "input")) {
                c.affinity_pose = .input;
            } else if (std.mem.eql(u8, v, "rediffuse")) {
                c.affinity_pose = .rediffuse;
            } else fail("invalid --affinity-pose '{s}' (want input or rediffuse)", .{v});
        } else if (std.mem.eql(u8, a, "--affinity-mw-correction")) {
            c.affinity_mw_correction = true;
        } else if (std.mem.eql(u8, a, "--input-structure")) {
            c.input_structure = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--restraints")) {
            c.restraints = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--inpaint")) {
            c.inpaint = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--inpaint-window")) {
            const v = nextVal(args, &i, a);
            c.inpaint_window = std.fmt.parseInt(u32, v, 10) catch fail("invalid --inpaint-window '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--inpaint-lrd-steps")) {
            const v = nextVal(args, &i, a);
            c.inpaint_lrd_steps = std.fmt.parseInt(u32, v, 10) catch fail("invalid --inpaint-lrd-steps '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--inpaint-no-lrd")) {
            c.inpaint_no_lrd = true;
        } else if (std.mem.eql(u8, a, "--inpaint-no-relax")) {
            c.inpaint_no_relax = true;
        } else if (std.mem.eql(u8, a, "--symmetry")) {
            c.symmetry = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--sym-copies")) {
            const v = nextVal(args, &i, a);
            c.sym_copies = std.fmt.parseInt(u32, v, 10) catch fail("invalid --sym-copies '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--sym-rounds")) {
            const v = nextVal(args, &i, a);
            c.sym_rounds = std.fmt.parseInt(u32, v, 10) catch fail("invalid --sym-rounds '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--helix-twist")) {
            const v = nextVal(args, &i, a);
            c.helix_twist = std.fmt.parseFloat(f64, v) catch fail("invalid --helix-twist '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--helix-rise")) {
            const v = nextVal(args, &i, a);
            c.helix_rise = std.fmt.parseFloat(f64, v) catch fail("invalid --helix-rise '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--helix-order")) {
            const v = nextVal(args, &i, a);
            c.helix_order = std.fmt.parseInt(u32, v, 10) catch fail("invalid --helix-order '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--helix-dyad")) {
            c.helix_dyad = true;
        } else if (std.mem.eql(u8, a, "--helix-steps")) {
            const v = nextVal(args, &i, a);
            c.helix_steps = std.fmt.parseInt(u32, v, 10) catch fail("invalid --helix-steps '{s}'", .{v});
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
        } else if (std.mem.eql(u8, a, "--q8")) {
            c.bf16 = true;
            c.quant_mode = .q8;
        } else if (std.mem.eql(u8, a, "--q4")) {
            c.bf16 = true;
            c.quant_mode = .q4;
        } else if (std.mem.eql(u8, a, "--quant")) {
            const v = nextVal(args, &i, a);
            if (std.mem.eql(u8, v, "none") or std.mem.eql(u8, v, "f32") or std.mem.eql(u8, v, "fp32")) {
                c.bf16 = false;
                c.quant_mode = .none;
            } else if (std.mem.eql(u8, v, "bf16")) {
                c.bf16 = true;
                c.quant_mode = .none;
            } else if (std.mem.eql(u8, v, "q8") or std.mem.eql(u8, v, "int8")) {
                c.bf16 = true;
                c.quant_mode = .q8;
            } else if (std.mem.eql(u8, v, "q4") or std.mem.eql(u8, v, "int4")) {
                c.bf16 = true;
                c.quant_mode = .q4;
            } else fail("invalid --quant '{s}' (want none, bf16, q8, or q4)", .{v});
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
    const has_any = (c.sequence != null or c.fasta != null or c.dna != null or c.rna != null or c.smiles_list.len > 0 or c.ccd_list.len > 0 or c.input_structure != null);
    if (!has_any) fail("provide --sequence, --fasta, --dna, --rna, --smiles, --ccd, or --input-structure (see --help)", .{});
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
    eng.quant_mode = cfg.quant_mode;

    if (!cfg.quiet) {
        const q_label: []const u8 = switch (cfg.quant_mode) {
            .q8 => "q8",
            .q4 => "q4",
            .none => if (cfg.bf16) "bf16" else "fp32",
        };
        std.debug.print("zfold {s} on {s} ({d:.1} GiB working set, weights={s})\n", .{
            build_options.version,
            eng.dev.name(),
            @as(f64, @floatFromInt(eng.dev.working_set)) / (1024.0 * 1024.0 * 1024.0),
            q_label,
        });
    }
    defer {
        if (!cfg.quiet and eng.weight_bytes > 0) {
            std.debug.print("      GPU linear weights allocated: {d:.1} MiB\n", .{
                @as(f64, @floatFromInt(eng.weight_bytes)) / (1024.0 * 1024.0),
            });
        }
    }

    const t_start = std.Io.Clock.awake.now(io);
    if (cfg.input_structure != null) {
        if (!cfg.affinity) fail("--input-structure currently requires --affinity (for structure completion use --inpaint)", .{});
        try runDirectAffinity(arena, gpa, io, &eng, &cfg, home, t_start);
        return;
    }
    if (cfg.symmetry != null) {
        try runShellFold(arena, gpa, io, &eng, &cfg, home, t_start);
        return;
    }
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

    if (cfg.dna != null or cfg.rna != null or cfg.smiles_list.len > 0 or cfg.ccd_list.len > 0 or cfg.affinity or cfg.restraints != null or cfg.inpaint != null) {
        fail("--dna, --rna, --smiles, --ccd, --affinity, --restraints, and --inpaint are supported with --model boltz2, protenix2, chai1, esmfold2, or bioemu2", .{});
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

fn findTargetLigand(chains: []const zfold.boltz2.ChainInput) ?struct { chain_idx: usize, mw: f32 } {
    var has_protein = false;
    var lig_idx: ?usize = null;
    var lig_mw: f32 = 0.0;
    for (chains, 0..) |ch, ci| {
        switch (ch) {
            .protein => has_protein = true,
            .ligand => |l| {
                if (lig_idx == null) {
                    lig_idx = ci;
                    lig_mw = l.mol_weight;
                }
            },
            else => {},
        }
    }
    if (!has_protein or lig_idx == null) return null;
    return .{ .chain_idx = lig_idx.?, .mw = lig_mw };
}

fn printAffinityResult(res: zfold.affinity.AffinityResult, pose_mode: AffinityPoseMode, crop_full: usize, elapsed_ms: f64) void {
    const crop_str: []const u8 = if (res.was_cropped) "cropped" else "full";
    std.debug.print(
        "[affinity] boltz2_aff ({s}, {d}/{d} tok, {d} prot, pose={s}, MW={d:.1}, {d:.0} ms):\n" ++
            "           pred_value={d:.4} (log10 IC50_uM)  IC50={d:.4} uM  dG={d:.2} kcal/mol  P(binder)={d:.4}{s}\n" ++
            "           [mod1: val={d:.4} prob={d:.4} | mod2: val={d:.4} prob={d:.4}]\n",
        .{
            crop_str,
            res.n_tokens,
            crop_full,
            res.n_protein_tokens,
            @tagName(pose_mode),
            res.mw,
            elapsed_ms,
            res.pred_value,
            res.ic50_uM,
            res.delta_g_kcal_mol,
            res.prob_binary,
            if (res.mw_correction_applied) " [mw-corr]" else "",
            res.pred_value1,
            res.prob_binary1,
            res.pred_value2,
            res.prob_binary2,
        },
    );
}

fn writeAffinityJsonFields(jw: anytype, res: zfold.affinity.AffinityResult, pose_mode: AffinityPoseMode) !void {
    try jw.print(
        "  \"affinity\": {{\n" ++
            "    \"pose_mode\": \"{s}\",\n" ++
            "    \"pred_value\": {d:.6},\n" ++
            "    \"prob_binary\": {d:.6},\n" ++
            "    \"ic50_uM\": {d:.6},\n" ++
            "    \"delta_g_kcal_mol\": {d:.4},\n" ++
            "    \"pred_value1\": {d:.6},\n" ++
            "    \"prob_binary1\": {d:.6},\n" ++
            "    \"pred_value2\": {d:.6},\n" ++
            "    \"prob_binary2\": {d:.6},\n" ++
            "    \"mw\": {d:.3},\n" ++
            "    \"mw_correction\": {any},\n" ++
            "    \"n_tokens\": {d},\n" ++
            "    \"n_protein_tokens\": {d},\n" ++
            "    \"was_cropped\": {any}\n" ++
            "  }}\n",
        .{
            @tagName(pose_mode),
            res.pred_value,
            res.prob_binary,
            res.ic50_uM,
            res.delta_g_kcal_mol,
            res.pred_value1,
            res.prob_binary1,
            res.pred_value2,
            res.prob_binary2,
            res.mw,
            res.mw_correction_applied,
            res.n_tokens,
            res.n_protein_tokens,
            res.was_cropped,
        },
    );
}

/// Universal Boltz-2 binding affinity stage (`boltz2_aff`).
/// Works with predicted 3D complexes from ANY model (`boltz2`, `protenix2`, `chai1`,
/// `esmfold2`, `bioemu2`). When called from `runBoltz2` on an uncropped complex with
/// `--affinity-pose input`, reuses the already-computed Boltz-2 trunk directly (~40 ms!).
fn runUniversalAffinity(
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    eng: *zfold.gpu.Engine,
    cfg: *const Config,
    home: []const u8,
    chains: []const zfold.boltz2.ChainInput,
    msa_opt: ?*const zfold.msa.Msa,
    max_msa: u32,
    src_atoms: []const zfold.boltz2.AtomRecord,
    src_coords: []const f32,
    reuse_boltz2_model: ?*const zfold.boltz2.Boltz2,
    reuse_boltz2_inp: ?*const zfold.boltz2.Boltz2Input,
    reuse_boltz2_trunk: ?*const zfold.boltz2.Boltz2.TrunkOutput,
) !zfold.affinity.AffinityResult {
    const target = findTargetLigand(chains) orelse
        fail("--affinity requires at least one protein chain and one ligand (--smiles or --ccd)", .{});

    const t_aff0 = std.Io.Clock.awake.now(io);
    const b2_dir = cfg.boltz2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "boltz2" });
    const aff_path = cfg.boltz2_aff orelse try std.fs.path.join(arena, &.{ b2_dir, "affinity.safetensors" });

    var crop = zfold.affinity.cropPocket(gpa, chains, src_atoms, src_coords, target.chain_idx, .{}) catch |err|
        fail("affinity pocket crop: {s}", .{@errorName(err)});
    defer crop.deinit();

    var aff_store = zfold.safetensors.Store.open(gpa, aff_path) catch |err|
        fail("Boltz-2 affinity open ({s}): {s} (export with scripts/export_boltz2_aff_safetensors.py)", .{ aff_path, @errorName(err) });
    defer aff_store.deinit();
    // Official Boltz-2 runs affinity_module1/2 in FP32 (torch.autocast enabled=False)
    var aff_model = zfold.affinity.AffinityModel.load(gpa, eng, &aff_store, false) catch |err|
        fail("Boltz-2 affinity load: {s}", .{@errorName(err)});
    defer aff_model.deinit();

    // Fast path: reuse existing Boltz-2 trunk when uncropped and scoring input pose
    if (reuse_boltz2_model != null and reuse_boltz2_inp != null and reuse_boltz2_trunk != null and !crop.was_cropped and cfg.affinity_pose == .input) {
        const b2_m = reuse_boltz2_model.?;
        const b2_inp = reuse_boltz2_inp.?;
        const b2_tr = reuse_boltz2_trunk.?;

        var s_aff_owned: ?zfold.metal.Buffer = null;
        defer if (s_aff_owned) |b| b.deinit();
        const s_inputs_aff = if (b2_inp.n_msa == 1)
            b2_tr.s_inputs
        else blk: {
            s_aff_owned = try b2_m.computeInputEmbed(eng, b2_inp, true);
            break :blk s_aff_owned.?;
        };

        const res = try aff_model.predict(
            eng,
            b2_inp,
            s_inputs_aff,
            b2_tr.z_trunk,
            src_coords,
            @intCast(target.chain_idx),
            target.mw,
            cfg.affinity_mw_correction,
            false,
        );
        const t_aff1 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet) printAffinityResult(res, cfg.affinity_pose, crop.n_full_tokens, elapsedMs(t_aff0, t_aff1));
        return res;
    }

    // Universal path: build cropped Boltz2Input, run Boltz-2 trunk (+ optional pocket re-diffusion), score affinity
    if (!cfg.quiet) {
        if (crop.was_cropped) {
            std.debug.print("[affinity] Cropped pocket to {d}/{d} tokens ({d} protein, {d} atoms); running Boltz-2 trunk...\n", .{
                crop.n_kept_tokens, crop.n_full_tokens, crop.n_kept_protein, crop.n_kept_atoms,
            });
        } else {
            std.debug.print("[affinity] Running Boltz-2 trunk on {d} tokens ({d} atoms) for affinity scoring...\n", .{
                crop.n_kept_tokens, crop.n_kept_atoms,
            });
        }
    }

    var cropped_inp = try zfold.boltz2.Boltz2Input.buildCropped(
        gpa,
        eng,
        chains,
        msa_opt,
        max_msa,
        null,
        crop.keep_mask,
        null,
    );
    defer cropped_inp.deinit();

    var owned_b2_store: ?zfold.safetensors.Store = null;
    defer if (owned_b2_store) |*s| s.deinit();
    var owned_b2_model: ?zfold.boltz2.Boltz2 = null;
    defer if (owned_b2_model) |*m| m.deinit();

    const b2_m: *const zfold.boltz2.Boltz2 = if (reuse_boltz2_model) |m| m else blk: {
        const b2_path = try std.fs.path.join(arena, &.{ b2_dir, "model.safetensors" });
        owned_b2_store = zfold.safetensors.Store.open(gpa, b2_path) catch |err|
            fail("Boltz-2 open ({s}): {s}", .{ b2_path, @errorName(err) });
        owned_b2_model = zfold.boltz2.Boltz2.load(gpa, eng, &owned_b2_store.?, cfg.bf16) catch |err|
            fail("Boltz-2 load: {s}", .{@errorName(err)});
        break :blk &owned_b2_model.?;
    };

    var cropped_trunk = try b2_m.runTrunk(eng, &cropped_inp, cfg.recycles);
    defer cropped_trunk.deinit();

    var s_aff_owned: ?zfold.metal.Buffer = null;
    defer if (s_aff_owned) |b| b.deinit();
    const s_inputs_aff = if (cropped_inp.n_msa == 1)
        cropped_trunk.s_inputs
    else blk: {
        s_aff_owned = try b2_m.computeInputEmbed(eng, &cropped_inp, true);
        break :blk s_aff_owned.?;
    };

    const aff_coords = switch (cfg.affinity_pose) {
        .input => try zfold.affinity.mapCoordsToBoltz2(gpa, &cropped_inp, src_atoms, src_coords),
        .rediffuse => blk: {
            if (!cfg.quiet) std.debug.print("[affinity] Re-diffusing pocket pose with Boltz-2 ({d} steps)...\n", .{cfg.steps});
            var dc = try b2_m.runDiffusionConditioning(eng, &cropped_inp, &cropped_trunk);
            defer dc.deinit();
            break :blk try b2_m.sample(
                eng,
                &cropped_inp,
                &cropped_trunk,
                &dc,
                cfg.steps,
                cfg.seed,
                zfold.boltz2.default_noise_scale,
                zfold.boltz2.default_step_scale,
            );
        },
    };
    defer gpa.free(aff_coords);

    const res = try aff_model.predict(
        eng,
        &cropped_inp,
        s_inputs_aff,
        cropped_trunk.z_trunk,
        aff_coords,
        @intCast(target.chain_idx),
        target.mw,
        cfg.affinity_mw_correction,
        crop.was_cropped,
    );
    const t_aff1 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) printAffinityResult(res, cfg.affinity_pose, crop.n_full_tokens, elapsedMs(t_aff0, t_aff1));
    return res;
}

const LoadedGuidance = struct {
    rgi_eng: ?zfold.rgi.RestraintEngine = null,
    inpaint_plan: ?zfold.inpaint.InpaintPlan = null,

    fn load(
        gpa: std.mem.Allocator,
        io: std.Io,
        cfg: *const Config,
        atoms: []const zfold.boltz2.AtomRecord,
        chains: []const zfold.boltz2.ChainInput,
    ) !LoadedGuidance {
        var out: LoadedGuidance = .{};
        errdefer out.deinit();

        if (cfg.restraints) |rpath| {
            const r_eng = zfold.rgi.RestraintEngine.loadJsonFile(gpa, io, rpath, atoms, chains) catch |err|
                fail("RGI restraints load ({s}): {s}", .{ rpath, @errorName(err) });
            if (!cfg.quiet) {
                std.debug.print("[rgi] Loaded {s}: {d} dist, {d} angle, {d} dihedral, {d} rmsd, {d} conformer ({d} active atoms)\n", .{
                    rpath,
                    r_eng.distances.items.len,
                    r_eng.angles.items.len,
                    r_eng.dihedrals.items.len,
                    r_eng.rmsds.items.len,
                    r_eng.conformers.items.len,
                    r_eng.active_atoms.len,
                });
            }
            out.rgi_eng = r_eng;
        }

        if (cfg.inpaint) |ipath| {
            const opts = zfold.inpaint.InpaintOptions{
                .lrd_enabled = !cfg.inpaint_no_lrd,
                .lrd_window = cfg.inpaint_window,
                .lrd_steps = cfg.inpaint_lrd_steps,
                .relax_junctions = !cfg.inpaint_no_relax,
            };
            const plan = zfold.inpaint.InpaintPlan.fromFile(gpa, io, ipath, atoms, opts) catch |err|
                fail("PATCHR++ inpaint load ({s}): {s}", .{ ipath, @errorName(err) });
            if (!cfg.quiet) {
                std.debug.print("[inpaint] Template {s}: matched {d}/{d} residues ({d}/{d} atoms), boundary={d} atoms (LRD={any}, win=+/-{d}, steps={d}, relax={any})\n", .{
                    ipath,
                    plan.n_matched_residues,
                    plan.n_total_residues,
                    plan.n_matched_atoms,
                    atoms.len,
                    plan.n_boundary_atoms,
                    opts.lrd_enabled,
                    opts.lrd_window,
                    opts.lrd_steps,
                    opts.relax_junctions,
                });
            }
            out.inpaint_plan = plan;
        }

        return out;
    }

    fn asGuidance(self: *const LoadedGuidance) zfold.inpaint.DiffusionGuidance {
        return .{
            .rgi = if (self.rgi_eng) |*r| r else null,
            .inpaint = if (self.inpaint_plan) |*p| p else null,
        };
    }

    fn relaxIfNeeded(
        self: *const LoadedGuidance,
        gpa: std.mem.Allocator,
        cfg: *const Config,
        atoms: []const zfold.boltz2.AtomRecord,
        coords: []f32,
    ) !void {
        if (self.inpaint_plan) |*plan| {
            if (plan.opts.relax_junctions) {
                const rep = try zfold.inpaint.relaxJunctions(gpa, atoms, plan, coords);
                if (!cfg.quiet and rep.n_junctions > 0) {
                    std.debug.print("[inpaint] Relaxed {d} junction(s): max C-N bond error {d:.3} A -> {d:.3} A\n", .{
                        rep.n_junctions,
                        rep.max_bond_err_before,
                        rep.max_bond_err_after,
                    });
                }
            }
        }
    }

    fn deinit(self: *LoadedGuidance) void {
        if (self.rgi_eng) |*r| r.deinit();
        if (self.inpaint_plan) |*p| p.deinit();
        self.* = undefined;
    }
};

/// Direct Boltz-2 binding affinity scoring on an existing crystal/docked `.pdb`/`.cif` complex
/// (zero de novo folding!). Auto-extracts polymer sequences if `--sequence`/`--fasta` are omitted.
fn runDirectAffinity(
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    eng: *zfold.gpu.Engine,
    cfg: *const Config,
    home: []const u8,
    t_start: std.Io.Timestamp,
) !void {
    const struct_path = cfg.input_structure.?;
    var parsed = zfold.structure_io.readStructureFile(gpa, io, struct_path) catch |err|
        fail("read --input-structure ({s}): {s}", .{ struct_path, @errorName(err) });
    defer parsed.deinit();

    var extracted_chains: []zfold.structure_io.ExtractedChain = &.{};
    defer {
        for (extracted_chains) |c| gpa.free(c.seq);
        if (extracted_chains.len > 0) gpa.free(extracted_chains);
    }

    var chain_inputs: std.ArrayList(zfold.boltz2.ChainInput) = .empty;
    defer chain_inputs.deinit(gpa);

    const has_explicit_poly = (cfg.sequence != null or cfg.fasta != null or cfg.dna != null or cfg.rna != null);
    if (has_explicit_poly) {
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
    } else {
        extracted_chains = try zfold.structure_io.extractPolymerChains(gpa, &parsed);
        for (extracted_chains) |ch| {
            switch (ch.kind) {
                .protein => try chain_inputs.append(gpa, .{ .protein = ch.seq }),
                .dna => try chain_inputs.append(gpa, .{ .dna = ch.seq }),
                .rna => try chain_inputs.append(gpa, .{ .rna = ch.seq }),
                .nonpolymer => {},
            }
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
    if (ligands.items.len == 0) {
        fail("--input-structure --affinity requires --smiles or --ccd to define the target ligand chemistry", .{});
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

    // Build canonical AtomRecord table and align crystal/docked coordinates onto it
    var full_inp = zfold.boltz2.Boltz2Input.buildComplex(gpa, eng, chain_inputs.items, null, 1, null) catch |err|
        fail("direct affinity featurize: {s}", .{@errorName(err)});
    const canonical_atoms = try gpa.dupe(zfold.boltz2.AtomRecord, full_inp.atoms);
    defer gpa.free(canonical_atoms);
    const n_tokens_full = full_inp.n_tokens;
    full_inp.deinit();

    const mapped = try zfold.structure_io.alignTemplateToTarget(gpa, &parsed, canonical_atoms);
    defer gpa.free(mapped.coords);
    defer gpa.free(mapped.mask);

    if (!cfg.quiet) {
        std.debug.print("[input-structure] {s}: matched {d}/{d} residues ({d}/{d} atoms), {d} chain(s), {d} tokens\n", .{
            struct_path,
            mapped.n_matched_residues,
            mapped.n_total_residues,
            mapped.n_matched_atoms,
            canonical_atoms.len,
            chain_inputs.items.len,
            n_tokens_full,
        });
    }

    const aff_res = try runUniversalAffinity(
        arena,
        gpa,
        io,
        eng,
        cfg,
        home,
        chain_inputs.items,
        if (msa_parsed) |*m| m else null,
        max_msa,
        canonical_atoms,
        mapped.coords,
        null,
        null,
        null,
    );

    if (cfg.json_summary) |jpath| {
        const jfile = try std.Io.Dir.cwd().createFile(io, jpath, .{});
        defer jfile.close(io);
        var jbuf: [16 * 1024]u8 = undefined;
        var jfw = jfile.writerStreaming(io, &jbuf);
        const jw = &jfw.interface;
        const total_s = elapsedMs(t_start, std.Io.Clock.awake.now(io)) / 1000.0;
        try jw.print(
            "{{\n  \"version\": \"{s}\",\n  \"mode\": \"direct_affinity\",\n  \"input_structure\": \"{s}\",\n  \"matched_atoms\": {d},\n  \"total_atoms\": {d},\n  \"elapsed_s\": {d:.3},\n",
            .{ build_options.version, struct_path, mapped.n_matched_atoms, canonical_atoms.len, total_s },
        );
        try writeAffinityJsonFields(jw, aff_res, cfg.affinity_pose);
        try jw.writeAll("}\n");
        try jw.flush();
    }

    const t_end = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) {
        std.debug.print("Direct affinity scoring done in {d:.2} s total.\n", .{elapsedMs(t_start, t_end) / 1000.0});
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
    if (cfg.boltz2_oracle orelse cfg.boltz2_aff_oracle) |odir| {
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

    // Boltz-2 Affinity FP32 oracle verification mode
    if (cfg.boltz2_aff_oracle) |odir| {
        const target = findTargetLigand(chain_inputs.items) orelse
            fail("--boltz2-aff-oracle requires protein + ligand", .{});
        const aff_path = cfg.boltz2_aff orelse try std.fs.path.join(arena, &.{ b2_dir, "affinity.safetensors" });
        var aff_store = zfold.safetensors.Store.open(gpa, aff_path) catch |err|
            fail("Boltz-2 affinity open ({s}): {s}", .{ aff_path, @errorName(err) });
        defer aff_store.deinit();
        var aff_model = try zfold.affinity.AffinityModel.load(gpa, eng, &aff_store, false);
        defer aff_model.deinit();

        const T: usize = inp.n_tokens;
        const TT: usize = T * T;
        var s_aff = try model.computeInputEmbed(eng, &inp, true);
        defer s_aff.deinit();
        try writeF32File(io, try std.fs.path.join(arena, &.{ odir, "zfold_s_inputs_aff.bin" }), s_aff.slice(f32)[0 .. T * zfold.boltz2.token_s]);

        const z_mod1_cap = try gpa.alloc(f32, TT * zfold.boltz2.token_z);
        defer gpa.free(z_mod1_cap);
        const z_mod2_cap = try gpa.alloc(f32, TT * zfold.boltz2.token_z);
        defer gpa.free(z_mod2_cap);

        // Isolated AffinityModule parity on exact PyTorch inputs
        const os_path = try std.fs.path.join(arena, &.{ odir, "oracle_s_inputs_aff.bin" });
        const oz_path = try std.fs.path.join(arena, &.{ odir, "oracle_z_trunk.bin" });
        const ox_path = try std.fs.path.join(arena, &.{ odir, "oracle_x_pred.bin" });
        const o_s = try readF32File(gpa, io, os_path);
        defer gpa.free(o_s);
        const o_z = try readF32File(gpa, io, oz_path);
        defer gpa.free(o_z);
        const o_x = try readF32File(gpa, io, ox_path);
        defer gpa.free(o_x);

        const os_buf = try eng.allocF32(T * zfold.boltz2.token_s);
        defer os_buf.deinit();
        @memcpy(os_buf.slice(f32)[0 .. T * zfold.boltz2.token_s], o_s[0 .. T * zfold.boltz2.token_s]);
        const oz_buf = try eng.allocF32(TT * zfold.boltz2.token_z);
        defer oz_buf.deinit();
        @memcpy(oz_buf.slice(f32)[0 .. TT * zfold.boltz2.token_z], o_z[0 .. TT * zfold.boltz2.token_z]);

        const iso = try aff_model.predictWithDebug(eng, &inp, os_buf, oz_buf, o_x, @intCast(target.chain_idx), target.mw, false, false, z_mod1_cap, z_mod2_cap);
        const iso_mw = try aff_model.predict(eng, &inp, os_buf, oz_buf, o_x, @intCast(target.chain_idx), target.mw, true, false);
        try writeF32File(io, try std.fs.path.join(arena, &.{ odir, "zfold_aff_z_mod1.bin" }), z_mod1_cap);
        try writeF32File(io, try std.fs.path.join(arena, &.{ odir, "zfold_aff_z_mod2.bin" }), z_mod2_cap);

        const e2e = try aff_model.predict(eng, &inp, s_aff, trunk.z_trunk, o_x, @intCast(target.chain_idx), target.mw, false, false);

        const mpath = try std.fs.path.join(arena, &.{ odir, "zfold_aff_metrics.txt" });
        const mf = try std.Io.Dir.cwd().createFile(io, mpath, .{});
        defer mf.close(io);
        var mbuf: [4096]u8 = undefined;
        var mfw = mf.writerStreaming(io, &mbuf);
        const mw_w = &mfw.interface;
        try mw_w.print(
            "iso_val1={d:.8}\niso_prob1={d:.8}\niso_val2={d:.8}\niso_prob2={d:.8}\niso_ens_val={d:.8}\niso_ens_prob={d:.8}\niso_ens_val_mw={d:.8}\ne2e_ens_val={d:.8}\ne2e_ens_prob={d:.8}\nmw={d:.6}\n",
            .{ iso.pred_value1, iso.prob_binary1, iso.pred_value2, iso.prob_binary2, iso.pred_value, iso.prob_binary, iso_mw.pred_value, e2e.pred_value, e2e.prob_binary, target.mw },
        );
        try mw_w.flush();
        std.debug.print("[affinity-oracle] iso val={d:.6} prob={d:.6} (mw_corr={d:.6}) | e2e val={d:.6} prob={d:.6}\n", .{
            iso.pred_value, iso.prob_binary, iso_mw.pred_value, e2e.pred_value, e2e.prob_binary,
        });
        return;
    }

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

    var guided = try LoadedGuidance.load(gpa, io, cfg, inp.atoms, chain_inputs.items);
    defer guided.deinit();

    const K: usize = cfg.num_samples;
    if (!cfg.quiet) std.debug.print("[3/4] Sampling Boltz-2 diffusion ({d} sample(s) x {d} steps, seed={d})...\n", .{ K, cfg.steps, cfg.seed });
    const samples = try gpa.alloc([]f32, K);
    var samples_done: usize = 0;
    defer {
        for (samples[0..samples_done]) |s| gpa.free(s);
        gpa.free(samples);
    }
    const nr3_relax: usize = @as(usize, inp.n_atoms_real) * 3;
    for (0..K) |si| {
        samples[si] = try model.sampleGuided(
            eng,
            &inp,
            &trunk,
            &dc,
            cfg.steps,
            cfg.seed +% si,
            zfold.boltz2.default_noise_scale,
            zfold.boltz2.default_step_scale,
            guided.asGuidance(),
        );
        samples_done += 1;
        try guided.relaxIfNeeded(gpa, cfg, inp.atoms, samples[si][0..nr3_relax]);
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

    var aff_res: ?zfold.affinity.AffinityResult = null;
    if (cfg.affinity) {
        // Pick best sample by ipTM (matching official Boltz-2 argsort(iptm))
        var aff_best: usize = best;
        if (K > 1) {
            var best_iptm: f32 = -1.0;
            for (0..K) |si| {
                if (scores[si].iptm > best_iptm) {
                    best_iptm = scores[si].iptm;
                    aff_best = si;
                }
            }
        }
        aff_res = try runUniversalAffinity(
            arena,
            gpa,
            io,
            eng,
            cfg,
            home,
            chain_inputs.items,
            if (msa_parsed) |*m| m else null,
            max_msa,
            inp.atoms,
            samples[aff_best][0..nr3],
            &model,
            &inp,
            &trunk,
        );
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
        if (aff_res) |ares| {
            try jw.writeAll("  ],\n");
            try writeAffinityJsonFields(jw, ares, cfg.affinity_pose);
            try jw.writeAll("}\n");
        } else {
            try jw.writeAll("  ]\n}\n");
        }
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
    const nr3: usize = @as(usize, inp.n_atoms_real) * 3;
    const K: usize = cfg.num_samples;
    var first_coords: ?[]f32 = null;
    defer if (first_coords) |fc| gpa.free(fc);
    {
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

        var guided = try LoadedGuidance.load(gpa, io, cfg, inp.atoms, chain_inputs.items);
        defer guided.deinit();

        if (!cfg.quiet) std.debug.print("[3/3] Sampling BioEmu2 EDM ({d} sample(s) x {d} steps, seed={d})...\n", .{ K, cfg.steps, cfg.seed });
        for (0..K) |si| {
            const coords = try model.sampleGuided(
                eng,
                &inp,
                &ctx,
                cfg.steps,
                cfg.seed +% si,
                zfold.bioemu2.default_noise_scale,
                step_scale,
                guided.asGuidance(),
            );
            errdefer gpa.free(coords);
            try guided.relaxIfNeeded(gpa, cfg, inp.atoms, coords[0..nr3]);
            if (si == 0) {
                try zfold.cif_writer.writeBoltz2Structure(io, cfg.out_path, &inp, coords[0..nr3], null);
            }
            if (K > 1) {
                const p = try sampleOutPath(arena, cfg.out_path, si + 1);
                try zfold.cif_writer.writeBoltz2Structure(io, p, &inp, coords[0..nr3], null);
            }
            if (si == 0 and cfg.affinity) {
                first_coords = coords;
            } else {
                gpa.free(coords);
            }
        }
        const t3 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet) std.debug.print("      Diffusion done in {d:.0} ms\n", .{elapsedMs(t2b, t3)});
    }

    var aff_res: ?zfold.affinity.AffinityResult = null;
    if (cfg.affinity) {
        aff_res = try runUniversalAffinity(
            arena,
            gpa,
            io,
            eng,
            cfg,
            home,
            chain_inputs.items,
            if (msa_parsed) |*m| m else null,
            max_msa,
            inp.atoms,
            first_coords.?[0..nr3],
            null,
            null,
            null,
        );
    }

    if (cfg.json_summary) |jpath| {
        const jfile = try std.Io.Dir.cwd().createFile(io, jpath, .{});
        defer jfile.close(io);
        var jbuf: [16 * 1024]u8 = undefined;
        var jfw = jfile.writerStreaming(io, &jbuf);
        const jw = &jfw.interface;
        const total_s = elapsedMs(t_start, std.Io.Clock.awake.now(io)) / 1000.0;
        try jw.print(
            "{{\n  \"version\": \"{s}\",\n  \"model\": \"bioemu2\",\n  \"bf16\": {any},\n  \"n_chains\": {d},\n  \"n_tokens\": {d},\n  \"n_atoms\": {d},\n  \"elapsed_s\": {d:.3}",
            .{ build_options.version, cfg.bf16, inp.n_chains, inp.n_tokens, inp.n_atoms_real, total_s },
        );
        if (aff_res) |ares| {
            try jw.writeAll(",\n");
            try writeAffinityJsonFields(jw, ares, cfg.affinity_pose);
            try jw.writeAll("}\n");
        } else {
            try jw.writeAll("\n}\n");
        }
        try jw.flush();
    }

    const t_end = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) {
        std.debug.print("Wrote {s} ({d} atoms, {d} sample(s)) in {d:.2} s total.\n", .{ cfg.out_path, inp.n_atoms_real, K, elapsedMs(t_start, t_end) / 1000.0 });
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
    if (cfg.dna != null or cfg.rna != null or cfg.smiles_list.len > 0 or cfg.ccd_list.len > 0 or cfg.affinity or cfg.restraints != null or cfg.inpaint != null) {
        fail("AlphaFold 2 supports protein chains only (use --model boltz2, protenix2, chai1, esmfold2, or bioemu2 for ligands/affinity/restraints/inpaint)", .{});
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

    const nr3: usize = @as(usize, inp.n_atoms_real) * 3;
    const K: usize = cfg.num_samples;
    var best_score: f32 = -1.0;
    var best_coords: ?[]f32 = null;
    defer if (best_coords) |bc| gpa.free(bc);
    var best_conf: ?zfold.esmfold2.ConfidenceResult = null;
    defer if (best_conf) |*bc| bc.deinit();

    {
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

        var guided = try LoadedGuidance.load(gpa, io, cfg, inp.atom_records, chain_inputs.items);
        defer guided.deinit();

        const steps = if (cfg.steps_set) cfg.steps else zfold.esmfold2.default_steps;
        const step_scale = cfg.step_scale orelse zfold.esmfold2.default_step_scale;
        if (!cfg.quiet) std.debug.print("[3/4] Sampling ESMFold2 Karras EDM ({d} sample(s), schedule={d}, seed={d})...\n", .{ K, steps, cfg.seed });

        for (0..K) |si| {
            const coords = try model.sampleGuided(eng, &inp, &prep, steps, cfg.seed +% si, step_scale, guided.asGuidance());
            errdefer gpa.free(coords);
            try guided.relaxIfNeeded(gpa, cfg, inp.atom_records, coords[0..nr3]);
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
        const t3 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet) {
            const bconf = best_conf.?;
            if (chain_inputs.items.len > 1) {
                std.debug.print("[4/4] Done in {d:.0} ms | pLDDT={d:.2}  pTM={d:.4}  ipTM={d:.4}\n", .{
                    elapsedMs(t2, t3), bconf.mean_plddt, bconf.ptm, bconf.iptm,
                });
            } else {
                std.debug.print("[4/4] Done in {d:.0} ms | pLDDT={d:.2}  pTM={d:.4}\n", .{
                    elapsedMs(t2, t3), bconf.mean_plddt, bconf.ptm,
                });
            }
        }
    }

    const bc = best_coords.?;
    const bconf = best_conf.?;
    try zfold.cif_writer.writeAtomRecordsStructure(io, cfg.out_path, inp.atom_records, bc[0..nr3], bconf.plddt_atom);

    var aff_res: ?zfold.affinity.AffinityResult = null;
    if (cfg.affinity) {
        aff_res = try runUniversalAffinity(
            arena,
            gpa,
            io,
            eng,
            cfg,
            home,
            chain_inputs.items,
            null,
            1024,
            inp.atom_records,
            bc[0..nr3],
            null,
            null,
            null,
        );
    }

    if (cfg.json_summary) |jpath| {
        const jfile = try std.Io.Dir.cwd().createFile(io, jpath, .{});
        defer jfile.close(io);
        var jbuf: [16 * 1024]u8 = undefined;
        var jfw = jfile.writerStreaming(io, &jbuf);
        const jw = &jfw.interface;
        const total_s = elapsedMs(t_start, std.Io.Clock.awake.now(io)) / 1000.0;
        try jw.print(
            "{{\n  \"version\": \"{s}\",\n  \"model\": \"esmfold2\",\n  \"bf16\": {any},\n  \"n_chains\": {d},\n  \"n_tokens\": {d},\n  \"n_atoms\": {d},\n  \"mean_plddt\": {d:.2},\n  \"ptm\": {d:.5},\n  \"iptm\": {d:.5},\n  \"elapsed_s\": {d:.3}",
            .{ build_options.version, cfg.bf16, chain_inputs.items.len, inp.n_tokens, inp.n_atoms_real, bconf.mean_plddt, bconf.ptm, bconf.iptm, total_s },
        );
        if (aff_res) |ares| {
            try jw.writeAll(",\n");
            try writeAffinityJsonFields(jw, ares, cfg.affinity_pose);
            try jw.writeAll("}\n");
        } else {
            try jw.writeAll("\n}\n");
        }
        try jw.flush();
    }

    const t_end = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) {
        std.debug.print("Wrote {s} ({d} atoms, {d} sample(s)) in {d:.2} s total.\n", .{ cfg.out_path, inp.n_atoms_real, K, elapsedMs(t_start, t_end) / 1000.0 });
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

    const nr3: usize = @as(usize, inp.n_atoms_real) * 3;
    const K: usize = cfg.num_samples;
    var best_score: f32 = -1.0;
    var best_coords: ?[]f32 = null;
    defer if (best_coords) |bc| gpa.free(bc);
    var best_conf: ?zfold.protenix2.ConfidenceResult = null;
    defer if (best_conf) |*bc| bc.deinit();

    {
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

        var guided = try LoadedGuidance.load(gpa, io, cfg, inp.atom_records, chain_inputs.items);
        defer guided.deinit();

        const steps = if (cfg.steps_set) cfg.steps else zfold.protenix2.default_steps;
        const step_scale = cfg.step_scale orelse zfold.protenix2.default_step_scale;
        if (!cfg.quiet) std.debug.print("[3/4] Sampling Protenix-2 Karras EDM ({d} sample(s), {d} steps, seed={d})...\n", .{ K, steps, cfg.seed });

        for (0..K) |si| {
            const coords = try model.sampleGuided(eng, &inp, &prep, steps, cfg.seed +% si, step_scale, guided.asGuidance());
            errdefer gpa.free(coords);
            try guided.relaxIfNeeded(gpa, cfg, inp.atom_records, coords[0..nr3]);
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
        const t3 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet) {
            const bconf = best_conf.?;
            if (chain_inputs.items.len > 1) {
                std.debug.print("[4/4] Done in {d:.0} ms | pLDDT={d:.2}  pTM={d:.4}  ipTM={d:.4}\n", .{
                    elapsedMs(t2, t3), bconf.mean_plddt, bconf.ptm, bconf.iptm,
                });
            } else {
                std.debug.print("[4/4] Done in {d:.0} ms | pLDDT={d:.2}  pTM={d:.4}\n", .{
                    elapsedMs(t2, t3), bconf.mean_plddt, bconf.ptm,
                });
            }
        }
    }

    const bc = best_coords.?;
    const bconf = best_conf.?;
    try zfold.cif_writer.writeAtomRecordsStructure(io, cfg.out_path, inp.atom_records, bc[0..nr3], bconf.plddt_atom);

    var aff_res: ?zfold.affinity.AffinityResult = null;
    if (cfg.affinity) {
        const first_msa: ?*const zfold.msa.Msa = if (msa_ptrs.len > 0) msa_ptrs[0] else null;
        aff_res = try runUniversalAffinity(
            arena,
            gpa,
            io,
            eng,
            cfg,
            home,
            chain_inputs.items,
            first_msa,
            max_msa,
            inp.atom_records,
            bc[0..nr3],
            null,
            null,
            null,
        );
    }

    if (cfg.json_summary) |jpath| {
        const jfile = try std.Io.Dir.cwd().createFile(io, jpath, .{});
        defer jfile.close(io);
        var jbuf: [16 * 1024]u8 = undefined;
        var jfw = jfile.writerStreaming(io, &jbuf);
        const jw = &jfw.interface;
        const total_s = elapsedMs(t_start, std.Io.Clock.awake.now(io)) / 1000.0;
        try jw.print(
            "{{\n  \"version\": \"{s}\",\n  \"model\": \"protenix2\",\n  \"bf16\": {any},\n  \"n_chains\": {d},\n  \"n_tokens\": {d},\n  \"n_atoms\": {d},\n  \"mean_plddt\": {d:.2},\n  \"ptm\": {d:.5},\n  \"iptm\": {d:.5},\n  \"elapsed_s\": {d:.3}",
            .{ build_options.version, cfg.bf16, chain_inputs.items.len, inp.n_tokens, inp.n_atoms_real, bconf.mean_plddt, bconf.ptm, bconf.iptm, total_s },
        );
        if (aff_res) |ares| {
            try jw.writeAll(",\n");
            try writeAffinityJsonFields(jw, ares, cfg.affinity_pose);
            try jw.writeAll("}\n");
        } else {
            try jw.writeAll("\n}\n");
        }
        try jw.flush();
    }

    const t_end = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) {
        std.debug.print("Wrote {s} ({d} atoms, {d} sample(s)) in {d:.2} s total.\n", .{ cfg.out_path, inp.n_atoms_real, K, elapsedMs(t_start, t_end) / 1000.0 });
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

    const K: usize = cfg.num_samples;
    var best_score: f32 = -1.0;
    var best_coords: ?[]f32 = null;
    defer if (best_coords) |bc| gpa.free(bc);
    var best_conf: ?zfold.chai1.ConfidenceResult = null;
    defer if (best_conf) |*bc| bc.deinit();
    var atom_records_copy: []zfold.boltz2.AtomRecord = &.{};
    defer if (atom_records_copy.len > 0) gpa.free(atom_records_copy);
    var n_tokens_chai: u32 = 0;
    var n_atoms_chai: u32 = 0;

    {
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
        n_tokens_chai = inp.n_tokens;
        n_atoms_chai = inp.n_atoms_real;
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

        var guided = try LoadedGuidance.load(gpa, io, cfg, inp.atom_records, chain_inputs.items);
        defer guided.deinit();

        const steps = if (cfg.steps_set) cfg.steps else zfold.chai1.default_steps;
        if (!cfg.quiet) std.debug.print("[3/4] Sampling Chai-1 Heun EDM ({d} sample(s), {d} steps, seed={d})...\n", .{ K, steps, cfg.seed });

        const nr3: usize = @as(usize, inp.n_atoms_real) * 3;
        for (0..K) |si| {
            const coords = try model.sampleGuided(eng, &inp, &prep, steps, cfg.seed +% si, guided.asGuidance());
            errdefer gpa.free(coords);
            try guided.relaxIfNeeded(gpa, cfg, inp.atom_records, coords[0..nr3]);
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
        if (cfg.affinity) {
            atom_records_copy = try gpa.dupe(zfold.boltz2.AtomRecord, inp.atom_records);
        }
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
        }
    }

    const bc = best_coords.?;
    const bconf = best_conf.?;
    const nr3: usize = @as(usize, n_atoms_chai) * 3;
    var aff_res: ?zfold.affinity.AffinityResult = null;
    if (cfg.affinity) {
        const first_msa: ?*const zfold.msa.Msa = if (msa_ptrs.len > 0) msa_ptrs[0] else null;
        aff_res = try runUniversalAffinity(
            arena,
            gpa,
            io,
            eng,
            cfg,
            home,
            chain_inputs.items,
            first_msa,
            max_msa,
            atom_records_copy,
            bc[0..nr3],
            null,
            null,
            null,
        );
    }

    if (cfg.json_summary) |jpath| {
        const jfile = try std.Io.Dir.cwd().createFile(io, jpath, .{});
        defer jfile.close(io);
        var jbuf: [16 * 1024]u8 = undefined;
        var jfw = jfile.writerStreaming(io, &jbuf);
        const jw = &jfw.interface;
        const total_s = elapsedMs(t_start, std.Io.Clock.awake.now(io)) / 1000.0;
        try jw.print(
            "{{\n  \"version\": \"{s}\",\n  \"model\": \"chai1\",\n  \"bf16\": {any},\n  \"n_chains\": {d},\n  \"n_tokens\": {d},\n  \"n_atoms\": {d},\n  \"mean_plddt\": {d:.2},\n  \"ptm\": {d:.5},\n  \"iptm\": {d:.5},\n  \"elapsed_s\": {d:.3}",
            .{ build_options.version, cfg.bf16, chain_inputs.items.len, n_tokens_chai, n_atoms_chai, bconf.mean_plddt, bconf.ptm, bconf.iptm, total_s },
        );
        if (aff_res) |ares| {
            try jw.writeAll(",\n");
            try writeAffinityJsonFields(jw, ares, cfg.affinity_pose);
            try jw.writeAll("}\n");
        } else {
            try jw.writeAll("\n}\n");
        }
        try jw.flush();
    }

    const t_end = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) {
        std.debug.print("Wrote {s} ({d} atoms, {d} sample(s)) in {d:.2} s total.\n", .{ cfg.out_path, n_atoms_chai, K, elapsedMs(t_start, t_end) / 1000.0 });
    }
}

/// ShellFold++ pure-Zig symmetry-guided macromolecular assembly pipeline (`--symmetry`).
/// Works across all 5 diffusion engines (`boltz2`, `esmfold2`, `protenix2`, `chai1`, `bioemu2`)
/// and all weight precisions (`--bf16`, `--q8`, `--q4`):
///   1. Loads the chosen model ONCE and runs its trunk ONCE on a `K`-copy oligomer crop.
///   2. Round 0: samples `num_samples` unconstrained `K`-copy oligomers and runs the closed-form
///      2-axis + multi-start SE(3) Gauss-Newton symmetry solver (`fitSymmetryFromOligomer`).
///   3. Rounds 1..R: selects the `K` closest contacting symmetry neighbors and runs `SymmetryGlue`
///      guided diffusion (projecting `x_0_hat` onto the exact symmetry manifold every step).
///   4. Evaluates whole-assembly connectivity, Cα clash rate, shell radius, and confidence, then
///      expands the canonical ASU across all `|G|` symmetry operators to write the full assembly `.cif`.
fn runShellFold(
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    eng: *zfold.gpu.Engine,
    cfg: *const Config,
    home: []const u8,
    t_start: std.Io.Timestamp,
) !void {
    const sym_spec = cfg.symmetry.?;
    const helix_opts = zfold.shellfold.HelixParams{
        .twist_deg = cfg.helix_twist,
        .rise = cfg.helix_rise,
        .order = cfg.helix_order,
        .dyad = cfg.helix_dyad,
        .steps = cfg.helix_steps,
    };
    const kind = zfold.shellfold.SymmetryGroup.parseSpec(sym_spec, helix_opts) catch
        fail("invalid --symmetry '{s}' (want C<n>, D<n>, T, O, I, or H)", .{sym_spec});
    var group = try zfold.shellfold.SymmetryGroup.init(gpa, kind);
    defer group.deinit();

    const G = group.ops.len;
    const K: usize = @min(@max(cfg.sym_copies orelse group.defaultCropCopies(), 2), @min(G, 8));

    // Build ASU chain list (protein, DNA, RNA, SMILES/CCD ligands)
    var asu_chains: std.ArrayList(zfold.boltz2.ChainInput) = .empty;
    defer asu_chains.deinit(gpa);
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
            if (s.len > 0) try asu_chains.append(gpa, .{ .protein = s });
        }
    }
    if (cfg.dna) |dspec| {
        var it = std.mem.splitScalar(u8, dspec, ':');
        while (it.next()) |raw| {
            const s = std.mem.trim(u8, raw, " \t\r\n");
            if (s.len > 0) try asu_chains.append(gpa, .{ .dna = s });
        }
    }
    if (cfg.rna) |rspec| {
        var it = std.mem.splitScalar(u8, rspec, ':');
        while (it.next()) |raw| {
            const s = std.mem.trim(u8, raw, " \t\r\n");
            if (s.len > 0) try asu_chains.append(gpa, .{ .rna = s });
        }
    }
    try ligands.ensureTotalCapacity(gpa, cfg.smiles_list.len + cfg.ccd_list.len);
    for (cfg.smiles_list, 0..) |smi, idx| {
        var cid_buf: [16]u8 = undefined;
        const cid = try std.fmt.bufPrint(&cid_buf, "LIG{d}", .{idx + 1});
        const lig = zfold.ligand.fromSmiles(gpa, smi, cid, cfg.seed +% idx) catch |err|
            fail("SMILES parse/embed ({s}): {s}", .{ smi, @errorName(err) });
        ligands.appendAssumeCapacity(lig);
        try asu_chains.append(gpa, .{ .ligand = &ligands.items[ligands.items.len - 1] });
    }
    for (cfg.ccd_list, 0..) |code_or_path, idx| {
        const lig = zfold.ligand.loadCcd(gpa, io, code_or_path, cfg.ccd_dir, home, cfg.seed +% 1000 +% idx) catch |err|
            fail("CCD load ({s}): {s}", .{ code_or_path, @errorName(err) });
        ligands.appendAssumeCapacity(lig);
        try asu_chains.append(gpa, .{ .ligand = &ligands.items[ligands.items.len - 1] });
    }
    if (asu_chains.items.len == 0) fail("--symmetry requires at least one chain (--sequence/--fasta)", .{});

    // Repeat ASU chains K times for the oligomer crop
    var oligo_chains: std.ArrayList(zfold.boltz2.ChainInput) = .empty;
    defer oligo_chains.deinit(gpa);
    for (0..K) |_| {
        for (asu_chains.items) |ch| try oligo_chains.append(gpa, ch);
    }

    // Optional A3M MSA (applied across all K copies of the primary protein chain)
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

    const ModelKind = enum { boltz2, esmfold2, protenix2, chai1, bioemu2 };
    const mkind: ModelKind = if (std.mem.eql(u8, cfg.model, "boltz2"))
        .boltz2
    else if (std.mem.eql(u8, cfg.model, "esmfold2") or std.mem.eql(u8, cfg.model, "ef2"))
        .esmfold2
    else if (std.mem.eql(u8, cfg.model, "protenix2") or std.mem.eql(u8, cfg.model, "px2"))
        .protenix2
    else if (std.mem.eql(u8, cfg.model, "chai1"))
        .chai1
    else if (std.mem.eql(u8, cfg.model, "bioemu2"))
        .bioemu2
    else
        fail("--symmetry supports --model boltz2, esmfold2, protenix2, chai1, or bioemu2 (got '{s}')", .{cfg.model});

    if (!cfg.quiet) {
        std.debug.print("[shellfold] Symmetry={s} ({d} total copies) | model={s} | crop={d} copies | rounds={d}\n", .{
            group.name, G, @tagName(mkind), K, cfg.sym_rounds,
        });
    }

    // Unified model session holding the loaded weights + precomputed trunk + diffusion conditioning
    const Session = union(ModelKind) {
        boltz2: struct {
            store: zfold.safetensors.Store,
            model: zfold.boltz2.Boltz2,
            inp: zfold.boltz2.Boltz2Input,
            trunk: zfold.boltz2.Boltz2.TrunkOutput,
            dc: zfold.boltz2.Boltz2.DiffCond,
        },
        esmfold2: struct {
            model: zfold.esmfold2.Model,
            inp: zfold.esmfold2.Ef2Input,
            trunk: zfold.esmfold2.TrunkOutput,
            prep: zfold.esmfold2.DiffusionPrep,
        },
        protenix2: struct {
            model: zfold.protenix2.Model,
            inp: zfold.protenix2.Px2Input,
            trunk: zfold.protenix2.TrunkOut,
            prep: zfold.protenix2.DiffPrep,
        },
        chai1: struct {
            model: zfold.chai1.Model,
            inp: zfold.chai1.ChaiInput,
            trunk: zfold.chai1.TrunkOut,
            prep: zfold.chai1.DiffPrep,
        },
        bioemu2: struct {
            store: zfold.safetensors.Store,
            model: zfold.bioemu2.BioEmu2,
            inp: zfold.boltz2.Boltz2Input,
            ctx: zfold.bioemu2.BioEmu2.StaticContext,
        },

        fn atomRecords(self: *const @This()) []const zfold.boltz2.AtomRecord {
            return switch (self.*) {
                .boltz2 => |*s| s.inp.atoms,
                .esmfold2 => |*s| s.inp.atom_records,
                .protenix2 => |*s| s.inp.atom_records,
                .chai1 => |*s| s.inp.atom_records,
                .bioemu2 => |*s| s.inp.atoms,
            };
        }

        fn nAtomsReal(self: *const @This()) usize {
            return switch (self.*) {
                .boltz2 => |*s| s.inp.n_atoms_real,
                .esmfold2 => |*s| s.inp.n_atoms_real,
                .protenix2 => |*s| s.inp.n_atoms_real,
                .chai1 => |*s| s.inp.n_atoms_real,
                .bioemu2 => |*s| s.inp.n_atoms_real,
            };
        }

        fn sampleOne(
            self: *const @This(),
            e: *zfold.gpu.Engine,
            c: *const Config,
            seed: u64,
            guidance: zfold.inpaint.DiffusionGuidance,
        ) ![]f32 {
            return switch (self.*) {
                .boltz2 => |*s| s.model.sampleGuided(
                    e,
                    &s.inp,
                    &s.trunk,
                    &s.dc,
                    c.steps,
                    seed,
                    zfold.boltz2.default_noise_scale,
                    c.step_scale orelse zfold.boltz2.default_step_scale,
                    guidance,
                ),
                .esmfold2 => |*s| s.model.sampleGuided(
                    e,
                    &s.inp,
                    &s.prep,
                    if (c.steps_set) c.steps else zfold.esmfold2.default_steps,
                    seed,
                    c.step_scale orelse zfold.esmfold2.default_step_scale,
                    guidance,
                ),
                .protenix2 => |*s| s.model.sampleGuided(
                    e,
                    &s.inp,
                    &s.prep,
                    if (c.steps_set) c.steps else zfold.protenix2.default_steps,
                    seed,
                    c.step_scale orelse zfold.protenix2.default_step_scale,
                    guidance,
                ),
                .chai1 => |*s| s.model.sampleGuided(
                    e,
                    &s.inp,
                    &s.prep,
                    if (c.steps_set) c.steps else zfold.chai1.default_steps,
                    seed,
                    guidance,
                ),
                .bioemu2 => |*s| s.model.sampleGuided(
                    e,
                    &s.inp,
                    &s.ctx,
                    c.steps,
                    seed,
                    zfold.bioemu2.default_noise_scale,
                    c.step_scale orelse c.bioemu2_mode.defaultStepScale(),
                    guidance,
                ),
            };
        }

        const ConfSummary = struct {
            plddt_atom: ?[]f32,
            mean_plddt: f32,
            ptm: f32,
            iptm: f32,
        };

        fn scoreCrop(self: *const @This(), alloc: std.mem.Allocator, e: *zfold.gpu.Engine, coords: []const f32) !ConfSummary {
            switch (self.*) {
                .boltz2 => |*s| {
                    var r = try s.model.runConfidence(e, &s.inp, &s.trunk, coords);
                    defer r.deinit();
                    return .{ .plddt_atom = try alloc.dupe(f32, r.plddt_atom), .mean_plddt = r.mean_plddt, .ptm = r.ptm, .iptm = r.iptm };
                },
                .esmfold2 => |*s| {
                    var r = try s.model.runConfidence(e, &s.inp, &s.trunk, coords);
                    defer r.deinit();
                    return .{ .plddt_atom = try alloc.dupe(f32, r.plddt_atom), .mean_plddt = r.mean_plddt, .ptm = r.ptm, .iptm = r.iptm };
                },
                .protenix2 => |*s| {
                    var r = try s.model.runConfidence(e, &s.inp, &s.trunk, coords);
                    defer r.deinit();
                    return .{ .plddt_atom = try alloc.dupe(f32, r.plddt_atom), .mean_plddt = r.mean_plddt, .ptm = r.ptm, .iptm = r.iptm };
                },
                .chai1 => |*s| {
                    var r = try s.model.runConfidence(e, &s.inp, &s.trunk, coords);
                    defer r.deinit();
                    return .{ .plddt_atom = try alloc.dupe(f32, r.plddt_atom), .mean_plddt = r.mean_plddt, .ptm = r.ptm, .iptm = r.iptm };
                },
                .bioemu2 => return .{ .plddt_atom = null, .mean_plddt = 0.0, .ptm = 0.0, .iptm = 0.0 },
            }
        }

        fn deinit(self: *@This()) void {
            switch (self.*) {
                .boltz2 => |*s| {
                    s.dc.deinit();
                    s.trunk.deinit();
                    s.inp.deinit();
                    s.model.deinit();
                    s.store.deinit();
                },
                .esmfold2 => |*s| {
                    s.prep.deinit();
                    s.trunk.deinit();
                    s.inp.deinit();
                    s.model.deinit();
                },
                .protenix2 => |*s| {
                    s.prep.deinit();
                    s.trunk.deinit();
                    s.inp.deinit();
                    s.model.deinit();
                },
                .chai1 => |*s| {
                    s.prep.deinit();
                    s.trunk.deinit();
                    s.inp.deinit();
                    s.model.deinit();
                },
                .bioemu2 => |*s| {
                    s.ctx.deinit();
                    s.inp.deinit();
                    s.model.deinit();
                    s.store.deinit();
                },
            }
        }
    };

    const t_load0 = std.Io.Clock.awake.now(io);
    var sess: Session = switch (mkind) {
        .boltz2 => blk: {
            const b2_dir = cfg.boltz2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "boltz2" });
            const st_path = try std.fs.path.join(arena, &.{ b2_dir, "model.safetensors" });
            var inp = try zfold.boltz2.Boltz2Input.buildComplex(gpa, eng, oligo_chains.items, if (msa_parsed) |*m| m else null, max_msa, null);
            errdefer inp.deinit();
            var store = try zfold.safetensors.Store.open(gpa, st_path);
            errdefer store.deinit();
            var model = try zfold.boltz2.Boltz2.load(gpa, eng, &store, cfg.bf16);
            errdefer model.deinit();
            var trunk = try model.runTrunk(eng, &inp, cfg.recycles);
            errdefer trunk.deinit();
            const dc = try model.runDiffusionConditioning(eng, &inp, &trunk);
            break :blk .{ .boltz2 = .{ .store = store, .model = model, .inp = inp, .trunk = trunk, .dc = dc } };
        },
        .esmfold2 => blk: {
            const cache_root = cfg.cache_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "simplefold2" });
            const esmc_dir = cfg.esmc_dir orelse try std.fs.path.join(arena, &.{ cache_root, "esmc-6b" });
            const ef2_dir = cfg.esmfold2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "esmfold2" });
            const ef2_path = try std.fs.path.join(arena, &.{ ef2_dir, "model.safetensors" });
            var inp = try zfold.esmfold2.Ef2Input.build(gpa, eng, oligo_chains.items);
            errdefer inp.deinit();
            var esmc_model = try zfold.esmc.Model.load(gpa, eng, esmc_dir, cfg.bf16);
            defer esmc_model.deinit();
            var model = try zfold.esmfold2.Model.load(gpa, eng, ef2_path, cfg.bf16);
            errdefer model.deinit();
            var trunk = try model.runTrunk(eng, &esmc_model, &inp, cfg.recycles);
            errdefer trunk.deinit();
            const prep = try model.prepareDiffusion(eng, &inp, &trunk);
            break :blk .{ .esmfold2 = .{ .model = model, .inp = inp, .trunk = trunk, .prep = prep } };
        },
        .protenix2 => blk: {
            const px2_dir = cfg.protenix2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "protenix2" });
            const px2_path = try std.fs.path.join(arena, &.{ px2_dir, "model.safetensors" });
            const msa_ptrs = try gpa.alloc(?*const zfold.msa.Msa, oligo_chains.items.len);
            defer gpa.free(msa_ptrs);
            for (oligo_chains.items, 0..) |ch, ci| {
                msa_ptrs[ci] = if (ch == .protein and msa_parsed != null) &msa_parsed.? else null;
            }
            var inp = try zfold.protenix2.Px2Input.build(gpa, eng, oligo_chains.items, if (msa_parsed != null) msa_ptrs else null, max_msa);
            errdefer inp.deinit();
            var model = try zfold.protenix2.Model.load(gpa, eng, px2_path, cfg.bf16);
            errdefer model.deinit();
            var trunk = try model.runTrunk(eng, &inp, cfg.recycles);
            errdefer trunk.deinit();
            const prep = try model.prepareDiffusion(eng, &inp, &trunk);
            break :blk .{ .protenix2 = .{ .model = model, .inp = inp, .trunk = trunk, .prep = prep } };
        },
        .chai1 => blk: {
            const chai_dir = cfg.chai1_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "chai1" });
            const chai_path = try std.fs.path.join(arena, &.{ chai_dir, "model.safetensors" });
            const esm_path = try std.fs.path.join(arena, &.{ chai_dir, "esm2_3b.safetensors" });
            const msa_ptrs = try gpa.alloc(?*const zfold.msa.Msa, oligo_chains.items.len);
            defer gpa.free(msa_ptrs);
            var has_prot = false;
            for (oligo_chains.items, 0..) |ch, ci| {
                if (ch == .protein) has_prot = true;
                msa_ptrs[ci] = if (ch == .protein and msa_parsed != null) &msa_parsed.? else null;
            }
            var model = try zfold.chai1.Model.load(gpa, eng, chai_path, cfg.bf16);
            errdefer model.deinit();
            var esm_opt: ?zfold.esm2.Esm2Model = if (has_prot) try zfold.esm2.Esm2Model.load(gpa, eng, esm_path, cfg.bf16) else null;
            defer if (esm_opt) |*em| em.deinit();
            var inp = try zfold.chai1.ChaiInput.build(gpa, eng, &model, if (esm_opt) |*em| em else null, oligo_chains.items, if (msa_parsed != null) msa_ptrs else null, max_msa);
            errdefer inp.deinit();
            if (esm_opt) |*em| {
                em.deinit();
                esm_opt = null;
            }
            var trunk = try model.runTrunk(eng, &inp, cfg.recycles);
            errdefer trunk.deinit();
            const prep = try model.prepareDiffusion(eng, &inp, &trunk);
            break :blk .{ .chai1 = .{ .model = model, .inp = inp, .trunk = trunk, .prep = prep } };
        },
        .bioemu2 => blk: {
            const be2_dir = cfg.bioemu2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "bioemu2" });
            const st_path = try std.fs.path.join(arena, &.{ be2_dir, "model.safetensors" });
            var inp = try zfold.boltz2.Boltz2Input.buildComplex(gpa, eng, oligo_chains.items, if (msa_parsed) |*m| m else null, max_msa, null);
            errdefer inp.deinit();
            var store = try zfold.safetensors.Store.open(gpa, st_path);
            errdefer store.deinit();
            var model = try zfold.bioemu2.BioEmu2.load(gpa, eng, &store, cfg.bf16);
            errdefer model.deinit();
            var trunk = try model.runTrunk(eng, &inp, cfg.bioemu2_mode, cfg.recycles);
            defer trunk.deinit();
            const ctx = try model.buildStaticContext(eng, &inp, &trunk);
            break :blk .{ .bioemu2 = .{ .store = store, .model = model, .inp = inp, .ctx = ctx } };
        },
    };
    defer sess.deinit();

    const all_records = sess.atomRecords();
    const n_real = sess.nAtomsReal();
    if (n_real % K != 0) fail("ShellFold++ oligomer atoms ({d}) not divisible by K={d}", .{ n_real, K });
    const n_asu_atoms = n_real / K;
    const asu_atoms = all_records[0..n_asu_atoms];

    const t_trunk = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) {
        std.debug.print("[1/3] Model + Trunk on {d}-copy crop ({d} atoms, {d} ASU atoms) done in {d:.0} ms\n", .{
            K, n_real, n_asu_atoms, elapsedMs(t_load0, t_trunk),
        });
    }

    // Optional RGI restraints on the crop
    var rgi_opt: ?zfold.rgi.RestraintEngine = null;
    defer if (rgi_opt) |*r| r.deinit();
    if (cfg.restraints) |rpath| {
        rgi_opt = zfold.rgi.RestraintEngine.loadJsonFile(gpa, io, rpath, all_records, oligo_chains.items) catch |err|
            fail("RGI restraints load ({s}): {s}", .{ rpath, @errorName(err) });
    }

    // Round 0: Interface discovery from K-copy oligomer predictions + closed-form/Gauss-Newton SE(3) symmetry fit
    const n_init_samples: usize = @max(cfg.num_samples, 1);
    var best_asu: ?[]f32 = null;
    defer if (best_asu) |b| gpa.free(b);
    var best_crop_ops: ?[]u32 = null;
    defer if (best_crop_ops) |o| gpa.free(o);
    var best_crop_coords: ?[]f32 = null;
    defer if (best_crop_coords) |c| gpa.free(c);
    var best_rep: zfold.shellfold.AssemblyReport = undefined;
    var best_fit_rmsd: f32 = 999.0;
    var best_rank: f64 = -std.math.inf(f64);

    if (!cfg.quiet) std.debug.print("[2/3] Round 0: sampling {d} {d}-copy oligomer(s) & fitting {s} symmetry axes...\n", .{ n_init_samples, K, group.name });
    for (0..n_init_samples) |si| {
        const coords = try sess.sampleOne(eng, cfg, cfg.seed +% si, .{ .rgi = if (rgi_opt) |*r| r else null });
        errdefer gpa.free(coords);
        var fit = try zfold.shellfold.fitSymmetryFromOligomer(gpa, &group, asu_atoms, coords[0 .. n_real * 3], K, cfg.seed +% si * 31, 96);
        defer fit.deinit();
        const rep = try zfold.shellfold.evaluateAssembly(gpa, &group, asu_atoms, fit.asu_coords);
        const conn_bonus: f64 = if (rep.connected) 2.0 else 0.0;
        const iface_bonus: f64 = @min(@as(f64, @floatFromInt(rep.weakest_interface_contacts)) / 20.0, 1.0);
        const rank = conn_bonus + iface_bonus + fit.score - 3.0 * rep.clash_frac;

        if (!cfg.quiet) {
            std.debug.print("      seed={d}: fit_rmsd={d:.2} A | clashes={d:.1}% | connected={any} (weakest={d}, total={d}) | R={d:.1}+/-{d:.1} A\n", .{
                cfg.seed +% si, fit.fit_rmsd, rep.clash_frac * 100.0, rep.connected, rep.weakest_interface_contacts, rep.total_contacts, rep.radius_mean, rep.radius_std,
            });
        }
        if (best_asu == null or rank > best_rank) {
            if (best_asu) |old| gpa.free(old);
            if (best_crop_ops) |old| gpa.free(old);
            if (best_crop_coords) |old| gpa.free(old);
            best_asu = try gpa.dupe(f32, fit.asu_coords);
            best_crop_ops = try gpa.dupe(u32, fit.crop_ops);
            best_crop_coords = coords;
            best_rep = rep;
            best_fit_rmsd = fit.fit_rmsd;
            best_rank = rank;
        } else {
            gpa.free(coords);
        }
    }

    // Score confidence on Round 0 winner before optional SymmetryGlue refinement
    var best_conf = try sess.scoreCrop(gpa, eng, best_crop_coords.?);
    defer if (best_conf.plddt_atom) |p| gpa.free(p);

    // Rounds 1..R: SymmetryGlue symmetry-guided diffusion refinement on the trunk's matched K-copy symmetry operators!
    for (0..cfg.sym_rounds) |rnd| {
        const nbr_ops = best_crop_ops.?;
        var glue = try zfold.shellfold.SymmetryGlue.init(gpa, &group, nbr_ops, asu_atoms, best_asu.?);
        defer glue.deinit();

        const r_seed = cfg.seed +% 1000 +% rnd;
        const ref_coords = try sess.sampleOne(eng, cfg, r_seed, .{
            .rgi = if (rgi_opt) |*r| r else null,
            .sym_glue = &glue,
        });
        errdefer gpa.free(ref_coords);
        const ref_asu = try glue.extractCanonicalAsu(gpa, ref_coords[0 .. n_real * 3]);
        errdefer gpa.free(ref_asu);
        const ref_rep = try zfold.shellfold.evaluateAssembly(gpa, &group, asu_atoms, ref_asu);
        const ref_conf = try sess.scoreCrop(gpa, eng, ref_coords);
        errdefer if (ref_conf.plddt_atom) |p| gpa.free(p);

        if (!cfg.quiet) {
            std.debug.print("      Round {d} SymmetryGlue: clashes={d:.1}% | connected={any} (weakest={d}, total={d}) | R={d:.1}+/-{d:.1} A | pLDDT={d:.2}\n", .{
                rnd + 1, ref_rep.clash_frac * 100.0, ref_rep.connected, ref_rep.weakest_interface_contacts, ref_rep.total_contacts, ref_rep.radius_mean, ref_rep.radius_std, ref_conf.mean_plddt,
            });
        }
        // Strictly monotonic acceptance: require connectivity, non-collapsed contacts, and preserved/improved confidence
        const better = ref_rep.connected and (!best_rep.connected or
            (ref_rep.clash_frac <= best_rep.clash_frac + 0.02 and
                ref_rep.total_contacts * 2 >= best_rep.total_contacts and
                ref_conf.mean_plddt >= best_conf.mean_plddt - 2.0));
        if (better) {
            gpa.free(best_asu.?);
            gpa.free(best_crop_ops.?);
            gpa.free(best_crop_coords.?);
            if (best_conf.plddt_atom) |p| gpa.free(p);
            best_asu = ref_asu;
            best_crop_ops = try gpa.dupe(u32, nbr_ops);
            best_crop_coords = ref_coords;
            best_rep = ref_rep;
            best_conf = ref_conf;
        } else {
            gpa.free(ref_asu);
            gpa.free(ref_coords);
            if (ref_conf.plddt_atom) |p| gpa.free(p);
        }
    }

    const conf = best_conf;
    const asu_plddt: ?[]const f32 = if (conf.plddt_atom) |p| p[0..n_asu_atoms] else null;

    if (!cfg.quiet) {
        std.debug.print("[3/3] Expanding {s} assembly: {d} copies, {d} residues, {d} atoms | pLDDT={d:.2} pTM={d:.4} ipTM={d:.4}\n", .{
            group.name, best_rep.n_copies, best_rep.n_total_residues, best_rep.n_total_atoms, conf.mean_plddt, conf.ptm, conf.iptm,
        });
    }

    try zfold.shellfold.writeAssemblyCif(io, cfg.out_path, &group, asu_atoms, best_asu.?, asu_plddt);

    if (cfg.json_summary) |jpath| {
        const jfile = try std.Io.Dir.cwd().createFile(io, jpath, .{});
        defer jfile.close(io);
        var jbuf: [16 * 1024]u8 = undefined;
        var jfw = jfile.writerStreaming(io, &jbuf);
        const jw = &jfw.interface;
        const total_s = elapsedMs(t_start, std.Io.Clock.awake.now(io)) / 1000.0;
        try jw.print(
            "{{\n  \"version\": \"{s}\",\n  \"mode\": \"shellfold\",\n  \"model\": \"{s}\",\n  \"symmetry\": \"{s}\",\n  \"n_copies\": {d},\n  \"crop_copies\": {d},\n  \"n_total_residues\": {d},\n  \"n_total_atoms\": {d},\n  \"fit_rmsd\": {d:.4},\n  \"clash_frac\": {d:.5},\n  \"connected\": {any},\n  \"n_interfaces\": {d},\n  \"total_contacts\": {d},\n  \"weakest_interface_contacts\": {d},\n  \"radius_mean\": {d:.2},\n  \"radius_std\": {d:.2},\n  \"mean_plddt\": {d:.2},\n  \"ptm\": {d:.5},\n  \"iptm\": {d:.5},\n  \"elapsed_s\": {d:.3}\n}}\n",
            .{
                build_options.version,
                @tagName(mkind),
                group.name,
                best_rep.n_copies,
                K,
                best_rep.n_total_residues,
                best_rep.n_total_atoms,
                best_fit_rmsd,
                best_rep.clash_frac,
                best_rep.connected,
                best_rep.n_interfaces,
                best_rep.total_contacts,
                best_rep.weakest_interface_contacts,
                best_rep.radius_mean,
                best_rep.radius_std,
                conf.mean_plddt,
                conf.ptm,
                conf.iptm,
                total_s,
            },
        );
        try jw.flush();
    }

    const t_end = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) {
        std.debug.print("Wrote {s} ({d} chains/copies, {d} total atoms) in {d:.2} s total.\n", .{
            cfg.out_path, best_rep.n_copies, best_rep.n_total_atoms, elapsedMs(t_start, t_end) / 1000.0,
        });
    }
}
