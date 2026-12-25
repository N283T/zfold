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
    \\  - OpenFold (`openfold`, `of` — OpenFold Evoformer + IPA Structure Module + pLDDT/pTM)
    \\  - AlphaFold 3 (`af3` — Official DeepMind AF3 All-Atom Protein/DNA/RNA/Ligand + MSA + Confidence)
    \\  - ESMFold2 (`esmfold2`, `ef2` — Biohub ESMC-6B + 24-block Pair Trunk + 10-step Karras Diffusion + Confidence)
    \\  - Protenix-2 (`protenix2`, `px2` — ByteDance AF3-scaled Protein/DNA/RNA/Ligand + MSA + Confidence)
    \\  - Chai-1 (`chai1` — Chai Discovery ESM2-3B + Protein/DNA/RNA/Ligand + MSA + Heun Diffusion + Confidence)
    \\  - Standalone PLMs (`esmc` = ESMC-6B, `esm2` = ESM2-3B, `e1` = E1-600M — pure Metal embedding extraction)
    \\
    \\USAGE:
    \\  zfold --input <job.yaml|af3_job.json> [OPTIONS]
    \\  zfold --model esmc --bf16 --embed-batch seqs.fasta -o esmc_embs.safetensors
    \\  zfold --model af3 --bf16 --sequence <PROT> --embed-only -o af3_trunk.safetensors
    \\  zfold --model af3 --bf16 --sequence <PROT> --load-emb af3_trunk.safetensors --seed 99 -o resampled.cif
    \\  zfold --model boltz2 --bf16 --sequence <PROT> --smiles <SMI> --pocket A:45,48,79,88 -o docked.cif
    \\  zfold --sequence <SEQ[:SEQ2...]> -o <output.cif|output.pdb> [OPTIONS]
    \\  zfold --fasta <input.fa> -o <output.cif|output.pdb> [OPTIONS]
    \\  zfold --model af3,boltz2,protenix2,esmfold2 --input job.yaml --ensemble-out ens_out
    \\  zfold --model boltz2 --sequence <PROT> --smiles <SMI> -o complex.cif
    \\  zfold --model bioemu2 --sequence <PROT> --num-samples 5 -o ensemble.cif
    \\  zfold --model af2 --sequence <PROT> -o af2.cif
    \\  zfold --model openfold --sequence <PROT> -o openfold.cif
    \\  zfold --model af3 --sequence <PROT> --smiles <SMI> -o af3.cif
    \\  zfold --model esmfold2 --sequence <PROT> -o ef2.cif
    \\  zfold --model protenix2 --sequence <PROT> --smiles <SMI> -o px2.cif
    \\  zfold --model chai1 --sequence <PROT> --smiles <SMI> -o chai1.cif
    \\
    \\OPTIONS:
    \\  -i, --input PATH         Unified input spec (.yaml/.yml: zfold or Boltz-2 YAML; .json: official AF3 / zafdb JSON)
    \\      --template PATH      Structural template (.cif/.pdb) for AF3 TemplateEmbedding (repeatable)
    \\      --cyclic             Cyclize protein chain(s) head-to-tail (N-to-C covalent peptide bond + RGI geometry)
    \\      --pocket SPEC        Binding pocket residues: CHAIN:RES1,RES2-RES3[@BINDER][:MAX_DIST] (repeatable; native Boltz-2 ContactConditioning + universal RGI)
    \\      --pocket-max-dist F  Default pocket distance cutoff in Angstroms (default: 6.0)
    \\      --pocket-force       Also apply RGI diffusion steering alongside Boltz-2 native ContactConditioning
    \\      --contact SPEC       Residue contact constraint: C1:R1-C2:R2[:MAX_DIST] (repeatable; native Boltz-2 + RGI)
    \\      --save-emb PATH      Save model embeddings (s_trunk, s_pooled, z_trunk, etc.) to .safetensors
    \\      --embed-only         Run PLM/Trunk only, save embeddings to .safetensors, and skip Diffusion/Structure Module
    \\      --load-emb PATH      Load cached Trunk embeddings from .safetensors to skip Trunk and run Diffusion only (af3/boltz2/protenix2/chai1)
    \\      --emb-dtype TYPE     Saved embedding dtype: f32 (default), bf16, or f16
    \\      --no-pair-emb        Omit [T, T, C] pair tensors when saving embeddings (compact 1D + pooled features)
    \\      --embed-batch FASTA  Extract embeddings for every sequence in FASTA with 1x weight load -> single .safetensors
    \\      --ensemble-out DIR   Output directory for multi-model consensus (--model m1,m2,...; default: ensemble_out)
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
    \\      --model NAME         Model: 155m, 410m, 850m, 3b, boltz2, bioemu2, af2, af2-multimer, openfold, af3, esmfold2, protenix2, chai1 (default: 155m)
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
    \\      --device MODE        Compute device: auto (Metal on macOS, CUDA on Linux, CPU fallback), metal, cuda, or cpu
    \\      --threads N          CPU worker threads when running with --device cpu (default: auto CPU count)
    \\      --no-mpp             Disable Metal 4 TensorOps MPP fast paths (A/B compare against MSL 3.1)
    \\      --no-fp8             Disable CUDA sm_89+ FP8 e4m3 Pairformer Tensor Core kernels (same as ZFOLD_NO_FP8=1)
    \\      --no-weight-cache    Disable zero-copy mmap GPU weight cache (same as ZFOLD_NO_WEIGHT_CACHE=1)
    \\      --rebuild-weight-cache Force rebuilding weight cache files on load
    \\      --weight-cache-dir D Store/read weight caches inside DIR (same as ZFOLD_WEIGHT_CACHE_DIR)
    \\      --list-cache         List GPU weight cache files, sizes, modes, and valid/stale status (no GPU init)
    \\      --clear-cache        Delete GPU weight cache files (all, or filtered by --model; never deletes .safetensors)
    \\      --warm-cache         Pre-build GPU weight cache(s) for --model (comma-separated allowed) and exit
    \\      --doctor             Report GPU/Metal 4/MPP status, installed models, and weight cache summary
    \\      --setup-weights      Show upstream weight sources/licenses; with --model m1,m2 download direct safetensors or print export commands
    \\      --serve              Run resident multi-model JSON-over-stdio daemon (preloads --model if passed)
    \\      --serve-http SPEC    Run resident HTTP/1.1 REST server on PORT or HOST:PORT (/health, /v1/models, /v1/fold, /v1/embed, /v1/preload, /v1/unload, /v1/quit)
    \\      --bench-kernels      Run Metal GEMM/TriMul/SDPA kernel microbenchmarks and exit
    \\      --cache-dir DIR      Weight cache root (default: ~/.cache/simplefold2)
    \\      --boltz2-dir DIR     Override Boltz-2 safetensors directory (default: ~/.cache/zfold/boltz2)
    \\      --boltz2-aff PATH    Override Boltz-2 affinity safetensors path (default: ~/.cache/zfold/boltz2/affinity.safetensors)
    \\      --boltz2-oracle DIR  Run stage-by-stage Boltz-2 oracle verification dump into DIR
    \\      --boltz2-aff-oracle D Run Boltz-2 affinity FP32 oracle verification against D
    \\      --affinity           Predict protein-ligand binding affinity using Boltz-2 affinity head (works with any ligand-capable model)
    \\      --affinity-pose MODE Affinity 3D pose: input (default, score primary model pose) or rediffuse (Boltz-2 pocket diffusion)
    \\      --affinity-mw-correction Apply Boltz-2 molecular-weight IC50 calibration correction
    \\      --input-structure P  Existing complex structure (.pdb/.cif) for direct --affinity scoring (skips de novo folding)
    \\      --restraints JSON    RGI (Restraint-Guided Inference) JSON config (distance/angle/dihedral/RMSD/conformer; sf2/boltz2/protenix2/chai1/esmfold2/bioemu2)
    \\      --inpaint PATH       PATCHR++ partial structure (.pdb/.cif) to complete via Template-Constrained Diffusion + LRD + junction relax (all diffusion/flow models)
    \\      --inpaint-window N   Stage-2 LRD boundary residue window around each template<->gap edge (default: 3)
    \\      --inpaint-lrd-steps N Stage-2 LRD diffusion steps from sigma=1.5 A (default: 25)
    \\      --inpaint-no-lrd     Disable Stage-2 Local Refinement Diffusion (run Stage-1 TCD only)
    \\      --inpaint-no-relax   Disable PATCHR++ pure-Zig local junction peptide geometry relaxer
    \\      --symmetry GROUP     ShellFold++ symmetric assembly: auto, C<n>, D<n>, T (12), O (24), I (60), or H (helical)
    \\      --lattice T          Caspar-Klug icosahedral triangulation number (1, 3, 4, 7, 9, 12, 13...) -> 60*T viral capsid
    \\      --hand MODE          Caspar-Klug chirality for handed T (e.g. T=7): laevo (default) or dextro
    \\      --sym-copies K       Oligomer crop copies per ShellFold++ pass (default: auto by group, 3-5)
    \\      --sym-rounds R       SymmetryGlue diffusion refinement rounds after axis fitting (default: 1)
    \\      --helix-twist DEG    Helical twist in degrees for --symmetry H (default: 22.03)
    \\      --helix-rise A       Helical rise in Angstroms for --symmetry H (default: 1.41)
    \\      --helix-order N      Cyclic rotational order around helical axis for --symmetry H (default: 1)
    \\      --helix-dyad         Enable perpendicular 2-fold dyad axis for --symmetry H
    \\      --helix-steps N      Helical half-window [-N..+N] copies for --symmetry H (default: 7)
    \\      --screen PATH        Batch screen a fixed target against a library (.csv/.tsv/.smi/.fa: ligands, PPI/peptides, DNA/RNA, or mixed)
    \\      --screen-type KIND   Override candidate kind in --screen: smiles, ccd, protein, dna, or rna
    \\      --screen-out DIR     Output directory for --screen (default: screen_out; writes scores.csv & screen_summary.json)
    \\      --genfree            Boltz-GenFree structure-generation-free ligand affinity screening (zero diffusion, recycles=0 default, ~3 lig/s)
    \\      --crop-ref PATH      Reference complex (.pdb/.cif) for pocket cropping long receptors during --screen --genfree
    \\      --save-structures    Save per-candidate .cif structures during --screen (default: on for fold screen, off for --genfree)
    \\      --no-save-structures Skip writing per-candidate .cif files during --screen (scores.csv + JSON only)
    \\      --bioemu2-dir DIR    Override BioEmu2 safetensors directory (default: ~/.cache/zfold/bioemu2)
    \\      --bioemu2-oracle DIR Run stage-by-stage BioEmu2 oracle verification dump into DIR
    \\      --af2-weights PATH   Override AF2 .safetensors file (default: ~/.cache/zfold/af2/model_1_ptm.safetensors)
    \\      --openfold-weights P Override OpenFold .safetensors file (default: ~/.cache/zfold/openfold/model.safetensors)
    \\      --af3-dir DIR        Override AlphaFold 3 safetensors directory (default: ~/.cache/zfold/af3)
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
    \\      --lora FILE          Merge a LoRA adapter (.safetensors) into SimpleFold2 weights at load time
    \\  Fine-tuning:
    \\      zfold finetune --model simplefold2 --data <pdb|cif|cif.gz> [options]  (see `zfold finetune --help`)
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
    input_spec_path: ?[]const u8 = null,
    job_spec: ?zfold.input_spec.JobSpec = null,
    template_paths: []const []const u8 = &.{},
    cyclic: bool = false,
    pocket_specs: []const []const u8 = &.{},
    pocket_max_dist: f64 = 6.0,
    pocket_force: bool = false,
    contact_specs: []const []const u8 = &.{},
    save_emb: ?[]const u8 = null,
    embed_only: bool = false,
    load_emb: ?[]const u8 = null,
    emb_dtype: zfold.embeddings.EmbDType = .f32,
    no_pair_emb: bool = false,
    embed_batch: ?[]const u8 = null,
    ensemble_out: []const u8 = "ensemble_out",
    ensemble_out_set: bool = false,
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
    out_set: bool = false,
    model: []const u8 = "155m",
    model_set: bool = false,
    recycles: u32 = 3,
    recycles_set: bool = false,
    steps: u32 = 200,
    steps_set: bool = false,
    seed: u64 = 42,
    seed_set: bool = false,
    num_samples: u32 = 1,
    num_samples_set: bool = false,
    confidence: bool = false,
    confidence_dir: ?[]const u8 = null,
    json_summary: ?[]const u8 = null,
    bf16: bool = false,
    bf16_set: bool = false,
    quant_mode: zfold.gpu.QuantMode = .none,
    quant_set: bool = false,
    device_mode: zfold.gpu.DeviceMode = .auto,
    no_mpp: bool = false,
    no_fp8: bool = false,
    no_weight_cache: bool = false,
    rebuild_weight_cache: bool = false,
    weight_cache_dir: ?[]const u8 = null,
    list_cache: bool = false,
    clear_cache: bool = false,
    warm_cache: bool = false,
    doctor: bool = false,
    setup_weights: bool = false,
    serve_stdio: bool = false,
    serve_http: ?[]const u8 = null,
    bench_kernels: bool = false,
    threads: usize = 0,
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
    sym_lattice: ?u32 = null,
    sym_dextro: bool = false,
    sym_copies: ?u32 = null,
    sym_rounds: u32 = 1,
    helix_twist: f64 = 22.03,
    helix_rise: f64 = 1.41,
    helix_order: u32 = 1,
    helix_dyad: bool = false,
    helix_steps: u32 = 7,
    screen: ?[]const u8 = null,
    screen_type: ?zfold.screen.CandidateKind = null,
    screen_out: []const u8 = "screen_out",
    genfree: bool = false,
    crop_ref: ?[]const u8 = null,
    save_structures: ?bool = null,
    bioemu2_dir: ?[]const u8 = null,
    bioemu2_oracle: ?[]const u8 = null,
    bioemu2_mode: zfold.bioemu2.Mode = .equilibrium,
    af2_weights: ?[]const u8 = null,
    openfold_weights: ?[]const u8 = null,
    af3_dir: ?[]const u8 = null,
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
    lora_path: ?[]const u8 = null,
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
    var tmpl_arr: std.ArrayList([]const u8) = .empty;
    var pocket_arr: std.ArrayList([]const u8) = .empty;
    var contact_arr: std.ArrayList([]const u8) = .empty;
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
        } else if (std.mem.eql(u8, a, "-i") or std.mem.eql(u8, a, "--input")) {
            c.input_spec_path = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--template")) {
            try tmpl_arr.append(arena, nextVal(args, &i, a));
        } else if (std.mem.eql(u8, a, "--cyclic")) {
            c.cyclic = true;
        } else if (std.mem.eql(u8, a, "--pocket")) {
            try pocket_arr.append(arena, nextVal(args, &i, a));
        } else if (std.mem.eql(u8, a, "--pocket-max-dist")) {
            const v = nextVal(args, &i, a);
            c.pocket_max_dist = std.fmt.parseFloat(f64, v) catch fail("invalid --pocket-max-dist '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--pocket-force")) {
            c.pocket_force = true;
        } else if (std.mem.eql(u8, a, "--contact")) {
            try contact_arr.append(arena, nextVal(args, &i, a));
        } else if (std.mem.eql(u8, a, "--save-emb")) {
            c.save_emb = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--embed-only")) {
            c.embed_only = true;
        } else if (std.mem.eql(u8, a, "--load-emb")) {
            c.load_emb = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--emb-dtype")) {
            const v = nextVal(args, &i, a);
            c.emb_dtype = zfold.embeddings.EmbDType.parse(v) orelse fail("invalid --emb-dtype '{s}' (want f32, bf16, or f16)", .{v});
        } else if (std.mem.eql(u8, a, "--no-pair-emb")) {
            c.no_pair_emb = true;
        } else if (std.mem.eql(u8, a, "--embed-batch")) {
            c.embed_batch = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--ensemble-out")) {
            c.ensemble_out = nextVal(args, &i, a);
            c.ensemble_out_set = true;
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
            c.out_set = true;
        } else if (std.mem.eql(u8, a, "--model")) {
            c.model = nextVal(args, &i, a);
            c.model_set = true;
        } else if (std.mem.eql(u8, a, "--recycles")) {
            const v = nextVal(args, &i, a);
            c.recycles = std.fmt.parseInt(u32, v, 10) catch fail("invalid --recycles '{s}'", .{v});
            c.recycles_set = true;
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
        } else if (std.mem.eql(u8, a, "--lattice")) {
            const v = nextVal(args, &i, a);
            c.sym_lattice = std.fmt.parseInt(u32, v, 10) catch fail("invalid --lattice '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--hand")) {
            const v = nextVal(args, &i, a);
            if (std.ascii.eqlIgnoreCase(v, "laevo") or std.ascii.eqlIgnoreCase(v, "l")) {
                c.sym_dextro = false;
            } else if (std.ascii.eqlIgnoreCase(v, "dextro") or std.ascii.eqlIgnoreCase(v, "d")) {
                c.sym_dextro = true;
            } else fail("invalid --hand '{s}' (want laevo or dextro)", .{v});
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
        } else if (std.mem.eql(u8, a, "--screen")) {
            c.screen = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--screen-type")) {
            const v = nextVal(args, &i, a);
            c.screen_type = zfold.screen.CandidateKind.parse(v) orelse
                fail("invalid --screen-type '{s}' (want smiles, ccd, protein, dna, or rna)", .{v});
        } else if (std.mem.eql(u8, a, "--screen-out")) {
            c.screen_out = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--genfree")) {
            c.genfree = true;
        } else if (std.mem.eql(u8, a, "--crop-ref")) {
            c.crop_ref = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--save-structures")) {
            c.save_structures = true;
        } else if (std.mem.eql(u8, a, "--no-save-structures")) {
            c.save_structures = false;
        } else if (std.mem.eql(u8, a, "--bioemu2-dir")) {
            c.bioemu2_dir = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--bioemu2-oracle")) {
            c.bioemu2_oracle = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--af2-weights")) {
            c.af2_weights = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--openfold-weights")) {
            c.openfold_weights = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--af3-dir")) {
            c.af3_dir = nextVal(args, &i, a);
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
            c.seed_set = true;
        } else if (std.mem.eql(u8, a, "--num-samples")) {
            const v = nextVal(args, &i, a);
            c.num_samples = std.fmt.parseInt(u32, v, 10) catch fail("invalid --num-samples '{s}'", .{v});
            if (c.num_samples == 0) fail("--num-samples must be >= 1", .{});
            c.num_samples_set = true;
        } else if (std.mem.eql(u8, a, "--confidence")) {
            c.confidence = true;
        } else if (std.mem.eql(u8, a, "--confidence-dir")) {
            c.confidence_dir = nextVal(args, &i, a);
            c.confidence = true;
        } else if (std.mem.eql(u8, a, "--json-summary")) {
            c.json_summary = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--bf16")) {
            c.bf16 = true;
            c.bf16_set = true;
        } else if (std.mem.eql(u8, a, "--q8")) {
            c.bf16 = true;
            c.bf16_set = true;
            c.quant_mode = .q8;
            c.quant_set = true;
        } else if (std.mem.eql(u8, a, "--q4")) {
            c.bf16 = true;
            c.bf16_set = true;
            c.quant_mode = .q4;
            c.quant_set = true;
        } else if (std.mem.eql(u8, a, "--quant")) {
            const v = nextVal(args, &i, a);
            c.bf16_set = true;
            c.quant_set = true;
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
        } else if (std.mem.eql(u8, a, "--device")) {
            const v = nextVal(args, &i, a);
            if (std.ascii.eqlIgnoreCase(v, "auto")) {
                c.device_mode = .auto;
            } else if (std.ascii.eqlIgnoreCase(v, "metal") or std.ascii.eqlIgnoreCase(v, "gpu")) {
                c.device_mode = .metal;
            } else if (std.ascii.eqlIgnoreCase(v, "cuda")) {
                c.device_mode = .cuda;
            } else if (std.ascii.eqlIgnoreCase(v, "cpu")) {
                c.device_mode = .cpu;
            } else fail("invalid --device '{s}' (want auto, metal, cuda, or cpu)", .{v});
        } else if (std.mem.eql(u8, a, "--threads") or std.mem.eql(u8, a, "-j")) {
            const v = nextVal(args, &i, a);
            c.threads = std.fmt.parseInt(usize, v, 10) catch fail("invalid --threads '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--cache-dir")) {
            c.cache_dir = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--e1-dir")) {
            c.e1_dir = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--esmc-dir")) {
            c.esmc_dir = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--sf2-dir")) {
            c.sf2_dir = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--lora")) {
            c.lora_path = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--dump-plm")) {
            c.dump_plm = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--load-plm")) {
            c.load_plm = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--noise-bin")) {
            c.noise_bin = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--dump-vel0")) {
            c.dump_vel0 = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--no-mpp")) {
            c.no_mpp = true;
        } else if (std.mem.eql(u8, a, "--no-fp8")) {
            c.no_fp8 = true;
        } else if (std.mem.eql(u8, a, "--no-weight-cache")) {
            c.no_weight_cache = true;
        } else if (std.mem.eql(u8, a, "--rebuild-weight-cache")) {
            c.rebuild_weight_cache = true;
        } else if (std.mem.eql(u8, a, "--weight-cache-dir")) {
            c.weight_cache_dir = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--list-cache")) {
            c.list_cache = true;
        } else if (std.mem.eql(u8, a, "--clear-cache")) {
            c.clear_cache = true;
        } else if (std.mem.eql(u8, a, "--warm-cache")) {
            c.warm_cache = true;
        } else if (std.mem.eql(u8, a, "--doctor")) {
            c.doctor = true;
        } else if (std.mem.eql(u8, a, "--setup-weights")) {
            c.setup_weights = true;
        } else if (std.mem.eql(u8, a, "--serve")) {
            c.serve_stdio = true;
        } else if (std.mem.eql(u8, a, "--serve-http")) {
            c.serve_http = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--bench-kernels")) {
            c.bench_kernels = true;
        } else if (std.mem.eql(u8, a, "-q") or std.mem.eql(u8, a, "--quiet")) {
            c.quiet = true;
        } else {
            fail("unknown argument '{s}' (see --help)", .{a});
        }
    }
    c.smiles_list = try smiles_arr.toOwnedSlice(arena);
    c.ccd_list = try ccd_arr.toOwnedSlice(arena);
    c.template_paths = try tmpl_arr.toOwnedSlice(arena);
    c.pocket_specs = try pocket_arr.toOwnedSlice(arena);
    c.contact_specs = try contact_arr.toOwnedSlice(arena);
    const has_any = (c.list_cache or c.clear_cache or c.warm_cache or c.doctor or c.setup_weights or c.serve_stdio or c.serve_http != null or c.bench_kernels or c.input_spec_path != null or c.embed_batch != null or c.sequence != null or c.fasta != null or c.dna != null or c.rna != null or c.smiles_list.len > 0 or c.ccd_list.len > 0 or c.input_structure != null);
    if (!has_any) fail("provide --input, --embed-batch, --sequence, --fasta, --dna, --rna, --smiles, --ccd, or --input-structure (see --help)", .{});
    return c;
}

fn resolveEmbOutPath(arena: std.mem.Allocator, cfg: *const Config) ![]const u8 {
    if (cfg.save_emb) |p| return p;
    if (cfg.out_set) {
        if (std.mem.endsWith(u8, cfg.out_path, ".safetensors")) return cfg.out_path;
        const ext = std.fs.path.extension(cfg.out_path);
        const stem = cfg.out_path[0 .. cfg.out_path.len - ext.len];
        return std.fmt.allocPrint(arena, "{s}.safetensors", .{stem});
    }
    return "embeddings.safetensors";
}

/// Parse CLI `--pocket CHAIN:RES1,RES2-RES3[@BINDER][:MAX_DIST]` into a `PocketSpec`.
fn parsePocketCliSpec(arena: std.mem.Allocator, raw: []const u8, default_max_dist: f64, default_binder: []const u8) !zfold.input_spec.PocketSpec {
    var s = std.mem.trim(u8, raw, " \t\r\n");
    var binder: []const u8 = default_binder;
    var max_dist: f64 = default_max_dist;

    if (std.mem.indexOfScalar(u8, s, '@')) |at_idx| {
        const after = s[at_idx + 1 ..];
        s = s[0..at_idx];
        if (std.mem.indexOfScalar(u8, after, ':')) |c_idx| {
            binder = try arena.dupe(u8, std.mem.trim(u8, after[0..c_idx], " \t"));
            max_dist = std.fmt.parseFloat(f64, std.mem.trim(u8, after[c_idx + 1 ..], " \t")) catch default_max_dist;
        } else {
            binder = try arena.dupe(u8, std.mem.trim(u8, after, " \t"));
        }
    }

    const colon = std.mem.indexOfScalar(u8, s, ':') orelse fail("invalid --pocket '{s}' (expected CHAIN:RES1,RES2-RES3[@BINDER][:DIST])", .{raw});
    const chain_lbl = try arena.dupe(u8, std.mem.trim(u8, s[0..colon], " \t"));
    var res_part = s[colon + 1 ..];
    // Optional trailing `:max_dist` without `@binder`
    if (std.mem.indexOfScalar(u8, res_part, ':')) |c2| {
        max_dist = std.fmt.parseFloat(f64, std.mem.trim(u8, res_part[c2 + 1 ..], " \t")) catch default_max_dist;
        res_part = res_part[0..c2];
    }

    var p_chains: std.ArrayList([]const u8) = .empty;
    var p_res: std.ArrayList(u32) = .empty;
    var it = std.mem.splitScalar(u8, res_part, ',');
    while (it.next()) |tok_raw| {
        const tok = std.mem.trim(u8, tok_raw, " \t");
        if (tok.len == 0) continue;
        if (std.mem.indexOfScalar(u8, tok, '-')) |dash| {
            const a = std.fmt.parseInt(u32, tok[0..dash], 10) catch fail("invalid residue range '{s}' in --pocket", .{tok});
            const b = std.fmt.parseInt(u32, tok[dash + 1 ..], 10) catch fail("invalid residue range '{s}' in --pocket", .{tok});
            if (a == 0 or b < a) fail("invalid residue range '{s}' in --pocket", .{tok});
            var r = a;
            while (r <= b) : (r += 1) {
                try p_chains.append(arena, chain_lbl);
                try p_res.append(arena, r);
            }
        } else {
            const r = std.fmt.parseInt(u32, tok, 10) catch fail("invalid residue '{s}' in --pocket", .{tok});
            if (r == 0) fail("residue indices in --pocket are 1-based", .{});
            try p_chains.append(arena, chain_lbl);
            try p_res.append(arena, r);
        }
    }
    if (p_res.items.len == 0) fail("--pocket '{s}' had no residue indices", .{raw});
    return .{
        .binder_chain = binder,
        .pocket_chains = try p_chains.toOwnedSlice(arena),
        .pocket_res = try p_res.toOwnedSlice(arena),
        .max_distance = max_dist,
    };
}

/// Parse CLI `--contact C1:R1-C2:R2[:MAX_DIST]` into a `ContactSpec`.
fn parseContactCliSpec(arena: std.mem.Allocator, raw: []const u8) !zfold.input_spec.ContactSpec {
    const s = std.mem.trim(u8, raw, " \t\r\n");
    const dash = std.mem.indexOfScalar(u8, s, '-') orelse fail("invalid --contact '{s}' (expected C1:R1-C2:R2[:DIST])", .{raw});
    const lhs = s[0..dash];
    const rhs = s[dash + 1 ..];
    const c1_col = std.mem.indexOfScalar(u8, lhs, ':') orelse fail("invalid --contact '{s}'", .{raw});
    const c1 = try arena.dupe(u8, std.mem.trim(u8, lhs[0..c1_col], " \t"));
    const r1 = std.fmt.parseInt(u32, std.mem.trim(u8, lhs[c1_col + 1 ..], " \t"), 10) catch fail("invalid --contact '{s}'", .{raw});

    const c2_col = std.mem.indexOfScalar(u8, rhs, ':') orelse fail("invalid --contact '{s}'", .{raw});
    const c2 = try arena.dupe(u8, std.mem.trim(u8, rhs[0..c2_col], " \t"));
    const rest = rhs[c2_col + 1 ..];
    var r2_str = rest;
    var max_dist: f64 = 8.0;
    if (std.mem.indexOfScalar(u8, rest, ':')) |c3| {
        r2_str = rest[0..c3];
        max_dist = std.fmt.parseFloat(f64, std.mem.trim(u8, rest[c3 + 1 ..], " \t")) catch 8.0;
    }
    const r2 = std.fmt.parseInt(u32, std.mem.trim(u8, r2_str, " \t"), 10) catch fail("invalid --contact '{s}'", .{raw});
    if (r1 == 0 or r2 == 0) fail("residue indices in --contact are 1-based", .{});
    return .{ .chain1 = c1, .res1 = r1, .chain2 = c2, .res2 = r2, .max_distance = max_dist };
}

/// Merge CLI `--pocket` and `--contact` flags with any YAML/JSON `JobSpec` constraints.
fn collectAllPocketsAndContacts(
    arena: std.mem.Allocator,
    cfg: *const Config,
    chains: []const zfold.boltz2.ChainInput,
) !struct { pockets: []zfold.input_spec.PocketSpec, contacts: []zfold.input_spec.ContactSpec } {
    var pockets: std.ArrayList(zfold.input_spec.PocketSpec) = .empty;
    var contacts: std.ArrayList(zfold.input_spec.ContactSpec) = .empty;

    if (cfg.job_spec) |spec| {
        for (spec.pockets) |p| try pockets.append(arena, p);
        for (spec.contacts) |c| try contacts.append(arena, c);
    }

    // Default binder chain for CLI `--pocket` without `@binder`: first ligand chain, else chain B
    var default_binder_char: u8 = if (chains.len >= 2) 'B' else 'A';
    for (chains, 0..) |ch, ci| {
        if (ch == .ligand) {
            default_binder_char = if (ci < 26) @as(u8, 'A') + @as(u8, @intCast(ci)) else 'Z';
            break;
        }
    }
    const def_binder = try std.fmt.allocPrint(arena, "{c}", .{default_binder_char});

    for (cfg.pocket_specs) |ps| {
        try pockets.append(arena, try parsePocketCliSpec(arena, ps, cfg.pocket_max_dist, def_binder));
    }
    for (cfg.contact_specs) |cs| {
        try contacts.append(arena, try parseContactCliSpec(arena, cs));
    }
    return .{
        .pockets = try pockets.toOwnedSlice(arena),
        .contacts = try contacts.toOwnedSlice(arena),
    };
}

/// Apply native Boltz-2 `ContactConditioning` (`POCKET>BINDER`, `BINDER>POCKET`, `CONTACT`)
/// from `--pocket` / `--contact` CLI flags and YAML `constraints:`.
fn applyBoltz2ContactConditioning(
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    cfg: *const Config,
    inp: *zfold.boltz2.Boltz2Input,
    chains: []const zfold.boltz2.ChainInput,
) !void {
    const pc = try collectAllPocketsAndContacts(arena, cfg, chains);
    if (pc.pockets.len == 0 and pc.contacts.len == 0) return;

    var b2_pockets: std.ArrayList(zfold.boltz2.PocketCondition) = .empty;
    defer {
        for (b2_pockets.items) |p| gpa.free(p.pocket_tokens);
        b2_pockets.deinit(gpa);
    }
    var b2_contacts: std.ArrayList(zfold.boltz2.ContactCondition) = .empty;
    defer b2_contacts.deinit(gpa);

    const findTokForChainRes = struct {
        fn find(b_inp: *const zfold.boltz2.Boltz2Input, asym: u32, res_1based: u32) ?u32 {
            const target_r0 = res_1based -| 1;
            for (0..b_inp.n_tokens) |ti| {
                if (b_inp.asym_id[ti] == asym and b_inp.residue_index[ti] == target_r0) return @intCast(ti);
            }
            return null;
        }
    }.find;

    var total_pocket_toks: usize = 0;
    for (pc.pockets) |pk| {
        const b_ch = resolveSpecChainChar(cfg, pk.binder_chain) orelse continue;
        const b_asym: u32 = @intCast(b_ch - 'A');
        var ptoks: std.ArrayList(u32) = .empty;
        errdefer ptoks.deinit(gpa);
        for (pk.pocket_chains, pk.pocket_res) |p_lbl, r1| {
            const p_ch = resolveSpecChainChar(cfg, p_lbl) orelse continue;
            const p_asym: u32 = @intCast(p_ch - 'A');
            if (findTokForChainRes(inp, p_asym, r1)) |tok| {
                try ptoks.append(gpa, tok);
            }
        }
        if (ptoks.items.len > 0) {
            total_pocket_toks += ptoks.items.len;
            try b2_pockets.append(gpa, .{
                .binder_asym = b_asym,
                .pocket_tokens = try ptoks.toOwnedSlice(gpa),
                .max_distance = @floatCast(pk.max_distance),
            });
        } else {
            ptoks.deinit(gpa);
        }
    }

    for (pc.contacts) |ct| {
        const c1 = resolveSpecChainChar(cfg, ct.chain1) orelse continue;
        const c2 = resolveSpecChainChar(cfg, ct.chain2) orelse continue;
        const t1 = findTokForChainRes(inp, @intCast(c1 - 'A'), ct.res1) orelse continue;
        const t2 = findTokForChainRes(inp, @intCast(c2 - 'A'), ct.res2) orelse continue;
        try b2_contacts.append(gpa, .{ .tok1 = t1, .tok2 = t2, .max_distance = @floatCast(ct.max_distance) });
    }

    if (b2_pockets.items.len > 0 or b2_contacts.items.len > 0) {
        try inp.setContactConditioning(b2_pockets.items, b2_contacts.items);
        if (!cfg.quiet) {
            std.debug.print("[boltz2] Native ContactConditioning active: {d} pocket spec(s) ({d} residues), {d} contact(s)\n", .{
                b2_pockets.items.len, total_pocket_toks, b2_contacts.items.len,
            });
        }
    }
}

/// Apply a unified `.yaml`/`.yml`/`.json` `JobSpec` onto `Config`, preserving explicit CLI overrides.
fn applyJobSpec(arena: std.mem.Allocator, io: std.Io, cfg: *Config) !void {
    const path = cfg.input_spec_path orelse return;
    const spec = zfold.input_spec.loadSpecFile(arena, io, path) catch |err|
        fail("parse --input ({s}): {s}", .{ path, @errorName(err) });
    cfg.job_spec = spec;

    // Populate polymer/ligand fields from spec.entities when not explicitly passed on CLI
    var prot_buf: std.ArrayList(u8) = .empty;
    var dna_buf: std.ArrayList(u8) = .empty;
    var rna_buf: std.ArrayList(u8) = .empty;
    var smiles_arr: std.ArrayList([]const u8) = .empty;
    var ccd_arr: std.ArrayList([]const u8) = .empty;
    var msa_buf: std.ArrayList(u8) = .empty;
    var any_msa_path = false;

    for (spec.entities, 0..) |ent, ei| {
        if (ei > 0) try msa_buf.append(arena, ':');
        if (ent.msa_path) |mp| {
            try msa_buf.appendSlice(arena, mp);
            any_msa_path = true;
        }
        switch (ent.kind) {
            .protein => {
                if (prot_buf.items.len > 0) try prot_buf.append(arena, ':');
                try prot_buf.appendSlice(arena, ent.value);
            },
            .dna => {
                if (dna_buf.items.len > 0) try dna_buf.append(arena, ':');
                try dna_buf.appendSlice(arena, ent.value);
            },
            .rna => {
                if (rna_buf.items.len > 0) try rna_buf.append(arena, ':');
                try rna_buf.appendSlice(arena, ent.value);
            },
            .ligand_smiles => try smiles_arr.append(arena, ent.value),
            .ligand_ccd => try ccd_arr.append(arena, ent.value),
        }
    }

    if (cfg.sequence == null and cfg.fasta == null and prot_buf.items.len > 0) {
        cfg.sequence = try prot_buf.toOwnedSlice(arena);
    }
    if (cfg.dna == null and dna_buf.items.len > 0) {
        cfg.dna = try dna_buf.toOwnedSlice(arena);
    }
    if (cfg.rna == null and rna_buf.items.len > 0) {
        cfg.rna = try rna_buf.toOwnedSlice(arena);
    }
    if (cfg.smiles_list.len == 0 and smiles_arr.items.len > 0) {
        cfg.smiles_list = try smiles_arr.toOwnedSlice(arena);
    }
    if (cfg.ccd_list.len == 0 and ccd_arr.items.len > 0) {
        cfg.ccd_list = try ccd_arr.toOwnedSlice(arena);
    }
    if (cfg.msa_spec == null and any_msa_path) {
        cfg.msa_spec = try msa_buf.toOwnedSlice(arena);
    }

    // Apply model(s) from spec if --model not specified on CLI
    if (!cfg.model_set) {
        if (spec.models.len == 1) {
            cfg.model = spec.models[0];
            cfg.model_set = true;
        } else if (spec.models.len > 1) {
            var mbuf: std.ArrayList(u8) = .empty;
            for (spec.models, 0..) |m, mi| {
                if (mi > 0) try mbuf.append(arena, ',');
                try mbuf.appendSlice(arena, m);
            }
            cfg.model = try mbuf.toOwnedSlice(arena);
            cfg.model_set = true;
        } else if (spec.dialect == .af3_json) {
            cfg.model = "af3";
            cfg.model_set = true;
        } else if (spec.dialect == .boltz_yaml) {
            cfg.model = "boltz2";
            cfg.model_set = true;
        }
    }

    if (!cfg.bf16_set and !cfg.quant_set) {
        if (spec.precision) |p| {
            if (std.mem.eql(u8, p, "bf16")) {
                cfg.bf16 = true;
            } else if (std.mem.eql(u8, p, "q8") or std.mem.eql(u8, p, "int8")) {
                cfg.bf16 = true;
                cfg.quant_mode = .q8;
            } else if (std.mem.eql(u8, p, "q4") or std.mem.eql(u8, p, "int4")) {
                cfg.bf16 = true;
                cfg.quant_mode = .q4;
            }
        }
    }
    if (!cfg.steps_set) if (spec.steps) |s| {
        cfg.steps = s;
        cfg.steps_set = true;
    };
    if (!cfg.recycles_set) if (spec.recycles) |r| {
        cfg.recycles = r;
        cfg.recycles_set = true;
    };
    if (!cfg.num_samples_set) if (spec.num_samples) |ns| {
        cfg.num_samples = ns;
    };
    if (!cfg.seed_set) if (spec.seed) |sd| {
        cfg.seed = sd;
    };
    if (!cfg.out_set) if (spec.out_path) |op| {
        cfg.out_path = op;
    };
    if (cfg.json_summary == null) cfg.json_summary = spec.json_summary;
    if (cfg.ccd_dir == null) cfg.ccd_dir = spec.ccd_dir;
    if (!cfg.affinity and spec.affinity) cfg.affinity = true;
    if (cfg.inpaint == null) cfg.inpaint = spec.inpaint_path;
    if (cfg.restraints == null) cfg.restraints = spec.restraints_path;
    if (cfg.symmetry == null) cfg.symmetry = spec.symmetry;
    if (cfg.sym_lattice == null) cfg.sym_lattice = spec.sym_lattice;
    if (cfg.sym_copies == null) cfg.sym_copies = spec.sym_copies;
    if (spec.sym_rounds) |sr| cfg.sym_rounds = sr;
    if (cfg.screen == null) cfg.screen = spec.screen_path;
    if (!cfg.genfree and spec.screen_genfree) cfg.genfree = true;

    if (!cfg.quiet) {
        std.debug.print("[input] Loaded {s} (dialect={s}, {d} chain(s), {d} template(s), {d} bond(s), {d} contact(s), {d} pocket(s))\n", .{
            path,
            @tagName(spec.dialect),
            spec.entities.len,
            spec.templates.len,
            spec.bonds.len,
            spec.contacts.len,
            spec.pockets.len,
        });
    }
}

/// Load per-chain MSAs from both CLI `--msa` / spec `msa_path` AND inline AF3 JSON / YAML A3M strings.
const LoadedMsas = struct {
    allocator: std.mem.Allocator,
    parsed: []?zfold.msa.Msa,
    ptrs: []?*const zfold.msa.Msa,
    any_loaded: bool,

    fn load(
        gpa: std.mem.Allocator,
        io: std.Io,
        cfg: *const Config,
        n_chains: usize,
        max_msa: u32,
    ) !LoadedMsas {
        const parsed = try gpa.alloc(?zfold.msa.Msa, n_chains);
        errdefer gpa.free(parsed);
        @memset(parsed, null);
        errdefer for (parsed) |*om| if (om.*) |*m| m.deinit();

        const ptrs = try gpa.alloc(?*const zfold.msa.Msa, n_chains);
        errdefer gpa.free(ptrs);
        @memset(ptrs, null);

        var any_loaded = false;

        // 1. Inline MSAs from unified JobSpec (e.g. official AF3 JSON / zafdb `unpairedMsa` + `pairedMsa`)
        if (cfg.job_spec) |spec| {
            // Map spec entities in the same order chains are constructed (protein, dna, rna, ligand)
            var ord_ents: std.ArrayList(zfold.input_spec.EntitySpec) = .empty;
            defer ord_ents.deinit(gpa);
            for ([_]zfold.input_spec.EntityKind{ .protein, .dna, .rna, .ligand_smiles, .ligand_ccd }) |k| {
                for (spec.entities) |e| {
                    if (e.kind == k) try ord_ents.append(gpa, e);
                }
            }
            for (ord_ents.items, 0..) |ent, ci| {
                if (ci >= n_chains) break;
                if (ent.msa_inline) |inline_txt| {
                    if (inline_txt.len > 0) {
                        parsed[ci] = try zfold.msa.Msa.parseA3m(gpa, inline_txt, max_msa);
                        ptrs[ci] = &parsed[ci].?;
                        any_loaded = true;
                    }
                } else if (ent.msa_path) |mp| {
                    if (mp.len > 0) {
                        const data = try std.Io.Dir.cwd().readFileAlloc(io, mp, gpa, .unlimited);
                        defer gpa.free(data);
                        parsed[ci] = try zfold.msa.Msa.parseA3m(gpa, data, max_msa);
                        ptrs[ci] = &parsed[ci].?;
                        any_loaded = true;
                    }
                }
            }
        }

        // 2. CLI `--msa path[:path2...]` (fills any chain without an inline MSA, or overrides when no spec)
        if (cfg.msa_spec) |spec_str| {
            var it = std.mem.splitScalar(u8, spec_str, ':');
            var ci: usize = 0;
            while (it.next()) |raw_p| : (ci += 1) {
                if (ci >= n_chains) break;
                if (parsed[ci] != null) continue;
                const p = std.mem.trim(u8, raw_p, " \t\r\n");
                if (p.len == 0) continue;
                const data = try std.Io.Dir.cwd().readFileAlloc(io, p, gpa, .unlimited);
                defer gpa.free(data);
                parsed[ci] = try zfold.msa.Msa.parseA3m(gpa, data, max_msa);
                ptrs[ci] = &parsed[ci].?;
                any_loaded = true;
            }
        }

        return .{ .allocator = gpa, .parsed = parsed, .ptrs = ptrs, .any_loaded = any_loaded };
    }

    fn firstOrNull(self: *const LoadedMsas) ?*const zfold.msa.Msa {
        for (self.ptrs) |p| if (p != null) return p;
        return null;
    }

    fn deinit(self: *LoadedMsas) void {
        for (self.parsed) |*om| if (om.*) |*m| m.deinit();
        self.allocator.free(self.parsed);
        self.allocator.free(self.ptrs);
        self.* = undefined;
    }
};

/// Resolve a chain ID label from `JobSpec` (e.g. `"A"`, `"L"`) or letter (`"A".."Z"`) to the
/// canonical chain character used in `AtomRecord.chain_id`.
fn resolveSpecChainChar(cfg: *const Config, chain_label: []const u8) ?u8 {
    if (cfg.job_spec) |spec| {
        var idx: usize = 0;
        for ([_]zfold.input_spec.EntityKind{ .protein, .dna, .rna, .ligand_smiles, .ligand_ccd }) |k| {
            for (spec.entities) |e| {
                if (e.kind == k) {
                    if (std.mem.eql(u8, e.chain_id, chain_label)) {
                        return if (idx < 26) @as(u8, 'A') + @as(u8, @intCast(idx)) else 'Z';
                    }
                    idx += 1;
                }
            }
        }
    }
    if (chain_label.len > 0) return std.ascii.toUpper(chain_label[0]);
    return null;
}

/// Find an atom index matching `(chain_char, 1-based resseq, atom_name)` in `atoms`.
fn findAtomIndex(atoms: []const zfold.boltz2.AtomRecord, chain_char: u8, resseq: u32, atom_name: []const u8) ?u32 {
    for (atoms, 0..) |a, i| {
        if (a.chain_id == chain_char and a.resseq == resseq and std.ascii.eqlIgnoreCase(a.atomName(), atom_name)) {
            return @intCast(i);
        }
    }
    return null;
}

/// Find representative atom index (`CB` or `CA` or first heavy atom) for `(chain_char, 1-based resseq)`.
fn findResidueRepAtom(atoms: []const zfold.boltz2.AtomRecord, chain_char: u8, resseq: u32) ?u32 {
    var fallback_ca: ?u32 = null;
    var fallback_any: ?u32 = null;
    for (atoms, 0..) |a, i| {
        if (a.chain_id == chain_char and a.resseq == resseq) {
            if (std.mem.eql(u8, a.atomName(), "CB")) return @intCast(i);
            if (std.mem.eql(u8, a.atomName(), "CA")) fallback_ca = @intCast(i);
            if (fallback_any == null) fallback_any = @intCast(i);
        }
    }
    return fallback_ca orelse fallback_any;
}

/// Collect token-pair indices for all covalent bonds (`JobSpec.bonds`) and `cyclic` protein chains.
fn collectExtraTokenBonds(
    gpa: std.mem.Allocator,
    cfg: *const Config,
    atoms: []const zfold.boltz2.AtomRecord,
    atom_to_token: []const u32,
    chains: []const zfold.boltz2.ChainInput,
) ![][2]u32 {
    var pairs: std.ArrayList([2]u32) = .empty;
    errdefer pairs.deinit(gpa);

    // 1. Cyclic protein chains (either `--cyclic` or `cyclic: true` in YAML)
    for (chains, 0..) |ch, ci| {
        if (ch != .protein) continue;
        var is_cyc = cfg.cyclic;
        if (!is_cyc) {
            if (cfg.job_spec) |spec| {
                var pi: usize = 0;
                for (spec.entities) |e| {
                    if (e.kind == .protein) {
                        if (pi == ci) is_cyc = e.cyclic;
                        pi += 1;
                    }
                }
            }
        }
        if (!is_cyc or ch.protein.len < 4) continue;
        const cc: u8 = if (ci < 26) @as(u8, 'A') + @as(u8, @intCast(ci)) else 'Z';
        const first_n = findAtomIndex(atoms, cc, 1, "N") orelse continue;
        const last_c = findAtomIndex(atoms, cc, @intCast(ch.protein.len), "C") orelse continue;
        try pairs.append(gpa, .{ atom_to_token[last_c], atom_to_token[first_n] });
    }

    // 2. Explicit covalent bonds (`bondedAtomPairs` / `constraints.bond`)
    if (cfg.job_spec) |spec| {
        for (spec.bonds) |bd| {
            const c1 = resolveSpecChainChar(cfg, bd.atom1.chain_id) orelse continue;
            const c2 = resolveSpecChainChar(cfg, bd.atom2.chain_id) orelse continue;
            const a1 = findAtomIndex(atoms, c1, bd.atom1.res_idx, bd.atom1.atom_name) orelse continue;
            const a2 = findAtomIndex(atoms, c2, bd.atom2.res_idx, bd.atom2.atom_name) orelse continue;
            try pairs.append(gpa, .{ atom_to_token[a1], atom_to_token[a2] });
        }
    }

    return pairs.toOwnedSlice(gpa);
}

/// Load structural templates from `--template` and `JobSpec.templates` for AF3 `TemplateEmbedding`.
fn loadAf3Templates(
    gpa: std.mem.Allocator,
    io: std.Io,
    cfg: *const Config,
    inp: *const zfold.af3.Af3Input,
) ![]zfold.af3.TemplateHit {
    var hits: std.ArrayList(zfold.af3.TemplateHit) = .empty;
    errdefer {
        for (hits.items) |*h| h.deinit();
        hits.deinit(gpa);
    }

    // 1. CLI `--template` files
    for (cfg.template_paths) |tpath| {
        var parsed = zfold.structure_io.readStructureFile(gpa, io, tpath) catch |err|
            fail("template load ({s}): {s}", .{ tpath, @errorName(err) });
        defer parsed.deinit();
        const hit = try zfold.af3.buildTemplateHitFromParsed(gpa, inp, &parsed, null, null, &.{}, &.{});
        if (!cfg.quiet) {
            std.debug.print("[template] Loaded {s}: mapped {d}/{d} tokens to AF3 TemplateEmbedding\n", .{
                tpath, hit.n_mapped_residues, inp.n_tokens,
            });
        }
        try hits.append(gpa, hit);
    }

    // 2. Unified YAML / AF3 JSON `templates:` (file path OR inline `mmcif` from `zafdb`)
    if (cfg.job_spec) |spec| {
        for (spec.templates, 0..) |ts, ti| {
            var parsed = if (ts.mmcif_inline) |mc|
                zfold.structure_io.parseCif(gpa, mc) catch |err|
                    fail("inline template[{d}] mmCIF parse: {s}", .{ ti, @errorName(err) })
            else if (ts.path) |tp|
                zfold.structure_io.readStructureFile(gpa, io, tp) catch |err|
                    fail("template load ({s}): {s}", .{ tp, @errorName(err) })
            else
                continue;
            defer parsed.deinit();

            // Re-index target_chain_idx from spec entity order into (protein, dna, rna, ligand) chain order
            var remapped_ci: ?usize = null;
            if (ts.target_chain_idx) |raw_ei| {
                if (raw_ei < spec.entities.len) {
                    const target_cid = spec.entities[raw_ei].chain_id;
                    if (resolveSpecChainChar(cfg, target_cid)) |cc| {
                        remapped_ci = @intCast(cc - 'A');
                    }
                }
            }

            const hit = try zfold.af3.buildTemplateHitFromParsed(
                gpa,
                inp,
                &parsed,
                remapped_ci,
                ts.template_chain_id,
                ts.query_indices,
                ts.template_indices,
            );
            if (!cfg.quiet) {
                const label = ts.path orelse "<inline-mmcif>";
                std.debug.print("[template] Loaded {s}: mapped {d}/{d} tokens to AF3 TemplateEmbedding\n", .{
                    label, hit.n_mapped_residues, inp.n_tokens,
                });
            }
            try hits.append(gpa, hit);
        }
    }

    return hits.toOwnedSlice(gpa);
}

fn ensureParentDir(io: std.Io, path: []const u8) !void {
    if (std.fs.path.dirname(path)) |dir| {
        if (dir.len > 0) try std.Io.Dir.cwd().createDirPath(io, dir);
    }
}

/// Load structural templates from `--template` and `JobSpec.templates` for Boltz-2 `TemplateV2Module`.
fn loadBoltz2Templates(
    gpa: std.mem.Allocator,
    io: std.Io,
    cfg: *const Config,
    inp: *const zfold.boltz2.Boltz2Input,
) ![]zfold.boltz2.Boltz2Template {
    var hits: std.ArrayList(zfold.boltz2.Boltz2Template) = .empty;
    errdefer {
        for (hits.items) |*h| h.deinit();
        hits.deinit(gpa);
    }
    for (cfg.template_paths) |tpath| {
        var parsed = zfold.structure_io.readStructureFile(gpa, io, tpath) catch |err|
            fail("template load ({s}): {s}", .{ tpath, @errorName(err) });
        defer parsed.deinit();
        const hit = try zfold.boltz2.buildTemplateFromParsed(gpa, inp, &parsed, null, null, &.{}, &.{});
        if (!cfg.quiet) {
            std.debug.print("[template] Loaded {s}: mapped {d}/{d} tokens to Boltz-2 TemplateV2Module\n", .{
                tpath, hit.n_mapped_residues, inp.n_tokens,
            });
        }
        try hits.append(gpa, hit);
    }
    if (cfg.job_spec) |spec| {
        for (spec.templates, 0..) |ts, ti| {
            var parsed = if (ts.mmcif_inline) |mc|
                zfold.structure_io.parseCif(gpa, mc) catch |err|
                    fail("inline template[{d}] mmCIF parse: {s}", .{ ti, @errorName(err) })
            else if (ts.path) |tp|
                zfold.structure_io.readStructureFile(gpa, io, tp) catch |err|
                    fail("template load ({s}): {s}", .{ tp, @errorName(err) })
            else
                continue;
            defer parsed.deinit();
            var remapped_ci: ?usize = null;
            if (ts.target_chain_idx) |raw_ei| {
                if (raw_ei < spec.entities.len) {
                    const target_cid = spec.entities[raw_ei].chain_id;
                    if (resolveSpecChainChar(cfg, target_cid)) |cc| {
                        remapped_ci = @intCast(cc - 'A');
                    }
                }
            }
            const hit = try zfold.boltz2.buildTemplateFromParsed(
                gpa,
                inp,
                &parsed,
                remapped_ci,
                ts.template_chain_id,
                ts.query_indices,
                ts.template_indices,
            );
            if (!cfg.quiet) {
                const label = ts.path orelse "<inline-mmcif>";
                std.debug.print("[template] Loaded {s}: mapped {d}/{d} tokens to Boltz-2 TemplateV2Module\n", .{
                    label, hit.n_mapped_residues, inp.n_tokens,
                });
            }
            try hits.append(gpa, hit);
        }
    }
    return hits.toOwnedSlice(gpa);
}

/// Load structural templates from `--template` and `JobSpec.templates` for AF2 `TemplateEmbedding`.
fn loadAf2Templates(
    gpa: std.mem.Allocator,
    io: std.Io,
    cfg: *const Config,
    inp: *const zfold.af2.Af2Input,
) ![]zfold.af2.Af2Template {
    var hits: std.ArrayList(zfold.af2.Af2Template) = .empty;
    errdefer {
        for (hits.items) |*h| h.deinit();
        hits.deinit(gpa);
    }
    for (cfg.template_paths) |tpath| {
        var parsed = zfold.structure_io.readStructureFile(gpa, io, tpath) catch |err|
            fail("template load ({s}): {s}", .{ tpath, @errorName(err) });
        defer parsed.deinit();
        const hit = try zfold.af2.buildTemplateFromParsed(gpa, inp, &parsed, null);
        if (!cfg.quiet) {
            std.debug.print("[template] Loaded {s}: mapped {d}/{d} residues to AF2 TemplateEmbedding\n", .{
                tpath, hit.n_mapped, inp.L,
            });
        }
        try hits.append(gpa, hit);
    }
    if (cfg.job_spec) |spec| {
        for (spec.templates, 0..) |ts, ti| {
            var parsed = if (ts.mmcif_inline) |mc|
                zfold.structure_io.parseCif(gpa, mc) catch |err|
                    fail("inline template[{d}] mmCIF parse: {s}", .{ ti, @errorName(err) })
            else if (ts.path) |tp|
                zfold.structure_io.readStructureFile(gpa, io, tp) catch |err|
                    fail("template load ({s}): {s}", .{ tp, @errorName(err) })
            else
                continue;
            defer parsed.deinit();
            const hit = try zfold.af2.buildTemplateFromParsed(gpa, inp, &parsed, ts.template_chain_id);
            if (!cfg.quiet) {
                const label = ts.path orelse "<inline-mmcif>";
                std.debug.print("[template] Loaded {s}: mapped {d}/{d} residues to AF2 TemplateEmbedding\n", .{
                    label, hit.n_mapped, inp.L,
                });
            }
            try hits.append(gpa, hit);
        }
    }
    return hits.toOwnedSlice(gpa);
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

fn isSf2ModelName(name: []const u8) bool {
    return std.mem.eql(u8, name, "155m") or
        std.mem.eql(u8, name, "410m") or
        std.mem.eql(u8, name, "850m") or
        std.mem.eql(u8, name, "3b");
}

fn pfToAtomRecords(allocator: std.mem.Allocator, pf: *const zfold.featurize.ProteinFeatures) ![]zfold.boltz2.AtomRecord {
    const out = try allocator.alloc(zfold.boltz2.AtomRecord, pf.n_atoms);
    for (pf.atoms, out) |am, *dst| {
        var an: [4]u8 = .{ ' ', ' ', ' ', ' ' };
        const an_len = @min(am.atom_name.len, 4);
        @memcpy(an[0..an_len], am.atom_name[0..an_len]);
        var cid_buf: [8]u8 = .{ ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ' };
        @memcpy(cid_buf[0..3], &am.resname);
        dst.* = .{
            .is_het = false,
            .element = am.element,
            .atom_name = an,
            .atom_name_len = @intCast(an_len),
            .comp_id = cid_buf,
            .comp_id_len = 3,
            .chain_id = am.chain_id,
            .entity_id = 1,
            .resseq = am.resseq,
        };
    }
    return out;
}

fn joinProteinChains(allocator: std.mem.Allocator, chains: []const zfold.boltz2.ChainInput) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);
    for (chains, 0..) |ch, i| {
        if (i > 0) try buf.append(allocator, ':');
        switch (ch) {
            .protein => |seq| try buf.appendSlice(allocator, seq),
            else => return error.SimpleFold2ProteinOnly,
        }
    }
    return buf.toOwnedSlice(allocator);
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
    const home = init.environ_map.get("HOME") orelse ".";
    const sf2_cache_env = init.environ_map.get("SIMPLEFOLD2_CACHE");
    if (std.mem.eql(u8, args[1], "finetune")) {
        try zfold.finetune.runCli(arena, gpa, io, args[2..], home, sf2_cache_env);
        return;
    }
    var cfg = try parseArgs(arena, args);
    try applyJobSpec(arena, io, &cfg);

    const wcache_dir_env = init.environ_map.get("ZFOLD_WEIGHT_CACHE_DIR");
    const no_wcache_env = init.environ_map.get("ZFOLD_NO_WEIGHT_CACHE") != null;

    if (cfg.list_cache) {
        try runListCache(arena, io, &cfg, home, sf2_cache_env, wcache_dir_env);
        return;
    }
    if (cfg.clear_cache) {
        try runClearCache(arena, io, &cfg, home, sf2_cache_env, wcache_dir_env);
        return;
    }
    if (cfg.setup_weights) {
        try runSetupWeights(arena, io, &cfg, home, sf2_cache_env);
        return;
    }

    var eng = zfold.gpu.Engine.initWithOptions(cfg.device_mode, cfg.threads) catch |err| fail("Compute engine init: {s}", .{@errorName(err)});
    defer eng.deinit();
    eng.quant_mode = cfg.quant_mode;
    eng.bf16_mode = cfg.bf16;
    eng.disable_mpp = cfg.no_mpp;
    eng.disable_fp8 = cfg.no_fp8;
    eng.disable_weight_cache = cfg.no_weight_cache;
    eng.rebuild_weight_cache = cfg.rebuild_weight_cache;
    eng.weight_cache_dir = cfg.weight_cache_dir;

    if (cfg.doctor) {
        try runDoctor(arena, io, &eng, &cfg, home, sf2_cache_env, wcache_dir_env, no_wcache_env);
        return;
    }
    if (cfg.warm_cache) {
        try runWarmCache(arena, gpa, io, &eng, &cfg, home, sf2_cache_env, no_wcache_env);
        return;
    }
    if (cfg.serve_stdio or cfg.serve_http != null) {
        try runServeMode(arena, gpa, io, &eng, &cfg, home, sf2_cache_env);
        return;
    }
    if (cfg.bench_kernels) {
        try eng.benchKernels();
        return;
    }

    if (!cfg.quiet) {
        const q_label: []const u8 = switch (cfg.quant_mode) {
            .q8 => "q8",
            .q4 => "q4",
            .none => if (cfg.bf16) "bf16" else "fp32",
        };
        if (eng.use_cpu) {
            std.debug.print("zfold {s} on {s} (weights={s})\n", .{
                build_options.version,
                eng.dev.name(),
                q_label,
            });
        } else {
            std.debug.print("zfold {s} on {s} ({d:.1} GiB working set, weights={s})\n", .{
                build_options.version,
                eng.dev.name(),
                @as(f64, @floatFromInt(eng.dev.working_set)) / (1024.0 * 1024.0 * 1024.0),
                q_label,
            });
        }
    }
    defer {
        if (!cfg.quiet and eng.weight_bytes > 0) {
            std.debug.print("      {s} linear weights allocated: {d:.1} MiB\n", .{
                if (eng.use_cpu) "CPU" else "GPU",
                @as(f64, @floatFromInt(eng.weight_bytes)) / (1024.0 * 1024.0),
            });
        }
    }

    const t_start = std.Io.Clock.awake.now(io);
    if (cfg.embed_batch != null) {
        try runEmbedBatch(arena, gpa, io, &eng, &cfg, home, sf2_cache_env, t_start);
        return;
    }
    if (cfg.screen != null) {
        try runScreen(arena, gpa, io, &eng, &cfg, home, t_start);
        return;
    }
    if (cfg.input_structure != null) {
        if (!cfg.affinity) fail("--input-structure currently requires --affinity (for structure completion use --inpaint)", .{});
        try runDirectAffinity(arena, gpa, io, &eng, &cfg, home, t_start);
        return;
    }
    if (cfg.symmetry != null or cfg.sym_lattice != null) {
        try runShellFold(arena, gpa, io, &eng, &cfg, home, t_start);
        return;
    }
    if (std.mem.indexOfScalar(u8, cfg.model, ',') != null) {
        try runMultiModelEnsemble(arena, gpa, io, &eng, &cfg, home, sf2_cache_env, t_start);
        return;
    }
    try dispatchSingleModel(arena, gpa, io, &eng, &cfg, home, sf2_cache_env, t_start);
}

fn dispatchSingleModel(
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    eng: *zfold.gpu.Engine,
    cfg: *const Config,
    home: []const u8,
    sf2_cache_env: ?[]const u8,
    t_start: std.Io.Timestamp,
) !void {
    if (std.mem.eql(u8, cfg.model, "boltz2")) {
        try runBoltz2(arena, gpa, io, eng, cfg, home, t_start);
        return;
    }
    if (std.mem.eql(u8, cfg.model, "bioemu2")) {
        try runBioEmu2(arena, gpa, io, eng, cfg, home, t_start);
        return;
    }
    if (std.mem.eql(u8, cfg.model, "af2") or std.mem.eql(u8, cfg.model, "af2-multimer") or std.mem.eql(u8, cfg.model, "openfold") or std.mem.eql(u8, cfg.model, "of")) {
        try runAf2(arena, gpa, io, eng, cfg, home, t_start);
        return;
    }
    if (std.mem.eql(u8, cfg.model, "af3")) {
        try runAf3(arena, gpa, io, eng, cfg, home, t_start);
        return;
    }
    if (std.mem.eql(u8, cfg.model, "esmfold2") or std.mem.eql(u8, cfg.model, "ef2")) {
        try runEsmfold2(arena, gpa, io, eng, cfg, home, t_start);
        return;
    }
    if (std.mem.eql(u8, cfg.model, "protenix2") or std.mem.eql(u8, cfg.model, "px2")) {
        try runProtenix2(arena, gpa, io, eng, cfg, home, t_start);
        return;
    }
    if (std.mem.eql(u8, cfg.model, "chai1")) {
        try runChai1(arena, gpa, io, eng, cfg, home, t_start);
        return;
    }
    if (std.mem.eql(u8, cfg.model, "esmc") or std.mem.eql(u8, cfg.model, "esm2") or std.mem.eql(u8, cfg.model, "e1")) {
        try runStandalonePlm(arena, gpa, io, eng, cfg, home, sf2_cache_env, t_start);
        return;
    }
    try runSimpleFold2(arena, gpa, io, eng, cfg, home, sf2_cache_env, t_start);
}

fn runSimpleFold2(
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    eng: *zfold.gpu.Engine,
    cfg: *const Config,
    home: []const u8,
    sf2_cache_env: ?[]const u8,
    t_start: std.Io.Timestamp,
) !void {
    if (cfg.dna != null or cfg.rna != null or cfg.smiles_list.len > 0 or cfg.ccd_list.len > 0 or cfg.affinity) {
        fail("--dna, --rna, --smiles, --ccd, and --affinity are supported with --model af3, boltz2, protenix2, chai1, esmfold2, or bioemu2", .{});
    }

    const seq_spec: []const u8 = if (cfg.sequence) |s|
        s
    else if (cfg.fasta) |fp|
        try readFasta(arena, io, fp)
    else
        fail("SimpleFold2 requires --sequence or --fasta", .{});

    const cache_root = cfg.cache_dir orelse (sf2_cache_env orelse try std.fs.path.join(arena, &.{ home, ".cache", "simplefold2" }));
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
            var m_e1 = zfold.e1.Model.load(gpa, eng, e1_dir) catch |err| fail("E1 load ({s}): {s}", .{ e1_dir, @errorName(err) });
            defer m_e1.deinit();
            const t1 = std.Io.Clock.awake.now(io);
            const e1_tag = eng.lastWeightCacheTag();
            e1_raw = try m_e1.embedProtein(gpa, eng, &pf, msa_const_views);
            const t2 = std.Io.Clock.awake.now(io);
            if (!cfg.quiet) std.debug.print("      E1-600M done (load {d:.0} ms{s}, infer {d:.0} ms)\n", .{ elapsedMs(t0, t1), e1_tag, elapsedMs(t1, t2) });
        }
        // ESMC-6B
        {
            const t0 = std.Io.Clock.awake.now(io);
            if (!cfg.quiet) std.debug.print("[2/{d}] Loading & running ESMC-6B ({s}, bf16={any})...\n", .{ total_phases, esmc_dir, cfg.bf16 });
            var m_esmc = zfold.esmc.Model.load(gpa, eng, esmc_dir, cfg.bf16) catch |err| fail("ESMC load ({s}): {s}", .{ esmc_dir, @errorName(err) });
            defer m_esmc.deinit();
            const t1 = std.Io.Clock.awake.now(io);
            const esmc_tag = eng.lastWeightCacheTag();
            esmc_raw = try m_esmc.embedProtein(gpa, eng, &pf);
            const t2 = std.Io.Clock.awake.now(io);
            if (!cfg.quiet) std.debug.print("      ESMC-6B done (load {d:.0} ms{s}, infer {d:.0} ms)\n", .{ elapsedMs(t0, t1), esmc_tag, elapsedMs(t1, t2) });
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

    if (cfg.save_emb != null or cfg.embed_only) {
        const emb_path = try resolveEmbOutPath(arena, cfg);
        const L_u: usize = pf.n_tokens;
        const e1_last = try gpa.alloc(f32, L_u * zfold.e1.hidden_size);
        defer gpa.free(e1_last);
        const esmc_last = try gpa.alloc(f32, L_u * zfold.esmc.d_model);
        defer gpa.free(esmc_last);
        for (0..L_u) |pos| {
            @memcpy(e1_last[pos * zfold.e1.hidden_size ..][0..zfold.e1.hidden_size], e1_raw[(pos * zfold.e1.out_layers + (zfold.e1.out_layers - 1)) * zfold.e1.hidden_size ..][0..zfold.e1.hidden_size]);
            @memcpy(esmc_last[pos * zfold.esmc.d_model ..][0..zfold.esmc.d_model], esmc_raw[(pos * zfold.esmc.out_layers + (zfold.esmc.out_layers - 1)) * zfold.esmc.d_model ..][0..zfold.esmc.d_model]);
        }
        try zfold.embeddings.saveTrunkFile(
            gpa,
            io,
            emb_path,
            cfg.model,
            pf.n_tokens,
            pf.chains.len,
            cfg.emb_dtype,
            false,
            .{ .data = e1_last, .dim = zfold.e1.hidden_size },
            .{ .data = esmc_last, .dim = zfold.esmc.d_model },
            null,
            null,
        );
        if (!cfg.quiet) std.debug.print("[emb] Saved SimpleFold2 PLM embeddings (e1 + esmc + s_pooled) -> {s} ({s})\n", .{ emb_path, @tagName(cfg.emb_dtype) });
        if (cfg.embed_only) return;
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

    // Optional PATCHR++ (--inpaint) and/or RGI (--restraints) guidance for SimpleFold2!
    var sf2_atoms: []zfold.boltz2.AtomRecord = &.{};
    defer if (sf2_atoms.len > 0) gpa.free(sf2_atoms);
    var sf2_chains: []zfold.boltz2.ChainInput = &.{};
    defer if (sf2_chains.len > 0) gpa.free(sf2_chains);
    var sf2_guidance: LoadedGuidance = .{};
    defer sf2_guidance.deinit();

    if (cfg.inpaint != null or cfg.restraints != null or cfg.cyclic or (cfg.job_spec != null and (cfg.job_spec.?.bonds.len > 0 or cfg.job_spec.?.contacts.len > 0 or cfg.job_spec.?.pockets.len > 0))) {
        sf2_atoms = try pfToAtomRecords(gpa, &pf);
        sf2_chains = try gpa.alloc(zfold.boltz2.ChainInput, pf.chains.len);
        for (pf.chains, sf2_chains) |ch, *dst| {
            dst.* = .{ .protein = ch.sequence };
        }
        sf2_guidance = try LoadedGuidance.load(gpa, io, cfg, sf2_atoms, sf2_chains);
    }

    // Phase 3: SimpleFold2 flow-matching denoiser & sampler (K samples, reusing encoding_latent!)
    const K: usize = cfg.num_samples;
    const samples = blk: {
        const t0 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet) std.debug.print("[3/{d}] Loading & sampling SimpleFold2-{s} ({s}, {d} sample(s) x {d} steps, seed={d})...\n", .{
            total_phases, cfg.model, sf2_dir, K, cfg.steps, cfg.seed,
        });
        var m_sf2 = zfold.sf2.Model.loadWithLora(gpa, eng, sf2_dir, cfg.bf16, cfg.lora_path) catch |err| fail("SimpleFold2 load ({s}): {s}", .{ sf2_dir, @errorName(err) });
        defer m_sf2.deinit();
        const t1 = std.Io.Clock.awake.now(io);
        const sf2_tag = eng.lastWeightCacheTag();
        const list = try m_sf2.sampleMany(gpa, eng, &pf, e1_raw, esmc_raw, K, .{
            .num_steps = cfg.steps,
            .seed = cfg.seed,
            .external_noise = ext_noise,
            .dump_step0_vel = vel0_dump,
            .guidance = sf2_guidance.asGuidance(),
            .quiet = cfg.quiet,
        });
        const t2 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet) std.debug.print("      SimpleFold2 done (load {d:.0} ms{s}, sample {d:.0} ms)\n", .{ elapsedMs(t0, t1), sf2_tag, elapsedMs(t1, t2) });
        break :blk list;
    };
    defer {
        for (samples) |s| gpa.free(s);
        gpa.free(samples);
    }

    if (sf2_guidance.inpaint_plan != null) {
        for (samples) |s| {
            try sf2_guidance.relaxIfNeeded(gpa, cfg, sf2_atoms, s);
        }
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
            var conf_trunk = zfold.sf2.Model.load(gpa, eng, conf_dir, cfg.bf16) catch |err|
                fail("Confidence trunk load ({s}): {s}", .{ conf_dir, @errorName(err) });
            defer conf_trunk.deinit();
            const const_coords = try gpa.alloc([]const f32, K);
            defer gpa.free(const_coords);
            for (samples, const_coords) |s, *d| d.* = s;
            break :blk try conf_trunk.forwardConfidenceLatents(gpa, eng, &pf, e1_raw, esmc_raw, const_coords);
        };
        defer latents.deinit();

        // 4b. Load ConfidenceHead (confidence.safetensors) and score every sample
        const head_path = try std.fs.path.join(arena, &.{ conf_dir, "confidence.safetensors" });
        var head = zfold.confidence.ConfidenceHead.load(gpa, eng, head_path) catch |err|
            fail("Confidence head load ({s}): {s}", .{ head_path, @errorName(err) });
        defer head.deinit();

        const sc = try gpa.alloc(zfold.confidence.ConfidenceMetrics, K);
        scores = sc;
        for (0..K) |si| {
            sc[si] = try head.score(gpa, eng, &pf, latents.s_trunk, latents.flow_latents[si], samples[si]);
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
                    std.debug.print("        rank {d} (seed={d}): score={d:.4} pLDDT={d:.1} pTM={d:.4} ipTM={d:.4} ipSAE={d:.4} pDockQ2={d:.4} LIS={d:.4} gPDE={d:.2} clash={any}\n", .{
                        rank + 1, cfg.seed +% si, m.ranking_score, m.mean_plddt, m.ptm, m.iptm, m.ipsae, m.pdockq2, m.lis, m.gpde, m.has_clash,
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
                    "    {{\"rank\": {d}, \"seed\": {d}, \"path\": \"{s}\", \"ranking_score\": {d:.5}, \"mean_plddt\": {d:.2}, \"ptm\": {d:.5}, \"iptm\": {d:.5}, \"ipsae\": {d:.5}, \"pdockq\": {d:.5}, \"pdockq2\": {d:.5}, \"lis\": {d:.5}, \"gpde\": {d:.3}, \"has_clash\": {any}}}{s}\n",
                    .{ rank + 1, cfg.seed +% si, spath, m.ranking_score, m.mean_plddt, m.ptm, m.iptm, m.ipsae, m.pdockq, m.pdockq2, m.lis, m.gpde, m.has_clash, comma },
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

fn printPoseBustersReport(
    gpa: std.mem.Allocator,
    chains: []const zfold.boltz2.ChainInput,
    atoms: []const zfold.boltz2.AtomRecord,
    coords: []const f32,
    quiet: bool,
) !?zfold.posebusters.PoseBustersResult {
    var first_pb: ?zfold.posebusters.PoseBustersResult = null;
    for (chains, 0..) |ch, ci| {
        if (ch == .ligand) {
            const pb = try zfold.posebusters.evaluateComplex(gpa, atoms, coords, ch.ligand, ci);
            if (first_pb == null) first_pb = pb;
            if (!quiet) {
                std.debug.print("[posebusters] {s}: PB-valid={any} ({d}/{d}) | bonds={any} angles={any} int_clash={any} arom={any}({d:.3}A) chiral={any} prot_clash={any}(min={d:.2}A) vol_ov={d:.2}%\n", .{
                    ch.ligand.comp_id,
                    pb.isPbValid(),
                    pb.passedCount(),
                    zfold.posebusters.PoseBustersResult.total_checks,
                    pb.bond_lengths_ok,
                    pb.bond_angles_ok,
                    pb.no_internal_clash,
                    pb.aromatic_flatness_ok,
                    pb.max_aromatic_dev,
                    pb.chirality_ok,
                    pb.no_protein_clash,
                    pb.min_protein_dist,
                    pb.volume_overlap * 100.0,
                });
            }
        }
    }
    return first_pb;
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

        // Inject programmatic RGI restraints from `--cyclic` and unified YAML/AF3 JSON (`cyclic`, `bonds`, `contacts`, `pockets`)
        var added_prog: usize = 0;
        const ensureRgi = struct {
            fn get(opt: *?zfold.rgi.RestraintEngine, alloc: std.mem.Allocator) *zfold.rgi.RestraintEngine {
                if (opt.* == null) opt.* = zfold.rgi.RestraintEngine.init(alloc);
                return &(opt.*.?);
            }
        }.get;

        // 1. Cyclic head-to-tail peptide bonds
        for (chains, 0..) |ch, ci| {
            if (ch != .protein or ch.protein.len < 4) continue;
            var is_cyc = cfg.cyclic;
            if (!is_cyc) {
                if (cfg.job_spec) |spec| {
                    var pi: usize = 0;
                    for (spec.entities) |e| {
                        if (e.kind == .protein) {
                            if (pi == ci) is_cyc = e.cyclic;
                            pi += 1;
                        }
                    }
                }
            }
            if (!is_cyc) continue;
            const cc: u8 = if (ci < 26) @as(u8, 'A') + @as(u8, @intCast(ci)) else 'Z';
            const last_r: u32 = @intCast(ch.protein.len);
            const first_n = findAtomIndex(atoms, cc, 1, "N");
            const first_ca = findAtomIndex(atoms, cc, 1, "CA");
            const last_c = findAtomIndex(atoms, cc, last_r, "C");
            const last_ca = findAtomIndex(atoms, cc, last_r, "CA");
            if (first_n != null and last_c != null) {
                const eng_r = ensureRgi(&out.rgi_eng, gpa);
                const g1 = [_]u32{last_c.?};
                const g2 = [_]u32{first_n.?};
                try eng_r.addDistanceRestraint(&g1, &g2, .harmonic, 1.33, 0.0, 12.0, std.math.inf(f64), 0.0);
                added_prog += 1;
                if (first_ca != null and last_ca != null) {
                    const gca1 = [_]u32{last_ca.?};
                    const gca2 = [_]u32{first_ca.?};
                    try eng_r.addDistanceRestraint(&gca1, &gca2, .harmonic, 3.80, 0.0, 6.0, std.math.inf(f64), 0.0);
                    try eng_r.addDistanceRestraint(&g1, &gca2, .harmonic, 2.43, 0.0, 6.0, std.math.inf(f64), 0.0);
                    try eng_r.addDistanceRestraint(&gca1, &g2, .harmonic, 2.43, 0.0, 6.0, std.math.inf(f64), 0.0);
                }
            }
        }

        // 2. Explicit covalent bonds, contacts, and pockets (from JobSpec AND CLI `--pocket`/`--contact`)
        if (cfg.job_spec) |spec| {
            for (spec.bonds) |bd| {
                const c1 = resolveSpecChainChar(cfg, bd.atom1.chain_id) orelse continue;
                const c2 = resolveSpecChainChar(cfg, bd.atom2.chain_id) orelse continue;
                const a1 = findAtomIndex(atoms, c1, bd.atom1.res_idx, bd.atom1.atom_name) orelse continue;
                const a2 = findAtomIndex(atoms, c2, bd.atom2.res_idx, bd.atom2.atom_name) orelse continue;
                const d_target = bd.distance orelse zfold.input_spec.inferCovalentBondDistance(
                    atoms[a1].element,
                    atoms[a1].atomName(),
                    atoms[a2].element,
                    atoms[a2].atomName(),
                );
                const eng_r = ensureRgi(&out.rgi_eng, gpa);
                const g1 = [_]u32{a1};
                const g2 = [_]u32{a2};
                try eng_r.addDistanceRestraint(&g1, &g2, .harmonic, d_target, 0.0, 12.0, std.math.inf(f64), 0.0);
                added_prog += 1;
            }
        }
        // Apply RGI pocket/contact steering across all non-Boltz2 models, and on Boltz-2 when --pocket-force is set
        const is_boltz2_model = std.mem.eql(u8, cfg.model, "boltz2");
        if (!is_boltz2_model or cfg.pocket_force) {
            var pc_arena = std.heap.ArenaAllocator.init(gpa);
            defer pc_arena.deinit();
            const pc = try collectAllPocketsAndContacts(pc_arena.allocator(), cfg, chains);
            for (pc.contacts) |ct| {
                const c1 = resolveSpecChainChar(cfg, ct.chain1) orelse continue;
                const c2 = resolveSpecChainChar(cfg, ct.chain2) orelse continue;
                const a1 = findResidueRepAtom(atoms, c1, ct.res1) orelse continue;
                const a2 = findResidueRepAtom(atoms, c2, ct.res2) orelse continue;
                const eng_r = ensureRgi(&out.rgi_eng, gpa);
                const g1 = [_]u32{a1};
                const g2 = [_]u32{a2};
                try eng_r.addDistanceRestraint(&g1, &g2, .upper, ct.max_distance, 0.0, 5.0, std.math.inf(f64), 0.0);
                added_prog += 1;
            }
            for (pc.pockets) |pk| {
                const bc = resolveSpecChainChar(cfg, pk.binder_chain) orelse continue;
                var binder_atoms: std.ArrayList(u32) = .empty;
                defer binder_atoms.deinit(gpa);
                for (atoms, 0..) |a, ai| {
                    if (a.chain_id == bc) try binder_atoms.append(gpa, @intCast(ai));
                }
                if (binder_atoms.items.len == 0) continue;
                const eng_r = ensureRgi(&out.rgi_eng, gpa);
                for (pk.pocket_chains, pk.pocket_res) |pc_lbl, pr| {
                    const pc_c = resolveSpecChainChar(cfg, pc_lbl) orelse continue;
                    const pa = findResidueRepAtom(atoms, pc_c, pr) orelse continue;
                    const gp = [_]u32{pa};
                    try eng_r.addDistanceRestraint(binder_atoms.items, &gp, .upper, pk.max_distance, 0.0, 5.0, std.math.inf(f64), 0.0);
                    added_prog += 1;
                }
            }
        }

        if (added_prog > 0) {
            try out.rgi_eng.?.finalizeSetup(atoms.len);
            if (!cfg.quiet) {
                std.debug.print("[constraints] Activated {d} geometric restraint(s) (cyclic/bonds/contacts/pockets; {d} active atoms)\n", .{
                    added_prog, out.rgi_eng.?.active_atoms.len,
                });
            }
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

    // Optional per-chain A3M MSA (CLI --msa or inline AF3 JSON / YAML)
    const max_msa: u32 = if (cfg.n_msa_set) cfg.n_msa else 1024;
    var loaded_msas = try LoadedMsas.load(gpa, io, cfg, chain_inputs.items.len, max_msa);
    defer loaded_msas.deinit();

    // Optional oracle ref_pos override
    var ref_pos_ov: ?[]f32 = null;
    defer if (ref_pos_ov) |r| gpa.free(r);
    if (cfg.boltz2_oracle orelse cfg.boltz2_aff_oracle) |odir| {
        const rp_path = try std.fs.path.join(arena, &.{ odir, "ref_pos.bin" });
        ref_pos_ov = readF32File(gpa, io, rp_path) catch null;
    }

    var inp = zfold.boltz2.Boltz2Input.buildComplexMultiMsa(
        gpa,
        eng,
        chain_inputs.items,
        if (loaded_msas.any_loaded) loaded_msas.ptrs else null,
        max_msa,
        ref_pos_ov,
    ) catch |err| fail("Boltz-2 featurize: {s}", .{@errorName(err)});
    defer inp.deinit();

    // Inject covalent / cyclic token bonds into Boltz-2 Pairformer inputs (type=6 covalent)
    const extra_b2_bonds = try collectExtraTokenBonds(gpa, cfg, inp.atoms, inp.atom_to_token, chain_inputs.items);
    defer gpa.free(extra_b2_bonds);
    if (extra_b2_bonds.len > 0) {
        inp.addTokenBonds(extra_b2_bonds, 6);
    }

    // Native Boltz-2 `cyclic_period` / `cyclic_conditioning_init`
    {
        var cyc_chains: std.ArrayList(u32) = .empty;
        defer cyc_chains.deinit(gpa);
        for (chain_inputs.items, 0..) |ch_in, ci| {
            if (ch_in != .protein) continue;
            var is_cyc = cfg.cyclic;
            if (!is_cyc) {
                if (cfg.job_spec) |spec| {
                    var pi: usize = 0;
                    for (spec.entities) |e| {
                        if (e.kind == .protein) {
                            if (pi == ci) is_cyc = e.cyclic;
                            pi += 1;
                        }
                    }
                }
            }
            if (is_cyc) try cyc_chains.append(gpa, @intCast(ci));
        }
        if (cyc_chains.items.len > 0) {
            try inp.setCyclicChains(cyc_chains.items);
        }
    }

    // Load structural templates for Boltz-2 TemplateV2Module
    const b2_templates = try loadBoltz2Templates(gpa, io, cfg, &inp);
    defer {
        for (b2_templates) |*th| th.deinit();
        gpa.free(b2_templates);
    }

    // Native Boltz-2 ContactConditioning (`--pocket`, `--contact`, or YAML `constraints:`)
    try applyBoltz2ContactConditioning(arena, gpa, cfg, &inp, chain_inputs.items);

    if (!cfg.quiet) {
        std.debug.print("Target: {d} chain(s), {d} tokens, {d} heavy atoms ({d} ligand(s))\n", .{
            inp.n_chains, inp.n_tokens, inp.n_atoms_real, ligands.items.len,
        });
        if (loaded_msas.any_loaded) {
            std.debug.print("Loaded Boltz-2 MSA: {d} rows (cap {d})\n", .{ inp.n_msa, max_msa });
        }
    }

    const t0 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) std.debug.print("[1/4] Loading Boltz-2 ({s}, bf16={any})...\n", .{ st_path, cfg.bf16 });
    var store = zfold.safetensors.Store.open(gpa, st_path) catch |err| fail("Boltz-2 open ({s}): {s}", .{ st_path, @errorName(err) });
    defer store.deinit();
    var model = zfold.boltz2.Boltz2.load(gpa, eng, &store, cfg.bf16) catch |err| fail("Boltz-2 load: {s}", .{@errorName(err)});
    defer model.deinit();
    const t1 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) std.debug.print("      Boltz-2 loaded in {d:.0} ms{s}\n", .{ elapsedMs(t0, t1), eng.lastWeightCacheTag() });

    var trunk = blk: {
        if (cfg.load_emb) |epath| {
            var est = zfold.safetensors.Store.open(gpa, epath) catch |err| fail("--load-emb open ({s}): {s}", .{ epath, @errorName(err) });
            defer est.deinit();
            const T_u: usize = inp.n_tokens;
            const s_in_b = try zfold.embeddings.loadTensorToGpu(&est, eng, "s_inputs", T_u * zfold.boltz2.token_s);
            errdefer s_in_b.deinit();
            const s_tr_b = try zfold.embeddings.loadTensorToGpu(&est, eng, "s_trunk", T_u * zfold.boltz2.token_s);
            errdefer s_tr_b.deinit();
            const z_tr_b = try zfold.embeddings.loadTensorToGpu(&est, eng, "z_trunk", T_u * T_u * zfold.boltz2.token_z);
            errdefer z_tr_b.deinit();
            const rpe_b = zfold.embeddings.loadTensorToGpu(&est, eng, "rel_pos_enc", T_u * T_u * zfold.boltz2.token_z) catch blk2: {
                const b = try eng.allocF32(T_u * T_u * zfold.boltz2.token_z);
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                eng.linear(&enc, inp.rel_pos_feats_buf, model.rel_pos_lin, b, inp.n_tokens * inp.n_tokens);
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
                break :blk2 b;
            };
            errdefer rpe_b.deinit();
            const s_init_dummy = try eng.allocF32(1);
            const z_init_dummy = try eng.allocF32(1);
            const pdist_dummy = try eng.allocF32(1);
            if (!cfg.quiet) std.debug.print("[2/4] Loaded cached Boltz-2 Trunk embeddings from {s} (skipped 64-block Pairformer!)\n", .{epath});
            break :blk zfold.boltz2.Boltz2.TrunkOutput{
                .s_inputs = s_in_b,
                .s_init = s_init_dummy,
                .z_init = z_init_dummy,
                .rel_pos_enc = rpe_b,
                .s_trunk = s_tr_b,
                .z_trunk = z_tr_b,
                .pdistogram = pdist_dummy,
            };
        } else {
            if (!cfg.quiet) std.debug.print("[2/4] Running Boltz-2 trunk ({d} recycles, S={d} MSA rows, L={d} tokens, {d} template(s))...\n", .{ cfg.recycles, inp.n_msa, inp.n_tokens, b2_templates.len });
            break :blk try model.runTrunkWithTemplates(eng, &inp, cfg.recycles, b2_templates);
        }
    };
    defer trunk.deinit();
    const t2 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet and cfg.load_emb == null) std.debug.print("      Trunk done in {d:.0} ms\n", .{elapsedMs(t1, t2)});

    if (cfg.save_emb != null or cfg.embed_only) {
        const emb_path = try resolveEmbOutPath(arena, cfg);
        const T_u: usize = inp.n_tokens;
        const st_dt = cfg.emb_dtype.toStDType();
        const pooled = try zfold.embeddings.meanPool(gpa, trunk.s_trunk.slice(f32)[0 .. T_u * zfold.boltz2.token_s], T_u, zfold.boltz2.token_s);
        defer gpa.free(pooled);
        var entries: std.ArrayList(zfold.safetensors.WriteEntry) = .empty;
        defer entries.deinit(gpa);
        const s_sh = [_]usize{ T_u, zfold.boltz2.token_s };
        const p_sh = [_]usize{zfold.boltz2.token_s};
        const z_sh = [_]usize{ T_u, T_u, zfold.boltz2.token_z };
        try entries.append(gpa, .{ .name = "s_inputs", .dtype = st_dt, .shape = &s_sh, .f32_data = trunk.s_inputs.slice(f32)[0 .. T_u * zfold.boltz2.token_s] });
        try entries.append(gpa, .{ .name = "s_trunk", .dtype = st_dt, .shape = &s_sh, .f32_data = trunk.s_trunk.slice(f32)[0 .. T_u * zfold.boltz2.token_s] });
        try entries.append(gpa, .{ .name = "s_pooled", .dtype = .f32, .shape = &p_sh, .f32_data = pooled });
        if (!cfg.no_pair_emb) {
            try entries.append(gpa, .{ .name = "z_trunk", .dtype = st_dt, .shape = &z_sh, .f32_data = trunk.z_trunk.slice(f32)[0 .. T_u * T_u * zfold.boltz2.token_z] });
            try entries.append(gpa, .{ .name = "rel_pos_enc", .dtype = st_dt, .shape = &z_sh, .f32_data = trunk.rel_pos_enc.slice(f32)[0 .. T_u * T_u * zfold.boltz2.token_z] });
        }
        var t_buf: [32]u8 = undefined;
        try zfold.safetensors.writeFile(gpa, io, emb_path, entries.items, &.{
            .{ .key = "format", .val = "zfold_embeddings_v1" },
            .{ .key = "model", .val = "boltz2" },
            .{ .key = "n_tokens", .val = try std.fmt.bufPrint(&t_buf, "{d}", .{inp.n_tokens}) },
        });
        if (!cfg.quiet) std.debug.print("[emb] Saved Boltz-2 embeddings -> {s} ({s}, pair={any}) in {d:.2} s total.\n", .{
            emb_path, @tagName(cfg.emb_dtype), !cfg.no_pair_emb, elapsedMs(t_start, std.Io.Clock.awake.now(io)) / 1000.0,
        });
        if (cfg.embed_only) return;
    }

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
                    if (m.ipsae > 0.0) {
                        std.debug.print("        rank {d} (seed={d}): score={d:.4} pLDDT={d:.2} pTM={d:.4} ipTM={d:.4} lig_ipTM={d:.4} ipSAE={d:.4} pDockQ2={d:.4} LIS={d:.4} gPDE={d:.3}\n", .{
                            rank + 1, cfg.seed +% si, m.ranking_score, m.mean_plddt, m.ptm, m.iptm, m.ligand_iptm, m.ipsae, m.pdockq2, m.lis, m.gpde,
                        });
                    } else {
                        std.debug.print("        rank {d} (seed={d}): score={d:.4} pLDDT={d:.2} pTM={d:.4} ipTM={d:.4} lig_ipTM={d:.4} gPDE={d:.3}\n", .{
                            rank + 1, cfg.seed +% si, m.ranking_score, m.mean_plddt, m.ptm, m.iptm, m.ligand_iptm, m.gpde,
                        });
                    }
                } else {
                    std.debug.print("        rank {d} (seed={d}): score={d:.4} pLDDT={d:.2} pTM={d:.4} ipTM={d:.4} ipSAE={d:.4} pDockQ2={d:.4} LIS={d:.4} gPDE={d:.3}\n", .{
                        rank + 1, cfg.seed +% si, m.ranking_score, m.mean_plddt, m.ptm, m.iptm, m.ipsae, m.pdockq2, m.lis, m.gpde,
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
    if (ligands.items.len > 0) {
        _ = try printPoseBustersReport(gpa, chain_inputs.items, inp.atoms, samples[best][0..nr3], cfg.quiet);
    }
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
            loaded_msas.firstOrNull(),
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
                "    {{\"rank\": {d}, \"seed\": {d}, \"path\": \"{s}\", \"ranking_score\": {d:.5}, \"mean_plddt\": {d:.2}, \"ptm\": {d:.5}, \"iptm\": {d:.5}, \"ipsae\": {d:.5}, \"pdockq2\": {d:.5}, \"lis\": {d:.5}, \"ligand_iptm\": {d:.5}, \"gpde\": {d:.3}}}{s}\n",
                .{ rank + 1, cfg.seed +% si, spath, m.ranking_score, m.mean_plddt, m.ptm, m.iptm, m.ipsae, m.pdockq2, m.lis, m.ligand_iptm, m.gpde, comma },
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

    const max_msa: u32 = if (cfg.n_msa_set) cfg.n_msa else 1024;
    var loaded_msas = try LoadedMsas.load(gpa, io, cfg, chain_inputs.items.len, max_msa);
    defer loaded_msas.deinit();

    var ref_pos_ov: ?[]f32 = null;
    defer if (ref_pos_ov) |r| gpa.free(r);
    if (cfg.bioemu2_oracle) |odir| {
        const rp_path = try std.fs.path.join(arena, &.{ odir, "ref_pos.bin" });
        ref_pos_ov = readF32File(gpa, io, rp_path) catch null;
    }

    var inp = zfold.boltz2.Boltz2Input.buildComplexMultiMsa(
        gpa,
        eng,
        chain_inputs.items,
        if (loaded_msas.any_loaded) loaded_msas.ptrs else null,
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
        if (!cfg.quiet) std.debug.print("      BioEmu2 loaded in {d:.0} ms{s}\n", .{ elapsedMs(t0, t1), eng.lastWeightCacheTag() });

        if (!cfg.quiet) std.debug.print("[2/3] Running BioEmu2 PairMixer trunk ({d} passes, S={d} MSA rows, L={d} tokens)...\n", .{ cfg.recycles + 1, inp.n_msa, inp.n_tokens });
        var trunk = try model.runTrunk(eng, &inp, cfg.bioemu2_mode, cfg.recycles);
        defer trunk.deinit();
        const t2 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet) std.debug.print("      Trunk done in {d:.0} ms\n", .{elapsedMs(t1, t2)});

        if (cfg.save_emb != null or cfg.embed_only) {
            const emb_path = try resolveEmbOutPath(arena, cfg);
            try zfold.embeddings.saveTrunkFile(
                gpa,
                io,
                emb_path,
                "bioemu2",
                inp.n_tokens,
                inp.n_chains,
                cfg.emb_dtype,
                !cfg.no_pair_emb,
                .{ .data = trunk.s_inputs.slice(f32), .dim = zfold.bioemu2.s_input_dim },
                .{ .data = trunk.s_trunk.slice(f32), .dim = zfold.bioemu2.token_s },
                .{ .data = trunk.z_trunk.slice(f32), .dim = zfold.bioemu2.token_z },
                null,
            );
            if (!cfg.quiet) std.debug.print("[emb] Saved BioEmu2 embeddings -> {s} ({s}, pair={any}) in {d:.2} s total.\n", .{
                emb_path, @tagName(cfg.emb_dtype), !cfg.no_pair_emb, elapsedMs(t_start, std.Io.Clock.awake.now(io)) / 1000.0,
            });
            if (cfg.embed_only) return;
        }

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
            loaded_msas.firstOrNull(),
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

    const is_openfold = std.mem.eql(u8, cfg.model, "openfold") or std.mem.eql(u8, cfg.model, "of");
    const want_multimer = !is_openfold and (std.mem.eql(u8, cfg.model, "af2-multimer") or chain_list.items.len > 1);
    const default_fname = if (want_multimer) "model_1_multimer_v3.safetensors" else "model_1_ptm.safetensors";
    const weights_path = if (is_openfold)
        (cfg.openfold_weights orelse cfg.af2_weights orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "openfold", "model.safetensors" }))
    else
        (cfg.af2_weights orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "af2", default_fname }));

    var store = try zfold.safetensors.Store.open(gpa, weights_path);
    defer store.deinit();

    const label = if (is_openfold) "OpenFold" else "AlphaFold 2";
    const short_label = if (is_openfold) "OpenFold" else "AF2";
    const t1 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) std.debug.print("[1/2] Loading {s} weights ({s})...\n", .{ label, weights_path });
    var model = try zfold.af2.AlphaFold2.load(gpa, eng, &store, cfg.bf16);
    defer model.deinit();
    const t2 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) std.debug.print("      {s} ({s}, {d} extra + {d} evoformer blocks) loaded in {d:.0} ms{s}\n", .{
        short_label,
        if (model.is_multimer) "multimer" else "monomer",
        model.extra_blocks.len,
        model.evo_blocks.len,
        elapsedMs(t1, t2),
        eng.lastWeightCacheTag(),
    });

    // Optional A3M MSA (CLI --msa or inline AF3 JSON / YAML)
    const max_msa: usize = if (cfg.n_msa_set) cfg.n_msa else 512;
    var loaded_msas = try LoadedMsas.load(gpa, io, cfg, chain_list.items.len, @intCast(max_msa));
    defer loaded_msas.deinit();

    var inp = try zfold.af2.Af2Input.buildMultiMsa(
        gpa,
        eng,
        chain_list.items,
        if (loaded_msas.any_loaded) loaded_msas.ptrs else null,
        model.is_multimer,
        @intCast(max_msa),
        1024,
    );
    defer inp.deinit();

    const af2_templates = try loadAf2Templates(gpa, io, cfg, &inp);
    defer {
        for (af2_templates) |*th| th.deinit();
        gpa.free(af2_templates);
    }

    if (!cfg.quiet) {
        std.debug.print("[2/2] Folding L={d} ({d} chain(s), MSA={d}, extra={d}, recycles={d}, {d} template(s))...\n", .{
            inp.L, inp.n_chains, inp.S, inp.E, cfg.recycles, af2_templates.len,
        });
    }

    const want_emb = (cfg.save_emb != null or cfg.embed_only);
    var res = try model.predictWithTemplates(&inp, cfg.recycles, cfg.af2_oracle, io, want_emb, !cfg.no_pair_emb, cfg.embed_only, af2_templates);
    defer res.deinit();

    if (want_emb) {
        const emb_path = try resolveEmbOutPath(arena, cfg);
        try zfold.embeddings.saveTrunkFile(
            gpa,
            io,
            emb_path,
            cfg.model,
            inp.L,
            inp.n_chains,
            cfg.emb_dtype,
            !cfg.no_pair_emb,
            null,
            .{ .data = res.single_emb.?, .dim = 384 },
            if (res.pair_emb) |pe| .{ .data = pe, .dim = 128 } else null,
            if (res.msa_first_emb) |me| .{ .name = "msa_first_row", .data = me, .dim = 256 } else null,
        );
        if (!cfg.quiet) std.debug.print("[emb] Saved {s} embeddings -> {s} ({s}, pair={any}) in {d:.2} s total.\n", .{
            short_label, emb_path, @tagName(cfg.emb_dtype), !cfg.no_pair_emb, elapsedMs(t_start, std.Io.Clock.awake.now(io)) / 1000.0,
        });
        if (cfg.embed_only) return;
    }

    try zfold.af2.writeStructure(gpa, io, cfg.out_path, &inp, &res);

    const t3 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) {
        if (res.has_tm and inp.n_chains > 1) {
            std.debug.print("      Done in {d:.0} ms | pLDDT={d:.2}  pTM={d:.4}  ipTM={d:.4}  ipSAE={d:.4}  pDockQ2={d:.4}  LIS={d:.4}  ranking={d:.4}\n", .{
                elapsedMs(t2, t3), res.mean_plddt, res.ptm, res.iptm, res.ipsae, res.pdockq2, res.lis, res.ranking_score,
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
    if (cfg.json_summary) |jpath| {
        const jfile = try std.Io.Dir.cwd().createFile(io, jpath, .{});
        defer jfile.close(io);
        var jbuf: [8 * 1024]u8 = undefined;
        var jfw = jfile.writerStreaming(io, &jbuf);
        const jw = &jfw.interface;
        try jw.print(
            "{{\n  \"version\": \"{s}\",\n  \"model\": \"{s}\",\n  \"L\": {d},\n  \"n_chains\": {d},\n  \"mean_plddt\": {d:.2},\n  \"ptm\": {d:.5},\n  \"iptm\": {d:.5},\n  \"ipsae\": {d:.5},\n  \"pdockq\": {d:.5},\n  \"pdockq2\": {d:.5},\n  \"lis\": {d:.5},\n  \"ranking_score\": {d:.5},\n  \"elapsed_s\": {d:.3}\n}}\n",
            .{
                build_options.version,
                cfg.model,
                inp.L,
                inp.n_chains,
                res.mean_plddt,
                res.ptm,
                res.iptm,
                res.ipsae,
                res.pdockq,
                res.pdockq2,
                res.lis,
                res.ranking_score,
                elapsedMs(t_start, t3) / 1000.0,
            },
        );
        try jw.flush();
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
        const esmc_tag = eng.lastWeightCacheTag();
        var model = try zfold.esmfold2.Model.load(gpa, eng, ef2_path, cfg.bf16);
        defer model.deinit();
        const t1 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet) std.debug.print("      Loaded in {d:.0} ms{s}\n", .{ elapsedMs(t0, t1), if (esmc_tag.len > 0) esmc_tag else eng.lastWeightCacheTag() });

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

        if (cfg.save_emb != null or cfg.embed_only) {
            const emb_path = try resolveEmbOutPath(arena, cfg);
            try zfold.embeddings.saveTrunkFile(
                gpa,
                io,
                emb_path,
                "esmfold2",
                inp.n_tokens,
                chain_inputs.items.len,
                cfg.emb_dtype,
                !cfg.no_pair_emb,
                null,
                .{ .data = trunk.s_inputs.slice(f32), .dim = 451 },
                .{ .data = trunk.z_trunk.slice(f32), .dim = 256 },
                null,
            );
            if (!cfg.quiet) std.debug.print("[emb] Saved ESMFold2 embeddings -> {s} ({s}, pair={any}) in {d:.2} s total.\n", .{
                emb_path, @tagName(cfg.emb_dtype), !cfg.no_pair_emb, elapsedMs(t_start, std.Io.Clock.awake.now(io)) / 1000.0,
            });
            if (cfg.embed_only) return;
        }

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
                if (bconf.ipsae > 0.0) {
                    std.debug.print("[4/4] Done in {d:.0} ms | pLDDT={d:.2}  pTM={d:.4}  ipTM={d:.4}  ipSAE={d:.4}  pDockQ2={d:.4}  LIS={d:.4}\n", .{
                        elapsedMs(t2, t3), bconf.mean_plddt, bconf.ptm, bconf.iptm, bconf.ipsae, bconf.pdockq2, bconf.lis,
                    });
                } else {
                    std.debug.print("[4/4] Done in {d:.0} ms | pLDDT={d:.2}  pTM={d:.4}  ipTM={d:.4}\n", .{
                        elapsedMs(t2, t3), bconf.mean_plddt, bconf.ptm, bconf.iptm,
                    });
                }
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
    if (ligands.items.len > 0) {
        _ = try printPoseBustersReport(gpa, chain_inputs.items, inp.atom_records, bc[0..nr3], cfg.quiet);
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
            "{{\n  \"version\": \"{s}\",\n  \"model\": \"esmfold2\",\n  \"bf16\": {any},\n  \"n_chains\": {d},\n  \"n_tokens\": {d},\n  \"n_atoms\": {d},\n  \"mean_plddt\": {d:.2},\n  \"ptm\": {d:.5},\n  \"iptm\": {d:.5},\n  \"ipsae\": {d:.5},\n  \"pdockq2\": {d:.5},\n  \"lis\": {d:.5},\n  \"elapsed_s\": {d:.3}",
            .{ build_options.version, cfg.bf16, chain_inputs.items.len, inp.n_tokens, inp.n_atoms_real, bconf.mean_plddt, bconf.ptm, bconf.iptm, bconf.ipsae, bconf.pdockq2, bconf.lis, total_s },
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
fn runAf3(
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
    if (chain_inputs.items.len == 0) fail("AlphaFold 3 requires at least one chain", .{});

    // Optional per-chain A3M MSA (CLI --msa or inline AF3 JSON / YAML)
    const max_msa: u32 = if (cfg.n_msa_set) cfg.n_msa else 1024;
    var loaded_msas = try LoadedMsas.load(gpa, io, cfg, chain_inputs.items.len, max_msa);
    defer loaded_msas.deinit();

    var inp = try zfold.af3.Af3Input.build(
        gpa,
        eng,
        chain_inputs.items,
        if (loaded_msas.any_loaded) loaded_msas.ptrs else null,
        max_msa,
    );
    defer inp.deinit();

    // Inject covalent / cyclic token bonds into AF3 trunk bond_embedding
    const extra_af3_bonds = try collectExtraTokenBonds(gpa, cfg, inp.atom_records, inp.atom_to_token.slice(u32)[0..inp.n_atoms_real], chain_inputs.items);
    defer gpa.free(extra_af3_bonds);
    if (extra_af3_bonds.len > 0) {
        inp.addTokenBonds(extra_af3_bonds);
    }

    // Load real structural templates (--template or YAML/AF3 JSON templates)
    const af3_templates = try loadAf3Templates(gpa, io, cfg, &inp);
    defer {
        for (af3_templates) |*th| th.deinit();
        gpa.free(af3_templates);
    }

    const af3_dir = cfg.af3_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "af3" });
    const af3_path = try std.fs.path.join(arena, &.{ af3_dir, "model.safetensors" });

    const nr3: usize = @as(usize, inp.n_atoms_real) * 3;
    const K: usize = cfg.num_samples;
    var best_score: f32 = -1.0;
    var best_coords: ?[]f32 = null;
    defer if (best_coords) |bc| gpa.free(bc);
    var best_conf: ?zfold.af3.ConfidenceResult = null;
    defer if (best_conf) |*bc| bc.deinit();

    {
        const t0 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet) {
            std.debug.print("Target: {d} chain(s), {d} tokens, {d} heavy atoms, {d} MSA row(s), {d} template(s)\n", .{
                chain_inputs.items.len, inp.n_tokens, inp.n_atoms_real, inp.n_msa, af3_templates.len,
            });
            std.debug.print("[1/4] Loading AlphaFold 3 ({s})...\n", .{af3_path});
        }
        var model = try zfold.af3.Model.load(gpa, eng, af3_path, cfg.bf16);
        defer model.deinit();
        const t1 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet) std.debug.print("      Loaded in {d:.0} ms{s}\n", .{ elapsedMs(t0, t1), eng.lastWeightCacheTag() });

        var trunk = blk: {
            if (cfg.load_emb) |epath| {
                var est = zfold.safetensors.Store.open(gpa, epath) catch |err| fail("--load-emb open ({s}): {s}", .{ epath, @errorName(err) });
                defer est.deinit();
                const T_u: usize = inp.n_tokens;
                const tf_b = try zfold.embeddings.loadTensorToGpu(&est, eng, "s_inputs", T_u * zfold.af3.c_s_inputs);
                errdefer tf_b.deinit();
                const st_b = try zfold.embeddings.loadTensorToGpu(&est, eng, "s_trunk", T_u * zfold.af3.c_s);
                errdefer st_b.deinit();
                const zt_b = try zfold.embeddings.loadTensorToGpu(&est, eng, "z_trunk", T_u * T_u * zfold.af3.c_z);
                errdefer zt_b.deinit();
                if (!cfg.quiet) std.debug.print("[2/4] Loaded cached AF3 Trunk embeddings from {s} (skipped 48-block Pairformer!)\n", .{epath});
                break :blk zfold.af3.TrunkOut{ .target_feat = tf_b, .s_trunk = st_b, .z_trunk = zt_b };
            } else {
                if (!cfg.quiet) std.debug.print("[2/4] Running AlphaFold 3 Trunk ({d} cycle(s) x [2 Templ + 4 MSA + 48 Pairformer])...\n", .{cfg.recycles + 1});
                break :blk try model.runTrunkWithTemplates(eng, &inp, cfg.recycles, af3_templates);
            }
        };
        defer trunk.deinit();
        const t2 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet and cfg.load_emb == null) std.debug.print("      Trunk done in {d:.0} ms\n", .{elapsedMs(t1, t2)});

        if (cfg.save_emb != null or cfg.embed_only) {
            const emb_path = try resolveEmbOutPath(arena, cfg);
            try zfold.embeddings.saveTrunkFile(
                gpa,
                io,
                emb_path,
                "af3",
                inp.n_tokens,
                chain_inputs.items.len,
                cfg.emb_dtype,
                !cfg.no_pair_emb,
                .{ .data = trunk.target_feat.slice(f32), .dim = zfold.af3.c_s_inputs },
                .{ .data = trunk.s_trunk.slice(f32), .dim = zfold.af3.c_s },
                .{ .data = trunk.z_trunk.slice(f32), .dim = zfold.af3.c_z },
                null,
            );
            if (!cfg.quiet) std.debug.print("[emb] Saved AlphaFold 3 embeddings -> {s} ({s}, pair={any}) in {d:.2} s total.\n", .{
                emb_path, @tagName(cfg.emb_dtype), !cfg.no_pair_emb, elapsedMs(t_start, std.Io.Clock.awake.now(io)) / 1000.0,
            });
            if (cfg.embed_only) return;
        }

        var prep = try model.prepareDiffusion(eng, &inp, &trunk);
        defer prep.deinit();

        var guided = try LoadedGuidance.load(gpa, io, cfg, inp.atom_records, chain_inputs.items);
        defer guided.deinit();

        const steps = if (cfg.steps_set) cfg.steps else zfold.af3.default_steps;
        const step_scale = cfg.step_scale orelse zfold.af3.default_step_scale;
        if (!cfg.quiet) std.debug.print("[3/4] Sampling AlphaFold 3 Karras EDM ({d} sample(s), {d} steps, seed={d})...\n", .{ K, steps, cfg.seed });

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
                if (bconf.ipsae > 0.0) {
                    std.debug.print("[4/4] Done in {d:.0} ms | pLDDT={d:.2}  pTM={d:.4}  ipTM={d:.4}  ipSAE={d:.4}  pDockQ2={d:.4}  LIS={d:.4}\n", .{
                        elapsedMs(t2, t3), bconf.mean_plddt, bconf.ptm, bconf.iptm, bconf.ipsae, bconf.pdockq2, bconf.lis,
                    });
                } else {
                    std.debug.print("[4/4] Done in {d:.0} ms | pLDDT={d:.2}  pTM={d:.4}  ipTM={d:.4}\n", .{
                        elapsedMs(t2, t3), bconf.mean_plddt, bconf.ptm, bconf.iptm,
                    });
                }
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
    if (ligands.items.len > 0) {
        _ = try printPoseBustersReport(gpa, chain_inputs.items, inp.atom_records, bc[0..nr3], cfg.quiet);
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
            loaded_msas.firstOrNull(),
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
            "{{\n  \"version\": \"{s}\",\n  \"model\": \"af3\",",
            .{build_options.version},
        );
        try jw.print(
            "\n  \"bf16\": {any},\n  \"n_chains\": {d},\n  \"n_tokens\": {d},\n  \"n_atoms\": {d},\n  \"mean_plddt\": {d:.2},\n  \"ptm\": {d:.5},\n  \"iptm\": {d:.5},\n  \"ipsae\": {d:.5},\n  \"pdockq\": {d:.5},\n  \"pdockq2\": {d:.5},\n  \"lis\": {d:.5},\n  \"elapsed_s\": {d:.3}",
            .{ cfg.bf16, chain_inputs.items.len, inp.n_tokens, inp.n_atoms_real, bconf.mean_plddt, bconf.ptm, bconf.iptm, bconf.ipsae, bconf.pdockq, bconf.pdockq2, bconf.lis, total_s },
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

    // Optional per-chain A3M MSA (CLI --msa or inline AF3 JSON / YAML)
    const max_msa: u32 = if (cfg.n_msa_set) cfg.n_msa else 1024;
    var loaded_msas = try LoadedMsas.load(gpa, io, cfg, chain_inputs.items.len, max_msa);
    defer loaded_msas.deinit();

    var inp = try zfold.protenix2.Px2Input.build(
        gpa,
        eng,
        chain_inputs.items,
        if (loaded_msas.any_loaded) loaded_msas.ptrs else null,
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
        if (!cfg.quiet) std.debug.print("      Loaded in {d:.0} ms{s}\n", .{ elapsedMs(t0, t1), eng.lastWeightCacheTag() });

        if (cfg.protenix2_oracle) |odir| {
            std.debug.print("[oracle] Verifying Protenix-2 FP32 parity against {s} (cycles={d})...\n", .{ odir, cfg.recycles + 1 });
            try model.verifyOracle(eng, &inp, odir, cfg.recycles, io);
            return;
        }

        var trunk = blk: {
            if (cfg.load_emb) |epath| {
                var est = zfold.safetensors.Store.open(gpa, epath) catch |err| fail("--load-emb open ({s}): {s}", .{ epath, @errorName(err) });
                defer est.deinit();
                const T_u: usize = inp.n_tokens;
                const si_b = try zfold.embeddings.loadTensorToGpu(&est, eng, "s_inputs", T_u * zfold.protenix2.c_s_inputs);
                errdefer si_b.deinit();
                const st_b = try zfold.embeddings.loadTensorToGpu(&est, eng, "s_trunk", T_u * zfold.protenix2.c_s);
                errdefer st_b.deinit();
                const zt_b = try zfold.embeddings.loadTensorToGpu(&est, eng, "z_trunk", T_u * T_u * zfold.protenix2.c_z);
                errdefer zt_b.deinit();
                if (!cfg.quiet) std.debug.print("[2/4] Loaded cached Protenix-2 Trunk embeddings from {s} (skipped 48-block Pairformer!)\n", .{epath});
                break :blk zfold.protenix2.TrunkOut{ .s_inputs = si_b, .s_trunk = st_b, .z_trunk = zt_b };
            } else {
                if (!cfg.quiet) std.debug.print("[2/4] Running Protenix-2 Trunk ({d} cycle(s) x [4 MSA + 48 Pairformer])...\n", .{cfg.recycles + 1});
                break :blk try model.runTrunk(eng, &inp, cfg.recycles);
            }
        };
        defer trunk.deinit();
        const t2 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet and cfg.load_emb == null) std.debug.print("      Trunk done in {d:.0} ms\n", .{elapsedMs(t1, t2)});

        if (cfg.save_emb != null or cfg.embed_only) {
            const emb_path = try resolveEmbOutPath(arena, cfg);
            try zfold.embeddings.saveTrunkFile(
                gpa,
                io,
                emb_path,
                "protenix2",
                inp.n_tokens,
                chain_inputs.items.len,
                cfg.emb_dtype,
                !cfg.no_pair_emb,
                .{ .data = trunk.s_inputs.slice(f32), .dim = zfold.protenix2.c_s_inputs },
                .{ .data = trunk.s_trunk.slice(f32), .dim = zfold.protenix2.c_s },
                .{ .data = trunk.z_trunk.slice(f32), .dim = zfold.protenix2.c_z },
                null,
            );
            if (!cfg.quiet) std.debug.print("[emb] Saved Protenix-2 embeddings -> {s} ({s}, pair={any}) in {d:.2} s total.\n", .{
                emb_path, @tagName(cfg.emb_dtype), !cfg.no_pair_emb, elapsedMs(t_start, std.Io.Clock.awake.now(io)) / 1000.0,
            });
            if (cfg.embed_only) return;
        }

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
                if (bconf.ipsae > 0.0) {
                    std.debug.print("[4/4] Done in {d:.0} ms | pLDDT={d:.2}  pTM={d:.4}  ipTM={d:.4}  ipSAE={d:.4}  pDockQ2={d:.4}  LIS={d:.4}\n", .{
                        elapsedMs(t2, t3), bconf.mean_plddt, bconf.ptm, bconf.iptm, bconf.ipsae, bconf.pdockq2, bconf.lis,
                    });
                } else {
                    std.debug.print("[4/4] Done in {d:.0} ms | pLDDT={d:.2}  pTM={d:.4}  ipTM={d:.4}\n", .{
                        elapsedMs(t2, t3), bconf.mean_plddt, bconf.ptm, bconf.iptm,
                    });
                }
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
    if (ligands.items.len > 0) {
        _ = try printPoseBustersReport(gpa, chain_inputs.items, inp.atom_records, bc[0..nr3], cfg.quiet);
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
            loaded_msas.firstOrNull(),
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
            "{{\n  \"version\": \"{s}\",\n  \"model\": \"protenix2\",\n  \"bf16\": {any},\n  \"n_chains\": {d},\n  \"n_tokens\": {d},\n  \"n_atoms\": {d},\n  \"mean_plddt\": {d:.2},\n  \"ptm\": {d:.5},\n  \"iptm\": {d:.5},\n  \"ipsae\": {d:.5},\n  \"pdockq2\": {d:.5},\n  \"lis\": {d:.5},\n  \"elapsed_s\": {d:.3}",
            .{ build_options.version, cfg.bf16, chain_inputs.items.len, inp.n_tokens, inp.n_atoms_real, bconf.mean_plddt, bconf.ptm, bconf.iptm, bconf.ipsae, bconf.pdockq2, bconf.lis, total_s },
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
    var loaded_msas = try LoadedMsas.load(gpa, io, cfg, chain_inputs.items.len, max_msa);
    defer loaded_msas.deinit();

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
        if (has_protein and cfg.load_emb == null) {
            if (!cfg.quiet) std.debug.print("      Loading ESM2-3B ({s})...\n", .{esm_path});
            esm_opt = try zfold.esm2.Esm2Model.load(gpa, eng, esm_path, cfg.bf16);
        }

        var inp = try zfold.chai1.ChaiInput.build(
            gpa,
            eng,
            &model,
            if (esm_opt) |*em| em else null,
            chain_inputs.items,
            if (loaded_msas.any_loaded) loaded_msas.ptrs else null,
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
            std.debug.print("      Loaded & encoded ({d} chain(s), {d} tokens, {d} heavy atoms, {d} MSA row(s)) in {d:.0} ms{s}\n", .{
                chain_inputs.items.len, inp.n_tokens, inp.n_atoms_real, inp.n_msa, elapsedMs(t0, t1), eng.lastWeightCacheTag(),
            });
        }

        if (cfg.chai1_oracle) |odir| {
            try model.verifyOracle(eng, &inp, odir, cfg.recycles, io);
            return;
        }

        var trunk = blk: {
            if (cfg.load_emb) |epath| {
                var est = zfold.safetensors.Store.open(gpa, epath) catch |err| fail("--load-emb open ({s}): {s}", .{ epath, @errorName(err) });
                defer est.deinit();
                const T_u: usize = inp.n_tokens;
                const si_b = try zfold.embeddings.loadTensorToGpu(&est, eng, "s_inputs", T_u * zfold.chai1.c_s);
                errdefer si_b.deinit();
                const st_b = try zfold.embeddings.loadTensorToGpu(&est, eng, "s_trunk", T_u * zfold.chai1.c_s);
                errdefer st_b.deinit();
                const zt_b = try zfold.embeddings.loadTensorToGpu(&est, eng, "z_trunk", T_u * T_u * zfold.chai1.c_z);
                errdefer zt_b.deinit();
                const s_init_b = zfold.embeddings.loadTensorToGpu(&est, eng, "s_init", T_u * zfold.chai1.c_s) catch try zfold.embeddings.loadTensorToGpu(&est, eng, "s_inputs", T_u * zfold.chai1.c_s);
                errdefer s_init_b.deinit();
                const z_init_b = zfold.embeddings.loadTensorToGpu(&est, eng, "z_init", T_u * T_u * zfold.chai1.c_z) catch try eng.allocF32(T_u * T_u * zfold.chai1.c_z);
                errdefer z_init_b.deinit();
                if (!cfg.quiet) std.debug.print("[2/4] Loaded cached Chai-1 Trunk embeddings from {s} (skipped 48-block Pairformer!)\n", .{epath});
                break :blk zfold.chai1.TrunkOut{
                    .s_init = s_init_b,
                    .s_struct_init = si_b,
                    .z_init = z_init_b,
                    .s_trunk = st_b,
                    .z_trunk = zt_b,
                };
            } else {
                if (!cfg.quiet) std.debug.print("[2/4] Running Chai-1 Trunk ({d} recycle(s) x [4 MSA + 48 Pairformer])...\n", .{cfg.recycles});
                break :blk try model.runTrunk(eng, &inp, cfg.recycles);
            }
        };
        defer trunk.deinit();
        const t2 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet and cfg.load_emb == null) std.debug.print("      Trunk done in {d:.0} ms\n", .{elapsedMs(t1, t2)});

        if (cfg.save_emb != null or cfg.embed_only) {
            const emb_path = try resolveEmbOutPath(arena, cfg);
            const T_u: usize = inp.n_tokens;
            const st_dt = cfg.emb_dtype.toStDType();
            const pooled = try zfold.embeddings.meanPool(gpa, trunk.s_trunk.slice(f32)[0 .. T_u * zfold.chai1.c_s], T_u, zfold.chai1.c_s);
            defer gpa.free(pooled);
            var entries: std.ArrayList(zfold.safetensors.WriteEntry) = .empty;
            defer entries.deinit(gpa);
            const s_sh = [_]usize{ T_u, zfold.chai1.c_s };
            const p_sh = [_]usize{zfold.chai1.c_s};
            const z_sh = [_]usize{ T_u, T_u, zfold.chai1.c_z };
            try entries.append(gpa, .{ .name = "s_inputs", .dtype = st_dt, .shape = &s_sh, .f32_data = trunk.s_struct_init.slice(f32)[0 .. T_u * zfold.chai1.c_s] });
            try entries.append(gpa, .{ .name = "s_init", .dtype = st_dt, .shape = &s_sh, .f32_data = trunk.s_init.slice(f32)[0 .. T_u * zfold.chai1.c_s] });
            try entries.append(gpa, .{ .name = "s_trunk", .dtype = st_dt, .shape = &s_sh, .f32_data = trunk.s_trunk.slice(f32)[0 .. T_u * zfold.chai1.c_s] });
            try entries.append(gpa, .{ .name = "s_pooled", .dtype = .f32, .shape = &p_sh, .f32_data = pooled });
            if (!cfg.no_pair_emb) {
                try entries.append(gpa, .{ .name = "z_trunk", .dtype = st_dt, .shape = &z_sh, .f32_data = trunk.z_trunk.slice(f32)[0 .. T_u * T_u * zfold.chai1.c_z] });
                try entries.append(gpa, .{ .name = "z_init", .dtype = st_dt, .shape = &z_sh, .f32_data = trunk.z_init.slice(f32)[0 .. T_u * T_u * zfold.chai1.c_z] });
            }
            var t_buf: [32]u8 = undefined;
            try zfold.safetensors.writeFile(gpa, io, emb_path, entries.items, &.{
                .{ .key = "format", .val = "zfold_embeddings_v1" },
                .{ .key = "model", .val = "chai1" },
                .{ .key = "n_tokens", .val = try std.fmt.bufPrint(&t_buf, "{d}", .{inp.n_tokens}) },
            });
            if (!cfg.quiet) std.debug.print("[emb] Saved Chai-1 embeddings -> {s} ({s}, pair={any}) in {d:.2} s total.\n", .{
                emb_path, @tagName(cfg.emb_dtype), !cfg.no_pair_emb, elapsedMs(t_start, std.Io.Clock.awake.now(io)) / 1000.0,
            });
            if (cfg.embed_only) return;
        }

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
        if (cfg.affinity or ligands.items.len > 0) {
            atom_records_copy = try gpa.dupe(zfold.boltz2.AtomRecord, inp.atom_records);
        }
        const t3 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet) {
            if (chain_inputs.items.len > 1) {
                std.debug.print("[4/4] Done in {d:.0} ms | pLDDT={d:.2}  pTM={d:.4}  ipTM={d:.4}  ipSAE={d:.4}  pDockQ2={d:.4}  LIS={d:.4}\n", .{
                    elapsedMs(t2, t3), bconf.mean_plddt, bconf.ptm, bconf.iptm, bconf.ipsae, bconf.pdockq2, bconf.lis,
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
    if (ligands.items.len > 0) {
        _ = try printPoseBustersReport(gpa, chain_inputs.items, atom_records_copy, bc[0..nr3], cfg.quiet);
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
            loaded_msas.firstOrNull(),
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
            "{{\n  \"version\": \"{s}\",\n  \"model\": \"chai1\",\n  \"bf16\": {any},\n  \"n_chains\": {d},\n  \"n_tokens\": {d},\n  \"n_atoms\": {d},\n  \"mean_plddt\": {d:.2},\n  \"ptm\": {d:.5},\n  \"iptm\": {d:.5},\n  \"ipsae\": {d:.5},\n  \"pdockq2\": {d:.5},\n  \"lis\": {d:.5},\n  \"elapsed_s\": {d:.3}",
            .{ build_options.version, cfg.bf16, chain_inputs.items.len, n_tokens_chai, n_atoms_chai, bconf.mean_plddt, bconf.ptm, bconf.iptm, bconf.ipsae, bconf.pdockq2, bconf.lis, total_s },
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
    const sym_spec_raw = cfg.symmetry orelse if (cfg.sym_lattice != null) "I" else fail("--symmetry or --lattice required", .{});
    const sym_spec = std.mem.trim(u8, sym_spec_raw, " \t\r\n");
    const is_auto = std.ascii.eqlIgnoreCase(sym_spec, "auto");

    const ck_T: ?u32 = if (cfg.sym_lattice) |T| blk: {
        if (zfold.shellfold.latticeHK(T) == null) {
            fail("invalid Caspar-Klug --lattice {d} (must satisfy T = h^2 + h*k + k^2, e.g. 1, 3, 4, 7, 9, 12, 13)", .{T});
        }
        break :blk if (T > 1) T else null;
    } else null;

    if (is_auto and ck_T != null) fail("cannot combine --symmetry auto with --lattice", .{});

    const helix_opts = zfold.shellfold.HelixParams{
        .twist_deg = cfg.helix_twist,
        .rise = cfg.helix_rise,
        .order = cfg.helix_order,
        .dyad = cfg.helix_dyad,
        .steps = cfg.helix_steps,
    };

    var group_opt: ?zfold.shellfold.SymmetryGroup = null;
    defer if (group_opt) |*g| g.deinit();
    if (!is_auto) {
        const kind: zfold.shellfold.GroupKind = if (ck_T) |T|
            .{ .CK = T }
        else
            zfold.shellfold.SymmetryGroup.parseSpec(sym_spec, helix_opts) catch
                fail("invalid --symmetry '{s}' (want auto, C<n>, D<n>, T, O, I, or H)", .{sym_spec});
        group_opt = try zfold.shellfold.SymmetryGroup.init(gpa, kind);
    }

    const K: usize = if (group_opt) |*grp|
        @min(@max(cfg.sym_copies orelse grp.defaultCropCopies(), 2), @min(grp.ops.len, 8))
    else
        @min(@max(cfg.sym_copies orelse 4, 3), 8);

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

    const ModelKind = enum { boltz2, esmfold2, protenix2, af3, chai1, bioemu2, sf2 };
    const mkind: ModelKind = if (std.mem.eql(u8, cfg.model, "boltz2"))
        .boltz2
    else if (std.mem.eql(u8, cfg.model, "esmfold2") or std.mem.eql(u8, cfg.model, "ef2"))
        .esmfold2
    else if (std.mem.eql(u8, cfg.model, "protenix2") or std.mem.eql(u8, cfg.model, "px2"))
        .protenix2
    else if (std.mem.eql(u8, cfg.model, "af3"))
        .af3
    else if (std.mem.eql(u8, cfg.model, "chai1"))
        .chai1
    else if (std.mem.eql(u8, cfg.model, "bioemu2"))
        .bioemu2
    else if (isSf2ModelName(cfg.model))
        .sf2
    else
        fail("--symmetry supports --model 155m/410m/850m/3b, af3, boltz2, esmfold2, protenix2, chai1, or bioemu2 (got '{s}')", .{cfg.model});

    if (!cfg.quiet) {
        if (is_auto) {
            std.debug.print("[shellfold] Symmetry=auto (screening C2..C6, D2..D4, T, O, I) | model={s} | crop={d} copies | rounds={d}\n", .{
                @tagName(mkind), K, cfg.sym_rounds,
            });
        } else if (ck_T) |T| {
            const hand_str: []const u8 = if (cfg.sym_dextro) "dextro" else "laevo";
            std.debug.print("[shellfold] Caspar-Klug I T={d} ({s}, {d} total capsid copies) | model={s} | crop={d} copies | rounds={d}\n", .{
                T, hand_str, @as(usize, 60) * T, @tagName(mkind), K, cfg.sym_rounds,
            });
        } else {
            const grp = &group_opt.?;
            std.debug.print("[shellfold] Symmetry={s} ({d} total copies) | model={s} | crop={d} copies | rounds={d}\n", .{
                grp.name, grp.ops.len, @tagName(mkind), K, cfg.sym_rounds,
            });
        }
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
        af3: struct {
            model: zfold.af3.Model,
            inp: zfold.af3.Af3Input,
            trunk: zfold.af3.TrunkOut,
            prep: zfold.af3.DiffPrep,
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
        sf2: struct {
            allocator: std.mem.Allocator,
            pf: zfold.featurize.ProteinFeatures,
            atoms: []zfold.boltz2.AtomRecord,
            e1_raw: []f32,
            esmc_raw: []f32,
            model: zfold.sf2.Model,
        },

        fn atomRecords(self: *const @This()) []const zfold.boltz2.AtomRecord {
            return switch (self.*) {
                .boltz2 => |*s| s.inp.atoms,
                .esmfold2 => |*s| s.inp.atom_records,
                .protenix2 => |*s| s.inp.atom_records,
                .af3 => |*s| s.inp.atom_records,
                .chai1 => |*s| s.inp.atom_records,
                .bioemu2 => |*s| s.inp.atoms,
                .sf2 => |*s| s.atoms,
            };
        }

        fn nAtomsReal(self: *const @This()) usize {
            return switch (self.*) {
                .boltz2 => |*s| s.inp.n_atoms_real,
                .esmfold2 => |*s| s.inp.n_atoms_real,
                .protenix2 => |*s| s.inp.n_atoms_real,
                .af3 => |*s| s.inp.n_atoms_real,
                .chai1 => |*s| s.inp.n_atoms_real,
                .bioemu2 => |*s| s.inp.n_atoms_real,
                .sf2 => |*s| s.pf.n_atoms,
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
                .af3 => |*s| s.model.sampleGuided(
                    e,
                    &s.inp,
                    &s.prep,
                    if (c.steps_set) c.steps else zfold.af3.default_steps,
                    seed,
                    c.step_scale orelse zfold.af3.default_step_scale,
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
                .sf2 => |*s| s.model.sample(s.allocator, e, &s.pf, s.e1_raw, s.esmc_raw, .{
                    .num_steps = c.steps,
                    .seed = seed,
                    .guidance = guidance,
                    .quiet = true,
                }),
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
                .af3 => |*s| {
                    var r = try s.model.runConfidence(e, &s.inp, &s.trunk, coords);
                    defer r.deinit();
                    return .{ .plddt_atom = try alloc.dupe(f32, r.plddt_atom), .mean_plddt = r.mean_plddt, .ptm = r.ptm, .iptm = r.iptm };
                },
                .chai1 => |*s| {
                    var r = try s.model.runConfidence(e, &s.inp, &s.trunk, coords);
                    defer r.deinit();
                    return .{ .plddt_atom = try alloc.dupe(f32, r.plddt_atom), .mean_plddt = r.mean_plddt, .ptm = r.ptm, .iptm = r.iptm };
                },
                .bioemu2, .sf2 => return .{ .plddt_atom = null, .mean_plddt = 0.0, .ptm = 0.0, .iptm = 0.0 },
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
                .af3 => |*s| {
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
                .sf2 => |*s| {
                    s.model.deinit();
                    s.allocator.free(s.esmc_raw);
                    s.allocator.free(s.e1_raw);
                    s.allocator.free(s.atoms);
                    s.pf.deinit();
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
        .af3 => blk: {
            const af3_dir = cfg.af3_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "af3" });
            const af3_path = try std.fs.path.join(arena, &.{ af3_dir, "model.safetensors" });
            const msa_ptrs = try gpa.alloc(?*const zfold.msa.Msa, oligo_chains.items.len);
            defer gpa.free(msa_ptrs);
            for (oligo_chains.items, 0..) |ch, ci| {
                msa_ptrs[ci] = if (ch == .protein and msa_parsed != null) &msa_parsed.? else null;
            }
            var inp = try zfold.af3.Af3Input.build(gpa, eng, oligo_chains.items, if (msa_parsed != null) msa_ptrs else null, max_msa);
            errdefer inp.deinit();
            var model = try zfold.af3.Model.load(gpa, eng, af3_path, cfg.bf16);
            errdefer model.deinit();
            var trunk = try model.runTrunk(eng, &inp, cfg.recycles);
            errdefer trunk.deinit();
            const prep = try model.prepareDiffusion(eng, &inp, &trunk);
            break :blk .{ .af3 = .{ .model = model, .inp = inp, .trunk = trunk, .prep = prep } };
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
        .sf2 => blk: {
            const oligo_seq = joinProteinChains(gpa, oligo_chains.items) catch
                fail("SimpleFold2 --symmetry supports protein chains only", .{});
            defer gpa.free(oligo_seq);
            var pf = try zfold.featurize.buildProtein(gpa, oligo_seq);
            errdefer pf.deinit();
            const atoms = try pfToAtomRecords(gpa, &pf);
            errdefer gpa.free(atoms);

            const cache_root = cfg.cache_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "simplefold2" });
            const e1_dir = cfg.e1_dir orelse try std.fs.path.join(arena, &.{ cache_root, "e1-600m" });
            const esmc_dir = cfg.esmc_dir orelse try std.fs.path.join(arena, &.{ cache_root, "esmc-6b" });
            const sf2_subdir = try std.fmt.allocPrint(arena, "simplefold2_{s}", .{cfg.model});
            const sf2_dir = cfg.sf2_dir orelse try std.fs.path.join(arena, &.{ cache_root, sf2_subdir });

            const e1_raw = e1_b: {
                var m_e1 = try zfold.e1.Model.load(gpa, eng, e1_dir);
                defer m_e1.deinit();
                break :e1_b try m_e1.embedProtein(gpa, eng, &pf, null);
            };
            errdefer gpa.free(e1_raw);

            const esmc_raw = esmc_b: {
                var m_esmc = try zfold.esmc.Model.load(gpa, eng, esmc_dir, cfg.bf16);
                defer m_esmc.deinit();
                break :esmc_b try m_esmc.embedProtein(gpa, eng, &pf);
            };
            errdefer gpa.free(esmc_raw);

            const model = try zfold.sf2.Model.load(gpa, eng, sf2_dir, cfg.bf16);
            break :blk .{ .sf2 = .{ .allocator = gpa, .pf = pf, .atoms = atoms, .e1_raw = e1_raw, .esmc_raw = esmc_raw, .model = model } };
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

    if (!cfg.quiet) {
        const g_label: []const u8 = if (group_opt) |*g| g.name else "auto";
        std.debug.print("[2/3] Round 0: sampling {d} {d}-copy oligomer(s) & fitting {s} symmetry axes...\n", .{ n_init_samples, K, g_label });
    }
    var detected_kind: ?zfold.shellfold.GroupKind = null;
    for (0..n_init_samples) |si| {
        const coords = try sess.sampleOne(eng, cfg, cfg.seed +% si, .{ .rgi = if (rgi_opt) |*r| r else null });
        errdefer gpa.free(coords);

        if (is_auto) {
            var auto_res = try zfold.shellfold.autoDetectSymmetry(gpa, asu_atoms, coords[0 .. n_real * 3], K, cfg.seed +% si * 31);
            defer auto_res.deinit();
            if (!cfg.quiet) {
                std.debug.print("      seed={d} auto-detect top candidates:\n", .{cfg.seed +% si});
                const top_n = @min(auto_res.candidates.len, 5);
                for (auto_res.candidates[0..top_n], 0..) |cand, ri| {
                    std.debug.print("        #{d} {s: <4} ({d: >2}-mer): fit_rmsd={d:.2} A | clashes={d:.1}% | conn={any: <5} (weak={d: >3}) | score={d:.2}\n", .{
                        ri + 1, cand.nameSlice(), cand.n_copies, cand.fit_rmsd, cand.clash_frac * 100.0, cand.connected, cand.weakest_contacts, cand.auto_score,
                    });
                }
            }
            const rank = auto_res.candidates[0].auto_score;
            if (best_asu == null or rank > best_rank) {
                if (best_asu) |old| gpa.free(old);
                if (best_crop_ops) |old| gpa.free(old);
                if (best_crop_coords) |old| gpa.free(old);
                best_asu = try gpa.dupe(f32, auto_res.best_fit.asu_coords);
                best_crop_ops = try gpa.dupe(u32, auto_res.best_fit.crop_ops);
                best_crop_coords = coords;
                best_rep = auto_res.best_report;
                best_fit_rmsd = auto_res.best_fit.fit_rmsd;
                best_rank = rank;
                detected_kind = auto_res.best_kind;
            } else {
                gpa.free(coords);
            }
        } else {
            const grp = &group_opt.?;
            var fit = try zfold.shellfold.fitSymmetryFromOligomer(gpa, grp, asu_atoms, coords[0 .. n_real * 3], K, cfg.seed +% si * 31, 96);
            defer fit.deinit();
            const rep = try zfold.shellfold.evaluateAssembly(gpa, grp, asu_atoms, fit.asu_coords);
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
    }

    if (is_auto) {
        group_opt = try zfold.shellfold.SymmetryGroup.init(gpa, detected_kind.?);
        if (!cfg.quiet) {
            std.debug.print("      Selected symmetry group: {s} ({d} copies)\n", .{ group_opt.?.name, group_opt.?.ops.len });
        }
    }
    const group = &group_opt.?;

    // Score confidence on Round 0 winner before optional SymmetryGlue refinement
    var best_conf = try sess.scoreCrop(gpa, eng, best_crop_coords.?);
    defer if (best_conf.plddt_atom) |p| gpa.free(p);

    // Rounds 1..R: SymmetryGlue symmetry-guided diffusion refinement on the trunk's matched K-copy symmetry operators!
    // Note: skip SymmetryGlue when auto-detected group has G < K (fewer symmetry ops than crop copies).
    const glue_rounds: usize = if (best_crop_ops.?.len == K) cfg.sym_rounds else 0;
    for (0..glue_rounds) |rnd| {
        const nbr_ops = best_crop_ops.?;
        var glue = try zfold.shellfold.SymmetryGlue.init(gpa, group, nbr_ops, asu_atoms, best_asu.?);
        defer glue.deinit();

        const r_seed = cfg.seed +% 1000 +% rnd;
        const ref_coords = try sess.sampleOne(eng, cfg, r_seed, .{
            .rgi = if (rgi_opt) |*r| r else null,
            .sym_glue = &glue,
        });
        errdefer gpa.free(ref_coords);
        const ref_asu = try glue.extractCanonicalAsu(gpa, ref_coords[0 .. n_real * 3]);
        errdefer gpa.free(ref_asu);
        const ref_rep = try zfold.shellfold.evaluateAssembly(gpa, group, asu_atoms, ref_asu);
        const ref_conf = try sess.scoreCrop(gpa, eng, ref_coords);
        errdefer if (ref_conf.plddt_atom) |p| gpa.free(p);

        if (!cfg.quiet) {
            std.debug.print("      Round {d} SymmetryGlue: clashes={d:.1}% | connected={any} (weakest={d}, total={d}) | R={d:.1}+/-{d:.1} A | pLDDT={d:.2}\n", .{
                rnd + 1, ref_rep.clash_frac * 100.0, ref_rep.connected, ref_rep.weakest_interface_contacts, ref_rep.total_contacts, ref_rep.radius_mean, ref_rep.radius_std, ref_conf.mean_plddt,
            });
        }
        const better = ref_rep.connected and (!best_rep.connected or
            (ref_rep.clash_frac <= best_rep.clash_frac + 0.02 and
                ref_rep.total_contacts * 2 >= best_rep.total_contacts and
                ref_conf.mean_plddt >= best_conf.mean_plddt - 2.0));
        if (better) {
            const new_crop_ops = try gpa.dupe(u32, nbr_ops);
            gpa.free(best_asu.?);
            gpa.free(best_crop_ops.?);
            gpa.free(best_crop_coords.?);
            if (best_conf.plddt_atom) |p| gpa.free(p);
            best_asu = ref_asu;
            best_crop_ops = new_crop_ops;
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

    var final_rep = best_rep;
    if (ck_T) |T| {
        var ck = try zfold.shellfold.CasparKlugExpansion.init(gpa, T, cfg.sym_dextro);
        defer ck.deinit();
        const upright_asu = try zfold.shellfold.CasparKlugExpansion.makeUpright(gpa, best_asu.?);
        defer gpa.free(upright_asu);
        final_rep = try ck.evaluate(gpa, asu_atoms, upright_asu);
        if (!cfg.quiet) {
            const hand_str: []const u8 = if (cfg.sym_dextro) "dextro" else "laevo";
            std.debug.print("[3/3] Expanding Caspar-Klug I T={d} (h={d},k={d},{s}): {d} copies, {d} residues, {d} atoms | R={d:.1}+/-{d:.1} A | clashes={d:.1}% | pLDDT={d:.2} pTM={d:.4} ipTM={d:.4}\n", .{
                T, ck.h, ck.k, hand_str, final_rep.n_copies, final_rep.n_total_residues, final_rep.n_total_atoms, final_rep.radius_mean, final_rep.radius_std, final_rep.clash_frac * 100.0, conf.mean_plddt, conf.ptm, conf.iptm,
            });
        }
        try ck.writeAssemblyCif(io, cfg.out_path, asu_atoms, upright_asu, asu_plddt);
    } else {
        if (!cfg.quiet) {
            std.debug.print("[3/3] Expanding {s} assembly: {d} copies, {d} residues, {d} atoms | pLDDT={d:.2} pTM={d:.4} ipTM={d:.4}\n", .{
                group.name, final_rep.n_copies, final_rep.n_total_residues, final_rep.n_total_atoms, conf.mean_plddt, conf.ptm, conf.iptm,
            });
        }
        try zfold.shellfold.writeAssemblyCif(io, cfg.out_path, group, asu_atoms, best_asu.?, asu_plddt);
    }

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
                final_rep.n_copies,
                K,
                final_rep.n_total_residues,
                final_rep.n_total_atoms,
                best_fit_rmsd,
                final_rep.clash_frac,
                final_rep.connected,
                final_rep.n_interfaces,
                final_rep.total_contacts,
                final_rep.weakest_interface_contacts,
                final_rep.radius_mean,
                final_rep.radius_std,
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
            cfg.out_path, final_rep.n_copies, final_rep.n_total_atoms, elapsedMs(t_start, t_end) / 1000.0,
        });
    }
}

/// Universal fixed-target batch screening (`--screen`):
/// - `--genfree`: Boltz-GenFree structure-generation-free ligand affinity ranking (`zero_distogram_features`,
///   zero diffusion, `recycles=0` default, 1x weight load, optional `--crop-ref` pocket mask)
/// - Full-structure screening: fixed target × candidate library (ligands, PPI/peptides, DNA/RNA, or mixed)
///   across `boltz2`, `esmfold2`, `chai1`, `protenix2`, `bioemu2` with 1x model weight load!
fn runScreen(
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    eng: *zfold.gpu.Engine,
    cfg: *const Config,
    home: []const u8,
    t_start: std.Io.Timestamp,
) !void {
    const screen_path = cfg.screen.?;
    var lib = zfold.screen.loadLibrary(gpa, io, screen_path, cfg.screen_type) catch |err|
        fail("screen library load ({s}): {s}", .{ screen_path, @errorName(err) });
    defer lib.deinit();

    // Build fixed target chains (receptor protein(s), optional DNA/RNA, optional fixed cofactors)
    var fixed_chains: std.ArrayList(zfold.boltz2.ChainInput) = .empty;
    defer fixed_chains.deinit(gpa);
    var fixed_ligands: std.ArrayList(zfold.ligand.Ligand) = .empty;
    defer {
        for (fixed_ligands.items) |*l| l.deinit();
        fixed_ligands.deinit(gpa);
    }

    const prot_spec_opt: ?[]const u8 = if (cfg.sequence) |s|
        s
    else if (cfg.fasta) |fp|
        try readFasta(arena, io, fp)
    else
        null;

    var primary_prot_seq: ?[]const u8 = null;
    if (prot_spec_opt) |pspec| {
        var it = std.mem.splitScalar(u8, pspec, ':');
        while (it.next()) |raw| {
            const s = std.mem.trim(u8, raw, " \t\r\n");
            if (s.len > 0) {
                if (primary_prot_seq == null) primary_prot_seq = s;
                try fixed_chains.append(gpa, .{ .protein = s });
            }
        }
    }
    if (cfg.dna) |dspec| {
        var it = std.mem.splitScalar(u8, dspec, ':');
        while (it.next()) |raw| {
            const s = std.mem.trim(u8, raw, " \t\r\n");
            if (s.len > 0) try fixed_chains.append(gpa, .{ .dna = s });
        }
    }
    if (cfg.rna) |rspec| {
        var it = std.mem.splitScalar(u8, rspec, ':');
        while (it.next()) |raw| {
            const s = std.mem.trim(u8, raw, " \t\r\n");
            if (s.len > 0) try fixed_chains.append(gpa, .{ .rna = s });
        }
    }
    try fixed_ligands.ensureTotalCapacity(gpa, cfg.smiles_list.len + cfg.ccd_list.len);
    for (cfg.smiles_list, 0..) |smi, idx| {
        var cid_buf: [16]u8 = undefined;
        const cid = try std.fmt.bufPrint(&cid_buf, "COF{d}", .{idx + 1});
        const lig = zfold.ligand.fromSmiles(gpa, smi, cid, cfg.seed +% idx) catch |err|
            fail("fixed SMILES ({s}): {s}", .{ smi, @errorName(err) });
        fixed_ligands.appendAssumeCapacity(lig);
        try fixed_chains.append(gpa, .{ .ligand = &fixed_ligands.items[fixed_ligands.items.len - 1] });
    }
    for (cfg.ccd_list, 0..) |code_or_path, idx| {
        const lig = zfold.ligand.loadCcd(gpa, io, code_or_path, cfg.ccd_dir, home, cfg.seed +% 1000 +% idx) catch |err|
            fail("fixed CCD ({s}): {s}", .{ code_or_path, @errorName(err) });
        fixed_ligands.appendAssumeCapacity(lig);
        try fixed_chains.append(gpa, .{ .ligand = &fixed_ligands.items[fixed_ligands.items.len - 1] });
    }
    if (fixed_chains.items.len == 0) {
        fail("--screen requires a fixed target (--sequence, --fasta, --dna, or --rna)", .{});
    }

    // Optional A3M MSA for primary target protein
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

    // Prepare output directories
    try std.Io.Dir.cwd().createDirPath(io, cfg.screen_out);
    const save_structs: bool = cfg.save_structures orelse (!cfg.genfree);
    const struct_dir = try std.fs.path.join(arena, &.{ cfg.screen_out, "structures" });
    if (save_structs and !cfg.genfree) {
        try std.Io.Dir.cwd().createDirPath(io, struct_dir);
    }

    var rows = try gpa.alloc(zfold.screen.ScreenScoreRow, lib.items.len);
    var n_rows_init: usize = 0;
    defer {
        for (rows[0..n_rows_init]) |*r| r.deinit(gpa);
        gpa.free(rows);
    }

    const eff_model_name: []const u8 = if (cfg.genfree)
        "boltz2"
    else if (cfg.model_set)
        cfg.model
    else
        "boltz2";

    var n_ok: usize = 0;
    var any_affinity = false;

    if (cfg.genfree) {
        // ====================================================================
        // Path A: Boltz-GenFree structure-generation-free ligand screening!
        // ====================================================================
        const recycles: u32 = if (cfg.recycles_set) cfg.recycles else 0;
        const b2_dir = cfg.boltz2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "boltz2" });
        const b2_path = try std.fs.path.join(arena, &.{ b2_dir, "model.safetensors" });
        const aff_path = cfg.boltz2_aff orelse try std.fs.path.join(arena, &.{ b2_dir, "affinity.safetensors" });

        // Optional fixed pocket crop mask from --crop-ref
        var ref_prot_mask: ?[]bool = null;
        defer if (ref_prot_mask) |m| gpa.free(m);
        if (cfg.crop_ref) |ref_path| {
            const max_prot = (zfold.affinity.CropConfig{}).max_tokens_protein;
            if (primary_prot_seq) |pseq| {
                if (pseq.len > max_prot) {
                    ref_prot_mask = zfold.screen.buildReferencePocketMask(gpa, io, ref_path, pseq, max_prot) catch |err|
                        fail("--crop-ref ({s}): {s}", .{ ref_path, @errorName(err) });
                    if (!cfg.quiet) {
                        var kept: usize = 0;
                        for (ref_prot_mask.?) |b| if (b) {
                            kept += 1;
                        };
                        std.debug.print("[screen/genfree] Precomputed pocket crop from {s}: {d}/{d} receptor residues\n", .{
                            ref_path, kept, pseq.len,
                        });
                    }
                }
            }
        }

        if (!cfg.quiet) {
            std.debug.print("[screen/genfree] Boltz-GenFree mode | target={d} chain(s) | library={d} candidate(s) | recycles={d} (zero diffusion)\n", .{
                fixed_chains.items.len, lib.items.len, recycles,
            });
        }

        const t_l0 = std.Io.Clock.awake.now(io);
        var b2_store = zfold.safetensors.Store.open(gpa, b2_path) catch |err|
            fail("Boltz-2 open ({s}): {s}", .{ b2_path, @errorName(err) });
        defer b2_store.deinit();
        var b2_model = zfold.boltz2.Boltz2.load(gpa, eng, &b2_store, cfg.bf16) catch |err|
            fail("Boltz-2 load: {s}", .{@errorName(err)});
        defer b2_model.deinit();

        var aff_store = zfold.safetensors.Store.open(gpa, aff_path) catch |err|
            fail("Boltz-2 affinity open ({s}): {s}", .{ aff_path, @errorName(err) });
        defer aff_store.deinit();
        var aff_model = zfold.affinity.AffinityModel.load(gpa, eng, &aff_store, false) catch |err|
            fail("Boltz-2 affinity load: {s}", .{@errorName(err)});
        defer aff_model.deinit();
        const t_l1 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet) {
            std.debug.print("      Loaded Boltz-2 + AffinityModel ONCE in {d:.0} ms\n", .{elapsedMs(t_l0, t_l1)});
        }

        var cur_chains: std.ArrayList(zfold.boltz2.ChainInput) = .empty;
        defer cur_chains.deinit(gpa);

        for (lib.items, 0..) |cand, ci| {
            const t_c0 = std.Io.Clock.awake.now(io);
            var row = zfold.screen.ScreenScoreRow{
                .id = try gpa.dupe(u8, cand.id),
                .kind = cand.kind,
                .value = try gpa.dupe(u8, cand.value),
            };

            if (cand.kind != .smiles and cand.kind != .ccd) {
                row.ok = false;
                row.err_msg = try gpa.dupe(u8, "genfree supports smiles/ccd ligands only");
                row.elapsed_ms = elapsedMs(t_c0, std.Io.Clock.awake.now(io));
                rows[ci] = row;
                n_rows_init = ci + 1;
                if (!cfg.quiet) std.debug.print("  [{d}/{d}] {s}: SKIP ({s})\n", .{ ci + 1, lib.items.len, cand.id, row.err_msg });
                continue;
            }

            var lig = (if (cand.kind == .smiles)
                zfold.ligand.fromSmiles(gpa, cand.value, "LIG", cfg.seed +% ci)
            else
                zfold.ligand.loadCcd(gpa, io, cand.value, cfg.ccd_dir, home, cfg.seed +% 1000 +% ci)) catch |err| {
                row.ok = false;
                row.err_msg = try std.fmt.allocPrint(gpa, "ligand_parse:{s}", .{@errorName(err)});
                row.elapsed_ms = elapsedMs(t_c0, std.Io.Clock.awake.now(io));
                rows[ci] = row;
                n_rows_init = ci + 1;
                if (!cfg.quiet) std.debug.print("  [{d}/{d}] {s}: ERROR ({s})\n", .{ ci + 1, lib.items.len, cand.id, row.err_msg });
                continue;
            };
            defer lig.deinit();

            cur_chains.clearRetainingCapacity();
            try cur_chains.appendSlice(gpa, fixed_chains.items);
            const lig_chain_idx: u32 = @intCast(cur_chains.items.len);
            try cur_chains.append(gpa, .{ .ligand = &lig });

            var full_keep_mask: ?[]bool = null;
            defer if (full_keep_mask) |m| gpa.free(m);
            if (ref_prot_mask) |pm| {
                // Count total tokens across cur_chains: first protein uses pm, all others kept
                var tot_toks: usize = 0;
                for (cur_chains.items) |ch| {
                    tot_toks += switch (ch) {
                        .protein => |s| s.len,
                        .dna => |s| s.len,
                        .rna => |s| s.len,
                        .ligand => |l| l.atoms.len,
                    };
                }
                const km = try gpa.alloc(bool, tot_toks);
                @memset(km, true);
                var off: usize = 0;
                var applied = false;
                for (cur_chains.items) |ch| {
                    const clen: usize = switch (ch) {
                        .protein => |s| s.len,
                        .dna => |s| s.len,
                        .rna => |s| s.len,
                        .ligand => |l| l.atoms.len,
                    };
                    if (!applied and ch == .protein and clen == pm.len) {
                        @memcpy(km[off .. off + clen], pm);
                        applied = true;
                    }
                    off += clen;
                }
                full_keep_mask = km;
            }

            var inp = (if (full_keep_mask) |km|
                zfold.boltz2.Boltz2Input.buildCropped(gpa, eng, cur_chains.items, if (msa_parsed) |*m| m else null, max_msa, null, km, null)
            else
                zfold.boltz2.Boltz2Input.buildComplex(gpa, eng, cur_chains.items, if (msa_parsed) |*m| m else null, max_msa, null)) catch |err| {
                row.ok = false;
                row.err_msg = try std.fmt.allocPrint(gpa, "featurize:{s}", .{@errorName(err)});
                row.elapsed_ms = elapsedMs(t_c0, std.Io.Clock.awake.now(io));
                rows[ci] = row;
                n_rows_init = ci + 1;
                if (!cfg.quiet) std.debug.print("  [{d}/{d}] {s}: ERROR ({s})\n", .{ ci + 1, lib.items.len, cand.id, row.err_msg });
                continue;
            };
            defer inp.deinit();

            var trunk = try b2_model.runTrunk(eng, &inp, recycles);
            defer trunk.deinit();

            var s_aff_owned: ?zfold.metal.Buffer = null;
            defer if (s_aff_owned) |b| b.deinit();
            const s_inputs_aff = if (inp.n_msa == 1)
                trunk.s_inputs
            else blk: {
                s_aff_owned = try b2_model.computeInputEmbed(eng, &inp, true);
                break :blk s_aff_owned.?;
            };

            const aff_res = try aff_model.predictGenFree(
                eng,
                &inp,
                s_inputs_aff,
                trunk.z_trunk,
                lig_chain_idx,
                lig.mol_weight,
                cfg.affinity_mw_correction,
                full_keep_mask != null,
            );

            row.has_affinity = true;
            row.affinity_pred_value = aff_res.pred_value;
            row.affinity_prob_binary = aff_res.prob_binary;
            row.ic50_uM = aff_res.ic50_uM;
            row.delta_g_kcal_mol = aff_res.delta_g_kcal_mol;
            row.mw = aff_res.mw;
            row.elapsed_ms = elapsedMs(t_c0, std.Io.Clock.awake.now(io));
            rows[ci] = row;
            n_rows_init = ci + 1;
            n_ok += 1;
            any_affinity = true;

            if (!cfg.quiet) {
                std.debug.print("  [{d}/{d}] {s: <18} | val={d: >7.4} | P(bind)={d:.4} | IC50={d: >9.4} uM | dG={d: >6.2} kcal/mol | {d:.0} ms\n", .{
                    ci + 1, lib.items.len, cand.id, aff_res.pred_value, aff_res.prob_binary, aff_res.ic50_uM, aff_res.delta_g_kcal_mol, row.elapsed_ms,
                });
            }
        }
    } else {
        // ====================================================================
        // Path B: Full-structure screening (Ligands, PPI/Peptides, DNA/RNA, Mixed)
        // ====================================================================
        const ScreenModel = enum { boltz2, esmfold2, protenix2, af3, chai1, bioemu2, sf2 };
        const mkind: ScreenModel = if (std.mem.eql(u8, eff_model_name, "boltz2"))
            .boltz2
        else if (std.mem.eql(u8, eff_model_name, "esmfold2") or std.mem.eql(u8, eff_model_name, "ef2"))
            .esmfold2
        else if (std.mem.eql(u8, eff_model_name, "protenix2") or std.mem.eql(u8, eff_model_name, "px2"))
            .protenix2
        else if (std.mem.eql(u8, eff_model_name, "af3"))
            .af3
        else if (std.mem.eql(u8, eff_model_name, "chai1"))
            .chai1
        else if (std.mem.eql(u8, eff_model_name, "bioemu2"))
            .bioemu2
        else if (isSf2ModelName(eff_model_name))
            .sf2
        else
            fail("--screen supports --model 155m/410m/850m/3b, af3, boltz2, esmfold2, protenix2, chai1, or bioemu2 (got '{s}')", .{eff_model_name});

        if (!cfg.quiet) {
            std.debug.print("[screen/fold] model={s} | target={d} chain(s) | library={d} candidate(s) | affinity={any} | save_cif={any}\n", .{
                @tagName(mkind), fixed_chains.items.len, lib.items.len, cfg.affinity, save_structs,
            });
        }

        const t_l0 = std.Io.Clock.awake.now(io);
        const LoadedModel = union(ScreenModel) {
            boltz2: struct { store: zfold.safetensors.Store, model: zfold.boltz2.Boltz2 },
            esmfold2: struct { esmc: zfold.esmc.Model, model: zfold.esmfold2.Model },
            protenix2: struct { model: zfold.protenix2.Model },
            af3: struct { model: zfold.af3.Model },
            chai1: struct { esm: zfold.esm2.Esm2Model, model: zfold.chai1.Model },
            bioemu2: struct { store: zfold.safetensors.Store, model: zfold.bioemu2.BioEmu2 },
            sf2: struct {
                e1: zfold.e1.Model,
                esmc: zfold.esmc.Model,
                model: zfold.sf2.Model,
                conf_trunk: ?zfold.sf2.Model,
                conf_head: ?zfold.confidence.ConfidenceHead,
            },

            fn deinit(self: *@This()) void {
                switch (self.*) {
                    .boltz2 => |*s| {
                        s.model.deinit();
                        s.store.deinit();
                    },
                    .esmfold2 => |*s| {
                        s.model.deinit();
                        s.esmc.deinit();
                    },
                    .protenix2 => |*s| s.model.deinit(),
                    .af3 => |*s| s.model.deinit(),
                    .chai1 => |*s| {
                        s.model.deinit();
                        s.esm.deinit();
                    },
                    .bioemu2 => |*s| {
                        s.model.deinit();
                        s.store.deinit();
                    },
                    .sf2 => |*s| {
                        if (s.conf_head) |*ch| ch.deinit();
                        if (s.conf_trunk) |*ct| ct.deinit();
                        s.model.deinit();
                        s.esmc.deinit();
                        s.e1.deinit();
                    },
                }
            }
        };

        var loaded: LoadedModel = switch (mkind) {
            .boltz2 => blk: {
                const b2_dir = cfg.boltz2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "boltz2" });
                const st_path = try std.fs.path.join(arena, &.{ b2_dir, "model.safetensors" });
                var store = try zfold.safetensors.Store.open(gpa, st_path);
                errdefer store.deinit();
                const model = try zfold.boltz2.Boltz2.load(gpa, eng, &store, cfg.bf16);
                break :blk .{ .boltz2 = .{ .store = store, .model = model } };
            },
            .esmfold2 => blk: {
                const cache_root = cfg.cache_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "simplefold2" });
                const esmc_dir = cfg.esmc_dir orelse try std.fs.path.join(arena, &.{ cache_root, "esmc-6b" });
                const ef2_dir = cfg.esmfold2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "esmfold2" });
                const ef2_path = try std.fs.path.join(arena, &.{ ef2_dir, "model.safetensors" });
                var esmc_m = try zfold.esmc.Model.load(gpa, eng, esmc_dir, cfg.bf16);
                errdefer esmc_m.deinit();
                const model = try zfold.esmfold2.Model.load(gpa, eng, ef2_path, cfg.bf16);
                break :blk .{ .esmfold2 = .{ .esmc = esmc_m, .model = model } };
            },
            .protenix2 => blk: {
                const px2_dir = cfg.protenix2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "protenix2" });
                const px2_path = try std.fs.path.join(arena, &.{ px2_dir, "model.safetensors" });
                const model = try zfold.protenix2.Model.load(gpa, eng, px2_path, cfg.bf16);
                break :blk .{ .protenix2 = .{ .model = model } };
            },
            .af3 => blk: {
                const af3_dir = cfg.af3_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "af3" });
                const af3_path = try std.fs.path.join(arena, &.{ af3_dir, "model.safetensors" });
                const model = try zfold.af3.Model.load(gpa, eng, af3_path, cfg.bf16);
                break :blk .{ .af3 = .{ .model = model } };
            },
            .chai1 => blk: {
                const chai_dir = cfg.chai1_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "chai1" });
                const chai_path = try std.fs.path.join(arena, &.{ chai_dir, "model.safetensors" });
                const esm_path = try std.fs.path.join(arena, &.{ chai_dir, "esm2_3b.safetensors" });
                var esm_m = try zfold.esm2.Esm2Model.load(gpa, eng, esm_path, cfg.bf16);
                errdefer esm_m.deinit();
                const model = try zfold.chai1.Model.load(gpa, eng, chai_path, cfg.bf16);
                break :blk .{ .chai1 = .{ .esm = esm_m, .model = model } };
            },
            .bioemu2 => blk: {
                const be2_dir = cfg.bioemu2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "bioemu2" });
                const st_path = try std.fs.path.join(arena, &.{ be2_dir, "model.safetensors" });
                var store = try zfold.safetensors.Store.open(gpa, st_path);
                errdefer store.deinit();
                const model = try zfold.bioemu2.BioEmu2.load(gpa, eng, &store, cfg.bf16);
                break :blk .{ .bioemu2 = .{ .store = store, .model = model } };
            },
            .sf2 => blk: {
                const cache_root = cfg.cache_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "simplefold2" });
                const e1_dir = cfg.e1_dir orelse try std.fs.path.join(arena, &.{ cache_root, "e1-600m" });
                const esmc_dir = cfg.esmc_dir orelse try std.fs.path.join(arena, &.{ cache_root, "esmc-6b" });
                const sf2_subdir = try std.fmt.allocPrint(arena, "simplefold2_{s}", .{eff_model_name});
                const sf2_dir = cfg.sf2_dir orelse try std.fs.path.join(arena, &.{ cache_root, sf2_subdir });
                const conf_dir = cfg.confidence_dir orelse try std.fs.path.join(arena, &.{ cache_root, "simplefold2_confidence" });

                var m_e1 = try zfold.e1.Model.load(gpa, eng, e1_dir);
                errdefer m_e1.deinit();
                var m_esmc = try zfold.esmc.Model.load(gpa, eng, esmc_dir, cfg.bf16);
                errdefer m_esmc.deinit();
                var m_sf2 = try zfold.sf2.Model.load(gpa, eng, sf2_dir, cfg.bf16);
                errdefer m_sf2.deinit();

                var c_trunk: ?zfold.sf2.Model = null;
                errdefer if (c_trunk) |*ct| ct.deinit();
                var c_head: ?zfold.confidence.ConfidenceHead = null;
                if (cfg.confidence) {
                    c_trunk = try zfold.sf2.Model.load(gpa, eng, conf_dir, cfg.bf16);
                    const head_path = try std.fs.path.join(arena, &.{ conf_dir, "confidence.safetensors" });
                    c_head = try zfold.confidence.ConfidenceHead.load(gpa, eng, head_path);
                }
                break :blk .{ .sf2 = .{ .e1 = m_e1, .esmc = m_esmc, .model = m_sf2, .conf_trunk = c_trunk, .conf_head = c_head } };
            },
        };
        defer loaded.deinit();

        // Optional one-time AffinityModel (+ Boltz2 trunk if primary model != boltz2)
        var aff_store_opt: ?zfold.safetensors.Store = null;
        defer if (aff_store_opt) |*s| s.deinit();
        var aff_model_opt: ?zfold.affinity.AffinityModel = null;
        defer if (aff_model_opt) |*m| m.deinit();
        var extra_b2_store: ?zfold.safetensors.Store = null;
        defer if (extra_b2_store) |*s| s.deinit();
        var extra_b2_model: ?zfold.boltz2.Boltz2 = null;
        defer if (extra_b2_model) |*m| m.deinit();

        if (cfg.affinity) {
            const b2_dir = cfg.boltz2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "boltz2" });
            const aff_path = cfg.boltz2_aff orelse try std.fs.path.join(arena, &.{ b2_dir, "affinity.safetensors" });
            aff_store_opt = try zfold.safetensors.Store.open(gpa, aff_path);
            aff_model_opt = try zfold.affinity.AffinityModel.load(gpa, eng, &aff_store_opt.?, false);
            if (mkind != .boltz2) {
                const b2_path = try std.fs.path.join(arena, &.{ b2_dir, "model.safetensors" });
                extra_b2_store = try zfold.safetensors.Store.open(gpa, b2_path);
                extra_b2_model = try zfold.boltz2.Boltz2.load(gpa, eng, &extra_b2_store.?, cfg.bf16);
            }
        }

        const t_l1 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet) {
            std.debug.print("      Loaded {s} weights ONCE in {d:.0} ms\n", .{ @tagName(mkind), elapsedMs(t_l0, t_l1) });
        }

        var cur_chains: std.ArrayList(zfold.boltz2.ChainInput) = .empty;
        defer cur_chains.deinit(gpa);

        for (lib.items, 0..) |cand, ci| {
            const t_c0 = std.Io.Clock.awake.now(io);
            var row = zfold.screen.ScreenScoreRow{
                .id = try gpa.dupe(u8, cand.id),
                .kind = cand.kind,
                .value = try gpa.dupe(u8, cand.value),
            };

            var cand_lig_opt: ?zfold.ligand.Ligand = null;
            defer if (cand_lig_opt) |*l| l.deinit();

            cur_chains.clearRetainingCapacity();
            try cur_chains.appendSlice(gpa, fixed_chains.items);
            const cand_chain_idx: u32 = @intCast(cur_chains.items.len);

            switch (cand.kind) {
                .protein => try cur_chains.append(gpa, .{ .protein = cand.value }),
                .dna => try cur_chains.append(gpa, .{ .dna = cand.value }),
                .rna => try cur_chains.append(gpa, .{ .rna = cand.value }),
                .smiles, .ccd => {
                    const lig = (if (cand.kind == .smiles)
                        zfold.ligand.fromSmiles(gpa, cand.value, "LIG", cfg.seed +% ci)
                    else
                        zfold.ligand.loadCcd(gpa, io, cand.value, cfg.ccd_dir, home, cfg.seed +% 1000 +% ci)) catch |err| {
                        row.ok = false;
                        row.err_msg = try std.fmt.allocPrint(gpa, "ligand_parse:{s}", .{@errorName(err)});
                        row.elapsed_ms = elapsedMs(t_c0, std.Io.Clock.awake.now(io));
                        rows[ci] = row;
                        n_rows_init = ci + 1;
                        if (!cfg.quiet) std.debug.print("  [{d}/{d}] {s}: ERROR ({s})\n", .{ ci + 1, lib.items.len, cand.id, row.err_msg });
                        continue;
                    };
                    cand_lig_opt = lig;
                    try cur_chains.append(gpa, .{ .ligand = &cand_lig_opt.? });
                },
            }

            var out_coords: []f32 = &.{};
            defer if (out_coords.len > 0) gpa.free(out_coords);
            var out_plddt: ?[]f32 = null;
            defer if (out_plddt) |p| gpa.free(p);
            var out_atoms: []zfold.boltz2.AtomRecord = &.{};
            defer if (out_atoms.len > 0) gpa.free(out_atoms);

            const cand_seed = cfg.seed +% ci;
            switch (loaded) {
                .boltz2 => |*s| {
                    var inp = try zfold.boltz2.Boltz2Input.buildComplex(gpa, eng, cur_chains.items, if (msa_parsed) |*m| m else null, max_msa, null);
                    defer inp.deinit();
                    var trunk = try s.model.runTrunk(eng, &inp, cfg.recycles);
                    defer trunk.deinit();
                    var dc = try s.model.runDiffusionConditioning(eng, &inp, &trunk);
                    defer dc.deinit();
                    out_coords = try s.model.sample(eng, &inp, &trunk, &dc, cfg.steps, cand_seed, zfold.boltz2.default_noise_scale, cfg.step_scale orelse zfold.boltz2.default_step_scale);
                    var conf = try s.model.runConfidence(eng, &inp, &trunk, out_coords);
                    defer conf.deinit();
                    row.ranking_score = conf.ranking_score;
                    row.mean_plddt = conf.mean_plddt;
                    row.ptm = conf.ptm;
                    row.iptm = conf.iptm;
                    row.ligand_iptm = conf.ligand_iptm;
                    row.ipsae = conf.ipsae;
                    row.pdockq2 = conf.pdockq2;
                    row.lis = conf.lis;
                    out_plddt = try gpa.dupe(f32, conf.plddt_atom);
                    out_atoms = try gpa.dupe(zfold.boltz2.AtomRecord, inp.atoms);

                    if (aff_model_opt) |*am| {
                        if (cand_lig_opt) |*clig| {
                            var crop = try zfold.affinity.cropPocket(gpa, cur_chains.items, inp.atoms, out_coords, cand_chain_idx, .{});
                            defer crop.deinit();
                            if (!crop.was_cropped) {
                                var s_aff_owned: ?zfold.metal.Buffer = null;
                                defer if (s_aff_owned) |b| b.deinit();
                                const s_aff = if (inp.n_msa == 1) trunk.s_inputs else blk: {
                                    s_aff_owned = try s.model.computeInputEmbed(eng, &inp, true);
                                    break :blk s_aff_owned.?;
                                };
                                const ares = try am.predict(eng, &inp, s_aff, trunk.z_trunk, out_coords, cand_chain_idx, clig.mol_weight, cfg.affinity_mw_correction, false);
                                row.has_affinity = true;
                                row.affinity_pred_value = ares.pred_value;
                                row.affinity_prob_binary = ares.prob_binary;
                                row.ic50_uM = ares.ic50_uM;
                                row.delta_g_kcal_mol = ares.delta_g_kcal_mol;
                                row.mw = ares.mw;
                                any_affinity = true;
                            } else {
                                var cinp = try zfold.boltz2.Boltz2Input.buildCropped(gpa, eng, cur_chains.items, if (msa_parsed) |*m| m else null, max_msa, null, crop.keep_mask, null);
                                defer cinp.deinit();
                                var ctrunk = try s.model.runTrunk(eng, &cinp, cfg.recycles);
                                defer ctrunk.deinit();
                                var s_aff_owned: ?zfold.metal.Buffer = null;
                                defer if (s_aff_owned) |b| b.deinit();
                                const s_aff = if (cinp.n_msa == 1) ctrunk.s_inputs else blk: {
                                    s_aff_owned = try s.model.computeInputEmbed(eng, &cinp, true);
                                    break :blk s_aff_owned.?;
                                };
                                const mapped_c = try zfold.affinity.mapCoordsToBoltz2(gpa, &cinp, inp.atoms, out_coords);
                                defer gpa.free(mapped_c);
                                const ares = try am.predict(eng, &cinp, s_aff, ctrunk.z_trunk, mapped_c, cand_chain_idx, clig.mol_weight, cfg.affinity_mw_correction, true);
                                row.has_affinity = true;
                                row.affinity_pred_value = ares.pred_value;
                                row.affinity_prob_binary = ares.prob_binary;
                                row.ic50_uM = ares.ic50_uM;
                                row.delta_g_kcal_mol = ares.delta_g_kcal_mol;
                                row.mw = ares.mw;
                                any_affinity = true;
                            }
                        }
                    }
                },
                .esmfold2 => |*s| {
                    var inp = try zfold.esmfold2.Ef2Input.build(gpa, eng, cur_chains.items);
                    defer inp.deinit();
                    var trunk = try s.model.runTrunk(eng, &s.esmc, &inp, cfg.recycles);
                    defer trunk.deinit();
                    var prep = try s.model.prepareDiffusion(eng, &inp, &trunk);
                    defer prep.deinit();
                    const ef2_steps = if (cfg.steps_set) cfg.steps else zfold.esmfold2.default_steps;
                    out_coords = try s.model.sample(eng, &inp, &prep, ef2_steps, cand_seed, cfg.step_scale orelse zfold.esmfold2.default_step_scale);
                    var conf = try s.model.runConfidence(eng, &inp, &trunk, out_coords);
                    defer conf.deinit();
                    row.mean_plddt = conf.mean_plddt;
                    row.ptm = conf.ptm;
                    row.iptm = conf.iptm;
                    row.ipsae = conf.ipsae;
                    row.pdockq2 = conf.pdockq2;
                    row.lis = conf.lis;
                    row.ranking_score = 0.8 * conf.iptm + 0.2 * conf.ptm;
                    out_plddt = try gpa.dupe(f32, conf.plddt_atom);
                    out_atoms = try gpa.dupe(zfold.boltz2.AtomRecord, inp.atom_records);
                },
                .protenix2 => |*s| {
                    const msa_ptrs = try gpa.alloc(?*const zfold.msa.Msa, cur_chains.items.len);
                    defer gpa.free(msa_ptrs);
                    for (cur_chains.items, 0..) |_, mci| {
                        msa_ptrs[mci] = if (mci == 0 and msa_parsed != null) &msa_parsed.? else null;
                    }
                    var inp = try zfold.protenix2.Px2Input.build(gpa, eng, cur_chains.items, if (msa_parsed != null) msa_ptrs else null, max_msa);
                    defer inp.deinit();
                    var trunk = try s.model.runTrunk(eng, &inp, cfg.recycles);
                    defer trunk.deinit();
                    var prep = try s.model.prepareDiffusion(eng, &inp, &trunk);
                    defer prep.deinit();
                    const px_steps = if (cfg.steps_set) cfg.steps else zfold.protenix2.default_steps;
                    out_coords = try s.model.sample(eng, &inp, &prep, px_steps, cand_seed, cfg.step_scale orelse zfold.protenix2.default_step_scale);
                    var conf = try s.model.runConfidence(eng, &inp, &trunk, out_coords);
                    defer conf.deinit();
                    row.mean_plddt = conf.mean_plddt;
                    row.ptm = conf.ptm;
                    row.iptm = conf.iptm;
                    row.ipsae = conf.ipsae;
                    row.pdockq2 = conf.pdockq2;
                    row.lis = conf.lis;
                    row.ranking_score = 0.8 * conf.iptm + 0.2 * conf.ptm;
                    out_plddt = try gpa.dupe(f32, conf.plddt_atom);
                    out_atoms = try gpa.dupe(zfold.boltz2.AtomRecord, inp.atom_records);
                },
                .af3 => |*s| {
                    const msa_ptrs = try gpa.alloc(?*const zfold.msa.Msa, cur_chains.items.len);
                    defer gpa.free(msa_ptrs);
                    for (cur_chains.items, 0..) |_, mci| {
                        msa_ptrs[mci] = if (mci == 0 and msa_parsed != null) &msa_parsed.? else null;
                    }
                    var inp = try zfold.af3.Af3Input.build(gpa, eng, cur_chains.items, if (msa_parsed != null) msa_ptrs else null, max_msa);
                    defer inp.deinit();
                    var trunk = try s.model.runTrunk(eng, &inp, cfg.recycles);
                    defer trunk.deinit();
                    var prep = try s.model.prepareDiffusion(eng, &inp, &trunk);
                    defer prep.deinit();
                    const af3_steps = if (cfg.steps_set) cfg.steps else zfold.af3.default_steps;
                    out_coords = try s.model.sample(eng, &inp, &prep, af3_steps, cand_seed, cfg.step_scale orelse zfold.af3.default_step_scale);
                    var conf = try s.model.runConfidence(eng, &inp, &trunk, out_coords);
                    defer conf.deinit();
                    row.mean_plddt = conf.mean_plddt;
                    row.ptm = conf.ptm;
                    row.iptm = conf.iptm;
                    row.ipsae = conf.ipsae;
                    row.pdockq2 = conf.pdockq2;
                    row.lis = conf.lis;
                    row.ranking_score = 0.8 * conf.iptm + 0.2 * conf.ptm;
                    out_plddt = try gpa.dupe(f32, conf.plddt_atom);
                    out_atoms = try gpa.dupe(zfold.boltz2.AtomRecord, inp.atom_records);
                },
                .chai1 => |*s| {
                    const msa_ptrs = try gpa.alloc(?*const zfold.msa.Msa, cur_chains.items.len);
                    defer gpa.free(msa_ptrs);
                    for (cur_chains.items, 0..) |_, mci| {
                        msa_ptrs[mci] = if (mci == 0 and msa_parsed != null) &msa_parsed.? else null;
                    }
                    var inp = try zfold.chai1.ChaiInput.build(gpa, eng, &s.model, &s.esm, cur_chains.items, if (msa_parsed != null) msa_ptrs else null, max_msa);
                    defer inp.deinit();
                    var trunk = try s.model.runTrunk(eng, &inp, cfg.recycles);
                    defer trunk.deinit();
                    var prep = try s.model.prepareDiffusion(eng, &inp, &trunk);
                    defer prep.deinit();
                    const ch_steps = if (cfg.steps_set) cfg.steps else zfold.chai1.default_steps;
                    out_coords = try s.model.sample(eng, &inp, &prep, ch_steps, cand_seed);
                    var conf = try s.model.runConfidence(eng, &inp, &trunk, out_coords);
                    defer conf.deinit();
                    row.mean_plddt = conf.mean_plddt;
                    row.ptm = conf.ptm;
                    row.iptm = conf.iptm;
                    row.ipsae = conf.ipsae;
                    row.pdockq2 = conf.pdockq2;
                    row.lis = conf.lis;
                    row.ranking_score = 0.8 * conf.iptm + 0.2 * conf.ptm;
                    out_plddt = try gpa.dupe(f32, conf.plddt_atom);
                    out_atoms = try gpa.dupe(zfold.boltz2.AtomRecord, inp.atom_records);
                },
                .bioemu2 => |*s| {
                    var inp = try zfold.boltz2.Boltz2Input.buildComplex(gpa, eng, cur_chains.items, if (msa_parsed) |*m| m else null, max_msa, null);
                    defer inp.deinit();
                    var trunk = try s.model.runTrunk(eng, &inp, cfg.bioemu2_mode, cfg.recycles);
                    defer trunk.deinit();
                    var ctx = try s.model.buildStaticContext(eng, &inp, &trunk);
                    defer ctx.deinit();
                    out_coords = try s.model.sample(eng, &inp, &ctx, cfg.steps, cand_seed, zfold.bioemu2.default_noise_scale, cfg.step_scale orelse cfg.bioemu2_mode.defaultStepScale());
                    out_atoms = try gpa.dupe(zfold.boltz2.AtomRecord, inp.atoms);
                },
                .sf2 => |*s| {
                    const seq_joined = joinProteinChains(gpa, cur_chains.items) catch {
                        row.ok = false;
                        row.err_msg = try gpa.dupe(u8, "sf2_protein_only");
                        row.elapsed_ms = elapsedMs(t_c0, std.Io.Clock.awake.now(io));
                        rows[ci] = row;
                        n_rows_init = ci + 1;
                        if (!cfg.quiet) std.debug.print("  [{d}/{d}] {s}: SKIP (SimpleFold2 supports protein/peptide PPI only)\n", .{ ci + 1, lib.items.len, cand.id });
                        continue;
                    };
                    defer gpa.free(seq_joined);
                    var pf = try zfold.featurize.buildProtein(gpa, seq_joined);
                    defer pf.deinit();
                    const e1_raw = try s.e1.embedProtein(gpa, eng, &pf, null);
                    defer gpa.free(e1_raw);
                    const esmc_raw = try s.esmc.embedProtein(gpa, eng, &pf);
                    defer gpa.free(esmc_raw);
                    out_coords = try s.model.sample(gpa, eng, &pf, e1_raw, esmc_raw, .{
                        .num_steps = cfg.steps,
                        .seed = cand_seed,
                        .quiet = true,
                    });
                    out_atoms = try pfToAtomRecords(gpa, &pf);

                    if (s.conf_trunk) |*ct| {
                        if (s.conf_head) |*ch| {
                            const coords_arr = [_][]const f32{out_coords};
                            var lat = try ct.forwardConfidenceLatents(gpa, eng, &pf, e1_raw, esmc_raw, &coords_arr);
                            defer lat.deinit();
                            var cm = try ch.score(gpa, eng, &pf, lat.s_trunk, lat.flow_latents[0], out_coords);
                            defer cm.deinit();
                            row.ranking_score = cm.ranking_score;
                            row.mean_plddt = cm.mean_plddt;
                            row.ptm = cm.ptm;
                            row.iptm = cm.iptm;
                            row.ipsae = cm.ipsae;
                            row.pdockq2 = cm.pdockq2;
                            row.lis = cm.lis;
                            out_plddt = try gpa.dupe(f32, cm.plddt_atom);
                        }
                    }
                },
            }

            // Cross-model affinity scoring (reusing preloaded extra_b2_model + aff_model_opt!)
            if (mkind != .boltz2 and aff_model_opt != null and extra_b2_model != null and cand_lig_opt != null) {
                const clig = &cand_lig_opt.?;
                const b2m = &extra_b2_model.?;
                const am = &aff_model_opt.?;
                var crop = try zfold.affinity.cropPocket(gpa, cur_chains.items, out_atoms, out_coords, cand_chain_idx, .{});
                defer crop.deinit();
                var cinp = try zfold.boltz2.Boltz2Input.buildCropped(gpa, eng, cur_chains.items, if (msa_parsed) |*m| m else null, max_msa, null, crop.keep_mask, null);
                defer cinp.deinit();
                var ctrunk = try b2m.runTrunk(eng, &cinp, cfg.recycles);
                defer ctrunk.deinit();
                var s_aff_owned: ?zfold.metal.Buffer = null;
                defer if (s_aff_owned) |b| b.deinit();
                const s_aff = if (cinp.n_msa == 1) ctrunk.s_inputs else blk: {
                    s_aff_owned = try b2m.computeInputEmbed(eng, &cinp, true);
                    break :blk s_aff_owned.?;
                };
                const mapped_c = try zfold.affinity.mapCoordsToBoltz2(gpa, &cinp, out_atoms, out_coords);
                defer gpa.free(mapped_c);
                const ares = try am.predict(eng, &cinp, s_aff, ctrunk.z_trunk, mapped_c, cand_chain_idx, clig.mol_weight, cfg.affinity_mw_correction, crop.was_cropped);
                row.has_affinity = true;
                row.affinity_pred_value = ares.pred_value;
                row.affinity_prob_binary = ares.prob_binary;
                row.ic50_uM = ares.ic50_uM;
                row.delta_g_kcal_mol = ares.delta_g_kcal_mol;
                row.mw = ares.mw;
                any_affinity = true;
            }

            // PoseBusters physical/chemical validity check for ligand candidates
            if (cand_lig_opt) |*clig| {
                const pb = try zfold.posebusters.evaluateComplex(gpa, out_atoms, out_coords, clig, cand_chain_idx);
                row.has_pb = true;
                row.pb_valid = pb.isPbValid();
                row.pb_passed = pb.passedCount();
            }

            if (save_structs) {
                const safe_id = try zfold.screen.sanitizeId(gpa, cand.id);
                defer gpa.free(safe_id);
                const fname = try std.fmt.allocPrint(gpa, "{s}.cif", .{safe_id});
                defer gpa.free(fname);
                const spath = try std.fs.path.join(gpa, &.{ struct_dir, fname });
                errdefer gpa.free(spath);
                try zfold.cif_writer.writeAtomRecordsStructure(io, spath, out_atoms, out_coords, out_plddt);
                row.structure_path = spath;
            }

            row.elapsed_ms = elapsedMs(t_c0, std.Io.Clock.awake.now(io));
            rows[ci] = row;
            n_rows_init = ci + 1;
            n_ok += 1;

            if (!cfg.quiet) {
                if (row.has_affinity) {
                    std.debug.print("  [{d}/{d}] {s: <18} ({s: <7}) | pLDDT={d: >5.1} | ipTM={d:.4} | PB={d}/10 | val={d: >7.4} P(bind)={d:.3} | {d:.2} s\n", .{
                        ci + 1, lib.items.len, cand.id, @tagName(cand.kind), row.mean_plddt, row.iptm, row.pb_passed, row.affinity_pred_value, row.affinity_prob_binary, row.elapsed_ms / 1000.0,
                    });
                } else if (row.ipsae > 0.0) {
                    std.debug.print("  [{d}/{d}] {s: <18} ({s: <7}) | pLDDT={d: >5.1} | ipTM={d:.4} | ipSAE={d:.4} | pDockQ2={d:.4} | LIS={d:.4} | {d:.2} s\n", .{
                        ci + 1, lib.items.len, cand.id, @tagName(cand.kind), row.mean_plddt, row.iptm, row.ipsae, row.pdockq2, row.lis, row.elapsed_ms / 1000.0,
                    });
                } else {
                    std.debug.print("  [{d}/{d}] {s: <18} ({s: <7}) | pLDDT={d: >5.1} | pTM={d:.4} | ipTM={d:.4} | rank={d:.4} | {d:.2} s\n", .{
                        ci + 1, lib.items.len, cand.id, @tagName(cand.kind), row.mean_plddt, row.ptm, row.iptm, row.ranking_score, row.elapsed_ms / 1000.0,
                    });
                }
            }
        }
    }

    zfold.screen.sortResults(rows, any_affinity);

    const csv_path = try std.fs.path.join(arena, &.{ cfg.screen_out, "scores.csv" });
    const json_path = try std.fs.path.join(arena, &.{ cfg.screen_out, "screen_summary.json" });
    const total_s = elapsedMs(t_start, std.Io.Clock.awake.now(io)) / 1000.0;

    try zfold.screen.writeScoresCsv(io, csv_path, rows);
    try zfold.screen.writeSummaryJson(io, json_path, eff_model_name, cfg.genfree, lib.items.len, n_ok, total_s, rows);

    if (!cfg.quiet) {
        std.debug.print("\n[screen] Top ranked hits ({d}/{d} succeeded in {d:.2} s):\n", .{ n_ok, lib.items.len, total_s });
        const top_n = @min(rows.len, 10);
        for (rows[0..top_n], 0..) |r, ri| {
            if (!r.ok) continue;
            if (r.has_affinity) {
                std.debug.print("  #{d: >2} {s: <18} | val={d: >7.4} | P(bind)={d:.4} | IC50={d: >9.4} uM | dG={d: >6.2} kcal/mol\n", .{
                    ri + 1, r.id, r.affinity_pred_value, r.affinity_prob_binary, r.ic50_uM, r.delta_g_kcal_mol,
                });
            } else {
                std.debug.print("  #{d: >2} {s: <18} ({s: <7}) | ipTM={d:.4} | rank={d:.4} | pLDDT={d: >5.1} | pTM={d:.4}\n", .{
                    ri + 1, r.id, @tagName(r.kind), r.iptm, r.ranking_score, r.mean_plddt, r.ptm,
                });
            }
        }
        std.debug.print("Wrote {s} and {s}\n", .{ csv_path, json_path });
    }
}

/// Multi-Model Cross-Execution & Structural Consensus Ranking (`--model af3,boltz2,...` or YAML `models:`).
fn runMultiModelEnsemble(
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    eng: *zfold.gpu.Engine,
    cfg: *const Config,
    home: []const u8,
    sf2_cache_env: ?[]const u8,
    t_start: std.Io.Timestamp,
) !void {
    var model_names: std.ArrayList([]const u8) = .empty;
    var mit = std.mem.splitScalar(u8, cfg.model, ',');
    while (mit.next()) |raw| {
        const tr = std.mem.trim(u8, raw, " \t\r\n");
        if (tr.len > 0) try model_names.append(arena, tr);
    }
    if (model_names.items.len == 0) fail("empty --model list", .{});

    const out_dir = if (cfg.ensemble_out_set)
        cfg.ensemble_out
    else if (cfg.out_set and !std.mem.endsWith(u8, cfg.out_path, ".cif") and !std.mem.endsWith(u8, cfg.out_path, ".pdb"))
        cfg.out_path
    else
        cfg.ensemble_out;
    try std.Io.Dir.cwd().createDirPath(io, out_dir);

    if (!cfg.quiet) {
        std.debug.print("\n[ensemble] Running {d} models sequentially -> {s}/\n", .{ model_names.items.len, out_dir });
    }

    const outcomes = try gpa.alloc(zfold.ensemble.ModelOutcome, model_names.items.len);
    var n_init: usize = 0;
    defer {
        for (outcomes[0..n_init]) |*o| o.deinit(gpa);
        gpa.free(outcomes);
    }

    const jsonFloat = struct {
        fn get(v: zfold.input_spec.Value, key: []const u8) ?f64 {
            if (v.get(key)) |fv| return fv.asFloat();
            return null;
        }
    }.get;

    for (model_names.items, 0..) |mname, mi| {
        const t_m0 = std.Io.Clock.awake.now(io);
        const safe_m = try zfold.screen.sanitizeId(arena, mname);
        const cif_name = try std.fmt.allocPrint(arena, "{s}.cif", .{safe_m});
        const json_name = try std.fmt.allocPrint(arena, "{s}.json", .{safe_m});
        const spath = try std.fs.path.join(arena, &.{ out_dir, cif_name });
        const jpath = try std.fs.path.join(arena, &.{ out_dir, json_name });

        if (!cfg.quiet) {
            std.debug.print("\n=== [ensemble {d}/{d}] Model: {s} ===\n", .{ mi + 1, model_names.items.len, mname });
        }

        var sub_cfg = cfg.*;
        sub_cfg.model = mname;
        sub_cfg.out_path = spath;
        sub_cfg.out_set = true;
        sub_cfg.json_summary = jpath;
        // Enable confidence automatically for SimpleFold2 models in ensemble mode
        if (isSf2ModelName(mname)) sub_cfg.confidence = true;
        // Reset per-model GPU weight counter cleanly
        eng.weight_bytes = 0;

        var outcome: zfold.ensemble.ModelOutcome = .{
            .model_name = mname,
            .structure_path = try gpa.dupe(u8, spath),
        };

        dispatchSingleModel(arena, gpa, io, eng, &sub_cfg, home, sf2_cache_env, t_m0) catch |err| {
            outcome.ok = false;
            outcome.err_msg = try gpa.dupe(u8, @errorName(err));
            outcome.elapsed_s = elapsedMs(t_m0, std.Io.Clock.awake.now(io)) / 1000.0;
            outcomes[mi] = outcome;
            n_init = mi + 1;
            if (!cfg.quiet) std.debug.print("[ensemble] {s} FAILED: {s}\n", .{ mname, @errorName(err) });
            continue;
        };

        outcome.elapsed_s = elapsedMs(t_m0, std.Io.Clock.awake.now(io)) / 1000.0;

        // Parse per-model JSON summary for uniform metrics
        if (std.Io.Dir.cwd().readFileAlloc(io, jpath, arena, .unlimited)) |jtxt| {
            if (zfold.input_spec.parseJson(arena, jtxt)) |jroot| {
                if (jroot.get("n_chains")) |nc| if (nc.asInt()) |iv| {
                    outcome.n_chains = @intCast(@max(iv, 0));
                };
                if (jroot.get("n_atoms")) |na| if (na.asInt()) |iv| {
                    outcome.n_atoms = @intCast(@max(iv, 0));
                };
                // Top-level metrics (AF3, AF2, OpenFold, ESMFold2, Protenix-2, Chai-1)
                var src_obj = jroot;
                if (jroot.get("samples")) |sv| {
                    if (sv.asArray()) |sarr| {
                        if (sarr.len > 0 and sarr[0] == .object) src_obj = sarr[0];
                    }
                }
                if (jsonFloat(src_obj, "mean_plddt")) |v| outcome.mean_plddt = @floatCast(v);
                if (jsonFloat(src_obj, "ptm")) |v| outcome.ptm = @floatCast(v);
                if (jsonFloat(src_obj, "iptm")) |v| outcome.iptm = @floatCast(v);
                if (jsonFloat(src_obj, "ipsae")) |v| outcome.ipsae = @floatCast(v);
                if (jsonFloat(src_obj, "pdockq2")) |v| outcome.pdockq2 = @floatCast(v);
                if (jsonFloat(src_obj, "lis")) |v| outcome.lis = @floatCast(v);
                if (jsonFloat(jroot, "affinity_pred_value")) |v| {
                    outcome.has_affinity = true;
                    outcome.affinity_pred_value = @floatCast(v);
                }
                if (jsonFloat(jroot, "affinity_prob_binary")) |v| outcome.affinity_prob_binary = @floatCast(v);
                if (jsonFloat(jroot, "ic50_uM")) |v| outcome.ic50_uM = v;
                if (jsonFloat(jroot, "delta_g_kcal_mol")) |v| outcome.delta_g_kcal_mol = v;
                // Also support nested {"affinity": {"pred_value": ..., "prob_binary": ..., ...}}
                if (jroot.get("affinity")) |aff_obj| {
                    if (aff_obj == .object) {
                        if (jsonFloat(aff_obj, "pred_value")) |v| {
                            outcome.has_affinity = true;
                            outcome.affinity_pred_value = @floatCast(v);
                        }
                        if (jsonFloat(aff_obj, "prob_binary")) |v| outcome.affinity_prob_binary = @floatCast(v);
                        if (jsonFloat(aff_obj, "ic50_uM")) |v| outcome.ic50_uM = v;
                        if (jsonFloat(aff_obj, "delta_g_kcal_mol")) |v| outcome.delta_g_kcal_mol = v;
                    }
                }
            } else |_| {}
        } else |_| {}

        // Extract canonical representative backbone coords (CA / C1') from written mmCIF for pairwise TM-score / RMSD
        if (zfold.structure_io.readStructureFile(gpa, io, spath)) |parsed_val| {
            var parsed = parsed_val;
            defer parsed.deinit();
            const rc = try parsed.toRecordsAndCoords(gpa);
            defer gpa.free(rc.records);
            defer gpa.free(rc.coords);
            outcome.rep_coords = try zfold.ensemble.extractRepCoords(gpa, rc.records, rc.coords);
            if (outcome.n_atoms == 0) outcome.n_atoms = @intCast(rc.records.len);
        } else |_| {}

        outcomes[mi] = outcome;
        n_init = mi + 1;
    }

    var rep = try zfold.ensemble.computeConsensus(gpa, outcomes);
    defer rep.deinit();

    // Copy #1 consensus-ranked structure to `<out_dir>/best.cif` (and to `-o` if explicitly a `.cif` path)
    if (rep.order.len > 0 and outcomes[rep.order[0]].ok) {
        const best_src = outcomes[rep.order[0]].structure_path;
        if (std.Io.Dir.cwd().readFileAlloc(io, best_src, gpa, .unlimited)) |raw_best| {
            defer gpa.free(raw_best);
            const best_dst = try std.fs.path.join(arena, &.{ out_dir, "best.cif" });
            const bf = try std.Io.Dir.cwd().createFile(io, best_dst, .{});
            defer bf.close(io);
            try bf.writeStreamingAll(io, raw_best);

            if (cfg.out_set and (std.mem.endsWith(u8, cfg.out_path, ".cif") or std.mem.endsWith(u8, cfg.out_path, ".pdb"))) {
                try ensureParentDir(io, cfg.out_path);
                if (std.mem.endsWith(u8, cfg.out_path, ".pdb")) {
                    var parsed_best = try zfold.structure_io.readStructureFile(gpa, io, best_src);
                    defer parsed_best.deinit();
                    const rc_best = try parsed_best.toRecordsAndCoords(gpa);
                    defer gpa.free(rc_best.records);
                    defer gpa.free(rc_best.coords);
                    try zfold.cif_writer.writeAtomRecordsStructure(io, cfg.out_path, rc_best.records, rc_best.coords, null);
                } else {
                    const of = try std.Io.Dir.cwd().createFile(io, cfg.out_path, .{});
                    defer of.close(io);
                    try of.writeStreamingAll(io, raw_best);
                }
            }
        } else |_| {}
    }

    const total_s = elapsedMs(t_start, std.Io.Clock.awake.now(io)) / 1000.0;
    const csv_path = try std.fs.path.join(arena, &.{ out_dir, "ensemble_ranking.csv" });
    const sum_path = try std.fs.path.join(arena, &.{ out_dir, "ensemble_summary.json" });
    try zfold.ensemble.writeRankingCsv(io, csv_path, outcomes, &rep);
    try zfold.ensemble.writeSummaryJson(io, sum_path, outcomes, &rep, total_s);

    if (!cfg.quiet) {
        zfold.ensemble.printSummaryTable(outcomes, &rep);
        std.debug.print("\nWrote {s}, {s}, and {s}/best.cif in {d:.2} s total.\n", .{ csv_path, sum_path, out_dir, total_s });
    }
}

/// Standalone Protein Language Model embedding extractor (`--model esmc` [ESMC-6B], `--model esm2` [ESM2-3B], `--model e1` [E1-600M]).
fn runStandalonePlm(
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    eng: *zfold.gpu.Engine,
    cfg: *const Config,
    home: []const u8,
    sf2_cache_env: ?[]const u8,
    t_start: std.Io.Timestamp,
) !void {
    const seq_spec: []const u8 = if (cfg.sequence) |s|
        s
    else if (cfg.fasta) |fp|
        try readFasta(arena, io, fp)
    else
        fail("Standalone PLM ({s}) requires --sequence, --fasta, or --embed-batch", .{cfg.model});

    // Concatenate or strip ':' to obtain protein residue sequence
    var clean: std.ArrayList(u8) = .empty;
    for (seq_spec) |ch| {
        if (ch != ':' and !std.ascii.isWhitespace(ch)) try clean.append(arena, std.ascii.toUpper(ch));
    }
    const seq = try clean.toOwnedSlice(arena);
    if (seq.len == 0) fail("empty sequence", .{});

    const emb_path = try resolveEmbOutPath(arena, cfg);
    const cache_root = cfg.cache_dir orelse (sf2_cache_env orelse try std.fs.path.join(arena, &.{ home, ".cache", "simplefold2" }));

    var single: []f32 = undefined;
    var dim: u32 = 0;

    if (std.mem.eql(u8, cfg.model, "esmc")) {
        const esmc_dir = cfg.esmc_dir orelse try std.fs.path.join(arena, &.{ cache_root, "esmc-6b" });
        const t0 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet) std.debug.print("[1/2] Loading ESMC-6B ({s})...\n", .{esmc_dir});
        var m = try zfold.esmc.Model.load(gpa, eng, esmc_dir, cfg.bf16);
        defer m.deinit();
        const t1 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet) std.debug.print("[2/2] Embedding L={d} with ESMC-6B (load {d:.0} ms)...\n", .{ seq.len, elapsedMs(t0, t1) });
        const raw = try m.embedSequence(gpa, eng, seq);
        defer gpa.free(raw);
        dim = zfold.esmc.d_model;
        single = try gpa.alloc(f32, seq.len * dim);
        for (0..seq.len) |pos| {
            @memcpy(single[pos * dim ..][0..dim], raw[(pos * zfold.esmc.out_layers + (zfold.esmc.out_layers - 1)) * dim ..][0..dim]);
        }
    } else if (std.mem.eql(u8, cfg.model, "esm2")) {
        const chai_dir = cfg.chai1_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "chai1" });
        const esm_path = try std.fs.path.join(arena, &.{ chai_dir, "esm2_3b.safetensors" });
        const t0 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet) std.debug.print("[1/2] Loading ESM2-3B ({s})...\n", .{esm_path});
        var m = try zfold.esm2.Esm2Model.load(gpa, eng, esm_path, cfg.bf16);
        defer m.deinit();
        const t1 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet) std.debug.print("[2/2] Embedding L={d} with ESM2-3B (load {d:.0} ms)...\n", .{ seq.len, elapsedMs(t0, t1) });
        single = try m.encodeSequence(eng, seq);
        dim = zfold.esm2.HIDDEN_DIM;
    } else {
        const e1_dir = cfg.e1_dir orelse try std.fs.path.join(arena, &.{ cache_root, "e1-600m" });
        const t0 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet) std.debug.print("[1/2] Loading E1-600M ({s})...\n", .{e1_dir});
        var m = try zfold.e1.Model.load(gpa, eng, e1_dir);
        defer m.deinit();
        const t1 = std.Io.Clock.awake.now(io);
        if (!cfg.quiet) std.debug.print("[2/2] Embedding L={d} with E1-600M (load {d:.0} ms)...\n", .{ seq.len, elapsedMs(t0, t1) });
        const raw = try m.embedSequence(gpa, eng, seq);
        defer gpa.free(raw);
        dim = zfold.e1.hidden_size;
        single = try gpa.alloc(f32, seq.len * dim);
        for (0..seq.len) |pos| {
            @memcpy(single[pos * dim ..][0..dim], raw[(pos * zfold.e1.out_layers + (zfold.e1.out_layers - 1)) * dim ..][0..dim]);
        }
    }
    defer gpa.free(single);

    const pooled = try zfold.embeddings.meanPool(gpa, single, seq.len, dim);
    defer gpa.free(pooled);

    const s_sh = [_]usize{ seq.len, dim };
    const p_sh = [_]usize{dim};
    var l_buf: [32]u8 = undefined;
    try zfold.safetensors.writeFile(gpa, io, emb_path, &.{
        .{ .name = "single", .dtype = cfg.emb_dtype.toStDType(), .shape = &s_sh, .f32_data = single },
        .{ .name = "pooled", .dtype = .f32, .shape = &p_sh, .f32_data = pooled },
    }, &.{
        .{ .key = "format", .val = "zfold_plm_embeddings_v1" },
        .{ .key = "model", .val = cfg.model },
        .{ .key = "length", .val = try std.fmt.bufPrint(&l_buf, "{d}", .{seq.len}) },
    });

    if (!cfg.quiet) {
        std.debug.print("[emb] Saved {s} embeddings (single=[{d},{d}], pooled=[{d}]) -> {s} ({s}) in {d:.2} s total.\n", .{
            cfg.model, seq.len, dim, dim, emb_path, @tagName(cfg.emb_dtype), elapsedMs(t_start, std.Io.Clock.awake.now(io)) / 1000.0,
        });
    }
}

/// Batch FASTA embedding extraction with 1x model weight load (`--embed-batch seqs.fasta`).
/// Supports PLMs (`esmc`, `esm2`, `e1`) and folding trunks (`af3`, `boltz2`, `protenix2`, `af2`, `openfold`).
fn runEmbedBatch(
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    eng: *zfold.gpu.Engine,
    cfg: *const Config,
    home: []const u8,
    sf2_cache_env: ?[]const u8,
    t_start: std.Io.Timestamp,
) !void {
    const fasta_path = cfg.embed_batch.?;
    const recs = try zfold.embeddings.readFastaRecords(gpa, io, fasta_path);
    defer {
        for (recs) |r| {
            gpa.free(r.id);
            gpa.free(r.seq);
        }
        gpa.free(recs);
    }
    if (recs.len == 0) fail("--embed-batch file '{s}' contained 0 sequences", .{fasta_path});

    // Deduplicate FASTA IDs so safetensors keys never collide
    var seen_ids: std.StringHashMap(usize) = .init(arena);
    const unique_ids = try arena.alloc([]const u8, recs.len);
    for (recs, 0..) |rec, i| {
        const gop = try seen_ids.getOrPut(rec.id);
        if (!gop.found_existing) {
            gop.value_ptr.* = 1;
            unique_ids[i] = rec.id;
        } else {
            gop.value_ptr.* += 1;
            unique_ids[i] = try std.fmt.allocPrint(arena, "{s}_{d}", .{ rec.id, gop.value_ptr.* });
        }
    }

    const out_path = try resolveEmbOutPath(arena, cfg);
    const cache_root = cfg.cache_dir orelse (sf2_cache_env orelse try std.fs.path.join(arena, &.{ home, ".cache", "simplefold2" }));
    const mname = if (cfg.model_set) cfg.model else "esmc";
    const st_dt = cfg.emb_dtype.toStDType();

    if (!cfg.quiet) {
        std.debug.print("[embed-batch] Model={s}, {d} sequence(s) from {s} -> {s} ({s}, pair={any})\n", .{
            mname, recs.len, fasta_path, out_path, @tagName(cfg.emb_dtype), !cfg.no_pair_emb,
        });
    }

    const OwnedTensor = struct {
        name: []u8,
        dtype: zfold.safetensors.DType,
        shape: [3]usize,
        ndim: u8,
        data: []f32,
    };
    var tensors: std.ArrayList(OwnedTensor) = .empty;
    defer {
        for (tensors.items) |t| {
            gpa.free(t.name);
            gpa.free(t.data);
        }
        tensors.deinit(gpa);
    }

    const push1DAndPool = struct {
        fn add(
            alloc: std.mem.Allocator,
            list: *std.ArrayList(OwnedTensor),
            rec_id: []const u8,
            single: []f32, // takes ownership
            L: usize,
            D: usize,
            dt: zfold.safetensors.DType,
        ) !void {
            var single_owned = true;
            errdefer if (single_owned) alloc.free(single);
            const pooled = try zfold.embeddings.meanPool(alloc, single, L, D);
            var pooled_owned = true;
            errdefer if (pooled_owned) alloc.free(pooled);
            const s_name = try std.fmt.allocPrint(alloc, "{s}.single", .{rec_id});
            var s_name_owned = true;
            errdefer if (s_name_owned) alloc.free(s_name);
            const p_name = try std.fmt.allocPrint(alloc, "{s}.pooled", .{rec_id});
            var p_name_owned = true;
            errdefer if (p_name_owned) alloc.free(p_name);
            try list.ensureUnusedCapacity(alloc, 2);
            list.appendAssumeCapacity(.{
                .name = s_name,
                .dtype = dt,
                .shape = .{ L, D, 0 },
                .ndim = 2,
                .data = single,
            });
            s_name_owned = false;
            single_owned = false;
            list.appendAssumeCapacity(.{
                .name = p_name,
                .dtype = .f32,
                .shape = .{ D, 0, 0 },
                .ndim = 1,
                .data = pooled,
            });
            p_name_owned = false;
            pooled_owned = false;
        }
    }.add;

    const t_load0 = std.Io.Clock.awake.now(io);
    if (std.mem.eql(u8, mname, "esmc")) {
        const esmc_dir = cfg.esmc_dir orelse try std.fs.path.join(arena, &.{ cache_root, "esmc-6b" });
        var m = try zfold.esmc.Model.load(gpa, eng, esmc_dir, cfg.bf16);
        defer m.deinit();
        if (!cfg.quiet) std.debug.print("      Loaded ESMC-6B in {d:.0} ms (1x)\n", .{elapsedMs(t_load0, std.Io.Clock.awake.now(io))});
        for (recs, 0..) |rec, ri| {
            const ts = std.Io.Clock.awake.now(io);
            const raw = try m.embedSequence(gpa, eng, rec.seq);
            defer gpa.free(raw);
            const D: usize = zfold.esmc.d_model;
            const single = try gpa.alloc(f32, rec.seq.len * D);
            for (0..rec.seq.len) |pos| {
                @memcpy(single[pos * D ..][0..D], raw[(pos * zfold.esmc.out_layers + (zfold.esmc.out_layers - 1)) * D ..][0..D]);
            }
            try push1DAndPool(gpa, &tensors, unique_ids[ri], single, rec.seq.len, D, st_dt);
            if (!cfg.quiet) std.debug.print("  [{d}/{d}] {s} (L={d}): {d:.0} ms\n", .{ ri + 1, recs.len, unique_ids[ri], rec.seq.len, elapsedMs(ts, std.Io.Clock.awake.now(io)) });
        }
    } else if (std.mem.eql(u8, mname, "esm2")) {
        const chai_dir = cfg.chai1_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "chai1" });
        const esm_path = try std.fs.path.join(arena, &.{ chai_dir, "esm2_3b.safetensors" });
        var m = try zfold.esm2.Esm2Model.load(gpa, eng, esm_path, cfg.bf16);
        defer m.deinit();
        if (!cfg.quiet) std.debug.print("      Loaded ESM2-3B in {d:.0} ms (1x)\n", .{elapsedMs(t_load0, std.Io.Clock.awake.now(io))});
        for (recs, 0..) |rec, ri| {
            const ts = std.Io.Clock.awake.now(io);
            const single = try m.encodeSequence(eng, rec.seq);
            try push1DAndPool(gpa, &tensors, unique_ids[ri], single, rec.seq.len, zfold.esm2.HIDDEN_DIM, st_dt);
            if (!cfg.quiet) std.debug.print("  [{d}/{d}] {s} (L={d}): {d:.0} ms\n", .{ ri + 1, recs.len, unique_ids[ri], rec.seq.len, elapsedMs(ts, std.Io.Clock.awake.now(io)) });
        }
    } else if (std.mem.eql(u8, mname, "e1")) {
        const e1_dir = cfg.e1_dir orelse try std.fs.path.join(arena, &.{ cache_root, "e1-600m" });
        var m = try zfold.e1.Model.load(gpa, eng, e1_dir);
        defer m.deinit();
        if (!cfg.quiet) std.debug.print("      Loaded E1-600M in {d:.0} ms (1x)\n", .{elapsedMs(t_load0, std.Io.Clock.awake.now(io))});
        for (recs, 0..) |rec, ri| {
            const ts = std.Io.Clock.awake.now(io);
            const raw = try m.embedSequence(gpa, eng, rec.seq);
            defer gpa.free(raw);
            const D: usize = zfold.e1.hidden_size;
            const single = try gpa.alloc(f32, rec.seq.len * D);
            for (0..rec.seq.len) |pos| {
                @memcpy(single[pos * D ..][0..D], raw[(pos * zfold.e1.out_layers + (zfold.e1.out_layers - 1)) * D ..][0..D]);
            }
            try push1DAndPool(gpa, &tensors, unique_ids[ri], single, rec.seq.len, D, st_dt);
            if (!cfg.quiet) std.debug.print("  [{d}/{d}] {s} (L={d}): {d:.0} ms\n", .{ ri + 1, recs.len, unique_ids[ri], rec.seq.len, elapsedMs(ts, std.Io.Clock.awake.now(io)) });
        }
    } else if (std.mem.eql(u8, mname, "af3")) {
        const af3_dir = cfg.af3_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "af3" });
        const af3_path = try std.fs.path.join(arena, &.{ af3_dir, "model.safetensors" });
        var m = try zfold.af3.Model.load(gpa, eng, af3_path, cfg.bf16);
        defer m.deinit();
        if (!cfg.quiet) std.debug.print("      Loaded AlphaFold 3 in {d:.0} ms (1x)\n", .{elapsedMs(t_load0, std.Io.Clock.awake.now(io))});
        for (recs, 0..) |rec, ri| {
            const ts = std.Io.Clock.awake.now(io);
            const ch = [_]zfold.boltz2.ChainInput{.{ .protein = rec.seq }};
            var inp = try zfold.af3.Af3Input.build(gpa, eng, &ch, null, 1);
            defer inp.deinit();
            var tr = try m.runTrunk(eng, &inp, cfg.recycles);
            defer tr.deinit();
            const T_u: usize = inp.n_tokens;
            const single = try gpa.dupe(f32, tr.s_trunk.slice(f32)[0 .. T_u * zfold.af3.c_s]);
            try push1DAndPool(gpa, &tensors, unique_ids[ri], single, T_u, zfold.af3.c_s, st_dt);
            if (!cfg.no_pair_emb) {
                const pair = try gpa.dupe(f32, tr.z_trunk.slice(f32)[0 .. T_u * T_u * zfold.af3.c_z]);
                errdefer gpa.free(pair);
                const p_name = try std.fmt.allocPrint(gpa, "{s}.pair", .{unique_ids[ri]});
                errdefer gpa.free(p_name);
                try tensors.ensureUnusedCapacity(gpa, 1);
                tensors.appendAssumeCapacity(.{
                    .name = p_name,
                    .dtype = st_dt,
                    .shape = .{ T_u, T_u, zfold.af3.c_z },
                    .ndim = 3,
                    .data = pair,
                });
            }
            if (!cfg.quiet) std.debug.print("  [{d}/{d}] {s} (L={d}): {d:.0} ms\n", .{ ri + 1, recs.len, unique_ids[ri], rec.seq.len, elapsedMs(ts, std.Io.Clock.awake.now(io)) });
        }
    } else if (std.mem.eql(u8, mname, "boltz2")) {
        const b2_dir = cfg.boltz2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "boltz2" });
        const st_path = try std.fs.path.join(arena, &.{ b2_dir, "model.safetensors" });
        var store = try zfold.safetensors.Store.open(gpa, st_path);
        defer store.deinit();
        var m = try zfold.boltz2.Boltz2.load(gpa, eng, &store, cfg.bf16);
        defer m.deinit();
        if (!cfg.quiet) std.debug.print("      Loaded Boltz-2 in {d:.0} ms (1x)\n", .{elapsedMs(t_load0, std.Io.Clock.awake.now(io))});
        for (recs, 0..) |rec, ri| {
            const ts = std.Io.Clock.awake.now(io);
            const ch = [_]zfold.boltz2.ChainInput{.{ .protein = rec.seq }};
            var inp = try zfold.boltz2.Boltz2Input.buildComplex(gpa, eng, &ch, null, 1, null);
            defer inp.deinit();
            var tr = try m.runTrunk(eng, &inp, cfg.recycles);
            defer tr.deinit();
            const T_u: usize = inp.n_tokens;
            const single = try gpa.dupe(f32, tr.s_trunk.slice(f32)[0 .. T_u * zfold.boltz2.token_s]);
            try push1DAndPool(gpa, &tensors, unique_ids[ri], single, T_u, zfold.boltz2.token_s, st_dt);
            if (!cfg.no_pair_emb) {
                const pair = try gpa.dupe(f32, tr.z_trunk.slice(f32)[0 .. T_u * T_u * zfold.boltz2.token_z]);
                errdefer gpa.free(pair);
                const p_name = try std.fmt.allocPrint(gpa, "{s}.pair", .{unique_ids[ri]});
                errdefer gpa.free(p_name);
                try tensors.ensureUnusedCapacity(gpa, 1);
                tensors.appendAssumeCapacity(.{
                    .name = p_name,
                    .dtype = st_dt,
                    .shape = .{ T_u, T_u, zfold.boltz2.token_z },
                    .ndim = 3,
                    .data = pair,
                });
            }
            if (!cfg.quiet) std.debug.print("  [{d}/{d}] {s} (L={d}): {d:.0} ms\n", .{ ri + 1, recs.len, unique_ids[ri], rec.seq.len, elapsedMs(ts, std.Io.Clock.awake.now(io)) });
        }
    } else if (std.mem.eql(u8, mname, "af2") or std.mem.eql(u8, mname, "openfold") or std.mem.eql(u8, mname, "of")) {
        const is_of = std.mem.eql(u8, mname, "openfold") or std.mem.eql(u8, mname, "of");
        const wpath = if (is_of)
            (cfg.openfold_weights orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "openfold", "model.safetensors" }))
        else
            (cfg.af2_weights orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "af2", "model_1_ptm.safetensors" }));
        var store = try zfold.safetensors.Store.open(gpa, wpath);
        defer store.deinit();
        var m = try zfold.af2.AlphaFold2.load(gpa, eng, &store, cfg.bf16);
        defer m.deinit();
        if (!cfg.quiet) std.debug.print("      Loaded {s} in {d:.0} ms (1x)\n", .{ mname, elapsedMs(t_load0, std.Io.Clock.awake.now(io)) });
        for (recs, 0..) |rec, ri| {
            const ts = std.Io.Clock.awake.now(io);
            const chs = [_][]const u8{rec.seq};
            var inp = try zfold.af2.Af2Input.build(gpa, eng, &chs, null, false, 1, 1);
            defer inp.deinit();
            var res = try m.predictWithOptions(&inp, cfg.recycles, null, null, true, !cfg.no_pair_emb, true);
            defer res.deinit();
            const single = try gpa.dupe(f32, res.single_emb.?);
            try push1DAndPool(gpa, &tensors, unique_ids[ri], single, inp.L, 384, st_dt);
            if (!cfg.no_pair_emb) {
                if (res.pair_emb) |pe| {
                    const pair = try gpa.dupe(f32, pe);
                    errdefer gpa.free(pair);
                    const p_name = try std.fmt.allocPrint(gpa, "{s}.pair", .{unique_ids[ri]});
                    errdefer gpa.free(p_name);
                    try tensors.ensureUnusedCapacity(gpa, 1);
                    tensors.appendAssumeCapacity(.{
                        .name = p_name,
                        .dtype = st_dt,
                        .shape = .{ inp.L, inp.L, 128 },
                        .ndim = 3,
                        .data = pair,
                    });
                }
            }
            if (!cfg.quiet) std.debug.print("  [{d}/{d}] {s} (L={d}): {d:.0} ms\n", .{ ri + 1, recs.len, unique_ids[ri], rec.seq.len, elapsedMs(ts, std.Io.Clock.awake.now(io)) });
        }
    } else {
        fail("--embed-batch supports --model esmc, esm2, e1, af3, boltz2, af2, or openfold (got '{s}')", .{mname});
    }

    const entries = try gpa.alloc(zfold.safetensors.WriteEntry, tensors.items.len);
    defer gpa.free(entries);
    for (tensors.items, entries) |*t, *e| {
        e.* = .{
            .name = t.name,
            .dtype = t.dtype,
            .shape = t.shape[0..t.ndim],
            .f32_data = t.data,
        };
    }
    var n_buf: [32]u8 = undefined;
    try zfold.safetensors.writeFile(gpa, io, out_path, entries, &.{
        .{ .key = "format", .val = "zfold_batch_embeddings_v1" },
        .{ .key = "model", .val = mname },
        .{ .key = "n_sequences", .val = try std.fmt.bufPrint(&n_buf, "{d}", .{recs.len}) },
    });

    if (!cfg.quiet) {
        std.debug.print("[embed-batch] Wrote {d} tensor(s) for {d} sequence(s) -> {s} in {d:.2} s total.\n", .{
            entries.len, recs.len, out_path, elapsedMs(t_start, std.Io.Clock.awake.now(io)) / 1000.0,
        });
    }
}

const CacheTarget = struct {
    label: []const u8,
    dir: []const u8,
    prefix: ?[]const u8 = null, // optional filename prefix filter (for shared dirs like chai1/ or boltz2/)
};

fn isWeightCacheFile(name: []const u8) bool {
    return (std.mem.indexOf(u8, name, ".zfold_wcache_") != null) and
        (std.mem.endsWith(u8, name, ".bin") or std.mem.endsWith(u8, name, ".bin.tmp"));
}

fn formatBytes(buf: *[32]u8, bytes: u64) []const u8 {
    if (bytes >= 1024 * 1024 * 1024) {
        return std.fmt.bufPrint(buf, "{d:.2} GiB", .{@as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0 * 1024.0)}) catch "?";
    } else if (bytes >= 1024 * 1024) {
        return std.fmt.bufPrint(buf, "{d:.1} MiB", .{@as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0)}) catch "?";
    } else if (bytes >= 1024) {
        return std.fmt.bufPrint(buf, "{d:.1} KiB", .{@as(f64, @floatFromInt(bytes)) / 1024.0}) catch "?";
    }
    return std.fmt.bufPrint(buf, "{d} B", .{bytes}) catch "?";
}

fn parseWcacheMode(name: []const u8) []const u8 {
    const marker = ".zfold_wcache_v1_";
    const idx = std.mem.indexOf(u8, name, marker) orelse return "unknown";
    const rest = name[idx + marker.len ..];
    if (std.mem.endsWith(u8, rest, ".bin.tmp")) return rest[0 .. rest.len - 8];
    if (std.mem.endsWith(u8, rest, ".bin")) return rest[0 .. rest.len - 4];
    return rest;
}

fn wcacheBaseName(name: []const u8) ?[]const u8 {
    const marker = ".zfold_wcache_";
    const idx = std.mem.indexOf(u8, name, marker) orelse return null;
    const before = name[0..idx];
    // Custom dir files have `<16hex>_<basename>` prefix; skip those for sibling-source lookup
    if (before.len > 17 and before[16] == '_') {
        var all_hex = true;
        for (before[0..16]) |ch| {
            if (!std.ascii.isHex(ch)) {
                all_hex = false;
                break;
            }
        }
        if (all_hex) return null;
    }
    return before;
}

fn effectiveCustomCacheDir(cfg: *const Config, env_dir: ?[]const u8) ?[]const u8 {
    if (cfg.weight_cache_dir) |d| {
        if (d.len > 0) return d;
    }
    if (env_dir) |d| {
        if (d.len > 0) return d;
    }
    return null;
}

fn appendUniqueTarget(arena: std.mem.Allocator, list: *std.ArrayList(CacheTarget), t: CacheTarget) !void {
    for (list.items) |existing| {
        if (std.mem.eql(u8, existing.dir, t.dir)) {
            if (existing.prefix == null and t.prefix == null) return;
            if (existing.prefix != null and t.prefix != null and std.mem.eql(u8, existing.prefix.?, t.prefix.?)) return;
        }
    }
    try list.append(arena, t);
}

fn collectCacheTargets(
    arena: std.mem.Allocator,
    cfg: *const Config,
    home: []const u8,
    sf2_cache_env: ?[]const u8,
    wcache_dir_env: ?[]const u8,
    filter_by_model: bool,
) ![]const CacheTarget {
    var list: std.ArrayList(CacheTarget) = .empty;
    const sf2_root = cfg.cache_dir orelse (sf2_cache_env orelse try std.fs.path.join(arena, &.{ home, ".cache", "simplefold2" }));
    const custom_dir = effectiveCustomCacheDir(cfg, wcache_dir_env);

    const b2_dir = cfg.boltz2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "boltz2" });
    const af3_dir = cfg.af3_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "af3" });
    const af2_dir = if (cfg.af2_weights) |p| (std.fs.path.dirname(p) orelse ".") else try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "af2" });
    const of_dir = if (cfg.openfold_weights) |p| (std.fs.path.dirname(p) orelse ".") else try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "openfold" });
    const px2_dir = cfg.protenix2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "protenix2" });
    const chai_dir = cfg.chai1_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "chai1" });
    const ef2_dir = cfg.esmfold2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "esmfold2" });
    const be2_dir = cfg.bioemu2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "bioemu2" });
    const e1_dir = cfg.e1_dir orelse try std.fs.path.join(arena, &.{ sf2_root, "e1-600m" });
    const esmc_dir = cfg.esmc_dir orelse try std.fs.path.join(arena, &.{ sf2_root, "esmc-6b" });
    const conf_dir = cfg.confidence_dir orelse try std.fs.path.join(arena, &.{ sf2_root, "simplefold2_confidence" });

    if (filter_by_model and cfg.model_set) {
        var it = std.mem.splitScalar(u8, cfg.model, ',');
        while (it.next()) |raw| {
            const m = std.mem.trim(u8, raw, " \t\r\n");
            if (m.len == 0) continue;
            if (std.mem.eql(u8, m, "boltz2")) {
                try appendUniqueTarget(arena, &list, .{ .label = "boltz2", .dir = b2_dir, .prefix = "model.safetensors" });
            } else if (std.mem.eql(u8, m, "affinity") or std.mem.eql(u8, m, "boltz2_aff")) {
                const aff_path = cfg.boltz2_aff orelse try std.fs.path.join(arena, &.{ b2_dir, "affinity.safetensors" });
                try appendUniqueTarget(arena, &list, .{ .label = "affinity", .dir = std.fs.path.dirname(aff_path) orelse ".", .prefix = std.fs.path.basename(aff_path) });
            } else if (std.mem.eql(u8, m, "af3")) {
                try appendUniqueTarget(arena, &list, .{ .label = "af3", .dir = af3_dir });
            } else if (std.mem.eql(u8, m, "af2")) {
                const fname = if (cfg.af2_weights) |p| std.fs.path.basename(p) else "model_1_ptm.safetensors";
                try appendUniqueTarget(arena, &list, .{ .label = "af2", .dir = af2_dir, .prefix = fname });
            } else if (std.mem.eql(u8, m, "af2-multimer")) {
                const fname = if (cfg.af2_weights) |p| std.fs.path.basename(p) else "model_1_multimer_v3.safetensors";
                try appendUniqueTarget(arena, &list, .{ .label = "af2-multimer", .dir = af2_dir, .prefix = fname });
            } else if (std.mem.eql(u8, m, "openfold") or std.mem.eql(u8, m, "of")) {
                const fname = if (cfg.openfold_weights) |p| std.fs.path.basename(p) else "model.safetensors";
                try appendUniqueTarget(arena, &list, .{ .label = "openfold", .dir = of_dir, .prefix = fname });
            } else if (std.mem.eql(u8, m, "protenix2") or std.mem.eql(u8, m, "px2")) {
                try appendUniqueTarget(arena, &list, .{ .label = "protenix2", .dir = px2_dir });
            } else if (std.mem.eql(u8, m, "chai1")) {
                try appendUniqueTarget(arena, &list, .{ .label = "chai1", .dir = chai_dir });
            } else if (std.mem.eql(u8, m, "esm2")) {
                try appendUniqueTarget(arena, &list, .{ .label = "esm2", .dir = chai_dir, .prefix = "esm2_3b.safetensors" });
            } else if (std.mem.eql(u8, m, "esmfold2") or std.mem.eql(u8, m, "ef2")) {
                try appendUniqueTarget(arena, &list, .{ .label = "esmfold2", .dir = ef2_dir });
            } else if (std.mem.eql(u8, m, "esmc")) {
                try appendUniqueTarget(arena, &list, .{ .label = "esmc", .dir = esmc_dir });
            } else if (std.mem.eql(u8, m, "bioemu2")) {
                try appendUniqueTarget(arena, &list, .{ .label = "bioemu2", .dir = be2_dir });
            } else if (std.mem.eql(u8, m, "e1")) {
                try appendUniqueTarget(arena, &list, .{ .label = "e1", .dir = e1_dir });
            } else if (std.mem.eql(u8, m, "confidence")) {
                try appendUniqueTarget(arena, &list, .{ .label = "confidence", .dir = conf_dir });
            } else if (std.mem.eql(u8, m, "155m") or std.mem.eql(u8, m, "410m") or std.mem.eql(u8, m, "850m") or std.mem.eql(u8, m, "3b")) {
                const sf2_dir = cfg.sf2_dir orelse try std.fs.path.join(arena, &.{ sf2_root, try std.fmt.allocPrint(arena, "simplefold2_{s}", .{m}) });
                try appendUniqueTarget(arena, &list, .{ .label = m, .dir = sf2_dir });
            } else {
                fail("unknown model '{s}' for cache command", .{m});
            }
        }
        return list.items;
    }

    if (custom_dir) |d| {
        try appendUniqueTarget(arena, &list, .{ .label = "custom", .dir = d });
    }
    try appendUniqueTarget(arena, &list, .{ .label = "boltz2", .dir = b2_dir });
    try appendUniqueTarget(arena, &list, .{ .label = "af3", .dir = af3_dir });
    try appendUniqueTarget(arena, &list, .{ .label = "af2", .dir = af2_dir });
    try appendUniqueTarget(arena, &list, .{ .label = "openfold", .dir = of_dir });
    try appendUniqueTarget(arena, &list, .{ .label = "protenix2", .dir = px2_dir });
    try appendUniqueTarget(arena, &list, .{ .label = "chai1", .dir = chai_dir });
    try appendUniqueTarget(arena, &list, .{ .label = "esmfold2", .dir = ef2_dir });
    try appendUniqueTarget(arena, &list, .{ .label = "bioemu2", .dir = be2_dir });
    try appendUniqueTarget(arena, &list, .{ .label = "e1-600m", .dir = e1_dir });
    try appendUniqueTarget(arena, &list, .{ .label = "esmc-6b", .dir = esmc_dir });
    for ([_][]const u8{ "155m", "410m", "850m", "3b" }) |sz| {
        const d = try std.fs.path.join(arena, &.{ sf2_root, try std.fmt.allocPrint(arena, "simplefold2_{s}", .{sz}) });
        try appendUniqueTarget(arena, &list, .{ .label = sz, .dir = d });
    }
    if (cfg.sf2_dir) |d| try appendUniqueTarget(arena, &list, .{ .label = "sf2", .dir = d });
    try appendUniqueTarget(arena, &list, .{ .label = "confidence", .dir = conf_dir });
    return list.items;
}

fn targetMatchesFile(t: CacheTarget, name: []const u8) bool {
    if (!isWeightCacheFile(name)) return false;
    if (t.prefix) |pfx| {
        if (!std.mem.startsWith(u8, name, pfx)) return false;
        if (name.len > pfx.len and name[pfx.len] != '.') return false;
    }
    return true;
}

fn runListCache(
    arena: std.mem.Allocator,
    io: std.Io,
    cfg: *const Config,
    home: []const u8,
    sf2_cache_env: ?[]const u8,
    wcache_dir_env: ?[]const u8,
) !void {
    const targets = try collectCacheTargets(arena, cfg, home, sf2_cache_env, wcache_dir_env, cfg.model_set);
    const custom_only = (cfg.weight_cache_dir != null and !cfg.model_set);

    var total_count: usize = 0;
    var total_bytes: u64 = 0;
    var stale_count: usize = 0;
    std.debug.print("{s:<12} {s:<10} {s:>10} {s:>8} {s:<8} {s}\n", .{ "MODEL", "MODE", "SIZE", "ENTRIES", "STATUS", "PATH" });

    for (targets) |t| {
        if (custom_only and !std.mem.eql(u8, t.label, "custom")) continue;
        var dir = std.Io.Dir.cwd().openDir(io, t.dir, .{ .iterate = true }) catch continue;
        defer dir.close(io);

        var names: std.ArrayList([]u8) = .empty;
        var it = dir.iterate();
        while (it.next(io) catch null) |entry| {
            if (entry.kind != .file) continue;
            if (!targetMatchesFile(t, entry.name)) continue;
            try names.append(arena, try arena.dupe(u8, entry.name));
        }
        std.mem.sort([]u8, names.items, {}, struct {
            fn lt(_: void, a: []u8, b: []u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.lt);

        for (names.items) |name| {
            const full = try std.fs.path.join(arena, &.{ t.dir, name });
            const mode_s = parseWcacheMode(name);
            var sz_buf: [32]u8 = undefined;
            if (std.mem.endsWith(u8, name, ".tmp")) {
                const f = std.Io.Dir.cwd().openFile(io, full, .{}) catch continue;
                const st_info = f.stat(io) catch {
                    f.close(io);
                    continue;
                };
                f.close(io);
                const sz: u64 = @intCast(st_info.size);
                total_count += 1;
                total_bytes += sz;
                stale_count += 1;
                std.debug.print("{s:<12} {s:<10} {s:>10} {s:>8} {s:<8} {s}\n", .{ t.label, mode_s, formatBytes(&sz_buf, sz), "-", "tmp", full });
                continue;
            }
            const info = zfold.gpu.inspectWeightCacheFile(io, full) catch continue;
            var status: []const u8 = if (info.valid_header) "ok" else "corrupt";
            if (info.valid_header) {
                if (wcacheBaseName(name)) |src_name| {
                    const src_path = try std.fs.path.join(arena, &.{ t.dir, src_name });
                    if (zfold.safetensors.statFingerprint(arena, io, src_path)) |fp| {
                        if (fp.size == info.src_size and fp.lo == info.src_mtime_lo and fp.hi == info.src_mtime_hi) {
                            status = "valid";
                        } else {
                            status = "stale";
                            stale_count += 1;
                        }
                    } else {
                        status = "orphan";
                        stale_count += 1;
                    }
                }
            } else {
                stale_count += 1;
            }
            total_count += 1;
            total_bytes += info.file_size;
            var ent_buf: [32]u8 = undefined;
            const ent_s = if (info.valid_header) (std.fmt.bufPrint(&ent_buf, "{d}", .{info.entry_count}) catch "?") else "-";
            std.debug.print("{s:<12} {s:<10} {s:>10} {s:>8} {s:<8} {s}\n", .{ t.label, mode_s, formatBytes(&sz_buf, info.file_size), ent_s, status, full });
        }
    }

    var tot_buf: [32]u8 = undefined;
    if (total_count == 0) {
        std.debug.print("(no weight cache files found)\n", .{});
    } else {
        std.debug.print("Total: {d} file(s), {s} ({d} stale/orphan/tmp)\n", .{ total_count, formatBytes(&tot_buf, total_bytes), stale_count });
    }
}

fn runClearCache(
    arena: std.mem.Allocator,
    io: std.Io,
    cfg: *const Config,
    home: []const u8,
    sf2_cache_env: ?[]const u8,
    wcache_dir_env: ?[]const u8,
) !void {
    const targets = try collectCacheTargets(arena, cfg, home, sf2_cache_env, wcache_dir_env, cfg.model_set);
    const custom_only = (cfg.weight_cache_dir != null and !cfg.model_set);

    var deleted_count: usize = 0;
    var freed_bytes: u64 = 0;
    var cleared_ef2 = false;

    for (targets) |t| {
        if (custom_only and !std.mem.eql(u8, t.label, "custom")) continue;
        if (std.mem.eql(u8, t.label, "esmfold2")) cleared_ef2 = true;
        var dir = std.Io.Dir.cwd().openDir(io, t.dir, .{ .iterate = true }) catch continue;
        defer dir.close(io);

        var names: std.ArrayList([]u8) = .empty;
        var it = dir.iterate();
        while (it.next(io) catch null) |entry| {
            if (entry.kind != .file) continue;
            if (!targetMatchesFile(t, entry.name)) continue;
            try names.append(arena, try arena.dupe(u8, entry.name));
        }
        std.mem.sort([]u8, names.items, {}, struct {
            fn lt(_: void, a: []u8, b: []u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.lt);

        for (names.items) |name| {
            // Double guard: NEVER touch .safetensors or anything without .zfold_wcache_
            if (!isWeightCacheFile(name) or std.mem.endsWith(u8, name, ".safetensors")) continue;
            const full = try std.fs.path.join(arena, &.{ t.dir, name });
            var sz: u64 = 0;
            if (std.Io.Dir.cwd().openFile(io, full, .{})) |f| {
                if (f.stat(io)) |st_info| sz = @intCast(st_info.size) else |_| {}
                f.close(io);
            } else |_| {}
            dir.deleteFile(io, name) catch |err| {
                std.debug.print("Warning: failed to delete {s}: {s}\n", .{ full, @errorName(err) });
                continue;
            };
            var sz_buf: [32]u8 = undefined;
            std.debug.print("Deleted {s} ({s})\n", .{ full, formatBytes(&sz_buf, sz) });
            deleted_count += 1;
            freed_bytes += sz;
        }
    }

    var tot_buf: [32]u8 = undefined;
    std.debug.print("Cleared {d} cache file(s), freed {s}.\n", .{ deleted_count, formatBytes(&tot_buf, freed_bytes) });
    if (cleared_ef2 and cfg.model_set) {
        const sf2_root = cfg.cache_dir orelse (sf2_cache_env orelse try std.fs.path.join(arena, &.{ home, ".cache", "simplefold2" }));
        const esmc_dir = cfg.esmc_dir orelse try std.fs.path.join(arena, &.{ sf2_root, "esmc-6b" });
        if (std.Io.Dir.cwd().openDir(io, esmc_dir, .{ .iterate = true })) |d_const| {
            var d = d_const;
            defer d.close(io);
            var it = d.iterate();
            while (it.next(io) catch null) |entry| {
                if (isWeightCacheFile(entry.name)) {
                    std.debug.print("Note: shared ESMC-6B cache remains in {s} (use --clear-cache --model esmc to remove it).\n", .{esmc_dir});
                    break;
                }
            }
        } else |_| {}
    }
}

fn dirCacheStats(arena: std.mem.Allocator, io: std.Io, dir_path: []const u8, prefix: ?[]const u8) struct { files: usize, bytes: u64 } {
    var files: usize = 0;
    var bytes: u64 = 0;
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch return .{ .files = 0, .bytes = 0 };
    defer dir.close(io);
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (entry.kind != .file) continue;
        if (!isWeightCacheFile(entry.name)) continue;
        if (prefix) |pfx| {
            if (!std.mem.startsWith(u8, entry.name, pfx)) continue;
            if (entry.name.len > pfx.len and entry.name[pfx.len] != '.') continue;
        }
        const full = std.fs.path.join(arena, &.{ dir_path, entry.name }) catch continue;
        const f = std.Io.Dir.cwd().openFile(io, full, .{}) catch continue;
        const st_info = f.stat(io) catch {
            f.close(io);
            continue;
        };
        f.close(io);
        files += 1;
        bytes += @intCast(st_info.size);
    }
    return .{ .files = files, .bytes = bytes };
}

fn runDoctor(
    arena: std.mem.Allocator,
    io: std.Io,
    eng: *zfold.gpu.Engine,
    cfg: *const Config,
    home: []const u8,
    sf2_cache_env: ?[]const u8,
    wcache_dir_env: ?[]const u8,
    no_wcache_env: bool,
) !void {
    const sf2_root = cfg.cache_dir orelse (sf2_cache_env orelse try std.fs.path.join(arena, &.{ home, ".cache", "simplefold2" }));
    const custom_dir = effectiveCustomCacheDir(cfg, wcache_dir_env);
    var ws_buf: [32]u8 = undefined;
    var mb_buf: [32]u8 = undefined;

    std.debug.print("zfold {s} — doctor\n", .{build_options.version});
    std.debug.print("  Device:           {s} ({s})\n", .{ eng.dev.name(), if (eng.use_cpu) "CPU" else if (eng.dev.isCuda()) "CUDA" else "Metal" });
    if (!eng.use_cpu) {
        std.debug.print("  Working set:      {s}\n", .{formatBytes(&ws_buf, eng.dev.working_set)});
        std.debug.print("  maxBufferLength:  {s}\n", .{formatBytes(&mb_buf, eng.dev.max_buffer)});
        std.debug.print("  Metal 4 MPP:      {s}\n", .{if (eng.has_mpp and !eng.disable_mpp) "enabled" else if (eng.disable_mpp) "disabled (--no-mpp)" else "unavailable (MSL 3.1 fallback)"});
    }
    if (cfg.no_weight_cache or no_wcache_env) {
        std.debug.print("  Weight cache:     disabled ({s})\n", .{if (cfg.no_weight_cache) "--no-weight-cache" else "ZFOLD_NO_WEIGHT_CACHE"});
    } else if (custom_dir) |d| {
        std.debug.print("  Weight cache:     enabled (dir={s})\n", .{d});
    } else {
        std.debug.print("  Weight cache:     enabled (alongside checkpoints)\n", .{});
    }

    const Probe = struct { label: []const u8, path: []const u8, dir: []const u8, prefix: ?[]const u8 = null };
    const b2_dir = cfg.boltz2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "boltz2" });
    const af3_dir = cfg.af3_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "af3" });
    const af2_path = cfg.af2_weights orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "af2", "model_1_ptm.safetensors" });
    const af2m_path = try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "af2", "model_1_multimer_v3.safetensors" });
    const of_path = cfg.openfold_weights orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "openfold", "model.safetensors" });
    const px2_dir = cfg.protenix2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "protenix2" });
    const chai_dir = cfg.chai1_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "chai1" });
    const ef2_dir = cfg.esmfold2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "esmfold2" });
    const be2_dir = cfg.bioemu2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "bioemu2" });
    const e1_dir = cfg.e1_dir orelse try std.fs.path.join(arena, &.{ sf2_root, "e1-600m" });
    const esmc_dir = cfg.esmc_dir orelse try std.fs.path.join(arena, &.{ sf2_root, "esmc-6b" });
    const conf_dir = cfg.confidence_dir orelse try std.fs.path.join(arena, &.{ sf2_root, "simplefold2_confidence" });

    const probes = [_]Probe{
        .{ .label = "boltz2", .path = try std.fs.path.join(arena, &.{ b2_dir, "model.safetensors" }), .dir = b2_dir, .prefix = "model.safetensors" },
        .{ .label = "affinity", .path = cfg.boltz2_aff orelse try std.fs.path.join(arena, &.{ b2_dir, "affinity.safetensors" }), .dir = b2_dir, .prefix = "affinity.safetensors" },
        .{ .label = "af3", .path = try std.fs.path.join(arena, &.{ af3_dir, "model.safetensors" }), .dir = af3_dir },
        .{ .label = "af2", .path = af2_path, .dir = std.fs.path.dirname(af2_path) orelse ".", .prefix = std.fs.path.basename(af2_path) },
        .{ .label = "af2-multimer", .path = af2m_path, .dir = std.fs.path.dirname(af2m_path) orelse ".", .prefix = std.fs.path.basename(af2m_path) },
        .{ .label = "openfold", .path = of_path, .dir = std.fs.path.dirname(of_path) orelse ".", .prefix = std.fs.path.basename(of_path) },
        .{ .label = "protenix2", .path = try std.fs.path.join(arena, &.{ px2_dir, "model.safetensors" }), .dir = px2_dir },
        .{ .label = "chai1", .path = try std.fs.path.join(arena, &.{ chai_dir, "model.safetensors" }), .dir = chai_dir, .prefix = "model.safetensors" },
        .{ .label = "esm2-3b", .path = try std.fs.path.join(arena, &.{ chai_dir, "esm2_3b.safetensors" }), .dir = chai_dir, .prefix = "esm2_3b.safetensors" },
        .{ .label = "esmfold2", .path = try std.fs.path.join(arena, &.{ ef2_dir, "model.safetensors" }), .dir = ef2_dir },
        .{ .label = "bioemu2", .path = try std.fs.path.join(arena, &.{ be2_dir, "model.safetensors" }), .dir = be2_dir },
        .{ .label = "e1-600m", .path = try std.fs.path.join(arena, &.{ e1_dir, "model.safetensors" }), .dir = e1_dir },
        .{ .label = "esmc-6b", .path = try std.fs.path.join(arena, &.{ esmc_dir, "model.safetensors" }), .dir = esmc_dir },
        .{ .label = "sf2-155m", .path = try std.fs.path.join(arena, &.{ sf2_root, "simplefold2_155m", "model.safetensors" }), .dir = try std.fs.path.join(arena, &.{ sf2_root, "simplefold2_155m" }) },
        .{ .label = "sf2-3b", .path = try std.fs.path.join(arena, &.{ sf2_root, "simplefold2_3b", "model.safetensors" }), .dir = try std.fs.path.join(arena, &.{ sf2_root, "simplefold2_3b" }) },
        .{ .label = "sf2-conf", .path = try std.fs.path.join(arena, &.{ conf_dir, "confidence.safetensors" }), .dir = conf_dir },
    };

    std.debug.print("\n  {s:<14} {s:<8} {s:>10} {s:>16}\n", .{ "MODEL", "STATE", "CKPT", "GPU CACHE" });
    var total_cache_files: usize = 0;
    var total_cache_bytes: u64 = 0;
    for (probes) |p| {
        const fp = zfold.safetensors.statFingerprint(arena, io, p.path);
        const cs = dirCacheStats(arena, io, p.dir, p.prefix);
        total_cache_files += cs.files;
        total_cache_bytes += cs.bytes;
        var ck_buf: [32]u8 = undefined;
        var gc_buf: [32]u8 = undefined;
        const ck_s = if (fp) |f| formatBytes(&ck_buf, f.size) else "-";
        const gc_s = if (cs.files > 0) (std.fmt.bufPrint(&gc_buf, "{d} ({s})", .{ cs.files, formatBytes(&mb_buf, cs.bytes) }) catch "?") else "-";
        std.debug.print("  {s:<14} {s:<8} {s:>10} {s:>16}\n", .{ p.label, if (fp != null) "READY" else "missing", ck_s, gc_s });
    }
    var tot_buf: [32]u8 = undefined;
    std.debug.print("\n  Total sibling weight caches: {d} file(s), {s}\n", .{ total_cache_files, formatBytes(&tot_buf, total_cache_bytes) });
    if (custom_dir) |d| {
        const ccs = dirCacheStats(arena, io, d, null);
        std.debug.print("  Custom cache dir ({s}): {d} file(s), {s}\n", .{ d, ccs.files, formatBytes(&tot_buf, ccs.bytes) });
    }
}

fn runWarmCache(
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    eng: *zfold.gpu.Engine,
    cfg: *const Config,
    home: []const u8,
    sf2_cache_env: ?[]const u8,
    no_wcache_env: bool,
) !void {
    if (cfg.no_weight_cache or no_wcache_env) {
        fail("--warm-cache cannot be used when weight cache is disabled (--no-weight-cache / ZFOLD_NO_WEIGHT_CACHE)", .{});
    }
    const sf2_root = cfg.cache_dir orelse (sf2_cache_env orelse try std.fs.path.join(arena, &.{ home, ".cache", "simplefold2" }));
    const b2_dir = cfg.boltz2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "boltz2" });
    const af3_dir = cfg.af3_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "af3" });
    const px2_dir = cfg.protenix2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "protenix2" });
    const chai_dir = cfg.chai1_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "chai1" });
    const ef2_dir = cfg.esmfold2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "esmfold2" });
    const be2_dir = cfg.bioemu2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "bioemu2" });
    const e1_dir = cfg.e1_dir orelse try std.fs.path.join(arena, &.{ sf2_root, "e1-600m" });
    const esmc_dir = cfg.esmc_dir orelse try std.fs.path.join(arena, &.{ sf2_root, "esmc-6b" });
    const conf_dir = cfg.confidence_dir orelse try std.fs.path.join(arena, &.{ sf2_root, "simplefold2_confidence" });

    var it = std.mem.splitScalar(u8, cfg.model, ',');
    while (it.next()) |raw| {
        const mname = std.mem.trim(u8, raw, " \t\r\n");
        if (mname.len == 0) continue;
        const t0 = std.Io.Clock.awake.now(io);
        if (std.mem.eql(u8, mname, "boltz2")) {
            const p = try std.fs.path.join(arena, &.{ b2_dir, "model.safetensors" });
            var store = try zfold.safetensors.Store.open(gpa, p);
            defer store.deinit();
            var m = try zfold.boltz2.Boltz2.load(gpa, eng, &store, cfg.bf16);
            m.deinit();
            std.debug.print("[warm-cache] boltz2: {d:.0} ms{s}\n", .{ elapsedMs(t0, std.Io.Clock.awake.now(io)), eng.lastWeightCacheTag() });
            if (cfg.affinity) {
                const ta = std.Io.Clock.awake.now(io);
                const ap = cfg.boltz2_aff orelse try std.fs.path.join(arena, &.{ b2_dir, "affinity.safetensors" });
                var ast = try zfold.safetensors.Store.open(gpa, ap);
                defer ast.deinit();
                var am = try zfold.affinity.AffinityModel.load(gpa, eng, &ast, false);
                am.deinit();
                std.debug.print("[warm-cache] affinity: {d:.0} ms{s}\n", .{ elapsedMs(ta, std.Io.Clock.awake.now(io)), eng.lastWeightCacheTag() });
            }
        } else if (std.mem.eql(u8, mname, "af3")) {
            const p = try std.fs.path.join(arena, &.{ af3_dir, "model.safetensors" });
            var m = try zfold.af3.Model.load(gpa, eng, p, cfg.bf16);
            m.deinit();
            std.debug.print("[warm-cache] af3: {d:.0} ms{s}\n", .{ elapsedMs(t0, std.Io.Clock.awake.now(io)), eng.lastWeightCacheTag() });
        } else if (std.mem.eql(u8, mname, "af2") or std.mem.eql(u8, mname, "af2-multimer") or std.mem.eql(u8, mname, "openfold") or std.mem.eql(u8, mname, "of")) {
            const is_of = std.mem.eql(u8, mname, "openfold") or std.mem.eql(u8, mname, "of");
            const is_mm = std.mem.eql(u8, mname, "af2-multimer");
            const p = if (is_of)
                (cfg.openfold_weights orelse cfg.af2_weights orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "openfold", "model.safetensors" }))
            else
                (cfg.af2_weights orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "af2", if (is_mm) "model_1_multimer_v3.safetensors" else "model_1_ptm.safetensors" }));
            var store = try zfold.safetensors.Store.open(gpa, p);
            defer store.deinit();
            var m = try zfold.af2.AlphaFold2.load(gpa, eng, &store, cfg.bf16);
            m.deinit();
            std.debug.print("[warm-cache] {s}: {d:.0} ms{s}\n", .{ mname, elapsedMs(t0, std.Io.Clock.awake.now(io)), eng.lastWeightCacheTag() });
        } else if (std.mem.eql(u8, mname, "protenix2") or std.mem.eql(u8, mname, "px2")) {
            const p = try std.fs.path.join(arena, &.{ px2_dir, "model.safetensors" });
            var m = try zfold.protenix2.Model.load(gpa, eng, p, cfg.bf16);
            m.deinit();
            std.debug.print("[warm-cache] protenix2: {d:.0} ms{s}\n", .{ elapsedMs(t0, std.Io.Clock.awake.now(io)), eng.lastWeightCacheTag() });
        } else if (std.mem.eql(u8, mname, "chai1")) {
            const cp = try std.fs.path.join(arena, &.{ chai_dir, "model.safetensors" });
            var cm = try zfold.chai1.Model.load(gpa, eng, cp, cfg.bf16);
            const ctag = eng.lastWeightCacheTag();
            cm.deinit();
            std.debug.print("[warm-cache] chai1: {d:.0} ms{s}\n", .{ elapsedMs(t0, std.Io.Clock.awake.now(io)), ctag });
            const te = std.Io.Clock.awake.now(io);
            const ep = try std.fs.path.join(arena, &.{ chai_dir, "esm2_3b.safetensors" });
            var em = try zfold.esm2.Esm2Model.load(gpa, eng, ep, cfg.bf16);
            em.deinit();
            std.debug.print("[warm-cache] esm2-3b: {d:.0} ms{s}\n", .{ elapsedMs(te, std.Io.Clock.awake.now(io)), eng.lastWeightCacheTag() });
        } else if (std.mem.eql(u8, mname, "esm2")) {
            const ep = try std.fs.path.join(arena, &.{ chai_dir, "esm2_3b.safetensors" });
            var em = try zfold.esm2.Esm2Model.load(gpa, eng, ep, cfg.bf16);
            em.deinit();
            std.debug.print("[warm-cache] esm2-3b: {d:.0} ms{s}\n", .{ elapsedMs(t0, std.Io.Clock.awake.now(io)), eng.lastWeightCacheTag() });
        } else if (std.mem.eql(u8, mname, "esmfold2") or std.mem.eql(u8, mname, "ef2")) {
            var em = try zfold.esmc.Model.load(gpa, eng, esmc_dir, cfg.bf16);
            const etag = eng.lastWeightCacheTag();
            em.deinit();
            std.debug.print("[warm-cache] esmc-6b: {d:.0} ms{s}\n", .{ elapsedMs(t0, std.Io.Clock.awake.now(io)), etag });
            const tf = std.Io.Clock.awake.now(io);
            const p = try std.fs.path.join(arena, &.{ ef2_dir, "model.safetensors" });
            var m = try zfold.esmfold2.Model.load(gpa, eng, p, cfg.bf16);
            m.deinit();
            std.debug.print("[warm-cache] esmfold2: {d:.0} ms{s}\n", .{ elapsedMs(tf, std.Io.Clock.awake.now(io)), eng.lastWeightCacheTag() });
        } else if (std.mem.eql(u8, mname, "esmc")) {
            var em = try zfold.esmc.Model.load(gpa, eng, esmc_dir, cfg.bf16);
            em.deinit();
            std.debug.print("[warm-cache] esmc-6b: {d:.0} ms{s}\n", .{ elapsedMs(t0, std.Io.Clock.awake.now(io)), eng.lastWeightCacheTag() });
        } else if (std.mem.eql(u8, mname, "bioemu2")) {
            const p = try std.fs.path.join(arena, &.{ be2_dir, "model.safetensors" });
            var store = try zfold.safetensors.Store.open(gpa, p);
            defer store.deinit();
            var m = try zfold.bioemu2.BioEmu2.load(gpa, eng, &store, cfg.bf16);
            m.deinit();
            std.debug.print("[warm-cache] bioemu2: {d:.0} ms{s}\n", .{ elapsedMs(t0, std.Io.Clock.awake.now(io)), eng.lastWeightCacheTag() });
        } else if (std.mem.eql(u8, mname, "e1")) {
            var m = try zfold.e1.Model.load(gpa, eng, e1_dir);
            m.deinit();
            std.debug.print("[warm-cache] e1-600m: {d:.0} ms{s}\n", .{ elapsedMs(t0, std.Io.Clock.awake.now(io)), eng.lastWeightCacheTag() });
        } else if (std.mem.eql(u8, mname, "155m") or std.mem.eql(u8, mname, "410m") or std.mem.eql(u8, mname, "850m") or std.mem.eql(u8, mname, "3b")) {
            var m_e1 = try zfold.e1.Model.load(gpa, eng, e1_dir);
            const e1_tag = eng.lastWeightCacheTag();
            m_e1.deinit();
            std.debug.print("[warm-cache] e1-600m: {d:.0} ms{s}\n", .{ elapsedMs(t0, std.Io.Clock.awake.now(io)), e1_tag });
            const te = std.Io.Clock.awake.now(io);
            var m_esmc = try zfold.esmc.Model.load(gpa, eng, esmc_dir, cfg.bf16);
            const esmc_tag = eng.lastWeightCacheTag();
            m_esmc.deinit();
            std.debug.print("[warm-cache] esmc-6b: {d:.0} ms{s}\n", .{ elapsedMs(te, std.Io.Clock.awake.now(io)), esmc_tag });
            const ts = std.Io.Clock.awake.now(io);
            const sf2_dir = cfg.sf2_dir orelse try std.fs.path.join(arena, &.{ sf2_root, try std.fmt.allocPrint(arena, "simplefold2_{s}", .{mname}) });
            var m_sf2 = try zfold.sf2.Model.load(gpa, eng, sf2_dir, cfg.bf16);
            const sf2_tag = eng.lastWeightCacheTag();
            m_sf2.deinit();
            std.debug.print("[warm-cache] sf2-{s}: {d:.0} ms{s}\n", .{ mname, elapsedMs(ts, std.Io.Clock.awake.now(io)), sf2_tag });
            if (cfg.confidence) {
                const tc = std.Io.Clock.awake.now(io);
                const hp = try std.fs.path.join(arena, &.{ conf_dir, "confidence.safetensors" });
                var h = try zfold.confidence.ConfidenceHead.load(gpa, eng, hp);
                h.deinit();
                std.debug.print("[warm-cache] confidence: {d:.0} ms{s}\n", .{ elapsedMs(tc, std.Io.Clock.awake.now(io)), eng.lastWeightCacheTag() });
            }
        } else {
            fail("unknown model '{s}' for --warm-cache", .{mname});
        }
    }
}

fn runServeMode(
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    eng: *zfold.gpu.Engine,
    cfg: *const Config,
    home: []const u8,
    sf2_cache_env: ?[]const u8,
) !void {
    const sf2_root = cfg.cache_dir orelse (sf2_cache_env orelse try std.fs.path.join(arena, &.{ home, ".cache", "simplefold2" }));
    const b2_dir = cfg.boltz2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "boltz2" });
    const af3_dir = cfg.af3_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "af3" });
    const px2_dir = cfg.protenix2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "protenix2" });
    const chai_dir = cfg.chai1_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "chai1" });
    const ef2_dir = cfg.esmfold2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "esmfold2" });
    const be2_dir = cfg.bioemu2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "bioemu2" });
    const af2_dir = try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "af2" });
    const of_path = cfg.openfold_weights orelse cfg.af2_weights orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "openfold", "model.safetensors" });

    const paths = zfold.serve.ServePaths{
        .boltz2_model = try std.fs.path.join(arena, &.{ b2_dir, "model.safetensors" }),
        .boltz2_aff = cfg.boltz2_aff orelse try std.fs.path.join(arena, &.{ b2_dir, "affinity.safetensors" }),
        .af3_model = try std.fs.path.join(arena, &.{ af3_dir, "model.safetensors" }),
        .protenix2_model = try std.fs.path.join(arena, &.{ px2_dir, "model.safetensors" }),
        .chai1_model = try std.fs.path.join(arena, &.{ chai_dir, "model.safetensors" }),
        .chai1_esm2 = try std.fs.path.join(arena, &.{ chai_dir, "esm2_3b.safetensors" }),
        .esmfold2_model = try std.fs.path.join(arena, &.{ ef2_dir, "model.safetensors" }),
        .af2_model = cfg.af2_weights orelse try std.fs.path.join(arena, &.{ af2_dir, "model_1_ptm.safetensors" }),
        .af2_multimer_model = cfg.af2_weights orelse try std.fs.path.join(arena, &.{ af2_dir, "model_1_multimer_v3.safetensors" }),
        .openfold_model = of_path,
        .bioemu2_model = try std.fs.path.join(arena, &.{ be2_dir, "model.safetensors" }),
        .esmc_dir = cfg.esmc_dir orelse try std.fs.path.join(arena, &.{ sf2_root, "esmc-6b" }),
        .e1_dir = cfg.e1_dir orelse try std.fs.path.join(arena, &.{ sf2_root, "e1-600m" }),
        .ccd_dir = cfg.ccd_dir,
        .home = home,
    };

    const defaults = zfold.serve.ServeDefaults{
        .version = build_options.version,
        .default_model = if (cfg.model_set) cfg.model else "boltz2",
        .bf16 = cfg.bf16,
        .recycles = cfg.recycles,
        .steps = cfg.steps,
        .steps_set = cfg.steps_set,
        .seed = cfg.seed,
        .step_scale = cfg.step_scale,
        .n_msa = cfg.n_msa,
        .affinity = cfg.affinity,
        .affinity_mw_correction = cfg.affinity_mw_correction,
        .quiet = cfg.quiet,
    };

    var state = zfold.serve.ServerState.init(gpa, io, eng, paths, defaults);
    defer state.deinit();

    if (cfg.model_set) {
        var it = std.mem.splitScalar(u8, cfg.model, ',');
        var first_model: ?[]const u8 = null;
        while (it.next()) |raw| {
            const m = std.mem.trim(u8, raw, " \t\r\n");
            if (m.len == 0) continue;
            if (first_model == null) first_model = m;
            const t0 = std.Io.Clock.awake.now(io);
            state.pool.preload(m, false) catch |err| fail("preload '{s}': {s}", .{ m, @errorName(err) });
            if (!cfg.quiet) std.debug.print("[serve] Preloaded {s} in {d:.0} ms{s}\n", .{ m, elapsedMs(t0, std.Io.Clock.awake.now(io)), eng.lastWeightCacheTag() });
        }
        if (first_model) |fm| state.defaults.default_model = fm;
    }
    if (cfg.affinity) {
        const t0 = std.Io.Clock.awake.now(io);
        state.pool.preload("affinity", false) catch |err| fail("preload 'affinity': {s}", .{@errorName(err)});
        if (!cfg.quiet) std.debug.print("[serve] Preloaded affinity in {d:.0} ms{s}\n", .{ elapsedMs(t0, std.Io.Clock.awake.now(io)), eng.lastWeightCacheTag() });
    }

    if (cfg.serve_http) |bind_spec| {
        try zfold.serve.runHttp(&state, bind_spec);
    } else {
        try zfold.serve.runStdio(&state);
    }
}

fn runSetupWeights(
    arena: std.mem.Allocator,
    io: std.Io,
    cfg: *const Config,
    home: []const u8,
    sf2_cache_env: ?[]const u8,
) !void {
    const sf2_root = cfg.cache_dir orelse (sf2_cache_env orelse try std.fs.path.join(arena, &.{ home, ".cache", "simplefold2" }));
    const b2_dir = cfg.boltz2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "boltz2" });
    const af3_dir = cfg.af3_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "af3" });
    const af2_dir = try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "af2" });
    const of_path = cfg.openfold_weights orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "openfold", "model.safetensors" });
    const px2_dir = cfg.protenix2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "protenix2" });
    const chai_dir = cfg.chai1_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "chai1" });
    const ef2_dir = cfg.esmfold2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "esmfold2" });
    const be2_dir = cfg.bioemu2_dir orelse try std.fs.path.join(arena, &.{ home, ".cache", "zfold", "bioemu2" });

    const WeightSpec = struct {
        id: []const u8,
        path: []const u8,
        license: []const u8,
        direct_url: ?[]const u8,
        setup_hint: []const u8,
    };

    const specs = [_]WeightSpec{
        .{
            .id = "boltz2",
            .path = try std.fs.path.join(arena, &.{ b2_dir, "model.safetensors" }),
            .license = "MIT (boltz-community/boltz-2)",
            .direct_url = null,
            .setup_hint = "uv run scripts/export_boltz2_safetensors.py <boltz2_conf.ckpt> ~/.cache/zfold/boltz2/model.safetensors",
        },
        .{
            .id = "affinity",
            .path = cfg.boltz2_aff orelse try std.fs.path.join(arena, &.{ b2_dir, "affinity.safetensors" }),
            .license = "MIT (boltz-community/boltz-2)",
            .direct_url = null,
            .setup_hint = "uv run scripts/export_boltz2_aff_safetensors.py <boltz2_aff.ckpt> ~/.cache/zfold/boltz2/affinity.safetensors",
        },
        .{
            .id = "af3",
            .path = try std.fs.path.join(arena, &.{ af3_dir, "model.safetensors" }),
            .license = "AF3 Non-Commercial (DeepMind, requires approval)",
            .direct_url = null,
            .setup_hint = "uv run scripts/export_af3_safetensors.py ~/.cache/zfold/af3/af3.bin.zst ~/.cache/zfold/af3/model.safetensors",
        },
        .{
            .id = "af2",
            .path = cfg.af2_weights orelse try std.fs.path.join(arena, &.{ af2_dir, "model_1_ptm.safetensors" }),
            .license = "CC BY 4.0 (DeepMind via biofold-jl/alphafold2)",
            .direct_url = "https://huggingface.co/biofold-jl/alphafold2/resolve/main/model_1_ptm.safetensors",
            .setup_hint = "direct download supported via --setup-weights --model af2",
        },
        .{
            .id = "af2-multimer",
            .path = try std.fs.path.join(arena, &.{ af2_dir, "model_1_multimer_v3.safetensors" }),
            .license = "CC BY 4.0 (DeepMind via biofold-jl/alphafold2)",
            .direct_url = "https://huggingface.co/biofold-jl/alphafold2/resolve/main/model_1_multimer_v3.safetensors",
            .setup_hint = "direct download supported via --setup-weights --model af2-multimer",
        },
        .{
            .id = "openfold",
            .path = of_path,
            .license = "Apache 2.0 (OpenFold)",
            .direct_url = null,
            .setup_hint = "uv run scripts/export_openfold_safetensors.py <finetuning_no_templ_ptm_1.pt> ~/.cache/zfold/openfold/model.safetensors",
        },
        .{
            .id = "protenix2",
            .path = try std.fs.path.join(arena, &.{ px2_dir, "model.safetensors" }),
            .license = "Apache 2.0 code; v2 weights proprietary/restricted (check upstream Protenix terms)",
            .direct_url = null,
            .setup_hint = "uv run scripts/export_protenix2_safetensors.py <protenix_base_default_v2.0.0.pt> ~/.cache/zfold/protenix2/model.safetensors",
        },
        .{
            .id = "chai1",
            .path = try std.fs.path.join(arena, &.{ chai_dir, "model.safetensors" }),
            .license = "Apache 2.0 (Chai Discovery Chai-1)",
            .direct_url = null,
            .setup_hint = "uv run scripts/export_chai1_safetensors.py <chai1_models_v2> ~/.cache/zfold/chai1/",
        },
        .{
            .id = "esmfold2",
            .path = try std.fs.path.join(arena, &.{ ef2_dir, "model.safetensors" }),
            .license = "MIT / Upstream Biohub terms (biohub/ESMFold2-Experimental-Fast)",
            .direct_url = "https://huggingface.co/biohub/ESMFold2-Experimental-Fast/resolve/main/model.safetensors",
            .setup_hint = "direct download supported via --setup-weights --model esmfold2 (+ ESMC-6B)",
        },
        .{
            .id = "bioemu2",
            .path = try std.fs.path.join(arena, &.{ be2_dir, "model.safetensors" }),
            .license = "MIT (Microsoft BioEmu2-preview)",
            .direct_url = null,
            .setup_hint = "uv run scripts/export_bioemu2_safetensors.py <checkpoint.ckpt> ~/.cache/zfold/bioemu2/model.safetensors",
        },
        .{
            .id = "e1",
            .path = try std.fs.path.join(arena, &.{ sf2_root, "e1-600m", "model.safetensors" }),
            .license = "Upstream Profluent-Bio E1-600M license",
            .direct_url = null,
            .setup_hint = "hf download Profluent-Bio/E1-600m --local-dir ~/.cache/simplefold2/e1-600m",
        },
        .{
            .id = "esmc",
            .path = try std.fs.path.join(arena, &.{ sf2_root, "esmc-6b", "model.safetensors" }),
            .license = "MIT (biohub/ESMC-6B; legacy EvolutionaryScale releases use Cambrian Open License)",
            .direct_url = null,
            .setup_hint = "hf download biohub/ESMC-6B --local-dir ~/.cache/simplefold2/esmc-6b",
        },
        .{
            .id = "155m",
            .path = try std.fs.path.join(arena, &.{ sf2_root, "simplefold2_155m", "model.safetensors" }),
            .license = "MIT code; weights Apple ML Research Model License (non-commercial research)",
            .direct_url = null,
            .setup_hint = "hf download apple/SimpleFold2 --local-dir ~/.cache/simplefold2/simplefold2_155m",
        },
    };

    std.debug.print("zfold {s} — weight setup (weights are never bundled; upstream licenses apply)\n\n", .{build_options.version});
    if (!cfg.model_set) {
        std.debug.print("  {s:<14} {s:<8} {s:<10} {s}\n", .{ "MODEL", "STATE", "DOWNLOAD", "LICENSE" });
        for (specs) |sp| {
            const ready = zfold.safetensors.statFingerprint(arena, io, sp.path) != null;
            std.debug.print("  {s:<14} {s:<8} {s:<10} {s}\n", .{
                sp.id,
                if (ready) "READY" else "missing",
                if (sp.direct_url != null) "direct" else "export",
                sp.license,
            });
        }
        std.debug.print("\nTip: pass --setup-weights --model <m1,m2,...> to download direct checkpoints or show export commands.\n", .{});
        return;
    }

    var it = std.mem.splitScalar(u8, cfg.model, ',');
    while (it.next()) |raw| {
        const name = std.mem.trim(u8, raw, " \t\r\n");
        if (name.len == 0) continue;
        var matched: ?WeightSpec = null;
        for (specs) |sp| {
            if (std.mem.eql(u8, sp.id, name) or
                (std.mem.eql(u8, name, "of") and std.mem.eql(u8, sp.id, "openfold")) or
                (std.mem.eql(u8, name, "ef2") and std.mem.eql(u8, sp.id, "esmfold2")) or
                (std.mem.eql(u8, name, "px2") and std.mem.eql(u8, sp.id, "protenix2")))
            {
                matched = sp;
                break;
            }
        }
        const sp = matched orelse {
            std.debug.print("[setup-weights] {s}: unknown model id\n", .{name});
            continue;
        };
        if (zfold.safetensors.statFingerprint(arena, io, sp.path) != null) {
            std.debug.print("[setup-weights] {s}: READY ({s}) | License: {s}\n", .{ sp.id, sp.path, sp.license });
            continue;
        }
        if (sp.direct_url) |url| {
            std.debug.print("[setup-weights] {s}: downloading from {s}\n  License: {s}\n  Target:  {s}\n", .{ sp.id, url, sp.license, sp.path });
            if (std.fs.path.dirname(sp.path)) |dir| {
                if (dir.len > 0) try std.Io.Dir.cwd().createDirPath(io, dir);
            }
            const part_path = try std.fmt.allocPrint(arena, "{s}.part", .{sp.path});
            var child = try std.process.spawn(io, .{
                .argv = &.{ "curl", "-fL", "--retry", "3", "-o", part_path, url },
            });
            const term = try child.wait(io);
            switch (term) {
                .exited => |code| {
                    if (code != 0) {
                        std.Io.Dir.cwd().deleteFile(io, part_path) catch {};
                        fail("curl failed for {s} (exit {d})", .{ sp.id, code });
                    }
                },
                else => {
                    std.Io.Dir.cwd().deleteFile(io, part_path) catch {};
                    fail("curl terminated abnormally for {s}", .{sp.id});
                },
            }
            try std.Io.Dir.cwd().rename(part_path, std.Io.Dir.cwd(), sp.path, io);
            std.debug.print("[setup-weights] {s}: downloaded cleanly.\n", .{sp.id});
        } else {
            std.debug.print("[setup-weights] {s}: missing ({s})\n  License: {s}\n  Setup:   {s}\n", .{ sp.id, sp.path, sp.license, sp.setup_hint });
        }
    }
}
