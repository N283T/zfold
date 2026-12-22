//! zfold — standalone multi-model protein structure prediction (SimpleFold2, Boltz-2) in Zig + Apple Metal.

pub const metal = @import("metal.zig");
pub const safetensors = @import("safetensors.zig");
pub const gpu = @import("gpu.zig");
pub const aa_templates = @import("aa_templates.zig");
pub const nucleic_templates = @import("nucleic_templates.zig");
pub const ligand = @import("ligand.zig");
pub const featurize = @import("featurize.zig");
pub const msa = @import("msa.zig");
pub const e1 = @import("e1.zig");
pub const esmc = @import("esmc.zig");
pub const sf2 = @import("sf2.zig");
pub const confidence = @import("confidence.zig");
pub const pairformer = @import("pairformer.zig");
pub const boltz2 = @import("boltz2.zig");
pub const affinity = @import("affinity.zig");
pub const structure_io = @import("structure_io.zig");
pub const rgi = @import("rgi.zig");
pub const inpaint = @import("inpaint.zig");
pub const shellfold = @import("shellfold.zig");
pub const screen = @import("screen.zig");
pub const ipsae = @import("ipsae.zig");
pub const posebusters = @import("posebusters.zig");
pub const bioemu2 = @import("bioemu2.zig");
pub const af2_constants = @import("af2_constants.zig");
pub const af2 = @import("af2.zig");
pub const esmfold2_constants = @import("esmfold2_constants.zig");
pub const esmfold2 = @import("esmfold2.zig");
pub const protenix2 = @import("protenix2.zig");
pub const esm2 = @import("esm2.zig");
pub const chai1 = @import("chai1.zig");
pub const cif_writer = @import("cif_writer.zig");

test {
    _ = metal;
    _ = safetensors;
    _ = gpu;
    _ = featurize;
    _ = msa;
    _ = ligand;
    _ = boltz2;
    _ = affinity;
    _ = structure_io;
    _ = rgi;
    _ = inpaint;
    _ = shellfold;
    _ = screen;
    _ = ipsae;
    _ = posebusters;
    _ = bioemu2;
    _ = af2;
    _ = esmfold2;
    _ = protenix2;
    _ = esm2;
    _ = chai1;
}
