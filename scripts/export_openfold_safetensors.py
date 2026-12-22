#!/usr/bin/env python3
"""Convert official OpenFold PyTorch (.pt) checkpoint to zfold AF2 .safetensors format.

Supports OpenFold `finetuning_no_templ_ptm_1.pt` (and other monomer pTM / no-template
checkpoints from https://openfold.s3.amazonaws.com/openfold_params/).

The output .safetensors uses the exact tensor naming and layout expected by
`zfold/src/af2.zig`, enabling native Apple Metal BF16 / Q8 / Q4 inference.
"""

import argparse
from pathlib import Path
import torch
from safetensors.torch import save_file


def convert_openfold_to_zfold(src_path: Path, dst_path: Path) -> None:
    print(f"Loading OpenFold checkpoint: {src_path}")
    sd = torch.load(str(src_path), map_location="cpu", weights_only=False)
    if "ema" in sd and isinstance(sd["ema"], dict) and "params" in sd["ema"]:
        sd = sd["ema"]["params"]
    elif "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]

    out: dict[str, torch.Tensor] = {}

    def put(dst_key: str, tensor: torch.Tensor) -> None:
        out[dst_key] = tensor.detach().to(torch.float32).contiguous()

    def copy_linear(src_pfx: str, dst_pfx: str, has_bias: bool = True) -> None:
        put(f"{dst_pfx}.weight", sd[f"{src_pfx}.weight"])
        if has_bias and f"{src_pfx}.bias" in sd:
            put(f"{dst_pfx}.bias", sd[f"{src_pfx}.bias"])

    def copy_ln(src_pfx: str, dst_pfx: str) -> None:
        put(f"{dst_pfx}.scale", sd[f"{src_pfx}.weight"])
        put(f"{dst_pfx}.bias", sd[f"{src_pfx}.bias"])

    def copy_mha(src_pfx: str, dst_pfx: str) -> None:
        q = sd[f"{src_pfx}.linear_q.weight"]
        k = sd[f"{src_pfx}.linear_k.weight"]
        v = sd[f"{src_pfx}.linear_v.weight"]
        put(f"{dst_pfx}.qkv.weight", torch.cat([q, k, v], dim=0))
        copy_linear(f"{src_pfx}.linear_g", f"{dst_pfx}.gate", True)
        copy_linear(f"{src_pfx}.linear_o", f"{dst_pfx}.out", True)

    def copy_msa_row(src_pfx: str, dst_pfx: str) -> None:
        copy_ln(f"{src_pfx}.layer_norm_m", f"{dst_pfx}.layer_norm_in")
        copy_ln(f"{src_pfx}.layer_norm_z", f"{dst_pfx}.layer_norm_z")
        copy_linear(f"{src_pfx}.linear_z", f"{dst_pfx}.linear_z", False)
        copy_mha(f"{src_pfx}.mha", f"{dst_pfx}.mha")

    def copy_transition(src_pfx: str, dst_pfx: str) -> None:
        copy_ln(f"{src_pfx}.layer_norm", f"{dst_pfx}.layer_norm")
        copy_linear(f"{src_pfx}.linear_1", f"{dst_pfx}.linear_1", True)
        copy_linear(f"{src_pfx}.linear_2", f"{dst_pfx}.linear_2", True)

    def copy_opm(src_pfx: str, dst_pfx: str) -> None:
        copy_ln(f"{src_pfx}.layer_norm", f"{dst_pfx}.layer_norm")
        copy_linear(f"{src_pfx}.linear_1", f"{dst_pfx}.linear1", True)
        copy_linear(f"{src_pfx}.linear_2", f"{dst_pfx}.linear2", True)
        copy_linear(f"{src_pfx}.linear_out", f"{dst_pfx}.linear_out", True)

    def copy_tri_mul(src_pfx: str, dst_pfx: str) -> None:
        copy_ln(f"{src_pfx}.layer_norm_in", f"{dst_pfx}.layer_norm")
        copy_ln(f"{src_pfx}.layer_norm_out", f"{dst_pfx}.core.layer_norm_out")
        # Both OpenFold tri_mul_out (ik,jk) and tri_mul_in (ki,kj) match zfold tri_mul_packed directly!
        w = torch.cat([
            sd[f"{src_pfx}.linear_a_p.weight"],
            sd[f"{src_pfx}.linear_b_p.weight"],
            sd[f"{src_pfx}.linear_a_g.weight"],
            sd[f"{src_pfx}.linear_b_g.weight"],
        ], dim=0)
        b = torch.cat([
            sd[f"{src_pfx}.linear_a_p.bias"],
            sd[f"{src_pfx}.linear_b_p.bias"],
            sd[f"{src_pfx}.linear_a_g.bias"],
            sd[f"{src_pfx}.linear_b_g.bias"],
        ], dim=0)
        put(f"{dst_pfx}.core.glu_ab.linear.weight", w)
        put(f"{dst_pfx}.core.glu_ab.linear.bias", b)
        copy_linear(f"{src_pfx}.linear_z", f"{dst_pfx}.core.glu_out.linear", True)
        copy_linear(f"{src_pfx}.linear_g", f"{dst_pfx}.core.glu_out.gate", True)

    def copy_tri_att(src_pfx: str, dst_pfx: str) -> None:
        copy_ln(f"{src_pfx}.layer_norm", f"{dst_pfx}.layer_norm")
        copy_linear(f"{src_pfx}.linear", f"{dst_pfx}.linear", False)
        copy_mha(f"{src_pfx}.mha", f"{dst_pfx}.mha")

    def copy_pair_stack(src_pfx: str, dst_pfx: str) -> None:
        copy_tri_mul(f"{src_pfx}.tri_mul_out", f"{dst_pfx}.tri_mul_out")
        copy_tri_mul(f"{src_pfx}.tri_mul_in", f"{dst_pfx}.tri_mul_in")
        copy_tri_att(f"{src_pfx}.tri_att_start", f"{dst_pfx}.tri_att_start")
        copy_tri_att(f"{src_pfx}.tri_att_end", f"{dst_pfx}.tri_att_end")
        copy_transition(f"{src_pfx}.pair_transition", f"{dst_pfx}.pair_transition")

    # 1. InputEmbedder
    copy_linear("input_embedder.linear_tf_z_i", "input_embedder.linear_i")
    copy_linear("input_embedder.linear_tf_z_j", "input_embedder.linear_j")
    copy_linear("input_embedder.linear_tf_m", "input_embedder.linear_target_msa")
    copy_linear("input_embedder.linear_msa_m", "input_embedder.linear_msa")
    copy_linear("input_embedder.linear_relpos", "input_embedder.relpos_encoding.linear")

    # 2. RecyclingEmbedder
    copy_ln("recycling_embedder.layer_norm_m", "recycling_embedder.layer_norm_m")
    copy_ln("recycling_embedder.layer_norm_z", "recycling_embedder.layer_norm_z")
    copy_linear("recycling_embedder.linear", "recycling_embedder.linear")

    # 3. ExtraMSAEmbedder + ExtraMSAStack
    copy_linear("extra_msa_embedder.linear", "extra_msa_embedder.linear")
    n_extra = 0
    while f"extra_msa_stack.blocks.{n_extra}.core.msa_transition.linear_1.bias" in sd:
        sp = f"extra_msa_stack.blocks.{n_extra}"
        dp = f"extra_msa_stack.blocks.block_{n_extra + 1}"
        copy_msa_row(f"{sp}.msa_att_row", f"{dp}.msa_att_row")
        copy_ln(f"{sp}.msa_att_col.layer_norm_m", f"{dp}.msa_att_col.layer_norm")
        copy_linear(f"{sp}.msa_att_col.global_attention.linear_q", f"{dp}.msa_att_col.linear_q", False)
        copy_linear(f"{sp}.msa_att_col.global_attention.linear_k", f"{dp}.msa_att_col.linear_k", False)
        copy_linear(f"{sp}.msa_att_col.global_attention.linear_v", f"{dp}.msa_att_col.linear_v", False)
        copy_linear(f"{sp}.msa_att_col.global_attention.linear_g", f"{dp}.msa_att_col.linear_g", True)
        copy_linear(f"{sp}.msa_att_col.global_attention.linear_o", f"{dp}.msa_att_col.linear_o", True)
        copy_transition(f"{sp}.core.msa_transition", f"{dp}.msa_transition")
        copy_opm(f"{sp}.core.outer_product_mean", f"{dp}.outer_product_mean")
        copy_pair_stack(f"{sp}.core", f"{dp}.pair_stack")
        n_extra += 1

    # 4. EvoformerStack
    n_evo = 0
    while f"evoformer.blocks.{n_evo}.core.msa_transition.linear_1.bias" in sd:
        sp = f"evoformer.blocks.{n_evo}"
        dp = f"evoformer.blocks.block_{n_evo + 1}"
        copy_msa_row(f"{sp}.msa_att_row", f"{dp}.msa_att_row")
        copy_ln(f"{sp}.msa_att_col._msa_att.layer_norm_m", f"{dp}.msa_att_col.layer_norm")
        copy_mha(f"{sp}.msa_att_col._msa_att.mha", f"{dp}.msa_att_col.mha")
        copy_transition(f"{sp}.core.msa_transition", f"{dp}.msa_transition")
        copy_opm(f"{sp}.core.outer_product_mean", f"{dp}.outer_product_mean")
        copy_pair_stack(f"{sp}.core", f"{dp}.pair_stack")
        n_evo += 1

    copy_linear("evoformer.linear", "evoformer.single_projection")

    # 5. StructureModule
    copy_ln("structure_module.layer_norm_s", "structure_module.layer_norm_s")
    copy_linear("structure_module.linear_in", "structure_module.linear_in")
    copy_ln("structure_module.layer_norm_z", "structure_module.layer_norm_z")
    copy_linear("structure_module.ipa.linear_q", "structure_module.fold.ipa.linear_q")
    copy_linear("structure_module.ipa.linear_kv", "structure_module.fold.ipa.linear_kv")
    copy_linear("structure_module.ipa.linear_q_points", "structure_module.fold.ipa.linear_q_pts.linear")
    copy_linear("structure_module.ipa.linear_kv_points", "structure_module.fold.ipa.linear_kv_pts.linear")
    copy_linear("structure_module.ipa.linear_b", "structure_module.fold.ipa.linear_b")
    put("structure_module.fold.ipa.head_weights.w", sd["structure_module.ipa.head_weights"])
    copy_linear("structure_module.ipa.linear_out", "structure_module.fold.ipa.linear_out")
    copy_ln("structure_module.layer_norm_ipa", "structure_module.fold.layer_norm_ipa")
    copy_linear("structure_module.transition.layers.0.linear_1", "structure_module.fold.transition.layers.layer_1.chain.layer_1")
    copy_linear("structure_module.transition.layers.0.linear_2", "structure_module.fold.transition.layers.layer_1.chain.layer_2")
    copy_linear("structure_module.transition.layers.0.linear_3", "structure_module.fold.transition.layers.layer_1.chain.layer_3")
    copy_ln("structure_module.transition.layer_norm", "structure_module.fold.transition.layer_norm")
    copy_linear("structure_module.bb_update.linear", "structure_module.fold.backbone_update.linear")
    copy_linear("structure_module.angle_resnet.linear_in", "structure_module.fold.angle_resnet.linear_in")
    copy_linear("structure_module.angle_resnet.linear_initial", "structure_module.fold.angle_resnet.linear_initial")
    copy_linear("structure_module.angle_resnet.layers.0.linear_1", "structure_module.fold.angle_resnet.blocks.layer_1.linear_1")
    copy_linear("structure_module.angle_resnet.layers.0.linear_2", "structure_module.fold.angle_resnet.blocks.layer_1.linear_2")
    copy_linear("structure_module.angle_resnet.layers.1.linear_1", "structure_module.fold.angle_resnet.blocks.layer_2.linear_1")
    copy_linear("structure_module.angle_resnet.layers.1.linear_2", "structure_module.fold.angle_resnet.blocks.layer_2.linear_2")
    copy_linear("structure_module.angle_resnet.linear_out", "structure_module.fold.angle_resnet.linear_out")

    # 6. Auxiliary heads
    copy_ln("aux_heads.plddt.layer_norm", "aux_heads.plddt.layer_norm")
    copy_linear("aux_heads.plddt.linear_1", "aux_heads.plddt.linear_1")
    copy_linear("aux_heads.plddt.linear_2", "aux_heads.plddt.linear_2")
    copy_linear("aux_heads.plddt.linear_3", "aux_heads.plddt.linear_3")
    if "aux_heads.tm.linear.weight" in sd:
        copy_linear("aux_heads.tm.linear", "aux_heads.tm.linear")

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(dst_path))
    total_params = sum(t.numel() for t in out.values())
    print(f"Exported {len(out)} tensors ({total_params / 1e6:.2f}M params, "
          f"extra={n_extra}, evo={n_evo}) -> {dst_path} ({dst_path.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export OpenFold .pt to zfold safetensors")
    parser.add_argument(
        "--src",
        type=Path,
        default=Path.home() / ".cache/zfold/openfold/finetuning_no_templ_ptm_1.pt",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path.home() / ".cache/zfold/openfold/model.safetensors",
    )
    args = parser.parse_args()
    convert_openfold_to_zfold(args.src, args.dst)


if __name__ == "__main__":
    main()
