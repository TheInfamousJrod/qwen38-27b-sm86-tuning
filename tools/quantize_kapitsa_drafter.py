#!/usr/bin/env python3
"""
Pack an Apache 2.0 BF16 Qwen3.8 DFlash2 drafter (such as
nace-ai/Qwen3.8-27B-DFlash2-Kapitsa) into a compressed-tensors symmetric
pack-quantized Marlin checkpoint (W4A16 or W8A16) on CPU in ~15 seconds.

Why this is strictly lossless with respect to the target model:
  In speculative decoding (DFlash2), the target model verifies every drafted
  token in parallel using exact rejection sampling (greedy argmax match at
  temperature=0, or exact target distribution rejection sampling at temp>0).
  Quantizing the drafter weights only reduces drafter HBM reads and VRAM
  footprint (4.0 GB -> 1.2 GB for W4A16); it never alters target output quality.

Example:
  python3 tools/quantize_kapitsa_drafter.py \
    --src /path/to/nace-ai/Qwen3.8-27B-DFlash2-Kapitsa \
    --out /path/to/Qwen3.8-27B-DFlash2-Kapitsa-W4A16 \
    --bits 4
"""
import argparse
import glob
import json
import os
import torch
from safetensors.torch import load_file, save_file


def make_quant_config(bits: int, group_size: int) -> dict:
    if bits == 4:
        ignore = [
            "re:.*kernel_projection$",
            "re:.*candidate_selector.*",
            "re:.*hidden_projection$",
        ]
    else:
        ignore = [
            "candidate_selector",
            "re:.*_conv.*",
        ]
    return {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "kv_cache_scheme": None,
        "global_compression_ratio": None,
        "sparsity_config": {},
        "transform_config": {},
        "ignore": ignore,
        "config_groups": {
            "group_0": {
                "format": "pack-quantized",
                "input_activations": None,
                "output_activations": None,
                "targets": ["Linear"],
                "weights": {
                    "actorder": None,
                    "block_structure": None,
                    "dynamic": False,
                    "group_size": group_size,
                    "num_bits": bits,
                    "observer": "memoryless_minmax",
                    "observer_kwargs": {},
                    "scale_dtype": None,
                    "strategy": "group",
                    "symmetric": True,
                    "type": "int",
                    "zp_dtype": None,
                },
            }
        },
    }


def quantize_pack(
    w_bf16: torch.Tensor,
    bits: int,
    group_size: int = 128,
    scale_dtype: torch.dtype = torch.float16,
):
    """Symmetric group-wise RTN quantization packed into compressed-tensors int32 layout."""
    n, k = w_bf16.shape
    if k % group_size != 0:
        raise ValueError(f"Weight K={k} is not divisible by group_size={group_size}")
    w = w_bf16.float().reshape(n, k // group_size, group_size)
    max_q = (1 << (bits - 1)) - 1  # 7 (INT4) or 127 (INT8)
    min_q = -(1 << (bits - 1))     # -8 (INT4) or -128 (INT8)
    amax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = (amax / float(max_q)).to(scale_dtype)
    q = torch.round(w / scale.float()).clamp(min_q, max_q).to(torch.int32)
    # compressed-tensors symmetric pack-quantized uses unsigned offset +(2^(bits-1))
    q = (q + (1 << (bits - 1))).reshape(n, k)
    per = 32 // bits
    q_grp = q.reshape(n, k // per, per)
    packed = torch.zeros((n, k // per), dtype=torch.int32)
    for i in range(per):
        packed |= q_grp[:, :, i] << (i * bits)
    return packed, scale.squeeze(-1).contiguous(), torch.tensor([n, k], dtype=torch.int64)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack BF16 Qwen3.8 DFlash2 drafter to W4A16 or W8A16 Marlin.")
    ap.add_argument("--src", required=True, help="Directory containing BF16 DFlash2 config.json and *.safetensors")
    ap.add_argument("--out", required=True, help="Output directory for quantized drafter checkpoint")
    ap.add_argument("--bits", type=int, choices=[4, 8], default=4, help="Weight bitwidth (4=W4A16, 8=W8A16)")
    ap.add_argument("--group-size", type=int, default=128, help="Symmetric quantization group size (default: 128)")
    args = ap.parse_args()

    st_files = sorted(glob.glob(os.path.join(args.src, "*.safetensors")))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {args.src}")
    cfg_path = os.path.join(args.src, "config.json")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"config.json not found in {args.src}")

    src_st = {}
    for fp in st_files:
        src_st.update(load_file(fp))

    scale_dtype = torch.float16 if args.bits == 4 else torch.float32
    out_st = {}
    q_count = 0
    quant_suffixes = (
        ".self_attn.q_proj",
        ".self_attn.k_proj",
        ".self_attn.v_proj",
        ".self_attn.o_proj",
        ".mlp.gate_proj",
        ".mlp.up_proj",
        ".mlp.down_proj",
    )
    for name, tensor in src_st.items():
        should_q = name == "fc.weight" or (
            name.endswith(".weight") and any(s in name for s in quant_suffixes)
        )
        if should_q:
            stem = name[:-7]
            packed, scale, shape = quantize_pack(
                tensor, bits=args.bits, group_size=args.group_size, scale_dtype=scale_dtype
            )
            out_st[f"{stem}.weight_packed"] = packed
            out_st[f"{stem}.weight_scale"] = scale
            out_st[f"{stem}.weight_shape"] = shape
            q_count += 1
        else:
            out_st[name] = tensor

    os.makedirs(args.out, exist_ok=True)
    out_st_path = os.path.join(args.out, "model.safetensors")
    save_file(out_st, out_st_path)

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["quantization_config"] = make_quant_config(args.bits, args.group_size)
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    sz_mb = os.path.getsize(out_st_path) / (1024 * 1024)
    print(f"[DONE] Exported W{args.bits}A16 drafter -> {args.out} ({q_count} linear layers quantized, {sz_mb:.1f} MB)")


if __name__ == "__main__":
    main()
