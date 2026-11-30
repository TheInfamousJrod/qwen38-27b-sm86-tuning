# CUDA Profiling & Hardware Physics Notes (Qwen3.8-27B on SM86 RTX 3090)

This document records the per-op `torch.profiler` decode step anatomy, memory bandwidth rooflines, and critical bugs discovered while optimizing `Qwen/Qwen3.8-27B` on Ampere SM86 (`4x RTX 3090` BF16 and `2x RTX 3090` FP8).

## 1. Per-Kernel Decode Step Anatomy (`4x RTX 3090` BF16, `DFlash2-W4A16 k=7`)

Measured inside CUDA-graph replay (`22.55 ms/step`, `batch=1`, `8` target tokens verified per step):

| Kernel Group | Time (ms/step) | Share | Effective Bandwidth / Notes |
|---|---:|---:|---|
| Target BF16 dense GEMMs (`64x64_sliced1x2`) | `15.31 ms` | `67.9%` | **`849 GB/s`** (`90.7%` of RTX 3090 `936 GB/s` HBM3 roofline) |
| `TP4_HIERAR` AllReduce (`hier2_push_reg_kernel`, 145 calls) | `3.13 ms` | `13.9%` | `21.5 us/call` (`VLLM_TP4_BLOCKS_H2SM=2` beats `8` by `-0.66 ms` and `HIER2SM=0` by `-2.18 ms`) |
| Fused GDN MTP decode (`gdn_decode_post_conv_mtp`) | `1.05 ms` | `4.7%` | Active for `k <= 8` (`MAX_FUSED_GDN_MTP_TOKENS = 9`); for `k=11`, `E006b` strided views optimize fallback |
| Target BF16 `lm_head` (`248,320` vocab, TP4 sharded) | `0.73 ms` | `3.2%` | **`870 GB/s`** (`93.0%` of HBM roofline) |
| DFlash2 drafter (5 layers W4A16 Marlin + NVFP4 `lm_head`) | `0.70 ms` | `3.1%` | `0.48 ms` 5 draft layers + `0.22 ms` NVFP4 `lm_head` (`-0.51 ms` saved vs BF16 `lm_head`) |
| Target FlashInfer attention, DFlash2 SWA, norms, conv1d, act | `0.97 ms` | `4.3%` | `E042` 3D split-KV Triton SWA covers `q_len <= 16` |
| Unattributed launch / sync overhead | `0.66 ms` | `2.9%` | Eliminated host sync via `E052` plan-without-wait |
| **Total verified decode step** | **`22.55 ms`** | **`100%`** | Target GEMMs + `lm_head` alone consume `71.1%` at `91-93%` HBM roofline |

### Key Takeaway
Because the unquantized BF16 target GEMMs and `lm_head` already run at **91 to 93% of RTX 3090 HBM bandwidth** (`16.04 ms` physical floor per step), the single biggest remaining lossless multiplier on 4x RTX 3090 is **increasing accepted tokens per target forward pass** while keeping the drafter pass under `1 ms`:
- Moving from `block_size=8` (`incoai` / `syvai`, capped at `k=7`, `244-254 tok/s`) to `block_size=16` (`nace-ai/Qwen3.8-27B-DFlash2-Kapitsa`, `k=11`) lifted `reasoning-v1` to `289-298 tok/s`.
- Packing `Kapitsa` weights to W4A16 Marlin (`4.0 GB -> 1.2 GB`, `tools/quantize_kapitsa_drafter.py`) cut drafter weight reads by `3.3x`, freed `2.8 GB` VRAM per rank (fitting the full `262,144` context with `301,885` BF16 KV tokens), and lifted `reasoning-v1` to **`327.3 tok/s`** (`4x BF16`) and **`329.7 tok/s`** (`2x FP8`) with zero target quality loss.

## 2. Critical Bug Found: `VLLM_TP4_HIER_CE=1` Corruption on `H >= 5120`

On models with `hidden_size = 5120` (like Qwen3.8-27B), enabling `VLLM_TP4_HIER_CE=1` or `VLLM_TP4_AG_CE=1` in `vllm-nvlink-pair-comm` corrupted payloads larger than `262 KB` (cold prefills >240 tokens and `c=4` decode batches of `32 * 5120 * 2 = 327 KB`), producing repetition garbage and poisoning subsequent tool calls. It was never triggered on `H=3072` decode (`32 * 3072 * 2 = 196 KB < 262 KB`).

**Fix:** Always set **`VLLM_TP4_HIER_CE=0`** and **`VLLM_TP4_AG_CE=0`** while keeping `VLLM_TP4_HIERAR=1`, `VLLM_TP4_HIER2SM=1`, and `VLLM_TP4_BLOCKS_H2SM=2`. Verified 100% clean across standalone tools, `c=4` concurrency, post-`c=4` tools, and full `228K` cold/warm `vllm-honest-bench` recall.

## 3. Why `2x RTX 3090` Needs `--language-model-only` and `--kv-cache-memory-bytes`

On `48 GB` total VRAM (`2x RTX 3090`), `Qwen/Qwen3.8-27B-FP8` (`~14.8 GiB/GPU`) plus `Kapitsa-BF16` (`~2.0 GiB/GPU`) leaves `~6.5 GiB/GPU` before warmup when `--language-model-only` skips the unused vision encoder and `0.16 GiB` multimodal image embedding cache.

However, in vLLM `0.34.0rc1`:
1. `extensible_kv_cache` (enabled by default unless `--kv-cache-memory-bytes` is set) conservatively shrank the post-warmup KV pool from `5.22 GiB` free down to `2.68 GiB` (`42K` max context).
2. `--mamba-cache-mode align` padded the hybrid KV groups to an LCM block size of `896` tokens (`220%` KV memory waste).

Passing `--language-model-only --kv-cache-memory-bytes 4400000000` (for `Kapitsa-BF16`, `85,958` lossless BF16 KV tokens with `~800 MiB` prefill headroom) or `5600000000` (for `Kapitsa-W4A16`, `135,729` lossless BF16 KV tokens) and omitting `--mamba-cache-mode align` cleanly unlocks `80K` to `131K` lossless BF16 context on two RTX 3090s with zero OOMs.

## 4. `vllm-honest-bench` Qwen3.8 MMLU Fix

Stock `mmlu_eval.py` only sent `chat_template_kwargs={"reasoning_effort": "none"}`. Qwen3.8's chat template ignores `reasoning_effort` and instead checks `enable_thinking`, causing raw `<think>` tokens to pollute single-token letter scoring (`10.35%`). Passing `{"reasoning_effort": "none", "enable_thinking": False}` restored clean single-token MMLU-1140 scoring (`83.07%`, `947/1140`, 0 errors) on both 4x BF16 and 2x FP8.
