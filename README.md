# qwen38-27b-sm86-tuning

**Lossless SM86 (RTX 3090) optimization toolkit for `Qwen/Qwen3.8-27B`: up to `327.3 tok/s` in full unquantized BF16 (`4x RTX 3090`, full `262K` lossless BF16 KV cache) and `329.7 tok/s` in official FP8 (`2x RTX 3090`, `131K` lossless BF16 KV cache) with zero meaningful quality loss.**

> **Live Interactive Benchmark Report & Raw Audit Receipts:** [View the full Qwen3.8-27B optimization report (speed ladders, CUDA roofline anatomy, LocalMaxxing receipts, and scrubbed HTML audit reports)](https://theinfamousjrod.github.io/qwen38-27b-sm86-tuning/)

This repository provides a reproducible, fail-fast, environment-variable-gated vLLM overlay, standalone DFlash2 Kapitsa W4A16/W8A16 CPU packer, parameterized TP4 BF16 and TP2 FP8 launch scripts, and complete `torch.profiler`, `vllm-honest-bench`, and LocalMaxxing verification results for Ampere SM86 workstations.

---

## Headline Results (RTX 3090, 330 W TDP, vLLM `0.34.0rc1`)

### 1. 4x RTX 3090 (96 GB VRAM, 2x NVLink4 Pairs) - Full Unquantized BF16 (`Qwen/Qwen3.8-27B`)

| Configuration | Context / Lossless BF16 KV | `reasoning-v1` | `code-v1` | Speedup vs. Vanilla | Quality Gate |
|---|---|---:|---:|---:|---|
| Vanilla vLLM (`spec=none`, PYNCCL) | `262K` | `48.67 tok/s` (probe) | `48.61 tok/s` (probe) | `1.00x` | Gold ref (`98.0%` GSM8K, `14/14` goldens, 100% 16K..240K recall) |
| Vanilla vLLM + native MTP (`k=3`) | `262K` | `98.29 tok/s` (probe) | `94.43 tok/s` (probe) | `2.02x` | Baseline MTP |
| SM86 Overlay + `incoai/DFlash2` BF16 (`k=7`) | `262K` | `244.1 tok/s` | `160.3 tok/s` | `5.02x` | Clean tools + `c=4` |
| SM86 Overlay + `syvai/DFlash2-W4A16` (`k=7`) | `262K` | `253.4 tok/s` | `155.0 tok/s` | `5.21x` | Clean tools + `c=4` |
| **SM86 Overlay + `nace-ai/Kapitsa` BF16 (`k=11`, public HF)** | **`250K` (`257,575` tok)** | **`289.3 to 298.0 tok/s`** | **`144.7 to 171.4 tok/s`** | **`5.94x to 6.12x`** | **PASS (`83.07%` MMLU-1140, `98.5%` GSM8K-200, `14/14`, 100% 16K..228K recall)** |
| **SM86 Overlay + `Kapitsa-W8A16` (`k=11`, local packer)** | **`262K` (`289,657` tok)** | **`305.0 tok/s`** | **`157.5 tok/s`** | **`6.27x`** | Lossless BF16 target verification |
| **SM86 Overlay + `Kapitsa-W4A16` (`k=11`, local packer)** | **`262K` (`301,885` tok)** | **`327.3 tok/s`** | **`154.1 tok/s`** | **`6.72x`** | Lossless BF16 target verification |

### 2. 2x RTX 3090 (48 GB VRAM, 1x NVLink4 Pair) - Official 8-Bit Shootout & Optimization

First, we ran a stock vLLM 8-bit shootout across three Apache 2.0 8-bit formats on 2x RTX 3090 against our `83.07%` (`947/1140`) BF16 MMLU-1140 gold reference:

| Checkpoint (Stock vLLM, `spec=none`) | Linear Kernel | Vanilla Decode | `ms/step` | `c=4` Agg | MMLU-1140 (vs. `83.07%` BF16) | Tools |
|---|---|---:|---:|---:|---:|---:|
| **`Qwen/Qwen3.8-27B-FP8`** (Official Qwen) | `MarlinFP8` W8A16 | **`52.83 tok/s`** | **`18.93 ms`** | **`194.1 tok/s`** | **`83.25%` (`949/1140`, `+0.18%`)** | `4/4` |
| `lued/Qwen3.8-27B-INT8-W8A16-MTP` | `Marlin` INT8 W8A16 | `52.44 tok/s` | `19.07 ms` | `192.7 tok/s` | `82.46%` (`940/1140`, `-0.61%`) | `4/4` |
| `Freaksterz/Qwen3.8-27B-SmoothQuant-W8A8-INT8` | `CutlassInt8` + `Marlin` | `49.18 tok/s` | `20.33 ms` | `184.7 tok/s` | `83.77%` (`955/1140`, `+0.70%`) | `4/4` |

Applying our SM86 overlay (`VLLM_TP2_NVLINK=1`, `--language-model-only`, explicit `--kv-cache-memory-bytes`, and DFlash2/Kapitsa) on 2x RTX 3090:

| Configuration (2x RTX 3090) | Context / Lossless BF16 KV | `reasoning-v1` | `code-v1` | Speedup vs. Vanilla FP8 | Quality Gate |
|---|---|---:|---:|---:|---|
| Vanilla `Qwen/Qwen3.8-27B-FP8` (`spec=none`) | `131K` (`164,036` tok) | `52.83 tok/s` (probe) | `52.73 tok/s` (probe) | `1.00x` | `83.25%` MMLU-1140, `4/4` tools |
| `FP8` + `VLLM_TP2_NVLINK=1` (`spec=none`) | `131K` (`151,478` tok) | `53.13 tok/s` (probe) | `53.03 tok/s` (probe) | `1.01x` | `c=4: 200.7 tok/s`, `4/4` tools |
| `FP8` + `syvai/DFlash2-W4A16` (`k=7`, public HF) | `131K` (`146,374` tok) | `263.7 tok/s` | `179.8 tok/s` | `4.99x` | Clean tools + `c=4` |
| `SmoothQuant-W8A8-INT8` + `nace-ai/Kapitsa` (`k=11`) | `98K` (`100,147` tok) | `263.4 tok/s` | `175.9 tok/s` | `5.36x` | Clean tools + `c=4` |
| **`FP8` + `nace-ai/Kapitsa` BF16 (`k=11`, public HF)** | **`80K` (`85,958` tok)** | **`291.0 to 291.4 tok/s`** | **`143.7 to 187.4 tok/s`** | **`5.51x`** | **PASS (`83.07%` MMLU-1140, `97.5%` GSM8K-200, `14/14`, 100% 16K..64K recall)** |
| **`FP8` + `Kapitsa-W4A16` (`k=11`, local packer)** | **`131K` (`135,729` tok)** | **`329.7 tok/s`** | **`149.3 tok/s`** | **`6.24x`** | Lossless FP8 target verification |

---

## Verified LocalMaxxing Submissions

All LocalMaxxing runs were submitted strictly using unmodified public Hugging Face models and drafters (`nace-ai/Qwen3.8-27B-DFlash2-Kapitsa`), validated with `lmx speed-test validate-local` and `dry-run` (`verifiedRun: true`, zero `SUSPICIOUS` flags), and monitored at 1 Hz under a 78 C hard thermal ceiling:

| Setup | Benchmark | Result | Status / ID |
|---|---|---|---|
| **4x RTX 3090 BF16** (`Qwen/Qwen3.8-27B`) | `reasoning-v1` | `289.3 tok/s` (`ttftMs=173.1`) | APPROVED (`cmx2q7jze001pny01h34b8z83`) |
| **4x RTX 3090 BF16** (`Qwen/Qwen3.8-27B`) | `code-v1` | `144.7 tok/s` (`ttftMs=148.99`) | APPROVED (`cmx2q7r0w001sny01m9pbiq9j`) |
| **4x RTX 3090 BF16** (`Qwen/Qwen3.8-27B`) | KV-cache (`16K, 65K, 131K, 200K`) | All 4 context points | APPROVED (`cmx2r06c5009tny01fct963r7`, `cmx2r0kn4009zny01cx5bh592`, `cmx2r0303009qny01au83uyxf`, `cmx2r0eeb009wny012ftj95pg`) |
| **4x RTX 3090 BF16** (`Qwen/Qwen3.8-27B`) | 18-cell Inference Matrix (`0..200K` x `c=1,2,4`) | 10 decode + 3 prefill cells | APPROVED |
| **4x RTX 3090 BF16** (`Qwen/Qwen3.8-27B`) | GSM8K eval shard (`102Q`) | `97.06%` (`99/102`) | APPROVED (`cmx2qyntv006hny0178bc38gb`) |
| **2x RTX 3090 FP8** (`Qwen/Qwen3.8-27B-FP8`) | `reasoning-v1` | `291.0 tok/s` (`ttftMs=163.11`) | APPROVED (`cmx2v6z4p00hgny01o29jpt5l`) |
| **2x RTX 3090 FP8** (`Qwen/Qwen3.8-27B-FP8`) | `code-v1` | `143.7 tok/s` (`ttftMs=137.11`) | APPROVED (`cmx2v7hw600hjny01if865ejd`) |
| **2x RTX 3090 FP8** (`Qwen/Qwen3.8-27B-FP8`) | KV-cache (`16K, 65K`) | Both context points | APPROVED (`cmx2v8f0b00hmny01gjcomr1o`, `cmx2v8fse00hpny0175jo9vez`) |
| **2x RTX 3090 FP8** (`Qwen/Qwen3.8-27B-FP8`) | Inference Matrix (`0..64K` x `c=1,2,4`) | 6 decode + 2 prefill cells | APPROVED |
| **2x RTX 3090 FP8** (`Qwen/Qwen3.8-27B-FP8`) | GSM8K eval shard (`102Q`) | `98.04%` (`100/102`) | APPROVED (`cmx2voa5300ijny013s6w3fpe`) |

---

## Full `vllm-honest-bench` Quality & Long-Context Recall Gates

| Metric | Vanilla 4x BF16 Gold | Optimized 4x BF16 (`Kapitsa k=11`) | Optimized 2x FP8 (`Kapitsa k=11`) |
|---|---:|---:|---:|
| **Golden answers** | `14/14` | `14/14` | `14/14` |
| **MMLU-1140 (letter logit, 0 errs)** | `83.07%` (`947/1140`) | `83.07%` (`947/1140`) | `83.07%` (`947/1140`) |
| **GSM8K-200** | `98.0%` | `98.5%` | `97.5%` |
| **Agentic tools (`roundtrip / parallel / json_schema`)** | `PASS / PASS / PASS` | `PASS / PASS / PASS` | `PASS / PASS / PASS` |
| **`16K` cold / warm needle recall & decode** | `9/9, 9/9` (`47.7 tok/s`) | `9/9, 9/9` (`200.0 tok/s`) | `9/9, 9/9` (`203.8 tok/s`) |
| **`32K` cold / warm needle recall & decode** | `9/9, 9/9` (`45.8 tok/s`) | `9/9, 9/9` (`221.1 tok/s`) | `9/9, 9/9` (`208.0 tok/s`) |
| **`64K` cold / warm needle recall & decode** | `6/6, 6/6` (`43.9 tok/s`) | `6/6, 6/6` (`218.4 tok/s`) | `6/6, 6/6` (`213.8 tok/s`) |
| **`128K` cold / warm needle recall & decode** | `6/6, 6/6` (`41.5 tok/s`) | `6/6, 6/6` (`184.4 tok/s`) | N/A (`80K` ctx) |
| **`228K` cold / warm needle recall & decode** | `6/6, 6/6` (`38.7 tok/s` at 240K) | `6/6, 6/6` (`186.2 tok/s`, **`4.81x`**) | N/A (`80K` ctx) |

---

## What Is Inside the SM86 Overlay (`build_qwen38_overlay.py`)

Every optimization is gated by an environment variable and verified fail-fast with exact source anchors and Python byte-compilation:

1. **User-space NVLink4 pair collectives** (`TheInfamousJrod/vllm-nvlink-pair-comm`):
   - `VLLM_TP4_HIERAR=1`, `VLLM_TP4_HIER2SM=1`, `VLLM_TP4_BLOCKS_H2SM=2`, **`VLLM_TP4_HIER_CE=0`**, **`VLLM_TP4_AG_CE=0`** on 4x RTX 3090 (see [`docs/PROFILING.md`](docs/PROFILING.md) for the `H=5120` CE-DMA corruption finding).
   - `VLLM_TP2_NVLINK=1` on 2x RTX 3090.
2. **DFlash2 single-PP `embed_tokens` fix:** Sets `has_own_embed_tokens = False` in `dflash/utils.py` so Qwen3.8 DFlash2 drafters share target embeddings cleanly.
3. **E044 (`VLLM_DFLASH_LM_HEAD_QUANT=nvfp4`):** Quantizes the 248K-vocab `lm_head` for the **drafter only** via `MarlinNvFp4LinearKernel` (`730 us -> 212 us` per step; target `lm_head` remains 100% BF16).
4. **E045 (`VLLM_DFLASH_LOCAL_ARGMAX=1`):** Replaces the full 248K-vocab FP32 AllGather in the drafter with a tiny vocab-parallel local argmax reduction.
5. **E006a/b/c + E043 (`VLLM_E006_SMALL_M=1`, `VLLM_E006_FAST=1`):** 1-wave split-K BF16 Triton GEMM (`SPLIT_K=40, BLOCK_N=32`) for narrow Qwen3.8 GDN `in_proj_ba` projections plus zero-copy strided GDN QKV/a/b views.
6. **E042 (`VLLM_TRITON_SWA_3D=1`):** 3D split-KV Triton non-causal sliding-window attention covering DFlash2 blocks up to `q_len <= 16`.
7. **E046 (`VLLM_FAST_TEXT_EMBEDS=1`):** Skips multimodal mask tensor copies on text-only prompts.
8. **E052 (`VLLM_E052_PLAN_NO_WAIT=1`):** FlashInfer decode plan-without-wait eliminating host `seq_lens.cpu()` synchronization stalls.
9. **E058 (`VLLM_MEOW_TP_SAMPLE_BCAST=1`):** Broadcasts sampled and drafted tokens from TP rank 0 to guarantee zero TP rank divergence across long generations.

---

## Quickstart

### 1. Extract Stock vLLM & Build the Isolated Overlay
```bash
# Clone the companion NVLink communicator
git clone https://github.com/TheInfamousJrod/vllm-nvlink-pair-comm.git

# Extract vLLM package from the pinned container image
IMAGE=vllm/vllm-openai:nightly-8586ccbcf58e69ecb69e370dd2fa69fb739f9b0c
cid=$(docker create "$IMAGE")
docker cp "$cid:/usr/local/lib/python3.14/dist-packages/vllm" /tmp/qwen38-vllm-base
docker rm "$cid"

# Build & verify the SM86 overlay
python3 build_qwen38_overlay.py \
  --base /tmp/qwen38-vllm-base \
  --out /tmp/qwen38-vllm-opt \
  --nvlink-repo ./vllm-nvlink-pair-comm

python3 verify_overlay.py --overlay /tmp/qwen38-vllm-opt
```

### 2. (Optional) Pack `Kapitsa` to W4A16 Marlin on CPU for `327+ tok/s` & Full `262K` Context
Quantizing the speculative drafter weights is mathematically lossless with respect to the target model because the target model verifies every drafted token with exact rejection sampling:
```bash
python3 tools/quantize_kapitsa_drafter.py \
  --src /path/to/nace-ai/Qwen3.8-27B-DFlash2-Kapitsa \
  --out /path/to/Qwen3.8-27B-DFlash2-Kapitsa-W4A16 \
  --bits 4
```

### 3. Launch
```bash
# 4x RTX 3090 BF16 (250K ctx with public Kapitsa BF16, or 262K ctx with Kapitsa-W4A16):
OVERLAY_DIR=/tmp/qwen38-vllm-opt GPU_IDS=0,1,2,3 ./examples/launch-tp4-bf16.sh

# 2x RTX 3090 FP8 (80K ctx with public Kapitsa BF16, or 131K ctx with Kapitsa-W4A16):
OVERLAY_DIR=/tmp/qwen38-vllm-opt GPU_IDS=0,1 ./examples/launch-tp2-fp8.sh
```

See [`docs/PROFILING.md`](docs/PROFILING.md) for the complete `torch.profiler` step anatomy, HBM roofline measurements, `VLLM_TP4_HIER_CE=0` `H=5120` root-cause notes, and TP2 `--language-model-only` + `--kv-cache-memory-bytes` findings.

---

## Companion Toolkits, Mirrors & Credits

- **Interactive Hardware x Model Benchmark Hub:** [GitHub Repo](https://github.com/TheInfamousJrod/local-llm-hardware-benchmarks) | [Live GitHub Pages](https://theinfamousjrod.github.io/local-llm-hardware-benchmarks/) | [Live HF Space](https://huggingface.co/spaces/ronburgundyswanson/local-llm-hardware-benchmarks) | [HF Benchmark Dataset](https://huggingface.co/datasets/ronburgundyswanson/local-llm-hardware-benchmarks-data)
- **Hugging Face Mirror & Collection:** [`ronburgundyswanson/qwen38-27b-sm86-tuning`](https://huggingface.co/datasets/ronburgundyswanson/qwen38-27b-sm86-tuning) | [Full Toolkit Collection](https://huggingface.co/collections/ronburgundyswanson/local-llm-hardware-benchmarks-and-vllm-tuning-toolkits-6b1474aa4df96aab3c8ed7f6)
- **Qwen4-35B-A3B SM86 & SM120 tuning:** [`TheInfamousJrod/qwen4-35b-a3b-sm86-sm120-tuning`](https://github.com/TheInfamousJrod/qwen4-35b-a3b-sm86-sm120-tuning)
- **User-space NVLink4 & Pure-PCIe TP collectives:** [`TheInfamousJrod/vllm-nvlink-pair-comm`](https://github.com/TheInfamousJrod/vllm-nvlink-pair-comm)
- **Inkling-2-Mini DFlash2 vLLM fixes:** [`TheInfamousJrod/inkling2-dflash2-vllm`](https://github.com/TheInfamousJrod/inkling2-dflash2-vllm)
- **Inkling-2-Mini SM86 lossless tuning:** [`TheInfamousJrod/inkling2-sm86-lossless-tuning`](https://github.com/TheInfamousJrod/inkling2-sm86-lossless-tuning)
- **End-to-end speed + quality benchmark suite:** [`TheInfamousJrod/vllm-honest-bench-speed-and-quality-tests`](https://github.com/TheInfamousJrod/vllm-honest-bench-speed-and-quality-tests)

### Upstream Attributions (All Apache 2.0 / Permissive)
- **Target models:** Qwen Team (`Qwen/Qwen3.8-27B`, `Qwen/Qwen3.8-27B-FP8`)
- **DFlash2 speculative drafters:** `nace-ai/Qwen3.8-27B-DFlash2-Kapitsa`, `incoai/Qwen3.8-27B-DFlash2`, `syvai/Qwen3.8-27B-DFlash2-W4A16`
- **SM86 kernel optimizations (E006/E042/E043/E044/E045/E046/E052/E058):** Adapted from [`uraniumchonk/llm-engine-qwen-optimization`](https://github.com/uraniumchonk/llm-engine-qwen-optimization)
- **Host GPU tuning:** `Zagitta/gpu-unlock`

## License
Apache 2.0.
