#!/usr/bin/env bash
# Parameterized launch template for 4x RTX 3090 (2x NVLink4 pairs, 96 GB VRAM)
# Full unquantized BF16 Qwen/Qwen3.8-27B + lossless BF16 KV + DFlash2 Kapitsa (k=11)
#
# Verified results (330 W TDP, vLLM 0.34.0rc1 nightly-8586ccbcf):
#   - Public HF Kapitsa BF16 (250K ctx): ~289-298 tok/s reasoning-v1, ~145-152 tok/s code-v1
#   - Local Kapitsa-W4A16 (full 262K ctx): 327.3 tok/s reasoning-v1, 154.1 tok/s code-v1
#
# Usage:
#   OVERLAY_DIR=/path/to/qwen38-vllm-opt \
#   MODEL_DIR=Qwen/Qwen3.8-27B \
#   DRAFT_DIR=nace-ai/Qwen3.8-27B-DFlash2-Kapitsa \
#   MAX_MODEL_LEN=250000 \
#   ./examples/launch-tp4-bf16.sh
#
# For full 262,144 context + 327 tok/s, pack Kapitsa with tools/quantize_kapitsa_drafter.py --bits 4
# and set DRAFT_DIR=/path/to/Qwen3.8-27B-DFlash2-Kapitsa-W4A16 MAX_MODEL_LEN=262144.

set -euo pipefail

IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:nightly-8586ccbcf58e69ecb69e370dd2fa69fb739f9b0c}"
OVERLAY_DIR="${OVERLAY_DIR:?Set OVERLAY_DIR to built overlay from build_qwen38_overlay.py}"
HF_CACHE_DIR="${HF_CACHE_DIR:-$HOME/.cache/huggingface}"
MODEL_DIR="${MODEL_DIR:-Qwen/Qwen3.8-27B}"
DRAFT_DIR="${DRAFT_DIR:-nace-ai/Qwen3.8-27B-DFlash2-Kapitsa}"
SERVED_NAME="${SERVED_NAME:-Qwen/Qwen3.8-27B}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-250000}"
NUM_SPEC="${NUM_SPEC:-11}"
PORT="${PORT:-8004}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"

docker run --rm -it \
  --name qwen38-27b-tp4-bf16 \
  --gpus "device=${GPU_IDS}" \
  --ipc=host \
  --shm-size=16g \
  --ulimit memlock=-1 \
  -p "127.0.0.1:${PORT}:${PORT}" \
  -v "${HF_CACHE_DIR}:/root/.cache/huggingface" \
  -v "${OVERLAY_DIR}:/usr/local/lib/python3.14/dist-packages/vllm" \
  -e NCCL_IB_DISABLE=1 \
  -e VLLM_NO_USAGE_STATS=1 \
  -e VLLM_TP4_HIERAR=1 \
  -e VLLM_TP4_HIER2SM=1 \
  -e VLLM_TP4_BLOCKS_H2SM=2 \
  -e VLLM_TP4_HIER_CE=0 \
  -e VLLM_TP4_AG_CE=0 \
  -e VLLM_E006_SMALL_M=1 \
  -e VLLM_E006_FAST=1 \
  -e VLLM_TRITON_SWA_3D=1 \
  -e VLLM_DFLASH_LM_HEAD_QUANT=nvfp4 \
  -e VLLM_DFLASH_LOCAL_ARGMAX=1 \
  -e VLLM_FAST_TEXT_EMBEDS=1 \
  -e VLLM_E052_PLAN_NO_WAIT=1 \
  -e VLLM_MEOW_TP_SAMPLE_BCAST=1 \
  "${IMAGE}" \
  vllm serve "${MODEL_DIR}" \
  --served-model-name "${SERVED_NAME}" \
  --host 0.0.0.0 --port "${PORT}" \
  --dtype bfloat16 \
  --tensor-parallel-size 4 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs 4 \
  --gpu-memory-utilization 1.0 \
  --attention-backend FLASHINFER \
  --enable-prefix-caching \
  --mamba-cache-mode align \
  --enable-mamba-shared-prefix-checkpoint \
  --prefix-match-unit 32 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --compilation-config.mode=0 \
  --compilation-config.cudagraph_mode=FULL_DECODE_ONLY \
  --compilation-config.max_cudagraph_capture_size=64 \
  --speculative-config "{\"method\":\"dflash\",\"model\":\"${DRAFT_DIR}\",\"num_speculative_tokens\":${NUM_SPEC}}"
