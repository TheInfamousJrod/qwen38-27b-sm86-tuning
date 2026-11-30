#!/usr/bin/env python3
"""
Verify an isolated Qwen3.8 SM86 vLLM overlay directory built by build_qwen38_overlay.py.
Checks presence of all patched/added files, Python syntax compilation, and key markers.
"""
import argparse
import os
import py_compile
import sys

REQUIRED_MARKERS = {
    "v1/worker/gpu/spec_decode/dflash/utils.py": ["has_own_embed_tokens = False"],
    "model_executor/layers/small_m_bf16_gemm.py": ["small_m_bf16_linear_fast", "VLLM_E006_SMALL_M"],
    "v1/attention/backends/meow_e052.py": ["VLLM_E052_PLAN_NO_WAIT", "WrapperState"],
    "v1/worker/gpu/meow_step_timing.py": ["VLLM_MEOW_STEP_TIMING"],
    "v1/worker/gpu/meow_tp_bcast.py": ["VLLM_MEOW_TP_SAMPLE_BCAST", "bcast_drafts"],
    "v1/worker/gpu/model_runner.py": ["_meow_e052", "_meow_tpb", "_MEOW_T"],
    "v1/worker/gpu/spec_decode/dflash/speculator.py": ["VLLM_DFLASH_LOCAL_ARGMAX"],
    "model_executor/models/dflash2.py": ["VLLM_DFLASH_LM_HEAD_QUANT"],
    "model_executor/models/qwen3_5.py": ["small_m_bf16_linear"],
    "distributed/device_communicators/cuda_communicator.py": ["VLLM_TP4_HIERAR", "VLLM_TP2_NVLINK"],
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify Qwen3.8 SM86 vLLM overlay integrity.")
    ap.add_argument("--overlay", required=True, help="Path to built vLLM overlay directory")
    args = ap.parse_args()

    errors = []
    for rel, markers in REQUIRED_MARKERS.items():
        fp = os.path.join(args.overlay, rel)
        if not os.path.isfile(fp):
            errors.append(f"MISSING: {rel}")
            continue
        try:
            py_compile.compile(fp, doraise=True)
        except Exception as exc:
            errors.append(f"SYNTAX ERROR in {rel}: {exc}")
            continue
        txt = open(fp, "r", encoding="utf-8").read()
        for m in markers:
            if m not in txt:
                errors.append(f"MISSING MARKER '{m}' in {rel}")

    if errors:
        print("[FAIL] Overlay verification failed:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)

    print(f"[PASS] All {len(REQUIRED_MARKERS)} core overlay modules verified cleanly at {args.overlay}")
    print("Note for TP4 (H=5120): keep VLLM_TP4_HIER_CE=0 and VLLM_TP4_AG_CE=0 with VLLM_TP4_HIER2SM=1.")


if __name__ == "__main__":
    main()
