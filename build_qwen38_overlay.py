#!/usr/bin/env python3
"""
Build an isolated, fail-fast, env-var-gated SM86 optimization overlay for
Qwen/Qwen3.8-27B on vLLM 0.34.0rc1 (nightly-8586ccbcf).

Every optimization is individually controllable by environment variables so we can
A/B measure ms/step and verify zero quality loss against vanilla BF16.

Includes:
  1. TheInfamousJrod/vllm-nvlink-pair-comm (TP4 hierarchical NVLink4+CE-DMA, TP2 NVLink4)
  2. DFlash2 single-PP embed_tokens sharing fix (has_own_embed_tokens = False)
  3. E044: DFlash2 drafter-only lm_head quant (draft_lm_head_quantization / VLLM_DFLASH_LM_HEAD_QUANT)
  4. E045: DFlash2 vocab-parallel local argmax reduction (VLLM_DFLASH_LOCAL_ARGMAX=1)
  5. E006a/b/c + E043: 1-wave split-K BF16 GEMM for GDN in_proj_ba + strided GDN views
     (VLLM_E006_SMALL_M=1, VLLM_E006_FAST=1)
  6. E042: 3D split-KV Triton SWA for non-causal DFlash2 attention up to q_len<=16
     (VLLM_TRITON_SWA_3D=1)
  7. E046: Fast text-only embeds skipping multimodal mask copies (VLLM_FAST_TEXT_EMBEDS=1)
  8. E052: FlashInfer plan-without-wait eliminating seq_lens.cpu() sync + step timing
     (VLLM_E052_PLAN_NO_WAIT=1, VLLM_MEOW_STEP_TIMING=<dir>)
  9. E058: TP rank 0 broadcast of draft tokens and sampler outputs preventing TP desync
     (VLLM_MEOW_TP_SAMPLE_BCAST=1)

Upstream attributions:
  - E006/E042/E043/E044/E045/E046/E052/E058 adapted from uraniumchonk/llm-engine-qwen-optimization (Apache 2.0)
  - TP4/TP2 NVLink pair communicators from TheInfamousJrod/vllm-nvlink-pair-comm (Apache 2.0)
"""
import argparse, os, py_compile, shutil, subprocess, sys

def must_replace(path: str, old: str, new: str, label: str) -> None:
    txt = open(path, "r", encoding="utf-8").read()
    cnt = txt.count(old)
    if cnt != 1:
        raise RuntimeError(f"[FAIL-FAST] {label}: expected 1 match in {path}, found {cnt}")
    txt = txt.replace(old, new, 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)
    print(f"  [OK] {label}")

SMALL_M_BF16_GEMM_PY = r'''# SPDX-License-Identifier: Apache-2.0
"""BF16 split-K GEMM for small M and narrow N (Qwen3.8 GDN in_proj_ba).
Adapted from uraniumchonk/llm-engine-qwen-optimization (E006a/c + E043).
"""
from __future__ import annotations
import os
import torch
from vllm.triton_utils import tl, triton

SPLIT_K = 32
BLOCK_N = 16
BLOCK_K = 64
BLOCK_M = 16
MAX_M = 16

FAST_BLOCK_N = 64
FAST_BLOCK_K = 64
FAST_SPLIT_K_DEFAULT = 40
_E006_ON = os.environ.get("VLLM_E006_SMALL_M", "0") == "1"
_E006_FAST = os.environ.get("VLLM_E006_FAST", "0") == "1"
_E006_FAST_SPLIT_K = int(os.environ.get("VLLM_E006_FAST_SPLIT_K", str(FAST_SPLIT_K_DEFAULT)))


@triton.jit
def _small_m_splitk_kernel(
    x_ptr, w_ptr, partial_ptr, M, N, K,
    stride_xm, stride_xk, stride_wn, stride_wk,
    stride_ps, stride_pm, stride_pn, k_per,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k_start = pid_k * k_per
    k_end = tl.minimum(k_start + k_per, K)
    for k0 in tl.range(k_start, k_end, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < k_end
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                    mask=mask_m[:, None] & mask_k[None, :], other=0)
        w = tl.load(w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                    mask=mask_n[:, None] & mask_k[None, :], other=0)
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(partial_ptr + pid_k * stride_ps + offs_m[:, None] * stride_pm + offs_n[None, :] * stride_pn,
             acc, mask=mask_m[:, None] & mask_n[None, :])


def small_m_bf16_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    if (x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or x.ndim != 2 or weight.ndim != 2
            or x.shape[1] != weight.shape[1] or x.shape[0] > MAX_M or x.shape[0] == 0 or weight.shape[0] == 0):
        return torch.nn.functional.linear(x, weight, bias)
    m, k = x.shape
    n = weight.shape[0]
    k_per = triton.cdiv(k, SPLIT_K)
    n_pad = triton.cdiv(n, BLOCK_N) * BLOCK_N
    partial = torch.empty((SPLIT_K, BLOCK_M, n_pad), dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(n, BLOCK_N), SPLIT_K)
    _small_m_splitk_kernel[grid](
        x, weight, partial, m, n, k,
        x.stride(0), x.stride(1), weight.stride(0), weight.stride(1),
        partial.stride(0), partial.stride(1), partial.stride(2), k_per,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=4,
    )
    y = partial[:, :m, :n].sum(dim=0)
    if bias is not None:
        y = y + bias.float()
    return y.to(x.dtype)


@triton.jit
def _small_m_splitk_fast_kernel(
    x_ptr, w_ptr, partial_ptr, M, N, K,
    stride_xm, stride_xk, stride_wn, stride_wk,
    stride_ps, stride_pm, stride_pn, k_per,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    EXACT_SINGLE_TILE: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    if EXACT_SINGLE_TILE:
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                    mask=mask_m[:, None], other=0)
        w = tl.load(w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                    mask=mask_n[:, None], other=0)
        acc = tl.dot(x, tl.trans(w))
    else:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        k_start = pid_k * k_per
        k_end = tl.minimum(k_start + k_per, K)
        for k0 in tl.range(k_start, k_end, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < k_end
            x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                        mask=mask_m[:, None] & mask_k[None, :], other=0)
            w = tl.load(w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                        mask=mask_n[:, None] & mask_k[None, :], other=0)
            acc = tl.dot(x, tl.trans(w), acc)
    tl.store(partial_ptr + pid_k * stride_ps + offs_m[:, None] * stride_pm + offs_n[None, :] * stride_pn,
             acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _small_m_splitk_reduce_kernel(
    partial_ptr, bias_ptr, out_ptr, N,
    stride_ps, stride_pm, stride_pn, stride_ym, stride_yn,
    SPLIT_K: tl.constexpr, SPLIT_K_PAD: tl.constexpr, BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_s = tl.arange(0, SPLIT_K_PAD)
    mask_s = offs_s < SPLIT_K
    vals = tl.load(
        partial_ptr + offs_s[:, None] * stride_ps + pid_m * stride_pm + offs_n[None, :] * stride_pn,
        mask=mask_s[:, None] & mask_n[None, :], other=0.0,
    )
    acc = tl.sum(vals, axis=0)
    if HAS_BIAS:
        acc = acc + tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    tl.store(out_ptr + pid_m * stride_ym + offs_n * stride_yn,
             acc.to(out_ptr.dtype.element_ty), mask=mask_n)


def small_m_bf16_linear_fast(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None,
    split_k: int | None = None, num_warps: int = 4,
) -> torch.Tensor:
    if (x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or x.ndim != 2 or weight.ndim != 2
            or x.shape[1] != weight.shape[1] or x.shape[0] > MAX_M or x.shape[0] == 0 or weight.shape[0] == 0):
        return torch.nn.functional.linear(x, weight, bias)
    m, k = x.shape
    n = weight.shape[0]
    bn = 32 if n <= 32 else FAST_BLOCK_N
    sk_req = _E006_FAST_SPLIT_K if split_k is None else split_k
    sk = max(1, min(sk_req, triton.cdiv(k, FAST_BLOCK_K)))
    k_per = triton.cdiv(k, sk)
    exact_single = k == sk * FAST_BLOCK_K
    n_pad = triton.cdiv(n, bn) * bn
    partial = torch.empty((sk, m, n_pad), dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(n, bn), sk)
    _small_m_splitk_fast_kernel[grid](
        x, weight, partial, m, n, k,
        x.stride(0), x.stride(1), weight.stride(0), weight.stride(1),
        partial.stride(0), partial.stride(1), partial.stride(2), k_per,
        BLOCK_M=BLOCK_M, BLOCK_N=bn, BLOCK_K=FAST_BLOCK_K,
        EXACT_SINGLE_TILE=exact_single, num_warps=num_warps,
    )
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    sk_pad = triton.next_power_of_2(sk)
    reduce_grid = (m, triton.cdiv(n, bn))
    _small_m_splitk_reduce_kernel[reduce_grid](
        partial, bias if bias is not None else out, out, n,
        partial.stride(0), partial.stride(1), partial.stride(2),
        out.stride(0), out.stride(1),
        SPLIT_K=sk, SPLIT_K_PAD=sk_pad, BLOCK_N=bn,
        HAS_BIAS=bias is not None, num_warps=2,
    )
    return out


def _small_m_bf16_linear_op(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if not _E006_ON:
        return torch.nn.functional.linear(x, weight)
    if _E006_FAST:
        return small_m_bf16_linear_fast(x, weight, None)
    return small_m_bf16_linear(x, weight, None)


def _small_m_bf16_linear_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


from vllm.utils.torch_utils import direct_register_custom_op  # noqa: E402

direct_register_custom_op(
    op_name="small_m_bf16_linear",
    op_func=_small_m_bf16_linear_op,
    fake_impl=_small_m_bf16_linear_fake,
)
'''

MEOW_E052_PY = r'''# SPDX-License-Identifier: Apache-2.0
# E052: target FlashInfer decode plan without waiting for the GPU.
# Adapted from uraniumchonk/llm-engine-qwen-optimization.
# Off unless VLLM_E052_PLAN_NO_WAIT=1.
import collections
import os
import numpy as np
import torch
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

ON = os.environ.get("VLLM_E052_PLAN_NO_WAIT", "0") == "1"
REAL_STEP = False

SLOT_BYTES = 64 * 1024
MAX_SLOTS = 16
STATS = collections.Counter()
LOG_EVERY = 2000

_PBS, _TNR, _TNR_OFF, _RQ_OFF, _QO_OFF, _KV_OFF, _MERGE_OFF, _O_OFF, _KCS_OFF = 0, 1, 2, 4, 5, 6, 7, 8, 9
_MASK_OFF, _CG, _SPLIT = 12, 13, 14


def candidates(ub: np.ndarray, k: int, page_size: int):
    if k <= 0 or k >= page_size:
        return None
    ub = ub.astype(np.int64)
    hi = (ub + page_size - 1) // page_size
    lo = (np.maximum(ub - k, 0) + page_size - 1) // page_size
    straddle = np.nonzero(hi != lo)[0]
    if (1 << len(straddle)) > MAX_SLOTS:
        return None
    return lo.astype(np.int32), hi.astype(np.int32), straddle


def plan_span_words(plan_info: tuple, batch_size: int) -> int:
    pbs, tnr = plan_info[_PBS], plan_info[_TNR]
    ends = [
        plan_info[_RQ_OFF] + 4 * pbs,
        plan_info[_QO_OFF] + 4 * pbs,
        plan_info[_KV_OFF] + 4 * pbs,
        plan_info[_O_OFF] + 4 * (batch_size + 1),
        plan_info[_KCS_OFF] + 4,
    ]
    if plan_info[_CG]:
        ends += [plan_info[_TNR_OFF] + 4, plan_info[_MASK_OFF] + pbs]
    if plan_info[_SPLIT]:
        ends.append(plan_info[_MERGE_OFF] + 4 * (tnr + 1))
    return (max(ends) + 3) // 4


class WrapperState:
    def __init__(self, wrapper, batch_size: int):
        dev = wrapper._int_workspace_buffer.device
        self.real_ws = wrapper._int_workspace_buffer
        self.real_pin = wrapper._pin_memory_int_workspace_buffer
        self.ref_plan_info = tuple(int(v) for v in wrapper._plan_info)
        self.span_words = plan_span_words(self.ref_plan_info, batch_size)
        if self.span_words * 4 > SLOT_BYTES:
            raise RuntimeError(f"E052: plan span {self.span_words * 4} B > slot {SLOT_BYTES} B")
        self.slots = torch.zeros((MAX_SLOTS, SLOT_BYTES), dtype=torch.uint8, device=dev)
        self.pins = torch.zeros((2, MAX_SLOTS, SLOT_BYTES), dtype=torch.uint8, pin_memory=True)
        self.events = [None, None]
        self.parity = 0


@triton.jit(do_not_specialize=["num_reqs"])
def _e052_select_kernel(
    seq_lens_ptr, params_ptr, indptr_ptr, last_ptr, flag_ptr, slots_ptr, ws_ptr,
    num_reqs, page_size, slot_words, span_words,
    BLOCK_R: tl.constexpr, BLOCK_W: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_R)
    m = offs < num_reqs
    s = tl.load(seq_lens_ptr + offs, mask=m, other=0)
    pages = (s + page_size - 1) // page_size
    last = s % page_size
    last = tl.where((last == 0) & (s != 0), page_size, last)
    tl.store(last_ptr + offs, last, mask=m)
    csum = tl.cumsum(pages, axis=0)
    tl.store(indptr_ptr + 1 + offs, csum, mask=m)
    tl.store(indptr_ptr + offs, tl.zeros([BLOCK_R], dtype=tl.int32), mask=offs == 0)
    lo = tl.load(params_ptr + offs, mask=m, other=0)
    hi = tl.load(params_ptr + num_reqs + offs, mask=m, other=0)
    bit = tl.load(params_ptr + 2 * num_reqs + offs, mask=m, other=-1)
    bad = m & ((pages < lo) | (pages > hi))
    shift = tl.maximum(bit, 0)
    sel = tl.where(m & (bit >= 0) & (pages == hi), 1 << shift, 0)
    k = tl.sum(sel, axis=0)
    nbad = tl.sum(bad.to(tl.int32), axis=0)
    old = tl.load(flag_ptr)
    tl.store(flag_ptr, tl.maximum(old, tl.minimum(nbad, 1)))
    tl.store(flag_ptr + 1, k)
    src = slots_ptr + k * slot_words
    for i in tl.range(0, span_words, BLOCK_W):
        w = i + tl.arange(0, BLOCK_W)
        mw = w < span_words
        tl.store(ws_ptr + w, tl.load(src + w, mask=mw), mask=mw)


def plan_slots(wrapper, st: WrapperState, cand, num_reqs: int, fast_plan, plan_kwargs: dict,
               last_cpu: torch.Tensor, kv_lens_cpu: torch.Tensor, indices: torch.Tensor) -> int:
    lo, hi, straddle = cand
    p = st.parity ^ 1
    ev = st.events[p]
    if ev is not None and not ev.query():
        ev.synchronize()
        STATS["pin_waits"] += 1
    st.parity = p
    n_combo = 1 << len(straddle)
    try:
        for c in range(n_combo):
            pages = lo.copy()
            for j, i in enumerate(straddle):
                if (c >> j) & 1:
                    pages[i] = hi[i]
            indptr = np.zeros(num_reqs + 1, dtype=np.int32)
            np.cumsum(pages, out=indptr[1:])
            wrapper._int_workspace_buffer = st.slots[c]
            wrapper._pin_memory_int_workspace_buffer = st.pins[p, c]
            fast_plan(
                wrapper,
                indptr_cpu=torch.from_numpy(indptr),
                indices=indices,
                last_page_len_cpu=last_cpu,
                seq_lens_cpu=kv_lens_cpu,
                **plan_kwargs,
            )
            if tuple(int(v) for v in wrapper._plan_info) != st.ref_plan_info:
                STATS["fallback_plan_info"] += 1
                return -1
    finally:
        wrapper._int_workspace_buffer = st.real_ws
        wrapper._pin_memory_int_workspace_buffer = st.real_pin
    STATS["plans"] += n_combo
    if len(straddle):
        STATS["steps_with_straddle"] += 1
    return p


def select(st: WrapperState, parity: int, cand, seq_lens_gpu: torch.Tensor,
           params_gpu: torch.Tensor, indptr_gpu: torch.Tensor, last_gpu: torch.Tensor,
           flag_gpu: torch.Tensor, num_reqs: int, page_size: int) -> None:
    lo, hi, straddle = cand
    bits = np.full(num_reqs, -1, dtype=np.int32)
    bits[straddle] = np.arange(len(straddle), dtype=np.int32)
    params = np.concatenate([lo, hi, bits]).astype(np.int32)
    params_gpu[: 3 * num_reqs].copy_(torch.from_numpy(params).pin_memory(), non_blocking=True)
    _e052_select_kernel[(1,)](
        seq_lens_gpu, params_gpu, indptr_gpu, last_gpu, flag_gpu,
        st.slots.view(torch.int32), st.real_ws.view(torch.int32),
        num_reqs, page_size, SLOT_BYTES // 4, st.span_words,
        BLOCK_R=max(16, triton.next_power_of_2(num_reqs)), BLOCK_W=1024,
    )
    ev = st.events[parity]
    if ev is None:
        ev = st.events[parity] = torch.cuda.Event()
    ev.record()


class Guard:
    def __init__(self, device: torch.device, max_num_reqs: int):
        self.flag_gpu = torch.zeros(2, dtype=torch.int32, device=device)
        self.flag_cpu = torch.zeros(2, dtype=torch.int32, pin_memory=True)
        self.params_gpu = torch.zeros(3 * max_num_reqs, dtype=torch.int32, device=device)
        self.ev = torch.cuda.Event()
        self.armed = False
        self.enabled = True
        self.states: dict[int, WrapperState] = {}

    def poll(self) -> None:
        if self.armed and self.ev.query() and int(self.flag_cpu[0]) != 0:
            STATS["bad"] += 1
            self.enabled = False
            logger.error("E052: true page count outside candidates; disabling E052. stats=%s", dict(STATS))

    def after_select(self) -> None:
        self.flag_cpu.copy_(self.flag_gpu, non_blocking=True)
        self.ev.record()
        self.armed = True

    def state_for(self, wrapper, batch_size: int) -> WrapperState:
        st = self.states.get(id(wrapper))
        if st is None:
            st = self.states[id(wrapper)] = WrapperState(wrapper, batch_size)
            logger.info("E052 plan-without-wait: new wrapper bs=%d span=%d B plan_info=%s",
                        batch_size, st.span_words * 4, st.ref_plan_info)
        return st


def count(key: str, page_size: int = 0) -> None:
    STATS[key] += 1
    if key == "fast" and STATS["fast"] % LOG_EVERY == 1:
        logger.info("E052 plan-without-wait: page_size=%d stats=%s", page_size, dict(STATS))
'''

MEOW_STEP_TIMING_PY = r'''# SPDX-License-Identifier: Apache-2.0
# Per-step CPU/GPU boundary timing (off unless VLLM_MEOW_STEP_TIMING=<dir>).
import collections, json, os, time, torch

_DIR = os.environ.get("VLLM_MEOW_STEP_TIMING", "")


class _MeowStepTiming:
    def __init__(self) -> None:
        self.on = bool(_DIR)
        self.cur = None
        self.buf = []
        self.pending = collections.deque()
        self.prev_draft_ev = None
        self.prev_st_exit = None
        self.step = 0
        self.path = None

    def _path(self) -> str:
        if self.path is None:
            r = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            os.makedirs(_DIR, exist_ok=True)
            self.path = os.path.join(_DIR, f"rank{r}_{os.getpid()}.jsonl")
        return self.path

    def begin(self) -> None:
        if not self.on:
            return
        t = time.perf_counter_ns()
        self.cur = {"step": self.step, "em0": t}
        if self.prev_st_exit is not None:
            self.cur["gap_prev_st1_us"] = (t - self.prev_st_exit) / 1e3
        self.step += 1

    def mark(self, key: str) -> None:
        if self.cur is not None and key not in self.cur:
            self.cur[key] = time.perf_counter_ns()

    def info(self, **kw) -> None:
        if self.cur is not None:
            self.cur.update(kw)

    def drop(self) -> None:
        if self.cur is not None:
            self.cur = None
            self.prev_draft_ev = None
            self.prev_st_exit = None

    def gpu_fwd(self) -> None:
        if self.cur is None:
            return
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        self.cur["_ev_fwd"] = ev
        self.cur["_ev_prev"] = self.prev_draft_ev

    def draft_end(self) -> None:
        if self.cur is None:
            return
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        t = time.perf_counter_ns()
        self.cur["st1"] = t
        self.prev_draft_ev = ev
        self.prev_st_exit = t
        self.pending.append(self.cur)
        self.cur = None
        self._resolve()

    def _resolve(self) -> None:
        while self.pending:
            r = self.pending[0]
            ev, prev = r.get("_ev_fwd"), r.get("_ev_prev")
            if ev is not None and not ev.query():
                break
            self.pending.popleft()
            out = {}
            t0 = r["em0"]
            for k, v in r.items():
                if k.startswith("_"):
                    continue
                if k in ("step", "em0") or not isinstance(v, int) or k in ("num_reqs", "num_tokens"):
                    out[k] = v
                else:
                    out[k] = round((v - t0) / 1e3, 1)
            out["em0"] = t0
            if ev is not None and prev is not None and prev.query():
                out["gpu_draft_end_to_fwd_us"] = round(prev.elapsed_time(ev) * 1e3, 1)
            self.buf.append(json.dumps(out))
        if len(self.buf) >= 32:
            with open(self._path(), "a") as f:
                f.write("\n".join(self.buf) + "\n")
            self.buf = []


T = _MeowStepTiming()
'''

MEOW_TP_BCAST_PY = r'''# SPDX-License-Identifier: Apache-2.0
# E058: TP ranks use TP rank 0's draft tokens and sampler results (prevents TP rank desync).
# Adapted from uraniumchonk/llm-engine-qwen-optimization.
# Switch: VLLM_MEOW_TP_SAMPLE_BCAST=1.
import os
import torch

ON = os.environ.get("VLLM_MEOW_TP_SAMPLE_BCAST", "0") == "1"


class Counters:
    def __init__(self):
        self.t = None
        self.steps = 0

    def add(self, device, i, rows):
        if self.t is None:
            self.t = torch.zeros(4, dtype=torch.int64, device=device)
        if rows.numel():
            self.t[i] += rows.any().to(torch.int64)
            self.t[i + 1] += rows.to(torch.int64).sum()

    def values(self):
        return [0, 0, 0, 0] if self.t is None else self.t.tolist()


def bcast_drafts(tp, draft_tokens, cnt):
    if tp.world_size == 1:
        return draft_tokens
    buf = draft_tokens if draft_tokens.is_contiguous() else draft_tokens.contiguous()
    own = buf.clone() if tp.rank_in_group != 0 else None
    tp.broadcast(buf, src=0)
    if own is not None:
        cnt.add(buf.device, 2, (own != buf).reshape(buf.shape[0], -1).any(dim=1))
    if buf is not draft_tokens:
        draft_tokens.copy_(buf)
    return draft_tokens


def bcast_sampler(tp, so, cnt):
    if tp.world_size == 1:
        return
    st, ns, nr = so.sampled_token_ids, so.num_sampled, so.num_rejected
    st2 = st.reshape(st.shape[0], -1)
    a, w = st2.shape
    n, r, q = a * w, ns.numel(), nr.numel()
    buf = torch.cat([st2.reshape(-1).to(torch.int64), ns.reshape(-1).to(torch.int64),
                     nr.reshape(-1).to(torch.int64)])
    own = buf.clone() if tp.rank_in_group != 0 else None
    tp.broadcast(buf, src=0)
    if own is not None:
        k = min(a, r)
        ns_own, ns_b = own[n:n + k], buf[n:n + k]
        ar = torch.arange(w, device=buf.device)[None, :]
        valid = ar < torch.maximum(ns_own, ns_b)[:, None]
        row = ((own[:n].view(a, w)[:k] != buf[:n].view(a, w)[:k]) & valid).any(dim=1) | (ns_own != ns_b)
        if q >= k:
            row = row | (own[n + r:n + r + k] != buf[n + r:n + r + k])
        cnt.add(buf.device, 0, row)
        cnt.steps += 1
    st.copy_(buf[:n].view_as(st).to(st.dtype))
    ns.copy_(buf[n:n + r].view_as(ns).to(ns.dtype))
    nr.copy_(buf[n + r:].view_as(nr).to(nr.dtype))
'''

def build_overlay(base_dir: str, out_dir: str, nvlink_repo: str) -> None:
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    print(f"[build] Copying {base_dir} -> {out_dir}...")
    shutil.copytree(base_dir, out_dir)

    # 1. Apply TheInfamousJrod/vllm-nvlink-pair-comm
    print("[1/9] Installing vllm-nvlink-pair-comm...")
    subprocess.run(
        [sys.executable, os.path.join(nvlink_repo, "patch_vllm_comm.py"), "--vllm-dir", out_dir],
        check=True,
    )

    touched = []

    # 2. DFlash2 embed sharing fix + E044 (draft_lm_head_quantization / VLLM_DFLASH_LM_HEAD_QUANT)
    print("[2/9] Patching DFlash2 embed sharing fix + E044...")
    p = os.path.join(out_dir, "v1/worker/gpu/spec_decode/dflash/config.py")
    must_replace(
        p,
        "from vllm.v1.worker.gpu.spec_decode.eagle.config import wrap_eagle_hf_config",
        "from vllm.v1.worker.gpu.spec_decode.eagle.config import (\n"
        "    check_draft_lm_head_quantization,\n"
        "    wrap_eagle_hf_config,\n"
        ")",
        "E044 dflash/config.py import",
    )
    must_replace(
        p,
        "    supports_prefill_context_kv_only = True",
        "    supports_prefill_context_kv_only = True\n"
        "    supported_options = frozenset({\"draft_lm_head_quantization\"})\n\n"
        "    @classmethod\n"
        "    def validate_config(cls, spec: \"SpeculativeConfig\") -> None:\n"
        "        super().validate_config(spec)\n"
        "        check_draft_lm_head_quantization(spec)",
        "E044 dflash/config.py supported_options",
    )
    touched.append(p)

    p = os.path.join(out_dir, "v1/worker/gpu/spec_decode/dflash/utils.py")
    must_replace(
        p,
        "import torch.nn as nn\n\nfrom vllm.config import VllmConfig, replace",
        "import os\n\nimport torch.nn as nn\n\nfrom vllm.config import VllmConfig, replace",
        "E044 dflash/utils.py import os",
    )
    must_replace(
        p,
        "    get_target_lm_head,\n    maybe_share_target_embed,\n)",
        "    get_target_lm_head,\n    maybe_share_target_embed,\n    share_target_lm_head,\n)",
        "E044 dflash/utils.py import share_target_lm_head",
    )
    must_replace(
        p,
        """    maybe_share_target_embed(dflash_model, draft_inner, target_inner)

    target_lm_head = get_target_lm_head(target_model, target_language_model)
    draft_lm_head = getattr(dflash_model, "lm_head", None)
    if (
        target_lm_head is not None
        and not getattr(dflash_model.config, "has_own_lm_head", False)
        and _should_share(
            dflash_model, "has_own_lm_head", draft_lm_head, target_lm_head
        )
    ):
        if draft_lm_head is not None:
            del dflash_model.lm_head
        dflash_model.lm_head = target_lm_head""",
        """    # Fix upstream bug: single-PP DFlash2 checkpoints without embed_tokens
    # leave has_own_embed_tokens unset so maybe_share_target_embed returned early!
    if not hasattr(dflash_model, "has_own_embed_tokens"):
        dflash_model.has_own_embed_tokens = False
    maybe_share_target_embed(dflash_model, draft_inner, target_inner)

    target_lm_head = get_target_lm_head(target_model, target_language_model)
    lm_head_quant = (
        speculative_config.draft_lm_head_quantization
        or os.environ.get("VLLM_DFLASH_LM_HEAD_QUANT")
        or None
    )
    share_target_lm_head(
        dflash_model,
        target_lm_head,
        lm_head_quant,
        can_share=not getattr(dflash_model.config, "has_own_lm_head", False),
    )""",
        "DFlash2 embed_tokens fix + E044 share_target_lm_head",
    )
    touched.append(p)

    # 3. E045: DFlash2 local argmax reduction
    print("[3/9] Patching E045 (DFlash2 local argmax)...")
    p = os.path.join(out_dir, "model_executor/models/qwen3_dflash.py")
    must_replace(
        p,
        """        logits_new[:, targets] = logits
        return logits_new

    def precompute_and_store_context_kv(""",
        """        logits_new[:, targets] = logits
        return logits_new

    def get_top_tokens(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        \"\"\"E045: vocab-parallel argmax without all-gathering full draft logits.\"\"\"
        top_tokens = self.logits_processor.get_top_tokens(self.lm_head, hidden_states)
        if self.draft_id_to_target_id is None:
            return top_tokens
        return top_tokens + self.draft_id_to_target_id[top_tokens]

    def precompute_and_store_context_kv(""",
        "E045 qwen3_dflash.py get_top_tokens",
    )
    touched.append(p)

    p = os.path.join(out_dir, "v1/worker/gpu/spec_decode/speculator.py")
    must_replace(
        p,
        """        self.use_local_argmax_reduction = (
            self.speculative_config.use_local_argmax_reduction
        )""",
        """        self.use_local_argmax_reduction = (
            self.speculative_config.use_local_argmax_reduction
            or (
                self.speculative_config.method == "dflash"
                and __import__("os").environ.get("VLLM_DFLASH_LOCAL_ARGMAX", "0") == "1"
                and self.speculative_config.draft_sample_method != "probabilistic"
                and not self.speculative_config.enable_adaptive_verification
            )
        )""",
        "E045 speculator.py VLLM_DFLASH_LOCAL_ARGMAX",
    )
    touched.append(p)

    # 4. E006a/b/c + E043: small-M BF16 split-K GEMM + strided GDN views
    print("[4/9] Patching E006a/b/c + E043 (small-M BF16 GEMM + strided GDN views)...")
    sm_path = os.path.join(out_dir, "model_executor/layers/mamba/gdn/small_m_bf16_gemm.py")
    with open(sm_path, "w", encoding="utf-8") as f:
        f.write(SMALL_M_BF16_GEMM_PY)
    touched.append(sm_path)

    p = os.path.join(out_dir, "model_executor/layers/linear.py")
    must_replace(
        p,
        """        if envs.VLLM_BATCH_INVARIANT and (
            current_platform.is_cuda_alike() or current_platform.is_xpu()
        ):
            return linear_batch_invariant(x, layer.weight, bias)
        return self._gemm_impl(layer, x, layer.weight, bias)""",
        """        if envs.VLLM_BATCH_INVARIANT and (
            current_platform.is_cuda_alike() or current_platform.is_xpu()
        ):
            return linear_batch_invariant(x, layer.weight, bias)
        if (
            getattr(layer, "small_m_bf16_gemm", False)
            and bias is None
            and x.dtype == torch.bfloat16
            and layer.weight.dtype == torch.bfloat16
            and x.ndim == 2
        ):
            return torch.ops.vllm.small_m_bf16_linear(x, layer.weight)
        return self._gemm_impl(layer, x, layer.weight, bias)""",
        "E006c linear.py dispatch",
    )
    touched.append(p)

    p = os.path.join(out_dir, "model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py")
    must_replace(
        p,
        "from vllm.model_executor.layers.quantization import QuantizationConfig",
        "import vllm.model_executor.layers.mamba.gdn.small_m_bf16_gemm  # noqa: F401\n"
        "from vllm.model_executor.layers.quantization import QuantizationConfig",
        "E006c qwen_gdn_linear_attn.py register op",
    )
    must_replace(
        p,
        """        output_sizes = (
            [num_v_heads * 2] if self.gqa_interleaved_layout else [num_v_heads] * 2
        )
        return MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=output_sizes,
            bias=False,
            quant_config=quant_config,
            prefix=prefix,
            disable_tp=self.maybe_disable_tp(quant_config),
        )""",
        """        output_sizes = (
            [num_v_heads * 2] if self.gqa_interleaved_layout else [num_v_heads] * 2
        )
        linear = MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=output_sizes,
            bias=False,
            quant_config=quant_config,
            prefix=prefix,
            disable_tp=self.maybe_disable_tp(quant_config),
        )
        linear.small_m_bf16_gemm = True
        return linear""",
        "E006a qwen_gdn_linear_attn.py tag in_proj_ba",
    )
    # E006b: zero-copy strided QKV views + non-contiguous b/a passthrough for GDN spec fallback (k>8)
    must_replace(
        p,
        """@PluggableLayer.register("qwen_gated_delta_net_attention")""",
        """def strided_qkv_views(
    mixed_qkv: torch.Tensor, q_dim: int, k_dim: int, v_dim: int,
    head_k_dim: int, head_v_dim: int, seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        mixed_qkv.ndim == 2 and mixed_qkv.stride(-1) == 1
        and q_dim % head_k_dim == 0 and k_dim % head_k_dim == 0 and v_dim % head_v_dim == 0
    ):
        h = q_dim // head_k_dim
        vh = v_dim // head_v_dim
        rs = mixed_qkv.stride(0)
        off = mixed_qkv.storage_offset()
        return (
            mixed_qkv.as_strided((1, seq_len, h, head_k_dim), (0, rs, head_k_dim, 1), storage_offset=off),
            mixed_qkv.as_strided((1, seq_len, h, head_k_dim), (0, rs, head_k_dim, 1), storage_offset=off + q_dim),
            mixed_qkv.as_strided((1, seq_len, vh, head_v_dim), (0, rs, head_v_dim, 1), storage_offset=off + q_dim + k_dim),
        )
    q, k, v = torch.split(mixed_qkv, [q_dim, k_dim, v_dim], dim=-1)
    return q.contiguous().view(1, seq_len, -1, head_k_dim), k.contiguous().view(1, seq_len, -1, head_k_dim), v.contiguous().view(1, seq_len, -1, head_v_dim)


@PluggableLayer.register("qwen_gated_delta_net_attention")""",
        "E006b qwen_gdn_linear_attn.py strided_qkv_views def",
    )
    must_replace(
        p,
        """        query, key, value = torch.split(mixed_qkv, [q_dim, k_dim, v_dim], dim=-1)

        fused = torch.cat(
            [query.reshape(-1), key.reshape(-1), value.reshape(-1)], dim=0
        )

        q_size = seq_len * q_dim
        k_size = seq_len * k_dim

        q_contig = fused[0:q_size]
        k_contig = fused[q_size : q_size + k_size]
        v_contig = fused[q_size + k_size :]

        query = q_contig.view(1, seq_len, -1, self.head_k_dim)
        key = k_contig.view(1, seq_len, -1, self.head_k_dim)
        value = v_contig.view(1, seq_len, -1, self.head_v_dim)

        return query, key, value""",
        """        return strided_qkv_views(
            mixed_qkv, q_dim, k_dim, v_dim, self.head_k_dim, self.head_v_dim, seq_len
        )""",
        "E006b qwen_gdn_linear_attn.py rearrange_mixed_qkv strided",
    )
    must_replace(
        p,
        """            torch.ops.vllm.qwen_gdn_attention_core(
                mixed_qkv,
                b.contiguous(),
                a.contiguous(),
                core_attn_out,
                layer_name=_encode_layer_name(self.prefix),
            )""",
        """            torch.ops.vllm.qwen_gdn_attention_core(
                mixed_qkv,
                b,
                a,
                core_attn_out,
                layer_name=_encode_layer_name(self.prefix),
            )""",
        "E006b qwen_gdn_linear_attn.py drop b/a contiguous",
    )
    touched.append(p)

    p = os.path.join(out_dir, "third_party/flash_linear_attention/ops/fused_sigmoid_gating.py")
    must_replace(
        p,
        """    num_accepted_tokens,
    scale,
    N: tl.int64,""",
        """    num_accepted_tokens,
    scale,
    stride_q_token,
    stride_q_head,
    stride_k_token,
    stride_k_head,
    stride_v_token,
    stride_v_head,
    stride_a_token,
    stride_a_head,
    stride_b_token,
    stride_b_head,
    N: tl.int64,""",
        "E006b fused_sigmoid_gating.py kernel args",
    )
    must_replace(
        p,
        """    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_v = v + (bos * HV + i_hv) * V + o_v

    p_A_log = A_log + i_hv
    if not IS_KDA:
        p_a = a + bos * HV + i_hv
        p_dt_bias = dt_bias + i_hv
    else:
        p_a = a + (bos * HV + i_hv) * K + o_k
        p_dt_bias = dt_bias + i_hv * K + o_k

    p_b = b + bos * HV + i_hv""",
        """    if IS_KDA:
        p_q = q + (bos * H + i_h) * K + o_k
        p_k = k + (bos * H + i_h) * K + o_k
        p_v = v + (bos * HV + i_hv) * V + o_v
        p_a = a + (bos * HV + i_hv) * K + o_k
        p_dt_bias = dt_bias + i_hv * K + o_k
        p_b = b + bos * HV + i_hv
    else:
        p_q = q + bos * stride_q_token + i_h * stride_q_head + o_k
        p_k = k + bos * stride_k_token + i_h * stride_k_head + o_k
        p_v = v + bos * stride_v_token + i_hv * stride_v_head + o_v
        p_a = a + bos * stride_a_token + i_hv * stride_a_head
        p_dt_bias = dt_bias + i_hv
        p_b = b + bos * stride_b_token + i_hv * stride_b_head
    p_A_log = A_log + i_hv""",
        "E006b fused_sigmoid_gating.py init ptrs",
    )
    must_replace(
        p,
        """        # Update pointers for next timestep
        p_q += H * K
        p_k += H * K
        p_o += HV * V
        p_v += HV * V
        p_b += HV
        p_a += HV""",
        """        # Update pointers for next timestep
        p_o += HV * V
        if IS_KDA:
            p_q += H * K
            p_k += H * K
            p_v += HV * V
            p_b += HV
            p_a += HV
        else:
            p_q += stride_q_token
            p_k += stride_k_token
            p_v += stride_v_token
            p_b += stride_b_token
            p_a += stride_a_token""",
        "E006b fused_sigmoid_gating.py step ptrs",
    )
    must_replace(
        p,
        """    grid = (NK, NV, N * HV)
    fused_sigmoid_gating_delta_rule_update_kernel[grid](
        A_log=A_log,
        a=a.contiguous(),
        b=b.contiguous(),
        dt_bias=dt_bias,
        beta=beta,
        threshold=threshold,
        q=q.contiguous(),
        k=k.contiguous(),
        v=v.contiguous(),
        o=o,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        scale=scale,
        N=N,""",
        """    def _qkv_strides(t: torch.Tensor):
        if t.ndim != 4 or t.stride(-1) != 1:
            t = t.contiguous()
        return t, t.stride(-3), t.stride(-2)

    def _ab_strides(t: torch.Tensor):
        if t.ndim < 2 or t.stride(-1) != 1:
            t = t.contiguous()
        return t, t.stride(-2), t.stride(-1)

    if is_kda:
        q, k, v, a, b = q.contiguous(), k.contiguous(), v.contiguous(), a.contiguous(), b.contiguous()
    q, stride_q_token, stride_q_head = _qkv_strides(q)
    k, stride_k_token, stride_k_head = _qkv_strides(k)
    v, stride_v_token, stride_v_head = _qkv_strides(v)
    a, stride_a_token, stride_a_head = _ab_strides(a)
    b, stride_b_token, stride_b_head = _ab_strides(b)

    grid = (NK, NV, N * HV)
    fused_sigmoid_gating_delta_rule_update_kernel[grid](
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        beta=beta,
        threshold=threshold,
        q=q,
        k=k,
        v=v,
        o=o,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        scale=scale,
        stride_q_token=stride_q_token,
        stride_q_head=stride_q_head,
        stride_k_token=stride_k_token,
        stride_k_head=stride_k_head,
        stride_v_token=stride_v_token,
        stride_v_head=stride_v_head,
        stride_a_token=stride_a_token,
        stride_a_head=stride_a_head,
        stride_b_token=stride_b_token,
        stride_b_head=stride_b_head,
        N=N,""",
        "E006b fused_sigmoid_gating.py strided launch",
    )
    touched.append(p)

    # 5. E042: 3D split-KV Triton SWA for non-causal DFlash2 attention
    print("[5/9] Patching E042 (3D split-KV Triton SWA for DFlash2)...")
    p = os.path.join(out_dir, "v1/attention/ops/triton_attention_helpers.py")
    must_replace(
        p,
        """    MAX_MM_RANGES: tl.constexpr = 0,
    mm_prefix_range_ptr=None,
    seq_idx=0,
    segm_base_tile_or_0=0,
):""",
        """    MAX_MM_RANGES: tl.constexpr = 0,
    mm_prefix_range_ptr=None,
    seq_idx=0,
    segm_base_tile_or_0=0,
    SPLIT_SWA_3D: tl.constexpr = False,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr = 1,
):""",
        "E042 triton_attention_helpers.py signature",
    )
    must_replace(
        p,
        """    if IS_3D:
        segm_lo = segm_base_tile_or_0 + segm_idx_or_0 * tiles_per_segment_or_0
        loop_lo = max(segm_lo, tile_start)
        loop_hi = min(segm_lo + tiles_per_segment_or_0, tile_end)""",
        """    if IS_3D:
        if SPLIT_SWA_3D:
            active_tiles = tl.maximum(tile_end - tile_start, 0)
            swa_tps = cdiv_fn(active_tiles, NUM_SEGMENTS_PER_SEQ)
            loop_lo = tile_start + segm_idx_or_0 * swa_tps
            loop_hi = tl.minimum(loop_lo + swa_tps, tile_end)
        else:
            segm_lo = segm_base_tile_or_0 + segm_idx_or_0 * tiles_per_segment_or_0
            loop_lo = max(segm_lo, tile_start)
            loop_hi = min(segm_lo + tiles_per_segment_or_0, tile_end)""",
        "E042 triton_attention_helpers.py loop bounds",
    )
    touched.append(p)

    p = os.path.join(out_dir, "v1/attention/ops/triton_unified_attention.py")
    must_replace(
        p,
        "from typing import Any",
        "import os\nfrom typing import Any",
        "E042 triton_unified_attention.py import os",
    )
    must_replace(
        p,
        "MAX_3D_QUERY_LEN = 8",
        "MAX_3D_QUERY_LEN = 8\n"
        "_TRITON_SWA_3D = os.environ.get(\"VLLM_TRITON_SWA_3D\", \"0\") == \"1\"\n"
        "MAX_SWA_3D_QUERY_LEN = 16",
        "E042 triton_unified_attention.py env flag",
    )
    must_replace(
        p,
        "    WINDOW_SEGMENTS: tl.constexpr = False,\n):",
        "    WINDOW_SEGMENTS: tl.constexpr = False,\n    SPLIT_SWA_3D: tl.constexpr = False,\n):",
        "E042 kernel_unified_attention signature",
    )
    must_replace(
        p,
        """    if IS_3D:
        segm_base_tile, tiles_per_segment, num_active_segments = split_k_segment_layout(
            seq_len, NUM_SEGMENTS_PER_SEQ, SLIDING_WINDOW, TILE_SIZE, WINDOW_SEGMENTS
        )
        if segm_idx >= num_active_segments:
            return""",
        """    if IS_3D and not SPLIT_SWA_3D:
        segm_base_tile, tiles_per_segment, num_active_segments = split_k_segment_layout(
            seq_len, NUM_SEGMENTS_PER_SEQ, SLIDING_WINDOW, TILE_SIZE, WINDOW_SEGMENTS
        )
        if segm_idx >= num_active_segments:
            return""",
        "E042 kernel_unified_attention IS_3D gate",
    )
    must_replace(
        p,
        """        mm_prefix_range_ptr,
        seq_idx,
        segm_base_tile_or_0=segm_base_tile,
    )""",
        """        mm_prefix_range_ptr,
        seq_idx,
        segm_base_tile_or_0=segm_base_tile,
        SPLIT_SWA_3D=SPLIT_SWA_3D,
        NUM_SEGMENTS_PER_SEQ=NUM_SEGMENTS_PER_SEQ,
    )""",
        "E042 compute_tile_loop_bounds call",
    )
    must_replace(
        p,
        """    WINDOW_SEGMENTS: tl.constexpr = False,
    SLIDING_WINDOW: tl.constexpr = 0,
):
    query_token_idx = tl.program_id(0)""",
        """    WINDOW_SEGMENTS: tl.constexpr = False,
    SLIDING_WINDOW: tl.constexpr = 0,
    SPLIT_SWA_3D: tl.constexpr = False,
):
    query_token_idx = tl.program_id(0)""",
        "E042 reduce_segments signature",
    )
    must_replace(
        p,
        """    _, _, act_num_segments = split_k_segment_layout(
        seq_len, NUM_SEGMENTS_PER_SEQ, SLIDING_WINDOW, TILE_SIZE, WINDOW_SEGMENTS
    )

    # create masks for subsequent loads
    segm_mask = tl.arange(0, NUM_SEGMENTS_PER_SEQ) < tl.full(
        [NUM_SEGMENTS_PER_SEQ], act_num_segments, dtype=tl.int32
    )""",
        """    if SPLIT_SWA_3D:
        segm_mask = tl.full([NUM_SEGMENTS_PER_SEQ], True, dtype=tl.int1)
    else:
        _, _, act_num_segments = split_k_segment_layout(
            seq_len, NUM_SEGMENTS_PER_SEQ, SLIDING_WINDOW, TILE_SIZE, WINDOW_SEGMENTS
        )

        # create masks for subsequent loads
        segm_mask = tl.arange(0, NUM_SEGMENTS_PER_SEQ) < tl.full(
            [NUM_SEGMENTS_PER_SEQ], act_num_segments, dtype=tl.int32
        )""",
        "E042 reduce_segments segm_mask",
    )
    must_replace(
        p,
        """    if use_3d and softmax_segm_max.shape[0] < q.shape[0]:
        logger.debug_once("Split-K scratch rows < query tokens; using 2D.")
        use_3d = False""",
        """    use_swa_3d = (
        _TRITON_SWA_3D
        and sliding_window_val > 0
        and not use_rswa
        and not use_mm_prefix
        and not use_per_seq_causal
        and not tuned_large_head
        and not is_batch_invariant
        and max_seqlen_q <= MAX_SWA_3D_QUERY_LEN
        and seq_threshold_3D is not None
        and num_par_softmax_segments is not None
        and softmax_segm_output is not None
        and softmax_segm_max is not None
        and softmax_segm_expsum is not None
        and num_seqs * triton.cdiv(max_seqlen_q, BLOCK_Q) <= seq_threshold_3D
        and softmax_segm_max.shape[0] >= q.shape[0]
        and softmax_segm_max.numel() >= q.shape[0] * num_query_heads * num_par_softmax_segments
        and softmax_segm_output.numel() >= q.shape[0] * num_query_heads * num_par_softmax_segments * head_size_padded
    )
    if use_swa_3d:
        use_3d = True
    elif use_3d and softmax_segm_max.shape[0] < q.shape[0]:
        logger.debug_once("Split-K scratch rows < query tokens; using 2D.")
        use_3d = False""",
        "E042 unified_attention use_swa_3d",
    )
    must_replace(
        p,
        """    else:
        grid = (total_num_q_blocks, num_kv_heads, num_par_softmax_segments)
        tile_size = TILE_SIZE_DECODE""",
        """    else:
        grid = (total_num_q_blocks, num_kv_heads, num_par_softmax_segments)
        tile_size = TILE_SIZE_PREFILL if use_swa_3d else TILE_SIZE_DECODE""",
        "E042 unified_attention tile_size",
    )
    must_replace(
        p,
        """        WINDOW_SEGMENTS=window_segments,
        **launch_kwargs,""",
        """        WINDOW_SEGMENTS=window_segments,
        SPLIT_SWA_3D=use_swa_3d,
        **launch_kwargs,""",
        "E042 kernel_unified_attention call",
    )
    must_replace(
        p,
        """            TILE_SIZE=TILE_SIZE_DECODE,
            HEAD_SIZE=head_size,""",
        """            TILE_SIZE=tile_size,
            HEAD_SIZE=head_size,""",
        "E042 reduce_segments TILE_SIZE",
    )
    must_replace(
        p,
        """            WINDOW_SEGMENTS=window_segments,
            SLIDING_WINDOW=sliding_window_val if window_segments else 0,
            USE_FP8=output_scale is not None,
        )""",
        """            WINDOW_SEGMENTS=window_segments,
            SLIDING_WINDOW=sliding_window_val if window_segments else 0,
            USE_FP8=output_scale is not None,
            SPLIT_SWA_3D=use_swa_3d,
        )""",
        "E042 reduce_segments SPLIT_SWA_3D",
    )
    touched.append(p)

    # 6. E046: Fast text-only embeds
    print("[6/9] Patching E046 (fast text-only embeds)...")
    p = os.path.join(out_dir, "v1/worker/gpu/mm/encoder_runner.py")
    must_replace(
        p,
        """        # Copy to the pre-allocated buffer for CUDA graphs.
        self.inputs_embeds[: x.shape[0]] = x
        return self.inputs_embeds""",
        """        # Copy to the pre-allocated buffer for CUDA graphs.
        self.inputs_embeds[: x.shape[0]] = x
        return self.inputs_embeds

    @torch.inference_mode()
    def get_text_only_inputs_embeds(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.model.embed_input_ids(input_ids)
        self.inputs_embeds[: x.shape[0]] = x
        return self.inputs_embeds""",
        "E046 encoder_runner.py",
    )
    touched.append(p)

    p = os.path.join(out_dir, "v1/worker/gpu/model_states/default.py")
    must_replace(
        p,
        "from typing import Any",
        "import os\nfrom typing import Any\n\n_FAST_TEXT_EMBEDS = os.environ.get(\"VLLM_FAST_TEXT_EMBEDS\", \"0\") == \"1\"",
        "E046 default.py import",
    )
    must_replace(
        p,
        """        if self.supports_mm_inputs:
            self.execute_mm_encoder(scheduled_encoder_inputs)

            mm_embeds, is_mm_embed = super().gather_mm_embeddings(input_batch)
            if self.mm_pruner is not None and mm_embeds:
                # EVS: recompute mrope positions for pruned media.
                mm_embeds = self.mm_pruner.recompute(mm_embeds, input_batch, req_states)
                # We must flush the staged rope updates for prepare_inputs() to pick up.
                self.apply_staged_writes()

            inputs_embeds = self.encoder_runner.get_inputs_embeds(
                input_ids_unpadded, mm_embeds, is_mm_embed
            )""",
        """        if self.supports_mm_inputs:
            if (
                _FAST_TEXT_EMBEDS
                and not scheduled_encoder_inputs
                and (
                    (
                        not self.encoder_runner.is_realtime
                        and bool(
                            (
                                input_batch.num_computed_tokens_np
                                >= input_batch.prefill_len_np
                            ).all()
                        )
                    )
                    or all(
                        not self.encoder_cache.mm_features.get(rid)
                        for rid in input_batch.req_ids
                    )
                )
            ):
                inputs_embeds = self.encoder_runner.get_text_only_inputs_embeds(
                    input_ids_unpadded
                )
            else:
                self.execute_mm_encoder(scheduled_encoder_inputs)

                mm_embeds, is_mm_embed = super().gather_mm_embeddings(input_batch)
                if self.mm_pruner is not None and mm_embeds:
                    # EVS: recompute mrope positions for pruned media.
                    mm_embeds = self.mm_pruner.recompute(
                        mm_embeds, input_batch, req_states
                    )
                    # We must flush the staged rope updates for prepare_inputs() to pick up.
                    self.apply_staged_writes()

                inputs_embeds = self.encoder_runner.get_inputs_embeds(
                    input_ids_unpadded, mm_embeds, is_mm_embed
                )""",
        "E046 default.py fast path",
    )
    touched.append(p)

    # 7. E052 (FlashInfer plan-without-wait + step timing) & E058 (TP rank0 bcast)
    print("[7/9] Writing meow_e052.py, meow_step_timing.py, meow_tp_bcast.py...")
    for rel, body in [
        ("v1/attention/backends/meow_e052.py", MEOW_E052_PY),
        ("v1/worker/gpu/meow_step_timing.py", MEOW_STEP_TIMING_PY),
        ("v1/worker/gpu/meow_tp_bcast.py", MEOW_TP_BCAST_PY),
    ]:
        fp = os.path.join(out_dir, rel)
        with open(fp, "w", encoding="utf-8") as f:
            f.write(body)
        touched.append(fp)

    print("[8/9] Patching flashinfer.py (E052) and model_runner.py (E052 + E058)...")
    p = os.path.join(out_dir, "v1/attention/backends/flashinfer.py")
    must_replace(
        p,
        "from vllm.v1.attention.backends.utils import (",
        "from vllm.v1.attention.backends import meow_e052 as _meow_e052\n"
        "from vllm.v1.attention.backends.utils import (",
        "E052 flashinfer.py import",
    )
    must_replace(
        p,
        """        needs_seq_lens_cpu = self.use_dcp or not all_uses_trtllm or use_mm_prefix
        if needs_seq_lens_cpu:
            if (
                self._num_speculative_tokens == 0
                and common_attn_metadata.seq_lens_cpu_upper_bound is not None
            ):
                # No speculative token accounting, so the upper bound is exact.
                seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
            else:
                with gpu_sync_allowed():
                    seq_lens_cpu = common_attn_metadata.seq_lens.cpu()
        else:
            seq_lens_cpu = None""",
        """        needs_seq_lens_cpu = self.use_dcp or not all_uses_trtllm or use_mm_prefix
        e052_cand = None
        if needs_seq_lens_cpu:
            if (
                self._num_speculative_tokens == 0
                and common_attn_metadata.seq_lens_cpu_upper_bound is not None
            ):
                seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
            else:
                from vllm.v1.worker.gpu.meow_step_timing import T as _MEOW_T
                if _meow_e052.ON:
                    e052_cand = self._e052_candidates(
                        common_attn_metadata, num_reqs, num_decodes, num_prefills,
                        num_decode_tokens, decode_with_flashinfer_trtllm_api,
                    )
                    _MEOW_T.info(e052=int(e052_cand is not None))
                if e052_cand is None:
                    with gpu_sync_allowed():
                        seq_lens_cpu = common_attn_metadata.seq_lens.cpu()
                else:
                    seq_lens_cpu = None
                _MEOW_T.mark("fi_sync")
        else:
            seq_lens_cpu = None""",
        "E052 flashinfer.py skip sync",
    )
    must_replace(
        p,
        """        if needs_paged_kv_indices:
            assert num_blocks_np is not None
            assert seq_lens_np is not None
            paged_kv_indices = self._compute_flashinfer_kv_metadata(
                num_blocks_np,
                seq_lens_np,
                block_table_tensor,
                num_reqs,
                page_size,
            )
            self._plan_copied.synchronize()
        else:
            paged_kv_indices = None""",
        """        if e052_cand is not None:
            paged_kv_indices = None
        elif needs_paged_kv_indices:
            assert num_blocks_np is not None
            assert seq_lens_np is not None
            paged_kv_indices = self._compute_flashinfer_kv_metadata(
                num_blocks_np,
                seq_lens_np,
                block_table_tensor,
                num_reqs,
                page_size,
            )
            self._plan_copied.synchronize()
        else:
            paged_kv_indices = None""",
        "E052 flashinfer.py skip paged_kv_indices",
    )
    must_replace(
        p,
        """            else:
                assert seq_lens_cpu is not None
                pure_decode = num_prefills == 0""",
        """            else:
                assert seq_lens_cpu is not None or e052_cand is not None
                pure_decode = num_prefills == 0""",
        "E052 flashinfer.py relax assert",
    )
    must_replace(
        p,
        """                paged_kv_indptr_cpu = self.paged_kv_indptr.cpu[: num_input_tokens + 1]
                paged_kv_last_page_len_cpu = self.paged_kv_last_page_len.cpu[
                    :num_input_tokens
                ]
                # plan() copies these to the GPU with non_blocking=True;
                # stage them in pinned memory so the copies stay async
                # (the reused buffers themselves are intentionally not pinned).
                if PIN_MEMORY:
                    paged_kv_indptr_cpu = paged_kv_indptr_cpu.pin_memory()
                    paged_kv_last_page_len_cpu = paged_kv_last_page_len_cpu.pin_memory()
                # plan() also copies kv_lens to the GPU with non_blocking=True
                # (trtllm-gen/cute-dsl backends), deriving them via
                # get_seq_lens() into unpinned memory when seq_lens is not
                # passed; pass an explicit pinned copy of the same values
                # so that copy stays async too.
                kv_lens_decode_cpu = get_seq_lens(
                    paged_kv_indptr_cpu, paged_kv_last_page_len_cpu, page_size
                )
                if PIN_MEMORY:
                    kv_lens_decode_cpu = kv_lens_decode_cpu.pin_memory()
                fast_plan_decode(
                    decode_wrapper,
                    indptr_cpu=paged_kv_indptr_cpu,
                    indices=paged_kv_indices,
                    last_page_len_cpu=paged_kv_last_page_len_cpu,
                    seq_lens_cpu=kv_lens_decode_cpu,
                    num_qo_heads=self.num_qo_heads * self.dcp_world_size,
                    num_kv_heads=self.num_kv_heads,
                    head_dim=self.head_dim,
                    page_size=self.page_size,
                    # Disable flashinfer's pos encoding and use vllm's rope.
                    pos_encoding_mode="NONE",
                    sm_scale=self.sm_scale,
                    window_left=self.window_left,
                    logits_soft_cap=self.logits_soft_cap,
                    q_data_type=self.q_data_type_decode,
                    kv_data_type=self.kv_cache_dtype,
                    o_data_type=o_dtype,
                    fixed_split_size=self.decode_fixed_split_size,
                    disable_split_kv=self.disable_split_kv,
                    q_len_per_req=q_len_per_req,
                )
                attn_metadata.decode = FIDecode(wrapper=decode_wrapper)
        if needs_paged_kv_indices:
            self._plan_copied.record()
        return attn_metadata

    def update_draft_decode_metadata(self, _metadata: FlashInferMetadata) -> None:""",
        """                plan_kwargs = dict(
                    num_qo_heads=self.num_qo_heads * self.dcp_world_size,
                    num_kv_heads=self.num_kv_heads,
                    head_dim=self.head_dim,
                    page_size=self.page_size,
                    pos_encoding_mode="NONE",
                    sm_scale=self.sm_scale,
                    window_left=self.window_left,
                    logits_soft_cap=self.logits_soft_cap,
                    q_data_type=self.q_data_type_decode,
                    kv_data_type=self.kv_cache_dtype,
                    o_data_type=o_dtype,
                    fixed_split_size=self.decode_fixed_split_size,
                    disable_split_kv=self.disable_split_kv,
                    q_len_per_req=q_len_per_req,
                )
                e052_done = False
                if e052_cand is not None:
                    e052_done = self._e052_plan_decode(
                        e052_cand, decode_wrapper, common_attn_metadata,
                        block_table_tensor, num_reqs, page_size, plan_kwargs,
                    )
                    if not e052_done:
                        with gpu_sync_allowed():
                            seq_lens_cpu = common_attn_metadata.seq_lens.cpu()
                        seq_lens_np = seq_lens_cpu.numpy()
                        num_blocks_np = (seq_lens_np + (page_size - 1)) // page_size
                        paged_kv_indices = self._compute_flashinfer_kv_metadata(
                            num_blocks_np, seq_lens_np, block_table_tensor, num_reqs, page_size,
                        )
                        self._plan_copied.synchronize()
                if not e052_done:
                    self._e052_original_decode_plan(
                        decode_wrapper, num_input_tokens, paged_kv_indices, page_size, plan_kwargs,
                    )
                attn_metadata.decode = FIDecode(wrapper=decode_wrapper)
        if needs_paged_kv_indices and (e052_cand is None):
            self._plan_copied.record()
        return attn_metadata

    def _e052_original_decode_plan(
        self, decode_wrapper, num_input_tokens, paged_kv_indices, page_size, plan_kwargs
    ) -> None:
        paged_kv_indptr_cpu = self.paged_kv_indptr.cpu[: num_input_tokens + 1]
        paged_kv_last_page_len_cpu = self.paged_kv_last_page_len.cpu[:num_input_tokens]
        if PIN_MEMORY:
            paged_kv_indptr_cpu = paged_kv_indptr_cpu.pin_memory()
            paged_kv_last_page_len_cpu = paged_kv_last_page_len_cpu.pin_memory()
        kv_lens_decode_cpu = get_seq_lens(
            paged_kv_indptr_cpu, paged_kv_last_page_len_cpu, page_size
        )
        if PIN_MEMORY:
            kv_lens_decode_cpu = kv_lens_decode_cpu.pin_memory()
        fast_plan_decode(
            decode_wrapper,
            indptr_cpu=paged_kv_indptr_cpu,
            indices=paged_kv_indices,
            last_page_len_cpu=paged_kv_last_page_len_cpu,
            seq_lens_cpu=kv_lens_decode_cpu,
            **plan_kwargs,
        )

    def _e052_candidates(
        self, cm: CommonAttentionMetadata, num_reqs: int, num_decodes: int,
        num_prefills: int, num_decode_tokens: int, decode_with_flashinfer_trtllm_api: bool,
    ):
        guard = getattr(self, "_e052_guard", None)
        if guard is None:
            guard = self._e052_guard = _meow_e052.Guard(self.device, self.max_num_reqs)
        guard.poll()
        reason = None
        cand = None
        if not guard.enabled:
            reason = "off_after_bad"
        elif not _meow_e052.REAL_STEP:
            reason = "not_real_step"
        elif (self.use_dcp or decode_with_flashinfer_trtllm_api
              or not self.use_fa2_native_decode or self.nvfp4_trtllm):
            reason = "path"
        elif num_prefills != 0 or num_decodes == 0 or num_decodes != num_reqs:
            reason = "not_pure_decode"
        elif not self.enable_cuda_graph or num_decode_tokens > self._decode_cudagraph_max_bs:
            reason = "no_cudagraph"
        elif num_decode_tokens % num_decodes != 0:
            reason = "ragged"
        elif cm.seq_lens_cpu_upper_bound is None:
            reason = "no_upper_bound"
        else:
            wrapper = self._decode_wrappers_cudagraph.get(
                (num_decodes, num_decode_tokens // num_decodes)
            )
            if wrapper is None or getattr(wrapper, "vllm_first_call", True):
                reason = "wrapper_not_planned"
            else:
                cand = _meow_e052.candidates(
                    cm.seq_lens_cpu_upper_bound[:num_reqs].numpy(),
                    self._num_speculative_tokens, self.page_size,
                )
                if cand is None:
                    reason = "candidates"
        if reason is not None:
            _meow_e052.count("fallback_" + reason)
            return None
        return cand

    def _e052_plan_decode(
        self, cand, decode_wrapper, cm: CommonAttentionMetadata,
        block_table_tensor: torch.Tensor, num_reqs: int, page_size: int, plan_kwargs: dict,
    ) -> bool:
        guard = self._e052_guard
        st = guard.state_for(decode_wrapper, num_reqs)
        lo, hi, straddle = cand
        ub = cm.seq_lens_cpu_upper_bound[:num_reqs].numpy()
        rem = ub % page_size
        self.paged_kv_last_page_len.np[:num_reqs] = np.where((rem == 0) & (ub != 0), page_size, rem)
        last_cpu = self.paged_kv_last_page_len.cpu[:num_reqs]
        kv_lens_cpu = torch.from_numpy(ub.astype(np.int32))
        indices = self.paged_kv_indices[: int(hi.sum())]
        parity = _meow_e052.plan_slots(
            decode_wrapper, st, cand, num_reqs, fast_plan_decode, plan_kwargs,
            last_cpu, kv_lens_cpu, indices,
        )
        if parity < 0:
            return False
        indptr_gpu = self.paged_kv_indptr.gpu[: num_reqs + 1]
        _meow_e052.select(
            st, parity, cand, cm.seq_lens, guard.params_gpu, indptr_gpu,
            self.paged_kv_last_page_len.gpu, guard.flag_gpu, num_reqs, page_size,
        )
        _copy_page_indices_kernel[(num_reqs,)](
            self.paged_kv_indices, block_table_tensor, block_table_tensor.stride(0),
            indptr_gpu, BLOCK_SIZE=1024,
        )
        guard.after_select()
        _meow_e052.count("fast", page_size)
        return True

    def update_draft_decode_metadata(self, _metadata: FlashInferMetadata) -> None:""",
        "E052 flashinfer.py plan_decode + helpers",
    )
    touched.append(p)

    p = os.path.join(out_dir, "v1/worker/gpu/model_runner.py")
    must_replace(
        p,
        "import vllm.envs as envs",
        "import vllm.envs as envs\n"
        "from vllm.v1.worker.gpu.meow_step_timing import T as _MEOW_T\n"
        "from vllm.v1.attention.backends import meow_e052 as _meow_e052\n"
        "from vllm.v1.worker.gpu import meow_tp_bcast as _meow_tpb",
        "E052/E058 model_runner.py imports",
    )
    must_replace(
        p,
        "        self.output_copy_stream = new_d2h_stream(self.device)",
        "        self.output_copy_stream = new_d2h_stream(self.device)\n"
        "        self._meow_tp_cnt = _meow_tpb.Counters()",
        "E058 model_runner.py counters",
    )
    must_replace(
        p,
        """        assert sampler_output is not None
        return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected""",
        """        assert sampler_output is not None
        if _meow_tpb.ON and shard_metadata is None and input_batch.num_reqs > 0:
            from vllm.distributed import get_tp_group
            _meow_tpb.bcast_sampler(get_tp_group(), sampler_output, self._meow_tp_cnt)
            if self._meow_tp_cnt.steps % 2000 == 1:
                logger.info("E058 TP broadcast: steps=%d sample_steps_differed=%d sample_reqs_differed=%d "
                            "draft_steps_differed=%d draft_reqs_differed=%d",
                            self._meow_tp_cnt.steps, *self._meow_tp_cnt.values())
        return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected""",
        "E058 model_runner.py bcast_sampler",
    )
    must_replace(
        p,
        """            attn_metadata = self.model_state.prepare_attn(
                input_batch,
                batch_desc.cg_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                self.kv_cache_config,
                # FULL replay reads capture-time metadata buffers. Re-stage them
                # from the zeroed dummy block tables instead of retaining state
                # indices from the previous real batch.
                for_capture=dummy_run and batch_desc.cg_mode == CUDAGraphMode.FULL,
            )""",
        """            _MEOW_T.mark("meta0")
            _meow_e052.REAL_STEP = not dummy_run
            try:
                attn_metadata = self.model_state.prepare_attn(
                    input_batch,
                    batch_desc.cg_mode,
                    block_tables,
                    slot_mappings,
                    attn_groups,
                    self.kv_cache_config,
                    for_capture=dummy_run and batch_desc.cg_mode == CUDAGraphMode.FULL,
                )
            finally:
                _meow_e052.REAL_STEP = False
            _MEOW_T.mark("meta1")""",
        "E052 model_runner.py REAL_STEP guard",
    )
    must_replace(
        p,
        "            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)",
        "            _MEOW_T.mark(\"launch0\")\n"
        "            _MEOW_T.gpu_fwd()\n"
        "            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)\n"
        "            _MEOW_T.mark(\"launch1\")",
        "E052 model_runner.py launch timing",
    )
    must_replace(
        p,
        """            if num_spec_tokens < self.num_speculative_steps:
                draft_tokens[:, num_spec_tokens:] = -1
            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens""",
        """            if _meow_tpb.ON and input_batch.num_reqs > 0:
                from vllm.distributed import get_tp_group
                draft_tokens = _meow_tpb.bcast_drafts(get_tp_group(), draft_tokens, self._meow_tp_cnt)
            if num_spec_tokens < self.num_speculative_steps:
                draft_tokens[:, num_spec_tokens:] = -1
            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens""",
        "E058 model_runner.py bcast_drafts",
    )
    touched.append(p)

    # 9. Byte-compile verification
    print(f"[9/9] Syntax-checking {len(touched)} patched/added files...")
    for fp in touched:
        py_compile.compile(fp, doraise=True)
    print(f"[DONE] Overlay built and verified cleanly at {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/tmp/qwen38-vllm-base")
    ap.add_argument("--out", default="/tmp/qwen38-vllm-opt")
    ap.add_argument("--nvlink-repo", default="./vllm-nvlink-pair-comm")
    args = ap.parse_args()
    build_overlay(args.base, args.out, args.nvlink_repo)
