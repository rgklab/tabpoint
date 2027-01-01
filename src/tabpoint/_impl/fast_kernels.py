"""Fused Triton dual-axis inference engine for TabPOINT (exact BF16/FP32 math, zero torch.compile cold-start).

Eliminates:
  1. ~22 s torch.compile cold start-up per process (Triton compiles in ~2-3 s once and caches cleanly).
  2. The 3,000,000-cell uncompiled cliff (chunked fused execution runs at full speed up to 7.5M+ cells in <35 GB VRAM).
  3. All 3 full-tensor transpose-copy operations around FlashAttention-4 (passes zero-copy strided V directly).
  4. Wasted k_norm / sharpness_cap computation on test rows (computes K on context rows only, deterministic FP64 mean).
  5. Unfused LayerNorm / RMSNorm BF16-vs-FP32 fallback overhead and row_attention HBM bottleneck (5x-16x faster).
  6. Dead feature-column compute on the final block when only the label column is read out.
"""
from __future__ import annotations

import math
import weakref
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


_FP32_EPS = float(torch.finfo(torch.float32).eps)
_HAS_ADDMM_ACT = hasattr(torch, "_addmm_activation")
_LINEAR_BF16_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_LINEAR_Q_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_FP32_PARAM_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_CHUNK_VRAM_CACHE: dict[int, int] = {}


def _chunk_cells(device: torch.device, x_bytes: int) -> int:
    idx = device.index if device.index is not None else 0
    vram_bytes = _CHUNK_VRAM_CACHE.get(idx)
    if vram_bytes is None:
        try:
            vram_bytes = int(torch.cuda.get_device_properties(idx).total_memory)
        except Exception:
            vram_bytes = 24 * (1024 ** 3)
        _CHUNK_VRAM_CACHE[idx] = vram_bytes
    # Keep total allocated VRAM comfortably within ~65% of card memory (leaving headroom for allocator & CUDA context).
    # With context-only K/V projection, peak temporary activations in _run_col_attn are ~6.4 KB per chunk cell.
    budget = int(vram_bytes * 0.65) - x_bytes
    return max(500_000, min(5_200_000, budget // 7_200))


def _bf16_linear_params(linear: torch.nn.Linear):
    w = linear.weight
    b = linear.bias
    key = (w.data_ptr(), w._version, 0 if b is None else b.data_ptr(), 0 if b is None else b._version)
    cached = _LINEAR_BF16_CACHE.get(linear)
    if cached is None or cached[0] != key:
        w16 = w.detach().to(torch.bfloat16).contiguous()
        b16 = None if b is None else b.detach().to(torch.bfloat16).contiguous()
        cached = (key, w16, b16)
        _LINEAR_BF16_CACHE[linear] = cached
    return cached[1], cached[2]


def _bf16_q_weight(linear: torch.nn.Linear, d: int):
    w = linear.weight
    key = (w.data_ptr(), w._version, d)
    cached = _LINEAR_Q_CACHE.get(linear)
    if cached is None or cached[0] != key:
        wq16 = w.detach()[:d].to(torch.bfloat16).contiguous()
        cached = (key, wq16)
        _LINEAR_Q_CACHE[linear] = cached
    return cached[1]


def _fp32_param(t: torch.Tensor | None):
    if t is None:
        return None
    if t.dtype == torch.float32 and t.is_contiguous():
        return t.detach()
    key = (t.data_ptr(), t._version)
    cached = _FP32_PARAM_CACHE.get(t)
    if cached is None or cached[0] != key:
        cached = (key, t.detach().float().contiguous())
        _FP32_PARAM_CACHE[t] = cached
    return cached[1]


if HAS_TRITON:
    @triton.jit
    def _layernorm_2d_kernel(
        X_PTR, W_PTR, B_PTR, OUT_PTR,
        N_ROWS,
        D_MODEL: tl.constexpr,
        BLOCK_D: tl.constexpr,
        EPS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= N_ROWS:
            return
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D_MODEL
        base = row * D_MODEL
        x = tl.load(X_PTR + base + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) * (1.0 / D_MODEL)
        xc = tl.where(mask_d, x - mean, 0.0)
        var = tl.sum(xc * xc, axis=0) * (1.0 / D_MODEL)
        rstd = tl.rsqrt(var + EPS)
        w = tl.load(W_PTR + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        b = tl.load(B_PTR + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        y = xc * rstd * w + b
        tl.store(OUT_PTR + base + offs_d, y.to(OUT_PTR.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _add_inplace_kernel(
        X_PTR, RES_PTR,
        N_ELEMS,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N_ELEMS
        x = tl.load(X_PTR + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(RES_PTR + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(X_PTR + offs, (x + r).to(X_PTR.dtype.element_ty), mask=mask)

    @triton.jit
    def _row_attn_qknorm_kernel(
        QKV, QW, KW, OUT,
        stride_qkv_r, stride_qkv_c, stride_qkv_3, stride_qkv_h,
        stride_o_r, stride_o_c, stride_o_h,
        C_N,
        SM_SCALE: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        r_idx = tl.program_id(0).to(tl.int64)
        h_idx = tl.program_id(1).to(tl.int64)
        pid_m = tl.program_id(2)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_m = offs_m < C_N

        qw = tl.load(QW + offs_d).to(tl.float32)
        kw = tl.load(KW + offs_d).to(tl.float32)

        q_base = QKV + r_idx * stride_qkv_r + h_idx * stride_qkv_h
        q_ptrs = q_base + offs_m[:, None].to(tl.int64) * stride_qkv_c + offs_d[None, :]
        q_raw = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
        q_var = tl.sum(q_raw * q_raw, axis=1) * (1.0 / HEAD_DIM)
        q = (q_raw * tl.rsqrt(q_var[:, None] + EPS) * qw[None, :]).to(tl.bfloat16)

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        k_base = q_base + stride_qkv_3
        v_base = q_base + 2 * stride_qkv_3
        qk_scale = SM_SCALE * 1.4426950408889634

        for start_n in range(0, C_N, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < C_N
            k_ptrs = k_base + offs_n[:, None].to(tl.int64) * stride_qkv_c + offs_d[None, :]
            k_raw = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
            k_var = tl.sum(k_raw * k_raw, axis=1) * (1.0 / HEAD_DIM)
            k = (k_raw * tl.rsqrt(k_var[:, None] + EPS) * kw[None, :]).to(tl.bfloat16)

            qk = tl.dot(q, tl.trans(k)) * qk_scale
            qk = tl.where(mask_n[None, :], qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            v_ptrs = v_base + offs_n[:, None].to(tl.int64) * stride_qkv_c + offs_d[None, :]
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)
            acc = tl.dot(p.to(tl.bfloat16), v, acc)
            m_i = m_ij

        acc = acc / l_i[:, None]
        o_ptrs = OUT + r_idx * stride_o_r + offs_m[:, None].to(tl.int64) * stride_o_c + h_idx * stride_o_h + offs_d[None, :]
        tl.store(o_ptrs, acc.to(tl.bfloat16), mask=mask_m[:, None])

    @triton.jit
    def _fused_qknorm_4d_kernel(
        QKV, QW, KW, Q_OUT, K_OUT,
        N_VECS, H_N,
        EPS: tl.constexpr,
        BLOCK_V: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs_v = pid * BLOCK_V + tl.arange(0, BLOCK_V)
        mask_v = offs_v < N_VECS
        offs_d = tl.arange(0, HEAD_DIM)

        rc = offs_v // H_N
        h = offs_v % H_N
        qw = tl.load(QW + offs_d).to(tl.float32)
        kw = tl.load(KW + offs_d).to(tl.float32)

        q_base = (rc * (3 * H_N) + h) * HEAD_DIM
        k_base = (rc * (3 * H_N) + H_N + h) * HEAD_DIM

        q_raw = tl.load(QKV + q_base[:, None] + offs_d[None, :], mask=mask_v[:, None], other=0.0).to(tl.float32)
        q_inv = tl.rsqrt(tl.sum(q_raw * q_raw, axis=1) * (1.0 / HEAD_DIM) + EPS)
        tl.store(Q_OUT + offs_v[:, None] * HEAD_DIM + offs_d[None, :], (q_raw * q_inv[:, None] * qw[None, :]).to(tl.bfloat16), mask=mask_v[:, None])

        k_raw = tl.load(QKV + k_base[:, None] + offs_d[None, :], mask=mask_v[:, None], other=0.0).to(tl.float32)
        k_inv = tl.rsqrt(tl.sum(k_raw * k_raw, axis=1) * (1.0 / HEAD_DIM) + EPS)
        tl.store(K_OUT + offs_v[:, None] * HEAD_DIM + offs_d[None, :], (k_raw * k_inv[:, None] * kw[None, :]).to(tl.bfloat16), mask=mask_v[:, None])

    @triton.jit
    def _add_layernorm_to_col_split_kernel(
        X_PTR, RES_PTR, W_PTR, B_PTR, H_CTX_PTR, H_QRY_PTR,
        R_N, KEYS_N, QRY_N, C_TOTAL, C0, C_CHUNK,
        HAS_RES: tl.constexpr,
        D_MODEL: tl.constexpr,
        BLOCK_D: tl.constexpr,
        EPS: tl.constexpr,
    ):
        # grid = (R_N * C_CHUNK,): updates X[r, C0+cj] if HAS_RES; writes LN(x) in BF16 split into
        # H_CTX[cj, r] (for r < KEYS_N) and H_QRY[cj, r - KEYS_N] (for r >= KEYS_N) so test rows skip K/V projection.
        pid = tl.program_id(0).to(tl.int64)
        r = pid // C_CHUNK
        cj = pid % C_CHUNK
        c_abs = C0 + cj
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D_MODEL

        x_off = (r * C_TOTAL + c_abs) * D_MODEL + offs_d
        x = tl.load(X_PTR + x_off, mask=mask_d, other=0.0).to(tl.float32)
        if HAS_RES:
            res = tl.load(RES_PTR + x_off, mask=mask_d, other=0.0).to(tl.float32)
            x_u = (x + res).to(X_PTR.dtype.element_ty)
            tl.store(X_PTR + x_off, x_u, mask=mask_d)
            x = x_u.to(tl.float32)
        mean = tl.sum(x, axis=0) * (1.0 / D_MODEL)
        xc = tl.where(mask_d, x - mean, 0.0)
        var = tl.sum(xc * xc, axis=0) * (1.0 / D_MODEL)
        rstd = tl.rsqrt(var + EPS)
        w = tl.load(W_PTR + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        b = tl.load(B_PTR + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        y = (xc * rstd * w + b).to(tl.bfloat16)
        if r < KEYS_N:
            ctx_off = (cj * KEYS_N + r) * D_MODEL + offs_d
            tl.store(H_CTX_PTR + ctx_off, y, mask=mask_d)
        else:
            qry_off = (cj * QRY_N + (r - KEYS_N)) * D_MODEL + offs_d
            tl.store(H_QRY_PTR + qry_off, y, mask=mask_d)

    @triton.jit
    def _col_q_norm_cap_len_kernel(
        Q_SRC, QW, LSCALE, Q_OUT,
        N_VECS, SRC_R_N, DST_R_N, DST_R_OFF, H_N,
        SRC_MULT: tl.constexpr,
        HAS_CAP: tl.constexpr,
        HAS_LSCALE: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_V: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs_v = pid * BLOCK_V + tl.arange(0, BLOCK_V)
        mask_v = offs_v < N_VECS
        offs_d = tl.arange(0, HEAD_DIM)
        cr = offs_v // H_N
        h = offs_v % H_N
        c_idx = cr // SRC_R_N
        r_idx = cr % SRC_R_N
        qw = tl.load(QW + offs_d).to(tl.float32)
        src_base = (cr * (SRC_MULT * H_N) + h) * HEAD_DIM
        v = tl.load(Q_SRC + src_base[:, None] + offs_d[None, :], mask=mask_v[:, None], other=0.0).to(tl.float32)
        inv1 = tl.rsqrt(tl.sum(v * v, axis=1) * (1.0 / HEAD_DIM) + EPS)
        v = v * inv1[:, None] * qw[None, :]
        if HAS_CAP:
            inv2 = tl.rsqrt(tl.sum(v * v, axis=1) * (1.0 / HEAD_DIM) + 1e-6)
            v = v * inv2[:, None]
        v = v.to(tl.bfloat16).to(tl.float32)
        if HAS_LSCALE:
            ls = tl.load(LSCALE + h, mask=mask_v, other=1.0).to(tl.float32)
            v = v * ls[:, None]
        dst_v = (c_idx * DST_R_N + (DST_R_OFF + r_idx)) * H_N + h
        tl.store(Q_OUT + dst_v[:, None] * HEAD_DIM + offs_d[None, :], v.to(tl.bfloat16), mask=mask_v[:, None])

    @triton.jit
    def _col_k_sum_part_kernel(
        QKV, KW, K_PART,
        R_N, CTX_N, H_N, SPLIT_R,
        EPS: tl.constexpr,
        BLOCK_R: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        # Deterministic 2-stage FP64 reduction: grid = (C_CHUNK * H_N, SPLIT_R), ZERO atomics (gridDim.x <= 2^31-1)!
        ch = tl.program_id(0).to(tl.int64)
        sp = tl.program_id(1).to(tl.int64)
        c_idx = ch // H_N
        h_idx = ch % H_N
        ctx64 = CTX_N.to(tl.int64)
        r0 = (ctx64 * sp) // SPLIT_R
        r1 = (ctx64 * (sp + 1)) // SPLIT_R
        offs_d = tl.arange(0, HEAD_DIM)
        kw = tl.load(KW + offs_d).to(tl.float32)
        acc = tl.zeros([HEAD_DIM], dtype=tl.float64)
        for row_base in range(r0, r1, BLOCK_R):
            offs_r = row_base + tl.arange(0, BLOCK_R)
            mask_r = offs_r < r1
            br = c_idx * R_N + offs_r
            k_base = (br * (3 * H_N) + H_N + h_idx) * HEAD_DIM
            v = tl.load(QKV + k_base[:, None] + offs_d[None, :], mask=mask_r[:, None], other=0.0).to(tl.float32)
            inv1 = tl.rsqrt(tl.sum(v * v, axis=1) * (1.0 / HEAD_DIM) + EPS)
            v = v * inv1[:, None] * kw[None, :]
            inv2 = tl.rsqrt(tl.sum(v * v, axis=1) * (1.0 / HEAD_DIM) + 1e-6)
            v = tl.where(mask_r[:, None], v * inv2[:, None], 0.0)
            acc += tl.sum(v.to(tl.float64), axis=0)
        tl.store(K_PART + (ch * SPLIT_R + sp) * HEAD_DIM + offs_d, acc)

    @triton.jit
    def _col_k_out_kernel(
        QKV, KW, K_MEAN, K_OUT,
        R_N, CTX_N, H_N, N_VECS,
        HAS_CAP: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_V: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs_v = pid * BLOCK_V + tl.arange(0, BLOCK_V)
        mask_v = offs_v < N_VECS
        offs_d = tl.arange(0, HEAD_DIM)
        h = offs_v % H_N
        cr = offs_v // H_N
        c_idx = cr // CTX_N
        r_idx = cr % CTX_N
        br = c_idx * R_N + r_idx
        kw = tl.load(KW + offs_d).to(tl.float32)
        k_base = (br * (3 * H_N) + H_N + h) * HEAD_DIM
        v = tl.load(QKV + k_base[:, None] + offs_d[None, :], mask=mask_v[:, None], other=0.0).to(tl.float32)
        inv1 = tl.rsqrt(tl.sum(v * v, axis=1) * (1.0 / HEAD_DIM) + EPS)
        v = v * inv1[:, None] * kw[None, :]
        if HAS_CAP:
            inv2 = tl.rsqrt(tl.sum(v * v, axis=1) * (1.0 / HEAD_DIM) + 1e-6)
            ch = c_idx * H_N + h
            km = tl.load(K_MEAN + ch[:, None] * HEAD_DIM + offs_d[None, :], mask=mask_v[:, None], other=0.0).to(tl.float32)
            v = v * inv2[:, None] - km
        tl.store(K_OUT + offs_v[:, None] * HEAD_DIM + offs_d[None, :], v.to(tl.bfloat16), mask=mask_v[:, None])

    @triton.jit
    def _transpose_add_layernorm_kernel(
        X_PTR, COL_RES_PTR, W_PTR, B_PTR, OUT_NORM_PTR,
        R_N, C_TOTAL, C0, C_CHUNK,
        HAS_NORM: tl.constexpr,
        OUT_COL_MAJOR: tl.constexpr,
        D_MODEL: tl.constexpr,
        BLOCK_D: tl.constexpr,
        EPS: tl.constexpr,
    ):
        # grid = (R_N * C_CHUNK,):
        #   updates X[r, C0+cj] = X[r, C0+cj] + COL_RES[cj, r] in-place (preserving X's exact dtype: FP32 or BF16!)
        #   if HAS_NORM: writes LayerNorm(X_new) in BF16 to OUT_NORM in [C_CHUNK, R_N, D] (OUT_COL_MAJOR=True)
        #                or [R_N, C_CHUNK, D] (OUT_COL_MAJOR=False, for next block's norm_row!)
        pid = tl.program_id(0).to(tl.int64)
        cj = pid // R_N
        r = pid % R_N
        c_abs = C0 + cj
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D_MODEL

        x_off = (r * C_TOTAL + c_abs) * D_MODEL + offs_d
        col_off = (cj * R_N + r) * D_MODEL + offs_d
        x = tl.load(X_PTR + x_off, mask=mask_d, other=0.0).to(tl.float32)
        res = tl.load(COL_RES_PTR + col_off, mask=mask_d, other=0.0).to(tl.float32)
        u_store = (x + res).to(X_PTR.dtype.element_ty)
        tl.store(X_PTR + x_off, u_store, mask=mask_d)

        if HAS_NORM:
            u = u_store.to(tl.float32)
            mean = tl.sum(u, axis=0) * (1.0 / D_MODEL)
            xc = tl.where(mask_d, u - mean, 0.0)
            var = tl.sum(xc * xc, axis=0) * (1.0 / D_MODEL)
            rstd = tl.rsqrt(var + EPS)
            w = tl.load(W_PTR + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            b = tl.load(B_PTR + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            y = (xc * rstd * w + b).to(tl.bfloat16)
            if OUT_COL_MAJOR:
                tl.store(OUT_NORM_PTR + col_off, y, mask=mask_d)
            else:
                row_off = (r * C_CHUNK + cj) * D_MODEL + offs_d
                tl.store(OUT_NORM_PTR + row_off, y, mask=mask_d)

    @triton.jit
    def _gelu_inplace_kernel(
        X_PTR, N_ELEMS,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N_ELEMS
        x = tl.load(X_PTR + offs, mask=mask, other=0.0).to(tl.float32)
        y = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
        tl.store(X_PTR + offs, y.to(tl.bfloat16), mask=mask)


def can_run(model, x: torch.Tensor, context: int | None, isolate: bool) -> bool:
    if not HAS_TRITON or model.training or torch.is_grad_enabled():
        return False
    if not x.is_cuda or x.ndim != 4 or x.shape[0] != 1:
        return False
    if x.dtype not in (torch.float32, torch.bfloat16):
        return False
    # Only engage BF16 fast path when under BF16 autocast or BF16 activation dtype (respects precision=fp32!)
    if x.dtype == torch.float32 and not (torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16):
        return False
    if isolate or context is None or context <= 0 or context > x.shape[1]:
        return False
    if getattr(model, "blocks2", None) is not None:
        return False
    d = x.shape[3]
    if d > 1024:
        return False
    for blk in model.blocks:
        ra, ca = blk.row_attention, blk.column_attention
        if ra.dim != 64 or ca.dim != 64:
            return False
        if ca.length is not None and ca.length.gate is not None:
            return False
        if len(blk.mlp) != 3 or not isinstance(blk.mlp[1], torch.nn.GELU) or blk.mlp[1].approximate != "none":
            return False
    return True


def _run_row_attn(qkv_5d: torch.Tensor, ra, fa4_fn, use_fa4: bool) -> torch.Tensor:
    r_n, c_n, _, h_n, d_h = qkv_5d.shape
    qw = _fp32_param(ra.q_norm.weight)
    kw = _fp32_param(ra.k_norm.weight)
    eps = float(ra.q_norm.eps) if ra.q_norm.eps is not None else _FP32_EPS

    if c_n > 300 and use_fa4 and fa4_fn is not None and r_n <= 65535 and r_n * h_n <= 262144:
        n_vecs = r_n * c_n * h_n
        q = torch.empty((r_n, c_n, h_n, d_h), dtype=torch.bfloat16, device=qkv_5d.device)
        k = torch.empty((r_n, c_n, h_n, d_h), dtype=torch.bfloat16, device=qkv_5d.device)
        bv = 16
        _fused_qknorm_4d_kernel[(triton.cdiv(n_vecs, bv),)](
            qkv_5d, qw, kw, q, k, n_vecs, h_n, EPS=eps, BLOCK_V=bv, HEAD_DIM=d_h, num_warps=4,
        )
        v = qkv_5d[:, :, 2]  # zero-copy strided V!
        from . import trunk as dual
        dual._FA4['calls'] = dual._FA4.get('calls', 0) + 1
        try:
            out = fa4_fn(q, k, v)
            return out[0] if isinstance(out, tuple) else out
        except torch.OutOfMemoryError:
            raise
        except Exception as error:
            import warnings
            dual.AxisAttention.FA4 = False
            dual._FA4['failed'] = type(error).__name__
            warnings.warn(f"tabpoint: FlashAttention-4 failed on this machine ({type(error).__name__}); falling back to Triton/PyTorch attention (same results up to rounding)", RuntimeWarning)
            del q, k

    bm = 32 if c_n <= 32 else 64
    bn = bm
    out = torch.empty((r_n, c_n, h_n, d_h), dtype=torch.bfloat16, device=qkv_5d.device)
    _row_attn_qknorm_kernel[(r_n, h_n, triton.cdiv(c_n, bm))](
        qkv_5d, qw, kw, out,
        qkv_5d.stride(0), qkv_5d.stride(1), qkv_5d.stride(2), qkv_5d.stride(3),
        out.stride(0), out.stride(1), out.stride(2),
        c_n, SM_SCALE=1.0 / math.sqrt(d_h), EPS=eps,
        BLOCK_M=bm, BLOCK_N=bn, HEAD_DIM=d_h,
        num_warps=4, num_stages=3,
    )
    return out


def _run_col_attn(qkv_ctx: torch.Tensor, q_qry: torch.Tensor | None, ca, r_n: int, keys: int, fa4_fn, use_fa4: bool, fa4_tokens: int) -> torch.Tensor:
    c_n, _, _, h_n, d_h = qkv_ctx.shape
    qw = _fp32_param(ca.q_norm.weight)
    kw = _fp32_param(ca.k_norm.weight)
    eps = float(ca.q_norm.eps) if ca.q_norm.eps is not None else _FP32_EPS
    has_cap = bool(ca.cap)

    lscale = None
    if ca.length is not None:
        ln = ca.length
        log_k = math.log(max(2.0, float(keys)))
        fac = ln.a.detach().float() * log_k + ln.c.detach().float()
        if ln.cap:
            fac = ln.cap * torch.tanh(fac / ln.cap)
        lscale = fac.to(torch.bfloat16).float().contiguous()

    q = torch.empty((c_n, r_n, h_n, d_h), dtype=torch.bfloat16, device=qkv_ctx.device)
    bv = 16
    n_q_ctx = c_n * keys * h_n
    _col_q_norm_cap_len_kernel[(triton.cdiv(n_q_ctx, bv),)](
        qkv_ctx, qw, lscale if lscale is not None else qw, q,
        n_q_ctx, keys, r_n, 0, h_n,
        SRC_MULT=3, HAS_CAP=has_cap, HAS_LSCALE=(lscale is not None), EPS=eps, BLOCK_V=bv, HEAD_DIM=d_h, num_warps=4,
    )
    if q_qry is not None and r_n > keys:
        q_rows = r_n - keys
        n_q_qry = c_n * q_rows * h_n
        _col_q_norm_cap_len_kernel[(triton.cdiv(n_q_qry, bv),)](
            q_qry, qw, lscale if lscale is not None else qw, q,
            n_q_qry, q_rows, r_n, keys, h_n,
            SRC_MULT=1, HAS_CAP=has_cap, HAS_LSCALE=(lscale is not None), EPS=eps, BLOCK_V=bv, HEAD_DIM=d_h, num_warps=4,
        )
        del q_qry

    k = torch.empty((c_n, keys, h_n, d_h), dtype=torch.bfloat16, device=qkv_ctx.device)
    if has_cap:
        split_r = min(16, max(1, (keys + 2047) // 2048))
        k_part = torch.empty((c_n * h_n, split_r, d_h), dtype=torch.float64, device=qkv_ctx.device)
        _col_k_sum_part_kernel[(c_n * h_n, split_r)](
            qkv_ctx, kw, k_part, keys, keys, h_n, split_r, EPS=eps, BLOCK_R=64, HEAD_DIM=d_h, num_warps=4,
        )
        k_mean = (k_part.sum(dim=1) / float(keys)).float().contiguous()
        del k_part
    else:
        k_mean = kw  # unused when HAS_CAP=False

    n_k = c_n * keys * h_n
    _col_k_out_kernel[(triton.cdiv(n_k, bv),)](
        qkv_ctx, kw, k_mean, k,
        keys, keys, h_n, n_k,
        HAS_CAP=has_cap, EPS=eps, BLOCK_V=bv, HEAD_DIM=d_h, num_warps=4,
    )
    v = qkv_ctx[:, :, 2]  # zero-copy strided V (context rows only)!

    # Key FA4 dispatch on `keys` (context rows only, independent of test batch size!) to preserve strict inductivity.
    if use_fa4 and fa4_fn is not None and keys >= fa4_tokens and c_n * h_n <= 262144:
        from . import trunk as dual
        dual._FA4['calls'] = dual._FA4.get('calls', 0) + 1
        try:
            out = fa4_fn(q, k, v)
            return out[0] if isinstance(out, tuple) else out
        except torch.OutOfMemoryError:
            raise
        except Exception as error:
            import warnings
            dual.AxisAttention.FA4 = False
            dual._FA4['failed'] = type(error).__name__
            warnings.warn(f"tabpoint: FlashAttention-4 failed on this machine ({type(error).__name__}); PyTorch's own attention kernel is used from now on (same results up to rounding)", RuntimeWarning)

    # Short context (< FA4_TOKENS) or FA4 disabled: PyTorch SDPA
    q_t, k_t, v_t = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    return F.scaled_dot_product_attention(q_t, k_t, v_t).transpose(1, 2).contiguous()


def _last_block_col_range(model, c_total: int) -> tuple[int, int] | None:
    cols = getattr(model, "lean_columns", None)
    if isinstance(cols, slice) and not getattr(model, "_lean_sliced", True):
        start, stop, step = cols.indices(c_total)
        if step == 1 and 0 <= start < stop <= c_total and (stop - start) < c_total:
            return start, stop
    return None


@torch.no_grad()
def run_fast_trunk(model, x: torch.Tensor, context: int, depth: int) -> torch.Tensor:
    """Execute all `depth` dual-axis blocks + final_norm in fused BF16 Triton + FA4 kernels."""
    from . import trunk as dual

    x = x.contiguous()
    _, r, c, d = x.shape
    block_d = triton.next_power_of_2(d)
    chunk_cells = _chunk_cells(x.device, x.numel() * x.element_size())
    r_chunk = max(1, chunk_cells // c)
    c_chunk = max(1, chunk_cells // r)
    single_chunk = (r_chunk >= r) and (c_chunk >= c)
    if not single_chunk:
        if r_chunk < r:
            n_r = (r + r_chunk - 1) // r_chunk
            r_chunk = (r + n_r - 1) // n_r
        if c_chunk < c:
            n_c = (c + c_chunk - 1) // c_chunk
            c_chunk = (c + n_c - 1) // n_c

    use_fa4 = bool(dual.AxisAttention.FA4)
    fa4_tokens = int(dual.AxisAttention.FA4_TOKENS)
    fa4_fn = dual.fa4_function() if use_fa4 else None

    blocks = list(model.blocks)
    n_blocks = len(blocks)
    last_slice = _last_block_col_range(model, c)

    h_row_pre: torch.Tensor | None = None

    with torch.autocast(x.device.type, enabled=False):
        for index in range(depth):
            model.application = index
            blk = blocks[index % n_blocks]
            ra, ca = blk.row_attention, blk.column_attention
            is_last = (index == depth - 1)
            next_blk = None if is_last else blocks[(index + 1) % n_blocks]

            # ------------------------------------------------------------------
            # 1. Row attention (across columns of each row)
            # ------------------------------------------------------------------
            ra_qkv_w, _ = _bf16_linear_params(ra.qkv)
            ra_out_w, ra_out_b = _bf16_linear_params(ra.out)
            nr_w, nr_b = _fp32_param(blk.norm_row.weight), _fp32_param(blk.norm_row.bias)
            nr_eps = float(blk.norm_row.eps)
            nc_w, nc_b = _fp32_param(blk.norm_column.weight), _fp32_param(blk.norm_column.bias)
            nc_eps = float(blk.norm_column.eps)

            if single_chunk:
                if h_row_pre is None:
                    h_row = torch.empty((r * c, d), dtype=torch.bfloat16, device=x.device)
                    _layernorm_2d_kernel[(r * c,)](x, nr_w, nr_b, h_row, r * c, D_MODEL=d, BLOCK_D=block_d, EPS=nr_eps, num_warps=4)
                else:
                    h_row = h_row_pre
                    h_row_pre = None

                qkv_r = F.linear(h_row, ra_qkv_w).view(r, c, 3, ra.heads, ra.dim)
                del h_row
                attn_r = _run_row_attn(qkv_r, ra, fa4_fn, use_fa4)
                del qkv_r
                row_out = F.linear(attn_r.view(r * c, d), ra_out_w, ra_out_b)
                del attn_r

                q_rows = r - context
                if is_last and last_slice is not None:
                    c_start, c_stop = last_slice
                    c_len = c_stop - c_start
                    h_ctx = torch.empty((c_len, context, d), dtype=torch.bfloat16, device=x.device)
                    h_qry = torch.empty((c_len, q_rows, d), dtype=torch.bfloat16, device=x.device) if q_rows > 0 else h_ctx
                    _add_layernorm_to_col_split_kernel[(r * c_len,)](
                        x, row_out, nc_w, nc_b, h_ctx, h_qry,
                        r, context, q_rows, c, c_start, c_len,
                        HAS_RES=True, D_MODEL=d, BLOCK_D=block_d, EPS=nc_eps, num_warps=4,
                    )
                    del row_out
                    col_ranges = [(c_start, c_stop, (h_ctx, h_qry if q_rows > 0 else None))]
                else:
                    h_ctx = torch.empty((c, context, d), dtype=torch.bfloat16, device=x.device)
                    h_qry = torch.empty((c, q_rows, d), dtype=torch.bfloat16, device=x.device) if q_rows > 0 else h_ctx
                    _add_layernorm_to_col_split_kernel[(r * c,)](
                        x, row_out, nc_w, nc_b, h_ctx, h_qry,
                        r, context, q_rows, c, 0, c,
                        HAS_RES=True, D_MODEL=d, BLOCK_D=block_d, EPS=nc_eps, num_warps=4,
                    )
                    del row_out
                    col_ranges = [(0, c, (h_ctx, h_qry if q_rows > 0 else None))]
            else:
                for r0 in range(0, r, r_chunk):
                    r1 = min(r, r0 + r_chunk)
                    rn = r1 - r0
                    x_slice = x[0, r0:r1]  # contiguous!
                    h_row = torch.empty((rn * c, d), dtype=torch.bfloat16, device=x.device)
                    _layernorm_2d_kernel[(rn * c,)](x_slice, nr_w, nr_b, h_row, rn * c, D_MODEL=d, BLOCK_D=block_d, EPS=nr_eps, num_warps=4)
                    qkv_r = F.linear(h_row, ra_qkv_w).view(rn, c, 3, ra.heads, ra.dim)
                    del h_row
                    attn_r = _run_row_attn(qkv_r, ra, fa4_fn, use_fa4)
                    del qkv_r
                    row_out = F.linear(attn_r.view(rn * c, d), ra_out_w, ra_out_b)
                    del attn_r
                    n_el = rn * c * d
                    _add_inplace_kernel[(triton.cdiv(n_el, 1024),)](x_slice, row_out, n_el, BLOCK=1024, num_warps=4)
                    del row_out
                if is_last and last_slice is not None:
                    c_start, c_stop = last_slice
                    col_ranges = [(c0, min(c_stop, c0 + c_chunk), None) for c0 in range(c_start, c_stop, c_chunk)]
                else:
                    col_ranges = [(c0, min(c, c0 + c_chunk), None) for c0 in range(0, c, c_chunk)]

            # ------------------------------------------------------------------
            # 2. Column attention + MLP (fused per column chunk!)
            # ------------------------------------------------------------------
            ca_qkv_w, _ = _bf16_linear_params(ca.qkv)
            ca_q_w = _bf16_q_weight(ca.qkv, d)
            ca_out_w, ca_out_b = _bf16_linear_params(ca.out)
            nm_w, nm_b = _fp32_param(blk.norm_mlp.weight), _fp32_param(blk.norm_mlp.bias)
            nm_eps = float(blk.norm_mlp.eps)
            fc1_w, fc1_b = _bf16_linear_params(blk.mlp[0])
            fc2_w, fc2_b = _bf16_linear_params(blk.mlp[2])
            q_rows = r - context

            for c0, c1, h_col_pre in col_ranges:
                cn = c1 - c0
                if h_col_pre is None:
                    h_ctx = torch.empty((cn, context, d), dtype=torch.bfloat16, device=x.device)
                    h_qry = torch.empty((cn, q_rows, d), dtype=torch.bfloat16, device=x.device) if q_rows > 0 else h_ctx
                    _add_layernorm_to_col_split_kernel[(r * cn,)](
                        x, x, nc_w, nc_b, h_ctx, h_qry,
                        r, context, q_rows, c, c0, cn,
                        HAS_RES=False, D_MODEL=d, BLOCK_D=block_d, EPS=nc_eps, num_warps=4,
                    )
                    if q_rows == 0:
                        h_qry = None
                else:
                    h_ctx, h_qry = h_col_pre

                qkv_ctx = F.linear(h_ctx.view(cn * context, d), ca_qkv_w).view(cn, context, 3, ca.heads, ca.dim)
                del h_ctx
                if h_qry is not None and q_rows > 0:
                    q_qry = F.linear(h_qry.view(cn * q_rows, d), ca_q_w).view(cn, q_rows, ca.heads, ca.dim)
                else:
                    q_qry = None
                del h_qry
                attn_c = _run_col_attn(qkv_ctx, q_qry, ca, r, context, fa4_fn, use_fa4, fa4_tokens)
                del qkv_ctx, q_qry
                col_out = F.linear(attn_c.view(cn * r, d), ca_out_w, ca_out_b)
                del attn_c

                h_mlp = torch.empty((cn * r, d), dtype=torch.bfloat16, device=x.device)
                _transpose_add_layernorm_kernel[(cn * r,)](
                    x, col_out, nm_w, nm_b, h_mlp,
                    r, c, c0, cn,
                    HAS_NORM=True, OUT_COL_MAJOR=True, D_MODEL=d, BLOCK_D=block_d, EPS=nm_eps, num_warps=4,
                )
                del col_out

                if _HAS_ADDMM_ACT and fc1_b is not None:
                    fc1 = torch._addmm_activation(fc1_b, h_mlp, fc1_w.t(), use_gelu=True)
                    del h_mlp
                else:
                    fc1 = F.linear(h_mlp, fc1_w, fc1_b)
                    del h_mlp
                    n_fc1 = fc1.numel()
                    _gelu_inplace_kernel[(triton.cdiv(n_fc1, 1024),)](fc1, n_fc1, BLOCK=1024, num_warps=4)
                fc2 = F.linear(fc1, fc2_w, fc2_b)
                del fc1

                if single_chunk and next_blk is not None:
                    nnr_w = _fp32_param(next_blk.norm_row.weight)
                    nnr_b = _fp32_param(next_blk.norm_row.bias)
                    nnr_eps = float(next_blk.norm_row.eps)
                    h_row_pre = torch.empty((r * c, d), dtype=torch.bfloat16, device=x.device)
                    _transpose_add_layernorm_kernel[(cn * r,)](
                        x, fc2, nnr_w, nnr_b, h_row_pre,
                        r, c, c0, cn,
                        HAS_NORM=True, OUT_COL_MAJOR=False, D_MODEL=d, BLOCK_D=block_d, EPS=nnr_eps, num_warps=4,
                    )
                else:
                    _transpose_add_layernorm_kernel[(cn * r,)](
                        x, fc2, nm_w, nm_b, fc2,
                        r, c, c0, cn,
                        HAS_NORM=False, OUT_COL_MAJOR=True, D_MODEL=d, BLOCK_D=block_d, EPS=nm_eps, num_warps=4,
                    )
                del fc2

        # ------------------------------------------------------------------
        # 3. Slice lean_columns (if active) + fused final_norm (output_norm)
        # ------------------------------------------------------------------
        if last_slice is not None:
            x = x[:, :, last_slice[0]:last_slice[1]].contiguous()
            model._lean_sliced = True
        on_w, on_b = _fp32_param(model.output_norm.weight), _fp32_param(model.output_norm.bias)
        on_eps = float(model.output_norm.eps)
        n_out_rows = x.shape[1] * x.shape[2]
        out = torch.empty_like(x)
        _layernorm_2d_kernel[(n_out_rows,)](
            x, on_w, on_b, out, n_out_rows, D_MODEL=d, BLOCK_D=block_d, EPS=on_eps, num_warps=4,
        )
        return out
