"""Stage-2 neural listwise reranker: DeepSeek mHC + Ouro/Huginn Looped Depth + Regime-Conditioned MoE Head.

Architecture highlights:
1. DeepSeek mHC (Manifold-Constrained Hyper-Connections): S=4 parallel residual streams
   mixed via FP32 Sinkhorn-Knopp Birkhoff-polytope projection (8 iters) with learnable
   dynamic/static pre & post stream gates and convex identity skip interpolation.
2. Looped Recurrent Depth (Ouro / Huginn style): L=2 unique Set-Transformer blocks
   (with pairwise same_category + tanh((anchor_i - anchor_j)/2) attention bias) looped
   R=3 times (6 effective listwise layers with shared weights), learned loop-step
   embeddings, gated input injection x_in at every loop, deep supervision w=[0.15, 0.25, 1.0],
   and per-loop diagnostic validation NDCG logging (loop1 vs loop2 vs loop3).
3. Regime-Conditioned MoE Scoring Head: E=4 SwiGLU experts routed by
   [log1p(feed_len), log1p(hist_len_proxy), anchor_z, anchor_rank_pct, rc_is_top1_in_cat, has_lou2]
   plus learnable residual `anchor_z + alpha * moe_out`.

Provenance & leak-isolation guarantees:
- Reuses canonical loaders, fold splits, StockProjection, and manifest helpers directly
  from s19_gpu_stage2.py and s19_listwise_reranker.py.
- Zero external packs (external_pack_fraction = 0.0), test_labels_read = False.
- Strict per-fold isolation: fit-only stock feature selection, fit-only robust
  standardization (median + IQR/std + clip [-6, 6] + zero-fill NaN), fit-only router
  standardization, user-disjoint watch ES (with --latest-only), and exact 5-fold OOF.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

# Respect local CPU caps before importing numpy / polars / numba / torch.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMBA_NUM_THREADS", "2")
os.environ.setdefault("POLARS_MAX_THREADS", "2")

HERE = Path(__file__).resolve().parent
if str(HERE) in sys.path:
    sys.path.remove(str(HERE))
sys.path.insert(0, str(HERE))
_DIAG21_PARENT = str(HERE.parent)
if _DIAG21_PARENT not in sys.path:
    sys.path.append(_DIAG21_PARENT)
if os.name != "nt" and Path("/content/s19").is_dir() and "/content/s19" not in sys.path:
    sys.path.append("/content/s19")

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

import stage2_mutant_utils as mutant_utils
if sys.path[0] != str(HERE):
    if str(HERE) in sys.path:
        sys.path.remove(str(HERE))
    sys.path.insert(0, str(HERE))
import s19_gpu_stage2 as s19g
import s19_listwise_reranker as s19l
from s15_feat_io import CANON, key_sha, sha
from s18_final_blender import (
    FOLD_SHA,
    FOLDS,
    NOVEL_SHA,
    ab_result,
    check_folds,
    json_out,
    official_folds,
    read_layout,
    require,
    score_file,
    val_masks,
)
from s6_clean_data import compute_ndcg_per_feed, feed_z


REPORT = "s20_ranker_report.json"
SEED_BASE = 201201
SINKHORN_ITERS = 8
SINKHORN_LOGIT_CAP = 0.60
EMA_DECAY_DEFAULT = 0.985
MOE_AUX_WEIGHT = 0.01
ROUTER_FEATURE_NAMES = (
    "log1p_feed_len",
    "log1p_hist_len_proxy",
    "anchor_z",
    "anchor_rank_pct",
    "rc_is_top1_in_cat",
    "has_lou2",
)


# ---------------------------------------------------------------------------
# 1. Core Math & Frontier Architecture Modules
# ---------------------------------------------------------------------------


def loop_supervision_weights(n_loops: int) -> tuple[float, ...]:
    """Deep-supervision weights across recurrent loops (exact [0.15, 0.25, 1.0] for R=3)."""
    require(n_loops >= 1, "--loops must be >= 1")
    if n_loops == 1:
        return (1.0,)
    if n_loops == 2:
        return (0.25, 1.0)
    if n_loops == 3:
        return (0.15, 0.25, 1.0)
    prefix = [
        round(0.15 * ((0.40 / 0.15) ** (i / (n_loops - 2))), 6)
        for i in range(n_loops - 1)
    ]
    return tuple(prefix + [1.0])


def resolve_heads(d_model: int, heads: int) -> int:
    """Resolve attention head count cleanly for arbitrary d_model."""
    if heads > 0:
        require(d_model % heads == 0, f"--d-model ({d_model}) must be divisible by --heads ({heads})")
        return heads
    for cand in (6, 8, 4, 3, 2, 1):
        if d_model % cand == 0 and (d_model // cand) >= 16:
            return cand
    for cand in (4, 2, 1):
        if d_model % cand == 0:
            return cand
    return 1


def sinkhorn_knopp_fp32(
    logits: torch.Tensor,
    n_iters: int = SINKHORN_ITERS,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Project (..., S, S) logits onto the Birkhoff polytope in FP32 via Sinkhorn-Knopp."""
    with torch.autocast(logits.device.type, enabled=False):
        z = logits.float()
        if z.shape[-1] == 1:
            return torch.ones_like(z)
        z = z - z.amax(dim=(-2, -1), keepdim=True)
        m = torch.exp(z).clamp_min(eps)
        for _ in range(n_iters):
            m = m / m.sum(dim=-1, keepdim=True).clamp_min(eps)
            m = m / m.sum(dim=-2, keepdim=True).clamp_min(eps)
        return m


class RMSNorm(nn.Module):
    """FP32-safe Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            xf = x.float()
            inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            y = xf * inv_rms * self.weight.float()
        return y.to(x.dtype)


class MHCResidual(nn.Module):
    """DeepSeek Manifold-Constrained Hyper-Connection (mHC) around a single sublayer.

    Maintains S parallel residual streams X of shape (B, N, S, D):
      - H_pre  in (0, 1)^S      aggregates S streams into single-stream sublayer input.
      - H_post in (0, 2)^S      distributes sublayer output back into S streams.
      - H_res  in Birkhoff(S)   mixes streams doubly-stochastically (FP32 Sinkhorn, 8 iters).
    """

    def __init__(self, d_model: int, n_streams: int = 4, sinkhorn_iters: int = SINKHORN_ITERS):
        super().__init__()
        self.d_model = d_model
        self.n_streams = n_streams
        self.sinkhorn_iters = sinkhorn_iters
        flat_dim = n_streams * d_model

        self.flat_norm = RMSNorm(flat_dim)
        self.w_pre = nn.Linear(flat_dim, n_streams, bias=False)
        self.w_post = nn.Linear(flat_dim, n_streams, bias=False)
        self.w_res = nn.Linear(flat_dim, n_streams * n_streams, bias=False)

        for proj in (self.w_pre, self.w_post, self.w_res):
            nn.init.normal_(proj.weight, mean=0.0, std=0.02)

        self.alpha_pre = nn.Parameter(torch.tensor(0.10))
        self.alpha_post = nn.Parameter(torch.tensor(0.10))
        self.alpha_res = nn.Parameter(torch.tensor(0.10))

        # Initialize H_pre ~= 1/S so sublayer input starts as stream average.
        pre_init = 0.0 if n_streams == 1 else math.log(1.0 / (n_streams - 1))
        self.b_pre = nn.Parameter(torch.full((n_streams,), pre_init))
        # Initialize H_post = 2 * sigmoid(0.0) = 1.0 (exact unit residual scale at init).
        self.b_post = nn.Parameter(torch.zeros(n_streams))
        # Initialize H_res near identity inside Birkhoff polytope.
        eye = torch.eye(n_streams)
        self.b_res = nn.Parameter(SINKHORN_LOGIT_CAP * (2.0 * eye - 1.0))
        # Learnable convex identity interpolation gate gamma = sigmoid(mix_gate) in (0, 1).
        self.mix_gate = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("eye", eye, persistent=False)

    def compute_gates(self, x_streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, n_s, dim = x_streams.shape
        x_flat = self.flat_norm(x_streams.reshape(bsz, seq_len, n_s * dim))

        with torch.autocast(x_streams.device.type, enabled=False):
            xf = x_flat.float()
            pre_raw = self.alpha_pre.float() * torch.tanh(F.linear(xf, self.w_pre.weight.float())) + self.b_pre.float()
            post_raw = self.alpha_post.float() * torch.tanh(F.linear(xf, self.w_post.weight.float())) + self.b_post.float()
            res_raw = (
                self.alpha_res.float()
                * torch.tanh(F.linear(xf, self.w_res.weight.float())).view(bsz, seq_len, n_s, n_s)
                + self.b_res.float()
            )
            h_pre = torch.sigmoid(pre_raw)
            h_post = 2.0 * torch.sigmoid(post_raw)
            # Softly bound Sinkhorn logits to [-0.60, +0.60] so 8 FP32 iterations guarantee
            # Birkhoff doubly-stochastic error < 5e-6 even on worst-case matrices.
            res_capped = SINKHORN_LOGIT_CAP * torch.tanh(res_raw / SINKHORN_LOGIT_CAP)
            m_birkhoff = sinkhorn_knopp_fp32(res_capped, n_iters=self.sinkhorn_iters)
            gamma = torch.sigmoid(self.mix_gate.float())
            h_res = (1.0 - gamma) * self.eye.float().view(1, 1, n_s, n_s) + gamma * m_birkhoff
        return h_pre, h_post, h_res

    def forward(
        self,
        x_streams: torch.Tensor,
        sublayer_fn,
        mask: torch.Tensor,
        *,
        collect_h_res: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        h_pre, h_post, h_res = self.compute_gates(x_streams)
        if collect_h_res is not None:
            collect_h_res.append(h_res)

        dtype = x_streams.dtype
        h_in = torch.einsum("bns,bnsd->bnd", h_pre.to(dtype), x_streams)
        h_out = sublayer_fn(h_in)
        x_res = torch.einsum("bnij,bnjd->bnid", h_res.to(dtype), x_streams)
        x_next = x_res + h_post.to(dtype).unsqueeze(-1) * h_out.unsqueeze(2)
        return x_next.masked_fill(~mask[:, :, None, None], 0.0)


class PairwiseMultiHeadAttention(nn.Module):
    """Pre-RMSNorm Multi-Head Self-Attention with feed-level pairwise bias."""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        self.norm = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.out_drop = nn.Dropout(dropout)
        self.pair_bias = nn.Sequential(
            nn.Linear(2, 16),
            nn.SiLU(),
            nn.Linear(16, n_heads),
        )
        nn.init.normal_(self.pair_bias[2].weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.pair_bias[2].bias)

    def forward(
        self,
        h: torch.Tensor,
        pair_feats: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, dim = h.shape
        z = self.norm(h)
        qkv = self.qkv(z).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)

        # Pairwise bias (B, H, N, N) + strict key padding mask (-inf on padded keys).
        # Every feed has length >= 1 (mask[:, 0] == True), so softmax never sees all -inf.
        bias = self.pair_bias(pair_feats).permute(0, 3, 1, 2)
        bias = bias.masked_fill(~mask[:, None, None, :], -torch.inf).to(q.dtype)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=bias,
            dropout_p=self.dropout if self.training else 0.0,
        )
        merged = attn_out.transpose(1, 2).reshape(bsz, seq_len, dim)
        return self.out_drop(self.out(merged)).masked_fill(~mask[:, :, None], 0.0)


class SwiGLUFFN(nn.Module):
    """Pre-RMSNorm SwiGLU Feed-Forward Network."""

    def __init__(self, d_model: int, dropout: float, mult: float = 2.0):
        super().__init__()
        hidden = max(32, int(round(d_model * mult)))
        self.norm = RMSNorm(d_model)
        self.w12 = nn.Linear(d_model, 2 * hidden)
        self.w_out = nn.Linear(hidden, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        u, v = self.w12(self.norm(h)).chunk(2, dim=-1)
        out = self.w_out(self.drop(F.silu(u) * v))
        return self.drop(out).masked_fill(~mask[:, :, None], 0.0)


class MHCSetTransformerBlock(nn.Module):
    """Single Set-Transformer block with mHC residual stream highways on Attn & FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_streams: int,
        dropout: float,
        sinkhorn_iters: int = SINKHORN_ITERS,
    ):
        super().__init__()
        self.mhc_attn = MHCResidual(d_model, n_streams=n_streams, sinkhorn_iters=sinkhorn_iters)
        self.attn = PairwiseMultiHeadAttention(d_model, n_heads=n_heads, dropout=dropout)
        self.mhc_ffn = MHCResidual(d_model, n_streams=n_streams, sinkhorn_iters=sinkhorn_iters)
        self.ffn = SwiGLUFFN(d_model, dropout=dropout, mult=2.0)

    def forward(
        self,
        x_streams: torch.Tensor,
        pair_feats: torch.Tensor,
        mask: torch.Tensor,
        *,
        collect_h_res: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        x_streams = self.mhc_attn(
            x_streams,
            lambda h: self.attn(h, pair_feats, mask),
            mask,
            collect_h_res=collect_h_res,
        )
        x_streams = self.mhc_ffn(
            x_streams,
            lambda h: self.ffn(h, mask),
            mask,
            collect_h_res=collect_h_res,
        )
        return x_streams


class RegimeMoEScoringHead(nn.Module):
    """Regime-Conditioned MoE Scoring Head with E SwiGLU experts and anchor residual.

    Routed by 6 regime features:
      [log1p(feed_len), log1p(hist_len_proxy), anchor_z, anchor_rank_pct, rc_is_top1_in_cat, has_lou2]
    Outputs:
      anchor_z + alpha * moe_out
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int = 4,
        n_router_feats: int = len(ROUTER_FEATURE_NAMES),
        dropout: float = 0.22,
        learnable_anchor_scale: bool = True,
        anchor_scale_init: float = 0.85,
        anchor_scale_min: float = 0.40,
        anchor_scale_max: float = 1.30,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_experts = n_experts
        self.d_expert = max(32, d_model // 2)
        self.learnable_anchor_scale = bool(learnable_anchor_scale)
        self.anchor_scale_min = float(anchor_scale_min)
        self.anchor_scale_max = float(anchor_scale_max)

        self.in_norm = RMSNorm(d_model)
        self.router = nn.Sequential(
            nn.Linear(n_router_feats, 32),
            nn.SiLU(),
            nn.Linear(32, n_experts),
        )
        nn.init.normal_(self.router[2].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.router[2].bias)

        # Batched SwiGLU experts: w12 (E, D, 2*d_exp), w_out (E, d_exp).
        self.w12 = nn.Parameter(torch.empty(n_experts, d_model, 2 * self.d_expert))
        self.b12 = nn.Parameter(torch.zeros(n_experts, 2 * self.d_expert))
        self.w_out = nn.Parameter(torch.empty(n_experts, self.d_expert))
        self.b_out = nn.Parameter(torch.zeros(n_experts))
        nn.init.kaiming_uniform_(self.w12, a=math.sqrt(5))
        nn.init.normal_(self.w_out, mean=0.0, std=0.05)

        self.drop = nn.Dropout(dropout)
        # Learnable residual scale (small non-zero init for warm start + strong step-0 grad flow).
        self.alpha = nn.Parameter(torch.tensor(0.20))
        if self.learnable_anchor_scale:
            self.anchor_scale = nn.Parameter(torch.tensor(float(anchor_scale_init)))
        else:
            self.register_parameter("anchor_scale", None)

    def effective_anchor_scale(self) -> torch.Tensor:
        if self.anchor_scale is None:
            return self.alpha.new_tensor(1.0, dtype=torch.float32)
        return self.anchor_scale.float().clamp(self.anchor_scale_min, self.anchor_scale_max)

    def forward(
        self,
        h: torch.Tensor,
        router_feats: torch.Tensor,
        anchor: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.in_norm(h)
        with torch.autocast(h.device.type, enabled=False):
            router_logits = self.router(router_feats.float())
            probs_fp32 = torch.softmax(router_logits, dim=-1)
        probs = probs_fp32.to(z.dtype)

        uv = torch.einsum("bnd,edk->bnek", z, self.w12.to(z.dtype)) + self.b12.to(z.dtype)
        u, v = uv.chunk(2, dim=-1)
        hid = self.drop(F.silu(u) * v)
        expert_scores = (
            torch.einsum("bnek,ek->bne", hid, self.w_out.to(z.dtype))
            + self.b_out.to(z.dtype)
        )
        raw_moe = (probs * expert_scores).sum(dim=-1)
        moe_out = 4.0 * torch.tanh(raw_moe.float() / 4.0)
        delta = (self.alpha.float() * moe_out).masked_fill(~mask, 0.0)
        a_scale = self.effective_anchor_scale()
        logits = (a_scale * anchor.float()).masked_fill(~mask, 0.0) + delta
        return logits, probs_fp32


class S20LoopedMHCMoERanker(nn.Module):
    """Full S20 neural listwise reranker combining mHC + Looped Depth + Regime MoE."""

    def __init__(
        self,
        in_dim: int,
        d_model: int = 192,
        n_heads: int = 6,
        n_blocks: int = 2,
        n_loops: int = 3,
        n_streams: int = 4,
        n_experts: int = 4,
        dropout: float = 0.22,
        sinkhorn_iters: int = SINKHORN_ITERS,
        learnable_anchor_scale: bool = True,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_blocks = n_blocks
        self.n_loops = n_loops
        self.n_streams = n_streams
        self.n_experts = n_experts

        # Input projection x -> x_in
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            RMSNorm(d_model),
        )
        self.stream_init = nn.Parameter(torch.randn(1, 1, n_streams, d_model) * 0.01)

        # Ouro/Huginn recurrent loop-step embeddings + gated input injection
        self.loop_embed = nn.Embedding(n_loops, d_model)
        nn.init.normal_(self.loop_embed.weight, mean=0.0, std=0.15)
        self.loop_gate = nn.Linear(3 * d_model, d_model)
        nn.init.normal_(self.loop_gate.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.loop_gate.bias)
        self.loop_in_norm = RMSNorm(d_model)

        # L unique mHC Set-Transformer blocks shared across all R loops
        self.blocks = nn.ModuleList(
            [
                MHCSetTransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    n_streams=n_streams,
                    dropout=dropout,
                    sinkhorn_iters=sinkhorn_iters,
                )
                for _ in range(n_blocks)
            ]
        )

        # Stream readout weights & shared Regime-Conditioned MoE Scoring Head
        self.stream_readout = nn.Parameter(torch.zeros(n_streams))
        self.out_norm = RMSNorm(d_model)
        self.moe_head = RegimeMoEScoringHead(
            d_model=d_model,
            n_experts=n_experts,
            n_router_feats=len(ROUTER_FEATURE_NAMES),
            dropout=dropout,
            learnable_anchor_scale=learnable_anchor_scale,
        )

    @staticmethod
    def build_pair_features(
        cat: torch.Tensor,
        anchor: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Build 2-channel feed-level pairwise attention features: [same_category, tanh((a_i-a_j)/2)]."""
        seq_len = cat.shape[1]
        eye = torch.eye(seq_len, device=cat.device, dtype=torch.bool).unsqueeze(0)
        same_cat = ((cat[:, :, None] == cat[:, None, :]) & (cat[:, :, None] > 0) & ~eye).float()
        a_safe = anchor.float().masked_fill(~mask, 0.0)
        anchor_diff = torch.tanh((a_safe[:, :, None] - a_safe[:, None, :]) * 0.5)
        legal = mask[:, :, None] & mask[:, None, :]
        pair = torch.stack((same_cat, anchor_diff), dim=-1)
        return pair.masked_fill(~legal.unsqueeze(-1), 0.0)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        return_diagnostics: bool = False,
    ) -> dict[str, object]:
        x = batch["x"]
        anchor = batch["anchor"]
        cat = batch["cat"]
        router_feats = batch["router_feats"]
        mask = batch["mask"]

        bsz, seq_len, _ = x.shape
        x_in = self.in_proj(x).masked_fill(~mask[:, :, None], 0.0)
        x_streams = (x_in.unsqueeze(2) + self.stream_init.to(x_in.dtype)).masked_fill(
            ~mask[:, :, None, None], 0.0
        )
        pair_feats = self.build_pair_features(cat, anchor, mask).to(x_in.dtype)

        loop_logits: list[torch.Tensor] = []
        loop_probs: list[torch.Tensor] = []
        h_res_list: list[torch.Tensor] | None = [] if return_diagnostics else None

        readout_w = torch.softmax(self.stream_readout.float(), dim=0)

        for r in range(self.n_loops):
            step_e = self.loop_embed.weight[r].to(x_in.dtype).view(1, 1, self.d_model)
            h_cur = x_streams.mean(dim=2)
            gate_in = torch.cat((h_cur, x_in, step_e.expand(bsz, seq_len, self.d_model)), dim=-1)
            gate = torch.sigmoid(self.loop_gate(gate_in))
            inject = self.loop_in_norm(x_in + step_e)
            x_streams = (x_streams + (gate * inject).unsqueeze(2)).masked_fill(
                ~mask[:, :, None, None], 0.0
            )

            for block in self.blocks:
                x_streams = block(x_streams, pair_feats, mask, collect_h_res=h_res_list)

            h_r = self.out_norm(
                torch.einsum("s,bnsd->bnd", readout_w.to(x_streams.dtype), x_streams)
            ).masked_fill(~mask[:, :, None], 0.0)
            logits_r, probs_r = self.moe_head(h_r, router_feats, anchor, mask)
            loop_logits.append(logits_r)
            loop_probs.append(probs_r)

        out: dict[str, object] = {
            "logits": loop_logits[-1],
            "loop_logits": loop_logits,
            "loop_probs": loop_probs,
        }
        if return_diagnostics:
            out["h_res"] = h_res_list
        return out


# ---------------------------------------------------------------------------
# 2. Vectorized ListNet KL + LambdaNDCG@10 Pairwise Loss & Deep Supervision
# ---------------------------------------------------------------------------


def listnet_kl_softmax_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    idcg_weight: bool = False,
    feed_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """FP32 ListNet KL(q || softmax(s)) over variable-length feeds; safe for 0/all clicks.

    When idcg_weight=True, multiplies each feed's KL loss by K / IDCG(K) before averaging so the
    Bayes-optimal softmax target matches Expected-NDCG q_i = E[Y_i / IDCG(K) | X].
    """
    with torch.autocast(logits.device.type, enabled=False):
        s = logits.float()
        y = (target.float() > 0.0).float() * mask.float()
        pos_cnt = y.sum(dim=1)
        len_cnt = mask.float().sum(dim=1)
        active = (pos_cnt > 0.0) & (pos_cnt < len_cnt)
        if not active.any():
            return (s * 0.0).sum()

        sa = s[active]
        ma = mask[active]
        ya = y[active]
        ka = pos_cnt[active]
        qa = ya / ka.unsqueeze(1)

        log_p = torch.log_softmax(sa.masked_fill(~ma, -torch.inf), dim=1)
        log_p = log_p.masked_fill(~ma, 0.0)
        log_q = torch.where(qa > 0.0, torch.log(qa.clamp_min(1e-12)), torch.zeros_like(qa))
        per_feed = (qa * (log_q - log_p)).sum(dim=1)
        if idcg_weight:
            k_int = ka.long().clamp_min(1)
            max_k = int(k_int.max().item())
            disc = 1.0 / torch.log2(torch.arange(2, max_k + 2, device=sa.device, dtype=torch.float32))
            idcg_lut = torch.cumsum(disc, dim=0)
            per_feed = per_feed * (ka / idcg_lut[k_int - 1])
        if feed_weight is not None:
            wf = feed_weight[active].float()
            return (per_feed * wf).sum() / wf.sum().clamp_min(1e-8)
        return per_feed.mean()


def lambda_ndcg_top10_pairwise_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    top_k: int = 300,
    *,
    feed_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """FP32 vectorized Full-LambdaNDCG@top_k pairwise loss normalized by sum(delta_ndcg).

    Dividing by delta_ndcg.masked_fill(~pair, 0.0).sum(dim=(1, 2)) makes gradient scale
    length-invariant across M=5..300 feeds (exact S24 normalization formula).
    """
    with torch.autocast(logits.device.type, enabled=False):
        s = logits.float()
        click = (target > 0) & mask
        rest = (target <= 0) & mask
        pos_cnt = click.sum(dim=1)
        active = (pos_cnt >= 1) & rest.any(dim=1)
        if not active.any():
            return (s * 0.0).sum()

        sa = s[active]
        ca = click[active]
        ra = rest[active]
        cnt = pos_cnt[active]
        valid = ca | ra
        seq_len = sa.shape[1]

        # Current descending rank of each item (padded candidates forced to the end).
        perm = sa.detach().masked_fill(~valid, -torch.inf).argsort(dim=1, descending=True, stable=True)
        ranks = torch.arange(seq_len, device=sa.device)
        order = torch.empty_like(perm)
        order.scatter_(1, perm, ranks.unsqueeze(0).expand_as(order))

        # Truncated Top-K DCG discounts: 1/log2(r+2) for r < top_k, 0 for r >= top_k.
        disc = torch.where(
            ranks < top_k,
            1.0 / torch.log2(ranks.float() + 2.0),
            torch.zeros(seq_len, device=sa.device, dtype=torch.float32),
        )
        k_eff = cnt.clamp(max=min(top_k, seq_len))
        idcg = disc.cumsum(0)[k_eff - 1].clamp_min(1e-8)

        d = disc[order]  # (Ba, N)
        pair = ca[:, :, None] & ra[:, None, :]
        delta_ndcg = (d[:, :, None] - d[:, None, :]).abs() / idcg[:, None, None]

        # Zero padded positions before computing margin so inf - inf = NaN cannot occur.
        s_safe = sa.masked_fill(~valid, 0.0)
        margin = s_safe[:, :, None] - s_safe[:, None, :]
        pair_weights = delta_ndcg.masked_fill(~pair, 0.0)
        pair_loss = (F.softplus(-margin) * pair_weights).masked_fill(~pair, 0.0)
        per_feed = pair_loss.sum(dim=(1, 2)) / pair_weights.sum(dim=(1, 2)).clamp_min(1e-8)
        if feed_weight is not None:
            wf = feed_weight[active].float()
            return (per_feed * wf).sum() / wf.sum().clamp_min(1e-8)
        return per_feed.mean()


def moe_load_balance_loss(probs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Gentle Switch-style load balancing penalty >= 0 across active tokens."""
    with torch.autocast(probs.device.type, enabled=False):
        if not mask.any():
            return (probs.float() * 0.0).sum()
        mean_p = probs.float()[mask].mean(dim=0)
        n_exp = mean_p.shape[0]
        return (float(n_exp) * (mean_p * mean_p).sum() - 1.0).clamp_min(0.0)


def compute_s20_loss(
    out: dict[str, object],
    target: torch.Tensor,
    mask: torch.Tensor,
    loop_weights: tuple[float, ...],
    moe_aux_weight: float = MOE_AUX_WEIGHT,
    listnet_idcg_weight: bool = False,
    feed_weight: torch.Tensor | None = None,
    lambda_top_k: int = 300,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combined deep-supervised loss: 0.5 * ListNet_KL + 0.5 * FullLambdaNDCG@lambda_top_k + MoE aux."""
    loop_logits: list[torch.Tensor] = out["loop_logits"]  # type: ignore[assignment]
    loop_probs: list[torch.Tensor] = out["loop_probs"]    # type: ignore[assignment]
    require(len(loop_logits) == len(loop_weights), "loop_logits and loop_weights length mismatch")

    total_w = float(sum(loop_weights))
    rank_loss = loop_logits[-1].new_zeros(())
    aux_loss = loop_logits[-1].new_zeros(())
    last_kl = 0.0
    last_lam = 0.0

    for w, logits_r, probs_r in zip(loop_weights, loop_logits, loop_probs, strict=True):
        kl_r = listnet_kl_softmax_loss(logits_r, target, mask, idcg_weight=listnet_idcg_weight, feed_weight=feed_weight)
        lam_r = lambda_ndcg_top10_pairwise_loss(
            logits_r, target, mask, top_k=int(lambda_top_k), feed_weight=feed_weight
        )
        rank_loss = rank_loss + (w / total_w) * (0.5 * kl_r + 0.5 * lam_r)
        aux_loss = aux_loss + (1.0 / len(loop_weights)) * moe_load_balance_loss(probs_r, mask)
        last_kl = float(kl_r.detach())
        last_lam = float(lam_r.detach())

    total = rank_loss + moe_aux_weight * aux_loss
    return total, {
        "total": float(total.detach()),
        "rank": float(rank_loss.detach()),
        "listnet_kl": last_kl,
        "lambda_ndcg10": last_lam,
        "moe_aux": float(aux_loss.detach()),
    }


# ---------------------------------------------------------------------------
# 3. Fit-Only Robust Standardization & Router Standardization
# ---------------------------------------------------------------------------


@dataclass
class RobustScaler:
    median: np.ndarray
    scale: np.ndarray
    clip: float = 6.0

    @classmethod
    def fit(cls, x_fit: np.ndarray, clip: float = 6.0, chunk_cols: int = 32) -> "RobustScaler":
        """Fit robust median + IQR/1.3489795 (fallback std) strictly on fit-fold rows."""
        n_rows, n_cols = x_fit.shape
        require(n_rows > 0 and n_cols > 0, "cannot fit RobustScaler on empty matrix")
        med = np.zeros(n_cols, dtype=np.float32)
        scale = np.ones(n_cols, dtype=np.float32)

        for c0 in range(0, n_cols, chunk_cols):
            c1 = min(c0 + chunk_cols, n_cols)
            block = x_fit[:, c0:c1]
            for offset in range(c1 - c0):
                col = block[:, offset]
                finite = np.isfinite(col)
                if not finite.any():
                    continue
                v = col[finite].astype(np.float64, copy=False)
                q25, m, q75 = np.quantile(v, (0.25, 0.50, 0.75))
                iqr_s = (q75 - q25) / 1.3489795
                if iqr_s > 1e-4:
                    s = iqr_s
                else:
                    std_s = float(np.std(v))
                    s = std_s if std_s > 1e-6 else 1.0
                med[c0 + offset] = np.float32(m)
                scale[c0 + offset] = np.float32(s)
        return cls(med, scale, clip)

    def transform(self, x: np.ndarray, *, inplace: bool = False) -> np.ndarray:
        """Apply (x - median) / scale, zero-fill NaN/Inf, clip to [-clip, clip]."""
        out = x if (inplace and x.dtype == np.float32 and x.flags.writeable) else np.array(x, dtype=np.float32, copy=True)
        for r0 in range(0, len(out), 65536):
            sl = out[r0 : r0 + 65536]
            sl -= self.median
            sl /= self.scale
            bad = ~np.isfinite(sl)
            if bad.any():
                sl[bad] = 0.0
            np.clip(sl, -self.clip, self.clip, out=sl)
        return out


@dataclass
class MeanStdScaler:
    mean: np.ndarray
    std: np.ndarray
    clip: float = 6.0

    @classmethod
    def fit(cls, x_fit: np.ndarray, clip: float = 6.0) -> "MeanStdScaler":
        """Fit mean/std strictly on fit-fold rows (for 6D MoE router inputs)."""
        xf = np.where(np.isfinite(x_fit), x_fit.astype(np.float64), np.nan)
        mean = np.nanmean(xf, axis=0)
        std = np.nanstd(xf, axis=0)
        mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
        std = np.where(np.isfinite(std) & (std > 1e-5), std, 1.0).astype(np.float32)
        return cls(mean, std, clip)

    def transform(self, x: np.ndarray) -> np.ndarray:
        out = (np.asarray(x, dtype=np.float32) - self.mean) / self.std
        out = np.where(np.isfinite(out), out, 0.0)
        return np.clip(out, -self.clip, self.clip).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# 4. Data Loading Helpers (Reusing s19_gpu_stage2 & s19_listwise_reranker)
# ---------------------------------------------------------------------------


def parse_extra_panel_spec(spec: str) -> tuple[str | None, str]:
    """Accept either NAME=PATH[#c1,c2] or PATH[#c1,c2]."""
    head, sep, cols = spec.partition("#")
    if "=" in head:
        name, _, raw_path = head.partition("=")
        if name and raw_path and "/" not in name and "\\" not in name:
            return name.strip(), f"{raw_path.strip()}#{cols}" if sep else raw_path.strip()
    return None, spec.strip()


def inspect_panel_columns(selector: str) -> list[str]:
    """Read column names for a verified panel selector in exact s19l.panels order."""
    raw_path, marker, selected = selector.partition("#")
    path = Path(raw_path)
    explicit = selected.split(",") if marker else None
    if path.is_file() and path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as pack:
            labels = [str(x) for x in pack["columns"]]
        return explicit if explicit is not None else labels
    if path.is_file():
        cols = pl.scan_parquet(path).collect_schema().names()
        return explicit if explicit is not None else [c for c in cols if c not in ("feed_id", "item_id", "is_test")]
    cols = pl.scan_parquet(path / "val.parquet").collect_schema().names()
    return explicit if explicit is not None else [c for c in cols if c not in ("feed_id", "item_id")]


def load_extra_panels_with_names(
    extra_specs: list[str],
    lou_hist_panel: Path | None,
    layouts: dict,
    *,
    extra_panel_npzs: str | list[str] | None = None,
    drop_extra_cols: str | list[str] | None = None,
) -> tuple[dict[str, np.ndarray], dict, list[str]]:
    """Load optional extra panels via s19_listwise_reranker + arbitrary aligned NPZ panels."""
    regular_selectors: list[str] = []
    lou_subset_selectors: list[str] = []
    lou_path = lou_hist_panel

    for raw_spec in extra_specs:
        _, selector = parse_extra_panel_spec(raw_spec)
        path_part, has_hash, _ = selector.partition("#")
        if Path(path_part).name == "lou_split_hist_features.npz":
            if not has_hash and lou_path is None:
                lou_path = Path(path_part)
            elif has_hash:
                lou_subset_selectors.append(selector)
            else:
                require(
                    Path(path_part).resolve() == lou_path.resolve(),
                    "conflicting lou_split_hist_features.npz paths supplied",
                )
        else:
            regular_selectors.append(selector)

    extras, receipts, _ = s19l.load_entry_panels(regular_selectors, lou_path, layouts)
    col_names: list[str] = []
    for sel in regular_selectors:
        col_names.extend(inspect_panel_columns(sel))
    if lou_path is not None:
        col_names.extend(inspect_panel_columns(str(lou_path)))

    if lou_subset_selectors:
        sub_extra, sub_receipts = s19l.panels(lou_subset_selectors, layouts)
        for split in layouts:
            extras[split] = np.column_stack((extras[split], sub_extra[split])).astype(np.float32)
        receipts.update(sub_receipts)
        for sel in lou_subset_selectors:
            col_names.extend(inspect_panel_columns(sel))

    if extra_panel_npzs:
        extras, receipts, col_names = mutant_utils.load_extra_panel_npzs(
            extra_panel_npzs,
            layouts,
            existing_extras=extras,
            existing_col_names=col_names,
            existing_receipts=receipts,
            drop_cols=drop_extra_cols,
        )

    for split in layouts:
        require(
            extras[split].shape[1] == len(col_names),
            f"extra panel column name count mismatch on {split}: {extras[split].shape[1]} vs {len(col_names)}",
        )
    return extras, receipts, col_names


def extract_has_lou2(
    extras: dict[str, np.ndarray],
    col_names: list[str],
    layouts: dict,
) -> tuple[dict[str, np.ndarray], str]:
    """Locate binary has_lou2 indicator for the Regime-Conditioned MoE router."""
    lower_map = {c.lower(): idx for idx, c in enumerate(col_names)}

    for candidate in ("lou2_has_any", "has_lou2", "lou2_has_t1s1", "has_lou_hist"):
        if candidate in lower_map:
            idx = lower_map[candidate]
            out = {
                s: np.where(np.isfinite(extras[s][:, idx]), extras[s][:, idx], 0.0).astype(np.float32)
                for s in layouts
            }
            return out, col_names[idx]

    for idx, c in enumerate(col_names):
        cl = c.lower()
        if "lou2" in cl and "has" in cl:
            out = {
                s: np.where(np.isfinite(extras[s][:, idx]), extras[s][:, idx], 0.0).astype(np.float32)
                for s in layouts
            }
            return out, col_names[idx]

    for idx, c in enumerate(col_names):
        if c.lower().startswith("lou2_"):
            out = {
                s: (np.where(np.isfinite(extras[s][:, idx]), extras[s][:, idx], 0.0) > 0.0).astype(np.float32)
                for s in layouts
            }
            return out, f"nonzero({c})"

    return {s: np.zeros(len(lo.feed), dtype=np.float32) for s, lo in layouts.items()}, "zeros_no_lou_panel"


def build_router_features(
    cand: s19l.Candidates,
    anchor: np.ndarray,
    has_lou2: np.ndarray,
) -> np.ndarray:
    """Build exact 6D regime routing tensor per candidate row:
    [log1p(feed_len), log1p(hist_len_proxy), anchor_z, anchor_rank_pct, rc_is_top1_in_cat, has_lou2].
    """
    lo = cand.layout
    log_feed_len = np.repeat(np.log1p(lo.length.astype(np.float32)), lo.length)
    log_hist_len = np.repeat(np.log1p(cand.history.astype(np.float32)), lo.length)
    anchor_rank_pct, _ = s19l.per_score(anchor, cand.cat, lo.left, lo.length)
    rc_out, _ = s19g._rc_cat_and_top40(anchor, cand.cat, lo.left, lo.length)
    rc_is_top1_in_cat = rc_out[:, 4]

    router = np.column_stack(
        (
            log_feed_len,
            log_hist_len,
            anchor.astype(np.float32, copy=False),
            anchor_rank_pct.astype(np.float32, copy=False),
            rc_is_top1_in_cat.astype(np.float32, copy=False),
            has_lou2.astype(np.float32, copy=False),
        )
    ).astype(np.float32)
    require(router.shape == (len(lo.feed), 6) and np.isfinite(router).all(), "nonfinite MoE router features")
    return router


@dataclass
class SplitStore:
    """Indexed container for fast feed batching of a subset (fit/watch/held/test)."""

    x: np.ndarray
    anchor: np.ndarray
    cat: np.ndarray
    router: np.ndarray
    y: np.ndarray | None
    left: np.ndarray
    length: np.ndarray
    feed_weight: np.ndarray | None = None

    def make_batch(self, local_ids: np.ndarray, device: torch.device) -> tuple[dict[str, torch.Tensor], np.ndarray]:
        lens = self.length[local_ids]
        max_len = int(lens.max())
        mask = np.arange(max_len)[None, :] < lens[:, None]
        rows = self.left[local_ids, None] + np.arange(max_len)
        rows[~mask] = 0

        x_b = self.x[rows]
        a_b = self.anchor[rows]
        c_b = self.cat[rows]
        r_b = self.router[rows]

        # Zero padding explicitly on host before transfer.
        if not mask.all():
            x_b = x_b.copy()
            a_b = a_b.copy()
            c_b = c_b.copy()
            r_b = r_b.copy()
            x_b[~mask] = 0.0
            a_b[~mask] = 0.0
            c_b[~mask] = 0
            r_b[~mask] = 0.0

        tensors = {
            "x": torch.as_tensor(x_b, device=device),
            "anchor": torch.as_tensor(a_b, device=device),
            "cat": torch.as_tensor(c_b, device=device),
            "router_feats": torch.as_tensor(r_b, device=device),
            "mask": torch.as_tensor(mask, device=device),
        }
        if self.y is not None:
            y_b = self.y[rows]
            if not mask.all():
                y_b = y_b.copy()
                y_b[~mask] = 0
            tensors["target"] = torch.as_tensor(y_b, device=device)
        if self.feed_weight is not None:
            tensors["feed_weight"] = torch.as_tensor(self.feed_weight[local_ids], device=device)
        return tensors, rows


def build_split_store(
    matrix: s19g.Matrix,
    cand: s19l.Candidates,
    router_raw: np.ndarray,
    feed_ids: np.ndarray,
    scaler: RobustScaler,
    router_scaler: MeanStdScaler,
    *,
    x_override: np.ndarray | None = None,
    include_y: bool = False,
    feed_weight: np.ndarray | None = None,
) -> SplitStore:
    """Materialize normalized SplitStore for a given set of feed indices."""
    lo = matrix.lo
    rows = s19g.feed_rows(lo, feed_ids)
    lengths = lo.length[feed_ids]
    left = np.r_[0, np.cumsum(lengths)[:-1]]
    if x_override is not None:
        x_norm = scaler.transform(x_override, inplace=True)
    else:
        x_norm = scaler.transform(matrix.x[rows], inplace=True)
    r_norm = router_scaler.transform(router_raw[rows])
    y_arr = lo.y[rows] if (include_y and lo.y is not None) else None
    return SplitStore(
        x=x_norm,
        anchor=matrix.anchor[rows].astype(np.float32, copy=False),
        cat=cand.cat[rows].astype(np.int32, copy=False),
        router=r_norm,
        y=y_arr,
        left=left,
        length=lengths,
        feed_weight=feed_weight,
    )


# ---------------------------------------------------------------------------
# 5. EMA, Training, Watch Evaluation, and Streaming Macro-Chunk Inference
# ---------------------------------------------------------------------------


class ModelEMA:
    """Exponential Moving Average (FP32 shadow weights) with warmup ramp."""

    def __init__(self, model: nn.Module, decay: float = EMA_DECAY_DEFAULT):
        self.decay = float(decay)
        self.updates = 0
        self.shadow = {k: v.detach().float().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v.detach())

    def cpu_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.shadow.items()}


def apply_state_to_model(model: nn.Module, state: dict[str, torch.Tensor], device: torch.device) -> None:
    cur = model.state_dict()
    target = {k: state[k].to(device=device, dtype=p.dtype) for k, p in cur.items()}
    model.load_state_dict(target, strict=True)


def make_param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or name.endswith(".bias") or "norm" in name or "embed" in name or "stream_init" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def cosine_warmup_lambda(step: int, warmup_steps: int, total_steps: int, min_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return min_ratio + (1.0 - min_ratio) * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def _amp_context(device: torch.device):
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if s19g.native_cuda_bf16(device) else torch.float16
        return torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=True), (amp_dtype == torch.float16)
    return torch.autocast(device_type="cpu", enabled=False), False


@torch.inference_mode()
def predict_store_all_loops(
    model: S20LoopedMHCMoERanker,
    store: SplitStore,
    device: torch.device,
    batch_feeds: int,
    pair_budget: int,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Predict all R loops on a materialized SplitStore; returns (list_of_R_scores, mean_expert_probs)."""
    model.eval()
    n_rows = len(store.anchor)
    n_loops = model.n_loops
    preds = [np.full(n_rows, np.nan, dtype=np.float32) for _ in range(n_loops)]
    expert_sum = np.zeros(model.n_experts, dtype=np.float64)
    active_tokens = 0

    local_ids = np.arange(len(store.length), dtype=np.int64)
    batches = s19l.groups(store.length, local_ids, batch_feeds, pair_budget, rng=None)
    for ids in batches:
        batch, rows = store.make_batch(ids, device)
        mask_np = batch["mask"].cpu().numpy()
        ctx, _ = _amp_context(device)
        with ctx:
            out = model(batch)
        loop_logits: list[torch.Tensor] = out["loop_logits"]  # type: ignore[assignment]
        for r, lg in enumerate(loop_logits):
            arr = lg.float().cpu().numpy()
            preds[r][rows[mask_np]] = arr[mask_np]
        probs_last = out["loop_probs"][-1][batch["mask"]].float().cpu().numpy()  # type: ignore[index]
        expert_sum += probs_last.sum(axis=0, dtype=np.float64)
        active_tokens += len(probs_last)

    for r, arr in enumerate(preds):
        require(np.isfinite(arr).all(), f"nonfinite predictions in loop {r + 1}")
    expert_mean = (expert_sum / max(active_tokens, 1)).astype(np.float64)
    return preds, expert_mean


@torch.inference_mode()
def predict_streaming_chunks(
    models_and_states: list[tuple[S20LoopedMHCMoERanker, dict[str, torch.Tensor]]],
    matrix: s19g.Matrix,
    cand: s19l.Candidates,
    router_raw: np.ndarray,
    feed_ids: np.ndarray,
    scaler: RobustScaler,
    router_scaler: MeanStdScaler,
    device: torch.device,
    batch_feeds: int,
    pair_budget: int,
    *,
    chunk_feeds: int = 1024,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Stream macro-chunks of feeds (1024 feeds/chunk) to avoid RAM spikes & memmap thrashing.

    Averages feed-z standardized predictions across all seeds in models_and_states.
    """
    require(len(models_and_states) > 0, "empty model checkpoint list")
    lo = matrix.lo
    n_loops = models_and_states[0][0].n_loops
    n_experts = models_and_states[0][0].n_experts
    total_rows = int(lo.length[feed_ids].sum())
    acc_loops = [np.zeros(total_rows, dtype=np.float64) for _ in range(n_loops)]
    expert_acc = np.zeros(n_experts, dtype=np.float64)

    row_cursor = 0
    for c0 in range(0, len(feed_ids), chunk_feeds):
        sub_feeds = feed_ids[c0 : c0 + chunk_feeds]
        store = build_split_store(
            matrix, cand, router_raw, sub_feeds, scaler, router_scaler, include_y=False
        )
        chunk_rows = len(store.anchor)
        sl = slice(row_cursor, row_cursor + chunk_rows)
        for model, state in models_and_states:
            apply_state_to_model(model, state, device)
            loop_preds, exp_mean = predict_store_all_loops(
                model, store, device, batch_feeds, pair_budget
            )
            for r in range(n_loops):
                z_pred = feed_z(loop_preds[r], store.left, store.length)
                acc_loops[r][sl] += z_pred.astype(np.float64)
            expert_acc += exp_mean * chunk_rows
        row_cursor += chunk_rows
        del store

    require(row_cursor == total_rows, "streaming prediction cursor mismatch")
    n_seeds = float(len(models_and_states))
    avg_loops = [(a / n_seeds).astype(np.float32) for a in acc_loops]
    avg_expert = expert_acc / max(total_rows * n_seeds, 1.0)
    return avg_loops, avg_expert


def evaluate_watch_ndcg(
    model: S20LoopedMHCMoERanker,
    watch_store: SplitStore,
    device: torch.device,
    batch_feeds: int,
    pair_budget: int,
) -> list[float]:
    """Compute per-loop NDCG on watch SplitStore."""
    require(watch_store.y is not None, "watch store requires targets")
    loop_preds, _ = predict_store_all_loops(model, watch_store, device, batch_feeds, pair_budget)
    ndcgs = []
    for pred in loop_preds:
        vals = compute_ndcg_per_feed(pred, watch_store.y, watch_store.left, watch_store.length)
        require(np.isfinite(vals).any(), "watch set has no clickable feeds")
        ndcgs.append(float(np.nanmean(vals)))
    return ndcgs


def train_one_seed(
    fit_store: SplitStore,
    watch_store: SplitStore,
    cfg: argparse.Namespace,
    device: torch.device,
    seed: int,
    fold_idx: int,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Train one S20 model seed with AdamW + cosine warmup + EMA(0.985) and watch ES."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    n_heads = resolve_heads(cfg.d_model, cfg.heads)
    learn_anc = bool(getattr(cfg, "learnable_anchor_scale", True))
    lam_topk = int(getattr(cfg, "lambda_top_k", 300))
    model = S20LoopedMHCMoERanker(
        in_dim=fit_store.x.shape[1],
        d_model=cfg.d_model,
        n_heads=n_heads,
        n_blocks=cfg.blocks,
        n_loops=cfg.loops,
        n_streams=cfg.streams,
        n_experts=cfg.experts,
        dropout=cfg.dropout,
        sinkhorn_iters=SINKHORN_ITERS,
        learnable_anchor_scale=learn_anc,
    ).to(device)

    param_groups = make_param_groups(model, cfg.weight_decay)
    opt = torch.optim.AdamW(param_groups, lr=cfg.lr, betas=(0.9, 0.99))
    ema = ModelEMA(model, decay=cfg.ema_decay)
    eval_model = S20LoopedMHCMoERanker(
        in_dim=fit_store.x.shape[1],
        d_model=cfg.d_model,
        n_heads=n_heads,
        n_blocks=cfg.blocks,
        n_loops=cfg.loops,
        n_streams=cfg.streams,
        n_experts=cfg.experts,
        dropout=cfg.dropout,
        sinkhorn_iters=SINKHORN_ITERS,
        learnable_anchor_scale=learn_anc,
    ).to(device)

    local_fit_ids = np.arange(len(fit_store.length), dtype=np.int64)
    sample_batches = s19l.groups(fit_store.length, local_fit_ids, cfg.batch_feeds, cfg.pair_budget, rng=None)
    est_steps_per_epoch = max(1, len(sample_batches))
    total_steps = max(1, cfg.epochs * est_steps_per_epoch)
    warmup_steps = max(1, int(round(0.10 * total_steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda=lambda st: cosine_warmup_lambda(st, warmup_steps, total_steps)
    )

    loop_w = loop_supervision_weights(cfg.loops)
    _, use_fp16_scaler = _amp_context(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler) if device.type == "cuda" else None

    best_ndcg = -np.inf
    best_epoch = 0
    best_loop_ndcgs: list[float] = []
    best_state: dict[str, torch.Tensor] | None = None
    stalls = 0
    optimizer_steps = 0
    epoch_trace: list[dict] = []

    for epoch in range(1, cfg.epochs + 1):
        t_ep = time.monotonic()
        model.train()
        batches = s19l.groups(fit_store.length, local_fit_ids, cfg.batch_feeds, cfg.pair_budget, rng=rng)
        loss_sum = 0.0
        kl_sum = 0.0
        lam_sum = 0.0
        n_batches = 0

        for ids in batches:
            batch, _ = fit_store.make_batch(ids, device)
            opt.zero_grad(set_to_none=True)
            ctx, _ = _amp_context(device)
            with ctx:
                out = model(batch)
                loss, parts = compute_s20_loss(
                    out, batch["target"], batch["mask"], loop_w,
                    listnet_idcg_weight=bool(getattr(cfg, "listnet_idcg_weight", False)),
                    feed_weight=batch.get("feed_weight"),
                    lambda_top_k=lam_topk,
                )

            if scaler is not None and use_fp16_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            sched.step()
            ema.update(model)
            optimizer_steps += 1
            loss_sum += parts["total"]
            kl_sum += parts["listnet_kl"]
            lam_sum += parts["lambda_ndcg10"]
            n_batches += 1

        # Evaluate EMA shadow weights on user-disjoint watch feeds.
        apply_state_to_model(eval_model, ema.shadow, device)
        watch_ndcgs = evaluate_watch_ndcg(eval_model, watch_store, device, cfg.batch_feeds, cfg.pair_budget)
        score = watch_ndcgs[-1]
        ep_sec = round(time.monotonic() - t_ep, 2)
        rec = {
            "epoch": epoch,
            "train_loss": round(loss_sum / max(n_batches, 1), 6),
            "listnet_kl": round(kl_sum / max(n_batches, 1), 6),
            "lambda_ndcg10": round(lam_sum / max(n_batches, 1), 6),
            "watch_loop_ndcg": [round(v, 6) for v in watch_ndcgs],
            "watch_ndcg": round(score, 6),
            "alpha": round(float(eval_model.moe_head.alpha.detach().cpu()), 5),
            "anchor_scale": round(float(eval_model.moe_head.effective_anchor_scale().detach().cpu()), 5),
            "lr": float(opt.param_groups[0]["lr"]),
            "seconds": ep_sec,
        }
        epoch_trace.append(rec)

        if score > best_ndcg + 1e-7:
            best_ndcg = score
            best_epoch = epoch
            best_loop_ndcgs = list(watch_ndcgs)
            best_state = ema.cpu_state_dict()
            stalls = 0
        else:
            stalls += 1

        if not getattr(cfg, "quiet", False):
            loops_str = " ".join(f"L{i + 1}={v:.5f}" for i, v in enumerate(watch_ndcgs))
            print(
                f"S20_EPOCH fold={fold_idx} seed={seed} ep={epoch:02d}/{cfg.epochs} "
                f"loss={rec['train_loss']:.4f} watch[{loops_str}] best={best_ndcg:.5f}@{best_epoch} "
                f"alpha={rec['alpha']:+.4f} ({ep_sec:.1f}s)",
                flush=True,
            )

        if stalls >= cfg.patience:
            break

    require(best_state is not None and best_epoch >= 1, "S20 failed to select a valid EMA checkpoint")
    info = {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_watch_ndcg": round(best_ndcg, 6),
        "best_watch_loop_ndcg": [round(v, 6) for v in best_loop_ndcgs],
        "epochs_run": len(epoch_trace),
        "optimizer_steps": optimizer_steps,
        "epoch1_train_loss": epoch_trace[0]["train_loss"],
        "trace": epoch_trace,
    }
    del model, eval_model, opt, ema
    return best_state, info


# ---------------------------------------------------------------------------
# 6. Per-Fold Fit-Only Pipeline & Full 5-Fold Orchestration
# ---------------------------------------------------------------------------


def prepare_scope_fit_artifacts(
    val_mat: s19g.Matrix,
    test_mat: s19g.Matrix,
    val_cand: s19l.Candidates,
    val_router_raw: np.ndarray,
    folds: np.ndarray,
    blocked: frozenset[int],
    cfg: argparse.Namespace,
    lgb_threads: int,
) -> dict:
    """Strictly fit-only scope preparation: disjoint split, stock selection, and robust scaling.

    NEVER reads watch, held, or test labels or feature distributions during fitting!
    """
    fit, watch, allowed, held = s19g.fold_sets(
        val_mat.lo,
        folds,
        blocked,
        latest_only=bool(cfg.latest_only),
        watch_fraction=float(cfg.watch_fraction),
    )
    require(
        not np.intersect1d(val_mat.lo.user[fit], val_mat.lo.user[watch]).size
        and not np.intersect1d(val_mat.lo.user[fit], val_mat.lo.user[held]).size
        and not np.intersect1d(val_mat.lo.user[watch], val_mat.lo.user[held]).size,
        "user overlap detected between fit, watch, and held cohorts",
    )
    if cfg.latest_only:
        require(
            bool(val_mat.lo.latest[fit].all()) and bool(val_mat.lo.latest[watch].all()),
            "--latest-only violated in fit or watch cohort",
        )

    train_sub = s19g.subset(val_mat, fit, cfg)
    val_scope, test_scope = val_mat, test_mat
    stock_select_info = None
    chosen_cols: list[int] | None = None
    select_k = int(cfg.stock_select_top or 0)
    scope_mask_bits = sum(1 << i for i in blocked)

    if select_k > 0 and isinstance(val_mat.x, s19g.StockProjection) and len(val_mat.x.columns) > select_k:
        require(
            not isinstance(test_mat.x, s19g.StockProjection) or test_mat.x.columns == val_mat.x.columns,
            "val and test StockProjection column lists disagree",
        )
        before_stock = len(val_mat.x.columns)
        own_width = val_mat.x.own.shape[1]
        sel_cfg = argparse.Namespace(
            smoke=bool(getattr(cfg, "fixture", False)),
            feed_weight_mode=getattr(cfg, "feed_weight_mode", "uniform"),
            lgbm_trunc=300,
        )
        sel_backend = argparse.Namespace(light_threads=max(1, lgb_threads))
        sel_seed = SEED_BASE + scope_mask_bits
        chosen_pos, chosen_cols, must_kept = s19g.select_stock_columns(
            train_sub,
            val_mat.x,
            select_k,
            sel_cfg,
            sel_backend,
            sel_seed,
            anchored=True,
        )
        col_mask = np.concatenate(
            (np.arange(own_width, dtype=np.intp), own_width + np.asarray(chosen_pos, dtype=np.intp))
        )
        narrow_x = np.ascontiguousarray(train_sub.x[:, col_mask])
        train_sub = s19g.Subset(narrow_x, train_sub.y, train_sub.anchor, train_sub.length, train_sub.feed_weight)
        val_scope = s19g.Matrix(
            val_mat.lo,
            s19g.StockProjection(val_mat.x.own, val_mat.x.source, chosen_cols, val_mat.x.must),
            val_mat.anchor,
            val_mat.wide,
            val_mat.unseen,
        )
        if isinstance(test_mat.x, s19g.StockProjection):
            test_scope = s19g.Matrix(
                test_mat.lo,
                s19g.StockProjection(test_mat.x.own, test_mat.x.source, chosen_cols, test_mat.x.must),
                test_mat.anchor,
                test_mat.wide,
                test_mat.unseen,
            )
        stock_select_info = {
            "stock_before": before_stock,
            "stock_after": len(chosen_cols),
            "total_before": own_width + before_stock,
            "total_after": own_width + len(chosen_cols),
            "must_kept": must_kept,
            "top_k": select_k,
            "chosen_cols": list(chosen_cols),
        }
        if not getattr(cfg, "quiet", False):
            print(f"S20_STOCK_SELECT blocked={sorted(blocked)} {before_stock} -> {len(chosen_cols)} (total={own_width + len(chosen_cols)})", flush=True)

    # Fit-only robust standardization on train_sub.x (strictly fit rows!).
    fit_rows = s19g.feed_rows(val_scope.lo, fit)
    scaler = RobustScaler.fit(train_sub.x, clip=6.0)
    router_scaler = MeanStdScaler.fit(val_router_raw[fit_rows], clip=6.0)

    fit_store = build_split_store(
        val_scope,
        val_cand,
        val_router_raw,
        fit,
        scaler,
        router_scaler,
        x_override=train_sub.x,
        include_y=True,
        feed_weight=train_sub.feed_weight,
    )
    watch_store = build_split_store(
        val_scope,
        val_cand,
        val_router_raw,
        watch,
        scaler,
        router_scaler,
        include_y=True,
    )
    return {
        "fit": fit,
        "watch": watch,
        "allowed": allowed,
        "held": held,
        "val_scope": val_scope,
        "test_scope": test_scope,
        "scaler": scaler,
        "router_scaler": router_scaler,
        "fit_store": fit_store,
        "watch_store": watch_store,
        "stock_select": stock_select_info,
    }


def prepare_fold_fit_artifacts(
    val_mat: s19g.Matrix,
    test_mat: s19g.Matrix,
    val_cand: s19l.Candidates,
    val_router_raw: np.ndarray,
    folds: np.ndarray,
    fold_idx: int,
    cfg: argparse.Namespace,
    lgb_threads: int,
) -> dict:
    return prepare_scope_fit_artifacts(
        val_mat, test_mat, val_cand, val_router_raw, folds, frozenset((fold_idx,)), cfg, lgb_threads
    )


def run_scope(
    data: dict[str, s19g.Matrix],
    candidates: dict[str, s19l.Candidates],
    routers: dict[str, np.ndarray],
    folds: np.ndarray,
    blocked: frozenset[int],
    cfg: argparse.Namespace,
    device: torch.device,
    lgb_threads: int,
) -> dict:
    """Run one user-disjoint scope (single outer fold or EX01={0,1})."""
    t0 = time.monotonic()
    prep = prepare_scope_fit_artifacts(
        data["val"],
        data["test"],
        candidates["val"],
        routers["val"],
        folds,
        blocked,
        cfg,
        lgb_threads,
    )
    fit_store = prep["fit_store"]
    watch_store = prep["watch_store"]
    scaler = prep["scaler"]
    router_scaler = prep["router_scaler"]
    val_scope = prep["val_scope"]
    test_scope = prep["test_scope"]
    held = prep["held"]
    allowed = prep["allowed"]

    # Preserve exact original seed formula for single outer folds (bit-exact default parity).
    seed_off = 1009 * next(iter(blocked)) if len(blocked) == 1 else 1009 * sum(1 << i for i in blocked)
    fold_tag = next(iter(blocked)) if len(blocked) == 1 else -1

    n_heads = resolve_heads(cfg.d_model, cfg.heads)
    seed_states: list[dict[str, torch.Tensor]] = []
    seed_infos: list[dict] = []
    for seed in cfg.seeds:
        best_state, sinfo = train_one_seed(
            fit_store,
            watch_store,
            cfg,
            device,
            seed=int(seed) + seed_off,
            fold_idx=fold_tag,
        )
        seed_states.append(best_state)
        seed_infos.append(sinfo)

    infer_model = S20LoopedMHCMoERanker(
        in_dim=fit_store.x.shape[1],
        d_model=cfg.d_model,
        n_heads=n_heads,
        n_blocks=cfg.blocks,
        n_loops=cfg.loops,
        n_streams=cfg.streams,
        n_experts=cfg.experts,
        dropout=cfg.dropout,
        sinkhorn_iters=SINKHORN_ITERS,
        learnable_anchor_scale=bool(getattr(cfg, "learnable_anchor_scale", True)),
    ).to(device)
    models_and_states = [(infer_model, st) for st in seed_states]

    held_loops, held_expert_probs = predict_streaming_chunks(
        models_and_states,
        val_scope,
        candidates["val"],
        routers["val"],
        held,
        scaler,
        router_scaler,
        device,
        cfg.batch_feeds,
        cfg.pair_budget,
        chunk_feeds=1024,
    )
    all_test_feeds = np.arange(len(test_scope.lo.left), dtype=np.int64)
    test_loops, test_expert_probs = predict_streaming_chunks(
        models_and_states,
        test_scope,
        candidates["test"],
        routers["test"],
        all_test_feeds,
        scaler,
        router_scaler,
        device,
        cfg.batch_feeds,
        cfg.pair_budget,
        chunk_feeds=1024,
    )

    held_rows = s19g.feed_rows(val_scope.lo, held)
    held_lo_left = np.r_[0, np.cumsum(val_scope.lo.length[held])[:-1]]
    held_lo_len = val_scope.lo.length[held]
    held_loop_ndcg = [
        float(np.nanmean(compute_ndcg_per_feed(arr, val_scope.lo.y[held_rows], held_lo_left, held_lo_len)))
        for arr in held_loops
    ]

    fold_sec = round(time.monotonic() - t0, 2)
    if not getattr(cfg, "quiet", False):
        lstr = " ".join(f"L{i + 1}={v:.5f}" for i, v in enumerate(held_loop_ndcg))
        print(
            f"S20_SCOPE_DONE blocked={sorted(blocked)} held_ndcg[{lstr}] "
            f"experts={[round(float(x), 3) for x in held_expert_probs]} ({fold_sec:.1f}s)",
            flush=True,
        )

    stock_sel_report = None
    if prep["stock_select"] is not None:
        stock_sel_report = {k: v for k, v in prep["stock_select"].items() if k != "chosen_cols"}

    val_label_rows = int(val_scope.lo.length[allowed].sum())
    opt_steps = sum(int(s["optimizer_steps"]) for s in seed_infos)

    result = {
        "fold": fold_tag,
        "blocked": sorted(blocked),
        "held_rows": held_rows,
        "held_loops": held_loops,
        "test_final": test_loops[-1],
        "held_expert_probs": held_expert_probs,
        "test_expert_probs": test_expert_probs,
        "scaler_median": scaler.median,
        "scaler_scale": scaler.scale,
        "router_mean": router_scaler.mean,
        "router_std": router_scaler.std,
        "chosen_stock_cols": None if prep["stock_select"] is None else prep["stock_select"]["chosen_cols"],
        "record": {
            "fold": fold_tag,
            "excluded": sorted(blocked),
            "fit_folds": sorted(FOLDS - blocked),
            "fit_feeds": int(len(prep["fit"])),
            "watch_feeds": int(len(prep["watch"])),
            "outer_refit_feeds": int(len(allowed)),
            "val_label_rows": val_label_rows,
            "held_feeds": int(len(held)),
            "test_rows": 0,
            "in_dim": int(fit_store.x.shape[1]),
            "stock_select": stock_sel_report,
            "held_loop_ndcg": [round(v, 6) for v in held_loop_ndcg],
            "held_expert_usage": [round(float(x), 4) for x in held_expert_probs],
            "test_expert_usage": [round(float(x), 4) for x in test_expert_probs],
            "optimizer_steps": opt_steps,
            "seeds": seed_infos,
            "seconds": fold_sec,
        },
    }
    del fit_store, watch_store, infer_model, seed_states
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def run_single_fold(
    data: dict[str, s19g.Matrix],
    candidates: dict[str, s19l.Candidates],
    routers: dict[str, np.ndarray],
    folds: np.ndarray,
    fold_idx: int,
    cfg: argparse.Namespace,
    device: torch.device,
    lgb_threads: int,
) -> dict:
    return run_scope(data, candidates, routers, folds, frozenset((fold_idx,)), cfg, device, lgb_threads)


def train_one_seed_fixed_epochs(
    fit_store: SplitStore,
    cfg: argparse.Namespace,
    device: torch.device,
    seed: int,
    refit_epochs: int,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Train one S20 seed on 100%-Val for fixed CV-median epochs (no watch ES, returns final EMA state)."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    n_heads = resolve_heads(cfg.d_model, cfg.heads)
    learn_anc = bool(getattr(cfg, "learnable_anchor_scale", True))
    lam_topk = int(getattr(cfg, "lambda_top_k", 300))
    model = S20LoopedMHCMoERanker(
        in_dim=fit_store.x.shape[1],
        d_model=cfg.d_model,
        n_heads=n_heads,
        n_blocks=cfg.blocks,
        n_loops=cfg.loops,
        n_streams=cfg.streams,
        n_experts=cfg.experts,
        dropout=cfg.dropout,
        sinkhorn_iters=SINKHORN_ITERS,
        learnable_anchor_scale=learn_anc,
    ).to(device)
    param_groups = make_param_groups(model, cfg.weight_decay)
    opt = torch.optim.AdamW(param_groups, lr=cfg.lr, betas=(0.9, 0.99))
    ema = ModelEMA(model, decay=cfg.ema_decay)

    local_fit_ids = np.arange(len(fit_store.length), dtype=np.int64)
    sample_batches = s19l.groups(fit_store.length, local_fit_ids, cfg.batch_feeds, cfg.pair_budget, rng=None)
    est_steps_per_epoch = max(1, len(sample_batches))
    total_steps = max(1, int(refit_epochs) * est_steps_per_epoch)
    warmup_steps = max(1, int(round(0.10 * total_steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda=lambda st: cosine_warmup_lambda(st, warmup_steps, total_steps)
    )

    loop_w = loop_supervision_weights(cfg.loops)
    _, use_fp16_scaler = _amp_context(device)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler) if device.type == "cuda" else None
    optimizer_steps = 0
    for _ep in range(1, int(refit_epochs) + 1):
        model.train()
        batches = s19l.groups(fit_store.length, local_fit_ids, cfg.batch_feeds, cfg.pair_budget, rng=rng)
        for ids in batches:
            batch, _ = fit_store.make_batch(ids, device)
            opt.zero_grad(set_to_none=True)
            ctx, _ = _amp_context(device)
            with ctx:
                out = model(batch)
                loss, _ = compute_s20_loss(
                    out, batch["target"], batch["mask"], loop_w,
                    listnet_idcg_weight=bool(getattr(cfg, "listnet_idcg_weight", False)),
                    feed_weight=batch.get("feed_weight"),
                    lambda_top_k=lam_topk,
                )
            if grad_scaler is not None and use_fp16_scaler:
                grad_scaler.scale(loss).backward()
                grad_scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                grad_scaler.step(opt)
                grad_scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            ema.update(model)
            optimizer_steps += 1
    final_state = ema.cpu_state_dict()
    del model, opt, ema
    return final_state, {"seed": seed, "epochs": int(refit_epochs), "optimizer_steps": optimizer_steps}


def run_full_refit_scope(
    data: dict[str, s19g.Matrix],
    candidates: dict[str, s19l.Candidates],
    routers: dict[str, np.ndarray],
    refit_epochs: int,
    cfg: argparse.Namespace,
    device: torch.device,
    lgb_threads: int,
) -> dict:
    """100%-Val full refit for Test prediction (strictly post-OOF)."""
    val_mat, test_mat = data["val"], data["test"]
    allowed_all = mutant_utils.full_refit_eligible_feeds(val_mat.lo, latest_only=bool(cfg.latest_only))
    d2_w = float(getattr(cfg, "fullrefit_day2_weight", mutant_utils.DEFAULT_FULLREFIT_DAY2_WEIGHT))
    train_sub = s19g.subset(val_mat, allowed_all, cfg, day2_weight=d2_w)
    val_scope, test_scope = val_mat, test_mat
    select_k = int(cfg.stock_select_top or 0)
    if select_k > 0 and isinstance(val_mat.x, s19g.StockProjection) and len(val_mat.x.columns) > select_k:
        own_width = val_mat.x.own.shape[1]
        sel_cfg = argparse.Namespace(
            smoke=bool(getattr(cfg, "fixture", False)),
            feed_weight_mode=getattr(cfg, "feed_weight_mode", "uniform"),
            lgbm_trunc=300,
        )
        sel_backend = argparse.Namespace(light_threads=max(1, lgb_threads))
        chosen_pos, chosen_cols, _ = s19g.select_stock_columns(
            train_sub, val_mat.x, select_k, sel_cfg, sel_backend, SEED_BASE + 99991, anchored=True
        )
        col_mask = np.concatenate((np.arange(own_width, dtype=np.intp), own_width + np.asarray(chosen_pos, dtype=np.intp)))
        train_sub = s19g.Subset(np.ascontiguousarray(train_sub.x[:, col_mask]), train_sub.y, train_sub.anchor, train_sub.length, train_sub.feed_weight)
        val_scope = s19g.Matrix(
            val_mat.lo, s19g.StockProjection(val_mat.x.own, val_mat.x.source, chosen_cols, val_mat.x.must),
            val_mat.anchor, val_mat.wide, val_mat.unseen,
        )
        if isinstance(test_mat.x, s19g.StockProjection):
            test_scope = s19g.Matrix(
                test_mat.lo, s19g.StockProjection(test_mat.x.own, test_mat.x.source, chosen_cols, test_mat.x.must),
                test_mat.anchor, test_mat.wide, test_mat.unseen,
            )

    fit_rows = s19g.feed_rows(val_scope.lo, allowed_all)
    scaler = RobustScaler.fit(train_sub.x, clip=6.0)
    router_scaler = MeanStdScaler.fit(routers["val"][fit_rows], clip=6.0)
    fit_store = build_split_store(
        val_scope, candidates["val"], routers["val"], allowed_all, scaler, router_scaler,
        x_override=train_sub.x, include_y=True, feed_weight=train_sub.feed_weight,
    )
    seed_states, seed_infos = [], []
    for seed in cfg.seeds:
        st, info = train_one_seed_fixed_epochs(fit_store, cfg, device, seed=int(seed) + 99991, refit_epochs=refit_epochs)
        seed_states.append(st)
        seed_infos.append(info)
    n_heads = resolve_heads(cfg.d_model, cfg.heads)
    infer_model = S20LoopedMHCMoERanker(
        in_dim=fit_store.x.shape[1], d_model=cfg.d_model, n_heads=n_heads, n_blocks=cfg.blocks,
        n_loops=cfg.loops, n_streams=cfg.streams, n_experts=cfg.experts, dropout=cfg.dropout,
        sinkhorn_iters=SINKHORN_ITERS,
        learnable_anchor_scale=bool(getattr(cfg, "learnable_anchor_scale", True)),
    ).to(device)
    all_test_feeds = np.arange(len(test_scope.lo.left), dtype=np.int64)
    test_loops, _ = predict_streaming_chunks(
        [(infer_model, st) for st in seed_states], test_scope, candidates["test"], routers["test"],
        all_test_feeds, scaler, router_scaler, device, cfg.batch_feeds, cfg.pair_budget, chunk_feeds=1024,
    )
    del fit_store, infer_model, seed_states
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "test_final": test_loops[-1],
        "fit_feeds": int(len(allowed_all)),
        "val_label_rows": int(val_scope.lo.length[allowed_all].sum()),
        "seeds": seed_infos,
        "day2_meta": mutant_utils.fullrefit_day2_meta(val_mat.lo, allowed_all, d2_w),
    }


def build_eval_masks(val_lo, test_lo, unseen: np.ndarray, *, fixture: bool = False) -> dict[str, np.ndarray]:
    """Build official evaluation masks including A_disjoint, diff92, short, long, unseen."""
    masks = val_masks(val_lo, test_lo.user, unseen, fixture=fixture)
    diff92 = val_lo.latest & (val_lo.user > 0) & np.isin(val_lo.user, test_lo.user)
    if not fixture:
        require(int(diff92.sum()) == 92 and not np.any(masks["A_disjoint"] & diff92), "fixed diff92 cohort changed")
    masks["diff92"] = diff92
    masks["unseen"] = masks["unseen_clicked"]
    return masks


def run_pipeline(
    candidates: dict[str, s19l.Candidates],
    scores: dict[str, s19l.Prediction],
    extras: dict[str, np.ndarray],
    extra_col_names: list[str],
    stock: tuple | None,
    panel_receipts: dict,
    cfg: argparse.Namespace,
    out: Path,
    folds: np.ndarray,
    device: torch.device,
    *,
    fixture: bool = False,
    scratch: Path | None = None,
    hidden_panels: dict[str, np.ndarray] | None = None,
    hidden_receipts: dict | None = None,
) -> dict:
    """Execute complete 5-fold leak-isolated S20 pipeline and export canonical artifacts."""
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    layouts = {s: c.layout for s, c in candidates.items()}
    val_lo, test_lo = layouts["val"], layouts["test"]
    check_folds(folds, val_lo.user)
    require(test_lo.y is None, "Test split must never contain labels")

    anchor_exclude = s19g.parse_anchor_exclude(cfg.anchor_exclude, scores)
    lineage = {k: v.evidence for k, v in scores.items()}
    sanitize_mode = getattr(cfg, "sanitize_mode", mutant_utils.DEFAULT_SANITIZE_MODE)
    add_dwc = bool(getattr(cfg, "add_donor_within_cat", True))

    with threadpool_limits(limits=1, user_api="blas"):
        data, widths = s19g.assemble(
            candidates,
            scores,
            extras,
            stock,
            scratch or out,
            val_cap=cfg.val_stock_columns,
            pl_cap=0,
            anchor_exclude=anchor_exclude,
            rich_competition=bool(cfg.rich_competition),
            hidden_panels=hidden_panels,
            donor_conf_feats=bool(getattr(cfg, "donor_conf_feats", False)),
            extra_col_names=extra_col_names,
            sanitize_mode=sanitize_mode,
            add_donor_within_cat=add_dwc,
            extra_drop_cols=getattr(cfg, "drop_extra_cols", None),
        )
    san_report = widths["val"].get("sanitization")

    has_lou2, has_lou2_source = extract_has_lou2(extras, extra_col_names, layouts)
    routers = {
        s: build_router_features(candidates[s], data[s].anchor, has_lou2[s])
        for s in layouts
    }

    oof_loops = [np.full(len(val_lo.feed), np.nan, dtype=np.float32) for _ in range(cfg.loops)]
    test_sum = np.zeros(len(test_lo.feed), dtype=np.float64)
    fold_records: list[dict] = []
    held_exp_acc = np.zeros(cfg.experts, dtype=np.float64)
    test_exp_acc = np.zeros(cfg.experts, dtype=np.float64)
    total_opt_steps = 0

    lgb_threads = max(1, min(4 if device.type == "cpu" else 12, int(cfg.threads)))

    for fold_idx in sorted(FOLDS):
        res = run_single_fold(data, candidates, routers, folds, fold_idx, cfg, device, lgb_threads)
        rows = res["held_rows"]
        for r in range(cfg.loops):
            oof_loops[r][rows] = res["held_loops"][r]
        test_sum += res["test_final"].astype(np.float64)
        held_exp_acc += res["held_expert_probs"]
        test_exp_acc += res["test_expert_probs"]
        fold_records.append(res["record"])
        total_opt_steps += sum(s["optimizer_steps"] for s in res["record"]["seeds"])

    for r, arr in enumerate(oof_loops):
        require(np.isfinite(arr).all(), f"incomplete 5-fold OOF coverage in loop {r + 1}")
    oof_final = oof_loops[-1]
    final_test = (test_sum / float(len(FOLDS))).astype(np.float32)
    require(np.isfinite(final_test).all(), "nonfinite final test predictions")

    ex01_info = None
    ex01_record = None
    if getattr(cfg, "also_export_ex01", False):
        ex01_res = run_scope(data, candidates, routers, folds, mutant_utils.EX01, cfg, device, lgb_threads)
        ex01_record = ex01_res["record"]
        ex01_info = mutant_utils.publish_stage2_ex01_pl(
            out,
            ex01_res["test_final"],
            data["test"].anchor,
            test_lo,
            ex01_record,
            lineage,
            stem="test_pl_v4_s20_ex01",
            model_name="S20_Looped_mHC_MoE",
            producer_tag="S20_LOOPED_MHC_MOE_EX01",
            model_weight=float(getattr(cfg, "ex01_s20_weight", 0.65)),
            pure_neural=True,
            trees_in_inference=0,
            updates=int(ex01_record["optimizer_steps"]),
            updates_units="supervised neural optimizer steps",
            weight_key="s20_weight",
            fixture=fixture,
        )
        if not getattr(cfg, "quiet", False):
            print(f"S20_EX01_EXPORTED {json.dumps(ex01_info)}", flush=True)

    masks = build_eval_masks(val_lo, test_lo, candidates["val"].unseen, fixture=fixture)
    for h in (0, 256):
        masks[f"H{h}"] = masks["A_disjoint"] & (candidates["val"].history == h)

    eval_dict = {"Stage1": data["val"].anchor, "S20": oof_final}
    for r in range(cfg.loops):
        eval_dict[f"S20_loop{r + 1}"] = oof_loops[r]
    val_metrics = ab_result(eval_dict, val_lo, masks, ["Stage1"])

    def _slice_ndcg(model_key: str, slice_key: str):
        return val_metrics[model_key][slice_key]["ndcg"]

    def _slice_delta(model_key: str, slice_key: str):
        comp = val_metrics[model_key][slice_key]["comparison"]
        return None if "Stage1" not in comp else comp["Stage1"]["delta"]

    key_slices = ("A_disjoint", "diff92", "short", "long", "unseen")
    per_loop_a = {f"loop{r + 1}": _slice_ndcg(f"S20_loop{r + 1}", "A_disjoint") for r in range(cfg.loops)}
    per_loop_delta = {f"loop{r + 1}": _slice_delta(f"S20_loop{r + 1}", "A_disjoint") for r in range(cfg.loops)}
    loop_gain = (
        None
        if (per_loop_a[f"loop{cfg.loops}"] is None or per_loop_a["loop1"] is None)
        else round(per_loop_a[f"loop{cfg.loops}"] - per_loop_a["loop1"], 6)
    )
    summary = {
        "Stage1": {k: _slice_ndcg("Stage1", k) for k in key_slices},
        "S20": {k: _slice_ndcg("S20", k) for k in key_slices},
        "delta_vs_Stage1": {k: _slice_delta("S20", k) for k in key_slices},
        "per_loop_A_disjoint": per_loop_a,
        "per_loop_delta_vs_Stage1": per_loop_delta,
        f"loop{cfg.loops}_minus_loop1_A_disjoint": loop_gain,
    }

    # Write canonical val_scores.npz, test_scores.npz, and forecast_manifest.json matching s19_gpu_stage2.py.
    pairs = {
        "val": s19l.descriptor(out, "val_scores.npz", val_lo, oof_final),
        "test": s19l.descriptor(out, "test_scores.npz", test_lo, final_test),
    }
    clicks = np.add.reduceat(val_lo.y, val_lo.left)
    used_val_rows = int(val_lo.length[(clicks > 0) & (clicks < val_lo.length)].sum())
    n_heads = resolve_heads(cfg.d_model, cfg.heads)

    manifest_binds = {
        "recipe": "S20_looped_mhc_moe",
        "stage1_forecasts": lineage,
        "optional_panels": panel_receipts,
        "fold_sha256": FOLD_SHA,
        "feature_widths": widths,
        "arch": {
            "d_model": int(cfg.d_model),
            "heads": int(n_heads),
            "blocks": int(cfg.blocks),
            "loops": int(cfg.loops),
            "effective_layers": int(cfg.blocks * cfg.loops),
            "streams": int(cfg.streams),
            "sinkhorn_iters": SINKHORN_ITERS,
            "experts": int(cfg.experts),
            "dropout": float(cfg.dropout),
            "router_features": list(ROUTER_FEATURE_NAMES),
            "router_has_lou2_col": has_lou2_source,
            "loop_supervision_weights": list(loop_supervision_weights(cfg.loops)),
        },
        "optimization": {
            "seeds": [int(s) for s in cfg.seeds],
            "epochs": int(cfg.epochs),
            "patience": int(cfg.patience),
            "lr": float(cfg.lr),
            "weight_decay": float(cfg.weight_decay),
            "ema_decay": float(cfg.ema_decay),
            "batch_feeds": int(cfg.batch_feeds),
            "pair_budget": int(cfg.pair_budget),
            "lambda_top_k": int(getattr(cfg, "lambda_top_k", 300)),
            "loss": f"0.5*ListNet_KL_softmax + 0.5*FullLambdaNDCG@{int(getattr(cfg, 'lambda_top_k', 300))}_norm",
        },
        "suppressed_diagnostic_columns": ["same_user_later_hist_has_item"],
        "latest_only": bool(cfg.latest_only),
        "include_full_s13": bool(cfg.include_full_s13),
        "watch_fraction": float(cfg.watch_fraction),
        "stock_select_top": int(cfg.stock_select_top),
        "rich_competition": bool(cfg.rich_competition),
        "sanitize_mode": sanitize_mode,
        "sanitization": san_report,
        "add_donor_within_cat": add_dwc,
        "learnable_anchor_scale": bool(getattr(cfg, "learnable_anchor_scale", True)),
    }
    if anchor_exclude:
        manifest_binds["anchor_exclude"] = sorted(anchor_exclude)
        manifest_binds["anchor_members"] = [k for k in scores if k not in anchor_exclude]
    if hidden_panels is not None:
        manifest_binds["hidden_panels"] = hidden_receipts
        manifest_binds["hidden_dim"] = int(hidden_panels["val"].shape[1])

    manifest = {
        "status": "COMPLETE",
        "arm": "s20_looped_mhc_moe",
        "stage": "val_oof",
        "history": 256,
        "valft_input": True,
        "training_updates_on_val": int(total_opt_steps),
        "updates_units": "supervised neural optimizer steps",
        "val_labels_used_in_pipeline": used_val_rows,
        "external_teacher": False,
        "external_pack_fraction": 0.0,
        "test_labels_read": False,
        "fixture": bool(fixture),
        "fold_sha256": FOLD_SHA,
        "predictions": pairs,
        "nested": None,
        "binding": manifest_binds,
    }
    json_out(out / "forecast_manifest.json", manifest)

    full_refit_info = None
    if getattr(cfg, "full_refit", False):
        cv_epochs = [int(s["best_epoch"]) for rec in fold_records for s in rec["seeds"]]
        rf_scale = float(getattr(cfg, "full_refit_scale", 1.0))
        refit_epochs = mutant_utils.cv_median_budget(cv_epochs, scale=rf_scale, lo=1, hi=int(cfg.epochs))
        rf_res = run_full_refit_scope(data, candidates, routers, refit_epochs, cfg, device, lgb_threads)
        full_refit_info = mutant_utils.publish_fullrefit_outputs(
            out,
            test_lo,
            final_test,
            rf_res["test_final"],
            arm="s20_looped_mhc_moe",
            refit_budget={"epochs": int(refit_epochs), "cv_best_epochs": cv_epochs, "scale": rf_scale},
            fit_feeds=rf_res["fit_feeds"],
            val_label_rows=rf_res["val_label_rows"],
            fixture=fixture,
            extra_meta=rf_res.get("day2_meta"),
        )
        if not getattr(cfg, "quiet", False):
            print(f"S20_FULL_REFIT_DONE {json.dumps(full_refit_info)}", flush=True)

    report = {
        "status": "COMPLETE",
        "script": Path(__file__).name,
        "script_sha256": sha(Path(__file__)),
        "fixture": bool(fixture),
        "device": str(device),
        "feature_widths": widths,
        "router_features": list(ROUTER_FEATURE_NAMES),
        "router_has_lou2_col": has_lou2_source,
        "summary": summary,
        "val_metrics": val_metrics,
        "mean_held_expert_usage": [round(float(x / len(FOLDS)), 4) for x in held_exp_acc],
        "mean_test_expert_usage": [round(float(x / len(FOLDS)), 4) for x in test_exp_acc],
        "folds": fold_records,
        "ex01_pl": ex01_info,
        "ex01_scope": ex01_record,
        "full_refit": full_refit_info,
        "feed_weight_mode": getattr(cfg, "feed_weight_mode", "uniform"),
        "unseen_feed_weight": float(getattr(cfg, "unseen_feed_weight", 1.0)),
        "unseen_weight_scope": getattr(cfg, "unseen_weight_scope", "long_unseen"),
        "sanitize_mode": sanitize_mode,
        "sanitization": san_report,
        "add_donor_within_cat": add_dwc,
        "lambda_top_k": int(getattr(cfg, "lambda_top_k", 300)),
        "learnable_anchor_scale": bool(getattr(cfg, "learnable_anchor_scale", True)),
        "fullrefit_day2_weight": float(getattr(cfg, "fullrefit_day2_weight", mutant_utils.DEFAULT_FULLREFIT_DAY2_WEIGHT)),
        "predictions": pairs,
        "forecast_manifest_sha256": sha(out / "forecast_manifest.json"),
        "latest_only": bool(cfg.latest_only),
        "include_full_s13": bool(cfg.include_full_s13),
        "stock_select_top": int(cfg.stock_select_top),
        "rich_competition": bool(cfg.rich_competition),
        "watch_fraction": float(cfg.watch_fraction),
        "external_teacher": False,
        "external_pack_fraction": 0.0,
        "test_labels_read": False,
        "seconds": round(time.monotonic() - started, 2),
    }
    if anchor_exclude:
        report["anchor_exclude"] = sorted(anchor_exclude)
        report["anchor_members"] = [k for k in scores if k not in anchor_exclude]
    if hidden_panels is not None:
        report["hidden_panels"] = hidden_receipts
        report["hidden_dim"] = int(hidden_panels["val"].shape[1])
    json_out(out / REPORT, report)

    if not getattr(cfg, "quiet", False):
        print(
            f"S20_COMPLETE A_disjoint={summary['S20']['A_disjoint']:.6f} "
            f"(d={summary['delta_vs_Stage1']['A_disjoint']:+.6f}) "
            f"loops={per_loop_a} diff92={summary['S20']['diff92']} "
            f"short={summary['S20']['short']:.6f} long={summary['S20']['long']:.6f} "
            f"unseen={summary['S20']['unseen']:.6f} ({report['seconds']}s)",
            flush=True,
        )
    return report


# ---------------------------------------------------------------------------
# 7. Synthetic Fixture Builder & Comprehensive CPU --self-test
# ---------------------------------------------------------------------------


def make_fixture_dataset(root: Path, *, seed: int = SEED_BASE, n_val: int = 75, n_test: int = 30, stock_width: int = 24):
    """Build synthetic Val/Test Candidates, clean Stage-1 donors, LOU v2 panel, and stock features."""
    rng = np.random.default_rng(seed)
    c_val = s19l.fixture_split(rng, "val", n_val)
    c_test = s19l.fixture_split(rng, "test", n_test)
    # Introduce 2 overlapping users between val and test so diff92 has non-zero feeds in fixture mode.
    c_test.layout.user[:2] = c_val.layout.user[:2]
    candidates = {"val": c_val, "test": c_test}
    layouts = {s: c.layout for s, c in candidates.items()}
    val_lo = layouts["val"]
    folds = (val_lo.user % 5).astype(np.int32)
    check_folds(folds, val_lo.user)

    # Create 2 clean Stage-1 donors with signal correlated to clicks.
    donor_specs = []
    for idx, dname in enumerate(("SG1_film", "SG1_n47")):
        vals = {}
        for split, lo in layouts.items():
            noise = rng.normal(0.0, 1.0, size=len(lo.feed)).astype(np.float32)
            if lo.y is not None:
                vals[split] = (1.1 * lo.y.astype(np.float32) + noise).astype(np.float32)
            else:
                vals[split] = noise
        dpath = root / f"donor_{idx}"
        s19l.write_fixture_forecast(dpath, layouts, vals, val_updates=0)
        donor_specs.append(f"{dname}={dpath}")
    scores = s19g.stage1_inputs(donor_specs, layouts, [])

    # Create a verified LOU v2-style NPZ panel with lou2_has_any + 3 extra channels.
    lou_cols = np.asarray(["lou2_t1s1", "lou2_ctr_t1s1", "lou2_has_any", "lou2_clicker_uemb_cos"])
    lou_arrays = {}
    for split, lo in layouts.items():
        arr = np.zeros((len(lo.feed), len(lou_cols)), dtype=np.float16)
        has_sig = (rng.random(len(lo.feed)) < 0.45).astype(np.float16)
        arr[:, 0] = (has_sig * rng.uniform(0.5, 2.5, size=len(lo.feed))).astype(np.float16)
        arr[:, 1] = np.where(has_sig > 0, rng.uniform(0.05, 0.35, size=len(lo.feed)), 0.10).astype(np.float16)
        arr[:, 2] = has_sig
        arr[:, 3] = (has_sig * rng.normal(0.0, 0.3, size=len(lo.feed))).astype(np.float16)
        lou_arrays[split] = arr

    lou_path = root / "lou_v2_features.npz"
    np.savez(
        lou_path,
        columns=lou_cols,
        val=lou_arrays["val"],
        test=lou_arrays["test"],
        val_keys_sha256=np.asarray(key_sha(*layouts["val"].keys)),
        test_keys_sha256=np.asarray(key_sha(*layouts["test"].keys)),
    )
    json_out(
        root / "lou_v2_features_manifest.json",
        {
            "status": "COMPLETE",
            "training_updates_on_val": 0,
            "external_teacher": False,
            "test_labels_read": False,
            "files": {lou_path.name: sha(lou_path)},
        },
    )
    extra_spec = f"lou_v2={lou_path}#lou2_t1s1,lou2_ctr_t1s1,lou2_has_any"
    extras, receipts, extra_col_names = load_extra_panels_with_names([extra_spec], None, layouts)

    # Synthetic stock panel (> stock_select_top) with some NaNs to exercise robust zero-fill.
    stock_names = [f"st_{k:02d}" for k in range(stock_width)]
    stock_must = ["st_00", "st_01", "st_02"]
    stock_mats = {}
    for split, lo in layouts.items():
        m = rng.normal(0.0, 2.0, size=(len(lo.feed), stock_width)).astype(np.float32)
        m[::17, 3] = np.nan
        m[:, 4] = 5.0  # Constant zero-IQR/zero-std column edge case.
        if lo.y is not None:
            m[:, 5] += 0.8 * lo.y.astype(np.float32)
        stock_mats[split] = m
    stock = (stock_mats, stock_names, stock_must)
    return candidates, scores, extras, extra_col_names, stock, receipts, folds


def run_self_test(out: Path | None = None) -> dict:
    """Comprehensive CPU verification suite for S20 architecture, losses, edge cases, and leak invariance."""
    t0 = time.monotonic()
    configure_cpu_limits(4)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu")

    checks: dict[str, object] = {}

    # ------------------------------------------------------------------
    # Check 1: Sinkhorn-Knopp mHC Birkhoff-polytope doubly-stochastic proof
    # ------------------------------------------------------------------
    torch.manual_seed(777)
    direct_max_err = 0.0
    for n_s in (1, 4, 8):
        z_rand = (torch.rand(256, n_s, n_s) * 2.0 - 1.0) * SINKHORN_LOGIT_CAP
        m = sinkhorn_knopp_fp32(z_rand, n_iters=SINKHORN_ITERS)
        require(m.dtype == torch.float32 and torch.isfinite(m).all(), "Sinkhorn nonfinite or non-FP32")
        require(float(m.min()) >= 0.0, "Sinkhorn produced negative entry")
        row_err = float((m.sum(dim=-1) - 1.0).abs().max())
        col_err = float((m.sum(dim=-2) - 1.0).abs().max())
        err = max(row_err, col_err)
        direct_max_err = max(direct_max_err, err)
        require(err < 1e-5, f"Sinkhorn S={n_s} Birkhoff error {err:.2e} >= 1e-5")

    model = S20LoopedMHCMoERanker(
        in_dim=32, d_model=48, n_heads=4, n_blocks=2, n_loops=3, n_streams=4, n_experts=4, dropout=0.10
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

    def _random_batch(bsz: int, lengths: list[int], targets: list[np.ndarray], cats: list[np.ndarray] | None = None):
        max_n = max(lengths)
        mask = torch.zeros(bsz, max_n, dtype=torch.bool)
        x = torch.randn(bsz, max_n, 32)
        anchor = torch.randn(bsz, max_n)
        cat = torch.zeros(bsz, max_n, dtype=torch.int32)
        router = torch.randn(bsz, max_n, 6)
        y = torch.zeros(bsz, max_n, dtype=torch.int8)
        for i, ln in enumerate(lengths):
            mask[i, :ln] = True
            y[i, :ln] = torch.as_tensor(targets[i], dtype=torch.int8)
            if cats is not None:
                cat[i, :ln] = torch.as_tensor(cats[i], dtype=torch.int32)
            else:
                cat[i, :ln] = torch.randint(1, 5, (ln,), dtype=torch.int32)
        x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
        anchor = anchor.masked_fill(~mask, 0.0)
        router = router.masked_fill(~mask.unsqueeze(-1), 0.0)
        return {"x": x, "anchor": anchor, "cat": cat, "router_feats": router, "mask": mask, "target": y}

    t_list = [np.array([1, 0, 0, 1, 0, 0, 0]), np.array([0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0])]
    test_batch = _random_batch(2, [7, 12], t_list)

    mhc_max_err = 0.0
    mhc_min_val = float("inf")
    for step in range(6):
        model.train()
        opt.zero_grad(set_to_none=True)
        out_diag = model(test_batch, return_diagnostics=True)
        h_res_list: list[torch.Tensor] = out_diag["h_res"]  # type: ignore[assignment]
        require(len(h_res_list) == 3 * 2 * 2, f"expected 12 mHC H_res matrices, got {len(h_res_list)}")
        for h_res in h_res_list:
            require(h_res.dtype == torch.float32 and torch.isfinite(h_res).all(), "mHC H_res nonfinite")
            mhc_min_val = min(mhc_min_val, float(h_res.min()))
            err = max(
                float((h_res.sum(dim=-1) - 1.0).abs().max()),
                float((h_res.sum(dim=-2) - 1.0).abs().max()),
            )
            mhc_max_err = max(mhc_max_err, err)
            require(err < 1e-5 and float(h_res.min()) >= 0.0, f"mHC Birkhoff check failed: err={err:.2e}")

        loss, _ = compute_s20_loss(out_diag, test_batch["target"], test_batch["mask"], loop_supervision_weights(3))
        require(torch.isfinite(loss), "nonfinite loss during mHC test")
        loss.backward()

        # On step 0 verify gradients reach every architectural component.
        if step == 0:
            grad_groups = {
                "in_proj": sum(float(p.grad.abs().sum()) for p in model.in_proj.parameters() if p.grad is not None),
                "loop_embed": float(model.loop_embed.weight.grad.abs().sum()),
                "loop_gate": sum(float(p.grad.abs().sum()) for p in model.loop_gate.parameters() if p.grad is not None),
                "pair_bias": sum(
                    float(p.grad.abs().sum())
                    for blk in model.blocks
                    for p in blk.attn.pair_bias.parameters()
                    if p.grad is not None
                ),
                "mhc_gates": sum(
                    float(p.grad.abs().sum())
                    for blk in model.blocks
                    for mhc in (blk.mhc_attn, blk.mhc_ffn)
                    for p in mhc.parameters()
                    if p.grad is not None
                ),
                "moe_router": sum(
                    float(p.grad.abs().sum()) for p in model.moe_head.router.parameters() if p.grad is not None
                ),
                "moe_experts": float(model.moe_head.w12.grad.abs().sum() + model.moe_head.w_out.grad.abs().sum()),
                "moe_alpha": float(model.moe_head.alpha.grad.abs().sum()),
                "moe_anchor_scale": float(model.moe_head.anchor_scale.grad.abs().sum()),
            }
            for gname, gval in grad_groups.items():
                require(math.isfinite(gval) and gval > 0.0, f"zero or nonfinite gradient in {gname}: {gval}")
            for r in range(3):
                row_g = float(model.loop_embed.weight.grad[r].abs().sum())
                require(math.isfinite(row_g) and row_g > 0.0, f"zero gradient on loop_embed[{r}]")
            checks["gradient_norms_step0"] = {k: round(v, 6) for k, v in grad_groups.items()}
        opt.step()

    checks["sinkhorn_mhc"] = {
        "direct_max_birkhoff_err": direct_max_err,
        "model_max_birkhoff_err": mhc_max_err,
        "min_entry": mhc_min_val,
        "n_matrices_checked": 6 * 12,
        "passed": True,
    }

    # ------------------------------------------------------------------
    # Check 2: Weight sharing, distinct per-loop logits, padding invariance
    # ------------------------------------------------------------------
    model.eval()
    with torch.no_grad():
        out_eval = model(test_batch)
        ll: list[torch.Tensor] = out_eval["loop_logits"]  # type: ignore[assignment]
        require(len(model.blocks) == 2 and len(ll) == 3, "wrong unique block count or loop count")
        d12 = float((ll[1] - ll[0])[test_batch["mask"]].abs().max())
        d23 = float((ll[2] - ll[1])[test_batch["mask"]].abs().max())
        require(d12 > 1e-4 and d23 > 1e-4, f"loop logits collapsed: d12={d12}, d23={d23}")

        # Padding invariance: unpadded feed 0 (len 7) vs padded in batch (max_len 12).
        single_batch = {k: v[:1, :7] for k, v in test_batch.items()}
        out_single = model(single_batch)
        pad_err = max(
            float((out_single["loop_logits"][r][0] - ll[r][0, :7]).abs().max())
            for r in range(3)
        )
        require(pad_err < 1e-5, f"padding invariance violated: max_err={pad_err:.2e}")

    # Verify weight sharing: R=1 vs R=3 parameter count differs ONLY by (3-1)*d_model (loop_embed).
    m_r1 = S20LoopedMHCMoERanker(32, d_model=48, n_heads=4, n_blocks=2, n_loops=1, n_streams=4, n_experts=4)
    p_r1 = sum(p.numel() for p in m_r1.parameters())
    p_r3 = sum(p.numel() for p in model.parameters())
    require(p_r3 - p_r1 == 2 * 48, f"weights not shared across loops: diff={p_r3 - p_r1} vs {2 * 48}")
    checks["looped_depth"] = {
        "unique_blocks": 2,
        "loops": 3,
        "effective_layers": 6,
        "params_r1": p_r1,
        "params_r3": p_r3,
        "loop_diff_12": round(d12, 6),
        "loop_diff_23": round(d23, 6),
        "padding_max_err": pad_err,
        "passed": True,
    }

    # ------------------------------------------------------------------
    # Check 3: Pathological edge-case feeds (len 5, len 300, 0 clicks, all clicks, identical cats)
    # ------------------------------------------------------------------
    edge_lengths = [5, 300, 20, 15, 12, 10]
    edge_targets = [
        np.array([1, 0, 0, 0, 0]),                              # len 5, 1 click
        np.concatenate([np.ones(5), np.zeros(295)]),            # len 300, 5 clicks
        np.zeros(20),                                           # 0 clicks
        np.ones(15),                                            # all clicks
        np.array([0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]),         # all identical categories
        np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0]),               # all category=0 + constant anchor
    ]
    edge_cats = [
        np.array([1, 2, 3, 4, 5]),
        np.arange(1, 301) % 17 + 1,
        np.arange(1, 21),
        np.arange(1, 16),
        np.full(12, 777),
        np.zeros(10),
    ]
    edge_batch = _random_batch(6, edge_lengths, edge_targets, edge_cats)
    edge_batch["anchor"][5, :] = 0.0

    model.train()
    opt.zero_grad(set_to_none=True)
    edge_out = model(edge_batch)
    for r, lg in enumerate(edge_out["loop_logits"]):
        require(torch.isfinite(lg).all(), f"edge batch nonfinite logits at loop {r + 1}")
    edge_loss, edge_parts = compute_s20_loss(
        edge_out, edge_batch["target"], edge_batch["mask"], loop_supervision_weights(3)
    )
    require(torch.isfinite(edge_loss), "edge batch produced nonfinite loss")
    edge_loss.backward()
    for pname, p in model.named_parameters():
        if p.grad is not None:
            require(torch.isfinite(p.grad).all(), f"edge batch nonfinite grad on {pname}")

    # Also test a degenerate batch with ONLY 0-click and all-click feeds.
    degen_batch = _random_batch(2, [8, 6], [np.zeros(8), np.ones(6)])
    opt.zero_grad(set_to_none=True)
    degen_out = model(degen_batch)
    degen_loss, _ = compute_s20_loss(
        degen_out, degen_batch["target"], degen_batch["mask"], loop_supervision_weights(3)
    )
    require(torch.isfinite(degen_loss), "degenerate 0/all-click batch nonfinite loss")
    degen_loss.backward()
    for pname, p in model.named_parameters():
        if p.grad is not None:
            require(torch.isfinite(p.grad).all(), f"degenerate batch nonfinite grad on {pname}")

    checks["edge_cases"] = {
        "lengths_tested": edge_lengths,
        "zero_click_and_all_click_safe": True,
        "degenerate_only_batch_safe": True,
        "edge_loss": round(edge_parts["total"], 6),
        "passed": True,
    }

    # ------------------------------------------------------------------
    # Check 4 & 5: End-to-end 5-fold fixture + Strict Watch/Held Label-Flip Invariance
    # ------------------------------------------------------------------
    temp_ctx = tempfile.TemporaryDirectory(prefix="s20-selftest-")
    try:
        work_root = Path(temp_ctx.name)
        run_out = out if out is not None else (work_root / "s20_out")
        candidates, scores, extras, extra_col_names, stock, receipts, folds = make_fixture_dataset(work_root)
        layouts = {s: c.layout for s, c in candidates.items()}

        cfg = argparse.Namespace(
            d_model=48,
            heads=4,
            loops=3,
            blocks=2,
            streams=4,
            experts=4,
            dropout=0.15,
            weight_decay=0.02,
            epochs=3,
            patience=2,
            lr=2e-3,
            batch_feeds=16,
            pair_budget=250_000,
            ema_decay=EMA_DECAY_DEFAULT,
            seeds=[101, 202],
            stock_select_top=12,
            val_stock_columns=0,
            anchor_exclude="",
            rich_competition=True,
            latest_only=True,
            watch_fraction=0.20,
            include_full_s13=False,
            sanitize_mode="tier1_louz",
            add_donor_within_cat=True,
            lambda_top_k=300,
            learnable_anchor_scale=True,
            fullrefit_day2_weight=1.40,
            threads=1,
            fixture=True,
            quiet=True,
        )

        # End-to-end 5-fold run
        report = run_pipeline(
            candidates,
            scores,
            extras,
            extra_col_names,
            stock,
            receipts,
            cfg,
            run_out,
            folds,
            device,
            fixture=True,
            scratch=work_root / "scratch",
        )
        # Validate canonical output artifacts byte-compatibility
        for split in ("val", "test"):
            _, vals = score_file(str(run_out / f"{split}_scores.npz"), split, layouts[split])
            require(vals.dtype == np.float32 and np.isfinite(vals).all(), f"{split}_scores.npz invalid")
        manifest = json.loads((run_out / "forecast_manifest.json").read_bytes())
        require(
            manifest["status"] == "COMPLETE"
            and manifest["external_pack_fraction"] == 0.0
            and manifest["test_labels_read"] is False
            and manifest["external_teacher"] is False
            and manifest["fold_sha256"] == FOLD_SHA,
            "forecast_manifest.json contract failed",
        )
        require(
            report["router_has_lou2_col"] == "lou2_has_any"
            and set(report["summary"]["per_loop_A_disjoint"]) == {"loop1", "loop2", "loop3"}
            and all(k in report["summary"]["S20"] for k in ("A_disjoint", "diff92", "short", "long", "unseen")),
            "s20_ranker_report.json missing required keys",
        )
        for frec in report["folds"]:
            require(
                frec["stock_select"]["stock_before"] == 24 and frec["stock_select"]["stock_after"] == 12,
                "per-fold fit-only stock_select mismatch",
            )

        checks["end_to_end_5fold_fixture"] = {
            "A_disjoint": report["summary"]["S20"]["A_disjoint"],
            "per_loop_A_disjoint": report["summary"]["per_loop_A_disjoint"],
            "diff92": report["summary"]["S20"]["diff92"],
            "short": report["summary"]["S20"]["short"],
            "long": report["summary"]["S20"]["long"],
            "unseen": report["summary"]["S20"]["unseen"],
            "router_has_lou2_col": report["router_has_lou2_col"],
            "mean_held_expert_usage": report["mean_held_expert_usage"],
            "passed": True,
        }

        # Strict Watch & Held Label-Flip Invariance Check on fold 0!
        with threadpool_limits(limits=1, user_api="blas"):
            data_inv, _ = s19g.assemble(
                candidates, scores, extras, stock, work_root / "inv_scratch",
                val_cap=0, pl_cap=0, anchor_exclude=(), rich_competition=True,
                extra_col_names=extra_col_names, sanitize_mode="tier1_louz", add_donor_within_cat=True,
            )
        has_lou2_inv, _ = extract_has_lou2(extras, extra_col_names, layouts)
        routers_inv = {s: build_router_features(candidates[s], data_inv[s].anchor, has_lou2_inv[s]) for s in layouts}
        cfg_inv = argparse.Namespace(**vars(cfg))
        cfg_inv.seeds = [101]
        cfg_inv.epochs = 2

        val_lo = layouts["val"]
        orig_y = val_lo.y.copy()

        # Baseline fold 0
        base_fold = run_single_fold(data_inv, candidates, routers_inv, folds, 0, cfg_inv, device, lgb_threads=1)

        # (A) Held-fold label flip: MUST produce bit-for-bit identical selection, scaling, AND predictions!
        held_mask_rows = np.repeat(folds == 0, val_lo.length)
        val_lo.y[held_mask_rows] ^= 1
        try:
            held_flipped = run_single_fold(data_inv, candidates, routers_inv, folds, 0, cfg_inv, device, lgb_threads=1)
        finally:
            val_lo.y[:] = orig_y

        require(base_fold["chosen_stock_cols"] == held_flipped["chosen_stock_cols"], "held flip changed stock selection!")
        require(np.array_equal(base_fold["scaler_median"], held_flipped["scaler_median"]), "held flip changed fit median!")
        require(np.array_equal(base_fold["scaler_scale"], held_flipped["scaler_scale"]), "held flip changed fit scale!")
        require(np.array_equal(base_fold["router_mean"], held_flipped["router_mean"]), "held flip changed router mean!")
        require(np.array_equal(base_fold["router_std"], held_flipped["router_std"]), "held flip changed router std!")
        require(
            base_fold["record"]["seeds"][0]["best_epoch"] == held_flipped["record"]["seeds"][0]["best_epoch"],
            "held flip changed best_epoch!",
        )
        for r in range(cfg_inv.loops):
            require(
                np.array_equal(base_fold["held_loops"][r], held_flipped["held_loops"][r]),
                f"held flip changed held predictions at loop {r + 1}!",
            )
        require(np.array_equal(base_fold["test_final"], held_flipped["test_final"]), "held flip changed test predictions!")

        # (B) Watch-fold label flip: MUST produce bit-for-bit identical fit-only stock selection,
        # fit-only robust normalization, router normalization, AND epoch-1 fit training loss!
        _, watch_feeds, _, _ = s19g.fold_sets(
            val_lo, folds, frozenset((0,)), latest_only=True, watch_fraction=cfg_inv.watch_fraction
        )
        watch_rows = s19g.feed_rows(val_lo, watch_feeds)
        val_lo.y[watch_rows] ^= 1
        try:
            watch_flipped = run_single_fold(data_inv, candidates, routers_inv, folds, 0, cfg_inv, device, lgb_threads=1)
        finally:
            val_lo.y[:] = orig_y

        require(base_fold["chosen_stock_cols"] == watch_flipped["chosen_stock_cols"], "watch flip changed fit stock selection!")
        require(np.array_equal(base_fold["scaler_median"], watch_flipped["scaler_median"]), "watch flip changed fit median!")
        require(np.array_equal(base_fold["scaler_scale"], watch_flipped["scaler_scale"]), "watch flip changed fit scale!")
        require(np.array_equal(base_fold["router_mean"], watch_flipped["router_mean"]), "watch flip changed router mean!")
        require(np.array_equal(base_fold["router_std"], watch_flipped["router_std"]), "watch flip changed router std!")
        require(
            base_fold["record"]["seeds"][0]["epoch1_train_loss"] == watch_flipped["record"]["seeds"][0]["epoch1_train_loss"],
            "watch flip changed epoch-1 training loss!",
        )

        checks["label_flip_invariance"] = {
            "held_flip_stock_select_identical": True,
            "held_flip_scaler_identical": True,
            "held_flip_held_preds_all_loops_identical": True,
            "held_flip_test_preds_identical": True,
            "watch_flip_fit_stock_select_identical": True,
            "watch_flip_fit_scaler_identical": True,
            "watch_flip_epoch1_train_loss_identical": True,
            "passed": True,
        }
    finally:
        temp_ctx.cleanup()

    rss_mb = None
    try:
        import psutil
        mi = psutil.Process().memory_info()
        rss_mb = round(max(mi.rss, getattr(mi, "peak_wset", mi.rss)) / 1e6, 2)
    except Exception:
        pass

    result = {
        "status": "PASS",
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha(Path(__file__)),
        "s19_gpu_stage2_imported": Path(s19g.__file__).name,
        "s19_listwise_reranker_imported": Path(s19l.__file__).name,
        "peak_rss_mb": rss_mb,
        "seconds": round(time.monotonic() - t0, 2),
        "checks": checks,
    }
    if out is not None:
        json_out(out / "s20_self_test_report.json", result)
    print("S20_SELF_TEST_PASS", json.dumps(result, indent=2), flush=True)
    return result


# ---------------------------------------------------------------------------
# 8. CLI & Path Auto-Resolution
# ---------------------------------------------------------------------------


def configure_cpu_limits(threads: int) -> None:
    """Keep local CPU load strictly within safe limits (<= 75% PC CPU)."""
    t = max(1, min(4, int(threads)))
    torch.set_num_threads(t)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def resolve_device(spec: str) -> torch.device:
    if spec == "cpu":
        return torch.device("cpu")
    if spec == "cuda":
        require(torch.cuda.is_available(), "--device cuda requested but CUDA is unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _first_existing(candidates: list[Path], *, expect_dir: bool = False) -> Path | None:
    for p in candidates:
        if expect_dir and p.is_dir():
            return p
        if not expect_dir and p.is_file():
            return p
    return None


def resolve_input_paths(args: argparse.Namespace) -> dict[str, Path | None]:
    """Resolve raw competition, Pack2-VT, novelty, and S18 stock paths from explicit flags or --inputs."""
    root = args.inputs
    bases: list[Path] = []
    if root is not None:
        bases.extend([root, root.parent])
    bases.extend([HERE.parents[1] if len(HERE.parents) >= 2 else HERE, Path("/content")])

    comp = args.competition_root
    if comp is None:
        comp = _first_existing(
            [
                *(b / "raw/competition" for b in bases),
                *(b / "s19_inputs/raw/competition" for b in bases),
                *(b / "data/competition" for b in bases),
                *(b / "competition" for b in bases),
            ],
            expect_dir=True,
        )

    pack = args.pack_vt
    if pack is None:
        pack = _first_existing(
            [
                *(b / "pack-vt" for b in bases),
                *(b / "s19_inputs/pack-vt" for b in bases),
                *(b / "data/features/nn" for b in bases),
            ],
            expect_dir=True,
        )

    novelty = args.novelty
    if novelty is None:
        novelty = _first_existing(
            [
                *(b / "s15/s15_train512_click_graph.parquet" for b in bases),
                *(b / "s19_panels/s15/s15_train512_click_graph.parquet" for b in bases),
                *(b / "work/diag21/out_s15_train512_click_graph/s15_train512_click_graph.parquet" for b in bases),
                HERE / "out_s15_train512_click_graph/s15_train512_click_graph.parquet",
            ],
            expect_dir=False,
        )

    stock_root = None if args.no_stock else args.s18_stock_root
    stock_src = None if args.no_stock else args.s18_source
    if not args.no_stock:
        if stock_root is None:
            for cand_dir in (
                *(b / "s19_panels" for b in bases),
                *(b / "work/diag21" for b in bases),
                HERE,
            ):
                if cand_dir.is_dir() and any(
                    (cand_dir / rel).is_file()
                    for rel in (
                        "s13/s13_bundle_manifest.json",
                        "s13_bundle_manifest.json",
                        "out_s13_click_bundle_export/s13_bundle_manifest.json",
                    )
                ):
                    stock_root = cand_dir
                    break
        if stock_src is None and stock_root is not None:
            stock_src = _first_existing(
                [
                    HERE / "s18_mega_kernel.py",
                    HERE / "s18_mega_kernel/run.py",
                    *(b / "s19/s18_mega_kernel.py" for b in bases),
                    *(b / "work/diag21/s18_mega_kernel/run.py" for b in bases),
                ],
                expect_dir=False,
            )

    return {
        "competition_root": comp,
        "pack_vt": pack,
        "novelty": novelty,
        "s18_stock_root": stock_root,
        "s18_source": stock_src,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    # High-level S20 CLI + exact s19_gpu_stage2 / s19_listwise_reranker compatibility aliases
    p.add_argument("--inputs", type=Path, default=None, help="Root directory to auto-resolve raw/pack-vt/novelty/stock")
    p.add_argument("--out", "--output-dir", dest="out", type=Path, default=None, help="Output directory")
    p.add_argument(
        "--score-dir", "--stage1-forecasts", dest="score_dirs", action="append", default=[],
        help="Repeatable clean Stage-1 donor NAME=DIR",
    )
    p.add_argument("--hidden-npz", action="append", default=[], metavar="NAME=PATH",
                   help="Repeatable sealed Stage-1 hidden panel in canonical order")
    p.add_argument(
        "--extra-panel", dest="extra_panels", action="append", default=[],
        help="Repeatable verified extra panel [NAME=]PATH[#col1,col2,...]",
    )
    p.add_argument(
        "--extra-panels", dest="extra_panels_multi", nargs="+", default=[],
        help="Alias accepting one or more verified extra panels",
    )
    p.add_argument(
        "--extra-panel-npzs",
        action="append",
        default=[],
        help="Comma/semicolon-separated (or repeatable) arbitrary aligned extra NPZ panels (val/test + columns|cols|names)",
    )
    p.add_argument(
        "--drop-extra-cols",
        action="append",
        default=[],
        help="Comma-separated (or repeatable) column names to exclude from extra panels (e.g. high-KS cols)",
    )
    p.add_argument("--lou-hist-panel", type=Path, default=None, help="Verified same-split LOU v1 panel")
    p.add_argument("--probability-inputs", nargs="+", default=[], help="Score names containing probabilities")

    # Explicit path overrides (matching s19_gpu_stage2.py)
    p.add_argument("--competition-root", type=Path, default=None)
    p.add_argument("--pack-vt", type=Path, default=None)
    p.add_argument("--novelty", type=Path, default=None)
    p.add_argument("--s18-stock-root", type=Path, default=None)
    p.add_argument("--s18-source", type=Path, default=None)
    p.add_argument("--no-stock", action="store_true", help="Disable S18 stock feature projection")

    # Feature & fold selection options
    p.add_argument("--include-full-s13", action="store_true", help="Include all 776 clean 0%-pack S13 columns")
    p.add_argument("--val-stock-columns", type=int, default=0, help="Pre-cap stock columns before selection (0=all)")
    p.add_argument("--stock-select-top", type=int, default=350, help="Fit-only LightGBM gain selector top K stock cols (0=off)")
    p.add_argument("--anchor-exclude", type=str, default="", help="Comma-separated donor names excluded from anchor mean")
    p.add_argument("--rich-competition", action="store_true", help="Include 8 rich category/embedding competition features")
    p.add_argument("--donor-conf-feats", action="store_true", help="Add Stage-1 confidence and disagreement features")
    p.add_argument(
        "--sanitize-mode",
        choices=("none", "tier1", "tier1_louz", "tier12_louz"),
        default="tier1_louz",
        help="v3 Val->Test feature sanitization mode",
    )
    p.add_argument(
        "--add-donor-within-cat",
        dest="add_donor_within_cat",
        action="store_true",
        default=True,
        help="Add leak-free per-feed within-category & decomposed-dispersion donor features (default ON)",
    )
    p.add_argument(
        "--no-donor-within-cat",
        dest="add_donor_within_cat",
        action="store_false",
        help="Disable dynamic donor within-category/dispersion block",
    )
    p.add_argument("--latest-only", action="store_true", help="Fit and watch strictly on each user's latest Val feed")
    p.add_argument("--watch-fraction", type=float, default=0.20, help="User-disjoint watch fraction for ES")
    p.add_argument(
        "--listnet-idcg-weight",
        action="store_true",
        help="Weight each feed's ListNet KL by K/IDCG(K) for Bayes-optimal Expected-NDCG E[Y_i/IDCG(K)|X]",
    )
    p.add_argument(
        "--lambda-top-k",
        type=int,
        default=300,
        help="Truncation depth K for normalized FullLambdaNDCG pairwise loss (v3 default 300)",
    )
    p.add_argument(
        "--learnable-anchor-scale",
        dest="learnable_anchor_scale",
        action="store_true",
        default=True,
        help="Learn scalar anchor multiplier clamped to [0.4, 1.3] (init 0.85, default ON)",
    )
    p.add_argument(
        "--no-learnable-anchor-scale",
        dest="learnable_anchor_scale",
        action="store_false",
        help="Fix anchor scale at 1.0",
    )
    p.add_argument(
        "--also-export-ex01",
        action="store_true",
        help="Train isolated EX01={0,1} scope strictly on folds [2,3,4] and export test_pl_v4_s20_ex01.npy + _meta.json",
    )
    p.add_argument("--ex01-s20-weight", type=float, default=0.65, help="Blend weight of S20 vs Stage1 in EX01 PL")
    p.add_argument("--feed-weight-mode", choices=("uniform", "inv_len", "inv_sqrt_len"), default="uniform")
    p.add_argument("--unseen-feed-weight", type=float, default=1.0, help="Importance multiplier for unseen-heavy feeds (1.0=off)")
    p.add_argument("--unseen-weight-scope", choices=("long_unseen", "all_unseen", "hard_long_unseen50"), default="long_unseen")
    p.add_argument("--full-refit", action="store_true", help="After 5-fold OOF finishes untouched, refit 100%%-Val at CV-median epochs for Test")
    p.add_argument("--full-refit-scale", type=float, default=1.0)
    p.add_argument(
        "--fullrefit-day2-weight",
        type=float,
        default=1.40,
        help="Recency weight multiplier for Day-2 Val feeds strictly inside --full-refit (1.0=uniform)",
    )

    # Model & training hyperparameters
    p.add_argument("--seeds", type=str, default="101,202", help="Comma-separated random seeds")
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--heads", type=int, default=0, help="Attention heads (0=auto: 6 for d_model=192)")
    p.add_argument("--loops", type=int, default=3, help="Recurrent depth loops R")
    p.add_argument("--blocks", type=int, default=2, help="Unique Set-Transformer blocks L")
    p.add_argument("--streams", type=int, default=4, help="DeepSeek mHC parallel residual streams S")
    p.add_argument("--experts", type=int, default=4, help="Regime-conditioned MoE SwiGLU experts E")
    p.add_argument("--dropout", type=float, default=0.22)
    p.add_argument("--weight-decay", type=float, default=0.03)
    p.add_argument("--epochs", type=int, default=28)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--batch-feeds", type=int, default=32)
    p.add_argument("--pair-budget", type=int, default=2_500_000)
    p.add_argument("--ema-decay", type=float, default=EMA_DECAY_DEFAULT)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")

    # Verification modes
    p.add_argument("--fixture", action="store_true", help="Run fast 5-fold synthetic/CPU fixture pipeline")
    p.add_argument("--self-test", action="store_true", help="Run full CPU verification suite (mHC, loops, edge cases, invariance)")
    p.add_argument("--quiet", action="store_true")
    return p


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.self_test:
        run_self_test(args.out)
        return

    args.seeds = [int(x.strip()) for x in str(args.seeds).split(",") if x.strip()]
    require(len(args.seeds) >= 1 and len(set(args.seeds)) == len(args.seeds), "--seeds must be distinct integers")
    require(args.d_model >= 16 and args.loops >= 1 and args.blocks >= 1 and args.streams >= 1 and args.experts >= 1,
            "invalid model dimensions")
    require(0.0 <= args.dropout < 1.0 and args.weight_decay >= 0.0 and args.lr > 0.0
            and args.epochs >= 1 and args.patience >= 1 and args.batch_feeds >= 1
            and 0.05 <= args.watch_fraction <= 0.40 and args.stock_select_top >= 0,
            "invalid training hyperparameters")

    device = resolve_device(args.device)
    if device.type == "cpu":
        configure_cpu_limits(args.threads)

    if args.fixture:
        require(args.out is not None, "--fixture requires --out PATH")
        with tempfile.TemporaryDirectory(prefix="s20-fixture-", dir=args.out.parent if args.out.parent.exists() else None) as tmp:
            root = Path(tmp)
            # Keep synthetic stock width larger than stock_select_top if small, else cap cleanly.
            stock_w = 24
            if args.stock_select_top >= stock_w:
                args.stock_select_top = 12
            if args.epochs == 28:
                args.epochs = 4
            if args.d_model == 192:
                args.d_model = 48
            candidates, scores, extras, extra_col_names, stock, receipts, folds = make_fixture_dataset(
                root, stock_width=stock_w
            )
            if getattr(args, "extra_panel_npzs", None):
                extras, receipts, extra_col_names = mutant_utils.load_extra_panel_npzs(
                    args.extra_panel_npzs,
                    {s: c.layout for s, c in candidates.items()},
                    existing_extras=extras,
                    existing_col_names=extra_col_names,
                    existing_receipts=receipts,
                    drop_cols=getattr(args, "drop_extra_cols", None),
                )
            run_pipeline(
                candidates,
                scores,
                extras,
                extra_col_names,
                stock,
                receipts,
                args,
                args.out,
                folds,
                device,
                fixture=True,
                scratch=root / "scratch",
            )
        return

    require(args.out is not None, "supply --out (or --output-dir)")
    paths = resolve_input_paths(args)
    raw = paths["competition_root"]
    pack_vt = paths["pack_vt"]
    novelty = paths["novelty"]
    stock_root = paths["s18_stock_root"]
    stock_src = paths["s18_source"]

    require(raw is not None and pack_vt is not None and novelty is not None,
            f"missing required input paths (resolved: competition_root={raw}, pack_vt={pack_vt}, novelty={novelty})")
    require(sha(novelty) == NOVEL_SHA, "novelty panel does not match the frozen 512-Train snapshot")
    require((stock_root is None) == (stock_src is None), "stock panels require both --s18-stock-root and --s18-source")
    require(len(args.score_dirs) >= 1, "supply at least one clean Stage-1 donor via --score-dir NAME=PATH")

    all_extra_specs = [*args.extra_panels, *args.extra_panels_multi]

    layouts = {s: read_layout(raw, s) for s in CANON}
    folds = official_folds(layouts["val"])
    scores = s19g.stage1_inputs(args.score_dirs, layouts, args.probability_inputs)
    s19g.parse_anchor_exclude(args.anchor_exclude, scores)
    candidates = {s: s19l.read_candidates(raw, pack_vt, novelty, s, lo) for s, lo in layouts.items()}
    extras, receipts, extra_col_names = load_extra_panels_with_names(
        all_extra_specs,
        args.lou_hist_panel,
        layouts,
        extra_panel_npzs=args.extra_panel_npzs,
        drop_extra_cols=args.drop_extra_cols,
    )
    hidden_panels = hidden_receipts = None
    if args.hidden_npz:
        from s21_titan_allsight import load_hidden_panels

        hidden_panels, hidden_receipts, _ = load_hidden_panels(args.hidden_npz, layouts)

    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="s20-stock-", dir=args.out) as tmp:
        scratch = Path(tmp)
        stock = (
            s19g.project_stock(
                stock_root,
                stock_src,
                layouts,
                scratch,
                max_wide=0,
                max_val=args.val_stock_columns,
                stage_files=False,
                include_full_s13=args.include_full_s13,
            )
            if stock_src is not None
            else None
        )
        if stock is not None:
            receipts["s18_stock"] = {
                "pins": s19g.S18_PINS,
                "source_sha256": sha(stock_src),
                "stock_columns": stock[1],
            }
        run_pipeline(
            candidates,
            scores,
            extras,
            extra_col_names,
            stock,
            receipts,
            args,
            args.out,
            folds,
            device,
            fixture=False,
            scratch=scratch,
            hidden_panels=hidden_panels,
            hidden_receipts=hidden_receipts,
        )


if __name__ == "__main__":
    main()
