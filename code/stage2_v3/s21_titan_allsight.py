"""S21 Titan AllSight: 100% Pure-Neural Multimodal Listwise Ranking Network.

Eliminates the blind-spot gap between Stage-1 D512 Transformers and Stage-2 GBDTs
with ZERO trees in inference:
1. Input Branch 1 (Tabular + Market + LOU + Cold-CF + Piecewise-Linear Embeddings):
   - All clean signals: fit-only top-350 S13 stock + n38 + n43 + Cold-CF v2 +
     LOU v1/v2 (+ optional LOU v3) + --rich-competition + Stage-1 scores.
   - Fit-only quantile-binned Piecewise-Linear Embeddings (PLE, 16 bins on top-64
     highest-gain numeric features, Gorishniy et al. NeurIPS 2022) computed in FP32
     inside the network, combined with fit-only robust-standardized dense features
     and feature dropout (0.15).
2. Input Branch 2 (Deep Sequence Penultimate Hidden States + Raw 128d Item/User Embeddings):
   - Loads exported M1_ep1 / M2_ep1 / future M3/M4 64d+L2norm hidden NPZ panels via
     repeatable --hidden-npz NAME=PATH, PLUS raw 128d item_embeddings and 128d
     user_embeddings from pack2-vt (with bilinear item*user interaction & cosine),
     projected via dedicated LayerNorm + Linear layers and fused with Branch 1 via
     FiLM gating + gated residual.
3. Pairwise Listwise Attention Bias (3 rich channels):
   - [same_category, tanh((anchor_i - anchor_j) / 2), item_emb_cos(i, j)] over all
     5..300 candidates in each feed (FP32 cosine similarity exposes near-duplicates).
4. Core Backbone:
   - DeepSeek mHC (S=4 parallel residual streams, FP32 Sinkhorn-Knopp 8 iters,
     Birkhoff doubly-stochastic error < 1e-5).
   - Looped Recurrent Depth (L=2 unique mHC Set-Transformer blocks x R=3 loops =
     6 effective listwise attention layers, learned loop embeddings, gated input
     injection, deep supervision [0.15, 0.25, 1.0], per-loop A_disjoint logging).
   - Regime-Conditioned MoE Scoring Head (E=6 SwiGLU experts routed by 7 regime
     features [log1p_feed_len, log1p_hist_len_proxy, anchor_z, anchor_rank_pct,
     rc_is_top1_in_cat, has_lou2, cold_flag] + residual anchor_z + alpha * moe_out).
5. Loss, Regularization & Optional Oracle-B Clean Test-PL Export:
   - 0.45 * ListNet_KL + 0.45 * LambdaNDCG_Top10 + 0.10 * PairwiseMargin (+ 0.01 MoE aux).
   - Feature dropout 0.15, hidden dropout 0.22, AdamW wd=0.03, cosine warmup, EMA 0.985.
   - Strictly 5-fold user-disjoint --latest-only, --watch-fraction 0.20, --seeds 101,202,303.
   - Optional --also-export-ex01: trains an isolated pure-neural EX01 scope strictly on
     folds [2, 3, 4] and writes test_pl_v4_s21_ex01.npy + _meta.json directly compatible
     with ultra_train_v3.py --test-pl --allow-scoped-s19-pl.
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
from unittest.mock import patch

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
from n40_blend_ops import probabilities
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


REPORT = "s21_allsight_report.json"
SEED_BASE = 211201
SINKHORN_ITERS = 8
SINKHORN_LOGIT_CAP = 0.60
EMA_DECAY_DEFAULT = 0.985
MOE_AUX_WEIGHT = 0.01
PAIRWISE_MARGIN_VAL = 0.50
PAIR_BIAS_CHANNELS = 3
PL_SOFTMAX_T = 1.3
EX01 = frozenset((0, 1))
ROUTER_FEATURE_NAMES = (
    "log1p_feed_len",
    "log1p_hist_len_proxy",
    "anchor_z",
    "anchor_rank_pct",
    "rc_is_top1_in_cat",
    "has_lou2",
    "cold_flag",
)


# ---------------------------------------------------------------------------
# 1. Core Math, PLE, Multimodal FiLM, mHC, Looped Depth, and 6-Expert MoE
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


class PiecewiseLinearEmbedding(nn.Module):
    """Gorishniy et al. (NeurIPS 2022) Quantile-Binned Piecewise-Linear Embedding (PLE).

    Encodes K selected numeric features into K * B continuous bin activations in [0, 1]
    in FP32 using strictly fit-only quantile bin edges (K, B + 1), applies feature-level
    dropout during training, and projects into d_model.
    """

    def __init__(
        self,
        edges: torch.Tensor,
        d_model: int,
        feat_dropout: float = 0.15,
        hidden_dropout: float = 0.22,
    ):
        super().__init__()
        require(
            edges.ndim == 2 and edges.shape[0] >= 1 and edges.shape[1] >= 2,
            f"invalid PLE edges shape: {tuple(edges.shape)}",
        )
        require(torch.isfinite(edges).all(), "PLE edges contain nonfinite values")
        require(bool((edges[:, 1:] >= edges[:, :-1]).all()), "PLE edges must be non-decreasing")

        k_feats, n_edges = int(edges.shape[0]), int(edges.shape[1])
        n_bins = n_edges - 1
        self.k_feats = k_feats
        self.n_bins = n_bins
        self.feat_dropout = float(feat_dropout)

        e = edges.detach().float().clone()
        lo = e[:, :-1]
        hi = e[:, 1:]
        width = hi - lo
        valid_bin = width > 1e-8
        safe_width = torch.where(valid_bin, width, torch.ones_like(width))

        self.register_buffer("ple_edges", e)
        self.register_buffer("bin_lo", lo)
        self.register_buffer("bin_safe_width", safe_width)
        self.register_buffer("bin_valid", valid_bin)

        self.proj = nn.Sequential(
            nn.Linear(k_feats * n_bins, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Dropout(hidden_dropout),
        )

    def encode(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Compute exact Gorishniy et al. PLE tensor (B, N, K, B_bins) in FP32."""
        with torch.autocast(x_raw.device.type, enabled=False):
            xf = x_raw.float()
            finite = torch.isfinite(xf)
            x_safe = torch.where(finite, xf, torch.zeros_like(xf))
            enc = (x_safe.unsqueeze(-1) - self.bin_lo) / self.bin_safe_width
            enc = enc.clamp(0.0, 1.0)
            valid = finite.unsqueeze(-1) & self.bin_valid.view(1, 1, self.k_feats, self.n_bins)
            return enc.masked_fill(~valid, 0.0)

    def forward(self, x_raw: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        enc = self.encode(x_raw)  # (B, N, K, B_bins) FP32
        if self.training and self.feat_dropout > 0.0:
            # Drop entire PLE feature channels with probability feat_dropout.
            keep = torch.empty(enc.shape[:3], device=enc.device, dtype=enc.dtype).bernoulli_(
                1.0 - self.feat_dropout
            )
            enc = enc * (keep / (1.0 - self.feat_dropout)).unsqueeze(-1)
        flat = enc.reshape(x_raw.shape[0], x_raw.shape[1], self.k_feats * self.n_bins)
        out = self.proj(flat.to(self.proj[0].weight.dtype))
        return out.masked_fill(~mask[:, :, None], 0.0)


class MultimodalInputFusion(nn.Module):
    """Dual-Branch Multimodal Encoder + FiLM Gating Fusion.

    Branch 1 (Tabular + Market + LOU + Cold-CF + PLE):
      - Robust-standardized tabular dense features (with feature dropout 0.15)
      - Quantile-binned PLE (16 bins on top-K highest-gain numeric features)
    Branch 2 (Deep Sequence Penultimate Hidden States + Raw 128d Item/User Embeddings):
      - L2-normalized 128d item_emb + 128d user_emb + bilinear item*user + cosine + flags
      - Exported M1/M2/M3/M4 64d+L2norm penultimate hidden vectors (with feature dropout 0.15)
    Fusion:
      - FiLM modulation of Branch 1 by Branch 2 + learnable residual Branch 2 skip.
    """

    RAW_EMB_DIM = 128 * 3 + 1 + 2  # item(128) + user(128) + item*user(128) + cos(1) + valid_flags(2) = 387

    def __init__(
        self,
        tab_dim: int,
        ple_edges: torch.Tensor | None,
        hidden_dim: int,
        d_model: int,
        feat_dropout: float = 0.15,
        hidden_dropout: float = 0.22,
        hidden_dims: tuple[int, ...] | None = None,
    ):
        super().__init__()
        self.tab_dim = int(tab_dim)
        self.hidden_dim = int(hidden_dim)
        self.d_model = int(d_model)
        self.feat_dropout = float(feat_dropout)

        # Branch 1: Tabular + PLE
        self.tab_drop = nn.Dropout(feat_dropout)
        self.tab_proj = nn.Sequential(
            nn.Linear(tab_dim, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Dropout(hidden_dropout),
            nn.Linear(d_model, d_model),
            RMSNorm(d_model),
        )
        self.ple = (
            PiecewiseLinearEmbedding(
                ple_edges, d_model=d_model, feat_dropout=feat_dropout, hidden_dropout=hidden_dropout
            )
            if ple_edges is not None
            else None
        )
        self.b1_norm = RMSNorm(d_model)

        # Branch 2a: Raw 128d item & user embeddings + bilinear interaction
        self.emb_proj = nn.Sequential(
            nn.LayerNorm(self.RAW_EMB_DIM),
            nn.Linear(self.RAW_EMB_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(hidden_dropout),
        )

        # Branch 2b: Penultimate neural sequence hidden states with per-donor LayerNorm + learnable gate (Bug #8 fix)
        if hidden_dim > 0:
            if hidden_dims is None:
                if hidden_dim % 65 == 0:
                    hidden_dims = tuple([65] * (hidden_dim // 65))
                else:
                    hidden_dims = (hidden_dim,)
            self.hidden_dims = tuple(int(d) for d in hidden_dims)
            require(sum(self.hidden_dims) == hidden_dim,
                    f"hidden_dims {self.hidden_dims} sum != hidden_dim {hidden_dim}")
            self.hid_donor_norms = nn.ModuleList([nn.LayerNorm(d) for d in self.hidden_dims])
            self.hid_donor_gates = nn.Parameter(torch.zeros(len(self.hidden_dims)))
            self.hid_drop = nn.Dropout(feat_dropout)
            self.hid_proj = nn.Sequential(
                nn.Linear(hidden_dim, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Dropout(hidden_dropout),
            )
            self.b2_proj = nn.Sequential(
                nn.Linear(2 * d_model, d_model),
                nn.LayerNorm(d_model),
            )
        else:
            self.hidden_dims = ()
            self.hid_donor_norms = None
            self.hid_donor_gates = None
            self.hid_drop = None
            self.hid_proj = None
            self.b2_proj = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
            )

        # FiLM gating from Branch 2 -> Branch 1 + learnable residual skip for strong step-0 grad flow
        self.film_gen = nn.Linear(d_model, 2 * d_model)
        nn.init.normal_(self.film_gen.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.film_gen.bias)
        self.b2_res_scale = nn.Parameter(torch.tensor(0.50))
        self.fuse_norm = RMSNorm(d_model)

    def forward(
        self,
        x_tab: torch.Tensor,
        x_ple: torch.Tensor | None,
        hidden: torch.Tensor | None,
        item_emb: torch.Tensor,
        item_emb_known: torch.Tensor,
        user_emb: torch.Tensor,
        user_emb_known: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x_tab.shape

        # Branch 1
        h_tab = self.tab_proj(self.tab_drop(x_tab))
        if self.ple is not None and x_ple is not None:
            h_ple = self.ple(x_ple, mask)
            h_b1 = self.b1_norm(h_tab + h_ple)
        else:
            h_b1 = self.b1_norm(h_tab)

        # Branch 2a: Raw 128d item & user embeddings in FP32
        with torch.autocast(x_tab.device.type, enabled=False):
            ie_f = item_emb.float()
            ie_ok = item_emb_known & mask & (ie_f.abs().amax(dim=-1) > 0.0)
            ie_u = F.normalize(ie_f, dim=-1, eps=1e-6).masked_fill(~ie_ok.unsqueeze(-1), 0.0)

            ue_f = user_emb.float()  # (B, 128)
            ue_ok = user_emb_known & (ue_f.abs().amax(dim=-1) > 0.0)  # (B,)
            ue_u = F.normalize(ue_f, dim=-1, eps=1e-6).masked_fill(~ue_ok.unsqueeze(-1), 0.0)
            ue_exp = ue_u.unsqueeze(1).expand(bsz, seq_len, 128)
            ue_flag = ue_ok.unsqueeze(1).expand(bsz, seq_len).float()
            ie_flag = ie_ok.float()

            iu_prod = ie_u * ue_exp
            iu_cos = iu_prod.sum(dim=-1, keepdim=True)
            emb_cat = torch.cat(
                (ie_u, ue_exp, iu_prod, iu_cos, ie_flag.unsqueeze(-1), ue_flag.unsqueeze(-1)),
                dim=-1,
            )

        target_dtype = h_b1.dtype
        h_emb = self.emb_proj(emb_cat.to(target_dtype))

        # Branch 2b: Penultimate hidden states (per-donor LayerNorm + learnable gate sigmoid(g_m))
        if self.hid_proj is not None and hidden is not None:
            h_raw = hidden.to(target_dtype)
            assert self.hid_donor_norms is not None and self.hid_donor_gates is not None
            chunks = torch.split(h_raw, self.hidden_dims, dim=-1)
            gates = torch.sigmoid(self.hid_donor_gates.float()).to(target_dtype)
            h_normed = torch.cat(
                [gates[i] * self.hid_donor_norms[i](chunks[i]) for i in range(len(self.hidden_dims))],
                dim=-1,
            )
            h_hid = self.hid_proj(self.hid_drop(h_normed))
            h_b2 = self.b2_proj(torch.cat((h_emb, h_hid), dim=-1))
        else:
            h_b2 = self.b2_proj(h_emb)

        # FiLM Gating Fusion
        gamma, beta = self.film_gen(h_b2).chunk(2, dim=-1)
        scale = 1.0 + 0.5 * torch.tanh(gamma)
        fused = h_b1 * scale + 0.5 * beta + self.b2_res_scale.to(target_dtype) * h_b2
        return self.fuse_norm(fused).masked_fill(~mask[:, :, None], 0.0)


class MHCResidual(nn.Module):
    """DeepSeek Manifold-Constrained Hyper-Connection (mHC) around a single sublayer."""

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

        pre_init = 0.0 if n_streams == 1 else math.log(1.0 / (n_streams - 1))
        self.b_pre = nn.Parameter(torch.full((n_streams,), pre_init))
        self.b_post = nn.Parameter(torch.zeros(n_streams))
        eye = torch.eye(n_streams)
        self.b_res = nn.Parameter(SINKHORN_LOGIT_CAP * (2.0 * eye - 1.0))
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
    """Pre-RMSNorm Multi-Head Self-Attention with 3-channel pairwise bias:
    [same_category, tanh((anchor_i - anchor_j)/2), item_emb_cos(i, j)].
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float, pair_channels: int = PAIR_BIAS_CHANNELS):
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
            nn.Linear(pair_channels, 24),
            nn.SiLU(),
            nn.Linear(24, n_heads),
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
    """Single Set-Transformer block with mHC residual highways on Attn & FFN."""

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
        self.attn = PairwiseMultiHeadAttention(
            d_model, n_heads=n_heads, dropout=dropout, pair_channels=PAIR_BIAS_CHANNELS
        )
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
    """Regime-Conditioned MoE Scoring Head with E=6 SwiGLU experts and anchor residual.

    Routed by 7 regime features:
      [log1p_feed_len, log1p_hist_len_proxy, anchor_z, anchor_rank_pct,
       rc_is_top1_in_cat, has_lou2, cold_flag]
    Outputs:
      anchor_z + alpha * moe_out
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int = 6,
        n_router_feats: int = len(ROUTER_FEATURE_NAMES),
        dropout: float = 0.22,
        learnable_anchor_scale: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_experts = n_experts
        self.d_expert = max(32, d_model // 2)
        self.learnable_anchor_scale = bool(learnable_anchor_scale)

        self.in_norm = RMSNorm(d_model)
        self.router = nn.Sequential(
            nn.Linear(n_router_feats, 48),
            nn.SiLU(),
            nn.Linear(48, n_experts),
        )
        nn.init.normal_(self.router[2].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.router[2].bias)

        self.w12 = nn.Parameter(torch.empty(n_experts, d_model, 2 * self.d_expert))
        self.b12 = nn.Parameter(torch.zeros(n_experts, 2 * self.d_expert))
        self.w_out = nn.Parameter(torch.empty(n_experts, self.d_expert))
        self.b_out = nn.Parameter(torch.zeros(n_experts))
        nn.init.kaiming_uniform_(self.w12, a=math.sqrt(5))
        nn.init.normal_(self.w_out, mean=0.0, std=0.05)

        self.drop = nn.Dropout(dropout)
        self.alpha = nn.Parameter(torch.tensor(0.20))
        if self.learnable_anchor_scale:
            self.anchor_scale = nn.Parameter(torch.tensor(0.85))
        else:
            self.register_parameter("anchor_scale", None)

    def effective_anchor_scale(self) -> torch.Tensor:
        if self.anchor_scale is None:
            return self.alpha.new_tensor(1.0, dtype=torch.float32)
        return self.anchor_scale.float().clamp(0.40, 1.30)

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
        w_anc = self.effective_anchor_scale()
        logits = (w_anc * anchor.float()).masked_fill(~mask, 0.0) + delta
        return logits, probs_fp32


class S21TitanAllSight(nn.Module):
    """Full S21 Titan AllSight pure-neural multimodal listwise ranking network."""

    def __init__(
        self,
        tab_dim: int,
        ple_edges: torch.Tensor | None,
        hidden_dim: int = 0,
        d_model: int = 192,
        n_heads: int = 6,
        n_blocks: int = 2,
        n_loops: int = 3,
        n_streams: int = 4,
        n_experts: int = 6,
        feat_dropout: float = 0.15,
        dropout: float = 0.22,
        sinkhorn_iters: int = SINKHORN_ITERS,
        hidden_dims: tuple[int, ...] | None = None,
        learnable_anchor_scale: bool = True,
    ):
        super().__init__()
        self.tab_dim = int(tab_dim)
        self.hidden_dim = int(hidden_dim)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_blocks = int(n_blocks)
        self.n_loops = int(n_loops)
        self.n_streams = int(n_streams)
        self.n_experts = int(n_experts)

        self.fusion = MultimodalInputFusion(
            tab_dim=tab_dim,
            ple_edges=ple_edges,
            hidden_dim=hidden_dim,
            d_model=d_model,
            feat_dropout=feat_dropout,
            hidden_dropout=dropout,
            hidden_dims=hidden_dims,
        )
        self.stream_init = nn.Parameter(torch.randn(1, 1, n_streams, d_model) * 0.01)

        self.loop_embed = nn.Embedding(n_loops, d_model)
        nn.init.normal_(self.loop_embed.weight, mean=0.0, std=0.15)
        self.loop_gate = nn.Linear(3 * d_model, d_model)
        nn.init.normal_(self.loop_gate.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.loop_gate.bias)
        self.loop_in_norm = RMSNorm(d_model)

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
        item_emb: torch.Tensor,
        item_emb_known: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Build 3-channel pairwise attention bias:
        [same_category, tanh((anchor_i - anchor_j)/2), item_emb_cos(i, j)].
        """
        seq_len = cat.shape[1]
        eye = torch.eye(seq_len, device=cat.device, dtype=torch.bool).unsqueeze(0)
        same_cat = ((cat[:, :, None] == cat[:, None, :]) & (cat[:, :, None] > 0) & ~eye).float()
        a_safe = anchor.float().masked_fill(~mask, 0.0)
        anchor_diff = torch.tanh((a_safe[:, :, None] - a_safe[:, None, :]) * 0.5)

        with torch.autocast(item_emb.device.type, enabled=False):
            emb_f = item_emb.float()
            good = item_emb_known & mask & (emb_f.abs().amax(dim=-1) > 0.0)
            emb_u = F.normalize(emb_f, dim=-1, eps=1e-6)
            cos = torch.matmul(emb_u, emb_u.transpose(1, 2)).clamp(-1.0, 1.0)
            sem_valid = good[:, :, None] & good[:, None, :] & ~eye
            cos = cos.masked_fill(~sem_valid, 0.0)

        legal = mask[:, :, None] & mask[:, None, :]
        pair = torch.stack((same_cat, anchor_diff, cos), dim=-1)
        return pair.masked_fill(~legal.unsqueeze(-1), 0.0)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        return_diagnostics: bool = False,
    ) -> dict[str, object]:
        x_tab = batch["x"]
        x_ple = batch.get("x_ple")
        hidden = batch.get("hidden")
        item_emb = batch["item_emb"]
        item_emb_known = batch["item_emb_known"]
        user_emb = batch["user_emb"]
        user_emb_known = batch["user_emb_known"]
        anchor = batch["anchor"]
        cat = batch["cat"]
        router_feats = batch["router_feats"]
        mask = batch["mask"]

        bsz, seq_len, _ = x_tab.shape
        x_in = self.fusion(
            x_tab, x_ple, hidden, item_emb, item_emb_known, user_emb, user_emb_known, mask
        )
        x_streams = (x_in.unsqueeze(2) + self.stream_init.to(x_in.dtype)).masked_fill(
            ~mask[:, :, None, None], 0.0
        )
        pair_feats = self.build_pair_features(
            cat, anchor, item_emb, item_emb_known, mask
        ).to(x_in.dtype)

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
            out["pair_feats"] = pair_feats
        return out


# ---------------------------------------------------------------------------
# 2. Vectorized Loss: 0.45*ListNet_KL + 0.45*LambdaNDCG@300 + 0.10*PairwiseMargin
# ---------------------------------------------------------------------------


def listnet_kl_softmax_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    idcg_weight: bool = False,
    item_weight: torch.Tensor | None = None,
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
        contribution = qa * (log_q - log_p)
        if item_weight is not None:
            contribution = contribution * item_weight[active].float()
        per_feed = contribution.sum(dim=1)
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
    top_k: int = 10,
    *,
    item_weight: torch.Tensor | None = None,
    feed_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """FP32 LambdaNDCG for binary relevance, including feeds with one click."""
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

        perm = sa.detach().masked_fill(~valid, -torch.inf).argsort(dim=1, descending=True, stable=True)
        ranks = torch.arange(seq_len, device=sa.device)
        order = torch.empty_like(perm)
        order.scatter_(1, perm, ranks.unsqueeze(0).expand_as(order))

        disc = torch.where(
            ranks < top_k,
            1.0 / torch.log2(ranks.float() + 2.0),
            torch.zeros(seq_len, device=sa.device, dtype=torch.float32),
        )
        k_eff = cnt.clamp(max=min(top_k, seq_len))
        idcg = disc.cumsum(0)[k_eff - 1].clamp_min(1e-8)

        d = disc[order]
        pair = ca[:, :, None] & ra[:, None, :]
        delta_ndcg = (d[:, :, None] - d[:, None, :]).abs() / idcg[:, None, None]
        if item_weight is not None:
            w = item_weight[active].float()
            delta_ndcg = delta_ndcg * (w[:, :, None] * w[:, None, :]).sqrt()

        s_safe = sa.masked_fill(~valid, 0.0)
        margin = s_safe[:, :, None] - s_safe[:, None, :]
        # Agent-4 Bug #1 fix: normalize by exact total |delta_ndcg| pair mass (S24:112 formula)
        # so long feeds do not dominate gradients 10-25x over short feeds.
        pair_weights = delta_ndcg.masked_fill(~pair, 0.0)
        pair_loss = F.softplus(-margin) * pair_weights
        per_feed = pair_loss.sum(dim=(1, 2)) / pair_weights.sum(dim=(1, 2)).clamp_min(1e-8)
        if feed_weight is not None:
            wf = feed_weight[active].float()
            return (per_feed * wf).sum() / wf.sum().clamp_min(1e-8)
        return per_feed.mean()


def pairwise_margin_ranking_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    margin: float = PAIRWISE_MARGIN_VAL,
    beta: float = 4.0,
    item_weight: torch.Tensor | None = None,
    feed_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """FP32 smooth pairwise margin loss over ALL (click, non-click) pairs across ranks 1..300.

    Uses the smooth hinge softplus(beta*(m - diff))/beta across the whole feed.
    """
    with torch.autocast(logits.device.type, enabled=False):
        s = logits.float()
        click = (target > 0) & mask
        rest = (target <= 0) & mask
        active = click.any(dim=1) & rest.any(dim=1)
        if not active.any():
            return (s * 0.0).sum()

        sa = s[active]
        ca = click[active]
        ra = rest[active]
        valid = ca | ra
        pair = ca[:, :, None] & ra[:, None, :]

        s_safe = sa.masked_fill(~valid, 0.0)
        diff = s_safe[:, :, None] - s_safe[:, None, :]
        hinge = F.softplus(beta * (margin - diff)) / beta
        if item_weight is not None:
            w = item_weight[active].float()
            hinge = hinge * (w[:, :, None] * w[:, None, :]).sqrt()
        hinge = hinge.masked_fill(~pair, 0.0)
        pair_cnt = pair.float().sum(dim=(1, 2)).clamp_min(1.0)
        per_feed = hinge.sum(dim=(1, 2)) / pair_cnt
        if feed_weight is not None:
            wf = feed_weight[active].float()
            return (per_feed * wf).sum() / wf.sum().clamp_min(1e-8)
        return per_feed.mean()


def moe_load_balance_loss(probs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    with torch.autocast(probs.device.type, enabled=False):
        if not mask.any():
            return (probs.float() * 0.0).sum()
        mean_p = probs.float()[mask].mean(dim=0)
        n_exp = mean_p.shape[0]
        return (float(n_exp) * (mean_p * mean_p).sum() - 1.0).clamp_min(0.0)


def compute_s21_loss(
    out: dict[str, object],
    target: torch.Tensor,
    mask: torch.Tensor,
    loop_weights: tuple[float, ...],
    moe_aux_weight: float = MOE_AUX_WEIGHT,
    listnet_idcg_weight: bool = False,
    lambda_top_k: int = 300,
    item_weight: torch.Tensor | None = None,
    feed_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combined deep-supervised loss:
    0.45 * ListNet_KL + 0.45 * LambdaNDCG@300 + 0.10 * PairwiseMargin + MoE load-balance aux.
    """
    loop_logits: list[torch.Tensor] = out["loop_logits"]  # type: ignore[assignment]
    loop_probs: list[torch.Tensor] = out["loop_probs"]    # type: ignore[assignment]
    require(len(loop_logits) == len(loop_weights), "loop_logits and loop_weights length mismatch")

    total_w = float(sum(loop_weights))
    rank_loss = loop_logits[-1].new_zeros(())
    aux_loss = loop_logits[-1].new_zeros(())
    last_kl = 0.0
    last_lam = 0.0
    last_pm = 0.0

    for w, logits_r, probs_r in zip(loop_weights, loop_logits, loop_probs, strict=True):
        kl_r = listnet_kl_softmax_loss(logits_r, target, mask, idcg_weight=listnet_idcg_weight, item_weight=item_weight, feed_weight=feed_weight)
        lam_r = lambda_ndcg_top10_pairwise_loss(logits_r, target, mask, top_k=lambda_top_k, item_weight=item_weight, feed_weight=feed_weight)
        pm_r = pairwise_margin_ranking_loss(logits_r, target, mask, margin=PAIRWISE_MARGIN_VAL, item_weight=item_weight, feed_weight=feed_weight)
        rank_loss = rank_loss + (w / total_w) * (0.45 * kl_r + 0.45 * lam_r + 0.10 * pm_r)
        aux_loss = aux_loss + (1.0 / len(loop_weights)) * moe_load_balance_loss(probs_r, mask)
        last_kl = float(kl_r.detach())
        last_lam = float(lam_r.detach())
        last_pm = float(pm_r.detach())

    total = rank_loss + moe_aux_weight * aux_loss
    return total, {
        "total": float(total.detach()),
        "rank": float(rank_loss.detach()),
        "listnet_kl": last_kl,
        "lambda_ndcg": last_lam,
        "pairwise_margin": last_pm,
        "moe_aux": float(aux_loss.detach()),
    }


# ---------------------------------------------------------------------------
# 3. Fit-Only Scalers, Fit-Only PLE Selector & Quantile Bin Edges
# ---------------------------------------------------------------------------


@dataclass
class RobustScaler:
    median: np.ndarray
    scale: np.ndarray
    clip: float = 6.0

    @classmethod
    def fit(cls, x_fit: np.ndarray, clip: float = 6.0, chunk_cols: int = 32) -> "RobustScaler":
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


def select_ple_columns_and_edges(
    train_sub: s19g.Subset,
    k_ple: int,
    n_bins: int,
    *,
    smoke: bool,
    lgb_threads: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly fit-only selection of top-K highest-gain numeric features + quantile PLE edges.

    LightGBM is used ONLY on fit-fold rows to pick feature indices and is discarded immediately
    (zero trees in model or inference).
    """
    import lightgbm as lgb

    n_rows, n_cols = train_sub.x.shape
    require(n_rows > 0 and n_cols > 0 and n_bins >= 2, "invalid input for PLE fitting")
    if k_ple <= 0:
        return np.empty(0, dtype=np.int64), np.empty((0, n_bins + 1), dtype=np.float32)

    # Identify non-degenerate columns strictly on fit rows.
    eligible: list[int] = []
    for c in range(n_cols):
        col = train_sub.x[:, c]
        fin = np.isfinite(col)
        if not fin.any():
            continue
        v = col[fin]
        if float(np.max(v)) - float(np.min(v)) > 1e-8:
            eligible.append(c)

    require(len(eligible) > 0, "no non-constant finite columns available for PLE")
    k_eff = min(int(k_ple), len(eligible))

    model = lgb.LGBMRanker(
        objective="lambdarank",
        importance_type="gain",
        n_estimators=60,
        num_leaves=31,
        colsample_bytree=0.4,
        subsample=0.8,
        subsample_freq=1,
        learning_rate=0.05,
        min_child_samples=4 if smoke else 80,
        max_bin=63,
        label_gain=[0, 1],
        random_state=seed,
        n_jobs=max(1, lgb_threads),
        verbosity=-1,
        force_col_wise=True,
    )
    model.fit(train_sub.x, train_sub.y, group=train_sub.length, init_score=train_sub.anchor)
    gains = np.asarray(model.feature_importances_, dtype=np.float64)
    del model
    require(len(gains) == n_cols and np.isfinite(gains).all(), "invalid fit-only PLE gain vector")

    # Sort eligible columns deterministically by (-gain, col_index).
    ranked = sorted(eligible, key=lambda idx: (-gains[idx], idx))
    ple_cols = np.asarray(ranked[:k_eff], dtype=np.int64)

    q_grid = np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float64)
    edges = np.empty((k_eff, n_bins + 1), dtype=np.float32)
    for j, col_idx in enumerate(ple_cols):
        col = train_sub.x[:, col_idx]
        v = col[np.isfinite(col)].astype(np.float64, copy=False)
        q = np.quantile(v, q_grid)
        # Ensure non-decreasing float32 edges.
        q32 = np.maximum.accumulate(q.astype(np.float32))
        edges[j] = q32

    require(np.isfinite(edges).all() and bool((edges[:, 1:] >= edges[:, :-1]).all()),
            "fitted PLE quantile edges failed monotonicity/finiteness check")
    return ple_cols, edges


# ---------------------------------------------------------------------------
# 4. Data Loading: Extra Panels, Hidden NPZ Panels, User Embeddings, Router
# ---------------------------------------------------------------------------


def parse_extra_panel_spec(spec: str) -> tuple[str | None, str]:
    head, sep, cols = spec.partition("#")
    if "=" in head:
        name, _, raw_path = head.partition("=")
        if name and raw_path and "/" not in name and "\\" not in name:
            return name.strip(), f"{raw_path.strip()}#{cols}" if sep else raw_path.strip()
    return None, spec.strip()


def inspect_panel_columns(selector: str) -> list[str]:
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
            f"extra panel column count mismatch on {split}: {extras[split].shape[1]} vs {len(col_names)}",
        )
    return extras, receipts, col_names


def load_hidden_panels(
    hidden_specs: list[str],
    layouts: dict,
    *,
    fixture: bool = False,
) -> tuple[dict[str, np.ndarray], dict, list[str]]:
    """Load repeatable --hidden-npz NAME=PATH exported by s21_export_hidden.py.

    Keeps concatenated hidden features in float16 on host RAM (~1.1 GB for 2x65 cols across Val+Test)
    and verifies sibling manifest + SHA256 + canonical Val/Test key hashes.
    """
    if not hidden_specs:
        return (
            {s: np.empty((len(lo.feed), 0), dtype=np.float16) for s, lo in layouts.items()},
            {},
            [],
        )

    parts = {s: [] for s in layouts}
    receipts: dict[str, dict] = {}
    all_cols: list[str] = []
    seen_names: set[str] = set()
    seen_cols: set[str] = set()

    for spec in hidden_specs:
        name, sep, raw_path = spec.partition("=")
        require(bool(sep) and bool(name.strip()) and bool(raw_path.strip()),
                f"expected --hidden-npz NAME=PATH, got {spec!r}")
        name = name.strip()
        require(name not in seen_names, f"duplicate --hidden-npz name: {name}")
        seen_names.add(name)

        path = Path(raw_path.strip())
        require(path.is_file() and path.suffix.lower() == ".npz", f"hidden NPZ not found: {path}")

        cand_manifests = [path.with_name(f"{path.stem}_manifest.json"), path.with_name("s21_hidden_manifest.json")]
        manifest_path = next((p for p in cand_manifests if p.is_file()), None)
        require(manifest_path is not None, f"{name}: missing sibling hidden manifest for {path.name}")
        record = json.loads(manifest_path.read_bytes())
        require(
            record.get("status") == "COMPLETE"
            and record.get("external_teacher") is False
            and record.get("slot_policy", "slot1_clean") == "slot1_clean"
            and record.get("training_complete", True) is True
            and record.get("test_labels_read") is False
            and record.get("val_labels_read", False) is False
            and int(record.get("training_updates_on_val", 0)) == 0
            and (fixture or not record.get("fixture")),
            f"{name}: hidden panel manifest failed clean label-free provenance",
        )
        require(
            record.get("files", {}).get(path.name) == sha(path),
            f"{name}: hidden NPZ SHA256 does not match manifest",
        )

        with np.load(path, allow_pickle=False) as pack:
            cols = [str(c) for c in pack["columns"]]
            require(len(cols) >= 1 and len(set(cols)) == len(cols), f"{name}: invalid hidden columns")
            # Prefix if duplicate column names across two hidden files.
            tagged_cols = [c if c not in seen_cols else f"{name}__{c}" for c in cols]
            for split, lo in layouts.items():
                kfield = f"{split}_keys_sha256"
                require(
                    kfield in pack and str(pack[kfield].item()) == key_sha(*lo.keys),
                    f"{name}: {split} canonical keys_sha256 mismatch",
                )
                arr = pack[split]
                require(
                    arr.shape == (len(lo.feed), len(cols)) and np.isfinite(arr).all(),
                    f"{name}: invalid {split} hidden array shape {arr.shape} or nonfinite values",
                )
                parts[split].append(arr.astype(np.float16, copy=False))

        seen_cols.update(tagged_cols)
        all_cols.extend(tagged_cols)
        receipts[name] = {
            "file": path.name,
            "sha256": sha(path),
            "manifest": manifest_path.name,
            "manifest_sha256": sha(manifest_path),
            "arm": record.get("arm"),
            "stage": record.get("stage"),
            "columns": len(cols),
        }

    out = {s: np.ascontiguousarray(np.concatenate(parts[s], axis=1), dtype=np.float16) for s in layouts}
    return out, receipts, all_cols


def read_user_embeddings(pack_vt: Path, split: str, layout) -> tuple[np.ndarray, np.ndarray]:
    """Read feed-level 128d int8 user_embeddings from pack2-vt aligned to canonical layout feeds."""
    prefix = f"{split}__" if (pack_vt / f"{split}__c_off.npy").is_file() else ""
    folder = pack_vt if prefix else (pack_vt / split)
    feed_path = folder / f"{prefix}feed_id.npy"
    u_path = folder / f"{prefix}u_emb.npy"
    require(feed_path.is_file() and u_path.is_file(), f"missing {u_path} or {feed_path} in pack2-vt")
    feed_ids = np.load(feed_path, mmap_mode="r", allow_pickle=False)
    u_raw = np.load(u_path, mmap_mode="r", allow_pickle=False)
    order = np.argsort(feed_ids, kind="stable")
    require(
        np.array_equal(feed_ids[order], layout.feed[layout.left]),
        f"{split}: pack2-vt u_emb feed_id alignment mismatch",
    )
    u_emb = np.ascontiguousarray(u_raw[order], dtype=np.int8)
    require(u_emb.shape == (len(layout.left), 128), f"{split}: unexpected u_emb shape {u_emb.shape}")
    u_known = np.any(u_emb != 0, axis=1)
    return u_emb, u_known


def extract_has_lou2(
    extras: dict[str, np.ndarray],
    col_names: list[str],
    layouts: dict,
) -> tuple[dict[str, np.ndarray], str]:
    """Locate binary has_lou2 (or LOU v3/v1 fallback) indicator for the MoE router."""
    lower_map = {c.lower(): idx for idx, c in enumerate(col_names)}

    for candidate in ("lou2_has_any", "has_lou2", "lou2_has_t1s1", "lou3_has_any", "has_lou_hist"):
        if candidate in lower_map:
            idx = lower_map[candidate]
            out = {
                s: np.where(np.isfinite(extras[s][:, idx]), extras[s][:, idx], 0.0).astype(np.float32)
                for s in layouts
            }
            return out, col_names[idx]

    for idx, c in enumerate(col_names):
        cl = c.lower()
        if ("lou2" in cl or "lou3" in cl) and "has" in cl:
            out = {
                s: np.where(np.isfinite(extras[s][:, idx]), extras[s][:, idx], 0.0).astype(np.float32)
                for s in layouts
            }
            return out, col_names[idx]

    for idx, c in enumerate(col_names):
        cl = c.lower()
        if cl.startswith("lou2_") or cl.startswith("lou3_"):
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
    """Build exact 7D regime routing tensor per candidate row:
    [log1p_feed_len, log1p_hist_len_proxy, anchor_z, anchor_rank_pct,
     rc_is_top1_in_cat, has_lou2, cold_flag].
    """
    lo = cand.layout
    log_feed_len = np.repeat(np.log1p(lo.length.astype(np.float32)), lo.length)
    log_hist_len = np.repeat(np.log1p(cand.history.astype(np.float32)), lo.length)
    anchor_rank_pct, _ = s19l.per_score(anchor, cand.cat, lo.left, lo.length)
    rc_out, _ = s19g._rc_cat_and_top40(anchor, cand.cat, lo.left, lo.length)
    rc_is_top1_in_cat = rc_out[:, 4]
    cold_flag = cand.unseen.astype(np.float32)

    router = np.column_stack(
        (
            log_feed_len,
            log_hist_len,
            anchor.astype(np.float32, copy=False),
            anchor_rank_pct.astype(np.float32, copy=False),
            rc_is_top1_in_cat.astype(np.float32, copy=False),
            has_lou2.astype(np.float32, copy=False),
            cold_flag,
        )
    ).astype(np.float32)
    require(router.shape == (len(lo.feed), len(ROUTER_FEATURE_NAMES)) and np.isfinite(router).all(),
            "nonfinite 7D MoE router features")
    return router


@dataclass
class SplitStore:
    """Compact indexed container for fast GPU/CPU feed batching of fit/watch/held/test."""

    x: np.ndarray
    x_ple: np.ndarray | None
    hidden: np.ndarray | None
    item_emb: np.ndarray          # (N_rows, 128) int8 contiguous
    item_emb_known: np.ndarray    # (N_rows,) bool
    user_emb: np.ndarray          # (N_feeds, 128) int8 contiguous
    user_emb_known: np.ndarray    # (N_feeds,) bool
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
        ie_b = self.item_emb[rows]
        iek_b = self.item_emb_known[rows]
        ue_b = self.user_emb[local_ids]
        uek_b = self.user_emb_known[local_ids]
        a_b = self.anchor[rows]
        c_b = self.cat[rows]
        r_b = self.router[rows]
        ple_b = self.x_ple[rows] if self.x_ple is not None else None
        hid_b = self.hidden[rows] if self.hidden is not None else None

        if not mask.all():
            x_b = x_b.copy()
            ie_b = ie_b.copy()
            iek_b = iek_b.copy()
            a_b = a_b.copy()
            c_b = c_b.copy()
            r_b = r_b.copy()
            x_b[~mask] = 0.0
            ie_b[~mask] = 0
            iek_b[~mask] = False
            a_b[~mask] = 0.0
            c_b[~mask] = 0
            r_b[~mask] = 0.0
            if ple_b is not None:
                ple_b = ple_b.copy()
                ple_b[~mask] = 0.0
            if hid_b is not None:
                hid_b = hid_b.copy()
                hid_b[~mask] = 0.0

        tensors: dict[str, torch.Tensor] = {
            "x": torch.as_tensor(x_b, device=device),
            "item_emb": torch.as_tensor(ie_b, device=device),
            "item_emb_known": torch.as_tensor(iek_b, device=device),
            "user_emb": torch.as_tensor(ue_b, device=device),
            "user_emb_known": torch.as_tensor(uek_b, device=device),
            "anchor": torch.as_tensor(a_b, device=device),
            "cat": torch.as_tensor(c_b, device=device),
            "router_feats": torch.as_tensor(r_b, device=device),
            "mask": torch.as_tensor(mask, device=device),
        }
        if ple_b is not None:
            tensors["x_ple"] = torch.as_tensor(ple_b, device=device)
        if hid_b is not None:
            tensors["hidden"] = torch.as_tensor(hid_b, device=device)
        if self.y is not None:
            y_b = self.y[rows]
            if not mask.all():
                y_b = y_b.copy()
                y_b[~mask] = 0
            tensors["target"] = torch.as_tensor(y_b, device=device)
        if self.feed_weight is not None:
            tensors["feed_weight"] = torch.as_tensor(self.feed_weight[local_ids], device=device)
        return tensors, rows


def gather_item_embeddings(cand: s19l.Candidates, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gather contiguous (len(rows), 128) int8 item embeddings once per SplitStore (~108 MB for fit)."""
    eids = cand.embedding_rows[rows]
    n_tab = len(cand.embeddings)
    known = (eids >= 0) & (eids < n_tab)
    out = np.zeros((len(rows), 128), dtype=np.int8)
    if known.any():
        out[known] = cand.embeddings[eids[known]]
    return out, known


def build_split_store(
    matrix: s19g.Matrix,
    cand: s19l.Candidates,
    user_emb_split: tuple[np.ndarray, np.ndarray],
    hidden_split: np.ndarray,
    router_raw: np.ndarray,
    feed_ids: np.ndarray,
    scaler: RobustScaler,
    router_scaler: MeanStdScaler,
    hidden_scaler: MeanStdScaler | None,
    ple_cols: np.ndarray,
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

    raw_x = x_override if x_override is not None else matrix.x[rows]
    x_ple = np.ascontiguousarray(raw_x[:, ple_cols], dtype=np.float32) if len(ple_cols) > 0 else None
    x_norm = scaler.transform(raw_x, inplace=(x_override is None))
    r_norm = router_scaler.transform(router_raw[rows])

    if hidden_split.shape[1] > 0:
        require(hidden_scaler is not None, "hidden_scaler required when hidden features are present")
        hid_norm = hidden_scaler.transform(hidden_split[rows]).astype(np.float16, copy=False)
    else:
        hid_norm = None

    item_emb, item_emb_known = gather_item_embeddings(cand, rows)
    u_all, u_known_all = user_emb_split
    user_emb = np.ascontiguousarray(u_all[feed_ids], dtype=np.int8)
    user_emb_known = np.ascontiguousarray(u_known_all[feed_ids], dtype=np.bool_)

    y_arr = lo.y[rows] if (include_y and lo.y is not None) else None
    return SplitStore(
        x=x_norm,
        x_ple=x_ple,
        hidden=hid_norm,
        item_emb=item_emb,
        item_emb_known=item_emb_known,
        user_emb=user_emb,
        user_emb_known=user_emb_known,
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
    """FP32 Exponential Moving Average over model parameters (buffers copied exact)."""

    def __init__(self, model: nn.Module, decay: float = EMA_DECAY_DEFAULT):
        self.decay = float(decay)
        self.updates = 0
        self.param_keys = {k for k, _ in model.named_parameters()}
        self.shadow = {k: v.detach().float().clone() if k in self.param_keys else v.detach().clone()
                       for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for k, v in model.state_dict().items():
            if k in self.param_keys and v.dtype.is_floating_point:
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
    model: nn.Module,
    store: SplitStore,
    device: torch.device,
    batch_feeds: int,
    pair_budget: int,
) -> tuple[list[np.ndarray], np.ndarray]:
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
        if model.n_experts:
            probs_last = out["loop_probs"][-1][batch["mask"]].float().cpu().numpy()  # type: ignore[index]
            expert_sum += probs_last.sum(axis=0, dtype=np.float64)
            active_tokens += len(probs_last)

    for r, arr in enumerate(preds):
        require(np.isfinite(arr).all(), f"nonfinite predictions in loop {r + 1}")
    expert_mean = (expert_sum / max(active_tokens, 1)).astype(np.float64)
    return preds, expert_mean


@torch.inference_mode()
def predict_streaming_chunks(
    models_and_states: list[tuple[nn.Module, dict[str, torch.Tensor]]],
    matrix: s19g.Matrix,
    cand: s19l.Candidates,
    user_emb_split: tuple[np.ndarray, np.ndarray],
    hidden_split: np.ndarray,
    router_raw: np.ndarray,
    feed_ids: np.ndarray,
    scaler: RobustScaler,
    router_scaler: MeanStdScaler,
    hidden_scaler: MeanStdScaler | None,
    ple_cols: np.ndarray,
    device: torch.device,
    batch_feeds: int,
    pair_budget: int,
    *,
    chunk_feeds: int = 1024,
) -> tuple[list[np.ndarray], np.ndarray]:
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
            matrix,
            cand,
            user_emb_split,
            hidden_split,
            router_raw,
            sub_feeds,
            scaler,
            router_scaler,
            hidden_scaler,
            ple_cols,
            include_y=False,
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
    model: nn.Module,
    watch_store: SplitStore,
    device: torch.device,
    batch_feeds: int,
    pair_budget: int,
) -> list[float]:
    require(watch_store.y is not None, "watch store requires targets")
    loop_preds, _ = predict_store_all_loops(model, watch_store, device, batch_feeds, pair_budget)
    ndcgs = []
    for pred in loop_preds:
        vals = compute_ndcg_per_feed(pred, watch_store.y, watch_store.left, watch_store.length)
        require(np.isfinite(vals).any(), "watch set has no clickable feeds")
        ndcgs.append(float(np.nanmean(vals)))
    return ndcgs


def _make_model(
    tab_dim: int,
    ple_edges_np: np.ndarray,
    hidden_dim: int,
    cfg: argparse.Namespace,
    device: torch.device,
) -> nn.Module:
    recipe = getattr(cfg, "recipe", None)
    if recipe is not None:
        return recipe.make_model(tab_dim, ple_edges_np, hidden_dim, cfg).to(device)
    n_heads = resolve_heads(cfg.d_model, cfg.heads)
    ple_edges_t = torch.from_numpy(ple_edges_np) if len(ple_edges_np) > 0 else None
    hidden_dims = getattr(cfg, "_hidden_dims", None)
    if hidden_dims is not None and sum(hidden_dims) != hidden_dim:
        hidden_dims = None
    return S21TitanAllSight(
        tab_dim=tab_dim,
        ple_edges=ple_edges_t,
        hidden_dim=hidden_dim,
        d_model=cfg.d_model,
        n_heads=n_heads,
        n_blocks=cfg.blocks,
        n_loops=cfg.loops,
        n_streams=cfg.streams,
        n_experts=cfg.experts,
        feat_dropout=cfg.feat_dropout,
        dropout=cfg.dropout,
        sinkhorn_iters=SINKHORN_ITERS,
        hidden_dims=hidden_dims,
        learnable_anchor_scale=bool(getattr(cfg, "learnable_anchor_scale", True)),
    ).to(device)


def train_one_seed(
    fit_store: SplitStore,
    watch_store: SplitStore,
    ple_edges_np: np.ndarray,
    cfg: argparse.Namespace,
    device: torch.device,
    seed: int,
    scope_tag: str,
) -> tuple[dict[str, torch.Tensor], dict]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    hidden_dim = 0 if fit_store.hidden is None else int(fit_store.hidden.shape[1])
    model = _make_model(fit_store.x.shape[1], ple_edges_np, hidden_dim, cfg, device)
    eval_model = _make_model(fit_store.x.shape[1], ple_edges_np, hidden_dim, cfg, device)
    recipe = getattr(cfg, "recipe", None)
    loss_fn = compute_s21_loss if recipe is None else recipe.loss

    param_groups = make_param_groups(model, cfg.weight_decay)
    opt = torch.optim.AdamW(param_groups, lr=cfg.lr, betas=(0.9, 0.99))
    ema = ModelEMA(model, decay=cfg.ema_decay)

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
        loss_sum = kl_sum = lam_sum = pm_sum = 0.0
        n_batches = 0

        for ids in batches:
            batch, _ = fit_store.make_batch(ids, device)
            opt.zero_grad(set_to_none=True)
            ctx, _ = _amp_context(device)
            with ctx:
                out = model(batch)
                fw = batch.get("feed_weight")
                loss_kw = {"listnet_idcg_weight": bool(getattr(cfg, "listnet_idcg_weight", False))}
                if fw is not None:
                    loss_kw["feed_weight"] = fw
                loss, parts = loss_fn(out, batch["target"], batch["mask"], loop_w, **loss_kw)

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
            lam_sum += parts["lambda_ndcg"]
            pm_sum += parts["pairwise_margin"]
            n_batches += 1

        apply_state_to_model(eval_model, ema.shadow, device)
        watch_ndcgs = evaluate_watch_ndcg(eval_model, watch_store, device, cfg.batch_feeds, cfg.pair_budget)
        score = watch_ndcgs[-1]
        ep_sec = round(time.monotonic() - t_ep, 2)
        rec = {
            "epoch": epoch,
            "train_loss": round(loss_sum / max(n_batches, 1), 6),
            "listnet_kl": round(kl_sum / max(n_batches, 1), 6),
            "lambda_ndcg": round(lam_sum / max(n_batches, 1), 6),
            "pairwise_margin": round(pm_sum / max(n_batches, 1), 6),
            "watch_loop_ndcg": [round(v, 6) for v in watch_ndcgs],
            "watch_ndcg": round(score, 6),
            "lr": float(opt.param_groups[0]["lr"]),
            "seconds": ep_sec,
        }
        if recipe is None:
            rec["alpha"] = round(float(eval_model.moe_head.alpha.detach().cpu()), 5)
            rec["b2_res"] = round(float(eval_model.fusion.b2_res_scale.detach().cpu()), 5)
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
            tag = "S21" if recipe is None else recipe.label
            native = f"alpha={rec['alpha']:+.4f} b2={rec['b2_res']:+.3f} " if recipe is None else ""
            print(
                f"{tag}_EPOCH scope={scope_tag} seed={seed} ep={epoch:02d}/{cfg.epochs} "
                f"loss={rec['train_loss']:.4f} watch[{loops_str}] best={best_ndcg:.5f}@{best_epoch} "
                f"{native}({ep_sec:.1f}s)",
                flush=True,
            )

        if stalls >= cfg.patience:
            break

    require(best_state is not None and best_epoch >= 1, "S21 failed to select a valid EMA checkpoint")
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
# 6. Per-Scope Fit-Only Pipeline (5-Fold OOF + Optional EX01 Clean PL Scope)
# ---------------------------------------------------------------------------


def prepare_scope_fit_artifacts(
    val_mat: s19g.Matrix,
    test_mat: s19g.Matrix,
    val_cand: s19l.Candidates,
    val_user_emb: tuple[np.ndarray, np.ndarray],
    val_hidden: np.ndarray,
    val_router_raw: np.ndarray,
    folds: np.ndarray,
    blocked: frozenset[int],
    cfg: argparse.Namespace,
    lgb_threads: int,
) -> dict:
    """Strictly fit-only preparation for an arbitrary blocked fold set (single fold or EX01).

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

    scope_mask_bits = sum(1 << i for i in blocked)
    train_sub = s19g.subset(val_mat, fit, cfg)
    val_scope, test_scope = val_mat, test_mat
    stock_select_info = None
    select_k = int(cfg.stock_select_top or 0)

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
            print(
                f"S21_STOCK_SELECT blocked={sorted(blocked)} {before_stock} -> {len(chosen_cols)} "
                f"(total={own_width + len(chosen_cols)})",
                flush=True,
            )

    # Strictly fit-only PLE top-K feature selection + quantile edges.
    ple_cols, ple_edges = select_ple_columns_and_edges(
        train_sub,
        k_ple=int(cfg.ple_top_k),
        n_bins=int(cfg.ple_bins),
        smoke=bool(getattr(cfg, "fixture", False)),
        lgb_threads=lgb_threads,
        seed=SEED_BASE + 700 + scope_mask_bits,
    )

    # Strictly fit-only scalers (tabular RobustScaler, router MeanStdScaler, hidden MeanStdScaler).
    fit_rows = s19g.feed_rows(val_scope.lo, fit)
    scaler = RobustScaler.fit(train_sub.x, clip=6.0)
    router_scaler = MeanStdScaler.fit(val_router_raw[fit_rows], clip=6.0)
    hidden_scaler = (
        MeanStdScaler.fit(val_hidden[fit_rows].astype(np.float32), clip=6.0)
        if val_hidden.shape[1] > 0
        else None
    )

    fit_store = build_split_store(
        val_scope,
        val_cand,
        val_user_emb,
        val_hidden,
        val_router_raw,
        fit,
        scaler,
        router_scaler,
        hidden_scaler,
        ple_cols,
        x_override=train_sub.x,
        include_y=True,
        feed_weight=train_sub.feed_weight,
    )
    watch_store = build_split_store(
        val_scope,
        val_cand,
        val_user_emb,
        val_hidden,
        val_router_raw,
        watch,
        scaler,
        router_scaler,
        hidden_scaler,
        ple_cols,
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
        "hidden_scaler": hidden_scaler,
        "ple_cols": ple_cols,
        "ple_edges": ple_edges,
        "fit_store": fit_store,
        "watch_store": watch_store,
        "stock_select": stock_select_info,
    }


def run_scope(
    data: dict[str, s19g.Matrix],
    candidates: dict[str, s19l.Candidates],
    user_embs: dict[str, tuple[np.ndarray, np.ndarray]],
    hiddens: dict[str, np.ndarray],
    routers: dict[str, np.ndarray],
    folds: np.ndarray,
    blocked: frozenset[int],
    cfg: argparse.Namespace,
    device: torch.device,
    lgb_threads: int,
) -> dict:
    """Run one complete user-disjoint scope (single outer fold or EX01={0,1})."""
    t0 = time.monotonic()
    scope_tag = "ex" + "".join(str(i) for i in sorted(blocked))
    scope_seed_off = 1009 * sum(1 << i for i in blocked)

    prep = prepare_scope_fit_artifacts(
        data["val"],
        data["test"],
        candidates["val"],
        user_embs["val"],
        hiddens["val"],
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
    hidden_scaler = prep["hidden_scaler"]
    ple_cols = prep["ple_cols"]
    ple_edges = prep["ple_edges"]
    val_scope = prep["val_scope"]
    test_scope = prep["test_scope"]
    held = prep["held"]
    allowed = prep["allowed"]

    seed_states: list[dict[str, torch.Tensor]] = []
    seed_infos: list[dict] = []
    for seed in cfg.seeds:
        best_state, sinfo = train_one_seed(
            fit_store,
            watch_store,
            ple_edges,
            cfg,
            device,
            seed=int(seed) + scope_seed_off,
            scope_tag=scope_tag,
        )
        seed_states.append(best_state)
        seed_infos.append(sinfo)

    # Optional 4-fold outer refit at outer_refit_scale * best_epoch (strictly disjoint from held!).
    outer_refit_scale = float(getattr(cfg, "outer_refit_scale", 0.0) or 0.0)
    outer_refit_steps = 0
    if outer_refit_scale > 0.0:
        allowed_sub = s19g.subset(val_scope, allowed, cfg)
        allowed_rows = s19g.feed_rows(val_scope.lo, allowed)
        scaler = RobustScaler.fit(allowed_sub.x, clip=6.0)
        router_scaler = MeanStdScaler.fit(routers["val"][allowed_rows], clip=6.0)
        hidden_scaler = (
            MeanStdScaler.fit(hiddens["val"][allowed_rows].astype(np.float32), clip=6.0)
            if hiddens["val"].shape[1] > 0
            else None
        )
        allowed_store = build_split_store(
            val_scope,
            candidates["val"],
            user_embs["val"],
            hiddens["val"],
            routers["val"],
            allowed,
            scaler,
            router_scaler,
            hidden_scaler,
            ple_cols,
            x_override=allowed_sub.x,
            include_y=True,
            feed_weight=allowed_sub.feed_weight,
        )
        refit_states: list[dict[str, torch.Tensor]] = []
        for seed, sinfo in zip(cfg.seeds, seed_infos, strict=True):
            ep_rf = max(1, min(int(cfg.epochs), int(round(int(sinfo["best_epoch"]) * outer_refit_scale))))
            rf_state, rf_info = train_one_seed_fixed_epochs(
                allowed_store,
                ple_edges,
                cfg,
                device,
                seed=int(seed) + scope_seed_off + 77,
                refit_epochs=ep_rf,
                scope_tag=f"{scope_tag}_outer",
            )
            sinfo["outer_refit_epochs"] = int(ep_rf)
            sinfo["outer_refit_steps"] = int(rf_info["optimizer_steps"])
            outer_refit_steps += int(rf_info["optimizer_steps"])
            refit_states.append(rf_state)
        seed_states = refit_states
        del allowed_store, allowed_sub

    hidden_dim = int(hiddens["val"].shape[1])
    infer_model = _make_model(fit_store.x.shape[1], ple_edges, hidden_dim, cfg, device)
    models_and_states = [(infer_model, st) for st in seed_states]

    held_loops, held_expert_probs = predict_streaming_chunks(
        models_and_states,
        val_scope,
        candidates["val"],
        user_embs["val"],
        hiddens["val"],
        routers["val"],
        held,
        scaler,
        router_scaler,
        hidden_scaler,
        ple_cols,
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
        user_embs["test"],
        hiddens["test"],
        routers["test"],
        all_test_feeds,
        scaler,
        router_scaler,
        hidden_scaler,
        ple_cols,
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
            f"S21_SCOPE_DONE scope={scope_tag} held_ndcg[{lstr}] "
            f"experts={[round(float(x), 3) for x in held_expert_probs]} ({fold_sec:.1f}s)",
            flush=True,
        )

    stock_sel_report = None
    if prep["stock_select"] is not None:
        stock_sel_report = {k: v for k, v in prep["stock_select"].items() if k != "chosen_cols"}

    val_label_rows = int(val_scope.lo.length[allowed].sum())
    opt_steps = sum(int(s["optimizer_steps"]) for s in seed_infos) + outer_refit_steps

    result = {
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
        "hidden_mean": None if hidden_scaler is None else hidden_scaler.mean,
        "hidden_std": None if hidden_scaler is None else hidden_scaler.std,
        "ple_cols": ple_cols,
        "ple_edges": ple_edges,
        "chosen_stock_cols": None if prep["stock_select"] is None else prep["stock_select"]["chosen_cols"],
        "optimizer_steps": opt_steps,
        "val_label_rows": val_label_rows,
        "record": {
            "scope": scope_tag,
            "excluded": sorted(blocked),
            "fit_folds": sorted(FOLDS - blocked),
            "fit_feeds": int(len(prep["fit"])),
            "watch_feeds": int(len(prep["watch"])),
            "outer_refit_feeds": int(len(allowed)),
            "outer_refit": (
                {
                    "scale": float(outer_refit_scale),
                    "feeds": int(len(allowed)),
                    "steps": int(outer_refit_steps),
                    "epochs_per_seed": [int(s["outer_refit_epochs"]) for s in seed_infos],
                }
                if outer_refit_scale > 0.0
                else None
            ),
            "val_label_rows": val_label_rows,
            "held_feeds": int(len(held)),
            "test_rows": 0,
            "tab_dim": int(fit_store.x.shape[1]),
            "ple_k": int(len(ple_cols)),
            "ple_bins": int(cfg.ple_bins),
            "hidden_dim": hidden_dim,
            "stock_select": stock_sel_report,
            "held_loop_ndcg": [round(v, 6) for v in held_loop_ndcg],
            "held_expert_usage": [round(float(x), 4) for x in held_expert_probs],
            "test_expert_usage": [round(float(x), 4) for x in test_expert_probs],
            "optimizer_steps": opt_steps,
            "pure_neural": True,
            "trees_in_inference": 0,
            "seeds": seed_infos,
            "seconds": fold_sec,
        },
    }
    del fit_store, watch_store, infer_model, seed_states
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def train_one_seed_fixed_epochs(
    fit_store: SplitStore,
    ple_edges_np: np.ndarray,
    cfg: argparse.Namespace,
    device: torch.device,
    seed: int,
    refit_epochs: int,
    scope_tag: str = "fullrefit",
) -> tuple[dict[str, torch.Tensor], dict]:
    """Train one seed on 100%-Val for fixed CV-median epochs (no watch ES, returns final EMA state)."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    hidden_dim = 0 if fit_store.hidden is None else int(fit_store.hidden.shape[1])
    model = _make_model(fit_store.x.shape[1], ple_edges_np, hidden_dim, cfg, device)
    recipe = getattr(cfg, "recipe", None)
    loss_fn = compute_s21_loss if recipe is None else recipe.loss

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
    for _epoch in range(1, int(refit_epochs) + 1):
        model.train()
        batches = s19l.groups(fit_store.length, local_fit_ids, cfg.batch_feeds, cfg.pair_budget, rng=rng)
        for ids in batches:
            batch, _ = fit_store.make_batch(ids, device)
            opt.zero_grad(set_to_none=True)
            ctx, _ = _amp_context(device)
            with ctx:
                out = model(batch)
                fw = batch.get("feed_weight")
                loss_kw = {"listnet_idcg_weight": bool(getattr(cfg, "listnet_idcg_weight", False))}
                if fw is not None:
                    loss_kw["feed_weight"] = fw
                loss, _ = loss_fn(out, batch["target"], batch["mask"], loop_w, **loss_kw)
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
    return final_state, {"seed": seed, "scope": scope_tag, "epochs": int(refit_epochs), "optimizer_steps": optimizer_steps}


def run_full_refit_scope(
    data: dict[str, s19g.Matrix],
    candidates: dict[str, s19l.Candidates],
    user_embs: dict[str, tuple[np.ndarray, np.ndarray]],
    hiddens: dict[str, np.ndarray],
    routers: dict[str, np.ndarray],
    refit_epochs: int,
    cfg: argparse.Namespace,
    device: torch.device,
    lgb_threads: int,
) -> dict:
    """100%-Val full refit on all 5/5 folds for Test prediction (strictly post-OOF)."""
    val_mat, test_mat = data["val"], data["test"]
    allowed_all = mutant_utils.full_refit_eligible_feeds(val_mat.lo, latest_only=bool(cfg.latest_only))
    d2_w = float(getattr(cfg, "fullrefit_day2_weight", mutant_utils.DEFAULT_FULLREFIT_DAY2_WEIGHT))
    train_sub = s19g.subset(val_mat, allowed_all, cfg, day2_weight=d2_w)
    val_scope, test_scope = val_mat, test_mat
    select_k = int(cfg.stock_select_top or 0)
    rf_seed_bits = 99991

    if select_k > 0 and isinstance(val_mat.x, s19g.StockProjection) and len(val_mat.x.columns) > select_k:
        own_width = val_mat.x.own.shape[1]
        sel_cfg = argparse.Namespace(
            smoke=bool(getattr(cfg, "fixture", False)),
            feed_weight_mode=getattr(cfg, "feed_weight_mode", "uniform"),
            lgbm_trunc=300,
        )
        sel_backend = argparse.Namespace(light_threads=max(1, lgb_threads))
        chosen_pos, chosen_cols, _ = s19g.select_stock_columns(
            train_sub, val_mat.x, select_k, sel_cfg, sel_backend, SEED_BASE + rf_seed_bits, anchored=True
        )
        col_mask = np.concatenate((np.arange(own_width, dtype=np.intp), own_width + np.asarray(chosen_pos, dtype=np.intp)))
        narrow_x = np.ascontiguousarray(train_sub.x[:, col_mask])
        train_sub = s19g.Subset(narrow_x, train_sub.y, train_sub.anchor, train_sub.length, train_sub.feed_weight)
        val_scope = s19g.Matrix(
            val_mat.lo, s19g.StockProjection(val_mat.x.own, val_mat.x.source, chosen_cols, val_mat.x.must),
            val_mat.anchor, val_mat.wide, val_mat.unseen,
        )
        if isinstance(test_mat.x, s19g.StockProjection):
            test_scope = s19g.Matrix(
                test_mat.lo, s19g.StockProjection(test_mat.x.own, test_mat.x.source, chosen_cols, test_mat.x.must),
                test_mat.anchor, test_mat.wide, test_mat.unseen,
            )

    ple_cols, ple_edges = select_ple_columns_and_edges(
        train_sub, k_ple=int(cfg.ple_top_k), n_bins=int(cfg.ple_bins),
        smoke=bool(getattr(cfg, "fixture", False)), lgb_threads=lgb_threads, seed=SEED_BASE + 700 + rf_seed_bits,
    )
    fit_rows = s19g.feed_rows(val_scope.lo, allowed_all)
    scaler = RobustScaler.fit(train_sub.x, clip=6.0)
    router_scaler = MeanStdScaler.fit(routers["val"][fit_rows], clip=6.0)
    hidden_scaler = (
        MeanStdScaler.fit(hiddens["val"][fit_rows].astype(np.float32), clip=6.0)
        if hiddens["val"].shape[1] > 0 else None
    )
    fit_store = build_split_store(
        val_scope, candidates["val"], user_embs["val"], hiddens["val"], routers["val"],
        allowed_all, scaler, router_scaler, hidden_scaler, ple_cols,
        x_override=train_sub.x, include_y=True, feed_weight=train_sub.feed_weight,
    )

    seed_states, seed_infos = [], []
    for seed in cfg.seeds:
        st, info = train_one_seed_fixed_epochs(
            fit_store, ple_edges, cfg, device, seed=int(seed) + 99991, refit_epochs=refit_epochs,
        )
        seed_states.append(st)
        seed_infos.append(info)

    hidden_dim = int(hiddens["val"].shape[1])
    infer_model = _make_model(fit_store.x.shape[1], ple_edges, hidden_dim, cfg, device)
    all_test_feeds = np.arange(len(test_scope.lo.left), dtype=np.int64)
    test_loops, _ = predict_streaming_chunks(
        [(infer_model, st) for st in seed_states], test_scope, candidates["test"], user_embs["test"],
        hiddens["test"], routers["test"], all_test_feeds, scaler, router_scaler, hidden_scaler,
        ple_cols, device, cfg.batch_feeds, cfg.pair_budget, chunk_feeds=1024,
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


def publish_s21_ex01_pl(
    out: Path,
    scoped_test: np.ndarray,
    stage1_test_anchor: np.ndarray,
    test_lo,
    scope_record: dict,
    lineage: dict,
    *,
    s21_weight: float = 0.65,
    fixture: bool = False,
    recipe=None,
) -> dict:
    """Publish Oracle-B-clean EX01 Test PL compatible with n44_scoped_s19 & pack_clean_test_pl_0512."""
    if recipe is not None:
        tag = recipe.label.lower()
        return mutant_utils.publish_stage2_ex01_pl(
            out,
            scoped_test,
            stage1_test_anchor,
            test_lo,
            scope_record,
            lineage,
            stem=f"test_pl_v4_{tag}_ex01",
            model_name=recipe.arm,
            producer_tag=f"{recipe.label.upper()}_EX01",
            model_weight=float(s21_weight),
            pure_neural=True,
            trees_in_inference=0,
            updates=int(scope_record["optimizer_steps"]),
            updates_units="supervised neural optimizer steps",
            weight_key=f"{tag}_weight",
            fixture=fixture,
        )
    require(0.0 < s21_weight <= 1.0 and math.isfinite(s21_weight), "invalid --ex01-s21-weight")
    require(
        scope_record["excluded"] == [0, 1] and scope_record["fit_folds"] == [2, 3, 4],
        "S21 EX01 PL provenance must reserve folds [0, 1] and fit strictly on [2, 3, 4]",
    )
    s21_p = probabilities(feed_z(scoped_test, test_lo.left, test_lo.length), test_lo.offsets, temperature=PL_SOFTMAX_T)
    stage1_p = probabilities(stage1_test_anchor, test_lo.offsets, temperature=PL_SOFTMAX_T)
    blended_p = (s21_weight * s21_p + (1.0 - s21_weight) * stage1_p).astype(np.float32)

    unit = np.add.reduceat(blended_p, test_lo.left)
    require(
        blended_p.shape == test_lo.feed.shape
        and np.isfinite(blended_p).all()
        and bool((blended_p > 0.0).all())
        and np.allclose(unit, 1.0, rtol=0.0, atol=2e-6),
        "S21 EX01 PL targets must be positive finite unit-mass probabilities per feed",
    )
    key = key_sha(*test_lo.keys)
    require(fixture or (len(test_lo.feed), key) == CANON["test"], "Test canonical keys changed")

    stem = "test_pl_v4_s21_ex01"
    vector_path = out / f"{stem}.npy"
    meta_path = out / f"{stem}_meta.json"

    tmp_vec = vector_path.with_suffix(".partial")
    with tmp_vec.open("wb") as f:
        np.save(f, blended_p, allow_pickle=False)
    tmp_vec.replace(vector_path)
    vec_sha = sha(vector_path)

    updates = int(scope_record["optimizer_steps"])
    val_rows = int(scope_record["val_label_rows"])
    require(updates > 0 and val_rows > 0, "S21 EX01 PL requires positive updates and val_label_rows")

    # Exact n44_scoped_s19.py schema so ultra_train_v3.py --test-pl --allow-scoped-s19-pl
    # accepts test_pl_v4_s21_ex01 directly while explicitly recording pure-neural S21 provenance.
    scoped_proof = {
        "model": "S21_Titan_AllSight",
        "pure_neural": True,
        "trees_in_inference": 0,
        "excluded": [0, 1],
        "fit_folds": [2, 3, 4],
        "fit_feeds": int(scope_record["fit_feeds"]),
        "watch_feeds": int(scope_record["watch_feeds"]),
        "outer_refit_feeds": int(scope_record["outer_refit_feeds"]),
        "held_feeds": int(scope_record["held_feeds"]),
        "val_label_rows": val_rows,
        "test_rows": 0,
        "optimizer_steps": updates,
        "held_loop_ndcg": scope_record["held_loop_ndcg"],
    }
    record = {
        "status": "COMPLETE",
        "split": "test",
        "source_kind": "S19_SCOPED",
        "producer": "S19_STAGE2_EX01",
        "neural_producer": "S21_TITAN_ALLSIGHT_EX01",
        "pure_neural": True,
        "trees_in_inference": 0,
        "training_updates_on_val": updates,
        "updates_units": "supervised neural optimizer steps",
        "val_labels_used_in_pipeline": val_rows,
        "external_teacher": False,
        "external_pack_fraction": 0.0,
        "test_labels_read": False,
        "wave2_compatible": False,
        "wave2_requires_scoped_opt_in": True,
        "scope": "oracle_b_folds_01_clean",
        "excluded_folds": [0, 1],
        "fit_folds": [2, 3, 4],
        "val_label_folds": [2, 3, 4],
        "fold_sha256": FOLD_SHA,
        "format": "probabilities",
        "temperature": 1.0,
        "target_softmax_temperature": PL_SOFTMAX_T,
        "keys_sha256": key,
        "rows": int(len(blended_p)),
        "feeds": int(len(test_lo.left)),
        "targets": {"file": vector_path.name, "sha256": vec_sha, "dtype": "float32"},
        "fixture": bool(fixture),
        "lineage": {
            "stage1": lineage,
            "scoped_tree_proof": scoped_proof,
            "scoped_neural_proof": scoped_proof,
            "s21_weight": float(s21_weight),
            "stage1_weight": round(1.0 - float(s21_weight), 6),
        },
        "max_unit_mass_error": float(np.max(np.abs(unit - 1.0))),
    }
    json_out(meta_path, record)
    return {
        "manifest": meta_path.name,
        "manifest_sha256": sha(meta_path),
        "vector": vector_path.name,
        "vector_sha256": vec_sha,
        "scope": record["scope"],
        "excluded_folds": [0, 1],
        "s21_weight": float(s21_weight),
    }


def build_eval_masks(val_lo, test_lo, unseen: np.ndarray, *, fixture: bool = False) -> dict[str, np.ndarray]:
    masks = val_masks(val_lo, test_lo.user, unseen, fixture=fixture)
    diff92 = val_lo.latest & (val_lo.user > 0) & np.isin(val_lo.user, test_lo.user)
    if not fixture:
        require(int(diff92.sum()) == 92 and not np.any(masks["A_disjoint"] & diff92), "fixed diff92 cohort changed")
    masks["diff92"] = diff92
    masks["unseen"] = masks["unseen_clicked"]
    return masks


def run_pipeline(
    candidates: dict[str, s19l.Candidates],
    user_embs: dict[str, tuple[np.ndarray, np.ndarray]],
    scores: dict[str, s19l.Prediction],
    extras: dict[str, np.ndarray],
    extra_col_names: list[str],
    hiddens: dict[str, np.ndarray],
    hidden_receipts: dict,
    stock: tuple | None,
    panel_receipts: dict,
    cfg: argparse.Namespace,
    out: Path,
    folds: np.ndarray,
    device: torch.device,
    *,
    fixture: bool = False,
    scratch: Path | None = None,
) -> dict:
    """Execute complete 5-fold leak-isolated S21 Titan AllSight pipeline + optional EX01 PL export."""
    started = time.monotonic()
    recipe = getattr(cfg, "recipe", None)
    label = "S21" if recipe is None else recipe.label
    source = Path(__file__) if recipe is None else recipe.source
    out.mkdir(parents=True, exist_ok=True)
    layouts = {s: c.layout for s, c in candidates.items()}
    val_lo, test_lo = layouts["val"], layouts["test"]
    check_folds(folds, val_lo.user)
    require(test_lo.y is None, "Test split must never contain labels")

    anchor_exclude = s19g.parse_anchor_exclude(cfg.anchor_exclude, scores)
    lineage = {k: v.evidence for k, v in scores.items()}
    sanitize_mode = getattr(cfg, "sanitize_mode", mutant_utils.DEFAULT_SANITIZE_MODE)
    add_dwc = bool(getattr(cfg, "add_donor_within_cat", True))
    cfg._hidden_dims = tuple(int(r["columns"]) for r in hidden_receipts.values()) if hidden_receipts else None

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
        res = run_scope(
            data, candidates, user_embs, hiddens, routers, folds,
            frozenset((fold_idx,)), cfg, device, lgb_threads,
        )
        rows = res["held_rows"]
        for r in range(cfg.loops):
            oof_loops[r][rows] = res["held_loops"][r]
        test_sum += res["test_final"].astype(np.float64)
        held_exp_acc += res["held_expert_probs"]
        test_exp_acc += res["test_expert_probs"]
        fold_records.append(res["record"])
        total_opt_steps += int(res["optimizer_steps"])

    for r, arr in enumerate(oof_loops):
        require(np.isfinite(arr).all(), f"incomplete 5-fold OOF coverage in loop {r + 1}")
    oof_final = oof_loops[-1]
    final_test = (test_sum / float(len(FOLDS))).astype(np.float32)
    require(np.isfinite(final_test).all(), "nonfinite final test predictions")

    ex01_info = None
    ex01_record = None
    if getattr(cfg, "also_export_ex01", False):
        ex01_res = run_scope(
            data, candidates, user_embs, hiddens, routers, folds,
            EX01, cfg, device, lgb_threads,
        )
        ex01_record = ex01_res["record"]
        ex01_info = publish_s21_ex01_pl(
            out,
            ex01_res["test_final"],
            data["test"].anchor,
            test_lo,
            ex01_record,
            lineage,
            s21_weight=float(getattr(cfg, "ex01_s21_weight", 0.65)),
            fixture=fixture,
            recipe=recipe,
        )
        if not getattr(cfg, "quiet", False):
            print(f"{label}_EX01_EXPORTED {json.dumps(ex01_info)}", flush=True)

    masks = build_eval_masks(val_lo, test_lo, candidates["val"].unseen, fixture=fixture)
    for h in (0, 256):
        masks[f"H{h}"] = masks["A_disjoint"] & (candidates["val"].history == h)

    eval_dict = {"Stage1": data["val"].anchor, label: oof_final}
    for r in range(cfg.loops):
        eval_dict[f"{label}_loop{r + 1}"] = oof_loops[r]
    val_metrics = ab_result(eval_dict, val_lo, masks, ["Stage1"])

    def _slice_ndcg(model_key: str, slice_key: str):
        return val_metrics[model_key][slice_key]["ndcg"]

    def _slice_delta(model_key: str, slice_key: str):
        comp = val_metrics[model_key][slice_key]["comparison"]
        return None if "Stage1" not in comp else comp["Stage1"]["delta"]

    key_slices = ("A_disjoint", "diff92", "short", "long", "unseen")
    per_loop_a = {f"loop{r + 1}": _slice_ndcg(f"{label}_loop{r + 1}", "A_disjoint") for r in range(cfg.loops)}
    per_loop_delta = {f"loop{r + 1}": _slice_delta(f"{label}_loop{r + 1}", "A_disjoint") for r in range(cfg.loops)}
    loop_gain = (
        None
        if (per_loop_a[f"loop{cfg.loops}"] is None or per_loop_a["loop1"] is None)
        else round(per_loop_a[f"loop{cfg.loops}"] - per_loop_a["loop1"], 6)
    )
    summary = {
        "Stage1": {k: _slice_ndcg("Stage1", k) for k in key_slices},
        label: {k: _slice_ndcg(label, k) for k in key_slices},
        "delta_vs_Stage1": {k: _slice_delta(label, k) for k in key_slices},
        "per_loop_A_disjoint": per_loop_a,
        "per_loop_delta_vs_Stage1": per_loop_delta,
        f"loop{cfg.loops}_minus_loop1_A_disjoint": loop_gain,
    }

    pairs = {
        "val": s19l.descriptor(out, "val_scores.npz", val_lo, oof_final),
        "test": s19l.descriptor(out, "test_scores.npz", test_lo, final_test),
    }
    clicks = np.add.reduceat(val_lo.y, val_lo.left)
    used_val_rows = int(val_lo.length[(clicks > 0) & (clicks < val_lo.length)].sum())
    n_heads = resolve_heads(cfg.d_model, cfg.heads)

    manifest_binds = {
        "recipe": "S21_Titan_AllSight_pure_neural",
        "pure_neural": True,
        "trees_in_inference": 0,
        "stage1_forecasts": lineage,
        "optional_panels": panel_receipts,
        "hidden_panels": hidden_receipts,
        "fold_sha256": FOLD_SHA,
        "feature_widths": widths,
        "hidden_dim": int(hiddens["val"].shape[1]),
        "arch": {
            "d_model": int(cfg.d_model),
            "heads": int(n_heads),
            "blocks": int(cfg.blocks),
            "loops": int(cfg.loops),
            "effective_layers": int(cfg.blocks * cfg.loops),
            "streams": int(cfg.streams),
            "sinkhorn_iters": SINKHORN_ITERS,
            "experts": int(cfg.experts),
            "ple_top_k": int(cfg.ple_top_k),
            "ple_bins": int(cfg.ple_bins),
            "pair_bias_channels": ["same_category", "tanh_anchor_diff_half", "item_emb_cos"],
            "branch2_raw_embeddings": ["item_emb_128d", "user_emb_128d", "item_x_user_128d", "iu_cos"],
            "fusion": "FiLM_gating_plus_residual",
            "feat_dropout": float(cfg.feat_dropout),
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
            "loss": "0.45*ListNet_KL + 0.45*LambdaNDCG_Top300_norm + 0.10*PairwiseMargin",
        },
        "suppressed_diagnostic_columns": ["same_user_later_hist_has_item"],
        "latest_only": bool(cfg.latest_only),
        "include_full_s13": bool(cfg.include_full_s13),
        "watch_fraction": float(cfg.watch_fraction),
        "stock_select_top": int(cfg.stock_select_top),
        "rich_competition": bool(cfg.rich_competition),
        "also_export_ex01": bool(getattr(cfg, "also_export_ex01", False)),
        "sanitize_mode": sanitize_mode,
        "sanitization": san_report,
        "add_donor_within_cat": add_dwc,
        "learnable_anchor_scale": bool(getattr(cfg, "learnable_anchor_scale", True)),
        "outer_refit_scale": float(getattr(cfg, "outer_refit_scale", 0.0) or 0.0),
    }
    if anchor_exclude:
        manifest_binds["anchor_exclude"] = sorted(anchor_exclude)
        manifest_binds["anchor_members"] = [k for k in scores if k not in anchor_exclude]
    if recipe is not None:
        manifest_binds["recipe"] = recipe.arm
        manifest_binds["arch"] = recipe.architecture(cfg)
        manifest_binds["optimization"]["loss"] = recipe.loss_description
        manifest_binds["stage2_pipeline_sha256"] = sha(Path(__file__))

    manifest = {
        "status": "COMPLETE",
        "arm": "s21_titan_allsight" if recipe is None else recipe.arm,
        "stage": "val_oof",
        "pure_neural": True,
        "trees_in_inference": 0,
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
        rf_res = run_full_refit_scope(
            data, candidates, user_embs, hiddens, routers, refit_epochs, cfg, device, lgb_threads
        )
        full_refit_info = mutant_utils.publish_fullrefit_outputs(
            out,
            test_lo,
            final_test,
            rf_res["test_final"],
            arm=manifest["arm"],
            refit_budget={"epochs": int(refit_epochs), "cv_best_epochs": cv_epochs, "scale": rf_scale},
            fit_feeds=rf_res["fit_feeds"],
            val_label_rows=rf_res["val_label_rows"],
            fixture=fixture,
            extra_meta=rf_res.get("day2_meta"),
        )
        if not getattr(cfg, "quiet", False):
            print(f"{label}_FULL_REFIT_DONE {json.dumps(full_refit_info)}", flush=True)

    report = {
        "status": "COMPLETE",
        "script": source.name,
        "script_sha256": sha(source),
        "pure_neural": True,
        "trees_in_inference": 0,
        "fixture": bool(fixture),
        "device": str(device),
        "feature_widths": widths,
        "hidden_dim": int(hiddens["val"].shape[1]),
        "hidden_panels": hidden_receipts,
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
        "learnable_anchor_scale": bool(getattr(cfg, "learnable_anchor_scale", True)),
        "outer_refit_scale": float(getattr(cfg, "outer_refit_scale", 0.0) or 0.0),
        "predictions": pairs,
        "forecast_manifest_sha256": sha(out / "forecast_manifest.json"),
        "latest_only": bool(cfg.latest_only),
        "include_full_s13": bool(cfg.include_full_s13),
        "stock_select_top": int(cfg.stock_select_top),
        "ple_top_k": int(cfg.ple_top_k),
        "ple_bins": int(cfg.ple_bins),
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
    json_out(out / (REPORT if recipe is None else recipe.report), report)

    if not getattr(cfg, "quiet", False):
        print(
            f"{label}_COMPLETE A_disjoint={summary[label]['A_disjoint']:.6f} "
            f"(d={summary['delta_vs_Stage1']['A_disjoint']:+.6f}) "
            f"loops={per_loop_a} diff92={summary[label]['diff92']} "
            f"short={summary[label]['short']:.6f} long={summary[label]['long']:.6f} "
            f"unseen={summary[label]['unseen']:.6f} ({report['seconds']}s)",
            flush=True,
        )
    return report


# ---------------------------------------------------------------------------
# 7. Synthetic Fixture Builder & Comprehensive CPU --self-test
# ---------------------------------------------------------------------------


def make_fixture_dataset(
    root: Path,
    *,
    seed: int = SEED_BASE,
    n_val: int = 75,
    n_test: int = 30,
    stock_width: int = 24,
    hidden_dim_each: int = 17,
    hidden_count: int = 2,
):
    rng = np.random.default_rng(seed)
    c_val = s19l.fixture_split(rng, "val", n_val)
    c_test = s19l.fixture_split(rng, "test", n_test)
    c_test.layout.user[:2] = c_val.layout.user[:2]
    candidates = {"val": c_val, "test": c_test}
    layouts = {s: c.layout for s, c in candidates.items()}
    val_lo = layouts["val"]
    folds = (val_lo.user % 5).astype(np.int32)
    check_folds(folds, val_lo.user)

    # Synthetic feed-level 128d int8 user embeddings (including some zero-norm edge feeds).
    user_embs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split, lo in layouts.items():
        u = rng.integers(-100, 100, size=(len(lo.left), 128), dtype=np.int8)
        u[::11] = 0  # Exercise missing user-embedding mask path.
        user_embs[split] = (u, np.any(u != 0, axis=1))

    # Clean Stage-1 donors
    donor_specs = []
    for idx, dname in enumerate(("M1_ep1", "M2_ep1")):
        vals = {}
        for split, lo in layouts.items():
            noise = rng.normal(0.0, 1.0, size=len(lo.feed)).astype(np.float32)
            vals[split] = (1.1 * lo.y.astype(np.float32) + noise).astype(np.float32) if lo.y is not None else noise
        dpath = root / f"donor_{idx}"
        s19l.write_fixture_forecast(dpath, layouts, vals, val_updates=0)
        donor_specs.append(f"{dname}={dpath}")
    scores = s19g.stage1_inputs(donor_specs, layouts, [])

    # Verified LOU v2 panel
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
    extras, receipts, extra_col_names = load_extra_panels_with_names(
        [f"lou_v2={lou_path}#lou2_t1s1,lou2_ctr_t1s1,lou2_has_any"], None, layouts
    )

    # Synthetic exported penultimate hidden NPZs (M1 & M2)
    hidden_specs = []
    for tag in (f"m{i + 1}" for i in range(hidden_count)):
        k = hidden_dim_each - 1
        cols = np.asarray([f"{tag}_h{j:02d}" for j in range(k)] + [f"{tag}_h_l2norm"])
        h_arrays = {}
        for split, lo in layouts.items():
            mat = rng.normal(0.0, 1.5, size=(len(lo.feed), hidden_dim_each)).astype(np.float32)
            mat[:, -1] = np.abs(mat[:, -1]) + 1.0
            h_arrays[split] = mat.astype(np.float16)
        hp = root / f"{tag}_hidden.npz"
        np.savez(
            hp,
            columns=cols,
            val=h_arrays["val"],
            test=h_arrays["test"],
            val_keys_sha256=np.asarray(key_sha(*layouts["val"].keys)),
            test_keys_sha256=np.asarray(key_sha(*layouts["test"].keys)),
        )
        json_out(
            root / f"{tag}_hidden_manifest.json",
            {
                "status": "COMPLETE",
                "arm": "enhanced_film" if tag == "m1" else "titan3_onetran_cf_film",
                "stage": "ep1",
                "fixture": True,
                "training_updates_on_val": 0,
                "val_labels_read": False,
                "test_labels_read": False,
                "external_teacher": False,
                "external_pack_fraction": 0.0,
                "files": {hp.name: sha(hp)},
            },
        )
        hidden_specs.append(f"{tag.upper()}={hp}")
    hiddens, hidden_receipts, _ = load_hidden_panels(hidden_specs, layouts, fixture=True)

    # Synthetic stock panel with NaNs and constant column edge case
    stock_names = [f"st_{k:02d}" for k in range(stock_width)]
    stock_must = ["st_00", "st_01", "st_02"]
    stock_mats = {}
    for split, lo in layouts.items():
        m = rng.normal(0.0, 2.0, size=(len(lo.feed), stock_width)).astype(np.float32)
        m[::17, 3] = np.nan
        m[:, 4] = 5.0
        if lo.y is not None:
            m[:, 5] += 0.8 * lo.y.astype(np.float32)
        stock_mats[split] = m
    stock = (stock_mats, stock_names, stock_must)
    return candidates, user_embs, scores, extras, extra_col_names, hiddens, hidden_receipts, stock, receipts, folds


def verify_ex01_with_ultra_v3(out: Path, test_lo, ex01_info: dict) -> dict:
    """Validate test_pl_v4_s21_ex01_meta.json directly against ultra_train_v3.py's TestPLStream."""
    import ultra_v2_export as uve

    launcher_v3 = HERE / "ultra_train_v3.py"
    require(launcher_v3.is_file(), f"missing {launcher_v3} for EX01 TestPLStream contract test")

    reverse = np.concatenate([np.arange(l, l + n)[::-1] for l, n in zip(test_lo.left, test_lo.length, strict=True)])
    native = test_lo.feed[reverse], test_lo.item[reverse]
    order = np.lexsort((native[1], native[0]))
    entry = dict(
        view=dict(c_off=test_lo.offsets, feed_id=test_lo.feed[test_lo.left], item_id=native[1]),
        feed=native[0],
        item=native[1],
        order=order,
    )
    meta_path = out / ex01_info["manifest"]
    vec_path = out / ex01_info["vector"]

    with uve.runtime_from(launcher_v3):
        import n44_test_pl as n44

        with (
            patch.object(n44, "TEST_FEEDS", len(test_lo.left)),
            patch.object(n44, "CANON", {"test": (len(test_lo.feed), key_sha(*test_lo.keys))}),
        ):
            # Must be rejected without --allow-scoped-s19-pl
            try:
                n44.TestPLStream(
                    entry, meta_path, ex01_info["manifest_sha256"], fixture=True, allow_scoped_s19_pl=False
                )
            except ValueError as exc:
                require("--allow-scoped-s19-pl" in str(exc), f"unexpected rejection reason: {exc}")
            else:
                raise AssertionError("ultra_train_v3 TestPLStream accepted scoped EX01 without opt-in")

            # Must be accepted with --allow-scoped-s19-pl
            stream = n44.TestPLStream(
                entry, meta_path, ex01_info["manifest_sha256"], fixture=True, allow_scoped_s19_pl=True
            )
            require(
                stream.pl_scope == "oracle_b_folds_01_clean" and stream.pl_excluded_folds == [0, 1],
                f"unexpected TestPLStream scope: {stream.pl_scope} / {stream.pl_excluded_folds}",
            )
            require(
                np.array_equal(stream.target[order], np.load(vec_path, allow_pickle=False)),
                "ultra_train_v3 TestPLStream native scatter mismatch",
            )

    return {
        "ultra_v3_rejected_without_opt_in": True,
        "ultra_v3_accepted_with_allow_scoped_s19_pl": True,
        "pl_scope": "oracle_b_folds_01_clean",
        "pl_excluded_folds": [0, 1],
        "native_order_exact": True,
    }


def run_self_test(out: Path | None = None) -> dict:
    """Comprehensive CPU verification for PLE, item_emb_cos bias, mHC, 3-loop sharing,
    6-expert MoE, edge cases, leak invariance, and ultra_train_v3 EX01 compatibility.
    """
    t0 = time.monotonic()
    configure_cpu_limits(2)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu")
    checks: dict[str, object] = {}

    # ------------------------------------------------------------------
    # Check 1: Exact Gorishniy et al. PLE math (bins, ties, NaNs)
    # ------------------------------------------------------------------
    edges_test = torch.tensor(
        [
            [0.0, 1.0, 2.0, 4.0, 8.0],    # 4 distinct bins
            [5.0, 5.0, 5.0, 10.0, 10.0],  # tied / degenerate bins
        ],
        dtype=torch.float32,
    )
    ple_mod = PiecewiseLinearEmbedding(edges_test, d_model=16, feat_dropout=0.0, hidden_dropout=0.0)
    x_probe = torch.tensor(
        [[[-1.0, 5.0], [0.5, 7.5], [3.0, 12.0], [float("nan"), float("nan")]]],
        dtype=torch.float32,
    )
    enc = ple_mod.encode(x_probe)
    expected_f0 = torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0], [1.0, 1.0, 0.5, 0.0], [0.0, 0.0, 0.0, 0.0]])
    expected_f1 = torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.5, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    require(torch.allclose(enc[0, :, 0, :], expected_f0, atol=1e-6), "PLE feature 0 encoding mismatch")
    require(torch.allclose(enc[0, :, 1, :], expected_f1, atol=1e-6), "PLE tied-bin/NaN encoding mismatch")
    checks["ple_math"] = {"bins_and_ties_and_nan_exact": True, "passed": True}

    # ------------------------------------------------------------------
    # Check 2: 3-channel pairwise bias (same_cat, anchor_diff, item_emb_cos)
    # ------------------------------------------------------------------
    emb_probe = torch.zeros(1, 4, 128, dtype=torch.int8)
    emb_probe[0, 0, 0] = 100
    emb_probe[0, 1, 0] = 100  # identical to item 0 -> cos = +1.0
    emb_probe[0, 2, 1] = 100  # orthogonal to item 0 -> cos = 0.0
    emb_probe[0, 3, 0] = -100 # opposite to item 0 -> cos = -1.0 (masked as unknown below)
    ek_probe = torch.tensor([[True, True, True, False]])
    m_probe = torch.tensor([[True, True, True, True]])
    cat_probe = torch.tensor([[7, 7, 9, 7]], dtype=torch.int32)
    anc_probe = torch.tensor([[2.0, 0.0, -2.0, 1.0]])
    pf = S21TitanAllSight.build_pair_features(cat_probe, anc_probe, emb_probe, ek_probe, m_probe)
    require(pf.shape == (1, 4, 4, 3) and torch.isfinite(pf).all(), "pair features shape/finiteness failed")
    require(abs(float(pf[0, 0, 1, 2]) - 1.0) < 1e-6, f"identical item cos != 1: {pf[0, 0, 1, 2]}")
    require(abs(float(pf[0, 0, 2, 2]) - 0.0) < 1e-6, f"orthogonal item cos != 0: {pf[0, 0, 2, 2]}")
    require(abs(float(pf[0, 0, 0, 2]) - 0.0) < 1e-6, "diagonal item cos not zeroed")
    require(abs(float(pf[0, 0, 3, 2]) - 0.0) < 1e-6, "unknown item cos not masked")
    require(float(pf[0, 0, 1, 0]) == 1.0 and float(pf[0, 0, 2, 0]) == 0.0, "same_category bias mismatch")
    checks["pairwise_3ch_item_cos"] = {"identical_cos": 1.0, "orthogonal_cos": 0.0, "unknown_masked": True, "passed": True}

    # ------------------------------------------------------------------
    # Check 3: mHC Birkhoff error < 1e-5, 6-expert MoE, full gradient flow
    # ------------------------------------------------------------------
    torch.manual_seed(21777)
    ple_edges_synth = torch.linspace(-2.0, 2.0, 17).unsqueeze(0).repeat(12, 1)
    model = S21TitanAllSight(
        tab_dim=32,
        ple_edges=ple_edges_synth,
        hidden_dim=34,
        d_model=48,
        n_heads=4,
        n_blocks=2,
        n_loops=3,
        n_streams=4,
        n_experts=6,
        feat_dropout=0.15,
        dropout=0.15,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.03)

    def _random_batch(bsz: int, lengths: list[int], targets: list[np.ndarray], cats: list[np.ndarray] | None = None):
        max_n = max(lengths)
        mask = torch.zeros(bsz, max_n, dtype=torch.bool)
        x = torch.randn(bsz, max_n, 32)
        x_ple = torch.randn(bsz, max_n, 12)
        hidden = torch.randn(bsz, max_n, 34)
        item_emb = torch.randint(-100, 100, (bsz, max_n, 128), dtype=torch.int8)
        item_known = torch.zeros(bsz, max_n, dtype=torch.bool)
        user_emb = torch.randint(-100, 100, (bsz, 128), dtype=torch.int8)
        user_known = torch.ones(bsz, dtype=torch.bool)
        anchor = torch.randn(bsz, max_n)
        cat = torch.zeros(bsz, max_n, dtype=torch.int32)
        router = torch.randn(bsz, max_n, len(ROUTER_FEATURE_NAMES))
        y = torch.zeros(bsz, max_n, dtype=torch.int8)
        for i, ln in enumerate(lengths):
            mask[i, :ln] = True
            item_known[i, :ln] = True
            y[i, :ln] = torch.as_tensor(targets[i], dtype=torch.int8)
            if cats is not None:
                cat[i, :ln] = torch.as_tensor(cats[i], dtype=torch.int32)
            else:
                cat[i, :ln] = torch.randint(1, 5, (ln,), dtype=torch.int32)
        x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
        x_ple = x_ple.masked_fill(~mask.unsqueeze(-1), 0.0)
        hidden = hidden.masked_fill(~mask.unsqueeze(-1), 0.0)
        item_emb = item_emb.masked_fill(~mask.unsqueeze(-1), 0)
        anchor = anchor.masked_fill(~mask, 0.0)
        router = router.masked_fill(~mask.unsqueeze(-1), 0.0)
        return {
            "x": x,
            "x_ple": x_ple,
            "hidden": hidden,
            "item_emb": item_emb,
            "item_emb_known": item_known,
            "user_emb": user_emb,
            "user_emb_known": user_known,
            "anchor": anchor,
            "cat": cat,
            "router_feats": router,
            "mask": mask,
            "target": y,
        }

    t_list = [np.array([1, 0, 0, 1, 0, 0, 0]), np.array([0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0])]
    test_batch = _random_batch(2, [7, 12], t_list)

    mhc_max_err = 0.0
    mhc_min_val = float("inf")
    for step in range(6):
        model.train()
        opt.zero_grad(set_to_none=True)
        out_diag = model(test_batch, return_diagnostics=True)
        h_res_list: list[torch.Tensor] = out_diag["h_res"]  # type: ignore[assignment]
        require(len(h_res_list) == 12, f"expected 12 mHC H_res matrices, got {len(h_res_list)}")
        for h_res in h_res_list:
            require(h_res.dtype == torch.float32 and torch.isfinite(h_res).all(), "mHC H_res nonfinite")
            mhc_min_val = min(mhc_min_val, float(h_res.min()))
            err = max(
                float((h_res.sum(dim=-1) - 1.0).abs().max()),
                float((h_res.sum(dim=-2) - 1.0).abs().max()),
            )
            mhc_max_err = max(mhc_max_err, err)
            require(err < 1e-5 and float(h_res.min()) >= 0.0, f"mHC Birkhoff error {err:.2e} >= 1e-5")

        probs_last = out_diag["loop_probs"][-1]  # type: ignore[index]
        require(probs_last.shape[-1] == 6, "MoE expert count != 6")
        require(torch.allclose(probs_last.sum(dim=-1), torch.ones_like(probs_last[..., 0]), atol=1e-5),
                "6-expert MoE probabilities do not sum to 1")

        loss, parts = compute_s21_loss(out_diag, test_batch["target"], test_batch["mask"], loop_supervision_weights(3))
        require(torch.isfinite(loss), "nonfinite loss")
        loss.backward()

        if step == 0:
            grad_groups = {
                "tab_proj": sum(float(p.grad.abs().sum()) for p in model.fusion.tab_proj.parameters() if p.grad is not None),
                "ple_proj": sum(float(p.grad.abs().sum()) for p in model.fusion.ple.parameters() if p.grad is not None),
                "emb_proj": sum(float(p.grad.abs().sum()) for p in model.fusion.emb_proj.parameters() if p.grad is not None),
                "hid_proj": sum(float(p.grad.abs().sum()) for p in model.fusion.hid_proj.parameters() if p.grad is not None),
                "film_gen": sum(float(p.grad.abs().sum()) for p in model.fusion.film_gen.parameters() if p.grad is not None),
                "b2_res_scale": float(model.fusion.b2_res_scale.grad.abs().sum()),
                "loop_embed": float(model.loop_embed.weight.grad.abs().sum()),
                "loop_gate": sum(float(p.grad.abs().sum()) for p in model.loop_gate.parameters() if p.grad is not None),
                "pair_bias_3ch": sum(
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
                "moe_router_7d": sum(
                    float(p.grad.abs().sum()) for p in model.moe_head.router.parameters() if p.grad is not None
                ),
                "moe_6experts": float(model.moe_head.w12.grad.abs().sum() + model.moe_head.w_out.grad.abs().sum()),
                "moe_alpha": float(model.moe_head.alpha.grad.abs().sum()),
            }
            for gname, gval in grad_groups.items():
                require(math.isfinite(gval) and gval > 0.0, f"zero/nonfinite gradient in {gname}: {gval}")
            checks["gradient_norms_step0"] = {k: round(v, 5) for k, v in grad_groups.items()}
        opt.step()

    checks["sinkhorn_mhc_and_moe6"] = {
        "max_birkhoff_err": mhc_max_err,
        "min_entry": mhc_min_val,
        "n_matrices_checked": 72,
        "n_experts": 6,
        "router_dim": len(ROUTER_FEATURE_NAMES),
        "passed": True,
    }

    # ------------------------------------------------------------------
    # Check 4: 3-loop weight sharing & exact padding invariance
    # ------------------------------------------------------------------
    model.eval()
    with torch.no_grad():
        out_eval = model(test_batch)
        ll: list[torch.Tensor] = out_eval["loop_logits"]  # type: ignore[assignment]
        require(len(model.blocks) == 2 and len(ll) == 3, "wrong unique blocks or loops")
        d12 = float((ll[1] - ll[0])[test_batch["mask"]].abs().max())
        d23 = float((ll[2] - ll[1])[test_batch["mask"]].abs().max())
        require(d12 > 1e-4 and d23 > 1e-4, f"loop logits collapsed: d12={d12}, d23={d23}")

        single_batch = {
            k: (v[:1] if k in ("user_emb", "user_emb_known") else v[:1, :7])
            for k, v in test_batch.items()
        }
        out_single = model(single_batch)
        pad_err = max(float((out_single["loop_logits"][r][0] - ll[r][0, :7]).abs().max()) for r in range(3))
        require(pad_err < 1e-5, f"padding invariance violated: max_err={pad_err:.2e}")

    m_r1 = S21TitanAllSight(
        tab_dim=32, ple_edges=ple_edges_synth, hidden_dim=34, d_model=48, n_heads=4,
        n_blocks=2, n_loops=1, n_streams=4, n_experts=6,
    )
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
    # Check 5: Edge-case feeds (len 5, len 300, 0 clicks, all clicks, missing embs)
    # ------------------------------------------------------------------
    edge_lengths = [5, 300, 20, 15, 12, 10]
    edge_targets = [
        np.array([1, 0, 0, 0, 0]),
        np.concatenate([np.ones(5), np.zeros(295)]),
        np.zeros(20),
        np.ones(15),
        np.array([0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]),
        np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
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
    edge_batch["item_emb"][4, :, :] = 0
    edge_batch["item_emb_known"][4, :] = False
    edge_batch["user_emb"][5, :] = 0
    edge_batch["user_emb_known"][5] = False
    edge_batch["x_ple"][0, 0, 0] = float("nan")

    model.train()
    opt.zero_grad(set_to_none=True)
    edge_out = model(edge_batch)
    for r, lg in enumerate(edge_out["loop_logits"]):
        require(torch.isfinite(lg).all(), f"edge batch nonfinite logits at loop {r + 1}")
    edge_loss, edge_parts = compute_s21_loss(
        edge_out, edge_batch["target"], edge_batch["mask"], loop_supervision_weights(3)
    )
    require(torch.isfinite(edge_loss), "edge batch nonfinite loss")
    edge_loss.backward()
    for pname, p in model.named_parameters():
        if p.grad is not None:
            require(torch.isfinite(p.grad).all(), f"edge batch nonfinite grad on {pname}")

    degen_batch = _random_batch(2, [8, 6], [np.zeros(8), np.ones(6)])
    opt.zero_grad(set_to_none=True)
    degen_out = model(degen_batch)
    degen_loss, _ = compute_s21_loss(
        degen_out, degen_batch["target"], degen_batch["mask"], loop_supervision_weights(3)
    )
    require(torch.isfinite(degen_loss), "degenerate 0/all-click batch nonfinite loss")
    degen_loss.backward()
    checks["edge_cases"] = {
        "lengths_tested": edge_lengths,
        "missing_item_and_user_emb_safe": True,
        "nan_ple_input_safe": True,
        "zero_and_all_click_safe": True,
        "edge_loss": round(edge_parts["total"], 6),
        "passed": True,
    }

    # ------------------------------------------------------------------
    # Check 6 & 7: End-to-End 5-Fold + EX01 Export + Ultra v3 TestPLStream + Label-Flip Invariance
    # ------------------------------------------------------------------
    temp_ctx = tempfile.TemporaryDirectory(prefix="s21-selftest-")
    try:
        work_root = Path(temp_ctx.name)
        run_out = out if out is not None else (work_root / "s21_out")
        (
            candidates,
            user_embs,
            scores,
            extras,
            extra_col_names,
            hiddens,
            hidden_receipts,
            stock,
            receipts,
            folds,
        ) = make_fixture_dataset(work_root)
        layouts = {s: c.layout for s, c in candidates.items()}

        cfg = argparse.Namespace(
            d_model=48,
            heads=4,
            loops=3,
            blocks=2,
            streams=4,
            experts=6,
            ple_top_k=16,
            ple_bins=16,
            feat_dropout=0.15,
            dropout=0.22,
            weight_decay=0.03,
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
            also_export_ex01=True,
            ex01_s21_weight=0.65,
            threads=2,
            fixture=True,
            quiet=True,
        )

        report = run_pipeline(
            candidates,
            user_embs,
            scores,
            extras,
            extra_col_names,
            hiddens,
            hidden_receipts,
            stock,
            receipts,
            cfg,
            run_out,
            folds,
            device,
            fixture=True,
            scratch=work_root / "scratch",
        )
        for split in ("val", "test"):
            _, vals = score_file(str(run_out / f"{split}_scores.npz"), split, layouts[split])
            require(vals.dtype == np.float32 and np.isfinite(vals).all(), f"{split}_scores.npz invalid")
        manifest = json.loads((run_out / "forecast_manifest.json").read_bytes())
        require(
            manifest["status"] == "COMPLETE"
            and manifest["pure_neural"] is True
            and manifest["trees_in_inference"] == 0
            and manifest["external_pack_fraction"] == 0.0
            and manifest["test_labels_read"] is False
            and manifest["fold_sha256"] == FOLD_SHA,
            "forecast_manifest.json contract failed",
        )
        require(
            report["router_has_lou2_col"] == "lou2_has_any"
            and report["hidden_dim"] == 34
            and report["ex01_pl"] is not None
            and set(report["summary"]["per_loop_A_disjoint"]) == {"loop1", "loop2", "loop3"},
            "s21_allsight_report.json missing required fields",
        )

        # Direct verification of test_pl_v4_s21_ex01_meta.json against ultra_train_v3.py!
        ex01_v3_check = verify_ex01_with_ultra_v3(run_out, layouts["test"], report["ex01_pl"])
        checks["ex01_ultra_v3_contract"] = ex01_v3_check
        checks["end_to_end_5fold_fixture"] = {
            "A_disjoint": report["summary"]["S21"]["A_disjoint"],
            "per_loop_A_disjoint": report["summary"]["per_loop_A_disjoint"],
            "diff92": report["summary"]["S21"]["diff92"],
            "short": report["summary"]["S21"]["short"],
            "long": report["summary"]["S21"]["long"],
            "unseen": report["summary"]["S21"]["unseen"],
            "mean_held_expert_usage": report["mean_held_expert_usage"],
            "passed": True,
        }

        # Strict Watch, Held, AND EX01 Label-Flip Invariance Checks!
        with threadpool_limits(limits=1, user_api="blas"):
            data_inv, _ = s19g.assemble(
                candidates, scores, extras, stock, work_root / "inv_scratch",
                val_cap=0, pl_cap=0, anchor_exclude=(), rich_competition=True,
            )
        has_lou2_inv, _ = extract_has_lou2(extras, extra_col_names, layouts)
        routers_inv = {s: build_router_features(candidates[s], data_inv[s].anchor, has_lou2_inv[s]) for s in layouts}
        cfg_inv = argparse.Namespace(**vars(cfg))
        cfg_inv.seeds = [101]
        cfg_inv.epochs = 2

        val_lo = layouts["val"]
        orig_y = val_lo.y.copy()

        # (A) Held fold 0 flip -> bit-for-bit identical everything!
        base_f0 = run_scope(
            data_inv, candidates, user_embs, hiddens, routers_inv, folds,
            frozenset((0,)), cfg_inv, device, lgb_threads=1,
        )
        val_lo.y[np.repeat(folds == 0, val_lo.length)] ^= 1
        try:
            held_f0 = run_scope(
                data_inv, candidates, user_embs, hiddens, routers_inv, folds,
                frozenset((0,)), cfg_inv, device, lgb_threads=1,
            )
        finally:
            val_lo.y[:] = orig_y

        require(base_f0["chosen_stock_cols"] == held_f0["chosen_stock_cols"], "held flip changed stock select!")
        require(np.array_equal(base_f0["ple_cols"], held_f0["ple_cols"]), "held flip changed PLE cols!")
        require(np.array_equal(base_f0["ple_edges"], held_f0["ple_edges"]), "held flip changed PLE edges!")
        require(np.array_equal(base_f0["scaler_median"], held_f0["scaler_median"]), "held flip changed median!")
        require(np.array_equal(base_f0["scaler_scale"], held_f0["scaler_scale"]), "held flip changed scale!")
        require(np.array_equal(base_f0["hidden_mean"], held_f0["hidden_mean"]), "held flip changed hidden mean!")
        require(np.array_equal(base_f0["router_mean"], held_f0["router_mean"]), "held flip changed router mean!")
        for r in range(cfg_inv.loops):
            require(np.array_equal(base_f0["held_loops"][r], held_f0["held_loops"][r]),
                    f"held flip changed held preds loop {r + 1}!")
        require(np.array_equal(base_f0["test_final"], held_f0["test_final"]), "held flip changed test preds!")

        # (B) Watch flip -> bit-for-bit identical fit-only selection, PLE edges, scalers, and epoch-1 loss!
        _, watch_feeds, _, _ = s19g.fold_sets(
            val_lo, folds, frozenset((0,)), latest_only=True, watch_fraction=cfg_inv.watch_fraction
        )
        val_lo.y[s19g.feed_rows(val_lo, watch_feeds)] ^= 1
        try:
            watch_f0 = run_scope(
                data_inv, candidates, user_embs, hiddens, routers_inv, folds,
                frozenset((0,)), cfg_inv, device, lgb_threads=1,
            )
        finally:
            val_lo.y[:] = orig_y

        require(base_f0["chosen_stock_cols"] == watch_f0["chosen_stock_cols"], "watch flip changed stock select!")
        require(np.array_equal(base_f0["ple_cols"], watch_f0["ple_cols"]), "watch flip changed PLE cols!")
        require(np.array_equal(base_f0["ple_edges"], watch_f0["ple_edges"]), "watch flip changed PLE edges!")
        require(np.array_equal(base_f0["scaler_median"], watch_f0["scaler_median"]), "watch flip changed median!")
        require(np.array_equal(base_f0["hidden_mean"], watch_f0["hidden_mean"]), "watch flip changed hidden mean!")
        require(
            base_f0["record"]["seeds"][0]["epoch1_train_loss"] == watch_f0["record"]["seeds"][0]["epoch1_train_loss"],
            "watch flip changed epoch-1 training loss!",
        )

        # (C) EX01 flip on folds {0, 1} -> bit-for-bit identical EX01 Test predictions!
        base_ex01 = run_scope(
            data_inv, candidates, user_embs, hiddens, routers_inv, folds,
            EX01, cfg_inv, device, lgb_threads=1,
        )
        val_lo.y[np.repeat(np.isin(folds, [0, 1]), val_lo.length)] ^= 1
        try:
            flip_ex01 = run_scope(
                data_inv, candidates, user_embs, hiddens, routers_inv, folds,
                EX01, cfg_inv, device, lgb_threads=1,
            )
        finally:
            val_lo.y[:] = orig_y

        require(np.array_equal(base_ex01["ple_edges"], flip_ex01["ple_edges"]), "EX01 flip changed PLE edges!")
        require(np.array_equal(base_ex01["test_final"], flip_ex01["test_final"]),
                "EX01 flip on folds {0,1} changed Test PL predictions!")

        checks["label_flip_invariance"] = {
            "held_flip_ple_and_preds_identical": True,
            "watch_flip_ple_scalers_and_ep1_loss_identical": True,
            "ex01_folds01_flip_test_pl_identical": True,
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
        "pure_neural": True,
        "trees_in_inference": 0,
        "peak_rss_mb": rss_mb,
        "seconds": round(time.monotonic() - t0, 2),
        "checks": checks,
    }
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        json_out(out / "s21_self_test_report.json", result)
    print("S21_SELF_TEST_PASS", json.dumps(result, indent=2), flush=True)
    return result


# ---------------------------------------------------------------------------
# 8. CLI & Path Auto-Resolution
# ---------------------------------------------------------------------------


def configure_cpu_limits(threads: int) -> None:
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
                *(b / "s19_inputs/raw" for b in bases),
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
    p.add_argument("--inputs", type=Path, default=None, help="Root directory to auto-resolve raw/pack-vt/novelty/stock")
    p.add_argument("--out", "--output-dir", dest="out", type=Path, default=None, help="Output directory")
    p.add_argument(
        "--score-dir", "--stage1-forecasts", dest="score_dirs", action="append", default=[],
        help="Repeatable clean Stage-1 donor NAME=DIR",
    )
    p.add_argument(
        "--hidden-npz", dest="hidden_npzs", action="append", default=[],
        help="Repeatable exported penultimate hidden NPZ NAME=PATH (from s21_export_hidden.py)",
    )
    p.add_argument(
        "--extra-panel", dest="extra_panels", action="append", default=[],
        help="Repeatable verified extra panel [NAME=]PATH[#col1,col2,...]",
    )
    p.add_argument("--extra-panels", dest="extra_panels_multi", nargs="+", default=[])
    p.add_argument("--lou-hist-panel", type=Path, default=None, help="Verified same-split LOU v1 panel")
    p.add_argument("--probability-inputs", nargs="+", default=[])

    # Explicit path overrides
    p.add_argument("--competition-root", type=Path, default=None)
    p.add_argument("--pack-vt", type=Path, default=None)
    p.add_argument("--novelty", type=Path, default=None)
    p.add_argument("--s18-stock-root", type=Path, default=None)
    p.add_argument("--s18-source", type=Path, default=None)
    p.add_argument("--no-stock", action="store_true")

    # Feature & fold selection options
    p.add_argument("--include-full-s13", action="store_true")
    p.add_argument("--val-stock-columns", type=int, default=0)
    p.add_argument("--stock-select-top", type=int, default=350)
    p.add_argument("--ple-top-k", type=int, default=64, help="Fit-only highest-gain numeric features for PLE (0=off)")
    p.add_argument("--ple-bins", type=int, default=16, help="Quantile bins per PLE numeric feature")
    p.add_argument("--anchor-exclude", type=str, default="")
    p.add_argument("--rich-competition", action="store_true")
    p.add_argument("--donor-conf-feats", action="store_true", help="Add Stage-1 confidence and disagreement features")
    p.add_argument("--latest-only", action="store_true")
    p.add_argument("--watch-fraction", type=float, default=0.20)
    p.add_argument(
        "--listnet-idcg-weight",
        action="store_true",
        help="Weight each feed's ListNet KL by K/IDCG(K) for Bayes-optimal Expected-NDCG E[Y_i/IDCG(K)|X]",
    )

    # Pure-neural Oracle-B clean Test-PL export
    p.add_argument(
        "--also-export-ex01",
        action="store_true",
        help="Train isolated EX01={0,1} scope on folds [2,3,4] and export test_pl_v4_s21_ex01.npy + _meta.json",
    )
    p.add_argument("--ex01-s21-weight", type=float, default=0.65, help="Blend weight of S21 vs Stage1 in EX01 PL")
    p.add_argument("--feed-weight-mode", choices=("uniform", "inv_len", "inv_sqrt_len"), default="uniform")
    p.add_argument("--unseen-feed-weight", type=float, default=1.0, help="Importance multiplier for unseen-heavy feeds (1.0=off)")
    p.add_argument("--unseen-weight-scope", choices=("long_unseen", "all_unseen", "hard_long_unseen50"), default="long_unseen")
    p.add_argument("--full-refit", action="store_true", help="After 5-fold OOF finishes untouched, refit 100%%-Val at CV-median epochs for Test")
    p.add_argument("--full-refit-scale", type=float, default=1.0)
    p.add_argument("--fullrefit-day2-weight", type=float, default=1.40, help="Day-2 recency weight applied STRICTLY inside --full-refit (default: 1.40)")
    p.add_argument("--sanitize-mode", choices=("none", "tier1", "tier1_louz", "tier12_louz"), default="tier1_louz",
                   help="Feature sanitization mode (default: tier1_louz)")
    p.add_argument("--extra-panel-npzs", action="append", default=[],
                   help="Comma/semicolon-separated (or repeatable) extra aligned NPZ panels (val, test, columns/cols/names)")
    p.add_argument("--drop-extra-cols", action="append", default=[],
                   help="Comma-separated (or repeatable) column names to exclude from extra panels (e.g. high-KS cols)")
    dwc_grp = p.add_mutually_exclusive_group()
    dwc_grp.add_argument("--add-donor-within-cat", dest="add_donor_within_cat", action="store_true", default=True,
                         help="Add leak-free per-feed within-category donor & decomposed-dispersion features (default: ON)")
    dwc_grp.add_argument("--no-donor-within-cat", dest="add_donor_within_cat", action="store_false",
                         help="Disable within-category donor & decomposed-dispersion features")
    anc_grp = p.add_mutually_exclusive_group()
    anc_grp.add_argument("--learnable-anchor-scale", dest="learnable_anchor_scale", action="store_true", default=True,
                         help="Learnable anchor residual scale (init 0.85, clamped [0.4, 1.3], default: ON)")
    anc_grp.add_argument("--no-learnable-anchor-scale", dest="learnable_anchor_scale", action="store_false",
                         help="Fix anchor residual scale at 1.0")
    p.add_argument("--outer-refit-scale", type=float, default=0.0,
                   help="Optional 4-fold outer refit epoch multiplier (>0 enables refit on fit+watch; 0=off)")

    # Model & training hyperparameters
    p.add_argument("--seeds", type=str, default="101,202,303", help="Comma-separated random seeds")
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--heads", type=int, default=0, help="Attention heads (0=auto: 6 for d_model=192)")
    p.add_argument("--loops", type=int, default=3)
    p.add_argument("--blocks", type=int, default=2)
    p.add_argument("--streams", type=int, default=4)
    p.add_argument("--experts", type=int, default=6)
    p.add_argument("--feat-dropout", type=float, default=0.15)
    p.add_argument("--dropout", type=float, default=0.22)
    p.add_argument("--weight-decay", type=float, default=0.03)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--batch-feeds", type=int, default=32)
    p.add_argument("--pair-budget", type=int, default=2_500_000)
    p.add_argument("--ema-decay", type=float, default=EMA_DECAY_DEFAULT)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")

    # Verification modes
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--quiet", action="store_true")
    return p


def main(args: argparse.Namespace | None = None) -> None:
    if args is None:
        args = build_arg_parser().parse_args()

    if args.self_test:
        run_self_test(args.out)
        return

    args.seeds = [int(x.strip()) for x in str(args.seeds).split(",") if x.strip()]
    require(len(args.seeds) >= 1 and len(set(args.seeds)) == len(args.seeds), "--seeds must be distinct integers")
    require(
        args.d_model >= 16 and args.loops >= 1 and args.blocks >= 1 and args.streams >= 1
        and (args.experts >= 1 or getattr(args, "recipe", None) is not None)
        and args.ple_top_k >= 0 and args.ple_bins >= 2,
        "invalid model or PLE dimensions",
    )
    require(
        0.0 <= args.feat_dropout < 1.0 and 0.0 <= args.dropout < 1.0 and args.weight_decay >= 0.0
        and args.lr > 0.0 and args.epochs >= 1 and args.patience >= 1 and args.batch_feeds >= 1
        and 0.05 <= args.watch_fraction <= 0.40 and args.stock_select_top >= 0,
        "invalid training hyperparameters",
    )

    device = resolve_device(args.device)
    if device.type == "cpu":
        configure_cpu_limits(args.threads)

    if args.fixture:
        require(args.out is not None, "--fixture requires --out PATH")
        with tempfile.TemporaryDirectory(
            prefix="s21-fixture-", dir=args.out.parent if args.out.parent.exists() else None
        ) as tmp:
            root = Path(tmp)
            stock_w = 24
            if args.stock_select_top >= stock_w:
                args.stock_select_top = 12
            if args.ple_top_k >= stock_w:
                args.ple_top_k = 16
            if args.epochs == 24:
                args.epochs = 4
            if args.d_model == 192:
                args.d_model = 48
            (
                candidates,
                user_embs,
                scores,
                extras,
                extra_col_names,
                hiddens,
                hidden_receipts,
                stock,
                receipts,
                folds,
            ) = make_fixture_dataset(root, stock_width=stock_w)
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
                user_embs,
                scores,
                extras,
                extra_col_names,
                hiddens,
                hidden_receipts,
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

    require(
        raw is not None and pack_vt is not None and novelty is not None,
        f"missing required input paths (competition_root={raw}, pack_vt={pack_vt}, novelty={novelty})",
    )
    require(sha(novelty) == NOVEL_SHA, "novelty panel does not match the frozen 512-Train snapshot")
    require((stock_root is None) == (stock_src is None), "stock panels require both --s18-stock-root and --s18-source")
    require(len(args.score_dirs) >= 1, "supply at least one clean Stage-1 donor via --score-dir NAME=PATH")

    all_extra_specs = [*args.extra_panels, *args.extra_panels_multi]

    layouts = {s: read_layout(raw, s) for s in CANON}
    folds = official_folds(layouts["val"])
    scores = s19g.stage1_inputs(args.score_dirs, layouts, args.probability_inputs)
    s19g.parse_anchor_exclude(args.anchor_exclude, scores)
    candidates = {s: s19l.read_candidates(raw, pack_vt, novelty, s, lo) for s, lo in layouts.items()}
    user_embs = {s: read_user_embeddings(pack_vt, s, lo) for s, lo in layouts.items()}
    extras, receipts, extra_col_names = load_extra_panels_with_names(
        all_extra_specs,
        args.lou_hist_panel,
        layouts,
        extra_panel_npzs=args.extra_panel_npzs,
        drop_extra_cols=args.drop_extra_cols,
    )
    hiddens, hidden_receipts, _ = load_hidden_panels(args.hidden_npzs, layouts, fixture=False)

    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="s21-stock-", dir=args.out) as tmp:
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
            user_embs,
            scores,
            extras,
            extra_col_names,
            hiddens,
            hidden_receipts,
            stock,
            receipts,
            args,
            args.out,
            folds,
            device,
            fixture=False,
            scratch=scratch,
        )


if __name__ == "__main__":
    main()
