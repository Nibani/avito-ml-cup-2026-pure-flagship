"""S23 Top-K Looped Pairwise Edge-Biased Transformer Reranker (Pure Neural Stage-2).

Architecture highlights:
1. Top-K Focus (`--top-k 32`, ranked strictly by clean Stage-1 donor anchor):
   Full-feed attention over 300 candidates faces 90,000 pairs and cannot afford rich
   multi-channel pairwise tensors. Focusing cleanly on the Top-32 Stage-1 candidates per
   feed cuts pair count 88x (1,024 pairs), unlocking an explicit dense multi-channel
   pairwise edge tensor `E[B, K, K, 22]` with edge-conditioned value aggregation!
2. Dense 22-Channel Pairwise Edge Tensor `E[B, K, K, 22]`:
   - Stage-1 donor deltas: `anchor_diff`, `donor_agreement` (signed fraction of donors
     ranking `i > j`), `max_donor_diff`, `min_donor_diff`.
   - Content/semantic rivalry: `item_emb_cos` (128d FP32), `dup90`, `same_cat`, plus
     optional `hid_m1_cos`, `hid_m2_cos` from exported Stage-1 hidden states.
   - Marketplace trade-offs: `asinh(f4_i - f4_j)` (price), `asinh(f5_i - f5_j)`
     (freshness), `asinh(f1_i - f1_j)`, `asinh(f3_i - f3_j)`.
   - Behavioral comparisons (auto-detected cleanly from loaded extra panels, 0 if absent):
     `lou_after_diff`, `lou_prior24h_diff`, `covis_hh_diff`, `covis_hc_diff`,
     `vel48h_diff`, `cf_diff`.
   - Feed context broadcast into edge MLP: `hrs_to_split_end_cap24 / 24`,
     `log1p(feed_len) / log1p(300)`, and `is_self_edge` (enabling the edge MLP to
     adaptively down-weight `lou_after_diff` and up-weight `lou_prior24h_diff` +
     `covis_hh_diff` in the last 6 hours of a split).
3. Looped Pairwise Edge-Biased Attention (`--loops 3`, shared weights across loops):
   - Edge encoder `MLP(E) -> (edge_attn_bias: B x H x K x K, edge_val_ctx: B x K x K x D_e)`.
   - Exact permutation-equivariant `rank_bias(r_i, r_j)` indexed by tie-safe anchor rank
     (NOT tensor slot index!), guaranteeing exact permutation equivariance within Top-K.
   - Edge-biased Multi-Head Self-Attention + Edge-Conditioned Value Aggregation
     `sum_j attn_ij * (V_j + W_e * edge_val_ctx_ij)` + dynamic inter-loop score bias
     + Pre-RMSNorm SwiGLU FFN + learnable residual gating + per-loop deep supervision
     `s_l = anchor + alpha_l * delta_l` (weights `0.25` on `L1..L_{L-1}`, `1.0` on `L_L`).
4. Full-Feed Reassembly & Exact Full-Feed |Delta-NDCG| Loss:
   - Preserves FULL NDCG across all `M in [5..300]` candidates via residual reassembly:
     `s_final[top_k] = anchor[top_k] + delta_top_k`, `s_final[tail] = anchor[tail]`.
   - Computes EXACT full-feed `|Delta-NDCG|` pairwise LambdaRank loss over ALL
     `(click, non-click)` pairs touching Top-K (`w_ij = |d(r_i) - d(r_j)| / IDCG_full`
     using full-feed ranks `0..M-1` and exact `IDCG_full`) + exact full-feed `ListNet` KL.
5. Strict Provenance & Leak Isolation:
   - ZERO Stage-3 Val-leakage: Top-K candidate selection and base anchor use ONLY signed
     clean Stage-1 donors (`training_updates_on_val == 0`, `valft_input == False`).
   - Strict 5-fold official user-disjoint CV, fit-only RobustScaler / PLE quantile bins /
     hidden MeanStdScaler, user-disjoint watch ES on exact full-feed NDCG, and optional
     `--also-export-ex01` exporting Oracle-B-clean `test_pl_v4_s23_ex01.npy` + `_meta.json`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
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

import numba as nb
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
    Layout,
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


REPORT = "s23_ranker_report.json"
SEED_BASE = 231202
EMA_DECAY_DEFAULT = 0.985
PL_SOFTMAX_T = 1.3
EX01 = frozenset((0, 1))
LAST_6H_SEC = 6 * 3600
BLEND_WEIGHTS = (0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 1.0)

# Exact 23 pairwise edge channels built on (B, K, K) inside the model.
# Channel 22 ("hid_src2_cos") is appended at the end so indices 0..21 stay 100% aligned
# with existing 22-channel W2H pretrained bodies (e.g. s23_w2h_top48_body.pt).
EDGE_CHANNEL_NAMES = (
    "anchor_diff",
    "donor_agreement",
    "max_donor_diff",
    "min_donor_diff",
    "item_emb_cos",
    "dup90",
    "same_cat",
    "hid_m1_cos",
    "hid_m2_cos",
    "f4_asinh_diff",
    "f5_asinh_diff",
    "f1_asinh_diff",
    "f3_asinh_diff",
    "lou_after_diff",
    "lou_prior24h_diff",
    "covis_hh_diff",
    "covis_hc_diff",
    "vel48h_diff",
    "cf_diff",
    "hrs_to_split_end_norm",
    "log1p_feed_len_norm",
    "is_self_edge",
    "hid_src2_cos",
)
NUM_EDGE_CHANNELS = len(EDGE_CHANNEL_NAMES)
assert NUM_EDGE_CHANNELS == 23

# Priority-ordered column auto-detection rules for the 6 behavioral edge channels.
BEHAVIORAL_EDGE_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "lou_after_diff",
        (
            "lou2_after_t1s1",
            "v4p_lou_t1s1_after",
            "lou_t1s1_after",
            "lou2_t1s1",
            "lou_hist_click",
        ),
    ),
    (
        "lou_prior24h_diff",
        (
            "v4p_lou_t1s1_prior_split_24h",
            "lou_t1s1_prior_split_24h",
            "lou2_before_t1s1",
            "v4p_lou_t1s1_before",
            "lou2_near24h_t1s1",
        ),
    ),
    (
        "covis_hh_diff",
        (
            "c3m_hh_rec_prox_wsum",
            "v4p_covis_coclick_max_all",
            "covis_coclick_max_all",
            "c3m_hh_cnt_max",
            "c3m_sf_coclick_rec_wsum",
        ),
    ),
    (
        "covis_hc_diff",
        (
            "c3m_hc_pos_lift_pool",
            "c3m_hc_clk_sum",
            "c3m_hc_rec_wsum",
            "v4p_covis_coclick_mean_rec20",
            "covis_coclick_mean_rec20",
        ),
    ),
    (
        "vel48h_diff",
        (
            "c3m_d_vel_48h_share",
            "c3m_d_deb_lift_48h",
            "c3m_d_hist_48h_share",
            "v4p_df5_next",
        ),
    ),
    (
        "cf_diff",
        (
            "v4p_bridged_cf_rec20",
            "bridged_cf_rec20",
            "pred_cf_recent20",
            "raw_plus_bridge",
            "bridged_cf",
            "pred_cf_all",
            "cf2_bridged_cf",
        ),
    ),
)

HRS_TO_END_CANDIDATES = (
    "v4p_hrs_to_split_end_cap24",
    "hrs_to_split_end_cap24",
)


# ---------------------------------------------------------------------------
# 1. Core Math, PLE, Edge Encoder, Rank Bias, and Looped Pairwise Transformer
# ---------------------------------------------------------------------------


def loop_supervision_weights(n_loops: int) -> tuple[float, ...]:
    """Per-loop deep-supervision weights: 0.25 on L1..L_{L-1}, 1.0 on final loop L_L."""
    require(n_loops >= 1, "--loops must be >= 1")
    if n_loops == 1:
        return (1.0,)
    return tuple([0.25] * (n_loops - 1) + [1.0])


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
    """Gorishniy et al. (NeurIPS 2022) Quantile-Binned Piecewise-Linear Embedding (PLE) in FP32."""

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
        require(bool(torch.isfinite(edges).all()), "PLE edges contain nonfinite values")
        require(bool((edges[:, 1:] >= edges[:, :-1]).all()), "PLE edges must be non-decreasing")

        self.k_feats = int(edges.shape[0])
        self.n_bins = int(edges.shape[1]) - 1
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
            nn.Linear(self.k_feats * self.n_bins, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Dropout(hidden_dropout),
        )

    def encode(self, x_raw: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x_raw.device.type, enabled=False):
            xf = x_raw.float()
            finite = torch.isfinite(xf)
            x_safe = torch.where(finite, xf, torch.zeros_like(xf))
            enc = ((x_safe.unsqueeze(-1) - self.bin_lo) / self.bin_safe_width).clamp(0.0, 1.0)
            valid = finite.unsqueeze(-1) & self.bin_valid.view(1, 1, self.k_feats, self.n_bins)
            return enc.masked_fill(~valid, 0.0)

    def forward(self, x_raw: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        enc = self.encode(x_raw)
        if self.training and self.feat_dropout > 0.0:
            keep = torch.empty(enc.shape[:3], device=enc.device, dtype=enc.dtype).bernoulli_(
                1.0 - self.feat_dropout
            )
            enc = enc * (keep / (1.0 - self.feat_dropout)).unsqueeze(-1)
        flat = enc.reshape(x_raw.shape[0], x_raw.shape[1], self.k_feats * self.n_bins)
        out = self.proj(flat.to(self.proj[0].weight.dtype))
        return out.masked_fill(~mask[:, :, None], 0.0)


class NodeInputEncoder(nn.Module):
    """Dual-branch node encoder fusing Tabular+PLE with optional 128d item_emb & hidden states."""

    def __init__(
        self,
        tab_dim: int,
        ple_edges: torch.Tensor | None,
        *,
        use_item_emb: bool = True,
        hidden_dim: int = 0,
        d_model: int = 192,
        feat_dropout: float = 0.15,
        dropout: float = 0.22,
    ):
        super().__init__()
        self.tab_dim = int(tab_dim)
        self.use_item_emb = bool(use_item_emb)
        self.hidden_dim = int(hidden_dim)
        self.d_model = int(d_model)

        self.tab_drop = nn.Dropout(feat_dropout)
        self.tab_proj = nn.Sequential(
            nn.Linear(tab_dim, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            RMSNorm(d_model),
        )
        self.ple = (
            PiecewiseLinearEmbedding(
                ple_edges, d_model=d_model, feat_dropout=feat_dropout, hidden_dropout=dropout
            )
            if ple_edges is not None
            else None
        )
        self.b1_norm = RMSNorm(d_model)

        self.emb_proj: nn.Module | None = None
        if self.use_item_emb:
            self.emb_proj = nn.Sequential(
                nn.LayerNorm(129),
                nn.Linear(129, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Dropout(dropout),
            )

        self.hid_drop: nn.Module | None = None
        self.hid_proj: nn.Module | None = None
        if self.hidden_dim > 0:
            self.hid_drop = nn.Dropout(feat_dropout)
            self.hid_proj = nn.Sequential(
                nn.LayerNorm(self.hidden_dim),
                nn.Linear(self.hidden_dim, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Dropout(dropout),
            )

        n_b2 = int(self.emb_proj is not None) + int(self.hid_proj is not None)
        if n_b2 > 0:
            self.b2_proj: nn.Module | None = nn.Sequential(
                nn.Linear(n_b2 * d_model, d_model),
                nn.LayerNorm(d_model),
            )
            self.film_gen: nn.Module | None = nn.Linear(d_model, 2 * d_model)
            nn.init.normal_(self.film_gen.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.film_gen.bias)
            self.b2_res_scale: nn.Parameter | None = nn.Parameter(torch.tensor(0.35))
        else:
            self.b2_proj = None
            self.film_gen = None
            self.b2_res_scale = None

        self.fuse_norm = RMSNorm(d_model)

    def forward(
        self,
        x_tab: torch.Tensor,
        x_ple: torch.Tensor | None,
        item_emb: torch.Tensor | None,
        item_emb_known: torch.Tensor | None,
        hidden: torch.Tensor | None,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        h_tab = self.tab_proj(self.tab_drop(x_tab))
        if self.ple is not None and x_ple is not None:
            h_b1 = self.b1_norm(h_tab + self.ple(x_ple, mask))
        else:
            h_b1 = self.b1_norm(h_tab)

        if self.b2_proj is None:
            return self.fuse_norm(h_b1).masked_fill(~mask[:, :, None], 0.0)

        b2_parts: list[torch.Tensor] = []
        target_dtype = h_b1.dtype

        if self.emb_proj is not None:
            require(item_emb is not None and item_emb_known is not None, "missing item_emb in batch")
            with torch.autocast(x_tab.device.type, enabled=False):
                ie_f = item_emb.float()
                ie_ok = item_emb_known & mask & (ie_f.abs().amax(dim=-1) > 0.0)
                ie_u = F.normalize(ie_f, dim=-1, eps=1e-6).masked_fill(~ie_ok.unsqueeze(-1), 0.0)
                emb_in = torch.cat((ie_u, ie_ok.float().unsqueeze(-1)), dim=-1)
            b2_parts.append(self.emb_proj(emb_in.to(target_dtype)))

        if self.hid_proj is not None and self.hid_drop is not None:
            require(hidden is not None, "missing hidden states in batch")
            b2_parts.append(self.hid_proj(self.hid_drop(hidden.to(target_dtype))))

        h_b2 = self.b2_proj(b2_parts[0] if len(b2_parts) == 1 else torch.cat(b2_parts, dim=-1))
        assert self.film_gen is not None and self.b2_res_scale is not None
        gamma, beta = self.film_gen(h_b2).chunk(2, dim=-1)
        scale = 1.0 + 0.5 * torch.tanh(gamma)
        fused = h_b1 * scale + 0.5 * beta + self.b2_res_scale.to(target_dtype) * h_b2
        return self.fuse_norm(fused).masked_fill(~mask[:, :, None], 0.0)


class PermutationEquivariantRankBias(nn.Module):
    """Pairwise attention rank bias indexed by tie-safe anchor rank (NOT tensor slot position).

    Computes exact competition rank `r_i = count_j(mask_j & (anchor_j > anchor_i))`, so
    permuting candidates in the input batch permutes `rank_bias` identically (100% equivariant).
    """

    def __init__(self, max_k: int, n_heads: int):
        super().__init__()
        self.max_k = int(max_k)
        self.n_heads = int(n_heads)
        self.q_rank_emb = nn.Embedding(self.max_k, n_heads)
        self.k_rank_emb = nn.Embedding(self.max_k, n_heads)
        self.rel_rank_emb = nn.Embedding(2 * self.max_k - 1, n_heads)
        for emb in (self.q_rank_emb, self.k_rank_emb, self.rel_rank_emb):
            nn.init.normal_(emb.weight, mean=0.0, std=0.02)

    def forward(self, anchor: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        with torch.autocast(anchor.device.type, enabled=False):
            a = anchor.float().masked_fill(~mask, -1e9)
            # r_i = number of valid candidates with strictly higher anchor score
            strictly_higher = (a[:, None, :] > a[:, :, None]) & mask[:, None, :]
            rank = strictly_higher.sum(dim=-1).clamp(0, self.max_k - 1)
            rank = rank.masked_fill(~mask, 0)
            rel = (rank[:, None, :] - rank[:, :, None]).clamp(-(self.max_k - 1), self.max_k - 1) + (self.max_k - 1)
            q_b = self.q_rank_emb(rank).unsqueeze(2)    # (B, K, 1, H)
            k_b = self.k_rank_emb(rank).unsqueeze(1)    # (B, 1, K, H)
            r_b = self.rel_rank_emb(rel)                # (B, K, K, H)
            bias = (q_b + k_b + r_b).permute(0, 3, 1, 2)  # (B, H, K, K)
            valid_pair = mask[:, :, None] & mask[:, None, :]
            return bias.masked_fill(~valid_pair.unsqueeze(1), 0.0)


class PairwiseEdgeEncoder(nn.Module):
    """MLP encoder mapping dense 22-channel pairwise edge tensor `E[B, K, K, 22]` into:
      - `edge_attn_bias`: `(B, H, K, K)` added to attention logits
      - `edge_val_ctx`:   `(B, K, K, d_edge_v)` aggregated via attention weights!
    """

    def __init__(
        self,
        edge_in_dim: int,
        n_heads: int,
        d_edge_v: int,
        edge_hidden: int = 64,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.edge_in_dim = int(edge_in_dim)
        self.n_heads = int(n_heads)
        self.d_edge_v = int(d_edge_v)
        self.edge_hidden = int(edge_hidden)

        self.mlp = nn.Sequential(
            nn.Linear(edge_in_dim, edge_hidden),
            RMSNorm(edge_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(edge_hidden, edge_hidden),
            RMSNorm(edge_hidden),
            nn.SiLU(),
        )
        # Small zero-mean residual init: loop 0 starts smoothly at the clean Stage-1 anchor
        # while guaranteeing nonzero step-0 gradients through both edge_attn_bias and edge_val_ctx.
        self.bias_proj = nn.Linear(edge_hidden, n_heads)
        self.val_proj = nn.Linear(edge_hidden, d_edge_v)
        nn.init.normal_(self.bias_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.bias_proj.bias)
        nn.init.normal_(self.val_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.val_proj.bias)

    @staticmethod
    def _pairwise_cos(vec: torch.Tensor | None, mask: torch.Tensor, offdiag: torch.Tensor, known: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len = mask.shape
        if vec is None or vec.shape[-1] == 0:
            return torch.zeros((bsz, seq_len, seq_len), device=mask.device, dtype=torch.float32)
        vf = vec.float()
        good = mask & (vf.abs().amax(dim=-1) > 0.0)
        if known is not None:
            good = good & known
        vu = F.normalize(vf, dim=-1, eps=1e-6)
        cos = torch.matmul(vu, vu.transpose(1, 2)).clamp(-1.0, 1.0)
        valid = good[:, :, None] & good[:, None, :] & offdiag
        return cos.masked_fill(~valid, 0.0)

    @staticmethod
    def build_edge_tensor(batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Build exact 22-channel FP32 pairwise edge tensor `E[B, K, K, 22]`."""
        mask = batch["mask"]
        bsz, seq_len = mask.shape
        device = mask.device
        with torch.autocast(device.type, enabled=False):
            eye = torch.eye(seq_len, device=device, dtype=torch.bool).unsqueeze(0)
            valid_pair = mask[:, :, None] & mask[:, None, :]
            offdiag = valid_pair & ~eye

            # 1. Stage-1 donor pairwise deltas (4 channels)
            anc = batch["anchor"].float().masked_fill(~mask, 0.0)
            anc_diff = ((anc[:, :, None] - anc[:, None, :]) * 0.25).clamp(-3.0, 3.0)

            donors = batch["donors"].float().masked_fill(~mask.unsqueeze(-1), 0.0)  # (B, K, D_s1)
            d_diff = donors[:, :, None, :] - donors[:, None, :, :]  # (B, K, K, D_s1)
            # Signed agreement in [-1, 1]: +1 if all donors rank i > j, -1 if j > i, 0 on tie/diag.
            gt = (d_diff > 1e-6).float()
            eq = (d_diff.abs() <= 1e-6).float()
            frac_gt = (gt + 0.5 * eq).mean(dim=-1)
            donor_agree = (2.0 * frac_gt - 1.0).masked_fill(~offdiag, 0.0)
            max_d_diff = (d_diff.amax(dim=-1) * 0.25).clamp(-3.0, 3.0).masked_fill(~offdiag, 0.0)
            min_d_diff = (d_diff.amin(dim=-1) * 0.25).clamp(-3.0, 3.0).masked_fill(~offdiag, 0.0)

            # 2. Content / semantic rivalry (5 base + 3rd hidden slot appended at ch 22)
            item_cos = PairwiseEdgeEncoder._pairwise_cos(
                batch.get("item_emb"), mask, offdiag, batch.get("item_emb_known")
            )
            dup90 = ((item_cos > 0.90) & offdiag).float()
            cat = batch["cat"]
            same_cat = ((cat[:, :, None] == cat[:, None, :]) & (cat[:, :, None] > 0) & offdiag).float()
            hid_m1_cos = PairwiseEdgeEncoder._pairwise_cos(batch.get("hid_src0"), mask, offdiag)
            hid_m2_cos = PairwiseEdgeEncoder._pairwise_cos(batch.get("hid_src1"), mask, offdiag)
            hid_src2_cos = PairwiseEdgeEncoder._pairwise_cos(batch.get("hid_src2"), mask, offdiag)

            # 3. Marketplace trade-offs: f4 (price), f5 (freshness), f1, f3 (4 channels)
            raw_f = batch["raw_f"].float()           # (B, K, 4): [f4, f5, f1, f3]
            raw_f_ok = batch["raw_f_valid"]          # (B, K, 4) bool
            f_edges: list[torch.Tensor] = []
            for ch in range(4):
                v = raw_f[:, :, ch]
                ok = raw_f_ok[:, :, ch] & mask
                v_safe = torch.where(ok, v, torch.zeros_like(v))
                pair_ok = ok[:, :, None] & ok[:, None, :] & offdiag
                diff = (torch.asinh(v_safe[:, :, None] - v_safe[:, None, :]) * 0.5).clamp(-4.0, 4.0)
                f_edges.append(diff.masked_fill(~pair_ok, 0.0))

            # 4. Behavioral comparisons: 6 auto-detected channels (0 if absent)
            behav = batch["behav_edges"].float()     # (B, K, 6)
            behav_ok = batch["behav_valid"]          # (B, K, 6) bool
            b_edges: list[torch.Tensor] = []
            for ch in range(6):
                v = behav[:, :, ch]
                ok = behav_ok[:, :, ch] & mask
                v_safe = torch.where(ok, v, torch.zeros_like(v))
                pair_ok = ok[:, :, None] & ok[:, None, :] & offdiag
                diff = (torch.asinh(v_safe[:, :, None] - v_safe[:, None, :]) * 0.5).clamp(-4.0, 4.0)
                b_edges.append(diff.masked_fill(~pair_ok, 0.0))

            # 5. Feed context broadcast into edge projection (3 channels)
            feed_ctx = batch["edge_feed_ctx"].float()  # (B, 2): [hrs_to_end/24, log1p(feed_len)/log1p(300)]
            hrs_norm = feed_ctx[:, 0].view(bsz, 1, 1).expand(bsz, seq_len, seq_len)
            flen_norm = feed_ctx[:, 1].view(bsz, 1, 1).expand(bsz, seq_len, seq_len)
            is_self = (eye & valid_pair).float()

            e = torch.stack(
                (
                    anc_diff,
                    donor_agree,
                    max_d_diff,
                    min_d_diff,
                    item_cos,
                    dup90,
                    same_cat,
                    hid_m1_cos,
                    hid_m2_cos,
                    f_edges[0],
                    f_edges[1],
                    f_edges[2],
                    f_edges[3],
                    b_edges[0],
                    b_edges[1],
                    b_edges[2],
                    b_edges[3],
                    b_edges[4],
                    b_edges[5],
                    hrs_norm,
                    flen_norm,
                    is_self,
                    hid_src2_cos,
                ),
                dim=-1,
            )
            return e.masked_fill(~valid_pair.unsqueeze(-1), 0.0)

    def forward(
        self,
        edge_raw: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        valid_pair = mask[:, :, None] & mask[:, None, :]
        h_e = self.mlp(edge_raw)
        edge_bias = self.bias_proj(h_e).permute(0, 3, 1, 2)  # (B, H, K, K)
        edge_val = self.val_proj(h_e)                        # (B, K, K, D_e)
        edge_bias = edge_bias.masked_fill(~valid_pair.unsqueeze(1), 0.0)
        edge_val = edge_val.masked_fill(~valid_pair.unsqueeze(-1), 0.0)
        return edge_bias, edge_val


class EdgeBiasedMultiHeadAttention(nn.Module):
    """Edge-Biased Multi-Head Self-Attention + Edge-Conditioned Value Aggregation.

    Computes:
      attn = softmax(Q K^T / sqrt(d_h) + edge_attn_bias + rank_bias + loop_score_bias)
      out_i = W_o (concat_h sum_j attn_{h,ij} V_{h,j}) + W_e (concat_h sum_j attn_{h,ij} edge_val_ctx_{ij})
    """

    def __init__(self, d_model: int, n_heads: int, d_edge_v: int, dropout: float):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.d_edge_v = int(d_edge_v)
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.norm = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.out = nn.Linear(d_model, d_model)
        self.edge_out = nn.Linear(n_heads * d_edge_v, d_model, bias=False)
        nn.init.normal_(self.edge_out.weight, mean=0.0, std=0.02)
        self.out_drop = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        edge_attn_bias: torch.Tensor,
        edge_val_ctx: torch.Tensor,
        rank_bias: torch.Tensor,
        dyn_score_bias: torch.Tensor | None,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, dim = h.shape
        z = self.norm(h)
        qkv = self.qkv(z).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)  # (B, H, K, d_h)

        # Compute 32x32 pairwise attention weights in FP32 for exact precision & padding invariance.
        with torch.autocast(h.device.type, enabled=False):
            logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
            logits = logits + edge_attn_bias.float() + rank_bias.float()
            if dyn_score_bias is not None:
                logits = logits + dyn_score_bias.float()
            logits = logits.masked_fill(~mask[:, None, None, :], -torch.inf)
            attn = torch.softmax(logits, dim=-1)
            attn = attn.masked_fill(~mask[:, None, :, None], 0.0)
            attn = self.attn_drop(attn)

            node_agg = torch.matmul(attn, v.float())                              # (B, H, K, d_h)
            edge_agg = torch.einsum("bhij,bijd->bhid", attn, edge_val_ctx.float())  # (B, H, K, D_e)

        node_flat = node_agg.transpose(1, 2).reshape(bsz, seq_len, dim).to(z.dtype)
        edge_flat = edge_agg.transpose(1, 2).reshape(bsz, seq_len, self.n_heads * self.d_edge_v).to(z.dtype)
        merged = self.out(node_flat) + self.edge_out(edge_flat)
        return self.out_drop(merged).masked_fill(~mask[:, :, None], 0.0)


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


class PairwiseEdgeTransformerBlock(nn.Module):
    """Single Edge-Biased Pairwise Transformer block with learnable residual gating."""

    def __init__(self, d_model: int, n_heads: int, d_edge_v: int, dropout: float):
        super().__init__()
        self.attn = EdgeBiasedMultiHeadAttention(d_model, n_heads, d_edge_v, dropout)
        self.ffn = SwiGLUFFN(d_model, dropout=dropout, mult=2.0)
        # Learnable per-channel residual scales (small smooth init with full step-0 gradient flow).
        self.attn_gate = nn.Parameter(torch.full((d_model,), 0.25))
        self.ffn_gate = nn.Parameter(torch.full((d_model,), 0.25))

    def forward(
        self,
        h: torch.Tensor,
        edge_attn_bias: torch.Tensor,
        edge_val_ctx: torch.Tensor,
        rank_bias: torch.Tensor,
        dyn_score_bias: torch.Tensor | None,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        a_out = self.attn(h, edge_attn_bias, edge_val_ctx, rank_bias, dyn_score_bias, mask)
        h = (h + self.attn_gate.to(h.dtype) * a_out).masked_fill(~mask[:, :, None], 0.0)
        f_out = self.ffn(h, mask)
        h = (h + self.ffn_gate.to(h.dtype) * f_out).masked_fill(~mask[:, :, None], 0.0)
        return h


class S23TopKPairwiseReranker(nn.Module):
    """Looped Pairwise Edge-Biased Top-K Transformer Reranker (S23)."""

    def __init__(
        self,
        tab_dim: int,
        ple_edges: torch.Tensor | None,
        *,
        top_k: int = 32,
        use_item_emb: bool = True,
        hidden_dim: int = 0,
        d_model: int = 192,
        n_heads: int = 6,
        n_blocks: int = 1,
        n_loops: int = 3,
        edge_hidden: int = 64,
        d_edge_v: int = 0,
        feat_dropout: float = 0.15,
        dropout: float = 0.22,
        learnable_anchor_scale: bool = True,
        anchor_scale_init: float = 0.85,
        anchor_scale_min: float = 0.40,
        anchor_scale_max: float = 1.30,
    ):
        super().__init__()
        self.tab_dim = int(tab_dim)
        self.top_k = int(top_k)
        self.use_item_emb = bool(use_item_emb)
        self.hidden_dim = int(hidden_dim)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_blocks = int(n_blocks)
        self.n_loops = int(n_loops)
        self.head_dim = d_model // n_heads
        self.d_edge_v = int(d_edge_v) if d_edge_v > 0 else self.head_dim
        self.learnable_anchor_scale = bool(learnable_anchor_scale)
        self.anchor_scale_min = float(anchor_scale_min)
        self.anchor_scale_max = float(anchor_scale_max)

        self.node_encoder = NodeInputEncoder(
            tab_dim=tab_dim,
            ple_edges=ple_edges,
            use_item_emb=use_item_emb,
            hidden_dim=hidden_dim,
            d_model=d_model,
            feat_dropout=feat_dropout,
            dropout=dropout,
        )
        self.edge_encoder = PairwiseEdgeEncoder(
            edge_in_dim=NUM_EDGE_CHANNELS,
            n_heads=n_heads,
            d_edge_v=self.d_edge_v,
            edge_hidden=edge_hidden,
            dropout=min(dropout, 0.15),
        )
        self.rank_bias = PermutationEquivariantRankBias(max_k=top_k, n_heads=n_heads)

        # Ouro/Huginn-style loop embeddings + gated input injection + inter-loop score bias.
        self.loop_embed = nn.Embedding(n_loops, d_model)
        nn.init.normal_(self.loop_embed.weight, mean=0.0, std=0.15)
        self.loop_gate = nn.Linear(3 * d_model, d_model)
        nn.init.normal_(self.loop_gate.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.loop_gate.bias)
        self.loop_in_norm = RMSNorm(d_model)

        self.loop_score_bias = nn.Sequential(
            nn.Linear(1, 16),
            nn.SiLU(),
            nn.Linear(16, n_heads),
        )
        nn.init.normal_(self.loop_score_bias[2].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.loop_score_bias[2].bias)

        # Shared Pairwise Edge-Biased Transformer blocks across all L loops.
        self.blocks = nn.ModuleList(
            [
                PairwiseEdgeTransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_edge_v=self.d_edge_v,
                    dropout=dropout,
                )
                for _ in range(n_blocks)
            ]
        )

        # Shared readout MLP + per-loop learnable residual scale alpha_l.
        self.out_norm = RMSNorm(d_model)
        head_hid = max(32, d_model // 2)
        self.score_head = nn.Sequential(
            nn.Linear(d_model, head_hid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hid, 1),
        )
        nn.init.normal_(self.score_head[3].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.score_head[3].bias)
        self.loop_alpha = nn.Parameter(torch.full((n_loops,), 0.15))
        if self.learnable_anchor_scale:
            self.anchor_scale = nn.Parameter(torch.tensor(float(anchor_scale_init)))
        else:
            self.register_parameter("anchor_scale", None)

    def effective_anchor_scale(self) -> torch.Tensor:
        if self.anchor_scale is None:
            return self.loop_alpha.new_tensor(1.0, dtype=torch.float32)
        return self.anchor_scale.float().clamp(self.anchor_scale_min, self.anchor_scale_max)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        return_diagnostics: bool = False,
    ) -> dict[str, object]:
        x_tab = batch["x"]
        x_ple = batch.get("x_ple")
        item_emb = batch.get("item_emb")
        item_emb_known = batch.get("item_emb_known")
        hidden = batch.get("hidden")
        anchor = batch["anchor"]
        mask = batch["mask"]

        bsz, seq_len, _ = x_tab.shape
        x_in = self.node_encoder(x_tab, x_ple, item_emb, item_emb_known, hidden, mask)
        edge_raw = self.edge_encoder.build_edge_tensor(batch)
        edge_attn_bias, edge_val_ctx = self.edge_encoder(edge_raw.to(x_in.dtype), mask)
        rank_b = self.rank_bias(anchor, mask)

        h = x_in
        loop_logits: list[torch.Tensor] = []
        loop_deltas: list[torch.Tensor] = []
        valid_pair = mask[:, :, None] & mask[:, None, :]
        prev_scores: torch.Tensor | None = None
        a_scale = self.effective_anchor_scale()

        for r in range(self.n_loops):
            step_e = self.loop_embed.weight[r].to(x_in.dtype).view(1, 1, self.d_model)
            gate_in = torch.cat((h, x_in, step_e.expand(bsz, seq_len, self.d_model)), dim=-1)
            gate = torch.sigmoid(self.loop_gate(gate_in))
            inject = self.loop_in_norm(x_in + step_e)
            h = (h + gate * inject).masked_fill(~mask[:, :, None], 0.0)

            dyn_bias: torch.Tensor | None = None
            if prev_scores is not None:
                with torch.autocast(h.device.type, enabled=False):
                    ps = prev_scores.float().masked_fill(~mask, 0.0)
                    pdiff = torch.tanh((ps[:, :, None] - ps[:, None, :]) * 0.5).unsqueeze(-1)
                    dyn_bias = self.loop_score_bias(pdiff.to(self.loop_score_bias[0].weight.dtype)).permute(0, 3, 1, 2)
                    dyn_bias = dyn_bias.masked_fill(~valid_pair.unsqueeze(1), 0.0)

            for blk in self.blocks:
                h = blk(h, edge_attn_bias, edge_val_ctx, rank_b, dyn_bias, mask)

            raw_d = self.score_head(self.out_norm(h)).squeeze(-1).float()
            bounded_d = 4.0 * torch.tanh(raw_d / 4.0)
            delta_r = (self.loop_alpha[r].float() * bounded_d).masked_fill(~mask, 0.0)
            logits_r = (a_scale * anchor.float()).masked_fill(~mask, 0.0) + delta_r
            loop_deltas.append(delta_r)
            loop_logits.append(logits_r)
            prev_scores = logits_r

        out: dict[str, object] = {
            "logits": loop_logits[-1],
            "delta": loop_deltas[-1],
            "loop_logits": loop_logits,
            "loop_deltas": loop_deltas,
            "anchor_scale": a_scale,
        }
        if return_diagnostics:
            out["edge_raw"] = edge_raw
            out["edge_attn_bias"] = edge_attn_bias
            out["edge_val_ctx"] = edge_val_ctx
            out["rank_bias"] = rank_b
        return out


# Exact partition of S23TopKPairwiseReranker state_dict keys into:
#   - SHARED_BODY_PREFIXES: W2H-pretrained shared pairwise core backbone
#   - VAL_ONLY_PREFIXES:    Val-specific tabular/PLE/hidden/head layers kept freshly initialized
SHARED_BODY_PREFIXES: tuple[str, ...] = (
    "edge_encoder.",           # edge_mlp, edge_bias_proj, edge_val_proj
    "rank_bias.",              # permutation-equivariant rank_bias
    "loop_embed.",             # loop_embed
    "loop_gate.",              # recurrent loop input gate
    "loop_in_norm.",           # recurrent loop input norm
    "loop_score_bias.",        # dynamic inter-loop score bias
    "blocks.",                 # pairwise transformer layers (incl. attn.edge_out / SwiGLU)
    "node_encoder.emb_proj.",  # node_emb_proj (128d unit item_emb + known flag)
)

VAL_ONLY_PREFIXES: tuple[str, ...] = (
    "node_encoder.tab_proj.",
    "node_encoder.ple.",
    "node_encoder.b1_norm.",
    "node_encoder.hid_proj.",
    "node_encoder.b2_proj.",
    "node_encoder.film_gen.",
    "node_encoder.b2_res_scale",
    "node_encoder.fuse_norm.",
    "out_norm.",
    "score_head.",
    "loop_alpha",
    "anchor_scale",
)


def is_shared_body_key(key: str) -> bool:
    return any(key.startswith(pref) for pref in SHARED_BODY_PREFIXES)


def is_val_only_key(key: str) -> bool:
    return any(key == pref or key.startswith(pref) for pref in VAL_ONLY_PREFIXES)


def classify_shared_body_group(key: str) -> str:
    if key.startswith("edge_encoder.mlp."):
        return "edge_mlp"
    if key.startswith("edge_encoder.bias_proj."):
        return "edge_bias_proj"
    if key.startswith("edge_encoder.val_proj."):
        return "edge_val_proj"
    if key.startswith("blocks.") and ".attn.edge_out." in key:
        return "edge_val_out"
    if key.startswith("blocks."):
        return "blocks"
    if key.startswith("rank_bias."):
        return "rank_bias"
    if key.startswith("loop_embed."):
        return "loop_embed"
    if key.startswith("loop_gate.") or key.startswith("loop_in_norm."):
        return "loop_gate_norm"
    if key.startswith("loop_score_bias."):
        return "loop_score_bias"
    if key.startswith("node_encoder.emb_proj."):
        return "node_emb_proj"
    return "other"


def load_s23_body_checkpoint(path: Path, *, fixture: bool = False) -> dict:
    """Load and verify a zero-leak W2H-pretrained S23 shared backbone checkpoint (`s23_w2h_body.pt`)."""
    ckpt_path = Path(path)
    require(ckpt_path.is_file(), f"--init-body-ckpt file not found: {ckpt_path}")
    ckpt_sha = sha(ckpt_path)

    payload = torch.load(ckpt_path, weights_only=True, map_location="cpu")
    require(isinstance(payload, dict), f"invalid S23 body checkpoint payload in {ckpt_path}")

    prov = payload.get("provenance")
    require(isinstance(prov, dict), f"S23 body checkpoint missing provenance metadata: {ckpt_path}")
    require(
        prov.get("status") == "COMPLETE"
        and int(prov.get("training_updates_on_val", -1)) == 0
        and prov.get("val_labels_read", True) is False
        and prov.get("test_labels_read", True) is False
        and prov.get("u_vt_excluded", False) is True
        and int(prov.get("u_vt_overlap_in_pretrain", 1)) == 0
        and prov.get("stage1_model_scores_used", True) is False
        and prov.get("external_teacher", True) is False
        and (fixture or not bool(prov.get("fixture", False))),
        f"S23 body checkpoint failed zero-leak provenance verification: {prov}",
    )

    # Verify sibling manifest if present alongside checkpoint.
    manifest_path = ckpt_path.with_name(f"{ckpt_path.stem}_manifest.json")
    manifest_sha: str | None = None
    if manifest_path.is_file():
        mrec = json.loads(manifest_path.read_bytes())
        expected_sha = mrec.get("sha256") or mrec.get("files", {}).get(ckpt_path.name)
        require(
            expected_sha == ckpt_sha
            and int(mrec.get("training_updates_on_val", -1)) == 0
            and mrec.get("val_labels_read", True) is False
            and mrec.get("u_vt_excluded", False) is True
            and (fixture or not bool(mrec.get("fixture", False))),
            f"S23 body checkpoint manifest mismatch or invalid provenance: {manifest_path}",
        )
        manifest_sha = sha(manifest_path)

    raw_sd = payload.get("body_state_dict")
    if raw_sd is None:
        raw_sd = payload.get("state_dict")
    require(isinstance(raw_sd, dict) and len(raw_sd) > 0, f"empty body_state_dict in {ckpt_path}")

    body_sd: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if not is_shared_body_key(k) or is_val_only_key(k):
            continue
        require(isinstance(v, torch.Tensor), f"non-tensor entry {k!r} in body_state_dict")
        require(bool(torch.isfinite(v).all()), f"nonfinite tensor {k!r} in body_state_dict")
        body_sd[k] = v.detach().cpu().clone()

    require(len(body_sd) > 0, f"no shared S23 backbone keys found in {ckpt_path}")
    return {
        "path": str(ckpt_path),
        "file": ckpt_path.name,
        "sha256": ckpt_sha,
        "manifest": None if manifest_sha is None else manifest_path.name,
        "manifest_sha256": manifest_sha,
        "provenance": dict(prov),
        "arch": dict(payload.get("arch", {})),
        "body_state_dict": body_sd,
    }


@torch.no_grad()
def apply_pretrained_body(
    model: S23TopKPairwiseReranker,
    body_ckpt: dict,
) -> tuple[set[str], dict]:
    """Transfer ONLY matching-shape shared backbone keys into `model`, preserving fresh Val layers."""
    body_sd: dict[str, torch.Tensor] = body_ckpt["body_state_dict"]
    model_sd = model.state_dict()

    loaded_keys: set[str] = set()
    loaded_params = 0
    skipped_shape: list[dict[str, object]] = []
    skipped_missing: list[str] = []
    group_counts: dict[str, int] = {}
    adapted_22_to_23 = False

    for k, src_t in body_sd.items():
        if not is_shared_body_key(k) or is_val_only_key(k):
            continue
        if k not in model_sd:
            skipped_missing.append(k)
            continue
        dst_t = model_sd[k]
        if tuple(src_t.shape) != tuple(dst_t.shape):
            # Clean backwards-compatible warm-start from 22-ch W2H body (e.g. s23_w2h_top48_body.pt)
            # into 23-ch v3 edge encoder: copy channels 0..21 exact, zero-init channel 22 ("hid_src2_cos").
            if (
                k == "edge_encoder.mlp.0.weight"
                and src_t.ndim == 2
                and dst_t.ndim == 2
                and src_t.shape[0] == dst_t.shape[0]
                and src_t.shape[1] == 22
                and dst_t.shape[1] == 23
            ):
                dst_t[:, :22].copy_(src_t.to(device=dst_t.device, dtype=dst_t.dtype))
                dst_t[:, 22:].zero_()
                loaded_keys.add(k)
                loaded_params += int(dst_t.numel())
                grp = classify_shared_body_group(k)
                group_counts[grp] = group_counts.get(grp, 0) + 1
                adapted_22_to_23 = True
                continue
            skipped_shape.append(
                {"key": k, "ckpt_shape": list(src_t.shape), "model_shape": list(dst_t.shape)}
            )
            continue
        dst_t.copy_(src_t.to(device=dst_t.device, dtype=dst_t.dtype))
        loaded_keys.add(k)
        loaded_params += int(dst_t.numel())
        grp = classify_shared_body_group(k)
        group_counts[grp] = group_counts.get(grp, 0) + 1

    require(
        len(loaded_keys) > 0,
        f"zero matching-shape shared backbone keys loaded from {body_ckpt.get('file', 'body_ckpt')} "
        f"(skipped_shape={len(skipped_shape)}, skipped_missing={len(skipped_missing)})",
    )
    require(
        not any(is_val_only_key(k) for k in loaded_keys),
        "internal error: Val-only key was unexpectedly loaded from body checkpoint",
    )
    transfer_info = {
        "ckpt_file": body_ckpt.get("file"),
        "ckpt_sha256": body_ckpt.get("sha256"),
        "n_loaded": len(loaded_keys),
        "loaded_params": loaded_params,
        "loaded_groups": group_counts,
        "adapted_22_to_23": adapted_22_to_23,
        "skipped_shape_mismatch": skipped_shape,
        "skipped_missing": skipped_missing,
    }
    return loaded_keys, transfer_info


# ---------------------------------------------------------------------------
# 2. Exact Full-Feed |Delta-NDCG| Pairwise Loss + Full-Feed ListNet KL
# ---------------------------------------------------------------------------


def exact_full_lambda_ndcg_loss(
    s_topk: torch.Tensor,
    y_topk: torch.Tensor,
    mask_topk: torch.Tensor,
    tail_anchor: torch.Tensor | None,
    tail_y: torch.Tensor | None,
    tail_mask: torch.Tensor | None,
    *,
    feed_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """EXACT full-feed |Delta-NDCG| pairwise loss on ALL (click, non-click) pairs touching Top-K.

    Uses exact full-feed ranks `0..M-1` across `cat([s_topk, tail_anchor])` and exact
    full-feed `IDCG_full`, with zero double counting across:
      - Block 1: (Top-K clicks) x (All full-feed non-clicks)
      - Block 2: (Tail clicks)  x (Top-K non-clicks)
    """
    with torch.autocast(s_topk.device.type, enabled=False):
        s_tk = s_topk.float()
        k_b = s_tk.shape[1]
        has_tail = tail_anchor is not None and tail_y is not None and tail_mask is not None and tail_anchor.shape[1] > 0

        if has_tail:
            assert tail_anchor is not None and tail_y is not None and tail_mask is not None
            full_s = torch.cat((s_tk, tail_anchor.float()), dim=1)
            full_y = torch.cat((y_topk, tail_y), dim=1)
            full_mask = torch.cat((mask_topk, tail_mask), dim=1)
        else:
            full_s = s_tk
            full_y = y_topk
            full_mask = mask_topk

        click_full = (full_y > 0) & full_mask
        rest_full = (full_y <= 0) & full_mask
        pos_cnt = click_full.sum(dim=1)
        click_tk = click_full[:, :k_b]
        rest_tk = rest_full[:, :k_b]

        if has_tail:
            click_tail = click_full[:, k_b:]
            has_pair = (click_tk.any(dim=1) & rest_full.any(dim=1)) | (click_tail.any(dim=1) & rest_tk.any(dim=1))
        else:
            has_pair = click_tk.any(dim=1) & rest_tk.any(dim=1)

        active = (pos_cnt >= 1) & rest_full.any(dim=1) & has_pair
        if not active.any():
            return (s_tk * 0.0).sum()

        sa_full = full_s[active]
        ca_full = click_full[active]
        ra_full = rest_full[active]
        va_full = ca_full | ra_full
        cnt = pos_cnt[active]
        m_b = sa_full.shape[1]

        # Exact full-feed descending ranks over ALL M candidates (padded forced to end).
        perm = sa_full.detach().masked_fill(~va_full, -torch.inf).argsort(dim=1, descending=True, stable=True)
        ranks = torch.arange(m_b, device=sa_full.device)
        order = torch.empty_like(perm)
        order.scatter_(1, perm, ranks.unsqueeze(0).expand_as(order))

        disc = 1.0 / torch.log2(ranks.float() + 2.0)
        idcg = disc.cumsum(0)[cnt - 1].clamp_min(1e-8)
        d_full = disc[order]  # (Ba, M_b)
        d_tk = d_full[:, :k_b]

        s_safe = sa_full.masked_fill(~va_full, 0.0)

        # Block 1: (Top-K clicks) x (All non-clicks in full feed)
        ca_tk = ca_full[:, :k_b]
        pair1 = ca_tk[:, :, None] & ra_full[:, None, :]
        w1 = ((d_tk[:, :, None] - d_full[:, None, :]).abs() / idcg[:, None, None]).masked_fill(~pair1, 0.0)
        margin1 = s_safe[:, :k_b, None] - s_safe[:, None, :]
        loss_per_feed = (F.softplus(-margin1) * w1).masked_fill(~pair1, 0.0).sum(dim=(1, 2))
        weight_per_feed = w1.sum(dim=(1, 2))

        # Block 2: (Tail clicks) x (Top-K non-clicks)
        if has_tail:
            ca_tail = ca_full[:, k_b:]
            ra_tk = ra_full[:, :k_b]
            d_tail = d_full[:, k_b:]
            pair2 = ca_tail[:, :, None] & ra_tk[:, None, :]
            w2 = ((d_tail[:, :, None] - d_tk[:, None, :]).abs() / idcg[:, None, None]).masked_fill(~pair2, 0.0)
            margin2 = s_safe[:, k_b:, None] - s_safe[:, None, :k_b]
            loss_per_feed = loss_per_feed + (F.softplus(-margin2) * w2).masked_fill(~pair2, 0.0).sum(dim=(1, 2))
            weight_per_feed = weight_per_feed + w2.sum(dim=(1, 2))

        per_feed = loss_per_feed / weight_per_feed.clamp_min(1e-8)
        if feed_weight is not None:
            wf = feed_weight[active].float()
            return (per_feed * wf).sum() / wf.sum().clamp_min(1e-8)
        return per_feed.mean()


def full_listnet_kl_loss(
    s_topk: torch.Tensor,
    y_topk: torch.Tensor,
    mask_topk: torch.Tensor,
    tail_anchor: torch.Tensor | None,
    tail_y: torch.Tensor | None,
    tail_mask: torch.Tensor | None,
    *,
    idcg_weight: bool = False,
    feed_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact full-feed ListNet KL(q || softmax(full_s)) calibrating Top-K scores against tail.

    When idcg_weight=True, multiplies each feed's KL loss by K / IDCG(K) before averaging so the
    Bayes-optimal softmax target matches Expected-NDCG q_i = E[Y_i / IDCG(K) | X].
    """
    with torch.autocast(s_topk.device.type, enabled=False):
        s_tk = s_topk.float()
        has_tail = tail_anchor is not None and tail_y is not None and tail_mask is not None and tail_anchor.shape[1] > 0
        if has_tail:
            assert tail_anchor is not None and tail_y is not None and tail_mask is not None
            full_s = torch.cat((s_tk, tail_anchor.float()), dim=1)
            full_y = torch.cat((y_topk, tail_y), dim=1)
            full_mask = torch.cat((mask_topk, tail_mask), dim=1)
        else:
            full_s = s_tk
            full_y = y_topk
            full_mask = mask_topk

        y = (full_y.float() > 0.0).float() * full_mask.float()
        pos_cnt = y.sum(dim=1)
        len_cnt = full_mask.float().sum(dim=1)
        active = (pos_cnt > 0.0) & (pos_cnt < len_cnt)
        if not active.any():
            return (s_tk * 0.0).sum()

        sa = full_s[active]
        ma = full_mask[active]
        ya = y[active]
        ka = pos_cnt[active]
        qa = ya / ka.unsqueeze(1)

        log_p = torch.log_softmax(sa.masked_fill(~ma, -torch.inf), dim=1).masked_fill(~ma, 0.0)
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


def compute_s23_loss(
    out: dict[str, object],
    batch: dict[str, torch.Tensor],
    loop_weights: tuple[float, ...],
    *,
    listnet_idcg_weight: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combined per-loop deep-supervised loss: 0.55 * ExactFullLambdaNDCG + 0.45 * FullListNetKL."""
    loop_logits: list[torch.Tensor] = out["loop_logits"]  # type: ignore[assignment]
    require(len(loop_logits) == len(loop_weights), "loop_logits and loop_weights length mismatch")

    y_tk = batch["target"]
    mask_tk = batch["mask"]
    tail_anc = batch.get("tail_anchor")
    tail_y = batch.get("tail_target")
    tail_mask = batch.get("tail_mask")
    fw = batch.get("feed_weight")
    a_scale = out.get("anchor_scale")
    if tail_anc is not None and isinstance(a_scale, torch.Tensor):
        tail_anc = a_scale.float() * tail_anc.float()

    total_w = float(sum(loop_weights))
    total = loop_logits[-1].new_zeros(())
    last_lam = 0.0
    last_kl = 0.0

    for w, logits_r in zip(loop_weights, loop_logits, strict=True):
        lam_r = exact_full_lambda_ndcg_loss(logits_r, y_tk, mask_tk, tail_anc, tail_y, tail_mask, feed_weight=fw)
        kl_r = full_listnet_kl_loss(
            logits_r, y_tk, mask_tk, tail_anc, tail_y, tail_mask, idcg_weight=listnet_idcg_weight, feed_weight=fw
        )
        total = total + (w / total_w) * (0.55 * lam_r + 0.45 * kl_r)
        last_lam = float(lam_r.detach())
        last_kl = float(kl_r.detach())

    return total, {
        "total": float(total.detach()),
        "lambda_ndcg_full": last_lam,
        "listnet_kl_full": last_kl,
    }


# ---------------------------------------------------------------------------
# 3. Fit-Only Scalers & Fit-Only Behavioral PLE Edges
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


def _ple_priority_score(col_name: str) -> int:
    """Priority order for PLE continuous behavioral & anchor channels (higher = selected first)."""
    cl = col_name.lower()
    if cl in (
        "anchor",
        "donor_std",
        "donor_spread",
        "gap_to_top1",
        "gap_to_top2",
        "gap_to_next",
        "gap_to_prev",
        "gap_to_tail_max",
        "f4_asinh",
        "f5_asinh",
        "f4_topk_z",
        "f5_topk_z",
        "f4_feed_z",
        "f5_feed_z",
        "hrs_to_split_end_cap24",
    ):
        return 100
    if any(
        tok in cl
        for tok in (
            "c3m_",
            "v4p_",
            "lou2_",
            "lou_",
            "bridged_cf",
            "pred_cf",
            "raw_cf",
            "raw_plus_bridge",
            "cf2_",
            "covis",
        )
    ):
        # Prefer raw/continuous behavioral channels over binary flags
        if cl.startswith("has_") or "_has_" in cl or cl.endswith("_is_top1"):
            return 20
        return 90
    if any(tok in cl for tok in ("knn15", "n38", "n43", "closest_hist", "donor_z_")):
        return 75
    if cl.startswith(("f1_", "f2_", "f3_")):
        return 60
    return 10


def fit_ple_spec(
    x_fit: np.ndarray,
    col_names: list[str],
    k_ple: int,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Strictly fit-only quantile-binned PLE selection & bin edge fitting (100% pure-neural)."""
    n_rows, n_cols = x_fit.shape
    require(n_rows > 0 and n_cols == len(col_names) and n_bins >= 2, "invalid input for PLE fitting")
    if k_ple <= 0:
        return np.empty(0, dtype=np.int64), np.empty((0, n_bins + 1), dtype=np.float32), []

    candidates: list[tuple[int, int]] = []
    for c in range(n_cols):
        col = x_fit[:, c]
        fin = np.isfinite(col)
        if not fin.any():
            continue
        v = col[fin]
        if float(np.max(v)) - float(np.min(v)) <= 1e-8:
            continue
        # Require at least 3 distinct values so continuous PLE bins are meaningful
        sample_v = v[: min(len(v), 4096)]
        if np.unique(sample_v).size < 3:
            continue
        candidates.append((-_ple_priority_score(col_names[c]), c))

    if not candidates:
        return np.empty(0, dtype=np.int64), np.empty((0, n_bins + 1), dtype=np.float32), []

    candidates.sort()
    k_eff = min(int(k_ple), len(candidates))
    ple_cols = np.asarray([c for _, c in candidates[:k_eff]], dtype=np.int64)
    ple_names = [col_names[int(c)] for c in ple_cols]

    q_grid = np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float64)
    edges = np.empty((k_eff, n_bins + 1), dtype=np.float32)
    for j, col_idx in enumerate(ple_cols):
        col = x_fit[:, int(col_idx)]
        v = col[np.isfinite(col)].astype(np.float64, copy=False)
        q = np.quantile(v, q_grid)
        edges[j] = np.maximum.accumulate(q.astype(np.float32))

    require(
        bool(np.isfinite(edges).all()) and bool((edges[:, 1:] >= edges[:, :-1]).all()),
        "fitted PLE quantile edges failed monotonicity/finiteness check",
    )
    return ple_cols, edges, ple_names


# ---------------------------------------------------------------------------
# 4. Data Loading: Extra Panels, Hidden States (--hidden-dir / --hidden-npz), Top-K Builder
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
    layouts: dict[str, Layout],
    *,
    extra_panel_npzs: str | list[str] | None = None,
    drop_extra_cols: str | list[str] | None = None,
) -> tuple[dict[str, np.ndarray], dict, list[str]]:
    """Load verified label-free extra panels + arbitrary aligned NPZ panels."""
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


@dataclass
class HiddenSource:
    """Single clean Stage-1 hidden state source (e.g., M1_ep1 or M2_ep1)."""

    name: str
    arrays: dict[str, np.ndarray]  # {"val": (N_val, D), "test": (N_test, D)} (ndarray or memmap)
    vec_cols: np.ndarray           # column indices used for pairwise cosine (excluding *_l2norm)
    columns: list[str]
    receipt: dict


def _load_one_hidden_npz(
    name: str,
    path: Path,
    layouts: dict[str, Layout],
    *,
    fixture: bool = False,
) -> HiddenSource:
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
        f"{name}: hidden NPZ manifest failed clean label-free provenance",
    )
    require(
        record.get("files", {}).get(path.name) == sha(path),
        f"{name}: hidden NPZ SHA256 does not match manifest",
    )
    arrays: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as pack:
        cols = [str(c) for c in pack["columns"]]
        require(len(cols) >= 1 and len(set(cols)) == len(cols), f"{name}: invalid hidden columns")
        for split, lo in layouts.items():
            kfield = f"{split}_keys_sha256"
            require(
                kfield in pack and str(pack[kfield].item()) == key_sha(*lo.keys),
                f"{name}: {split} canonical keys_sha256 mismatch",
            )
            arr = pack[split]
            require(
                arr.shape == (len(lo.feed), len(cols)) and bool(np.isfinite(arr).all()),
                f"{name}: invalid {split} hidden array shape {arr.shape} or nonfinite values",
            )
            arrays[split] = arr.astype(np.float16, copy=False)

    vec_idx = [i for i, c in enumerate(cols) if not c.lower().endswith("_l2norm")]
    if not vec_idx:
        vec_idx = list(range(len(cols)))
    receipt = {
        "kind": "hidden_npz",
        "file": path.name,
        "sha256": sha(path),
        "manifest": manifest_path.name,
        "manifest_sha256": sha(manifest_path),
        "columns": len(cols),
        "vec_dim": len(vec_idx),
    }
    return HiddenSource(name, arrays, np.asarray(vec_idx, dtype=np.int64), cols, receipt)


def _load_one_hidden_npy_dir(
    name: str,
    folder: Path,
    layouts: dict[str, Layout],
    *,
    fixture: bool = False,
) -> HiddenSource:
    val_p = folder / "val_hidden.npy"
    test_p = folder / "test_hidden.npy"
    require(val_p.is_file() and test_p.is_file(), f"{name}: missing val_hidden.npy or test_hidden.npy in {folder}")

    manifest_path = next(
        (folder / fn for fn in ("hidden_manifest.json", "s21_hidden_manifest.json", "manifest.json") if (folder / fn).is_file()),
        None,
    )
    manifest_sha = None
    if manifest_path is not None:
        record = json.loads(manifest_path.read_bytes())
        require(
            record.get("status", "COMPLETE") == "COMPLETE"
            and record.get("external_teacher", False) is False
            and record.get("slot_policy", "slot1_clean") == "slot1_clean"
            and record.get("training_complete", True) is True
            and record.get("test_labels_read", False) is False
            and record.get("val_labels_read", False) is False
            and int(record.get("training_updates_on_val", 0)) == 0
            and (fixture or not record.get("fixture")),
            f"{name}: hidden dir manifest failed clean label-free provenance",
        )
        for split, lo in layouts.items():
            kf = f"{split}_keys_sha256"
            if kf in record:
                require(record[kf] == key_sha(*lo.keys), f"{name}: {split} canonical keys_sha256 mismatch in manifest")
        manifest_sha = sha(manifest_path)

    val_mm = np.load(val_p, mmap_mode="r", allow_pickle=False)
    test_mm = np.load(test_p, mmap_mode="r", allow_pickle=False)
    require(
        val_mm.ndim == 2
        and test_mm.ndim == 2
        and val_mm.shape[0] == len(layouts["val"].feed)
        and test_mm.shape[0] == len(layouts["test"].feed)
        and val_mm.shape[1] == test_mm.shape[1]
        and val_mm.shape[1] >= 1,
        f"{name}: hidden .npy shape mismatch val={val_mm.shape} test={test_mm.shape}",
    )
    dim = int(val_mm.shape[1])
    cols = [f"{name}_h{j:02d}" for j in range(dim)]
    receipt = {
        "kind": "hidden_npy_dir",
        "dir": folder.name,
        "val_file": val_p.name,
        "test_file": test_p.name,
        "manifest": None if manifest_path is None else manifest_path.name,
        "manifest_sha256": manifest_sha,
        "columns": dim,
        "vec_dim": dim,
    }
    return HiddenSource(
        name,
        {"val": val_mm, "test": test_mm},
        np.arange(dim, dtype=np.int64),
        cols,
        receipt,
    )


def load_hidden_sources(
    hidden_dirs: list[str],
    hidden_npzs: list[str],
    layouts: dict[str, Layout],
    *,
    fixture: bool = False,
) -> tuple[list[HiddenSource], dict]:
    """Load optional Stage-1 hidden states from `--hidden-dir` and/or `--hidden-npz`.

    Supports all three conventions transparently:
      1. `--hidden-npz NAME=PATH` (verified `s21_export_hidden.py` NPZ + manifest)
      2. `--hidden-dir [NAME=]DIR` containing `val_hidden.npy` + `test_hidden.npy`
      3. `--hidden-dir DIR` containing multiple `*_hidden.npz` files or subdirs with `val_hidden.npy`/`test_hidden.npy`
    """
    sources: list[HiddenSource] = []
    seen_names: set[str] = set()

    def _add(src: HiddenSource) -> None:
        require(src.name not in seen_names, f"duplicate hidden source name: {src.name}")
        seen_names.add(src.name)
        sources.append(src)

    for spec in hidden_npzs:
        name, sep, raw_path = spec.partition("=")
        require(bool(sep) and bool(name.strip()) and bool(raw_path.strip()), f"expected --hidden-npz NAME=PATH, got {spec!r}")
        _add(_load_one_hidden_npz(name.strip(), Path(raw_path.strip()), layouts, fixture=fixture))

    for raw_spec in hidden_dirs:
        if "=" in raw_spec:
            cand_name, _, cand_path = raw_spec.partition("=")
            if cand_name and cand_path and "/" not in cand_name and "\\" not in cand_name:
                explicit_name: str | None = cand_name.strip()
                target = Path(cand_path.strip())
            else:
                explicit_name = None
                target = Path(raw_spec.strip())
        else:
            explicit_name = None
            target = Path(raw_spec.strip())

        if target.is_file() and target.suffix.lower() == ".npz":
            _add(_load_one_hidden_npz(explicit_name or target.stem, target, layouts, fixture=fixture))
            continue

        require(target.is_dir(), f"--hidden-dir path not found: {target}")
        if (target / "val_hidden.npy").is_file() and (target / "test_hidden.npy").is_file():
            _add(_load_one_hidden_npy_dir(explicit_name or target.name, target, layouts, fixture=fixture))
            continue

        npz_files = sorted(target.glob("*_hidden.npz"))
        if npz_files:
            for nf in npz_files:
                tag = nf.stem[:-7] if nf.stem.endswith("_hidden") else nf.stem
                _add(_load_one_hidden_npz(tag, nf, layouts, fixture=fixture))
            continue

        subdirs = sorted(
            d for d in target.iterdir()
            if d.is_dir() and (d / "val_hidden.npy").is_file() and (d / "test_hidden.npy").is_file()
        )
        require(len(subdirs) >= 1, f"--hidden-dir {target} has no val_hidden.npy/test_hidden.npy or *_hidden.npz")
        for sd in subdirs:
            _add(_load_one_hidden_npy_dir(sd.name, sd, layouts, fixture=fixture))

    receipts = {s.name: s.receipt for s in sources}
    return sources, receipts


def close_hidden_sources(sources: list[HiddenSource]) -> None:
    """Release any open numpy memmap file handles cleanly (required on Windows before cleanup)."""
    for src in sources:
        for arr in src.arrays.values():
            if isinstance(arr, np.memmap):
                mm = getattr(arr, "_mmap", None)
                if mm is not None:
                    mm.close()
        src.arrays.clear()


def _select_hidden_slots(
    sources: list[HiddenSource],
    max_slots: int = 3,
) -> tuple[int | None, int | None, int | None]:
    """Pick up to 3 hidden sources for pairwise cosine edge channels (M1, M2, V4/3rd)."""
    if not sources or max_slots <= 0:
        return None, None, None
    picked: list[int | None] = [None, None, None]
    used: set[int] = set()

    def _claim(pred) -> int | None:
        for i, src in enumerate(sources):
            if i not in used and pred(src.name.lower()):
                used.add(i)
                return i
        return None

    picked[0] = _claim(lambda n: "m1" in n)
    if max_slots >= 2:
        picked[1] = _claim(lambda n: "m2" in n)
    if max_slots >= 3:
        picked[2] = _claim(lambda n: ("v4" in n) or ("m3" in n) or ("sg1" in n))

    # Fill any unassigned slots deterministically in source order
    for slot_idx in range(min(3, max_slots)):
        if picked[slot_idx] is None:
            picked[slot_idx] = _claim(lambda _n: True)
    return picked[0], picked[1], picked[2]


def _select_two_hidden_slots(sources: list[HiddenSource]) -> tuple[int | None, int | None]:
    """Backwards-compatible alias returning the first two hidden cosine slots."""
    s0, s1, _ = _select_hidden_slots(sources, max_slots=2)
    return s0, s1


@nb.njit(cache=False)
def _partition_topk_tail_numba(
    anchor: np.ndarray,
    left: np.ndarray,
    length: np.ndarray,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically partition each feed into Top-K and Tail strictly by clean Stage-1 anchor."""
    n_feeds = len(left)
    tk_len = np.empty(n_feeds, dtype=np.int32)
    tail_len = np.empty(n_feeds, dtype=np.int32)
    tail_max = np.zeros(n_feeds, dtype=np.float32)

    total_tk = 0
    total_tail = 0
    for f in range(n_feeds):
        m = int(length[f])
        k = m if m <= top_k else top_k
        tk_len[f] = k
        tail_len[f] = m - k
        total_tk += k
        total_tail += m - k

    tk_left = np.empty(n_feeds, dtype=np.int64)
    tail_left = np.empty(n_feeds, dtype=np.int64)
    tk_rows = np.empty(total_tk, dtype=np.int64)
    tail_rows = np.empty(total_tail, dtype=np.int64)

    c_tk = 0
    c_tail = 0
    for f in range(n_feeds):
        a = int(left[f])
        m = int(length[f])
        k = int(tk_len[f])
        tk_left[f] = c_tk
        tail_left[f] = c_tail
        desc = np.argsort(-anchor[a : a + m], kind="mergesort")
        for p in range(k):
            tk_rows[c_tk + p] = a + desc[p]
        if m > k:
            tail_max[f] = anchor[a + desc[k]]
            for p in range(k, m):
                tail_rows[c_tail + (p - k)] = a + desc[p]
        c_tk += k
        c_tail += m - k

    return tk_rows, tk_left, tk_len, tail_rows, tail_left, tail_len, tail_max


@nb.njit(cache=False)
def _compute_topk_geometry_numba(
    tk_anchor: np.ndarray,
    tk_cat: np.ndarray,
    tk_f_raw: np.ndarray,
    tk_left: np.ndarray,
    tk_len: np.ndarray,
    tail_max: np.ndarray,
    has_tail: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly permutation-equivariant within-TopK rank, gap, category, and f1..f5 z features.

    All tie groups are handled symmetrically so permuting candidates inside Top-K permutes
    the returned feature rows identically (bit-exact except FP summation order).
    """
    n_rows = len(tk_anchor)
    n_feeds = len(tk_left)
    geom = np.zeros((n_rows, 11), dtype=np.float32)
    f_tk_z = np.zeros((n_rows, 5), dtype=np.float32)

    for f in range(n_feeds):
        a = int(tk_left[f])
        k = int(tk_len[f])
        if k <= 0:
            continue
        v = tk_anchor[a : a + k]
        cats = tk_cat[a : a + k]

        # Within-TopK anchor z-score
        mu = 0.0
        for i in range(k):
            mu += v[i]
        mu /= k
        var = 0.0
        for i in range(k):
            d = v[i] - mu
            var += d * d
        sd = math.sqrt(var / k)
        inv_sd = 1.0 / sd if sd > 1e-6 else 0.0

        # Sort descending for symmetric tie-safe rank & neighbor gaps
        desc = np.argsort(-v, kind="mergesort")
        top1 = v[desc[0]]
        top2 = v[desc[1]] if k >= 2 else top1
        inv_km1 = 1.0 / max(k - 1, 1)

        # Tie-safe mid-rank and strict-neighbor gaps
        p = 0
        while p < k:
            val_p = v[desc[p]]
            q = p + 1
            while q < k and v[desc[q]] == val_p:
                q += 1
            mid_r = 0.5 * (p + q - 1)
            r_pct = mid_r * inv_km1
            inv_log = 1.0 / math.log2(mid_r + 2.0)
            # Symmetric gap to strictly higher & strictly lower neighbor (0 if tied or boundary)
            g_prev = (v[desc[p - 1]] - val_p) if p > 0 else 0.0
            g_next = (val_p - v[desc[q]]) if q < k else 0.0
            if q - p > 1:
                g_prev = 0.0
                g_next = 0.0
            for t in range(p, q):
                idx = a + desc[t]
                geom[idx, 0] = (val_p - mu) * inv_sd         # topk_anchor_z
                geom[idx, 1] = r_pct                         # topk_rank_pct (0=best, 1=worst)
                geom[idx, 2] = inv_log                       # topk_inv_log_rank
                geom[idx, 3] = val_p - top1                  # gap_to_top1 (<=0)
                geom[idx, 4] = val_p - top2                  # gap_to_top2
                geom[idx, 5] = g_next                        # gap_to_next (>=0)
                geom[idx, 6] = g_prev                        # gap_to_prev (>=0)
                geom[idx, 10] = (val_p - tail_max[f]) if has_tail[f] > 0.5 else 0.0  # gap_to_tail_max
            p = q

        # Within-TopK category structure (100% permutation equivariant)
        inv_k = 1.0 / k
        for i in range(k):
            ci = cats[i]
            if ci <= 0:
                continue
            cnt = 0
            c_max = -1e30
            c_sum = 0.0
            for j in range(k):
                if cats[j] == ci:
                    cnt += 1
                    vj = v[j]
                    c_sum += vj
                    if vj > c_max:
                        c_max = vj
            geom[a + i, 7] = 1.0 if v[i] >= c_max - 1e-12 else 0.0  # topk_is_top1_in_cat
            geom[a + i, 8] = cnt * inv_k                            # topk_cat_share
            if cnt > 1:
                c_mu = c_sum / cnt
                c_var = 0.0
                for j in range(k):
                    if cats[j] == ci:
                        dd = v[j] - c_mu
                        c_var += dd * dd
                c_sd = math.sqrt(c_var / cnt)
                if c_sd > 1e-6:
                    geom[a + i, 9] = (v[i] - c_mu) / c_sd           # topk_cat_z

        # Within-TopK z-score of raw f1..f5 (ignoring NaNs)
        for col in range(5):
            f_cnt = 0
            f_sum = 0.0
            for i in range(k):
                val = tk_f_raw[a + i, col]
                if np.isfinite(val):
                    f_cnt += 1
                    f_sum += val
            if f_cnt > 1:
                f_mu = f_sum / f_cnt
                f_var = 0.0
                for i in range(k):
                    val = tk_f_raw[a + i, col]
                    if np.isfinite(val):
                        dd = val - f_mu
                        f_var += dd * dd
                f_sd = math.sqrt(f_var / f_cnt)
                if f_sd > 1e-6:
                    for i in range(k):
                        val = tk_f_raw[a + i, col]
                        if np.isfinite(val):
                            zval = (val - f_mu) / f_sd
                            if zval > 6.0:
                                zval = 6.0
                            elif zval < -6.0:
                                zval = -6.0
                            f_tk_z[a + i, col] = zval

    return geom, f_tk_z


def detect_behavioral_edge_columns(extra_col_names: list[str]) -> tuple[list[int | None], dict[str, str]]:
    """Auto-detect the 6 behavioral edge channel indices from loaded extra panels."""
    lower_map = {c.lower(): idx for idx, c in enumerate(extra_col_names)}
    indices: list[int | None] = []
    matched: dict[str, str] = {}
    for edge_name, candidates in BEHAVIORAL_EDGE_SPECS:
        found_idx: int | None = None
        found_name = "zeros_absent"
        for cname in candidates:
            if cname.lower() in lower_map:
                found_idx = lower_map[cname.lower()]
                found_name = extra_col_names[found_idx]
                break
        indices.append(found_idx)
        matched[edge_name] = found_name
    return indices, matched


def extract_hrs_to_split_end(
    lo: Layout,
    extras_split: np.ndarray,
    extra_col_names: list[str],
) -> tuple[np.ndarray, str]:
    """Feed-level `hrs_to_split_end_cap24` in [0, 24]: from extra panel if present, else exact from lo.ts."""
    lower_map = {c.lower(): idx for idx, c in enumerate(extra_col_names)}
    for cname in HRS_TO_END_CANDIDATES:
        if cname.lower() in lower_map:
            idx = lower_map[cname.lower()]
            vals = extras_split[lo.left, idx].astype(np.float32)
            vals = np.where(np.isfinite(vals), np.clip(vals, 0.0, 24.0), 12.0).astype(np.float32)
            return vals, extra_col_names[idx]

    if len(lo.ts) == 0:
        return np.zeros(0, dtype=np.float32), "empty"
    max_ts = float(np.max(lo.ts))
    hrs = np.clip((max_ts - lo.ts.astype(np.float64)) / 3600.0, 0.0, 24.0).astype(np.float32)
    return hrs, "computed_from_layout_ts"


@dataclass
class TopKSplitData:
    """Compact label-free Top-K + Tail container for one split (Val or Test)."""

    lo: Layout
    top_k: int
    anchor_full: np.ndarray          # (N_full,) float32 clean Stage-1 anchor
    tk_orig_row: np.ndarray          # (N_tk,) int64 canonical row index in lo
    tk_left: np.ndarray              # (N_feeds,) int64 CSR start in Top-K arrays
    tk_len: np.ndarray               # (N_feeds,) int32 <= top_k
    tail_left: np.ndarray            # (N_feeds,) int64 CSR start in Tail arrays
    tail_len: np.ndarray             # (N_feeds,) int32
    tail_anchor: np.ndarray          # (N_tail,) float32
    tail_y: np.ndarray | None        # (N_tail,) int8 on Val, None on Test
    x_raw: np.ndarray | TopKStockRows  # (N_tk, F_node) float32, optionally with lazy per-scope stock columns
    x_col_names: list[str]
    tk_anchor: np.ndarray            # (N_tk,) float32
    tk_donors: np.ndarray            # (N_tk, N_donors) float32
    tk_cat: np.ndarray               # (N_tk,) int32
    tk_raw_f: np.ndarray             # (N_tk, 4) float32: [f4, f5, f1, f3]
    tk_raw_f_valid: np.ndarray       # (N_tk, 4) bool
    tk_behav: np.ndarray             # (N_tk, 6) float32
    tk_behav_valid: np.ndarray       # (N_tk, 6) bool
    tk_item_emb: np.ndarray          # (N_tk, 128) int8
    tk_item_emb_known: np.ndarray    # (N_tk,) bool
    tk_hidden_all: np.ndarray        # (N_tk, H_total) float16 (0 cols if none)
    tk_hid_src0: np.ndarray | None   # (N_tk, D0) float16 for pairwise cos
    tk_hid_src1: np.ndarray | None   # (N_tk, D1) float16 for pairwise cos
    tk_hid_src2: np.ndarray | None   # (N_tk, D2) float16 for pairwise cos (3rd slot: V4/3rd)
    tk_y: np.ndarray | None          # (N_tk,) int8 on Val, None on Test
    feed_edge_ctx: np.ndarray        # (N_feeds, 2) float32: [hrs_to_end/24, log1p(feed_len)/log1p(300)]
    behav_edge_map: dict[str, str]
    hrs_source: str
    unseen_full: np.ndarray | None = None
    hidden_slot_names: tuple[str | None, str | None, str | None] = (None, None, None)


def build_topk_split_data(
    split: str,
    cand: s19l.Candidates,
    scores: dict[str, s19l.Prediction],
    extras_split: np.ndarray,
    extra_col_names: list[str],
    hidden_sources: list[HiddenSource],
    *,
    top_k: int = 32,
    anchor_exclude: frozenset[str] = frozenset(),
    rich_competition: bool = False,
    donor_conf_feats: bool = False,
    add_donor_within_cat: bool = True,
) -> TopKSplitData:
    """Build compact Top-K + Tail dataset strictly from clean Stage-1 anchor & label-free inputs."""
    lo = cand.layout
    anchor_full, members_full = s19g.anchor_rows(scores, lo, split, exclude=anchor_exclude)
    feed_rank_full, feed_cat_z_full = s19l.per_score(anchor_full, cand.cat, lo.left, lo.length)

    tk_rows, tk_left, tk_len, tail_rows, tail_left, tail_len, tail_max = _partition_topk_tail_numba(
        anchor_full, lo.left, lo.length, int(top_k)
    )
    has_tail = (tail_len > 0).astype(np.float32)

    tk_anchor = np.ascontiguousarray(anchor_full[tk_rows], dtype=np.float32)
    tk_donors = np.ascontiguousarray(members_full[tk_rows], dtype=np.float32)
    tk_cat = np.ascontiguousarray(cand.cat[tk_rows], dtype=np.int32)
    tk_f_all = np.ascontiguousarray(cand.numbers[tk_rows], dtype=np.float64)
    tk_f_feed_z = np.ascontiguousarray(cand.x_z[tk_rows], dtype=np.float32)

    # Within-TopK permutation-equivariant geometry + within-TopK f1..f5 z-scores
    tk_geom, tk_f_tk_z = _compute_topk_geometry_numba(
        tk_anchor, tk_cat, tk_f_all, tk_left, tk_len, tail_max, has_tail
    )

    # Donor summaries per candidate
    donor_mean = tk_donors.mean(axis=1, dtype=np.float64).astype(np.float32)
    donor_std = tk_donors.std(axis=1, dtype=np.float64).astype(np.float32)
    donor_min = tk_donors.min(axis=1).astype(np.float32)
    donor_max = tk_donors.max(axis=1).astype(np.float32)
    donor_spread = (donor_max - donor_min).astype(np.float32)

    # Raw f1..f5 asinh + validity
    tk_f_valid = np.isfinite(tk_f_all)
    tk_f_asinh = np.where(tk_f_valid, np.arcsinh(np.where(tk_f_valid, tk_f_all, 0.0)), 0.0).astype(np.float32)

    # Feed-level context repeated to Top-K rows
    hrs_to_end, hrs_source = extract_hrs_to_split_end(lo, extras_split, extra_col_names)
    log_flen_feed = np.log1p(lo.length.astype(np.float32))
    log_hlen_feed = np.log1p(cand.history.astype(np.float32))
    feed_ctx_mat = np.column_stack(
        (
            log_flen_feed,
            (lo.length <= 40).astype(np.float32),
            (lo.length > 120).astype(np.float32),
            has_tail,
            log_hlen_feed,
            (cand.history == 0).astype(np.float32),
            (cand.history >= 256).astype(np.float32),
            hrs_to_end,
        )
    ).astype(np.float32)
    tk_feed_ctx = np.repeat(feed_ctx_mat, tk_len, axis=0)
    feed_edge_ctx = np.column_stack(
        (
            (hrs_to_end / 24.0).astype(np.float32),
            (log_flen_feed / math.log1p(300.0)).astype(np.float32),
        )
    ).astype(np.float32)

    # Extra panel slice on Top-K rows
    tk_extra = (
        np.ascontiguousarray(extras_split[tk_rows], dtype=np.float32)
        if extras_split.shape[1] > 0
        else np.empty((len(tk_rows), 0), dtype=np.float32)
    )

    # Behavioral 6 edge channels auto-detected from extra panels
    behav_idx, behav_map = detect_behavioral_edge_columns(extra_col_names)
    tk_behav = np.zeros((len(tk_rows), 6), dtype=np.float32)
    tk_behav_valid = np.zeros((len(tk_rows), 6), dtype=np.bool_)
    for j, cidx in enumerate(behav_idx):
        if cidx is not None:
            col = tk_extra[:, cidx]
            ok = np.isfinite(col)
            tk_behav[:, j] = np.where(ok, col, 0.0)
            tk_behav_valid[:, j] = ok

    # Within-TopK z-score of the 6 detected behavioral channels (for node contrast)
    tk_behav_z = np.zeros((len(tk_rows), 6), dtype=np.float32)
    for j, cidx in enumerate(behav_idx):
        if cidx is not None:
            tk_behav_z[:, j] = np.clip(feed_z(tk_behav[:, j], tk_left, tk_len), -6.0, 6.0)

    # Assemble clean node feature matrix & exact column names
    donor_names = [f"donor_z_{k}" for k in scores.keys()]
    node_parts: list[np.ndarray] = [
        tk_anchor[:, None],
        tk_donors,
        donor_mean[:, None],
        donor_std[:, None],
        donor_min[:, None],
        donor_max[:, None],
        donor_spread[:, None],
        feed_rank_full[tk_rows, None].astype(np.float32),
        feed_cat_z_full[tk_rows, None].astype(np.float32),
        tk_geom,
        tk_f_asinh,
        tk_f_valid.astype(np.float32),
        tk_f_feed_z,
        tk_f_tk_z,
        (tk_cat > 0).astype(np.float32)[:, None],
        np.log1p(np.maximum(tk_cat, 0).astype(np.float32))[:, None],
        cand.unseen[tk_rows].astype(np.float32)[:, None],
        tk_feed_ctx,
        tk_behav_z,
    ]
    col_names: list[str] = [
        "anchor",
        *donor_names,
        "donor_mean",
        "donor_std",
        "donor_min",
        "donor_max",
        "donor_spread",
        "feed_rank_pct",
        "feed_cat_z",
        "topk_anchor_z",
        "topk_rank_pct",
        "topk_inv_log_rank",
        "gap_to_top1",
        "gap_to_top2",
        "gap_to_next",
        "gap_to_prev",
        "topk_is_top1_in_cat",
        "topk_cat_share",
        "topk_cat_z",
        "gap_to_tail_max",
        "f1_asinh",
        "f2_asinh",
        "f3_asinh",
        "f4_asinh",
        "f5_asinh",
        "f1_valid",
        "f2_valid",
        "f3_valid",
        "f4_valid",
        "f5_valid",
        "f1_feed_z",
        "f2_feed_z",
        "f3_feed_z",
        "f4_feed_z",
        "f5_feed_z",
        "f1_topk_z",
        "f2_topk_z",
        "f3_topk_z",
        "f4_topk_z",
        "f5_topk_z",
        "cat_positive",
        "log1p_cat",
        "unseen",
        "log1p_feed_len",
        "feed_short40",
        "feed_long120",
        "has_tail",
        "log1p_h_len",
        "h_is_0",
        "h_is_256",
        "hrs_to_split_end_cap24",
        "behav_lou_after_tkz",
        "behav_lou_prior24h_tkz",
        "behav_covis_hh_tkz",
        "behav_covis_hc_tkz",
        "behav_vel48h_tkz",
        "behav_cf_tkz",
    ]
    if tk_extra.shape[1] > 0:
        node_parts.append(tk_extra)
        col_names.extend(extra_col_names)
    if add_donor_within_cat:
        dwc_mat, dwc_names = mutant_utils.compute_donor_within_cat_features(
            anchor_full,
            members_full,
            cand,
            tuple(scores),
            extras_split=extras_split,
            extra_col_names=extra_col_names,
            selected=tk_rows,
        )
        node_parts.append(dwc_mat)
        col_names.extend(dwc_names)
    if donor_conf_feats:
        confidence, names = s19g.donor_confidence(members_full, lo, scores, selected=tk_rows)
        node_parts.append(confidence)
        col_names.extend(names)
    if rich_competition:
        rich = s19g.dynamic_rich_competition(cand, anchor_full)
        node_parts.append(rich[tk_rows])
        col_names.extend(f"rich__{name}" for name in s19g.RICH_COMP)

    x_raw = np.ascontiguousarray(np.column_stack(node_parts), dtype=np.float32)
    require(x_raw.shape == (len(tk_rows), len(col_names)), "Top-K node feature width mismatch")

    # Marketplace raw f edge channels: [f4, f5, f1, f3]
    edge_f_cols = (3, 4, 0, 2)
    tk_raw_f = np.ascontiguousarray(np.where(tk_f_valid[:, edge_f_cols], tk_f_all[:, edge_f_cols], 0.0), dtype=np.float32)
    tk_raw_f_valid = np.ascontiguousarray(tk_f_valid[:, edge_f_cols], dtype=np.bool_)

    # 128d int8 item embeddings ONLY for Top-K rows
    eids = cand.embedding_rows[tk_rows]
    n_tab = len(cand.embeddings)
    tk_item_known = (eids >= 0) & (eids < n_tab)
    tk_item_emb = np.zeros((len(tk_rows), 128), dtype=np.int8)
    if tk_item_known.any():
        tk_item_emb[tk_item_known] = cand.embeddings[eids[tk_item_known]]

    # Optional Stage-1 hidden states sliced ONLY for Top-K rows (up to 3 cosine edge slots: M1, M2, V4/3rd)
    if hidden_sources:
        hid_parts = []
        for src in hidden_sources:
            arr = np.asarray(src.arrays[split][tk_rows], dtype=np.float16)
            require(bool(np.isfinite(arr).all()), f"{src.name}: nonfinite values in {split} Top-K hidden slice")
            hid_parts.append(arr)
        tk_hidden_all = np.ascontiguousarray(np.concatenate(hid_parts, axis=1), dtype=np.float16)
        slot0, slot1, slot2 = _select_hidden_slots(hidden_sources, max_slots=3)
        tk_hid_src0 = (
            np.ascontiguousarray(hid_parts[slot0][:, hidden_sources[slot0].vec_cols], dtype=np.float16)
            if slot0 is not None
            else None
        )
        tk_hid_src1 = (
            np.ascontiguousarray(hid_parts[slot1][:, hidden_sources[slot1].vec_cols], dtype=np.float16)
            if slot1 is not None
            else None
        )
        tk_hid_src2 = (
            np.ascontiguousarray(hid_parts[slot2][:, hidden_sources[slot2].vec_cols], dtype=np.float16)
            if slot2 is not None
            else None
        )
        hidden_slot_names = (
            None if slot0 is None else hidden_sources[slot0].name,
            None if slot1 is None else hidden_sources[slot1].name,
            None if slot2 is None else hidden_sources[slot2].name,
        )
    else:
        tk_hidden_all = np.empty((len(tk_rows), 0), dtype=np.float16)
        tk_hid_src0 = None
        tk_hid_src1 = None
        tk_hid_src2 = None
        hidden_slot_names = (None, None, None)

    tail_anchor = np.ascontiguousarray(anchor_full[tail_rows], dtype=np.float32)
    tk_y = np.ascontiguousarray(lo.y[tk_rows], dtype=np.int8) if lo.y is not None else None
    tail_y = np.ascontiguousarray(lo.y[tail_rows], dtype=np.int8) if lo.y is not None else None

    return TopKSplitData(
        lo=lo,
        top_k=int(top_k),
        anchor_full=anchor_full,
        tk_orig_row=tk_rows,
        tk_left=tk_left,
        tk_len=tk_len,
        tail_left=tail_left,
        tail_len=tail_len,
        tail_anchor=tail_anchor,
        tail_y=tail_y,
        x_raw=x_raw,
        x_col_names=col_names,
        tk_anchor=tk_anchor,
        tk_donors=tk_donors,
        tk_cat=tk_cat,
        tk_raw_f=tk_raw_f,
        tk_raw_f_valid=tk_raw_f_valid,
        tk_behav=tk_behav,
        tk_behav_valid=tk_behav_valid,
        tk_item_emb=tk_item_emb,
        tk_item_emb_known=tk_item_known,
        tk_hidden_all=tk_hidden_all,
        tk_hid_src0=tk_hid_src0,
        tk_hid_src1=tk_hid_src1,
        tk_hid_src2=tk_hid_src2,
        tk_y=tk_y,
        feed_edge_ctx=feed_edge_ctx,
        behav_edge_map=behav_map,
        hrs_source=hrs_source,
        unseen_full=cand.unseen,
        hidden_slot_names=hidden_slot_names,
    )


def _csr_rows(left: np.ndarray, length: np.ndarray, ids: np.ndarray) -> np.ndarray:
    n = length[ids]
    total = int(n.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64)
    offs = np.r_[0, np.cumsum(n)[:-1]]
    return np.repeat(left[ids] - offs, n) + np.arange(total, dtype=np.int64)


@dataclass
class TopKStore:
    """Materialized normalized Top-K + Tail batch store for fit/watch/held/test cohorts."""

    x: np.ndarray
    x_ple: np.ndarray | None
    anchor: np.ndarray
    donors: np.ndarray
    cat: np.ndarray
    raw_f: np.ndarray
    raw_f_valid: np.ndarray
    behav: np.ndarray
    behav_valid: np.ndarray
    item_emb: np.ndarray
    item_emb_known: np.ndarray
    hidden: np.ndarray | None
    hid_src0: np.ndarray | None
    hid_src1: np.ndarray | None
    hid_src2: np.ndarray | None
    feed_edge_ctx: np.ndarray
    tk_left: np.ndarray
    tk_len: np.ndarray
    tk_y: np.ndarray | None
    tail_left: np.ndarray
    tail_len: np.ndarray
    tail_anchor: np.ndarray
    tail_y: np.ndarray | None
    # Exact full-feed evaluation metadata for watch/held reassembly
    feed_ids: np.ndarray
    tk_orig_row: np.ndarray
    feed_weight: np.ndarray | None = None

    def make_batch(self, local_ids: np.ndarray, device: torch.device) -> tuple[dict[str, torch.Tensor], np.ndarray]:
        lens = self.tk_len[local_ids]
        k_max = int(lens.max())
        mask = np.arange(k_max)[None, :] < lens[:, None]
        rows = self.tk_left[local_ids, None] + np.arange(k_max)
        rows[~mask] = 0

        x_b = self.x[rows]
        a_b = self.anchor[rows]
        d_b = self.donors[rows]
        c_b = self.cat[rows]
        rf_b = self.raw_f[rows]
        rfv_b = self.raw_f_valid[rows]
        bh_b = self.behav[rows]
        bhv_b = self.behav_valid[rows]
        ie_b = self.item_emb[rows]
        iek_b = self.item_emb_known[rows]
        ple_b = self.x_ple[rows] if self.x_ple is not None else None
        hid_b = self.hidden[rows] if self.hidden is not None else None
        h0_b = self.hid_src0[rows] if self.hid_src0 is not None else None
        h1_b = self.hid_src1[rows] if self.hid_src1 is not None else None
        h2_b = self.hid_src2[rows] if self.hid_src2 is not None else None

        if not mask.all():
            x_b = x_b.copy()
            a_b = a_b.copy()
            d_b = d_b.copy()
            c_b = c_b.copy()
            rf_b = rf_b.copy()
            rfv_b = rfv_b.copy()
            bh_b = bh_b.copy()
            bhv_b = bhv_b.copy()
            ie_b = ie_b.copy()
            iek_b = iek_b.copy()
            x_b[~mask] = 0.0
            a_b[~mask] = 0.0
            d_b[~mask] = 0.0
            c_b[~mask] = 0
            rf_b[~mask] = 0.0
            rfv_b[~mask] = False
            bh_b[~mask] = 0.0
            bhv_b[~mask] = False
            ie_b[~mask] = 0
            iek_b[~mask] = False
            if ple_b is not None:
                ple_b = ple_b.copy()
                ple_b[~mask] = 0.0
            if hid_b is not None:
                hid_b = hid_b.copy()
                hid_b[~mask] = 0.0
            if h0_b is not None:
                h0_b = h0_b.copy()
                h0_b[~mask] = 0.0
            if h1_b is not None:
                h1_b = h1_b.copy()
                h1_b[~mask] = 0.0
            if h2_b is not None:
                h2_b = h2_b.copy()
                h2_b[~mask] = 0.0

        tensors: dict[str, torch.Tensor] = {
            "x": torch.as_tensor(x_b, device=device),
            "anchor": torch.as_tensor(a_b, device=device),
            "donors": torch.as_tensor(d_b, device=device),
            "cat": torch.as_tensor(c_b, device=device),
            "raw_f": torch.as_tensor(rf_b, device=device),
            "raw_f_valid": torch.as_tensor(rfv_b, device=device),
            "behav_edges": torch.as_tensor(bh_b, device=device),
            "behav_valid": torch.as_tensor(bhv_b, device=device),
            "item_emb": torch.as_tensor(ie_b, device=device),
            "item_emb_known": torch.as_tensor(iek_b, device=device),
            "edge_feed_ctx": torch.as_tensor(self.feed_edge_ctx[local_ids], device=device),
            "mask": torch.as_tensor(mask, device=device),
        }
        if ple_b is not None:
            tensors["x_ple"] = torch.as_tensor(ple_b, device=device)
        if hid_b is not None:
            tensors["hidden"] = torch.as_tensor(hid_b, device=device)
        if h0_b is not None:
            tensors["hid_src0"] = torch.as_tensor(h0_b, device=device)
        if h1_b is not None:
            tensors["hid_src1"] = torch.as_tensor(h1_b, device=device)
        if h2_b is not None:
            tensors["hid_src2"] = torch.as_tensor(h2_b, device=device)

        if self.tk_y is not None:
            y_b = self.tk_y[rows]
            if not mask.all():
                y_b = y_b.copy()
                y_b[~mask] = 0
            tensors["target"] = torch.as_tensor(y_b, device=device)

            t_lens = self.tail_len[local_ids]
            t_max = int(t_lens.max()) if len(t_lens) else 0
            if t_max > 0:
                t_mask = np.arange(t_max)[None, :] < t_lens[:, None]
                t_rows = self.tail_left[local_ids, None] + np.arange(t_max)
                t_rows[~t_mask] = 0
                ta_b = self.tail_anchor[t_rows]
                assert self.tail_y is not None
                ty_b = self.tail_y[t_rows]
                if not t_mask.all():
                    ta_b = ta_b.copy()
                    ty_b = ty_b.copy()
                    ta_b[~t_mask] = 0.0
                    ty_b[~t_mask] = 0
                tensors["tail_anchor"] = torch.as_tensor(ta_b, device=device)
                tensors["tail_target"] = torch.as_tensor(ty_b, device=device)
                tensors["tail_mask"] = torch.as_tensor(t_mask, device=device)
        if self.feed_weight is not None:
            tensors["feed_weight"] = torch.as_tensor(self.feed_weight[local_ids], device=device)
        return tensors, rows


def materialize_topk_store(
    split_data: TopKSplitData,
    feed_ids: np.ndarray,
    scaler: RobustScaler,
    ple_cols: np.ndarray,
    hidden_scaler: MeanStdScaler | None,
    *,
    include_y: bool = False,
    feed_weight: np.ndarray | None = None,
) -> TopKStore:
    tk_rows = _csr_rows(split_data.tk_left, split_data.tk_len, feed_ids)
    tk_lens = split_data.tk_len[feed_ids]
    tk_left = np.r_[0, np.cumsum(tk_lens)[:-1]].astype(np.int64)

    tail_rows = _csr_rows(split_data.tail_left, split_data.tail_len, feed_ids)
    tail_lens = split_data.tail_len[feed_ids]
    tail_left = np.r_[0, np.cumsum(tail_lens)[:-1]].astype(np.int64)

    raw_slice = split_data.x_raw[tk_rows]
    x_ple = np.ascontiguousarray(raw_slice[:, ple_cols], dtype=np.float32) if len(ple_cols) > 0 else None
    x_norm = scaler.transform(raw_slice, inplace=False)

    if split_data.tk_hidden_all.shape[1] > 0:
        require(hidden_scaler is not None, "hidden_scaler required when hidden states are loaded")
        hid_norm = hidden_scaler.transform(split_data.tk_hidden_all[tk_rows].astype(np.float32)).astype(np.float16)
    else:
        hid_norm = None

    return TopKStore(
        x=x_norm,
        x_ple=x_ple,
        anchor=split_data.tk_anchor[tk_rows],
        donors=split_data.tk_donors[tk_rows],
        cat=split_data.tk_cat[tk_rows],
        raw_f=split_data.tk_raw_f[tk_rows],
        raw_f_valid=split_data.tk_raw_f_valid[tk_rows],
        behav=split_data.tk_behav[tk_rows],
        behav_valid=split_data.tk_behav_valid[tk_rows],
        item_emb=split_data.tk_item_emb[tk_rows],
        item_emb_known=split_data.tk_item_emb_known[tk_rows],
        hidden=hid_norm,
        hid_src0=(None if split_data.tk_hid_src0 is None else split_data.tk_hid_src0[tk_rows]),
        hid_src1=(None if split_data.tk_hid_src1 is None else split_data.tk_hid_src1[tk_rows]),
        hid_src2=(None if split_data.tk_hid_src2 is None else split_data.tk_hid_src2[tk_rows]),
        feed_edge_ctx=split_data.feed_edge_ctx[feed_ids],
        tk_left=tk_left,
        tk_len=tk_lens,
        tk_y=(split_data.tk_y[tk_rows] if (include_y and split_data.tk_y is not None) else None),
        tail_left=tail_left,
        tail_len=tail_lens,
        tail_anchor=(split_data.tail_anchor[tail_rows] if include_y else np.empty(0, dtype=np.float32)),
        tail_y=(split_data.tail_y[tail_rows] if (include_y and split_data.tail_y is not None) else None),
        feed_ids=feed_ids,
        tk_orig_row=split_data.tk_orig_row[tk_rows],
        feed_weight=feed_weight,
    )


# ---------------------------------------------------------------------------
# 5. EMA, Training, Exact Full-Feed Watch ES, and Streaming Full-Feed Inference
# ---------------------------------------------------------------------------


class ModelEMA:
    """FP32 Exponential Moving Average over model parameters (buffers copied exact)."""

    def __init__(self, model: nn.Module, decay: float = EMA_DECAY_DEFAULT):
        self.decay = float(decay)
        self.updates = 0
        self.param_keys = {k for k, _ in model.named_parameters()}
        self.shadow = {
            k: v.detach().float().clone() if k in self.param_keys else v.detach().clone()
            for k, v in model.state_dict().items()
        }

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


def apply_state(model: nn.Module, state: dict[str, torch.Tensor], device: torch.device) -> None:
    cur = model.state_dict()
    target = {k: state[k].to(device=device, dtype=p.dtype) for k, p in cur.items()}
    model.load_state_dict(target, strict=True)


def make_param_groups(
    model: nn.Module,
    weight_decay: float,
    *,
    base_lr: float | None = None,
    body_keys: set[str] | None = None,
    body_lr_mult: float = 1.0,
) -> list[dict]:
    if not body_keys or base_lr is None:
        decay, no_decay = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or name.endswith(".bias") or "norm" in name or "embed" in name or "emb" in name or "gate" in name or "alpha" in name:
                no_decay.append(p)
            else:
                decay.append(p)
        return [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    fresh_decay, fresh_no_decay, body_decay, body_no_decay = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = (
            p.ndim < 2
            or name.endswith(".bias")
            or "norm" in name
            or "embed" in name
            or "emb" in name
            or "gate" in name
            or "alpha" in name
        )
        if name in body_keys:
            (body_no_decay if is_no_decay else body_decay).append(p)
        else:
            (fresh_no_decay if is_no_decay else fresh_decay).append(p)

    body_lr = float(base_lr) * float(body_lr_mult)
    groups: list[dict] = []
    if fresh_decay:
        groups.append({"params": fresh_decay, "lr": float(base_lr), "weight_decay": weight_decay, "group_role": "fresh_decay"})
    if fresh_no_decay:
        groups.append({"params": fresh_no_decay, "lr": float(base_lr), "weight_decay": 0.0, "group_role": "fresh_no_decay"})
    if body_decay:
        groups.append({"params": body_decay, "lr": body_lr, "weight_decay": weight_decay, "group_role": "body_decay"})
    if body_no_decay:
        groups.append({"params": body_no_decay, "lr": body_lr, "weight_decay": 0.0, "group_role": "body_no_decay"})
    return groups


def cosine_warmup_lambda(step: int, warmup_steps: int, total_steps: int, min_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return min_ratio + (1.0 - min_ratio) * float(step + 1) / float(max(1, warmup_steps))
    progress = min(max(float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)), 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _amp_ctx(device: torch.device):
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if s19g.native_cuda_bf16(device) else torch.float16
        return torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=True), (amp_dtype == torch.float16)
    return torch.autocast(device_type="cpu", enabled=False), False


def make_feed_batches(n_feeds: int, batch_feeds: int, rng: np.random.Generator | None = None) -> list[np.ndarray]:
    ids = np.arange(n_feeds, dtype=np.int64)
    if rng is not None:
        ids = rng.permutation(ids)
    return [ids[i : i + batch_feeds] for i in range(0, n_feeds, batch_feeds)]


@torch.inference_mode()
def predict_topk_deltas_all_loops(
    model: S23TopKPairwiseReranker,
    store: TopKStore,
    device: torch.device,
    batch_feeds: int,
) -> list[np.ndarray]:
    """Predict seam-free effective Top-K residual deltas `delta_l / anchor_scale` for every loop."""
    model.eval()
    n_rows = len(store.anchor)
    n_loops = model.n_loops
    deltas = [np.full(n_rows, np.nan, dtype=np.float32) for _ in range(n_loops)]
    a_scale = float(model.effective_anchor_scale().detach().cpu())

    for ids in make_feed_batches(len(store.tk_len), batch_feeds, rng=None):
        batch, rows = store.make_batch(ids, device)
        mask_np = batch["mask"].cpu().numpy()
        ctx, _ = _amp_ctx(device)
        with ctx:
            out = model(batch)
        loop_d: list[torch.Tensor] = out["loop_deltas"]  # type: ignore[assignment]
        for r, dr in enumerate(loop_d):
            arr = (dr.float() / a_scale).cpu().numpy()
            deltas[r][rows[mask_np]] = arr[mask_np]

    for r, arr in enumerate(deltas):
        require(bool(np.isfinite(arr).all()), f"nonfinite Top-K delta predictions at loop {r + 1}")
    return deltas


def reassemble_full_feed_scores(
    split_data: TopKSplitData,
    feed_ids: np.ndarray,
    tk_orig_rows: np.ndarray,
    tk_delta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reassemble FULL-feed scores (`anchor + delta` on Top-K, `anchor` on Tail) for `feed_ids`.

    Returns `(full_z_scores, full_rows, local_left, local_length)` preserving exact full NDCG.
    """
    lo = split_data.lo
    full_rows = s19g.feed_rows(lo, feed_ids)
    lens = lo.length[feed_ids]
    left = np.r_[0, np.cumsum(lens)[:-1]].astype(np.int64)

    # Scatter Top-K deltas onto clean Stage-1 anchor via compact feed-local row lookup
    scores = split_data.anchor_full.copy()
    scores[tk_orig_rows] = split_data.anchor_full[tk_orig_rows] + tk_delta
    sub_scores = scores[full_rows]
    z_scores = feed_z(sub_scores, left, lens)
    return z_scores, full_rows, left, lens


def evaluate_watch_full_ndcg(
    model: S23TopKPairwiseReranker,
    watch_store: TopKStore,
    val_data: TopKSplitData,
    device: torch.device,
    batch_feeds: int,
) -> list[float]:
    """Compute EXACT FULL-FEED NDCG (all M candidates 5..300) for each loop on watch cohort."""
    lo = val_data.lo
    require(lo.y is not None, "watch evaluation requires Val targets")
    loop_deltas = predict_topk_deltas_all_loops(model, watch_store, device, batch_feeds)
    ndcgs: list[float] = []
    for delta in loop_deltas:
        z_sub, full_rows, left, lens = reassemble_full_feed_scores(
            val_data, watch_store.feed_ids, watch_store.tk_orig_row, delta
        )
        vals = compute_ndcg_per_feed(z_sub, lo.y[full_rows], left, lens)
        require(bool(np.isfinite(vals).any()), "watch cohort has no clickable feeds")
        ndcgs.append(float(np.nanmean(vals)))
    return ndcgs


def _make_model(
    tab_dim: int,
    ple_edges_np: np.ndarray,
    hidden_dim: int,
    cfg: argparse.Namespace,
    device: torch.device,
) -> S23TopKPairwiseReranker:
    n_heads = resolve_heads(cfg.d_model, cfg.heads)
    ple_t = torch.from_numpy(ple_edges_np) if len(ple_edges_np) > 0 else None
    return S23TopKPairwiseReranker(
        tab_dim=tab_dim,
        ple_edges=ple_t,
        top_k=int(cfg.top_k),
        use_item_emb=not bool(getattr(cfg, "no_item_emb", False)),
        hidden_dim=int(hidden_dim),
        d_model=int(cfg.d_model),
        n_heads=n_heads,
        n_blocks=int(cfg.blocks),
        n_loops=int(cfg.loops),
        edge_hidden=int(cfg.edge_hidden),
        d_edge_v=int(cfg.edge_val_dim),
        feat_dropout=float(cfg.feat_dropout),
        dropout=float(cfg.dropout),
        learnable_anchor_scale=bool(getattr(cfg, "learnable_anchor_scale", True)),
    ).to(device)


def train_one_seed(
    fit_store: TopKStore,
    watch_store: TopKStore,
    val_data: TopKSplitData,
    ple_edges_np: np.ndarray,
    cfg: argparse.Namespace,
    device: torch.device,
    seed: int,
    scope_tag: str,
    *,
    body_ckpt: dict | None = None,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Train one S23 seed with AdamW + cosine warmup + EMA(0.985) and exact full-feed watch ES."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    hidden_dim = 0 if fit_store.hidden is None else int(fit_store.hidden.shape[1])
    model = _make_model(fit_store.x.shape[1], ple_edges_np, hidden_dim, cfg, device)
    eval_model = _make_model(fit_store.x.shape[1], ple_edges_np, hidden_dim, cfg, device)

    body_transfer: dict | None = None
    if body_ckpt is not None:
        loaded_body_keys, body_transfer = apply_pretrained_body(model, body_ckpt)
        body_lr_mult = float(getattr(cfg, "body_lr_mult", 0.3))
        param_groups = make_param_groups(
            model,
            cfg.weight_decay,
            base_lr=cfg.lr,
            body_keys=loaded_body_keys,
            body_lr_mult=body_lr_mult,
        )
    else:
        param_groups = make_param_groups(model, cfg.weight_decay)

    opt = torch.optim.AdamW(param_groups, lr=cfg.lr, betas=(0.9, 0.99))
    ema = ModelEMA(model, decay=cfg.ema_decay)

    n_fit_feeds = len(fit_store.tk_len)
    steps_per_epoch = max(1, math.ceil(n_fit_feeds / max(1, cfg.batch_feeds)))
    total_steps = max(1, cfg.epochs * steps_per_epoch)
    warmup_steps = max(1, int(round(0.10 * total_steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda=lambda st: cosine_warmup_lambda(st, warmup_steps, total_steps)
    )

    loop_w = loop_supervision_weights(cfg.loops)
    _, use_fp16_scaler = _amp_ctx(device)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler) if device.type == "cuda" else None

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
        batches = make_feed_batches(n_fit_feeds, cfg.batch_feeds, rng=rng)
        loss_sum = lam_sum = kl_sum = 0.0
        n_b = 0

        for ids in batches:
            batch, _ = fit_store.make_batch(ids, device)
            opt.zero_grad(set_to_none=True)
            ctx, _ = _amp_ctx(device)
            with ctx:
                out = model(batch)
                loss, parts = compute_s23_loss(
                    out, batch, loop_w,
                    listnet_idcg_weight=bool(getattr(cfg, "listnet_idcg_weight", False)),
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
            loss_sum += parts["total"]
            lam_sum += parts["lambda_ndcg_full"]
            kl_sum += parts["listnet_kl_full"]
            n_b += 1

        apply_state(eval_model, ema.shadow, device)
        watch_ndcgs = evaluate_watch_full_ndcg(eval_model, watch_store, val_data, device, cfg.batch_feeds)
        score = watch_ndcgs[-1]
        ep_sec = round(time.monotonic() - t_ep, 2)
        alphas = [round(float(x), 4) for x in eval_model.loop_alpha.detach().cpu().tolist()]
        rec = {
            "epoch": epoch,
            "train_loss": round(loss_sum / max(n_b, 1), 6),
            "lambda_ndcg_full": round(lam_sum / max(n_b, 1), 6),
            "listnet_kl_full": round(kl_sum / max(n_b, 1), 6),
            "watch_loop_ndcg": [round(v, 6) for v in watch_ndcgs],
            "watch_ndcg": round(score, 6),
            "loop_alpha": alphas,
            "anchor_scale": round(float(eval_model.effective_anchor_scale().detach().cpu()), 5),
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
            lstr = " ".join(f"L{i + 1}={v:.5f}" for i, v in enumerate(watch_ndcgs))
            print(
                f"S23_EPOCH scope={scope_tag} seed={seed} ep={epoch:02d}/{cfg.epochs} "
                f"loss={rec['train_loss']:.4f} watch[{lstr}] best={best_ndcg:.5f}@{best_epoch} "
                f"alpha={alphas} ({ep_sec:.1f}s)",
                flush=True,
            )

        if stalls >= cfg.patience:
            break

    require(best_state is not None and best_epoch >= 1, "S23 failed to select a valid EMA checkpoint")
    n_params = sum(p.numel() for p in model.parameters())
    info = {
        "seed": seed,
        "n_params": int(n_params),
        "best_epoch": best_epoch,
        "best_watch_ndcg": round(best_ndcg, 6),
        "best_watch_loop_ndcg": [round(v, 6) for v in best_loop_ndcgs],
        "epochs_run": len(epoch_trace),
        "optimizer_steps": optimizer_steps,
        "epoch1_train_loss": epoch_trace[0]["train_loss"],
        "trace": epoch_trace,
    }
    if body_transfer is not None:
        info["body_transfer"] = body_transfer
    del model, eval_model, opt, ema
    return best_state, info


@torch.inference_mode()
def predict_split_deltas_avg_seeds(
    models_and_states: list[tuple[S23TopKPairwiseReranker, dict[str, torch.Tensor]]],
    split_data: TopKSplitData,
    feed_ids: np.ndarray,
    scaler: RobustScaler,
    ple_cols: np.ndarray,
    hidden_scaler: MeanStdScaler | None,
    device: torch.device,
    batch_feeds: int,
    *,
    chunk_feeds: int = 2048,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Stream macro-chunks of feeds and average Top-K residual deltas across all seeds."""
    require(len(models_and_states) > 0, "empty model checkpoint list")
    n_loops = models_and_states[0][0].n_loops
    tk_rows_all = _csr_rows(split_data.tk_left, split_data.tk_len, feed_ids)
    total_tk = len(tk_rows_all)
    acc_deltas = [np.zeros(total_tk, dtype=np.float64) for _ in range(n_loops)]

    cursor = 0
    for c0 in range(0, len(feed_ids), chunk_feeds):
        sub_feeds = feed_ids[c0 : c0 + chunk_feeds]
        store = materialize_topk_store(
            split_data, sub_feeds, scaler, ple_cols, hidden_scaler, include_y=False
        )
        n_c = len(store.anchor)
        sl = slice(cursor, cursor + n_c)
        for model, state in models_and_states:
            apply_state(model, state, device)
            loop_d = predict_topk_deltas_all_loops(model, store, device, batch_feeds)
            for r in range(n_loops):
                acc_deltas[r][sl] += loop_d[r].astype(np.float64)
        cursor += n_c
        del store

    require(cursor == total_tk, "streaming Top-K prediction cursor mismatch")
    n_seeds = float(len(models_and_states))
    avg_deltas = [(a / n_seeds).astype(np.float32) for a in acc_deltas]
    return avg_deltas, split_data.tk_orig_row[tk_rows_all]


# ---------------------------------------------------------------------------
# 6. Per-Scope Fit-Only Pipeline (5-Fold Official CV + Optional EX01 Export)
# ---------------------------------------------------------------------------


@dataclass
class TopKStockRows:
    """Gather a scope's selected stock columns in the original shortlist order."""

    nodes: np.ndarray
    native_rows: np.ndarray
    stock: np.ndarray
    columns: np.ndarray

    @property
    def shape(self):
        return (len(self.nodes), self.nodes.shape[1] + len(self.columns))

    def __getitem__(self, rows):
        result = np.empty((len(rows), self.shape[1]), dtype=np.float32)
        width = self.nodes.shape[1]
        for start in range(0, len(rows), 16384):
            span = slice(start, start + 16384)
            take = rows[span]
            result[span, :width] = self.nodes[take]
            result[span, width:] = self.stock[np.ix_(self.native_rows[take], self.columns)]
        return result


@dataclass
class ScopeStock:
    selector: s19g.Matrix
    matrices: dict
    names: list[str]
    seed_base: int
    sanitization: dict | None = None

    def select(self, fit, blocked, cfg, device, *, day2_weight: float = 1.0):
        projection = self.selector.x
        top = cfg.stock_select_top
        threads = max(1, min(4 if device.type == "cpu" else 12, cfg.threads))
        if top and top < len(projection.columns):
            # S21 selects on ALL candidate rows of the fit users, before any Top-K slicing.
            train = s19g.subset(self.selector, fit, cfg, day2_weight=day2_weight)
            _, chosen, _ = s19g.select_stock_columns(
                train, projection, top,
                argparse.Namespace(
                    smoke=bool(getattr(cfg, "fixture", False)),
                    feed_weight_mode=getattr(cfg, "feed_weight_mode", "uniform"),
                    lgbm_trunc=300,
                ),
                argparse.Namespace(light_threads=threads),
                self.seed_base + (sum(1 << f for f in blocked) if blocked else 99991), anchored=True,
            )
        else:
            chosen = list(projection.columns)
        require(set(projection.must).issubset(chosen), "S23 selector dropped required stock columns")
        if not getattr(cfg, "quiet", False):
            print(f"S23_STOCK_SELECT blocked={sorted(blocked)} fit_feeds={len(fit)} "
                  f"stock={len(chosen)}/{len(projection.columns)}", flush=True)
        return chosen

    def attach(self, split, data, chosen):
        matrix = self.matrices[split]
        require(matrix.shape == (len(data.lo.feed), len(self.names)), "stock rows or columns misaligned")
        features = TopKStockRows(data.x_raw, data.tk_orig_row, matrix, np.asarray(chosen, dtype=np.intp))
        names = [f"stock__{self.names[j]}" for j in chosen]
        require(not set(names).intersection(data.x_col_names), "stock names collide with explicit node features")
        return replace(data, x_raw=features, x_col_names=[*data.x_col_names, *names])


def stock_context(
    stock,
    candidates,
    scores,
    extras,
    cfg,
    out,
    excluded,
    *,
    extra_col_names: list[str] | None = None,
    sanitize_mode: str = "tier1_louz",
    add_donor_within_cat: bool = True,
    extra_drop_cols: str | list[str] | None = None,
):
    if stock is None:
        return None
    from s21_titan_allsight import SEED_BASE as selector_seed

    # Identical feature order, sanitization, anchor and gain selector to S21. Only Val is needed for selection.
    matrices, widths = s19g.assemble(
        {"val": candidates["val"]},
        scores,
        extras,
        stock,
        out,
        val_cap=0,
        pl_cap=0,
        anchor_exclude=excluded,
        rich_competition=bool(cfg.rich_competition),
        donor_conf_feats=bool(getattr(cfg, "donor_conf_feats", False)),
        extra_col_names=extra_col_names,
        sanitize_mode=sanitize_mode,
        add_donor_within_cat=add_donor_within_cat,
        extra_drop_cols=extra_drop_cols,
    )
    return ScopeStock(matrices["val"], stock[0], stock[1], selector_seed, widths["val"].get("sanitization"))


def prepare_scope_fit_artifacts(
    val_data: TopKSplitData,
    folds: np.ndarray,
    blocked: frozenset[int],
    cfg: argparse.Namespace,
    *, stock: ScopeStock | None = None, device: torch.device | None = None,
) -> dict:
    """Strictly fit-only fold/scope preparation: user-disjoint split, scalers, and PLE edges.

    NEVER touches watch, held, or test labels or feature distributions during fitting!
    """
    val_lo = val_data.lo
    fit, watch, allowed, held = s19g.fold_sets(
        val_lo,
        folds,
        blocked,
        latest_only=bool(cfg.latest_only),
        watch_fraction=float(cfg.watch_fraction),
    )
    require(
        not np.intersect1d(val_lo.user[fit], val_lo.user[watch]).size
        and not np.intersect1d(val_lo.user[fit], val_lo.user[held]).size
        and not np.intersect1d(val_lo.user[watch], val_lo.user[held]).size,
        "user overlap detected between fit, watch, and held cohorts",
    )
    if cfg.latest_only:
        require(
            bool(val_lo.latest[fit].all()) and bool(val_lo.latest[watch].all()),
            "--latest-only violated in fit or watch cohort",
        )

    chosen = None
    if stock is not None:
        chosen = stock.select(fit, blocked, cfg, device)
        val_data = stock.attach("val", val_data, chosen)

    # Fit RobustScaler, PLE edges, and hidden MeanStdScaler STRICTLY on fit-fold Top-K rows!
    fit_tk_rows = _csr_rows(val_data.tk_left, val_data.tk_len, fit)
    x_fit = val_data.x_raw[fit_tk_rows]
    scaler = RobustScaler.fit(x_fit, clip=6.0)
    ple_cols, ple_edges, ple_names = fit_ple_spec(
        x_fit, val_data.x_col_names, k_ple=int(cfg.ple_top_k), n_bins=int(cfg.ple_bins)
    )
    hidden_scaler = (
        MeanStdScaler.fit(val_data.tk_hidden_all[fit_tk_rows].astype(np.float32), clip=6.0)
        if val_data.tk_hidden_all.shape[1] > 0
        else None
    )

    fit_fw = mutant_utils.compute_feed_weights(
        val_lo, fit, val_data.unseen_full,
        feed_weight_mode=getattr(cfg, "feed_weight_mode", "uniform"),
        unseen_feed_weight=float(getattr(cfg, "unseen_feed_weight", 1.0)),
        unseen_weight_scope=getattr(cfg, "unseen_weight_scope", "long_unseen"),
    )
    fit_store = materialize_topk_store(val_data, fit, scaler, ple_cols, hidden_scaler, include_y=True, feed_weight=fit_fw)
    watch_store = materialize_topk_store(val_data, watch, scaler, ple_cols, hidden_scaler, include_y=True)
    return {
        "fit": fit,
        "watch": watch,
        "allowed": allowed,
        "held": held,
        "scaler": scaler,
        "ple_cols": ple_cols,
        "ple_edges": ple_edges,
        "ple_names": ple_names,
        "hidden_scaler": hidden_scaler,
        "fit_store": fit_store,
        "watch_store": watch_store,
        "val_data": val_data,
        "chosen_stock": chosen,
    }


def run_scope(
    val_data: TopKSplitData,
    test_data: TopKSplitData,
    folds: np.ndarray,
    blocked: frozenset[int],
    cfg: argparse.Namespace,
    device: torch.device,
    *,
    body_ckpt: dict | None = None,
    stock: ScopeStock | None = None,
) -> dict:
    """Run one user-disjoint scope (single outer fold or EX01={0,1})."""
    t0 = time.monotonic()
    scope_tag = "ex" + "".join(str(i) for i in sorted(blocked))
    scope_seed_off = 1009 * sum(1 << i for i in blocked)

    prep = prepare_scope_fit_artifacts(val_data, folds, blocked, cfg, stock=stock, device=device)
    val_data = prep["val_data"]
    if stock is not None:
        test_data = stock.attach("test", test_data, prep["chosen_stock"])
    fit_store: TopKStore = prep["fit_store"]
    watch_store: TopKStore = prep["watch_store"]
    scaler: RobustScaler = prep["scaler"]
    ple_cols: np.ndarray = prep["ple_cols"]
    ple_edges: np.ndarray = prep["ple_edges"]
    hidden_scaler: MeanStdScaler | None = prep["hidden_scaler"]
    held: np.ndarray = prep["held"]
    allowed: np.ndarray = prep["allowed"]

    seed_states: list[dict[str, torch.Tensor]] = []
    seed_infos: list[dict] = []
    for seed in cfg.seeds:
        best_state, sinfo = train_one_seed(
            fit_store,
            watch_store,
            val_data,
            ple_edges,
            cfg,
            device,
            seed=int(seed) + scope_seed_off,
            scope_tag=scope_tag,
            body_ckpt=body_ckpt,
        )
        seed_states.append(best_state)
        seed_infos.append(sinfo)

    hidden_dim = int(val_data.tk_hidden_all.shape[1])
    infer_model = _make_model(fit_store.x.shape[1], ple_edges, hidden_dim, cfg, device)
    models_and_states = [(infer_model, st) for st in seed_states]

    # Predict Top-K deltas on held Val feeds and full Test split, then reassemble full-feed scores!
    held_deltas, held_tk_orig = predict_split_deltas_avg_seeds(
        models_and_states, val_data, held, scaler, ple_cols, hidden_scaler, device, cfg.batch_feeds
    )
    all_test_feeds = np.arange(len(test_data.lo.left), dtype=np.int64)
    test_deltas, test_tk_orig = predict_split_deltas_avg_seeds(
        models_and_states, test_data, all_test_feeds, scaler, ple_cols, hidden_scaler, device, cfg.batch_feeds
    )

    held_full_loops: list[np.ndarray] = []
    held_loop_ndcg: list[float] = []
    held_rows_ref: np.ndarray | None = None
    assert val_data.lo.y is not None
    for delta_r in held_deltas:
        z_sub, full_rows, left, lens = reassemble_full_feed_scores(val_data, held, held_tk_orig, delta_r)
        held_full_loops.append(z_sub)
        held_rows_ref = full_rows
        held_loop_ndcg.append(float(np.nanmean(compute_ndcg_per_feed(z_sub, val_data.lo.y[full_rows], left, lens))))
    assert held_rows_ref is not None

    test_full_final, _, _, _ = reassemble_full_feed_scores(
        test_data, all_test_feeds, test_tk_orig, test_deltas[-1]
    )

    fold_sec = round(time.monotonic() - t0, 2)
    if not getattr(cfg, "quiet", False):
        lstr = " ".join(f"L{i + 1}={v:.5f}" for i, v in enumerate(held_loop_ndcg))
        print(f"S23_SCOPE_DONE scope={scope_tag} held_full_ndcg[{lstr}] ({fold_sec:.1f}s)", flush=True)

    val_label_rows = int(val_data.lo.length[allowed].sum())
    opt_steps = sum(int(s["optimizer_steps"]) for s in seed_infos)

    result = {
        "blocked": sorted(blocked),
        "held_rows": held_rows_ref,
        "held_loops": held_full_loops,
        "test_final": test_full_final,
        "test_tk_delta": test_deltas[-1],
        "test_tk_orig": test_tk_orig,
        "scaler_median": scaler.median,
        "scaler_scale": scaler.scale,
        "hidden_mean": None if hidden_scaler is None else hidden_scaler.mean,
        "hidden_std": None if hidden_scaler is None else hidden_scaler.std,
        "ple_cols": ple_cols,
        "ple_edges": ple_edges,
        "optimizer_steps": opt_steps,
        "val_label_rows": val_label_rows,
        "record": {
            "scope": scope_tag,
            "excluded": sorted(blocked),
            "fit_folds": sorted(FOLDS - blocked),
            "fit_feeds": int(len(prep["fit"])),
            "watch_feeds": int(len(prep["watch"])),
            "outer_refit_feeds": int(len(allowed)),
            "val_label_rows": val_label_rows,
            "held_feeds": int(len(held)),
            "test_rows": 0,
            "tab_dim": int(fit_store.x.shape[1]),
            "ple_k": int(len(ple_cols)),
            "ple_bins": int(cfg.ple_bins),
            "hidden_dim": hidden_dim,
            "held_loop_ndcg": [round(v, 6) for v in held_loop_ndcg],
            "optimizer_steps": opt_steps,
            "pure_neural": True,
            "trees_in_inference": 0,
            "seeds": seed_infos,
            "seconds": fold_sec,
        },
    }
    if stock is not None:
        result["record"]["stock_columns"] = [stock.names[i] for i in prep["chosen_stock"]]
    del fit_store, watch_store, infer_model, seed_states
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def train_one_seed_fixed_epochs(
    fit_store: TopKStore,
    ple_edges_np: np.ndarray,
    cfg: argparse.Namespace,
    device: torch.device,
    seed: int,
    refit_epochs: int,
    *,
    body_ckpt: dict | None = None,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Train one S23 seed on 100%-Val for fixed CV-median epochs (no watch ES, returns final EMA state)."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    hidden_dim = 0 if fit_store.hidden is None else int(fit_store.hidden.shape[1])
    model = _make_model(fit_store.x.shape[1], ple_edges_np, hidden_dim, cfg, device)
    if body_ckpt is not None:
        loaded_body_keys, _ = apply_pretrained_body(model, body_ckpt)
        body_lr_mult = float(getattr(cfg, "body_lr_mult", 0.3))
        param_groups = make_param_groups(
            model, cfg.weight_decay, base_lr=cfg.lr, body_keys=loaded_body_keys, body_lr_mult=body_lr_mult,
        )
    else:
        param_groups = make_param_groups(model, cfg.weight_decay)

    opt = torch.optim.AdamW(param_groups, lr=cfg.lr, betas=(0.9, 0.99))
    ema = ModelEMA(model, decay=cfg.ema_decay)

    n_fit_feeds = len(fit_store.tk_len)
    steps_per_epoch = max(1, math.ceil(n_fit_feeds / max(1, cfg.batch_feeds)))
    total_steps = max(1, int(refit_epochs) * steps_per_epoch)
    warmup_steps = max(1, int(round(0.10 * total_steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda=lambda st: cosine_warmup_lambda(st, warmup_steps, total_steps)
    )

    loop_w = loop_supervision_weights(cfg.loops)
    _, use_fp16_scaler = _amp_ctx(device)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler) if device.type == "cuda" else None
    optimizer_steps = 0
    for _ep in range(1, int(refit_epochs) + 1):
        model.train()
        for ids in make_feed_batches(n_fit_feeds, cfg.batch_feeds, rng=rng):
            batch, _ = fit_store.make_batch(ids, device)
            opt.zero_grad(set_to_none=True)
            ctx, _ = _amp_ctx(device)
            with ctx:
                out = model(batch)
                loss, _ = compute_s23_loss(
                    out, batch, loop_w, listnet_idcg_weight=bool(getattr(cfg, "listnet_idcg_weight", False)),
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
    val_data: TopKSplitData,
    test_data: TopKSplitData,
    refit_epochs: int,
    cfg: argparse.Namespace,
    device: torch.device,
    *,
    body_ckpt: dict | None = None,
    stock: ScopeStock | None = None,
) -> dict:
    """100%-Val full refit on all 5/5 folds for Test prediction (strictly post-OOF)."""
    val_lo = val_data.lo
    allowed_all = mutant_utils.full_refit_eligible_feeds(val_lo, latest_only=bool(cfg.latest_only))
    d2_w = float(getattr(cfg, "fullrefit_day2_weight", mutant_utils.DEFAULT_FULLREFIT_DAY2_WEIGHT))
    if stock is not None:
        chosen = stock.select(allowed_all, frozenset(), cfg, device, day2_weight=d2_w)
        val_data = stock.attach("val", val_data, chosen)
        test_data = stock.attach("test", test_data, chosen)

    fit_tk_rows = _csr_rows(val_data.tk_left, val_data.tk_len, allowed_all)
    x_fit = val_data.x_raw[fit_tk_rows]
    scaler = RobustScaler.fit(x_fit, clip=6.0)
    ple_cols, ple_edges, _ = fit_ple_spec(x_fit, val_data.x_col_names, k_ple=int(cfg.ple_top_k), n_bins=int(cfg.ple_bins))
    hidden_scaler = (
        MeanStdScaler.fit(val_data.tk_hidden_all[fit_tk_rows].astype(np.float32), clip=6.0)
        if val_data.tk_hidden_all.shape[1] > 0 else None
    )
    fit_fw = mutant_utils.compute_feed_weights(
        val_lo, allowed_all, val_data.unseen_full,
        feed_weight_mode=getattr(cfg, "feed_weight_mode", "uniform"),
        unseen_feed_weight=float(getattr(cfg, "unseen_feed_weight", 1.0)),
        unseen_weight_scope=getattr(cfg, "unseen_weight_scope", "long_unseen"),
        day2_weight=d2_w,
    )
    fit_store = materialize_topk_store(val_data, allowed_all, scaler, ple_cols, hidden_scaler, include_y=True, feed_weight=fit_fw)

    seed_states, seed_infos = [], []
    for seed in cfg.seeds:
        st, info = train_one_seed_fixed_epochs(
            fit_store, ple_edges, cfg, device, seed=int(seed) + 99991, refit_epochs=refit_epochs, body_ckpt=body_ckpt,
        )
        seed_states.append(st)
        seed_infos.append(info)

    hidden_dim = int(val_data.tk_hidden_all.shape[1])
    infer_model = _make_model(fit_store.x.shape[1], ple_edges, hidden_dim, cfg, device)
    all_test_feeds = np.arange(len(test_data.lo.left), dtype=np.int64)
    test_deltas, test_tk_orig = predict_split_deltas_avg_seeds(
        [(infer_model, st) for st in seed_states], test_data, all_test_feeds,
        scaler, ple_cols, hidden_scaler, device, cfg.batch_feeds,
    )
    test_full_final, _, _, _ = reassemble_full_feed_scores(test_data, all_test_feeds, test_tk_orig, test_deltas[-1])
    del fit_store, infer_model, seed_states
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "test_final": test_full_final,
        "fit_feeds": int(len(allowed_all)),
        "val_label_rows": int(val_lo.length[allowed_all].sum()),
        "seeds": seed_infos,
        "day2_meta": mutant_utils.fullrefit_day2_meta(val_lo, allowed_all, d2_w),
    }


def publish_s23_ex01_pl(
    out: Path,
    scoped_test: np.ndarray,
    stage1_test_anchor: np.ndarray,
    test_lo: Layout,
    scope_record: dict,
    lineage: dict,
    *,
    s23_weight: float = 0.65,
    fixture: bool = False,
) -> dict:
    """Publish Oracle-B-clean test_pl_v4_s23_ex01.npy + _meta.json compatible with
    ultra_train_v3.py --test-pl --allow-scoped-s19-pl (n44_scoped_s19.py contract).
    """
    require(0.0 < s23_weight <= 1.0 and math.isfinite(s23_weight), "invalid --ex01-s23-weight")
    require(
        scope_record["excluded"] == [0, 1] and scope_record["fit_folds"] == [2, 3, 4],
        "S23 EX01 PL provenance must reserve folds [0, 1] and fit strictly on [2, 3, 4]",
    )
    s23_p = probabilities(feed_z(scoped_test, test_lo.left, test_lo.length), test_lo.offsets, temperature=PL_SOFTMAX_T)
    stage1_p = probabilities(stage1_test_anchor, test_lo.offsets, temperature=PL_SOFTMAX_T)
    blended_p = (s23_weight * s23_p + (1.0 - s23_weight) * stage1_p).astype(np.float32)

    unit = np.add.reduceat(blended_p, test_lo.left)
    require(
        blended_p.shape == test_lo.feed.shape
        and bool(np.isfinite(blended_p).all())
        and bool((blended_p > 0.0).all())
        and bool(np.allclose(unit, 1.0, rtol=0.0, atol=2e-6)),
        "S23 EX01 PL targets must be positive finite unit-mass probabilities per feed",
    )
    key = key_sha(*test_lo.keys)
    require(fixture or (len(test_lo.feed), key) == CANON["test"], "Test canonical keys changed")

    stem = "test_pl_v4_s23_ex01"
    vector_path = out / f"{stem}.npy"
    meta_path = out / f"{stem}_meta.json"

    tmp_vec = vector_path.with_suffix(".partial")
    with tmp_vec.open("wb") as f:
        np.save(f, blended_p, allow_pickle=False)
    tmp_vec.replace(vector_path)
    vec_sha = sha(vector_path)

    updates = int(scope_record["optimizer_steps"])
    val_rows = int(scope_record["val_label_rows"])
    require(updates > 0 and val_rows > 0, "S23 EX01 PL requires positive updates and val_label_rows")

    scoped_proof = {
        "model": "S23_TopK_Pairwise_Reranker",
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
        "neural_producer": "S23_TOPK_PAIRWISE_EX01",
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
            "s23_weight": float(s23_weight),
            "stage1_weight": round(1.0 - float(s23_weight), 6),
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
        "s23_weight": float(s23_weight),
    }


def build_eval_masks(
    val_lo: Layout,
    test_lo: Layout,
    folds: np.ndarray,
    hist_len: np.ndarray,
    unseen: np.ndarray,
    *,
    fixture: bool = False,
) -> dict[str, np.ndarray]:
    """Official evaluation masks: A, A_disjoint, Oracle_B (folds 0-1), H1, H2, short, long, unseen, val_last_6h, H=0, H=256, diff92."""
    masks = val_masks(val_lo, test_lo.user, unseen, fixture=fixture)
    held = masks["A_disjoint"]
    masks["Oracle_B"] = held & np.isin(folds, (0, 1))
    max_ts = int(val_lo.ts.max()) if len(val_lo.ts) else 0
    masks["val_last_6h"] = held & (val_lo.ts >= max_ts - LAST_6H_SEC)
    masks["H=0"] = held & (hist_len == 0)
    masks["H=256"] = held & (hist_len >= 256)
    diff92 = val_lo.latest & (val_lo.user > 0) & np.isin(val_lo.user, test_lo.user)
    if not fixture:
        require(int(diff92.sum()) == 92 and not np.any(held & diff92), "fixed diff92 cohort changed")
    masks["diff92"] = diff92
    masks["unseen"] = masks["unseen_clicked"]
    return masks


def compute_fixed_blend_check(
    stage1_z: np.ndarray,
    s23_z: np.ndarray,
    val_lo: Layout,
    masks: dict[str, np.ndarray],
) -> dict[str, dict]:
    """Fixed-weight blend grid `(1 - w) * Stage1 + w * S23` (diagnostic only, zero Val fitting)."""
    assert val_lo.y is not None
    base_nd = compute_ndcg_per_feed(stage1_z, val_lo.y, val_lo.left, val_lo.length)
    check_slices = ("A_disjoint", "Oracle_B", "val_last_6h", "short", "long", "unseen")
    grid: dict[str, dict] = {}
    for w in BLEND_WEIGHTS:
        blended = (1.0 - w) * stage1_z + w * s23_z
        nd = compute_ndcg_per_feed(blended, val_lo.y, val_lo.left, val_lo.length)
        entry: dict[str, dict] = {}
        for sl in check_slices:
            ok = masks[sl] & np.isfinite(nd) & np.isfinite(base_nd)
            if not ok.any():
                entry[sl] = {"ndcg": None, "delta_vs_Stage1": None, "feeds": 0}
            else:
                entry[sl] = {
                    "ndcg": round(float(nd[ok].mean()), 6),
                    "delta_vs_Stage1": round(float((nd[ok] - base_nd[ok]).mean()), 6),
                    "feeds": int(ok.sum()),
                }
        grid[f"w={w:.2f}"] = entry
    return grid


def run_pipeline(
    candidates: dict[str, s19l.Candidates],
    scores: dict[str, s19l.Prediction],
    extras: dict[str, np.ndarray],
    extra_col_names: list[str],
    hidden_sources: list[HiddenSource],
    hidden_receipts: dict,
    panel_receipts: dict,
    cfg: argparse.Namespace,
    out: Path,
    folds: np.ndarray,
    device: torch.device,
    *,
    fixture: bool = False,
    body_ckpt: dict | None = None,
    stock: tuple | None = None,
) -> dict:
    """Execute complete 5-fold leak-isolated S23 pipeline + optional EX01 export."""
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    layouts = {s: c.layout for s, c in candidates.items()}
    val_lo, test_lo = layouts["val"], layouts["test"]
    check_folds(folds, val_lo.user)
    require(test_lo.y is None, "Test split must never contain labels")
    require(all(p.scoped is None for p in scores.values()), "S23 requires strictly clean Stage-1 donors (zero Val-trained models)")

    if body_ckpt is None and getattr(cfg, "init_body_ckpt", None) is not None:
        body_ckpt = load_s23_body_checkpoint(Path(cfg.init_body_ckpt), fixture=fixture)

    anchor_exclude = s19g.parse_anchor_exclude(cfg.anchor_exclude, scores)
    lineage = {k: v.evidence for k, v in scores.items()}
    sanitize_mode = getattr(cfg, "sanitize_mode", mutant_utils.DEFAULT_SANITIZE_MODE)
    add_dwc = bool(getattr(cfg, "add_donor_within_cat", True))

    drop_extra = getattr(cfg, "drop_extra_cols", None)

    with threadpool_limits(limits=1, user_api="blas"):
        san_extras, san_col_names, extra_san_rep = mutant_utils.sanitize_extras(
            extras, extra_col_names, candidates, mode=sanitize_mode, extra_drop_cols=drop_extra
        )
        stock_ctx = stock_context(
            stock,
            candidates,
            scores,
            extras,
            cfg,
            out,
            anchor_exclude,
            extra_col_names=extra_col_names,
            sanitize_mode=sanitize_mode,
            add_donor_within_cat=add_dwc,
            extra_drop_cols=drop_extra,
        )
        san_report = (
            stock_ctx.sanitization
            if (stock_ctx is not None and stock_ctx.sanitization is not None)
            else mutant_utils.merge_sanitization_reports(extra_san_rep, None, sanitize_mode)
        )
        val_data = build_topk_split_data(
            "val",
            candidates["val"],
            scores,
            san_extras["val"],
            san_col_names,
            hidden_sources,
            top_k=int(cfg.top_k),
            anchor_exclude=anchor_exclude,
            rich_competition=bool(getattr(cfg, "rich_competition", False)),
            donor_conf_feats=bool(getattr(cfg, "donor_conf_feats", False)),
            add_donor_within_cat=add_dwc,
        )
        test_data = build_topk_split_data(
            "test",
            candidates["test"],
            scores,
            san_extras["test"],
            san_col_names,
            hidden_sources,
            top_k=int(cfg.top_k),
            anchor_exclude=anchor_exclude,
            rich_competition=bool(getattr(cfg, "rich_competition", False)),
            donor_conf_feats=bool(getattr(cfg, "donor_conf_feats", False)),
            add_donor_within_cat=add_dwc,
        )

    oof_loops = [np.full(len(val_lo.feed), np.nan, dtype=np.float32) for _ in range(cfg.loops)]
    test_tk_delta_sum = np.zeros(len(test_data.tk_orig_row), dtype=np.float64)
    fold_records: list[dict] = []
    total_opt_steps = 0

    for fold_idx in sorted(FOLDS):
        res = run_scope(val_data, test_data, folds, frozenset((fold_idx,)), cfg, device, body_ckpt=body_ckpt, stock=stock_ctx)
        rows = res["held_rows"]
        for r in range(cfg.loops):
            oof_loops[r][rows] = res["held_loops"][r]
        test_tk_delta_sum += res["test_tk_delta"].astype(np.float64)
        fold_records.append(res["record"])
        total_opt_steps += int(res["optimizer_steps"])

    for r, arr in enumerate(oof_loops):
        require(bool(np.isfinite(arr).all()), f"incomplete 5-fold OOF coverage in loop {r + 1}")
    oof_final = oof_loops[-1]

    # Exact full-feed Test reassembly: average Top-K deltas across 5 folds, keep tail = Stage-1 anchor, then feed_z.
    avg_test_tk_delta = (test_tk_delta_sum / float(len(FOLDS))).astype(np.float32)
    all_test_feeds = np.arange(len(test_lo.left), dtype=np.int64)
    final_test, _, _, _ = reassemble_full_feed_scores(
        test_data, all_test_feeds, test_data.tk_orig_row, avg_test_tk_delta
    )
    require(bool(np.isfinite(final_test).all()), "nonfinite final test predictions")

    ex01_info = None
    ex01_record = None
    if getattr(cfg, "also_export_ex01", False):
        ex01_res = run_scope(val_data, test_data, folds, EX01, cfg, device, body_ckpt=body_ckpt, stock=stock_ctx)
        ex01_record = ex01_res["record"]
        ex01_info = publish_s23_ex01_pl(
            out,
            ex01_res["test_final"],
            test_data.anchor_full,
            test_lo,
            ex01_record,
            lineage,
            s23_weight=float(getattr(cfg, "ex01_s23_weight", 0.65)),
            fixture=fixture,
        )
        if not getattr(cfg, "quiet", False):
            print(f"S23_EX01_EXPORTED {json.dumps(ex01_info)}", flush=True)

    masks = build_eval_masks(val_lo, test_lo, folds, candidates["val"].history, candidates["val"].unseen, fixture=fixture)

    eval_dict = {"Stage1": val_data.anchor_full, "S23": oof_final}
    for r in range(cfg.loops):
        eval_dict[f"S23_loop{r + 1}"] = oof_loops[r]
    val_metrics = ab_result(eval_dict, val_lo, masks, ["Stage1"])

    def _slice_ndcg(model_key: str, slice_key: str):
        return val_metrics[model_key][slice_key]["ndcg"]

    def _slice_delta(model_key: str, slice_key: str):
        comp = val_metrics[model_key][slice_key]["comparison"]
        return None if "Stage1" not in comp else comp["Stage1"]["delta"]

    key_slices = ("A", "A_disjoint", "Oracle_B", "H1", "H2", "short", "long", "unseen", "val_last_6h", "H=0", "H=256", "diff92")
    per_loop_a = {f"loop{r + 1}": _slice_ndcg(f"S23_loop{r + 1}", "A_disjoint") for r in range(cfg.loops)}
    per_loop_b = {f"loop{r + 1}": _slice_ndcg(f"S23_loop{r + 1}", "Oracle_B") for r in range(cfg.loops)}
    per_loop_delta = {f"loop{r + 1}": _slice_delta(f"S23_loop{r + 1}", "A_disjoint") for r in range(cfg.loops)}
    loop_gain = (
        None
        if (per_loop_a[f"loop{cfg.loops}"] is None or per_loop_a["loop1"] is None)
        else round(per_loop_a[f"loop{cfg.loops}"] - per_loop_a["loop1"], 6)
    )
    summary = {
        "Stage1": {k: _slice_ndcg("Stage1", k) for k in key_slices},
        "S23": {k: _slice_ndcg("S23", k) for k in key_slices},
        "delta_vs_Stage1": {k: _slice_delta("S23", k) for k in key_slices},
        "per_loop_A_disjoint": per_loop_a,
        "per_loop_Oracle_B": per_loop_b,
        "per_loop_delta_vs_Stage1": per_loop_delta,
        f"loop{cfg.loops}_minus_loop1_A_disjoint": loop_gain,
    }
    blend_check = compute_fixed_blend_check(val_data.anchor_full, oof_final, val_lo, masks)

    pairs = {
        "val": s19l.descriptor(out, "val_scores.npz", val_lo, oof_final),
        "test": s19l.descriptor(out, "test_scores.npz", test_lo, final_test),
    }
    assert val_lo.y is not None
    clicks = np.add.reduceat(val_lo.y, val_lo.left)
    used_val_rows = int(val_lo.length[(clicks > 0) & (clicks < val_lo.length)].sum())
    n_heads = resolve_heads(cfg.d_model, cfg.heads)

    manifest_binds = {
        "recipe": "S23_topk_pairwise_edge_biased_reranker",
        "pure_neural": True,
        "trees_in_inference": 0,
        "stage1_forecasts": lineage,
        "optional_panels": panel_receipts,
        "hidden_panels": hidden_receipts,
        "fold_sha256": FOLD_SHA,
        "top_k": int(cfg.top_k),
        "node_feature_dim": fold_records[0]["tab_dim"],
        "hidden_dim": int(val_data.tk_hidden_all.shape[1]),
        "edge_channels": list(EDGE_CHANNEL_NAMES),
        "hidden_edge_slots": list(val_data.hidden_slot_names),
        "behavioral_edge_map": val_data.behav_edge_map,
        "hrs_to_split_end_source": val_data.hrs_source,
        "sanitize_mode": sanitize_mode,
        "sanitization": san_report,
        "add_donor_within_cat": add_dwc,
        "learnable_anchor_scale": bool(getattr(cfg, "learnable_anchor_scale", True)),
        "arch": {
            "d_model": int(cfg.d_model),
            "heads": int(n_heads),
            "blocks": int(cfg.blocks),
            "loops": int(cfg.loops),
            "effective_layers": int(cfg.blocks * cfg.loops),
            "edge_hidden": int(cfg.edge_hidden),
            "edge_val_dim": int(cfg.edge_val_dim) if int(cfg.edge_val_dim) > 0 else int(cfg.d_model // n_heads),
            "use_item_emb": not bool(getattr(cfg, "no_item_emb", False)),
            "ple_top_k": int(cfg.ple_top_k),
            "ple_bins": int(cfg.ple_bins),
            "feat_dropout": float(cfg.feat_dropout),
            "dropout": float(cfg.dropout),
            "loop_supervision_weights": list(loop_supervision_weights(cfg.loops)),
        },
        "optimization": {
            "seeds": [int(s) for s in cfg.seeds],
            "epochs": int(cfg.epochs),
            "patience": int(cfg.patience),
            "lr": float(cfg.lr),
            "body_lr_mult": float(getattr(cfg, "body_lr_mult", 0.3)) if body_ckpt is not None else None,
            "weight_decay": float(cfg.weight_decay),
            "ema_decay": float(cfg.ema_decay),
            "batch_feeds": int(cfg.batch_feeds),
            "listnet_idcg_weight": bool(getattr(cfg, "listnet_idcg_weight", False)),
            "loss": "0.55*ExactFullLambdaNDCG_TopK + 0.45*FullListNetKL",
        },
        "latest_only": bool(cfg.latest_only),
        "watch_fraction": float(cfg.watch_fraction),
        "also_export_ex01": bool(getattr(cfg, "also_export_ex01", False)),
    }
    if stock_ctx is not None:
        manifest_binds["stock"] = dict(select_top=cfg.stock_select_top, include_full_s13=cfg.include_full_s13,
                                      columns_available=len(stock_ctx.names),
                                      chosen_by_scope={f["scope"]: f["stock_columns"] for f in
                                                       [*fold_records, *([ex01_record] if ex01_record else [])]})
    if getattr(cfg, "rich_competition", False):
        manifest_binds["rich_competition"] = list(s19g.RICH_COMP)
    if body_ckpt is not None:
        manifest_binds["init_body_ckpt"] = {
            "file": body_ckpt["file"],
            "sha256": body_ckpt["sha256"],
            "manifest": body_ckpt["manifest"],
            "manifest_sha256": body_ckpt["manifest_sha256"],
            "provenance": body_ckpt["provenance"],
            "body_lr_mult": float(getattr(cfg, "body_lr_mult", 0.3)),
        }
    if anchor_exclude:
        manifest_binds["anchor_exclude"] = sorted(anchor_exclude)
        manifest_binds["anchor_members"] = [k for k in scores if k not in anchor_exclude]

    manifest = {
        "status": "COMPLETE",
        "arm": "s23_topk_pairwise_reranker",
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
            val_data, test_data, refit_epochs, cfg, device, body_ckpt=body_ckpt, stock=stock_ctx
        )
        full_refit_info = mutant_utils.publish_fullrefit_outputs(
            out,
            test_lo,
            final_test,
            rf_res["test_final"],
            arm="s23_topk_pairwise_reranker",
            refit_budget={"epochs": int(refit_epochs), "cv_best_epochs": cv_epochs, "scale": rf_scale, "top_k": int(cfg.top_k)},
            fit_feeds=rf_res["fit_feeds"],
            val_label_rows=rf_res["val_label_rows"],
            fixture=fixture,
            extra_meta=rf_res.get("day2_meta"),
        )
        if not getattr(cfg, "quiet", False):
            print(f"S23_FULL_REFIT_DONE {json.dumps(full_refit_info)}", flush=True)

    report = {
        "status": "COMPLETE",
        "script": Path(__file__).name,
        "script_sha256": sha(Path(__file__)),
        "pure_neural": True,
        "trees_in_inference": 0,
        "fixture": bool(fixture),
        "device": str(device),
        "top_k": int(cfg.top_k),
        "node_feature_dim": fold_records[0]["tab_dim"],
        "hidden_dim": int(val_data.tk_hidden_all.shape[1]),
        "hidden_panels": hidden_receipts,
        "hidden_edge_slots": list(val_data.hidden_slot_names),
        "edge_channels": list(EDGE_CHANNEL_NAMES),
        "behavioral_edge_map": val_data.behav_edge_map,
        "hrs_to_split_end_source": val_data.hrs_source,
        "sanitize_mode": sanitize_mode,
        "sanitization": san_report,
        "add_donor_within_cat": add_dwc,
        "learnable_anchor_scale": bool(getattr(cfg, "learnable_anchor_scale", True)),
        "fullrefit_day2_weight": float(getattr(cfg, "fullrefit_day2_weight", mutant_utils.DEFAULT_FULLREFIT_DAY2_WEIGHT)),
        "summary": summary,
        "fixed_blend_vs_Stage1": blend_check,
        "val_metrics": val_metrics,
        "folds": fold_records,
        "ex01_pl": ex01_info,
        "ex01_scope": ex01_record,
        "full_refit": full_refit_info,
        "feed_weight_mode": getattr(cfg, "feed_weight_mode", "uniform"),
        "unseen_feed_weight": float(getattr(cfg, "unseen_feed_weight", 1.0)),
        "unseen_weight_scope": getattr(cfg, "unseen_weight_scope", "long_unseen"),
        "predictions": pairs,
        "forecast_manifest_sha256": sha(out / "forecast_manifest.json"),
        "latest_only": bool(cfg.latest_only),
        "watch_fraction": float(cfg.watch_fraction),
        "external_teacher": False,
        "external_pack_fraction": 0.0,
        "test_labels_read": False,
        "seconds": round(time.monotonic() - started, 2),
    }
    if body_ckpt is not None:
        report["init_body_ckpt"] = manifest_binds["init_body_ckpt"]
    if anchor_exclude:
        report["anchor_exclude"] = sorted(anchor_exclude)
        report["anchor_members"] = [k for k in scores if k not in anchor_exclude]
    json_out(out / REPORT, report)

    if not getattr(cfg, "quiet", False):
        print(
            f"S23_COMPLETE A_disjoint={summary['S23']['A_disjoint']} "
            f"(d={summary['delta_vs_Stage1']['A_disjoint']}) "
            f"Oracle_B={summary['S23']['Oracle_B']} last6h={summary['S23']['val_last_6h']} "
            f"loops={per_loop_a} short={summary['S23']['short']} long={summary['S23']['long']} "
            f"unseen={summary['S23']['unseen']} ({report['seconds']}s)",
            flush=True,
        )
    return report


# ---------------------------------------------------------------------------
# 7. Synthetic Fixture Builder & Comprehensive CPU --self-test
# ---------------------------------------------------------------------------


def fixture_stock(candidates):
    rng = np.random.default_rng(231213)
    names = [f"fixture_stock_{i}" for i in range(360)]
    matrices = {}
    for split, cand in candidates.items():
        values = rng.standard_normal((len(cand.layout.feed), len(names)), dtype=np.float32)
        values[::31, 2] = np.nan
        matrices[split] = values
    return matrices, names, names[:3]


def verify_stock_projection(root, candidates, stock):
    """Exercise the shared parquet reader, canonical order, and expanded-roster switch."""
    matrices, names, must = stock
    root.mkdir()
    plan = {}
    layouts = {s: c.layout for s, c in candidates.items()}
    for split, lo in layouts.items():
        path = root / f"fixture_{split}.parquet"
        frame = pl.DataFrame(matrices[split], schema=names, orient="row")
        frame.with_columns(pl.Series("feed_id", lo.feed), pl.Series("item_id", lo.item)).write_parquet(path)
        plan[split] = [(names, [(path.name, sha(path))], False)]
    with patch.object(s19g, "stock_plan", return_value=(plan, must)) as frozen_plan:
        projected = s19g.project_stock(root, root / "fixture_source", layouts, root, 0, 0, include_full_s13=True)
        frozen_plan.assert_called_once_with(root, root / "fixture_source", include_full_s13=True)
    try:
        for split in layouts:
            require(np.array_equal(projected[0][split], matrices[split], equal_nan=True), "stock parquet order changed")
    finally:
        for arr in projected[0].values():
            if isinstance(arr, np.memmap):
                arr._mmap.close()


def make_fixture_dataset(
    root: Path,
    *,
    seed: int = SEED_BASE,
    n_val: int = 80,
    n_test: int = 32,
    hidden_dim_each: int = 17,
):
    """Build synthetic Val/Test Candidates (with short M<=32, long M>32, H=0, H=256, 72h ts),
    clean Stage-1 donors, behavioral extra panels (covis62/lou2/cf2), and hidden states.
    """
    rng = np.random.default_rng(seed)

    def _make_split(split: str, n: int) -> s19l.Candidates:
        # Explicitly cover short (7, 12, 24, 32) AND long (45, 72) feeds!
        lengths = np.tile(np.asarray([7, 12, 24, 32, 45, 72], dtype=np.int64), n // 6 + 1)[:n]
        left = np.r_[0, np.cumsum(lengths)[:-1]]
        feed = np.repeat(np.arange(n, dtype=np.int32) + int(split == "test") * 2000, lengths)
        item = np.arange(len(feed), dtype=np.int32)
        uid = np.arange(n, dtype=np.int32) // 2 + int(split == "test") * 3000 + 1
        # Realistic 72h timestamps so val_last_6h & hrs_to_split_end_cap24 span [0, 24h].
        ts = rng.permutation(np.linspace(1_700_000_000, 1_700_000_000 + 72 * 3600, n, dtype=np.int64))
        y = None
        if split == "val":
            y = np.zeros(len(item), dtype=np.int8)
            for f in range(n):
                a = int(left[f])
                m = int(lengths[f])
                y[a + 1] = 1
                if m > 4:
                    y[a + 4] = 1
                if m > 40:
                    y[a + 38] = 1  # Click inside tail (rank > 32) to exercise tail boundary pairs!
        lo = Layout(feed, item, uid, ts, y)
        table = rng.integers(-60, 60, (len(feed), 128), dtype=np.int8)
        for a in left:
            table[a + 1] = table[a + 2]  # Exact near-duplicate pair
        emb = np.arange(len(feed), dtype=np.int64)
        emb[::29] = -1  # Missing item_emb edge case
        cat = rng.integers(1, 5, len(feed), dtype=np.int32)
        f_mat = rng.normal(size=(len(feed), 5)).astype(np.float32)
        f_mat[:, 3] *= 500.0  # Price scale
        f_mat[:, 4] *= 50.0   # Freshness scale
        f_mat[::7, 1] = np.nan
        f_mat[::19, 3] = np.nan
        h = np.resize(np.asarray([0, 5, 64, 256], dtype=np.int32), n)
        return s19l.Candidates(lo, emb, table, cat, f_mat, h, rng.random(len(feed)) < 0.35)

    c_val = _make_split("val", n_val)
    c_test = _make_split("test", n_test)
    # 2 overlapping users so diff92 has nonzero feeds
    c_test.layout.user[:2] = c_val.layout.user[:2]
    candidates = {"val": c_val, "test": c_test}
    layouts = {s: c.layout for s, c in candidates.items()}
    val_lo = layouts["val"]
    folds = (val_lo.user % 5).astype(np.int32)
    check_folds(folds, val_lo.user)

    # 3 clean Stage-1 donors (training_updates_on_val=0)
    donor_specs = []
    for idx, dname in enumerate(("M1_ep1", "M2_ep1", "SG1_film")):
        vals = {}
        for split, lo in layouts.items():
            noise = rng.normal(0.0, 1.0, size=len(lo.feed)).astype(np.float32)
            vals[split] = (1.15 * lo.y.astype(np.float32) + noise).astype(np.float32) if lo.y is not None else noise
        dpath = root / f"donor_{idx}"
        s19l.write_fixture_forecast(dpath, layouts, vals, val_updates=0)
        donor_specs.append(f"{dname}={dpath}")
    scores = s19g.stage1_inputs(donor_specs, layouts, [])

    # Verified synthetic behavioral panel mimicking covis62 + lou_v2 + cold_cf_v2 columns
    panel_cols = np.asarray(
        [
            "lou2_after_t1s1",
            "v4p_lou_t1s1_prior_split_24h",
            "c3m_hh_rec_prox_wsum",
            "c3m_hc_pos_lift_pool",
            "c3m_d_vel_48h_share",
            "v4p_bridged_cf_rec20",
            "v4p_hrs_to_split_end_cap24",
            "lou2_has_any",
        ]
    )
    panel_arrs = {}
    for split, lo in layouts.items():
        arr = np.zeros((len(lo.feed), len(panel_cols)), dtype=np.float16)
        has_sig = (rng.random(len(lo.feed)) < 0.55).astype(np.float32)
        arr[:, 0] = (has_sig * rng.uniform(0.0, 4.0, size=len(lo.feed))).astype(np.float16)
        arr[:, 1] = (has_sig * rng.uniform(0.0, 3.0, size=len(lo.feed))).astype(np.float16)
        arr[:, 2] = (has_sig * rng.uniform(0.0, 5.0, size=len(lo.feed))).astype(np.float16)
        arr[:, 3] = rng.normal(0.0, 0.8, size=len(lo.feed)).astype(np.float16)
        arr[:, 4] = rng.uniform(0.0, 1.0, size=len(lo.feed)).astype(np.float16)
        arr[:, 5] = rng.normal(0.0, 1.0, size=len(lo.feed)).astype(np.float16)
        hrs = np.clip((float(lo.ts.max()) - lo.ts.astype(np.float64)) / 3600.0, 0.0, 24.0)
        arr[:, 6] = np.repeat(hrs, lo.length).astype(np.float16)
        arr[:, 7] = has_sig.astype(np.float16)
        panel_arrs[split] = arr

    panel_path = root / "covis62_stage2_panel.npz"
    np.savez(
        panel_path,
        columns=panel_cols,
        val=panel_arrs["val"],
        test=panel_arrs["test"],
        val_keys_sha256=np.asarray(key_sha(*layouts["val"].keys)),
        test_keys_sha256=np.asarray(key_sha(*layouts["test"].keys)),
    )
    json_out(
        root / "covis62_stage2_panel_manifest.json",
        {
            "status": "COMPLETE",
            "training_updates_on_val": 0,
            "external_teacher": False,
            "test_labels_read": False,
            "files": {panel_path.name: sha(panel_path)},
        },
    )
    extras, panel_receipts, extra_col_names = load_extra_panels_with_names([f"covis62={panel_path}"], None, layouts)

    # Hidden states: test BOTH `--hidden-npz` (M1) AND `--hidden-dir` with val_hidden.npy/test_hidden.npy (M2)!
    k_h = hidden_dim_each - 1
    m1_cols = np.asarray([f"m1_h{j:02d}" for j in range(k_h)] + ["m1_h_l2norm"])
    m1_arrs = {
        s: rng.normal(0.0, 1.2, size=(len(lo.feed), hidden_dim_each)).astype(np.float16)
        for s, lo in layouts.items()
    }
    m1_npz = root / "m1_ep1_hidden.npz"
    np.savez(
        m1_npz,
        columns=m1_cols,
        val=m1_arrs["val"],
        test=m1_arrs["test"],
        val_keys_sha256=np.asarray(key_sha(*layouts["val"].keys)),
        test_keys_sha256=np.asarray(key_sha(*layouts["test"].keys)),
    )
    json_out(
        root / "m1_ep1_hidden_manifest.json",
        {
            "status": "COMPLETE",
            "fixture": True,
            "training_updates_on_val": 0,
            "val_labels_read": False,
            "test_labels_read": False,
            "external_teacher": False,
            "files": {m1_npz.name: sha(m1_npz)},
        },
    )

    m2_dir = root / "M2_ep1_hidden"
    m2_dir.mkdir(parents=True, exist_ok=True)
    for s, lo in layouts.items():
        np.save(m2_dir / f"{s}_hidden.npy", rng.normal(0.0, 1.2, size=(len(lo.feed), k_h)).astype(np.float16))
    json_out(
        m2_dir / "hidden_manifest.json",
        {
            "status": "COMPLETE",
            "fixture": True,
            "training_updates_on_val": 0,
            "val_labels_read": False,
            "test_labels_read": False,
            "external_teacher": False,
            "val_keys_sha256": key_sha(*layouts["val"].keys),
            "test_keys_sha256": key_sha(*layouts["test"].keys),
        },
    )

    hidden_sources, hidden_receipts = load_hidden_sources(
        [f"M2_ep1={m2_dir}"], [f"M1_ep1={m1_npz}"], layouts, fixture=True
    )
    return candidates, scores, extras, extra_col_names, hidden_sources, hidden_receipts, panel_receipts, folds


def verify_ex01_with_ultra_v3(out: Path, test_lo: Layout, ex01_info: dict) -> dict:
    """Validate test_pl_v4_s23_ex01_meta.json directly against ultra_train_v3.py's TestPLStream."""
    import ultra_v2_export as uve

    launcher_v3 = HERE / "ultra_train_v3.py"
    if not launcher_v3.is_file():
        return {"skipped": True, "reason": "ultra_train_v3.py absent"}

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
            try:
                n44.TestPLStream(
                    entry, meta_path, ex01_info["manifest_sha256"], fixture=True, allow_scoped_s19_pl=False
                )
            except ValueError as exc:
                require("--allow-scoped-s19-pl" in str(exc), f"unexpected rejection reason: {exc}")
            else:
                raise AssertionError("ultra_train_v3 TestPLStream accepted scoped EX01 without opt-in")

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


def run_self_test(
    out: Path | None = None,
    threads: int = 4,
    *,
    init_body_ckpt: Path | None = None,
    top_k_override: int | None = None,
    listnet_idcg_weight: bool = False,
    body_lr_mult: float = 0.3,
    stock_select_top: int = 350,
) -> dict:
    """Comprehensive CPU verification suite for S23:
    1. Exact 0.0 val_target_flip leakage test (held fold-f OOF + Test, watch, and EX01 folds 0-1).
    2. Exact permutation invariance within Top-K (max_abs_diff < 1e-5) + padding invariance + weight sharing.
    3. Short (K >= M), Long (K < M), H == 0, 0-click, all-click edge cases with finite loss &
       strictly positive finite gradients on BOTH node and edge encoders (assert edge_grad > 0.0!).
    4. End-to-end 5-fold mini run producing canonical val_scores.npz, test_scores.npz,
       s23_ranker_report.json, and EX01 export (both with and without hidden states!).
    """
    t0 = time.monotonic()
    configure_cpu_limits(threads)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu")
    checks: dict[str, object] = {}

    # ------------------------------------------------------------------
    # Check 1: Edge cases (K>=M short, K<M long, H=0, 0/all clicks) + Node & Edge gradients > 0
    # ------------------------------------------------------------------
    torch.manual_seed(23001)
    top_k = 32
    ple_edges_synth = torch.linspace(-2.0, 2.0, 17).unsqueeze(0).repeat(10, 1)
    model = S23TopKPairwiseReranker(
        tab_dim=36,
        ple_edges=ple_edges_synth,
        top_k=top_k,
        use_item_emb=True,
        hidden_dim=32,
        d_model=48,
        n_heads=4,
        n_blocks=1,
        n_loops=3,
        edge_hidden=32,
        d_edge_v=12,
        feat_dropout=0.10,
        dropout=0.10,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.02)

    def _synth_batch(
        tk_lens: list[int],
        tail_lens: list[int],
        tk_targets: list[np.ndarray],
        tail_targets: list[np.ndarray],
        *,
        with_hidden: bool = True,
    ) -> dict[str, torch.Tensor]:
        bsz = len(tk_lens)
        k_max = max(tk_lens)
        t_max = max(tail_lens) if tail_lens else 0
        mask = torch.zeros(bsz, k_max, dtype=torch.bool)
        x = torch.randn(bsz, k_max, 36)
        x_ple = torch.randn(bsz, k_max, 10)
        anchor = torch.randn(bsz, k_max)
        donors = torch.randn(bsz, k_max, 3)
        cat = torch.zeros(bsz, k_max, dtype=torch.int32)
        raw_f = torch.randn(bsz, k_max, 4) * 100.0
        raw_f_ok = torch.zeros(bsz, k_max, 4, dtype=torch.bool)
        behav = torch.randn(bsz, k_max, 6)
        behav_ok = torch.zeros(bsz, k_max, 6, dtype=torch.bool)
        item_emb = torch.randint(-100, 100, (bsz, k_max, 128), dtype=torch.int8)
        item_ok = torch.zeros(bsz, k_max, dtype=torch.bool)
        y = torch.zeros(bsz, k_max, dtype=torch.int8)
        feed_ctx = torch.tensor([[0.15, 0.5] for _ in range(bsz)], dtype=torch.float32)

        for i, ln in enumerate(tk_lens):
            mask[i, :ln] = True
            cat[i, :ln] = torch.randint(1, 5, (ln,), dtype=torch.int32)
            raw_f_ok[i, :ln] = True
            behav_ok[i, :ln] = True
            item_ok[i, :ln] = True
            y[i, :ln] = torch.as_tensor(tk_targets[i], dtype=torch.int8)
            feed_ctx[i, 1] = math.log1p(ln + tail_lens[i]) / math.log1p(300.0)

        x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
        x_ple = x_ple.masked_fill(~mask.unsqueeze(-1), 0.0)
        anchor = anchor.masked_fill(~mask, 0.0)
        donors = donors.masked_fill(~mask.unsqueeze(-1), 0.0)
        raw_f = raw_f.masked_fill(~mask.unsqueeze(-1), 0.0)
        behav = behav.masked_fill(~mask.unsqueeze(-1), 0.0)
        item_emb = item_emb.masked_fill(~mask.unsqueeze(-1), 0)

        batch: dict[str, torch.Tensor] = {
            "x": x,
            "x_ple": x_ple,
            "anchor": anchor,
            "donors": donors,
            "cat": cat,
            "raw_f": raw_f,
            "raw_f_valid": raw_f_ok,
            "behav_edges": behav,
            "behav_valid": behav_ok,
            "item_emb": item_emb,
            "item_emb_known": item_ok,
            "edge_feed_ctx": feed_ctx,
            "mask": mask,
            "target": y,
        }
        if with_hidden:
            hid = torch.randn(bsz, k_max, 32).masked_fill(~mask.unsqueeze(-1), 0.0)
            h0 = torch.randn(bsz, k_max, 16).masked_fill(~mask.unsqueeze(-1), 0.0)
            h1 = torch.randn(bsz, k_max, 16).masked_fill(~mask.unsqueeze(-1), 0.0)
            h2 = torch.randn(bsz, k_max, 16).masked_fill(~mask.unsqueeze(-1), 0.0)
            batch["hidden"] = hid
            batch["hid_src0"] = h0
            batch["hid_src1"] = h1
            batch["hid_src2"] = h2
        if t_max > 0:
            t_mask = torch.zeros(bsz, t_max, dtype=torch.bool)
            t_anc = torch.zeros(bsz, t_max, dtype=torch.float32)
            t_y = torch.zeros(bsz, t_max, dtype=torch.int8)
            for i, tl in enumerate(tail_lens):
                if tl > 0:
                    t_mask[i, :tl] = True
                    t_anc[i, :tl] = torch.linspace(-1.0, -3.0, tl)
                    t_y[i, :tl] = torch.as_tensor(tail_targets[i], dtype=torch.int8)
            batch["tail_anchor"] = t_anc
            batch["tail_target"] = t_y
            batch["tail_mask"] = t_mask
        return batch

    # Mix: short (M=5 < K=32), exact K=M (32), long (M=120 -> tail 88 with tail click),
    # H==0 cold feed (behav all 0, missing emb), 0-click feed, all-click feed!
    edge_batch = _synth_batch(
        tk_lens=[5, 32, 32, 14, 10, 8],
        tail_lens=[0, 0, 88, 268, 0, 0],
        tk_targets=[
            np.array([1, 0, 0, 0, 0]),
            np.concatenate([np.ones(2), np.zeros(30)]),
            np.concatenate([np.ones(1), np.zeros(31)]),
            np.concatenate([np.zeros(14)]),  # click ONLY in tail on H==0 long feed!
            np.zeros(10),                    # 0 clicks total
            np.ones(8),                      # all clicks total
        ],
        tail_targets=[
            np.zeros(0),
            np.zeros(0),
            np.concatenate([np.ones(1), np.zeros(87)]),
            np.concatenate([np.ones(2), np.zeros(266)]),
            np.zeros(0),
            np.zeros(0),
        ],
    )
    # Simulate H==0 cold user on feed 3: zero behavioral signals, missing item_emb, NaN raw_f/PLE
    edge_batch["behav_edges"][3] = 0.0
    edge_batch["behav_valid"][3] = False
    edge_batch["item_emb"][3] = 0
    edge_batch["item_emb_known"][3] = False
    edge_batch["raw_f_valid"][3, :, 0] = False
    edge_batch["x_ple"][3, 0, 0] = float("nan")

    model.train()
    opt.zero_grad(set_to_none=True)
    out_edge = model(edge_batch, return_diagnostics=True)
    edge_raw_t: torch.Tensor = out_edge["edge_raw"]  # type: ignore[assignment]
    require(edge_raw_t.shape[-1] == NUM_EDGE_CHANNELS and bool(torch.isfinite(edge_raw_t).all()), "edge_raw shape/finiteness failed")
    for r, lg in enumerate(out_edge["loop_logits"]):  # type: ignore[arg-type]
        require(bool(torch.isfinite(lg).all()), f"nonfinite logits at loop {r + 1}")
    loss_edge, parts_edge = compute_s23_loss(out_edge, edge_batch, loop_supervision_weights(3))
    require(bool(torch.isfinite(loss_edge)), "nonfinite loss on edge batch")
    loss_edge.backward()

    for pname, p in model.named_parameters():
        if p.grad is not None:
            require(bool(torch.isfinite(p.grad).all()), f"nonfinite gradient in {pname}")

    grad_groups = {
        "node_tab_proj": sum(float(p.grad.abs().sum()) for p in model.node_encoder.tab_proj.parameters() if p.grad is not None),
        "node_ple": sum(float(p.grad.abs().sum()) for p in model.node_encoder.ple.parameters() if p.grad is not None),
        "node_emb_proj": sum(float(p.grad.abs().sum()) for p in model.node_encoder.emb_proj.parameters() if p.grad is not None),
        "node_hid_proj": sum(float(p.grad.abs().sum()) for p in model.node_encoder.hid_proj.parameters() if p.grad is not None),
        "edge_mlp": sum(float(p.grad.abs().sum()) for p in model.edge_encoder.mlp.parameters() if p.grad is not None),
        "edge_bias_proj": sum(float(p.grad.abs().sum()) for p in model.edge_encoder.bias_proj.parameters() if p.grad is not None),
        "edge_val_proj": sum(float(p.grad.abs().sum()) for p in model.edge_encoder.val_proj.parameters() if p.grad is not None),
        "edge_val_out": sum(float(p.grad.abs().sum()) for blk in model.blocks for p in blk.attn.edge_out.parameters() if p.grad is not None),
        "rank_bias": sum(float(p.grad.abs().sum()) for p in model.rank_bias.parameters() if p.grad is not None),
        "loop_embed": float(model.loop_embed.weight.grad.abs().sum()),
        "loop_score_bias": sum(float(p.grad.abs().sum()) for p in model.loop_score_bias.parameters() if p.grad is not None),
        "score_head": sum(float(p.grad.abs().sum()) for p in model.score_head.parameters() if p.grad is not None),
        "loop_alpha": float(model.loop_alpha.grad.abs().sum()),
        "anchor_scale": float(model.anchor_scale.grad.abs().sum()),
    }
    for gname, gval in grad_groups.items():
        require(math.isfinite(gval) and gval > 0.0, f"zero/nonfinite gradient in {gname}: {gval}")
    edge_grad_total = grad_groups["edge_mlp"] + grad_groups["edge_bias_proj"] + grad_groups["edge_val_proj"] + grad_groups["edge_val_out"]
    require(edge_grad_total > 0.0, f"edge_grad must be > 0.0, got {edge_grad_total}")
    opt.step()

    # Pure short-only batch (K >= M everywhere -> zero tail tensor!) and degenerate 0/all-click batch
    short_only = _synth_batch([5, 11, 18], [0, 0, 0], [np.array([1, 0, 0, 0, 0]), np.array([0, 1] + [0] * 9), np.array([0, 0, 1] + [0] * 15)], [np.zeros(0)] * 3)
    opt.zero_grad(set_to_none=True)
    s_loss, _ = compute_s23_loss(model(short_only), short_only, loop_supervision_weights(3))
    require(bool(torch.isfinite(s_loss)), "short-only batch nonfinite loss")
    s_loss.backward()

    degen_batch = _synth_batch([8, 6], [0, 0], [np.zeros(8), np.ones(6)], [np.zeros(0), np.zeros(0)])
    opt.zero_grad(set_to_none=True)
    d_loss, _ = compute_s23_loss(model(degen_batch), degen_batch, loop_supervision_weights(3))
    require(bool(torch.isfinite(d_loss)), "degenerate 0/all-click batch nonfinite loss")
    d_loss.backward()

    # Also verify no-hidden configuration works cleanly with edge_grad > 0.0
    model_nohid = S23TopKPairwiseReranker(
        tab_dim=36, ple_edges=ple_edges_synth, top_k=top_k, use_item_emb=True, hidden_dim=0,
        d_model=48, n_heads=4, n_blocks=1, n_loops=3, edge_hidden=32, d_edge_v=12,
    ).to(device)
    nohid_batch = _synth_batch([7, 32], [0, 50], [np.array([1, 0, 0, 0, 0, 0, 0]), np.concatenate([np.ones(2), np.zeros(30)])], [np.zeros(0), np.zeros(50)], with_hidden=False)
    nh_loss, _ = compute_s23_loss(model_nohid(nohid_batch), nohid_batch, loop_supervision_weights(3))
    require(bool(torch.isfinite(nh_loss)), "no-hidden batch nonfinite loss")
    nh_loss.backward()
    nh_edge_grad = sum(float(p.grad.abs().sum()) for p in model_nohid.edge_encoder.parameters() if p.grad is not None)
    require(math.isfinite(nh_edge_grad) and nh_edge_grad > 0.0, f"no-hidden edge_grad={nh_edge_grad}")

    checks["edge_cases_and_gradients"] = {
        "short_long_H0_0click_allclick_safe": True,
        "short_only_no_tail_safe": True,
        "no_hidden_mode_safe": True,
        "edge_grad_total": round(edge_grad_total, 6),
        "no_hidden_edge_grad": round(nh_edge_grad, 6),
        "gradient_norms_step0": {k: round(v, 5) for k, v in grad_groups.items()},
        "edge_loss": round(parts_edge["total"], 6),
        "passed": True,
    }

    # ------------------------------------------------------------------
    # Check 2: Exact Permutation Invariance within Top-K + Padding Invariance + Weight Sharing
    # ------------------------------------------------------------------
    model.eval()
    perm_batch = _synth_batch(
        [9, 32, 17],
        [0, 40, 0],
        [np.array([1] + [0] * 8), np.array([1, 1] + [0] * 30), np.array([0, 1] + [0] * 15)],
        [np.zeros(0), np.zeros(40), np.zeros(0)],
    )
    # Introduce exact ties in anchor & categories on feed 0 to test tie-safe permutation invariance!
    perm_batch["anchor"][0, 2] = perm_batch["anchor"][0, 5]
    perm_batch["cat"][0, :5] = 3

    rng_p = np.random.default_rng(23999)
    cand_keys = (
        "x", "x_ple", "anchor", "donors", "cat", "raw_f", "raw_f_valid",
        "behav_edges", "behav_valid", "item_emb", "item_emb_known",
        "hidden", "hid_src0", "hid_src1", "hid_src2", "target",
    )
    permuted = {k: v.clone() for k, v in perm_batch.items()}
    perms: list[torch.Tensor] = []
    for b, ln in enumerate([9, 32, 17]):
        p_idx = torch.as_tensor(rng_p.permutation(ln), dtype=torch.long)
        perms.append(p_idx)
        for k in cand_keys:
            permuted[k][b, :ln] = perm_batch[k][b, p_idx]

    with torch.no_grad():
        out_orig = model(perm_batch)
        out_perm = model(permuted)
        max_perm_diff = 0.0
        for r in range(3):
            lg_orig = out_orig["loop_logits"][r]  # type: ignore[index]
            lg_perm = out_perm["loop_logits"][r]  # type: ignore[index]
            for b, (ln, p_idx) in enumerate(zip([9, 32, 17], perms, strict=True)):
                diff = float((lg_perm[b, :ln] - lg_orig[b, p_idx]).abs().max())
                max_perm_diff = max(max_perm_diff, diff)
        require(max_perm_diff < 1e-5, f"Top-K permutation invariance violated: max_abs_diff={max_perm_diff:.2e}")

        # Verify distinct outputs across loops L1 -> L2 -> L3
        ll = out_orig["loop_logits"]  # type: ignore[assignment]
        d12 = float((ll[1] - ll[0])[perm_batch["mask"]].abs().max())
        d23 = float((ll[2] - ll[1])[perm_batch["mask"]].abs().max())
        require(d12 > 1e-5 and d23 > 1e-5, f"loop logits collapsed: d12={d12}, d23={d23}")

        # Verify exact padding invariance (feed 0 unpadded len 9 vs padded to 32 in batch)
        single = {}
        for k, v in perm_batch.items():
            if k == "edge_feed_ctx":
                single[k] = v[:1]
            elif k.startswith("tail_"):
                continue
            else:
                single[k] = v[:1, :9]
        out_single = model(single)
        pad_err = max(float((out_single["loop_logits"][r][0] - ll[r][0, :9]).abs().max()) for r in range(3))
        require(pad_err < 1e-5, f"padding invariance violated: pad_err={pad_err:.2e}")

    # Verify within-TopK geometry builder is strictly permutation-equivariant even with ties
    g_anc = np.array([2.0, 1.5, 1.5, 0.2, -0.4, -1.1], dtype=np.float32)
    g_cat = np.array([2, 2, 1, 2, 1, 0], dtype=np.int32)
    g_f = rng_p.normal(size=(6, 5)).astype(np.float64)
    g_f[2, 1] = np.nan
    g_left = np.array([0], dtype=np.int64)
    g_len = np.array([6], dtype=np.int32)
    g_tmax = np.array([-1.5], dtype=np.float32)
    g_ht = np.array([1.0], dtype=np.float32)
    geom0, fz0 = _compute_topk_geometry_numba(g_anc, g_cat, g_f, g_left, g_len, g_tmax, g_ht)
    gp = rng_p.permutation(6)
    geom1, fz1 = _compute_topk_geometry_numba(g_anc[gp], g_cat[gp], g_f[gp], g_left, g_len, g_tmax, g_ht)
    geom_perm_diff = max(float(np.max(np.abs(geom1 - geom0[gp]))), float(np.max(np.abs(fz1 - fz0[gp]))))
    require(geom_perm_diff < 1e-5, f"Top-K geometry permutation invariance failed: {geom_perm_diff:.2e}")

    # Verify weight sharing across loops (L=1 vs L=3 differs ONLY by 2 * (d_model + 1) for loop_embed + loop_alpha)
    m_l1 = S23TopKPairwiseReranker(
        tab_dim=36, ple_edges=ple_edges_synth, top_k=top_k, use_item_emb=True, hidden_dim=32,
        d_model=48, n_heads=4, n_blocks=1, n_loops=1, edge_hidden=32, d_edge_v=12,
    )
    p_l1 = sum(p.numel() for p in m_l1.parameters())
    p_l3 = sum(p.numel() for p in model.parameters())
    require(p_l3 - p_l1 == 2 * (48 + 1), f"weights not shared across loops: diff={p_l3 - p_l1} vs {2 * 49}")

    checks["permutation_and_loop_invariance"] = {
        "model_topk_perm_max_abs_diff": max_perm_diff,
        "geometry_topk_perm_max_abs_diff": geom_perm_diff,
        "padding_max_abs_diff": pad_err,
        "loop_diff_12": round(d12, 6),
        "loop_diff_23": round(d23, 6),
        "params_l1": p_l1,
        "params_l3": p_l3,
        "weights_shared_exact": True,
        "passed": True,
    }

    # ------------------------------------------------------------------
    # Check 3 & 4: End-to-End 5-Fold Mini Run + EX01 + Exact 0.0 val_target_flip Leakage Test
    # ------------------------------------------------------------------
    temp_ctx = tempfile.TemporaryDirectory(prefix="s23-selftest-")
    hidden_sources: list[HiddenSource] = []
    try:
        work_root = Path(temp_ctx.name)
        run_out = out if out is not None else (work_root / "s23_out")
        (
            candidates,
            scores,
            extras,
            extra_col_names,
            hidden_sources,
            hidden_receipts,
            panel_receipts,
            folds,
        ) = make_fixture_dataset(work_root)
        layouts = {s: c.layout for s, c in candidates.items()}

        cfg = argparse.Namespace(
            top_k=32,
            d_model=48,
            heads=4,
            loops=3,
            blocks=1,
            edge_hidden=32,
            edge_val_dim=12,
            ple_top_k=16,
            ple_bins=12,
            no_item_emb=False,
            feat_dropout=0.10,
            dropout=0.15,
            weight_decay=0.02,
            lr=2e-3,
            epochs=3,
            patience=2,
            batch_feeds=16,
            ema_decay=EMA_DECAY_DEFAULT,
            latest_only=True,
            watch_fraction=0.20,
            anchor_exclude="",
            seeds=[101, 202],
            also_export_ex01=True,
            ex01_s23_weight=0.65,
            sanitize_mode="tier1_louz",
            add_donor_within_cat=True,
            learnable_anchor_scale=True,
            fullrefit_day2_weight=1.40,
            threads=threads,
            fixture=True,
            quiet=True,
        )

        report = run_pipeline(
            candidates,
            scores,
            extras,
            extra_col_names,
            hidden_sources,
            hidden_receipts,
            panel_receipts,
            cfg,
            run_out,
            folds,
            device,
            fixture=True,
        )

        # Verify canonical val_scores.npz, test_scores.npz, manifest, report, and EX01
        for split in ("val", "test"):
            _, vals = score_file(str(run_out / f"{split}_scores.npz"), split, layouts[split])
            require(vals.dtype == np.float32 and bool(np.isfinite(vals).all()), f"{split}_scores.npz invalid")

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
        req_slices = ("A", "A_disjoint", "Oracle_B", "H1", "H2", "short", "long", "unseen", "val_last_6h", "diff92")
        require(
            all(k in report["summary"]["S23"] for k in req_slices)
            and set(report["summary"]["per_loop_A_disjoint"]) == {"loop1", "loop2", "loop3"}
            and report["ex01_pl"] is not None
            and "fixed_blend_vs_Stage1" in report
            and len(report["behavioral_edge_map"]) == 6
            and all(v != "zeros_absent" for v in report["behavioral_edge_map"].values()),
            "s23_ranker_report.json missing required fields or behavioral auto-detection failed",
        )

        ex01_v3_check = verify_ex01_with_ultra_v3(run_out, layouts["test"], report["ex01_pl"])
        checks["ex01_ultra_v3_contract"] = ex01_v3_check
        checks["end_to_end_5fold_fixture"] = {
            "A_disjoint": report["summary"]["S23"]["A_disjoint"],
            "Oracle_B": report["summary"]["S23"]["Oracle_B"],
            "val_last_6h": report["summary"]["S23"]["val_last_6h"],
            "short": report["summary"]["S23"]["short"],
            "long": report["summary"]["S23"]["long"],
            "unseen": report["summary"]["S23"]["unseen"],
            "diff92": report["summary"]["S23"]["diff92"],
            "per_loop_A_disjoint": report["summary"]["per_loop_A_disjoint"],
            "behavioral_edge_map": report["behavioral_edge_map"],
            "hidden_sources_loaded": list(hidden_receipts.keys()),
            "passed": True,
        }

        # Exact 0.0 val_target_flip leakage checks!
        val_lo = layouts["val"]
        assert val_lo.y is not None
        orig_y = val_lo.y.copy()

        cfg_inv = argparse.Namespace(**vars(cfg))
        cfg_inv.seeds = [101]
        cfg_inv.epochs = 2
        cfg_inv.stock_select_top = stock_select_top
        cfg_inv.include_full_s13 = True
        cfg_inv.rich_competition = True
        stock = fixture_stock(candidates)
        verify_stock_projection(work_root / "stock_reader", candidates, stock)
        scoped_stock = stock_context(
            stock, candidates, scores, extras, cfg_inv, work_root, frozenset(),
            extra_col_names=extra_col_names, sanitize_mode="tier1_louz", add_donor_within_cat=True,
        )
        san_extras_inv, san_names_inv, _ = mutant_utils.sanitize_extras(
            extras, extra_col_names, candidates, mode="tier1_louz"
        )

        def _build_val_test(k=32):
            vd = build_topk_split_data(
                "val", candidates["val"], scores, san_extras_inv["val"], san_names_inv, hidden_sources,
                top_k=k, rich_competition=True, add_donor_within_cat=True,
            )
            td = build_topk_split_data(
                "test", candidates["test"], scores, san_extras_inv["test"], san_names_inv, hidden_sources,
                top_k=k, rich_competition=True, add_donor_within_cat=True,
            )
            return vd, td

        # (A) Held fold-0 Val label flip -> EXACT 0.0 diff on fold-0 OOF predictions (all loops) AND fold-0 Test predictions!
        vd0, td0 = _build_val_test()
        base_f0 = run_scope(vd0, td0, folds, frozenset((0,)), cfg_inv, device, stock=scoped_stock)

        val_lo.y[np.repeat(folds == 0, val_lo.length)] ^= 1
        try:
            vd1, td1 = _build_val_test()
            flip_f0 = run_scope(vd1, td1, folds, frozenset((0,)), cfg_inv, device, stock=scoped_stock)
        finally:
            val_lo.y[:] = orig_y

        held_oof_diffs = [
            float(np.max(np.abs(base_f0["held_loops"][r] - flip_f0["held_loops"][r]))) for r in range(cfg_inv.loops)
        ]
        held_test_diff = float(np.max(np.abs(base_f0["test_final"] - flip_f0["test_final"])))
        require(max(held_oof_diffs) == 0.0, f"fold-0 val_target_flip leaked into fold-0 OOF: {held_oof_diffs}")
        require(held_test_diff == 0.0, f"fold-0 val_target_flip leaked into fold-0 Test: {held_test_diff}")
        require(np.array_equal(base_f0["scaler_median"], flip_f0["scaler_median"]), "fold-0 flip changed scaler")
        require(np.array_equal(base_f0["ple_edges"], flip_f0["ple_edges"]), "fold-0 flip changed PLE edges")

        # (B) Watch Val label flip -> EXACT 0.0 diff on fit-only scalers, PLE edges, and epoch-1 training loss!
        _, watch_feeds, _, _ = s19g.fold_sets(val_lo, folds, frozenset((0,)), latest_only=True, watch_fraction=cfg_inv.watch_fraction)
        val_lo.y[s19g.feed_rows(val_lo, watch_feeds)] ^= 1
        try:
            vdw, tdw = _build_val_test()
            flip_w0 = run_scope(vdw, tdw, folds, frozenset((0,)), cfg_inv, device, stock=scoped_stock)
        finally:
            val_lo.y[:] = orig_y
        require(np.array_equal(base_f0["scaler_median"], flip_w0["scaler_median"]), "watch flip changed scaler")
        require(np.array_equal(base_f0["ple_edges"], flip_w0["ple_edges"]), "watch flip changed PLE edges")
        require(
            base_f0["record"]["seeds"][0]["epoch1_train_loss"] == flip_w0["record"]["seeds"][0]["epoch1_train_loss"],
            "watch flip changed epoch-1 fit loss",
        )

        # (C) EX01 folds {0, 1} Val label flip -> EXACT 0.0 diff on EX01 Test predictions!
        vde0, tde0 = _build_val_test()
        base_ex01 = run_scope(vde0, tde0, folds, EX01, cfg_inv, device, stock=scoped_stock)
        val_lo.y[np.repeat(np.isin(folds, [0, 1]), val_lo.length)] ^= 1
        try:
            vde1, tde1 = _build_val_test()
            flip_ex01 = run_scope(vde1, tde1, folds, EX01, cfg_inv, device, stock=scoped_stock)
        finally:
            val_lo.y[:] = orig_y
        ex01_test_diff = float(np.max(np.abs(base_ex01["test_final"] - flip_ex01["test_final"])))
        require(ex01_test_diff == 0.0, f"EX01 folds 0-1 val_target_flip leaked into Test PL: {ex01_test_diff}")
        chosen = base_f0["record"]["stock_columns"]
        require(chosen == flip_f0["record"]["stock_columns"] == flip_w0["record"]["stock_columns"] and
                base_ex01["record"]["stock_columns"] == flip_ex01["record"]["stock_columns"],
                "held/watch labels altered stock selection")
        expected_width = min(len(stock[1]), max(len(stock[2]), stock_select_top or len(stock[1])))
        require(len(chosen) == expected_width and set(stock[2]) <= set(chosen), "stock budget/compact roster changed")
        # Compare with S21's actual scope preparation, including its feature order and selector seed.
        import s21_titan_allsight as s21

        reference, _ = s19g.assemble(
            candidates, scores, extras, stock, work_root, val_cap=0, pl_cap=0,
            anchor_exclude=frozenset(), rich_competition=True,
            extra_col_names=extra_col_names, sanitize_mode="tier1_louz", add_donor_within_cat=True,
        )
        n_feeds, n_rows = len(val_lo.left), len(val_lo.feed)
        s21_prep = s21.prepare_scope_fit_artifacts(
            reference["val"], reference["test"], candidates["val"],
            (np.zeros((n_feeds, 128), np.int8), np.zeros(n_feeds, bool)), np.empty((n_rows, 0), np.float16),
            np.zeros((n_rows, 1), np.float32), folds, frozenset((0,)), cfg_inv, max(1, min(4, cfg_inv.threads)),
        )
        ref_indices = s21_prep["val_scope"].x.columns
        require(chosen == [stock[1][i] for i in ref_indices], "S23 selected different columns than S21 on the same fit rows")
        col_ids = [stock[1].index(n) for n in chosen]
        for split, compact in (("val", vd0), ("test", td0)):
            scoped_nodes = scoped_stock.attach(split, compact, col_ids)
            sample = np.arange(0, len(compact.tk_orig_row), 3)
            src = stock[0][split][np.ix_(compact.tk_orig_row[sample], col_ids)]
            require(np.array_equal(scoped_nodes.x_raw[sample][:, -len(chosen):], src, equal_nan=True),
                    "scope stock rows lost the full-feed/Top-K correspondence")
            rich = s19g.dynamic_rich_competition(candidates[split], compact.anchor_full)
            require(np.array_equal(compact.x_raw[:, -len(s19g.RICH_COMP):], rich[compact.tk_orig_row]),
                    "rich competition differs from S21")
        checks["stock_selection"] = dict(available=len(stock[1]), selected=len(chosen), required=len(stock[2]),
                                         fit_only=True, canonical_topk_rows=True, rich_features=len(s19g.RICH_COMP),
                                         held_watch_ex01_selection_unchanged=True, matches_s21_selector=True)

        checks["val_target_flip_leakage"] = {
            "fold0_flip_oof_max_abs_diff_all_loops": held_oof_diffs,
            "fold0_flip_test_max_abs_diff": held_test_diff,
            "watch_flip_fit_scaler_ple_ep1_identical": True,
            "ex01_folds01_flip_test_max_abs_diff": ex01_test_diff,
            "passed": True,
        }

        # ------------------------------------------------------------------
        # Check 5: --init-body-ckpt, --body-lr-mult, --top-k 40, --listnet-idcg-weight & provenance gates
        # ------------------------------------------------------------------
        body_check_top_k = int(top_k_override) if top_k_override is not None else 40
        if init_body_ckpt is not None:
            loaded_body = load_s23_body_checkpoint(Path(init_body_ckpt), fixture=True)
            ckpt_arch = loaded_body.get("arch", {})
            b_dmodel = int(ckpt_arch.get("d_model", 48))
            b_heads = int(ckpt_arch.get("heads", 4))
            b_loops = int(ckpt_arch.get("loops", 3))
            b_blocks = int(ckpt_arch.get("blocks", 1))
            b_ehid = int(ckpt_arch.get("edge_hidden", 32))
            b_eval = int(ckpt_arch.get("edge_val_dim", b_dmodel // b_heads))
            if top_k_override is None and "top_k" in ckpt_arch:
                body_check_top_k = int(ckpt_arch["top_k"])
            body_ckpt_path = Path(init_body_ckpt)
        else:
            b_dmodel, b_heads, b_loops, b_blocks, b_ehid, b_eval = 48, 4, 3, 1, 32, 12
            src_m = S23TopKPairwiseReranker(
                tab_dim=20,
                ple_edges=torch.linspace(-1.0, 1.0, 9).unsqueeze(0).repeat(4, 1),
                top_k=body_check_top_k,
                use_item_emb=True,
                hidden_dim=0,
                d_model=b_dmodel,
                n_heads=b_heads,
                n_blocks=b_blocks,
                n_loops=b_loops,
                edge_hidden=b_ehid,
                d_edge_v=b_eval,
            )
            synth_body_sd = {k: v.detach().cpu().clone() for k, v in src_m.state_dict().items() if is_shared_body_key(k)}
            body_ckpt_path = work_root / "synth_s23_w2h_body.pt"
            torch.save(
                {
                    "schema_version": 1,
                    "kind": "s23_w2h_pretrained_body",
                    "arch": {
                        "d_model": b_dmodel,
                        "heads": b_heads,
                        "blocks": b_blocks,
                        "loops": b_loops,
                        "top_k": body_check_top_k,
                        "edge_channels": NUM_EDGE_CHANNELS,
                        "edge_hidden": b_ehid,
                        "edge_val_dim": b_eval,
                        "use_item_emb": True,
                    },
                    "provenance": {
                        "status": "COMPLETE",
                        "training_updates_on_val": 0,
                        "val_labels_read": False,
                        "test_labels_read": False,
                        "u_vt_excluded": True,
                        "u_vt_overlap_in_pretrain": 0,
                        "stage1_model_scores_used": False,
                        "external_teacher": False,
                        "w2h_feeds_used": 64,
                        "fixture": True,
                    },
                    "body_state_dict": synth_body_sd,
                },
                body_ckpt_path,
            )
            loaded_body = load_s23_body_checkpoint(body_ckpt_path, fixture=True)

        # Negative provenance test: tainted training_updates_on_val=1 or val_labels_read=True MUST raise ValueError!
        bad_ckpt_path = work_root / "bad_s23_body.pt"
        bad_payload = torch.load(body_ckpt_path, weights_only=True, map_location="cpu")
        bad_payload["provenance"]["training_updates_on_val"] = 1
        torch.save(bad_payload, bad_ckpt_path)
        rejected_val_upd = False
        try:
            load_s23_body_checkpoint(bad_ckpt_path, fixture=True)
        except ValueError:
            rejected_val_upd = True
        require(rejected_val_upd, "load_s23_body_checkpoint accepted training_updates_on_val=1")

        bad_payload["provenance"]["training_updates_on_val"] = 0
        bad_payload["provenance"]["val_labels_read"] = True
        torch.save(bad_payload, bad_ckpt_path)
        rejected_val_read = False
        try:
            load_s23_body_checkpoint(bad_ckpt_path, fixture=True)
        except ValueError:
            rejected_val_read = True
        require(rejected_val_read, "load_s23_body_checkpoint accepted val_labels_read=True")

        # Exact pre-step-1 tensor equality & Val-only non-overwrite check + differential LR check
        torch.manual_seed(23555)
        dst_m = S23TopKPairwiseReranker(
            tab_dim=36,
            ple_edges=ple_edges_synth,
            top_k=body_check_top_k,
            use_item_emb=True,
            hidden_dim=32,
            d_model=b_dmodel,
            n_heads=b_heads,
            n_blocks=b_blocks,
            n_loops=b_loops,
            edge_hidden=b_ehid,
            d_edge_v=b_eval,
        ).to(device)
        val_only_before = {k: v.detach().clone() for k, v in dst_m.state_dict().items() if is_val_only_key(k)}
        loaded_keys, transfer_info = apply_pretrained_body(dst_m, loaded_body)
        require(transfer_info["n_loaded"] > 0, "apply_pretrained_body loaded 0 keys")
        dst_sd = dst_m.state_dict()
        for k in loaded_keys:
            src_t = loaded_body["body_state_dict"][k].to(dtype=dst_sd[k].dtype).cpu()
            dst_cpu = dst_sd[k].cpu()
            if k == "edge_encoder.mlp.0.weight" and src_t.shape[1] == 22 and dst_cpu.shape[1] == 23:
                require(
                    torch.equal(dst_cpu[:, :22], src_t) and bool((dst_cpu[:, 22:] == 0).all()),
                    f"adapted 22->23 tensor mismatch before step 1 for key {k}",
                )
            else:
                require(
                    torch.equal(dst_cpu, src_t),
                    f"transferred tensor mismatch before step 1 for key {k}",
                )
        for k, before_t in val_only_before.items():
            require(torch.equal(dst_sd[k], before_t), f"Val-only key {k} was overwritten by body ckpt")

        pgs = make_param_groups(dst_m, 0.02, base_lr=1e-3, body_keys=loaded_keys, body_lr_mult=body_lr_mult)
        body_pgs = [g for g in pgs if str(g.get("group_role", "")).startswith("body_")]
        fresh_pgs = [g for g in pgs if str(g.get("group_role", "")).startswith("fresh_")]
        require(len(body_pgs) >= 1 and len(fresh_pgs) >= 1, "differential LR param groups missing body or fresh group")
        require(
            all(abs(g["lr"] - 1e-3 * body_lr_mult) < 1e-12 for g in body_pgs)
            and all(abs(g["lr"] - 1e-3) < 1e-12 for g in fresh_pgs),
            "differential LR multipliers incorrect",
        )

        # Full 5-fold pipeline with --init-body-ckpt + --top-k 40 + --listnet-idcg-weight + val_target_flip=0.0
        cfg_body = argparse.Namespace(**vars(cfg))
        cfg_body.top_k = body_check_top_k
        cfg_body.d_model = b_dmodel
        cfg_body.heads = b_heads
        cfg_body.loops = b_loops
        cfg_body.blocks = b_blocks
        cfg_body.edge_hidden = b_ehid
        cfg_body.edge_val_dim = b_eval
        cfg_body.epochs = 2
        cfg_body.seeds = [101]
        cfg_body.also_export_ex01 = True
        cfg_body.stock_select_top = stock_select_top
        cfg_body.include_full_s13 = True
        cfg_body.rich_competition = True
        cfg_body.init_body_ckpt = body_ckpt_path
        cfg_body.body_lr_mult = float(body_lr_mult)
        cfg_body.listnet_idcg_weight = True if (init_body_ckpt is None or listnet_idcg_weight) else False

        body_out = work_root / "s23_body_out"
        body_rep = run_pipeline(
            candidates,
            scores,
            extras,
            extra_col_names,
            hidden_sources,
            hidden_receipts,
            panel_receipts,
            cfg_body,
            body_out,
            folds,
            device,
            fixture=True,
            stock=stock,
        )
        require(
            body_rep.get("init_body_ckpt") is not None
            and body_rep["top_k"] == body_check_top_k
            and body_rep["summary"]["S23"]["A_disjoint"] is not None,
            "S23 --init-body-ckpt 5-fold run missing report metadata",
        )

        # Exact val_target_flip = 0.0 WITH --init-body-ckpt & --top-k 40 & --listnet-idcg-weight!
        records = [*body_rep["folds"], body_rep["ex01_scope"]]
        require(len(records)==6 and all(len(f["stock_columns"])==expected_width for f in records),
                "body-initialized five-fold/EX01 export missed stock columns")
        vd_b0, td_b0 = _build_val_test(body_check_top_k)
        b_f0 = run_scope(vd_b0, td_b0, folds, frozenset((0,)), cfg_body, device, body_ckpt=loaded_body, stock=scoped_stock)
        val_lo.y[np.repeat(folds == 0, val_lo.length)] ^= 1
        try:
            vd_b1, td_b1 = _build_val_test(body_check_top_k)
            b_f1 = run_scope(vd_b1, td_b1, folds, frozenset((0,)), cfg_body, device, body_ckpt=loaded_body, stock=scoped_stock)
        finally:
            val_lo.y[:] = orig_y
        b_oof_diff = max(float(np.max(np.abs(b_f0["held_loops"][r] - b_f1["held_loops"][r]))) for r in range(b_loops))
        b_test_diff = float(np.max(np.abs(b_f0["test_final"] - b_f1["test_final"])))
        require(b_oof_diff == 0.0 and b_test_diff == 0.0, f"body-init val_target_flip leaked: oof={b_oof_diff} test={b_test_diff}")

        checks["init_body_ckpt_and_topk40_idcg"] = {
            "top_k": body_check_top_k,
            "stock_selected": expected_width,
            "stock_scopes": [f["excluded"] for f in records],
            "body_sha256": loaded_body["sha256"],
            "listnet_idcg_weight": bool(cfg_body.listnet_idcg_weight),
            "body_lr_mult": float(body_lr_mult),
            "n_loaded": transfer_info["n_loaded"],
            "loaded_params": transfer_info["loaded_params"],
            "loaded_groups": transfer_info["loaded_groups"],
            "exact_pre_step1_tensor_equality": True,
            "val_only_layers_untouched": True,
            "rejected_tainted_provenance": True,
            "fold0_flip_oof_max_abs_diff": b_oof_diff,
            "fold0_flip_test_max_abs_diff": b_test_diff,
            "A_disjoint_5fold": body_rep["summary"]["S23"]["A_disjoint"],
            "passed": True,
        }
    finally:
        close_hidden_sources(hidden_sources)
        gc.collect()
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
        "edge_channels": NUM_EDGE_CHANNELS,
        "peak_rss_mb": rss_mb,
        "seconds": round(time.monotonic() - t0, 2),
        "checks": checks,
    }
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        json_out(out / "s23_self_test_report.json", result)
    print("S23_SELF_TEST_PASS", json.dumps(result, indent=2), flush=True)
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

    return {"competition_root": comp, "pack_vt": pack, "novelty": novelty}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    # Inputs & outputs (matching s20 / s21 CLI conventions)
    p.add_argument("--inputs", type=Path, default=None, help="Root directory to auto-resolve raw/pack-vt/novelty")
    p.add_argument("--competition-root", type=Path, default=None)
    p.add_argument("--pack-vt", type=Path, default=None)
    p.add_argument("--novelty", type=Path, default=None)
    p.add_argument("--out", "--output-dir", dest="out", type=Path, default=None, help="Output directory")
    p.add_argument(
        "--stage1-forecasts", "--score-dir", dest="score_dirs", action="extend", nargs="+", default=[],
        help="Clean Stage-1 donor NAME=DIR (ZERO Val-trained Stage-2 models!)",
    )
    p.add_argument(
        "--extra-panels", "--extra-panel", dest="extra_panels", action="extend", nargs="+", default=[],
        help="Verified label-free extra panels [NAME=]PATH[#col1,col2,...]",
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
    p.add_argument(
        "--hidden-dir", dest="hidden_dirs", action="extend", nargs="+", default=[],
        help="Optional hidden dir(s) [NAME=]DIR containing val_hidden.npy/test_hidden.npy or *_hidden.npz",
    )
    p.add_argument(
        "--hidden-npz", dest="hidden_npzs", action="extend", nargs="+", default=[],
        help="Optional exported hidden NPZ NAME=PATH (s21_export_hidden.py format)",
    )
    p.add_argument("--probability-inputs", nargs="+", default=[])
    p.add_argument("--anchor-exclude", type=str, default="", help="Comma-separated donor names excluded from anchor mean")
    p.add_argument("--s18-stock-root", type=Path, help="Root of the pinned S13/S14/S14b and addon panels")
    p.add_argument("--s18-source", type=Path, help="Sealed S18 source containing the feature roster")
    p.add_argument("--include-full-s13", action="store_true", help="Enable the expanded clean S13 roster as in S21")
    p.add_argument("--stock-select-top", type=int, default=None,
                   help="Enable stock inputs and select on each inner fit (350 if stock requested, 0 for all)")
    p.add_argument("--rich-competition", action="store_true", help="Add S21's eight full-feed competition channels")
    p.add_argument("--donor-conf-feats", action="store_true", help="Compute Stage-1 confidence across full feeds before retaining Top-K")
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

    # Architecture & PLE hyperparameters
    p.add_argument("--top-k", type=int, default=32, help="Top-K Stage-1 candidates per feed for dense pairwise attention")
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--heads", type=int, default=6, help="Attention heads (0=auto)")
    p.add_argument("--loops", type=int, default=3, help="Recurrent depth loops L (shared block weights)")
    p.add_argument("--blocks", type=int, default=1, help="Unique pairwise transformer blocks shared across loops")
    p.add_argument("--edge-hidden", type=int, default=64, help="Hidden width of 23-channel pairwise edge MLP")
    p.add_argument("--edge-val-dim", type=int, default=0, help="Edge value context dim D_e (0=head_dim)")
    p.add_argument("--ple-top-k", type=int, default=48, help="Fit-only continuous behavioral channels for PLE (0=off)")
    p.add_argument("--ple-bins", type=int, default=16, help="Quantile bins per PLE channel")
    p.add_argument("--no-item-emb", action="store_true", help="Disable 128d unit-normalized item_emb node branch")
    p.add_argument("--feat-dropout", type=float, default=0.15)
    p.add_argument("--dropout", type=float, default=0.22)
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

    # Optimization & CV options
    p.add_argument("--seeds", type=str, default="101,202,303", help="Comma-separated random seeds")
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--weight-decay", type=float, default=0.03)
    p.add_argument("--epochs", type=int, default=28)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--batch-feeds", type=int, default=64)
    p.add_argument("--ema-decay", type=float, default=EMA_DECAY_DEFAULT)
    p.add_argument("--latest-only", action="store_true", help="Fit and watch strictly on each user's latest Val feed")
    p.add_argument("--watch-fraction", type=float, default=0.20, help="User-disjoint watch fraction for ES")
    p.add_argument(
        "--listnet-idcg-weight",
        action="store_true",
        help="Weight each feed's ListNet KL by K/IDCG(K) for Bayes-optimal Expected-NDCG E[Y_i/IDCG(K)|X]",
    )
    p.add_argument(
        "--init-body-ckpt",
        "--init-s23-body",
        dest="init_body_ckpt",
        type=Path,
        default=None,
        help="Optional zero-leak W2H-pretrained S23 shared backbone checkpoint (s23_w2h_body.pt)",
    )
    p.add_argument(
        "--body-lr-mult",
        type=float,
        default=0.3,
        help="LR multiplier for pretrained shared backbone weights when --init-body-ckpt is supplied (default 0.3)",
    )

    # Optional Oracle-B clean EX01 export
    p.add_argument(
        "--also-export-ex01",
        action="store_true",
        help="Train isolated EX01={0,1} scope strictly on folds [2,3,4] and export test_pl_v4_s23_ex01.npy + _meta.json",
    )
    p.add_argument("--ex01-s23-weight", type=float, default=0.65, help="Blend weight of S23 vs Stage1 in EX01 PL")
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

    # Runtime & verification
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--quiet", action="store_true")
    return p


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    use_stock = (args.s18_stock_root is not None or args.s18_source is not None
                 or args.stock_select_top is not None or args.include_full_s13)
    if args.stock_select_top is None:
        args.stock_select_top = 350 if use_stock else 0
    require(args.stock_select_top >= 0, "--stock-select-top must be nonnegative")

    if args.self_test:
        run_self_test(
            args.out,
            threads=args.threads,
            init_body_ckpt=args.init_body_ckpt,
            top_k_override=(int(args.top_k) if args.top_k != 32 else None),
            listnet_idcg_weight=bool(args.listnet_idcg_weight),
            body_lr_mult=float(args.body_lr_mult),
            stock_select_top=args.stock_select_top if use_stock else 350,
        )
        return

    args.seeds = [int(x.strip()) for x in str(args.seeds).split(",") if x.strip()]
    require(len(args.seeds) >= 1 and len(set(args.seeds)) == len(args.seeds), "--seeds must be distinct integers")
    require(
        args.top_k >= 2 and args.d_model >= 16 and args.loops >= 1 and args.blocks >= 1
        and args.edge_hidden >= 8 and args.edge_val_dim >= 0 and args.ple_top_k >= 0 and args.ple_bins >= 2,
        "invalid model or Top-K dimensions",
    )
    require(
        0.0 <= args.feat_dropout < 1.0 and 0.0 <= args.dropout < 1.0 and args.weight_decay >= 0.0
        and args.lr > 0.0 and args.epochs >= 1 and args.patience >= 1 and args.batch_feeds >= 1
        and 0.05 <= args.watch_fraction <= 0.40 and 0.0 <= args.body_lr_mult <= 2.0,
        "invalid training hyperparameters",
    )

    device = resolve_device(args.device)
    if device.type == "cpu":
        configure_cpu_limits(args.threads)

    if args.fixture:
        require(args.out is not None, "--fixture requires --out PATH")
        with tempfile.TemporaryDirectory(
            prefix="s23-fixture-", dir=args.out.parent if args.out.parent.exists() else None
        ) as tmp:
            root = Path(tmp)
            if args.epochs == 28:
                args.epochs = 4
            if args.d_model == 192:
                args.d_model = 48
                args.heads = 4
            (
                candidates,
                scores,
                extras,
                extra_col_names,
                hidden_sources,
                hidden_receipts,
                panel_receipts,
                folds,
            ) = make_fixture_dataset(root)
            if getattr(args, "extra_panel_npzs", None):
                extras, panel_receipts, extra_col_names = mutant_utils.load_extra_panel_npzs(
                    args.extra_panel_npzs,
                    {s: c.layout for s, c in candidates.items()},
                    existing_extras=extras,
                    existing_col_names=extra_col_names,
                    existing_receipts=panel_receipts,
                    drop_cols=getattr(args, "drop_extra_cols", None),
                )
            try:
                run_pipeline(
                    candidates,
                    scores,
                    extras,
                    extra_col_names,
                    hidden_sources,
                    hidden_receipts,
                    panel_receipts,
                    args,
                    args.out,
                    folds,
                    device,
                    fixture=True,
                    stock=fixture_stock(candidates) if use_stock else None,
                )
            finally:
                close_hidden_sources(hidden_sources)
                gc.collect()
        return

    require(args.out is not None, "supply --out (or --output-dir)")
    paths = resolve_input_paths(args)
    raw = paths["competition_root"]
    pack_vt = paths["pack_vt"]
    novelty = paths["novelty"]

    require(
        raw is not None and pack_vt is not None and novelty is not None,
        f"missing required input paths (competition_root={raw}, pack_vt={pack_vt}, novelty={novelty})",
    )
    require(sha(novelty) == NOVEL_SHA, "novelty panel does not match the frozen 512-Train snapshot")
    require(len(args.score_dirs) >= 1, "supply at least one clean Stage-1 donor via --stage1-forecasts NAME=DIR")

    layouts = {s: read_layout(raw, s) for s in CANON}
    folds = official_folds(layouts["val"])
    scores = s19g.stage1_inputs(args.score_dirs, layouts, args.probability_inputs)
    s19g.parse_anchor_exclude(args.anchor_exclude, scores)
    candidates = {s: s19l.read_candidates(raw, pack_vt, novelty, s, lo) for s, lo in layouts.items()}
    extras, panel_receipts, extra_col_names = load_extra_panels_with_names(
        args.extra_panels,
        args.lou_hist_panel,
        layouts,
        extra_panel_npzs=args.extra_panel_npzs,
        drop_extra_cols=args.drop_extra_cols,
    )
    hidden_sources, hidden_receipts = load_hidden_sources(
        args.hidden_dirs, args.hidden_npzs, layouts, fixture=False
    )

    try:
        args.out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="s23-stock-", dir=args.out) as scratch:
            stock = None
            try:
                if use_stock:
                    from s21_titan_allsight import resolve_input_paths as s21_paths

                    stock_paths = s21_paths(argparse.Namespace(**vars(args), no_stock=False))
                    root, src = stock_paths["s18_stock_root"], stock_paths["s18_source"]
                    require(root and root.is_dir() and src and src.is_file(),
                            "stock requested: supply --s18-stock-root and --s18-source or stage the S21 layout")
                    stock = s19g.project_stock(root, src, layouts, Path(scratch), max_wide=0, max_val=0,
                                               include_full_s13=args.include_full_s13)
                    panel_receipts["s18_stock"] = dict(pins=s19g.S18_PINS, source_sha256=sha(src), stock_columns=stock[1])
                run_pipeline(candidates, scores, extras, extra_col_names, hidden_sources, hidden_receipts,
                             panel_receipts, args, args.out, folds, device, fixture=False, stock=stock)
            finally:
                if stock is not None:
                    for array in stock[0].values():
                        if isinstance(array, np.memmap):
                            array._mmap.close()
    finally:
        close_hidden_sources(hidden_sources)
        gc.collect()


if __name__ == "__main__":
    main()
