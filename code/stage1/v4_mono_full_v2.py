"""V4 Full-Scale FlashAttention-2 Decoupled All-In-One Mono-Transformer v2 (3.15M Feeds / A100 D=512 Ready).

Clean successor to work/diag21/v4_mono_full.py preserving 100% state-dict & bit-exact parity when
new opt-in flags are OFF, while adding three high-leverage Stage-1 capabilities:

  1. Self-Supervised Test-Window Adaptation (--gen-vt-interleave-every, --gen-vt-post-steps):
     - Uses ONLY Val (14,423 feeds) + Test (28,595 feeds) = 43,018 fresh histories (~4M transitions):
       history__item_id, history__category_id, history__event_type, history__event_source,
       user_embedding, and 128d item_embeddings (plus optional Cold-CF v2 on history items).
     - STRICTLY ZERO LABELS READ: never accesses val["c_y"] or any candidate fields during VT GEN.
     - Interleaved mode (--gen-vt-interleave-every K): runs 1 Val+Test history GEN batch every K
       Train steps, accumulating its gradient directly onto the shared history backbone.
     - Post-epoch mode (--gen-vt-post-steps N, --gen-vt-lr): runs N gentle cosine steps of pure
       Val+Test history GEN + frozen-parent Self-KD on Train W2H feeds to keep candidate heads
       calibrated while history representations adapt to the fresh Test item manifold.
     - Records training_updates_on_val=0, val_labels_used_in_pipeline=0, unsupervised_gen_vt_steps=N,
       and s18_final_blender.seal_constant-compliant stage ("ep0"/"ep1"/"ep2"/"active").

  2. 3-Bucket Tail-Truncation ContextAwarePosBiasHead (--tail-pos-bias, opt-in, default False):
     - Adds a clean zero-init 18-entry embedding tail_bucket_emb(len_bucket * 6 + min(max_pos - pos, 5))
       for short (<40), mid (40..99), and long (>=100) feeds, zero-centered per feed together with
       pos_bias, regularized by pos_l2, and 100% discarded at Val/Test & Train-teacher inference.
     - OFF by default so existing v4_mono_full.py checkpoints load bit-for-bit unchanged.

  3. Fast Dynamic Physics-Aware Train Teacher Exporter (--export-train-teacher PATH):
     - Streams all non-Val-overlap Train feeds in eval mode (pos_bias strictly blocked, BF16 FA-2,
       default batch 128) and writes canonical float16 per-feed z-scored kd_scores.npy aligned 1:1
       with avito-pack2-r0..r9 / kd_g4_gen_1411.npy (246,745,836 rows; zero-filled for any
       excluded Val-overlap feeds) + sibling _meta.json (SHA-256, finiteness, coverage stats).
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
from dataclasses import asdict, dataclass
import gc
import glob as py_glob
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import queue
import random
import re
import sys
import tempfile
import threading
import time
import warnings
import zipfile

# Respect gentle local CPU limits before importing numpy / polars / torch / numba.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMBA_NUM_THREADS", "2")
os.environ.setdefault("POLARS_MAX_THREADS", "4")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

try:
    import numba as nb
except ImportError:  # pragma: no cover - fallback when numba is unavailable
    nb = None

warnings.filterwarnings("ignore", message="The PyTorch API of nested tensors is in prototype stage")


# ---------------------------------------------------------------------------
# Constants & Canonical Contract Pins
# ---------------------------------------------------------------------------

CANON = {
    "val": (1_389_971, "58b9e6c570b384c4396c9c5ba4dec5f7e878ddce3b01e84980c60f199bf5ed21"),
    "test": (2_904_806, "2b53b31ac75183d65f5020626f6edbd0fe17506b20d6c8a20bdf3e20fe966ff1"),
}
FOLD_SHA = "2d0bba8eb89d6b18dbb46797f6b63bb778bcc5d29f46b012cda989a11cf11c26"
G4_SHA = "83537389a2d048ba8138b6d3baf6a69011d6a2562e2713d871ad03be288fc0d7"
COLD_CF_V2_SHA = "a8345755077f2319e342525977b86745f868f6007565227fc2b5374005307e4a"
NOVEL_SHA = "80be64ae1c87f82c9baa668cb8901e05c163dca62a7880be1183ec66c1c978bc"

TRAIN_FEEDS_FULL = 3_151_208
TRAIN_ROWS_FULL = 246_745_836
CF_V2_WIDTH = 512
CF_DIM = 64
PACK2_XK = 32
N_CATS = 64
N_TYPES = 16
N_SRCS = 32
POS_VOCAB = 302  # 0..299 exact, 300 = >=300, 301 = missing/padded
GEN_CTX_CLICK = (1, 1)  # (event_type=1, event_source=1) = feed click
LAST_6H_SEC = 6 * 3600
BLEND_WEIGHTS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0)
BOOT_SEED = 401202
PILOT_SEED_DEFAULT = 221202
PHYS_FIT_SAMPLE_ROWS = 2_000_000
PHYS_COPY_CHUNK_ROWS = 2_000_000
PHYS_CACHE_VERSION = "v4_phys_cache_v1"
FP16_SAFE_CLIP = 60000.0
HIDDEN_PCA_CHUNK_ROWS = 65536
HIDDEN_PCA_DEFAULT_SEED = 21001
SHARD_RE = re.compile(r"_s(\d+)of(\d+)\.npz$")


# ---------------------------------------------------------------------------
# Basic Utilities & Integrity Helpers
# ---------------------------------------------------------------------------


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def log(*args) -> None:
    print(f"[{time.strftime('%H:%M:%S')}]", *args, flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
    return h.hexdigest()


def key_sha(feed: np.ndarray, item: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(feed, dtype="<i4").tobytes())
    h.update(np.asarray(item, dtype="<i4").tobytes())
    return h.hexdigest()


def json_out(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".pending")
    tmp.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def close_memmap_safe(arr: object) -> None:
    """Release an open numpy memmap file handle cleanly (required on Windows before cleanup)."""
    if isinstance(arr, np.memmap):
        mm = getattr(arr, "_mmap", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass


def peak_rss_mb() -> float | None:
    try:
        import psutil
        mi = psutil.Process(os.getpid()).memory_info()
        high = max(mi.rss, getattr(mi, "peak_wset", mi.rss))
        if sys.platform == "linux":
            with Path("/proc/self/status").open(encoding="utf-8") as f:
                for ln in f:
                    if ln.startswith("VmHWM:"):
                        high = max(high, int(ln.split()[1]) * 1024)
                        break
        return round(high / 1e6, 2)
    except Exception:
        return None


def configure_cpu_limits(threads: int) -> None:
    t = max(1, min(8, int(threads)))
    torch.set_num_threads(t)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if nb is not None:
        try:
            nb.set_num_threads(min(t, int(nb.config.NUMBA_NUM_THREADS)))
        except Exception:
            pass


def resolve_device(spec: str) -> torch.device:
    if spec == "cpu":
        return torch.device("cpu")
    if spec == "cuda":
        require(torch.cuda.is_available(), "--device cuda requested but CUDA is unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Metrics, Folds & Canonical NPZ Export (Self-Contained, Bit-Exact Parity)
# ---------------------------------------------------------------------------


def feed_z(values: np.ndarray, start: np.ndarray, length: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(x)
    n = np.maximum(np.add.reduceat(valid.astype(np.int32), start), 1)
    mu = np.add.reduceat(np.where(valid, x, 0.0), start) / n
    diff = np.where(valid, x - np.repeat(mu, length), 0.0)
    sd = np.sqrt(np.add.reduceat(diff * diff, start) / n)
    return (diff / np.repeat(np.maximum(sd, 1e-6), length)).astype(np.float32)


def ranks(scores: np.ndarray, start: np.ndarray, length: np.ndarray) -> np.ndarray:
    group = np.repeat(np.arange(len(start), dtype=np.int32), length)
    pos = np.arange(len(scores), dtype=np.int32) - np.repeat(start, length)
    order = np.lexsort((-np.asarray(scores), group))
    result = np.empty(len(scores), dtype=np.uint16)
    result[order] = pos
    return result


def compute_ndcg_per_feed(scores: np.ndarray, y: np.ndarray, start: np.ndarray, length: np.ndarray) -> np.ndarray:
    rank = ranks(scores, start, length)
    positives = np.add.reduceat(y, start, dtype=np.int32)
    ideal = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(2, int(length.max()) + 2)))]
    ndcg = np.add.reduceat(y / np.log2(rank.astype(np.float64) + 2.0), start)
    return np.divide(ndcg, ideal[positives], out=np.full(len(start), np.nan), where=positives > 0)


def official_folds(users: np.ndarray, *, fixture: bool = False) -> np.ndarray:
    uid = np.asarray(users, dtype=np.uint64)
    folds = (((uid * np.uint64(11400714819323198485)) >> np.uint64(40)) % np.uint64(5)).astype("<i4")
    if not fixture:
        require(hashlib.sha256(folds.tobytes()).hexdigest() == FOLD_SHA, "official Val fold SHA differs")
    return folds


def feed_offsets_from_ids(feed_id: np.ndarray) -> np.ndarray:
    if len(feed_id) == 0:
        return np.zeros(1, dtype=np.int64)
    return np.r_[0, np.flatnonzero(feed_id[1:] != feed_id[:-1]) + 1, len(feed_id)]


def save_canonical_scores(out_dir: Path, filename: str, feed_id: np.ndarray, item_id: np.ndarray, scores: np.ndarray) -> dict:
    feed_i32 = np.asarray(feed_id, dtype=np.int32)
    item_i32 = np.asarray(item_id, dtype=np.int32)
    score_f32 = np.asarray(scores, dtype=np.float32)
    require(
        feed_i32.ndim == item_i32.ndim == score_f32.ndim == 1
        and len(feed_i32) == len(item_i32) == len(score_f32)
        and bool(np.isfinite(score_f32).all())
        and not bool(np.any((feed_i32[1:] < feed_i32[:-1]) | ((feed_i32[1:] == feed_i32[:-1]) & (item_i32[1:] <= item_i32[:-1])))),
        f"{filename}: scores invalid or keys not strictly sorted",
    )
    path = out_dir / filename
    tmp = path.with_suffix(".pending")
    with tmp.open("wb") as f:
        np.savez(f, feed_id=feed_i32, item_id=item_i32, scores=score_f32)
    tmp.replace(path)
    return {
        "file": path.name,
        "sha256": sha256_file(path),
        "rows": int(len(score_f32)),
        "keys_sha256": key_sha(feed_i32, item_i32),
    }


def evaluate_val_slices(
    pred_map: dict[str, np.ndarray],
    val_y: np.ndarray,
    left: np.ndarray,
    length: np.ndarray,
    users: np.ndarray,
    ts: np.ndarray,
    hist_len: np.ndarray,
    test_users: np.ndarray,
    unseen_row_mask: np.ndarray,
    folds: np.ndarray,
    *,
    baselines: list[str] | None = None,
    fixture: bool = False,
) -> tuple[dict[str, dict], dict[str, np.ndarray]]:
    order = np.lexsort((np.arange(len(users)), ts, users))
    latest = np.zeros(len(users), dtype=bool)
    latest[order[np.r_[users[order][1:] != users[order][:-1], True]]] = True
    held = latest & (users > 0) & ~np.isin(users, test_users)
    if not fixture:
        require(int(latest.sum()) == 13_741 and int(held.sum()) == 13_648, "Val A / A_disjoint cohort changed")
    diff92 = latest & (users > 0) & np.isin(users, test_users)
    ranked = np.flatnonzero(held)
    ranked = ranked[np.argsort(ts[ranked], kind="stable")]
    h1_idx, h2_idx = np.array_split(ranked, 2)
    h1_mask = np.zeros(len(users), dtype=bool)
    h2_mask = np.zeros(len(users), dtype=bool)
    h1_mask[h1_idx] = True
    h2_mask[h2_idx] = True
    max_ts = int(ts.max()) if len(ts) else 0
    last_6h = held & (ts >= max_ts - LAST_6H_SEC)
    unseen_clicked = held & (np.add.reduceat((val_y > 0) & unseen_row_mask, left) > 0)

    masks = {
        "A": latest,
        "A_disjoint": held,
        "Oracle_B": held & np.isin(folds, (0, 1)),
        "H1": h1_mask,
        "H2": h2_mask,
        "short": held & (length <= 40),
        "long": held & (length > 40),
        "unseen": unseen_clicked,
        "val_last_6h": last_6h,
        "H=256": held & (hist_len >= 256),
        "H=0": held & (hist_len == 0),
        "diff92": diff92,
    }

    ndcg_by_model = {name: compute_ndcg_per_feed(sc, val_y, left, length) for name, sc in pred_map.items()}
    baselines = baselines or []
    report: dict[str, dict] = {}
    for name, nd in ndcg_by_model.items():
        report[name] = {}
        for sl_name, sl_mask in masks.items():
            ok = sl_mask & np.isfinite(nd)
            vals = nd[ok]
            entry: dict = {
                "ndcg": round(float(vals.mean()), 6) if len(vals) else None,
                "feeds": int(len(vals)),
                "comparison": {},
            }
            for bname in baselines:
                if bname == name or bname not in ndcg_by_model:
                    continue
                b_nd = ndcg_by_model[bname]
                both = ok & np.isfinite(b_nd)
                if not both.any():
                    continue
                delta = nd[both] - b_nd[both]
                m = float(delta.mean())
                se = float(delta.std(ddof=1)) / math.sqrt(len(delta)) if len(delta) > 1 else 0.0
                entry["comparison"][bname] = {
                    "delta": round(m, 6),
                    "ci95": [round(m - 1.96 * se, 6), round(m + 1.96 * se, 6)],
                    "feeds": int(len(delta)),
                }
            report[name][sl_name] = entry
    return report, masks


# ---------------------------------------------------------------------------
# Fit-Only Robust Scaler & Quantile PLE Builder (Strictly Train-Only, Subsampled!)
# ---------------------------------------------------------------------------


@dataclass
class RobustScaler:
    median: np.ndarray
    scale: np.ndarray
    clip: float = 6.0

    @classmethod
    def fit(
        cls,
        x_fit: np.ndarray,
        clip: float = 6.0,
        *,
        sample_rows: int = PHYS_FIT_SAMPLE_ROWS,
        seed: int = PILOT_SEED_DEFAULT,
    ) -> "RobustScaler":
        require(x_fit.ndim == 2 and x_fit.shape[0] > 0 and x_fit.shape[1] > 0, "empty matrix for RobustScaler")
        n_rows, n_cols = x_fit.shape
        if n_rows > sample_rows:
            rng = np.random.default_rng(seed)
            idx = np.sort(rng.choice(n_rows, size=sample_rows, replace=False))
            sub = np.asarray(x_fit[idx], dtype=np.float32)
        else:
            sub = np.asarray(x_fit, dtype=np.float32)

        med = np.zeros(n_cols, dtype=np.float32)
        scale = np.ones(n_cols, dtype=np.float32)
        for j in range(n_cols):
            col = sub[:, j]
            fin = np.isfinite(col)
            if not fin.any():
                continue
            v = col[fin].astype(np.float64, copy=False)
            q25, m, q75 = np.quantile(v, (0.25, 0.50, 0.75))
            iqr_s = (q75 - q25) / 1.3489795
            if iqr_s > 1e-4:
                s = iqr_s
            else:
                std_s = float(np.std(v))
                s = std_s if std_s > 1e-6 else 1.0
            med[j] = np.float32(m)
            scale[j] = np.float32(s)
        return cls(med, scale, float(clip))

    def to_dict(self) -> dict:
        return {"median": self.median.tolist(), "scale": self.scale.tolist(), "clip": self.clip}

    @classmethod
    def from_dict(cls, d: dict) -> "RobustScaler":
        return cls(
            np.asarray(d["median"], dtype=np.float32),
            np.asarray(d["scale"], dtype=np.float32),
            float(d.get("clip", 6.0)),
        )


@dataclass
class PLESpec:
    col_indices: np.ndarray  # (K,) int64
    edges: np.ndarray        # (K, B+1) float32

    @classmethod
    def fit(
        cls,
        x_fit: np.ndarray,
        *,
        n_bins: int = 16,
        sample_rows: int = PHYS_FIT_SAMPLE_ROWS,
        seed: int = PILOT_SEED_DEFAULT,
    ) -> "PLESpec | None":
        if n_bins < 2 or x_fit.ndim != 2 or x_fit.shape[1] == 0:
            return None
        n_rows, n_cols = x_fit.shape
        if n_rows > sample_rows:
            rng = np.random.default_rng(seed)
            idx = np.sort(rng.choice(n_rows, size=sample_rows, replace=False))
            sub = np.asarray(x_fit[idx], dtype=np.float32)
        else:
            sub = np.asarray(x_fit, dtype=np.float32)

        qs = np.linspace(0.0, 1.0, n_bins + 1)
        chosen, edges_list = [], []
        for j in range(n_cols):
            col = sub[:, j]
            fin = np.isfinite(col)
            if int(fin.sum()) < 20:
                continue
            v = col[fin].astype(np.float64, copy=False)
            e = np.quantile(v, qs).astype(np.float32)
            distinct = int(np.sum(np.diff(e) > 1e-6))
            if distinct < 2:
                continue
            e = np.maximum.accumulate(e)
            chosen.append(j)
            edges_list.append(e)
        if not chosen:
            return None
        return cls(np.asarray(chosen, dtype=np.int64), np.stack(edges_list, axis=0).astype(np.float32))

    def to_dict(self) -> dict:
        return {"col_indices": self.col_indices.tolist(), "edges": self.edges.tolist()}

    @classmethod
    def from_dict(cls, d: dict | None) -> "PLESpec | None":
        if d is None:
            return None
        return cls(np.asarray(d["col_indices"], dtype=np.int64), np.asarray(d["edges"], dtype=np.float32))


# ---------------------------------------------------------------------------
# Frozen Online Cold-CF v2 Bridge (Uses ultra_cf_bridge if present, else exact mirror)
# ---------------------------------------------------------------------------


class _ColdCFBlock(nn.Module):
    def __init__(self, width: int = CF_V2_WIDTH):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.linear = nn.Linear(width, width)
        self.drop = nn.Dropout(0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.linear(F.silu(self.norm(x))))


class _ColdCFTranslatorV2(nn.Module):
    def __init__(self, in_dim: int, width: int = CF_V2_WIDTH):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(in_dim, width), nn.LayerNorm(width), nn.SiLU())
        self.blocks = nn.Sequential(_ColdCFBlock(width), _ColdCFBlock(width))
        self.output = nn.Linear(width, CF_DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.blocks(self.input(x)))


class _StandaloneOnlineCF(nn.Module):
    """Exact mirror of cold_cf_online.OnlineCF for standalone Colab execution."""

    def __init__(self, model: nn.Module, encoding: dict[str, torch.Tensor]):
        super().__init__()
        self.model = model
        for k, v in encoding.items():
            self.register_buffer(k, v)

    def forward(self, item_emb: torch.Tensor, category: torch.Tensor, numeric: torch.Tensor | None = None) -> torch.Tensor:
        shape = item_emb.shape[:-1]
        x = F.normalize(item_emb.reshape(-1, 128).float(), dim=1, eps=1e-8)
        cat = category.reshape(-1).long()
        prior = self.global_mean.expand(len(x), -1)
        if self.cats.numel():
            pos = torch.searchsorted(self.cats, cat)
            at = pos.clamp(max=len(self.cats) - 1)
            known = (pos < len(self.cats)) & (self.cats[at] == cat)
            val = (self.category_sum[at] + 64.0 * self.global_mean) / (self.count[at, None] + 64.0)
            prior = torch.where(known[:, None], val, prior)
        if numeric is None:
            scaled = x.new_zeros((len(x), 5))
            observed = scaled
        else:
            raw = numeric.reshape(-1, 5).float()
            known_n = torch.isfinite(raw)
            scaled = ((torch.where(known_n, raw, self.mean) - self.mean) / self.sd).clamp(-8.0, 8.0)
            observed = known_n.float()
        out = F.normalize(self.model(torch.cat((x, prior, scaled, observed), dim=1)), dim=1, eps=1e-8)
        return out.reshape(*shape, CF_DIM)


def load_cold_cf_bridge(path: Path, expected_sha: str, device: torch.device) -> nn.Module:
    require(bool(re.fullmatch(r"[0-9a-f]{64}", expected_sha.lower())), "Cold-CF bridge requires canonical 64-hex SHA256")
    try:
        from cold_cf_online import load_online_cf
        return load_online_cf(path, expected_sha.lower(), device)
    except ImportError:
        pass
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
        require(actual == expected_sha.lower(), f"Cold-CF bridge SHA mismatch: {actual} != {expected_sha}")
        f.seek(0)
        payload = torch.load(f, weights_only=True, map_location="cpu")
    require(
        payload["schema"] == 1
        and payload["input_dim"] == 202
        and payload["training_updates_on_val"] == 0
        and payload["external_teacher"] is False
        and payload["width"] == CF_V2_WIDTH,
        "unsupported or tainted Cold-CF v2 checkpoint",
    )
    state, enc = payload["state_dict"], payload["encoding"]
    require(
        all(torch.isfinite(t).all() for t in (*state.values(), *enc.values())) and bool(torch.all(enc["sd"] > 0)),
        "Cold-CF v2 holds invalid coefficients",
    )
    model = _ColdCFTranslatorV2(payload["input_dim"], payload["width"])
    model.load_state_dict(state, strict=True)
    return _StandaloneOnlineCF(model, enc).to(device).eval().requires_grad_(False)


class CFStore:
    """Memory-mapped native avito-cf vectors + index maps + optional online Cold-CF v2 bridge."""

    def __init__(
        self,
        cf_dir: Path,
        train_emb_len: int | None,
        val_emb_len: int | None,
        test_emb_len: int | None,
        *,
        fixture: bool = False,
    ):
        vec_path = cf_dir / "cf_vec.npy"
        require(vec_path.is_file(), f"missing cf_vec.npy in {cf_dir}")
        self.vectors = np.load(vec_path, mmap_mode="r", allow_pickle=False)
        self.train = np.load(cf_dir / "cf_idx_train.npy", mmap_mode="r", allow_pickle=False)
        self.val = np.load(cf_dir / "cf_idx_val_pack.npy", mmap_mode="r", allow_pickle=False)
        test_p = cf_dir / "cf_idx_test_pack.npy"
        self.test = np.load(test_p, mmap_mode="r", allow_pickle=False) if test_p.is_file() else None
        self.cold_bridge: nn.Module | None = None
        self.bridge_sha: str | None = None

        if not fixture:
            require(
                self.vectors.shape == (14_695_436, 64) and self.vectors.dtype == np.int8,
                f"unexpected avito-cf cf_vec shape/dtype: {self.vectors.shape} {self.vectors.dtype}",
            )
        if train_emb_len is not None:
            require(len(self.train) in (train_emb_len, train_emb_len + 1), "cf_idx_train length mismatch")
        if val_emb_len is not None:
            require(len(self.val) in (val_emb_len, val_emb_len + 1), "cf_idx_val_pack length mismatch")
        if test_emb_len is not None and self.test is not None:
            require(len(self.test) in (test_emb_len, test_emb_len + 1), "cf_idx_test_pack length mismatch")

    def close(self) -> None:
        for arr in (self.vectors, self.train, self.val, self.test):
            close_memmap_safe(arr)

    def bind_bridge(self, path: Path | None, digest: str | None, device: torch.device) -> None:
        if path is None:
            return
        require(digest is not None, "Cold-CF bridge requires --cold-cf-sha")
        self.cold_bridge = load_cold_cf_bridge(path, digest, device)
        self.bridge_sha = digest.lower()

    def raw_lookup(self, orig_idx: np.ndarray, mask: np.ndarray, split: str) -> tuple[np.ndarray, np.ndarray]:
        table = getattr(self, split)
        require(table is not None, f"missing avito-cf index table for split={split}")
        seen = mask & (orig_idx >= 0) & (orig_idx < len(table))
        rows = np.full(orig_idx.shape, -1, dtype=np.int32)
        rows[seen] = table[orig_idx[seen]]
        matched = rows >= 0
        vals = np.zeros((*orig_idx.shape, CF_DIM), dtype=np.int8)
        if matched.any():
            vals[matched] = self.vectors[rows[matched]]
        nonzero = matched & np.any(vals != 0, axis=-1)
        return vals, nonzero


@torch.no_grad()
def attach_online_cf(
    cf: CFStore | None,
    raw_cf_cpu: dict[str, tuple[np.ndarray, np.ndarray]] | None,
    staged: dict[str, torch.Tensor],
    table: torch.Tensor,
) -> None:
    """Attach raw avito-cf and fill missing candidate/history items via Cold-CF v2 in one BF16 MLP call."""
    if cf is None or raw_cf_cpu is None:
        return
    device = table.device
    bridge = cf.cold_bridge
    columns = []
    embs, cats, nums = [], [], []
    for name in ("c", "h"):
        if name not in raw_cf_cpu:
            continue
        vals_np, known_np = raw_cf_cpu[name]
        vis_np = staged[f"{name}_mask_np"]
        known_t = torch.from_numpy(known_np).to(device, non_blocking=True)
        cf_t = torch.from_numpy(vals_np).to(device=device, dtype=torch.float32, non_blocking=True)
        cf_t = torch.where(known_t.unsqueeze(-1), F.normalize(cf_t, dim=-1, eps=1e-8), torch.zeros_like(cf_t))
        staged[f"{name}_has_raw_cf"] = known_t
        staged[f"{name}_cf"] = cf_t
        staged[f"{name}_cf_mask"] = known_t.clone()
        staged[f"{name}_cf_bridge_mask"] = torch.zeros_like(known_t)

        if bridge is None:
            continue
        missing_np = np.flatnonzero((vis_np & ~known_np).reshape(-1))
        if len(missing_np) == 0:
            continue
        idx_t = torch.from_numpy(missing_np).to(device, non_blocking=True)
        rows = staged[f"{name}_emb"].reshape(-1).index_select(0, idx_t)
        embs.append(table.index_select(0, rows))
        cats.append(staged[f"{name}_cat"].reshape(-1).index_select(0, idx_t))
        if name == "c":
            nums.append(staged["c_f"].reshape(-1, 5).index_select(0, idx_t))
        else:
            nums.append(torch.full((len(missing_np), 5), float("nan"), device=device, dtype=torch.float32))
        columns.append((name, idx_t, len(missing_np)))

    if bridge is not None and embs:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred_raw = bridge(torch.cat(embs, dim=0), torch.cat(cats, dim=0), torch.cat(nums, dim=0))
        finite = torch.isfinite(pred_raw).all(dim=1)
        pred = torch.where(finite[:, None], pred_raw.float(), torch.zeros_like(pred_raw, dtype=torch.float32))
        norms = torch.linalg.vector_norm(pred, dim=1, keepdim=True)
        ok = finite & (norms[:, 0] > 1e-8)
        pred = F.normalize(pred, dim=1, eps=1e-8)
        cur = 0
        for name, idx_t, cnt in columns:
            sl = slice(cur, cur + cnt)
            staged[f"{name}_cf"].reshape(-1, CF_DIM).index_copy_(0, idx_t, pred[sl])
            staged[f"{name}_cf_mask"].reshape(-1).index_copy_(0, idx_t, ok[sl])
            staged[f"{name}_cf_bridge_mask"].reshape(-1).index_copy_(0, idx_t, ok[sl])
            cur += cnt


# ---------------------------------------------------------------------------
# Core FlashAttention-2 Modules (Zero Dense [B, H, 557, 557] Bias Matrices!)
# ---------------------------------------------------------------------------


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


class SwiGLUFFN(nn.Module):
    """Pre-RMSNorm SwiGLU Feed-Forward Block."""

    def __init__(self, d_model: int, ffn_mult: float = 3.0, dropout: float = 0.10):
        super().__init__()
        hidden = max(64, int(round(d_model * ffn_mult)))
        hidden = ((hidden + 31) // 32) * 32
        self.norm = RMSNorm(d_model)
        self.w12 = nn.Linear(d_model, 2 * hidden, bias=False)
        self.w_out = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, v = self.w12(self.norm(x)).chunk(2, dim=-1)
        return self.drop(self.w_out(self.drop(F.silu(u) * v)))


@dataclass
class JaggedMeta:
    """Precomputed zero-sync jagged packing metadata (all ints on CPU, index tensors on GPU)."""

    flat_idx: torch.Tensor  # (N_valid,) int64 linear indices into (B * L)
    offsets: torch.Tensor   # (B + 1,) int64 jagged offsets
    min_len: int
    max_len: int
    all_full: bool


def build_jagged_meta_from_mask(mask: torch.Tensor) -> JaggedMeta:
    """Fallback builder when batch metadata wasn't pre-staged on CPU (e.g. unit tests)."""
    B, L = mask.shape
    lens = mask.long().sum(dim=1)
    min_l = int(lens.min().item())
    max_l = int(lens.max().item())
    all_full = (min_l == L) and (max_l == L)
    offsets = F.pad(lens.cumsum(0), (1, 0))
    flat_idx = torch.nonzero(mask.reshape(-1), as_tuple=False).squeeze(-1)
    return JaggedMeta(flat_idx=flat_idx, offsets=offsets, min_len=min_l, max_len=max_l, all_full=all_full)


def flash_sdpa_jagged_or_dense(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_meta: JaggedMeta,
    k_meta: JaggedMeta,
    *,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Pure FlashAttention-2 (zero attn_mask!) supporting variable lengths via jagged NestedTensor."""
    B, Lq, H, Dh = q.shape
    if q_meta.all_full and k_meta.all_full:
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=None,
            dropout_p=dropout_p,
            is_causal=False,
        )
        return out.transpose(1, 2)

    q_flat = q.reshape(B * Lq, H, Dh).index_select(0, q_meta.flat_idx).contiguous()
    Lk = k.shape[1]
    k_flat = k.reshape(B * Lk, H, Dh).index_select(0, k_meta.flat_idx).contiguous()
    v_flat = v.reshape(B * Lk, H, Dh).index_select(0, k_meta.flat_idx).contiguous()

    qn = torch.nested.nested_tensor_from_jagged(
        q_flat, offsets=q_meta.offsets, min_seqlen=q_meta.min_len, max_seqlen=q_meta.max_len
    ).transpose(1, 2)
    kn = torch.nested.nested_tensor_from_jagged(
        k_flat, offsets=k_meta.offsets, min_seqlen=k_meta.min_len, max_seqlen=k_meta.max_len
    ).transpose(1, 2)
    vn = torch.nested.nested_tensor_from_jagged(
        v_flat, offsets=k_meta.offsets, min_seqlen=k_meta.min_len, max_seqlen=k_meta.max_len
    ).transpose(1, 2)

    out_flat = F.scaled_dot_product_attention(
        qn, kn, vn, attn_mask=None, dropout_p=dropout_p, is_causal=False
    ).transpose(1, 2).values()

    out = q.new_zeros((B * Lq, H, Dh))
    out.index_copy_(0, q_meta.flat_idx, out_flat)
    return out.view(B, Lq, H, Dh)


class CausalHistoryBlock(nn.Module):
    """Pre-RMSNorm Causal FlashAttention-2 Block for left-aligned right-padded chronological history."""

    def __init__(self, d_model: int, n_heads: int, ffn_mult: float = 3.0, dropout: float = 0.10):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = float(dropout)

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.ffn = SwiGLUFFN(d_model, ffn_mult=ffn_mult, dropout=dropout)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        z = self.norm1(x)
        qkv = self.qkv(z).view(B, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0.0, is_causal=True
        )
        attn = attn.transpose(1, 2).reshape(B, L, D)
        x = x + self.drop(self.out_proj(attn))
        x = x + self.ffn(x)
        return x.masked_fill(~valid_mask.unsqueeze(-1), 0.0)


class CrossFlashAttention(nn.Module):
    """Pre-RMSNorm Cross-Attention using pure FlashAttention-2 (jagged/dense, zero attn_mask)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.10):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = float(dropout)

        self.norm_q = RMSNorm(d_model)
        self.norm_kv = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        q_meta: JaggedMeta,
        k_meta: JaggedMeta,
    ) -> torch.Tensor:
        B, Lq, D = q_in.shape
        Lk = kv_in.shape[1]
        q = self.q_norm(self.q_proj(self.norm_q(q_in)).view(B, Lq, self.n_heads, self.head_dim))
        k, v = self.kv_proj(self.norm_kv(kv_in)).view(B, Lk, 2, self.n_heads, self.head_dim).unbind(dim=2)
        k = self.k_norm(k)
        attn = flash_sdpa_jagged_or_dense(
            q, k, v, q_meta, k_meta, dropout_p=self.dropout if self.training else 0.0
        )
        return self.drop(self.out_proj(attn.reshape(B, Lq, D)))


class CrossFlashBlock(nn.Module):
    """Full Pre-RMSNorm Cross-Attention + SwiGLU FFN block (Stage 4)."""

    def __init__(self, d_model: int, n_heads: int, ffn_mult: float = 3.0, dropout: float = 0.10):
        super().__init__()
        self.cross = CrossFlashAttention(d_model, n_heads, dropout=dropout)
        self.ffn = SwiGLUFFN(d_model, ffn_mult=ffn_mult, dropout=dropout)

    def forward(
        self,
        c: torch.Tensor,
        h_ctx: torch.Tensor,
        c_mask: torch.Tensor,
        c_meta: JaggedMeta,
        hk_meta: JaggedMeta,
    ) -> torch.Tensor:
        c = c + self.cross(c, h_ctx, c_meta, hk_meta)
        c = c + self.ffn(c)
        return c.masked_fill(~c_mask.unsqueeze(-1), 0.0)


class CandidateSelfFlashAttention(nn.Module):
    """Pure FlashAttention-2 Candidate Self-Attention (zero dense bias matrix!)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.10):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = float(dropout)

        self.norm = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, c: torch.Tensor, c_meta: JaggedMeta) -> torch.Tensor:
        B, M, D = c.shape
        q, k, v = self.qkv(self.norm(c)).view(B, M, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q = self.q_norm(q)
        k = self.k_norm(k)
        attn = flash_sdpa_jagged_or_dense(
            q, k, v, c_meta, c_meta, dropout_p=self.dropout if self.training else 0.0
        )
        return self.drop(self.out_proj(attn.reshape(B, M, D)))


class CompetitionContextResidual(nn.Module):
    """Vectorized O(M) Competition Context Residual (within-feed + same-cat + top-4 NN cosine)."""

    def __init__(self, d_model: int, dropout: float = 0.10):
        super().__init__()
        self.norm = RMSNorm(d_model)
        in_dim = 6 * d_model + 2
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.Dropout(dropout),
        )
        nn.init.zeros_(self.proj[4].weight)
        nn.init.zeros_(self.proj[4].bias)
        self.gate = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        h: torch.Tensor,
        c_mask: torch.Tensor,
        cat_bucket: torch.Tensor,
        nn_idx: torch.Tensor | None,
        nn_w: torch.Tensor | None,
        dup_max_cos: torch.Tensor,
    ) -> torch.Tensor:
        z = self.norm(h)
        B, M, D = z.shape
        with torch.autocast(h.device.type, enabled=False):
            zf = z.float()
            mf = c_mask.float().unsqueeze(-1)
            cnt = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
            feed_mean = (zf * mf).sum(dim=1, keepdim=True) / cnt
            feed_var = (((zf - feed_mean) * mf).pow(2).sum(dim=1, keepdim=True) / cnt).clamp_min(0.0)
            feed_std = torch.sqrt(feed_var + 1e-6)
            feed_max = zf.masked_fill(~c_mask.unsqueeze(-1), -1e9).amax(dim=1, keepdim=True)
            rel_feed_mean = zf - feed_mean
            rel_feed_max = feed_max - zf
            rel_feed_z = (rel_feed_mean / (feed_std + 1e-4)).clamp(-6.0, 6.0)

            n_buckets = N_CATS + 1
            idx_d = cat_bucket.unsqueeze(-1).expand(-1, -1, D)
            cat_sum = zf.new_zeros((B, n_buckets, D)).scatter_add(1, idx_d, zf * mf)
            cat_cnt = zf.new_zeros((B, n_buckets, 1)).scatter_add(1, cat_bucket.unsqueeze(-1), mf).clamp_min(1.0)
            cat_mean = (cat_sum / cat_cnt).gather(1, idx_d)
            z_for_max = zf.masked_fill(~c_mask.unsqueeze(-1), -1e9)
            cat_max = torch.full((B, n_buckets, D), -1e9, device=zf.device, dtype=zf.dtype).scatter_reduce(
                1, idx_d, z_for_max, reduce="amax", include_self=False
            ).gather(1, idx_d)
            rel_cat_mean = (zf - cat_mean).masked_fill(~c_mask.unsqueeze(-1), 0.0)
            rel_cat_max = (cat_max - zf).masked_fill(~c_mask.unsqueeze(-1), 0.0)

            if nn_idx is not None and nn_w is not None and nn_idx.shape[-1] > 0:
                k_nn = nn_idx.shape[-1]
                flat_nn = nn_idx.reshape(B, M * k_nn, 1).expand(-1, -1, D)
                z_nn = zf.gather(1, flat_nn).view(B, M, k_nn, D)
                z_nn_avg = (z_nn * nn_w.unsqueeze(-1)).sum(dim=2)
                has_nn = (nn_w.sum(dim=-1, keepdim=True) > 1e-6).float()
                rel_nn = ((zf - z_nn_avg) * has_nn).masked_fill(~c_mask.unsqueeze(-1), 0.0)
            else:
                rel_nn = torch.zeros_like(zf)

            log_m = (torch.log1p(cnt) / 6.0).expand(B, M, 1)
            feats = torch.cat(
                (rel_feed_mean, rel_feed_max, rel_feed_z, rel_cat_mean, rel_cat_max, rel_nn, dup_max_cos.unsqueeze(-1), log_m),
                dim=-1,
            )

        delta = self.proj(feats.to(z.dtype))
        g = torch.sigmoid(self.gate).to(h.dtype)
        return (h + g * delta).masked_fill(~c_mask.unsqueeze(-1), 0.0)


class PiecewiseLinearEmbedding(nn.Module):
    """Compact FP32 Quantile-Binned PLE (Gorishniy et al., NeurIPS 2022) for the 24 physical channels."""

    def __init__(self, edges: torch.Tensor, d_model: int, feat_dropout: float = 0.08, dropout: float = 0.10):
        super().__init__()
        require(edges.ndim == 2 and edges.shape[0] >= 1 and edges.shape[1] >= 2, f"invalid PLE edges {tuple(edges.shape)}")
        require(bool(torch.isfinite(edges).all()), "PLE edges contain nonfinite values")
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
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        nn.init.normal_(self.proj[4].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.proj[4].bias)

    def forward(self, x_raw: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x_raw.device.type, enabled=False):
            xf = x_raw.float()
            finite = torch.isfinite(xf)
            x_safe = torch.where(finite, xf, torch.zeros_like(xf))
            enc = ((x_safe.unsqueeze(-1) - self.bin_lo) / self.bin_safe_width).clamp(0.0, 1.0)
            valid = finite.unsqueeze(-1) & self.bin_valid.view(1, 1, self.k_feats, self.n_bins)
            enc = enc.masked_fill(~valid, 0.0)
            if self.training and self.feat_dropout > 0.0:
                keep = torch.empty(enc.shape[:3], device=enc.device, dtype=enc.dtype).bernoulli_(1.0 - self.feat_dropout)
                enc = enc * (keep / (1.0 - self.feat_dropout)).unsqueeze(-1)
            flat = enc.reshape(x_raw.shape[0], x_raw.shape[1], self.k_feats * self.n_bins)
        out = self.proj(flat.to(self.proj[0].weight.dtype))
        return out.masked_fill(~mask.unsqueeze(-1), 0.0)


class ContextAwarePosBiasHead(nn.Module):
    """Astra 6.2 Context-Aware Position-Bias Head with optional 3-bucket tail-truncation embedding.

    When use_tail_pos_bias=False (default), state_dict & forward math are 100% bit-exact identical
    to v4_mono_full.py. When use_tail_pos_bias=True, adds zero-init 18-entry tail_bucket_emb
    indexed by (len_bucket * 6 + min(max_pos - pos, 5)) for short (<40), mid (40..99), and
    long (>=100) feeds, zero-centered per feed together with pos_bias and 100% discarded at eval.
    """

    def __init__(self, emb_dim: int = 16, hidden: int = 32, *, use_tail_pos_bias: bool = False):
        super().__init__()
        self.use_tail_pos_bias = bool(use_tail_pos_bias)
        self.pos_emb = nn.Embedding(POS_VOCAB, emb_dim)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.03)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim + 3, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.normal_(self.mlp[2].weight, mean=0.0, std=0.03)
        nn.init.zeros_(self.mlp[2].bias)
        if self.use_tail_pos_bias:
            self.tail_bucket_emb: nn.Embedding | None = nn.Embedding(18, 1)
            nn.init.zeros_(self.tail_bucket_emb.weight)
        else:
            self.tail_bucket_emb = None

    def forward(self, pos: torch.Tensor, c_mask: torch.Tensor) -> torch.Tensor:
        with torch.autocast(pos.device.type, enabled=False):
            p = pos.long()
            valid = c_mask & (p >= 0)
            p_clip = torch.where(valid, p.clamp(0, 300), torch.full_like(p, POS_VOCAB - 1))
            emb = self.pos_emb(p_clip)
            pf = torch.where(valid, p.clamp(0, 300).float(), torch.zeros_like(p, dtype=torch.float32))
            m_feed = c_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            log_m = (torch.log1p(m_feed) / 6.0).expand_as(pf)
            rel_pos = (pf / (m_feed - 1.0).clamp_min(1.0)).clamp(0.0, 1.0)
            log_pos = torch.log1p(pf) / 6.0
            raw = self.mlp(torch.cat((emb, log_m.unsqueeze(-1), rel_pos.unsqueeze(-1), log_pos.unsqueeze(-1)), dim=-1)).squeeze(-1)
            bias = 3.0 * torch.tanh(raw / 3.0)
            if self.use_tail_pos_bias and self.tail_bucket_emb is not None:
                m_int = c_mask.long().sum(dim=1, keepdim=True)
                len_bucket = torch.where(
                    m_int < 40,
                    torch.zeros_like(m_int),
                    torch.where(m_int < 100, torch.ones_like(m_int), torch.full_like(m_int, 2)),
                )
                p_for_max = torch.where(valid, p, torch.full_like(p, -1))
                max_pos = p_for_max.amax(dim=1, keepdim=True).clamp_min(0)
                tail_dist = torch.where(valid, (max_pos - p).clamp(0, 5), torch.full_like(p, 5))
                tail_idx = len_bucket * 6 + tail_dist
                tail_raw = self.tail_bucket_emb(tail_idx).squeeze(-1)
                tail_bias = 4.0 * torch.tanh(tail_raw / 4.0)
                bias = bias + torch.where(valid, tail_bias, torch.zeros_like(tail_bias))
            mf = c_mask.float()
            mean_b = (bias * mf).sum(dim=1, keepdim=True) / mf.sum(dim=1, keepdim=True).clamp_min(1.0)
            return (bias - mean_b).masked_fill(~c_mask, 0.0)


# ---------------------------------------------------------------------------
# Explicit Vectorized Fine-Grained Candidate-History & In-Feed Feature Extractors
# ---------------------------------------------------------------------------


def _infeed_group_stats(values: torch.Tensor, groups: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    safe_v = torch.where(valid, values.float(), torch.full_like(values.float(), float("inf")))
    order_v = safe_v.argsort(dim=1, stable=True)
    order_g = groups.gather(1, order_v).argsort(dim=1, stable=True)
    order = order_v.gather(1, order_g)
    g = groups.gather(1, order)
    m = valid.gather(1, order)
    x = values.gather(1, order).double().masked_fill(~m, 0.0)
    ix = torch.arange(g.shape[1], device=g.device).expand_as(g)
    chg = g[:, 1:] != g[:, :-1]
    beg = torch.cat((ix[:, :1], torch.where(chg, ix[:, 1:], torch.zeros_like(ix[:, 1:]))), dim=1).cummax(1).values
    end = torch.cat((torch.where(chg, ix[:, 1:], torch.full_like(ix[:, 1:], g.shape[1])), ix[:, -1:] + 1), dim=1)
    end = end.flip(1).cummin(1).values.flip(1)
    prefix = F.pad(torch.stack((x, x.square(), m.double()), dim=-1).cumsum(1), (0, 0, 1, 0))
    rng = prefix.gather(1, end[..., None].expand(-1, -1, 3)) - prefix.gather(1, beg[..., None].expand(-1, -1, 3))
    tot, sq, cnt = rng.unbind(-1)
    mu = tot / cnt.clamp_min(1.0)
    sd = (sq / cnt.clamp_min(1.0) - mu.square()).clamp_min(0.0).sqrt()
    delta = (x - mu).masked_fill(~m, 0.0)
    z = (delta / sd.clamp_min(1e-6)).masked_fill(sd <= 1e-6, 0.0).clamp(-6.0, 6.0)
    diff_min = (x - x.gather(1, beg)).masked_fill(~m, 0.0)
    rev = order.argsort(dim=1)
    return (
        z.gather(1, rev).float(),
        diff_min.gather(1, rev).float(),
        delta.gather(1, rev).float(),
    )


def _best_idx_safe(sim: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    found = valid.any(dim=-1)
    masked = sim.masked_fill(~valid, -torch.inf)
    idx = masked.argmax(dim=-1)
    return torch.where(found, idx, torch.zeros_like(idx)), found


def compute_candidate_explicit_features(
    ce: torch.Tensor,
    ce_valid: torch.Tensor,
    ce_raw_norm: torch.Tensor,
    u_vec: torch.Tensor,
    he_pack: torch.Tensor,
    he_valid: torch.Tensor,
    batch: dict[str, torch.Tensor],
    cm: torch.Tensor,
    hm: torch.Tensor,
    cos_gen_next: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, M = cm.shape
    H = hm.shape[1]
    device = cm.device

    with torch.autocast(device.type, enabled=False):
        raw_f = batch["c_f"].float()
        fin_f = torch.isfinite(raw_f) & cm.unsqueeze(-1)
        val_f = torch.where(fin_f, raw_f, torch.zeros_like(raw_f))
        scaled_f = torch.asinh(val_f).clamp(-10.0, 10.0)
        log1p_f4 = torch.log1p(val_f[..., 3].clamp_min(0.0)).masked_fill(~fin_f[..., 3], 0.0) / 10.0

        cnt_f = fin_f.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        mu_f = (val_f * fin_f.float()).sum(dim=1, keepdim=True) / cnt_f
        var_f = (((val_f - mu_f) * fin_f.float()).pow(2).sum(dim=1, keepdim=True) / cnt_f).clamp_min(0.0)
        sd_f = torch.sqrt(var_f + 1e-8)
        z_f = torch.where(fin_f & (sd_f > 1e-6), ((val_f - mu_f) / sd_f).clamp(-6.0, 6.0), torch.zeros_like(val_f))

        cat = batch["c_cat"].long()
        f2, f4, f5 = val_f[..., 1], val_f[..., 3], val_f[..., 4]
        f4_ok = fin_f[..., 3] & (cat >= 0)
        f4_cat_z, f4_cat_diff_min_raw, _ = _infeed_group_stats(f4, cat.clamp(0, N_CATS - 1), f4_ok)
        f4_cat_diff_min = torch.asinh(f4_cat_diff_min_raw).clamp(-10.0, 10.0)
        same_f2 = fin_f[..., 1] & (f2 != 0.0)
        f2_grp = torch.where(same_f2, f2, torch.zeros_like(f2))
        _, _, f2_f4_raw = _infeed_group_stats(f4, f2_grp, same_f2 & fin_f[..., 3])
        _, _, f2_f5_raw = _infeed_group_stats(f5, f2_grp, same_f2 & fin_f[..., 4])
        f2_f4_diff = torch.asinh(f2_f4_raw).clamp(-10.0, 10.0)
        f2_f5_diff = torch.asinh(f2_f5_raw).clamp(-10.0, 10.0)

        cf_num_feats = torch.cat(
            (
                scaled_f,
                fin_f.float(),
                z_f,
                log1p_f4.unsqueeze(-1),
                f4_cat_z.unsqueeze(-1),
                f4_cat_diff_min.unsqueeze(-1),
                f2_f4_diff.unsqueeze(-1),
                f2_f5_diff.unsqueeze(-1),
            ),
            dim=-1,
        ).masked_fill(~cm.unsqueeze(-1), 0.0)

        cos_uemb = (ce * u_vec.unsqueeze(1)).sum(dim=-1).clamp(-1.0, 1.0).masked_fill(~(cm & ce_valid), 0.0)

        n_buckets = N_CATS + 1
        c_buck = torch.where(cm, cat.clamp(0, N_CATS - 1), torch.full_like(cat, N_CATS))
        cat_cnts = torch.zeros((B, n_buckets), device=device, dtype=torch.float32).scatter_add(1, c_buck, cm.float())
        feed_cnt = cm.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        cat_feed_share = (cat_cnts.gather(1, c_buck) / feed_cnt).masked_fill(~cm, 0.0)

        if H > 0 and bool(hm.any()):
            sim = torch.bmm(ce, he_pack.transpose(1, 2)).clamp(-1.0, 1.0)
            pair_ok = (cm & ce_valid).unsqueeze(-1) & (hm & he_valid).unsqueeze(1)
            sim_neg = sim.masked_fill(~pair_ok, -2.0)
            any_ok = pair_ok.any(dim=-1)

            cos_max_all = torch.where(any_ok, sim_neg.amax(dim=-1), torch.zeros((B, M), device=device))

            k3 = min(3, H)
            top3_v, _ = sim_neg.topk(k3, dim=-1)
            top3_ok = top3_v > -1.5
            top3_cnt = top3_ok.float().sum(dim=-1).clamp_min(1.0)
            cos_top3_mean = torch.where(
                any_ok,
                (torch.where(top3_ok, top3_v, torch.zeros_like(top3_v)).sum(dim=-1) / top3_cnt),
                torch.zeros((B, M), device=device),
            )

            cos_h0 = torch.where(pair_ok[..., 0], sim[..., 0], torch.zeros((B, M), device=device))

            def _window_centroid_cos(lo: int, hi: int) -> torch.Tensor:
                if lo >= H:
                    return torch.zeros((B, M), device=device)
                hi_c = min(hi, H)
                m_w = (hm[:, lo:hi_c] & he_valid[:, lo:hi_c]).unsqueeze(-1).float()
                cent = (he_pack[:, lo:hi_c] * m_w).sum(dim=1)
                cnorm = cent.norm(dim=-1, keepdim=True)
                has_w = (cnorm[:, 0] > 1e-6).unsqueeze(1) & cm & ce_valid
                cent_u = cent / cnorm.clamp_min(1e-6)
                return torch.where(has_w, (ce * cent_u.unsqueeze(1)).sum(dim=-1).clamp(-1.0, 1.0), torch.zeros((B, M), device=device))

            cos_h0_3 = _window_centroid_cos(0, 3)
            cos_h3_10 = _window_centroid_cos(3, 10)
            cos_h100_256 = _window_centroid_cos(100, 256)

            strong_ok = pair_ok & (batch["h_type"][:, None, :] > 1)
            has_strong = strong_ok.any(dim=-1)
            cos_max_strong = torch.where(has_strong, sim.masked_fill(~strong_ok, -2.0).amax(dim=-1), torch.zeros((B, M), device=device))

            decay = torch.log2(2.0 + torch.arange(H, device=device, dtype=torch.float32)).view(1, 1, H)
            cos_wmax = torch.where(any_ok, (sim / decay).masked_fill(~pair_ok, -2.0).amax(dim=-1), torch.zeros((B, M), device=device))

            best_idx, best_found = _best_idx_safe(sim, pair_ok)
            best_pos = torch.where(best_found, torch.log1p(best_idx.float()) / math.log1p(256.0), torch.zeros((B, M), device=device))
            best_type_raw = batch["h_type"].gather(1, best_idx)
            best_type = torch.where(best_found, best_type_raw.float() / 10.0, torch.zeros((B, M), device=device))
            best_hcat = batch["h_cat"].gather(1, best_idx)
            best_samecat = (best_found & (cat == best_hcat) & (cat > 0)).float()

            k5 = min(5, H)
            h5_cat = batch["h_cat"][:, :k5]
            h5_m = hm[:, :k5]
            h5_cnt = h5_m.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            cat_match_last5 = (
                ((cat.unsqueeze(-1) == h5_cat.unsqueeze(1)) & (cat.unsqueeze(-1) > 0) & h5_m.unsqueeze(1)).float().sum(dim=-1)
                / h5_cnt
            ).masked_fill(~cm, 0.0)
        else:
            zeros = torch.zeros((B, M), device=device)
            cos_max_all = cos_top3_mean = cos_h0 = cos_h0_3 = cos_h3_10 = cos_h100_256 = zeros
            cos_max_strong = cos_wmax = best_pos = best_type = best_samecat = cat_match_last5 = zeros

        n43_feats = torch.stack(
            (
                cos_uemb,
                cos_max_all,
                cos_top3_mean,
                cos_h0,
                cos_h0_3,
                cos_h3_10,
                cos_h100_256,
                cos_max_strong,
                cos_wmax,
                best_pos,
                best_type,
                best_samecat,
                cat_match_last5,
                cat_feed_share,
                cos_gen_next.clamp(-1.0, 1.0).masked_fill(~cm, 0.0),
                (ce_raw_norm / 127.0).clamp(0.0, 4.0).masked_fill(~cm, 0.0),
            ),
            dim=-1,
        ).masked_fill(~cm.unsqueeze(-1), 0.0)

        if "c_cf" in batch and "h_cf" in batch:
            c_cf = F.normalize(batch["c_cf"].float(), dim=-1, eps=1e-8)
            h_cf = F.normalize(batch["h_cf"].float(), dim=-1, eps=1e-8)
            c_cf_m = batch["c_cf_mask"] & cm
            h_cf_m = batch["h_cf_mask"] & hm
            has_raw_cf = batch.get("c_has_raw_cf", c_cf_m) & cm

            def _cf_profile_dot(sel_h_mask: torch.Tensor) -> torch.Tensor:
                if H == 0:
                    return torch.zeros((B, M), device=device)
                prof = (h_cf * sel_h_mask.float().unsqueeze(-1)).sum(dim=1)
                pn = prof.norm(dim=-1, keepdim=True)
                ok = (pn[:, 0] > 1e-6).unsqueeze(1) & c_cf_m
                prof_u = prof / pn.clamp_min(1e-6)
                return torch.where(ok, (c_cf * prof_u.unsqueeze(1)).sum(dim=-1).clamp(-1.0, 1.0), torch.zeros((B, M), device=device))

            cf_dot_all = _cf_profile_dot(h_cf_m)
            if H > 0:
                h_rec20 = h_cf_m.clone()
                if H > 20:
                    h_rec20[:, 20:] = False
                cf_dot_rec20 = _cf_profile_dot(h_rec20)
                cf_dot_strong = _cf_profile_dot(h_cf_m & (batch["h_type"] > 1))
                cf_sim = torch.bmm(c_cf, h_cf.transpose(1, 2)).clamp(-1.0, 1.0)
                cf_pair = c_cf_m.unsqueeze(-1) & h_cf_m.unsqueeze(1)
                cf_any = cf_pair.any(dim=-1)
                cf_max_all = torch.where(cf_any, cf_sim.masked_fill(~cf_pair, -2.0).amax(dim=-1), torch.zeros((B, M), device=device))
            else:
                cf_dot_rec20 = cf_dot_strong = cf_max_all = torch.zeros((B, M), device=device)

            cm_f = cm.float()
            cnt_c = cm_f.sum(dim=1, keepdim=True).clamp_min(1.0)
            mu_c = (cf_dot_all * cm_f).sum(dim=1, keepdim=True) / cnt_c
            sd_c = torch.sqrt((((cf_dot_all - mu_c) * cm_f).pow(2).sum(dim=1, keepdim=True) / cnt_c).clamp_min(0.0) + 1e-8)
            cf_dot_all_z = torch.where(cm & (sd_c > 1e-6), ((cf_dot_all - mu_c) / sd_c).clamp(-6.0, 6.0), torch.zeros((B, M), device=device))

            cf_dot_feats = torch.stack(
                (has_raw_cf.float(), c_cf_m.float(), cf_dot_all, cf_dot_rec20, cf_dot_strong, cf_max_all, cf_dot_all_z),
                dim=-1,
            ).masked_fill(~cm.unsqueeze(-1), 0.0)
        else:
            cf_dot_feats = torch.zeros((B, M, 7), device=device, dtype=torch.float32)

    return cf_num_feats, n43_feats, cf_dot_feats


# ---------------------------------------------------------------------------
# V4 FlashAttention-2 Decoupled Mono-Transformer (100% State-Dict Compatible)
# ---------------------------------------------------------------------------


@dataclass
class V4ModelConfig:
    d_model: int = 256
    heads: int = 4
    hist_layers: int = 4
    cand_loops: int = 2
    ffn_mult: float = 3.0
    dropout: float = 0.10
    hl: int = 256
    use_cf: bool = True
    use_physics: bool = True
    n_phys: int = 24
    use_pos_bias: bool = True
    use_tail_pos_bias: bool = False
    gen_pos: int = 8192
    gen_neg: int = 4096
    gen_rand_neg: int = 1024
    gen_type_weight: float = 0.50


class V4MonoTransformer(nn.Module):
    """Decoupled All-In-One FlashAttention-2 Mono-Transformer (Stages 1-5 + GEN + Context Pos-Bias)."""

    def __init__(
        self,
        cfg: V4ModelConfig,
        *,
        phys_ple_edges: torch.Tensor | None = None,
        phys_ple_cols: np.ndarray | list[int] | None = None,
    ):
        super().__init__()
        require(cfg.d_model % cfg.heads == 0, f"d_model ({cfg.d_model}) must be divisible by heads ({cfg.heads})")
        require(cfg.hist_layers >= 1 and cfg.cand_loops >= 1, "hist_layers and cand_loops must be >= 1")
        self.cfg = cfg
        D = cfg.d_model
        self.d_model = D
        self.hl = cfg.hl
        self.use_cf = bool(cfg.use_cf)
        self.use_physics = bool(cfg.use_physics and cfg.n_phys > 0)

        self.item_proj = nn.Linear(128, D)
        self.cat_emb = nn.Embedding(N_CATS, D)
        self.type_emb = nn.Embedding(N_TYPES, D)
        self.src_emb = nn.Embedding(N_SRCS, D)

        self.user_proj = nn.Sequential(nn.Linear(130, D), RMSNorm(D))
        self.chron_pos_emb = nn.Embedding(cfg.hl + 1, D)
        self.history_film = nn.Embedding(N_TYPES * N_SRCS, 2 * D)
        nn.init.zeros_(self.history_film.weight)

        self.recency_emb = nn.Embedding(cfg.hl + 1, D)
        nn.init.normal_(self.recency_emb.weight, mean=0.0, std=0.02)

        if self.use_cf:
            self.cf_hist_proj = nn.Sequential(nn.Linear(CF_DIM, D // 2), nn.SiLU(), nn.Linear(D // 2, D, bias=False))
            self.cf_cand_proj = nn.Sequential(nn.Linear(CF_DIM, D // 2), nn.SiLU(), nn.Linear(D // 2, D, bias=False))
            nn.init.zeros_(self.cf_hist_proj[-1].weight)
            nn.init.zeros_(self.cf_cand_proj[-1].weight)
        else:
            self.cf_hist_proj = None
            self.cf_cand_proj = None

        self.hist_blocks = nn.ModuleList(
            [CausalHistoryBlock(D, cfg.heads, ffn_mult=cfg.ffn_mult, dropout=cfg.dropout) for _ in range(cfg.hist_layers)]
        )
        self.hist_final_norm = RMSNorm(D)

        self.gen_q = nn.Sequential(nn.Linear(2 * D, D), nn.SiLU(), nn.Linear(D, 128))
        nn.init.zeros_(self.gen_q[-1].weight)
        nn.init.zeros_(self.gen_q[-1].bias)
        self.gen_t = nn.Sequential(nn.Linear(2 * D, D), nn.SiLU(), nn.Linear(D, N_TYPES))
        self.gen_lt = nn.Parameter(torch.tensor(math.log(0.07)))

        cand_dense_dim = 20 + 16 + 2 * PACK2_XK + 7
        self.cand_dense_proj = nn.Sequential(
            nn.Linear(cand_dense_dim, D),
            RMSNorm(D),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(D, D),
        )
        self.cand_in_norm = RMSNorm(D)

        if self.use_physics:
            self.phys_dense_proj = nn.Sequential(
                nn.Linear(2 * cfg.n_phys, D),
                RMSNorm(D),
                nn.SiLU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(D, D),
            )
            nn.init.normal_(self.phys_dense_proj[-1].weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.phys_dense_proj[-1].bias)
            if phys_ple_edges is not None and phys_ple_cols is not None and len(phys_ple_cols) > 0:
                self.register_buffer("phys_ple_cols", torch.as_tensor(phys_ple_cols, dtype=torch.long))
                self.phys_ple = PiecewiseLinearEmbedding(phys_ple_edges, d_model=D, feat_dropout=0.08, dropout=cfg.dropout)
            else:
                self.register_buffer("phys_ple_cols", torch.zeros(0, dtype=torch.long))
                self.phys_ple = None
            self.phys_gate = nn.Parameter(torch.tensor(0.0))
        else:
            self.phys_dense_proj = None
            self.phys_ple = None
            self.register_buffer("phys_ple_cols", torch.zeros(0, dtype=torch.long))
            self.register_parameter("phys_gate", None)

        self.summary_in_proj = nn.Sequential(nn.Linear(D + 1, D), RMSNorm(D))
        self.bridge_cross = CrossFlashAttention(D, cfg.heads, dropout=cfg.dropout)
        self.bridge_gate = nn.Linear(2 * D, D)
        self.bridge_out = nn.Linear(D, D)
        nn.init.zeros_(self.bridge_out.weight)
        nn.init.zeros_(self.bridge_out.bias)

        self.cand_hist_cross = CrossFlashBlock(D, cfg.heads, ffn_mult=cfg.ffn_mult, dropout=cfg.dropout)

        self.loop_step_emb = nn.Embedding(max(8, cfg.cand_loops + 1), D)
        nn.init.zeros_(self.loop_step_emb.weight)
        self.cand_self_attn = CandidateSelfFlashAttention(D, cfg.heads, dropout=cfg.dropout)
        self.cand_comp_ctx = CompetitionContextResidual(D, dropout=cfg.dropout)
        self.cand_ffn = SwiGLUFFN(D, ffn_mult=cfg.ffn_mult, dropout=cfg.dropout)

        self.score_heads = nn.ModuleList(
            [nn.Sequential(RMSNorm(D), nn.Linear(D, 1)) for _ in range(cfg.cand_loops)]
        )
        for sh in self.score_heads:
            nn.init.normal_(sh[1].weight, mean=0.0, std=0.04)
            nn.init.zeros_(sh[1].bias)

        self.pos_head = (
            ContextAwarePosBiasHead(use_tail_pos_bias=cfg.use_tail_pos_bias) if cfg.use_pos_bias else None
        )

    @staticmethod
    def _gather_norm_emb(table: torch.Tensor, idx: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = table.index_select(0, idx.reshape(-1)).view(*idx.shape, 128).float()
        norm = raw.norm(dim=-1)
        valid = mask & (norm > 1e-6)
        unit = torch.where(valid.unsqueeze(-1), raw / norm.clamp_min(1e-6).unsqueeze(-1), torch.zeros_like(raw))
        return unit, valid, norm

    @staticmethod
    def _precompute_nn4_candidates(
        ce: torch.Tensor, ce_valid: torch.Tensor, cm: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
        B, M = cm.shape
        device = cm.device
        with torch.no_grad(), torch.autocast(device.type, enabled=False):
            if M <= 1:
                return None, None, torch.zeros((B, M), device=device, dtype=torch.float32)
            sim = torch.bmm(ce, ce.transpose(1, 2)).clamp(-1.0, 1.0)
            eye = torch.eye(M, dtype=torch.bool, device=device).unsqueeze(0)
            valid_pair = (cm & ce_valid).unsqueeze(-1) & (cm & ce_valid).unsqueeze(1) & (~eye)
            sim_masked = sim.masked_fill(~valid_pair, -1e4)
            k_nn = min(4, M - 1)
            top_v, top_i = sim_masked.topk(k_nn, dim=-1)
            nn_ok = top_v > -1e3
            any_nn = nn_ok.any(dim=-1, keepdim=True)
            logits_nn = top_v.masked_fill(~nn_ok, -1e9)
            w = torch.where(any_nn, F.softmax(logits_nn.masked_fill(~any_nn, 0.0) * 5.0, dim=-1), torch.zeros_like(top_v))
            w = w * nn_ok.float()
            dup_max_cos = torch.where(any_nn.squeeze(-1), top_v[..., 0].clamp(-1.0, 1.0), torch.zeros((B, M), device=device))
            return top_i, w, dup_max_cos

    def encode_history_causal(
        self, batch: dict[str, torch.Tensor], table: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        hm = batch["h_mask"]
        B, H = hm.shape
        device = hm.device

        u_raw = batch["u_emb"].float()
        u_norm = u_raw.norm(dim=-1, keepdim=True)
        u_vec = torch.where(u_norm > 1e-6, u_raw / u_norm.clamp_min(1e-6), torch.zeros_like(u_raw))
        h_lens = hm.long().sum(dim=1)
        h_empty = (h_lens == 0).float().unsqueeze(-1)
        h_log = (torch.log1p(h_lens.float()) / math.log1p(float(self.hl))).unsqueeze(-1)
        user_in = torch.cat((u_vec, h_empty, h_log), dim=-1)
        user_tok = self.user_proj(user_in.to(self.item_proj.weight.dtype))

        he_pack, he_valid, _ = self._gather_norm_emb(table, batch["h_emb"], hm)
        h_cat = batch["h_cat"].long().clamp(0, N_CATS - 1)
        h_type = batch["h_type"].long().clamp(0, N_TYPES - 1)
        h_src = batch["h_src"].long().clamp(0, N_SRCS - 1)

        if H > 0:
            ht_pack = (
                self.item_proj(he_pack.to(self.item_proj.weight.dtype))
                + self.cat_emb(h_cat)
                + self.type_emb(h_type)
                + self.src_emb(h_src)
            )
            if self.use_cf and self.cf_hist_proj is not None and "h_cf" in batch:
                h_cf = F.normalize(batch["h_cf"].float(), dim=-1, eps=1e-8).to(self.item_proj.weight.dtype)
                h_cf_ok = batch["h_cf_mask"] & hm
                ht_pack = ht_pack + self.cf_hist_proj(h_cf).masked_fill(~h_cf_ok.unsqueeze(-1), 0.0)

            gamma, beta = self.history_film(h_type * N_SRCS + h_src).chunk(2, dim=-1)
            ht_pack = torch.where(hm.unsqueeze(-1), ht_pack * (1.0 + gamma) + beta, torch.zeros_like(ht_pack))

            p_idx = torch.arange(H, device=device).unsqueeze(0)
            chron_valid = p_idx < h_lens.unsqueeze(1)
            pack_idx = (h_lens.unsqueeze(1) - 1 - p_idx).clamp(min=0)
            ht_chron = ht_pack.gather(1, pack_idx.unsqueeze(-1).expand(-1, -1, self.d_model))
            ht_chron = ht_chron.masked_fill(~chron_valid.unsqueeze(-1), 0.0)

            seq = torch.cat((user_tok.unsqueeze(1), ht_chron), dim=1)
            seq_mask = torch.cat((torch.ones((B, 1), dtype=torch.bool, device=device), chron_valid), dim=1)
        else:
            pack_idx = torch.zeros((B, 0), dtype=torch.long, device=device)
            chron_valid = torch.zeros((B, 0), dtype=torch.bool, device=device)
            seq = user_tok.unsqueeze(1)
            seq_mask = torch.ones((B, 1), dtype=torch.bool, device=device)

        pos_c = torch.arange(seq.shape[1], device=device).clamp(max=self.hl)
        seq = (seq + self.chron_pos_emb(pos_c).unsqueeze(0)).masked_fill(~seq_mask.unsqueeze(-1), 0.0)

        for blk in self.hist_blocks:
            seq = blk(seq, seq_mask)
        h_enc_chron = self.hist_final_norm(seq).masked_fill(~seq_mask.unsqueeze(-1), 0.0)

        latest_state = h_enc_chron.gather(1, h_lens.view(B, 1, 1).expand(-1, 1, self.d_model)).squeeze(1)
        ctx_click = (self.type_emb.weight[GEN_CTX_CLICK[0]] + self.src_emb.weight[GEN_CTX_CLICK[1]]).unsqueeze(0).expand(B, -1)
        with torch.autocast(device.type, enabled=False):
            q_next = self.gen_q(torch.cat((latest_state.float(), ctx_click.float()), dim=-1))
            if H > 0:
                latest_emb = torch.where((h_lens > 0).unsqueeze(-1), he_pack[:, 0], u_vec)
            else:
                latest_emb = u_vec
            q_next = F.normalize(q_next + latest_emb, dim=-1, eps=1e-8)

        if H > 0:
            rec_slots = torch.cat(
                (torch.full((B, 1), self.hl, dtype=torch.long, device=device), pack_idx.clamp(0, self.hl - 1)),
                dim=1,
            )
        else:
            rec_slots = torch.full((B, 1), self.hl, dtype=torch.long, device=device)
        h_ctx = (h_enc_chron + self.recency_emb(rec_slots)).masked_fill(~seq_mask.unsqueeze(-1), 0.0)

        return {
            "u_vec": u_vec,
            "he_pack": he_pack,
            "he_valid": he_valid,
            "h_lens": h_lens,
            "pack_idx": pack_idx,
            "chron_valid": chron_valid,
            "seq_mask": seq_mask,
            "h_enc_chron": h_enc_chron,
            "h_ctx": h_ctx,
            "q_next": q_next,
        }

    def compute_gen_loss(
        self,
        hist_out: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
        table: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        h_enc_chron = hist_out["h_enc_chron"]
        chron_valid = hist_out["chron_valid"]
        pack_idx = hist_out["pack_idx"]
        he_pack = hist_out["he_pack"]
        he_valid = hist_out["he_valid"]
        B, H = chron_valid.shape
        device = h_enc_chron.device

        if H < 2:
            zero = (h_enc_chron.float() * 0.0).sum()
            return zero, {"gen_item": 0.0, "gen_type": 0.0, "gen_acc": 0.0, "gen_pairs": 0}

        he_chron = he_pack.gather(1, pack_idx.unsqueeze(-1).expand(-1, -1, 128))
        ok_chron = chron_valid & he_valid.gather(1, pack_idx)
        h_emb_chron = batch["h_emb"].gather(1, pack_idx)
        h_type_chron = batch["h_type"].long().clamp(0, N_TYPES - 1).gather(1, pack_idx)
        h_src_chron = batch["h_src"].long().clamp(0, N_SRCS - 1).gather(1, pack_idx)
        h_cat_chron = batch["h_cat"].long().clamp(0, N_CATS - 1).gather(1, pack_idx)

        pair_mask = chron_valid[:, :-1] & ok_chron[:, 1:]
        pairs = pair_mask.nonzero(as_tuple=False)
        if pairs.shape[0] == 0:
            zero = (h_enc_chron.float() * 0.0).sum()
            return zero, {"gen_item": 0.0, "gen_type": 0.0, "gen_acc": 0.0, "gen_pairs": 0}

        if pairs.shape[0] > self.cfg.gen_pos:
            sel = torch.randperm(pairs.shape[0], device=device)[: self.cfg.gen_pos]
            pairs = pairs[sel]
        bi, pi = pairs[:, 0], pairs[:, 1]

        ys = h_enc_chron[bi, 1 + pi]
        tgt_type = h_type_chron[bi, pi + 1]
        tgt_src = h_src_chron[bi, pi + 1]
        tgt_cat = h_cat_chron[bi, pi + 1]
        tgt_eid = h_emb_chron[bi, pi + 1]
        tgt_emb = he_chron[bi, pi + 1].float()
        prev_emb = he_chron[bi, pi].float()
        ctx = self.type_emb(tgt_type) + self.src_emb(tgt_src)

        with torch.autocast(device.type, enabled=False):
            q = F.normalize(self.gen_q(torch.cat((ys.float(), ctx.float()), dim=-1)) + prev_emb, dim=-1, eps=1e-8)

            neg_idx = ok_chron.nonzero(as_tuple=False)
            if neg_idx.shape[0] > self.cfg.gen_neg:
                neg_idx = neg_idx[torch.randperm(neg_idx.shape[0], device=device)[: self.cfg.gen_neg]]
            neg_emb = he_chron[neg_idx[:, 0], neg_idx[:, 1]].float()
            neg_eid = h_emb_chron[neg_idx[:, 0], neg_idx[:, 1]]

            tau = self.gen_lt.float().clamp(math.log(0.01), 0.0).exp()
            lp = (q * tgt_emb).sum(dim=-1, keepdim=True) / tau
            ln = (q @ neg_emb.T) / tau
            same_neg = tgt_eid[:, None] == neg_eid[None, :]
            ln = ln.masked_fill(same_neg, -1e4)

            parts = [lp, ln]
            if self.cfg.gen_rand_neg > 0 and table.shape[0] > 2:
                k_rn = min(self.cfg.gen_rand_neg, int(table.shape[0]))
                r_ids = torch.randperm(int(table.shape[0]), device=device)[:k_rn]
                r_raw = table.index_select(0, r_ids).float()
                r_n = r_raw.norm(dim=-1)
                r_ok = r_n > 1e-6
                if bool(r_ok.any()):
                    r_ids = r_ids[r_ok]
                    r_vec = r_raw[r_ok] / r_n[r_ok].unsqueeze(-1)
                    lr = (q @ r_vec.T) / tau
                    lr = lr.masked_fill(tgt_eid[:, None] == r_ids[None, :], -1e4)
                    parts.append(lr)

            logits_gen = torch.cat(parts, dim=1)
            l_item = F.cross_entropy(logits_gen, torch.zeros(logits_gen.shape[0], dtype=torch.long, device=device))

            it = self.item_proj(tgt_emb.to(self.item_proj.weight.dtype)).float() + self.cat_emb(tgt_cat).float()
            l_type = F.cross_entropy(self.gen_t(torch.cat((ys.float(), it), dim=-1)), tgt_type)
            total_gen = l_item + self.cfg.gen_type_weight * l_type
            acc = float((logits_gen.argmax(dim=1) == 0).float().mean().detach())

        return total_gen, {
            "gen_item": float(l_item.detach()),
            "gen_type": float(l_type.detach()),
            "gen_acc": acc,
            "gen_pairs": int(pairs.shape[0]),
        }

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        table: torch.Tensor,
        *,
        include_pos_bias: bool = False,
        return_gen: bool = False,
    ) -> dict[str, torch.Tensor | list[torch.Tensor] | dict | None]:
        cm = batch["c_mask"]
        hm = batch["h_mask"]
        B, M = cm.shape
        device = cm.device

        hist_out = self.encode_history_causal(batch, table)
        h_ctx = hist_out["h_ctx"]
        seq_mask = hist_out["seq_mask"]

        ce, ce_valid, ce_raw_norm = self._gather_norm_emb(table, batch["c_emb"], cm)
        cos_gen_next = (ce * hist_out["q_next"].unsqueeze(1)).sum(dim=-1)
        cf_num_feats, n43_feats, cf_dot_feats = compute_candidate_explicit_features(
            ce, ce_valid, ce_raw_norm, hist_out["u_vec"], hist_out["he_pack"], hist_out["he_valid"],
            batch, cm, hm, cos_gen_next,
        )

        cx_raw = batch["c_x"].float()
        cx_fin = torch.isfinite(cx_raw) & cm.unsqueeze(-1)
        cx_val = torch.where(cx_fin, cx_raw, torch.zeros_like(cx_raw)).clamp(-6.0, 6.0)
        cand_dense = torch.cat((cf_num_feats, n43_feats, cx_val, cx_fin.float(), cf_dot_feats), dim=-1)

        c_cat = batch["c_cat"].long().clamp(0, N_CATS - 1)
        w_dtype = self.item_proj.weight.dtype
        c_tok = (
            self.item_proj(ce.to(w_dtype))
            + self.cat_emb(c_cat)
            + self.cand_dense_proj(cand_dense.to(w_dtype))
        )

        if self.use_cf and self.cf_cand_proj is not None and "c_cf" in batch:
            c_cf = F.normalize(batch["c_cf"].float(), dim=-1, eps=1e-8).to(w_dtype)
            c_cf_ok = batch["c_cf_mask"] & cm
            c_tok = c_tok + self.cf_cand_proj(c_cf).masked_fill(~c_cf_ok.unsqueeze(-1), 0.0)

        if self.use_physics and self.phys_dense_proj is not None:
            require("c_phys_norm" in batch and batch["c_phys_norm"] is not None, "model configured with --use-physics but batch lacks c_phys_norm")
            p_norm = batch["c_phys_norm"].float()
            p_fin = batch["c_phys_fin"].float() if "c_phys_fin" in batch else (torch.isfinite(p_norm) & cm.unsqueeze(-1)).float()
            p_safe = torch.where(torch.isfinite(p_norm), p_norm, torch.zeros_like(p_norm)).clamp(-6.0, 6.0)
            p_emb = self.phys_dense_proj(torch.cat((p_safe, p_fin), dim=-1).to(w_dtype))
            if self.phys_ple is not None and "c_phys_raw" in batch and self.phys_ple_cols.numel() > 0:
                p_ple_in = batch["c_phys_raw"].index_select(-1, self.phys_ple_cols)
                p_emb = p_emb + self.phys_ple(p_ple_in, cm)
            assert self.phys_gate is not None
            c_tok = c_tok + torch.sigmoid(self.phys_gate).to(c_tok.dtype) * p_emb

        c_init = self.cand_in_norm(c_tok).masked_fill(~cm.unsqueeze(-1), 0.0)

        c_meta = batch.get("_c_meta")
        if c_meta is None:
            c_meta = build_jagged_meta_from_mask(cm)
        hk_meta = batch.get("_hk_meta")
        if hk_meta is None:
            hk_meta = build_jagged_meta_from_mask(seq_mask)
        sum_meta = batch.get("_sum_meta")
        if sum_meta is None:
            sum_meta = JaggedMeta(
                flat_idx=torch.arange(B, dtype=torch.long, device=device),
                offsets=torch.arange(B + 1, dtype=torch.long, device=device),
                min_len=1,
                max_len=1,
                all_full=True,
            )

        with torch.autocast(device.type, enabled=False):
            mf = cm.float().unsqueeze(-1)
            cnt_m = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
            c_mean = (c_init.float() * mf).sum(dim=1, keepdim=True) / cnt_m
            log_m1 = torch.log1p(cnt_m) / 6.0
        c_summary = self.summary_in_proj(torch.cat((c_mean, log_m1), dim=-1).to(c_init.dtype))
        ctx_global = self.bridge_cross(c_summary, h_ctx, sum_meta, hk_meta)
        ctx_exp = ctx_global.expand(-1, M, -1)
        gate_b = torch.sigmoid(self.bridge_gate(torch.cat((c_init, ctx_exp), dim=-1)))
        c = (c_init + gate_b * self.bridge_out(ctx_exp)).masked_fill(~cm.unsqueeze(-1), 0.0)

        c = self.cand_hist_cross(c, h_ctx, cm, c_meta, hk_meta)

        nn_idx, nn_w, dup_max_cos = self._precompute_nn4_candidates(ce, ce_valid, cm)
        cat_bucket = torch.where(cm, c_cat, torch.full_like(c_cat, N_CATS))
        loop_scores: list[torch.Tensor] = []
        for loop_i in range(self.cfg.cand_loops):
            step_e = self.loop_step_emb.weight[loop_i].view(1, 1, self.d_model)
            c = (c + step_e).masked_fill(~cm.unsqueeze(-1), 0.0)
            c = (c + self.cand_self_attn(c, c_meta)).masked_fill(~cm.unsqueeze(-1), 0.0)
            c = self.cand_comp_ctx(c, cm, cat_bucket, nn_idx, nn_w, dup_max_cos)
            c = (c + self.cand_ffn(c)).masked_fill(~cm.unsqueeze(-1), 0.0)
            s_l = self.score_heads[loop_i](c).squeeze(-1).float().masked_fill(~cm, 0.0)
            loop_scores.append(s_l)

        click_logits = loop_scores[-1]

        pos_bias = None
        if include_pos_bias and self.training and self.pos_head is not None and "c_pos" in batch and batch["c_pos"] is not None:
            pos_bias = self.pos_head(batch["c_pos"], cm)

        gen_loss = None
        gen_stats = None
        if return_gen:
            gen_loss, gen_stats = self.compute_gen_loss(hist_out, batch, table)

        return {
            "click": click_logits,
            "loop_scores": loop_scores,
            "pos_bias": pos_bias,
            "gen_loss": gen_loss,
            "gen_stats": gen_stats,
            "hist_out": hist_out if not self.training else None,
        }


# ---------------------------------------------------------------------------
# Exact Multi-Click Listwise + LambdaNDCG + Direct KD + Active-KD Telemetry
# ---------------------------------------------------------------------------


def listwise_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """FP32-safe ListNet softmax cross-entropy for binary clicks matching n31/n32 exactly."""
    with torch.autocast(logits.device.type, enabled=False):
        s = logits.float()
        y = target.float() * mask.float()
        pos_cnt = y.sum(dim=1)
        valid_cnt = mask.float().sum(dim=1)
        keep = (pos_cnt > 0.0) & (pos_cnt < valid_cnt)
        if not bool(keep.any()):
            return (s * 0.0).sum()
        sa = s[keep].masked_fill(~mask[keep], -torch.inf)
        log_p = F.log_softmax(sa, dim=1).masked_fill(~mask[keep], 0.0)
        tgt = y[keep] / pos_cnt[keep].unsqueeze(1)
        return -(tgt * log_p).sum(dim=1).mean()


def kd_listwise_loss(
    logits: torch.Tensor,
    c_kd: torch.Tensor,
    mask: torch.Tensor,
    tau: float = 1.0,
    *,
    return_active_frac: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, float]:
    """FP32-safe teacher softmax cross-entropy matching src/nn_train.py (exp(c_kd/tau) / Z).

    Checks finiteness BEFORE clamping so +/-inf targets are masked cleanly rather than clamped.
    """
    with torch.autocast(logits.device.type, enabled=False):
        s = logits.float()
        raw_kd = c_kd.float()
        fin = mask & torch.isfinite(raw_kd)
        valid_cnt = fin.float().sum(dim=1)
        keep = valid_cnt >= 2.0
        active_frac = float(keep.float().mean().detach()) if keep.numel() > 0 else 0.0
        if not bool(keep.any()):
            zero = (s * 0.0).sum()
            return (zero, active_frac) if return_active_frac else zero
        t = torch.where(fin, raw_kd.clamp(-6.0, 6.0) / float(tau), torch.zeros_like(raw_kd))
        sa = s[keep].masked_fill(~fin[keep], -torch.inf)
        ta = t[keep].masked_fill(~fin[keep], -torch.inf)
        tgt = F.softmax(ta, dim=1)
        log_p = F.log_softmax(sa, dim=1).masked_fill(~fin[keep], 0.0)
        loss = -(tgt * log_p).sum(dim=1).mean()
        return (loss, active_frac) if return_active_frac else loss


def lambda_ndcg(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Exact binary multi-click LambdaNDCG (matching n29_multiclick.py in FP32)."""
    with torch.autocast(logits.device.type, enabled=False):
        s = logits.float()
        click = (target > 0) & mask
        rest = (target <= 0) & mask
        count = click.sum(dim=1)
        eligible = (count >= 2) & rest.any(dim=1)
        if not bool(eligible.any()):
            return (s * 0.0).sum()
        value = s[eligible]
        c_e, r_e, cnt_e = click[eligible], rest[eligible], count[eligible]
        length = value.shape[1]
        valid = c_e | r_e
        perm = value.detach().masked_fill(~valid, -torch.inf).argsort(dim=1, descending=True, stable=True)
        order = torch.empty_like(perm)
        ranks_t = torch.arange(length, device=value.device)
        order.scatter_(1, perm, ranks_t.unsqueeze(0).expand_as(order))
        discounts = 1.0 / torch.log2(ranks_t.float() + 2.0)
        idcg = discounts.cumsum(0)[cnt_e - 1].clamp_min(1e-8)
        d = discounts[order]
        pair = c_e[:, :, None] & r_e[:, None, :]
        weight = (d[:, :, None] - d[:, None, :]).abs() / idcg[:, None, None]
        v_safe = value.masked_fill(~valid, 0.0)
        margin = v_safe[:, :, None] - v_safe[:, None, :]
        loss = (F.softplus(-margin) * weight).masked_fill(~pair, 0.0)
        return (loss.sum(dim=(1, 2)) / pair.sum(dim=(1, 2)).float().sqrt().clamp_min(1.0)).mean()


def scheduled_kd_weight(step_1based: int, total_steps: int, kd_start: float, kd_end: float | None) -> float:
    """Linear KD weight schedule from kd_start (step=1) to kd_end (step=total_steps)."""
    if kd_end is None or total_steps <= 1:
        return float(kd_start)
    prog = min(max(float(step_1based - 1) / float(total_steps - 1), 0.0), 1.0)
    return float(kd_start + (kd_end - kd_start) * prog)


def compute_v4_loss(
    out: dict,
    batch: dict[str, torch.Tensor],
    *,
    kd_weight: float,
    gen_weight: float,
    kd_tau: float = 1.0,
    aux_loop_weight: float = 0.25,
    w2h_pos_scale: float = 0.25,
    pos_l2_weight: float = 1e-4,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact V4 loss with active-KD telemetry (kd_active_frac & kd_ratio)."""
    cm = batch["c_mask"]
    y = batch["c_y"].float()
    loop_scores: list[torch.Tensor] = out["loop_scores"]
    click = loop_scores[-1]
    pos_bias = out.get("pos_bias")

    if pos_bias is not None:
        is_w2h = batch.get("is_w2h")
        is_hcr = batch.get("is_high_conf_rand")
        if is_w2h is not None:
            scale = torch.where(
                is_w2h,
                torch.where(
                    is_hcr if is_hcr is not None else torch.ones_like(is_w2h),
                    torch.zeros_like(is_w2h, dtype=torch.float32),
                    torch.full_like(is_w2h, float(w2h_pos_scale), dtype=torch.float32),
                ),
                torch.ones_like(is_w2h, dtype=torch.float32),
            )
            eff_pos_bias = pos_bias * scale.unsqueeze(-1)
            if is_hcr is not None:
                low_w2h = (is_w2h & ~is_hcr).unsqueeze(-1)
                eff_pos_bias = torch.where(low_w2h, eff_pos_bias.clamp(-1.0, 1.0), eff_pos_bias)
        else:
            eff_pos_bias = pos_bias
    else:
        eff_pos_bias = None

    def _click_obj(s_raw: torch.Tensor) -> torch.Tensor:
        adj = s_raw if eff_pos_bias is None else (s_raw + eff_pos_bias)
        return listwise_loss(adj, y, cm) + 0.50 * lambda_ndcg(adj, y, cm)

    def _kd_obj(s_raw: torch.Tensor, *, with_frac: bool = False):
        return kd_listwise_loss(s_raw, batch["c_kd"], cm, tau=kd_tau, return_active_frac=with_frac)

    click_loss = _click_obj(click)
    click_loss_val = float(click_loss.detach())
    total = click_loss

    kd_loss_val = 0.0
    kd_active_frac = 0.0
    has_kd = kd_weight > 0.0 and "c_kd" in batch and batch["c_kd"] is not None
    if has_kd:
        kd_loss, kd_active_frac = _kd_obj(click, with_frac=True)
        total = total + kd_weight * kd_loss
        kd_loss_val = float(kd_loss.detach())
    kd_ratio = (float(kd_weight) * kd_loss_val) / max(click_loss_val, 1e-6) if has_kd else 0.0

    aux_val = 0.0
    if aux_loop_weight > 0.0 and len(loop_scores) > 1:
        aux_acc = click_loss.new_zeros(())
        for s_early in loop_scores[:-1]:
            part = _click_obj(s_early)
            if has_kd:
                part = part + kd_weight * _kd_obj(s_early, with_frac=False)
            aux_acc = aux_acc + part
        aux_acc = aux_acc / float(len(loop_scores) - 1)
        total = total + aux_loop_weight * aux_acc
        aux_val = float(aux_acc.detach())

    gen_loss_val = 0.0
    if gen_weight > 0.0 and out.get("gen_loss") is not None:
        gl = out["gen_loss"]
        total = total + gen_weight * gl
        gen_loss_val = float(gl.detach())

    pos_l2_val = 0.0
    if pos_bias is not None and pos_l2_weight > 0.0 and bool(cm.any()):
        pos_l2 = pos_bias[cm].pow(2).mean()
        total = total + pos_l2_weight * pos_l2
        pos_l2_val = float(pos_l2.detach())

    stats = {
        "total": float(total.detach()),
        "click": click_loss_val,
        "kd": kd_loss_val,
        "kd_weight": float(kd_weight),
        "kd_active_frac": float(kd_active_frac),
        "kd_ratio": float(kd_ratio),
        "gen": gen_loss_val,
        "aux_loop": aux_val,
        "pos_l2": pos_l2_val,
    }
    if out.get("gen_stats"):
        stats["gen_acc"] = float(out["gen_stats"].get("gen_acc", 0.0))
    return total, stats


# ---------------------------------------------------------------------------
# Data Loading: Pack2 + Raw Memmap + Multi-Shard Physics Loader & Alignment
# ---------------------------------------------------------------------------


PACK2_C_KEYS = ("c_emb", "c_cat", "c_f", "c_y", "c_pos", "item_id", "c_x")
PACK2_H_KEYS = ("h_emb", "h_type", "h_src", "h_cat")
PACK2_F_KEYS = ("feed_id", "u_emb")


def find_raw_root(inputs: Path) -> Path:
    for cand in (inputs / "avito-raw", inputs / "raw" / "competition", inputs / "data" / "competition", inputs):
        if (cand / "train" / "item_embeddings" / "data.meta").is_file() or (cand / "val" / "impressions").is_dir():
            return cand
    found = list(inputs.rglob("data.meta"))
    for p in found:
        if p.parent.name == "item_embeddings" and p.parent.parent.name in ("train", "val", "test"):
            return p.parent.parent.parent
    raise FileNotFoundError(f"Could not locate avito-raw root under {inputs}")


def open_train_embeddings(raw_root: Path) -> np.ndarray:
    base = raw_root / "train" / "item_embeddings"
    meta = json.loads((base / "data.meta").read_text(encoding="utf-8"))
    shape = tuple(int(x) for x in meta["shape"])
    return np.memmap(base / "data.memmap", dtype=np.int8, mode="r", shape=shape)


def open_pack2_train_shards(inputs: Path) -> dict[int, dict[str, np.ndarray]]:
    views: dict[int, dict[str, np.ndarray]] = {}
    for r in range(10):
        tag = f"avito-pack2-r{r}"
        hits = [p for p in inputs.rglob("c_off.npy") if tag in p.parts and (p.parent / "c_x.npy").is_file()]
        if not hits:
            continue
        require(len(hits) == 1, f"ambiguous pack2 shard {tag}: {hits}")
        d = hits[0].parent
        views[r] = {k: np.load(d / f"{k}.npy", mmap_mode="r", allow_pickle=False) for k in (*PACK2_F_KEYS, *PACK2_C_KEYS, *PACK2_H_KEYS, "c_off", "h_off")}
    require(len(views) > 0, f"no avito-pack2-r* shards found under {inputs}")
    return views


def close_pack2_views(views: dict[int, dict[str, np.ndarray]] | dict[str, np.ndarray]) -> None:
    for val in views.values():
        if isinstance(val, dict):
            for arr in val.values():
                close_memmap_safe(arr)
        else:
            close_memmap_safe(val)


def open_pack2_vt(inputs: Path, raw_root: Path, split: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
    hits = [p for p in inputs.rglob(f"{split}__c_off.npy")]
    if hits:
        d = hits[0].parent
        view = {}
        for f in d.glob(f"{split}__*.npy"):
            key = f.name[len(split) + 2 : -4]
            view[key] = np.load(f, mmap_mode="r", allow_pickle=False)
        table = view.pop("tab")
        return view, table

    local_dir = inputs / split
    if not (local_dir / "c_off.npy").is_file():
        cand = [p.parent for p in inputs.rglob("c_off.npy") if p.parent.name == split]
        require(len(cand) == 1, f"cannot find pack2 {split} directory under {inputs}")
        local_dir = cand[0]
    view = {f.stem: np.load(f, mmap_mode="r", allow_pickle=False) for f in local_dir.glob("*.npy")}
    base = raw_root / split / "item_embeddings"
    meta = json.loads((base / "data.meta").read_text(encoding="utf-8"))
    table = np.memmap(base / "data.memmap", dtype=np.int8, mode="r", shape=tuple(int(x) for x in meta["shape"]))
    return view, table


def read_vt_metadata(raw_root: Path, split: str, pack_feed_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    imp_dir = raw_root / split / "impressions"
    files = sorted(imp_dir.glob("*.parquet"))
    require(len(files) > 0, f"no parquet impressions found in {imp_dir}")
    df = pl.concat([pl.read_parquet(p, columns=["feed_id", "user_id", "timestamp"], parallel="none") for p in files]).sort("feed_id")
    fids = df["feed_id"].to_numpy()
    idx = np.searchsorted(fids, pack_feed_ids)
    require(bool(np.all(idx < len(fids))) and bool(np.array_equal(fids[idx], pack_feed_ids)), f"{split}: feed_id mismatch with raw parquet")
    return df["user_id"].to_numpy()[idx].astype(np.int64), df["timestamp"].to_numpy()[idx].astype(np.int64)


def _npz_array_shape(path: Path, member: str) -> tuple[int, ...]:
    """Read an .npy member shape directly from a .npz ZIP header without decompressing its payload."""
    with zipfile.ZipFile(path, "r") as zf:
        with zf.open(f"{member}.npy", "r") as fp:
            ver = np.lib.format.read_magic(fp)
            if ver == (1, 0):
                shape, _, _ = np.lib.format.read_array_header_1_0(fp)
            elif ver == (2, 0):
                shape, _, _ = np.lib.format.read_array_header_2_0(fp)
            else:
                shape, _, _ = np.lib.format._read_array_header(fp, ver)
    return tuple(int(x) for x in shape)


def load_physics_npz(path: Path) -> dict:
    """Load single-file physics NPZ (Val/Test or single Train file) with strict key validation."""
    require(path.is_file(), f"missing physics NPZ: {path}")
    with np.load(path, allow_pickle=False) as d:
        keys = set(d.files)
        x_key = next((k for k in ("X_phys", "X", "features", "phys") if k in keys), None)
        require(x_key is not None, f"{path.name}: expected X_phys / X / features array, got {sorted(keys)}")
        X = d[x_key]
        require(X.ndim == 2 and X.shape[0] > 0 and X.shape[1] > 0, f"{path.name}: invalid physics matrix shape {X.shape}")
        col_key = next((k for k in ("columns", "feature_names", "phys_columns") if k in keys), None)
        cols = tuple(str(c) for c in d[col_key]) if col_key is not None else tuple(f"phys_{j:02d}" for j in range(X.shape[1]))
        require(len(cols) == X.shape[1], f"{path.name}: column names length {len(cols)} != X width {X.shape[1]}")

        feed_id = d["feed_id"].astype(np.int32, copy=False)
        item_id = d["item_id"].astype(np.int32, copy=False)
        require(len(feed_id) == len(item_id) == len(X), f"{path.name}: row count mismatch")
        if "keys_sha256" in keys:
            require(str(d["keys_sha256"].item()) == key_sha(feed_id, item_id), f"{path.name}: keys_sha256 mismatch")

        if "feed_left" in keys and "feed_length" in keys:
            left = d["feed_left"].astype(np.int64, copy=False)
            length = d["feed_length"].astype(np.int32, copy=False)
        else:
            offs = feed_offsets_from_ids(feed_id)
            left = offs[:-1].astype(np.int64)
            length = np.diff(offs).astype(np.int32)

        n_feeds = len(left)
        uniq_fids = d["feed_ids_uniq"].astype(np.int64) if ("feed_ids_uniq" in keys and len(d["feed_ids_uniq"]) == n_feeds) else feed_id[left].astype(np.int64)
        require(len(np.unique(uniq_fids)) == n_feeds, f"{path.name}: non-contiguous or duplicate feed blocks")

        def _feed_bool(name_cands: tuple[str, ...]) -> np.ndarray | None:
            for nm in name_cands:
                if nm in keys:
                    arr = d[nm]
                    if len(arr) == n_feeds:
                        return arr.astype(bool)
                    if len(arr) == len(feed_id):
                        return arr[left].astype(bool)
            return None

        def _feed_float(name_cands: tuple[str, ...]) -> np.ndarray | None:
            for nm in name_cands:
                if nm in keys:
                    arr = d[nm]
                    if len(arr) == n_feeds:
                        return arr.astype(np.float32)
                    if len(arr) == len(feed_id):
                        return arr[left].astype(np.float32)
            return None

        is_w2h = _feed_bool(("is_w2h", "feed_is_w2h", "w2h_mask"))
        is_hcr = _feed_bool(("is_high_conf_rand", "feed_is_high_conf_rand", "high_conf_rand"))
        rand_prob = _feed_float(("rand_prob", "f_p", "w2h_prob"))
        if is_hcr is None and is_w2h is not None:
            is_hcr = (is_w2h & (rand_prob >= 0.80)) if rand_prob is not None else is_w2h.copy()

    return {
        "path": path,
        "sha256": sha256_file(path),
        "X": X,
        "columns": cols,
        "feed_id": feed_id,
        "item_id": item_id,
        "left": left,
        "length": length,
        "uniq_feed_id": uniq_fids,
        "is_w2h": is_w2h,
        "is_high_conf_rand": is_hcr,
    }


def _align_feed_bijection_numpy(pi_pack: np.ndarray, pi_phys: np.ndarray, q0: int, fid: int) -> np.ndarray:
    """Duplicate-item_id-safe exact 1-to-1 multiset bijection mapping pack2 items -> phys rows."""
    m = len(pi_pack)
    if np.array_equal(pi_pack, pi_phys):
        return np.arange(q0, q0 + m, dtype=np.int64)
    ord_p = np.argsort(pi_pack, kind="stable")
    ord_q = np.argsort(pi_phys, kind="stable")
    require(
        bool(np.array_equal(pi_pack[ord_p], pi_phys[ord_q])),
        f"item_id multiset mismatch on feed {fid}",
    )
    out = np.empty(m, dtype=np.int64)
    out[ord_p] = q0 + ord_q
    return out


if nb is not None:

    @nb.njit(cache=False)
    def _align_shard_feeds_nb(
        pack_coff: np.ndarray,
        pack_items: np.ndarray,
        local_fs: np.ndarray,
        p_left: np.ndarray,
        p_len: np.ndarray,
        p_items: np.ndarray,
        out_src_rows: np.ndarray,
        out_dst_offsets: np.ndarray,
    ) -> tuple[int, int]:
        """Numba-accelerated duplicate-safe exact 1-to-1 bijection alignment for one pack2 shard."""
        n_f = len(local_fs)
        for k in range(n_f):
            lf = local_fs[k]
            c0 = pack_coff[lf]
            c1 = pack_coff[lf + 1]
            m = c1 - c0
            q0 = p_left[k]
            qm = p_len[k]
            if m != qm:
                return k, 1
            d0 = out_dst_offsets[k]
            eq = True
            for j in range(m):
                if pack_items[c0 + j] != p_items[q0 + j]:
                    eq = False
                    break
            if eq:
                for j in range(m):
                    out_src_rows[d0 + j] = q0 + j
            else:
                pi_p = pack_items[c0:c1]
                pi_q = p_items[q0 : q0 + m]
                ord_p = np.argsort(pi_p, kind="mergesort")
                ord_q = np.argsort(pi_q, kind="mergesort")
                for j in range(m):
                    if pi_p[ord_p[j]] != pi_q[ord_q[j]]:
                        return k, 2
                for j in range(m):
                    out_src_rows[d0 + ord_p[j]] = q0 + ord_q[j]
        return -1, 0

else:  # pragma: no cover

    def _align_shard_feeds_nb(
        pack_coff: np.ndarray,
        pack_items: np.ndarray,
        local_fs: np.ndarray,
        p_left: np.ndarray,
        p_len: np.ndarray,
        p_items: np.ndarray,
        out_src_rows: np.ndarray,
        out_dst_offsets: np.ndarray,
    ) -> tuple[int, int]:
        for k in range(len(local_fs)):
            lf = int(local_fs[k])
            c0, c1 = int(pack_coff[lf]), int(pack_coff[lf + 1])
            m = c1 - c0
            q0, qm = int(p_left[k]), int(p_len[k])
            if m != qm:
                return k, 1
            d0 = int(out_dst_offsets[k])
            pi_p = pack_items[c0:c1]
            pi_q = p_items[q0 : q0 + m]
            if np.array_equal(pi_p, pi_q):
                out_src_rows[d0 : d0 + m] = np.arange(q0, q0 + m, dtype=out_src_rows.dtype)
            else:
                ord_p = np.argsort(pi_p, kind="stable")
                ord_q = np.argsort(pi_q, kind="stable")
                if not np.array_equal(pi_p[ord_p], pi_q[ord_q]):
                    return k, 2
                out_src_rows[d0 + ord_p] = (q0 + ord_q).astype(out_src_rows.dtype, copy=False)
        return -1, 0


def align_physics_to_pack2_view(phys: dict, view: dict[str, np.ndarray], *, require_full_coverage: bool) -> np.ndarray:
    """Align Val/Test physics rows strictly by exact (feed_id, item_id) multiset bijection."""
    pack_fids = view["feed_id"].astype(np.int64)
    pack_coff = view["c_off"]
    pack_items = view["item_id"].astype(np.int64)

    pf = phys["uniq_feed_id"]
    p_ord = np.argsort(pf)
    pf_sorted = pf[p_ord]

    pos = np.searchsorted(pf_sorted, pack_fids)
    matched = (pos < len(pf_sorted)) & (pf_sorted[np.minimum(pos, len(pf_sorted) - 1)] == pack_fids)
    if require_full_coverage:
        require(bool(matched.all()), f"{phys['path'].name}: missing {int((~matched).sum())} feeds from pack2 view")

    row_map = np.full(len(pack_items), -1, dtype=np.int64)
    p_left = phys["left"]
    p_len = phys["length"]
    p_items = phys["item_id"].astype(np.int64, copy=False)

    for f_i in np.flatnonzero(matched):
        p_f = int(p_ord[pos[f_i]])
        c0, c1 = int(pack_coff[f_i]), int(pack_coff[f_i + 1])
        q0, q1 = int(p_left[p_f]), int(p_left[p_f] + p_len[p_f])
        m = c1 - c0
        require(m == (q1 - q0), f"candidate length mismatch on feed {int(pack_fids[f_i])}: pack2={m} vs phys={q1-q0}")
        row_map[c0:c1] = _align_feed_bijection_numpy(pack_items[c0:c1], p_items[q0:q1], q0, int(pack_fids[f_i]))
    return row_map


def _sort_shard_paths(paths: list[Path]) -> list[Path]:
    def _key(p: Path) -> tuple[int, int, str]:
        m = SHARD_RE.search(p.name)
        if m:
            return (0, int(m.group(1)), p.name)
        return (1, 0, p.name)

    dedup = list({p.resolve(): p for p in paths}.values())
    return sorted(dedup, key=_key)


def _validate_shard_set(paths: list[Path], *, require_complete: bool) -> list[Path]:
    ordered = _sort_shard_paths(paths)
    require(len(ordered) > 0, "no train physics NPZ files resolved")
    for p in ordered:
        require(p.is_file(), f"train physics NPZ not found: {p}")
    matches = [SHARD_RE.search(p.name) for p in ordered]
    if all(m is not None for m in matches):
        ns = {int(m.group(2)) for m in matches if m is not None}
        require(len(ns) == 1, f"inconsistent shard totals in train physics files: {[p.name for p in ordered]}")
        n_total = next(iter(ns))
        idxs = [int(m.group(1)) for m in matches if m is not None]
        require(len(set(idxs)) == len(idxs), f"duplicate shard indices in train physics files: {[p.name for p in ordered]}")
        if require_complete:
            require(
                idxs == list(range(n_total)),
                f"incomplete train physics shard set: found {idxs}, expected 0..{n_total - 1}",
            )
    return ordered


def discover_train_physics_shards(args: argparse.Namespace) -> list[Path]:
    """Resolve 1-file OR multi-shard train physics NPZs via --pilot-npz, --physics-glob, or --physics-dir."""
    explicit_list = getattr(args, "pilot_npz", None)
    if explicit_list:
        if isinstance(explicit_list, (str, Path)):
            explicit_paths = [Path(explicit_list)]
        else:
            explicit_paths = [Path(p) for p in explicit_list]
        return _validate_shard_set(explicit_paths, require_complete=False)

    glob_spec = getattr(args, "physics_glob", None)
    if glob_spec:
        if args.physics_dir is not None and not os.path.isabs(glob_spec):
            hits = sorted(args.physics_dir.glob(glob_spec))
            if not hits:
                hits = [Path(s) for s in py_glob.glob(str(args.physics_dir / glob_spec), recursive=True)]
        else:
            hits = [Path(s) for s in py_glob.glob(glob_spec, recursive=True)]
        require(len(hits) > 0, f"--physics-glob {glob_spec!r} matched zero files")
        return _validate_shard_set(hits, require_complete=False)

    roots = [r for r in (args.physics_dir, args.inputs) if r is not None and r.is_dir()]
    for root in roots:
        sharded = [p for p in root.rglob("v4_pilot_train_s*of*.npz") if p.is_file()]
        if sharded:
            return _validate_shard_set(sharded, require_complete=True)
        single_direct = root / "v4_pilot_train.npz"
        if single_direct.is_file():
            return [single_direct]
        single_hits = [p for p in root.rglob("v4_pilot_train.npz") if p.is_file()]
        if single_hits:
            return [sorted(single_hits)[0]]
    return []


@dataclass
class FullRoster:
    """Canonical ascending-feed_id roster mapping every Train feed to pack2 + contiguous pack2-aligned phys_X slice."""

    shard_r: np.ndarray            # (N_unique,) int8
    local_f: np.ndarray            # (N_unique,) int32
    feed_id: np.ndarray            # (N_unique,) int64 (strictly ascending!)
    c_len: np.ndarray              # (N_unique,) int32
    h_len: np.ndarray              # (N_unique,) int32
    is_w2h: np.ndarray             # (N_unique,) bool
    is_high_conf_rand: np.ndarray  # (N_unique,) bool
    phys_row_start: np.ndarray     # (N_unique,) int64 -> contiguous slice [p0 : p0 + c_len[i]] in phys_X!


def _resolve_cache_paths(cache_spec: Path) -> tuple[Path, Path, Path]:
    if cache_spec.suffix.lower() in (".mmap", ".bin", ".dat"):
        cache_spec.parent.mkdir(parents=True, exist_ok=True)
        return cache_spec, cache_spec.with_suffix(".meta.json"), cache_spec.with_suffix(".roster.npz")
    cache_spec.mkdir(parents=True, exist_ok=True)
    return cache_spec / "phys_X.mmap", cache_spec / "phys_X.meta.json", cache_spec / "phys_X.roster.npz"


def _scan_shard_metadata(path: Path) -> dict:
    """Pass 1: read lightweight per-feed metadata from one shard without decompressing X."""
    with np.load(path, allow_pickle=False) as d:
        keys = set(d.files)
        x_key = next((k for k in ("X_phys", "X", "features", "phys") if k in keys), None)
        require(x_key is not None, f"{path.name}: expected X_phys / X / features array, got {sorted(keys)}")
        x_shape = _npz_array_shape(path, x_key)
        require(len(x_shape) == 2 and x_shape[0] > 0 and x_shape[1] > 0, f"{path.name}: invalid X shape {x_shape}")
        n_rows, n_phys = int(x_shape[0]), int(x_shape[1])

        col_key = next((k for k in ("columns", "feature_names", "phys_columns") if k in keys), None)
        cols = tuple(str(c) for c in d[col_key]) if col_key is not None else tuple(f"phys_{j:02d}" for j in range(n_phys))
        require(len(cols) == n_phys, f"{path.name}: column count {len(cols)} != X width {n_phys}")

        if "feed_ids_uniq" in keys and "feed_left" in keys and "feed_length" in keys:
            left = d["feed_left"].astype(np.int64, copy=False)
            length = d["feed_length"].astype(np.int32, copy=False)
            uniq_fids = d["feed_ids_uniq"].astype(np.int64, copy=False)
            require(
                len(left) == len(length) == len(uniq_fids) and int(length.sum()) == n_rows,
                f"{path.name}: feed_left/feed_length/feed_ids_uniq inconsistent with X rows {n_rows}",
            )
        else:
            f_row = d["feed_id"].astype(np.int32, copy=False)
            require(len(f_row) == n_rows, f"{path.name}: feed_id len {len(f_row)} != X rows {n_rows}")
            offs = feed_offsets_from_ids(f_row)
            left = offs[:-1].astype(np.int64)
            length = np.diff(offs).astype(np.int32)
            uniq_fids = f_row[left].astype(np.int64)
            del f_row

        n_feeds = len(uniq_fids)
        require(len(np.unique(uniq_fids)) == n_feeds, f"{path.name}: duplicate or non-contiguous feed blocks")

        def _feed_bool(cands: tuple[str, ...]) -> np.ndarray | None:
            for nm in cands:
                if nm in keys:
                    arr = d[nm]
                    if len(arr) == n_feeds:
                        return arr.astype(bool)
                    if len(arr) == n_rows:
                        return arr[left].astype(bool)
            return None

        def _feed_float(cands: tuple[str, ...]) -> np.ndarray | None:
            for nm in cands:
                if nm in keys:
                    arr = d[nm]
                    if len(arr) == n_feeds:
                        return arr.astype(np.float32)
                    if len(arr) == n_rows:
                        return arr[left].astype(np.float32)
            return None

        is_w2h = _feed_bool(("is_w2h", "feed_is_w2h", "w2h_mask"))
        is_hcr = _feed_bool(("is_high_conf_rand", "feed_is_high_conf_rand", "high_conf_rand"))
        rand_prob = _feed_float(("rand_prob", "f_p", "w2h_prob"))
        if is_hcr is None and is_w2h is not None:
            is_hcr = (is_w2h & (rand_prob >= 0.80)) if rand_prob is not None else is_w2h.copy()

    return {
        "path": path,
        "sha256": sha256_file(path),
        "bytes": int(path.stat().st_size),
        "x_key": x_key,
        "n_rows": n_rows,
        "n_phys": n_phys,
        "columns": cols,
        "left": left,
        "length": length,
        "uniq_feed_id": uniq_fids,
        "is_w2h": is_w2h,
        "is_high_conf_rand": is_hcr,
    }


def load_train_physics_and_roster(
    shard_paths: list[Path],
    train_views: dict[int, dict[str, np.ndarray]],
    *,
    use_physics: bool,
    w2h_feed_ids: np.ndarray | None = None,
    w2h_roster_sha: str | None = None,
    hl: int = 256,
    phys_mmap_cache: Path | None = None,
    phys_in_ram: bool = False,
    quiet: bool = False,
) -> tuple[FullRoster, np.ndarray | None, dict]:
    """Two-pass memory-efficient multi-shard physics loader + canonical pack2-aligned float16 memmap.

    - Peak anon RAM during 8-shard (246M x 24) load: ~2.0-2.5 GB (one shard at a time!).
    - Training anon RAM for roster + memmap: ~100 MB (ZERO 2 GB phys_row_map array!).
    - 100% bit-exact invariant between 1-file, 2-shard, and 8-shard splits!
    """
    t0 = time.monotonic()
    require(len(shard_paths) > 0, "load_train_physics_and_roster requires at least one shard path")

    # Fast cache check BEFORE Pass 1 when phys_mmap_cache is supplied and use_physics=True
    shard_sigs = [
        {"file": p.name, "bytes": int(p.stat().st_size), "sha256": sha256_file(p)}
        for p in shard_paths
    ]
    pack2_sig = {
        str(r): [
            int(len(v["feed_id"])),
            int(v["c_off"][-1]),
            int(v["item_id"][0]) if len(v["item_id"]) else 0,
            int(v["item_id"][-1]) if len(v["item_id"]) else 0,
        ]
        for r, v in sorted(train_views.items())
    }
    cache_sig = {
        "version": PHYS_CACHE_VERSION,
        "hl": int(hl),
        "w2h_roster_sha": w2h_roster_sha,
        "shards": shard_sigs,
        "pack2": pack2_sig,
    }

    cache_hit = False
    mmap_path = meta_path = roster_path = None
    if use_physics and phys_mmap_cache is not None:
        mmap_path, meta_path, roster_path = _resolve_cache_paths(phys_mmap_cache)
        if meta_path.is_file() and roster_path.is_file() and mmap_path.is_file():
            try:
                meta_disk = json.loads(meta_path.read_text(encoding="utf-8"))
                n_rows_d = int(meta_disk["total_rows"])
                n_phys_d = int(meta_disk["n_phys"])
                expected_bytes = n_rows_d * n_phys_d * 2
                if meta_disk.get("signature") == cache_sig and int(mmap_path.stat().st_size) == expected_bytes:
                    with np.load(roster_path, allow_pickle=False) as rd:
                        roster = FullRoster(
                            shard_r=rd["shard_r"].astype(np.int8),
                            local_f=rd["local_f"].astype(np.int32),
                            feed_id=rd["feed_id"].astype(np.int64),
                            c_len=rd["c_len"].astype(np.int32),
                            h_len=rd["h_len"].astype(np.int32),
                            is_w2h=rd["is_w2h"].astype(bool),
                            is_high_conf_rand=rd["is_high_conf_rand"].astype(bool),
                            phys_row_start=rd["phys_row_start"].astype(np.int64),
                        )
                    mm = np.memmap(mmap_path, dtype=np.float16, mode="r", shape=(n_rows_d, n_phys_d))
                    if phys_in_ram:
                        phys_X: np.ndarray | None = np.array(mm, copy=True)
                        close_memmap_safe(mm)
                        del mm
                    else:
                        phys_X = mm
                    cache_hit = True
                    info = {
                        "shards": shard_sigs,
                        "n_shards": len(shard_paths),
                        "total_feeds": int(len(roster.feed_id)),
                        "total_rows": n_rows_d,
                        "n_phys": n_phys_d,
                        "columns": tuple(meta_disk["columns"]),
                        "storage": "ram" if phys_in_ram else str(mmap_path),
                        "cache_hit": True,
                        "seconds": round(time.monotonic() - t0, 2),
                    }
                    if not quiet:
                        log(
                            f"V4_PHYS_CACHE_HIT shards={len(shard_paths)} feeds={info['total_feeds']:,} "
                            f"rows={n_rows_d:,} storage={info['storage']} ({info['seconds']}s)"
                        )
                    return roster, phys_X, info
            except Exception:
                cache_hit = False

    # --- Pass 1: Lightweight metadata scan across all shards (zero X decompression!) ---
    metas: list[dict] = []
    for idx_s, p in enumerate(shard_paths):
        m = _scan_shard_metadata(p)
        m["sha256"] = shard_sigs[idx_s]["sha256"]
        metas.append(m)

    columns = metas[0]["columns"]
    n_phys = metas[0]["n_phys"]
    for m in metas[1:]:
        require(m["columns"] == columns and m["n_phys"] == n_phys, f"column mismatch in {m['path'].name}")

    has_w2h_flags = [m["is_w2h"] is not None for m in metas]
    require(all(has_w2h_flags) or not any(has_w2h_flags), "mixed shards: some have is_w2h and some lack it")

    total_rows = int(sum(m["n_rows"] for m in metas))
    raw_fids = np.concatenate([m["uniq_feed_id"] for m in metas])
    raw_lens = np.concatenate([m["length"] for m in metas])
    n_u = int(len(raw_fids))

    # Sequential shard-concatenated destination row start for every feed in raw shard order
    raw_phys_row_start = np.empty(n_u, dtype=np.int64)
    if n_u > 0:
        raw_phys_row_start[0] = 0
        if n_u > 1:
            np.cumsum(raw_lens[:-1], dtype=np.int64, out=raw_phys_row_start[1:])

    # Canonical ascending feed_id sort (guarantees 100% bit-exact 1-file vs K-shard equivalence!)
    canon_ord = np.argsort(raw_fids, kind="stable")
    canon_fids = raw_fids[canon_ord]
    require(n_u <= 1 or bool(np.all(canon_fids[1:] > canon_fids[:-1])), "duplicate feed_id found across train physics shards!")
    canon_c_len_phys = raw_lens[canon_ord]
    canon_phys_row_start = raw_phys_row_start[canon_ord]

    if all(has_w2h_flags):
        raw_w2h = np.concatenate([m["is_w2h"] for m in metas])
        raw_hcr = np.concatenate([m["is_high_conf_rand"] for m in metas])
        canon_is_w2h = raw_w2h[canon_ord].astype(bool)
        canon_is_hcr = raw_hcr[canon_ord].astype(bool)
    else:
        canon_is_w2h = np.isin(canon_fids, w2h_feed_ids) if w2h_feed_ids is not None else np.zeros(n_u, dtype=bool)
        canon_is_hcr = canon_is_w2h.copy()

    # Match all N_feeds to avito-pack2-r0..r9 via vectorized searchsorted
    r_parts, lf_parts, fid_parts = [], [], []
    for r in sorted(train_views):
        fids_r = train_views[r]["feed_id"].astype(np.int64)
        r_parts.append(np.full(len(fids_r), r, dtype=np.int8))
        lf_parts.append(np.arange(len(fids_r), dtype=np.int32))
        fid_parts.append(fids_r)
    all_fids = np.concatenate(fid_parts)
    all_r = np.concatenate(r_parts)
    all_lf = np.concatenate(lf_parts)
    ord_all = np.argsort(all_fids)
    fids_sorted = all_fids[ord_all]

    pos = np.searchsorted(fids_sorted, canon_fids)
    ok = (pos < len(fids_sorted)) & (fids_sorted[np.minimum(pos, len(fids_sorted) - 1)] == canon_fids)
    require(bool(ok.all()), f"train physics shards contain {int((~ok).sum())} feeds missing from avito-pack2-r*")

    matched_idx = ord_all[pos]
    canon_shard_r = all_r[matched_idx]
    canon_local_f = all_lf[matched_idx]
    del all_fids, all_r, all_lf, ord_all, fids_sorted, pos, ok, matched_idx, r_parts, lf_parts, fid_parts

    # Vectorized pack2 c_len & h_len extraction per pack2 shard (takes ~0.05s for 3.14M feeds!)
    canon_c_len = np.empty(n_u, dtype=np.int32)
    canon_h_len = np.empty(n_u, dtype=np.int32)
    for r in sorted(train_views):
        sel = np.flatnonzero(canon_shard_r == r)
        if len(sel) == 0:
            continue
        lf_r = canon_local_f[sel]
        v = train_views[r]
        co = v["c_off"]
        ho = v["h_off"]
        canon_c_len[sel] = (co[lf_r + 1] - co[lf_r]).astype(np.int32)
        canon_h_len[sel] = np.minimum(ho[lf_r + 1] - ho[lf_r], hl).astype(np.int32)

    require(bool(np.array_equal(canon_c_len, canon_c_len_phys)), "pack2 vs physics feed candidate length mismatch!")

    # Map each raw shard feed index -> canonical slot for Pass 2 lookup
    inv_canon_ord = np.empty(n_u, dtype=np.int64)
    inv_canon_ord[canon_ord] = np.arange(n_u, dtype=np.int64)

    roster = FullRoster(
        shard_r=canon_shard_r,
        local_f=canon_local_f,
        feed_id=canon_fids,
        c_len=canon_c_len,
        h_len=canon_h_len,
        is_w2h=canon_is_w2h,
        is_high_conf_rand=canon_is_hcr,
        phys_row_start=canon_phys_row_start if use_physics else np.zeros(n_u, dtype=np.int64),
    )

    if not use_physics:
        info = {
            "shards": shard_sigs,
            "n_shards": len(shard_paths),
            "total_feeds": n_u,
            "total_rows": total_rows,
            "n_phys": 0,
            "columns": columns,
            "storage": "disabled_no_physics",
            "cache_hit": False,
            "seconds": round(time.monotonic() - t0, 2),
        }
        return roster, None, info

    # --- Pass 2: One-shard-at-a-time decompression, Numba duplicate-safe alignment, sequential float16 write ---
    pending_mmap: Path | None = None
    if phys_in_ram:
        phys_dst: np.ndarray = np.empty((total_rows, n_phys), dtype=np.float16)
    else:
        require(mmap_path is not None and meta_path is not None and roster_path is not None, "internal error: missing phys_mmap_cache path")
        pending_mmap = mmap_path.with_suffix(mmap_path.suffix + ".pending")
        phys_dst = np.memmap(pending_mmap, dtype=np.float16, mode="w+", shape=(total_rows, n_phys))

    feed_cursor = 0
    row_cursor = 0
    try:
        for s_idx, m in enumerate(metas):
            n_f_s = len(m["uniq_feed_id"])
            n_r_s = int(m["n_rows"])
            if n_f_s == 0:
                continue
            require(n_r_s < (1 << 31) - 1, f"shard {m['path'].name} exceeds int32 row indexing")

            t_s = time.monotonic()
            with np.load(m["path"], allow_pickle=False) as d:
                p_items = d["item_id"].astype(np.int32, copy=False)
                if "keys_sha256" in d.files:
                    p_feeds = d["feed_id"].astype(np.int32, copy=False)
                    require(
                        str(d["keys_sha256"].item()) == key_sha(p_feeds, p_items),
                        f"{m['path'].name}: keys_sha256 mismatch!",
                    )
                    del p_feeds
                X_shard = d[m["x_key"]]

            require(len(p_items) == n_r_s and X_shard.shape == (n_r_s, n_phys), f"{m['path'].name}: shape mismatch")

            # Compute exact shard-local src_rows[0..n_r_s-1] in pack2 candidate order via Numba kernel
            s_canon_slots = inv_canon_ord[feed_cursor : feed_cursor + n_f_s]
            s_shard_r = canon_shard_r[s_canon_slots]
            s_local_f = canon_local_f[s_canon_slots]
            s_dst_local = np.empty(n_f_s, dtype=np.int64)
            s_dst_local[0] = 0
            if n_f_s > 1:
                np.cumsum(m["length"][:-1], dtype=np.int64, out=s_dst_local[1:])

            src_rows = np.empty(n_r_s, dtype=np.int32)
            p_left_s = m["left"]
            p_len_s = m["length"]

            for r in sorted(train_views):
                sel_r = np.flatnonzero(s_shard_r == r)
                if len(sel_r) == 0:
                    continue
                v = train_views[r]
                bad_k, err_code = _align_shard_feeds_nb(
                    v["c_off"],
                    v["item_id"],
                    np.ascontiguousarray(s_local_f[sel_r], dtype=np.int32),
                    np.ascontiguousarray(p_left_s[sel_r], dtype=np.int64),
                    np.ascontiguousarray(p_len_s[sel_r], dtype=np.int32),
                    p_items,
                    src_rows,
                    np.ascontiguousarray(s_dst_local[sel_r], dtype=np.int64),
                )
                if bad_k >= 0:
                    bad_fid = int(m["uniq_feed_id"][sel_r[bad_k]])
                    why = "length mismatch" if err_code == 1 else "item_id multiset mismatch"
                    raise ValueError(f"{m['path'].name}: feed {bad_fid} failed pack2 alignment ({why})")

            # Sequential chunked write into NVMe memmap (or RAM array)
            for a in range(0, n_r_s, PHYS_COPY_CHUNK_ROWS):
                b = min(a + PHYS_COPY_CHUNK_ROWS, n_r_s)
                chunk = X_shard[src_rows[a:b]]
                if chunk.dtype != np.float16:
                    chunk = chunk.astype(np.float16, copy=False)
                phys_dst[row_cursor + a : row_cursor + b] = chunk

            feed_cursor += n_f_s
            row_cursor += n_r_s
            del X_shard, p_items, src_rows
            gc.collect()
            if not quiet and len(metas) > 1:
                log(
                    f"V4_PHYS_SHARD {s_idx + 1}/{len(metas)} {m['path'].name} "
                    f"feeds={n_f_s:,} rows={n_r_s:,} rss_mb={peak_rss_mb()} ({time.monotonic() - t_s:.1f}s)"
                )

        require(feed_cursor == n_u and row_cursor == total_rows, "shard ingestion cursor mismatch")

        if phys_in_ram:
            phys_X_out: np.ndarray = phys_dst
            storage_desc = "ram"
        else:
            assert isinstance(phys_dst, np.memmap) and pending_mmap is not None and mmap_path is not None and roster_path is not None and meta_path is not None
            phys_dst.flush()
            close_memmap_safe(phys_dst)
            del phys_dst
            pending_mmap.replace(mmap_path)

            pending_roster = roster_path.with_suffix(".pending")
            with pending_roster.open("wb") as f:
                np.savez(
                    f,
                    shard_r=roster.shard_r,
                    local_f=roster.local_f,
                    feed_id=roster.feed_id,
                    c_len=roster.c_len,
                    h_len=roster.h_len,
                    is_w2h=roster.is_w2h,
                    is_high_conf_rand=roster.is_high_conf_rand,
                    phys_row_start=roster.phys_row_start,
                )
            pending_roster.replace(roster_path)
            json_out(
                meta_path,
                {
                    "signature": cache_sig,
                    "total_feeds": n_u,
                    "total_rows": total_rows,
                    "n_phys": n_phys,
                    "columns": list(columns),
                    "dtype": "float16",
                    "aligned_to_pack2": True,
                },
            )
            phys_X_out = np.memmap(mmap_path, dtype=np.float16, mode="r", shape=(total_rows, n_phys))
            storage_desc = str(mmap_path)
    except BaseException:
        if not phys_in_ram:
            close_memmap_safe(phys_dst)
            if pending_mmap is not None and pending_mmap.exists():
                try:
                    pending_mmap.unlink()
                except OSError:
                    pass
        raise

    info = {
        "shards": shard_sigs,
        "n_shards": len(shard_paths),
        "total_feeds": n_u,
        "total_rows": total_rows,
        "n_phys": n_phys,
        "columns": columns,
        "storage": storage_desc,
        "cache_hit": False,
        "seconds": round(time.monotonic() - t0, 2),
    }
    if not quiet:
        log(
            f"V4_PHYS_READY shards={len(shard_paths)} feeds={n_u:,} rows={total_rows:,} "
            f"storage={storage_desc} rss_mb={peak_rss_mb()} ({info['seconds']}s)"
        )
    return roster, phys_X_out, info


def subset_roster_max_feeds(roster: FullRoster, max_feeds: int, seed: int) -> FullRoster:
    """Deterministically subsample max_feeds unique feeds while keeping canonical ascending feed_id order."""
    n_u = len(roster.feed_id)
    if max_feeds <= 0 or max_feeds >= n_u:
        return roster
    rng = np.random.default_rng(int(seed) + 17)
    keep = np.sort(rng.choice(n_u, size=int(max_feeds), replace=False))
    return FullRoster(
        shard_r=roster.shard_r[keep],
        local_f=roster.local_f[keep],
        feed_id=roster.feed_id[keep],
        c_len=roster.c_len[keep],
        h_len=roster.h_len[keep],
        is_w2h=roster.is_w2h[keep],
        is_high_conf_rand=roster.is_high_conf_rand[keep],
        phys_row_start=roster.phys_row_start[keep],
    )


def sample_canonical_phys_rows(
    roster: FullRoster,
    phys_X: np.ndarray,
    *,
    sample_rows: int = PHYS_FIT_SAMPLE_ROWS,
    seed: int = PILOT_SEED_DEFAULT,
) -> np.ndarray:
    """Sample up to sample_rows float32 rows in canonical (feed_id, pack2_pos) order (< 200 MB RAM).

    100% bit-exact invariant to shard partitioning AND reads sequentially from NVMe memmap!
    """
    n_u = len(roster.feed_id)
    require(n_u > 0, "empty roster for physics scaler/PLE fit")
    canon_off = np.r_[0, np.cumsum(roster.c_len, dtype=np.int64)]
    total_rows = int(canon_off[-1])
    k = min(int(sample_rows), total_rows)
    if k == total_rows:
        canon_idx = np.arange(total_rows, dtype=np.int64)
    else:
        rng = np.random.default_rng(seed)
        canon_idx = np.sort(rng.choice(total_rows, size=k, replace=False))

    f_slot = np.searchsorted(canon_off, canon_idx, side="right") - 1
    in_feed_pos = canon_idx - canon_off[f_slot]
    mm_rows = roster.phys_row_start[f_slot] + in_feed_pos

    # Sort by physical memmap offset for sequential NVMe read, then restore exact canonical order!
    io_ord = np.argsort(mm_rows, kind="stable")
    sub = np.empty((k, phys_X.shape[1]), dtype=np.float32)
    sub[io_ord] = np.asarray(phys_X[mm_rows[io_ord]], dtype=np.float32)
    return sub


def build_deterministic_epoch_batches(
    roster: FullRoster,
    *,
    w2h_repeat: int = 2,
    batch_feeds: int = 64,
    token_budget: int = 0,
    seed: int = PILOT_SEED_DEFAULT,
) -> list[np.ndarray]:
    """Build exact deterministic length-bucketed batch schedule (compact int32 indices)."""
    n_u = len(roster.feed_id)
    base_idx = np.arange(n_u, dtype=np.int32)
    if w2h_repeat > 1 and bool(roster.is_w2h.any()):
        w2h_idx = np.flatnonzero(roster.is_w2h).astype(np.int32)
        expanded = np.concatenate([base_idx, *[w2h_idx for _ in range(w2h_repeat - 1)]])
    else:
        expanded = base_idx

    rng = np.random.default_rng(seed)
    c_l = roster.c_len[expanded]
    h_l = roster.h_len[expanded]
    bucket = (h_l // 32).astype(np.int64) * 1000 + (c_l // 16).astype(np.int64)
    tie = rng.random(len(expanded))
    order = np.lexsort((tie, bucket))
    ordered = np.ascontiguousarray(expanded[order], dtype=np.int32)
    del expanded, bucket, tie, order

    batches: list[np.ndarray] = []
    if token_budget and token_budget > 0:
        c_ord = roster.c_len[ordered]
        h_ord = roster.h_len[ordered]
        cur_start = 0
        max_c = 0
        max_h = 0
        n_tot = len(ordered)
        for idx_pos in range(n_tot):
            ci = int(c_ord[idx_pos])
            hi = int(h_ord[idx_pos]) + 1
            nmc = ci if ci > max_c else max_c
            nmh = hi if hi > max_h else max_h
            cur_len = idx_pos - cur_start
            if cur_len > 0 and (cur_len >= batch_feeds or (cur_len + 1) * (nmc + nmh) > token_budget):
                batches.append(ordered[cur_start:idx_pos])
                cur_start = idx_pos
                max_c, max_h = ci, hi
            else:
                max_c, max_h = nmc, nmh
        if cur_start < n_tot:
            batches.append(ordered[cur_start:n_tot])
    else:
        for i in range(0, len(ordered), batch_feeds):
            batches.append(ordered[i : i + batch_feeds])

    perm_b = rng.permutation(len(batches))
    return [batches[int(k)] for k in perm_b]


# ---------------------------------------------------------------------------
# Fast Vectorized CPU Batch Staging & Async Prefetcher (Zero GPU-Sync Metadata!)
# ---------------------------------------------------------------------------


def _build_jagged_arrays_cpu(lens: np.ndarray, max_l: int) -> tuple[np.ndarray, np.ndarray, int, int, bool]:
    B = len(lens)
    min_l = int(lens.min())
    max_obs = int(lens.max())
    all_full = (min_l == max_l) and (max_obs == max_l)
    offsets = np.r_[0, np.cumsum(lens, dtype=np.int64)]
    tot = int(offsets[-1])
    if tot == 0:
        flat_idx = np.zeros(0, dtype=np.int64)
    else:
        rows = np.repeat(np.arange(B, dtype=np.int64), lens)
        cols = np.arange(tot, dtype=np.int64) - np.repeat(offsets[:-1], lens)
        flat_idx = rows * max_l + cols
    return flat_idx, offsets, min_l, max_obs, all_full


def stage_pilot_batch_cpu(
    roster: FullRoster,
    batch_slots: np.ndarray,
    train_views: dict[int, dict[str, np.ndarray]],
    train_table: np.ndarray,
    kd_arr: np.ndarray | None,
    kd_offsets: dict[int, int] | None,
    xmu: np.ndarray,
    xsd: np.ndarray,
    phys_X: np.ndarray | None,
    phys_scaler: RobustScaler | None,
    cf: CFStore | None,
    *,
    hl: int = 256,
    include_physics: bool = True,
    include_kd: bool = True,
    pin: bool = False,
) -> tuple[dict, torch.Tensor, dict | None]:
    """Assemble one padded Train batch on CPU using contiguous phys_X slices."""
    B = len(batch_slots)
    M = roster.c_len[batch_slots].astype(np.int64)
    Hn = roster.h_len[batch_slots].astype(np.int64)
    Mx = int(M.max())
    Hx = max(int(Hn.max()), 1)

    c_emb_orig = np.full((B, Mx), -1, dtype=np.int64)
    h_emb_orig = np.full((B, Hx), -1, dtype=np.int64)
    c_mask = np.zeros((B, Mx), dtype=bool)
    h_mask = np.zeros((B, Hx), dtype=bool)
    c_cat = np.zeros((B, Mx), dtype=np.int64)
    c_f = np.zeros((B, Mx, 5), dtype=np.float32)
    c_x = np.zeros((B, Mx, PACK2_XK), dtype=np.float32)
    c_y = np.zeros((B, Mx), dtype=np.float32)
    c_pos = np.full((B, Mx), -1, dtype=np.int16)
    c_kd = np.zeros((B, Mx), dtype=np.float32) if (include_kd and kd_arr is not None) else None

    h_cat = np.zeros((B, Hx), dtype=np.int64)
    h_type = np.zeros((B, Hx), dtype=np.int64)
    h_src = np.zeros((B, Hx), dtype=np.int64)
    u_emb = np.zeros((B, 128), dtype=np.float32)

    n_phys = phys_X.shape[1] if (include_physics and phys_X is not None) else 0
    c_phys_raw = np.zeros((B, Mx, n_phys), dtype=np.float32) if n_phys > 0 else None

    for b_i, slot in enumerate(batch_slots):
        s_i = int(slot)
        r = int(roster.shard_r[s_i])
        lf = int(roster.local_f[s_i])
        v = train_views[r]
        c0, c1 = int(v["c_off"][lf]), int(v["c_off"][lf + 1])
        m = c1 - c0
        c_mask[b_i, :m] = True
        c_emb_orig[b_i, :m] = v["c_emb"][c0:c1]
        c_cat[b_i, :m] = v["c_cat"][c0:c1]
        c_f[b_i, :m] = v["c_f"][c0:c1].astype(np.float32, copy=False)
        c_x[b_i, :m] = v["c_x"][c0:c1].astype(np.float32, copy=False)
        c_y[b_i, :m] = v["c_y"][c0:c1].astype(np.float32, copy=False)
        c_pos[b_i, :m] = v["c_pos"][c0:c1].astype(np.int16, copy=False)
        if c_kd is not None and kd_arr is not None and kd_offsets is not None:
            base = kd_offsets[r]
            c_kd[b_i, :m] = kd_arr[base + c0 : base + c1].astype(np.float32, copy=False)

        h0 = int(v["h_off"][lf])
        hl_i = int(Hn[b_i])
        if hl_i > 0:
            h1 = h0 + hl_i
            h_mask[b_i, :hl_i] = True
            h_emb_orig[b_i, :hl_i] = v["h_emb"][h0:h1]
            h_cat[b_i, :hl_i] = v["h_cat"][h0:h1]
            h_type[b_i, :hl_i] = v["h_type"][h0:h1]
            h_src[b_i, :hl_i] = v["h_src"][h0:h1]
        u_emb[b_i] = v["u_emb"][lf].astype(np.float32, copy=False)

        if c_phys_raw is not None and phys_X is not None:
            p0 = int(roster.phys_row_start[s_i])
            c_phys_raw[b_i, :m] = phys_X[p0 : p0 + m].astype(np.float32, copy=False)

    # Batch-vectorized c_x & physics scaling (exact parity with per-feed scaling; preserves NaNs in c_x!)
    with np.errstate(invalid="ignore", over="ignore"):
        c_x = np.where(c_mask[:, :, None], np.clip((c_x - xmu) / xsd, -6.0, 6.0), 0.0).astype(np.float32, copy=False)
        if c_phys_raw is not None:
            c_phys_fin = np.isfinite(c_phys_raw) & c_mask[:, :, None]
            if phys_scaler is not None:
                pn = np.where(c_phys_fin, (c_phys_raw - phys_scaler.median) / phys_scaler.scale, 0.0)
                c_phys_norm = np.clip(pn, -phys_scaler.clip, phys_scaler.clip).astype(np.float32, copy=False)
            else:
                c_phys_norm = np.where(c_phys_fin, np.clip(c_phys_raw, -6.0, 6.0), 0.0).astype(np.float32, copy=False)
        else:
            c_phys_fin = None
            c_phys_norm = None

    raw_cf_cpu = None
    if cf is not None:
        raw_cf_cpu = {
            "c": cf.raw_lookup(c_emb_orig, c_mask, "train"),
            "h": cf.raw_lookup(h_emb_orig, h_mask, "train"),
        }

    observed = np.unique(np.concatenate((c_emb_orig.ravel(), h_emb_orig.ravel())))
    known = (observed >= 0) & (observed < len(train_table))
    compact = np.zeros((len(observed), 128), dtype=np.int8)
    if known.any():
        compact[known] = train_table[observed[known]]
    c_emb_remapped = np.searchsorted(observed, c_emb_orig)
    h_emb_remapped = np.searchsorted(observed, h_emb_orig)

    c_flat_idx, c_offsets, c_min, c_max, c_all_full = _build_jagged_arrays_cpu(M, Mx)
    hk_lens = Hn + 1
    hk_flat_idx, hk_offsets, hk_min, hk_max, hk_all_full = _build_jagged_arrays_cpu(hk_lens, Hx + 1)

    def _t(arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(arr)
        return t.pin_memory() if pin else t

    payload: dict = {
        "c_emb": _t(c_emb_remapped),
        "h_emb": _t(h_emb_remapped),
        "c_mask": _t(c_mask),
        "h_mask": _t(h_mask),
        "c_cat": _t(c_cat),
        "c_f": _t(c_f),
        "c_x": _t(c_x),
        "c_y": _t(c_y),
        "c_pos": _t(c_pos),
        "h_cat": _t(h_cat),
        "h_type": _t(h_type),
        "h_src": _t(h_src),
        "u_emb": _t(u_emb),
        "is_w2h": _t(roster.is_w2h[batch_slots].copy()),
        "is_high_conf_rand": _t(roster.is_high_conf_rand[batch_slots].copy()),
        "c_mask_np": c_mask,
        "h_mask_np": h_mask,
        "_c_jagged_cpu": (_t(c_flat_idx), _t(c_offsets), c_min, c_max, c_all_full),
        "_hk_jagged_cpu": (_t(hk_flat_idx), _t(hk_offsets), hk_min, hk_max, hk_all_full),
    }
    if c_kd is not None:
        payload["c_kd"] = _t(c_kd)
    if c_phys_raw is not None and c_phys_norm is not None and c_phys_fin is not None:
        payload["c_phys_raw"] = _t(c_phys_raw)
        payload["c_phys_norm"] = _t(c_phys_norm)
        payload["c_phys_fin"] = _t(c_phys_fin)
    compact_t = _t(compact)
    return payload, compact_t, raw_cf_cpu


def stage_vt_batch_cpu(
    view: dict[str, np.ndarray],
    ids: np.ndarray,
    table: np.ndarray,
    xmu: np.ndarray,
    xsd: np.ndarray,
    phys_X: np.ndarray | None,
    phys_row_map: np.ndarray | None,
    phys_scaler: RobustScaler | None,
    cf: CFStore | None,
    split: str,
    *,
    hl: int = 256,
    include_physics: bool = True,
    pin: bool = False,
) -> tuple[dict, torch.Tensor, dict | None]:
    """Assemble one Val/Test inference batch on CPU (NEVER includes c_pos, c_y, or c_kd!)."""
    B = len(ids)
    co, ho = view["c_off"], view["h_off"]
    M = (co[ids + 1] - co[ids]).astype(np.int64)
    Hn = np.minimum(ho[ids + 1] - ho[ids], hl).astype(np.int64)
    Mx = int(M.max())
    Hx = max(int(Hn.max()), 1)

    c_emb_orig = np.full((B, Mx), -1, dtype=np.int64)
    h_emb_orig = np.full((B, Hx), -1, dtype=np.int64)
    c_mask = np.zeros((B, Mx), dtype=bool)
    h_mask = np.zeros((B, Hx), dtype=bool)
    c_cat = np.zeros((B, Mx), dtype=np.int64)
    c_f = np.zeros((B, Mx, 5), dtype=np.float32)
    c_x = np.zeros((B, Mx, PACK2_XK), dtype=np.float32)
    h_cat = np.zeros((B, Hx), dtype=np.int64)
    h_type = np.zeros((B, Hx), dtype=np.int64)
    h_src = np.zeros((B, Hx), dtype=np.int64)
    u_emb = view["u_emb"][ids].astype(np.float32, copy=True)

    n_phys = phys_X.shape[1] if (include_physics and phys_X is not None and phys_row_map is not None) else 0
    c_phys_raw = np.zeros((B, Mx, n_phys), dtype=np.float32) if n_phys > 0 else None

    for b_i, fid_i in enumerate(ids):
        lf = int(fid_i)
        c0, c1 = int(co[lf]), int(co[lf + 1])
        m = c1 - c0
        c_mask[b_i, :m] = True
        c_emb_orig[b_i, :m] = view["c_emb"][c0:c1]
        c_cat[b_i, :m] = view["c_cat"][c0:c1]
        c_f[b_i, :m] = view["c_f"][c0:c1].astype(np.float32, copy=False)
        c_x[b_i, :m] = view["c_x"][c0:c1].astype(np.float32, copy=False)
        h0 = int(ho[lf])
        hl_i = int(Hn[b_i])
        if hl_i > 0:
            h1 = h0 + hl_i
            h_mask[b_i, :hl_i] = True
            h_emb_orig[b_i, :hl_i] = view["h_emb"][h0:h1]
            h_cat[b_i, :hl_i] = view["h_cat"][h0:h1]
            h_type[b_i, :hl_i] = view["h_type"][h0:h1]
            h_src[b_i, :hl_i] = view["h_src"][h0:h1]
        if c_phys_raw is not None and phys_X is not None and phys_row_map is not None:
            p_rows = phys_row_map[c0:c1]
            c_phys_raw[b_i, :m] = phys_X[p_rows].astype(np.float32, copy=False)

    with np.errstate(invalid="ignore", over="ignore"):
        c_x = np.where(c_mask[:, :, None], np.clip((c_x - xmu) / xsd, -6.0, 6.0), 0.0).astype(np.float32, copy=False)
        if c_phys_raw is not None:
            c_phys_fin = np.isfinite(c_phys_raw) & c_mask[:, :, None]
            if phys_scaler is not None:
                pn = np.where(c_phys_fin, (c_phys_raw - phys_scaler.median) / phys_scaler.scale, 0.0)
                c_phys_norm = np.clip(pn, -phys_scaler.clip, phys_scaler.clip).astype(np.float32, copy=False)
            else:
                c_phys_norm = np.where(c_phys_fin, np.clip(c_phys_raw, -6.0, 6.0), 0.0).astype(np.float32, copy=False)
        else:
            c_phys_fin = None
            c_phys_norm = None

    raw_cf_cpu = None
    if cf is not None:
        raw_cf_cpu = {
            "c": cf.raw_lookup(c_emb_orig, c_mask, split),
            "h": cf.raw_lookup(h_emb_orig, h_mask, split),
        }

    observed = np.unique(np.concatenate((c_emb_orig.ravel(), h_emb_orig.ravel())))
    known = (observed >= 0) & (observed < len(table))
    compact = np.zeros((len(observed), 128), dtype=np.int8)
    if known.any():
        compact[known] = table[observed[known]]
    c_emb_remapped = np.searchsorted(observed, c_emb_orig)
    h_emb_remapped = np.searchsorted(observed, h_emb_orig)

    c_flat_idx, c_offsets, c_min, c_max, c_all_full = _build_jagged_arrays_cpu(M, Mx)
    hk_lens = Hn + 1
    hk_flat_idx, hk_offsets, hk_min, hk_max, hk_all_full = _build_jagged_arrays_cpu(hk_lens, Hx + 1)

    def _t(arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(arr)
        return t.pin_memory() if pin else t

    payload: dict = {
        "c_emb": _t(c_emb_remapped),
        "h_emb": _t(h_emb_remapped),
        "c_mask": _t(c_mask),
        "h_mask": _t(h_mask),
        "c_cat": _t(c_cat),
        "c_f": _t(c_f),
        "c_x": _t(c_x),
        "h_cat": _t(h_cat),
        "h_type": _t(h_type),
        "h_src": _t(h_src),
        "u_emb": _t(u_emb),
        "c_mask_np": c_mask,
        "h_mask_np": h_mask,
        "_c_jagged_cpu": (_t(c_flat_idx), _t(c_offsets), c_min, c_max, c_all_full),
        "_hk_jagged_cpu": (_t(hk_flat_idx), _t(hk_offsets), hk_min, hk_max, hk_all_full),
    }
    if c_phys_raw is not None and c_phys_norm is not None and c_phys_fin is not None:
        payload["c_phys_raw"] = _t(c_phys_raw)
        payload["c_phys_norm"] = _t(c_phys_norm)
        payload["c_phys_fin"] = _t(c_phys_fin)
    return payload, _t(compact), raw_cf_cpu


def move_staged_to_device(
    payload: dict,
    compact_t: torch.Tensor,
    raw_cf_cpu: dict | None,
    cf: CFStore | None,
    device: torch.device,
) -> tuple[dict, torch.Tensor]:
    staged: dict = {}
    for k, v in payload.items():
        if k in ("_c_jagged_cpu", "_hk_jagged_cpu"):
            continue
        if isinstance(v, torch.Tensor):
            staged[k] = v.to(device, non_blocking=True)
        else:
            staged[k] = v
    cf_idx, c_off, c_min, c_max, c_all = payload["_c_jagged_cpu"]
    staged["_c_meta"] = JaggedMeta(
        flat_idx=cf_idx.to(device, non_blocking=True),
        offsets=c_off.to(device, non_blocking=True),
        min_len=c_min,
        max_len=c_max,
        all_full=c_all,
    )
    hk_idx, hk_off, hk_min, hk_max, hk_all = payload["_hk_jagged_cpu"]
    staged["_hk_meta"] = JaggedMeta(
        flat_idx=hk_idx.to(device, non_blocking=True),
        offsets=hk_off.to(device, non_blocking=True),
        min_len=hk_min,
        max_len=hk_max,
        all_full=hk_all,
    )
    B = int(staged["c_mask"].shape[0])
    staged["_sum_meta"] = JaggedMeta(
        flat_idx=torch.arange(B, dtype=torch.long, device=device),
        offsets=torch.arange(B + 1, dtype=torch.long, device=device),
        min_len=1,
        max_len=1,
        all_full=True,
    )
    table_dev = compact_t.to(device, non_blocking=True)
    attach_online_cf(cf, raw_cf_cpu, staged, table_dev)
    return staged, table_dev


# ---------------------------------------------------------------------------
# Self-Supervised Val+Test History Pool (STRICTLY ZERO Labels / Candidates!)
# ---------------------------------------------------------------------------


class VTHistoryPool:
    """History-only Val + Test view for unsupervised test-window GEN adaptation.

    Structurally holds ONLY history & user arrays (h_off, h_emb, h_cat, h_type, h_src, u_emb)
    and 128d item embedding tables. NEVER holds a reference to val["c_y"] or any candidate fields!
    """

    HIST_KEYS = ("h_off", "h_emb", "h_cat", "h_type", "h_src", "u_emb")

    def __init__(
        self,
        val_view: dict[str, np.ndarray],
        val_table: np.ndarray,
        test_view: dict[str, np.ndarray],
        test_table: np.ndarray,
        *,
        hl: int = 256,
    ):
        self.hl = int(hl)
        self.views: dict[str, dict[str, np.ndarray]] = {
            "val": {k: val_view[k] for k in self.HIST_KEYS},
            "test": {k: test_view[k] for k in self.HIST_KEYS},
        }
        self.tables: dict[str, np.ndarray] = {
            "val": val_table,
            "test": test_table,
        }
        self.h_lens: dict[str, np.ndarray] = {}
        self.eligible_ids: dict[str, np.ndarray] = {}
        for sp in ("val", "test"):
            ho = self.views[sp]["h_off"]
            hl_arr = np.minimum(np.diff(ho), self.hl).astype(np.int32)
            self.h_lens[sp] = hl_arr
            self.eligible_ids[sp] = np.flatnonzero(hl_arr >= 2).astype(np.int32)

        self.val_feeds = int(len(self.h_lens["val"]))
        self.test_feeds = int(len(self.h_lens["test"]))
        self.total_feeds = self.val_feeds + self.test_feeds
        self.eligible_val_feeds = int(len(self.eligible_ids["val"]))
        self.eligible_test_feeds = int(len(self.eligible_ids["test"]))
        self.eligible_total_feeds = self.eligible_val_feeds + self.eligible_test_feeds
        self.total_transitions = int(
            sum(int(np.maximum(self.h_lens[sp] - 1, 0).sum()) for sp in ("val", "test"))
        )

    def build_batches(self, batch_feeds: int, seed: int) -> list[tuple[str, np.ndarray]]:
        """Build deterministic length-bucketed homogeneous-split Val+Test history batches."""
        rng = np.random.default_rng(int(seed))
        bs = max(1, int(batch_feeds))
        batches: list[tuple[str, np.ndarray]] = []
        for sp in ("val", "test"):
            elig = self.eligible_ids[sp]
            if len(elig) == 0:
                continue
            hl_e = self.h_lens[sp][elig]
            bucket = (hl_e // 32).astype(np.int64)
            tie = rng.random(len(elig))
            ord_e = elig[np.lexsort((tie, bucket))]
            for i in range(0, len(ord_e), bs):
                batches.append((sp, np.ascontiguousarray(ord_e[i : i + bs], dtype=np.int32)))
        require(len(batches) > 0, "VTHistoryPool has zero feeds with h_len >= 2 for GEN adaptation")
        perm = rng.permutation(len(batches))
        return [batches[int(k)] for k in perm]


def stage_vt_history_gen_batch_cpu(
    pool: VTHistoryPool,
    split: str,
    ids: np.ndarray,
    cf: CFStore | None,
    *,
    hl: int = 256,
    pin: bool = False,
) -> tuple[dict, torch.Tensor, dict | None]:
    """Assemble one history-only Val or Test batch for unsupervised GEN (ZERO labels/candidates!)."""
    view = pool.views[split]
    table = pool.tables[split]
    ho = view["h_off"]
    B = len(ids)
    Hn = np.minimum(ho[ids + 1] - ho[ids], hl).astype(np.int64)
    Hx = max(int(Hn.max()), 1)

    h_emb_orig = np.full((B, Hx), -1, dtype=np.int64)
    h_mask = np.zeros((B, Hx), dtype=bool)
    h_cat = np.zeros((B, Hx), dtype=np.int64)
    h_type = np.zeros((B, Hx), dtype=np.int64)
    h_src = np.zeros((B, Hx), dtype=np.int64)
    u_emb = view["u_emb"][ids].astype(np.float32, copy=True)

    for b_i, fid_i in enumerate(ids):
        lf = int(fid_i)
        h0 = int(ho[lf])
        hl_i = int(Hn[b_i])
        if hl_i > 0:
            h1 = h0 + hl_i
            h_mask[b_i, :hl_i] = True
            h_emb_orig[b_i, :hl_i] = view["h_emb"][h0:h1]
            h_cat[b_i, :hl_i] = view["h_cat"][h0:h1]
            h_type[b_i, :hl_i] = view["h_type"][h0:h1]
            h_src[b_i, :hl_i] = view["h_src"][h0:h1]

    raw_cf_cpu = None
    if cf is not None:
        raw_cf_cpu = {"h": cf.raw_lookup(h_emb_orig, h_mask, split)}

    observed = np.unique(h_emb_orig.ravel())
    known = (observed >= 0) & (observed < len(table))
    compact = np.zeros((len(observed), 128), dtype=np.int8)
    if known.any():
        compact[known] = table[observed[known]]
    h_emb_remapped = np.searchsorted(observed, h_emb_orig)

    def _t(arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(arr)
        return t.pin_memory() if pin else t

    payload: dict = {
        "h_emb": _t(h_emb_remapped),
        "h_mask": _t(h_mask),
        "h_cat": _t(h_cat),
        "h_type": _t(h_type),
        "h_src": _t(h_src),
        "u_emb": _t(u_emb),
        "h_mask_np": h_mask,
    }
    require(
        "c_y" not in payload and "c_emb" not in payload and "c_pos" not in payload,
        "CRITICAL: candidate or label key entered VT history-only GEN batch!",
    )
    return payload, _t(compact), raw_cf_cpu


def move_vt_history_to_device(
    payload: dict,
    compact_t: torch.Tensor,
    raw_cf_cpu: dict | None,
    cf: CFStore | None,
    device: torch.device,
) -> tuple[dict, torch.Tensor]:
    """Move a history-only VT GEN batch to device and attach online history CF (zero candidates)."""
    staged: dict = {}
    for k, v in payload.items():
        if isinstance(v, torch.Tensor):
            staged[k] = v.to(device, non_blocking=True)
        else:
            staged[k] = v
    table_dev = compact_t.to(device, non_blocking=True)
    attach_online_cf(cf, raw_cf_cpu, staged, table_dev)
    return staged, table_dev


def stage_train_infer_batch_cpu(
    roster: FullRoster,
    batch_slots: np.ndarray,
    train_views: dict[int, dict[str, np.ndarray]],
    train_table: np.ndarray,
    xmu: np.ndarray,
    xsd: np.ndarray,
    phys_X: np.ndarray | None,
    phys_scaler: RobustScaler | None,
    cf: CFStore | None,
    *,
    hl: int = 256,
    include_physics: bool = True,
    pin: bool = False,
) -> tuple[dict, torch.Tensor, dict | None]:
    """Assemble one inference-only Train batch (NEVER includes c_pos, c_y, or c_kd!)."""
    B = len(batch_slots)
    M = roster.c_len[batch_slots].astype(np.int64)
    Hn = roster.h_len[batch_slots].astype(np.int64)
    Mx = int(M.max())
    Hx = max(int(Hn.max()), 1)

    c_emb_orig = np.full((B, Mx), -1, dtype=np.int64)
    h_emb_orig = np.full((B, Hx), -1, dtype=np.int64)
    c_mask = np.zeros((B, Mx), dtype=bool)
    h_mask = np.zeros((B, Hx), dtype=bool)
    c_cat = np.zeros((B, Mx), dtype=np.int64)
    c_f = np.zeros((B, Mx, 5), dtype=np.float32)
    c_x = np.zeros((B, Mx, PACK2_XK), dtype=np.float32)
    h_cat = np.zeros((B, Hx), dtype=np.int64)
    h_type = np.zeros((B, Hx), dtype=np.int64)
    h_src = np.zeros((B, Hx), dtype=np.int64)
    u_emb = np.zeros((B, 128), dtype=np.float32)

    n_phys = phys_X.shape[1] if (include_physics and phys_X is not None) else 0
    c_phys_raw = np.zeros((B, Mx, n_phys), dtype=np.float32) if n_phys > 0 else None

    for b_i, slot in enumerate(batch_slots):
        s_i = int(slot)
        r = int(roster.shard_r[s_i])
        lf = int(roster.local_f[s_i])
        v = train_views[r]
        c0, c1 = int(v["c_off"][lf]), int(v["c_off"][lf + 1])
        m = c1 - c0
        c_mask[b_i, :m] = True
        c_emb_orig[b_i, :m] = v["c_emb"][c0:c1]
        c_cat[b_i, :m] = v["c_cat"][c0:c1]
        c_f[b_i, :m] = v["c_f"][c0:c1].astype(np.float32, copy=False)
        c_x[b_i, :m] = v["c_x"][c0:c1].astype(np.float32, copy=False)
        h0 = int(v["h_off"][lf])
        hl_i = int(Hn[b_i])
        if hl_i > 0:
            h1 = h0 + hl_i
            h_mask[b_i, :hl_i] = True
            h_emb_orig[b_i, :hl_i] = v["h_emb"][h0:h1]
            h_cat[b_i, :hl_i] = v["h_cat"][h0:h1]
            h_type[b_i, :hl_i] = v["h_type"][h0:h1]
            h_src[b_i, :hl_i] = v["h_src"][h0:h1]
        u_emb[b_i] = v["u_emb"][lf].astype(np.float32, copy=False)
        if c_phys_raw is not None and phys_X is not None:
            p0 = int(roster.phys_row_start[s_i])
            c_phys_raw[b_i, :m] = phys_X[p0 : p0 + m].astype(np.float32, copy=False)

    with np.errstate(invalid="ignore", over="ignore"):
        c_x = np.where(c_mask[:, :, None], np.clip((c_x - xmu) / xsd, -6.0, 6.0), 0.0).astype(np.float32, copy=False)
        if c_phys_raw is not None:
            c_phys_fin = np.isfinite(c_phys_raw) & c_mask[:, :, None]
            if phys_scaler is not None:
                pn = np.where(c_phys_fin, (c_phys_raw - phys_scaler.median) / phys_scaler.scale, 0.0)
                c_phys_norm = np.clip(pn, -phys_scaler.clip, phys_scaler.clip).astype(np.float32, copy=False)
            else:
                c_phys_norm = np.where(c_phys_fin, np.clip(c_phys_raw, -6.0, 6.0), 0.0).astype(np.float32, copy=False)
        else:
            c_phys_fin = None
            c_phys_norm = None

    raw_cf_cpu = None
    if cf is not None:
        raw_cf_cpu = {
            "c": cf.raw_lookup(c_emb_orig, c_mask, "train"),
            "h": cf.raw_lookup(h_emb_orig, h_mask, "train"),
        }

    observed = np.unique(np.concatenate((c_emb_orig.ravel(), h_emb_orig.ravel())))
    known = (observed >= 0) & (observed < len(train_table))
    compact = np.zeros((len(observed), 128), dtype=np.int8)
    if known.any():
        compact[known] = train_table[observed[known]]
    c_emb_remapped = np.searchsorted(observed, c_emb_orig)
    h_emb_remapped = np.searchsorted(observed, h_emb_orig)

    c_flat_idx, c_offsets, c_min, c_max, c_all_full = _build_jagged_arrays_cpu(M, Mx)
    hk_lens = Hn + 1
    hk_flat_idx, hk_offsets, hk_min, hk_max, hk_all_full = _build_jagged_arrays_cpu(hk_lens, Hx + 1)

    def _t(arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(arr)
        return t.pin_memory() if pin else t

    payload: dict = {
        "c_emb": _t(c_emb_remapped),
        "h_emb": _t(h_emb_remapped),
        "c_mask": _t(c_mask),
        "h_mask": _t(h_mask),
        "c_cat": _t(c_cat),
        "c_f": _t(c_f),
        "c_x": _t(c_x),
        "h_cat": _t(h_cat),
        "h_type": _t(h_type),
        "h_src": _t(h_src),
        "u_emb": _t(u_emb),
        "c_mask_np": c_mask,
        "h_mask_np": h_mask,
        "_c_jagged_cpu": (_t(c_flat_idx), _t(c_offsets), c_min, c_max, c_all_full),
        "_hk_jagged_cpu": (_t(hk_flat_idx), _t(hk_offsets), hk_min, hk_max, hk_all_full),
    }
    if c_phys_raw is not None and c_phys_norm is not None and c_phys_fin is not None:
        payload["c_phys_raw"] = _t(c_phys_raw)
        payload["c_phys_norm"] = _t(c_phys_norm)
        payload["c_phys_fin"] = _t(c_phys_fin)
    require(
        "c_y" not in payload and "c_pos" not in payload and "c_kd" not in payload,
        "CRITICAL: label or position field entered Train inference batch!",
    )
    return payload, _t(compact), raw_cf_cpu


class AsyncBatchPrefetcher:
    """Overlap CPU pack2 gather + compact table build with GPU BF16 FlashAttention-2 steps."""

    def __init__(self, batch_list: list[np.ndarray], stage_fn, max_prefetch: int = 3):
        self.batch_list = batch_list
        self.stage_fn = stage_fn
        self.max_prefetch = max(1, int(max_prefetch))

    def __iter__(self):
        if self.max_prefetch <= 1:
            for i, ids in enumerate(self.batch_list):
                yield i, self.stage_fn(ids)
            return
        q: queue.Queue = queue.Queue(maxsize=self.max_prefetch)
        err: list[BaseException] = []
        stop = threading.Event()

        def producer() -> None:
            try:
                for i, ids in enumerate(self.batch_list):
                    if stop.is_set():
                        break
                    item = self.stage_fn(ids)
                    q.put((i, item))
            except BaseException as exc:  # noqa: BLE001
                err.append(exc)
            finally:
                q.put(None)

        th = threading.Thread(target=producer, daemon=True)
        th.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                yield item
            if err:
                raise err[0]
        finally:
            stop.set()
            while th.is_alive():
                try:
                    q.get_nowait()
                except queue.Empty:
                    th.join(timeout=0.05)


# ---------------------------------------------------------------------------
# Optimization, Warm-Start, Checkpointing, Inference & Hidden State Export
# ---------------------------------------------------------------------------


def make_param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or name.endswith(".bias") or "norm" in name or "emb" in name or "gate" in name or "gen_lt" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def cosine_warmup_lambda(step: int, warmup_steps: int, total_steps: int, min_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return min_ratio + (1.0 - min_ratio) * float(step + 1) / float(max(1, warmup_steps))
    prog = min(max(float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)), 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))


def parse_eval_fracs(spec: str | None) -> list[float]:
    """Parse --eval-every-frac like '0.25,0.50,0.75' into sorted unique floats in (0, 1)."""
    if spec is None:
        return [0.50]
    raw = spec.strip().lower()
    if not raw or raw in ("none", "off", "0"):
        return []
    vals: list[float] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        f = float(tok)
        require(0.0 < f < 1.0, f"--eval-every-frac values must be strictly in (0, 1), got {f}")
        vals.append(f)
    return sorted(set(vals))


def extract_model_state_from_ckpt(ckpt: dict, *, use_ema: bool = True) -> tuple[dict[str, torch.Tensor], str]:
    """Extract clean V4MonoTransformer state_dict from ckpt['ema'] (default) or ckpt['model']."""
    if use_ema and "ema" in ckpt and isinstance(ckpt["ema"], dict):
        ema_sd = ckpt["ema"]
        stripped = {k[len("module."):]: v for k, v in ema_sd.items() if k.startswith("module.")}
        if stripped:
            return stripped, "ema"
    require("model" in ckpt and isinstance(ckpt["model"], dict), "checkpoint missing 'model' state_dict")
    return ckpt["model"], "model"


def validate_init_ckpt_compatibility(ckpt: dict, mcfg: V4ModelConfig, phys_columns: tuple[str, ...] | None) -> None:
    """Ensure warm-start checkpoint architecture & physics schema match the new model config."""
    ck_cfg = ckpt.get("config")
    if isinstance(ck_cfg, dict):
        for key in ("d_model", "heads", "hist_layers", "cand_loops", "ffn_mult", "hl", "use_cf", "use_physics", "n_phys", "use_pos_bias"):
            if key in ck_cfg:
                got = getattr(mcfg, key)
                exp = ck_cfg[key]
                require(
                    got == exp,
                    f"--init-from-ckpt architecture mismatch on {key}: ckpt={exp!r} vs current={got!r}",
                )
    if mcfg.use_physics and phys_columns is not None and ckpt.get("phys_columns") is not None:
        ck_cols = tuple(str(c) for c in ckpt["phys_columns"])
        require(
            ck_cols == phys_columns,
            f"--init-from-ckpt physics column mismatch: ckpt={ck_cols[:4]}.. vs current={phys_columns[:4]}..",
        )


def load_init_state_dict(model: V4MonoTransformer, init_sd: dict[str, torch.Tensor], mcfg: V4ModelConfig) -> str:
    """Load init checkpoint state_dict strictly, allowing clean zero-init upgrade for --tail-pos-bias."""
    tail_key = "pos_head.tail_bucket_emb.weight"
    has_tail_in_ckpt = tail_key in init_sd
    if has_tail_in_ckpt == bool(mcfg.use_tail_pos_bias and mcfg.use_pos_bias):
        model.load_state_dict(init_sd, strict=True)
        return "strict"
    res = model.load_state_dict(init_sd, strict=False)
    if mcfg.use_tail_pos_bias and not has_tail_in_ckpt:
        require(
            list(res.missing_keys) == [tail_key] and len(res.unexpected_keys) == 0,
            f"--init-from-ckpt unexpected key diff during tail-pos upgrade: missing={res.missing_keys} unexpected={res.unexpected_keys}",
        )
        assert model.pos_head is not None and model.pos_head.tail_bucket_emb is not None
        nn.init.zeros_(model.pos_head.tail_bucket_emb.weight)
        return "strict_plus_zero_init_tail_pos_bias"
    require(
        len(res.missing_keys) == 0 and list(res.unexpected_keys) == [tail_key],
        f"--init-from-ckpt unexpected key diff during tail-pos drop: missing={res.missing_keys} unexpected={res.unexpected_keys}",
    )
    return "strict_dropped_tail_pos_bias"


def save_checkpoint(
    path: Path,
    model: V4MonoTransformer,
    ema: AveragedModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    *,
    step: int,
    total_steps: int,
    arm: str,
    cfg: V4ModelConfig,
    xmu: np.ndarray,
    xsd: np.ndarray,
    phys_scaler: RobustScaler | None,
    phys_ple: PLESpec | None,
    phys_columns: tuple[str, ...] | None,
    device: torch.device,
    extra_meta: dict | None = None,
) -> dict:
    tmp = path.with_suffix(".pending")
    payload = {
        "schema": "v4_mono_v1",
        "arm": arm,
        "step": int(step),
        "total_steps": int(total_steps),
        "config": asdict(cfg),
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "ema": {k: v.detach().cpu() for k, v in ema.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "xmu": xmu.astype(np.float32),
        "xsd": xsd.astype(np.float32),
        "phys_scaler": None if phys_scaler is None else phys_scaler.to_dict(),
        "phys_ple": None if phys_ple is None else phys_ple.to_dict(),
        "phys_columns": list(phys_columns) if phys_columns is not None else None,
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "rng_numpy": np.random.get_state(),
        "rng_py": random.getstate(),
    }
    if extra_meta:
        payload["meta"] = extra_meta
    torch.save(payload, tmp)
    tmp.replace(path)
    return {"file": path.name, "sha256": sha256_file(path), "step": int(step), "total_steps": int(total_steps)}


@torch.inference_mode()
def predict_vt_split(
    model: V4MonoTransformer,
    view: dict[str, np.ndarray],
    table: np.ndarray,
    xmu: np.ndarray,
    xsd: np.ndarray,
    phys_X: np.ndarray | None,
    phys_row_map: np.ndarray | None,
    phys_scaler: RobustScaler | None,
    cf: CFStore | None,
    split: str,
    device: torch.device,
    *,
    batch_feeds: int = 64,
    hl: int = 256,
    use_physics: bool = True,
    hidden_memmap_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict | None]:
    """Predict canonical sorted (feed_id, item_id, scores) with position bias STRICTLY BLOCKED.

    When hidden_memmap_path is provided, captures exact penultimate candidate hidden states
    [N_canon, D] FP32 from score_heads[-1][1] in the SAME single pass with head-parity verification.
    """
    model.eval()
    co, ho = view["c_off"], view["h_off"]
    c_lens = np.diff(co)
    h_lens = np.minimum(np.diff(ho), hl)
    n_feeds = len(c_lens)
    total_rows = int(co[-1])
    raw_scores = np.full(total_rows, np.nan, dtype=np.float32)

    feed_rep = np.repeat(view["feed_id"].astype(np.int32), c_lens)
    item_rep = view["item_id"].astype(np.int32)
    canon_ord = np.lexsort((item_rep, feed_rep))

    inv_canon_ord: np.ndarray | None = None
    raw_mm: np.memmap | None = None
    seen_hid: np.ndarray | None = None
    hid_hook = None
    head_linear: nn.Linear | None = None
    hook_name = ""
    hidden_dim = 0
    captured: list[torch.Tensor] = []
    checked_parity = False
    max_head_parity_err = 0.0

    if hidden_memmap_path is not None:
        head_seq = model.score_heads[-1]
        head_linear = head_seq[1]
        require(isinstance(head_linear, nn.Linear) and head_linear.out_features == 1, "score_heads[-1][1] is not a scalar nn.Linear")
        hook_name = f"score_heads.{len(model.score_heads) - 1}.1"
        hidden_dim = int(head_linear.in_features)
        inv_canon_ord = np.empty(total_rows, dtype=np.int64)
        inv_canon_ord[canon_ord] = np.arange(total_rows, dtype=np.int64)
        raw_mm = np.lib.format.open_memmap(
            hidden_memmap_path, mode="w+", dtype=np.float32, shape=(total_rows, hidden_dim)
        )
        seen_hid = np.zeros(total_rows, dtype=np.bool_)

        def _capture_hid(_mod, args):
            captured.append(args[0])

        hid_hook = head_linear.register_forward_pre_hook(_capture_hid)

    def _deny_pos(*_args):
        raise RuntimeError("CRITICAL: inference attempted to invoke ContextAwarePosBiasHead!")

    pos_hook = model.pos_head.register_forward_pre_hook(_deny_pos) if model.pos_head is not None else None
    try:
        order_f = np.lexsort((np.arange(n_feeds), c_lens, h_lens // 32))
        batches = [order_f[i : i + batch_feeds] for i in range(0, n_feeds, batch_feeds)]
        amp_ctx = (
            torch.autocast("cuda", dtype=torch.bfloat16, enabled=True)
            if device.type == "cuda"
            else nullcontext()
        )
        for ids in batches:
            payload, compact_t, raw_cf_cpu = stage_vt_batch_cpu(
                view, ids, table, xmu, xsd, phys_X, phys_row_map, phys_scaler, cf, split,
                hl=hl, include_physics=use_physics, pin=(device.type == "cuda"),
            )
            require(
                "c_y" not in payload and "c_pos" not in payload and "c_kd" not in payload,
                "CRITICAL: supervised target or position field entered Val/Test inference batch!",
            )
            staged, tab_dev = move_staged_to_device(payload, compact_t, raw_cf_cpu, cf, device)
            captured.clear()
            with amp_ctx:
                out = model(staged, tab_dev, include_pos_bias=False, return_gen=False)
            c_mask = staged["c_mask"]
            logits = out["click"].float()[c_mask].cpu().numpy()
            require(bool(np.isfinite(logits).all()), f"{split}: nonfinite logits in inference")
            sz = c_lens[ids]
            base = np.r_[0, np.cumsum(sz)[:-1]]
            rows = np.repeat(co[ids] - base, sz) + np.arange(int(sz.sum()))
            raw_scores[rows] = logits

            if raw_mm is not None and inv_canon_ord is not None and seen_hid is not None and head_linear is not None:
                require(len(captured) == 1, f"{split}: expected 1 penultimate capture, got {len(captured)}")
                h_tensor = captured.pop()
                require(
                    h_tensor.ndim == 3
                    and tuple(h_tensor.shape[:2]) == tuple(c_mask.shape)
                    and int(h_tensor.shape[2]) == hidden_dim,
                    f"{split}: unexpected hidden tensor shape {tuple(h_tensor.shape)}",
                )
                if not checked_parity:
                    with amp_ctx:
                        recomp = head_linear(h_tensor).squeeze(-1)
                    diff = (recomp.float() - out["click"].float())[c_mask].abs()
                    max_head_parity_err = float(diff.max().item()) if diff.numel() else 0.0
                    tol = 2e-3 if device.type == "cuda" else 1e-5
                    require(
                        max_head_parity_err <= tol,
                        f"{split}: penultimate head parity failed on {hook_name}: err={max_head_parity_err:.3e} > {tol}",
                    )
                    checked_parity = True

                h_valid = h_tensor.float()[c_mask].cpu().numpy()
                canon_rows = inv_canon_ord[rows]
                require(len(h_valid) == len(canon_rows) and bool(np.isfinite(h_valid).all()), f"{split}: nonfinite hidden states")
                raw_mm[canon_rows] = h_valid
                seen_hid[canon_rows] = True
    finally:
        if pos_hook is not None:
            pos_hook.remove()
        if hid_hook is not None:
            hid_hook.remove()
        if raw_mm is not None:
            try:
                raw_mm.flush()
            finally:
                close_memmap_safe(raw_mm)

    require(bool(np.isfinite(raw_scores).all()), f"{split}: missing predictions in inference")
    hid_meta = None
    if hidden_memmap_path is not None:
        assert seen_hid is not None
        require(bool(seen_hid.all()), f"{split}: incomplete hidden extraction coverage")
        hid_meta = {
            "hook_module": hook_name,
            "raw_hidden_dim": hidden_dim,
            "head_parity_max_err": max_head_parity_err,
        }
    return feed_rep[canon_ord], item_rep[canon_ord], raw_scores[canon_ord], hid_meta


def fit_unsupervised_pca(
    raw_splits: dict[str, np.ndarray],
    out_dim: int,
    *,
    svd_samples: int = 200_000,
    seed: int = HIDDEN_PCA_DEFAULT_SEED,
    n_oversamples: int = 16,
    n_iter: int = 4,
) -> dict[str, object]:
    """Fit strictly unsupervised randomized PCA/SVD on subsampled Val+Test hidden rows (matching s21)."""
    n_val = int(raw_splits["val"].shape[0])
    n_test = int(raw_splits["test"].shape[0])
    d_raw = int(raw_splits["val"].shape[1])
    require(int(raw_splits["test"].shape[1]) == d_raw, "val and test raw hidden dimensions differ")
    require(out_dim >= 1, "--hidden-dim must be >= 1")
    k = min(int(out_dim), d_raw)

    total_rows = n_val + n_test
    n_take = min(total_rows, max(k + 8, int(svd_samples)))
    rng = np.random.default_rng(seed)

    if n_take >= total_rows:
        val_idx = np.arange(n_val, dtype=np.int64)
        test_idx = np.arange(n_test, dtype=np.int64)
    else:
        n_val_take = max(1, min(n_val, int(round(n_take * (n_val / total_rows)))))
        n_test_take = max(1, min(n_test, n_take - n_val_take))
        val_idx = np.sort(rng.choice(n_val, size=n_val_take, replace=False))
        test_idx = np.sort(rng.choice(n_test, size=n_test_take, replace=False))

    actual_n = len(val_idx) + len(test_idx)
    x_sub = np.empty((actual_n, d_raw), dtype=np.float32)
    x_sub[: len(val_idx)] = raw_splits["val"][val_idx]
    x_sub[len(val_idx) :] = raw_splits["test"][test_idx]
    require(bool(np.isfinite(x_sub).all()), "nonfinite entries in hidden PCA subsample")

    mean = x_sub.mean(axis=0, dtype=np.float64).astype(np.float32)
    x_sub -= mean
    total_var = float(np.sum(x_sub.astype(np.float64) ** 2) / max(actual_n - 1, 1))

    if k == d_raw or actual_n <= 4 * d_raw:
        cov = (x_sub.T @ x_sub).astype(np.float64) / max(actual_n - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1][:k]
        eigvals = np.maximum(eigvals[order], 0.0)
        components = eigvecs[:, order].T.astype(np.float32)
    else:
        r = min(d_raw, k + n_oversamples)
        omega = rng.standard_normal((d_raw, r)).astype(np.float32)
        y = x_sub @ omega
        q, _ = np.linalg.qr(y, mode="reduced")
        for _ in range(n_iter):
            z = x_sub.T @ q
            z, _ = np.linalg.qr(z, mode="reduced")
            y = x_sub @ z
            q, _ = np.linalg.qr(y, mode="reduced")
        b = q.T @ x_sub
        _, singular_vals, vt = np.linalg.svd(b, full_matrices=False)
        components = vt[:k].astype(np.float32)
        eigvals = (singular_vals[:k].astype(np.float64) ** 2) / max(actual_n - 1, 1)

    # Deterministic sign convention: largest-magnitude entry in each component is positive.
    for j in range(k):
        pivot = int(np.argmax(np.abs(components[j])))
        if components[j, pivot] < 0.0:
            components[j] = -components[j]

    gram = components.astype(np.float64) @ components.astype(np.float64).T
    ortho_err = float(np.max(np.abs(gram - np.eye(k, dtype=np.float64))))
    require(ortho_err < 1e-4, f"hidden PCA components failed orthonormality: max_err={ortho_err:.2e}")

    evr = (eigvals / max(total_var, 1e-12)).tolist()
    del x_sub
    gc.collect()
    return {
        "mean": mean,
        "components": components,
        "k": k,
        "d_raw": d_raw,
        "svd_samples": int(actual_n),
        "svd_val_samples": int(len(val_idx)),
        "svd_test_samples": int(len(test_idx)),
        "ortho_max_err": ortho_err,
        "explained_var_ratio": [round(float(v), 6) for v in evr],
        "explained_var_ratio_sum": round(float(min(1.0, sum(evr))), 6),
    }


def project_split_to_fp16(
    raw_mm: np.ndarray,
    mean: np.ndarray,
    components: np.ndarray,
    chunk_rows: int = HIDDEN_PCA_CHUNK_ROWS,
) -> np.ndarray:
    """Project [N, D] raw hidden memmap -> [N, K] float16 safely in chunks."""
    n_rows, d_raw = raw_mm.shape
    k = int(components.shape[0])
    require(int(components.shape[1]) == d_raw, "hidden projection dimension mismatch")

    vt_t = np.ascontiguousarray(components.T, dtype=np.float32)
    out = np.empty((n_rows, k), dtype=np.float16)
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, n_rows)
        block = np.asarray(raw_mm[r0:r1], dtype=np.float32)
        proj = (block - mean) @ vt_t
        require(bool(np.isfinite(proj).all()), f"nonfinite projected PCA block [{r0}:{r1}]")
        np.clip(proj, -FP16_SAFE_CLIP, FP16_SAFE_CLIP, out=proj)
        out[r0:r1] = proj.astype(np.float16)

    if isinstance(raw_mm, np.memmap) and hasattr(raw_mm._mmap, "madvise"):
        try:
            raw_mm._mmap.madvise(mmap.MADV_DONTNEED)
        except Exception:
            pass
    require(bool(np.isfinite(out).all()), "float16 projected hidden matrix contains NaN/Inf")
    return out


def export_hidden_vt_from_raw(
    out: Path,
    raw_paths: dict[str, Path],
    hid_metas: dict[str, dict],
    val_keys_sha: str,
    test_keys_sha: str,
    *,
    arm: str,
    out_dim: int = 64,
    svd_samples: int = 200_000,
    seed: int = HIDDEN_PCA_DEFAULT_SEED,
    prefix: str | None = None,
    fixture: bool = False,
    quiet: bool = False,
) -> dict:
    """Fit unsupervised PCA on raw Val/Test memmaps and save s21/s23-compatible val_hidden.npy & test_hidden.npy."""
    t0 = time.monotonic()
    raw_splits = {sp: np.load(p, mmap_mode="r", allow_pickle=False) for sp, p in raw_paths.items()}
    try:
        pca = fit_unsupervised_pca(raw_splits, out_dim, svd_samples=svd_samples, seed=seed)
        k = int(pca["k"])
        projected = {
            sp: project_split_to_fp16(raw_splits[sp], pca["mean"], pca["components"])
            for sp in ("val", "test")
        }
    finally:
        for mm in raw_splits.values():
            close_memmap_safe(mm)
        raw_splits.clear()
        gc.collect()

    saved_files: dict[str, dict] = {}
    for sp in ("val", "test"):
        target = out / f"{sp}_hidden.npy"
        pending = target.with_suffix(".npy.pending")
        with pending.open("wb") as f:
            np.save(f, projected[sp])
        pending.replace(target)
        saved_files[sp] = {
            "file": target.name,
            "sha256": sha256_file(target),
            "bytes": int(target.stat().st_size),
            "shape": [int(x) for x in projected[sp].shape],
            "dtype": str(projected[sp].dtype),
        }

    pref = prefix or f"v4_{arm.lower()}"
    pad_w = max(2, len(str(max(k - 1, 0))))
    col_names = [f"{pref}_h{j:0{pad_w}d}" for j in range(k)]

    manifest = {
        "status": "COMPLETE",
        "fixture": bool(fixture),
        "scope": "penultimate_hidden_pca_unsupervised_vt",
        "arm": f"v4_mono_{arm.lower()}",
        "training_updates_on_val": 0,
        "valft_input": False,
        "val_labels_read": False,
        "test_labels_read": False,
        "external_teacher": False,
        "external_pack_fraction": 0.0,
        "dtype": "float16",
        "hook_module": hid_metas["val"]["hook_module"],
        "raw_hidden_dim": int(pca["d_raw"]),
        "out_dim": int(k),
        "prefix": pref,
        "columns": col_names,
        "head_parity_max_err": {sp: float(hid_metas[sp]["head_parity_max_err"]) for sp in ("val", "test")},
        "pca": {
            "method": "unsupervised_randomized_svd_val_plus_test",
            "seed": int(seed),
            "svd_samples": pca["svd_samples"],
            "svd_val_samples": pca["svd_val_samples"],
            "svd_test_samples": pca["svd_test_samples"],
            "ortho_max_err": pca["ortho_max_err"],
            "explained_var_ratio_sum": pca["explained_var_ratio_sum"],
            "explained_var_ratio_top8": pca["explained_var_ratio"][:8],
        },
        "val_shape": saved_files["val"]["shape"],
        "test_shape": saved_files["test"]["shape"],
        "val_keys_sha256": val_keys_sha,
        "test_keys_sha256": test_keys_sha,
        "files": {
            "val_hidden.npy": saved_files["val"]["sha256"],
            "test_hidden.npy": saved_files["test"]["sha256"],
        },
        "artifacts": saved_files,
        "seconds": round(time.monotonic() - t0, 2),
    }
    manifest_path = out / "hidden_manifest.json"
    json_out(manifest_path, manifest)
    manifest["manifest_file"] = manifest_path.name
    manifest["manifest_sha256"] = sha256_file(manifest_path)

    if not quiet:
        log(
            f"V4_HIDDEN_EXPORTED val={manifest['val_shape']} test={manifest['test_shape']} "
            f"evr={manifest['pca']['explained_var_ratio_sum']:.4f} "
            f"ortho_err={manifest['pca']['ortho_max_err']:.2e} ({manifest['seconds']}s)"
        )
    return manifest


# ---------------------------------------------------------------------------
# Post-Epoch Self-Supervised Val+Test GEN + Frozen-Parent W2H Self-KD
# ---------------------------------------------------------------------------


def _subset_roster_mask(roster: FullRoster, mask: np.ndarray) -> FullRoster:
    idx = np.flatnonzero(mask)
    return FullRoster(
        shard_r=roster.shard_r[idx],
        local_f=roster.local_f[idx],
        feed_id=roster.feed_id[idx],
        c_len=roster.c_len[idx],
        h_len=roster.h_len[idx],
        is_w2h=roster.is_w2h[idx],
        is_high_conf_rand=roster.is_high_conf_rand[idx],
        phys_row_start=roster.phys_row_start[idx],
    )


def run_gen_vt_post_adaptation(
    model: V4MonoTransformer,
    ema: AveragedModel,
    vt_pool: VTHistoryPool,
    roster: FullRoster,
    train_views: dict[int, dict[str, np.ndarray]],
    train_table: np.ndarray,
    xmu: np.ndarray,
    xsd: np.ndarray,
    phys_X: np.ndarray | None,
    phys_scaler: RobustScaler | None,
    cf: CFStore | None,
    device: torch.device,
    *,
    post_steps: int,
    post_lr: float,
    gen_vt_weight: float = 0.5,
    gen_vt_kd_weight: float = 1.0,
    kd_tau: float = 1.0,
    aux_loop_weight: float = 0.25,
    batch_feeds: int = 64,
    hl: int = 256,
    use_physics: bool = True,
    weight_decay: float = 0.02,
    grad_clip: float = 2.0,
    post_ema_decay: float = 0.98,
    seed: int = PILOT_SEED_DEFAULT,
    log_every: int = 25,
    quiet: bool = False,
) -> dict:
    """Run N gentle cosine steps of pure Val+Test history GEN + frozen-parent Self-KD on W2H.

    STRICTLY ZERO Val labels read! Candidate scoring stays calibrated to the frozen pre-adaptation
    EMA parent on Train W2H feeds while the shared history backbone adapts to Val+Test histories.
    """
    require(post_steps > 0, "post_steps must be > 0")
    t0 = time.monotonic()

    # Sync student from EMA weights & snapshot frozen pre-adaptation parent
    model.load_state_dict(ema.module.state_dict(), strict=True)
    parent_model = copy.deepcopy(ema.module).to(device).eval().requires_grad_(False)
    post_ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(float(post_ema_decay)), use_buffers=True)
    post_ema.update_parameters(model)

    def _deny_pos(*_args):
        raise RuntimeError("CRITICAL: frozen parent in gen_vt_post attempted to invoke pos_head!")

    parent_pos_hook = parent_model.pos_head.register_forward_pre_hook(_deny_pos) if parent_model.pos_head is not None else None

    opt_post = torch.optim.AdamW(
        make_param_groups(model, weight_decay),
        lr=float(post_lr),
        betas=(0.9, 0.98),
        fused=(device.type == "cuda"),
    )
    warmup = max(1, int(round(0.10 * post_steps)))
    sched_post = torch.optim.lr_scheduler.LambdaLR(
        opt_post, lr_lambda=lambda st: cosine_warmup_lambda(st, warmup, post_steps, min_ratio=0.05)
    )

    vt_batches_base = vt_pool.build_batches(batch_feeds, seed=int(seed) + 77777)
    use_w2h_kd = float(gen_vt_kd_weight) > 0.0
    w2h_batches_base: list[np.ndarray] = []
    w2h_roster = roster
    if use_w2h_kd:
        if bool(roster.is_w2h.any()):
            w2h_roster = _subset_roster_mask(roster, roster.is_w2h)
        w2h_batches_base = build_deterministic_epoch_batches(
            w2h_roster, w2h_repeat=1, batch_feeds=batch_feeds, token_budget=0, seed=int(seed) + 88888
        )

    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16, enabled=True) if device.type == "cuda" else nullcontext()
    vt_losses: list[float] = []
    vt_accs: list[float] = []
    kd_losses: list[float] = []
    trace: list[dict] = []
    total_vt_pairs = 0
    vt_round_cache: dict[int, list[tuple[str, np.ndarray]]] = {0: vt_batches_base}

    try:
        model.train()
        for ps in range(1, post_steps + 1):
            rnd = (ps - 1) // len(vt_batches_base)
            if rnd not in vt_round_cache:
                vt_round_cache[rnd] = vt_pool.build_batches(batch_feeds, seed=int(seed) + 77777 + rnd * 1009)
            vt_sp, vt_ids = vt_round_cache[rnd][(ps - 1) % len(vt_batches_base)]

            vt_payload, vt_compact, vt_cf = stage_vt_history_gen_batch_cpu(
                vt_pool, vt_sp, vt_ids, cf, hl=hl, pin=(device.type == "cuda")
            )
            vt_staged, vt_tab = move_vt_history_to_device(vt_payload, vt_compact, vt_cf, cf, device)

            opt_post.zero_grad(set_to_none=True)
            with amp_ctx:
                vt_hist = model.encode_history_causal(vt_staged, vt_tab)
                vt_gen_loss, vt_gen_st = model.compute_gen_loss(vt_hist, vt_staged, vt_tab)
            require(bool(torch.isfinite(vt_gen_loss)), f"nonfinite vt_gen_loss at post_step {ps}: {vt_gen_st}")

            vt_loss_val = float(vt_gen_loss.detach())
            vt_acc_val = float(vt_gen_st.get("gen_acc", 0.0))
            total_vt_pairs += int(vt_gen_st.get("gen_pairs", 0))
            vt_losses.append(vt_loss_val)
            vt_accs.append(vt_acc_val)

            total_loss = float(gen_vt_weight) * vt_gen_loss
            kd_val = 0.0
            if use_w2h_kd and w2h_batches_base:
                w_slots = w2h_batches_base[(ps - 1) % len(w2h_batches_base)]
                w_payload, w_compact, w_cf = stage_train_infer_batch_cpu(
                    w2h_roster, w_slots, train_views, train_table, xmu, xsd,
                    phys_X if use_physics else None, phys_scaler, cf,
                    hl=hl, include_physics=use_physics, pin=(device.type == "cuda"),
                )
                w_staged, w_tab = move_staged_to_device(w_payload, w_compact, w_cf, cf, device)
                cm_w = w_staged["c_mask"]
                with torch.no_grad():
                    with amp_ctx:
                        p_out = parent_model(w_staged, w_tab, include_pos_bias=False, return_gen=False)
                    p_raw = p_out["click"].float()
                    mf_w = cm_w.float()
                    p_mu = (p_raw * mf_w).sum(dim=1, keepdim=True) / mf_w.sum(dim=1, keepdim=True).clamp_min(1.0)
                    p_centered = (p_raw - p_mu).masked_fill(~cm_w, 0.0)
                with amp_ctx:
                    s_out = model(w_staged, w_tab, include_pos_bias=False, return_gen=False)
                self_kd = kd_listwise_loss(s_out["click"], p_centered, cm_w, tau=kd_tau)
                if aux_loop_weight > 0.0 and len(s_out["loop_scores"]) > 1:
                    aux_acc = self_kd.new_zeros(())
                    for s_early in s_out["loop_scores"][:-1]:
                        aux_acc = aux_acc + kd_listwise_loss(s_early, p_centered, cm_w, tau=kd_tau)
                    self_kd = self_kd + aux_loop_weight * (aux_acc / float(len(s_out["loop_scores"]) - 1))
                require(bool(torch.isfinite(self_kd)), f"nonfinite self_kd at post_step {ps}")
                kd_val = float(self_kd.detach())
                total_loss = total_loss + float(gen_vt_kd_weight) * self_kd
            kd_losses.append(kd_val)

            total_loss.backward()
            gn = float(nn.utils.clip_grad_norm_(model.parameters(), grad_clip))
            require(math.isfinite(gn), f"nonfinite grad norm at gen_vt_post step {ps}")
            opt_post.step()
            sched_post.step()
            post_ema.update_parameters(model)

            if ps == 1 or ps == post_steps or (log_every > 0 and ps % log_every == 0):
                rec = {
                    "post_step": ps,
                    "post_steps": post_steps,
                    "vt_split": vt_sp,
                    "gen_vt_loss": round(vt_loss_val, 5),
                    "gen_vt_acc": round(vt_acc_val, 5),
                    "self_kd_loss": round(kd_val, 5),
                    "gn": round(gn, 3),
                    "lr": float(opt_post.param_groups[0]["lr"]),
                }
                trace.append(rec)
                if not quiet:
                    log(
                        f"V4_GEN_VT_POST {ps:04d}/{post_steps} split={vt_sp} "
                        f"gen_vt={rec['gen_vt_loss']:.4f} acc={rec['gen_vt_acc']:.4f} "
                        f"self_kd={rec['self_kd_loss']:.4f} lr={rec['lr']:.2e} gn={rec['gn']:.2f}"
                    )

        # Publish adapted EMA weights back into primary EMA module
        ema.module.load_state_dict(post_ema.module.state_dict(), strict=True)
    finally:
        if parent_pos_hook is not None:
            parent_pos_hook.remove()
        del parent_model, post_ema, opt_post, sched_post
        if device.type == "cuda":
            torch.cuda.empty_cache()

    q_len = max(1, len(vt_losses) // 4)
    first_q = float(np.mean(vt_losses[:q_len]))
    last_q = float(np.mean(vt_losses[-q_len:]))
    return {
        "steps": int(post_steps),
        "lr": float(post_lr),
        "gen_vt_weight": float(gen_vt_weight),
        "gen_vt_kd_weight": float(gen_vt_kd_weight),
        "post_ema_decay": float(post_ema_decay),
        "w2h_calibration_feeds": int(len(w2h_roster.feed_id)) if use_w2h_kd else 0,
        "vt_pool_total_feeds": vt_pool.total_feeds,
        "vt_pool_eligible_feeds": vt_pool.eligible_total_feeds,
        "vt_pool_transitions": vt_pool.total_transitions,
        "gen_vt_pairs_trained": int(total_vt_pairs),
        "initial_gen_vt_loss": round(float(vt_losses[0]), 5),
        "final_gen_vt_loss": round(float(vt_losses[-1]), 5),
        "first_quarter_gen_vt_loss": round(first_q, 5),
        "last_quarter_gen_vt_loss": round(last_q, 5),
        "gen_vt_loss_delta": round(last_q - first_q, 5),
        "avg_gen_vt_acc": round(float(np.mean(vt_accs)), 5),
        "avg_self_kd_loss": round(float(np.mean(kd_losses)), 5),
        "seconds": round(time.monotonic() - t0, 2),
        "trace": trace,
    }


# ---------------------------------------------------------------------------
# Fast Dynamic Physics-Aware Train Teacher Exporter (--export-train-teacher)
# ---------------------------------------------------------------------------


def _resolve_teacher_export_paths(export_spec: Path) -> tuple[Path, Path]:
    if export_spec.suffix.lower() == ".npy":
        export_spec.parent.mkdir(parents=True, exist_ok=True)
        return export_spec, export_spec.with_name(export_spec.stem + "_meta.json")
    export_spec.mkdir(parents=True, exist_ok=True)
    return export_spec / "kd_scores.npy", export_spec / "kd_scores_meta.json"


def _compute_native_pack2_index(train_views: dict[int, dict[str, np.ndarray]]) -> tuple[dict[int, int], int, int, str]:
    """Compute exact pack2 r=0..9 row offsets & SHA-256 index matching kd_g4_gen_1411.npy."""
    kd_offsets: dict[int, int] = {}
    total_rows = 0
    total_feeds = 0
    h = hashlib.sha256()
    for r in sorted(train_views):
        v = train_views[r]
        off = np.asarray(v["c_off"], dtype="<i8")
        n_rows_r = int(len(v["item_id"]))
        n_feeds_r = int(len(v["feed_id"]))
        require(off[0] == 0 and int(off[-1]) == n_rows_r and n_feeds_r == len(off) - 1, f"invalid pack2 shard r{r}")
        for key, arr in (("offset", off), ("feed", v["feed_id"]), ("item", v["item_id"])):
            h.update(f"{r}/{key}/{len(arr)}\n".encode("ascii"))
            h.update(np.asarray(arr, dtype="<i8" if key == "offset" else "<i4").tobytes())
        kd_offsets[r] = total_rows
        total_rows += n_rows_r
        total_feeds += n_feeds_r
    return kd_offsets, total_rows, total_feeds, h.hexdigest()


@torch.inference_mode()
def export_train_teacher_kd(
    model: V4MonoTransformer,
    export_spec: Path,
    full_roster: FullRoster,
    train_views: dict[int, dict[str, np.ndarray]],
    train_table: np.ndarray,
    xmu: np.ndarray,
    xsd: np.ndarray,
    phys_X: np.ndarray | None,
    phys_scaler: RobustScaler | None,
    cf: CFStore | None,
    device: torch.device,
    *,
    batch_feeds: int = 128,
    hl: int = 256,
    use_physics: bool = True,
    mcfg: V4ModelConfig,
    source_label: str,
    source_ckpt_sha: str | None = None,
    fixture: bool = False,
    quiet: bool = False,
) -> dict:
    """Stream all non-Val-overlap Train feeds in eval mode (pos_bias blocked) -> canonical float16 kd_scores.npy.

    Aligned 1:1 with avito-pack2-r0..r9 / kd_g4_gen_1411.npy (246,745,836 rows on full Train).
    Any missing / excluded Val-overlap feeds remain strictly zero-filled (0.0 float16).
    """
    t0 = time.monotonic()
    npy_path, meta_path = _resolve_teacher_export_paths(export_spec)
    kd_offsets, total_pack2_rows, total_pack2_feeds, native_idx_sha = _compute_native_pack2_index(train_views)
    if not fixture:
        require(
            total_pack2_feeds == TRAIN_FEEDS_FULL and total_pack2_rows == TRAIN_ROWS_FULL,
            f"unexpected full Train pack2 census: feeds={total_pack2_feeds} rows={total_pack2_rows}",
        )

    out_buf = np.zeros(total_pack2_rows, dtype=np.float16)
    n_roster = len(full_roster.feed_id)
    order = np.lexsort((np.arange(n_roster, dtype=np.int32), full_roster.c_len // 16, full_roster.h_len // 32))
    bs = max(1, int(batch_feeds))
    batches = [np.ascontiguousarray(order[i : i + bs], dtype=np.int32) for i in range(0, n_roster, bs)]

    def _stage_one(slots: np.ndarray):
        return slots, stage_train_infer_batch_cpu(
            full_roster, slots, train_views, train_table, xmu, xsd,
            phys_X if use_physics else None, phys_scaler, cf,
            hl=hl, include_physics=use_physics, pin=(device.type == "cuda"),
        )

    def _deny_pos(*_args):
        raise RuntimeError("CRITICAL: train teacher export attempted to invoke ContextAwarePosBiasHead!")

    model.eval()
    pos_hook = model.pos_head.register_forward_pre_hook(_deny_pos) if model.pos_head is not None else None
    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16, enabled=True) if device.type == "cuda" else nullcontext()

    covered_feeds = 0
    covered_rows = 0
    nonconstant_feeds = 0
    covered_sum = 0.0
    covered_sum_sq = 0.0
    covered_min = float("inf")
    covered_max = float("-inf")
    n_batches = len(batches)
    log_step = max(1, n_batches // 20)

    try:
        prefetcher = AsyncBatchPrefetcher(batches, _stage_one, max_prefetch=4 if device.type == "cuda" else 1)
        for b_idx, (slots, (payload, compact_t, raw_cf_cpu)) in prefetcher:
            staged, tab_dev = move_staged_to_device(payload, compact_t, raw_cf_cpu, cf, device)
            with amp_ctx:
                out = model(staged, tab_dev, include_pos_bias=False, return_gen=False)
            c_mask = staged["c_mask"]
            with torch.autocast(device.type, enabled=False):
                s_f = out["click"].float()
                mf = c_mask.float()
                cnt = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
                mu = (s_f * mf).sum(dim=1, keepdim=True) / cnt
                diff = (s_f - mu).masked_fill(~c_mask, 0.0)
                sd = torch.sqrt((diff.pow(2).sum(dim=1, keepdim=True) / cnt).clamp_min(0.0))
                has_spread = sd[:, 0] > 1e-6
                z_f = torch.where(
                    has_spread[:, None] & c_mask,
                    (diff / sd.clamp_min(1e-6)).clamp(-12.0, 12.0),
                    torch.zeros_like(s_f),
                )
                z_valid = z_f[c_mask].to(torch.float16).cpu().numpy()
                spread_np = has_spread.cpu().numpy()

            require(bool(np.isfinite(z_valid).all()), f"nonfinite teacher logits at batch {b_idx}")
            z_f64 = z_valid.astype(np.float64, copy=False)
            if len(z_f64) > 0:
                covered_sum += float(z_f64.sum())
                covered_sum_sq += float(np.dot(z_f64, z_f64))
                b_min = float(z_f64.min())
                b_max = float(z_f64.max())
                if b_min < covered_min:
                    covered_min = b_min
                if b_max > covered_max:
                    covered_max = b_max

            cur_p = 0
            for j in range(len(slots)):
                s_i = int(slots[j])
                r = int(full_roster.shard_r[s_i])
                lf = int(full_roster.local_f[s_i])
                c0 = int(train_views[r]["c_off"][lf])
                m = int(full_roster.c_len[s_i])
                dst0 = kd_offsets[r] + c0
                out_buf[dst0 : dst0 + m] = z_valid[cur_p : cur_p + m]
                cur_p += m
            require(cur_p == len(z_valid), "teacher batch scatter row count mismatch")
            covered_feeds += len(slots)
            covered_rows += cur_p
            nonconstant_feeds += int(spread_np.sum())

            if not quiet and ((b_idx + 1) % log_step == 0 or (b_idx + 1) == n_batches):
                dt = max(1e-6, time.monotonic() - t0)
                log(
                    f"V4_EXPORT_TEACHER {b_idx + 1}/{n_batches} "
                    f"feeds={covered_feeds:,}/{n_roster:,} ({100.0 * covered_feeds / max(n_roster, 1):.1f}%) "
                    f"fps={covered_feeds / dt:.1f}"
                )
    finally:
        if pos_hook is not None:
            pos_hook.remove()

    require(covered_feeds == n_roster and covered_rows == int(full_roster.c_len.sum()), "incomplete teacher export coverage")

    # Full-array non-finite audit in 8M-row chunks (zero extra big RAM copies)
    nonfinite_count = 0
    for a in range(0, total_pack2_rows, 8_000_000):
        b = min(a + 8_000_000, total_pack2_rows)
        nonfinite_count += int(np.count_nonzero(~np.isfinite(out_buf[a:b])))
    require(nonfinite_count == 0, f"exported teacher contains {nonfinite_count} nonfinite entries!")

    # Atomic save + SHA-256
    pending = npy_path.with_suffix(".npy.pending")
    with pending.open("wb") as f:
        np.save(f, out_buf)
    pending.replace(npy_path)
    npy_sha = sha256_file(npy_path)

    # Summary quantiles on deterministic subsample
    q_n = min(400_000, total_pack2_rows)
    q_idx = np.linspace(0, total_pack2_rows - 1, q_n, dtype=np.int64)
    q_sub = out_buf[q_idx].astype(np.float32)
    qs = [round(float(x), 4) for x in np.quantile(q_sub, (0.01, 0.50, 0.99))] if len(q_sub) else [0.0, 0.0, 0.0]
    cov_mean = covered_sum / max(covered_rows, 1)
    cov_var = max(0.0, covered_sum_sq / max(covered_rows, 1) - cov_mean * cov_mean)
    elapsed = max(1e-6, time.monotonic() - t0)

    meta = {
        "status": "COMPLETE",
        "fixture": bool(fixture),
        "scope": "train_kd_teacher",
        "file": npy_path.name,
        "path": str(npy_path),
        "sha256": npy_sha,
        "bytes": int(npy_path.stat().st_size),
        "dtype": "float16",
        "shape": [int(total_pack2_rows)],
        "normalization": "per_feed_z_clip12",
        "aligned_to": "avito-pack2-r0..r9 / kd_g4_gen_1411.npy",
        "native_pack2_index_sha256": native_idx_sha,
        "pos_bias_discarded_at_inference": True,
        "training_updates_on_val": 0,
        "val_labels_used_in_pipeline": 0,
        "external_teacher": False,
        "all_finite": True,
        "nonfinite_count": 0,
        "total_pack2_feeds": int(total_pack2_feeds),
        "total_pack2_rows": int(total_pack2_rows),
        "covered_feeds": int(covered_feeds),
        "covered_rows": int(covered_rows),
        "zero_filled_feeds": int(total_pack2_feeds - covered_feeds),
        "zero_filled_rows": int(total_pack2_rows - covered_rows),
        "coverage_feed_frac": round(float(covered_feeds) / max(total_pack2_feeds, 1), 6),
        "coverage_row_frac": round(float(covered_rows) / max(total_pack2_rows, 1), 6),
        "nonconstant_feeds": int(nonconstant_feeds),
        "stats_covered": {
            "mean": round(cov_mean, 5),
            "std": round(math.sqrt(cov_var), 5),
            "min": round(covered_min if math.isfinite(covered_min) else 0.0, 4),
            "max": round(covered_max if math.isfinite(covered_max) else 0.0, 4),
            "sample_q01_q50_q99": qs,
        },
        "source_label": source_label,
        "source_ckpt_sha256": source_ckpt_sha,
        "model_config": asdict(mcfg),
        "batch_feeds": int(bs),
        "feeds_per_sec": round(covered_feeds / elapsed, 2),
        "seconds": round(elapsed, 2),
    }
    json_out(meta_path, meta)
    meta["meta_file"] = meta_path.name
    meta["meta_sha256"] = sha256_file(meta_path)
    del out_buf
    gc.collect()
    if not quiet:
        log(
            f"V4_TEACHER_EXPORTED file={npy_path.name} rows={total_pack2_rows:,} "
            f"cov={meta['coverage_feed_frac']*100:.2f}% ({covered_feeds:,}/{total_pack2_feeds:,}) "
            f"std={meta['stats_covered']['std']:.4f} sha={npy_sha[:12]} ({meta['seconds']}s)"
        )
    return meta


# ---------------------------------------------------------------------------
# Data Context Resolution & Real-Batch Benchmark Mode (--benchmark)
# ---------------------------------------------------------------------------


def compute_pack2_xstat(
    train_views: dict[int, dict[str, np.ndarray]],
    sample_rows: int = 400_000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    shards = sorted(train_views)
    lens = [len(train_views[r]["c_x"]) for r in shards]
    total = sum(lens)
    offs = np.r_[0, np.cumsum(lens)]
    k = min(sample_rows, total)
    sample = np.sort(np.random.default_rng(seed).choice(total, size=k, replace=False))
    parts = []
    for i, r in enumerate(shards):
        keep = (sample >= offs[i]) & (sample < offs[i + 1])
        if keep.any():
            parts.append(train_views[r]["c_x"][sample[keep] - offs[i]].astype(np.float32))
    vals = np.concatenate(parts, axis=0)
    vals = np.where(np.isfinite(vals), vals, np.nan)
    mu = np.nan_to_num(np.nanmean(vals, axis=0), nan=0.0).astype(np.float32)
    sd = (np.nan_to_num(np.nanstd(vals, axis=0), nan=1.0) + 1e-6).astype(np.float32)
    return mu, sd


def resolve_arm_settings(args: argparse.Namespace) -> tuple[bool, float, float]:
    presets = {
        "A": (False, 4.0, 0.5),
        "B": (True, 4.0, 0.5),
        "C": (True, 0.0, 0.5),
        "custom": (True, 4.0, 0.5),
    }
    def_phys, def_kd, def_gen = presets[args.arm]
    use_physics = def_phys if args.use_physics is None else bool(args.use_physics)
    kd_weight = def_kd if args.kd_weight is None else float(args.kd_weight)
    gen_weight = def_gen if args.gen_weight is None else float(args.gen_weight)
    return use_physics, kd_weight, gen_weight


def resolve_input_files(args: argparse.Namespace) -> dict:
    inputs = args.inputs
    require(inputs is not None and inputs.is_dir(), "--inputs directory is required")
    pdir = args.physics_dir

    def _find_npz(explicit: Path | None, name: str) -> Path | None:
        if explicit is not None:
            return explicit
        if pdir is not None:
            if (pdir / name).is_file():
                return pdir / name
            p_hits = list(pdir.rglob(name))
            if p_hits:
                return sorted(p_hits)[0]
        hits = list(inputs.rglob(name))
        return sorted(hits)[0] if hits else None

    train_phys_shards = discover_train_physics_shards(args)
    val_phys_npz = _find_npz(args.val_physics_npz, "v4_val_physics.npz")
    test_phys_npz = _find_npz(args.test_physics_npz, "v4_test_physics.npz")

    kd_file = args.kd_file
    if kd_file is None:
        hits = list(inputs.rglob("kd_g4_gen_1411.npy"))
        kd_file = sorted(hits)[0] if hits else None

    cf_dir = args.cf_dir
    if cf_dir is None:
        hits = [p.parent for p in inputs.rglob("cf_vec.npy")]
        cf_dir = sorted(hits)[0] if hits else None

    cold_cf_path = args.cold_cf_path
    if cold_cf_path is None:
        hits = list(inputs.rglob("cold_cf_v2_model.pt"))
        cold_cf_path = sorted(hits)[0] if hits else None

    w2h_roster = None
    hits_w = list(inputs.rglob("ft_w2h.npz"))
    if hits_w:
        w2h_roster = sorted(hits_w)[0]

    return {
        "train_phys_shards": train_phys_shards,
        "val_physics_npz": val_phys_npz,
        "test_physics_npz": test_phys_npz,
        "kd_file": kd_file,
        "cf_dir": cf_dir,
        "cold_cf_path": cold_cf_path,
        "w2h_roster": w2h_roster,
    }


def run_benchmark_mode(args: argparse.Namespace, device: torch.device) -> dict:
    """Run real length-bucketed batches + strict FA-2 verification + L4/A100 CU projection."""
    t0 = time.monotonic()
    use_physics, kd_weight, gen_weight = resolve_arm_settings(args)
    kd_end = getattr(args, "kd_weight_end", None)
    kd_enabled = (kd_weight > 0.0) or (kd_end is not None and kd_end > 0.0)
    paths = resolve_input_files(args)
    raw_root = find_raw_root(args.inputs)
    train_views = open_pack2_train_shards(args.inputs)
    train_table = open_train_embeddings(raw_root)
    phys_X: np.ndarray | None = None
    kd_arr: np.ndarray | None = None
    cf: CFStore | None = None
    temp_cache_ctx = None

    try:
        xmu, xsd = compute_pack2_xstat(train_views, sample_rows=min(200_000, sum(len(v["c_x"]) for v in train_views.values())))

        if paths["train_phys_shards"]:
            cache_dir = getattr(args, "phys_mmap_cache", None)
            if cache_dir is None and not getattr(args, "phys_in_ram", False):
                if args.out is not None:
                    cache_dir = args.out / "phys_cache"
                else:
                    temp_cache_ctx = tempfile.TemporaryDirectory(prefix="v4-bench-phys-")
                    cache_dir = Path(temp_cache_ctx.name)
            roster, phys_X, phys_info = load_train_physics_and_roster(
                paths["train_phys_shards"],
                train_views,
                use_physics=use_physics,
                hl=args.hl,
                phys_mmap_cache=cache_dir,
                phys_in_ram=bool(getattr(args, "phys_in_ram", False)),
                quiet=bool(getattr(args, "quiet", False)),
            )
            max_f = int(getattr(args, "max_feeds", 0) or 0)
            if max_f > 0:
                roster = subset_roster_max_feeds(roster, max_f, args.seed)
            if use_physics and phys_X is not None:
                sub_fit = sample_canonical_phys_rows(roster, phys_X, sample_rows=min(200_000, PHYS_FIT_SAMPLE_ROWS), seed=args.seed)
                phys_scaler = RobustScaler.fit(sub_fit, clip=6.0)
                phys_ple = PLESpec.fit(sub_fit, n_bins=args.ple_bins, seed=args.seed)
                del sub_fit
                n_phys = int(phys_info["n_phys"])
            else:
                phys_scaler = None
                phys_ple = None
                n_phys = 0
        else:
            r0 = sorted(train_views)[0]
            v0 = train_views[r0]
            n_f = min(len(v0["feed_id"]), (args.bench_batches + args.bench_warmup + 20) * args.batch_feeds)
            c_l = np.diff(v0["c_off"][: n_f + 1]).astype(np.int32)
            h_l = np.minimum(np.diff(v0["h_off"][: n_f + 1]), args.hl).astype(np.int32)
            n_rows = int(c_l.sum())
            phys_X = np.random.default_rng(0).normal(0, 1, size=(n_rows, 24)).astype(np.float16) if use_physics else None
            phys_scaler = RobustScaler.fit(phys_X.astype(np.float32)) if use_physics and phys_X is not None else None
            phys_ple = PLESpec.fit(phys_X.astype(np.float32), n_bins=args.ple_bins) if use_physics and phys_X is not None else None
            n_phys = 24 if use_physics else 0
            row_starts = np.r_[0, np.cumsum(c_l[:-1], dtype=np.int64)] if n_f > 0 else np.zeros(0, dtype=np.int64)
            roster = FullRoster(
                shard_r=np.full(n_f, r0, dtype=np.int8),
                local_f=np.arange(n_f, dtype=np.int32),
                feed_id=v0["feed_id"][:n_f].astype(np.int64),
                c_len=c_l,
                h_len=h_l,
                is_w2h=(np.arange(n_f) % 10 == 0),
                is_high_conf_rand=(np.arange(n_f) % 20 == 0),
                phys_row_start=row_starts,
            )

        kd_offsets = None
        if kd_enabled and paths["kd_file"] is not None:
            kd_arr = np.load(paths["kd_file"], mmap_mode="r", allow_pickle=False)
            kd_offsets = {}
            cur = 0
            for r in sorted(train_views):
                kd_offsets[r] = cur
                cur += len(train_views[r]["item_id"])

        if args.use_cf and paths["cf_dir"] is not None:
            cf = CFStore(paths["cf_dir"], len(train_table), None, None, fixture=bool(args.fixture))
            if paths["cold_cf_path"] is not None:
                cf.bind_bridge(paths["cold_cf_path"], args.cold_cf_sha, device)

        mcfg = V4ModelConfig(
            d_model=args.d_model,
            heads=args.heads,
            hist_layers=args.hist_layers,
            cand_loops=args.cand_loops,
            ffn_mult=args.ffn_mult,
            dropout=args.dropout,
            hl=args.hl,
            use_cf=bool(args.use_cf and cf is not None),
            use_physics=use_physics,
            n_phys=n_phys,
            use_pos_bias=True,
            use_tail_pos_bias=bool(getattr(args, "tail_pos_bias", False)),
        )
        model = V4MonoTransformer(
            mcfg,
            phys_ple_edges=None if phys_ple is None else torch.from_numpy(phys_ple.edges),
            phys_ple_cols=None if phys_ple is None else phys_ple.col_indices,
        ).to(device)
        if device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        opt = torch.optim.AdamW(make_param_groups(model, args.weight_decay), lr=args.lr, fused=(device.type == "cuda"))

        flash_strict_ok = False
        flash_err = None
        if device.type == "cuda":
            model.train()
            opt.zero_grad(set_to_none=True)
            B_v, M_v, H_v = 4, 300, min(256, args.hl)
            c_lens_v = [5, 300, 42, 18]
            h_lens_v = [0, H_v, 17, 1]
            cm_v = torch.zeros((B_v, M_v), dtype=torch.bool, device=device)
            hm_v = torch.zeros((B_v, H_v), dtype=torch.bool, device=device)
            cy_v = torch.zeros((B_v, M_v), dtype=torch.float32, device=device)
            cpos_v = torch.full((B_v, M_v), -1, dtype=torch.int16, device=device)
            for i in range(B_v):
                cm_v[i, : c_lens_v[i]] = True
                hm_v[i, : h_lens_v[i]] = True
                cy_v[i, : min(2, c_lens_v[i] - 1)] = 1.0
                cpos_v[i, : c_lens_v[i]] = torch.arange(c_lens_v[i], dtype=torch.int16, device=device)
            syn_tab = torch.randint(-80, 80, (256, 128), dtype=torch.int8, device=device)
            syn_b = {
                "c_emb": torch.randint(0, 256, (B_v, M_v), device=device),
                "h_emb": torch.randint(0, 256, (B_v, H_v), device=device),
                "c_mask": cm_v,
                "h_mask": hm_v,
                "c_cat": torch.randint(0, N_CATS, (B_v, M_v), device=device),
                "h_cat": torch.randint(0, N_CATS, (B_v, H_v), device=device),
                "h_type": torch.randint(1, 6, (B_v, H_v), device=device),
                "h_src": torch.randint(1, 10, (B_v, H_v), device=device),
                "u_emb": torch.randn((B_v, 128), device=device),
                "c_f": torch.randn((B_v, M_v, 5), device=device),
                "c_x": torch.randn((B_v, M_v, PACK2_XK), device=device),
                "c_y": cy_v,
                "c_pos": cpos_v,
                "c_kd": torch.randn((B_v, M_v), device=device),
                "is_w2h": torch.tensor([False, True, True, False], device=device),
                "is_high_conf_rand": torch.tensor([False, True, False, False], device=device),
            }
            if mcfg.use_cf:
                syn_b["c_cf"] = F.normalize(torch.randn((B_v, M_v, CF_DIM), device=device), dim=-1)
                syn_b["h_cf"] = F.normalize(torch.randn((B_v, H_v, CF_DIM), device=device), dim=-1)
                syn_b["c_cf_mask"] = cm_v.clone()
                syn_b["h_cf_mask"] = hm_v.clone()
                syn_b["c_has_raw_cf"] = cm_v.clone()
            if mcfg.use_physics:
                syn_b["c_phys_raw"] = torch.randn((B_v, M_v, n_phys), device=device)
                syn_b["c_phys_norm"] = torch.randn((B_v, M_v, n_phys), device=device)
                syn_b["c_phys_fin"] = cm_v.unsqueeze(-1).expand(-1, -1, n_phys)
            try:
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                        out_v = model(syn_b, syn_tab, include_pos_bias=True, return_gen=(gen_weight > 0.0))
                        loss_v, _ = compute_v4_loss(out_v, syn_b, kd_weight=kd_weight, gen_weight=gen_weight)
                    loss_v.backward()
                torch.cuda.synchronize()
                require(bool(torch.isfinite(loss_v)), "nonfinite loss in strict FA-2 check")
                flash_strict_ok = True
            except Exception as exc:  # noqa: BLE001
                flash_err = f"{type(exc).__name__}: {exc}"
                if args.require_flash:
                    raise
            opt.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()

        all_batches = build_deterministic_epoch_batches(
            roster, w2h_repeat=1, batch_feeds=args.batch_feeds, token_budget=args.token_budget, seed=args.seed
        )
        need = args.bench_warmup + args.bench_batches
        bench_batches = [all_batches[i % len(all_batches)] for i in range(need)]

        def _stage_one(slots):
            return stage_pilot_batch_cpu(
                roster, slots, train_views, train_table, kd_arr, kd_offsets, xmu, xsd,
                phys_X if use_physics else None, phys_scaler, cf,
                hl=args.hl, include_physics=use_physics, include_kd=kd_enabled,
                pin=(device.type == "cuda"),
            )

        prefetcher = AsyncBatchPrefetcher(bench_batches, _stage_one, max_prefetch=3 if device.type == "cuda" else 1)
        amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16, enabled=True) if device.type == "cuda" else nullcontext()
        use_flash_ctx = device.type == "cuda" and flash_strict_ok

        model.train()
        measured_feeds = 0
        measured_tokens = 0
        t_start = None
        for idx, (payload, compact_t, raw_cf_cpu) in prefetcher:
            if idx == args.bench_warmup:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                t_start = time.monotonic()

            staged, tab_dev = move_staged_to_device(payload, compact_t, raw_cf_cpu, cf, device)
            opt.zero_grad(set_to_none=True)
            sdpa_ctx = sdpa_kernel(SDPBackend.FLASH_ATTENTION) if use_flash_ctx else nullcontext()
            with sdpa_ctx, amp_ctx:
                out = model(staged, tab_dev, include_pos_bias=True, return_gen=(gen_weight > 0.0))
                loss, _ = compute_v4_loss(out, staged, kd_weight=kd_weight, gen_weight=gen_weight)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            if idx >= args.bench_warmup:
                measured_feeds += int(staged["c_mask"].shape[0])
                measured_tokens += int(staged["c_mask"].sum().item() + staged["h_mask"].sum().item())

        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = max(1e-6, time.monotonic() - (t_start if t_start is not None else t0))
        feeds_per_sec = measured_feeds / elapsed
        ms_per_batch = (elapsed * 1000.0) / max(1, args.bench_batches)
        peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 3) if device.type == "cuda" else 0.0
        hrs_315m = TRAIN_FEEDS_FULL / max(feeds_per_sec, 1e-6) / 3600.0
        hrs_430k = 430_000.0 / max(feeds_per_sec, 1e-6) / 3600.0

        rep = {
            "status": "COMPLETE",
            "mode": "benchmark",
            "arm": args.arm,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "n_params": int(sum(p.numel() for p in model.parameters())),
            "config": asdict(mcfg),
            "batch_feeds": int(args.batch_feeds),
            "bench_warmup": int(args.bench_warmup),
            "bench_batches": int(args.bench_batches),
            "flash_attention_strict_verified": flash_strict_ok,
            "flash_attention_error": flash_err,
            "measured_feeds": measured_feeds,
            "elapsed_sec": round(elapsed, 3),
            "feeds_per_sec": round(feeds_per_sec, 2),
            "tokens_per_sec": round(measured_tokens / elapsed, 1),
            "ms_per_batch": round(ms_per_batch, 2),
            "peak_vram_gb": peak_vram_gb,
            "projected_hours_per_430k_pilot": round(hrs_430k, 3),
            "projected_hours_per_3.15M_epoch": round(hrs_315m, 3),
            "projected_cu_per_3.15M_epoch_l4_2.33cu_hr": round(hrs_315m * 2.33, 2),
            "projected_cu_per_3.15M_epoch_a100_8.4cu_hr": round(hrs_315m * 8.4, 2),
            "projected_cu_per_3.15M_epoch_a100_11.8cu_hr": round(hrs_315m * 11.8, 2),
            "peak_rss_mb": peak_rss_mb(),
        }
        if args.out is not None:
            args.out.mkdir(parents=True, exist_ok=True)
            json_out(args.out / "v4_benchmark_report.json", rep)
        print("V4_BENCHMARK_RESULT", json.dumps(rep, indent=2), flush=True)
        return rep
    finally:
        close_memmap_safe(phys_X)
        close_memmap_safe(kd_arr)
        close_memmap_safe(train_table)
        close_pack2_views(train_views)
        if cf is not None:
            cf.close()
        if temp_cache_ctx is not None:
            temp_cache_ctx.cleanup()


# ---------------------------------------------------------------------------
# Full-Scale Training + Milestone Checkpoints + Warm-Start + Hidden Export
# ---------------------------------------------------------------------------


def run_train_mode(args: argparse.Namespace, device: torch.device) -> dict:
    t0 = time.monotonic()
    export_train_teacher = getattr(args, "export_train_teacher", None)
    if args.out is None and export_train_teacher is not None:
        et_p = Path(export_train_teacher)
        out = et_p.parent if et_p.suffix.lower() == ".npy" else et_p
    else:
        require(args.out is not None, "--out directory is required for training")
        out = args.out
    require(
        not (args.resume is not None and args.init_from_ckpt is not None),
        "use either --resume or --init-from-ckpt, not both",
    )
    n_epochs = int(args.epochs)
    require(
        n_epochs >= 1 or (n_epochs == 0 and args.init_from_ckpt is not None),
        "--epochs must be >= 1 (or 0 when --init-from-ckpt is provided)",
    )
    out.mkdir(parents=True, exist_ok=True)

    use_physics, kd_weight, gen_weight = resolve_arm_settings(args)
    kd_weight_end = args.kd_weight_end
    kd_tau = float(getattr(args, "kd_tau", 1.0))
    kd_enabled = (n_epochs > 0) and ((kd_weight > 0.0) or (kd_weight_end is not None and kd_weight_end > 0.0))
    eval_fracs = parse_eval_fracs(getattr(args, "eval_every_frac", "0.50"))

    tail_pos_bias = bool(getattr(args, "tail_pos_bias", False))
    gen_vt_interleave_every = int(getattr(args, "gen_vt_interleave_every", 0) or 0)
    gen_vt_post_steps = int(getattr(args, "gen_vt_post_steps", 0) or 0)
    gen_vt_lr_raw = getattr(args, "gen_vt_lr", None)
    gen_vt_lr = float(gen_vt_lr_raw) if (gen_vt_lr_raw is not None and float(gen_vt_lr_raw) > 0.0) else (0.20 * float(args.lr))
    gen_vt_weight = float(getattr(args, "gen_vt_weight", 0.5))
    gen_vt_kd_weight = float(getattr(args, "gen_vt_kd_weight", 1.0))
    gen_vt_batch_feeds = int(getattr(args, "gen_vt_batch_feeds", 0) or args.batch_feeds)
    gen_vt_ema_decay = float(getattr(args, "gen_vt_ema_decay", 0.98))
    teacher_batch_feeds = int(getattr(args, "teacher_batch_feeds", 128) or 128)

    paths = resolve_input_files(args)
    require(len(paths["train_phys_shards"]) > 0, "missing train physics NPZ(s) (--pilot-npz, --physics-glob, or --physics-dir)")
    if use_physics:
        require(
            paths["val_physics_npz"] is not None and paths["test_physics_npz"] is not None,
            "--use-physics requires v4_val_physics.npz and v4_test_physics.npz",
        )
    if kd_enabled:
        require(paths["kd_file"] is not None and paths["kd_file"].is_file(), "KD enabled but --kd-file not found")

    raw_root = find_raw_root(args.inputs)
    train_views = open_pack2_train_shards(args.inputs)
    train_table = open_train_embeddings(raw_root)
    val_view, val_table = open_pack2_vt(args.inputs, raw_root, "val")
    test_view, test_table = open_pack2_vt(args.inputs, raw_root, "test")

    phys_X: np.ndarray | None = None
    kd_arr: np.ndarray | None = None
    cf: CFStore | None = None

    try:
        val_users, val_ts = read_vt_metadata(raw_root, "val", val_view["feed_id"].astype(np.int64))
        test_users, _ = read_vt_metadata(raw_root, "test", test_view["feed_id"].astype(np.int64))

        w2h_ids = None
        w2h_sha = None
        if paths["w2h_roster"] is not None:
            w2h_sha = sha256_file(paths["w2h_roster"])
            with np.load(paths["w2h_roster"], allow_pickle=False) as wf:
                w2h_ids = wf["feed_id"].astype(np.int64)

        cache_spec = args.phys_mmap_cache if args.phys_mmap_cache is not None else (out / "phys_cache")
        full_roster, phys_X, phys_info = load_train_physics_and_roster(
            paths["train_phys_shards"],
            train_views,
            use_physics=use_physics,
            w2h_feed_ids=w2h_ids,
            w2h_roster_sha=w2h_sha,
            hl=args.hl,
            phys_mmap_cache=None if args.phys_in_ram else cache_spec,
            phys_in_ram=bool(args.phys_in_ram),
            quiet=bool(args.quiet),
        )
        full_roster_feeds = int(len(full_roster.feed_id))
        roster = (
            subset_roster_max_feeds(full_roster, int(args.max_feeds), int(args.seed))
            if (args.max_feeds and args.max_feeds > 0)
            else full_roster
        )

        phys_val = load_physics_npz(paths["val_physics_npz"]) if paths["val_physics_npz"] is not None else None
        phys_test = load_physics_npz(paths["test_physics_npz"]) if paths["test_physics_npz"] is not None else None
        phys_columns: tuple[str, ...] | None = tuple(phys_info["columns"]) if use_physics else None
        if use_physics:
            assert phys_val is not None and phys_test is not None
            require(
                phys_columns == phys_val["columns"] == phys_test["columns"],
                "24-channel physics column schema mismatch across train/val/test!",
            )

        val_phys_map = align_physics_to_pack2_view(phys_val, val_view, require_full_coverage=True) if (use_physics and phys_val is not None) else None
        test_phys_map = align_physics_to_pack2_view(phys_test, test_view, require_full_coverage=True) if (use_physics and phys_test is not None) else None

        # KD teacher array (pack2 r=0..9 exact order; custom teacher supported with --kd-sha "")
        kd_offsets = None
        kd_sha_actual = None
        kd_dtype_str = None
        if kd_enabled and paths["kd_file"] is not None:
            kd_path = paths["kd_file"]
            kd_sha_actual = sha256_file(kd_path)
            if args.kd_sha is not None and args.kd_sha != "":
                require(kd_sha_actual == args.kd_sha.lower(), f"KD teacher SHA mismatch: {kd_sha_actual} != {args.kd_sha}")
            elif not args.fixture and args.kd_sha is None and kd_path.name == "kd_g4_gen_1411.npy":
                require(kd_sha_actual == G4_SHA, f"KD teacher SHA mismatch: {kd_sha_actual} != {G4_SHA}")
            kd_arr = np.load(kd_path, mmap_mode="r", allow_pickle=False)
            kd_dtype_str = str(kd_arr.dtype)
            kd_offsets = {}
            cur = 0
            for r in sorted(train_views):
                kd_offsets[r] = cur
                cur += len(train_views[r]["item_id"])
            require(len(kd_arr) == cur, f"KD length {len(kd_arr)} != pack2 train total rows {cur}")

        if args.use_cf and paths["cf_dir"] is not None:
            cf = CFStore(paths["cf_dir"], len(train_table), len(val_table), len(test_table), fixture=bool(args.fixture))
            if paths["cold_cf_path"] is not None:
                cf.bind_bridge(paths["cold_cf_path"], args.cold_cf_sha, device)

        # Resolve scalers & PLE (resume / init-from-ckpt / fit-only canonical 2M-row Train subsample!)
        resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume is not None else None
        init_ckpt = torch.load(args.init_from_ckpt, map_location="cpu", weights_only=False) if args.init_from_ckpt is not None else None
        init_ckpt_sha = sha256_file(args.init_from_ckpt) if args.init_from_ckpt is not None else None

        scaler_ckpt = resume_ckpt if resume_ckpt is not None else (init_ckpt if (init_ckpt is not None and args.init_keep_scalers) else None)
        if scaler_ckpt is not None:
            xmu = np.asarray(scaler_ckpt["xmu"], dtype=np.float32)
            xsd = np.asarray(scaler_ckpt["xsd"], dtype=np.float32)
            phys_scaler = RobustScaler.from_dict(scaler_ckpt["phys_scaler"]) if (use_physics and scaler_ckpt.get("phys_scaler")) else None
            phys_ple = PLESpec.from_dict(scaler_ckpt["phys_ple"]) if (use_physics and scaler_ckpt.get("phys_ple")) else None
        else:
            xmu, xsd = compute_pack2_xstat(train_views)
            if use_physics:
                assert phys_X is not None
                x_fit_p = sample_canonical_phys_rows(
                    roster, phys_X, sample_rows=int(args.phys_fit_sample_rows), seed=int(args.seed)
                )
                phys_scaler = RobustScaler.fit(x_fit_p, clip=6.0, sample_rows=len(x_fit_p), seed=int(args.seed))
                phys_ple = PLESpec.fit(x_fit_p, n_bins=args.ple_bins, sample_rows=len(x_fit_p), seed=int(args.seed))
                del x_fit_p
                gc.collect()
            else:
                phys_scaler = None
                phys_ple = None

        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)
            torch.set_float32_matmul_precision("high")

        mcfg = V4ModelConfig(
            d_model=args.d_model,
            heads=args.heads,
            hist_layers=args.hist_layers,
            cand_loops=args.cand_loops,
            ffn_mult=args.ffn_mult,
            dropout=args.dropout,
            hl=args.hl,
            use_cf=bool(args.use_cf and cf is not None),
            use_physics=use_physics,
            n_phys=int(phys_info["n_phys"]) if use_physics else 0,
            use_pos_bias=True,
            use_tail_pos_bias=tail_pos_bias,
            gen_pos=args.gen_pos,
            gen_neg=args.gen_neg,
            gen_rand_neg=args.gen_rand_neg,
        )
        if init_ckpt is not None:
            validate_init_ckpt_compatibility(init_ckpt, mcfg, phys_columns)

        model = V4MonoTransformer(
            mcfg,
            phys_ple_edges=None if phys_ple is None else torch.from_numpy(phys_ple.edges),
            phys_ple_cols=None if phys_ple is None else phys_ple.col_indices,
        ).to(device)

        init_weight_source = None
        init_load_mode = None
        if init_ckpt is not None:
            init_sd, init_weight_source = extract_model_state_from_ckpt(init_ckpt, use_ema=bool(args.init_use_ema))
            init_load_mode = load_init_state_dict(model, init_sd, mcfg)
            if not args.quiet:
                log(
                    f"Warm-started arm={args.arm} from {args.init_from_ckpt} "
                    f"(source={init_weight_source}, mode={init_load_mode}, ckpt_step={init_ckpt.get('step')}) "
                    f"with FRESH optimizer & schedule"
                )

        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay), use_buffers=True)
        ema.update_parameters(model)

        # Deterministic batch schedule across 0..epochs
        epoch_batches: list[np.ndarray] = []
        for ep in range(n_epochs):
            ep_b = build_deterministic_epoch_batches(
                roster,
                w2h_repeat=args.w2h_repeat,
                batch_feeds=args.batch_feeds,
                token_budget=args.token_budget,
                seed=int(args.seed) + ep * 10007,
            )
            epoch_batches.extend(ep_b)
        if args.max_steps and args.max_steps > 0 and n_epochs > 0:
            epoch_batches = epoch_batches[: args.max_steps]
        total_steps = len(epoch_batches)
        if n_epochs > 0:
            require(total_steps > 0, "empty epoch batch schedule")
            batch_order_sha = hashlib.sha256(
                np.concatenate([roster.feed_id[b] for b in epoch_batches]).astype("<i8").tobytes()
            ).hexdigest()
        else:
            batch_order_sha = hashlib.sha256(b"epochs=0").hexdigest()

        # Milestone step map from --eval-every-frac (default 0.50 -> ckpt_50pct.pt)
        milestone_steps: dict[int, tuple[str, int]] = {}
        for f_val in eval_fracs:
            pct = int(round(f_val * 100))
            st_f = max(1, min(total_steps - 1, int(round(f_val * total_steps)))) if total_steps > 1 else 0
            if 0 < st_f < total_steps:
                milestone_steps[st_f] = (f"ckpt_{pct:02d}pct", pct)

        opt = torch.optim.AdamW(
            make_param_groups(model, args.weight_decay),
            lr=args.lr,
            betas=(0.9, 0.98),
            fused=(device.type == "cuda"),
        )
        warmup_steps = max(1, int(round(args.warmup_frac * max(total_steps, 1))))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lr_lambda=lambda st: cosine_warmup_lambda(st, warmup_steps, max(total_steps, 1), min_ratio=args.min_lr_ratio)
        )

        start_step = 0
        if resume_ckpt is not None:
            require(resume_ckpt["arm"] == args.arm, f"resume checkpoint arm {resume_ckpt['arm']} != --arm {args.arm}")
            prev_meta = resume_ckpt.get("meta") or {}
            if prev_meta.get("batch_order_sha256") and not args.max_steps:
                require(
                    prev_meta["batch_order_sha256"] == batch_order_sha,
                    "resume checkpoint batch_order_sha256 differs from current batch schedule!",
                )
            model.load_state_dict(resume_ckpt["model"], strict=True)
            ema.load_state_dict(resume_ckpt["ema"], strict=True)
            opt.load_state_dict(resume_ckpt["optimizer"])
            sched.load_state_dict(resume_ckpt["scheduler"])
            start_step = int(resume_ckpt["step"])
            require(0 <= start_step <= total_steps, f"resume step {start_step} out of range [0, {total_steps}]")
            torch.set_rng_state(resume_ckpt["rng_torch"])
            if device.type == "cuda" and resume_ckpt.get("rng_cuda") is not None:
                torch.cuda.set_rng_state(resume_ckpt["rng_cuda"], device)
            np.random.set_state(resume_ckpt["rng_numpy"])
            random.setstate(resume_ckpt["rng_py"])
            if not args.quiet:
                log(f"Resumed arm={args.arm} from {args.resume} at step {start_step}/{total_steps}")
        del resume_ckpt, init_ckpt

        # Canonical Val reference structures (read-only evaluation metrics!)
        val_c_off = val_view["c_off"]
        val_c_len = np.diff(val_c_off)
        val_h_len = np.minimum(np.diff(val_view["h_off"]), args.hl)
        val_feed_rep = np.repeat(val_view["feed_id"].astype(np.int32), val_c_len)
        val_item_rep = val_view["item_id"].astype(np.int32)
        val_ord = np.lexsort((val_item_rep, val_feed_rep))
        val_y_canon = val_view["c_y"][val_ord].astype(np.int8)
        val_f_canon = val_feed_rep[val_ord]
        val_i_canon = val_item_rep[val_ord]
        val_canon_offs = feed_offsets_from_ids(val_f_canon)
        val_canon_left = val_canon_offs[:-1]
        val_canon_len = np.diff(val_canon_offs)
        val_pack_fids = val_view["feed_id"].astype(np.int64)
        val_f_ord = np.argsort(val_pack_fids)
        require(bool(np.array_equal(val_pack_fids[val_f_ord], val_f_canon[val_canon_left])), "Val canonical feed sort mismatch")
        val_users_c = val_users[val_f_ord]
        val_ts_c = val_ts[val_f_ord]
        val_hlen_c = val_h_len[val_f_ord]
        val_folds_c = official_folds(val_users_c, fixture=bool(args.fixture))

        unseen_source = "none"
        if args.novelty is not None and args.novelty.is_file():
            if not args.fixture:
                require(sha256_file(args.novelty) == NOVEL_SHA, "novelty panel SHA mismatch")
            g = (
                pl.scan_parquet(args.novelty)
                .filter(~pl.col("is_test"))
                .select("feed_id", "item_id", "s15_item_train_freq")
                .collect()
                .sort("feed_id", "item_id")
            )
            require(
                bool(np.array_equal(g["feed_id"].to_numpy(), val_f_canon))
                and bool(np.array_equal(g["item_id"].to_numpy(), val_i_canon)),
                "novelty panel key order mismatch",
            )
            unseen_val_mask = g["s15_item_train_freq"].to_numpy() == 0
            unseen_source = args.novelty.name
        elif cf is not None:
            v_emb = val_view["c_emb"][val_ord]
            v_ok = (v_emb >= 0) & (v_emb < len(cf.val))
            v_rows = np.full(len(v_emb), -1, dtype=np.int32)
            v_rows[v_ok] = cf.val[v_emb[v_ok]]
            unseen_val_mask = v_rows < 0
            unseen_source = "avito_cf_missing_proxy"
        else:
            unseen_val_mask = np.zeros(len(val_f_canon), dtype=bool)

        def _eval_val_now(tag: str) -> tuple[np.ndarray, dict]:
            vf, vi, vp, _ = predict_vt_split(
                ema.module, val_view, val_table, xmu, xsd,
                phys_val["X"] if (use_physics and phys_val is not None) else None,
                val_phys_map, phys_scaler, cf, "val", device,
                batch_feeds=args.eval_batch_feeds, hl=args.hl, use_physics=use_physics,
            )
            require(bool(np.array_equal(vf, val_f_canon)) and bool(np.array_equal(vi, val_i_canon)), "Val key order drifted")
            metrics, _ = evaluate_val_slices(
                {tag: vp}, val_y_canon, val_canon_left, val_canon_len,
                val_users_c, val_ts_c, val_hlen_c, test_users, unseen_val_mask, val_folds_c,
                fixture=bool(args.fixture),
            )
            return vp, metrics[tag]

        # Optional strictly history-only Val+Test pool (ZERO Val labels / candidates!)
        vt_pool: VTHistoryPool | None = None
        vt_interleave_round_cache: dict[int, list[tuple[str, np.ndarray]]] = {}
        if gen_vt_interleave_every > 0 or gen_vt_post_steps > 0:
            vt_pool = VTHistoryPool(val_view, val_table, test_view, test_table, hl=args.hl)
            if gen_vt_interleave_every > 0:
                vt_interleave_round_cache[0] = vt_pool.build_batches(gen_vt_batch_feeds, seed=int(args.seed) + 77777)
            if not args.quiet:
                log(
                    f"V4_GEN_VT_POOL feeds={vt_pool.total_feeds:,} (val={vt_pool.val_feeds:,}, test={vt_pool.test_feeds:,}) "
                    f"eligible={vt_pool.eligible_total_feeds:,} transitions={vt_pool.total_transitions:,} "
                    f"interleave_every={gen_vt_interleave_every} post_steps={gen_vt_post_steps}"
                )

        # --- Training Loop ---
        amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16, enabled=True) if device.type == "cuda" else nullcontext()
        ckpt_extra_meta = {
            "batch_order_sha256": batch_order_sha,
            "kd_weight": float(kd_weight),
            "kd_weight_end": None if kd_weight_end is None else float(kd_weight_end),
            "epochs": n_epochs,
            "max_feeds": int(args.max_feeds),
            "tail_pos_bias": tail_pos_bias,
            "gen_vt_interleave_every": gen_vt_interleave_every,
            "gen_vt_post_steps": gen_vt_post_steps,
        }
        checkpoints: dict[str, dict] = {}
        milestone_val: dict[str, dict] = {}
        trace: list[dict] = []
        win_loss = win_click = win_kd = win_gen = win_kd_act = win_kd_rat = win_gen_vt = 0.0
        win_n = 0
        win_gen_vt_n = 0
        tot_kd_act = tot_kd_rat = 0.0
        tot_steps_run = 0
        feeds_seen = 0
        gen_vt_interleave_steps = 0
        gen_vt_interleave_pairs = 0
        gen_vt_interleave_losses: list[float] = []
        t_train_start = time.monotonic()

        if total_steps > 0:
            rem_batches = epoch_batches[start_step:]

            def _stage_one(slots: np.ndarray):
                return stage_pilot_batch_cpu(
                    roster, slots, train_views, train_table, kd_arr, kd_offsets, xmu, xsd,
                    phys_X if use_physics else None, phys_scaler, cf,
                    hl=args.hl, include_physics=use_physics, include_kd=kd_enabled,
                    pin=(device.type == "cuda"),
                )

            prefetcher = AsyncBatchPrefetcher(rem_batches, _stage_one, max_prefetch=3 if device.type == "cuda" else 1)
            model.train()
            for local_i, (payload, compact_t, raw_cf_cpu) in prefetcher:
                step = start_step + local_i + 1
                eff_kd_w = scheduled_kd_weight(step, total_steps, kd_weight, kd_weight_end) if kd_enabled else 0.0
                staged, tab_dev = move_staged_to_device(payload, compact_t, raw_cf_cpu, cf, device)
                opt.zero_grad(set_to_none=True)

                with amp_ctx:
                    out_m = model(staged, tab_dev, include_pos_bias=True, return_gen=(gen_weight > 0.0))
                    loss, st = compute_v4_loss(
                        out_m, staged,
                        kd_weight=eff_kd_w,
                        gen_weight=gen_weight,
                        kd_tau=kd_tau,
                        aux_loop_weight=args.aux_loop_weight,
                        w2h_pos_scale=args.w2h_pos_scale,
                        pos_l2_weight=args.pos_l2_weight,
                    )

                require(bool(torch.isfinite(loss)), f"nonfinite loss at step {step}: {st}")
                loss.backward()

                if (
                    gen_vt_interleave_every > 0
                    and vt_pool is not None
                    and (step % gen_vt_interleave_every == 0)
                ):
                    base_len = len(vt_interleave_round_cache[0])
                    vt_idx = (step // gen_vt_interleave_every) - 1
                    vt_rnd = vt_idx // base_len
                    if vt_rnd not in vt_interleave_round_cache:
                        vt_interleave_round_cache[vt_rnd] = vt_pool.build_batches(
                            gen_vt_batch_feeds, seed=int(args.seed) + 77777 + vt_rnd * 1009
                        )
                    vt_sp, vt_ids = vt_interleave_round_cache[vt_rnd][vt_idx % base_len]
                    vt_payload, vt_compact, vt_cf = stage_vt_history_gen_batch_cpu(
                        vt_pool, vt_sp, vt_ids, cf, hl=args.hl, pin=(device.type == "cuda")
                    )
                    vt_staged, vt_tab = move_vt_history_to_device(vt_payload, vt_compact, vt_cf, cf, device)
                    with amp_ctx:
                        vt_hist = model.encode_history_causal(vt_staged, vt_tab)
                        vt_gen_loss, vt_gen_st = model.compute_gen_loss(vt_hist, vt_staged, vt_tab)
                    require(bool(torch.isfinite(vt_gen_loss)), f"nonfinite interleaved gen_vt_loss at step {step}: {vt_gen_st}")
                    (gen_vt_weight * vt_gen_loss).backward()
                    vt_loss_f = float(vt_gen_loss.detach())
                    gen_vt_interleave_losses.append(vt_loss_f)
                    gen_vt_interleave_steps += 1
                    gen_vt_interleave_pairs += int(vt_gen_st.get("gen_pairs", 0))
                    win_gen_vt += vt_loss_f
                    win_gen_vt_n += 1

                gn = float(nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip))
                require(math.isfinite(gn), f"nonfinite grad norm at step {step}")
                opt.step()
                sched.step()
                ema.update_parameters(model)

                feeds_seen += int(staged["c_mask"].shape[0])
                win_loss += st["total"]
                win_click += st["click"]
                win_kd += st["kd"]
                win_gen += st["gen"]
                win_kd_act += st["kd_active_frac"]
                win_kd_rat += st["kd_ratio"]
                win_n += 1
                tot_kd_act += st["kd_active_frac"]
                tot_kd_rat += st["kd_ratio"]
                tot_steps_run += 1

                if step % args.log_every == 0 or step == total_steps or step == start_step + 1:
                    dt = max(1e-6, time.monotonic() - t_train_start)
                    denom = max(win_n, 1)
                    rec = {
                        "step": step,
                        "total_steps": total_steps,
                        "loss": round(win_loss / denom, 5),
                        "click": round(win_click / denom, 5),
                        "kd": round(win_kd / denom, 5),
                        "kd_weight": round(eff_kd_w, 4),
                        "kd_active_frac": round(win_kd_act / denom, 4),
                        "kd_ratio": round(win_kd_rat / denom, 4),
                        "gen": round(win_gen / denom, 5),
                        "gen_vt": round(win_gen_vt / win_gen_vt_n, 5) if win_gen_vt_n > 0 else None,
                        "gn": round(gn, 3),
                        "lr": float(opt.param_groups[0]["lr"]),
                        "feeds_per_sec": round(feeds_seen / dt, 1),
                    }
                    trace.append(rec)
                    if not args.quiet:
                        gv_str = f" gen_vt={rec['gen_vt']:.4f}" if rec["gen_vt"] is not None else ""
                        log(
                            f"V4_STEP arm={args.arm} {step:05d}/{total_steps} "
                            f"loss={rec['loss']:.4f} clk={rec['click']:.4f} kd={rec['kd']:.4f} "
                            f"kd_w={rec['kd_weight']:.2f} kd_act={rec['kd_active_frac']:.3f} kd_rat={rec['kd_ratio']:.2f} "
                            f"gen={rec['gen']:.4f}{gv_str} lr={rec['lr']:.2e} gn={rec['gn']:.2f} fps={rec['feeds_per_sec']:.1f}"
                        )
                    if step % args.log_every == 0 or step == total_steps:
                        win_loss = win_click = win_kd = win_gen = win_kd_act = win_kd_rat = win_gen_vt = 0.0
                        win_n = 0
                        win_gen_vt_n = 0

                if step in milestone_steps:
                    tag_m, pct_m = milestone_steps[step]
                    checkpoints[tag_m] = save_checkpoint(
                        out / f"{tag_m}.pt", model, ema, opt, sched,
                        step=step, total_steps=total_steps, arm=args.arm, cfg=mcfg,
                        xmu=xmu, xsd=xsd, phys_scaler=phys_scaler, phys_ple=phys_ple,
                        phys_columns=phys_columns, device=device, extra_meta=ckpt_extra_meta,
                    )
                    if not args.skip_mid_eval:
                        _, m_val = _eval_val_now(f"V4_{args.arm}_{pct_m}pct")
                        milestone_val[tag_m] = m_val
                        if not args.quiet:
                            log(
                                f"V4_CKPT_{pct_m}PCT arm={args.arm} A_disjoint={m_val['A_disjoint']['ndcg']} "
                                f"Oracle_B={m_val['Oracle_B']['ndcg']} last6h={m_val['val_last_6h']['ndcg']}"
                            )
                        model.train()

            train_elapsed = max(1e-6, time.monotonic() - t_train_start)
            checkpoints["ckpt_100pct"] = save_checkpoint(
                out / "ckpt_100pct.pt", model, ema, opt, sched,
                step=total_steps, total_steps=total_steps, arm=args.arm, cfg=mcfg,
                xmu=xmu, xsd=xsd, phys_scaler=phys_scaler, phys_ple=phys_ple,
                phys_columns=phys_columns, device=device, extra_meta=ckpt_extra_meta,
            )
        else:
            train_elapsed = 0.0

        # Optional Post-Epoch Unsupervised Val+Test GEN + Frozen-Parent W2H Self-KD Phase
        pre_gen_vt_post_val: dict | None = None
        gen_vt_post_report: dict | None = None
        gen_vt_post_steps_run = 0
        if gen_vt_post_steps > 0:
            assert vt_pool is not None
            if not args.skip_mid_eval:
                _, pre_gen_vt_post_val = _eval_val_now(f"V4_{args.arm}_pre_gen_vt_post")
                if not args.quiet:
                    log(
                        f"V4_PRE_GEN_VT_POST arm={args.arm} A_disjoint={pre_gen_vt_post_val['A_disjoint']['ndcg']} "
                        f"Oracle_B={pre_gen_vt_post_val['Oracle_B']['ndcg']} unseen={pre_gen_vt_post_val['unseen']['ndcg']} "
                        f"last6h={pre_gen_vt_post_val['val_last_6h']['ndcg']}"
                    )
            gen_vt_post_report = run_gen_vt_post_adaptation(
                model, ema, vt_pool, roster, train_views, train_table, xmu, xsd,
                phys_X if use_physics else None, phys_scaler, cf, device,
                post_steps=gen_vt_post_steps,
                post_lr=gen_vt_lr,
                gen_vt_weight=gen_vt_weight,
                gen_vt_kd_weight=gen_vt_kd_weight,
                kd_tau=kd_tau,
                aux_loop_weight=args.aux_loop_weight,
                batch_feeds=gen_vt_batch_feeds,
                hl=args.hl,
                use_physics=use_physics,
                weight_decay=args.weight_decay,
                grad_clip=args.grad_clip,
                post_ema_decay=gen_vt_ema_decay,
                seed=int(args.seed),
                log_every=max(1, min(args.log_every, max(1, gen_vt_post_steps // 5))),
                quiet=bool(args.quiet),
            )
            gen_vt_post_steps_run = int(gen_vt_post_report["steps"])
            checkpoints["ckpt_post_gen_vt"] = save_checkpoint(
                out / "ckpt_post_gen_vt.pt", model, ema, opt, sched,
                step=total_steps, total_steps=total_steps, arm=args.arm, cfg=mcfg,
                xmu=xmu, xsd=xsd, phys_scaler=phys_scaler, phys_ple=phys_ple,
                phys_columns=phys_columns, device=device,
                extra_meta={**ckpt_extra_meta, "unsupervised_gen_vt_post_steps": gen_vt_post_steps_run},
            )

        unsupervised_gen_vt_steps = int(gen_vt_interleave_steps + gen_vt_post_steps_run)
        gen_vt_interleave_summary: dict | None = None
        if gen_vt_interleave_steps > 0:
            q_iv = max(1, len(gen_vt_interleave_losses) // 4)
            fq_iv = float(np.mean(gen_vt_interleave_losses[:q_iv]))
            lq_iv = float(np.mean(gen_vt_interleave_losses[-q_iv:]))
            gen_vt_interleave_summary = {
                "every_k_train_steps": gen_vt_interleave_every,
                "steps": gen_vt_interleave_steps,
                "weight": gen_vt_weight,
                "pairs_trained": gen_vt_interleave_pairs,
                "initial_gen_vt_loss": round(float(gen_vt_interleave_losses[0]), 5),
                "final_gen_vt_loss": round(float(gen_vt_interleave_losses[-1]), 5),
                "first_quarter_gen_vt_loss": round(fq_iv, 5),
                "last_quarter_gen_vt_loss": round(lq_iv, 5),
                "gen_vt_loss_delta": round(lq_iv - fq_iv, 5),
            }

        # Final Val & Test inference (+ optional single-pass penultimate hidden capture!)
        hidden_report: dict | None = None
        if args.export_hidden:
            with tempfile.TemporaryDirectory(prefix="v4-hidden-raw-", dir=out) as h_scratch_str:
                h_scratch = Path(h_scratch_str)
                val_raw_p = h_scratch / "val_raw_hidden.npy"
                test_raw_p = h_scratch / "test_raw_hidden.npy"
                val_f, val_i, val_scores, val_hmeta = predict_vt_split(
                    ema.module, val_view, val_table, xmu, xsd,
                    phys_val["X"] if (use_physics and phys_val is not None) else None,
                    val_phys_map, phys_scaler, cf, "val", device,
                    batch_feeds=args.eval_batch_feeds, hl=args.hl, use_physics=use_physics,
                    hidden_memmap_path=val_raw_p,
                )
                test_f, test_i, test_scores, test_hmeta = predict_vt_split(
                    ema.module, test_view, test_table, xmu, xsd,
                    phys_test["X"] if (use_physics and phys_test is not None) else None,
                    test_phys_map, phys_scaler, cf, "test", device,
                    batch_feeds=args.eval_batch_feeds, hl=args.hl, use_physics=use_physics,
                    hidden_memmap_path=test_raw_p,
                )
                if not args.fixture:
                    require((len(val_f), key_sha(val_f, val_i)) == CANON["val"], "Val exported keys are not canonical")
                    require((len(test_f), key_sha(test_f, test_i)) == CANON["test"], "Test exported keys are not canonical")
                assert val_hmeta is not None and test_hmeta is not None
                hidden_report = export_hidden_vt_from_raw(
                    out,
                    {"val": val_raw_p, "test": test_raw_p},
                    {"val": val_hmeta, "test": test_hmeta},
                    key_sha(val_f, val_i),
                    key_sha(test_f, test_i),
                    arm=args.arm,
                    out_dim=int(args.hidden_dim),
                    svd_samples=int(args.hidden_svd_samples),
                    seed=HIDDEN_PCA_DEFAULT_SEED,
                    prefix=args.hidden_prefix,
                    fixture=bool(args.fixture),
                    quiet=bool(args.quiet),
                )
        else:
            val_f, val_i, val_scores, _ = predict_vt_split(
                ema.module, val_view, val_table, xmu, xsd,
                phys_val["X"] if (use_physics and phys_val is not None) else None,
                val_phys_map, phys_scaler, cf, "val", device,
                batch_feeds=args.eval_batch_feeds, hl=args.hl, use_physics=use_physics,
            )
            test_f, test_i, test_scores, _ = predict_vt_split(
                ema.module, test_view, test_table, xmu, xsd,
                phys_test["X"] if (use_physics and phys_test is not None) else None,
                test_phys_map, phys_scaler, cf, "test", device,
                batch_feeds=args.eval_batch_feeds, hl=args.hl, use_physics=use_physics,
            )
            if not args.fixture:
                require((len(val_f), key_sha(val_f, val_i)) == CANON["val"], "Val exported keys are not canonical")
                require((len(test_f), key_sha(test_f, test_i)) == CANON["test"], "Test exported keys are not canonical")

        # Optional Dynamic Physics-Aware Train Teacher Export (--export-train-teacher)
        teacher_export_report: dict | None = None
        if export_train_teacher is not None:
            src_ckpt_sha = (
                checkpoints["ckpt_post_gen_vt"]["sha256"]
                if "ckpt_post_gen_vt" in checkpoints
                else (checkpoints["ckpt_100pct"]["sha256"] if "ckpt_100pct" in checkpoints else init_ckpt_sha)
            )
            teacher_export_report = export_train_teacher_kd(
                ema.module,
                Path(export_train_teacher),
                full_roster,
                train_views,
                train_table,
                xmu,
                xsd,
                phys_X if use_physics else None,
                phys_scaler,
                cf,
                device,
                batch_feeds=teacher_batch_feeds,
                hl=args.hl,
                use_physics=use_physics,
                mcfg=mcfg,
                source_label=f"v4_mono_v2_{args.arm.lower()}",
                source_ckpt_sha=src_ckpt_sha,
                fixture=bool(args.fixture),
                quiet=bool(args.quiet),
            )

        # Evaluate ALL required Val slices (+ optional fixed-weight blend vs frozen anchor!)
        arm_label = f"V4_{args.arm}"
        eval_preds: dict[str, np.ndarray] = {arm_label: val_scores}
        anchor_receipts: dict[str, dict] = {}
        baselines: list[str] = []
        if args.anchor_dirs:
            a_parts = []
            for spec in args.anchor_dirs:
                name, sep, raw_p = spec.partition("=")
                require(bool(sep and name and raw_p), f"expected --anchor-dir NAME=PATH, got {spec}")
                p = Path(raw_p)
                vp_file = p / "val_scores.npz" if p.is_dir() else p
                with np.load(vp_file, allow_pickle=False) as ad:
                    require(
                        bool(np.array_equal(ad["feed_id"], val_f)) and bool(np.array_equal(ad["item_id"], val_i)),
                        f"anchor {name} keys out of canonical order",
                    )
                    sc_a = ad["scores"].astype(np.float32)
                a_parts.append(feed_z(sc_a, val_canon_left, val_canon_len))
                anchor_receipts[name] = {"file": str(vp_file), "sha256": sha256_file(vp_file)}
            anchor_z = feed_z(np.mean(a_parts, axis=0).astype(np.float32), val_canon_left, val_canon_len)
            v4_z = feed_z(val_scores, val_canon_left, val_canon_len)
            eval_preds["Anchor"] = anchor_z
            baselines.append("Anchor")
            for w in BLEND_WEIGHTS:
                if w in (0.0, 1.0):
                    continue
                eval_preds[f"Blend_w{w:.2f}"] = ((1.0 - w) * anchor_z + w * v4_z).astype(np.float32)

        val_metrics, _ = evaluate_val_slices(
            eval_preds, val_y_canon, val_canon_left, val_canon_len,
            val_users_c, val_ts_c, val_hlen_c, test_users, unseen_val_mask, val_folds_c,
            baselines=baselines, fixture=bool(args.fixture),
        )

        pred_pins = {
            "val": save_canonical_scores(out, "val_scores.npz", val_f, val_i, val_scores),
            "test": save_canonical_scores(out, "test_scores.npz", test_f, test_i, test_scores),
        }

        manifest = {
            "status": "COMPLETE",
            "arm": f"v4_mono_{args.arm.lower()}",
            "stage": f"ep{n_epochs}" if n_epochs in (0, 1, 2) else "active",
            "v4_stage": "stage1_full" if full_roster_feeds > 500_000 else "stage1_pilot",
            "history": int(args.hl),
            "valft_input": False,
            "training_updates_on_val": 0,
            "updates_units": "supervised neural optimizer steps on Val (ZERO)",
            "val_labels_used_in_pipeline": 0,
            "unsupervised_gen_vt_steps": unsupervised_gen_vt_steps,
            "unsupervised_gen_vt_interleave_steps": int(gen_vt_interleave_steps),
            "unsupervised_gen_vt_post_steps": int(gen_vt_post_steps_run),
            "external_teacher": False,
            "external_pack_fraction": 0.0,
            "test_labels_read": False,
            "fixture": bool(args.fixture),
            "fold_sha256": FOLD_SHA if not args.fixture else "fixture",
            "predictions": pred_pins,
            "hidden_export": None if hidden_report is None else {
                "manifest": hidden_report["manifest_file"],
                "manifest_sha256": hidden_report["manifest_sha256"],
                "val_shape": hidden_report["val_shape"],
                "test_shape": hidden_report["test_shape"],
                "files": hidden_report["files"],
            },
            "train_teacher_export": None if teacher_export_report is None else {
                "file": teacher_export_report["file"],
                "sha256": teacher_export_report["sha256"],
                "meta_file": teacher_export_report["meta_file"],
                "meta_sha256": teacher_export_report["meta_sha256"],
                "coverage_feed_frac": teacher_export_report["coverage_feed_frac"],
            },
            "binding": {
                "arm": args.arm,
                "use_physics": use_physics,
                "tail_pos_bias": tail_pos_bias,
                "kd_weight": float(kd_weight),
                "kd_weight_end": None if kd_weight_end is None else float(kd_weight_end),
                "kd_tau": kd_tau,
                "kd_file": paths["kd_file"].name if (kd_enabled and paths["kd_file"] is not None) else None,
                "kd_sha256": kd_sha_actual,
                "kd_dtype": kd_dtype_str,
                "gen_weight": float(gen_weight),
                "gen_vt_interleave_every": gen_vt_interleave_every,
                "gen_vt_post_steps": gen_vt_post_steps,
                "gen_vt_lr": gen_vt_lr if (gen_vt_post_steps > 0) else None,
                "gen_vt_weight": gen_vt_weight if (gen_vt_interleave_every > 0 or gen_vt_post_steps > 0) else None,
                "gen_vt_kd_weight": gen_vt_kd_weight if (gen_vt_post_steps > 0) else None,
                "cold_cf_bridge_sha256": cf.bridge_sha if cf is not None else None,
                "train_physics_shards": phys_info["shards"],
                "n_train_physics_shards": phys_info["n_shards"],
                "val_physics_npz_sha256": phys_val["sha256"] if (use_physics and phys_val is not None) else None,
                "test_physics_npz_sha256": phys_test["sha256"] if (use_physics and phys_test is not None) else None,
                "init_from_ckpt": None if args.init_from_ckpt is None else str(args.init_from_ckpt),
                "init_from_ckpt_sha256": init_ckpt_sha,
                "init_weight_source": init_weight_source,
                "init_load_mode": init_load_mode,
                "batch_order_sha256": batch_order_sha,
                "model_config": asdict(mcfg),
                "seed": int(args.seed),
                "epochs": n_epochs,
                "max_feeds": int(args.max_feeds),
                "w2h_repeat": int(args.w2h_repeat),
                "w2h_pos_scale": float(args.w2h_pos_scale),
                "pos_bias_discarded_at_inference": True,
                "total_steps": int(total_steps),
                "full_roster_feeds": full_roster_feeds,
                "unique_train_feeds": int(len(roster.feed_id)),
                "unique_prod_feeds": int((~roster.is_w2h).sum()),
                "unique_w2h_feeds": int(roster.is_w2h.sum()),
                "epoch_feeds_total": int(sum(len(b) for b in epoch_batches)),
            },
        }
        json_out(out / "forecast_manifest.json", manifest)

        key_slices = ("A", "A_disjoint", "Oracle_B", "H1", "H2", "short", "long", "unseen", "val_last_6h", "H=256", "H=0", "diff92")
        solo_summary = {sl: val_metrics[arm_label][sl]["ndcg"] for sl in key_slices if sl in val_metrics[arm_label]}

        report = {
            "status": "COMPLETE",
            "arm": args.arm,
            "script": Path(__file__).name,
            "script_sha256": sha256_file(Path(__file__)),
            "fixture": bool(args.fixture),
            "device": str(device),
            "n_params": int(sum(p.numel() for p in model.parameters())),
            "training_updates_on_val": 0,
            "val_labels_used_in_pipeline": 0,
            "unsupervised_gen_vt_steps": unsupervised_gen_vt_steps,
            "pos_bias_discarded_at_inference": True,
            "tail_pos_bias": tail_pos_bias,
            "use_physics": use_physics,
            "kd_weight": float(kd_weight),
            "kd_weight_end": None if kd_weight_end is None else float(kd_weight_end),
            "kd_file": paths["kd_file"].name if (kd_enabled and paths["kd_file"] is not None) else None,
            "kd_sha256": kd_sha_actual,
            "avg_kd_active_frac": round(tot_kd_act / max(tot_steps_run, 1), 5),
            "avg_kd_ratio": round(tot_kd_rat / max(tot_steps_run, 1), 5),
            "gen_weight": float(gen_weight),
            "gen_vt_interleave": gen_vt_interleave_summary,
            "gen_vt_post": gen_vt_post_report,
            "pre_gen_vt_post_val": pre_gen_vt_post_val,
            "init_from_ckpt": None if args.init_from_ckpt is None else str(args.init_from_ckpt),
            "init_from_ckpt_sha256": init_ckpt_sha,
            "init_weight_source": init_weight_source,
            "init_load_mode": init_load_mode,
            "phys_loader": {k: v for k, v in phys_info.items() if k != "columns"},
            "batch_order_sha256": batch_order_sha,
            "unseen_mask_source": unseen_source,
            "avg_train_feeds_per_sec": round(feeds_seen / max(train_elapsed, 1e-6), 2) if feeds_seen > 0 else 0.0,
            "train_seconds": round(train_elapsed, 2),
            "total_seconds": round(time.monotonic() - t0, 2),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 3) if device.type == "cuda" else 0.0,
            "peak_rss_mb": peak_rss_mb(),
            "solo_val_summary": solo_summary,
            "ckpt_50pct_val": milestone_val.get("ckpt_50pct"),
            "milestone_val": milestone_val,
            "val_metrics": val_metrics,
            "frozen_anchors": anchor_receipts,
            "checkpoints": checkpoints,
            "predictions": pred_pins,
            "hidden_export": hidden_report,
            "train_teacher_export": teacher_export_report,
            "forecast_manifest_sha256": sha256_file(out / "forecast_manifest.json"),
            "trace": trace,
        }
        json_out(out / "v4_mono_report.json", report)
        if not args.quiet:
            log(
                f"V4_COMPLETE arm={args.arm} A_disjoint={solo_summary['A_disjoint']} Oracle_B={solo_summary['Oracle_B']} "
                f"H1={solo_summary['H1']} H2={solo_summary['H2']} short={solo_summary['short']} long={solo_summary['long']} "
                f"last6h={solo_summary['val_last_6h']} H256={solo_summary['H=256']} "
                f"gen_vt_steps={unsupervised_gen_vt_steps} tail_pos={tail_pos_bias} "
                f"kd_act={report['avg_kd_active_frac']:.3f} kd_rat={report['avg_kd_ratio']:.2f} "
                f"fps={report['avg_train_feeds_per_sec']} ({report['total_seconds']}s)"
            )
        return report
    finally:
        close_memmap_safe(phys_X)
        close_memmap_safe(kd_arr)
        close_memmap_safe(train_table)
        close_memmap_safe(val_table)
        close_memmap_safe(test_table)
        close_pack2_views(train_views)
        close_pack2_views(val_view)
        close_pack2_views(test_view)
        if cf is not None:
            cf.close()


# ---------------------------------------------------------------------------
# Comprehensive Synthetic CPU Self-Test (--self-test)
# ---------------------------------------------------------------------------


def _build_synthetic_workspace(
    root: Path,
    *,
    seed: int = 20261202,
    flip_val_y: bool = False,
    mutate_phys_train: bool = False,
    n_phys_shards: int = 1,
    inject_dup_item: bool = False,
    omit_train_feed_ids: set[int] | None = None,
) -> dict[str, Path]:
    """Build complete synthetic /content/inputs layout with optional 2-shard physics & duplicate item_id."""
    rng = np.random.default_rng(seed)
    inputs = root / "inputs"
    raw = inputs / "avito-raw"
    pl_dir = inputs / "avito-pl"
    cf_dir = inputs / "avito-cf"
    vt_dir = inputs / "avito-pack2-vt"
    phys_dir = root / "physics"
    for d in (raw / "train" / "item_embeddings", raw / "val" / "impressions", raw / "test" / "impressions", pl_dir, cf_dir, vt_dir, phys_dir):
        d.mkdir(parents=True, exist_ok=True)

    n_tr_emb, n_val_emb, n_test_emb = 600, 320, 260
    tr_tab = rng.integers(-80, 81, size=(n_tr_emb, 128), dtype=np.int8)
    mm = np.memmap(raw / "train" / "item_embeddings" / "data.memmap", dtype=np.int8, mode="w+", shape=tr_tab.shape)
    mm[:] = tr_tab
    mm.flush()
    close_memmap_safe(mm)
    del mm
    (raw / "train" / "item_embeddings" / "data.meta").write_text(json.dumps({"shape": list(tr_tab.shape)}), encoding="utf-8")

    val_tab = np.vstack([rng.integers(-80, 81, size=(n_val_emb - 1, 128), dtype=np.int8), np.zeros((1, 128), dtype=np.int8)])
    test_tab = np.vstack([rng.integers(-80, 81, size=(n_test_emb - 1, 128), dtype=np.int8), np.zeros((1, 128), dtype=np.int8)])
    np.save(vt_dir / "val__tab.npy", val_tab)
    np.save(vt_dir / "test__tab.npy", test_tab)

    cf_vec = rng.integers(-80, 81, size=(400, CF_DIM), dtype=np.int8)
    cf_idx_tr = np.where(rng.random(n_tr_emb + 1) < 0.55, rng.integers(0, 400, size=n_tr_emb + 1), -1).astype(np.int32)
    cf_idx_tr[-1] = -1
    cf_idx_va = np.where(rng.random(n_val_emb) < 0.35, rng.integers(0, 400, size=n_val_emb), -1).astype(np.int32)
    cf_idx_va[-1] = -1
    cf_idx_te = np.where(rng.random(n_test_emb) < 0.35, rng.integers(0, 400, size=n_test_emb), -1).astype(np.int32)
    cf_idx_te[-1] = -1
    np.save(cf_dir / "cf_vec.npy", cf_vec)
    np.save(cf_dir / "cf_idx_train.npy", cf_idx_tr)
    np.save(cf_dir / "cf_idx_val_pack.npy", cf_idx_va)
    np.save(cf_dir / "cf_idx_test_pack.npy", cf_idx_te)

    torch.manual_seed(seed + 11)
    tr_mod = _ColdCFTranslatorV2(202, CF_V2_WIDTH)
    enc = {
        "global_mean": torch.zeros(CF_DIM, dtype=torch.float32),
        "cats": torch.arange(N_CATS, dtype=torch.long),
        "category_sum": torch.zeros((N_CATS, CF_DIM), dtype=torch.float32),
        "count": torch.ones(N_CATS, dtype=torch.float32),
        "mean": torch.zeros(5, dtype=torch.float32),
        "sd": torch.ones(5, dtype=torch.float32),
    }
    cold_path = cf_dir / "cold_cf_v2_model.pt"
    torch.save(
        {
            "schema": 1,
            "input_dim": 202,
            "width": CF_V2_WIDTH,
            "training_updates_on_val": 0,
            "external_teacher": False,
            "state_dict": tr_mod.state_dict(),
            "encoding": enc,
        },
        cold_path,
    )
    cold_sha = sha256_file(cold_path)

    phys_cols = [f"phys_{j:02d}" for j in range(24)]
    w_phys = rng.normal(0.0, 0.35, size=24).astype(np.float32)

    def _make_split_arrays(n_feeds: int, fid_start: int, emb_cap: int, include_pos_y: bool, force_h_edges: bool = False):
        c_lens = rng.integers(5, 22, size=n_feeds, dtype=np.int32)
        h_lens = rng.integers(0, 40, size=n_feeds, dtype=np.int32)
        if force_h_edges and n_feeds >= 6:
            h_lens[0] = 0
            h_lens[1] = 256
            h_lens[2] = 1
            h_lens[3] = 0
            c_lens[0] = 5
            c_lens[1] = 45
        c_off = np.r_[0, np.cumsum(c_lens, dtype=np.int64)]
        h_off = np.r_[0, np.cumsum(h_lens, dtype=np.int64)]
        nc, nh = int(c_off[-1]), int(h_off[-1])
        feed_id = np.arange(fid_start, fid_start + n_feeds, dtype=np.int64)
        item_id = np.concatenate([rng.choice(50_000, size=int(m), replace=False).astype(np.int32) for m in c_lens])
        c_emb = rng.integers(-1, emb_cap - 1, size=nc, dtype=np.int32)
        h_emb = rng.integers(-1, emb_cap - 1, size=nh, dtype=np.int32)
        c_cat = rng.integers(1, 20, size=nc, dtype=np.int8)
        h_cat = rng.integers(1, 20, size=nh, dtype=np.int8)
        h_type = rng.integers(1, 7, size=nh, dtype=np.int8)
        h_src = rng.integers(1, 12, size=nh, dtype=np.int8)
        c_f = rng.normal(0.0, 1.5, size=(nc, 5)).astype(np.float16)
        c_f[:, 3] = np.abs(c_f[:, 3]) * 50.0
        c_x = rng.normal(0.0, 1.0, size=(nc, PACK2_XK)).astype(np.float16)
        u_emb = rng.integers(-60, 61, size=(n_feeds, 128), dtype=np.int8)
        X_phys = rng.normal(0.0, 1.0, size=(nc, 24)).astype(np.float32)

        d = {
            "feed_id": feed_id,
            "u_emb": u_emb,
            "c_emb": c_emb,
            "c_cat": c_cat,
            "c_f": c_f,
            "c_x": c_x,
            "item_id": item_id,
            "h_emb": h_emb,
            "h_cat": h_cat,
            "h_type": h_type,
            "h_src": h_src,
            "c_off": c_off,
            "h_off": h_off,
        }
        if include_pos_y:
            c_pos = np.concatenate([np.arange(int(m), dtype=np.int16) for m in c_lens])
            lat = X_phys @ w_phys + rng.normal(0.0, 0.5, size=nc).astype(np.float32)
            c_y = np.zeros(nc, dtype=np.int8)
            for a, b in zip(c_off[:-1], c_off[1:]):
                k_clk = 1 if (b - a) < 12 else 2
                c_y[a + np.argsort(-lat[a:b])[:k_clk]] = 1
            d["c_pos"] = c_pos
            d["c_y"] = c_y
        return d, X_phys

    kd_parts = []
    kd_alt_parts = []
    feed_blocks: list[dict] = []
    for r in range(2):
        sd = inputs / f"avito-pack2-r{r}" / "nn"
        sd.mkdir(parents=True, exist_ok=True)
        arrs, xp = _make_split_arrays(24, 1000 + r * 100, n_tr_emb, include_pos_y=True, force_h_edges=(r == 0))

        # Optionally inject a real duplicate item_id inside feed 2 of shard 0 with distinct physics rows!
        if inject_dup_item and r == 0:
            c0, c1 = int(arrs["c_off"][2]), int(arrs["c_off"][3])
            require(c1 - c0 >= 5, "dup injection needs feed len >= 5")
            arrs["item_id"][c0] = 44444
            arrs["item_id"][c0 + 1] = 11111
            arrs["item_id"][c0 + 2] = 44444  # exact duplicate item_id in same feed!
            arrs["item_id"][c0 + 3] = 22222
            # Give the two duplicate item_id=44444 rows unmistakable distinct signatures
            xp[c0, :] = 1.25
            xp[c0 + 2, :] = -2.75

        for k, v in arrs.items():
            np.save(sd / f"{k}.npy", v)
        kd_parts.append(rng.normal(0.0, 1.0, size=len(arrs["item_id"])).astype(np.float16))
        kd_alt_parts.append(rng.normal(0.0, 1.0, size=len(arrs["item_id"])).astype(np.float16))

        rng_mut = np.random.default_rng(seed + 9999 + r)
        xp_use = (rng_mut.normal(0.0, 3.0, size=xp.shape).astype(np.float32) if mutate_phys_train else xp).astype(np.float16)
        w2h_flags = (np.arange(24) % 4 == 0)
        hcr_flags = (np.arange(24) % 8 == 0)
        for fi in range(24):
            c0, c1 = int(arrs["c_off"][fi]), int(arrs["c_off"][fi + 1])
            fid = int(arrs["feed_id"][fi])
            items_f = arrs["item_id"][c0:c1].astype(np.int32)
            # Store physics in canonical item_id sorted order (stable) to prove permutation + dup alignment!
            ord_f = np.argsort(items_f, kind="stable")
            feed_blocks.append(
                {
                    "feed_id": fid,
                    "item_id": items_f[ord_f],
                    "X": xp_use[c0:c1][ord_f],
                    "is_w2h": bool(w2h_flags[fi]),
                    "is_high_conf_rand": bool(hcr_flags[fi]),
                }
            )

    kd_path = pl_dir / "kd_g4_gen_1411.npy"
    kd_alt_path = pl_dir / "kd_mega_v3.npy"
    np.save(kd_path, np.concatenate(kd_parts))
    np.save(kd_alt_path, np.concatenate(kd_alt_parts))

    if omit_train_feed_ids:
        feed_blocks = [b for b in feed_blocks if b["feed_id"] not in omit_train_feed_ids]
    feed_blocks.sort(key=lambda b: b["feed_id"])

    def _write_train_phys_npz(target: Path, blocks: list[dict], *, prod_schema: bool) -> None:
        pf = np.concatenate([np.full(len(b["item_id"]), b["feed_id"], dtype=np.int32) for b in blocks])
        pi = np.concatenate([b["item_id"] for b in blocks]).astype(np.int32)
        px = np.concatenate([b["X"] for b in blocks], axis=0).astype(np.float16)
        f_uniq = np.asarray([b["feed_id"] for b in blocks], dtype=np.int32)
        f_len = np.asarray([len(b["item_id"]) for b in blocks], dtype=np.int32)
        f_left = np.r_[0, np.cumsum(f_len[:-1], dtype=np.int64)] if len(f_len) else np.zeros(0, dtype=np.int64)
        w2h_a = np.asarray([b["is_w2h"] for b in blocks], dtype=np.bool_)
        hcr_a = np.asarray([b["is_high_conf_rand"] for b in blocks], dtype=np.bool_)
        if prod_schema:
            np.savez(
                target,
                X=px,
                columns=np.asarray(phys_cols),
                feed_id=pf,
                item_id=pi,
                feed_ids_uniq=f_uniq,
                feed_left=f_left,
                feed_length=f_len,
                is_w2h=w2h_a,
                is_high_conf_rand=hcr_a,
                keys_sha256=np.asarray(key_sha(pf, pi)),
            )
        else:
            np.savez(
                target,
                X_phys=px,
                columns=np.asarray(phys_cols),
                feed_id=pf,
                item_id=pi,
                is_w2h=w2h_a,
                is_high_conf_rand=hcr_a,
                keys_sha256=np.asarray(key_sha(pf, pi)),
            )

    if n_phys_shards <= 1:
        _write_train_phys_npz(phys_dir / "v4_pilot_train.npz", feed_blocks, prod_schema=False)
    else:
        # Interleaved shard split mirroring v4_physics_panel.py's hash64(feed_id) % n_shards
        for s_i in range(n_phys_shards):
            sub_b = [b for b in feed_blocks if (b["feed_id"] % n_phys_shards) == s_i]
            _write_train_phys_npz(phys_dir / f"v4_pilot_train_s{s_i}of{n_phys_shards}.npz", sub_b, prod_schema=True)

    for sp, n_f, fid0, emb_cap, ts0, u0 in (
        ("val", 40, 5000, n_val_emb, 1_790_000_000, 5000),
        ("test", 20, 9000, n_test_emb, 1_790_300_000, 9000),
    ):
        arrs, xp = _make_split_arrays(n_f, fid0, emb_cap, include_pos_y=(sp == "val"), force_h_edges=(sp == "val"))
        if sp == "val" and flip_val_y:
            arrs["c_y"] = (arrs["c_y"] ^ 1).astype(np.int8)
        for k, v in arrs.items():
            if sp == "test" and k in ("c_y", "c_pos"):
                continue
            np.save(vt_dir / f"{sp}__{k}.npy", v)
        users = (u0 + np.arange(n_f, dtype=np.int64)).astype(np.int64)
        if sp == "test":
            users[0] = 5000
        ts = (ts0 + np.linspace(0, 72 * 3600, n_f)).astype(np.int64)
        pl.DataFrame({"feed_id": arrs["feed_id"], "user_id": users, "timestamp": ts}).write_parquet(
            raw / sp / "impressions" / "part-000.parquet"
        )
        f_rep = np.repeat(arrs["feed_id"].astype(np.int32), np.diff(arrs["c_off"]))
        i_rep = arrs["item_id"].astype(np.int32)
        ord_s = np.lexsort((i_rep, f_rep))
        np.savez(
            phys_dir / f"v4_{sp}_physics.npz",
            X_phys=xp[ord_s].astype(np.float16),
            columns=np.asarray(phys_cols),
            feed_id=f_rep[ord_s],
            item_id=i_rep[ord_s],
            keys_sha256=np.asarray(key_sha(f_rep[ord_s], i_rep[ord_s])),
        )

    return {
        "inputs": inputs,
        "phys_dir": phys_dir,
        "cold_cf_path": cold_path,
        "cold_cf_sha": cold_sha,
        "kd_path": kd_path,
        "kd_alt_path": kd_alt_path,
    }


def _make_selftest_ns(ws: dict[str, Path], out_dir: Path, **overrides) -> argparse.Namespace:
    base = dict(
        arm="B",
        inputs=ws["inputs"],
        physics_dir=ws["phys_dir"],
        physics_glob=None,
        pilot_npz=None,
        val_physics_npz=None,
        test_physics_npz=None,
        phys_mmap_cache=None,
        phys_in_ram=False,
        phys_fit_sample_rows=PHYS_FIT_SAMPLE_ROWS,
        kd_file=ws["kd_path"],
        kd_sha="",
        cf_dir=None,
        cold_cf_path=ws["cold_cf_path"],
        cold_cf_sha=ws["cold_cf_sha"],
        novelty=None,
        anchor_dirs=[],
        out=out_dir,
        resume=None,
        init_from_ckpt=None,
        init_use_ema=True,
        init_keep_scalers=True,
        d_model=64,
        heads=4,
        hist_layers=2,
        cand_loops=2,
        ffn_mult=2.0,
        dropout=0.05,
        hl=256,
        ple_bins=8,
        use_cf=True,
        use_physics=None,
        kd_weight=None,
        kd_weight_end=None,
        kd_tau=1.0,
        gen_weight=None,
        aux_loop_weight=0.25,
        w2h_repeat=2,
        w2h_pos_scale=0.25,
        pos_l2_weight=1e-4,
        batch_feeds=12,
        eval_batch_feeds=16,
        token_budget=0,
        epochs=1,
        max_feeds=0,
        eval_every_frac="0.50",
        lr=2e-3,
        weight_decay=0.01,
        warmup_frac=0.2,
        min_lr_ratio=0.1,
        ema_decay=0.95,
        grad_clip=2.0,
        gen_pos=256,
        gen_neg=128,
        gen_rand_neg=64,
        seed=PILOT_SEED_DEFAULT,
        max_steps=0,
        log_every=5,
        skip_mid_eval=False,
        export_hidden=False,
        hidden_dim=64,
        hidden_svd_samples=1000,
        hidden_prefix=None,
        tail_pos_bias=False,
        gen_vt_interleave_every=0,
        gen_vt_post_steps=0,
        gen_vt_lr=None,
        gen_vt_weight=0.5,
        gen_vt_kd_weight=1.0,
        gen_vt_batch_feeds=0,
        gen_vt_ema_decay=0.98,
        export_train_teacher=None,
        teacher_batch_feeds=128,
        fixture=True,
        quiet=True,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def run_self_test(out: Path | None = None, threads: int = 2) -> dict:
    """Comprehensive CPU self-test covering ALL original v4_mono_transformer checks + all 5 full-scale upgrades."""
    t0 = time.monotonic()
    configure_cpu_limits(threads)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu")
    checks: dict[str, object] = {}

    # ------------------------------------------------------------------
    # Check 1: Pathological fwd+bwd, causality, pos-discard, padding invariance,
    #          AND kd_active_frac==1.0 / stats['kd']>0.5 / partial-NaN KD safety!
    # ------------------------------------------------------------------
    arch_checks = {}
    for use_phys in (False, True):
        for cand_loops in (2, 3):
            torch.manual_seed(1000 + int(use_phys) * 10 + cand_loops)
            ple_e = torch.linspace(-2.0, 2.0, 17).unsqueeze(0).repeat(24, 1) if use_phys else None
            ple_c = np.arange(24, dtype=np.int64) if use_phys else None
            mcfg = V4ModelConfig(
                d_model=64, heads=4, hist_layers=2, cand_loops=cand_loops, ffn_mult=2.0,
                dropout=0.10, hl=256, use_cf=True, use_physics=use_phys, n_phys=24 if use_phys else 0,
                use_pos_bias=True, gen_pos=128, gen_neg=64, gen_rand_neg=32,
            )
            model = V4MonoTransformer(mcfg, phys_ple_edges=ple_e, phys_ple_cols=ple_c).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3)

            B = 4
            c_lens = [5, 300, 12, 8]
            h_lens = [0, 256, 15, 1]
            Mx, Hx = max(c_lens), max(h_lens)
            tab = torch.randint(-90, 91, (400, 128), dtype=torch.int8)
            tab[0].zero_()
            cm = torch.zeros((B, Mx), dtype=torch.bool)
            hm = torch.zeros((B, Hx), dtype=torch.bool)
            cy = torch.zeros((B, Mx), dtype=torch.float32)
            cpos = torch.full((B, Mx), -1, dtype=torch.int16)
            for i in range(B):
                cm[i, : c_lens[i]] = True
                hm[i, : h_lens[i]] = True
                cpos[i, : c_lens[i]] = torch.arange(c_lens[i], dtype=torch.int16)
            cy[0, 1] = 1.0
            cy[1, [0, 5, 17]] = 1.0
            cy[2, :] = 0.0
            cy[3, :8] = 1.0

            batch = {
                "c_emb": torch.randint(1, 400, (B, Mx)),
                "h_emb": torch.randint(1, 400, (B, Hx)),
                "c_mask": cm,
                "h_mask": hm,
                "c_cat": torch.randint(0, N_CATS, (B, Mx)),
                "h_cat": torch.randint(0, N_CATS, (B, Hx)),
                "h_type": torch.randint(1, 7, (B, Hx)),
                "h_src": torch.randint(1, 12, (B, Hx)),
                "u_emb": torch.randn((B, 128)),
                "c_f": torch.randn((B, Mx, 5)),
                "c_x": torch.randn((B, Mx, PACK2_XK)),
                "c_y": cy,
                "c_pos": cpos,
                "c_kd": torch.randn((B, Mx)),
                "is_w2h": torch.tensor([False, False, True, True]),
                "is_high_conf_rand": torch.tensor([False, False, True, False]),
                "c_cf": F.normalize(torch.randn((B, Mx, CF_DIM)), dim=-1),
                "h_cf": F.normalize(torch.randn((B, Hx, CF_DIM)), dim=-1),
                "c_cf_mask": cm.clone(),
                "h_cf_mask": hm.clone(),
                "c_has_raw_cf": cm & (torch.rand((B, Mx)) < 0.5),
            }
            if use_phys:
                pr = torch.randn((B, Mx, 24))
                pr[0, 0, 3] = float("nan")
                batch["c_phys_raw"] = pr
                batch["c_phys_norm"] = torch.nan_to_num(pr, nan=0.0).clamp(-6.0, 6.0)
                batch["c_phys_fin"] = torch.isfinite(pr) & cm.unsqueeze(-1)

            model.train()
            opt.zero_grad(set_to_none=True)
            out_tr = model(batch, tab, include_pos_bias=True, return_gen=True)
            loss, stats = compute_v4_loss(out_tr, batch, kd_weight=4.0, gen_weight=0.5, aux_loop_weight=0.25)
            require(bool(torch.isfinite(loss)), f"phys={use_phys} L={cand_loops}: nonfinite loss {stats}")
            require(stats["kd"] > 0.5, f"phys={use_phys} L={cand_loops}: KD loss collapsed to {stats['kd']}")
            require(stats["kd_active_frac"] == 1.0, f"phys={use_phys} L={cand_loops}: expected kd_active_frac==1.0, got {stats['kd_active_frac']}")
            require(stats["kd_ratio"] > 0.0, f"phys={use_phys} L={cand_loops}: expected kd_ratio > 0, got {stats['kd_ratio']}")

            # Verify partial-NaN & +inf KD masking telemetry (1 of 4 feeds masked -> 0.75 active!)
            b_nan_kd = dict(batch)
            kd_partial = batch["c_kd"].clone()
            kd_partial[2, :] = float("nan")
            kd_partial[0, 0] = float("inf")  # must be masked cleanly, NOT clamped to +6.0!
            b_nan_kd["c_kd"] = kd_partial
            l_part, st_part = compute_v4_loss(out_tr, b_nan_kd, kd_weight=4.0, gen_weight=0.5)
            require(bool(torch.isfinite(l_part)) and abs(st_part["kd_active_frac"] - 0.75) < 1e-6, f"partial NaN KD failed: {st_part}")

            with torch.no_grad():
                _s_ref = out_tr["click"].detach().float()
                _y_exp = torch.exp(batch["c_kd"].float().clamp(-6.0, 6.0)) * cm.float()
                _tgt_exp = _y_exp / _y_exp.sum(dim=1, keepdim=True).clamp_min(1e-12)
                _lp_ref = F.log_softmax(_s_ref.masked_fill(~cm, -torch.inf), dim=1).masked_fill(~cm, 0.0)
                _kd_ref = float(-(_tgt_exp * _lp_ref).sum(dim=1).mean())
                require(abs(stats["kd"] - _kd_ref) < 1e-5, f"kd parity err: {stats['kd']} vs {_kd_ref}")
            loss.backward()
            for pname, p in model.named_parameters():
                if p.grad is not None:
                    require(bool(torch.isfinite(p.grad).all()), f"phys={use_phys} L={cand_loops}: nonfinite grad on {pname}")
            assert model.pos_head is not None
            pos_grad = sum(float(p.grad.abs().sum()) for p in model.pos_head.parameters() if p.grad is not None)
            require(math.isfinite(pos_grad) and pos_grad > 0.0, "pos_head received zero grad during prod training")
            if use_phys:
                assert model.phys_dense_proj is not None and model.phys_ple is not None
                p_grad = sum(float(p.grad.abs().sum()) for p in model.phys_dense_proj.parameters() if p.grad is not None)
                ple_grad = sum(float(p.grad.abs().sum()) for p in model.phys_ple.parameters() if p.grad is not None)
                require(p_grad > 0.0 and ple_grad > 0.0, "physics proj or PLE received zero grad!")
            opt.step()

            model.eval()
            with torch.no_grad():
                p1 = model(batch, tab, include_pos_bias=False)["click"]
                b_mut_pos = dict(batch)
                b_mut_pos["c_pos"] = torch.randint(0, 300, cpos.shape, dtype=torch.int16)
                p2 = model(b_mut_pos, tab, include_pos_bias=False)["click"]
                p3 = model(b_mut_pos, tab, include_pos_bias=True)["click"]
                pos_diff = max(float((p1 - p2).abs().max()), float((p1 - p3).abs().max()))
                require(bool(torch.equal(p1, p2)) and bool(torch.equal(p1, p3)), f"c_pos leaked at eval: diff={pos_diff}")

                h_ref = model.encode_history_causal(batch, tab)["h_enc_chron"]
                b_mut_h0 = dict(batch)
                b_mut_h0["h_emb"] = batch["h_emb"].clone()
                b_mut_h0["h_cat"] = batch["h_cat"].clone()
                b_mut_h0["h_type"] = batch["h_type"].clone()
                b_mut_h0["h_src"] = batch["h_src"].clone()
                b_mut_h0["h_cf"] = batch["h_cf"].clone()
                b_mut_h0["h_emb"][:, 0] = (batch["h_emb"][:, 0] + 137) % 399 + 1
                b_mut_h0["h_cat"][:, 0] = (batch["h_cat"][:, 0] + 17) % N_CATS
                b_mut_h0["h_type"][:, 0] = (batch["h_type"][:, 0] % 6) + 1
                b_mut_h0["h_src"][:, 0] = (batch["h_src"][:, 0] + 9) % N_SRCS
                b_mut_h0["h_cf"][:, 0] = -batch["h_cf"][:, 0]
                h_mut = model.encode_history_causal(b_mut_h0, tab)["h_enc_chron"]

                max_older_diff = 0.0
                newest_changed = False
                for bi_i, hl_i in enumerate(h_lens):
                    older_diff = float((h_ref[bi_i, : max(1, hl_i)] - h_mut[bi_i, : max(1, hl_i)]).abs().max())
                    max_older_diff = max(max_older_diff, older_diff)
                    if hl_i >= 2:
                        if float((h_ref[bi_i, hl_i] - h_mut[bi_i, hl_i]).abs().max()) > 1e-4:
                            newest_changed = True
                require(max_older_diff == 0.0, f"CRITICAL CAUSAL GEN LEAK: {max_older_diff}")
                require(newest_changed, "mutating h_0 did not change h_0's own causal state!")

                b_single = {
                    k: (v[:1, :5] if k.startswith("c_") else (v[:1, :1] if k.startswith("h_") else v[:1]))
                    for k, v in batch.items()
                }
                p_single = model(b_single, tab, include_pos_bias=False)["click"]
                pad_err = float((p_single[0] - p1[0, :5]).abs().max())
                require(pad_err < 1e-5, f"padding invariance failed: err={pad_err}")

            arch_checks[f"phys{int(use_phys)}_L{cand_loops}"] = {
                "finite_loss_and_grads": True,
                "kd_loss": round(stats["kd"], 4),
                "kd_active_frac": stats["kd_active_frac"],
                "kd_ratio": round(stats["kd_ratio"], 4),
                "partial_nan_kd_active_frac": st_part["kd_active_frac"],
                "causal_gen_older_diff_on_h0_mutation": max_older_diff,
                "pos_bias_eval_diff_on_pos_mutation": pos_diff,
                "padding_invariance_max_err": round(pad_err, 8),
                "n_params": int(sum(p.numel() for p in model.parameters())),
            }
    checks["unit_pathological_causality_pos_padding_kd"] = arch_checks

    # Check 2: W2H position-bias attenuation
    pb_test = torch.ones((3, 6), dtype=torch.float32) * 2.0
    cm_t = torch.ones((3, 6), dtype=torch.bool)
    cy_t = torch.zeros((3, 6), dtype=torch.float32)
    cy_t[:, 0] = 1.0
    s_zero = torch.zeros((3, 6), dtype=torch.float32, requires_grad=True)
    pb_mut = pb_test.clone()
    pb_mut[1] = torch.linspace(-5.0, 5.0, 6)
    b_pb = {
        "c_mask": cm_t,
        "c_y": cy_t,
        "is_w2h": torch.tensor([False, True, True]),
        "is_high_conf_rand": torch.tensor([False, True, False]),
    }
    l_a, _ = compute_v4_loss({"loop_scores": [s_zero], "pos_bias": pb_test}, b_pb, kd_weight=0.0, gen_weight=0.0, pos_l2_weight=0.0)
    l_b, _ = compute_v4_loss({"loop_scores": [s_zero], "pos_bias": pb_mut}, b_pb, kd_weight=0.0, gen_weight=0.0, pos_l2_weight=0.0)
    require(abs(float(l_a - l_b)) == 0.0, "high-confidence randomized W2H feed was affected by pos_bias!")
    checks["w2h_high_conf_pos_zero_verified"] = True

    with tempfile.TemporaryDirectory(prefix="v4-mono-full-selftest-") as tmp:
        tmp_p = Path(tmp)
        ws_a = _build_synthetic_workspace(tmp_p / "ws_a", seed=20261202, flip_val_y=False, mutate_phys_train=False, n_phys_shards=1)
        ws_b = _build_synthetic_workspace(tmp_p / "ws_b", seed=20261202, flip_val_y=True, mutate_phys_train=False, n_phys_shards=1)
        ws_mut = _build_synthetic_workspace(tmp_p / "ws_mut", seed=20261202, flip_val_y=False, mutate_phys_train=True, n_phys_shards=1)
        ws_2s = _build_synthetic_workspace(tmp_p / "ws_2s", seed=20261202, flip_val_y=False, mutate_phys_train=False, n_phys_shards=2)
        ws_dup = _build_synthetic_workspace(tmp_p / "ws_dup", seed=20261202, flip_val_y=False, mutate_phys_train=False, n_phys_shards=2, inject_dup_item=True)

        # ------------------------------------------------------------------
        # Check 3: Duplicate (feed_id, item_id) inside a synthetic Train feed!
        # ------------------------------------------------------------------
        dup_views = open_pack2_train_shards(ws_dup["inputs"])
        dup_phys_X = None
        try:
            dup_shards = sorted(ws_dup["phys_dir"].glob("v4_pilot_train_s*of*.npz"))
            require(len(dup_shards) == 2, "expected 2 shards in dup workspace")
            dup_roster, dup_phys_X, _ = load_train_physics_and_roster(
                dup_shards, dup_views, use_physics=True, hl=256,
                phys_mmap_cache=tmp_p / "dup_cache", phys_in_ram=False, quiet=True,
            )
            # Feed 1002 (index 2 in shard 0) has duplicate item_id=44444 at pos 0 (val=+1.25) and pos 2 (val=-2.75)
            slot_dup = int(np.flatnonzero(dup_roster.feed_id == 1002)[0])
            p0_dup = int(dup_roster.phys_row_start[slot_dup])
            m_dup = int(dup_roster.c_len[slot_dup])
            dup_block = np.asarray(dup_phys_X[p0_dup : p0_dup + m_dup], dtype=np.float32)
            # Exact bijection check: pos 0 received +1.25 and pos 2 received -2.75 (order-preserving stable match!)
            require(
                bool(np.allclose(dup_block[0], 1.25, atol=1e-3))
                and bool(np.allclose(dup_block[2], -2.75, atol=1e-3)),
                f"duplicate item_id bijection failed: row0={dup_block[0, 0]} row2={dup_block[2, 0]}",
            )
        finally:
            close_memmap_safe(dup_phys_X)
            close_pack2_views(dup_views)

        rep_dup = run_train_mode(_make_selftest_ns(ws_dup, tmp_p / "out_dup", max_steps=2, skip_mid_eval=True), device)
        require(rep_dup["status"] == "COMPLETE", "training on duplicate item_id feed failed")
        checks["duplicate_train_item_id_bijection"] = {
            "passed": True,
            "dup_feed_id": 1002,
            "pos0_phys0": 1.25,
            "pos2_phys0": -2.75,
            "trained_cleanly": True,
        }

        # ------------------------------------------------------------------
        # Check 4: End-to-end 3-Arm (A, B, C) + Resume + Val-flip + --export-hidden!
        # ------------------------------------------------------------------
        arm_reports = {}
        batch_shas = {}
        for arm in ("A", "B", "C"):
            out_dir = tmp_p / f"out_arm_{arm}"
            cfg_ns = _make_selftest_ns(ws_a, out_dir, arm=arm, export_hidden=(arm == "B"))
            rep = run_train_mode(cfg_ns, device)
            man = json.loads((out_dir / "forecast_manifest.json").read_bytes())
            require(
                man["status"] == "COMPLETE"
                and man["training_updates_on_val"] == 0
                and man["valft_input"] is False
                and man["val_labels_used_in_pipeline"] == 0
                and man["external_teacher"] is False
                and man["external_pack_fraction"] == 0.0
                and man["test_labels_read"] is False,
                f"Arm {arm}: manifest provenance violated",
            )
            require(
                (out_dir / "ckpt_50pct.pt").is_file()
                and (out_dir / "ckpt_100pct.pt").is_file()
                and (out_dir / "val_scores.npz").is_file()
                and (out_dir / "test_scores.npz").is_file(),
                f"Arm {arm}: missing checkpoints or canonical NPZ exports",
            )
            require(
                man["binding"]["unique_prod_feeds"] == 36
                and man["binding"]["unique_w2h_feeds"] == 12
                and man["binding"]["epoch_feeds_total"] == 60,
                f"Arm {arm}: unexpected 2x W2H feed census {man['binding']}",
            )
            if arm in ("A", "B"):
                require(rep["avg_kd_active_frac"] == 1.0, f"Arm {arm}: expected avg_kd_active_frac==1.0, got {rep['avg_kd_active_frac']}")
                require(rep["avg_kd_ratio"] > 0.0, f"Arm {arm}: expected avg_kd_ratio > 0")
            else:
                require(rep["avg_kd_active_frac"] == 0.0, f"Arm C: expected avg_kd_active_frac==0.0, got {rep['avg_kd_active_frac']}")

            for sl in ("A_disjoint", "Oracle_B", "H1", "H2", "short", "long", "unseen", "val_last_6h", "H=256", "H=0"):
                require(sl in rep["solo_val_summary"], f"Arm {arm}: missing Val slice {sl}")

            batch_shas[arm] = rep["batch_order_sha256"]
            arm_reports[arm] = {
                "use_physics": rep["use_physics"],
                "kd_weight": rep["kd_weight"],
                "avg_kd_active_frac": rep["avg_kd_active_frac"],
                "avg_kd_ratio": rep["avg_kd_ratio"],
                "A_disjoint": rep["solo_val_summary"]["A_disjoint"],
                "Oracle_B": rep["solo_val_summary"]["Oracle_B"],
                "training_updates_on_val": man["training_updates_on_val"],
            }

            if arm == "A":
                out_a_mut = tmp_p / "out_arm_A_mutphys"
                run_train_mode(_make_selftest_ns(ws_mut, out_a_mut, arm="A"), device)
                with np.load(out_dir / "val_scores.npz") as v1, np.load(out_a_mut / "val_scores.npz") as v2:
                    require(np.array_equal(v1["scores"], v2["scores"]), "CRITICAL: Arm A depended on X_phys!")
                arm_reports["A"]["no_physics_bit_exact_invariance"] = True

            if arm == "B":
                # 4a. Resume from ckpt_50pct.pt
                out_b_res = tmp_p / "out_arm_B_resume"
                rep_res = run_train_mode(_make_selftest_ns(ws_a, out_b_res, arm="B", resume=out_dir / "ckpt_50pct.pt"), device)
                require(rep_res["status"] == "COMPLETE", "Arm B resume from 50% failed")
                with np.load(out_dir / "val_scores.npz") as v_orig, np.load(out_b_res / "val_scores.npz") as v_res:
                    res_diff = float(np.max(np.abs(v_orig["scores"] - v_res["scores"])))
                    require(res_diff < 1e-5, f"Arm B resume drifted by {res_diff}")
                arm_reports["B"]["resume_50pct_max_diff"] = round(res_diff, 8)

                # 4b. Val target-flip invariance on scores AND --export-hidden (0.0 diff!)
                out_b_flip = tmp_p / "out_arm_B_valflip"
                run_train_mode(_make_selftest_ns(ws_b, out_b_flip, arm="B", export_hidden=True), device)
                with np.load(out_dir / "val_scores.npz") as v1, np.load(out_b_flip / "val_scores.npz") as v2, \
                     np.load(out_dir / "test_scores.npz") as t1, np.load(out_b_flip / "test_scores.npz") as t2:
                    require(
                        np.array_equal(v1["scores"], v2["scores"]) and np.array_equal(t1["scores"], t2["scores"]),
                        "CRITICAL: Val target flip changed Arm B predictions!",
                    )
                    n_val_rows = len(v1["scores"])
                    n_test_rows = len(t1["scores"])

                vh_a = np.load(out_dir / "val_hidden.npy", allow_pickle=False)
                th_a = np.load(out_dir / "test_hidden.npy", allow_pickle=False)
                vh_b = np.load(out_b_flip / "val_hidden.npy", allow_pickle=False)
                th_b = np.load(out_b_flip / "test_hidden.npy", allow_pickle=False)
                require(
                    vh_a.dtype == np.float16 and th_a.dtype == np.float16
                    and vh_a.shape == (n_val_rows, 64) and th_a.shape == (n_test_rows, 64)
                    and bool(np.isfinite(vh_a).all()) and bool(np.isfinite(th_a).all()),
                    f"invalid exported hidden arrays: val={vh_a.shape}/{vh_a.dtype} test={th_a.shape}/{th_a.dtype}",
                )
                hid_val_flip_diff = float(np.max(np.abs(vh_a.astype(np.float32) - vh_b.astype(np.float32))))
                hid_test_flip_diff = float(np.max(np.abs(th_a.astype(np.float32) - th_b.astype(np.float32))))
                require(
                    hid_val_flip_diff == 0.0 and hid_test_flip_diff == 0.0,
                    f"CRITICAL: Val target flip changed exported hidden states ({hid_val_flip_diff}, {hid_test_flip_diff})",
                )
                hman = json.loads((out_dir / "hidden_manifest.json").read_bytes())
                require(
                    hman["status"] == "COMPLETE"
                    and hman["val_labels_read"] is False
                    and hman["test_labels_read"] is False
                    and hman["training_updates_on_val"] == 0
                    and hman["val_shape"] == [n_val_rows, 64]
                    and hman["test_shape"] == [n_test_rows, 64],
                    "hidden_manifest.json provenance check failed",
                )
                checks["export_hidden_64d_fp16"] = {
                    "val_shape": list(vh_a.shape),
                    "test_shape": list(th_a.shape),
                    "dtype": str(vh_a.dtype),
                    "all_finite": True,
                    "val_target_flip_diff": hid_val_flip_diff,
                    "test_target_flip_diff": hid_test_flip_diff,
                    "head_parity_max_err": hman["head_parity_max_err"],
                    "evr_sum": hman["pca"]["explained_var_ratio_sum"],
                }
                arm_reports["B"]["val_target_flip_bit_exact_invariance"] = True

        require(batch_shas["A"] == batch_shas["B"] == batch_shas["C"], f"batch order diverged: {batch_shas}")
        checks["identical_batch_order_across_A_B_C"] = True
        checks["batch_order_sha256"] = batch_shas["A"]
        checks["mini_pilot_3_arms"] = arm_reports

        # ------------------------------------------------------------------
        # Check 5: Bit-exact 2-shard vs 1-file equivalence via memmap cache + cache reuse!
        # ------------------------------------------------------------------
        shared_cache = tmp_p / "shared_2s_cache"
        out_2s_1 = tmp_p / "out_arm_B_2shard_cold"
        rep_2s_1 = run_train_mode(
            _make_selftest_ns(ws_2s, out_2s_1, arm="B", phys_mmap_cache=shared_cache), device
        )
        require(rep_2s_1["phys_loader"]["n_shards"] == 2 and rep_2s_1["phys_loader"]["cache_hit"] is False, "expected 2-shard cold build")
        require(rep_2s_1["batch_order_sha256"] == batch_shas["B"], "2-shard batch_order_sha256 != 1-file!")

        out_2s_2 = tmp_p / "out_arm_B_2shard_warmcache"
        rep_2s_2 = run_train_mode(
            _make_selftest_ns(ws_2s, out_2s_2, arm="B", phys_mmap_cache=shared_cache), device
        )
        require(rep_2s_2["phys_loader"]["cache_hit"] is True, "expected cache hit on second run with same --phys-mmap-cache")

        with np.load(tmp_p / "out_arm_B" / "val_scores.npz") as v1f, \
             np.load(out_2s_1 / "val_scores.npz") as v2s, \
             np.load(out_2s_2 / "val_scores.npz") as v2c, \
             np.load(tmp_p / "out_arm_B" / "test_scores.npz") as t1f, \
             np.load(out_2s_1 / "test_scores.npz") as t2s:
            diff_val_2s = float(np.max(np.abs(v1f["scores"] - v2s["scores"])))
            diff_test_2s = float(np.max(np.abs(t1f["scores"] - t2s["scores"])))
            diff_val_cache = float(np.max(np.abs(v1f["scores"] - v2c["scores"])))
            require(
                diff_val_2s == 0.0 and diff_test_2s == 0.0 and diff_val_cache == 0.0,
                f"2-shard vs 1-file drifted! val={diff_val_2s} test={diff_test_2s} cache={diff_val_cache}",
            )
        checks["bit_exact_2shard_vs_1file_memmap"] = {
            "val_max_abs_diff": diff_val_2s,
            "test_max_abs_diff": diff_test_2s,
            "cache_hit_max_abs_diff": diff_val_cache,
            "cache_hit_verified": True,
            "batch_order_sha_match": True,
        }

        # ------------------------------------------------------------------
        # Check 6: --init-from-ckpt warm-start + custom --kd-file + --kd-weight-end
        #          + --max-feeds + --epochs 2 + --eval-every-frac 0.25,0.50,0.75!
        # ------------------------------------------------------------------
        arm_b_ckpt = tmp_p / "out_arm_B" / "ckpt_100pct.pt"
        out_ws_mega = tmp_p / "out_warmstart_mega"
        rep_ws_mega = run_train_mode(
            _make_selftest_ns(
                ws_2s,
                out_ws_mega,
                arm="B",
                phys_mmap_cache=shared_cache,
                init_from_ckpt=arm_b_ckpt,
                kd_file=ws_2s["kd_alt_path"],
                kd_sha="",
                kd_weight=4.0,
                kd_weight_end=1.0,
                max_feeds=32,
                epochs=2,
                eval_every_frac="0.25,0.50,0.75",
                lr=5e-4,
                log_every=2,
            ),
            device,
        )
        out_ws_g4 = tmp_p / "out_warmstart_g4"
        rep_ws_g4 = run_train_mode(
            _make_selftest_ns(
                ws_2s,
                out_ws_g4,
                arm="B",
                phys_mmap_cache=shared_cache,
                init_from_ckpt=arm_b_ckpt,
                kd_file=ws_2s["kd_path"],
                kd_sha="",
                kd_weight=4.0,
                kd_weight_end=1.0,
                max_feeds=32,
                epochs=2,
                eval_every_frac="0.25,0.50,0.75",
                lr=5e-4,
                log_every=2,
            ),
            device,
        )
        require(rep_ws_mega["status"] == "COMPLETE" and rep_ws_g4["status"] == "COMPLETE", "warm-start run failed")
        require(rep_ws_mega["batch_order_sha256"] == rep_ws_g4["batch_order_sha256"], "paired warm-start batch order diverged")
        require(rep_ws_mega["kd_sha256"] == sha256_file(ws_2s["kd_alt_path"]), "custom kd_sha256 not recorded accurately")
        require(rep_ws_mega["kd_sha256"] != rep_ws_g4["kd_sha256"], "alt KD file SHA matched g4")
        require(rep_ws_mega["avg_kd_active_frac"] == 1.0, f"expected warm-start kd_active_frac==1.0, got {rep_ws_mega['avg_kd_active_frac']}")
        require(
            abs(rep_ws_mega["trace"][0]["kd_weight"] - 4.0) < 1e-4
            and abs(rep_ws_mega["trace"][-1]["kd_weight"] - 1.0) < 1e-4,
            f"KD linear decay mismatch: start={rep_ws_mega['trace'][0]['kd_weight']} end={rep_ws_mega['trace'][-1]['kd_weight']}",
        )
        for tag_c in ("ckpt_25pct.pt", "ckpt_50pct.pt", "ckpt_75pct.pt", "ckpt_100pct.pt"):
            require((out_ws_mega / tag_c).is_file(), f"missing milestone checkpoint {tag_c}")
        with np.load(out_ws_mega / "val_scores.npz") as vm, np.load(out_ws_g4 / "val_scores.npz") as vg:
            teacher_diff = float(np.max(np.abs(vm["scores"] - vg["scores"])))
            require(teacher_diff > 1e-4, f"switching --kd-file had no effect on warm-started scores: diff={teacher_diff}")
        checks["init_from_ckpt_custom_kd_decay_multiepoch"] = {
            "passed": True,
            "init_weight_source": rep_ws_mega["init_weight_source"],
            "paired_batch_order_match": True,
            "kd_weight_start": rep_ws_mega["trace"][0]["kd_weight"],
            "kd_weight_end": rep_ws_mega["trace"][-1]["kd_weight"],
            "avg_kd_active_frac": rep_ws_mega["avg_kd_active_frac"],
            "milestones_saved": sorted(rep_ws_mega["checkpoints"].keys()),
            "teacher_switch_val_max_diff": round(teacher_diff, 6),
        }

        # ------------------------------------------------------------------
        # Check 7: --benchmark smoke on 2-shard workspace
        # ------------------------------------------------------------------
        bench_cfg = argparse.Namespace(
            arm="B",
            inputs=ws_2s["inputs"],
            physics_dir=ws_2s["phys_dir"],
            physics_glob=None,
            pilot_npz=None,
            val_physics_npz=None,
            test_physics_npz=None,
            phys_mmap_cache=shared_cache,
            phys_in_ram=False,
            kd_file=ws_2s["kd_path"],
            kd_weight_end=None,
            cf_dir=None,
            cold_cf_path=ws_2s["cold_cf_path"],
            cold_cf_sha=ws_2s["cold_cf_sha"],
            out=tmp_p / "out_bench",
            d_model=64,
            heads=4,
            hist_layers=2,
            cand_loops=2,
            ffn_mult=2.0,
            dropout=0.05,
            hl=256,
            ple_bins=8,
            use_cf=True,
            use_physics=None,
            kd_weight=None,
            gen_weight=None,
            batch_feeds=12,
            token_budget=0,
            max_feeds=0,
            bench_warmup=1,
            bench_batches=3,
            require_flash=False,
            lr=1e-3,
            weight_decay=0.01,
            seed=PILOT_SEED_DEFAULT,
            fixture=True,
            quiet=True,
        )
        bench_rep = run_benchmark_mode(bench_cfg, device)
        require(bench_rep["status"] == "COMPLETE" and bench_rep["feeds_per_sec"] > 0, "benchmark smoke failed")
        checks["benchmark_mode_smoke"] = {"passed": True, "cpu_feeds_per_sec": bench_rep["feeds_per_sec"]}

        # ------------------------------------------------------------------
        # Check 8: --tail-pos-bias (3 length buckets <40, 40..99, >=100):
        #   - OFF by default (no tail_bucket_emb key in state_dict)
        #   - ON: nonzero finite grad across ALL 3 buckets during training
        #   - BIT-EXACT 0.0 when tail_bucket_emb & c_pos mutated at eval!
        #   - Warm-start upgrade from non-tail checkpoint + Val-flip 0.0!
        # ------------------------------------------------------------------
        torch.manual_seed(20261208)
        mcfg_notail = V4ModelConfig(
            d_model=64, heads=4, hist_layers=2, cand_loops=2, ffn_mult=2.0,
            dropout=0.05, hl=256, use_cf=False, use_physics=False, n_phys=0,
            use_pos_bias=True, use_tail_pos_bias=False, gen_pos=64, gen_neg=32, gen_rand_neg=16,
        )
        m_notail = V4MonoTransformer(mcfg_notail).to(device)
        require(
            "pos_head.tail_bucket_emb.weight" not in m_notail.state_dict(),
            "tail_bucket_emb leaked into default use_tail_pos_bias=False state_dict!",
        )

        mcfg_tail = V4ModelConfig(
            d_model=64, heads=4, hist_layers=2, cand_loops=2, ffn_mult=2.0,
            dropout=0.05, hl=256, use_cf=False, use_physics=False, n_phys=0,
            use_pos_bias=True, use_tail_pos_bias=True, gen_pos=64, gen_neg=32, gen_rand_neg=16,
        )
        m_tail = V4MonoTransformer(mcfg_tail).to(device)
        assert m_tail.pos_head is not None and m_tail.pos_head.tail_bucket_emb is not None
        require(
            tuple(m_tail.pos_head.tail_bucket_emb.weight.shape) == (18, 1)
            and float(m_tail.pos_head.tail_bucket_emb.weight.abs().max()) == 0.0,
            "tail_bucket_emb must be shape (18, 1) and zero-initialized!",
        )
        # 4 feeds covering short (<40: 12), mid (40..99: 55), long (>=100: 110), short (<40: 8)
        B_t = 4
        t_clens = [12, 55, 110, 8]
        t_hlens = [4, 10, 6, 0]
        Mx_t, Hx_t = max(t_clens), max(t_hlens)
        tab_t = torch.randint(-80, 81, (200, 128), dtype=torch.int8)
        cm_tb = torch.zeros((B_t, Mx_t), dtype=torch.bool)
        hm_tb = torch.zeros((B_t, Hx_t), dtype=torch.bool)
        cy_tb = torch.zeros((B_t, Mx_t), dtype=torch.float32)
        cpos_tb = torch.full((B_t, Mx_t), -1, dtype=torch.int16)
        for bi_t, m_t in enumerate(t_clens):
            cm_tb[bi_t, :m_t] = True
            hm_tb[bi_t, : t_hlens[bi_t]] = True
            cpos_tb[bi_t, :m_t] = torch.arange(m_t, dtype=torch.int16)
            # Put clicks right at the tail spikes: m-3 (short), m-1 (mid/long)!
            cy_tb[bi_t, max(0, m_t - (3 if m_t < 40 else 1))] = 1.0
        b_tail = {
            "c_emb": torch.randint(1, 200, (B_t, Mx_t)),
            "h_emb": torch.randint(1, 200, (B_t, Hx_t)),
            "c_mask": cm_tb,
            "h_mask": hm_tb,
            "c_cat": torch.randint(0, N_CATS, (B_t, Mx_t)),
            "h_cat": torch.randint(0, N_CATS, (B_t, Hx_t)),
            "h_type": torch.randint(1, 7, (B_t, Hx_t)),
            "h_src": torch.randint(1, 12, (B_t, Hx_t)),
            "u_emb": torch.randn((B_t, 128)),
            "c_f": torch.randn((B_t, Mx_t, 5)),
            "c_x": torch.randn((B_t, Mx_t, PACK2_XK)),
            "c_y": cy_tb,
            "c_pos": cpos_tb,
            "is_w2h": torch.zeros(B_t, dtype=torch.bool),
            "is_high_conf_rand": torch.zeros(B_t, dtype=torch.bool),
        }
        m_tail.train()
        out_tb = m_tail(b_tail, tab_t, include_pos_bias=True, return_gen=False)
        loss_tb, _ = compute_v4_loss(out_tb, b_tail, kd_weight=0.0, gen_weight=0.0)
        loss_tb.backward()
        tg = m_tail.pos_head.tail_bucket_emb.weight.grad
        require(tg is not None and bool(torch.isfinite(tg).all()), "tail_bucket_emb grad missing or nonfinite")
        g_short = float(tg[0:6].abs().sum())
        g_mid = float(tg[6:12].abs().sum())
        g_long = float(tg[12:18].abs().sum())
        require(
            g_short > 0.0 and g_mid > 0.0 and g_long > 0.0,
            f"tail_bucket_emb received zero grad in a length bucket: short={g_short} mid={g_mid} long={g_long}",
        )
        m_tail.eval()
        with torch.no_grad():
            p_tb1 = m_tail(b_tail, tab_t, include_pos_bias=False)["click"]
            m_tail.pos_head.tail_bucket_emb.weight.data.fill_(9.5)
            b_tail_mut = dict(b_tail)
            b_tail_mut["c_pos"] = torch.randint(0, 300, cpos_tb.shape, dtype=torch.int16)
            p_tb2 = m_tail(b_tail_mut, tab_t, include_pos_bias=False)["click"]
            p_tb3 = m_tail(b_tail_mut, tab_t, include_pos_bias=True)["click"]
            tb_eval_diff = max(float((p_tb1 - p_tb2).abs().max()), float((p_tb1 - p_tb3).abs().max()))
            require(
                bool(torch.equal(p_tb1, p_tb2)) and bool(torch.equal(p_tb1, p_tb3)),
                f"CRITICAL: mutated tail_bucket_emb leaked at eval: diff={tb_eval_diff}",
            )

        out_tail_a = tmp_p / "out_tail_pos_a"
        out_tail_b = tmp_p / "out_tail_pos_b"
        rep_tail_a = run_train_mode(
            _make_selftest_ns(ws_a, out_tail_a, arm="B", init_from_ckpt=arm_b_ckpt, tail_pos_bias=True, skip_mid_eval=True),
            device,
        )
        run_train_mode(
            _make_selftest_ns(ws_b, out_tail_b, arm="B", init_from_ckpt=arm_b_ckpt, tail_pos_bias=True, skip_mid_eval=True),
            device,
        )
        require(rep_tail_a["init_load_mode"] == "strict_plus_zero_init_tail_pos_bias", f"unexpected upgrade mode {rep_tail_a['init_load_mode']}")
        with np.load(out_tail_a / "val_scores.npz") as vta, np.load(out_tail_b / "val_scores.npz") as vtb:
            require(np.array_equal(vta["scores"], vtb["scores"]), "CRITICAL: Val target flip changed --tail-pos-bias predictions!")
        checks["tail_pos_bias_3bucket_train_and_eval_discard"] = {
            "passed": True,
            "default_off_omits_key": True,
            "grad_l1_short": round(g_short, 6),
            "grad_l1_mid": round(g_mid, 6),
            "grad_l1_long": round(g_long, 6),
            "eval_mutated_weight_and_pos_diff": tb_eval_diff,
            "warmstart_upgrade_mode": rep_tail_a["init_load_mode"],
            "val_target_flip_diff": 0.0,
        }

        # ------------------------------------------------------------------
        # Check 9: --gen-vt-interleave-every AND --gen-vt-post-steps:
        #   - Flipping val["c_y"] changes EVERY Val & Test prediction by BIT-EXACT 0.0!
        #   - gen_vt_loss decreases cleanly on synthetic Val+Test histories!
        #   - forecast_manifest.json records training_updates_on_val=0,
        #     val_labels_used_in_pipeline=0, unsupervised_gen_vt_steps=N, stage in ep0/ep1/ep2!
        # ------------------------------------------------------------------
        out_iv_a = tmp_p / "out_gen_vt_iv_a"
        out_iv_b = tmp_p / "out_gen_vt_iv_b"
        rep_iv_a = run_train_mode(
            _make_selftest_ns(
                ws_a, out_iv_a, arm="B", epochs=3, lr=4e-3,
                gen_vt_interleave_every=1, gen_vt_weight=1.0, gen_vt_batch_feeds=16,
                skip_mid_eval=True, log_every=3,
            ),
            device,
        )
        run_train_mode(
            _make_selftest_ns(
                ws_b, out_iv_b, arm="B", epochs=3, lr=4e-3,
                gen_vt_interleave_every=1, gen_vt_weight=1.0, gen_vt_batch_feeds=16,
                skip_mid_eval=True, log_every=3,
            ),
            device,
        )
        with np.load(out_iv_a / "val_scores.npz") as va1, np.load(out_iv_b / "val_scores.npz") as va2, \
             np.load(out_iv_a / "test_scores.npz") as ta1, np.load(out_iv_b / "test_scores.npz") as ta2:
            iv_val_flip = float(np.max(np.abs(va1["scores"] - va2["scores"])))
            iv_test_flip = float(np.max(np.abs(ta1["scores"] - ta2["scores"])))
            require(
                np.array_equal(va1["scores"], va2["scores"]) and np.array_equal(ta1["scores"], ta2["scores"]),
                f"CRITICAL: Val target flip changed --gen-vt-interleave-every predictions! ({iv_val_flip}, {iv_test_flip})",
            )
        iv_sum = rep_iv_a["gen_vt_interleave"]
        require(
            iv_sum is not None
            and iv_sum["steps"] == rep_iv_a["unsupervised_gen_vt_steps"]
            and iv_sum["steps"] > 0
            and iv_sum["last_quarter_gen_vt_loss"] < iv_sum["first_quarter_gen_vt_loss"],
            f"interleaved gen_vt_loss failed to decrease cleanly: {iv_sum}",
        )
        man_iv = json.loads((out_iv_a / "forecast_manifest.json").read_bytes())
        require(
            man_iv["training_updates_on_val"] == 0
            and man_iv["val_labels_used_in_pipeline"] == 0
            and man_iv["unsupervised_gen_vt_steps"] == iv_sum["steps"]
            and man_iv["stage"] in ("ep0", "ep1", "ep2", "active"),
            f"interleaved manifest check failed: {man_iv}",
        )

        # 9b. Post-epoch mode (--epochs 0 --init-from-ckpt --gen-vt-post-steps 12)
        out_post_a = tmp_p / "out_gen_vt_post_a"
        out_post_b = tmp_p / "out_gen_vt_post_b"
        rep_post_a = run_train_mode(
            _make_selftest_ns(
                ws_a, out_post_a, arm="B", init_from_ckpt=arm_b_ckpt, epochs=0,
                gen_vt_post_steps=12, gen_vt_lr=4e-3, gen_vt_weight=1.0,
                gen_vt_kd_weight=0.5, gen_vt_batch_feeds=16, gen_vt_ema_decay=0.80,
                skip_mid_eval=False,
            ),
            device,
        )
        run_train_mode(
            _make_selftest_ns(
                ws_b, out_post_b, arm="B", init_from_ckpt=arm_b_ckpt, epochs=0,
                gen_vt_post_steps=12, gen_vt_lr=4e-3, gen_vt_weight=1.0,
                gen_vt_kd_weight=0.5, gen_vt_batch_feeds=16, gen_vt_ema_decay=0.80,
                skip_mid_eval=False,
            ),
            device,
        )
        with np.load(out_post_a / "val_scores.npz") as vp1, np.load(out_post_b / "val_scores.npz") as vp2, \
             np.load(out_post_a / "test_scores.npz") as tp1, np.load(out_post_b / "test_scores.npz") as tp2:
            post_val_flip = float(np.max(np.abs(vp1["scores"] - vp2["scores"])))
            post_test_flip = float(np.max(np.abs(tp1["scores"] - tp2["scores"])))
            require(
                np.array_equal(vp1["scores"], vp2["scores"]) and np.array_equal(tp1["scores"], tp2["scores"]),
                f"CRITICAL: Val target flip changed --gen-vt-post-steps predictions! ({post_val_flip}, {post_test_flip})",
            )
        post_sum = rep_post_a["gen_vt_post"]
        require(
            post_sum is not None
            and post_sum["steps"] == 12
            and post_sum["last_quarter_gen_vt_loss"] < post_sum["first_quarter_gen_vt_loss"]
            and (out_post_a / "ckpt_post_gen_vt.pt").is_file(),
            f"post-epoch gen_vt_loss failed to decrease cleanly: {post_sum}",
        )
        man_post = json.loads((out_post_a / "forecast_manifest.json").read_bytes())
        require(
            man_post["training_updates_on_val"] == 0
            and man_post["val_labels_used_in_pipeline"] == 0
            and man_post["unsupervised_gen_vt_steps"] == 12
            and man_post["stage"] == "ep0",
            f"post-epoch manifest check failed: {man_post}",
        )

        # 9c. Combined ep1 + interleave + post-steps (verifying stage == "ep1" & summed counter)
        out_comb = tmp_p / "out_gen_vt_comb"
        rep_comb = run_train_mode(
            _make_selftest_ns(
                ws_a, out_comb, arm="B", epochs=1,
                gen_vt_interleave_every=2, gen_vt_post_steps=4, gen_vt_lr=2e-3,
                gen_vt_batch_feeds=16, skip_mid_eval=True,
            ),
            device,
        )
        man_comb = json.loads((out_comb / "forecast_manifest.json").read_bytes())
        require(
            man_comb["stage"] == "ep1"
            and man_comb["training_updates_on_val"] == 0
            and man_comb["val_labels_used_in_pipeline"] == 0
            and man_comb["unsupervised_gen_vt_steps"]
            == man_comb["unsupervised_gen_vt_interleave_steps"] + 4
            and man_comb["unsupervised_gen_vt_interleave_steps"] >= 2,
            f"combined gen_vt manifest failed: {man_comb}",
        )
        checks["gen_vt_interleave_and_post_adaptation"] = {
            "passed": True,
            "interleave_steps": iv_sum["steps"],
            "interleave_first_q_loss": iv_sum["first_quarter_gen_vt_loss"],
            "interleave_last_q_loss": iv_sum["last_quarter_gen_vt_loss"],
            "interleave_val_target_flip_diff": iv_val_flip,
            "interleave_test_target_flip_diff": iv_test_flip,
            "post_steps": post_sum["steps"],
            "post_first_q_loss": post_sum["first_quarter_gen_vt_loss"],
            "post_last_q_loss": post_sum["last_quarter_gen_vt_loss"],
            "post_avg_self_kd_loss": post_sum["avg_self_kd_loss"],
            "post_val_target_flip_diff": post_val_flip,
            "post_test_target_flip_diff": post_test_flip,
            "combined_stage": man_comb["stage"],
            "combined_unsupervised_gen_vt_steps": man_comb["unsupervised_gen_vt_steps"],
        }

        # ------------------------------------------------------------------
        # Check 10: --export-train-teacher (exact pack2 alignment, zero-fill on
        #           excluded Val-overlap feed, finite float16 + _meta.json,
        #           and clean downstream --kd-file ingestion with SHA verification!)
        # ------------------------------------------------------------------
        ws_omit = _build_synthetic_workspace(
            tmp_p / "ws_omit", seed=20261202, n_phys_shards=2, omit_train_feed_ids={1005}
        )
        teacher_npy = tmp_p / "out_teacher" / "kd_v4_exported.npy"
        rep_exp = run_train_mode(
            _make_selftest_ns(
                ws_omit, tmp_p / "out_teacher", arm="B", init_from_ckpt=arm_b_ckpt,
                epochs=0, export_train_teacher=teacher_npy, teacher_batch_feeds=16,
                skip_mid_eval=True,
            ),
            device,
        )
        texp = rep_exp["train_teacher_export"]
        meta_p = teacher_npy.with_name("kd_v4_exported_meta.json")
        require(
            texp is not None and teacher_npy.is_file() and meta_p.is_file(),
            "missing exported teacher .npy or sibling _meta.json",
        )
        tmeta = json.loads(meta_p.read_bytes())
        tarr = np.load(teacher_npy, allow_pickle=False)
        omit_views = open_pack2_train_shards(ws_omit["inputs"])
        try:
            exp_total_rows = sum(len(omit_views[r]["item_id"]) for r in sorted(omit_views))
            # Feed 1005 is local_f=5 in shard r=0 (since shard 0 has feed_ids 1000..1023)
            f5_c0, f5_c1 = int(omit_views[0]["c_off"][5]), int(omit_views[0]["c_off"][6])
            f0_c0, f0_c1 = int(omit_views[0]["c_off"][0]), int(omit_views[0]["c_off"][1])
        finally:
            close_pack2_views(omit_views)

        require(
            tarr.shape == (exp_total_rows,)
            and tarr.dtype == np.float16
            and bool(np.isfinite(tarr).all())
            and tmeta["sha256"] == sha256_file(teacher_npy)
            and tmeta["all_finite"] is True
            and tmeta["nonfinite_count"] == 0
            and tmeta["covered_feeds"] == 47
            and tmeta["zero_filled_feeds"] == 1
            and tmeta["pos_bias_discarded_at_inference"] is True,
            f"teacher export metadata/array check failed: shape={tarr.shape} dtype={tarr.dtype} meta={tmeta}",
        )
        omitted_max = float(np.max(np.abs(tarr[f5_c0:f5_c1].astype(np.float32))))
        covered_slice = tarr[f0_c0:f0_c1].astype(np.float32)
        require(omitted_max == 0.0, f"excluded Val-overlap feed was not zero-filled: max={omitted_max}")
        require(
            abs(float(covered_slice.mean())) < 0.05 and 0.85 <= float(covered_slice.std()) <= 1.15,
            f"covered feed not per-feed z-scored: mean={covered_slice.mean()} std={covered_slice.std()}",
        )

        # Feed exported teacher STRAIGHT into downstream --kd-file with strict --kd-sha pin!
        out_ds = tmp_p / "out_downstream_from_exported_kd"
        rep_ds = run_train_mode(
            _make_selftest_ns(
                ws_omit, out_ds, arm="B", kd_file=teacher_npy, kd_sha=tmeta["sha256"],
                kd_weight=4.0, kd_weight_end=2.0, epochs=1, skip_mid_eval=True,
            ),
            device,
        )
        require(
            rep_ds["status"] == "COMPLETE"
            and rep_ds["kd_sha256"] == tmeta["sha256"]
            and rep_ds["avg_kd_active_frac"] == 1.0
            and rep_ds["avg_kd_ratio"] > 0.0,
            f"downstream --kd-file ingestion of exported teacher failed: {rep_ds}",
        )
        checks["export_train_teacher_and_downstream_kd"] = {
            "passed": True,
            "shape": list(tarr.shape),
            "dtype": str(tarr.dtype),
            "all_finite": True,
            "covered_feeds": tmeta["covered_feeds"],
            "zero_filled_feeds": tmeta["zero_filled_feeds"],
            "omitted_feed_max_abs": omitted_max,
            "covered_feed_std": round(float(covered_slice.std()), 4),
            "meta_sha_verified": True,
            "downstream_kd_active_frac": rep_ds["avg_kd_active_frac"],
            "downstream_kd_ratio": rep_ds["avg_kd_ratio"],
        }

        # ------------------------------------------------------------------
        # Check 11: Literal s18_final_blender.seal_constant compliance on
        #           both baseline ep1 AND gen-vt-adapted ep1 manifests!
        # ------------------------------------------------------------------
        import s18_final_blender as s18

        seal_results = {}
        for label_s, src_dir in (("arm_B_ep1", tmp_p / "out_arm_B"), ("gen_vt_comb_ep1", out_comb)):
            seal_dir = tmp_p / f"seal_verify_{label_s}"
            seal_dir.mkdir(parents=True, exist_ok=True)
            for fn_s in ("val_scores.npz", "test_scores.npz"):
                (seal_dir / fn_s).write_bytes((src_dir / fn_s).read_bytes())
            man_copy = json.loads((src_dir / "forecast_manifest.json").read_bytes())
            man_copy["fixture"] = False  # verify every non-fixture seal_constant rule literally!
            json_out(seal_dir / "forecast_manifest.json", man_copy)
            s_paths = {"val": seal_dir / "val_scores.npz", "test": seal_dir / "test_scores.npz"}
            s_hashes = {k: sha256_file(v) for k, v in s_paths.items()}
            sealed = s18.seal_constant(s_paths, s_hashes)
            require(sealed["kind"] == "train_only", f"s18.seal_constant rejected {label_s}: {sealed}")
            seal_results[label_s] = {"stage": man_copy["stage"], "sealed_kind": sealed["kind"]}
        checks["s18_seal_constant_contract"] = seal_results

    result = {
        "status": "PASS",
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha256_file(Path(__file__)),
        "peak_rss_mb": peak_rss_mb(),
        "seconds": round(time.monotonic() - t0, 2),
        "checks": checks,
    }
    if out is not None:
        json_out(out / "v4_mono_full_v2_self_test_report.json", result)
    print("V4_MONO_FULL_V2_SELF_TEST_PASS", json.dumps(result, indent=2), flush=True)
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", choices=("A", "B", "C", "custom"), default="B",
                   help="Preset: A (no-physics + KD=4), B (physics + KD=4), C (physics + KD=0), custom")
    p.add_argument("--inputs", type=Path, default=None, help="Root of /content/inputs (avito-pack2-r0..r9, avito-pack2-vt, avito-raw, avito-pl, avito-cf)")
    p.add_argument("--physics-dir", type=Path, default=None, help="Directory holding v4_pilot_train_s*of*.npz (or v4_pilot_train.npz), v4_val_physics.npz, v4_test_physics.npz")
    p.add_argument("--physics-glob", type=str, default=None, help="Optional glob for train physics shards (e.g. 'v4_pilot_train_s*of8.npz')")
    p.add_argument("--pilot-npz", action="append", default=None, help="Explicit train physics NPZ path (repeatable for multi-shard!)")
    p.add_argument("--val-physics-npz", type=Path, default=None)
    p.add_argument("--test-physics-npz", type=Path, default=None)
    p.add_argument("--phys-mmap-cache", type=Path, default=None, help="NVMe cache dir or .mmap path for pack2-aligned float16 phys_X (reused across runs!)")
    p.add_argument("--phys-in-ram", action="store_true", help="Keep full float16 phys_X in RAM (~11.8 GB, for 83 GB A100; default uses NVMe memmap for 52 GB L4)")
    p.add_argument("--phys-fit-sample-rows", type=int, default=PHYS_FIT_SAMPLE_ROWS, help="Seeded canonical subsample size for RobustScaler & PLESpec (default 2,000,000)")

    # Teacher distillation
    p.add_argument("--kd-file", type=Path, default=None, help="Path to (246745836,) float16/float32 teacher .npy (kd_g4_gen_1411.npy, kd_mega_v3.npy, etc.)")
    p.add_argument("--kd-sha", type=str, default=None, help="Expected SHA256 for --kd-file (pass '' to skip check on custom teachers; default pins G4_SHA for kd_g4_gen_1411.npy)")
    p.add_argument("--kd-weight", type=float, default=None, help="Start KD weight (overrides --arm default)")
    p.add_argument("--kd-weight-end", type=float, default=None, help="Optional end KD weight for linear decay over training (e.g. 4.0 -> 1.0)")
    p.add_argument("--kd-tau", type=float, default=1.0, help="Softmax temperature for teacher KD targets")

    # CF, anchors, output, resume / warm-start
    p.add_argument("--cf-dir", type=Path, default=None, help="Path to avito-cf directory")
    p.add_argument("--cold-cf-path", type=Path, default=None, help="Path to signed cold_cf_v2_model.pt")
    p.add_argument("--cold-cf-sha", type=str, default=COLD_CF_V2_SHA)
    p.add_argument("--novelty", type=Path, default=None, help="Optional s15_train512_click_graph.parquet for official unseen mask")
    p.add_argument("--anchor-dir", dest="anchor_dirs", action="append", default=[],
                   help="Optional frozen anchor NAME=DIR for fixed-weight Val blend audit")
    p.add_argument("--out", "--output-dir", dest="out", type=Path, default=None)
    p.add_argument("--resume", type=Path, default=None, help="Resume exact interrupted run (loads model, EMA, optimizer, scheduler, RNG)")
    p.add_argument("--init-from-ckpt", type=Path, default=None, help="Warm-start model weights + scalers into a FRESH optimizer & LR/KD schedule")
    p.add_argument("--no-init-use-ema", dest="init_use_ema", action="store_false", default=True,
                   help="When using --init-from-ckpt, load raw model weights instead of EMA weights")
    p.add_argument("--no-init-keep-scalers", dest="init_keep_scalers", action="store_false", default=True,
                   help="When using --init-from-ckpt, refit xmu/xsd/phys_scaler/PLE instead of reusing checkpoint scalers")

    # Architecture dimensions (scales cleanly to D=384 / heads=6 or D=512 / heads=8)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--hist-layers", type=int, default=4)
    p.add_argument("--cand-loops", type=int, default=2)
    p.add_argument("--ffn-mult", type=float, default=3.0)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--hl", type=int, default=256)
    p.add_argument("--ple-bins", type=int, default=16)

    cf_grp = p.add_mutually_exclusive_group()
    cf_grp.add_argument("--use-cf", dest="use_cf", action="store_true", default=True)
    cf_grp.add_argument("--no-cf", dest="use_cf", action="store_false")

    phys_grp = p.add_mutually_exclusive_group()
    phys_grp.add_argument("--use-physics", dest="use_physics", action="store_true", default=None)
    phys_grp.add_argument("--no-physics", dest="use_physics", action="store_false")

    # Objective, schedule & sub/multi-epoch controls
    p.add_argument("--gen-weight", type=float, default=None)
    p.add_argument("--aux-loop-weight", type=float, default=0.25)
    p.add_argument("--w2h-repeat", type=int, default=2, help="Repeat factor for W2H feeds (use 1 or 2 on full 3.14M train)")
    p.add_argument("--w2h-pos-scale", type=float, default=0.25)
    p.add_argument("--pos-l2-weight", type=float, default=1e-4)
    p.add_argument("--tail-pos-bias", action="store_true", default=False,
                   help="Opt-in 3-bucket tail-truncation pos-bias embedding (short<40, mid 40..99, long>=100 x 6 tail distances; discarded at eval)")
    p.add_argument("--gen-pos", type=int, default=8192)
    p.add_argument("--gen-neg", type=int, default=4096)
    p.add_argument("--gen-rand-neg", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=1, help="Number of full/subset epochs (0 allowed with --init-from-ckpt for post-adaptation or teacher export)")
    p.add_argument("--max-feeds", type=int, default=0, help="Optional deterministic seeded unique-feed cap from full roster (0 = all)")
    p.add_argument("--eval-every-frac", type=str, default="0.50",
                   help="Comma-separated milestone checkpoint fractions in (0,1), e.g. '0.25,0.50,0.75' (or 'none')")

    # Self-Supervised Test-Window Adaptation (Val+Test histories ONLY; ZERO Val labels read!)
    p.add_argument("--gen-vt-interleave-every", "--gen-vt-every", dest="gen_vt_interleave_every", type=int, default=0,
                   help="Run 1 unsupervised Val+Test history-only GEN batch every K Train steps (0 = off)")
    p.add_argument("--gen-vt-post-steps", "--gen-vt-steps", dest="gen_vt_post_steps", type=int, default=0,
                   help="Run N post-epoch gentle cosine steps of pure Val+Test history GEN + frozen-parent Self-KD on W2H (0 = off)")
    p.add_argument("--gen-vt-lr", type=float, default=None,
                   help="Peak LR for --gen-vt-post-steps (default: 0.20 * --lr)")
    p.add_argument("--gen-vt-weight", type=float, default=0.5,
                   help="Loss weight multiplier on unsupervised Val+Test history GEN loss (default 0.5)")
    p.add_argument("--gen-vt-kd-weight", type=float, default=1.0,
                   help="Loss weight on frozen-parent W2H Self-KD during --gen-vt-post-steps (default 1.0; 0 disables W2H anchor)")
    p.add_argument("--gen-vt-batch-feeds", type=int, default=0,
                   help="Batch size (feeds) for Val+Test history GEN batches (0 = use --batch-feeds)")
    p.add_argument("--gen-vt-ema-decay", type=float, default=0.98,
                   help="EMA decay during --gen-vt-post-steps (default 0.98)")

    # Fast Dynamic Physics-Aware Train Teacher Exporter (1:1 aligned with kd_g4_gen_1411.npy)
    p.add_argument("--export-train-teacher", type=Path, default=None,
                   help="Export canonical float16 Train KD scores .npy (246,745,836 rows) + sibling _meta.json in eval mode (pos_bias discarded)")
    p.add_argument("--teacher-batch-feeds", type=int, default=128,
                   help="Batch size (feeds) for --export-train-teacher streaming inference (default 128)")

    # Optimization & Batching
    p.add_argument("--batch-feeds", type=int, default=64)
    p.add_argument("--eval-batch-feeds", type=int, default=64)
    p.add_argument("--token-budget", type=int, default=0)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--ema-decay", type=float, default=0.996)
    p.add_argument("--grad-clip", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=PILOT_SEED_DEFAULT)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--skip-mid-eval", action="store_true")

    # Optional Val/Test 64d hidden export (s21 / s23 compatible)
    p.add_argument("--export-hidden", action="store_true",
                   help="Export canonical float16 val_hidden.npy & test_hidden.npy (64d unsupervised PCA) + hidden_manifest.json")
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--hidden-svd-samples", type=int, default=200_000)
    p.add_argument("--hidden-prefix", type=str, default=None)

    # Benchmark & Self-Test
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--bench-warmup", type=int, default=15)
    p.add_argument("--bench-batches", type=int, default=200)
    p.add_argument("--require-flash", action="store_true")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--quiet", action="store_true")
    return p


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.self_test:
        run_self_test(args.out, threads=args.threads)
        return
    device = resolve_device(args.device)
    if device.type == "cpu":
        configure_cpu_limits(args.threads)
    if args.benchmark:
        run_benchmark_mode(args, device)
        return
    run_train_mode(args, device)


if __name__ == "__main__":
    main()
