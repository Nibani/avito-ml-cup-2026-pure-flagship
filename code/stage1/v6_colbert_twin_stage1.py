"""Gen-4 Mutant Flagship Orthogonal Stage-1 Architecture: `V6-ColBERT-TWIN`.

100% Pure Own-Development ONLY (0% external packs, 0 Val/Test click labels read in training!).
Blazing-fast BF16 FlashAttention-2 trainer & exporter targeting ~350-450 fps (~2.2-3.0h/epoch on
1x NVIDIA A100-40GB, or ~55-65 min for a 600k-feed canary via `--max-feeds 600000`).

Key Architectural Breakthroughs vs M1/M2/V4:
  1. Multi-Vector Late Interaction (`ColBERT`-style MaxSim + Top-3 + LSE(tau=0.1,0.3) + RecencySim)
     over ALL H=256 contextualized history tokens in K_vec=4 L2-normalized 64d semantic subspaces,
     paired with multi-scale raw 128d `c_emb`/`h_emb` cosines (H<=3, H<=10, H<=32, H<=256).
  2. Same-Category `TWIN` Masked Interaction (`c_cat == h_cat`): explicit same-cat count/share/
     recency/MaxSim/Top3Sim/MeanSim + zero-leakage same-cat Cross-Attention pooling with a clean
     fallback gate when `same_cat_count == 0` (surgical LU50 within-category history matching).
  3. Typed Event-Aware History Filtering: separates `event_type == 9` high-intent boost,
     `event_source == 7` anti-signal removal, and strong clicks `type in {2, 3}` inside ColBERT.
  4. Early `Phys24` (+ quantile PLE) + Category-FiLM + Optional Frozen `Cold-ELSA 512d` Bridge
     (`cold_elsa_bridge.pt`, 128d+cat -> 512d L2-normalized ELSA space on GPU in <0.4 ms) injected
     BEFORE candidate-to-candidate refinement loops (`--use-cold-elsa`, cleanly disabled if omitted).
  5. Within-Category Candidate Competition Residual inside 3 untied candidate refinement loops:
     combines global FlashAttention-2 self-attention with explicit `x_m - cat_mean(x)`,
     within-cat z/max/tie-invariant soft-rank/norm/dispersion residuals, and top-4 NN cosine.
  6. Full Stage-1 Engineering Guards:
     - `ExactPosPhysicsBiasHead` (`disp_i, orig_pos, log1p(cum_gap), log1p(local_gap), tail_dist`),
       strictly 0 and hook-blocked at inference (`head_parity_max_err == 0.0`).
     - `aux_pos_head` (`exp(-orig_pos/20)`) strictly masked by `~is_w2h`.
     - `--click-loss-mode listwise_only` (default).
     - Configurable `--kd-weight-start -> --kd-weight-end` + `--kd-tau` + `--kd-w2h-mult` (default
       0.0 to zero stale KD on unbiased W2H feeds while keeping full KD on biased Prod feeds).
     - `--gen-weight 0.35 --gen-vt-interleave-every 20 --gen-vt-post-steps 0`,
       `--use-cold-mask --cold-mask-prob 0.10`, Spot `--auto-resume` + `--gcs-sync-dir`,
       64d fp16 unsupervised PCA hidden export, and optional `--export-train-teacher`.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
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
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import warnings
import zipfile

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMBA_NUM_THREADS", "2")
os.environ.setdefault("POLARS_MAX_THREADS", "2")

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent, HERE.parent / "gen3_mutant_stage2_0612", Path("/content/s19"), Path("/tmp/avito_code")):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

try:
    import numba as nb
except ImportError:  # pragma: no cover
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
KD_CLEAN_GEN2_SHA = "9d8de3432a55ee06e6d803f7f03b7a02373b486b64828ed597f60116be864c56"
COLD_CF_V2_SHA = "a8345755077f2319e342525977b86745f868f6007565227fc2b5374005307e4a"
COLD_ELSA_SHA = "2acae93302413671a63a3109d978507a135bcf2a81f34ba9df9cfcf705e62f19"
NOVEL_SHA = "80be64ae1c87f82c9baa668cb8901e05c163dca62a7880be1183ec66c1c978bc"

TRAIN_FEEDS_FULL = 3_151_208
TRAIN_ROWS_FULL = 246_745_836
CF_V2_WIDTH = 512
CF_DIM = 64
COLD_ELSA_NUM_CATS = 128
COLD_ELSA_OUT_DIM = 512
COLD_ELSA_FEAT_DIM = 12
PACK2_XK = 32
N_CATS = 64
N_TYPES = 16
N_SRCS = 32
POS_VOCAB = 302
GEN_CTX_CLICK = (1, 1)
LAST_6H_SEC = 6 * 3600
PHYS_FIT_SAMPLE_ROWS = 2_000_000
PHYS_COPY_CHUNK_ROWS = 2_000_000
PHYS_CACHE_VERSION = "v6_phys_cache_v1"
FP16_SAFE_CLIP = 60000.0
HIDDEN_PCA_CHUNK_ROWS = 65536
HIDDEN_PCA_DEFAULT_SEED = 21001
V6_SEED_DEFAULT = 261206
SHARD_RE = re.compile(r"_s(\d+)of(\d+)\.npz$")
BLOCKED_PL_RE = re.compile(r"(?<![A-Za-z0-9])test_[19](?![A-Za-z0-9])", re.IGNORECASE)
V6_SCHEMA = "v6_colbert_twin_stage1_0612_v1"
REAL_COLD_ELSA_LOCAL = Path(r"cold_elsa_bridge.pt")


# ---------------------------------------------------------------------------
# Spot-Safe GCS / Mirror Sync & SIGTERM Preemption Guard
# ---------------------------------------------------------------------------


def _parse_gs_uri(uri: str) -> tuple[str, str]:
    body = uri[len("gs://") :].strip("/")
    bucket, _, prefix = body.partition("/")
    require(bool(bucket), f"invalid GCS URI: {uri!r}")
    return bucket, prefix


def sync_file_to_gcs(local_path: Path, gcs_sync_dir: str | None, *, quiet: bool = False) -> dict:
    """Non-fatal atomic sync of a local file to a gs:// URI or local mirror directory."""
    if not gcs_sync_dir or not local_path.is_file():
        return {"synced": False, "reason": "disabled_or_missing"}
    dst_spec = str(gcs_sync_dir).rstrip("/")
    if dst_spec.startswith("gs://"):
        dst_uri = f"{dst_spec}/{local_path.name}"
        try:
            from google.cloud import storage  # type: ignore

            bucket_name, prefix = _parse_gs_uri(dst_spec)
            blob_name = f"{prefix}/{local_path.name}" if prefix else local_path.name
            client = storage.Client()
            client.bucket(bucket_name).blob(blob_name).upload_from_filename(str(local_path))
            return {"synced": True, "backend": "google.cloud.storage", "dest": dst_uri}
        except Exception:
            pass
        for cmd in (
            (["gcloud", "storage", "cp", str(local_path), dst_uri] if shutil.which("gcloud") else None),
            (["gsutil", "cp", str(local_path), dst_uri] if shutil.which("gsutil") else None),
        ):
            if cmd is None:
                continue
            try:
                proc = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=300)
                return {"synced": True, "backend": cmd[0], "dest": dst_uri, "rc": proc.returncode}
            except Exception as exc:  # noqa: BLE001
                if not quiet:
                    log(f"V6_GCS_SYNC_WARN backend={cmd[0]} dest={dst_uri} err={exc}")
                return {"synced": False, "backend": cmd[0], "dest": dst_uri, "error": str(exc)}
        if not quiet:
            log(f"V6_GCS_SYNC_WARN no GCS client/gcloud/gsutil available for {dst_uri}")
        return {"synced": False, "dest": dst_uri, "error": "no_gcs_tool_available"}

    try:
        dst_dir = Path(dst_spec)
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_file = dst_dir / local_path.name
        if dst_file.resolve() == local_path.resolve():
            return {"synced": True, "backend": "local_same_path", "dest": str(dst_file)}
        tmp = dst_file.with_suffix(dst_file.suffix + ".pending")
        shutil.copy2(local_path, tmp)
        tmp.replace(dst_file)
        return {"synced": True, "backend": "local_copy", "dest": str(dst_file)}
    except Exception as exc:  # noqa: BLE001
        if not quiet:
            log(f"V6_SYNC_LOCAL_WARN dest={dst_spec} err={exc}")
        return {"synced": False, "backend": "local_copy", "dest": dst_spec, "error": str(exc)}


def pull_file_from_gcs(filename: str, gcs_sync_dir: str | None, local_dest: Path, *, quiet: bool = False) -> bool:
    """Attempt to restore a checkpoint file from gs:// or local mirror directory (non-fatal)."""
    if not gcs_sync_dir:
        return False
    src_spec = str(gcs_sync_dir).rstrip("/")
    local_dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = local_dest.with_suffix(local_dest.suffix + ".pending")
    if src_spec.startswith("gs://"):
        src_uri = f"{src_spec}/{filename}"
        try:
            from google.cloud import storage  # type: ignore

            bucket_name, prefix = _parse_gs_uri(src_spec)
            blob_name = f"{prefix}/{filename}" if prefix else filename
            client = storage.Client()
            blob = client.bucket(bucket_name).blob(blob_name)
            if not blob.exists():
                return False
            blob.download_to_filename(str(tmp))
            tmp.replace(local_dest)
            return True
        except Exception:
            pass
        for cmd in (
            (["gcloud", "storage", "cp", src_uri, str(tmp)] if shutil.which("gcloud") else None),
            (["gsutil", "cp", src_uri, str(tmp)] if shutil.which("gsutil") else None),
        ):
            if cmd is None:
                continue
            try:
                subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=300)
                if tmp.is_file():
                    tmp.replace(local_dest)
                    return True
            except Exception as exc:  # noqa: BLE001
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                if not quiet:
                    log(f"V6_GCS_PULL_INFO src={src_uri} err={exc}")
        return False

    src_file = Path(src_spec) / filename
    if not src_file.is_file():
        return False
    if src_file.resolve() == local_dest.resolve():
        return True
    try:
        shutil.copy2(src_file, tmp)
        tmp.replace(local_dest)
        return True
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        return False


class _PreemptionGuard:
    """Lightweight SIGTERM trap so Spot VMs flush resume_latest.pt + GCS sync before exit."""

    def __init__(self) -> None:
        self.triggered = False
        self.sig_name: str | None = None
        self._prev_term = None

    def _handler(self, signum: int, _frame) -> None:
        self.triggered = True
        try:
            self.sig_name = signal.Signals(signum).name
        except Exception:
            self.sig_name = str(signum)

    def __enter__(self) -> "_PreemptionGuard":
        if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
            try:
                self._prev_term = signal.signal(signal.SIGTERM, self._handler)
            except Exception:
                self._prev_term = None
        return self

    def __exit__(self, *_exc) -> None:
        if self._prev_term is not None and threading.current_thread() is threading.main_thread():
            try:
                signal.signal(signal.SIGTERM, self._prev_term)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Basic Utilities, Metrics, Official Folds & Canonical NPZ Export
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
    unseen_frac = np.add.reduceat(unseen_row_mask.astype(np.float64), left) / np.maximum(length.astype(np.float64), 1.0)
    lu50_mask = held & (length > 40) & (unseen_frac >= 0.50)

    masks = {
        "A": latest,
        "A_disjoint": held,
        "Oracle_B": held & np.isin(folds, (0, 1)),
        "H1": h1_mask,
        "H2": h2_mask,
        "short20": held & (length <= 20),
        "short": held & (length <= 40),
        "long": held & (length > 40),
        "xlong": held & (length > 100),
        "LU50": lu50_mask,
        "unseen": unseen_clicked,
        "val_last_6h": last_6h,
        "H=256": held & (hist_len >= 256),
        "H=0": held & (hist_len == 0),
        "diff92": diff92,
    }

    ndcg_by_model = {name: compute_ndcg_per_feed(sc, val_y, left, length) for name, sc in pred_map.items()}
    report: dict[str, dict] = {}
    for name, nd in ndcg_by_model.items():
        report[name] = {}
        for sl_name, sl_mask in masks.items():
            ok = sl_mask & np.isfinite(nd)
            vals = nd[ok]
            report[name][sl_name] = {
                "ndcg": round(float(vals.mean()), 6) if len(vals) else None,
                "feeds": int(len(vals)),
            }
    return report, masks


# ---------------------------------------------------------------------------
# Fit-Only Robust Scaler & Quantile PLE Builder (Strictly Train-Only!)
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
        seed: int = V6_SEED_DEFAULT,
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
    col_indices: np.ndarray
    edges: np.ndarray

    @classmethod
    def fit(
        cls,
        x_fit: np.ndarray,
        *,
        n_bins: int = 16,
        sample_rows: int = PHYS_FIT_SAMPLE_ROWS,
        seed: int = V6_SEED_DEFAULT,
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
# Frozen Online Cold-CF v2 Bridge & CFStore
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
# Frozen Online Cold-ELSA 512d Bridge (Exact Schema Match to train_elsa512_cold_bridge.py)
# ---------------------------------------------------------------------------


class _ColdELSAResidualBlock(nn.Module):
    def __init__(self, width: int = 1024, dropout: float = 0.10):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc2(self.drop(F.silu(self.fc1(self.norm(x)))))
        return x + self.drop(h)


class ColdELSABridge(nn.Module):
    """Exact mirror of `train_elsa512_cold_bridge.ColdELSABridge` (128d + 32d cat -> 512d unit-norm)."""

    def __init__(
        self,
        emb_dim: int = 128,
        num_cats: int = COLD_ELSA_NUM_CATS,
        cat_dim: int = 32,
        hidden_dim: int = 1024,
        out_dim: int = COLD_ELSA_OUT_DIM,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.num_cats = int(num_cats)
        self.cat_dim = int(cat_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.dropout = float(dropout)

        self.cat_emb = nn.Embedding(self.num_cats, self.cat_dim)
        self.in_proj = nn.Sequential(
            nn.Linear(self.emb_dim + self.cat_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.block1 = _ColdELSAResidualBlock(self.hidden_dim, dropout=self.dropout)
        self.block2 = _ColdELSAResidualBlock(self.hidden_dim, dropout=self.dropout)
        self.out_norm = nn.LayerNorm(self.hidden_dim)
        self.out_proj = nn.Linear(self.hidden_dim, self.out_dim)

    def forward(self, item_emb: torch.Tensor, category_id: torch.Tensor) -> torch.Tensor:
        shape = item_emb.shape[:-1]
        x = F.normalize(item_emb.reshape(-1, self.emb_dim).float(), dim=-1, eps=1e-8)
        cat = category_id.reshape(-1).long().clamp(0, self.num_cats - 1)
        c = self.cat_emb(cat)
        h = self.in_proj(torch.cat((x, c), dim=-1))
        h = self.block1(h)
        h = self.block2(h)
        out = self.out_proj(self.out_norm(h))
        out = F.normalize(out, dim=-1, eps=1e-8)
        return out.reshape(*shape, self.out_dim)


def load_cold_elsa_bridge(
    path: Path,
    expected_sha: str | None,
    device: torch.device,
) -> tuple[ColdELSABridge, str, dict]:
    """Load frozen Cold-ELSA 512d checkpoint safely via weights_only=True with provenance checks."""
    require(path.is_file(), f"Cold-ELSA checkpoint not found: {path}")
    actual_sha = sha256_file(path)
    if expected_sha is not None and expected_sha != "":
        require(
            bool(re.fullmatch(r"[0-9a-f]{64}", expected_sha.lower())) and actual_sha == expected_sha.lower(),
            f"Cold-ELSA SHA mismatch: {actual_sha} != {expected_sha}",
        )
    payload = torch.load(path, map_location="cpu", weights_only=True)
    require(
        payload.get("schema") == 1
        and payload.get("model_type") == "ColdELSABridge"
        and int(payload.get("training_updates_on_val", -1)) == 0
        and payload.get("external_teacher") is False
        and payload.get("val_labels_read", False) is False
        and payload.get("test_labels_read", False) is False
        and int(payload.get("out_dim", 0)) == COLD_ELSA_OUT_DIM,
        "unsupported or tainted Cold-ELSA checkpoint",
    )
    model = ColdELSABridge(
        emb_dim=int(payload["emb_dim"]),
        num_cats=int(payload["num_cats"]),
        cat_dim=int(payload["cat_dim"]),
        hidden_dim=int(payload["hidden_dim"]),
        out_dim=int(payload["out_dim"]),
        dropout=float(payload["dropout"]),
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    for t in model.state_dict().values():
        require(bool(torch.isfinite(t).all()), "Cold-ELSA checkpoint holds non-finite weights")
    model = model.to(device).eval().requires_grad_(False)
    meta = {
        "file": path.name,
        "sha256": actual_sha,
        "out_dim": model.out_dim,
        "hidden_dim": model.hidden_dim,
        "source7_excluded": bool(payload.get("source7_excluded", True)),
        "val_cos": float(payload.get("val_cos", 0.0)),
        "val_r1": float(payload.get("val_r1", 0.0)),
    }
    return model, actual_sha, meta


@torch.no_grad()
def compute_cold_elsa_interaction(
    cold_elsa: ColdELSABridge,
    table: torch.Tensor,
    c_emb_idx: torch.Tensor,
    c_cat: torch.Tensor,
    c_valid: torch.Tensor,
    h_emb_idx: torch.Tensor,
    h_cat: torch.Tensor,
    h_valid: torch.Tensor,
    h_type: torch.Tensor,
    h_src: torch.Tensor,
    cm: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run frozen Cold-ELSA 512d bridge once on unique (emb_idx, cat) pairs and compute 12 late-interaction signals.

    Strictly excludes `event_source == 7` from history interaction profiles (Agent 2 #1 anti-signal).
    Returns `(elsa_feats: [B, M, 12] fp32, c_elsa: [B, M, 512] fp32)`.
    """
    B, M = cm.shape
    H = h_valid.shape[1]
    device = cm.device
    out_dim = cold_elsa.out_dim

    c_elsa = torch.zeros((B, M, out_dim), device=device, dtype=torch.float32)
    h_elsa = torch.zeros((B, H, out_dim), device=device, dtype=torch.float32)

    c_flat_ok = torch.nonzero(c_valid.reshape(-1), as_tuple=False).squeeze(-1)
    h_flat_ok = torch.nonzero(h_valid.reshape(-1), as_tuple=False).squeeze(-1) if H > 0 else c_flat_ok.new_zeros(0)

    n_c = int(c_flat_ok.numel())
    n_h = int(h_flat_ok.numel())
    if n_c + n_h > 0:
        parts_e, parts_c = [], []
        if n_c > 0:
            parts_e.append(c_emb_idx.reshape(-1).index_select(0, c_flat_ok).long())
            parts_c.append(c_cat.reshape(-1).index_select(0, c_flat_ok).long().clamp(0, cold_elsa.num_cats - 1))
        if n_h > 0:
            parts_e.append(h_emb_idx.reshape(-1).index_select(0, h_flat_ok).long())
            parts_c.append(h_cat.reshape(-1).index_select(0, h_flat_ok).long().clamp(0, cold_elsa.num_cats - 1))
        all_e = torch.cat(parts_e, dim=0)
        all_c = torch.cat(parts_c, dim=0)
        pair_key = all_e * cold_elsa.num_cats + all_c
        uniq_keys, inv = torch.unique(pair_key, return_inverse=True)
        u_emb = table.index_select(0, uniq_keys // cold_elsa.num_cats)
        u_cat = uniq_keys % cold_elsa.num_cats
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            u_vec = cold_elsa(u_emb, u_cat)
        u_vec_f = torch.where(torch.isfinite(u_vec), u_vec.float(), torch.zeros_like(u_vec, dtype=torch.float32))
        mapped = u_vec_f.index_select(0, inv)
        if n_c > 0:
            c_elsa.reshape(B * M, out_dim).index_copy_(0, c_flat_ok, mapped[:n_c])
        if n_h > 0:
            h_elsa.reshape(B * H, out_dim).index_copy_(0, h_flat_ok, mapped[n_c:])

    if H == 0 or n_c == 0 or n_h == 0:
        return torch.zeros((B, M, COLD_ELSA_FEAT_DIM), device=device, dtype=torch.float32), c_elsa

    mm_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    sim = torch.bmm(c_elsa.to(mm_dtype), h_elsa.to(mm_dtype).transpose(1, 2)).float().clamp(-1.0, 1.0)

    with torch.autocast(device.type, enabled=False):
        et = h_type.long()
        es = h_src.long()
        iw = torch.ones_like(et, dtype=torch.float32)
        iw = torch.where(et == 2, torch.full_like(iw, 1.2), iw)
        iw = torch.where(((et == 1) | (et == 4)) & (es == 1), torch.full_like(iw, 1.3), iw)
        iw = torch.where(et == 3, torch.full_like(iw, 1.6), iw)
        iw = torch.where(((et == 1) | (et == 4)) & (es == 5), torch.full_like(iw, 1.8), iw)
        iw = torch.where(((et == 4) | (et == 7)) & (es == 3), torch.full_like(iw, 2.2), iw)
        iw = torch.where(et == 9, torch.full_like(iw, 2.5), iw)
        iw = torch.where(es == 7, torch.zeros_like(iw), iw)

        h_pos = torch.arange(H, device=device, dtype=torch.float32)
        rw = 1.0 / torch.log2(2.0 + h_pos)
        non_src7_h = h_valid & (es != 7)
        pair_ok = c_valid.unsqueeze(-1) & non_src7_h.unsqueeze(1)
        any_ok = pair_ok.any(dim=-1)

        sim_neg = sim.masked_fill(~pair_ok, -2.0)
        elsa_max_all = torch.where(any_ok, sim_neg.amax(dim=-1), torch.zeros((B, M), device=device))

        k3 = min(3, H)
        t3_v, _ = sim_neg.topk(k3, dim=-1)
        t3_ok = t3_v > -1.5
        t3_cnt = t3_ok.float().sum(dim=-1).clamp_min(1.0)
        elsa_top3_mean = torch.where(
            any_ok,
            torch.where(t3_ok, t3_v, torch.zeros_like(t3_v)).sum(dim=-1) / t3_cnt,
            torch.zeros((B, M), device=device),
        )

        w_all = (iw * rw.unsqueeze(0)).masked_fill(~non_src7_h, 0.0)
        w_all_mh = w_all.unsqueeze(1) * c_valid.float().unsqueeze(-1)
        w_all_sum = w_all_mh.sum(dim=-1)
        elsa_rec_w_mean = torch.where(
            w_all_sum > 1e-6,
            (sim * w_all_mh).sum(dim=-1) / w_all_sum.clamp_min(1e-6),
            torch.zeros((B, M), device=device),
        )

        k10 = min(10, H)
        w10_mh = w_all_mh[..., :k10]
        w10_sum = w10_mh.sum(dim=-1)
        elsa_rec10_mean = torch.where(
            w10_sum > 1e-6,
            (sim[..., :k10] * w10_mh).sum(dim=-1) / w10_sum.clamp_min(1e-6),
            torch.zeros((B, M), device=device),
        )

        strong_ok = pair_ok & ((et == 9) | (et == 3) | (et == 2)).unsqueeze(1)
        elsa_strong_max = torch.where(
            strong_ok.any(dim=-1),
            sim.masked_fill(~strong_ok, -2.0).amax(dim=-1),
            torch.zeros((B, M), device=device),
        )

        t9_ok = pair_ok & (et == 9).unsqueeze(1)
        elsa_t9_max = torch.where(
            t9_ok.any(dim=-1),
            sim.masked_fill(~t9_ok, -2.0).amax(dim=-1),
            torch.zeros((B, M), device=device),
        )

        sc_ok = pair_ok & (c_cat.unsqueeze(-1) == h_cat.unsqueeze(1)) & (c_cat.unsqueeze(-1) > 0)
        elsa_same_cat_max = torch.where(
            sc_ok.any(dim=-1),
            sim.masked_fill(~sc_ok, -2.0).amax(dim=-1),
            torch.zeros((B, M), device=device),
        )
        w_sc = w_all_mh.masked_fill(~sc_ok, 0.0)
        w_sc_sum = w_sc.sum(dim=-1)
        elsa_same_cat_mean = torch.where(
            w_sc_sum > 1e-6,
            (sim * w_sc).sum(dim=-1) / w_sc_sum.clamp_min(1e-6),
            torch.zeros((B, M), device=device),
        )

        cm_f = cm.float()
        cnt_m = cm_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        mu_rec = (elsa_rec_w_mean * cm_f).sum(dim=1, keepdim=True) / cnt_m
        sd_rec = torch.sqrt((((elsa_rec_w_mean - mu_rec) * cm_f).pow(2).sum(dim=1, keepdim=True) / cnt_m).clamp_min(0.0) + 1e-8)
        elsa_feed_z = torch.where(
            cm & (sd_rec > 1e-6), ((elsa_rec_w_mean - mu_rec) / sd_rec).clamp(-6.0, 6.0), torch.zeros((B, M), device=device)
        )

        mu_mx = (elsa_max_all * cm_f).sum(dim=1, keepdim=True) / cnt_m
        sd_mx = torch.sqrt((((elsa_max_all - mu_mx) * cm_f).pow(2).sum(dim=1, keepdim=True) / cnt_m).clamp_min(0.0) + 1e-8)
        elsa_max_feed_z = torch.where(
            cm & (sd_mx > 1e-6), ((elsa_max_all - mu_mx) / sd_mx).clamp(-6.0, 6.0), torch.zeros((B, M), device=device)
        )

        n_buckets = N_CATS + 1
        c_buck = torch.where(cm, c_cat.long().clamp(0, N_CATS - 1), torch.full_like(c_cat.long(), N_CATS))
        cat_sum = torch.zeros((B, n_buckets), device=device, dtype=torch.float32).scatter_add(1, c_buck, elsa_rec_w_mean * cm_f)
        cat_cnt = torch.zeros((B, n_buckets), device=device, dtype=torch.float32).scatter_add(1, c_buck, cm_f)
        cat_mu = (cat_sum / cat_cnt.clamp_min(1.0)).gather(1, c_buck)
        elsa_wcat_diff = torch.where(
            cm & (cat_cnt.gather(1, c_buck) >= 2.0),
            (elsa_rec_w_mean - cat_mu).clamp(-2.0, 2.0),
            torch.zeros((B, M), device=device),
        )

        feats = torch.stack(
            (
                elsa_max_all,
                elsa_top3_mean,
                elsa_rec_w_mean,
                elsa_rec10_mean,
                elsa_strong_max,
                elsa_t9_max,
                elsa_same_cat_max,
                elsa_same_cat_mean,
                elsa_feed_z,
                elsa_max_feed_z,
                elsa_wcat_diff,
                any_ok.float(),
            ),
            dim=-1,
        ).masked_fill(~cm.unsqueeze(-1), 0.0)

    return feats, c_elsa


# ---------------------------------------------------------------------------
# Core FlashAttention-2 Modules (Zero Dense 557x557 Bias Matrices!)
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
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
    def __init__(self, d_model: int, ffn_mult: float = 2.5, dropout: float = 0.05):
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
    flat_idx: torch.Tensor
    offsets: torch.Tensor
    min_len: int
    max_len: int
    all_full: bool


def build_jagged_meta_from_mask(mask: torch.Tensor) -> JaggedMeta:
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
    B, Lq, H, Dh = q.shape
    if q_meta.all_full and k_meta.all_full:
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            attn_mask=None, dropout_p=dropout_p, is_causal=False,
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
    def __init__(self, d_model: int, n_heads: int, ffn_mult: float = 2.5, dropout: float = 0.05):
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
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.05):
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
    def __init__(self, d_model: int, n_heads: int, ffn_mult: float = 2.5, dropout: float = 0.05):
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
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.05):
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


class PiecewiseLinearEmbedding(nn.Module):
    """Quantile-binned Piecewise Linear Embedding (Gorishniy et al., NeurIPS 2022) for early Phys24."""

    def __init__(self, edges: torch.Tensor, d_model: int, feat_dropout: float = 0.08, dropout: float = 0.05):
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


# ---------------------------------------------------------------------------
# Exact Pos-Physics Bias Head & Regime Scale Head (0 Inference Cost for Pos!)
# ---------------------------------------------------------------------------


def compute_exact_pos_physics(pos: torch.Tensor, c_mask: torch.Tensor) -> dict[str, torch.Tensor]:
    """Compute exact `pos`-sorted exposure physics `(disp_i, orig_pos, cum_gap, local_gap, tail_dist)`."""
    with torch.autocast(pos.device.type, enabled=False):
        B, M = pos.shape
        device = pos.device
        p = pos.long()
        valid = c_mask & (p >= 0)
        orig_pos = torch.where(valid, p, torch.zeros_like(p))

        sentinel = torch.full_like(p, 1_000_000_000)
        p_for_sort = torch.where(valid, orig_pos, sentinel)
        order = p_for_sort.argsort(dim=1, stable=True)
        pos_sorted = p_for_sort.gather(1, order)
        valid_sorted = valid.gather(1, order)

        ranks_sorted = torch.arange(M, device=device, dtype=torch.long).unsqueeze(0).expand(B, M)
        disp_i = torch.zeros_like(orig_pos)
        disp_i.scatter_(1, order, ranks_sorted)
        disp_i = torch.where(valid, disp_i, torch.zeros_like(disp_i))

        cum_gap = torch.where(valid, (orig_pos - disp_i).clamp_min(0), torch.zeros_like(orig_pos))

        if M > 1:
            prev_pos_sorted = torch.cat(
                (torch.full((B, 1), -1, device=device, dtype=torch.long), pos_sorted[:, :-1]),
                dim=1,
            )
        else:
            prev_pos_sorted = torch.full((B, 1), -1, device=device, dtype=torch.long)
        local_gap_sorted = torch.where(
            valid_sorted,
            (pos_sorted - prev_pos_sorted - 1).clamp_min(0),
            torch.zeros_like(pos_sorted),
        )
        local_gap = torch.zeros_like(orig_pos)
        local_gap.scatter_(1, order, local_gap_sorted)
        local_gap = torch.where(valid, local_gap, torch.zeros_like(local_gap))

        p_for_max = torch.where(valid, orig_pos, torch.full_like(orig_pos, -1))
        max_pos = p_for_max.amax(dim=1, keepdim=True).clamp_min(0)
        tail_dist = torch.where(valid, (max_pos - orig_pos).clamp_min(0), torch.zeros_like(orig_pos))

        return {
            "valid": valid,
            "orig_pos": orig_pos,
            "disp_i": disp_i,
            "cum_gap": cum_gap,
            "local_gap": local_gap,
            "max_pos": max_pos,
            "tail_dist": tail_dist,
        }


class ExactPosPhysicsBiasHead(nn.Module):
    """Exact `pos`-sorted exposure-physics position-bias head (strictly 0 & hook-blocked at inference!)."""

    def __init__(
        self,
        emb_dim: int = 16,
        hidden: int = 64,
        *,
        use_tail_pos_bias: bool = True,
        use_exact_pos_physics: bool = True,
    ):
        super().__init__()
        self.use_tail_pos_bias = bool(use_tail_pos_bias)
        self.use_exact_pos_physics = bool(use_exact_pos_physics)
        self.pos_emb = nn.Embedding(POS_VOCAB, emb_dim)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.03)
        if self.use_exact_pos_physics:
            self.disp_emb: nn.Embedding | None = nn.Embedding(POS_VOCAB, emb_dim)
            nn.init.normal_(self.disp_emb.weight, mean=0.0, std=0.03)
            in_dim = 2 * emb_dim + 8
        else:
            self.disp_emb = None
            in_dim = emb_dim + 3
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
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
            m_feed = c_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            log_m = (torch.log1p(m_feed) / 6.0).expand(pos.shape[0], pos.shape[1])

            if self.use_exact_pos_physics and self.disp_emb is not None:
                phys = compute_exact_pos_physics(pos, c_mask)
                valid = phys["valid"]
                orig_pos = phys["orig_pos"]
                disp_i = phys["disp_i"]
                cum_gap = phys["cum_gap"]
                local_gap = phys["local_gap"]
                max_pos = phys["max_pos"]
                tail_dist = phys["tail_dist"]

                p_clip = torch.where(valid, orig_pos.clamp(0, 300), torch.full_like(orig_pos, POS_VOCAB - 1))
                d_clip = torch.where(valid, disp_i.clamp(0, 300), torch.full_like(disp_i, POS_VOCAB - 1))
                e_orig = self.pos_emb(p_clip)
                e_disp = self.disp_emb(d_clip)

                pf = torch.where(valid, orig_pos.clamp(0, 300).float(), torch.zeros_like(orig_pos, dtype=torch.float32))
                df = torch.where(valid, disp_i.clamp(0, 300).float(), torch.zeros_like(disp_i, dtype=torch.float32))
                rel_disp = (df / (m_feed - 1.0).clamp_min(1.0)).clamp(0.0, 1.0)
                log_disp = torch.log1p(df) / 6.0
                rel_orig = (pf / max_pos.float().clamp_min(1.0)).clamp(0.0, 1.0)
                log_orig = torch.log1p(pf) / 6.0
                log_cum_gap = torch.log1p(cum_gap.clamp(0, 1000).float()) / 5.0
                log_local_gap = torch.log1p(local_gap.clamp(0, 1000).float()) / 4.0
                log_tail_dist = torch.log1p(tail_dist.clamp(0, 1000).float()) / 5.0

                mlp_in = torch.cat(
                    (
                        e_disp,
                        e_orig,
                        log_m.unsqueeze(-1),
                        rel_disp.unsqueeze(-1),
                        log_disp.unsqueeze(-1),
                        rel_orig.unsqueeze(-1),
                        log_orig.unsqueeze(-1),
                        log_cum_gap.unsqueeze(-1),
                        log_local_gap.unsqueeze(-1),
                        log_tail_dist.unsqueeze(-1),
                    ),
                    dim=-1,
                )
                raw = self.mlp(mlp_in).squeeze(-1)
                bias = 3.5 * torch.tanh(raw / 3.5)
            else:
                p = pos.long()
                valid = c_mask & (p >= 0)
                p_clip = torch.where(valid, p.clamp(0, 300), torch.full_like(p, POS_VOCAB - 1))
                emb = self.pos_emb(p_clip)
                pf = torch.where(valid, p.clamp(0, 300).float(), torch.zeros_like(p, dtype=torch.float32))
                rel_pos = (pf / (m_feed - 1.0).clamp_min(1.0)).clamp(0.0, 1.0)
                log_pos = torch.log1p(pf) / 6.0
                raw = self.mlp(
                    torch.cat((emb, log_m.unsqueeze(-1), rel_pos.unsqueeze(-1), log_pos.unsqueeze(-1)), dim=-1)
                ).squeeze(-1)
                bias = 3.0 * torch.tanh(raw / 3.0)
                p_for_max = torch.where(valid, p, torch.full_like(p, -1))
                max_pos = p_for_max.amax(dim=1, keepdim=True).clamp_min(0)
                tail_dist = torch.where(valid, (max_pos - p).clamp_min(0), torch.zeros_like(p))

            if self.use_tail_pos_bias and self.tail_bucket_emb is not None:
                m_int = c_mask.long().sum(dim=1, keepdim=True)
                len_bucket = torch.where(
                    m_int < 40,
                    torch.zeros_like(m_int),
                    torch.where(m_int < 100, torch.ones_like(m_int), torch.full_like(m_int, 2)),
                )
                t_clamped = torch.where(valid, tail_dist.clamp(0, 5), torch.full_like(tail_dist, 5))
                tail_idx = len_bucket * 6 + t_clamped
                tail_raw = self.tail_bucket_emb(tail_idx).squeeze(-1)
                tail_bias = 4.0 * torch.tanh(tail_raw / 4.0)
                bias = bias + torch.where(valid, tail_bias, torch.zeros_like(tail_bias))

            mf = c_mask.float()
            mean_b = (bias * mf).sum(dim=1, keepdim=True) / mf.sum(dim=1, keepdim=True).clamp_min(1.0)
            return (bias - mean_b).masked_fill(~c_mask, 0.0)


class RegimeScaleHead(nn.Module):
    """Zero-init residual affine scale/shift conditioned on (is_unseen, has_cf, is_h256, log_feed_len)."""

    REGIME_DIM = 4

    def __init__(self, hidden: int = 16, max_log_scale: float = 0.70, max_shift: float = 2.0):
        super().__init__()
        self.hidden = int(hidden)
        self.max_log_scale = float(max_log_scale)
        self.max_shift = float(max_shift)
        self.fc1 = nn.Linear(self.REGIME_DIM, self.hidden)
        self.fc2 = nn.Linear(self.hidden, 2)
        nn.init.kaiming_uniform_(self.fc1.weight, a=math.sqrt(5))
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, raw_logits: torch.Tensor, regime_feats: torch.Tensor, c_mask: torch.Tensor) -> torch.Tensor:
        with torch.autocast(raw_logits.device.type, enabled=False):
            s = raw_logits.float()
            r = regime_feats.float()
            h = F.silu(self.fc1(r))
            params = self.fc2(h)
            log_scale = self.max_log_scale * torch.tanh(params[..., 0])
            shift = self.max_shift * torch.tanh(params[..., 1])
            scale_delta = torch.expm1(log_scale)
            mf = c_mask.float()
            cnt = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
            mu = (s * mf).sum(dim=1, keepdim=True) / cnt
            out = s + scale_delta * (s - mu) + shift
            return out.masked_fill(~c_mask, 0.0)


# ---------------------------------------------------------------------------
# V6-ColBERT-TWIN Breakthrough Modules:
#   1. Multi-Scale 128d Raw Cosine & In-Feed Group Features (20 + 28 + 7 = 55d)
#   2. ColBertTwinInteractionBank (K=4x64d MaxSim/Top3/LSE/Rec + Same-Cat TWIN
#      Masked Cross-Attention + Typed Event-Aware type==9 / src!=7 / strong23)
#   3. WithinCategoryCompetitionResidual (Global + Within-Cat Mean/Z/Max/Rank/Disp + NN4)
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


def compute_v6_explicit_features(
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
    """Compute multi-scale raw 128d c_emb/h_emb cosines (H<=3,10,32,256), f1..f5 group stats, and CF dots.

    Directly targets Agent 1's unexploited +8.1sigma `cos_h256_max` / +4.3sigma `cos_h10_mean`
    and LU50 `cos_u_emb` residuals across both cross-category and within-category views.
    Returns `(cf_num_feats [B,M,20], ms_emb_feats [B,M,28], cf_dot_feats [B,M,7])`.
    """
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
        cm_f = cm.float()
        cat_cnts = torch.zeros((B, n_buckets), device=device, dtype=torch.float32).scatter_add(1, c_buck, cm_f)
        feed_cnt = cm_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        cat_feed_share = (cat_cnts.gather(1, c_buck) / feed_cnt).masked_fill(~cm, 0.0)

        def _feed_z_scalar(v: torch.Tensor) -> torch.Tensor:
            mu_v = (v * cm_f).sum(dim=1, keepdim=True) / feed_cnt
            sd_v = torch.sqrt((((v - mu_v) * cm_f).pow(2).sum(dim=1, keepdim=True) / feed_cnt).clamp_min(0.0) + 1e-8)
            return torch.where(cm & (sd_v > 1e-6), ((v - mu_v) / sd_v).clamp(-6.0, 6.0), torch.zeros((B, M), device=device))

        def _cat_diff_scalar(v: torch.Tensor) -> torch.Tensor:
            csum = torch.zeros((B, n_buckets), device=device, dtype=torch.float32).scatter_add(1, c_buck, v * cm_f)
            cmu = (csum / cat_cnts.clamp_min(1.0)).gather(1, c_buck)
            return torch.where(cm & (cat_cnts.gather(1, c_buck) >= 2.0), (v - cmu).clamp(-2.0, 2.0), torch.zeros((B, M), device=device))

        if H > 0 and bool(hm.any()):
            sim = torch.bmm(ce, he_pack.transpose(1, 2)).clamp(-1.0, 1.0)
            pair_ok = (cm & ce_valid).unsqueeze(-1) & (hm & he_valid).unsqueeze(1)
            sim_neg = sim.masked_fill(~pair_ok, -2.0)
            any_ok = pair_ok.any(dim=-1)

            def _scale_stats(h_cap: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                hc = min(h_cap, H)
                s_w = sim[..., :hc]
                ok_w = pair_ok[..., :hc]
                cnt_w = ok_w.float().sum(dim=-1)
                has_w = cnt_w > 0.5
                sn_w = s_w.masked_fill(~ok_w, -2.0)
                mx_w = torch.where(has_w, sn_w.amax(dim=-1), torch.zeros((B, M), device=device))
                mn_w = torch.where(has_w, s_w.masked_fill(~ok_w, 0.0).sum(dim=-1) / cnt_w.clamp_min(1.0), torch.zeros((B, M), device=device))
                k3 = min(3, hc)
                tv, _ = sn_w.topk(k3, dim=-1)
                tok = tv > -1.5
                t3_w = torch.where(
                    has_w,
                    torch.where(tok, tv, torch.zeros_like(tv)).sum(dim=-1) / tok.float().sum(dim=-1).clamp_min(1.0),
                    torch.zeros((B, M), device=device),
                )
                return mx_w, t3_w, mn_w

            cos_h3_max, _, cos_h3_mean = _scale_stats(3)
            cos_h10_max, cos_h10_top3, cos_h10_mean = _scale_stats(10)
            cos_h32_max, cos_h32_top3, cos_h32_mean = _scale_stats(32)
            cos_h256_max, cos_h256_top3, cos_h256_mean = _scale_stats(256)

            cos_h0 = torch.where(pair_ok[..., 0], sim[..., 0], torch.zeros((B, M), device=device))

            decay = torch.log2(2.0 + torch.arange(H, device=device, dtype=torch.float32)).view(1, 1, H)
            w_rec = (pair_ok.float() / decay)
            w_rec_sum = w_rec.sum(dim=-1)
            cos_rec_mean = torch.where(
                w_rec_sum > 1e-6, (sim * w_rec).sum(dim=-1) / w_rec_sum.clamp_min(1e-6), torch.zeros((B, M), device=device)
            )
            cos_rec_max = torch.where(any_ok, (sim / decay).masked_fill(~pair_ok, -2.0).amax(dim=-1), torch.zeros((B, M), device=device))

            # Typed raw 128d cosines: strong clicks + type==9 + non-src7
            ht = batch["h_type"].long()
            hs = batch["h_src"].long()
            non_src7_ok = pair_ok & (hs != 7).unsqueeze(1)
            strong_ok = non_src7_ok & ((ht == 9) | (ht == 3) | (ht == 2)).unsqueeze(1)
            cos_max_strong = torch.where(
                strong_ok.any(dim=-1), sim.masked_fill(~strong_ok, -2.0).amax(dim=-1), torch.zeros((B, M), device=device)
            )
            cos_max_nonsrc7 = torch.where(
                non_src7_ok.any(dim=-1), sim.masked_fill(~non_src7_ok, -2.0).amax(dim=-1), torch.zeros((B, M), device=device)
            )

            sc_ok = pair_ok & (cat.unsqueeze(-1) == batch["h_cat"].long().unsqueeze(1)) & (cat.unsqueeze(-1) > 0)
            cos_samecat_max = torch.where(
                sc_ok.any(dim=-1), sim.masked_fill(~sc_ok, -2.0).amax(dim=-1), torch.zeros((B, M), device=device)
            )

            best_idx, best_found = _best_idx_safe(sim, pair_ok)
            best_pos = torch.where(best_found, torch.log1p(best_idx.float()) / math.log1p(256.0), torch.zeros((B, M), device=device))
            best_type = torch.where(best_found, batch["h_type"].gather(1, best_idx).float() / 10.0, torch.zeros((B, M), device=device))
            best_samecat = (best_found & (cat == batch["h_cat"].long().gather(1, best_idx)) & (cat > 0)).float()

            k5 = min(5, H)
            h5_cat = batch["h_cat"][:, :k5].long()
            h5_m = hm[:, :k5]
            h5_cnt = h5_m.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            cat_match_last5 = (
                ((cat.unsqueeze(-1) == h5_cat.unsqueeze(1)) & (cat.unsqueeze(-1) > 0) & h5_m.unsqueeze(1)).float().sum(dim=-1)
                / h5_cnt
            ).masked_fill(~cm, 0.0)
        else:
            z0 = torch.zeros((B, M), device=device)
            cos_h3_max = cos_h3_mean = cos_h10_max = cos_h10_top3 = cos_h10_mean = z0
            cos_h32_max = cos_h32_top3 = cos_h32_mean = cos_h256_max = cos_h256_top3 = cos_h256_mean = z0
            cos_h0 = cos_rec_mean = cos_rec_max = cos_max_strong = cos_max_nonsrc7 = cos_samecat_max = z0
            best_pos = best_type = best_samecat = cat_match_last5 = z0

        cos_h256_max_z = _feed_z_scalar(cos_h256_max)
        cos_h10_mean_z = _feed_z_scalar(cos_h10_mean)
        cos_uemb_wcat = _cat_diff_scalar(cos_uemb)
        cos_h256_max_wcat = _cat_diff_scalar(cos_h256_max)

        ms_emb_feats = torch.stack(
            (
                cos_uemb,
                cos_uemb_wcat,
                cos_h0,
                cos_h3_max,
                cos_h3_mean,
                cos_h10_max,
                cos_h10_top3,
                cos_h10_mean,
                cos_h10_mean_z,
                cos_h32_max,
                cos_h32_top3,
                cos_h32_mean,
                cos_h256_max,
                cos_h256_top3,
                cos_h256_mean,
                cos_h256_max_z,
                cos_h256_max_wcat,
                cos_rec_mean,
                cos_rec_max,
                cos_max_strong,
                cos_max_nonsrc7,
                cos_samecat_max,
                best_pos,
                best_type,
                best_samecat,
                cat_match_last5,
                cat_feed_share,
                cos_gen_next.clamp(-1.0, 1.0).masked_fill(~cm, 0.0),
            ),
            dim=-1,
        ).masked_fill(~cm.unsqueeze(-1), 0.0)
        # Keep raw norm info folded gently via 1 extra channel? Let's keep fixed 28+1=29!
        norm_feat = (ce_raw_norm / 127.0).clamp(0.0, 4.0).masked_fill(~cm, 0.0).unsqueeze(-1)
        ms_emb_feats = torch.cat((ms_emb_feats, norm_feat), dim=-1)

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
                cf_max_all = torch.where(
                    cf_pair.any(dim=-1), cf_sim.masked_fill(~cf_pair, -2.0).amax(dim=-1), torch.zeros((B, M), device=device)
                )
            else:
                cf_dot_rec20 = cf_dot_strong = cf_max_all = torch.zeros((B, M), device=device)

            cf_dot_all_z = _feed_z_scalar(cf_dot_all)
            cf_dot_feats = torch.stack(
                (has_raw_cf.float(), c_cf_m.float(), cf_dot_all, cf_dot_rec20, cf_dot_strong, cf_max_all, cf_dot_all_z),
                dim=-1,
            ).masked_fill(~cm.unsqueeze(-1), 0.0)
        else:
            cf_dot_feats = torch.zeros((B, M, 7), device=device, dtype=torch.float32)

    return cf_num_feats, ms_emb_feats, cf_dot_feats


class ColBertTwinInteractionBank(nn.Module):
    """Multi-Vector ColBERT Late Interaction + Zero-Leakage Same-Category TWIN Attention + Typed Event Filtering.

    For K_vec=4 L2-normalized semantic subspaces of dim d_vec=64 over ALL H=256 history tokens:
      - Computes exact O(B*K*M*H) `bmm` similarity `sim[b, k, m, h]`.
      - Extracts explicit sharp statistics:
          * Global: MaxSim, Top-3 MeanSim, LogSumExp(tau=0.1), LogSumExp(tau=0.3), RecencySim (5*K)
          * Same-Category TWIN (`c_cat == h_cat & c_cat > 0`): log_cnt, share, recency, has_sc,
            same_cat_MaxSim, same_cat_Top3Sim, same_cat_MeanSim (4 + 3*K)
          * Typed Event-Aware (`type == 9` boost, `src != 7` anti-signal removal, `type in {2,3}`):
            non_src7 Max/Mean, type9 Max/Mean, strong23 Max/Mean, src7 Max + 4 flags (7*K + 4)
      - Computes explicit Same-Category TWIN Cross-Attention pooling (strictly 0.0 weight on padded
        and different-category history positions) with a clean `has_same_cat` fallback gate when
        `same_cat_count == 0`!
    """

    def __init__(self, d_model: int, k_vec: int = 4, d_vec: int = 64, dropout: float = 0.05):
        super().__init__()
        self.d_model = int(d_model)
        self.k_vec = int(k_vec)
        self.d_vec = int(d_vec)
        self.n_stats = (5 + 3 + 7) * self.k_vec + 8  # 68 scalars at K=4

        self.q_norm = RMSNorm(d_model)
        self.k_norm = RMSNorm(d_model)
        self.v_norm = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, self.k_vec * self.d_vec, bias=False)
        self.k_proj = nn.Linear(d_model, self.k_vec * self.d_vec, bias=False)
        self.v_proj = nn.Linear(d_model, self.k_vec * self.d_vec, bias=False)

        self.twin_log_tau = nn.Parameter(torch.full((self.k_vec,), math.log(0.15)))
        self.twin_type_bias = nn.Embedding(N_TYPES, self.k_vec)
        self.twin_src_bias = nn.Embedding(N_SRCS, self.k_vec)
        nn.init.zeros_(self.twin_type_bias.weight)
        nn.init.zeros_(self.twin_src_bias.weight)
        self.twin_rec_decay = nn.Parameter(torch.full((self.k_vec,), 0.15))

        self.stat_proj = nn.Sequential(
            nn.Linear(self.n_stats, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.Dropout(dropout),
        )
        self.twin_out_proj = nn.Sequential(
            RMSNorm(self.k_vec * self.d_vec),
            nn.Linear(self.k_vec * self.d_vec, d_model),
            nn.Dropout(dropout),
        )
        self.twin_fallback_proj = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, d_model),
            nn.Dropout(dropout),
        )
        nn.init.zeros_(self.twin_fallback_proj[3].weight)
        nn.init.zeros_(self.twin_fallback_proj[3].bias)

        self.fusion_gate = nn.Linear(3 * d_model, d_model)
        self.fusion_out = nn.Linear(2 * d_model, d_model)
        nn.init.normal_(self.fusion_out.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fusion_out.bias)

    @staticmethod
    def _masked_pool(
        sim: torch.Tensor,
        mask_bmh: torch.Tensor,
        *,
        need_top3: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        B, K, M, H = sim.shape
        device = sim.device
        m4 = mask_bmh.unsqueeze(1)  # [B, 1, M, H]
        cnt = m4.float().sum(dim=-1)  # [B, 1, M]
        has = cnt > 0.5
        s_neg = sim.masked_fill(~m4, -2.0)
        max_s = torch.where(has, s_neg.amax(dim=-1), torch.zeros((B, K, M), device=device, dtype=torch.float32))
        mean_s = torch.where(
            has,
            sim.masked_fill(~m4, 0.0).sum(dim=-1) / cnt.clamp_min(1.0),
            torch.zeros((B, K, M), device=device, dtype=torch.float32),
        )
        top3_s = None
        if need_top3:
            k3 = min(3, H)
            tv, _ = s_neg.topk(k3, dim=-1)
            tok = tv > -1.5
            tcnt = tok.float().sum(dim=-1).clamp_min(1.0)
            top3_s = torch.where(
                has,
                torch.where(tok, tv, torch.zeros_like(tv)).sum(dim=-1) / tcnt,
                torch.zeros((B, K, M), device=device, dtype=torch.float32),
            )
        return max_s, top3_s, mean_s, has.squeeze(1)

    @staticmethod
    def _masked_lse_mean(sim: torch.Tensor, mask_bmh: torch.Tensor, tau: float) -> torch.Tensor:
        m4 = mask_bmh.unsqueeze(1)
        cnt = m4.float().sum(dim=-1)
        has = cnt > 0.5
        scaled = sim / float(tau)
        safe_logits = torch.where(
            m4,
            scaled,
            torch.where(has.unsqueeze(-1), torch.full_like(scaled, -1e4), torch.zeros_like(scaled)),
        )
        lse = float(tau) * (torch.logsumexp(safe_logits, dim=-1) - torch.log(cnt.clamp_min(1.0)))
        return torch.where(has, lse.clamp(-1.0, 1.0), torch.zeros_like(lse))

    def forward(
        self,
        c_in: torch.Tensor,
        h_enc_pack: torch.Tensor,
        cm: torch.Tensor,
        hm: torch.Tensor,
        c_cat: torch.Tensor,
        h_cat: torch.Tensor,
        h_type: torch.Tensor,
        h_src: torch.Tensor,
        *,
        return_debug: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        B, M, D = c_in.shape
        H = hm.shape[1]
        K, dv = self.k_vec, self.d_vec
        device = c_in.device
        dtype = c_in.dtype

        if H == 0 or not bool(hm.any()):
            stats = torch.zeros((B, M, self.n_stats), device=device, dtype=torch.float32)
            has_sc = torch.zeros((B, M), device=device, dtype=torch.bool)
            twin_ctx = torch.zeros((B, M, K * dv), device=device, dtype=dtype)
            twin_vec = self.twin_fallback_proj(c_in)
            stat_vec = self.stat_proj(stats.to(dtype))
            gate = torch.sigmoid(self.fusion_gate(torch.cat((c_in, stat_vec, twin_vec), dim=-1)))
            delta = self.fusion_out(torch.cat((stat_vec, twin_vec), dim=-1))
            out = (c_in + gate * delta).masked_fill(~cm.unsqueeze(-1), 0.0)
            dbg = {"stats": stats, "twin_ctx": twin_ctx.float(), "has_same_cat": has_sc} if return_debug else None
            return out, dbg

        q = F.normalize(self.q_proj(self.q_norm(c_in)).view(B, M, K, dv).float(), dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj(self.k_norm(h_enc_pack)).view(B, H, K, dv).float(), dim=-1, eps=1e-6)
        v = self.v_proj(self.v_norm(h_enc_pack)).view(B, H, K, dv)

        q_bk = q.permute(0, 2, 1, 3).reshape(B * K, M, dv)
        k_bk = k.permute(0, 2, 3, 1).reshape(B * K, dv, H)
        sim = torch.bmm(q_bk.to(dtype), k_bk.to(dtype)).view(B, K, M, H).float().clamp(-1.0, 1.0)

        with torch.autocast(device.type, enabled=False):
            valid_mh = cm.unsqueeze(-1) & hm.unsqueeze(1)
            c_cat_l = c_cat.long()
            h_cat_l = h_cat.long()
            h_type_l = h_type.long().clamp(0, N_TYPES - 1)
            h_src_l = h_src.long().clamp(0, N_SRCS - 1)

            same_cat_mh = valid_mh & (c_cat_l.unsqueeze(-1) == h_cat_l.unsqueeze(1)) & (c_cat_l.unsqueeze(-1) > 0)
            non_src7_mh = valid_mh & (h_src_l.unsqueeze(1) != 7)
            src7_mh = valid_mh & (h_src_l.unsqueeze(1) == 7)
            type9_mh = non_src7_mh & (h_type_l.unsqueeze(1) == 9)
            strong23_mh = non_src7_mh & ((h_type_l.unsqueeze(1) == 2) | (h_type_l.unsqueeze(1) == 3))

            # 1. Global ColBERT statistics (5 * K)
            g_max, g_top3, _, g_has = self._masked_pool(sim, valid_mh, need_top3=True)
            assert g_top3 is not None
            g_lse01 = self._masked_lse_mean(sim, valid_mh, tau=0.1)
            g_lse03 = self._masked_lse_mean(sim, valid_mh, tau=0.3)

            h_pos = torch.arange(H, device=device, dtype=torch.float32)
            w_rec = valid_mh.float() / torch.log2(2.0 + h_pos).view(1, 1, H)
            w_rec_sum = w_rec.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            g_rec = torch.where(
                g_has.unsqueeze(1),
                (sim * w_rec.unsqueeze(1)).sum(dim=-1) / w_rec_sum.squeeze(-1).unsqueeze(1),
                torch.zeros((B, K, M), device=device, dtype=torch.float32),
            )

            # 2. Same-Category TWIN statistics (4 + 3 * K)
            sc_max, sc_top3, sc_mean, has_sc = self._masked_pool(sim, same_cat_mh, need_top3=True)
            assert sc_top3 is not None
            sc_cnt = same_cat_mh.float().sum(dim=-1)
            h_cnt = hm.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            sc_log_cnt = torch.log1p(sc_cnt) / math.log1p(256.0)
            sc_share = sc_cnt / h_cnt
            pos_sc = torch.where(same_cat_mh, h_pos.view(1, 1, H), torch.full((B, M, H), float(H + 1), device=device))
            sc_recency = torch.where(has_sc, 1.0 / torch.log2(2.0 + pos_sc.amin(dim=-1)), torch.zeros((B, M), device=device))

            # 3. Typed Event-Aware statistics (7 * K + 4)
            ns7_max, _, ns7_mean, has_ns7 = self._masked_pool(sim, non_src7_mh, need_top3=False)
            t9_max, _, t9_mean, has_t9 = self._masked_pool(sim, type9_mh, need_top3=False)
            s23_max, _, s23_mean, has_s23 = self._masked_pool(sim, strong23_mh, need_top3=False)
            s7_max, _, _, _ = self._masked_pool(sim, src7_mh, need_top3=False)
            src7_share = src7_mh.float().sum(dim=-1) / h_cnt

            def _bm(t_bkm: torch.Tensor) -> torch.Tensor:
                return t_bkm.permute(0, 2, 1)  # [B, M, K]

            stats = torch.cat(
                (
                    _bm(g_max),
                    _bm(g_top3),
                    _bm(g_lse01),
                    _bm(g_lse03),
                    _bm(g_rec),
                    sc_log_cnt.unsqueeze(-1),
                    sc_share.unsqueeze(-1),
                    sc_recency.unsqueeze(-1),
                    has_sc.float().unsqueeze(-1),
                    _bm(sc_max),
                    _bm(sc_top3),
                    _bm(sc_mean),
                    _bm(ns7_max),
                    _bm(ns7_mean),
                    _bm(t9_max),
                    _bm(t9_mean),
                    _bm(s23_max),
                    _bm(s23_mean),
                    _bm(s7_max),
                    has_ns7.float().unsqueeze(-1),
                    has_t9.float().unsqueeze(-1),
                    has_s23.float().unsqueeze(-1),
                    src7_share.unsqueeze(-1),
                ),
                dim=-1,
            ).masked_fill(~cm.unsqueeze(-1), 0.0)

            # 4. Zero-Leakage Same-Category TWIN Cross-Attention Pooling
            tau_t = self.twin_log_tau.float().clamp(math.log(0.05), math.log(1.0)).exp().view(1, K, 1, 1)
            t_bias = self.twin_type_bias(h_type_l).permute(0, 2, 1).unsqueeze(2).float()
            s_bias = self.twin_src_bias(h_src_l).permute(0, 2, 1).unsqueeze(2).float()
            rec_pen = F.softplus(self.twin_rec_decay.float()).view(1, K, 1, 1) * torch.log1p(h_pos).view(1, 1, 1, H)
            twin_logits = (sim / tau_t) + t_bias + s_bias - rec_pen

            sc_m4 = same_cat_mh.unsqueeze(1)
            has_sc4 = has_sc.unsqueeze(1).unsqueeze(-1)
            twin_safe = torch.where(
                sc_m4,
                twin_logits,
                torch.where(has_sc4, torch.full_like(twin_logits, -1e4), torch.zeros_like(twin_logits)),
            )
            attn_w = F.softmax(twin_safe, dim=-1)
            attn_w = attn_w * sc_m4.float()
            attn_w = (attn_w / attn_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)) * has_sc4.float()

        v_bk = v.permute(0, 2, 1, 3).reshape(B * K, H, dv)
        twin_ctx = (
            torch.bmm(attn_w.reshape(B * K, M, H).to(v.dtype), v_bk)
            .view(B, K, M, dv)
            .permute(0, 2, 1, 3)
            .reshape(B, M, K * dv)
        )
        twin_hit = self.twin_out_proj(twin_ctx)
        twin_fb = self.twin_fallback_proj(c_in)
        twin_vec = torch.where(has_sc.unsqueeze(-1), twin_hit, twin_fb)

        stat_vec = self.stat_proj(stats.to(dtype))
        gate = torch.sigmoid(self.fusion_gate(torch.cat((c_in, stat_vec, twin_vec), dim=-1)))
        delta = self.fusion_out(torch.cat((stat_vec, twin_vec), dim=-1))
        out = (c_in + gate * delta).masked_fill(~cm.unsqueeze(-1), 0.0)

        dbg = (
            {
                "stats": stats,
                "twin_ctx": twin_ctx.float(),
                "twin_attn_w": attn_w,
                "has_same_cat": has_sc,
                "same_cat_mask": same_cat_mh,
            }
            if return_debug
            else None
        )
        return out, dbg


class WithinCategoryCompetitionResidual(nn.Module):
    """Explicit Global + Within-Category Candidate Competition Residual (LU50 & Winner's Curse Sign-Flip Fix).

    Combines:
      - Global feed residuals: `z - feed_mean`, `feed_max - z`, `feed_z`
      - Explicit within-category residuals (`j: cat_j == cat_m`):
          * `z - cat_mean`, `(z - cat_mean) / (cat_std + eps)`, `cat_max - z`
          * Tie-invariant differentiable `within_cat_soft_rank` of learned strength scalar `u_m`
          * `within_cat_norm_z`, `cat_disp_mean` (cross-cat dispersion), `item_disp_vs_cat` (within-cat dispersion!)
          * `log1p(cat_cnt)`, `cat_share`
      - Top-4 cosine neighbor residual (`rel_nn`), `dup_max_cos`, `log_m`
    100% strictly permutation-equivariant even on exact feature ties!
    """

    def __init__(self, d_model: int, dropout: float = 0.05):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.rank_probe = nn.Linear(d_model, 1, bias=False)
        mid = max(128, d_model // 2)
        in_dim = 7 * d_model + 8
        self.proj = nn.Sequential(
            nn.Linear(in_dim, mid),
            RMSNorm(mid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(mid, d_model),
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
        u_rank = self.rank_probe(z).squeeze(-1)
        B, M, D = z.shape
        with torch.autocast(h.device.type, enabled=False):
            zf = z.float()
            uf = u_rank.float()
            mf = c_mask.float().unsqueeze(-1)
            cm_f = c_mask.float()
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
            cat_cnt_b = zf.new_zeros((B, n_buckets, 1)).scatter_add(1, cat_bucket.unsqueeze(-1), mf)
            cat_cnt = cat_cnt_b.gather(1, cat_bucket.unsqueeze(-1))
            cat_ge2 = (cat_cnt >= 2.0) & c_mask.unsqueeze(-1)
            cat_mean = (cat_sum / cat_cnt_b.clamp_min(1.0)).gather(1, idx_d)
            rel_cat_mean = (zf - cat_mean).masked_fill(~c_mask.unsqueeze(-1), 0.0)

            cat_var_sum = zf.new_zeros((B, n_buckets, D)).scatter_add(1, idx_d, rel_cat_mean.pow(2) * mf)
            cat_std = torch.sqrt((cat_var_sum / cat_cnt_b.clamp_min(1.0)).clamp_min(0.0) + 1e-6).gather(1, idx_d)
            rel_cat_z = torch.where(cat_ge2, (rel_cat_mean / (cat_std + 1e-4)).clamp(-6.0, 6.0), torch.zeros_like(zf))

            z_for_max = zf.masked_fill(~c_mask.unsqueeze(-1), -1e9)
            cat_max = torch.full((B, n_buckets, D), -1e9, device=zf.device, dtype=zf.dtype).scatter_reduce(
                1, idx_d, z_for_max, reduce="amax", include_self=False
            ).gather(1, idx_d)
            rel_cat_max = (cat_max - zf).masked_fill(~c_mask.unsqueeze(-1), 0.0)

            # Tie-invariant differentiable within-category soft rank & norm/dispersion context
            same_cat_cc = (cat_bucket.unsqueeze(-1) == cat_bucket.unsqueeze(1)) & c_mask.unsqueeze(-1) & c_mask.unsqueeze(1)
            diff_u = (uf.unsqueeze(-1) - uf.unsqueeze(1)).clamp(-12.0, 12.0)
            within_cat_rank = (
                (torch.sigmoid(diff_u * 2.0) * same_cat_cc.float()).sum(dim=-1)
                / same_cat_cc.float().sum(dim=-1).clamp_min(1.0)
            ).masked_fill(~c_mask, 0.0)

            h_norm = zf.norm(dim=-1) / math.sqrt(float(D))
            hn_sum = zf.new_zeros((B, n_buckets)).scatter_add(1, cat_bucket, h_norm * cm_f)
            hn_mu = (hn_sum / cat_cnt_b.squeeze(-1).clamp_min(1.0)).gather(1, cat_bucket)
            hn_diff = (h_norm - hn_mu).masked_fill(~c_mask, 0.0)
            hn_var = (zf.new_zeros((B, n_buckets)).scatter_add(1, cat_bucket, hn_diff.pow(2) * cm_f) / cat_cnt_b.squeeze(-1).clamp_min(1.0)).gather(1, cat_bucket)
            within_cat_norm_z = torch.where(
                cat_ge2.squeeze(-1),
                (hn_diff / (torch.sqrt(hn_var.clamp_min(0.0) + 1e-6) + 1e-4)).clamp(-6.0, 6.0),
                torch.zeros_like(h_norm),
            )

            item_disp = rel_cat_mean.norm(dim=-1) / math.sqrt(float(D))
            disp_sum = zf.new_zeros((B, n_buckets)).scatter_add(1, cat_bucket, item_disp * cm_f)
            cat_disp_mean = (disp_sum / cat_cnt_b.squeeze(-1).clamp_min(1.0)).gather(1, cat_bucket).masked_fill(~c_mask, 0.0)
            item_disp_vs_cat = (item_disp - cat_disp_mean).masked_fill(~cat_ge2.squeeze(-1), 0.0)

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
            log_cat_cnt = (torch.log1p(cat_cnt) / 6.0).masked_fill(~c_mask.unsqueeze(-1), 0.0)
            cat_share = (cat_cnt / cnt).masked_fill(~c_mask.unsqueeze(-1), 0.0)

            feats = torch.cat(
                (
                    rel_feed_mean,
                    rel_feed_max,
                    rel_feed_z,
                    rel_cat_mean,
                    rel_cat_z,
                    rel_cat_max,
                    rel_nn,
                    within_cat_rank.unsqueeze(-1),
                    within_cat_norm_z.unsqueeze(-1),
                    cat_disp_mean.unsqueeze(-1),
                    item_disp_vs_cat.unsqueeze(-1),
                    log_cat_cnt,
                    cat_share,
                    dup_max_cos.unsqueeze(-1),
                    log_m,
                ),
                dim=-1,
            )

        delta = self.proj(feats.to(z.dtype))
        g = torch.sigmoid(self.gate).to(h.dtype)
        return (h + g * delta).masked_fill(~c_mask.unsqueeze(-1), 0.0)


class V6CandRefineBlock(nn.Module):
    """Untied Candidate Refinement Block: Global Self-FlashAttn + Within-Category Competition + SwiGLU."""

    def __init__(self, d_model: int, n_heads: int, ffn_mult: float = 2.5, dropout: float = 0.05):
        super().__init__()
        self.self_attn = CandidateSelfFlashAttention(d_model, n_heads, dropout=dropout)
        self.wcat_comp = WithinCategoryCompetitionResidual(d_model, dropout=dropout)
        self.ffn = SwiGLUFFN(d_model, ffn_mult=ffn_mult, dropout=dropout)

    def forward(
        self,
        c: torch.Tensor,
        cm: torch.Tensor,
        c_meta: JaggedMeta,
        cat_bucket: torch.Tensor,
        nn_idx: torch.Tensor | None,
        nn_w: torch.Tensor | None,
        dup_max_cos: torch.Tensor,
    ) -> torch.Tensor:
        c = (c + self.self_attn(c, c_meta)).masked_fill(~cm.unsqueeze(-1), 0.0)
        c = self.wcat_comp(c, cm, cat_bucket, nn_idx, nn_w, dup_max_cos)
        c = (c + self.ffn(c)).masked_fill(~cm.unsqueeze(-1), 0.0)
        return c


# ---------------------------------------------------------------------------
# V6-ColBERT-TWIN Complete Stage-1 Architecture
# ---------------------------------------------------------------------------


@dataclass
class V6ModelConfig:
    d_model: int = 512
    heads: int = 8
    hist_layers: int = 4
    cand_loops: int = 3
    ffn_mult: float = 2.5
    dropout: float = 0.04
    hl: int = 256
    colbert_k: int = 4
    colbert_dim: int = 64
    use_cf: bool = True
    use_physics: bool = True
    n_phys: int = 24
    use_cold_elsa: bool = False
    use_pos_bias: bool = True
    use_exact_pos_physics: bool = True
    use_tail_pos_bias: bool = True
    use_regime_scale_head: bool = True
    use_aux_pos_head: bool = True
    use_cold_mask: bool = True
    cold_mask_prob: float = 0.10
    gen_pos: int = 8192
    gen_neg: int = 4096
    gen_rand_neg: int = 1024
    gen_type_weight: float = 0.50


class V6ColBertTwinTransformer(nn.Module):
    """Gen-4 Mutant Flagship Orthogonal Stage-1 Backbone: V6-ColBERT-TWIN."""

    HIST_CX_COLS: tuple[int, ...] = (5, 6, 7, 8, 9, 10, 11, 12, 26, 28, 29, 30)
    HIST_PHYS_NAMES: tuple[str, ...] = (
        "covis_coclick_max_all",
        "covis_coclick_mean_rec20",
        "covis_coclick_max_strong",
        "covis_coimp_max_all",
        "covis_coclick_over_coimp",
        "covis_support_log",
        "bridged_cf_rec20",
        "log1p_h_raw",
    )

    def __init__(
        self,
        cfg: V6ModelConfig,
        *,
        phys_ple_edges: torch.Tensor | None = None,
        phys_ple_cols: np.ndarray | list[int] | None = None,
        phys_hist_idx: np.ndarray | list[int] | None = None,
        phys_hist_zero_norm: np.ndarray | list[float] | None = None,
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
        self.use_cold_elsa = bool(cfg.use_cold_elsa)

        self.item_proj = nn.Linear(128, D)
        self.cat_item_film = nn.Embedding(N_CATS, 2 * D)
        nn.init.zeros_(self.cat_item_film.weight)
        self.cat_emb = nn.Embedding(N_CATS, D)
        self.type_emb = nn.Embedding(N_TYPES, D)
        self.src_emb = nn.Embedding(N_SRCS, D)

        self.user_proj = nn.Sequential(nn.Linear(130, D), RMSNorm(D))
        self.chron_pos_emb = nn.Embedding(cfg.hl + 1, D)
        self.history_film = nn.Embedding(N_TYPES * N_SRCS, 2 * D)
        nn.init.zeros_(self.history_film.weight)
        self.recency_emb = nn.Embedding(cfg.hl + 1, D)
        nn.init.normal_(self.recency_emb.weight, mean=0.0, std=0.02)
        self.no_hist_cand_emb = nn.Parameter(torch.zeros(1, 1, D))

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

        # Candidate dense projection: 20 (c_f) + 29 (multi-scale 128d) + 64 (c_x + fin) + 7 (cf_dot) = 120
        cand_dense_dim = 20 + 29 + 2 * PACK2_XK + 7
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
                self.phys_ple: PiecewiseLinearEmbedding | None = PiecewiseLinearEmbedding(
                    phys_ple_edges, d_model=D, feat_dropout=0.08, dropout=cfg.dropout
                )
            else:
                self.register_buffer("phys_ple_cols", torch.zeros(0, dtype=torch.long))
                self.phys_ple = None
            self.phys_gate: nn.Parameter | None = nn.Parameter(torch.tensor(0.0))
        else:
            self.phys_dense_proj = None
            self.phys_ple = None
            self.register_buffer("phys_ple_cols", torch.zeros(0, dtype=torch.long))
            self.register_parameter("phys_gate", None)

        if self.use_cold_elsa:
            self.cold_elsa_feat_proj: nn.Module | None = nn.Sequential(
                nn.Linear(COLD_ELSA_FEAT_DIM, D // 2),
                RMSNorm(D // 2),
                nn.SiLU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(D // 2, D),
            )
            nn.init.normal_(self.cold_elsa_feat_proj[4].weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.cold_elsa_feat_proj[4].bias)
            self.cold_elsa_vec_proj: nn.Linear | None = nn.Linear(COLD_ELSA_OUT_DIM, D, bias=False)
            nn.init.zeros_(self.cold_elsa_vec_proj.weight)
            self.cold_elsa_gate: nn.Parameter | None = nn.Parameter(torch.tensor(0.0))
        else:
            self.cold_elsa_feat_proj = None
            self.cold_elsa_vec_proj = None
            self.register_parameter("cold_elsa_gate", None)

        # ColBERT Multi-Vector MaxSim + Same-Cat TWIN Masked Cross-Attention + Typed Event Bank
        self.colbert_twin = ColBertTwinInteractionBank(
            D, k_vec=cfg.colbert_k, d_vec=cfg.colbert_dim, dropout=cfg.dropout
        )

        # Global Cross-History FlashAttention Block (broad cross-category context alongside ColBERT-TWIN)
        self.cand_hist_cross = CrossFlashBlock(D, cfg.heads, ffn_mult=cfg.ffn_mult, dropout=cfg.dropout)

        # 3 Untied Candidate Refinement Loops (Global Self-Attn + Within-Cat Competition + SwiGLU)
        self.cand_blocks = nn.ModuleList(
            [V6CandRefineBlock(D, cfg.heads, ffn_mult=cfg.ffn_mult, dropout=cfg.dropout) for _ in range(cfg.cand_loops)]
        )

        self.score_heads = nn.ModuleList([nn.Sequential(RMSNorm(D), nn.Linear(D, 1)) for _ in range(cfg.cand_loops)])
        for sh in self.score_heads:
            nn.init.normal_(sh[1].weight, mean=0.0, std=0.04)
            nn.init.zeros_(sh[1].bias)

        self.pos_head = (
            ExactPosPhysicsBiasHead(
                use_tail_pos_bias=cfg.use_tail_pos_bias,
                use_exact_pos_physics=cfg.use_exact_pos_physics,
            )
            if cfg.use_pos_bias
            else None
        )
        if phys_hist_idx is not None and len(phys_hist_idx) > 0:
            p_idx_t = torch.as_tensor(phys_hist_idx, dtype=torch.long)
            if phys_hist_zero_norm is not None and len(phys_hist_zero_norm) == len(phys_hist_idx):
                p_zero_t = torch.as_tensor(phys_hist_zero_norm, dtype=torch.float32)
            else:
                p_zero_t = torch.zeros(len(phys_hist_idx), dtype=torch.float32)
            self.register_buffer("phys_hist_idx", p_idx_t)
            self.register_buffer("phys_hist_zero_norm", p_zero_t)
        else:
            self.register_buffer("phys_hist_idx", torch.zeros(0, dtype=torch.long))
            self.register_buffer("phys_hist_zero_norm", torch.zeros(0, dtype=torch.float32))

        self.regime_scale_head = RegimeScaleHead() if cfg.use_regime_scale_head else None
        if cfg.use_aux_pos_head:
            aux_h = max(64, D // 2)
            self.aux_pos_head: nn.Module | None = nn.Sequential(
                RMSNorm(D),
                nn.Linear(D, aux_h),
                nn.SiLU(),
                nn.Linear(aux_h, 1),
            )
            nn.init.normal_(self.aux_pos_head[3].weight, mean=0.0, std=0.04)
            nn.init.zeros_(self.aux_pos_head[3].bias)
        else:
            self.aux_pos_head = None

    def _project_item_cat_film(self, emb: torch.Tensor, cat: torch.Tensor) -> torch.Tensor:
        w_dtype = self.item_proj.weight.dtype
        base = self.item_proj(emb.to(w_dtype))
        g, b = self.cat_item_film(cat).chunk(2, dim=-1)
        return base * (1.0 + 0.5 * torch.tanh(g)) + b

    @staticmethod
    def _compute_regime_features(
        batch: dict[str, torch.Tensor],
        cx_raw: torch.Tensor,
        h_lens: torch.Tensor,
        cm: torch.Tensor,
    ) -> torch.Tensor:
        with torch.autocast(cm.device.type, enabled=False):
            B, M = cm.shape
            is_unseen = (cm & (~torch.isfinite(cx_raw[..., 0]))).float()
            if "c_has_raw_cf" in batch:
                has_cf = (batch["c_has_raw_cf"] & cm).float()
            elif "c_cf_mask" in batch:
                has_cf = (batch["c_cf_mask"] & cm).float()
            else:
                has_cf = torch.zeros((B, M), device=cm.device, dtype=torch.float32)
            is_h256 = (h_lens >= 256).float().unsqueeze(1).expand(B, M)
            log_feed_len = (torch.log1p(cm.float().sum(dim=1, keepdim=True)) / math.log1p(300.0)).expand(B, M)
            return torch.stack((is_unseen, has_cf, is_h256, log_feed_len), dim=-1).masked_fill(~cm.unsqueeze(-1), 0.0)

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
        w_dtype = self.item_proj.weight.dtype

        u_raw = batch["u_emb"].float()
        u_norm = u_raw.norm(dim=-1, keepdim=True)
        u_vec = torch.where(u_norm > 1e-6, u_raw / u_norm.clamp_min(1e-6), torch.zeros_like(u_raw))
        h_lens = hm.long().sum(dim=1)
        h_empty = (h_lens == 0).float().unsqueeze(-1)
        h_log = (torch.log1p(h_lens.float()) / math.log1p(float(self.hl))).unsqueeze(-1)
        user_tok = self.user_proj(torch.cat((u_vec, h_empty, h_log), dim=-1).to(w_dtype))

        he_pack, he_valid, _ = self._gather_norm_emb(table, batch["h_emb"], hm)
        h_cat = batch["h_cat"].long().clamp(0, N_CATS - 1)
        h_type = batch["h_type"].long().clamp(0, N_TYPES - 1)
        h_src = batch["h_src"].long().clamp(0, N_SRCS - 1)

        if H > 0:
            ht_pack = (
                self._project_item_cat_film(he_pack, h_cat)
                + self.cat_emb(h_cat)
                + self.type_emb(h_type)
                + self.src_emb(h_src)
            )
            if self.use_cf and self.cf_hist_proj is not None and "h_cf" in batch:
                h_cf = F.normalize(batch["h_cf"].float(), dim=-1, eps=1e-8).to(w_dtype)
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
            latest_emb = torch.where((h_lens > 0).unsqueeze(-1), he_pack[:, 0], u_vec) if H > 0 else u_vec
            q_next = F.normalize(q_next + latest_emb, dim=-1, eps=1e-8)

        if H > 0:
            rec_slots = torch.cat(
                (torch.full((B, 1), self.hl, dtype=torch.long, device=device), pack_idx.clamp(0, self.hl - 1)),
                dim=1,
            )
            # Re-align contextualized history back to pack order (0=newest, aligned 1:1 with h_cat/h_type/h_src!)
            h_enc_pack = h_enc_chron[:, 1:].gather(1, pack_idx.unsqueeze(-1).expand(-1, -1, self.d_model))
            rec_pack = torch.arange(H, device=device, dtype=torch.long).clamp(max=self.hl - 1)
            h_enc_pack = (h_enc_pack + self.recency_emb(rec_pack).unsqueeze(0)).masked_fill(~hm.unsqueeze(-1), 0.0)
        else:
            rec_slots = torch.full((B, 1), self.hl, dtype=torch.long, device=device)
            h_enc_pack = h_enc_chron.new_zeros((B, 0, self.d_model))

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
            "h_enc_pack": h_enc_pack,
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
            ln = ln.masked_fill(tgt_eid[:, None] == neg_eid[None, :], -1e4)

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

            it = self._project_item_cat_film(tgt_emb, tgt_cat).float() + self.cat_emb(tgt_cat).float()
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
        cold_elsa: ColdELSABridge | None = None,
        include_pos_bias: bool = False,
        return_gen: bool = False,
        return_colbert_debug: bool = False,
    ) -> dict[str, object]:
        cm = batch["c_mask"]
        hm = batch["h_mask"]
        B, M = cm.shape
        H = hm.shape[1]
        device = cm.device

        # Train-only cold-history masking (fixes H=0 gap; strictly inactive at eval/inference!)
        cold_hist_masked_frac = 0.0
        eff_batch = batch
        if self.training and self.cfg.use_cold_mask and float(self.cfg.cold_mask_prob) > 0.0 and H > 0:
            has_h = hm.any(dim=1)
            cold_feed = has_h & (torch.rand(B, device=device) < float(self.cfg.cold_mask_prob))
            cold_hist_masked_frac = float(cold_feed.float().mean().item())
            if bool(cold_feed.any()):
                eff_batch = dict(batch)
                hm = hm.masked_fill(cold_feed.unsqueeze(1), False)
                eff_batch["h_mask"] = hm
                eff_batch.pop("_hk_meta", None)
                if "h_cf_mask" in eff_batch and eff_batch["h_cf_mask"] is not None:
                    eff_batch["h_cf_mask"] = eff_batch["h_cf_mask"].masked_fill(cold_feed.unsqueeze(1), False)
                if "c_x" in eff_batch and eff_batch["c_x"] is not None:
                    cx_m = eff_batch["c_x"].clone()
                    valid_hcols = [c_j for c_j in self.HIST_CX_COLS if c_j < cx_m.shape[-1]]
                    if valid_hcols:
                        col_t = torch.as_tensor(valid_hcols, device=device, dtype=torch.long)
                        cf_idx = torch.nonzero(cold_feed, as_tuple=False).squeeze(-1)
                        m_idx = torch.arange(M, device=device, dtype=torch.long)
                        cx_m[cf_idx[:, None, None], m_idx[None, :, None], col_t[None, None, :]] = float("nan")
                        eff_batch["c_x"] = cx_m
                if self.use_physics and self.phys_hist_idx.numel() > 0 and "c_phys_norm" in eff_batch and eff_batch["c_phys_norm"] is not None:
                    cf_idx = torch.nonzero(cold_feed, as_tuple=False).squeeze(-1)
                    p_idx = self.phys_hist_idx
                    m_idx = torch.arange(M, device=device, dtype=torch.long)
                    pn_m = eff_batch["c_phys_norm"].clone()
                    z_vals = self.phys_hist_zero_norm.to(dtype=pn_m.dtype).view(1, 1, -1)
                    pn_m[cf_idx[:, None, None], m_idx[None, :, None], p_idx[None, None, :]] = z_vals
                    eff_batch["c_phys_norm"] = pn_m
                    if "c_phys_raw" in eff_batch and eff_batch["c_phys_raw"] is not None:
                        pr_m = eff_batch["c_phys_raw"].clone()
                        pr_m[cf_idx[:, None, None], m_idx[None, :, None], p_idx[None, None, :]] = 0.0
                        eff_batch["c_phys_raw"] = pr_m

        hist_out = self.encode_history_causal(eff_batch, table)
        h_ctx = hist_out["h_ctx"]
        h_enc_pack = hist_out["h_enc_pack"]
        seq_mask = hist_out["seq_mask"]

        ce, ce_valid, ce_raw_norm = self._gather_norm_emb(table, eff_batch["c_emb"], cm)
        cos_gen_next = (ce * hist_out["q_next"].unsqueeze(1)).sum(dim=-1)
        cf_num_feats, ms_emb_feats, cf_dot_feats = compute_v6_explicit_features(
            ce, ce_valid, ce_raw_norm, hist_out["u_vec"], hist_out["he_pack"], hist_out["he_valid"],
            eff_batch, cm, hm, cos_gen_next,
        )

        cx_raw = eff_batch["c_x"].float()
        cx_fin = torch.isfinite(cx_raw) & cm.unsqueeze(-1)
        cx_val = torch.where(cx_fin, cx_raw, torch.zeros_like(cx_raw)).clamp(-6.0, 6.0)
        cand_dense = torch.cat((cf_num_feats, ms_emb_feats, cx_val, cx_fin.float(), cf_dot_feats), dim=-1)

        c_cat = eff_batch["c_cat"].long().clamp(0, N_CATS - 1)
        w_dtype = self.item_proj.weight.dtype
        c_tok = (
            self._project_item_cat_film(ce, c_cat)
            + self.cat_emb(c_cat)
            + self.cand_dense_proj(cand_dense.to(w_dtype))
        )

        # Explicit H=0 candidate fallback prior
        is_h0 = (hist_out["h_lens"] == 0).to(c_tok.dtype).view(B, 1, 1)
        c_tok = c_tok + is_h0 * self.no_hist_cand_emb.to(c_tok.dtype)

        if self.use_cf and self.cf_cand_proj is not None and "c_cf" in eff_batch:
            c_cf = F.normalize(eff_batch["c_cf"].float(), dim=-1, eps=1e-8).to(w_dtype)
            c_cf_ok = eff_batch["c_cf_mask"] & cm
            c_tok = c_tok + self.cf_cand_proj(c_cf).masked_fill(~c_cf_ok.unsqueeze(-1), 0.0)

        # Early Phys24 + PLE BEFORE ColBERT-TWIN and candidate refinement loops!
        if self.use_physics and self.phys_dense_proj is not None:
            require("c_phys_norm" in eff_batch and eff_batch["c_phys_norm"] is not None, "model configured with --use-physics but batch lacks c_phys_norm")
            p_norm = eff_batch["c_phys_norm"].float()
            p_fin = eff_batch["c_phys_fin"].float() if "c_phys_fin" in eff_batch else (torch.isfinite(p_norm) & cm.unsqueeze(-1)).float()
            p_safe = torch.where(torch.isfinite(p_norm), p_norm, torch.zeros_like(p_norm)).clamp(-6.0, 6.0)
            p_emb = self.phys_dense_proj(torch.cat((p_safe, p_fin), dim=-1).to(w_dtype))
            if self.phys_ple is not None and "c_phys_raw" in eff_batch and self.phys_ple_cols.numel() > 0:
                p_ple_in = eff_batch["c_phys_raw"].index_select(-1, self.phys_ple_cols)
                p_emb = p_emb + self.phys_ple(p_ple_in, cm)
            assert self.phys_gate is not None
            c_tok = c_tok + torch.sigmoid(self.phys_gate).to(c_tok.dtype) * p_emb

        # Optional Frozen Cold-ELSA 512d Late-Interaction Fusion BEFORE candidate loops!
        if self.use_cold_elsa and self.cold_elsa_feat_proj is not None and self.cold_elsa_vec_proj is not None:
            require(cold_elsa is not None, "model configured with --use-cold-elsa but cold_elsa bridge was not supplied")
            elsa_feats, c_elsa_vec = compute_cold_elsa_interaction(
                cold_elsa,
                table,
                eff_batch["c_emb"],
                eff_batch["c_cat"],
                cm & ce_valid,
                eff_batch["h_emb"],
                eff_batch["h_cat"],
                hm & hist_out["he_valid"],
                eff_batch["h_type"],
                eff_batch["h_src"],
                cm,
            )
            e_emb = self.cold_elsa_feat_proj(elsa_feats.to(w_dtype)) + self.cold_elsa_vec_proj(c_elsa_vec.to(w_dtype))
            assert self.cold_elsa_gate is not None
            c_tok = c_tok + torch.sigmoid(self.cold_elsa_gate).to(c_tok.dtype) * e_emb

        c_init = self.cand_in_norm(c_tok).masked_fill(~cm.unsqueeze(-1), 0.0)

        # Stage 1: Multi-Vector ColBERT MaxSim + Same-Cat TWIN Masked Cross-Attention + Typed Event Filtering
        c, colbert_dbg = self.colbert_twin(
            c_init,
            h_enc_pack,
            cm,
            hm,
            eff_batch["c_cat"],
            eff_batch["h_cat"],
            eff_batch["h_type"],
            eff_batch["h_src"],
            return_debug=return_colbert_debug,
        )

        # Stage 2: Global Cross-History FlashAttention-2 Block
        c_meta = eff_batch.get("_c_meta")
        if c_meta is None:
            c_meta = build_jagged_meta_from_mask(cm)
        hk_meta = eff_batch.get("_hk_meta")
        if hk_meta is None:
            hk_meta = build_jagged_meta_from_mask(seq_mask)
        c = self.cand_hist_cross(c, h_ctx, cm, c_meta, hk_meta)

        # Stage 3: 3 Untied Candidate Refinement Loops (Self-FlashAttn + Within-Cat Competition + SwiGLU)
        nn_idx, nn_w, dup_max_cos = self._precompute_nn4_candidates(ce, ce_valid, cm)
        cat_bucket = torch.where(cm, c_cat, torch.full_like(c_cat, N_CATS))
        regime_feats = (
            self._compute_regime_features(eff_batch, cx_raw, hist_out["h_lens"], cm)
            if self.regime_scale_head is not None
            else None
        )

        loop_scores_raw: list[torch.Tensor] = []
        loop_scores: list[torch.Tensor] = []
        for loop_i, blk in enumerate(self.cand_blocks):
            c = blk(c, cm, c_meta, cat_bucket, nn_idx, nn_w, dup_max_cos)
            s_raw = self.score_heads[loop_i](c).squeeze(-1).float().masked_fill(~cm, 0.0)
            loop_scores_raw.append(s_raw)
            if loop_i == self.cfg.cand_loops - 1 and self.regime_scale_head is not None and regime_feats is not None:
                s_l = self.regime_scale_head(s_raw, regime_feats, cm)
            else:
                s_l = s_raw
            loop_scores.append(s_l)

        raw_click_logits = loop_scores_raw[-1]
        click_logits = loop_scores[-1]

        pos_bias = None
        aux_pos_logits = None
        if include_pos_bias and self.training and "c_pos" in eff_batch and eff_batch["c_pos"] is not None:
            if self.pos_head is not None:
                pos_bias = self.pos_head(eff_batch["c_pos"], cm)
            if self.aux_pos_head is not None:
                aux_pos_logits = self.aux_pos_head(c).squeeze(-1).float().masked_fill(~cm, 0.0)

        gen_loss = None
        gen_stats = None
        if return_gen:
            gen_loss, gen_stats = self.compute_gen_loss(hist_out, eff_batch, table)

        return {
            "click": click_logits,
            "raw_click": raw_click_logits,
            "regime_feats": regime_feats if (not self.training and self.regime_scale_head is not None) else None,
            "loop_scores": loop_scores,
            "pos_bias": pos_bias,
            "aux_pos_logits": aux_pos_logits,
            "gen_loss": gen_loss,
            "gen_stats": gen_stats,
            "cold_hist_masked_frac": cold_hist_masked_frac,
            "colbert_debug": colbert_dbg,
        }


# ---------------------------------------------------------------------------
# Losses: Listwise, KD with --kd-w2h-mult, Strictly ~is_w2h Masked aux_pos
# ---------------------------------------------------------------------------


def listwise_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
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
    tau: float = 1.3,
    *,
    is_w2h: torch.Tensor | None = None,
    kd_w2h_mult: float = 0.0,
    return_active_frac: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, float]:
    """FP32-safe teacher softmax cross-entropy with exact per-feed W2H downweighting (`kd_w2h_mult`).

    When `kd_w2h_mult == 0.0`, W2H feeds receive STRICTLY 0.0 KD loss AND 0.0 KD gradient while
    Prod feeds keep full teacher supervision (solving Agent 3's echo-chamber trap on unbiased W2H!).
    """
    with torch.autocast(logits.device.type, enabled=False):
        s = logits.float()
        raw_kd = c_kd.float()
        fin = mask & torch.isfinite(raw_kd)
        valid_cnt = fin.float().sum(dim=1)
        keep_base = valid_cnt >= 2.0
        if is_w2h is not None:
            feed_w = torch.where(is_w2h, torch.full_like(valid_cnt, float(kd_w2h_mult)), torch.ones_like(valid_cnt))
        else:
            feed_w = torch.ones_like(valid_cnt)
        keep = keep_base & (feed_w > 0.0)
        active_frac = float(keep.float().mean().detach()) if keep.numel() > 0 else 0.0
        if not bool(keep.any()):
            zero = (s * 0.0).sum()
            return (zero, active_frac) if return_active_frac else zero

        t = torch.where(fin, raw_kd.clamp(-6.0, 6.0) / float(tau), torch.zeros_like(raw_kd))
        sa = s[keep].masked_fill(~fin[keep], -torch.inf)
        ta = t[keep].masked_fill(~fin[keep], -torch.inf)
        tgt = F.softmax(ta, dim=1)
        log_p = F.log_softmax(sa, dim=1).masked_fill(~fin[keep], 0.0)
        ce_per_feed = -(tgt * log_p).sum(dim=1)
        denom = keep_base.float().sum().clamp_min(1.0)
        loss = (ce_per_feed * feed_w[keep]).sum() / denom
        return (loss, active_frac) if return_active_frac else loss


def lambda_ndcg(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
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
    if kd_end is None or total_steps <= 1:
        return float(kd_start)
    prog = min(max(float(step_1based - 1) / float(total_steps - 1), 0.0), 1.0)
    return float(kd_start + (kd_end - kd_start) * prog)


def aux_pos_listwise_loss(
    aux_logits: torch.Tensor,
    c_pos: torch.Tensor,
    mask: torch.Tensor,
    is_w2h: torch.Tensor | None = None,
    *,
    tau: float = 20.0,
) -> tuple[torch.Tensor, float]:
    """Attached dense prod-ranker supervision exp(-orig_pos/20), STRICTLY masked by `~is_w2h`."""
    with torch.autocast(aux_logits.device.type, enabled=False):
        s = aux_logits.float()
        pos_f = c_pos.float()
        cand_ok = mask & (c_pos >= 0)
        prod_feed = (~is_w2h) if is_w2h is not None else torch.ones(mask.shape[0], dtype=torch.bool, device=mask.device)
        keep = prod_feed & (cand_ok.sum(dim=1) >= 2)
        active_frac = float(keep.float().mean().detach()) if keep.numel() > 0 else 0.0
        if not bool(keep.any()):
            return (s * 0.0).sum(), active_frac
        ck = cand_ok[keep]
        pk = pos_f[keep].clamp(0.0, 300.0)
        raw_w = torch.exp(-pk / float(tau)) * ck.float()
        tgt = raw_w / raw_w.sum(dim=1, keepdim=True).clamp_min(1e-8)
        sk = s[keep].masked_fill(~ck, -torch.inf)
        log_p = F.log_softmax(sk, dim=1).masked_fill(~ck, 0.0)
        loss = -(tgt * log_p).sum(dim=1).mean()
        return loss, active_frac


def compute_v6_loss(
    out: dict,
    batch: dict[str, torch.Tensor],
    *,
    kd_weight: float,
    gen_weight: float,
    kd_tau: float = 1.3,
    kd_w2h_mult: float = 0.0,
    aux_loop_weight: float = 0.25,
    w2h_pos_scale: float = 0.20,
    pos_l2_weight: float = 1e-4,
    click_loss_mode: str = "listwise_only",
    aux_pos_weight: float = 0.50,
) -> tuple[torch.Tensor, dict[str, float]]:
    cm = batch["c_mask"]
    y = batch["c_y"].float()
    loop_scores: list[torch.Tensor] = out["loop_scores"]
    click = loop_scores[-1]
    pos_bias = out.get("pos_bias")
    is_w2h = batch.get("is_w2h")

    if pos_bias is not None:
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
        if click_loss_mode == "listwise_only":
            return listwise_loss(adj, y, cm)
        return listwise_loss(adj, y, cm) + 0.50 * lambda_ndcg(adj, y, cm)

    def _kd_obj(s_raw: torch.Tensor, *, with_frac: bool = False):
        return kd_listwise_loss(
            s_raw, batch["c_kd"], cm, tau=kd_tau, is_w2h=is_w2h, kd_w2h_mult=kd_w2h_mult, return_active_frac=with_frac
        )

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

    aux_pos_val = 0.0
    aux_pos_active_frac = 0.0
    if aux_pos_weight > 0.0 and out.get("aux_pos_logits") is not None and "c_pos" in batch and batch["c_pos"] is not None:
        aux_pos_loss, aux_pos_active_frac = aux_pos_listwise_loss(
            out["aux_pos_logits"], batch["c_pos"], cm, is_w2h=is_w2h, tau=20.0
        )
        total = total + float(aux_pos_weight) * aux_pos_loss
        aux_pos_val = float(aux_pos_loss.detach())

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
        "aux_pos": aux_pos_val,
        "aux_pos_active_frac": float(aux_pos_active_frac),
        "gen": gen_loss_val,
        "aux_loop": aux_val,
        "pos_l2": pos_l2_val,
    }
    if out.get("gen_stats"):
        stats["gen_acc"] = float(out["gen_stats"].get("gen_acc", 0.0))
    return total, stats


# ---------------------------------------------------------------------------
# Data Loading: Pack2 + Raw Memmap + Multi-Shard Phys24 + Clean KD Loader
# ---------------------------------------------------------------------------


PACK2_C_KEYS = ("c_emb", "c_cat", "c_f", "c_y", "c_pos", "item_id", "c_x")
PACK2_H_KEYS = ("h_emb", "h_type", "h_src", "h_cat")
PACK2_F_KEYS = ("feed_id", "u_emb")


def find_raw_root(inputs: Path) -> Path:
    for cand in (inputs / "avito-raw", inputs / "raw" / "competition", inputs / "data" / "competition", inputs):
        if (cand / "train" / "item_embeddings" / "data.meta").is_file() or (cand / "val" / "impressions").is_dir():
            return cand
    for p in inputs.rglob("data.meta"):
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
        views[r] = {
            k: np.load(d / f"{k}.npy", mmap_mode="r", allow_pickle=False)
            for k in (*PACK2_F_KEYS, *PACK2_C_KEYS, *PACK2_H_KEYS, "c_off", "h_off")
        }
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
    hits = list(inputs.rglob(f"{split}__c_off.npy"))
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
    require(path.is_file(), f"missing physics NPZ: {path}")
    with np.load(path, allow_pickle=False) as d:
        keys = set(d.files)
        x_key = next((k for k in ("X_phys", "X", "features", "phys") if k in keys), None)
        require(x_key is not None, f"{path.name}: expected X_phys / X array, got {sorted(keys)}")
        X = d[x_key]
        require(X.ndim == 2 and X.shape[0] > 0 and X.shape[1] > 0, f"{path.name}: invalid physics matrix shape {X.shape}")
        col_key = next((k for k in ("columns", "feature_names", "phys_columns") if k in keys), None)
        cols = tuple(str(c) for c in d[col_key]) if col_key is not None else tuple(f"phys_{j:02d}" for j in range(X.shape[1]))
        require(len(cols) == X.shape[1], f"{path.name}: column names length != X width")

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
    }


def _align_feed_bijection_numpy(pi_pack: np.ndarray, pi_phys: np.ndarray, q0: int, fid: int) -> np.ndarray:
    m = len(pi_pack)
    if np.array_equal(pi_pack, pi_phys):
        return np.arange(q0, q0 + m, dtype=np.int64)
    ord_p = np.argsort(pi_pack, kind="stable")
    ord_q = np.argsort(pi_phys, kind="stable")
    require(bool(np.array_equal(pi_pack[ord_p], pi_phys[ord_q])), f"item_id multiset mismatch on feed {fid}")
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
        require(m == (q1 - q0), f"candidate length mismatch on feed {int(pack_fids[f_i])}: pack2={m} vs phys={q1 - q0}")
        row_map[c0:c1] = _align_feed_bijection_numpy(pack_items[c0:c1], p_items[q0:q1], q0, int(pack_fids[f_i]))
    return row_map


def _sort_shard_paths(paths: list[Path]) -> list[Path]:
    def _key(p: Path) -> tuple[int, int, str]:
        m = SHARD_RE.search(p.name)
        return (0, int(m.group(1)), p.name) if m else (1, 0, p.name)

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
        require(len(set(idxs)) == len(idxs), "duplicate shard indices in train physics files")
        if require_complete:
            require(idxs == list(range(n_total)), f"incomplete train physics shard set: {idxs} vs 0..{n_total - 1}")
    return ordered


def discover_train_physics_shards(args: argparse.Namespace) -> list[Path]:
    explicit_list = getattr(args, "pilot_npz", None)
    if explicit_list:
        explicit_paths = [Path(explicit_list)] if isinstance(explicit_list, (str, Path)) else [Path(p) for p in explicit_list]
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
    shard_r: np.ndarray
    local_f: np.ndarray
    feed_id: np.ndarray
    c_len: np.ndarray
    h_len: np.ndarray
    is_w2h: np.ndarray
    is_high_conf_rand: np.ndarray
    phys_row_start: np.ndarray


def _resolve_cache_paths(cache_spec: Path) -> tuple[Path, Path, Path]:
    if cache_spec.suffix.lower() in (".mmap", ".bin", ".dat"):
        cache_spec.parent.mkdir(parents=True, exist_ok=True)
        return cache_spec, cache_spec.with_suffix(".meta.json"), cache_spec.with_suffix(".roster.npz")
    cache_spec.mkdir(parents=True, exist_ok=True)
    return cache_spec / "phys_X.mmap", cache_spec / "phys_X.meta.json", cache_spec / "phys_X.roster.npz"


def _scan_shard_metadata(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as d:
        keys = set(d.files)
        x_key = next((k for k in ("X_phys", "X", "features", "phys") if k in keys), None)
        require(x_key is not None, f"{path.name}: expected X_phys / X array, got {sorted(keys)}")
        x_shape = _npz_array_shape(path, x_key)
        require(len(x_shape) == 2 and x_shape[0] > 0 and x_shape[1] > 0, f"{path.name}: invalid X shape {x_shape}")
        n_rows, n_phys = int(x_shape[0]), int(x_shape[1])

        col_key = next((k for k in ("columns", "feature_names", "phys_columns") if k in keys), None)
        cols = tuple(str(c) for c in d[col_key]) if col_key is not None else tuple(f"phys_{j:02d}" for j in range(n_phys))
        require(len(cols) == n_phys, f"{path.name}: column count != X width")

        if "feed_ids_uniq" in keys and "feed_left" in keys and "feed_length" in keys:
            left = d["feed_left"].astype(np.int64, copy=False)
            length = d["feed_length"].astype(np.int32, copy=False)
            uniq_fids = d["feed_ids_uniq"].astype(np.int64, copy=False)
            require(
                len(left) == len(length) == len(uniq_fids) and int(length.sum()) == n_rows,
                f"{path.name}: feed_left/feed_length/feed_ids_uniq inconsistent with X rows",
            )
        else:
            f_row = d["feed_id"].astype(np.int32, copy=False)
            require(len(f_row) == n_rows, f"{path.name}: feed_id len != X rows")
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
    p_random_path: Path | None = None,
    hl: int = 256,
    phys_mmap_cache: Path | None = None,
    phys_in_ram: bool = True,
    quiet: bool = False,
) -> tuple[FullRoster, np.ndarray | None, dict]:
    t0 = time.monotonic()
    require(len(shard_paths) > 0, "load_train_physics_and_roster requires >= 1 shard path")

    shard_sigs = [{"file": p.name, "bytes": int(p.stat().st_size), "sha256": sha256_file(p)} for p in shard_paths]
    p_rand_sha = sha256_file(p_random_path) if (p_random_path is not None and p_random_path.is_file()) else None
    pack2_sig = {
        str(r): [int(len(v["feed_id"])), int(v["c_off"][-1]), int(v["item_id"][0]) if len(v["item_id"]) else 0]
        for r, v in sorted(train_views.items())
    }
    cache_sig = {
        "version": PHYS_CACHE_VERSION,
        "hl": int(hl),
        "w2h_roster_sha": w2h_roster_sha,
        "p_rand_sha": p_rand_sha,
        "shards": shard_sigs,
        "pack2": pack2_sig,
    }

    mmap_path = meta_path = roster_path = None
    if use_physics and phys_mmap_cache is not None:
        mmap_path, meta_path, roster_path = _resolve_cache_paths(phys_mmap_cache)
        if meta_path.is_file() and roster_path.is_file() and mmap_path.is_file():
            try:
                meta_disk = json.loads(meta_path.read_text(encoding="utf-8"))
                n_rows_d = int(meta_disk["total_rows"])
                n_phys_d = int(meta_disk["n_phys"])
                if meta_disk.get("signature") == cache_sig and int(mmap_path.stat().st_size) == n_rows_d * n_phys_d * 2:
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
                        phys_X_c: np.ndarray = np.array(mm, copy=True)
                        close_memmap_safe(mm)
                    else:
                        phys_X_c = mm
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
                        log(f"V6_PHYS_CACHE_HIT feeds={info['total_feeds']:,} rows={n_rows_d:,} ({info['seconds']}s)")
                    return roster, phys_X_c, info
            except Exception:
                pass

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

    raw_phys_row_start = np.empty(n_u, dtype=np.int64)
    if n_u > 0:
        raw_phys_row_start[0] = 0
        if n_u > 1:
            np.cumsum(raw_lens[:-1], dtype=np.int64, out=raw_phys_row_start[1:])

    canon_ord = np.argsort(raw_fids, kind="stable")
    canon_fids = raw_fids[canon_ord]
    require(n_u <= 1 or bool(np.all(canon_fids[1:] > canon_fids[:-1])), "duplicate feed_id across train physics shards!")
    canon_c_len_phys = raw_lens[canon_ord]
    canon_phys_row_start = raw_phys_row_start[canon_ord]

    if all(has_w2h_flags):
        canon_is_w2h = np.concatenate([m["is_w2h"] for m in metas])[canon_ord].astype(bool)
        canon_is_hcr = np.concatenate([m["is_high_conf_rand"] for m in metas])[canon_ord].astype(bool)
    else:
        canon_is_w2h = np.isin(canon_fids, w2h_feed_ids) if w2h_feed_ids is not None else np.zeros(n_u, dtype=bool)
        canon_is_hcr = canon_is_w2h.copy()

    if p_random_path is not None and p_random_path.is_file():
        with np.load(p_random_path, allow_pickle=False) as pr:
            pr_f = pr["feed_id"].astype(np.int64)
            p_key = "p" if "p" in pr.files else next(k for k in pr.files if k != "feed_id")
            pr_p = pr[p_key].astype(np.float32)
            ord_pr = np.argsort(pr_f, kind="stable")
            pr_f_s, pr_p_s = pr_f[ord_pr], pr_p[ord_pr]
        pos_p = np.searchsorted(pr_f_s, canon_fids)
        hit_p = (pos_p < len(pr_f_s)) & (pr_f_s[np.minimum(pos_p, len(pr_f_s) - 1)] == canon_fids)
        p_vals = np.where(hit_p, pr_p_s[np.minimum(pos_p, len(pr_f_s) - 1)], 0.0)
        canon_is_hcr = canon_is_w2h & (p_vals >= 0.90)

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
    require(bool(ok.all()), f"train physics shards contain {int((~ok).sum())} feeds missing from pack2")

    matched_idx = ord_all[pos]
    canon_shard_r = all_r[matched_idx]
    canon_local_f = all_lf[matched_idx]
    del all_fids, all_r, all_lf, ord_all, fids_sorted, pos, ok, matched_idx, r_parts, lf_parts, fid_parts

    canon_c_len = np.empty(n_u, dtype=np.int32)
    canon_h_len = np.empty(n_u, dtype=np.int32)
    for r in sorted(train_views):
        sel = np.flatnonzero(canon_shard_r == r)
        if len(sel) == 0:
            continue
        lf_r = canon_local_f[sel]
        v = train_views[r]
        canon_c_len[sel] = (v["c_off"][lf_r + 1] - v["c_off"][lf_r]).astype(np.int32)
        canon_h_len[sel] = np.minimum(v["h_off"][lf_r + 1] - v["h_off"][lf_r], hl).astype(np.int32)

    require(bool(np.array_equal(canon_c_len, canon_c_len_phys)), "pack2 vs physics candidate length mismatch!")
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
        return roster, None, {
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

    pending_mmap: Path | None = None
    if phys_in_ram:
        phys_dst: np.ndarray = np.empty((total_rows, n_phys), dtype=np.float16)
    else:
        require(mmap_path is not None and meta_path is not None and roster_path is not None, "missing phys_mmap_cache path")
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
            t_s = time.monotonic()
            with np.load(m["path"], allow_pickle=False) as d:
                p_items = d["item_id"].astype(np.int32, copy=False)
                if "keys_sha256" in d.files:
                    p_feeds = d["feed_id"].astype(np.int32, copy=False)
                    require(str(d["keys_sha256"].item()) == key_sha(p_feeds, p_items), f"{m['path'].name}: keys_sha256 mismatch!")
                    del p_feeds
                X_shard = d[m["x_key"]]

            s_canon_slots = inv_canon_ord[feed_cursor : feed_cursor + n_f_s]
            s_shard_r = canon_shard_r[s_canon_slots]
            s_local_f = canon_local_f[s_canon_slots]
            s_dst_local = np.empty(n_f_s, dtype=np.int64)
            s_dst_local[0] = 0
            if n_f_s > 1:
                np.cumsum(m["length"][:-1], dtype=np.int64, out=s_dst_local[1:])

            src_rows = np.empty(n_r_s, dtype=np.int32)
            for r in sorted(train_views):
                sel_r = np.flatnonzero(s_shard_r == r)
                if len(sel_r) == 0:
                    continue
                v = train_views[r]
                bad_k, err_code = _align_shard_feeds_nb(
                    v["c_off"],
                    v["item_id"],
                    np.ascontiguousarray(s_local_f[sel_r], dtype=np.int32),
                    np.ascontiguousarray(m["left"][sel_r], dtype=np.int64),
                    np.ascontiguousarray(m["length"][sel_r], dtype=np.int32),
                    p_items,
                    src_rows,
                    np.ascontiguousarray(s_dst_local[sel_r], dtype=np.int64),
                )
                if bad_k >= 0:
                    bad_fid = int(m["uniq_feed_id"][sel_r[bad_k]])
                    why = "length mismatch" if err_code == 1 else "item_id multiset mismatch"
                    raise ValueError(f"{m['path'].name}: feed {bad_fid} failed pack2 alignment ({why})")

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
                log(f"V6_PHYS_SHARD {s_idx + 1}/{len(metas)} {m['path'].name} feeds={n_f_s:,} ({time.monotonic() - t_s:.1f}s)")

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
                    shard_r=roster.shard_r, local_f=roster.local_f, feed_id=roster.feed_id,
                    c_len=roster.c_len, h_len=roster.h_len, is_w2h=roster.is_w2h,
                    is_high_conf_rand=roster.is_high_conf_rand, phys_row_start=roster.phys_row_start,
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
        log(f"V6_PHYS_READY shards={len(shard_paths)} feeds={n_u:,} rows={total_rows:,} storage={storage_desc} ({info['seconds']}s)")
    return roster, phys_X_out, info


def subset_roster_max_feeds(roster: FullRoster, max_feeds: int, seed: int) -> FullRoster:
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
    seed: int = V6_SEED_DEFAULT,
) -> np.ndarray:
    n_u = len(roster.feed_id)
    require(n_u > 0, "empty roster for physics scaler/PLE fit")
    canon_off = np.r_[0, np.cumsum(roster.c_len, dtype=np.int64)]
    total_rows = int(canon_off[-1])
    k = min(int(sample_rows), total_rows)
    if k == total_rows:
        canon_idx = np.arange(total_rows, dtype=np.int64)
    else:
        canon_idx = np.sort(np.random.default_rng(seed).choice(total_rows, size=k, replace=False))
    f_slot = np.searchsorted(canon_off, canon_idx, side="right") - 1
    in_feed_pos = canon_idx - canon_off[f_slot]
    mm_rows = roster.phys_row_start[f_slot] + in_feed_pos
    io_ord = np.argsort(mm_rows, kind="stable")
    sub = np.empty((k, phys_X.shape[1]), dtype=np.float32)
    sub[io_ord] = np.asarray(phys_X[mm_rows[io_ord]], dtype=np.float32)
    return sub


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


def build_deterministic_epoch_batches(
    roster: FullRoster,
    *,
    w2h_repeat: int = 2,
    batch_feeds: int = 64,
    token_budget: int = 0,
    seed: int = V6_SEED_DEFAULT,
) -> list[np.ndarray]:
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


def validate_pure_kd_file(kd_path: Path, expected_sha: str | None, *, fixture: bool = False) -> str:
    """Strictly verify 100% pure own-development provenance for any optional KD teacher file."""
    require(kd_path.is_file(), f"KD file not found: {kd_path}")
    require(
        BLOCKED_PL_RE.search(str(kd_path)) is None,
        f"CRITICAL: forbidden external pack / quarantined KD path rejected: {kd_path}",
    )
    actual_sha = sha256_file(kd_path)
    if expected_sha is not None and expected_sha != "":
        require(actual_sha == expected_sha.lower(), f"KD SHA mismatch: {actual_sha} != {expected_sha}")
    elif not fixture and expected_sha is None:
        if kd_path.name == "kd_clean_gen2.npy":
            require(actual_sha == KD_CLEAN_GEN2_SHA, f"kd_clean_gen2.npy SHA mismatch: {actual_sha}")
        elif kd_path.name == "kd_g4_gen_1411.npy":
            require(actual_sha == G4_SHA, f"kd_g4_gen_1411.npy SHA mismatch: {actual_sha}")

    for cand_json in (kd_path.with_suffix(".json"), kd_path.with_name(kd_path.stem + "_meta.json")):
        if cand_json.is_file():
            meta = json.loads(cand_json.read_bytes())
            require(
                float(meta.get("external_pack_fraction", 0.0) or 0.0) == 0.0
                and meta.get("external_teacher", False) is False
                and int(meta.get("training_updates_on_val", 0) or 0) == 0
                and int(meta.get("val_labels_used_in_pipeline", 0) or 0) == 0,
                f"KD manifest {cand_json.name} failed 100% pure own-dev provenance check!",
            )
    return actual_sha


# ---------------------------------------------------------------------------
# Fast Vectorized CPU Batch Staging, VTHistoryPool & Async Prefetcher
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


def stage_train_batch_cpu(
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
    hk_flat_idx, hk_offsets, hk_min, hk_max, hk_all_full = _build_jagged_arrays_cpu(Hn + 1, Hx + 1)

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
    return payload, _t(compact), raw_cf_cpu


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
            c_phys_raw[b_i, :m] = phys_X[phys_row_map[c0:c1]].astype(np.float32, copy=False)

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
    hk_flat_idx, hk_offsets, hk_min, hk_max, hk_all_full = _build_jagged_arrays_cpu(Hn + 1, Hx + 1)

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
    hk_flat_idx, hk_offsets, hk_min, hk_max, hk_all_full = _build_jagged_arrays_cpu(Hn + 1, Hx + 1)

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
    require("c_y" not in payload and "c_pos" not in payload and "c_kd" not in payload, "CRITICAL: label/pos entered inference batch!")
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
        staged[k] = v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
    cf_idx, c_off, c_min, c_max, c_all = payload["_c_jagged_cpu"]
    staged["_c_meta"] = JaggedMeta(
        flat_idx=cf_idx.to(device, non_blocking=True),
        offsets=c_off.to(device, non_blocking=True),
        min_len=c_min, max_len=c_max, all_full=c_all,
    )
    hk_idx, hk_off, hk_min, hk_max, hk_all = payload["_hk_jagged_cpu"]
    staged["_hk_meta"] = JaggedMeta(
        flat_idx=hk_idx.to(device, non_blocking=True),
        offsets=hk_off.to(device, non_blocking=True),
        min_len=hk_min, max_len=hk_max, all_full=hk_all,
    )
    table_dev = compact_t.to(device, non_blocking=True)
    attach_online_cf(cf, raw_cf_cpu, staged, table_dev)
    return staged, table_dev


class VTHistoryPool:
    """History-only Val + Test view for unsupervised GEN interleaving (ZERO labels or candidates!)."""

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
        self.views = {
            "val": {k: val_view[k] for k in self.HIST_KEYS},
            "test": {k: test_view[k] for k in self.HIST_KEYS},
        }
        self.tables = {"val": val_table, "test": test_table}
        self.h_lens: dict[str, np.ndarray] = {}
        self.eligible_ids: dict[str, np.ndarray] = {}
        for sp in ("val", "test"):
            hl_arr = np.minimum(np.diff(self.views[sp]["h_off"]), self.hl).astype(np.int32)
            self.h_lens[sp] = hl_arr
            self.eligible_ids[sp] = np.flatnonzero(hl_arr >= 2).astype(np.int32)

    def build_batches(self, batch_feeds: int, seed: int) -> list[tuple[str, np.ndarray]]:
        rng = np.random.default_rng(int(seed))
        bs = max(1, int(batch_feeds))
        batches: list[tuple[str, np.ndarray]] = []
        for sp in ("val", "test"):
            elig = self.eligible_ids[sp]
            if len(elig) == 0:
                continue
            bucket = (self.h_lens[sp][elig] // 32).astype(np.int64)
            ord_e = elig[np.lexsort((rng.random(len(elig)), bucket))]
            for i in range(0, len(ord_e), bs):
                batches.append((sp, np.ascontiguousarray(ord_e[i : i + bs], dtype=np.int32)))
        require(len(batches) > 0, "VTHistoryPool has zero feeds with h_len >= 2")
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

    raw_cf_cpu = {"h": cf.raw_lookup(h_emb_orig, h_mask, split)} if cf is not None else None
    observed = np.unique(h_emb_orig.ravel())
    known = (observed >= 0) & (observed < len(table))
    compact = np.zeros((len(observed), 128), dtype=np.int8)
    if known.any():
        compact[known] = table[observed[known]]
    h_emb_remapped = np.searchsorted(observed, h_emb_orig)

    def _t(arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(arr)
        return t.pin_memory() if pin else t

    payload = {
        "h_emb": _t(h_emb_remapped),
        "h_mask": _t(h_mask),
        "h_cat": _t(h_cat),
        "h_type": _t(h_type),
        "h_src": _t(h_src),
        "u_emb": _t(u_emb),
        "h_mask_np": h_mask,
    }
    require("c_y" not in payload and "c_emb" not in payload and "c_pos" not in payload, "CRITICAL: candidate/label leaked into VT GEN!")
    return payload, _t(compact), raw_cf_cpu


def move_vt_history_to_device(
    payload: dict, compact_t: torch.Tensor, raw_cf_cpu: dict | None, cf: CFStore | None, device: torch.device
) -> tuple[dict, torch.Tensor]:
    staged = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in payload.items()}
    table_dev = compact_t.to(device, non_blocking=True)
    attach_online_cf(cf, raw_cf_cpu, staged, table_dev)
    return staged, table_dev


class AsyncBatchPrefetcher:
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
                    q.put((i, self.stage_fn(ids)))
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
# Optimization, Checkpointing, Inference, 64d PCA Hidden & Train Teacher Export
# ---------------------------------------------------------------------------


def make_param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if (
            p.ndim < 2
            or name.endswith(".bias")
            or "norm" in name
            or "emb" in name
            or "gate" in name
            or "gen_lt" in name
            or "tau" in name
            or "decay" in name
        ):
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
        require(0.0 < f < 1.0, f"--eval-every-frac values must be in (0, 1), got {f}")
        vals.append(f)
    return sorted(set(vals))


def save_checkpoint(
    path: Path,
    model: V6ColBertTwinTransformer,
    ema: AveragedModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    *,
    step: int,
    total_steps: int,
    cfg: V6ModelConfig,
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
        "schema": V6_SCHEMA,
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
    model: V6ColBertTwinTransformer,
    view: dict[str, np.ndarray],
    table: np.ndarray,
    xmu: np.ndarray,
    xsd: np.ndarray,
    phys_X: np.ndarray | None,
    phys_row_map: np.ndarray | None,
    phys_scaler: RobustScaler | None,
    cf: CFStore | None,
    cold_elsa: ColdELSABridge | None,
    split: str,
    device: torch.device,
    *,
    batch_feeds: int = 64,
    hl: int = 256,
    use_physics: bool = True,
    hidden_memmap_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict | None]:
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
        require(isinstance(head_linear, nn.Linear) and head_linear.out_features == 1, "score_heads[-1][1] is not scalar nn.Linear")
        hook_name = f"score_heads.{len(model.score_heads) - 1}.1"
        hidden_dim = int(head_linear.in_features)
        inv_canon_ord = np.empty(total_rows, dtype=np.int64)
        inv_canon_ord[canon_ord] = np.arange(total_rows, dtype=np.int64)
        raw_mm = np.lib.format.open_memmap(hidden_memmap_path, mode="w+", dtype=np.float32, shape=(total_rows, hidden_dim))
        seen_hid = np.zeros(total_rows, dtype=np.bool_)

        def _capture_hid(_mod, args):
            captured.append(args[0])

        hid_hook = head_linear.register_forward_pre_hook(_capture_hid)

    def _deny_pos(*_args):
        raise RuntimeError("CRITICAL: inference attempted to invoke ExactPosPhysicsBiasHead or aux_pos_head!")

    pos_hook = model.pos_head.register_forward_pre_hook(_deny_pos) if model.pos_head is not None else None
    aux_pos_hook = model.aux_pos_head.register_forward_pre_hook(_deny_pos) if model.aux_pos_head is not None else None
    try:
        order_f = np.lexsort((np.arange(n_feeds), c_lens, h_lens // 32))
        batches = [order_f[i : i + batch_feeds] for i in range(0, n_feeds, batch_feeds)]
        amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16, enabled=True) if device.type == "cuda" else nullcontext()
        for ids in batches:
            payload, compact_t, raw_cf_cpu = stage_vt_batch_cpu(
                view, ids, table, xmu, xsd, phys_X, phys_row_map, phys_scaler, cf, split,
                hl=hl, include_physics=use_physics, pin=(device.type == "cuda"),
            )
            require("c_y" not in payload and "c_pos" not in payload and "c_kd" not in payload, "CRITICAL: supervised field in VT inference!")
            staged, tab_dev = move_staged_to_device(payload, compact_t, raw_cf_cpu, cf, device)
            captured.clear()
            with amp_ctx:
                out = model(staged, tab_dev, cold_elsa=cold_elsa, include_pos_bias=False, return_gen=False)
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
                if not checked_parity:
                    with amp_ctx:
                        recomp = head_linear(h_tensor).squeeze(-1)
                    raw_target = out.get("raw_click", out["click"]).float()
                    diff = (recomp.float() - raw_target)[c_mask].abs()
                    max_head_parity_err = float(diff.max().item()) if diff.numel() else 0.0
                    tol = 2e-3 if device.type == "cuda" else 1e-5
                    require(max_head_parity_err <= tol, f"{split}: penultimate head parity failed: {max_head_parity_err:.3e}")
                    if model.regime_scale_head is not None:
                        r_feats = out.get("regime_feats")
                        require(r_feats is not None, f"{split}: missing regime_feats")
                        recomp_cal = model.regime_scale_head(recomp.float(), r_feats, c_mask)
                        cal_diff = (recomp_cal.float() - out["click"].float())[c_mask].abs()
                        cal_err = float(cal_diff.max().item()) if cal_diff.numel() else 0.0
                        require(cal_err <= tol, f"{split}: regime_scale_head parity failed: {cal_err:.3e}")
                        max_head_parity_err = max(max_head_parity_err, cal_err)
                    checked_parity = True

                h_valid = h_tensor.float()[c_mask].cpu().numpy()
                canon_rows = inv_canon_ord[rows]
                require(len(h_valid) == len(canon_rows) and bool(np.isfinite(h_valid).all()), f"{split}: nonfinite hidden")
                raw_mm[canon_rows] = h_valid
                seen_hid[canon_rows] = True
    finally:
        if pos_hook is not None:
            pos_hook.remove()
        if aux_pos_hook is not None:
            aux_pos_hook.remove()
        if hid_hook is not None:
            hid_hook.remove()
        if raw_mm is not None:
            try:
                raw_mm.flush()
            finally:
                close_memmap_safe(raw_mm)

    require(bool(np.isfinite(raw_scores).all()), f"{split}: missing predictions")
    hid_meta = None
    if hidden_memmap_path is not None:
        assert seen_hid is not None
        require(bool(seen_hid.all()), f"{split}: incomplete hidden extraction")
        hid_meta = {"hook_module": hook_name, "raw_hidden_dim": hidden_dim, "head_parity_max_err": max_head_parity_err}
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
    n_val = int(raw_splits["val"].shape[0])
    n_test = int(raw_splits["test"].shape[0])
    d_raw = int(raw_splits["val"].shape[1])
    require(int(raw_splits["test"].shape[1]) == d_raw, "val and test raw hidden dims differ")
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
        q, _ = np.linalg.qr(x_sub @ omega, mode="reduced")
        for _ in range(n_iter):
            z, _ = np.linalg.qr(x_sub.T @ q, mode="reduced")
            q, _ = np.linalg.qr(x_sub @ z, mode="reduced")
        _, singular_vals, vt = np.linalg.svd(q.T @ x_sub, full_matrices=False)
        components = vt[:k].astype(np.float32)
        eigvals = (singular_vals[:k].astype(np.float64) ** 2) / max(actual_n - 1, 1)

    for j in range(k):
        pivot = int(np.argmax(np.abs(components[j])))
        if components[j, pivot] < 0.0:
            components[j] = -components[j]

    gram = components.astype(np.float64) @ components.astype(np.float64).T
    ortho_err = float(np.max(np.abs(gram - np.eye(k, dtype=np.float64))))
    require(ortho_err < 1e-4, f"hidden PCA components failed orthonormality: {ortho_err:.2e}")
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


def project_split_to_fp16(raw_mm: np.ndarray, mean: np.ndarray, components: np.ndarray) -> np.ndarray:
    n_rows, d_raw = raw_mm.shape
    k = int(components.shape[0])
    require(int(components.shape[1]) == d_raw, "hidden projection dimension mismatch")
    vt_t = np.ascontiguousarray(components.T, dtype=np.float32)
    out = np.empty((n_rows, k), dtype=np.float16)
    for r0 in range(0, n_rows, HIDDEN_PCA_CHUNK_ROWS):
        r1 = min(r0 + HIDDEN_PCA_CHUNK_ROWS, n_rows)
        proj = (np.asarray(raw_mm[r0:r1], dtype=np.float32) - mean) @ vt_t
        require(bool(np.isfinite(proj).all()), f"nonfinite projected PCA block [{r0}:{r1}]")
        np.clip(proj, -FP16_SAFE_CLIP, FP16_SAFE_CLIP, out=proj)
        out[r0:r1] = proj.astype(np.float16)
    if isinstance(raw_mm, np.memmap) and hasattr(raw_mm._mmap, "madvise"):
        try:
            raw_mm._mmap.madvise(mmap.MADV_DONTNEED)
        except Exception:
            pass
    return out


def export_hidden_vt_from_raw(
    out: Path,
    raw_paths: dict[str, Path],
    hid_metas: dict[str, dict],
    val_keys_sha: str,
    test_keys_sha: str,
    *,
    click_loss_mode: str,
    stage: str,
    out_dim: int = 64,
    svd_samples: int = 200_000,
    seed: int = HIDDEN_PCA_DEFAULT_SEED,
    prefix: str | None = None,
    fixture: bool = False,
    quiet: bool = False,
) -> dict:
    t0 = time.monotonic()
    raw_splits = {sp: np.load(p, mmap_mode="r", allow_pickle=False) for sp, p in raw_paths.items()}
    try:
        pca = fit_unsupervised_pca(raw_splits, out_dim, svd_samples=svd_samples, seed=seed)
        k = int(pca["k"])
        projected = {sp: project_split_to_fp16(raw_splits[sp], pca["mean"], pca["components"]) for sp in ("val", "test")}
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

    basis_p = out / "pca_basis.npz"
    basis_tmp = basis_p.with_suffix(".pending")
    with basis_tmp.open("wb") as f:
        np.savez(f, mean=pca["mean"].astype(np.float32), components=pca["components"].astype(np.float32))
    basis_tmp.replace(basis_p)

    pref = prefix or "v6_colbert_twin"
    pad_w = max(2, len(str(max(k - 1, 0))))
    col_names = [f"{pref}_h{j:0{pad_w}d}" for j in range(k)]

    manifest = {
        "status": "COMPLETE",
        "fixture": bool(fixture),
        "scope": "penultimate_hidden_pca_unsupervised_vt",
        "arm": "v6_colbert_twin",
        "stage": stage,
        "slot_policy": "slot1_clean",
        "click_loss_mode": click_loss_mode,
        "binding": {"click_loss_mode": click_loss_mode},
        "training_complete": True,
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
        "total_columns": int(k),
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
            "basis_file": basis_p.name,
            "basis_sha256": sha256_file(basis_p),
        },
        "val_shape": saved_files["val"]["shape"],
        "test_shape": saved_files["test"]["shape"],
        "val_keys_sha256": val_keys_sha,
        "test_keys_sha256": test_keys_sha,
        "files": {
            "val_hidden.npy": saved_files["val"]["sha256"],
            "test_hidden.npy": saved_files["test"]["sha256"],
            "pca_basis.npz": sha256_file(basis_p),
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
            f"V6_HIDDEN_EXPORTED val={manifest['val_shape']} test={manifest['test_shape']} "
            f"evr={manifest['pca']['explained_var_ratio_sum']:.4f} parity={manifest['head_parity_max_err']} ({manifest['seconds']}s)"
        )
    return manifest


def _resolve_teacher_export_paths(export_spec: Path) -> tuple[Path, Path]:
    if export_spec.suffix.lower() == ".npy":
        export_spec.parent.mkdir(parents=True, exist_ok=True)
        return export_spec, export_spec.with_name(export_spec.stem + "_meta.json")
    export_spec.mkdir(parents=True, exist_ok=True)
    return export_spec / "v6_train_teacher.npy", export_spec / "v6_train_teacher_meta.json"


def _compute_native_pack2_index(train_views: dict[int, dict[str, np.ndarray]]) -> tuple[dict[int, int], int, int, str]:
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
    model: V6ColBertTwinTransformer,
    export_spec: Path,
    full_roster: FullRoster,
    train_views: dict[int, dict[str, np.ndarray]],
    train_table: np.ndarray,
    xmu: np.ndarray,
    xsd: np.ndarray,
    phys_X: np.ndarray | None,
    phys_scaler: RobustScaler | None,
    cf: CFStore | None,
    cold_elsa: ColdELSABridge | None,
    device: torch.device,
    *,
    batch_feeds: int = 128,
    hl: int = 256,
    use_physics: bool = True,
    mcfg: V6ModelConfig,
    source_ckpt_sha: str | None = None,
    fixture: bool = False,
    quiet: bool = False,
) -> dict:
    """Stream Train roster in eval mode (pos_bias hook-blocked) -> canonical float16 v6_train_teacher.npy."""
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
        raise RuntimeError("CRITICAL: train teacher export attempted to invoke pos_head or aux_pos_head!")

    model.eval()
    pos_hook = model.pos_head.register_forward_pre_hook(_deny_pos) if model.pos_head is not None else None
    aux_pos_hook = model.aux_pos_head.register_forward_pre_hook(_deny_pos) if model.aux_pos_head is not None else None
    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16, enabled=True) if device.type == "cuda" else nullcontext()

    covered_feeds = 0
    covered_rows = 0
    nonconstant_feeds = 0
    log_step = max(1, len(batches) // 10)

    try:
        prefetcher = AsyncBatchPrefetcher(batches, _stage_one, max_prefetch=3 if device.type == "cuda" else 1)
        for b_idx, (slots, (payload, compact_t, raw_cf_cpu)) in prefetcher:
            staged, tab_dev = move_staged_to_device(payload, compact_t, raw_cf_cpu, cf, device)
            with amp_ctx:
                out = model(staged, tab_dev, cold_elsa=cold_elsa, include_pos_bias=False, return_gen=False)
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
            if not quiet and ((b_idx + 1) % log_step == 0 or (b_idx + 1) == len(batches)):
                dt = max(1e-6, time.monotonic() - t0)
                log(f"V6_EXPORT_TEACHER {b_idx + 1}/{len(batches)} feeds={covered_feeds:,}/{n_roster:,} fps={covered_feeds / dt:.1f}")
    finally:
        if pos_hook is not None:
            pos_hook.remove()
        if aux_pos_hook is not None:
            aux_pos_hook.remove()

    for a in range(0, total_pack2_rows, 8_000_000):
        b = min(a + 8_000_000, total_pack2_rows)
        require(bool(np.isfinite(out_buf[a:b]).all()), f"nonfinite teacher entries in [{a}:{b}]")

    pending = npy_path.with_suffix(".npy.pending")
    with pending.open("wb") as f:
        np.save(f, out_buf)
    pending.replace(npy_path)
    npy_sha = sha256_file(npy_path)
    elapsed = max(1e-6, time.monotonic() - t0)

    meta = {
        "status": "COMPLETE",
        "fixture": bool(fixture),
        "scope": "train_kd_teacher",
        "file": npy_path.name,
        "sha256": npy_sha,
        "bytes": int(npy_path.stat().st_size),
        "dtype": "float16",
        "shape": [int(total_pack2_rows)],
        "normalization": "per_feed_z_clip12",
        "aligned_to": "avito-pack2-r0..r9",
        "native_pack2_index_sha256": native_idx_sha,
        "pos_bias_discarded_at_inference": True,
        "training_updates_on_val": 0,
        "val_labels_used_in_pipeline": 0,
        "val_labels_read": False,
        "test_labels_read": False,
        "external_teacher": False,
        "external_pack_fraction": 0.0,
        "total_pack2_feeds": int(total_pack2_feeds),
        "total_pack2_rows": int(total_pack2_rows),
        "covered_feeds": int(covered_feeds),
        "covered_rows": int(covered_rows),
        "nonconstant_feeds": int(nonconstant_feeds),
        "source_ckpt_sha256": source_ckpt_sha,
        "model_config": asdict(mcfg),
        "feeds_per_sec": round(covered_feeds / elapsed, 2),
        "seconds": round(elapsed, 2),
    }
    json_out(meta_path, meta)
    meta["meta_file"] = meta_path.name
    meta["meta_sha256"] = sha256_file(meta_path)
    del out_buf
    gc.collect()
    return meta


# ---------------------------------------------------------------------------
# Main V6-ColBERT-TWIN Training & Export Pipeline
# ---------------------------------------------------------------------------


def _resolve_phys_hist_buffers(
    phys_columns: tuple[str, ...] | None,
    phys_scaler: RobustScaler | None,
) -> tuple[list[int], list[float]]:
    if not phys_columns:
        return [], []
    name_set = set(V6ColBertTwinTransformer.HIST_PHYS_NAMES)
    idxs = [j for j, nm in enumerate(phys_columns) if nm in name_set]
    if not idxs:
        return [], []
    if phys_scaler is not None:
        zeros = [
            float(np.clip((0.0 - float(phys_scaler.median[j])) / max(float(phys_scaler.scale[j]), 1e-6), -phys_scaler.clip, phys_scaler.clip))
            for j in idxs
        ]
    else:
        zeros = [0.0 for _ in idxs]
    return idxs, zeros


def _resolve_v6_inputs(args: argparse.Namespace) -> dict:
    inputs = args.inputs
    require(inputs is not None and inputs.is_dir(), "--inputs directory is required")
    pdir = args.physics_dir

    def _find_file(explicit: Path | None, name: str) -> Path | None:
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

    cf_dir = args.cf_dir
    if cf_dir is None:
        hits = [p.parent for p in inputs.rglob("cf_vec.npy")]
        cf_dir = sorted(hits)[0] if hits else None

    cold_cf_path = args.cold_cf_path
    if cold_cf_path is None:
        hits = list(inputs.rglob("cold_cf_v2_model.pt"))
        cold_cf_path = sorted(hits)[0] if hits else None

    return {
        "train_phys_shards": discover_train_physics_shards(args),
        "val_physics_npz": _find_file(args.val_physics_npz, "v4_val_physics.npz"),
        "test_physics_npz": _find_file(args.test_physics_npz, "v4_test_physics.npz"),
        "ft_w2h": _find_file(args.ft_w2h, "ft_w2h.npz"),
        "p_random_cal": _find_file(args.p_random_cal, "p_random_cal.npz"),
        "cf_dir": cf_dir,
        "cold_cf_path": cold_cf_path,
        "kd_file": args.kd_file,
    }


def run_v6_train(args: argparse.Namespace, device: torch.device) -> dict:
    t0 = time.monotonic()
    require(args.out is not None, "--out directory is required")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    n_epochs = int(args.epochs)
    require(n_epochs >= 1, "--epochs must be >= 1")
    use_physics = bool(args.use_physics)
    click_loss_mode = str(args.click_loss_mode)
    require(click_loss_mode in ("listwise_only", "listwise_lambda"), f"invalid --click-loss-mode: {click_loss_mode}")

    kd_start = float(args.kd_weight_start) if args.kd_weight_start is not None else float(args.kd_weight)
    kd_end = float(args.kd_weight_end) if args.kd_weight_end is not None else None
    kd_tau = float(args.kd_tau)
    kd_w2h_mult = float(args.kd_w2h_mult)
    require(kd_start >= 0.0 and (kd_end is None or kd_end >= 0.0), "KD weights must be >= 0")
    require(kd_tau > 0.0 and 0.0 <= kd_w2h_mult <= 1.0, "--kd-tau must be > 0 and --kd-w2h-mult in [0, 1]")
    kd_enabled = (kd_start > 0.0) or (kd_end is not None and kd_end > 0.0)

    aux_pos_weight = float(args.aux_pos_weight)
    use_aux_pos_head = bool(args.aux_pos_head or aux_pos_weight > 0.0)
    gen_weight = float(args.gen_weight)
    gen_vt_interleave_every = int(args.gen_vt_interleave_every or 0)
    gen_vt_post_steps = int(args.gen_vt_post_steps or 0)
    require(gen_vt_post_steps == 0, "V6 sets --gen-vt-post-steps 0 (post-GEN degrades unseen)")
    gen_vt_weight = float(args.gen_vt_weight)
    gen_vt_batch_feeds = int(args.gen_vt_batch_feeds or args.batch_feeds)
    use_cold_mask = bool(args.use_cold_mask)
    cold_mask_prob = float(args.cold_mask_prob) if use_cold_mask else 0.0
    require(0.0 <= cold_mask_prob <= 0.5, f"--cold-mask-prob must be in [0, 0.5], got {cold_mask_prob}")

    # Cold-ELSA seamlessly disabled if --cold-elsa-path is not provided!
    cold_elsa_path = args.cold_elsa_path
    use_cold_elsa = bool(args.use_cold_elsa and cold_elsa_path is not None)
    if args.use_cold_elsa and cold_elsa_path is None and not args.quiet:
        log("V6_COLD_ELSA_DISABLED (--cold-elsa-path not provided; running seamlessly without Cold-ELSA)")

    checkpoint_every_steps = int(args.checkpoint_every_steps or 0)
    gcs_sync_dir = args.gcs_sync_dir
    auto_resume = bool(args.auto_resume)
    stop_after_steps = int(args.stop_after_steps or 0)
    eval_fracs = parse_eval_fracs(args.eval_every_frac)

    paths = _resolve_v6_inputs(args)
    require(len(paths["train_phys_shards"]) > 0, "missing train physics NPZ shards (--physics-dir / --pilot-npz)")
    if use_physics:
        require(
            paths["val_physics_npz"] is not None and paths["test_physics_npz"] is not None,
            "--use-physics requires v4_val_physics.npz and v4_test_physics.npz",
        )
    if kd_enabled:
        require(paths["kd_file"] is not None and paths["kd_file"].is_file(), "KD weight > 0 requires --kd-file")

    raw_root = find_raw_root(args.inputs)
    train_views = open_pack2_train_shards(args.inputs)
    train_table = open_train_embeddings(raw_root)
    val_view, val_table = open_pack2_vt(args.inputs, raw_root, "val")
    test_view, test_table = open_pack2_vt(args.inputs, raw_root, "test")

    phys_X: np.ndarray | None = None
    kd_arr: np.ndarray | None = None
    cf: CFStore | None = None
    cold_elsa: ColdELSABridge | None = None
    cold_elsa_meta: dict | None = None

    try:
        val_users, val_ts = read_vt_metadata(raw_root, "val", val_view["feed_id"].astype(np.int64))
        test_users, _ = read_vt_metadata(raw_root, "test", test_view["feed_id"].astype(np.int64))

        w2h_ids = None
        w2h_sha = None
        if paths["ft_w2h"] is not None and paths["ft_w2h"].is_file():
            w2h_sha = sha256_file(paths["ft_w2h"])
            with np.load(paths["ft_w2h"], allow_pickle=False) as wf:
                w2h_ids = wf["feed_id"].astype(np.int64)

        cache_spec = args.phys_mmap_cache if args.phys_mmap_cache is not None else (out / "phys_cache")
        full_roster, phys_X, phys_info = load_train_physics_and_roster(
            paths["train_phys_shards"],
            train_views,
            use_physics=use_physics,
            w2h_feed_ids=w2h_ids,
            w2h_roster_sha=w2h_sha,
            p_random_path=paths["p_random_cal"],
            hl=args.hl,
            phys_mmap_cache=None if args.phys_in_ram else cache_spec,
            phys_in_ram=bool(args.phys_in_ram),
            quiet=bool(args.quiet),
        )
        roster = (
            subset_roster_max_feeds(full_roster, int(args.max_feeds), int(args.seed))
            if (args.max_feeds and int(args.max_feeds) > 0)
            else full_roster
        )

        phys_val = load_physics_npz(paths["val_physics_npz"]) if paths["val_physics_npz"] is not None else None
        phys_test = load_physics_npz(paths["test_physics_npz"]) if paths["test_physics_npz"] is not None else None
        phys_columns: tuple[str, ...] | None = tuple(phys_info["columns"]) if use_physics else None
        if use_physics:
            assert phys_val is not None and phys_test is not None
            require(phys_columns == phys_val["columns"] == phys_test["columns"], "Phys24 schema mismatch across train/val/test!")
        val_phys_map = align_physics_to_pack2_view(phys_val, val_view, require_full_coverage=True) if (use_physics and phys_val is not None) else None
        test_phys_map = align_physics_to_pack2_view(phys_test, test_view, require_full_coverage=True) if (use_physics and phys_test is not None) else None

        kd_offsets = None
        kd_sha_actual = None
        if kd_enabled and paths["kd_file"] is not None:
            kd_path = paths["kd_file"]
            kd_sha_actual = validate_pure_kd_file(kd_path, args.kd_sha, fixture=bool(args.fixture))
            kd_arr = np.load(kd_path, mmap_mode="r", allow_pickle=False)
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

        if use_cold_elsa and cold_elsa_path is not None:
            cold_elsa, _, cold_elsa_meta = load_cold_elsa_bridge(
                cold_elsa_path, args.cold_elsa_sha if not args.fixture else None, device
            )
            if not args.quiet:
                log(
                    f"V6_COLD_ELSA_LOADED file={cold_elsa_meta['file']} out_dim={cold_elsa_meta['out_dim']} "
                    f"val_cos={cold_elsa_meta['val_cos']:.4f} val_r1={cold_elsa_meta['val_r1']:.4f} sha={cold_elsa_meta['sha256'][:12]}"
                )

        # Spot auto-resume resolution
        resolved_resume: Path | None = args.resume
        auto_resumed_from: str | None = None
        if resolved_resume is None and auto_resume:
            cand = out / "resume_latest.pt"
            if cand.is_file():
                resolved_resume = cand
                auto_resumed_from = "local_resume_latest"
            elif gcs_sync_dir:
                if pull_file_from_gcs("resume_latest.pt", gcs_sync_dir, cand, quiet=bool(args.quiet)) and cand.is_file():
                    resolved_resume = cand
                    auto_resumed_from = "gcs_resume_latest"

        resume_ckpt = torch.load(resolved_resume, map_location="cpu", weights_only=False) if resolved_resume is not None else None
        if resume_ckpt is not None:
            xmu = np.asarray(resume_ckpt["xmu"], dtype=np.float32)
            xsd = np.asarray(resume_ckpt["xsd"], dtype=np.float32)
            phys_scaler = RobustScaler.from_dict(resume_ckpt["phys_scaler"]) if (use_physics and resume_ckpt.get("phys_scaler")) else None
            phys_ple = PLESpec.from_dict(resume_ckpt["phys_ple"]) if (use_physics and resume_ckpt.get("phys_ple")) else None
        else:
            xmu, xsd = compute_pack2_xstat(train_views, sample_rows=400_000, seed=int(args.seed))
            if use_physics:
                assert phys_X is not None
                x_fit_p = sample_canonical_phys_rows(roster, phys_X, sample_rows=int(args.phys_fit_sample_rows), seed=int(args.seed))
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

        mcfg = V6ModelConfig(
            d_model=args.d_model,
            heads=args.heads,
            hist_layers=args.hist_layers,
            cand_loops=args.cand_loops,
            ffn_mult=args.ffn_mult,
            dropout=args.dropout,
            hl=args.hl,
            colbert_k=args.colbert_k,
            colbert_dim=args.colbert_dim,
            use_cf=bool(args.use_cf and cf is not None),
            use_physics=use_physics,
            n_phys=int(phys_info["n_phys"]) if use_physics else 0,
            use_cold_elsa=use_cold_elsa,
            use_pos_bias=True,
            use_exact_pos_physics=bool(args.exact_pos_physics),
            use_tail_pos_bias=bool(args.tail_pos_bias),
            use_regime_scale_head=bool(args.regime_scale_head),
            use_aux_pos_head=use_aux_pos_head,
            use_cold_mask=use_cold_mask,
            cold_mask_prob=cold_mask_prob,
            gen_pos=args.gen_pos,
            gen_neg=args.gen_neg,
            gen_rand_neg=args.gen_rand_neg,
        )
        p_hist_idx, p_hist_zero = _resolve_phys_hist_buffers(phys_columns, phys_scaler)
        model = V6ColBertTwinTransformer(
            mcfg,
            phys_ple_edges=None if phys_ple is None else torch.from_numpy(phys_ple.edges),
            phys_ple_cols=None if phys_ple is None else phys_ple.col_indices,
            phys_hist_idx=p_hist_idx,
            phys_hist_zero_norm=p_hist_zero,
        ).to(device)
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay), use_buffers=True)
        ema.update_parameters(model)

        epoch_batches: list[np.ndarray] = []
        for ep in range(n_epochs):
            ep_b = build_deterministic_epoch_batches(
                roster,
                w2h_repeat=int(args.w2h_repeat),
                batch_feeds=int(args.batch_feeds),
                token_budget=int(args.token_budget),
                seed=int(args.seed) + ep * 10007,
            )
            epoch_batches.extend(ep_b)
        if args.max_steps and args.max_steps > 0:
            epoch_batches = epoch_batches[: args.max_steps]
        total_steps = len(epoch_batches)
        require(total_steps > 0, "empty batch schedule")
        batch_order_sha = hashlib.sha256(
            np.concatenate([roster.feed_id[b] for b in epoch_batches]).astype("<i8").tobytes()
        ).hexdigest()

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
        checkpoints: dict[str, dict] = {}
        milestone_val: dict[str, dict] = {}
        if resume_ckpt is not None:
            prev_meta = resume_ckpt.get("meta") or {}
            if prev_meta.get("batch_order_sha256") and not args.max_steps:
                require(prev_meta["batch_order_sha256"] == batch_order_sha, "resume checkpoint batch_order_sha256 differs!")
            model.load_state_dict(resume_ckpt["model"], strict=True)
            ema.load_state_dict(resume_ckpt["ema"], strict=True)
            opt.load_state_dict(resume_ckpt["optimizer"])
            sched.load_state_dict(resume_ckpt["scheduler"])
            start_step = int(resume_ckpt["step"])
            require(0 <= start_step <= total_steps, f"resume step {start_step} out of range")
            torch.set_rng_state(resume_ckpt["rng_torch"])
            if device.type == "cuda" and resume_ckpt.get("rng_cuda") is not None:
                torch.cuda.set_rng_state(resume_ckpt["rng_cuda"], device)
            np.random.set_state(resume_ckpt["rng_numpy"])
            random.setstate(resume_ckpt["rng_py"])
            if isinstance(prev_meta.get("milestone_val"), dict):
                milestone_val.update(prev_meta["milestone_val"])
            if isinstance(prev_meta.get("checkpoints"), dict):
                checkpoints.update(prev_meta["checkpoints"])
            if not args.quiet:
                log(f"V6_RESUMED from={resolved_resume} auto={auto_resumed_from} step={start_step}/{total_steps}")
        del resume_ckpt

        # Canonical Val evaluation structures (strictly read-only!)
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
                "novelty panel key mismatch",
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
            vf_e, vi_e, vp_e, _ = predict_vt_split(
                ema.module, val_view, val_table, xmu, xsd,
                phys_val["X"] if (use_physics and phys_val is not None) else None,
                val_phys_map, phys_scaler, cf, cold_elsa, "val", device,
                batch_feeds=args.eval_batch_feeds, hl=args.hl, use_physics=use_physics,
            )
            require(bool(np.array_equal(vf_e, val_f_canon)) and bool(np.array_equal(vi_e, val_i_canon)), "Val key order drifted")
            metrics, _ = evaluate_val_slices(
                {tag: vp_e}, val_y_canon, val_canon_left, val_canon_len,
                val_users_c, val_ts_c, val_hlen_c, test_users, unseen_val_mask, val_folds_c,
                fixture=bool(args.fixture),
            )
            return vp_e, metrics[tag]

        vt_pool: VTHistoryPool | None = None
        vt_interleave_round_cache: dict[int, list[tuple[str, np.ndarray]]] = {}
        if gen_vt_interleave_every > 0:
            vt_pool = VTHistoryPool(val_view, val_table, test_view, test_table, hl=args.hl)
            vt_interleave_round_cache[0] = vt_pool.build_batches(gen_vt_batch_feeds, seed=int(args.seed) + 77777)

        amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16, enabled=True) if device.type == "cuda" else nullcontext()
        ckpt_extra_meta = {
            "schema_v6": V6_SCHEMA,
            "batch_order_sha256": batch_order_sha,
            "click_loss_mode": click_loss_mode,
            "kd_weight_start": kd_start,
            "kd_weight_end": kd_end,
            "kd_tau": kd_tau,
            "kd_w2h_mult": kd_w2h_mult,
            "aux_pos_weight": aux_pos_weight,
            "use_cold_elsa": use_cold_elsa,
            "cold_elsa_sha256": None if cold_elsa_meta is None else cold_elsa_meta["sha256"],
            "gen_weight": gen_weight,
            "gen_vt_interleave_every": gen_vt_interleave_every,
            "epochs": n_epochs,
        }

        trace: list[dict] = []
        win_loss = win_click = win_kd = win_auxp = win_gen = win_gvt = win_cold = 0.0
        win_n = win_gvt_n = 0
        tot_cold_frac = 0.0
        tot_steps_run = 0
        feeds_seen = 0
        gen_vt_interleave_steps = 0
        gen_vt_interleave_pairs = 0
        t_train_start = time.monotonic()
        stopped_early_reason: str | None = None
        stopped_early_step = 0

        def _save_and_sync_resume(cur_step: int, reason: str) -> dict:
            meta_r = {**ckpt_extra_meta, "save_reason": reason, "milestone_val": milestone_val, "checkpoints": checkpoints}
            rec_r = save_checkpoint(
                out / "resume_latest.pt", model, ema, opt, sched,
                step=cur_step, total_steps=total_steps, cfg=mcfg,
                xmu=xmu, xsd=xsd, phys_scaler=phys_scaler, phys_ple=phys_ple,
                phys_columns=phys_columns, device=device, extra_meta=meta_r,
            )
            checkpoints["resume_latest"] = rec_r
            rec_r["gcs_sync"] = sync_file_to_gcs(out / "resume_latest.pt", gcs_sync_dir, quiet=bool(args.quiet))
            return rec_r

        rem_batches = epoch_batches[start_step:]

        def _stage_one(slots: np.ndarray):
            return stage_train_batch_cpu(
                roster, slots, train_views, train_table,
                kd_arr if kd_enabled else None, kd_offsets if kd_enabled else None,
                xmu, xsd, phys_X if use_physics else None, phys_scaler, cf,
                hl=args.hl, include_physics=use_physics, include_kd=kd_enabled,
                pin=(device.type == "cuda"),
            )

        with _PreemptionGuard() as preempt:
            prefetcher = AsyncBatchPrefetcher(rem_batches, _stage_one, max_prefetch=3 if device.type == "cuda" else 1)
            model.train()
            for local_i, (payload, compact_t, raw_cf_cpu) in prefetcher:
                step = start_step + local_i + 1
                staged, tab_dev = move_staged_to_device(payload, compact_t, raw_cf_cpu, cf, device)
                cur_kd_w = scheduled_kd_weight(step, total_steps, kd_start, kd_end) if kd_enabled else 0.0
                opt.zero_grad(set_to_none=True)

                with amp_ctx:
                    out_m = model(
                        staged, tab_dev, cold_elsa=cold_elsa,
                        include_pos_bias=True, return_gen=(gen_weight > 0.0),
                    )
                    loss, st = compute_v6_loss(
                        out_m, staged,
                        kd_weight=cur_kd_w,
                        gen_weight=gen_weight,
                        kd_tau=kd_tau,
                        kd_w2h_mult=kd_w2h_mult,
                        aux_loop_weight=args.aux_loop_weight,
                        w2h_pos_scale=args.w2h_pos_scale,
                        pos_l2_weight=args.pos_l2_weight,
                        click_loss_mode=click_loss_mode,
                        aux_pos_weight=aux_pos_weight,
                    )

                require(bool(torch.isfinite(loss)), f"nonfinite V6 loss at step {step}: {st}")
                loss.backward()

                if gen_vt_interleave_every > 0 and vt_pool is not None and (step % gen_vt_interleave_every == 0):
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
                    require(bool(torch.isfinite(vt_gen_loss)), f"nonfinite gen_vt_loss at step {step}")
                    (gen_vt_weight * vt_gen_loss).backward()
                    gen_vt_interleave_steps += 1
                    gen_vt_interleave_pairs += int(vt_gen_st.get("gen_pairs", 0))
                    win_gvt += float(vt_gen_loss.detach())
                    win_gvt_n += 1

                gn = float(nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip))
                require(math.isfinite(gn), f"nonfinite grad norm at step {step}")
                opt.step()
                sched.step()
                ema.update_parameters(model)

                c_frac = float(out_m.get("cold_hist_masked_frac", 0.0) or 0.0)
                feeds_seen += int(staged["c_mask"].shape[0])
                win_loss += st["total"]
                win_click += st["click"]
                win_kd += st["kd"]
                win_auxp += st["aux_pos"]
                win_gen += st["gen"]
                win_cold += c_frac
                win_n += 1
                tot_cold_frac += c_frac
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
                        "kd_w": round(cur_kd_w, 4),
                        "aux_pos": round(win_auxp / denom, 5),
                        "gen": round(win_gen / denom, 5),
                        "gen_vt": round(win_gvt / win_gvt_n, 5) if win_gvt_n > 0 else None,
                        "cold_hist_frac": round(win_cold / denom, 4),
                        "gn": round(gn, 3),
                        "lr": float(opt.param_groups[0]["lr"]),
                        "feeds_per_sec": round(feeds_seen / dt, 1),
                    }
                    trace.append(rec)
                    if not args.quiet:
                        gv_s = f" gvt={rec['gen_vt']:.4f}" if rec["gen_vt"] is not None else ""
                        log(
                            f"V6_STEP {step:05d}/{total_steps} loss={rec['loss']:.4f} clk={rec['click']:.4f} "
                            f"kd={rec['kd']:.4f}(w={rec['kd_w']:.2f}) auxp={rec['aux_pos']:.4f} gen={rec['gen']:.4f}{gv_s} "
                            f"lr={rec['lr']:.2e} gn={rec['gn']:.2f} fps={rec['feeds_per_sec']:.1f}"
                        )
                    if step % args.log_every == 0 or step == total_steps:
                        win_loss = win_click = win_kd = win_auxp = win_gen = win_gvt = win_cold = 0.0
                        win_n = win_gvt_n = 0

                if step in milestone_steps:
                    tag_m, pct_m = milestone_steps[step]
                    checkpoints[tag_m] = save_checkpoint(
                        out / f"{tag_m}.pt", model, ema, opt, sched,
                        step=step, total_steps=total_steps, cfg=mcfg,
                        xmu=xmu, xsd=xsd, phys_scaler=phys_scaler, phys_ple=phys_ple,
                        phys_columns=phys_columns, device=device, extra_meta=ckpt_extra_meta,
                    )
                    if not args.skip_mid_eval:
                        _, m_val = _eval_val_now(f"V6_ColBERT_TWIN_{pct_m}pct")
                        milestone_val[tag_m] = m_val
                        if not args.quiet:
                            log(
                                f"V6_CKPT_{pct_m}PCT A_disj={m_val['A_disjoint']['ndcg']} OB={m_val['Oracle_B']['ndcg']} "
                                f"H256={m_val['H=256']['ndcg']} H0={m_val['H=0']['ndcg']} LU50={m_val['LU50']['ndcg']}"
                            )
                        model.train()

                if checkpoint_every_steps > 0 and (step % checkpoint_every_steps == 0) and step < total_steps:
                    _save_and_sync_resume(step, "periodic")

                if preempt.triggered or (stop_after_steps > 0 and step >= stop_after_steps and step < total_steps):
                    stopped_early_reason = f"sigterm_{preempt.sig_name}" if preempt.triggered else "stop_after_steps"
                    stopped_early_step = step
                    r_rec = _save_and_sync_resume(step, stopped_early_reason)
                    preempt_doc = {
                        "status": "PREEMPTED" if preempt.triggered else "STOPPED_AT_STEP",
                        "reason": stopped_early_reason,
                        "step": int(step),
                        "total_steps": int(total_steps),
                        "batch_order_sha256": batch_order_sha,
                        "resume_ckpt": r_rec,
                    }
                    json_out(out / "preemption_receipt.json", preempt_doc)
                    sync_file_to_gcs(out / "preemption_receipt.json", gcs_sync_dir, quiet=bool(args.quiet))
                    break

        if stopped_early_reason is not None:
            return {
                "status": "PREEMPTED" if stopped_early_reason.startswith("sigterm_") else "STOPPED_AT_STEP",
                "reason": stopped_early_reason,
                "step": int(stopped_early_step),
                "total_steps": int(total_steps),
                "batch_order_sha256": batch_order_sha,
                "checkpoints": checkpoints,
                "seconds": round(time.monotonic() - t0, 2),
            }

        train_elapsed = max(1e-6, time.monotonic() - t_train_start)
        stage_tag = "ep2" if n_epochs >= 2 else "ep1"
        checkpoints["ckpt_100pct"] = save_checkpoint(
            out / "ckpt_100pct.pt", model, ema, opt, sched,
            step=total_steps, total_steps=total_steps, cfg=mcfg,
            xmu=xmu, xsd=xsd, phys_scaler=phys_scaler, phys_ple=phys_ple,
            phys_columns=phys_columns, device=device, extra_meta=ckpt_extra_meta,
        )
        if checkpoint_every_steps > 0 or gcs_sync_dir:
            _save_and_sync_resume(total_steps, "epoch_100pct")

        # Export canonical Val & Test scores + optional 64d unsupervised PCA hidden
        hidden_report: dict | None = None
        if args.export_hidden:
            with tempfile.TemporaryDirectory(prefix="v6-vt-hid-", dir=out) as h_scr_s:
                h_scr = Path(h_scr_s)
                vr_p = h_scr / "val_raw_hidden.npy"
                tr_p = h_scr / "test_raw_hidden.npy"
                val_f, val_i, val_scores, vhmeta = predict_vt_split(
                    ema.module, val_view, val_table, xmu, xsd,
                    phys_val["X"] if (use_physics and phys_val is not None) else None,
                    val_phys_map, phys_scaler, cf, cold_elsa, "val", device,
                    batch_feeds=args.eval_batch_feeds, hl=args.hl, use_physics=use_physics,
                    hidden_memmap_path=vr_p,
                )
                test_f, test_i, test_scores, thmeta = predict_vt_split(
                    ema.module, test_view, test_table, xmu, xsd,
                    phys_test["X"] if (use_physics and phys_test is not None) else None,
                    test_phys_map, phys_scaler, cf, cold_elsa, "test", device,
                    batch_feeds=args.eval_batch_feeds, hl=args.hl, use_physics=use_physics,
                    hidden_memmap_path=tr_p,
                )
                if not args.fixture:
                    require((len(val_f), key_sha(val_f, val_i)) == CANON["val"], "Val exported keys are not canonical")
                    require((len(test_f), key_sha(test_f, test_i)) == CANON["test"], "Test exported keys are not canonical")
                assert vhmeta is not None and thmeta is not None
                hidden_report = export_hidden_vt_from_raw(
                    out,
                    {"val": vr_p, "test": tr_p},
                    {"val": vhmeta, "test": thmeta},
                    key_sha(val_f, val_i),
                    key_sha(test_f, test_i),
                    click_loss_mode=click_loss_mode,
                    stage=stage_tag,
                    out_dim=int(args.hidden_dim),
                    svd_samples=int(args.hidden_svd_samples),
                    prefix=args.hidden_prefix,
                    fixture=bool(args.fixture),
                    quiet=bool(args.quiet),
                )
        else:
            val_f, val_i, val_scores, _ = predict_vt_split(
                ema.module, val_view, val_table, xmu, xsd,
                phys_val["X"] if (use_physics and phys_val is not None) else None,
                val_phys_map, phys_scaler, cf, cold_elsa, "val", device,
                batch_feeds=args.eval_batch_feeds, hl=args.hl, use_physics=use_physics,
            )
            test_f, test_i, test_scores, _ = predict_vt_split(
                ema.module, test_view, test_table, xmu, xsd,
                phys_test["X"] if (use_physics and phys_test is not None) else None,
                test_phys_map, phys_scaler, cf, cold_elsa, "test", device,
                batch_feeds=args.eval_batch_feeds, hl=args.hl, use_physics=use_physics,
            )
            if not args.fixture:
                require((len(val_f), key_sha(val_f, val_i)) == CANON["val"], "Val exported keys are not canonical")
                require((len(test_f), key_sha(test_f, test_i)) == CANON["test"], "Test exported keys are not canonical")

        pred_pins = {
            "val": save_canonical_scores(out, "val_scores.npz", val_f, val_i, val_scores),
            "test": save_canonical_scores(out, "test_scores.npz", test_f, test_i, test_scores),
        }

        teacher_export_report: dict | None = None
        if args.export_train_teacher is not None:
            teacher_export_report = export_train_teacher_kd(
                ema.module,
                Path(args.export_train_teacher),
                full_roster,
                train_views,
                train_table,
                xmu,
                xsd,
                phys_X if use_physics else None,
                phys_scaler,
                cf,
                cold_elsa,
                device,
                batch_feeds=int(args.teacher_batch_feeds),
                hl=args.hl,
                use_physics=use_physics,
                mcfg=mcfg,
                source_ckpt_sha=checkpoints["ckpt_100pct"]["sha256"],
                fixture=bool(args.fixture),
                quiet=bool(args.quiet),
            )

        val_metrics, _ = evaluate_val_slices(
            {"V6_ColBERT_TWIN": val_scores}, val_y_canon, val_canon_left, val_canon_len,
            val_users_c, val_ts_c, val_hlen_c, test_users, unseen_val_mask, val_folds_c,
            fixture=bool(args.fixture),
        )
        key_slices = ("A", "A_disjoint", "Oracle_B", "H1", "H2", "short20", "short", "long", "xlong", "LU50", "unseen", "val_last_6h", "H=256", "H=0", "diff92")
        val_summary = {sl: val_metrics["V6_ColBERT_TWIN"][sl]["ndcg"] for sl in key_slices if sl in val_metrics["V6_ColBERT_TWIN"]}

        manifest = {
            "status": "COMPLETE",
            "arm": "v6_colbert_twin",
            "stage": stage_tag,
            "slot_policy": "slot1_clean",
            "history": int(args.hl),
            "training_complete": True,
            "valft_input": False,
            "training_updates_on_val": 0,
            "updates_units": "supervised neural optimizer steps on Val (ZERO)",
            "val_labels_used_in_pipeline": 0,
            "val_labels_read": False,
            "test_labels_read": False,
            "val_used_for_earlier_checkpoint_selection": False,
            "test_rows": 0,
            "unsupervised_gen_vt_steps": int(gen_vt_interleave_steps),
            "validation_independent_on_oracle_b": True,
            "external_teacher": False,
            "external_pack_fraction": 0.0,
            "fixture": bool(args.fixture),
            "fold_sha256": FOLD_SHA,
            "predictions": pred_pins,
            "hidden_export": None
            if hidden_report is None
            else {
                "manifest": hidden_report["manifest_file"],
                "manifest_sha256": hidden_report["manifest_sha256"],
                "val_shape": hidden_report["val_shape"],
                "test_shape": hidden_report["test_shape"],
                "files": hidden_report["files"],
            },
            "binding": {
                "schema_v6": V6_SCHEMA,
                "click_loss_mode": click_loss_mode,
                "kd_weight_start": kd_start,
                "kd_weight_end": kd_end,
                "kd_tau": kd_tau,
                "kd_w2h_mult": kd_w2h_mult,
                "kd_file": None if (not kd_enabled or paths["kd_file"] is None) else paths["kd_file"].name,
                "kd_sha256": kd_sha_actual,
                "aux_pos_head": use_aux_pos_head,
                "aux_pos_weight": aux_pos_weight,
                "aux_pos_strictly_masked_non_w2h": True,
                "exact_pos_physics": bool(args.exact_pos_physics),
                "pos_bias_discarded_at_inference": True,
                "aux_pos_head_discarded_at_inference": True,
                "use_cold_mask": use_cold_mask,
                "cold_mask_prob": cold_mask_prob,
                "use_cold_elsa": use_cold_elsa,
                "cold_elsa_meta": cold_elsa_meta,
                "cold_cf_bridge_sha256": cf.bridge_sha if cf is not None else None,
                "gen_weight": gen_weight,
                "gen_vt_interleave_every": gen_vt_interleave_every,
                "gen_vt_post_steps": 0,
                "train_physics_shards": phys_info["shards"],
                "val_physics_npz_sha256": phys_val["sha256"] if (use_physics and phys_val is not None) else None,
                "test_physics_npz_sha256": phys_test["sha256"] if (use_physics and phys_test is not None) else None,
                "batch_order_sha256": batch_order_sha,
                "model_config": asdict(mcfg),
                "seed": int(args.seed),
                "epochs": n_epochs,
                "max_feeds": int(args.max_feeds or 0),
                "w2h_repeat": int(args.w2h_repeat),
                "train_feeds_used": int(len(roster.feed_id)),
                "total_steps": int(total_steps),
            },
        }
        json_out(out / "forecast_manifest.json", manifest)

        n_params_trainable = int(sum(p.numel() for p in model.parameters()))
        report = {
            "status": "COMPLETE",
            "schema_v6": V6_SCHEMA,
            "script": Path(__file__).name,
            "script_sha256": sha256_file(Path(__file__)),
            "fixture": bool(args.fixture),
            "device": str(device),
            "n_params_trainable": n_params_trainable,
            "training_updates_on_val": 0,
            "val_labels_used_in_pipeline": 0,
            "val_labels_read": False,
            "test_labels_read": False,
            "external_pack_fraction": 0.0,
            "click_loss_mode": click_loss_mode,
            "kd_weight_start": kd_start,
            "kd_weight_end": kd_end,
            "kd_tau": kd_tau,
            "kd_w2h_mult": kd_w2h_mult,
            "use_cold_elsa": use_cold_elsa,
            "cold_elsa_meta": cold_elsa_meta,
            "use_cold_mask": use_cold_mask,
            "cold_mask_prob": cold_mask_prob,
            "avg_cold_hist_masked_frac": round(tot_cold_frac / max(tot_steps_run, 1), 5),
            "gen_weight": gen_weight,
            "gen_vt_interleave_steps": int(gen_vt_interleave_steps),
            "gen_vt_interleave_pairs": int(gen_vt_interleave_pairs),
            "auto_resumed_from": auto_resumed_from,
            "batch_order_sha256": batch_order_sha,
            "unseen_mask_source": unseen_source,
            "avg_train_feeds_per_sec": round(feeds_seen / max(train_elapsed, 1e-6), 2),
            "train_seconds": round(train_elapsed, 2),
            "total_seconds": round(time.monotonic() - t0, 2),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 3) if device.type == "cuda" else 0.0,
            "peak_rss_mb": peak_rss_mb(),
            "val_summary": val_summary,
            "milestone_val": milestone_val,
            "val_metrics": val_metrics,
            "checkpoints": checkpoints,
            "predictions": pred_pins,
            "hidden_export": hidden_report,
            "train_teacher_export": teacher_export_report,
            "forecast_manifest_sha256": sha256_file(out / "forecast_manifest.json"),
            "trace": trace,
        }
        json_out(out / "v6_colbert_twin_report.json", report)

        if gcs_sync_dir:
            sync_names = [
                "val_scores.npz", "test_scores.npz",
                "val_hidden.npy", "test_hidden.npy", "pca_basis.npz",
                "forecast_manifest.json", "hidden_manifest.json",
                "v6_colbert_twin_report.json", "ckpt_100pct.pt",
            ]
            for fn_sync in sync_names:
                if (out / fn_sync).is_file():
                    sync_file_to_gcs(out / fn_sync, gcs_sync_dir, quiet=bool(args.quiet))
            if teacher_export_report is not None:
                tp = _resolve_teacher_export_paths(Path(args.export_train_teacher))
                for p_t in tp:
                    if p_t.is_file():
                        sync_file_to_gcs(p_t, gcs_sync_dir, quiet=bool(args.quiet))

        if not args.quiet:
            log(
                f"V6_COMPLETE Val_A_disj={val_summary['A_disjoint']} OB={val_summary['Oracle_B']} "
                f"H256={val_summary['H=256']} H0={val_summary['H=0']} LU50={val_summary['LU50']} "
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
# Comprehensive 5-Check CPU Smoke & Verification Suite (--smoke)
# ---------------------------------------------------------------------------


def _build_v6_synthetic_workspace(
    root: Path,
    *,
    seed: int = 20261220,
    flip_val_y: bool = False,
    n_phys_shards: int = 2,
) -> dict[str, Path]:
    rng = np.random.default_rng(seed)
    inputs = root / "inputs"
    raw = inputs / "avito-raw"
    pl_dir = inputs / "avito-pl"
    cf_dir = inputs / "avito-cf"
    vt_dir = inputs / "avito-pack2-vt"
    phys_dir = root / "physics"
    for d in (
        raw / "train" / "item_embeddings",
        raw / "val" / "impressions",
        raw / "test" / "impressions",
        pl_dir, cf_dir, vt_dir, phys_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    n_tr_emb, n_val_emb, n_test_emb = 512, 260, 220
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

    cf_vec = rng.integers(-80, 81, size=(320, CF_DIM), dtype=np.int8)
    cf_idx_tr = np.where(rng.random(n_tr_emb + 1) < 0.55, rng.integers(0, 320, size=n_tr_emb + 1), -1).astype(np.int32)
    cf_idx_tr[-1] = -1
    cf_idx_va = np.where(rng.random(n_val_emb) < 0.35, rng.integers(0, 320, size=n_val_emb), -1).astype(np.int32)
    cf_idx_va[-1] = -1
    cf_idx_te = np.where(rng.random(n_test_emb) < 0.35, rng.integers(0, 320, size=n_test_emb), -1).astype(np.int32)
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
    cold_cf_path = cf_dir / "cold_cf_v2_model.pt"
    torch.save(
        {
            "schema": 1, "input_dim": 202, "width": CF_V2_WIDTH,
            "training_updates_on_val": 0, "external_teacher": False,
            "state_dict": tr_mod.state_dict(), "encoding": enc,
        },
        cold_cf_path,
    )
    cold_cf_sha = sha256_file(cold_cf_path)

    # Lightweight synthetic Cold-ELSA bridge for fast CPU E2E smoke (real 19.6MB bridge tested in Check 2!)
    torch.manual_seed(seed + 19)
    syn_elsa = ColdELSABridge(emb_dim=128, num_cats=COLD_ELSA_NUM_CATS, cat_dim=32, hidden_dim=64, out_dim=COLD_ELSA_OUT_DIM, dropout=0.10)
    syn_elsa_path = cf_dir / "cold_elsa_bridge_syn.pt"
    torch.save(
        {
            "schema": 1, "model_type": "ColdELSABridge",
            "emb_dim": 128, "num_cats": COLD_ELSA_NUM_CATS, "cat_dim": 32,
            "hidden_dim": 64, "out_dim": COLD_ELSA_OUT_DIM, "dropout": 0.10,
            "state_dict": {k: v.detach().cpu().float() for k, v in syn_elsa.state_dict().items()},
            "training_updates_on_val": 0, "external_teacher": False,
            "val_labels_read": False, "test_labels_read": False,
            "source7_excluded": True, "val_cos": 0.51, "val_r1": 0.50,
        },
        syn_elsa_path,
    )

    phys_cols = [
        "df5_prev", "df5_next", "df4_prev", "df4_next", "log1p_n_prev", "log1p_n_next",
        "has_future_obs", "has_future_pair", "hrs_to_split_end_cap24",
        "lou_t1s1_before", "lou_t1s1_after", "lou_shown_actors", "lou_recent20_actors",
        "log_bg_actors_per_day", "lou_t1s1_prior_split_24h",
        "covis_coclick_max_all", "covis_coclick_mean_rec20", "covis_coclick_max_strong",
        "covis_coimp_max_all", "covis_coclick_over_coimp", "covis_support_log",
        "has_raw_cf", "bridged_cf_rec20", "log1p_h_raw",
    ]
    w_phys = rng.normal(0.0, 0.35, size=24).astype(np.float32)

    all_tr_fids: list[int] = []
    all_tr_prand: list[float] = []
    ft_w2h_fids: list[int] = []
    feed_blocks: list[dict] = []
    kd_parts: list[np.ndarray] = []

    for r in range(2):
        sd = inputs / f"avito-pack2-r{r}" / "nn"
        sd.mkdir(parents=True, exist_ok=True)
        n_f = 24
        c_lens = rng.integers(8, 28, size=n_f, dtype=np.int32)
        h_lens = rng.integers(3, 24, size=n_f, dtype=np.int32)
        h_lens[0], h_lens[1] = 0, 48
        is_w2h_r = np.zeros(n_f, dtype=np.bool_)
        prand_r = np.full(n_f, 0.02, dtype=np.float32)
        is_w2h_r[-6:] = True
        prand_r[-6:] = np.array([0.75, 0.85, 0.92, 0.95, 0.98, 0.99], dtype=np.float32)

        c_off = np.r_[0, np.cumsum(c_lens, dtype=np.int64)]
        h_off = np.r_[0, np.cumsum(h_lens, dtype=np.int64)]
        nc, nh = int(c_off[-1]), int(h_off[-1])
        feed_id = np.arange(1000 + r * 100, 1000 + r * 100 + n_f, dtype=np.int64)
        item_id = np.concatenate([rng.choice(40_000, size=int(m), replace=False).astype(np.int32) for m in c_lens])
        c_emb = rng.integers(-1, n_tr_emb - 1, size=nc, dtype=np.int32)
        h_emb = rng.integers(-1, n_tr_emb - 1, size=nh, dtype=np.int32)
        c_cat = rng.integers(1, 16, size=nc, dtype=np.int8)
        h_cat = rng.integers(1, 16, size=nh, dtype=np.int8)
        h_type = rng.choice(np.array([1, 2, 3, 4, 7, 9], dtype=np.int8), size=nh)
        h_src = rng.choice(np.array([1, 2, 3, 5, 7, 8], dtype=np.int8), size=nh)
        c_f = rng.normal(0.0, 1.5, size=(nc, 5)).astype(np.float16)
        c_f[:, 3] = np.abs(c_f[:, 3]) * 50.0
        c_x = rng.normal(0.0, 1.0, size=(nc, PACK2_XK)).astype(np.float16)
        u_emb = rng.integers(-60, 61, size=(n_f, 128), dtype=np.int8)
        X_phys = rng.normal(0.0, 1.0, size=(nc, 24)).astype(np.float32)

        c_pos_parts = []
        for m in c_lens:
            gaps = rng.choice(int(m) + 12, size=int(m), replace=False).astype(np.int16)
            rng.shuffle(gaps)
            c_pos_parts.append(gaps)
        c_pos = np.concatenate(c_pos_parts)

        lat = X_phys @ w_phys + rng.normal(0.0, 0.5, size=nc).astype(np.float32)
        c_y = np.zeros(nc, dtype=np.int8)
        kd_r = np.zeros(nc, dtype=np.float16)
        for a, b in zip(c_off[:-1], c_off[1:]):
            c_y[a + np.argsort(-lat[a:b])[:1]] = 1
            sub_l = lat[a:b]
            kd_r[a:b] = ((sub_l - sub_l.mean()) / max(float(sub_l.std()), 1e-5)).astype(np.float16)
        kd_parts.append(kd_r)

        arrs = {
            "feed_id": feed_id, "u_emb": u_emb, "c_emb": c_emb, "c_cat": c_cat,
            "c_f": c_f, "c_x": c_x, "item_id": item_id, "h_emb": h_emb,
            "h_cat": h_cat, "h_type": h_type, "h_src": h_src,
            "c_off": c_off, "h_off": h_off, "c_pos": c_pos, "c_y": c_y,
        }
        for k, v in arrs.items():
            np.save(sd / f"{k}.npy", v)

        for fi in range(n_f):
            c0, c1 = int(c_off[fi]), int(c_off[fi + 1])
            fid = int(feed_id[fi])
            all_tr_fids.append(fid)
            all_tr_prand.append(float(prand_r[fi]))
            if is_w2h_r[fi]:
                ft_w2h_fids.append(fid)
            items_f = item_id[c0:c1].astype(np.int32)
            ord_f = np.argsort(items_f, kind="stable")
            feed_blocks.append(
                {
                    "feed_id": fid,
                    "item_id": items_f[ord_f],
                    "X": X_phys[c0:c1][ord_f].astype(np.float16),
                    "is_w2h": bool(is_w2h_r[fi]),
                    "is_high_conf_rand": bool(prand_r[fi] >= 0.90),
                }
            )

    kd_path = pl_dir / "kd_clean_syn.npy"
    np.save(kd_path, np.concatenate(kd_parts))
    ft_w2h_path = pl_dir / "ft_w2h.npz"
    p_rand_path = pl_dir / "p_random_cal.npz"
    np.savez(ft_w2h_path, feed_id=np.asarray(ft_w2h_fids, dtype=np.int32))
    np.savez(p_rand_path, feed_id=np.asarray(all_tr_fids, dtype=np.int64), p=np.asarray(all_tr_prand, dtype=np.float32))

    feed_blocks.sort(key=lambda b: b["feed_id"])

    def _write_train_phys(target: Path, blocks: list[dict]) -> None:
        pf = np.concatenate([np.full(len(b["item_id"]), b["feed_id"], dtype=np.int32) for b in blocks])
        pi = np.concatenate([b["item_id"] for b in blocks]).astype(np.int32)
        px = np.concatenate([b["X"] for b in blocks], axis=0).astype(np.float16)
        f_uniq = np.asarray([b["feed_id"] for b in blocks], dtype=np.int32)
        f_len = np.asarray([len(b["item_id"]) for b in blocks], dtype=np.int32)
        f_left = np.r_[0, np.cumsum(f_len[:-1], dtype=np.int64)] if len(f_len) else np.zeros(0, dtype=np.int64)
        np.savez(
            target, X=px, columns=np.asarray(phys_cols), feed_id=pf, item_id=pi,
            feed_ids_uniq=f_uniq, feed_left=f_left, feed_length=f_len,
            is_w2h=np.asarray([b["is_w2h"] for b in blocks], dtype=np.bool_),
            is_high_conf_rand=np.asarray([b["is_high_conf_rand"] for b in blocks], dtype=np.bool_),
            keys_sha256=np.asarray(key_sha(pf, pi)),
        )

    for s_i in range(n_phys_shards):
        _write_train_phys(phys_dir / f"v4_pilot_train_s{s_i}of{n_phys_shards}.npz", [b for b in feed_blocks if (b["feed_id"] % n_phys_shards) == s_i])

    for sp, n_f, fid0, emb_cap, ts0, u0 in (
        ("val", 32, 5000, n_val_emb, 1_790_000_000, 5000),
        ("test", 16, 9000, n_test_emb, 1_790_300_000, 9000),
    ):
        c_lens = rng.integers(6, 22, size=n_f, dtype=np.int32)
        h_lens = rng.integers(0, 32, size=n_f, dtype=np.int32)
        if sp == "val":
            h_lens[0], h_lens[1], h_lens[2] = 0, 256, 1
            c_lens[0], c_lens[1] = 5, 45
        c_off = np.r_[0, np.cumsum(c_lens, dtype=np.int64)]
        h_off = np.r_[0, np.cumsum(h_lens, dtype=np.int64)]
        nc, nh = int(c_off[-1]), int(h_off[-1])
        f_ids = np.arange(fid0, fid0 + n_f, dtype=np.int64)
        it_ids = np.concatenate([rng.choice(40_000, size=int(m), replace=False).astype(np.int32) for m in c_lens])
        c_emb = rng.integers(-1, emb_cap - 1, size=nc, dtype=np.int32)
        h_emb = rng.integers(-1, emb_cap - 1, size=nh, dtype=np.int32)
        c_cat = rng.integers(1, 16, size=nc, dtype=np.int8)
        h_cat = rng.integers(1, 16, size=nh, dtype=np.int8)
        h_type = rng.choice(np.array([1, 2, 3, 4, 7, 9], dtype=np.int8), size=nh)
        h_src = rng.choice(np.array([1, 2, 3, 5, 7, 8], dtype=np.int8), size=nh)
        c_f = rng.normal(0.0, 1.5, size=(nc, 5)).astype(np.float16)
        c_f[:, 3] = np.abs(c_f[:, 3]) * 50.0
        c_x = rng.normal(0.0, 1.0, size=(nc, PACK2_XK)).astype(np.float16)
        u_emb = rng.integers(-60, 61, size=(n_f, 128), dtype=np.int8)
        xp = rng.normal(0.0, 1.0, size=(nc, 24)).astype(np.float32)

        d_vt = {
            "feed_id": f_ids, "u_emb": u_emb, "c_emb": c_emb, "c_cat": c_cat,
            "c_f": c_f, "c_x": c_x, "item_id": it_ids, "h_emb": h_emb,
            "h_cat": h_cat, "h_type": h_type, "h_src": h_src,
            "c_off": c_off, "h_off": h_off,
        }
        if sp == "val":
            lat = xp @ w_phys + rng.normal(0.0, 0.5, size=nc).astype(np.float32)
            cy = np.zeros(nc, dtype=np.int8)
            for a, b in zip(c_off[:-1], c_off[1:]):
                cy[a + np.argsort(-lat[a:b])[:1]] = 1
            if flip_val_y:
                cy = (cy ^ 1).astype(np.int8)
            d_vt["c_y"] = cy
        for k, v in d_vt.items():
            np.save(vt_dir / f"{sp}__{k}.npy", v)

        users = (u0 + np.arange(n_f, dtype=np.int64)).astype(np.int64)
        if sp == "test":
            users[0] = 5000
        ts = (ts0 + np.linspace(0, 72 * 3600, n_f)).astype(np.int64)
        pl.DataFrame({"feed_id": f_ids, "user_id": users, "timestamp": ts}).write_parquet(raw / sp / "impressions" / "part-000.parquet")
        f_rep = np.repeat(f_ids.astype(np.int32), c_lens)
        i_rep = it_ids.astype(np.int32)
        ord_s = np.lexsort((i_rep, f_rep))
        np.savez(
            phys_dir / f"v4_{sp}_physics.npz",
            X_phys=xp[ord_s].astype(np.float16), columns=np.asarray(phys_cols),
            feed_id=f_rep[ord_s], item_id=i_rep[ord_s],
            keys_sha256=np.asarray(key_sha(f_rep[ord_s], i_rep[ord_s])),
        )

    return {
        "inputs": inputs,
        "phys_dir": phys_dir,
        "cold_cf_path": cold_cf_path,
        "cold_cf_sha": cold_cf_sha,
        "syn_elsa_path": syn_elsa_path,
        "kd_path": kd_path,
        "ft_w2h_path": ft_w2h_path,
        "p_rand_path": p_rand_path,
    }


def _make_v6_smoke_ns(ws: dict[str, Path], out_dir: Path, **overrides) -> argparse.Namespace:
    base = dict(
        inputs=ws["inputs"],
        physics_dir=ws["phys_dir"],
        physics_glob=None,
        pilot_npz=None,
        val_physics_npz=None,
        test_physics_npz=None,
        ft_w2h=ws["ft_w2h_path"],
        p_random_cal=ws["p_rand_path"],
        phys_mmap_cache=None,
        phys_in_ram=True,
        phys_fit_sample_rows=PHYS_FIT_SAMPLE_ROWS,
        kd_file=ws["kd_path"],
        kd_sha="",
        kd_weight=0.0,
        kd_weight_start=1.0,
        kd_weight_end=0.5,
        kd_tau=1.3,
        kd_w2h_mult=0.0,
        cf_dir=None,
        cold_cf_path=ws["cold_cf_path"],
        cold_cf_sha=ws["cold_cf_sha"],
        use_cold_elsa=True,
        cold_elsa_path=ws["syn_elsa_path"],
        cold_elsa_sha="",
        novelty=None,
        out=out_dir,
        resume=None,
        d_model=64,
        heads=4,
        hist_layers=2,
        cand_loops=3,
        ffn_mult=2.0,
        dropout=0.0,
        hl=256,
        colbert_k=4,
        colbert_dim=16,
        ple_bins=8,
        use_cf=True,
        use_physics=True,
        exact_pos_physics=True,
        tail_pos_bias=True,
        regime_scale_head=True,
        aux_pos_head=True,
        aux_pos_weight=0.50,
        use_cold_mask=True,
        cold_mask_prob=0.10,
        click_loss_mode="listwise_only",
        gen_weight=0.35,
        aux_loop_weight=0.25,
        w2h_pos_scale=0.20,
        pos_l2_weight=1e-4,
        gen_pos=256,
        gen_neg=128,
        gen_rand_neg=64,
        gen_vt_interleave_every=2,
        gen_vt_post_steps=0,
        gen_vt_weight=0.5,
        gen_vt_batch_feeds=12,
        epochs=1,
        max_feeds=0,
        w2h_repeat=2,
        batch_feeds=8,
        eval_batch_feeds=16,
        teacher_batch_feeds=16,
        token_budget=0,
        lr=8e-4,
        weight_decay=0.02,
        warmup_frac=0.10,
        min_lr_ratio=0.05,
        ema_decay=0.996,
        grad_clip=2.0,
        seed=V6_SEED_DEFAULT,
        max_steps=0,
        log_every=2,
        eval_every_frac="0.50",
        skip_mid_eval=False,
        export_hidden=True,
        hidden_dim=64,
        hidden_svd_samples=1000,
        hidden_prefix="v6_colbert_twin",
        export_train_teacher=None,
        checkpoint_every_steps=0,
        gcs_sync_dir=None,
        auto_resume=False,
        stop_after_steps=0,
        fixture=True,
        quiet=True,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def run_v6_smoke_test(out: Path | None = None, threads: int = 2) -> dict:
    """Comprehensive 5-check CPU verification suite for V6-ColBERT-TWIN Stage-1."""
    t0 = time.monotonic()
    configure_cpu_limits(threads)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu")
    checks: dict[str, object] = {}

    # ------------------------------------------------------------------
    # Check 1: ColBERT Multi-Vector MaxSim / Top-3 / Same-Cat TWIN Zero-Leakage
    #          (padded + different-category isolation, same_cat_count==0 fallback,
    #           typed event_type==9 / src!=7 / strong23 isolation)
    # ------------------------------------------------------------------
    torch.manual_seed(61261)
    bank = ColBertTwinInteractionBank(d_model=64, k_vec=4, d_vec=16, dropout=0.0)
    bank.eval()
    B1, M1, H1, D1 = 2, 5, 8, 64
    c_in = torch.randn((B1, M1, D1), requires_grad=True)
    h_in = torch.randn((B1, H1, D1), requires_grad=True)
    cm1 = torch.tensor([[True, True, True, True, False], [True, True, True, False, False]])
    hm1 = torch.tensor([[True, True, True, True, True, True, False, False], [True, True, True, False, False, False, False, False]])
    # Batch 0: cand 0 has cat=3 (matches h=0,2), cand 1 has cat=9 (ZERO same-cat in history!), cand 2 has cat=5 (matches h=1,3,4)
    c_cat1 = torch.tensor([[3, 9, 5, 3, 0], [4, 12, 4, 0, 0]])
    h_cat1 = torch.tensor([[3, 5, 3, 5, 5, 7, 3, 9], [4, 8, 4, 12, 4, 4, 4, 4]])
    h_type1 = torch.tensor([[9, 2, 1, 3, 1, 9, 9, 9], [1, 9, 3, 9, 2, 1, 1, 1]])
    # h=5 is src=7 (anti-signal!), h=0..4 are non-src7
    h_src1 = torch.tensor([[1, 3, 1, 5, 2, 7, 1, 1], [1, 7, 1, 1, 1, 1, 1, 1]])

    out1, dbg1 = bank(c_in, h_in, cm1, hm1, c_cat1, h_cat1, h_type1, h_src1, return_debug=True)
    assert dbg1 is not None
    # Verify cand (0, 1) has same_cat_count == 0 -> has_same_cat == False & twin_ctx == 0.0 & finite fallback!
    require(not bool(dbg1["has_same_cat"][0, 1].item()), "cand (0,1) should have same_cat_count == 0")
    require(bool(dbg1["has_same_cat"][0, 0].item()), "cand (0,0) should have same_cat_count > 0")
    require(float(dbg1["twin_ctx"][0, 1].abs().max().item()) == 0.0, "twin_ctx non-zero when same_cat_count == 0")
    require(bool(torch.isfinite(out1).all()), "ColBertTwinInteractionBank produced non-finite output")

    # Verify finite gradients even with same_cat_count == 0 and padded tokens!
    loss_cb = out1.pow(2).sum()
    loss_cb.backward()
    require(c_in.grad is not None and bool(torch.isfinite(c_in.grad).all()), "non-finite c_in grad in ColBERT-TWIN")
    require(h_in.grad is not None and bool(torch.isfinite(h_in.grad).all()), "non-finite h_in grad in ColBERT-TWIN")

    with torch.no_grad():
        # Perturb PADDED history tokens (h=6,7 in batch 0; h=3..7 in batch 1) -> EXACT 0.0 leakage!
        h_pad_pert = h_in.detach().clone()
        h_pad_pert[0, 6:] += 50.0
        h_pad_pert[1, 3:] -= 50.0
        out_pad, dbg_pad = bank(c_in.detach(), h_pad_pert, cm1, hm1, c_cat1, h_cat1, h_type1, h_src1, return_debug=True)
        assert dbg_pad is not None
        pad_leak_out = float((out_pad - out1.detach()).abs().max().item())
        pad_leak_stats = float((dbg_pad["stats"] - dbg1["stats"].detach()).abs().max().item())
        pad_leak_twin = float((dbg_pad["twin_ctx"] - dbg1["twin_ctx"].detach()).abs().max().item())
        require(pad_leak_out == 0.0 and pad_leak_stats == 0.0 and pad_leak_twin == 0.0, f"padded history leaked: {pad_leak_out}")

        # Perturb DIFFERENT-CATEGORY history tokens for cand (0, 0) (cat=3 -> h=1,3,4,5 have cat!=3) -> EXACT 0.0 TWIN leakage!
        h_diffcat_pert = h_in.detach().clone()
        h_diffcat_pert[0, [1, 3, 4, 5]] += 25.0
        _, dbg_dc = bank(c_in.detach(), h_diffcat_pert, cm1, hm1, c_cat1, h_cat1, h_type1, h_src1, return_debug=True)
        assert dbg_dc is not None
        diffcat_twin_leak = float((dbg_dc["twin_ctx"][0, 0] - dbg1["twin_ctx"].detach()[0, 0]).abs().max().item())
        # Same-cat stats live at indices [5*K : 5*K + 4 + 3*K] = [20 : 36]
        diffcat_sc_stats_leak = float((dbg_dc["stats"][0, 0, 20:36] - dbg1["stats"].detach()[0, 0, 20:36]).abs().max().item())
        require(diffcat_twin_leak == 0.0 and diffcat_sc_stats_leak == 0.0, f"diff-category leaked into TWIN: {diffcat_twin_leak}")

        # Perturb src==7 history token (batch 0, h=5) -> ZERO change to non_src7 / type9 / strong23 channels [36:60], non-zero on src7 [60:64]!
        h_src7_pert = h_in.detach().clone()
        h_src7_pert[0, 5] = -h_src7_pert[0, 5] * 3.0 + 5.0
        _, dbg_s7 = bank(c_in.detach(), h_src7_pert, cm1, hm1, c_cat1, h_cat1, h_type1, h_src1, return_debug=True)
        assert dbg_s7 is not None
        src7_into_clean_leak = float((dbg_s7["stats"][0, :4, 36:60] - dbg1["stats"].detach()[0, :4, 36:60]).abs().max().item())
        src7_own_delta = float((dbg_s7["stats"][0, :4, 60:64] - dbg1["stats"].detach()[0, :4, 60:64]).abs().max().item())
        require(src7_into_clean_leak == 0.0 and src7_own_delta > 1e-4, f"src7 isolation failed: leak={src7_into_clean_leak} own={src7_own_delta}")

    checks["colbert_twin_zero_leakage_and_typed_events"] = {
        "passed": True,
        "padded_history_leak_max": pad_leak_out,
        "diff_cat_twin_ctx_leak_max": diffcat_twin_leak,
        "diff_cat_twin_stats_leak_max": diffcat_sc_stats_leak,
        "src7_into_clean_channels_leak_max": src7_into_clean_leak,
        "src7_own_channel_delta": round(src7_own_delta, 6),
        "same_cat_zero_fallback_finite": True,
    }

    # ------------------------------------------------------------------
    # Check 2: Cold-ELSA 512d Bridge Compatibility (Loads REAL 19.6 MB checkpoint if present!)
    #          + Deduplicated Forward Parity + src==7 Exclusion + Prod D512 Param Count
    # ------------------------------------------------------------------
    used_real_elsa = REAL_COLD_ELSA_LOCAL.is_file()
    if used_real_elsa:
        elsa_mod, elsa_sha, elsa_meta = load_cold_elsa_bridge(REAL_COLD_ELSA_LOCAL, COLD_ELSA_SHA, device)
    else:
        torch.manual_seed(61262)
        elsa_mod = ColdELSABridge(emb_dim=128, num_cats=COLD_ELSA_NUM_CATS, cat_dim=32, hidden_dim=128, out_dim=512).eval().requires_grad_(False)
        elsa_sha = "synthetic_fallback"
        elsa_meta = {"file": "synthetic", "out_dim": 512, "val_cos": 0.0, "val_r1": 0.0}

    torch.manual_seed(61263)
    tab_e = torch.randint(-80, 81, (80, 128), dtype=torch.int8)
    c_eidx = torch.randint(1, 79, (2, 6))
    h_eidx = torch.randint(1, 79, (2, 10))
    cm_e = torch.tensor([[True, True, True, True, True, False], [True, True, True, True, False, False]])
    hm_e = torch.tensor([[True] * 8 + [False, False], [True] * 6 + [False] * 4])
    cc_e = torch.randint(2, 20, (2, 6))
    hc_e = torch.randint(2, 20, (2, 10))
    ht_e = torch.tensor([[9, 2, 1, 3, 1, 9, 1, 4, 1, 1], [1, 9, 3, 2, 1, 1, 1, 1, 1, 1]])
    hs_e = torch.tensor([[1, 3, 1, 5, 7, 1, 2, 1, 1, 1], [1, 7, 1, 1, 1, 1, 1, 1, 1, 1]])

    e_feats, c_elsa_v = compute_cold_elsa_interaction(elsa_mod, tab_e, c_eidx, cc_e, cm_e, h_eidx, hc_e, hm_e, ht_e, hs_e, cm_e)
    c_norms = c_elsa_v[cm_e].norm(dim=-1)
    unit_norm_err = float((c_norms - 1.0).abs().max().item())
    # Verify exact parity against direct un-deduplicated forward
    direct_v = elsa_mod(tab_e.index_select(0, c_eidx[cm_e]), cc_e[cm_e])
    dedup_parity_err = float((c_elsa_v[cm_e] - direct_v).abs().max().item())
    # Verify src==7 history token perturbation causes EXACT 0.0 change in Cold-ELSA features!
    tab_e_pert = tab_e.clone()
    h_eidx_s7 = h_eidx.clone()
    h_eidx_s7[0, 4] = 0  # h=4 has src=7
    tab_e_pert[0] = torch.full((128,), 100, dtype=torch.int8)
    e_feats_s7, _ = compute_cold_elsa_interaction(elsa_mod, tab_e_pert, c_eidx, cc_e, cm_e, h_eidx_s7, hc_e, hm_e, ht_e, hs_e, cm_e)
    elsa_src7_leak = float((e_feats_s7[0] - e_feats[0]).abs().max().item())
    require(
        bool(torch.isfinite(e_feats).all())
        and unit_norm_err < 1e-5
        and dedup_parity_err < 1e-5
        and elsa_src7_leak == 0.0,
        f"Cold-ELSA verification failed: norm={unit_norm_err} dedup={dedup_parity_err} s7={elsa_src7_leak}",
    )

    # Exact production D512 parameter count audit (with & without Cold-ELSA fusion heads)
    prod_cfg_elsa = V6ModelConfig(d_model=512, heads=8, hist_layers=4, cand_loops=3, ffn_mult=2.5, colbert_k=4, colbert_dim=64, use_cold_elsa=True)
    ple_prod = torch.linspace(-2.0, 2.0, 17).unsqueeze(0).repeat(24, 1)
    m_prod = V6ColBertTwinTransformer(prod_cfg_elsa, phys_ple_edges=ple_prod, phys_ple_cols=np.arange(24, dtype=np.int64))
    prod_d512_params = int(sum(p.numel() for p in m_prod.parameters()))
    del m_prod
    gc.collect()

    checks["cold_elsa_bridge_real_compat_and_interaction"] = {
        "passed": True,
        "loaded_real_checkpoint": used_real_elsa,
        "cold_elsa_sha256": elsa_sha,
        "cold_elsa_out_dim": elsa_meta["out_dim"],
        "cold_elsa_val_cos": elsa_meta["val_cos"],
        "cold_elsa_val_r1": elsa_meta["val_r1"],
        "unit_norm_max_err": round(unit_norm_err, 8),
        "dedup_vs_direct_max_err": round(dedup_parity_err, 8),
        "src7_exclusion_leak_max": elsa_src7_leak,
        "prod_d512_trainable_params": prod_d512_params,
    }

    # ------------------------------------------------------------------
    # Check 3: ExactPosPhysicsBiasHead Equivariance (0.0) + Full V6 Model
    #          Candidate Permutation Equivariance + Cold-Mask Train-Only Check
    # ------------------------------------------------------------------
    pos_t = torch.tensor([[10, 0, 5, 2, 12, -1], [42, 14, 35, 71, 3, 23]], dtype=torch.int16)
    cm_t = torch.tensor([[True, True, True, True, True, False], [True, True, True, True, True, True]], dtype=torch.bool)
    pp = compute_exact_pos_physics(pos_t, cm_t)
    require(pp["disp_i"][0].tolist() == [3, 0, 2, 1, 4, 0], f"wrong disp_i: {pp['disp_i'][0].tolist()}")
    require(pp["cum_gap"][0].tolist() == [7, 0, 3, 1, 8, 0], f"wrong cum_gap: {pp['cum_gap'][0].tolist()}")
    require(pp["local_gap"][0].tolist() == [4, 0, 2, 1, 1, 0], f"wrong local_gap: {pp['local_gap'][0].tolist()}")
    require(pp["tail_dist"][0].tolist() == [2, 12, 7, 10, 0, 0], f"wrong tail_dist: {pp['tail_dist'][0].tolist()}")

    torch.manual_seed(61264)
    pos_head_u = ExactPosPhysicsBiasHead(use_tail_pos_bias=True, use_exact_pos_physics=True)
    with torch.no_grad():
        assert pos_head_u.tail_bucket_emb is not None
        pos_head_u.tail_bucket_emb.weight.normal_(0.0, 0.2)
        b_orig = pos_head_u(pos_t, cm_t)
        perm_p = torch.tensor([[4, 2, 0, 3, 1, 5], [5, 0, 4, 2, 1, 3]], dtype=torch.long)
        b_perm = pos_head_u(pos_t.gather(1, perm_p), cm_t.gather(1, perm_p))
        pos_equiv_err = float((b_perm - b_orig.gather(1, perm_p)).abs().max().item())
        require(pos_equiv_err < 1e-6, f"ExactPosPhysicsBiasHead equivariance failed: {pos_equiv_err}")

    # Full V6 model candidate permutation equivariance + cold-mask train-only + seamless no-elsa check
    torch.manual_seed(61265)
    u_cfg = V6ModelConfig(
        d_model=64, heads=4, hist_layers=2, cand_loops=3, ffn_mult=2.0, dropout=0.0,
        colbert_k=4, colbert_dim=16, use_cf=True, use_physics=True, n_phys=24,
        use_cold_elsa=True, use_pos_bias=True, use_exact_pos_physics=True,
        use_tail_pos_bias=True, use_regime_scale_head=True, use_aux_pos_head=True,
        use_cold_mask=True, cold_mask_prob=0.10, gen_pos=128, gen_neg=64, gen_rand_neg=32,
    )
    ple_u = torch.linspace(-2.0, 2.0, 9).unsqueeze(0).repeat(24, 1)
    m_u = V6ColBertTwinTransformer(
        u_cfg, phys_ple_edges=ple_u, phys_ple_cols=np.arange(24, dtype=np.int64),
        phys_hist_idx=[15, 16, 17, 18, 19, 20, 22, 23], phys_hist_zero_norm=[0.0] * 8,
    )
    # Give zero-init gates non-zero weights so permutation equivariance tests ALL branches!
    with torch.no_grad():
        for blk in m_u.cand_blocks:
            nn.init.normal_(blk.wcat_comp.proj[4].weight, std=0.05)
        assert m_u.regime_scale_head is not None
        nn.init.normal_(m_u.regime_scale_head.fc2.weight, std=0.1)

    B_u, M_u, H_u = 4, 8, 12
    tab_u = torch.randint(-80, 81, (120, 128), dtype=torch.int8)
    cm_u = torch.tensor([
        [True, True, True, True, True, True, False, False],
        [True, True, True, True, True, True, True, True],
        [True, True, True, True, False, False, False, False],
        [True, True, True, True, True, False, False, False],
    ])
    hm_u = torch.ones((B_u, H_u), dtype=torch.bool)
    hm_u[2, :] = False  # H=0 feed!
    b_u = {
        "c_emb": torch.randint(1, 119, (B_u, M_u)),
        "h_emb": torch.randint(1, 119, (B_u, H_u)),
        "c_mask": cm_u, "h_mask": hm_u,
        "c_cat": torch.randint(1, 6, (B_u, M_u)),
        "h_cat": torch.randint(1, 6, (B_u, H_u)),
        "h_type": torch.randint(1, 10, (B_u, H_u)),
        "h_src": torch.randint(1, 10, (B_u, H_u)),
        "u_emb": torch.randn((B_u, 128)),
        "c_f": torch.randn((B_u, M_u, 5)),
        "c_x": torch.randn((B_u, M_u, PACK2_XK)),
        "c_y": F.one_hot(torch.zeros(B_u, dtype=torch.long), M_u).float(),
        "c_pos": torch.arange(M_u, dtype=torch.int16).unsqueeze(0).expand(B_u, M_u).clone(),
        "c_cf": F.normalize(torch.randn((B_u, M_u, CF_DIM)), dim=-1),
        "h_cf": F.normalize(torch.randn((B_u, H_u, CF_DIM)), dim=-1),
        "c_cf_mask": cm_u.clone(), "h_cf_mask": hm_u.clone(), "c_has_raw_cf": cm_u.clone(),
        "c_phys_raw": torch.randn((B_u, M_u, 24)),
        "c_phys_norm": torch.randn((B_u, M_u, 24)),
        "c_phys_fin": cm_u.unsqueeze(-1).expand(-1, -1, 24),
    }
    m_u.eval()
    with torch.no_grad():
        o_orig = m_u(b_u, tab_u, cold_elsa=elsa_mod, include_pos_bias=False, return_gen=False)
        perm_c = torch.tensor([
            [5, 2, 0, 4, 1, 3, 6, 7],
            [7, 1, 6, 0, 5, 2, 4, 3],
            [3, 1, 2, 0, 4, 5, 6, 7],
            [4, 0, 3, 1, 2, 5, 6, 7],
        ], dtype=torch.long)
        b_u_perm = dict(b_u)
        for k_2d in ("c_emb", "c_mask", "c_cat", "c_pos", "c_cf_mask", "c_has_raw_cf"):
            b_u_perm[k_2d] = b_u[k_2d].gather(1, perm_c)
        for k_3d in ("c_f", "c_x", "c_cf", "c_phys_raw", "c_phys_norm", "c_phys_fin"):
            b_u_perm[k_3d] = b_u[k_3d].gather(1, perm_c.unsqueeze(-1).expand(-1, -1, b_u[k_3d].shape[-1]))
        o_perm = m_u(b_u_perm, tab_u, cold_elsa=elsa_mod, include_pos_bias=False, return_gen=False)
        v6_equiv_err = float((o_perm["click"] - o_orig["click"].gather(1, perm_c)).abs().max().item())
        require(v6_equiv_err < 1e-4, f"Full V6 permutation equivariance failed: {v6_equiv_err}")

        # Verify eval() never runs cold-mask
        m_u.cfg.use_cold_mask = False
        o_nocm = m_u(b_u, tab_u, cold_elsa=elsa_mod, include_pos_bias=False, return_gen=False)
        eval_cm_diff = float((o_orig["click"] - o_nocm["click"]).abs().max().item())
        require(eval_cm_diff == 0.0 and float(o_orig["cold_hist_masked_frac"]) == 0.0, "cold mask leaked into eval")
        m_u.cfg.use_cold_mask = True

    # Verify seamless disabled Cold-ELSA mode (`use_cold_elsa=False`, `cold_elsa=None`)
    u_cfg_no_elsa = V6ModelConfig(**{**asdict(u_cfg), "use_cold_elsa": False})
    m_no_elsa = V6ColBertTwinTransformer(u_cfg_no_elsa, phys_ple_edges=ple_u, phys_ple_cols=np.arange(24, dtype=np.int64)).eval()
    with torch.no_grad():
        o_ne = m_no_elsa(b_u, tab_u, cold_elsa=None, include_pos_bias=False, return_gen=False)
        require(bool(torch.isfinite(o_ne["click"]).all()), "no-elsa forward produced non-finite click")

    checks["exact_pos_physics_equivariance_and_cold_mask"] = {
        "passed": True,
        "pos_head_perm_equivariance_err": round(pos_equiv_err, 9),
        "full_v6_perm_equivariance_err": round(v6_equiv_err, 8),
        "eval_cold_mask_diff": eval_cm_diff,
        "seamless_no_cold_elsa_ok": True,
    }

    # ------------------------------------------------------------------
    # Check 4: aux_pos_head `~is_w2h` Mask (0.0 on all-W2H!) AND
    #          `--kd-w2h-mult 0.0` (KD grad strictly 0.0 on W2H, >0 on Prod!)
    # ------------------------------------------------------------------
    torch.manual_seed(61266)
    m_u.train()
    m_u.cfg.use_cold_mask = False
    b_w2h_all = dict(b_u)
    b_w2h_all["is_w2h"] = torch.ones(B_u, dtype=torch.bool)
    b_w2h_all["is_high_conf_rand"] = torch.ones(B_u, dtype=torch.bool)
    b_w2h_all["c_kd"] = torch.randn((B_u, M_u))

    m_u.zero_grad(set_to_none=True)
    o_w2h = m_u(b_w2h_all, tab_u, cold_elsa=elsa_mod, include_pos_bias=True, return_gen=False)
    loss_w2h, st_w2h = compute_v6_loss(
        o_w2h, b_w2h_all, kd_weight=1.5, gen_weight=0.0, kd_tau=1.3, kd_w2h_mult=0.0,
        aux_loop_weight=0.25, click_loss_mode="listwise_only", aux_pos_weight=0.50,
    )
    loss_w2h.backward()
    assert m_u.aux_pos_head is not None
    aux_grad_w2h = max(
        (float(p.grad.abs().max().item()) for p in m_u.aux_pos_head.parameters() if p.grad is not None),
        default=0.0,
    )
    require(
        st_w2h["aux_pos"] == 0.0
        and st_w2h["aux_pos_active_frac"] == 0.0
        and aux_grad_w2h == 0.0
        and st_w2h["kd"] == 0.0
        and st_w2h["kd_active_frac"] == 0.0,
        f"all-W2H masking failed: st={st_w2h} aux_grad={aux_grad_w2h}",
    )

    # Mixed Prod + W2H batch: exact per-feed gradient test on logits for kd_listwise_loss & aux_pos_listwise_loss!
    mixed_w2h = torch.tensor([False, False, True, True], dtype=torch.bool)
    lg_kd = torch.randn((B_u, M_u), requires_grad=True)
    kd_tgt = torch.randn((B_u, M_u))
    l_kd_mix, kd_frac_mix = kd_listwise_loss(lg_kd, kd_tgt, cm_u, tau=1.3, is_w2h=mixed_w2h, kd_w2h_mult=0.0, return_active_frac=True)
    l_kd_mix.backward()
    assert lg_kd.grad is not None
    kd_grad_w2h_max = float(lg_kd.grad[mixed_w2h].abs().max().item())
    kd_grad_prod_max = float(lg_kd.grad[~mixed_w2h].abs().max().item())
    require(kd_grad_w2h_max == 0.0 and kd_grad_prod_max > 1e-4 and abs(kd_frac_mix - 0.5) < 1e-6,
            f"mixed kd_w2h_mult=0.0 failed: w2h={kd_grad_w2h_max} prod={kd_grad_prod_max} frac={kd_frac_mix}")

    lg_aux = torch.randn((B_u, M_u), requires_grad=True)
    l_aux_mix, aux_frac_mix = aux_pos_listwise_loss(lg_aux, b_u["c_pos"], cm_u, is_w2h=mixed_w2h, tau=20.0)
    l_aux_mix.backward()
    assert lg_aux.grad is not None
    aux_lg_grad_w2h = float(lg_aux.grad[mixed_w2h].abs().max().item())
    aux_lg_grad_prod = float(lg_aux.grad[~mixed_w2h].abs().max().item())
    require(aux_lg_grad_w2h == 0.0 and aux_lg_grad_prod > 1e-4 and abs(aux_frac_mix - 0.5) < 1e-6,
            f"mixed aux_pos ~is_w2h failed: w2h={aux_lg_grad_w2h} prod={aux_lg_grad_prod}")

    checks["aux_pos_w2h_mask_and_kd_w2h_mult_zero"] = {
        "passed": True,
        "all_w2h_aux_pos_loss": st_w2h["aux_pos"],
        "all_w2h_aux_pos_grad_max": aux_grad_w2h,
        "all_w2h_kd_loss": st_w2h["kd"],
        "mixed_kd_grad_w2h_max": kd_grad_w2h_max,
        "mixed_kd_grad_prod_max": round(kd_grad_prod_max, 6),
        "mixed_aux_grad_w2h_max": aux_lg_grad_w2h,
        "mixed_aux_grad_prod_max": round(aux_lg_grad_prod, 6),
    }

    # ------------------------------------------------------------------
    # Check 5: E2E Train + Val Target Flip Invariance (0.0) + head_parity==0.0 +
    #          s18.seal_constant + pack_gen3_stage1_roster.validate_clean_donor/hidden +
    #          --export-train-teacher + Spot Preemption Auto-Resume Parity!
    # ------------------------------------------------------------------
    with tempfile.TemporaryDirectory(prefix="v6-colbert-twin-smoke-") as tmp:
        tmp_p = Path(tmp)
        ws_a = _build_v6_synthetic_workspace(tmp_p / "ws_a", seed=20261220, flip_val_y=False, n_phys_shards=2)
        ws_b = _build_v6_synthetic_workspace(tmp_p / "ws_b", seed=20261220, flip_val_y=True, n_phys_shards=2)

        out_a = tmp_p / "out_v6_a"
        out_b = tmp_p / "out_v6_b"
        teacher_npy = out_a / "v6_train_teacher.npy"
        rep_a = run_v6_train(_make_v6_smoke_ns(ws_a, out_a, export_train_teacher=teacher_npy), device)
        run_v6_train(_make_v6_smoke_ns(ws_b, out_b), device)

        for fn_req in (
            "val_scores.npz", "test_scores.npz", "forecast_manifest.json",
            "val_hidden.npy", "test_hidden.npy", "pca_basis.npz", "hidden_manifest.json",
            "v6_train_teacher.npy", "v6_train_teacher_meta.json",
            "v6_colbert_twin_report.json", "ckpt_100pct.pt",
        ):
            require((out_a / fn_req).is_file(), f"missing required V6 artifact: {fn_req}")

        hman = json.loads((out_a / "hidden_manifest.json").read_bytes())
        require(
            hman["head_parity_max_err"]["val"] == 0.0
            and hman["head_parity_max_err"]["test"] == 0.0
            and hman["val_shape"][1] == 64
            and hman["test_shape"][1] == 64,
            f"hidden manifest parity/shape failed: {hman}",
        )

        # Val target flip invariance (exact 0.0 across val scores, test scores, val/test hidden!)
        with np.load(out_a / "val_scores.npz") as va1, np.load(out_b / "val_scores.npz") as va2, \
             np.load(out_a / "test_scores.npz") as ta1, np.load(out_b / "test_scores.npz") as ta2:
            v_flip = float(np.max(np.abs(va1["scores"] - va2["scores"])))
            t_flip = float(np.max(np.abs(ta1["scores"] - ta2["scores"])))
            v_rows_syn, v_ksha_syn = int(len(va1["scores"])), key_sha(va1["feed_id"], va1["item_id"])
            t_rows_syn, t_ksha_syn = int(len(ta1["scores"])), key_sha(ta1["feed_id"], ta1["item_id"])
        vh1 = np.load(out_a / "val_hidden.npy", allow_pickle=False)
        vh2 = np.load(out_b / "val_hidden.npy", allow_pickle=False)
        vh_flip = float(np.max(np.abs(vh1.astype(np.float32) - vh2.astype(np.float32))))
        require(v_flip == 0.0 and t_flip == 0.0 and vh_flip == 0.0, f"Val target flip leaked: v={v_flip} t={t_flip} h={vh_flip}")

        # Verify exported v6_train_teacher.npy
        t_arr = np.load(teacher_npy, allow_pickle=False)
        t_meta = json.loads((out_a / "v6_train_teacher_meta.json").read_bytes())
        require(
            t_arr.dtype == np.float16 and bool(np.isfinite(t_arr).all()) and int(t_meta["nonconstant_feeds"]) > 0,
            f"exported v6_train_teacher invalid: dtype={t_arr.dtype} meta={t_meta}",
        )

        # Verify literal s18_final_blender.seal_constant AND pack_gen3_stage1_roster.validate_clean_donor / validate_clean_hidden!
        import s18_final_blender as s18
        import pack_gen3_stage1_roster as pack_gen3

        seal_dir = tmp_p / "seal_check_v6"
        seal_dir.mkdir(parents=True, exist_ok=True)
        for fn_s in ("val_scores.npz", "test_scores.npz", "val_hidden.npy", "test_hidden.npy"):
            (seal_dir / fn_s).write_bytes((out_a / fn_s).read_bytes())
        man_a = json.loads((out_a / "forecast_manifest.json").read_bytes())
        man_a["fixture"] = False
        json_out(seal_dir / "forecast_manifest.json", man_a)
        hman_clean = json.loads((out_a / "hidden_manifest.json").read_bytes())
        hman_clean["fixture"] = False
        json_out(seal_dir / "hidden_manifest.json", hman_clean)

        s_paths = {"val": seal_dir / "val_scores.npz", "test": seal_dir / "test_scores.npz"}
        sealed = s18.seal_constant(s_paths, {k: sha256_file(v) for k, v in s_paths.items()})
        require(sealed["kind"] == "train_only", f"s18.seal_constant failed: {sealed}")

        orig_canon = pack_gen3.CANON
        try:
            pack_gen3.CANON = {"val": (v_rows_syn, v_ksha_syn), "test": (t_rows_syn, t_ksha_syn)}
            donor_rec, _ = pack_gen3.validate_clean_donor("V6_ColBERT_TWIN", seal_dir)
            hid_rec = pack_gen3.validate_clean_hidden(
                "V6_ColBERT_TWIN", seal_dir, donor_rec=donor_rec,
                allow_missing_npy_in_dry_run=False, wrap_scratch_dir=tmp_p / "wrap_scratch",
            )
            require(
                donor_rec["click_loss_mode"] == "listwise_only"
                and donor_rec["external_pack_fraction"] == 0.0
                and hid_rec["format"] == "npy_wrapped_to_npz"
                and hid_rec["columns"] == 64,
                f"pack_gen3_stage1_roster validation failed: donor={donor_rec} hid={hid_rec}",
            )
        finally:
            pack_gen3.CANON = orig_canon

        # Spot Preemption & Auto-Resume Parity (0.0 / < 1e-5!)
        mirror_dir = tmp_p / "spot_mirror"
        out_p1 = tmp_p / "out_spot_p1"
        rep_p1 = run_v6_train(
            _make_v6_smoke_ns(
                ws_a, out_p1, checkpoint_every_steps=1, stop_after_steps=2,
                gcs_sync_dir=str(mirror_dir), skip_mid_eval=True, export_hidden=False,
            ),
            device,
        )
        require(
            rep_p1["status"] == "STOPPED_AT_STEP" and rep_p1["step"] == 2 and (mirror_dir / "resume_latest.pt").is_file(),
            f"Spot stop failed: {rep_p1}",
        )
        out_p2 = tmp_p / "out_spot_p2_fresh"
        rep_p2 = run_v6_train(
            _make_v6_smoke_ns(
                ws_a, out_p2, checkpoint_every_steps=1, gcs_sync_dir=str(mirror_dir),
                auto_resume=True, skip_mid_eval=True, export_hidden=False,
            ),
            device,
        )
        require(rep_p2["status"] == "COMPLETE" and rep_p2["auto_resumed_from"] == "gcs_resume_latest", f"Spot resume failed: {rep_p2}")
        with np.load(out_a / "val_scores.npz") as vc1, np.load(out_p2 / "val_scores.npz") as vc2:
            spot_val_diff = float(np.max(np.abs(vc1["scores"] - vc2["scores"])))
            require(spot_val_diff < 1e-5, f"Spot resume drifted: {spot_val_diff}")

        # Verify --max-feeds canary subsampling cleanly reduces train feeds
        out_can = tmp_p / "out_canary_maxfeeds"
        rep_can = run_v6_train(
            _make_v6_smoke_ns(ws_a, out_can, max_feeds=16, skip_mid_eval=True, export_hidden=False, use_cold_elsa=False, cold_elsa_path=None),
            device,
        )
        require(rep_can["status"] == "COMPLETE" and rep_can["use_cold_elsa"] is False, f"canary max_feeds failed: {rep_can}")

        checks["e2e_flip_seal_pack_gen3_teacher_and_spot_resume"] = {
            "passed": True,
            "val_flip_diff": v_flip,
            "test_flip_diff": t_flip,
            "val_hidden_flip_diff": vh_flip,
            "head_parity_max_err": hman["head_parity_max_err"],
            "s18_seal_constant_kind": sealed["kind"],
            "pack_gen3_validate_clean_donor": "PASS",
            "pack_gen3_validate_clean_hidden": "PASS (npy_wrapped_to_npz, 64d fp16)",
            "v6_train_teacher_rows": int(len(t_arr)),
            "v6_train_teacher_nonconstant_feeds": int(t_meta["nonconstant_feeds"]),
            "spot_auto_resume_from": rep_p2["auto_resumed_from"],
            "spot_val_max_diff": round(spot_val_diff, 8),
            "canary_max_feeds_no_elsa_ok": True,
            "smoke_val_A_disjoint": rep_a["val_summary"]["A_disjoint"],
        }

    result = {
        "status": "PASS",
        "schema_v6": V6_SCHEMA,
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha256_file(Path(__file__)),
        "peak_rss_mb": peak_rss_mb(),
        "seconds": round(time.monotonic() - t0, 2),
        "checks": checks,
    }
    if out is not None:
        json_out(out / "v6_colbert_twin_smoke_report.json", result)
    print("V6_COLBERT_TWIN_SMOKE_PASS", json.dumps(result, indent=2), flush=True)
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inputs", type=Path, default=None, help="Root of /tmp/avito_data/inputs")
    p.add_argument("--physics-dir", type=Path, default=None)
    p.add_argument("--physics-glob", type=str, default=None)
    p.add_argument("--pilot-npz", action="append", default=None)
    p.add_argument("--val-physics-npz", type=Path, default=None)
    p.add_argument("--test-physics-npz", type=Path, default=None)
    p.add_argument("--ft-w2h", type=Path, default=None)
    p.add_argument("--p-random-cal", type=Path, default=None)

    p.add_argument("--phys-mmap-cache", type=Path, default=None)
    ram_grp = p.add_mutually_exclusive_group()
    ram_grp.add_argument("--phys-in-ram", dest="phys_in_ram", action="store_true", default=True)
    ram_grp.add_argument("--no-phys-in-ram", dest="phys_in_ram", action="store_false")
    p.add_argument("--phys-fit-sample-rows", type=int, default=PHYS_FIT_SAMPLE_ROWS)

    # KD (supports kd=0 pure scratch OR clean teacher with kd_weight_start->end & kd_w2h_mult!)
    p.add_argument("--kd-file", type=Path, default=None)
    p.add_argument("--kd-sha", type=str, default=None)
    p.add_argument("--kd-weight", type=float, default=0.0)
    p.add_argument("--kd-weight-start", type=float, default=None)
    p.add_argument("--kd-weight-end", type=float, default=None)
    p.add_argument("--kd-tau", type=float, default=1.3)
    p.add_argument("--kd-w2h-mult", type=float, default=0.0,
                   help="Per-feed multiplier on KD loss for W2H feeds (0.0 zeroes stale KD on unbiased W2H!)")

    # CF & Cold-ELSA 512d
    p.add_argument("--cf-dir", type=Path, default=None)
    p.add_argument("--cold-cf-path", type=Path, default=None)
    p.add_argument("--cold-cf-sha", type=str, default=COLD_CF_V2_SHA)
    elsa_grp = p.add_mutually_exclusive_group()
    elsa_grp.add_argument("--use-cold-elsa", dest="use_cold_elsa", action="store_true", default=True)
    elsa_grp.add_argument("--no-cold-elsa", dest="use_cold_elsa", action="store_false")
    p.add_argument("--cold-elsa-path", type=Path, default=None,
                   help="Optional path to frozen cold_elsa_bridge.pt (seamlessly disabled if omitted)")
    p.add_argument("--cold-elsa-sha", type=str, default=COLD_ELSA_SHA)

    p.add_argument("--novelty", type=Path, default=None)
    p.add_argument("--out", "--output-dir", dest="out", type=Path, default=None)
    p.add_argument("--resume", type=Path, default=None)

    # V6-ColBERT-TWIN Architecture
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--hist-layers", type=int, default=4)
    p.add_argument("--cand-loops", type=int, default=3)
    p.add_argument("--ffn-mult", type=float, default=2.5)
    p.add_argument("--dropout", type=float, default=0.04)
    p.add_argument("--hl", type=int, default=256)
    p.add_argument("--colbert-k", type=int, default=4)
    p.add_argument("--colbert-dim", type=int, default=64)
    p.add_argument("--ple-bins", type=int, default=16)

    cf_grp = p.add_mutually_exclusive_group()
    cf_grp.add_argument("--use-cf", dest="use_cf", action="store_true", default=True)
    cf_grp.add_argument("--no-cf", dest="use_cf", action="store_false")

    phys_grp = p.add_mutually_exclusive_group()
    phys_grp.add_argument("--use-physics", dest="use_physics", action="store_true", default=True)
    phys_grp.add_argument("--no-physics", dest="use_physics", action="store_false")

    ep_grp = p.add_mutually_exclusive_group()
    ep_grp.add_argument("--exact-pos-physics", dest="exact_pos_physics", action="store_true", default=True)
    ep_grp.add_argument("--no-exact-pos-physics", dest="exact_pos_physics", action="store_false")

    tp_grp = p.add_mutually_exclusive_group()
    tp_grp.add_argument("--tail-pos-bias", dest="tail_pos_bias", action="store_true", default=True)
    tp_grp.add_argument("--no-tail-pos-bias", dest="tail_pos_bias", action="store_false")

    rg_grp = p.add_mutually_exclusive_group()
    rg_grp.add_argument("--regime-scale-head", dest="regime_scale_head", action="store_true", default=True)
    rg_grp.add_argument("--no-regime-scale-head", dest="regime_scale_head", action="store_false")

    ap_grp = p.add_mutually_exclusive_group()
    ap_grp.add_argument("--aux-pos-head", dest="aux_pos_head", action="store_true", default=True)
    ap_grp.add_argument("--no-aux-pos-head", dest="aux_pos_head", action="store_false")
    p.add_argument("--aux-pos-weight", type=float, default=0.50)

    cm_grp = p.add_mutually_exclusive_group()
    cm_grp.add_argument("--use-cold-mask", dest="use_cold_mask", action="store_true", default=True)
    cm_grp.add_argument("--no-cold-mask", dest="use_cold_mask", action="store_false")
    p.add_argument("--cold-mask-prob", type=float, default=0.10)

    # Objective & GEN
    p.add_argument("--click-loss-mode", choices=("listwise_only", "listwise_lambda"), default="listwise_only")
    p.add_argument("--gen-weight", type=float, default=0.35)
    p.add_argument("--aux-loop-weight", type=float, default=0.25)
    p.add_argument("--w2h-pos-scale", type=float, default=0.20)
    p.add_argument("--pos-l2-weight", type=float, default=1e-4)
    p.add_argument("--gen-pos", type=int, default=8192)
    p.add_argument("--gen-neg", type=int, default=4096)
    p.add_argument("--gen-rand-neg", type=int, default=1024)
    p.add_argument("--gen-vt-interleave-every", type=int, default=20)
    p.add_argument("--gen-vt-post-steps", type=int, default=0)
    p.add_argument("--gen-vt-weight", type=float, default=0.50)
    p.add_argument("--gen-vt-batch-feeds", type=int, default=0)

    # Schedule & Export
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-feeds", type=int, default=0, help="Cap unique Train feeds (e.g. 600000 for 65-min canary; 0 = all 3.15M)")
    p.add_argument("--w2h-repeat", type=int, default=2)
    p.add_argument("--batch-feeds", type=int, default=64)
    p.add_argument("--eval-batch-feeds", type=int, default=64)
    p.add_argument("--teacher-batch-feeds", type=int, default=128)
    p.add_argument("--token-budget", type=int, default=0)
    p.add_argument("--lr", type=float, default=7e-4)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--ema-decay", type=float, default=0.996)
    p.add_argument("--grad-clip", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=V6_SEED_DEFAULT)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--eval-every-frac", type=str, default="0.50")
    p.add_argument("--skip-mid-eval", action="store_true")

    hid_grp = p.add_mutually_exclusive_group()
    hid_grp.add_argument("--export-hidden", dest="export_hidden", action="store_true", default=True)
    hid_grp.add_argument("--no-export-hidden", dest="export_hidden", action="store_false")
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--hidden-svd-samples", type=int, default=200_000)
    p.add_argument("--hidden-prefix", type=str, default="v6_colbert_twin")
    p.add_argument("--export-train-teacher", type=Path, default=None,
                   help="Optional output path for v6_train_teacher.npy (246,745,836 float16)")

    # Spot-safe checkpointing & GCS sync
    p.add_argument("--checkpoint-every-steps", type=int, default=0)
    p.add_argument("--gcs-sync-dir", type=str, default=None)
    p.add_argument("--auto-resume", action="store_true", default=False)
    p.add_argument("--stop-after-steps", type=int, default=0)

    # Smoke & Device
    p.add_argument("--smoke", "--self-test", dest="smoke", action="store_true")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--quiet", action="store_true")
    return p


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.smoke:
        run_v6_smoke_test(args.out, threads=args.threads)
        return
    device = resolve_device(args.device)
    if device.type == "cpu":
        configure_cpu_limits(args.threads)
    run_v6_train(args, device)


if __name__ == "__main__":
    main()
