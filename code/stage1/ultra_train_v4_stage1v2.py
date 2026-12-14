"""Ultra Train v4 Stage-1 v2: Next-Generation Native Neural Trainer for M1-v2 and M2-v2.

Clean, self-contained evolution of ultra_train_v2.py implementing all 6 verified Stage-1 v2
upgrades for Slot-1 pure native neural ranking (0% external pack toward 0.410+ LB), with
optional opt-in --test-pl for Slot-2 or scoped ex01, optional 24-channel PhysAdapter24
(--phys-dir), --export-hidden (64d unsupervised PCA float16), exact 4-cell Train x CF
evaluation, and Vertex AI Spot A100 / Colab A100/L4 / Kaggle 2xT4 atomic resume + GCS sync:

  1. Stage1V2Patch (TailAwarePosBiasHead with exact M<=20 split for BOTH PROD and W2H):
     - Attached to the ranker module BEFORE optimizer creation.
     - Legacy model.pos_bias is strictly frozen & blocked (0.0) when --stage1-v2 is active.
     - Strictly bypassed & blocked (bit-exact 0.0 diff) at eval / Val / Test / teacher export.

  2. Per-Item Correlated Beta-Binomial Cold Mask (Beta(2.0, 2.35), mean ~0.46, std ~0.22):
     - Calls patch.candidate_cf(raw_cf, c_mask, has_raw_cf) right after native CF lookup
       and before candidate projection during training only.
     - Masks c_x[..., 0:5] (its2 Train item stats -> NaN) identically whenever raw CF is
       masked (or via patch.candidate_cf on non-CF M1), leaving c_x[..., 5:] and f1..f5
       bit-exact untouched; strictly inactive at eval.

  3. FullLambda@300 (K>=1) + RCR Click Loss:
     - Replaces legacy top_k=10 / K>=2 click loss with patch.click_loss(raw_scores, batch, is_w2h)
       = rcr_loss(bce_share=0.30) + 0.50 * full_lambda_ndcg(top_k=300) + 1e-4 * pos_l2.

  4. Detached Auxiliary Heads + dropout=0.06:
     - Applies configure_dropout(model, args.dropout) (default 0.06) on new runs.
     - Detaches trunk hidden before model.head2 via Stage1V2Patch.aux(head2, z) so auxiliary
       position/contrastive losses never distort ranking trunk representations.

  5. Linearly-Decaying KD (--kd-weight-start -> --kd-weight-end, e.g. 1.5 -> 0.0 or 0.0 -> 0.0):
     - Supports warm-start from existing M1/M2 donor checkpoints (--init-from-ckpt) OR clean
       from-scratch multi-epoch training on all 3.15M feeds.
     - Cleanly compatible with 24-channel PhysAdapter24 (--phys-dir; emb_drift strictly banned),
       --export-hidden (64d PCA float16), and exact 4-cell Train x CF reporting.

  6. Spot-Preemption Atomic Checkpointing + GCS Sync + SIGTERM Handler:
     - Exact v5_omninet.py safety pattern: --checkpoint-every-steps, --gcs-sync-dir,
       --auto-resume, --stop-after-steps, --soft-seconds, SIGTERM graceful checkpoint + sync,
       and bit-exact RNG/optimizer/scheduler/EMA/cursor resume.
"""

from __future__ import annotations

import argparse
import ast
import base64
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import gc
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from types import ModuleType, SimpleNamespace
import zlib

# Respect strict local PC CPU caps before importing numpy / polars / torch.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMBA_NUM_THREADS", "2")
os.environ.setdefault("POLARS_MAX_THREADS", "2")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

try:
    from ultra_stage1_v2_patch import (
        Stage1V2Patch,
        TailAwarePosBiasHead,
        cold_candidate_cf,
        configure_dropout,
        detached_aux_logits,
        full_lambda_ndcg,
        rcr_loss,
        stage1_click_loss,
    )
    STAGE1_PATCH_SOURCE = "ultra_stage1_v2_patch.py"
except ImportError:  # pragma: no cover - standalone container fallback mirror
    STAGE1_PATCH_SOURCE = "standalone_mirror"

    class TailAwarePosBiasHead(nn.Module):
        """Two independent tables for PROD and W2H. Use only in supervised training."""

        def __init__(self):
            super().__init__()
            self.position = nn.Parameter(torch.zeros(2, 5, 301))
            self.tail = nn.Parameter(torch.zeros(2, 2, 5, 5))
            self.register_buffer("width_bounds", torch.tensor([15, 20, 40, 100]), persistent=False)

        def forward(self, pos, mask, is_w2h, *, supervised=False):
            if not supervised:
                return self.position.new_zeros(mask.shape)
            if pos is None or pos.shape != mask.shape or is_w2h.shape != mask.shape[:1]:
                raise ValueError("Tail bias requires the observed positions and a domain per Train feed")
            width = mask.sum(1)
            bucket = torch.bucketize(width, self.width_bounds)
            actual = pos.long().masked_fill(~mask, 0)
            end = actual.amax(1, keepdim=True)
            dist = (end - actual).clamp(0, 4)
            domain = is_w2h.long()[:, None]
            pos_term = self.position[domain, bucket[:, None], actual.clamp(0, 300)]
            tail_term = self.tail[domain, (width <= 20).long()[:, None], bucket[:, None], dist]
            values = (pos_term + tail_term).masked_fill(~mask, 0.0)
            return (values - values.sum(1, keepdim=True) / width[:, None].clamp_min(1)).masked_fill(~mask, 0.0)

    def cold_candidate_cf(cf, valid, *, training, raw_known=None):
        """Hide raw CF independently per candidate, with correlated rates within a feed."""
        if not training:
            return cf, torch.zeros_like(valid)
        if cf.ndim != 3 or cf.shape[:2] != valid.shape or (raw_known is not None and raw_known.shape != valid.shape):
            raise ValueError("CF and its candidate masks must share B x M")
        a = torch.full((len(cf), 1), 2.0, dtype=torch.float32, device=cf.device)
        p = torch.distributions.Beta(a, torch.full_like(a, 2.35)).sample()
        eligible = valid & (cf.detach().ne(0).any(-1) if raw_known is None else raw_known)
        hidden = eligible & (torch.rand(valid.shape, device=cf.device) < p)
        return cf.masked_fill(hidden.unsqueeze(-1), 0.0), hidden

    def full_lambda_ndcg(logits, y, mask, *, top_k=300, item_weight=None):
        """Binary NDCG swap loss, with single-click feeds and all positions up to k."""
        with torch.autocast(logits.device.type, enabled=False):
            score = logits.float().masked_fill(~mask, 0.0)
            clicked = (y > 0) & mask
            other = (y <= 0) & mask
            count = clicked.sum(1)
            active = (count > 0) & other.any(1)
            if not active.any():
                return score.sum() * 0.0
            score, clicked, other, count = (x[active] for x in (score, clicked, other, count))
            width = score.shape[1]
            order = score.detach().masked_fill(~(clicked | other), -torch.inf).argsort(
                dim=1, descending=True, stable=True
            )
            pos = torch.arange(width, device=score.device)
            discount = (pos.float() + 2).log2().reciprocal().masked_fill(pos >= top_k, 0.0)
            gains = torch.empty_like(score).scatter_(1, order, discount.expand_as(score))
            selected = clicked.to(torch.int8).argsort(dim=1, descending=True, stable=True)[:, : int(count.max())]
            chosen = clicked.gather(1, selected)
            margin = score.gather(1, selected)[:, :, None] - score[:, None, :]
            delta = (gains.gather(1, selected)[:, :, None] - gains[:, None, :]).abs()
            if item_weight is not None:
                w = item_weight[active].float()
                delta = delta * (w.gather(1, selected)[:, :, None] * w[:, None, :]).sqrt()
            pair_loss = (F.softplus(-margin) * delta).masked_fill(~(chosen[:, :, None] & other[:, None, :]), 0.0)
            ideal = discount.cumsum(0)[count.clamp(max=min(top_k, width)) - 1]
            return (pair_loss.sum((1, 2)) / (count * ideal).clamp_min(1.0e-8)).mean()

    def rcr_loss(logits, y, mask, *, bce_share=0.30):
        """Binary BCE and click-list CE sharing the same logistic probability link."""
        with torch.autocast(logits.device.type, enabled=False):
            score = logits.float().masked_fill(~mask, 0.0)
            target = ((y > 0) & mask).float()
            count, width = target.sum(1), mask.sum(1)
            bce = F.binary_cross_entropy_with_logits(score, target, reduction="none")
            bce = ((bce * mask).sum(1) / width.clamp_min(1))[width > 0]
            bce = bce.mean() if len(bce) else score.sum() * 0.0
            active = count > 0
            if not active.any():
                return bce_share * bce
            log_prob = F.logsigmoid(score[active])
            log_mass = log_prob.masked_fill(~mask[active], -torch.inf).logsumexp(1)
            ce = log_mass - (target[active] * log_prob).sum(1) / count[active]
            return bce_share * bce + (1.0 - bce_share) * ce.mean()

    def detached_aux_logits(aux_head, hidden):
        return aux_head(hidden.detach())

    def configure_dropout(model, probability=0.06):
        for module in model.modules():
            if isinstance(module, nn.Dropout):
                module.p = probability
            if isinstance(module, nn.MultiheadAttention):
                module.dropout = probability

    def stage1_click_loss(scores, target, mask, *, bias_head=None, pos=None, is_w2h=None):
        bias = bias_head(pos, mask, is_w2h, supervised=True) if bias_head is not None else None
        adjusted = scores + bias if bias is not None else scores
        loss = rcr_loss(adjusted, target, mask) + 0.50 * full_lambda_ndcg(adjusted, target, mask)
        return loss if bias is None else loss + 1.0e-4 * bias.square().sum() / mask.sum().clamp_min(1)

    class Stage1V2Patch(nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = TailAwarePosBiasHead()

        def candidate_cf(self, raw_cf, mask, has_raw_cf):
            cf, dropped = cold_candidate_cf(raw_cf, mask, training=self.training, raw_known=has_raw_cf)
            return cf, has_raw_cf & ~dropped

        def v4_batch(self, batch):
            if not self.training or "c_cf" not in batch:
                return batch
            cf, known = self.candidate_cf(
                batch["c_cf"], batch["c_mask"], batch.get("c_raw_cf_mask", batch["c_cf_mask"])
            )
            dropped = batch.get("c_raw_cf_mask", batch["c_cf_mask"]) & ~known
            return {**batch, "c_cf": cf, "c_cf_mask": batch["c_cf_mask"] & ~dropped}

        def click_loss(self, raw_scores, batch, is_w2h):
            if not self.training:
                raise RuntimeError("Stage-1 position nuisance head is for supervised training only")
            return stage1_click_loss(
                raw_scores,
                batch["c_y"],
                batch["c_mask"],
                bias_head=self.bias,
                pos=batch["c_pos"],
                is_w2h=is_w2h,
            )

        @staticmethod
        def aux(aux_head, hidden):
            return detached_aux_logits(aux_head, hidden)


# ---------------------------------------------------------------------------
# Constants & Canonical Contracts
# ---------------------------------------------------------------------------

CANON = {
    "val": (1_389_971, "58b9e6c570b384c4396c9c5ba4dec5f7e878ddce3b01e84980c60f199bf5ed21"),
    "test": (2_904_806, "2b53b31ac75183d65f5020626f6edbd0fe17506b20d6c8a20bdf3e20fe966ff1"),
}
FOLD_SHA = "2d0bba8eb89d6b18dbb46797f6b63bb778bcc5d29f46b012cda989a11cf11c26"
G4_SHA = "83537389a2d048ba8138b6d3baf6a69011d6a2562e2713d871ad03be288fc0d7"
HISTORICAL_TEACHER = "kd_g4_gen_1411.npy"
NOVEL_SHA = "80be64ae1c87f82c9baa668cb8901e05c163dca62a7880be1183ec66c1c978bc"
CHECKPOINT_SCHEMA = "ultra_v4_stage1v2_v1"
FORECAST_MANIFEST = "forecast_manifest.json"
HIDDEN_MANIFEST = "s21_hidden_manifest.json"
ITS_COLS_COUNT = 5  # c_x[..., 0:5] = its2 Train item statistics
LAST_6H_SEC = 6 * 3600
FP16_SAFE_CLIP = 60000.0
HIDDEN_PCA_CHUNK_ROWS = 65536
HIDDEN_PCA_SEED = 21001
SUPERVISED_FIELDS = ("c_y", "c_pos", "c_kd", "is_w2h")
CELL_NAMES = ("Seen+CF", "Seen+NoCF", "Unseen+CF", "Unseen+NoCF")
BANNED_DRIFT_TOKENS = (
    "emb_drift",
    "drift_l2",
    "drift_log1p",
    "drift_changed",
    "drift_ge25",
    "drift_1mcos",
    "drift_dcos",
)

ARM_ALIASES = {
    "m1": "enhanced_film",
    "m1_v2": "enhanced_film",
    "m1-v2": "enhanced_film",
    "m2": "titan3_onetran_cf_film",
    "m2_v2": "titan3_onetran_cf_film",
    "m2-v2": "titan3_onetran_cf_film",
}
ARMS = (
    "enhanced_film",
    "titan3_onetran_cf_film",
    "titan3_onetran_film",
    "titan3_onetran_cf",
    "titan3_hstu_film",
    "titan3_hstu_cf",
)
MODEL_SIZES = ("d512", "d384", "d64")
KD_MODES = ("auto", "direct", "dual", "split")


# ---------------------------------------------------------------------------
# Basic Utilities, Integrity Helpers, Precision & GCS Sync
# ---------------------------------------------------------------------------


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def log(*args) -> None:
    print(f"[{time.strftime('%H:%M:%S')}]", *args, flush=True)


def canonical_arm(name: str) -> str:
    low = str(name).strip().lower()
    resolved = ARM_ALIASES.get(low, low)
    require(resolved in ARMS, f"unsupported --arm {name!r}; choose from {ARMS} or {tuple(ARM_ALIASES)}")
    return resolved


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
    return h.hexdigest()


def compatible_export_trainer_sha(digest: str) -> bool:
    """The replay-only change keeps the original parameter and inference contract."""
    current = Path(__file__)
    if digest == sha256_file(current):
        return True
    original = current.with_name("ultra_train_v4_stage1v2_legacy.py")
    return (digest == "006b12f10706182c8edd11589bc197483ef29642ebf5d850a9901cb598ad583a"
            and original.is_file() and sha256_file(original) == digest)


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


def assert_no_banned_drift_columns(columns: tuple[str, ...] | list[str]) -> None:
    """Hard gate: emb_drift is strictly forbidden anywhere in Stage-1 v2."""
    bad = [c for c in columns if any(tok in str(c).lower() for tok in BANNED_DRIFT_TOKENS)]
    require(len(bad) == 0, f"CRITICAL: banned emb_drift columns detected: {bad}")


def resolve_device(spec: str) -> torch.device:
    if spec == "cpu":
        return torch.device("cpu")
    if spec == "cuda":
        require(torch.cuda.is_available(), "--device cuda requested but CUDA is unavailable")
        return torch.device("cuda:0")
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def resolve_precision(device: torch.device, requested: str = "auto") -> str:
    require(requested in ("auto", "bf16", "fp16", "fp32"), f"unsupported precision: {requested!r}")
    if device.type == "cpu":
        if requested == "auto":
            return "fp32"
        require(requested != "fp16", "CPU does not support FP16 autocast training")
        if requested == "bf16":
            require(torch.amp.autocast_mode.is_autocast_available("cpu"), "CPU BF16 autocast unavailable")
        return requested
    with torch.cuda.device(device):
        try:
            native_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            native_bf16 = bool(torch.cuda.is_bf16_supported())
    if requested == "auto":
        return "bf16" if native_bf16 else "fp16"
    require(requested != "bf16" or native_bf16, "requested BF16 is not natively supported on this GPU")
    return requested


def autocast_ctx(device: torch.device, precision: str):
    if precision == "fp32":
        return nullcontext()
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device.type, dtype=dtype, enabled=True)


def linear_kd_weight(step: int, total_steps: int, start: float, end: float) -> float:
    """Linearly decay KD weight from start (step=1) to end (step=total_steps)."""
    require(math.isfinite(start) and math.isfinite(end) and start >= 0.0 and end >= 0.0, "invalid KD weights")
    if total_steps <= 1:
        return float(end)
    frac = min(1.0, max(0.0, float(step - 1) / float(total_steps - 1)))
    return float(start + (end - start) * frac)


def _snapshot_rng(device: torch.device) -> dict:
    np_st = np.random.get_state()
    return {
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "rng_numpy": (np_st[0], np_st[1].astype(np.int64).tolist(), int(np_st[2]), int(np_st[3]), float(np_st[4])),
        "rng_py": random.getstate(),
    }


def _restore_rng(snap: dict, device: torch.device) -> None:
    if snap.get("rng_torch") is not None:
        torch.set_rng_state(snap["rng_torch"])
    if device.type == "cuda" and snap.get("rng_cuda") is not None:
        torch.cuda.set_rng_state(snap["rng_cuda"], device)
    if snap.get("rng_numpy") is not None:
        ns = snap["rng_numpy"]
        np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), ns[2], ns[3], ns[4]))
    if snap.get("rng_py") is not None:
        random.setstate(snap["rng_py"])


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
                    log(f"S1V2_GCS_SYNC_WARN backend={cmd[0]} dest={dst_uri} err={exc}")
                return {"synced": False, "backend": cmd[0], "dest": dst_uri, "error": str(exc)}
        if not quiet:
            log(f"S1V2_GCS_SYNC_WARN no GCS client/gcloud/gsutil available for {dst_uri}")
        return {"synced": False, "dest": dst_uri, "error": "no_gcs_tool_available"}

    # Local mirror directory fallback (atomic copy)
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
            log(f"S1V2_SYNC_LOCAL_WARN dest={dst_spec} err={exc}")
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
                    log(f"S1V2_GCS_PULL_INFO src={src_uri} err={exc}")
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


def default_launcher() -> Path:
    for name in ("ultra_train_v3.py", "ultra_train_v2.py"):
        cand = HERE / name
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"neither ultra_train_v3.py nor ultra_train_v2.py found in {HERE}")


@contextmanager
def runtime_from(launcher: Path):
    """Unpack verified M1/M2 Ultra runtime bundle from ultra_train_v2.py or ultra_train_v3.py."""
    os.environ.setdefault("USERPROFILE", "/tmp")
    if os.name == "nt" and "resource" not in sys.modules:
        sys.modules["resource"] = ModuleType("resource")
    text = launcher.read_text(encoding="utf-8-sig")
    sealed = {
        line.partition("=")[0]: ast.literal_eval(line.partition("=")[2])
        for line in text.splitlines()
        if line.startswith(("FILES=", "HASHES="))
    }
    hashes = sealed["HASHES"]
    files = json.loads(zlib.decompress(base64.b64decode(sealed["FILES"])))
    require(
        hashes.keys() == files.keys() and "n45_ultra_runtime.py" in files and "n31_titan3.py" in files,
        f"incomplete Ultra source bundle: {launcher}",
    )
    with tempfile.TemporaryDirectory(prefix="ultra-v4-s1v2-rt-") as tmp:
        path = Path(tmp)
        for name, src in files.items():
            data = src.encode()
            require(
                bool(re.fullmatch(r"[a-zA-Z0-9_.-]+\.py", name)) and hashlib.sha256(data).hexdigest() == hashes[name],
                f"embedded source seal failed: {name}",
            )
            (path / name).write_bytes(data)
        sys.path.insert(0, tmp)
        bundled_mods = {Path(name).stem for name in files}
        stashed = {m: sys.modules.pop(m) for m in bundled_mods if m in sys.modules}
        existing = set(sys.modules)
        try:
            # Pre-bind critical runtime modules from the sealed bundle before any sibling import can mutate sys.path.
            import n31_titan3 as _preload_t3  # noqa: F401
            import n45_ultra_runtime as _preload_n45  # noqa: F401

            require(
                str(getattr(_preload_n45, "__file__", "")).startswith(tmp)
                and str(getattr(_preload_t3, "__file__", "")).startswith(tmp),
                "sealed runtime modules were shadowed by stale local files",
            )
            yield hashes
        finally:
            if tmp in sys.path:
                sys.path.remove(tmp)
            for name in list(set(sys.modules) - existing):
                if str(getattr(sys.modules[name], "__file__", "")).startswith(tmp):
                    del sys.modules[name]
            sys.modules.update(stashed)


# ---------------------------------------------------------------------------
# Optional 24-Channel Physics Adapter (Zero-Init, emb_drift Strictly Banned)
# ---------------------------------------------------------------------------


@dataclass
class RobustScaler:
    median: np.ndarray
    scale: np.ndarray
    clip: float = 6.0

    @classmethod
    def fit(cls, x_fit: np.ndarray, clip: float = 6.0, *, sample_rows: int = 200_000, seed: int = 251204) -> "RobustScaler":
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
        return {"median": self.median.tolist(), "scale": self.scale.tolist(), "clip": float(self.clip)}

    @classmethod
    def from_dict(cls, d: dict | None) -> "RobustScaler | None":
        if d is None:
            return None
        return cls(
            np.asarray(d["median"], dtype=np.float32),
            np.asarray(d["scale"], dtype=np.float32),
            float(d.get("clip", 6.0)),
        )


class PhysAdapter24(nn.Module):
    """Zero-init 24-channel physics adapter cleanly compatible with ultra_v2_phys_adapter.py."""

    def __init__(self, width: int, feed_z: bool = True, n_channels: int = 24):
        super().__init__()
        self.feed_z = bool(feed_z)
        self.n_channels = int(n_channels)
        size = (2 * self.n_channels) if self.feed_z else self.n_channels
        self.residual = nn.Sequential(
            nn.Linear(size, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, width),
        )
        self.phys_head = nn.Sequential(
            nn.Linear(width + size, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.gate = nn.Parameter(torch.zeros(()))
        self.alpha_phys = nn.Parameter(torch.zeros(()))

    def forward(self, h: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        residual = self.residual(p).to(h.dtype)
        adjusted = h + self.gate.tanh().to(h.dtype) * residual
        shift = self.phys_head(torch.cat((h, p.to(h.dtype)), dim=-1))
        return adjusted, self.alpha_phys.tanh().to(shift.dtype) * shift


def standardize_physics(
    raw: torch.Tensor, mask: torch.Tensor, scaler_tensors: tuple[torch.Tensor, torch.Tensor], feed_z: bool
) -> torch.Tensor:
    med, scale = scaler_tensors
    finite = torch.isfinite(raw) & mask.unsqueeze(-1)
    normalized = ((raw - med) / scale).clamp(-6.0, 6.0)
    base = torch.where(finite, normalized, 0.0)
    if not feed_z:
        return base
    observed = finite.sum(1, keepdim=True).clamp_min(1)
    mean = base.sum(1, keepdim=True) / observed
    centered = torch.where(finite, base - mean, 0.0)
    std = (centered.square().sum(1, keepdim=True) / observed).clamp_min(1.0e-6).sqrt()
    return torch.cat((base, (centered / std).clamp(-6.0, 6.0)), dim=-1)


def padded_physics(
    array: np.ndarray,
    starts: np.ndarray,
    lengths: np.ndarray,
    mask: torch.Tensor,
    scaler_tensors: tuple[torch.Tensor, torch.Tensor],
    feed_z: bool,
) -> torch.Tensor:
    n_cols = int(array.shape[1])
    padded = np.zeros((*mask.shape, n_cols), dtype=np.float32)
    for row, (start, count) in enumerate(zip(starts, lengths, strict=True)):
        padded[row, : int(count)] = array[int(start) : int(start) + int(count)]
    return standardize_physics(torch.from_numpy(padded).to(mask.device), mask, scaler_tensors, feed_z)


def resolve_penultimate_head(model: nn.Module) -> tuple[nn.Linear, str, int]:
    """Locate the exact scalar nn.Linear click head whose input is penultimate hidden [B, M, D]."""
    mega = getattr(model, "n31_head", None)
    if mega is not None:
        click = getattr(mega, "click", None)
        out_lin = getattr(click, "out", None)
        require(isinstance(out_lin, nn.Linear) and out_lin.out_features == 1, "MegaHead.click.out missing")
        return out_lin, "n31_head.click.out", int(out_lin.in_features)
    head = getattr(model, "head", None)
    require(isinstance(head, nn.Sequential) and len(head) >= 1, "model lacks n31_head and Sequential head")
    out_lin = head[-1]
    require(isinstance(out_lin, nn.Linear) and out_lin.out_features == 1, "model.head[-1] is not scalar Linear")
    return out_lin, f"head.{len(head) - 1}", int(out_lin.in_features)


# ---------------------------------------------------------------------------
# Stage-1 v2 Local Patch Extension (m_intercept) & Ranker Wrapper
# ---------------------------------------------------------------------------


class Stage1V2PatchWithIntercept(Stage1V2Patch):
    """Local Stage1V2Patch wrapper adding uncentered m_intercept(2, 5) without touching protected patch file.

    m_intercept[domain, m_bin] (domain in {0=PROD, 1=W2H}, m_bin in [<=15, 16..20, 21..40, 41..100, >100],
    clamped to [-4.0, 4.0]) is added ONLY during supervised training (strictly 0.0 at eval/inference).
    pos_l2 (1e-4) is applied ONLY to the zero-centered TailAwarePosBiasHead output, never to m_intercept.
    """

    def __init__(self):
        super().__init__()
        self.m_intercept = nn.Parameter(torch.zeros(2, 5))

    def intercept_term(
        self, mask: torch.Tensor, is_w2h: torch.Tensor | None, *, supervised: bool = False
    ) -> torch.Tensor:
        if not supervised:
            return self.m_intercept.new_zeros(mask.shape)
        if is_w2h is None or is_w2h.shape != mask.shape[:1]:
            raise ValueError("m_intercept requires a domain flag per Train feed")
        width = mask.sum(1)
        bucket = torch.bucketize(width, self.bias.width_bounds)
        domain = is_w2h.long()
        val = self.m_intercept[domain, bucket].clamp(-4.0, 4.0)[:, None]
        return val.expand_as(mask).masked_fill(~mask, 0.0)

    def click_loss(
        self, raw_scores: torch.Tensor, batch: dict[str, torch.Tensor], is_w2h: torch.Tensor
    ) -> torch.Tensor:
        if not self.training:
            raise RuntimeError("Stage-1 position nuisance head is for supervised training only")
        mask = batch["c_mask"]
        target = batch["c_y"]
        pos = batch["c_pos"]
        centered_bias = self.bias(pos, mask, is_w2h, supervised=True)
        intercept = self.intercept_term(mask, is_w2h, supervised=True)
        adjusted = raw_scores + centered_bias + intercept
        loss = rcr_loss(adjusted, target, mask) + 0.50 * full_lambda_ndcg(adjusted, target, mask)
        return loss + 1.0e-4 * centered_bias.square().sum() / mask.sum().clamp_min(1)


class Stage1V2Ranker(nn.Module):
    """Clean Stage-1 v2 owner wrapping M1/M2 Net + Stage1V2PatchWithIntercept + optional PhysAdapter24."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        stage1_v2: bool = True,
        use_cold_mask: bool = True,
        detach_aux: bool = True,
        dropout: float = 0.06,
        use_physics: bool = False,
        phys_feed_z: bool = True,
        phys_channels: int = 24,
    ):
        super().__init__()
        self.backbone = backbone
        self.stage1_v2 = bool(stage1_v2)
        self.use_cold_mask = bool(use_cold_mask)
        self.detach_aux = bool(detach_aux)
        self.dropout_rate = float(dropout)
        self.patch = Stage1V2PatchWithIntercept()
        self.use_physics = bool(use_physics)
        _, _, width = resolve_penultimate_head(self.backbone)
        self.penultimate_dim = int(width)
        self.phys_adapter = PhysAdapter24(width, feed_z=phys_feed_z, n_channels=phys_channels) if self.use_physics else None

        # Upgrade #4: configure dropout on all nn.Dropout and nn.MultiheadAttention modules.
        configure_dropout(self.backbone, self.dropout_rate)

        # Upgrade #1 & #2: disable legacy pos_bias & whole-batch cold_p when Stage-1 v2 is active.
        if self.stage1_v2:
            self.backbone.cold_p = 0.0
            if hasattr(self.backbone, "pos_bias") and self.backbone.pos_bias is not None:
                self.backbone.pos_bias.requires_grad_(False)
            if hasattr(self.backbone, "pos_bias_r") and self.backbone.pos_bias_r is not None:
                self.backbone.pos_bias_r.requires_grad_(False)
        else:
            for p in self.patch.parameters():
                p.requires_grad_(False)

    def apply_cold_mask(
        self,
        batch: dict[str, torch.Tensor],
        *,
        table: torch.Tensor | None = None,
        cold_bridge: nn.Module | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, float]:
        """Upgrade #2 + Level-3 Cold-CF v2 Bridge Alignment on cold-masked Train rows.

        Active during training ONLY. Calls self.patch.candidate_cf(...) right after native CF
        lookup and before candidate projection:
          - If cold_bridge is provided (and table is available), substitutes frozen cold_bridge
            predictions (under torch.no_grad(), exact eval normalization/inputs) into c_cf on
            cold-masked rows with c_cf_mask=True (where valid), c_has_raw_cf=False, while STILL
            masking c_x[..., 0:5] (its2 -> NaN) and leaving c_x[..., 5:] & f1..f5 untouched.
          - Without cold_bridge, falls back to zeroing c_cf and setting c_cf_mask=False on
            cold-masked rows (and masking c_x[..., 0:5] -> NaN).
        Strictly inactive at eval.
        """
        cm = batch["c_mask"]
        if not (self.training and self.stage1_v2 and self.use_cold_mask):
            return batch, torch.zeros_like(cm), 0.0

        prepared = dict(batch)
        if "c_cf" in prepared and "c_cf_mask" in prepared:
            raw_cf = prepared["c_cf"]
            has_raw_cf = prepared.get("c_has_raw_cf", prepared["c_cf_mask"])
            new_cf, kept_raw = self.patch.candidate_cf(raw_cf, cm, has_raw_cf)
            dropped = has_raw_cf & ~kept_raw
            if cold_bridge is not None and table is not None and bool(dropped.any()):
                drop_idx = torch.nonzero(dropped.reshape(-1), as_tuple=False).squeeze(-1)
                device = cm.device
                try:
                    use_bf16 = device.type == "cuda" and bool(torch.cuda.is_bf16_supported(including_emulation=False))
                except TypeError:
                    use_bf16 = device.type == "cuda" and bool(torch.cuda.is_bf16_supported())
                with torch.no_grad():
                    emb_rows = prepared["c_emb"].reshape(-1).index_select(0, drop_idx)
                    item_emb = table.index_select(0, emb_rows)
                    cats = prepared["c_cat"].reshape(-1).index_select(0, drop_idx)
                    nums = (
                        prepared["c_f"].reshape(-1, 5).index_select(0, drop_idx)
                        if "c_f" in prepared
                        else torch.full((len(drop_idx), 5), float("nan"), device=device)
                    )
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        predicted = cold_bridge(item_emb, cats, nums)
                    finite = torch.isfinite(predicted).all(dim=1)
                    pred = torch.where(finite[:, None], predicted.float(), 0.0)
                    norms = torch.linalg.vector_norm(pred, dim=1)
                    enabled = finite & (norms > 1.0e-8)
                    pred = F.normalize(pred, dim=1, eps=1.0e-8).masked_fill(~enabled[:, None], 0.0)
                cf_out = new_cf.float().clone()
                cf_out.reshape(-1, cf_out.shape[-1]).index_copy_(0, drop_idx, pred.to(cf_out.dtype))
                cf_mask_out = prepared["c_cf_mask"].clone()
                cf_mask_out.view(-1).index_copy_(0, drop_idx, enabled)
                prepared["c_cf"] = cf_out
                prepared["c_cf_mask"] = cf_mask_out
                prepared["c_has_raw_cf"] = kept_raw
                if "c_cf_bridge_mask" in prepared:
                    bm = prepared["c_cf_bridge_mask"].clone()
                    bm.view(-1).index_copy_(0, drop_idx, enabled)
                    prepared["c_cf_bridge_mask"] = bm
            else:
                prepared["c_cf"] = new_cf
                prepared["c_cf_mask"] = prepared["c_cf_mask"] & ~dropped
                if "c_has_raw_cf" in prepared:
                    prepared["c_has_raw_cf"] = kept_raw
            eligible = cm & has_raw_cf
        elif "c_x" in prepared and prepared["c_x"].shape[-1] >= ITS_COLS_COUNT:
            # Non-CF arm (M1): exercise identical Beta(2.0, 2.35) cold mask via patch.candidate_cf on its2 cols.
            its = prepared["c_x"][..., :ITS_COLS_COUNT]
            has_its = cm & torch.isfinite(its).any(dim=-1)
            _, kept_its = self.patch.candidate_cf(torch.nan_to_num(its, 0.0), cm, has_its)
            dropped = has_its & ~kept_its
            eligible = has_its
        else:
            return prepared, torch.zeros_like(cm), 0.0

        if "c_x" in prepared and prepared["c_x"].shape[-1] >= ITS_COLS_COUNT and bool(dropped.any()):
            cx = prepared["c_x"].clone()
            cx[..., :ITS_COLS_COUNT] = cx[..., :ITS_COLS_COUNT].masked_fill(dropped.unsqueeze(-1), float("nan"))
            prepared["c_x"] = cx

        elig_n = int(eligible.sum().item())
        cold_frac = float(dropped.float().sum().item() / max(elig_n, 1))
        return prepared, dropped, cold_frac

    def _chunk_train_outputs(
        self,
        part_batch: dict[str, torch.Tensor],
        table: torch.Tensor,
        part_phys: torch.Tensor | None,
        *,
        compute_aux: bool = True,
    ) -> tuple[torch.Tensor, ...]:
        backbone = self.backbone
        hooks = []
        captured_z: list[torch.Tensor] = []
        phys_records: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

        def forbid_old_pos(*_):
            raise RuntimeError("Stage-1 v2 must never invoke legacy backbone.pos_bias")

        if self.stage1_v2 and hasattr(backbone, "pos_bias") and backbone.pos_bias is not None:
            hooks.append(backbone.pos_bias.register_forward_pre_hook(forbid_old_pos))

        prev_kd_only = getattr(backbone, "n44_kd_only", False)
        use_detached_aux = (
            compute_aux
            and self.stage1_v2
            and self.detach_aux
            and hasattr(backbone, "head2")
            and backbone.head2 is not None
        )
        if not compute_aux:
            backbone.n44_kd_only = True
        elif use_detached_aux:
            backbone.n44_kd_only = True
            z_target = backbone.n31_head if getattr(backbone, "n31_head", None) is not None else backbone.head
            hooks.append(z_target.register_forward_pre_hook(lambda _m, args: captured_z.append(args[0])))

        if self.phys_adapter is not None:
            require(
                part_phys is not None and part_phys.shape[:2] == part_batch["c_mask"].shape,
                "physics tensor missing or mismatched with candidate mask",
            )
            click_lin, _, _ = resolve_penultimate_head(backbone)

            def inject_phys(_m, args):
                (h,) = args
                adapt, delta = self.phys_adapter(h, part_phys)
                phys_records.append((h, adapt, delta))
                return (adapt,)

            def finish_phys(_m, _args, logits):
                delta = phys_records[-1][2]
                return logits + delta.to(logits.dtype)

            hooks.append(click_lin.register_forward_pre_hook(inject_phys))
            hooks.append(click_lin.register_forward_hook(finish_phys))

        try:
            clicks = backbone(part_batch, table)
            teacher = getattr(backbone, "teacher_out", None)
            if use_detached_aux:
                require(len(captured_z) == 1, f"expected 1 trunk hidden z capture, got {len(captured_z)}")
                z_tensor = captured_z.pop()
                # Upgrade #4: detached auxiliary head via Stage1V2Patch.aux(...)
                aux = self.patch.aux(backbone.head2, z_tensor).squeeze(-1)
            else:
                aux = getattr(backbone, "aux_out", None)
                if aux is None:
                    aux = clicks.new_zeros(clicks.shape)
            gen_state = getattr(backbone, "_gen", None)
            gen_items = tuple(gen_state[:4]) if gen_state is not None else ()
            return (clicks, aux, clicks if teacher is None else teacher, *gen_items)
        finally:
            backbone.n44_kd_only = prev_kd_only
            for h in hooks:
                h.remove()

    def forward_train(
        self,
        batch: dict[str, torch.Tensor],
        table: torch.Tensor,
        *,
        phys: torch.Tensor | None = None,
        micro: int | None = None,
        compute_aux: bool = True,
    ) -> tuple[torch.Tensor, ...]:
        size = int(batch["c_mask"].shape[0])
        if micro is None or size <= micro:
            return self._chunk_train_outputs(batch, table, phys, compute_aux=compute_aux)
        chunks = []
        no_ckpt = bool(getattr(self.backbone, "_benchmark_no_grad_ckpt", False))
        for start in range(0, size, micro):
            part_b = {k: v[start : start + micro] for k, v in batch.items()}
            part_p = phys[start : start + micro] if phys is not None else None
            if no_ckpt:
                chunks.append(self._chunk_train_outputs(part_b, table, part_p, compute_aux=compute_aux))
            else:
                chunks.append(
                    grad_checkpoint(
                        lambda pb, pp: self._chunk_train_outputs(pb, table, pp, compute_aux=compute_aux),
                        part_b,
                        part_p,
                        use_reentrant=False,
                    )
                )
        return tuple(torch.cat(group, dim=0) for group in zip(*chunks, strict=True))

    def forward_eval(
        self,
        batch: dict[str, torch.Tensor],
        table: torch.Tensor,
        *,
        phys: torch.Tensor | None = None,
        need_teacher: bool = False,
        capture_hidden: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Strictly eval-only forward. Blocks BOTH backbone.pos_bias and patch.bias."""
        backbone = self.backbone
        require(float(getattr(backbone, "kd_blend", 0.0)) == 0.0, "clean eval requires kd_blend == 0.0")
        clean_batch = {k: v for k, v in batch.items() if k not in SUPERVISED_FIELDS}
        hooks = []
        captured_hidden: list[torch.Tensor] = []
        captured_teacher: list[torch.Tensor] = []
        phys_records: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

        def forbid_position(*_):
            raise RuntimeError("eval/Val/Test forward must NEVER invoke any position bias head")

        if hasattr(backbone, "pos_bias") and backbone.pos_bias is not None:
            hooks.append(backbone.pos_bias.register_forward_pre_hook(forbid_position))
        hooks.append(self.patch.bias.register_forward_pre_hook(forbid_position))

        click_lin, _, _ = resolve_penultimate_head(backbone)
        if self.phys_adapter is not None:
            require(
                phys is not None and phys.shape[:2] == clean_batch["c_mask"].shape,
                "eval physics tensor missing or shape mismatch",
            )

            def inject_phys(_m, args):
                (h,) = args
                adapt, delta = self.phys_adapter(h, phys)
                phys_records.append((h, adapt, delta))
                if capture_hidden:
                    captured_hidden.append(adapt)
                return (adapt,)

            def finish_phys(_m, _args, logits):
                delta = phys_records[-1][2]
                return logits + delta.to(logits.dtype)

            hooks.append(click_lin.register_forward_pre_hook(inject_phys))
            hooks.append(click_lin.register_forward_hook(finish_phys))
        elif capture_hidden:
            hooks.append(click_lin.register_forward_pre_hook(lambda _m, args: captured_hidden.append(args[0])))

        if need_teacher:
            mega = getattr(backbone, "n31_head", None)
            if mega is not None:
                hooks.append(
                    mega.register_forward_hook(lambda _m, _a, mixed: captured_teacher.append(mega.teacher(mixed).squeeze(-1)))
                )
            else:
                t_head = getattr(backbone, "teacher_head", None)
                require(t_head is not None, "requested teacher head is absent")
                hooks.append(
                    backbone.head.register_forward_pre_hook(
                        lambda _m, args: captured_teacher.append(t_head(args[0]).squeeze(-1))
                    )
                )

        prev_kd_only = getattr(backbone, "n44_kd_only", False)
        backbone.n44_kd_only = True
        try:
            logits = backbone(clean_batch, table)
        finally:
            backbone.n44_kd_only = prev_kd_only
            for h in hooks:
                h.remove()

        teacher = captured_teacher.pop() if captured_teacher else None
        hidden = captured_hidden.pop() if captured_hidden else None
        phys_delta = phys_records[-1][2].squeeze(-1) if phys_records else None
        return logits, teacher, hidden, phys_delta


# ---------------------------------------------------------------------------
# Donor Warm-Start & Atomic Spot Checkpoint Save/Load
# ---------------------------------------------------------------------------


def load_donor_checkpoint(
    ranker: Stage1V2Ranker,
    ckpt_path: Path,
    *,
    expected_sha: str | None = None,
    use_ema: bool = True,
    load_patch: bool = False,
) -> dict:
    """Warm-start Stage1V2Ranker from a Wave-1/Wave-2/Ultra M1/M2 checkpoint or v4 checkpoint."""
    require(ckpt_path.is_file(), f"--init-from-ckpt not found: {ckpt_path}")
    actual_sha = sha256_file(ckpt_path)
    if expected_sha is not None:
        require(
            actual_sha == expected_sha.lower(),
            f"--init-from-ckpt SHA mismatch: {actual_sha} != {expected_sha}",
        )
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    source_kind = "raw"
    if isinstance(payload, dict) and use_ema and isinstance(payload.get("ema"), dict):
        raw_sd = {k.removeprefix("module."): v for k, v in payload["ema"].items() if k != "n_averaged"}
        source_kind = "ema"
    elif isinstance(payload, dict) and isinstance(payload.get("model"), dict):
        raw_sd = payload["model"]
        source_kind = "model"
    elif isinstance(payload, dict) and isinstance(payload.get("state"), dict):
        raw_sd = payload["state"]
        source_kind = "state"
    else:
        require(isinstance(payload, dict), "unsupported donor checkpoint payload")
        raw_sd = payload

    has_backbone_prefix = any(k.startswith("backbone.") for k in raw_sd)
    if has_backbone_prefix:
        bb_sd = {k.removeprefix("backbone."): v for k, v in raw_sd.items() if k.startswith("backbone.")}
        ranker.backbone.load_state_dict(bb_sd, strict=True)
        if load_patch:
            patch_sd = {k.removeprefix("patch."): v for k, v in raw_sd.items() if k.startswith("patch.")}
            if patch_sd:
                ranker.patch.load_state_dict(patch_sd, strict=True)
            if ranker.phys_adapter is not None:
                phys_sd = {k.removeprefix("phys_adapter."): v for k, v in raw_sd.items() if k.startswith("phys_adapter.")}
                if phys_sd:
                    ranker.phys_adapter.load_state_dict(phys_sd, strict=True)
    else:
        # Handle Ultra v2/v3 or PhysAdapter24 donor checkpoints
        if any(k.startswith("model.") for k in raw_sd):
            bb_sd = {k.removeprefix("model."): v for k, v in raw_sd.items() if k.startswith("model.")}
        else:
            bb_sd = raw_sd
        ranker.backbone.load_state_dict(bb_sd, strict=True)

    # Re-apply Stage-1 v2 dropout and disable legacy pos_bias after weight load.
    configure_dropout(ranker.backbone, ranker.dropout_rate)
    if ranker.stage1_v2:
        ranker.backbone.cold_p = 0.0
        if hasattr(ranker.backbone, "pos_bias") and ranker.backbone.pos_bias is not None:
            ranker.backbone.pos_bias.requires_grad_(False)
        if hasattr(ranker.backbone, "pos_bias_r") and ranker.backbone.pos_bias_r is not None:
            ranker.backbone.pos_bias_r.requires_grad_(False)

    return {
        "file": ckpt_path.name,
        "sha256": actual_sha,
        "source_kind": source_kind,
        "loaded_patch": bool(load_patch and has_backbone_prefix),
        "backbone_tensors": len(bb_sd),
    }


def save_atomic_checkpoint(
    path: Path,
    ranker: Stage1V2Ranker,
    ema: AveragedModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    *,
    binding: dict,
    epoch: int,
    epoch_cursor: int,
    global_step: int,
    total_steps: int,
    test_pl_cursor: int,
    xmu: np.ndarray,
    xsd: np.ndarray,
    phys_scaler: RobustScaler | None,
    phys_columns: tuple[str, ...] | None,
    device: torch.device,
    telemetry: dict | None = None,
) -> dict:
    """Spot-preemption-safe atomic checkpoint with full model/EMA/patch/optimizer/scheduler/RNG/cursor."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".pending")
    rng_snap = _snapshot_rng(device)
    payload = {
        "schema": CHECKPOINT_SCHEMA,
        "binding": binding,
        "epoch": int(epoch),
        "epoch_cursor": int(epoch_cursor),
        "global_step": int(global_step),
        "total_steps": int(total_steps),
        "test_pl_cursor": int(test_pl_cursor),
        "model": {k: v.detach().cpu() for k, v in ranker.state_dict().items()},
        "ema": {k: v.detach().cpu() for k, v in ema.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "xmu": np.asarray(xmu, dtype=np.float32),
        "xsd": np.asarray(xsd, dtype=np.float32),
        "phys_scaler": None if phys_scaler is None else phys_scaler.to_dict(),
        "phys_columns": list(phys_columns) if phys_columns is not None else None,
        "rng_torch": rng_snap["rng_torch"],
        "rng_cuda": rng_snap["rng_cuda"],
        "rng_numpy": rng_snap["rng_numpy"],
        "rng_py": rng_snap["rng_py"],
        "telemetry": telemetry or {},
    }
    torch.save(payload, tmp)
    tmp.replace(path)
    return {
        "file": path.name,
        "sha256": sha256_file(path),
        "epoch": int(epoch),
        "epoch_cursor": int(epoch_cursor),
        "global_step": int(global_step),
        "total_steps": int(total_steps),
        "test_pl_cursor": int(test_pl_cursor),
    }


def load_atomic_checkpoint(
    path: Path,
    ranker: Stage1V2Ranker,
    ema: AveragedModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    *,
    expected_binding: dict,
    device: torch.device,
) -> dict:
    """Restore full training state + exact RNG + cursors from an atomic checkpoint."""
    require(path.is_file(), f"resume checkpoint not found: {path}")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    require(saved.get("schema") == CHECKPOINT_SCHEMA, f"unexpected checkpoint schema: {saved.get('schema')}")
    saved_bind = saved.get("binding", {})
    for key in (
        "arm",
        "model_size",
        "train_mode",
        "stage1_v2",
        "use_cold_mask",
        "detach_aux",
        "dropout",
        "kd_weight_start",
        "kd_weight_end",
        "kd_mode",
        "use_physics",
        "epochs",
        "total_steps",
        "test_pl_sha256",
        "cold_cf_bridge_sha256",
    ):
        require(
            saved_bind.get(key) == expected_binding.get(key),
            f"resume binding mismatch on {key}: saved={saved_bind.get(key)!r} vs cur={expected_binding.get(key)!r}",
        )
    ranker.load_state_dict(saved["model"], strict=True)
    ema.load_state_dict(saved["ema"], strict=True)
    optimizer.load_state_dict(saved["optimizer"])
    scheduler.load_state_dict(saved["scheduler"])
    if saved.get("scaler") is not None:
        scaler.load_state_dict(saved["scaler"])
    _restore_rng(saved, device)
    return saved


# ---------------------------------------------------------------------------
# Training Step & Optional Test-PL Step
# ---------------------------------------------------------------------------


def _micro_backward(ranker, batch, table, phys, micro, precision, scaler, compute_aux, compute_gen, objective):
    """Differentiate the full-batch objective, then replay one forward graph at a time.

    Caching output gradients keeps every logical loss denominator and the global GEN
    negative pool intact. The original model's dropout draws are replayed per chunk.
    """
    device = batch["c_mask"].device
    size = int(batch["c_mask"].shape[0])
    bounds = [(start, min(size, start + micro)) for start in range(0, size, micro)]
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    backbone = ranker.backbone

    def rng_state():
        return torch.get_rng_state(), torch.cuda.get_rng_state(device) if cuda_devices else None

    def restore_state(state):
        torch.set_rng_state(state[0])
        if cuda_devices:
            torch.cuda.set_rng_state(state[1], device)

    def chunk(start, end):
        part = {key: value[start:end] for key, value in batch.items()}
        outputs = ranker.forward_train(part, table, phys=None if phys is None else phys[start:end], compute_aux=compute_aux)
        if compute_gen:
            require(getattr(backbone, "_ivh", None) is None and getattr(backbone, "_gen_rn", None) is None,
                    "microbatch replay requires the native batch-only GEN runtime")
        return outputs if compute_gen else outputs[:3]

    cached, rank_rng = [], []
    gen_rng = [None] * len(bounds)
    with torch.no_grad(), autocast_ctx(device, precision):
        for start, end in bounds:
            rank_rng.append(rng_state())
            cached.append(chunk(start, end))
        for i, out in enumerate(cached):
            if len(out) > 3 and out[-1] is None:
                gen_rng[i] = rng_state()
                cached[i] = (*out[:-1], backbone._gen_pass(out[3], out[5]))
        inputs = [torch.cat(group, dim=0) for group in zip(*cached, strict=True)]
    del cached
    leaves = tuple(t.detach().requires_grad_(t.is_floating_point()) for t in inputs)
    del inputs
    with autocast_ctx(device, precision):
        losses = objective(leaves)
    require(bool(torch.isfinite(losses[0]).item()), "nonfinite staged logical Stage-1 v2 loss")
    scaler.scale(losses[0]).backward()
    grads = tuple(p.grad for p in leaves)
    detached = tuple(t.detach() for t in losses)
    del losses, leaves

    # Replay must leave the outer RNG at the state reached by the original sampled objective.
    with torch.random.fork_rng(devices=cuda_devices):
        for i, (start, end) in enumerate(bounds):
            restore_state(rank_rng[i])
            with autocast_ctx(device, precision):
                outputs = chunk(start, end)
                if gen_rng[i] is not None:
                    restore_state(gen_rng[i])
                    outputs = (*outputs[:-1], backbone._gen_pass(outputs[3], outputs[5]))
            active = [(t, g[start:end]) for t, g in zip(outputs, grads, strict=True) if g is not None and t.requires_grad]
            if active:
                torch.autograd.backward(tuple(t for t, _ in active), tuple(g for _, g in active))
            # A native forward also leaves debug outputs on the backbone.
            backbone._gen = backbone.aux_out = None
            for name in ("teacher_out", "_hstates"):
                if hasattr(backbone, name):
                    setattr(backbone, name, None)
            del outputs, active
    return detached


def train_one_step(
    runtime,
    ranker: Stage1V2Ranker,
    ema: AveragedModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    batch: dict[str, torch.Tensor],
    table: torch.Tensor,
    is_w2h: torch.Tensor,
    *,
    phys: torch.Tensor | None,
    global_step: int,
    total_steps: int,
    kd_weight_start: float,
    kd_weight_end: float,
    kd_mode: str,
    aux_weight: float,
    gen_weight: float,
    micro: int,
    precision: str,
    grad_clip: float,
    cold_bridge: nn.Module | None = None,
) -> dict:
    """Execute one logical Stage-1 v2 optimization step."""
    device = batch["c_mask"].device
    ranker.train()
    optimizer.zero_grad(set_to_none=True)

    # Upgrade #5: linear KD weight decay
    kd_w = linear_kd_weight(global_step, total_steps, kd_weight_start, kd_weight_end)

    # Upgrade #2 + Cold-CF v2 bridge alignment ONCE per logical batch (before microbatch checkpointing)
    prepared, _, cold_frac = ranker.apply_cold_mask(batch, table=table, cold_bridge=cold_bridge)
    if kd_w == 0.0:
        prepared.pop("c_kd", None)

    lr_now = float(optimizer.param_groups[0]["lr"])
    def objective(outputs):
        click, aux, teacher, *history = outputs
        if history:
            ranker.backbone._gen = tuple(history)
        mask = prepared["c_mask"]

        # Upgrade #1 & #3: TailAwarePosBiasHead + RCR + FullLambda@300 (K>=1) + 1e-4 pos_l2
        if ranker.stage1_v2:
            click_loss = ranker.patch.click_loss(click.float(), prepared, is_w2h)
        else:
            adj = click.float() + ranker.backbone.pos_bias(prepared["c_pos"]).squeeze(-1).float()
            click_loss = runtime.listwise_loss(adj, prepared["c_y"].float(), mask)

        total = click_loss

        # Upgrade #4: detached auxiliary loss (zero gradient into trunk hidden z!)
        if aux_weight > 0.0 and aux is not None and "c_pos" in prepared:
            target_pos = torch.exp(-prepared["c_pos"].float() / 20.0) * mask
            aux_loss = runtime.listwise_loss(aux.float(), target_pos, mask)
            total = total + float(aux_weight) * aux_loss
        else:
            aux_loss = click_loss.new_zeros(())

        # Upgrade #5: linearly-decaying KD
        if kd_w > 0.0 and "c_kd" in prepared:
            target_kd = torch.exp(prepared["c_kd"].float().clamp(-6.0, 6.0)) * mask
            if kd_mode == "direct" or teacher is None:
                kd_loss = runtime.listwise_loss(click.float(), target_kd, mask)
            elif kd_mode == "dual":
                kd_loss = 0.7 * runtime.listwise_loss(click.float(), target_kd, mask) + 0.3 * runtime.listwise_loss(
                    teacher.float(), target_kd, mask
                )
            else:
                kd_loss = runtime.listwise_loss(teacher.float(), target_kd, mask)
            total = total + kd_w * kd_loss
        else:
            kd_loss = click_loss.new_zeros(())

        # Multi-task GEN loss on user history
        if gen_weight > 0.0 and getattr(ranker.backbone, "_gen", None) is not None:
            gen_loss = ranker.backbone.gen_loss(prepared)
            total = total + float(gen_weight) * gen_loss
        else:
            gen_loss = click_loss.new_zeros(())
        return total, click_loss, aux_loss, kd_loss, gen_loss

    mask = prepared["c_mask"]
    if micro < mask.shape[0] and getattr(ranker.backbone, "_benchmark_no_grad_ckpt", False):
        total, click_loss, aux_loss, kd_loss, gen_loss = _micro_backward(
            ranker, prepared, table, phys, micro, precision, scaler, aux_weight > 0.0, gen_weight > 0.0, objective,
        )
    else:
        with autocast_ctx(device, precision):
            outputs = ranker.forward_train(prepared, table, phys=phys, micro=micro, compute_aux=(aux_weight > 0.0))
            total, click_loss, aux_loss, kd_loss, gen_loss = objective(outputs)
        require(bool(torch.isfinite(total).item()), f"nonfinite Stage-1 v2 loss at step {global_step}")
        scaler.scale(total).backward()
    scaler.unscale_(optimizer)
    old_scale = scaler.get_scale()
    trainable = [p for p in ranker.parameters() if p.requires_grad]
    norm = float(torch.nn.utils.clip_grad_norm_(trainable, grad_clip))
    if math.isfinite(norm):
        scaler.step(optimizer)
        scaler.update()
        applied = scaler.get_scale() >= old_scale
    elif scaler.is_enabled():
        scaler.update(new_scale=max(1.0, old_scale * 0.5))
        applied = False
    else:
        raise FloatingPointError(f"nonfinite gradient norm at step {global_step}")

    if applied:
        scheduler.step()
        ema.update_parameters(ranker)

    ranker.backbone._gen = ranker.backbone.aux_out = None
    if hasattr(ranker.backbone, "teacher_out"):
        ranker.backbone.teacher_out = None

    return {
        "loss": float(total.detach()),
        "click_loss": float(click_loss.detach()),
        "aux_loss": float(aux_loss.detach()),
        "kd_loss": float(kd_loss.detach()),
        "gen_loss": float(gen_loss.detach()),
        "kd_weight": float(kd_w),
        "cold_frac": float(cold_frac),
        "lr": lr_now,
        "grad_norm": norm if math.isfinite(norm) else None,
        "optimizer_step": bool(applied),
        "feeds": int(mask.shape[0]),
    }


def pl_kd_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor,
    kind: str,
    temperature: float,
) -> torch.Tensor:
    with torch.autocast(logits.device.type, enabled=False):
        logp = (logits.float() / temperature).masked_fill(~mask, -torch.inf).log_softmax(-1).masked_fill(~mask, 0.0)
        if kind == "logits":
            mass = (target.float() / temperature).masked_fill(~mask, -torch.inf).softmax(-1)
        else:
            mass = target.float().masked_fill(~mask, 0.0)
            mass = mass / mass.sum(1, keepdim=True).clamp_min(1.0e-8)
        per_feed = -(mass * logp).sum(-1)
        return (temperature ** 2) * (per_feed * weights).mean()


def test_pl_step(
    ranker: Stage1V2Ranker,
    ema: AveragedModel,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    part: tuple,
    *,
    phys: torch.Tensor | None,
    factor: float,
    kd_mode: str,
    precision: str,
    grad_clip: float,
) -> dict:
    """Execute one opt-in Test PL step with all supervised fields and position heads strictly blocked."""
    batch, table, target, weights, kind, temperature = part
    require(not (set(SUPERVISED_FIELDS) & set(batch)) and factor > 0.0, "Test PL exposed supervised fields")
    device = target.device
    ranker.train()
    optimizer.zero_grad(set_to_none=True)

    hooks = []

    def forbid(*_):
        raise RuntimeError("Test PL must never invoke position bias or auxiliary head2")

    if hasattr(ranker.backbone, "pos_bias") and ranker.backbone.pos_bias is not None:
        hooks.append(ranker.backbone.pos_bias.register_forward_pre_hook(forbid))
    hooks.append(ranker.patch.bias.register_forward_pre_hook(forbid))
    if hasattr(ranker.backbone, "head2") and ranker.backbone.head2 is not None:
        hooks.append(ranker.backbone.head2.register_forward_pre_hook(forbid))

    prev_kd_only = getattr(ranker.backbone, "n44_kd_only", False)
    ranker.backbone.n44_kd_only = True
    try:
        with autocast_ctx(device, precision):
            click, _, teacher, *_ = ranker._chunk_train_outputs(batch, table, phys, compute_aux=False)
            if kd_mode == "direct" or teacher is None:
                loss = factor * pl_kd_loss(click, target, batch["c_mask"], weights, kind, temperature)
            elif kd_mode == "dual":
                loss = factor * (
                    0.7 * pl_kd_loss(click, target, batch["c_mask"], weights, kind, temperature)
                    + 0.3 * pl_kd_loss(teacher, target, batch["c_mask"], weights, kind, temperature)
                )
            else:
                loss = factor * pl_kd_loss(teacher, target, batch["c_mask"], weights, kind, temperature)
        require(bool(torch.isfinite(loss).item()), "nonfinite Test PL loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        old_scale = scaler.get_scale()
        trainable = [p for p in ranker.parameters() if p.requires_grad]
        norm = float(torch.nn.utils.clip_grad_norm_(trainable, grad_clip))
        if math.isfinite(norm):
            scaler.step(optimizer)
            scaler.update()
            applied = scaler.get_scale() >= old_scale
        elif scaler.is_enabled():
            scaler.update(new_scale=max(1.0, old_scale * 0.5))
            applied = False
        else:
            raise FloatingPointError("nonfinite Test PL gradient")
        if applied:
            ema.update_parameters(ranker)
        return {
            "pl_loss": float(loss.detach()),
            "grad_norm": norm if math.isfinite(norm) else None,
            "optimizer_step": bool(applied),
            "test_feeds": int(len(weights)),
        }
    finally:
        ranker.backbone.n44_kd_only = prev_kd_only
        for h in hooks:
            h.remove()
        ranker.backbone._gen = ranker.backbone.aux_out = None
        if hasattr(ranker.backbone, "teacher_out"):
            ranker.backbone.teacher_out = None


# ---------------------------------------------------------------------------
# Metrics, 4-Cell Train x CF Breakdown, Canonical Exports & 64d PCA Hidden
# ---------------------------------------------------------------------------


def feed_offsets_from_ids(feed_id: np.ndarray) -> np.ndarray:
    if len(feed_id) == 0:
        return np.zeros(1, dtype=np.int64)
    return np.r_[0, np.flatnonzero(feed_id[1:] != feed_id[:-1]) + 1, len(feed_id)]


def ranks_by_feed(scores: np.ndarray, start: np.ndarray, length: np.ndarray) -> np.ndarray:
    group = np.repeat(np.arange(len(start), dtype=np.int32), length)
    pos = np.arange(len(scores), dtype=np.int32) - np.repeat(start, length)
    order = np.lexsort((-np.asarray(scores), group))
    result = np.empty(len(scores), dtype=np.uint16)
    result[order] = pos
    return result


def compute_ndcg_per_feed_and_rows(
    scores: np.ndarray, y: np.ndarray, start: np.ndarray, length: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    rank = ranks_by_feed(scores, start, length)
    positives = np.add.reduceat(y, start, dtype=np.int32)
    ideal = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(2, int(length.max()) + 2)))]
    denom_f = np.where(positives > 0, ideal[positives], 1.0)
    row_contrib = (y.astype(np.float64) / np.log2(rank.astype(np.float64) + 2.0)) / np.repeat(denom_f, length)
    feed_ndcg = np.add.reduceat(row_contrib, start)
    feed_ndcg = np.where(positives > 0, feed_ndcg, np.nan)
    return feed_ndcg, row_contrib


def dual_head_scores(click: np.ndarray, teacher: np.ndarray, offsets: np.ndarray, alpha: float) -> np.ndarray:
    require(math.isfinite(alpha) and alpha >= 0.0, "dual-head alpha must be finite and nonnegative")
    sizes = np.diff(offsets)
    left = offsets[:-1]

    def _z(vals: np.ndarray) -> np.ndarray:
        x = vals.astype(np.float64)
        c = x - np.repeat(np.add.reduceat(x, left) / sizes, sizes)
        sd = np.sqrt(np.add.reduceat(c * c, left) / sizes)
        return c / np.repeat(np.where(sd > 1.0e-8, sd, 1.0), sizes)

    out = (_z(click) + alpha * _z(teacher)).astype(np.float32)
    require(bool(np.isfinite(out).all()), "nonfinite dual-head scores")
    return out


def save_canonical_scores(
    out_dir: Path, filename: str, feed_id: np.ndarray, item_id: np.ndarray, scores: np.ndarray
) -> dict:
    feed_i32 = np.asarray(feed_id, dtype=np.int32)
    item_i32 = np.asarray(item_id, dtype=np.int32)
    score_f32 = np.asarray(scores, dtype=np.float32)
    require(
        feed_i32.ndim == item_i32.ndim == score_f32.ndim == 1
        and len(feed_i32) == len(item_i32) == len(score_f32)
        and bool(np.isfinite(score_f32).all())
        and not bool(
            np.any((feed_i32[1:] < feed_i32[:-1]) | ((feed_i32[1:] == feed_i32[:-1]) & (item_i32[1:] <= item_i32[:-1])))
        ),
        f"{filename}: invalid scores or unsorted canonical keys",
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


def evaluate_val_slices_4cell(
    scores: np.ndarray,
    val_y: np.ndarray,
    left: np.ndarray,
    length: np.ndarray,
    users: np.ndarray,
    ts: np.ndarray,
    hist_len: np.ndarray,
    test_users: np.ndarray,
    unseen_row_mask: np.ndarray,
    has_raw_cf_row_mask: np.ndarray,
    folds: np.ndarray,
    *,
    fixture: bool = False,
) -> tuple[dict, dict]:
    """Compute all Val slices (A_disjoint, Oracle_B, Day2_Oracle_B, short, short20, long, ...) + 4-cell Train x CF."""
    order = np.lexsort((np.arange(len(users)), ts, users))
    latest = np.zeros(len(users), dtype=bool)
    latest[order[np.r_[users[order][1:] != users[order][:-1], True]]] = True
    held = latest & (users > 0) & ~np.isin(users, test_users)
    oracle_b = held & np.isin(folds, (0, 1))
    day = ((ts - int(ts.min())) // 86400) if len(ts) else np.zeros(0, dtype=np.int64)
    day2_b = oracle_b & (day == 2)
    if not fixture:
        require(int(latest.sum()) == 13_741 and int(held.sum()) == 13_648, "Val A / A_disjoint cohort changed")
        require(int(oracle_b.sum()) == 5_496 and int(day2_b.sum()) == 2_593, "Val Oracle_B / Day2_Oracle_B cohort changed")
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
        "Oracle_B": oracle_b,
        "Day2_Oracle_B": day2_b,
        "H1": h1_mask,
        "H2": h2_mask,
        "short": held & (length <= 40),
        "short20": held & (length <= 20),
        "long": held & (length > 40),
        "unseen": unseen_clicked,
        "val_last_6h": last_6h,
        "H=256": held & (hist_len >= 256),
        "H=0": held & (hist_len == 0),
        "diff92": diff92,
    }

    nd, r_nd = compute_ndcg_per_feed_and_rows(scores, val_y, left, length)
    slices_report: dict[str, dict] = {}
    for name, sl_mask in masks.items():
        ok = sl_mask & np.isfinite(nd)
        vals = nd[ok]
        slices_report[name] = {
            "ndcg": round(float(vals.mean()), 6) if len(vals) else None,
            "feeds": int(len(vals)),
        }

    # Exact 4-cell Train x CF assignment: 0=Seen+CF, 1=Seen+NoCF, 2=Unseen+CF, 3=Unseen+NoCF
    cell_id = 2 * unseen_row_mask.astype(np.uint8) + (~has_raw_cf_row_mask).astype(np.uint8)
    per_cell_feed = np.column_stack([np.add.reduceat(r_nd * (cell_id == c), left) for c in range(4)])
    per_cell_clicks = np.column_stack([np.add.reduceat((val_y > 0) & (cell_id == c), left) for c in range(4)])
    per_cell_rows = np.column_stack([np.add.reduceat(cell_id == c, left) for c in range(4)])

    cell_report: dict[str, dict] = {}
    for cohort_name in ("A_disjoint", "Oracle_B", "Day2_Oracle_B"):
        ok = masks[cohort_name] & np.isfinite(nd)
        if not ok.any():
            cell_report[cohort_name] = {"feeds": 0, "ndcg_total": None, "additive_sum_check": None, "cells": {}}
            continue
        tot_rows_c = int(per_cell_rows[ok].sum())
        cells_doc: dict[str, dict] = {}
        for c_idx, c_name in enumerate(CELL_NAMES):
            add_val = float(per_cell_feed[ok, c_idx].mean())
            has_clk = ok & (per_cell_clicks[:, c_idx] > 0)
            cond_ndcg = round(float(nd[has_clk].mean()), 6) if has_clk.any() else None
            c_rows = int(per_cell_rows[ok, c_idx].sum())
            c_clks = int(per_cell_clicks[ok, c_idx].sum())
            cells_doc[c_name] = {
                "additive_ndcg": round(add_val, 6),
                "cond_feed_ndcg": cond_ndcg,
                "cond_feeds": int(has_clk.sum()),
                "clicked_rows": c_clks,
                "rows": c_rows,
                "row_share": round(c_rows / max(tot_rows_c, 1), 5),
            }
        sum_add = sum(v["additive_ndcg"] for v in cells_doc.values())
        cell_report[cohort_name] = {
            "feeds": int(ok.sum()),
            "ndcg_total": round(float(nd[ok].mean()), 6),
            "additive_sum_check": round(sum_add, 6),
            "cells": cells_doc,
        }
    return slices_report, cell_report


def stage_eval_batch(runtime, view: dict, ids: np.ndarray, table: np.ndarray, cf, device: torch.device, split: str):
    """Build clean eval batch stripping all supervised fields, supporting native CF and Cold-CF v2 bridge."""
    batch = runtime.batch(view, ids, torch.device("cpu"))
    for col in SUPERVISED_FIELDS:
        batch.pop(col, None)
    c_idx, h_idx = batch["c_emb"].numpy(), batch["h_emb"].numpy()
    filling = cf is not None and getattr(cf, "cold_bridge", None) is not None
    original = batch.copy() if filling else None
    if cf is not None and not filling:
        for p in ("c", "h"):
            batch[p + "_cf"], batch[p + "_cf_mask"] = cf.raw(batch[p + "_emb"], batch[p + "_mask"], getattr(cf, split))
    observed = np.unique(np.r_[c_idx.ravel(), h_idx.ravel()])
    known = (observed >= 0) & (observed < len(table))
    compact = np.zeros((len(observed), 128), dtype=np.int8)
    compact[known] = table[observed[known]]
    batch["c_emb"] = torch.from_numpy(np.searchsorted(observed, c_idx))
    batch["h_emb"] = torch.from_numpy(np.searchsorted(observed, h_idx))
    staged = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    embeddings = torch.from_numpy(compact).to(device, non_blocking=True)
    if filling:
        from ultra_cf_bridge import attach_cf

        attach_cf(cf, original, staged, embeddings, split)
    return staged, embeddings


def eval_batch_order(view: dict, batch_size: int):
    c = np.diff(view["c_off"])
    h = np.minimum(np.diff(view["h_off"]), 256)
    ord_ = np.lexsort((np.arange(len(c)), c, h // 32))
    for i in range(0, len(ord_), batch_size):
        yield ord_[i : i + batch_size]


@torch.inference_mode()
def predict_vt_split(
    ranker: Stage1V2Ranker,
    runtime,
    entry: dict,
    cf,
    device: torch.device,
    split: str,
    *,
    batch_size: int,
    precision: str,
    phys_values: np.ndarray | None = None,
    phys_scaler_dev: tuple[torch.Tensor, torch.Tensor] | None = None,
    need_teacher: bool = False,
    dual_head_alpha: float | None = None,
    raw_hidden_mm: np.memmap | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, float]:
    """Single clean H=256 eval pass returning canonical scores, optional teacher, optional L2 norms, head parity."""
    ranker.eval()
    view = {k: v for k, v in entry["view"].items() if k not in SUPERVISED_FIELDS}
    table = entry["table"]
    offsets = view["c_off"]
    all_sizes = np.diff(offsets)
    n_rows = int(offsets[-1])
    canon = np.asarray(entry["order"], dtype=np.int64)
    inv_canon = np.argsort(canon) if raw_hidden_mm is not None else None

    scores = np.empty(n_rows, dtype=np.float32)
    teachers = np.empty(n_rows, dtype=np.float32) if (need_teacher or dual_head_alpha is not None) else None
    l2_norms = np.empty(n_rows, dtype=np.float32) if raw_hidden_mm is not None else None
    seen_hid = np.zeros(n_rows, dtype=bool) if raw_hidden_mm is not None else None

    click_lin, _, hidden_dim = resolve_penultimate_head(ranker.backbone)
    checked_parity = False
    max_head_parity_err = 0.0

    for ids in eval_batch_order(view, batch_size):
        batch, compact = stage_eval_batch(runtime, view, ids, table, cf, device, split)
        sizes = all_sizes[ids]
        c_mask = batch["c_mask"]
        p_tensor = None
        if ranker.phys_adapter is not None:
            require(phys_values is not None and phys_scaler_dev is not None, "missing Val/Test physics values")
            p_tensor = padded_physics(
                phys_values, offsets[ids], sizes, c_mask, phys_scaler_dev, ranker.phys_adapter.feed_z
            )
        with autocast_ctx(device, precision):
            logit, t_logit, h_tensor, phys_delta = ranker.forward_eval(
                batch,
                compact,
                phys=p_tensor,
                need_teacher=(teachers is not None),
                capture_hidden=(raw_hidden_mm is not None),
            )
            if raw_hidden_mm is not None and not checked_parity:
                require(h_tensor is not None and int(h_tensor.shape[-1]) == hidden_dim, "penultimate hidden shape mismatch")
                recomp = click_lin(h_tensor).squeeze(-1)
                if phys_delta is not None:
                    recomp = recomp + phys_delta.to(recomp.dtype)
                diff = (recomp.float() - logit.float())[c_mask].abs()
                max_head_parity_err = float(diff.max().item()) if diff.numel() else 0.0
                tol = 5e-3 if precision in ("bf16", "fp16") else 1e-5
                require(max_head_parity_err <= tol, f"penultimate hidden parity failed: {max_head_parity_err:.3e}")
                checked_parity = True

        first = np.r_[0, np.cumsum(sizes[:-1])]
        rows = np.repeat(offsets[ids] - first, sizes) + np.arange(int(sizes.sum()))
        vals = logit.float()[c_mask].cpu().numpy()
        require(len(vals) == len(rows) and bool(np.isfinite(vals).all()), f"{split}: nonfinite logits")
        scores[rows] = vals
        if teachers is not None:
            require(t_logit is not None, f"{split}: missing teacher logits")
            t_vals = t_logit.float()[c_mask].cpu().numpy()
            require(len(t_vals) == len(rows) and bool(np.isfinite(t_vals).all()), f"{split}: nonfinite teacher logits")
            teachers[rows] = t_vals
        if raw_hidden_mm is not None and h_tensor is not None:
            h_vals = h_tensor.float()[c_mask].cpu().numpy()
            require(bool(np.isfinite(h_vals).all()), f"{split}: nonfinite hidden states")
            c_rows = inv_canon[rows]
            raw_hidden_mm[c_rows] = h_vals
            l2_norms[c_rows] = np.linalg.norm(h_vals, axis=1)
            seen_hid[c_rows] = True

    if seen_hid is not None:
        require(bool(seen_hid.all()) and bool(np.isfinite(l2_norms).all()), f"{split}: incomplete hidden extraction")
        raw_hidden_mm.flush()

    canon_scores = scores[canon]
    canon_teachers = teachers[canon] if teachers is not None else None
    if dual_head_alpha is not None and canon_teachers is not None:
        canon_scores = dual_head_scores(canon_scores, canon_teachers, feed_offsets_from_ids(entry["feed"][canon]), dual_head_alpha)
    return canon_scores, canon_teachers, l2_norms, max_head_parity_err


def fit_unsupervised_pca(
    raw_splits: dict[str, np.memmap],
    out_dim: int,
    *,
    svd_samples: int = 200_000,
    seed: int = HIDDEN_PCA_SEED,
    n_oversamples: int = 16,
    n_iter: int = 4,
) -> dict:
    """Strictly unsupervised Halko-Martinsson-Tropp randomized SVD on Val+Test hidden rows (0 labels read)."""
    n_val, d_raw = int(raw_splits["val"].shape[0]), int(raw_splits["val"].shape[1])
    n_test = int(raw_splits["test"].shape[0])
    require(int(raw_splits["test"].shape[1]) == d_raw and out_dim >= 1, "invalid PCA dimensions")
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
    require(bool(np.isfinite(x_sub).all()), "nonfinite entries in PCA subsample")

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
        _, svals, vt = np.linalg.svd(b, full_matrices=False)
        components = vt[:k].astype(np.float32)
        eigvals = (svals[:k].astype(np.float64) ** 2) / max(actual_n - 1, 1)

    for j in range(k):
        pivot = int(np.argmax(np.abs(components[j])))
        if components[j, pivot] < 0.0:
            components[j] = -components[j]

    gram = components.astype(np.float64) @ components.astype(np.float64).T
    ortho_err = float(np.max(np.abs(gram - np.eye(k, dtype=np.float64))))
    require(ortho_err < 1e-4, f"PCA orthonormality failed: {ortho_err:.2e}")
    evr = (eigvals / max(total_var, 1e-12)).tolist()
    del x_sub
    gc.collect()
    return {
        "mean": mean,
        "components": components,
        "k": k,
        "d_raw": d_raw,
        "svd_samples": int(actual_n),
        "ortho_max_err": ortho_err,
        "explained_var_ratio_sum": round(float(min(1.0, sum(evr))), 6),
    }


def project_split_to_fp16(
    raw_mm: np.memmap, l2_norms: np.ndarray, mean: np.ndarray, components: np.ndarray
) -> np.ndarray:
    n_rows, d_raw = raw_mm.shape
    k = int(components.shape[0])
    vt_t = np.ascontiguousarray(components.T, dtype=np.float32)
    out = np.empty((n_rows, k + 1), dtype=np.float16)
    for r0 in range(0, n_rows, HIDDEN_PCA_CHUNK_ROWS):
        r1 = min(r0 + HIDDEN_PCA_CHUNK_ROWS, n_rows)
        block = np.asarray(raw_mm[r0:r1], dtype=np.float32)
        proj = (block - mean) @ vt_t
        require(bool(np.isfinite(proj).all()), f"nonfinite PCA projection block [{r0}:{r1}]")
        np.clip(proj, -FP16_SAFE_CLIP, FP16_SAFE_CLIP, out=proj)
        out[r0:r1, :k] = proj.astype(np.float16)
        out[r0:r1, k] = np.clip(l2_norms[r0:r1], 0.0, FP16_SAFE_CLIP).astype(np.float16)
    if isinstance(raw_mm, np.memmap) and hasattr(raw_mm._mmap, "madvise"):
        raw_mm._mmap.madvise(mmap.MADV_DONTNEED)
    require(bool(np.isfinite(out).all()), "projected float16 hidden contains NaN/Inf")
    return out


def publish_hidden_pca(
    out: Path,
    raw_splits: dict[str, np.memmap],
    norms: dict[str, np.ndarray],
    keys: dict[str, tuple[np.ndarray, np.ndarray]],
    seal: dict,
    *,
    name: str,
    prefix: str,
    out_dim: int,
    svd_samples: int,
    parity_errs: dict[str, float],
    hook_name: str,
) -> dict:
    pca = fit_unsupervised_pca(raw_splits, out_dim, svd_samples=svd_samples)
    k = int(pca["k"])
    projected = {
        split: project_split_to_fp16(raw_splits[split], norms[split], pca["mean"], pca["components"])
        for split in ("val", "test")
    }
    pad_w = max(2, len(str(max(k - 1, 0))))
    cols = [f"{prefix}_h{j:0{pad_w}d}" for j in range(k)] + [f"{prefix}_h_l2norm"]
    val_kd = key_sha(*keys["val"])
    test_kd = key_sha(*keys["test"])
    npz_name = f"{name}_hidden.npz"
    npz_path = out / npz_name
    tmp = npz_path.with_suffix(".pending")
    with tmp.open("wb") as f:
        np.savez(
            f,
            columns=np.asarray(cols),
            val=projected["val"],
            test=projected["test"],
            val_keys_sha256=np.asarray(val_kd),
            test_keys_sha256=np.asarray(test_kd),
            pca_mean=pca["mean"],
            pca_components=pca["components"],
        )
    tmp.replace(npz_path)
    npz_sha = sha256_file(npz_path)
    manifest = {
        **seal,
        "status": "COMPLETE",
        "training_complete": True,
        "scope": "penultimate_hidden_pca_unsupervised_vt",
        "val_labels_read": False,
        "test_labels_read": False,
        "dtype": "float16",
        "hook_module": hook_name,
        "raw_hidden_dim": int(pca["d_raw"]),
        "out_dim": k,
        "total_columns": len(cols),
        "prefix": prefix,
        "columns": cols,
        "head_parity_max_err": parity_errs,
        "pca": {
            "method": "unsupervised_randomized_svd_val_plus_test",
            "seed": HIDDEN_PCA_SEED,
            "svd_samples": pca["svd_samples"],
            "ortho_max_err": pca["ortho_max_err"],
            "explained_var_ratio_sum": pca["explained_var_ratio_sum"],
        },
        "val_shape": list(projected["val"].shape),
        "test_shape": list(projected["test"].shape),
        "val_keys_sha256": val_kd,
        "test_keys_sha256": test_kd,
        "files": {npz_name: npz_sha},
        "npz": {"file": npz_name, "sha256": npz_sha, "bytes": int(npz_path.stat().st_size)},
    }
    json_out(out / f"{npz_path.stem}_manifest.json", manifest)
    json_out(out / HIDDEN_MANIFEST, manifest)
    return manifest


def publish_vt_artifacts(
    out: Path,
    ranker: Stage1V2Ranker,
    runtime,
    views: dict,
    cf,
    device: torch.device,
    *,
    batch_size: int,
    precision: str,
    seal: dict,
    phys_vt: dict[str, np.ndarray] | None = None,
    phys_scaler_dev: tuple[torch.Tensor, torch.Tensor] | None = None,
    export_hidden: bool = False,
    hidden_dim: int = 64,
    hidden_svd_samples: int = 200_000,
    hidden_name: str = "stage1v2",
    hidden_prefix: str = "s1v2",
    export_teacher: bool = False,
    dual_head_alpha: float | None = None,
    canonical: dict = CANON,
    proof: bool = False,
) -> tuple[dict[str, np.ndarray], dict, dict | None]:
    """Export canonical val_scores.npz, test_scores.npz, forecast_manifest.json, and optional hidden PCA."""
    keys: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    preds_desc: dict[str, dict] = {}
    teacher_desc: dict[str, dict] = {}
    scores_out: dict[str, np.ndarray] = {}
    _, hook_name, raw_dim = resolve_penultimate_head(ranker.backbone)
    parity_errs: dict[str, float] = {}
    hidden_manifest: dict | None = None

    with tempfile.TemporaryDirectory(prefix="s1v2-hidden-raw-", dir=out) as scratch_str:
        scratch = Path(scratch_str)
        raw_splits: dict[str, np.memmap] = {}
        norms: dict[str, np.ndarray] = {}
        try:
            for split in ("val", "test"):
                entry = views[split]
                order = entry["order"]
                f_k, i_k = entry["feed"][order], entry["item"][order]
                keys[split] = (f_k, i_k)
                require(
                    (len(f_k), key_sha(f_k, i_k)) == canonical[split],
                    f"{split}: canonical key signature mismatch",
                )
                mm = None
                if export_hidden:
                    mm = np.lib.format.open_memmap(
                        scratch / f"{split}_raw.npy", mode="w+", dtype=np.float32, shape=(len(f_k), raw_dim)
                    )
                    raw_splits[split] = mm
                sc, tc, l2n, perr = predict_vt_split(
                    ranker,
                    runtime,
                    entry,
                    cf,
                    device,
                    split,
                    batch_size=batch_size,
                    precision=precision,
                    phys_values=None if phys_vt is None else phys_vt[split],
                    phys_scaler_dev=phys_scaler_dev,
                    need_teacher=export_teacher,
                    dual_head_alpha=dual_head_alpha,
                    raw_hidden_mm=mm,
                )
                scores_out[split] = sc
                preds_desc[split] = save_canonical_scores(out, f"{split}_scores.npz", f_k, i_k, sc)
                if export_teacher and tc is not None:
                    teacher_desc[split] = save_canonical_scores(out, f"{split}_teacher.npz", f_k, i_k, tc)
                if export_hidden and l2n is not None:
                    norms[split] = l2n
                    parity_errs[split] = perr
            if export_hidden:
                hidden_manifest = publish_hidden_pca(
                    out,
                    raw_splits,
                    norms,
                    keys,
                    {**seal, "fixture": bool(proof)},
                    name=hidden_name,
                    prefix=hidden_prefix,
                    out_dim=hidden_dim,
                    svd_samples=hidden_svd_samples,
                    parity_errs=parity_errs,
                    hook_name=hook_name,
                )
        finally:
            for mm in raw_splits.values():
                close_memmap_safe(mm)
            raw_splits.clear()
            gc.collect()

    manifest = {
        **seal,
        "status": "COMPLETE",
        "training_complete": True,
        "fixture": bool(proof),
        "history": 256,
        "val_labels_read": False,
        "test_labels_read": False,
        "predictions": preds_desc,
        "teacher_predictions": teacher_desc,
        "stage1_v2_patch_source": STAGE1_PATCH_SOURCE,
    }
    json_out(out / FORECAST_MANIFEST, manifest)
    return scores_out, manifest, hidden_manifest


# ---------------------------------------------------------------------------
# Optimizer, Cosine Warmup Schedule & Model Builder
# ---------------------------------------------------------------------------


def build_optimizer_and_schedule(
    ranker: Stage1V2Ranker,
    *,
    lr: float,
    weight_decay: float,
    total_steps: int,
    warmup_steps: int,
    lr_floor: float,
    device: torch.device,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    """Create AdamW AFTER Stage1V2Patch & optional PhysAdapter24 are registered on ranker."""
    params = [p for p in ranker.parameters() if p.requires_grad]
    require(len(params) > 0, "no trainable parameters found on Stage1V2Ranker")
    use_fused = device.type == "cuda"
    optimizer = torch.optim.AdamW(params, lr=float(lr), weight_decay=float(weight_decay), fused=use_fused)
    w_steps = max(1, min(int(warmup_steps), max(1, int(total_steps))))
    tot = max(1, int(total_steps))

    def lr_lambda(step_idx: int) -> float:
        if step_idx < w_steps:
            return float(step_idx + 1) / float(w_steps)
        denom = max(1, tot - w_steps)
        prog = min(1.0, max(0.0, float(step_idx - w_steps) / float(denom)))
        return float(lr_floor + (1.0 - lr_floor) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler


def build_ranker(
    arm: str,
    model_size: str,
    train_data,
    edges: torch.Tensor,
    device: torch.device,
    *,
    epochs: int,
    fresh46: bool,
    kd_mode: str,
    stage1_v2: bool,
    use_cold_mask: bool,
    detach_aux: bool,
    dropout: float,
    use_physics: bool,
    phys_feed_z: bool,
    phys_channels: int,
    hstu_fast_attn: bool,
    no_grad_ckpt: bool,
    teacher_file: str | None = None,
    teacher_sha: str | None = None,
    seed: int = 251204,
):
    """Instantiate exact M1/M2 Net via Ultra runtime and wrap in Stage1V2Ranker."""
    import n45_ultra_runtime as n45
    from n31_titan3 import module_for

    proof = model_size == "d64"
    cfg = n45.configuration(
        arm,
        teacher_file,
        teacher_sha,
        proof=proof,
        fresh46=fresh46,
        model_size="d512" if proof else model_size,
    )
    runtime = module_for(cfg)
    require(runtime.HL == 256, "Stage-1 v2 requires full H=256 runtime")
    runtime.XSTAT.update(mu=train_data.xmu, sd=train_data.xsd)

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    backbone = runtime.Net(
        titan3=cfg,
        edges=edges,
        windows=True,
        relative=True,
        film=cfg.film,
        cold=0.0 if stage1_v2 else 0.02,
        sep_ffn=cfg.sep_ffn and not cfg.swiglu_sep,
        multiclick_loss=cfg.multiclick_loss,
    ).to(device)
    backbone.coherent_ages = True
    resolved_kd_mode = ("split" if cfg.cf else "direct") if kd_mode == "auto" else kd_mode
    backbone.v2_kd_mode = resolved_kd_mode
    backbone.kd_blend = 0.0
    n45.set_benchmark_options(backbone, cfg, hstu_fast_attn, no_grad_ckpt)

    ranker = Stage1V2Ranker(
        backbone,
        stage1_v2=stage1_v2,
        use_cold_mask=use_cold_mask,
        detach_aux=detach_aux,
        dropout=dropout,
        use_physics=use_physics,
        phys_feed_z=phys_feed_z,
        phys_channels=phys_channels,
    ).to(device)
    return cfg, runtime, ranker, resolved_kd_mode


# ---------------------------------------------------------------------------
# Production Training Driver (Vertex Spot A100 / Colab A100/L4 / Kaggle 2xT4)
# ---------------------------------------------------------------------------


def _load_w2h_feed_ids(inputs: Path, raw_dir: Path, train_mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (all_w2h_domain_ids, w2h_train_selection_ids)."""
    from n28_wave2_data import w2h_users

    w2h_files = list(inputs.rglob("ft_w2h.npz"))
    if not w2h_files:
        require(train_mode != "w2h", "ft_w2h.npz is required for --train-mode w2h")
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    require(len(w2h_files) == 1, f"expected 1 ft_w2h.npz, found {len(w2h_files)}")
    with np.load(w2h_files[0], allow_pickle=False) as f:
        all_w2h = np.sort(np.asarray(f["feed_id"], dtype=np.int64))
    sel_w2h = np.sort(np.asarray(w2h_users(inputs, raw_dir), dtype=np.int64))
    return all_w2h, sel_w2h


def _resolve_val_4cell_context(
    raw_dir: Path,
    views: dict,
    cf,
    phys_vt: dict[str, np.ndarray] | None,
    phys_columns: tuple[str, ...] | None,
    novelty_path: Path | None,
    inputs_dir: Path | None = None,
):
    import polars as pl
    from s9_train_items import pieces

    val_entry = views["val"]
    val_view = val_entry["view"]
    val_ord = val_entry["order"]
    val_f_canon = val_entry["feed"][val_ord]
    val_i_canon = val_entry["item"][val_ord]
    val_y_canon = np.asarray(val_view["c_y"], dtype=np.float32)[val_ord]
    offsets = feed_offsets_from_ids(val_f_canon)
    left, length = offsets[:-1], np.diff(offsets)

    obs = {}
    for split in ("val", "test"):
        frame = pl.concat(
            [pl.read_parquet(p, columns=["feed_id", "user_id", "timestamp"], parallel="none") for p in pieces(raw_dir, split)]
        ).sort("feed_id")
        s_ord = views[split]["order"]
        s_starts = feed_offsets_from_ids(views[split]["feed"][s_ord])[:-1]
        require(
            bool(np.array_equal(frame["feed_id"].to_numpy(), views[split]["feed"][s_ord][s_starts])),
            f"{split}: timestamps/users out of canonical feed order",
        )
        obs[split] = (frame["user_id"].to_numpy(), frame["timestamp"].to_numpy())

    val_users, val_ts = obs["val"]
    test_users = obs["test"][0]

    # Map native view feed order -> canonical feed order for hist_len and folds.
    native_f_ord = np.argsort(val_view["feed_id"])
    hist_len = np.diff(val_view["h_off"])[native_f_ord]
    folds = val_entry["folds"][native_f_ord]

    # Unseen-in-Train row mask
    if novelty_path is not None and novelty_path.is_file():
        require(sha256_file(novelty_path) == NOVEL_SHA, "novelty panel SHA mismatch")
        g = (
            pl.scan_parquet(novelty_path)
            .filter(~pl.col("is_test"))
            .select("feed_id", "item_id", "s15_item_train_freq")
            .collect()
            .sort("feed_id", "item_id")
        )
        require(
            bool(np.array_equal(g["feed_id"].to_numpy(), val_f_canon))
            and bool(np.array_equal(g["item_id"].to_numpy(), val_i_canon)),
            "novelty panel keys disagree with canonical Val",
        )
        unseen_mask = g["s15_item_train_freq"].to_numpy() == 0
    else:
        cx_its0 = val_view["c_x"][val_ord, 0].astype(np.float32)
        if not bool(np.isfinite(cx_its0).all()):
            unseen_mask = ~np.isfinite(cx_its0)
        elif cf is not None:
            v_emb = val_view["c_emb"][val_ord]
            v_ok = (v_emb >= 0) & (v_emb < len(cf.val))
            v_rows = np.full(len(v_emb), -1, dtype=np.int32)
            v_rows[v_ok] = cf.val[v_emb[v_ok]]
            unseen_mask = v_rows < 0
        else:
            unseen_mask = np.zeros(len(val_f_canon), dtype=bool)

    if cf is not None:
        v_emb = val_view["c_emb"][val_ord]
        v_ok = (v_emb >= 0) & (v_emb < len(cf.val))
        v_rows = np.full(len(v_emb), -1, dtype=np.int32)
        v_rows[v_ok] = cf.val[v_emb[v_ok]]
        has_raw_cf = v_rows >= 0
    elif phys_vt is not None and phys_columns is not None and "has_raw_cf" in phys_columns:
        col_i = phys_columns.index("has_raw_cf")
        has_raw_cf = phys_vt["val"][val_ord, col_i].astype(np.float32) > 0.5
    elif inputs_dir is not None:
        cf_val_hits = [p for p in Path(inputs_dir).rglob("cf_idx_val_pack.npy") if "avito-cf" in p.parts]
        if len(cf_val_hits) == 1:
            cf_val_idx = np.load(cf_val_hits[0], mmap_mode="r", allow_pickle=False)
            v_emb = val_view["c_emb"][val_ord]
            v_ok = (v_emb >= 0) & (v_emb < len(cf_val_idx))
            v_rows = np.full(len(v_emb), -1, dtype=np.int32)
            v_rows[v_ok] = cf_val_idx[v_emb[v_ok]]
            has_raw_cf = v_rows >= 0
            close_memmap_safe(cf_val_idx)
        else:
            has_raw_cf = np.zeros(len(val_f_canon), dtype=bool)
    else:
        has_raw_cf = np.zeros(len(val_f_canon), dtype=bool)

    return dict(
        val_y=val_y_canon,
        left=left,
        length=length,
        users=val_users,
        ts=val_ts,
        hist_len=hist_len,
        test_users=test_users,
        unseen_row_mask=unseen_mask,
        has_raw_cf_row_mask=has_raw_cf,
        folds=folds,
    )


def _load_optional_physics(args, train_data, views: dict, w2h_sel: np.ndarray, device: torch.device):
    """Load 24-ch physics shards if --phys-dir is passed; strictly reject emb_drift."""
    if args.phys_dir is None or args.no_physics:
        return None, None, None, None, None
    import v4_mono_full as v4phys

    phys_dir = Path(args.phys_dir)
    require(phys_dir.is_dir(), f"--phys-dir does not exist: {phys_dir}")
    shard_paths = sorted(phys_dir.rglob("v4_train_physics_s*of*.npz"))
    if not shard_paths:
        shard_paths = sorted(phys_dir.rglob("v4_pilot_train_s*of*.npz"))
    if not shard_paths:
        shard_paths = sorted(phys_dir.rglob("v4_pilot_train.npz"))
    require(len(shard_paths) > 0, f"no Train physics shards found in {phys_dir}")

    w2h_files = list(args.inputs.rglob("ft_w2h.npz"))
    w2h_sha = sha256_file(w2h_files[0]) if w2h_files else "none"
    roster, train_phys_arr, info = v4phys.load_train_physics_and_roster(
        shard_paths,
        train_data.views,
        use_physics=True,
        w2h_feed_ids=w2h_sel,
        w2h_roster_sha=w2h_sha,
        phys_mmap_cache=args.phys_cache,
        phys_in_ram=bool(getattr(args, "phys_in_ram", False)),
    )
    columns = tuple(info["columns"])
    assert_no_banned_drift_columns(columns)
    require(len(columns) == 24, f"expected 24 physics channels, got {len(columns)}")

    sampled = v4phys.sample_canonical_phys_rows(roster, train_phys_arr, sample_rows=100_000, seed=args.seed)
    scaler = RobustScaler.fit(sampled, seed=args.seed)
    phys_vt = {}
    for split in ("val", "test"):
        matches = list(phys_dir.rglob(f"v4_{split}_physics.npz"))
        require(len(matches) == 1, f"expected 1 v4_{split}_physics.npz in {phys_dir}, got {len(matches)}")
        panel = v4phys.load_physics_npz(matches[0])
        assert_no_banned_drift_columns(panel["columns"])
        require(tuple(panel["columns"]) == columns, f"Train and {split} physics columns differ")
        row_map = v4phys.align_physics_to_pack2_view(panel, views[split]["view"], require_full_coverage=True)
        phys_vt[split] = np.asarray(panel["X"][row_map], dtype=np.float32)

    scaler_dev = (torch.from_numpy(scaler.median).to(device), torch.from_numpy(scaler.scale).to(device))
    return roster, train_phys_arr, phys_vt, scaler, (scaler_dev, columns)


def _iter_pl_batches_with_phys(
    stream,
    runtime,
    device: torch.device,
    *,
    size: int,
    cf,
    epoch: int,
    max_candidates: int | None,
    start: int,
    phys_test: np.ndarray | None,
    phys_scaler_dev: tuple[torch.Tensor, torch.Tensor] | None,
    phys_feed_z: bool,
):
    """Yield (pl_part, phys_tensor_or_None) aligned with TestPLStream deterministic order."""
    from n28_wave2_run import inputs_for

    lengths = np.diff(stream.offsets)
    eligible = np.arange(len(lengths)) if max_candidates is None else np.flatnonzero(lengths <= max_candidates)
    ids = np.random.default_rng(np.random.SeedSequence([44, epoch])).permutation(eligible)
    for at in range(start * size, len(ids), size):
        chosen = ids[at : at + size]
        batch, table = inputs_for(runtime, stream.view, chosen, stream.entry["table"], device, cf, "test")
        for col in SUPERVISED_FIELDS:
            batch.pop(col, None)
        mask = batch["c_mask"]
        soft = np.zeros(tuple(mask.shape), dtype=np.float32)
        for row_i, fid in enumerate(chosen):
            lo, hi = stream.offsets[fid : fid + 2]
            soft[row_i, : hi - lo] = stream.target[lo:hi]
        p_t = None
        if phys_test is not None and phys_scaler_dev is not None:
            p_t = padded_physics(
                phys_test, stream.offsets[chosen], lengths[chosen], mask, phys_scaler_dev, phys_feed_z
            )
        part = (
            batch,
            table,
            torch.from_numpy(soft).to(device),
            torch.from_numpy(stream.weights[chosen]).to(device),
            stream.format,
            stream.temperature,
        )
        yield part, p_t


def _open_test_pl(args, test_entry: dict):
    """Validate optional opt-in --test-pl with strict Slot-1 / Slot-2 provenance."""
    if args.test_pl is None:
        return None, {
            "slot_policy": "slot1_clean",
            "external_teacher": False,
            "external_pack_fraction": 0.0,
            "training_updates_on_val": 0,
            "valft_input": False,
            "test_pl_sha256": None,
            "pl_scope": None,
            "pl_excluded_folds": [],
        }
    from n44_test_pl import TestPLStream

    require(args.test_pl_sha is not None, "--test-pl requires --test-pl-sha")
    require(sha256_file(args.test_pl) == args.test_pl_sha.lower(), "--test-pl manifest SHA changed")
    doc = json.loads(args.test_pl.read_bytes())
    is_external = bool(doc.get("external_teacher", False))
    if is_external:
        require(
            args.allow_external_teacher,
            "external --test-pl is forbidden for Slot 1; pass --allow-external-teacher explicitly for Slot 2",
        )
    stream = TestPLStream(
        test_entry,
        args.test_pl,
        args.test_pl_sha.lower(),
        allow_scoped_s19_pl=bool(args.allow_scoped_s19_pl),
    )
    val_updates = int(doc.get("training_updates_on_val", 0))
    meta = {
        "slot_policy": "slot2_external_only" if is_external else "slot1_clean",
        "external_teacher": is_external,
        "external_pack_fraction": 1.0 if is_external else 0.0,
        "training_updates_on_val": val_updates,
        "valft_input": bool(val_updates > 0),
        "test_pl_sha256": args.test_pl_sha.lower(),
        "pl_scope": getattr(stream, "pl_scope", None),
        "pl_excluded_folds": list(getattr(stream, "pl_excluded_folds", [])),
    }
    return stream, meta


def run_production(args: argparse.Namespace) -> dict:
    """Run full production Stage-1 v2 training, Spot checkpointing/resume, eval, and exports."""
    arm = canonical_arm(args.arm)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    launcher = Path(args.launcher) if args.launcher is not None else default_launcher()
    device = resolve_device(args.device)
    precision = resolve_precision(device, args.precision)
    configure_cpu_limits(args.threads)

    os.environ["AVITO_IN"] = str(Path(args.inputs).resolve())
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False

    epochs = int(args.epochs) if args.epochs is not None else (1 if args.train_mode == "w2h" else 3)
    require(epochs >= 1, "--epochs must be >= 1")
    need_teacher = (args.kd_weight_start > 0.0) or (args.kd_weight_end > 0.0)

    t_start = time.monotonic()
    with runtime_from(launcher) as hashes:
        import n25_clean_train as clean
        from n26_full_train_windows import TrainWindows
        from n28_wave2_contract import WIN_SHA
        from n28_wave2_data import evaluation, selected_batches
        from n28_wave2_run import cf_data, inputs_for
        from n29_mega import MegaConfig, module_for as mega_module
        from n31_titan3 import fit_edges
        from n32_wave25_data import train_rows
        import n45_ultra_runtime as n45

        teacher_file = args.teacher_file
        teacher_sha = args.teacher_sha
        if teacher_file is None:
            hits = list(Path(args.inputs).rglob(HISTORICAL_TEACHER))
            if hits:
                teacher_file = hits[0]
                teacher_sha = teacher_sha or G4_SHA
            elif need_teacher:
                raise ValueError(f"KD > 0 requires --teacher-file or {HISTORICAL_TEACHER} in --inputs")

        train_data = TrainWindows(args.inputs, str(teacher_file) if teacher_file else None, teacher_sha)
        require(sha256_file(train_data.manifest) == WIN_SHA, "Win48h manifest SHA changed")
        all_w2h_ids, w2h_sel_ids = _load_w2h_feed_ids(args.inputs, train_data.raw, args.train_mode)

        if args.train_mode == "w2h":
            steps_per_epoch = math.ceil(len(w2h_sel_ids) / args.batch_size)
        else:
            require(
                args.batch_size == 64,
                "--train-mode full uses pinned logical batch size 64; adjust --micro to control VRAM",
            )
            census = n45.train_census(train_data, args.include_h1)
            steps_per_epoch = math.ceil(census["train_feeds"] / args.batch_size)
        total_steps = epochs * steps_per_epoch

        edges = fit_edges(train_data)
        evaluator = mega_module(MegaConfig())
        evaluator.XSTAT.update(mu=train_data.xmu, sd=train_data.xsd)

        with tempfile.TemporaryDirectory(prefix="s1v2-eval-views-", dir=out) as eval_tmp:
            views = evaluation(args.inputs, train_data, clean, evaluator, Path(eval_tmp))
            use_physics = (args.phys_dir is not None) and (not args.no_physics)
            phys_roster, train_phys_arr, phys_vt, phys_scaler, phys_pack = _load_optional_physics(
                args, train_data, views, w2h_sel_ids, device
            )
            phys_scaler_dev, phys_columns = phys_pack if phys_pack is not None else (None, None)

            cfg, runtime, ranker, resolved_kd_mode = build_ranker(
                arm,
                args.model_size,
                train_data,
                edges,
                device,
                epochs=epochs,
                fresh46=args.fresh46,
                kd_mode=args.kd_mode,
                stage1_v2=args.stage1_v2,
                use_cold_mask=args.use_cold_mask,
                detach_aux=args.detach_aux,
                dropout=args.dropout,
                use_physics=use_physics,
                phys_feed_z=not args.phys_no_feed_z,
                phys_channels=24,
                hstu_fast_attn=args.hstu_fast_attn,
                no_grad_ckpt=args.no_grad_ckpt,
                teacher_file=str(teacher_file) if teacher_file else None,
                teacher_sha=teacher_sha,
                seed=args.seed,
            )

            donor_info = None
            if args.init_from_ckpt is not None:
                donor_info = load_donor_checkpoint(
                    ranker,
                    Path(args.init_from_ckpt),
                    expected_sha=args.init_from_ckpt_sha,
                    use_ema=not args.no_ema_init,
                    load_patch=args.load_patch_from_ckpt,
                )
                if not args.quiet:
                    log(f"S1V2_WARM_START donor={donor_info}")

            cf = cf_data(args.inputs, "enhanced_cf", train_data, views) if cfg.cf else None
            if args.cold_cf_bridge is not None:
                from ultra_cf_bridge import bind_bridge

                bind_bridge(cf, args.cold_cf_bridge, args.cold_cf_bridge_sha, device)

            pl_stream, pl_meta = _open_test_pl(args, views["test"])

            # Construct optimizer & EMA AFTER Stage1V2Patch and optional PhysAdapter24 are registered.
            warmup_steps = (
                int(args.warmup_steps)
                if args.warmup_steps is not None and args.warmup_steps > 0
                else max(1, int(round(args.warmup_frac * total_steps)))
            )
            optimizer, scheduler = build_optimizer_and_schedule(
                ranker,
                lr=args.lr,
                weight_decay=args.weight_decay,
                total_steps=total_steps,
                warmup_steps=warmup_steps,
                lr_floor=args.lr_floor,
                device=device,
            )
            grad_scaler = torch.amp.GradScaler("cuda", init_scale=128.0, growth_interval=200, enabled=(precision == "fp16"))
            ema = AveragedModel(ranker, multi_avg_fn=get_ema_multi_avg_fn(args.ema), use_buffers=True)
            if donor_info is not None:
                ema.update_parameters(ranker)

            binding = {
                "arm": arm,
                "model_size": args.model_size,
                "train_mode": args.train_mode,
                "stage1_v2": bool(args.stage1_v2),
                "use_cold_mask": bool(args.use_cold_mask),
                "detach_aux": bool(args.detach_aux),
                "dropout": float(args.dropout),
                "weight_decay": float(args.weight_decay),
                "lr": float(args.lr),
                "ema": float(args.ema),
                "kd_weight_start": float(args.kd_weight_start),
                "kd_weight_end": float(args.kd_weight_end),
                "kd_mode": resolved_kd_mode,
                "aux_weight": float(args.aux_weight),
                "gen_weight": float(args.gen_weight),
                "use_physics": bool(use_physics),
                "phys_columns": list(phys_columns) if phys_columns is not None else None,
                "epochs": epochs,
                "steps_per_epoch": steps_per_epoch,
                "total_steps": total_steps,
                "batch_size": int(args.batch_size),
                "micro": int(args.micro),
                "precision": precision,
                "include_h1": bool(args.include_h1),
                "seed": int(args.seed),
                "teacher_sha": teacher_sha,
                "test_pl_sha256": pl_meta["test_pl_sha256"],
                "cold_cf_bridge_sha256": args.cold_cf_bridge_sha,
                "donor_init": donor_info,
                "win_sha256": WIN_SHA,
                "cf_sha256": cf.files if cf is not None else {},
                "runtime_source_sha256": hashes,
                "trainer_sha256": sha256_file(Path(__file__)),
            }

            # Upgrade #6: Auto-resume from local resume_latest.pt or --gcs-sync-dir
            resume_path = Path(args.resume_ckpt) if args.resume_ckpt is not None else None
            if resume_path is None and args.auto_resume:
                cand = out / "resume_latest.pt"
                if not cand.is_file() and args.gcs_sync_dir:
                    pull_file_from_gcs("resume_latest.pt", args.gcs_sync_dir, cand, quiet=args.quiet)
                if cand.is_file():
                    resume_path = cand

            start_epoch = 0
            start_cursor = 0
            global_step = 0
            if resume_path is not None and resume_path.is_file():
                saved = load_atomic_checkpoint(
                    resume_path,
                    ranker,
                    ema,
                    optimizer,
                    scheduler,
                    grad_scaler,
                    expected_binding=binding,
                    device=device,
                )
                start_epoch = int(saved["epoch"])
                start_cursor = int(saved["epoch_cursor"])
                global_step = int(saved["global_step"])
                if saved.get("phys_scaler") is not None and use_physics:
                    phys_scaler = RobustScaler.from_dict(saved["phys_scaler"])
                    phys_scaler_dev = (
                        torch.from_numpy(phys_scaler.median).to(device),
                        torch.from_numpy(phys_scaler.scale).to(device),
                    )
                if start_cursor >= steps_per_epoch:
                    start_epoch += 1
                    start_cursor = 0
                if not args.quiet:
                    log(f"S1V2_RESUMED ep={start_epoch} cursor={start_cursor} global_step={global_step}/{total_steps}")

            val_ctx = _resolve_val_4cell_context(
                train_data.raw, views, cf, phys_vt, phys_columns, args.novelty, inputs_dir=args.inputs
            )

            # Spot-preemption SIGTERM handler
            preempt_event = threading.Event()
            prev_sigterm = None
            if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):

                def _handle_sigterm(_signum, _frame):
                    preempt_event.set()
                    log("S1V2_SIGTERM_RECEIVED scheduling graceful atomic checkpoint & GCS sync after current step!")

                prev_sigterm = signal.getsignal(signal.SIGTERM)
                signal.signal(signal.SIGTERM, _handle_sigterm)

            checkpoints: dict[str, dict] = {}
            epoch_reports: dict[str, dict] = {}
            completed_updates = 0
            preempted_cleanly = False

            try:
                for ep in range(start_epoch, epochs):
                    cursor = start_cursor if ep == start_epoch else 0
                    pl_total = (
                        n45.test_batch_count(pl_stream, args.pl_batch, args.pl_max_candidates)
                        if (pl_stream is not None and (ep > 0 or args.train_mode == "w2h"))
                        else 0
                    )
                    pl_cursor = cursor * pl_total // max(steps_per_epoch, 1)
                    pl_iter = (
                        _iter_pl_batches_with_phys(
                            pl_stream,
                            runtime,
                            device,
                            size=args.pl_batch,
                            cf=cf,
                            epoch=ep,
                            max_candidates=args.pl_max_candidates,
                            start=pl_cursor,
                            phys_test=None if phys_vt is None else phys_vt["test"],
                            phys_scaler_dev=phys_scaler_dev,
                            phys_feed_z=not args.phys_no_feed_z,
                        )
                        if pl_total > 0
                        else None
                    )
                    if args.train_mode == "w2h":
                        row_iter = (
                            (v, ids, train_data.table, "train")
                            for idx, (v, ids) in enumerate(
                                selected_batches(train_data, runtime, w2h_sel_ids, 281126 + ep, args.batch_size)
                            )
                            if idx >= cursor
                        )
                    else:
                        row_iter = train_rows(
                            train_data, runtime, f"ep{ep % 3}", None, cursor, include_h1=args.include_h1
                        )

                    log_t0 = time.monotonic()
                    log_feeds = 0
                    for step_in_ep, row in enumerate(row_iter, cursor + 1):
                        view, ids, table_arr, _ = row
                        batch, compact = inputs_for(runtime, view, ids, table_arr, device, cf, "train")
                        batch_fids = np.asarray(view["feed_id"][ids], dtype=np.int64)
                        if args.train_mode == "w2h":
                            is_w2h = torch.ones(len(ids), dtype=torch.bool, device=device)
                        elif len(all_w2h_ids):
                            pos_idx = np.searchsorted(all_w2h_ids, batch_fids)
                            safe = np.minimum(pos_idx, len(all_w2h_ids) - 1)
                            is_w2h = torch.from_numpy((pos_idx < len(all_w2h_ids)) & (all_w2h_ids[safe] == batch_fids)).to(device)
                        else:
                            is_w2h = torch.zeros(len(ids), dtype=torch.bool, device=device)

                        phys_t = None
                        if use_physics and phys_roster is not None and train_phys_arr is not None:
                            where = np.searchsorted(phys_roster.feed_id, batch_fids)
                            safe = np.minimum(where, len(phys_roster.feed_id) - 1)
                            hit = (where < len(phys_roster.feed_id)) & (phys_roster.feed_id[safe] == batch_fids)
                            if bool(hit.all()):
                                p_starts = phys_roster.phys_row_start[safe]
                                p_lens = phys_roster.c_len[safe]
                                phys_t = padded_physics(
                                    train_phys_arr, p_starts, p_lens, batch["c_mask"], phys_scaler_dev, not args.phys_no_feed_z
                                )
                            else:
                                n_cols = int(train_phys_arr.shape[1])
                                padded = np.zeros((*batch["c_mask"].shape, n_cols), dtype=np.float32)
                                if phys_scaler is not None:
                                    padded[:] = phys_scaler.median[None, None, :]
                                for row_i in range(len(batch_fids)):
                                    if hit[row_i]:
                                        s_idx = int(safe[row_i])
                                        st = int(phys_roster.phys_row_start[s_idx])
                                        cnt = int(phys_roster.c_len[s_idx])
                                        padded[row_i, :cnt] = train_phys_arr[st : st + cnt]
                                phys_t = standardize_physics(
                                    torch.from_numpy(padded).to(batch["c_mask"].device),
                                    batch["c_mask"],
                                    phys_scaler_dev,
                                    not args.phys_no_feed_z,
                                )

                        global_step += 1
                        rep = train_one_step(
                            runtime,
                            ranker,
                            ema,
                            optimizer,
                            scheduler,
                            grad_scaler,
                            batch,
                            compact,
                            is_w2h,
                            phys=phys_t,
                            global_step=global_step,
                            total_steps=total_steps,
                            kd_weight_start=args.kd_weight_start,
                            kd_weight_end=args.kd_weight_end,
                            kd_mode=resolved_kd_mode,
                            aux_weight=args.aux_weight,
                            gen_weight=args.gen_weight,
                            micro=args.micro,
                            precision=precision,
                            grad_clip=args.grad_clip,
                            cold_bridge=getattr(cf, "cold_bridge", None) if cf is not None else None,
                        )
                        completed_updates += 1
                        log_feeds += rep["feeds"]

                        # Interleaved opt-in Test PL step if due
                        before_pl = (step_in_ep - 1) * pl_total // max(steps_per_epoch, 1)
                        after_pl = step_in_ep * pl_total // max(steps_per_epoch, 1)
                        if after_pl > before_pl and pl_iter is not None:
                            for _ in range(after_pl - before_pl):
                                pl_item = next(pl_iter, None)
                                require(pl_item is not None, "Test PL iterator exhausted early")
                                pl_part, pl_phys_t = pl_item
                                test_pl_step(
                                    ranker,
                                    ema,
                                    optimizer,
                                    grad_scaler,
                                    pl_part,
                                    phys=pl_phys_t,
                                    factor=args.pl_factor,
                                    kd_mode=resolved_kd_mode,
                                    precision=precision,
                                    grad_clip=args.grad_clip,
                                )
                            pl_cursor = after_pl

                        if not args.quiet and (global_step % args.log_every == 0 or global_step == total_steps):
                            fps = log_feeds / max(time.monotonic() - log_t0, 1e-6)
                            log(
                                f"S1V2_STEP ep={ep} {global_step:05d}/{total_steps} "
                                f"loss={rep['loss']:.4f} clk={rep['click_loss']:.4f} "
                                f"kd={rep['kd_loss']:.4f}(w={rep['kd_weight']:.2f}) "
                                f"gen={rep['gen_loss']:.4f} cold={rep['cold_frac']:.2f} "
                                f"lr={rep['lr']:.2e} gn={rep['grad_norm']:.2f} fps={fps:.1f}"
                            )
                            log_t0 = time.monotonic()
                            log_feeds = 0

                        hit_stop = (
                            (args.stop_after_steps is not None and args.stop_after_steps > 0 and global_step >= args.stop_after_steps and global_step < total_steps)
                            or (args.max_updates is not None and completed_updates >= args.max_updates and global_step < total_steps)
                            or (args.soft_seconds is not None and (time.monotonic() - t_start) >= args.soft_seconds and global_step < total_steps)
                        )
                        periodic = (
                            args.checkpoint_every_steps > 0
                            and global_step % args.checkpoint_every_steps == 0
                            and global_step < total_steps
                        )
                        if preempt_event.is_set() or hit_stop or periodic:
                            rec = save_atomic_checkpoint(
                                out / "resume_latest.pt",
                                ranker,
                                ema,
                                optimizer,
                                scheduler,
                                grad_scaler,
                                binding=binding,
                                epoch=ep,
                                epoch_cursor=step_in_ep,
                                global_step=global_step,
                                total_steps=total_steps,
                                test_pl_cursor=pl_cursor,
                                xmu=train_data.xmu,
                                xsd=train_data.xsd,
                                phys_scaler=phys_scaler,
                                phys_columns=phys_columns,
                                device=device,
                                telemetry=rep,
                            )
                            checkpoints["resume_latest"] = rec
                            sync_res = sync_file_to_gcs(out / "resume_latest.pt", args.gcs_sync_dir, quiet=args.quiet)
                            if preempt_event.is_set() or hit_stop:
                                preempted_cleanly = True
                                receipt = {
                                    "status": "PREEMPTED_CHECKPOINTED",
                                    "reason": "sigterm" if preempt_event.is_set() else "budget_or_stop_step",
                                    "arm": arm,
                                    "epoch": ep,
                                    "epoch_cursor": step_in_ep,
                                    "global_step": global_step,
                                    "total_steps": total_steps,
                                    "resume_checkpoint": rec,
                                    "gcs_sync": sync_res,
                                }
                                json_out(out / "preemption_receipt.json", receipt)
                                sync_file_to_gcs(out / "preemption_receipt.json", args.gcs_sync_dir, quiet=args.quiet)
                                return receipt

                    # Epoch complete: save atomic ckpt_ep{ep}.pt + resume_latest.pt + optional Val eval
                    ep_ckpt = out / f"ckpt_ep{ep}.pt"
                    checkpoints[f"ckpt_ep{ep}"] = save_atomic_checkpoint(
                        ep_ckpt,
                        ranker,
                        ema,
                        optimizer,
                        scheduler,
                        grad_scaler,
                        binding=binding,
                        epoch=ep,
                        epoch_cursor=steps_per_epoch,
                        global_step=global_step,
                        total_steps=total_steps,
                        test_pl_cursor=pl_cursor,
                        xmu=train_data.xmu,
                        xsd=train_data.xsd,
                        phys_scaler=phys_scaler,
                        phys_columns=phys_columns,
                        device=device,
                    )
                    checkpoints["resume_latest"] = save_atomic_checkpoint(
                        out / "resume_latest.pt",
                        ranker,
                        ema,
                        optimizer,
                        scheduler,
                        grad_scaler,
                        binding=binding,
                        epoch=ep,
                        epoch_cursor=steps_per_epoch,
                        global_step=global_step,
                        total_steps=total_steps,
                        test_pl_cursor=pl_cursor,
                        xmu=train_data.xmu,
                        xsd=train_data.xsd,
                        phys_scaler=phys_scaler,
                        phys_columns=phys_columns,
                        device=device,
                    )
                    sync_file_to_gcs(out / "resume_latest.pt", args.gcs_sync_dir, quiet=args.quiet)

                    if not args.skip_mid_eval and ep < epochs - 1:
                        rng_save = _snapshot_rng(device)
                        try:
                            eval_model = ema.module if int(ema.n_averaged.item()) > 0 else ranker
                            v_sc, _, _, _ = predict_vt_split(
                                eval_model,
                                runtime,
                                views["val"],
                                cf,
                                device,
                                "val",
                                batch_size=args.score_batch,
                                precision=precision,
                                phys_values=None if phys_vt is None else phys_vt["val"],
                                phys_scaler_dev=phys_scaler_dev,
                                dual_head_alpha=args.dual_head_alpha,
                            )
                            ep_slices, ep_cells = evaluate_val_slices_4cell(v_sc, **val_ctx, fixture=False)
                            ep_doc = {"epoch": ep, "global_step": global_step, "slices": ep_slices, "cells": ep_cells}
                            epoch_reports[f"ep{ep}"] = ep_doc
                            ep_json = out / f"epoch_{ep}_eval.json"
                            json_out(ep_json, ep_doc)
                            sync_file_to_gcs(ep_json, args.gcs_sync_dir, quiet=args.quiet)
                        finally:
                            _restore_rng(rng_save, device)

                # Final save + canonical Val/Test + optional 64d PCA hidden export
                if not preempted_cleanly:
                    stage_tag = "w2h" if args.train_mode == "w2h" else f"ep{min(epochs - 1, 2)}"
                    final_ckpt = save_atomic_checkpoint(
                        out / "ckpt_final.pt",
                        ranker,
                        ema,
                        optimizer,
                        scheduler,
                        grad_scaler,
                        binding=binding,
                        epoch=epochs - 1,
                        epoch_cursor=steps_per_epoch,
                        global_step=global_step,
                        total_steps=total_steps,
                        test_pl_cursor=0,
                        xmu=train_data.xmu,
                        xsd=train_data.xsd,
                        phys_scaler=phys_scaler,
                        phys_columns=phys_columns,
                        device=device,
                    )
                    checkpoints["ckpt_final"] = final_ckpt
                    eval_model = ema.module if int(ema.n_averaged.item()) > 0 else ranker
                    seal = {
                        "arm": arm,
                        "stage": stage_tag,
                        "model_size": args.model_size,
                        "stage1_v2": bool(args.stage1_v2),
                        "checkpoint_file": final_ckpt["file"],
                        "checkpoint_sha256": final_ckpt["sha256"],
                        **pl_meta,
                    }
                    hidden_name = args.hidden_name or f"{arm}_s1v2"
                    hidden_prefix = args.hidden_prefix or re.sub(r"[^a-zA-Z0-9_]", "_", hidden_name.lower())
                    vt_scores, f_manifest, h_manifest = publish_vt_artifacts(
                        out,
                        eval_model,
                        runtime,
                        views,
                        cf,
                        device,
                        batch_size=args.score_batch,
                        precision=precision,
                        seal=seal,
                        phys_vt=phys_vt,
                        phys_scaler_dev=phys_scaler_dev,
                        export_hidden=bool(args.export_hidden),
                        hidden_dim=args.hidden_dim,
                        hidden_svd_samples=args.hidden_svd_samples,
                        hidden_name=hidden_name,
                        hidden_prefix=hidden_prefix,
                        export_teacher=bool(args.export_teacher_scores),
                        dual_head_alpha=args.dual_head_alpha,
                        canonical=CANON,
                        proof=False,
                    )
                    final_slices, final_cells = evaluate_val_slices_4cell(vt_scores["val"], **val_ctx, fixture=False)
                    report = {
                        "status": "COMPLETE",
                        "arm": arm,
                        "stage": stage_tag,
                        "slot_policy": pl_meta["slot_policy"],
                        "external_teacher": pl_meta["external_teacher"],
                        "external_pack_fraction": pl_meta["external_pack_fraction"],
                        "stage1_v2": bool(args.stage1_v2),
                        "binding": binding,
                        "checkpoints": checkpoints,
                        "epoch_reports": epoch_reports,
                        "val_slices": final_slices,
                        "val_4cell": final_cells,
                        "forecast_manifest_sha256": sha256_file(out / FORECAST_MANIFEST),
                        "hidden_manifest": h_manifest,
                        "wall_seconds": round(time.monotonic() - t_start, 2),
                        "peak_rss_mb": peak_rss_mb(),
                    }
                    json_out(out / "stage1v2_report.json", report)
                    for sync_name in (
                        "ckpt_final.pt",
                        "val_scores.npz",
                        "test_scores.npz",
                        FORECAST_MANIFEST,
                        "stage1v2_report.json",
                    ):
                        sync_file_to_gcs(out / sync_name, args.gcs_sync_dir, quiet=args.quiet)
                    if h_manifest is not None:
                        sync_file_to_gcs(out / h_manifest["npz"]["file"], args.gcs_sync_dir, quiet=args.quiet)
                        sync_file_to_gcs(out / HIDDEN_MANIFEST, args.gcs_sync_dir, quiet=args.quiet)
                    if not args.quiet:
                        log(
                            f"S1V2_COMPLETE arm={arm} A_disjoint={final_slices['A_disjoint']['ndcg']} "
                            f"Oracle_B={final_slices['Oracle_B']['ndcg']} Day2_B={final_slices['Day2_Oracle_B']['ndcg']}"
                        )
                    return report
            finally:
                if train_phys_arr is not None:
                    close_memmap_safe(train_phys_arr)
                for entry in views.values():
                    close_memmap_safe(entry["view"].get("c_win"))
                if prev_sigterm is not None and hasattr(signal, "SIGTERM"):
                    signal.signal(signal.SIGTERM, prev_sigterm)
    return {}


# ---------------------------------------------------------------------------
# Comprehensive CPU Self-Test (--self-test --threads 2)
# ---------------------------------------------------------------------------


def _fake_view(rng: np.random.Generator, ids: list[int], lengths: list[int], hs: list[int], offset: int = 0):
    size = int(sum(lengths))
    nh = int(sum(hs))
    table = rng.integers(-127, 127, (512, 128), dtype=np.int8)
    table[-1] = 0
    pos_parts = [np.arange(n, dtype=np.int64) for n in lengths]
    y_parts = []
    for n in lengths:
        y = np.zeros(n, dtype=np.float32)
        y[min(2, n - 1)] = 1.0
        if n > 10:
            y[n - 2] = 1.0
        y_parts.append(y)
    cx = rng.normal(0.0, 1.0, (size, 32)).astype(np.float32)
    view = {
        "feed_id": np.asarray(ids, dtype=np.int32),
        "c_off": np.r_[0, np.cumsum(lengths)].astype(np.int64),
        "h_off": np.r_[0, np.cumsum(hs)].astype(np.int64),
        "item_id": np.arange(offset + size, offset, -1, dtype=np.int32),
        "c_emb": rng.integers(0, 510, size, dtype=np.int32),
        "h_emb": rng.integers(0, 510, nh, dtype=np.int32),
        "_zero": 511,
        "c_f": rng.random((size, 5), dtype=np.float32),
        "c_x": cx,
        "c_win": rng.random((size, 13), dtype=np.float32),
        "u_emb": table[np.arange(len(ids)) % 510].copy(),
        "c_cat": rng.integers(1, 32, size, dtype=np.int64),
        "h_cat": rng.integers(1, 32, nh, dtype=np.int64),
        "h_type": rng.integers(1, 11, nh, dtype=np.int64),
        "h_src": rng.integers(1, 31, nh, dtype=np.int64),
        "c_pos": np.concatenate(pos_parts),
        "c_y": np.concatenate(y_parts),
        "c_kd": rng.normal(size=size).astype(np.float32),
    }
    return view, table


def _fake_entry(view: dict, table: np.ndarray) -> dict:
    f = np.repeat(view["feed_id"], np.diff(view["c_off"]))
    i = view["item_id"]
    return {"view": view, "table": table, "feed": f, "item": i, "order": np.lexsort((i, f))}


def _run_synthetic_episode(
    arm: str,
    runtime_data,
    edges: torch.Tensor,
    train_steps_data: list[tuple[dict, np.ndarray, np.ndarray, np.ndarray]],
    views: dict,
    cf,
    device: torch.device,
    out_dir: Path,
    *,
    seed: int = 41612,
    total_steps: int = 4,
    stop_after_steps: int = 0,
    auto_resume: bool = False,
    gcs_sync_dir: Path | None = None,
    kd_start: float = 1.5,
    kd_end: float = 0.0,
    dropout: float = 0.06,
    micro: int = 2,
    use_physics: bool = False,
    phys_train: list[np.ndarray] | None = None,
    phys_vt: dict[str, np.ndarray] | None = None,
    phys_scaler: RobustScaler | None = None,
    init_from_ckpt: Path | None = None,
    export_hidden: bool = False,
) -> dict:
    """Deterministic synthetic training + atomic Spot/GCS resume + eval runner for CPU self-test."""
    from n28_wave2_run import inputs_for

    out_dir.mkdir(parents=True, exist_ok=True)
    _, runtime, ranker, kd_mode = build_ranker(
        arm,
        "d64",
        runtime_data,
        edges,
        device,
        epochs=1,
        fresh46=True,
        kd_mode="auto",
        stage1_v2=True,
        use_cold_mask=True,
        detach_aux=True,
        dropout=dropout,
        use_physics=use_physics,
        phys_feed_z=True,
        phys_channels=24,
        hstu_fast_attn=False,
        no_grad_ckpt=False,
        seed=seed,
    )
    if init_from_ckpt is not None:
        load_donor_checkpoint(ranker, init_from_ckpt, use_ema=True, load_patch=False)

    optimizer, scheduler = build_optimizer_and_schedule(
        ranker,
        lr=1e-3,
        weight_decay=0.01,
        total_steps=total_steps,
        warmup_steps=1,
        lr_floor=0.05,
        device=device,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    ema = AveragedModel(ranker, multi_avg_fn=get_ema_multi_avg_fn(0.90), use_buffers=True)
    if init_from_ckpt is not None:
        ema.update_parameters(ranker)

    binding = {
        "arm": arm,
        "model_size": "d64",
        "train_mode": "full",
        "stage1_v2": True,
        "use_cold_mask": True,
        "detach_aux": True,
        "dropout": float(dropout),
        "kd_weight_start": float(kd_start),
        "kd_weight_end": float(kd_end),
        "kd_mode": kd_mode,
        "use_physics": bool(use_physics),
        "epochs": 1,
        "total_steps": int(total_steps),
        "test_pl_sha256": None,
        "cold_cf_bridge_sha256": None,
    }
    phys_scaler_dev = (
        (torch.from_numpy(phys_scaler.median).to(device), torch.from_numpy(phys_scaler.scale).to(device))
        if (use_physics and phys_scaler is not None)
        else None
    )

    start_step = 0
    if auto_resume:
        cand = out_dir / "resume_latest.pt"
        if not cand.is_file() and gcs_sync_dir is not None:
            pulled = pull_file_from_gcs("resume_latest.pt", str(gcs_sync_dir), cand, quiet=True)
            require(pulled and cand.is_file(), "auto-resume failed to pull resume_latest.pt from gcs_sync_dir")
        saved = load_atomic_checkpoint(
            cand, ranker, ema, optimizer, scheduler, scaler, expected_binding=binding, device=device
        )
        start_step = int(saved["global_step"])
    else:
        torch.manual_seed(seed + 77)
        np.random.seed(seed + 77)
        random.seed(seed + 77)

    step_reports = []
    for step_idx in range(start_step + 1, total_steps + 1):
        view, ids, table_arr, w2h_flags = train_steps_data[step_idx - 1]
        batch, compact = inputs_for(runtime, view, ids, table_arr, device, cf, "train")
        is_w2h = torch.from_numpy(w2h_flags.astype(bool)).to(device)
        p_t = None
        if use_physics and phys_train is not None and phys_scaler_dev is not None:
            offs = view["c_off"]
            p_t = padded_physics(
                phys_train[step_idx - 1], offs[ids], np.diff(offs)[ids], batch["c_mask"], phys_scaler_dev, True
            )
        rep = train_one_step(
            runtime,
            ranker,
            ema,
            optimizer,
            scheduler,
            scaler,
            batch,
            compact,
            is_w2h,
            phys=p_t,
            global_step=step_idx,
            total_steps=total_steps,
            kd_weight_start=kd_start,
            kd_weight_end=kd_end,
            kd_mode=kd_mode,
            aux_weight=1.0,
            gen_weight=0.5,
            micro=micro,
            precision="fp32",
            grad_clip=5.0,
            cold_bridge=getattr(cf, "cold_bridge", None) if cf is not None else None,
        )
        step_reports.append(rep)
        if stop_after_steps > 0 and step_idx >= stop_after_steps and step_idx < total_steps:
            rec = save_atomic_checkpoint(
                out_dir / "resume_latest.pt",
                ranker,
                ema,
                optimizer,
                scheduler,
                scaler,
                binding=binding,
                epoch=0,
                epoch_cursor=step_idx,
                global_step=step_idx,
                total_steps=total_steps,
                test_pl_cursor=0,
                xmu=runtime_data.xmu,
                xsd=runtime_data.xsd,
                phys_scaler=phys_scaler,
                phys_columns=tuple(f"col{k}" for k in range(24)) if use_physics else None,
                device=device,
                telemetry=rep,
            )
            sync_res = sync_file_to_gcs(
                out_dir / "resume_latest.pt", str(gcs_sync_dir) if gcs_sync_dir else None, quiet=True
            )
            preempt_doc = {
                "status": "PREEMPTED_CHECKPOINTED",
                "reason": "stop_after_steps",
                "global_step": step_idx,
                "resume_checkpoint": rec,
                "gcs_sync": sync_res,
            }
            json_out(out_dir / "preemption_receipt.json", preempt_doc)
            if gcs_sync_dir is not None:
                sync_file_to_gcs(out_dir / "preemption_receipt.json", str(gcs_sync_dir), quiet=True)
            return {
                "status": "PREEMPTED_CHECKPOINTED",
                "step_reports": step_reports,
                "preemption_receipt": preempt_doc,
            }

    keys = {s: (views[s]["feed"][views[s]["order"]], views[s]["item"][views[s]["order"]]) for s in ("val", "test")}
    canon = {s: (len(k[0]), key_sha(*k)) for s, k in keys.items()}
    eval_model = ema.module if int(ema.n_averaged.item()) > 0 else ranker
    seal = {
        "arm": arm,
        "stage": "ep0",
        "model_size": "d64",
        "stage1_v2": True,
        "slot_policy": "slot1_clean",
        "external_teacher": False,
        "external_pack_fraction": 0.0,
        "training_updates_on_val": 0,
        "valft_input": False,
    }
    vt_scores, manifest, h_manifest = publish_vt_artifacts(
        out_dir,
        eval_model,
        runtime,
        views,
        cf,
        device,
        batch_size=4,
        precision="fp32",
        seal=seal,
        phys_vt=phys_vt,
        phys_scaler_dev=phys_scaler_dev,
        export_hidden=export_hidden,
        hidden_dim=16,
        hidden_svd_samples=150,
        hidden_name=f"{arm}_s1v2",
        hidden_prefix=f"{arm[:4]}_s1v2",
        export_teacher=False,
        dual_head_alpha=None,
        canonical=canon,
        proof=True,
    )
    return {
        "status": "COMPLETE",
        "step_reports": step_reports,
        "ranker": ranker,
        "ema": ema,
        "runtime": runtime,
        "scores": vt_scores,
        "manifest": manifest,
        "hidden_manifest": h_manifest,
        "keys": keys,
        "canon": canon,
    }


def run_self_test(args: argparse.Namespace) -> dict:
    """Comprehensive CPU self-test covering M1 & M2 and all 6 Stage-1 v2 upgrades."""
    t0 = time.monotonic()
    configure_cpu_limits(args.threads)
    device = torch.device("cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    launcher = Path(args.launcher) if args.launcher is not None else default_launcher()

    checks: dict[str, dict] = {}

    # Check 0: Hard emb_drift ban gate
    drift_rejected = False
    try:
        assert_no_banned_drift_columns(["col0", "emb_drift_l2", "col2"])
    except ValueError:
        drift_rejected = True
    require(drift_rejected, "emb_drift ban gate failed to reject banned column")
    checks["emb_drift_ban_gate"] = {"rejected_banned_column": True}

    # Check 1: Linear KD decay schedule (start -> mid -> end)
    sched_15_0 = [linear_kd_weight(s, 5, 1.5, 0.0) for s in range(1, 6)]
    sched_0_0 = [linear_kd_weight(s, 5, 0.0, 0.0) for s in range(1, 6)]
    require(
        sched_15_0 == [1.5, 1.125, 0.75, 0.375, 0.0] and sched_0_0 == [0.0, 0.0, 0.0, 0.0, 0.0],
        f"KD linear decay schedule mismatch: {sched_15_0}, {sched_0_0}",
    )
    checks["kd_linear_decay_schedule"] = {
        "decay_1_5_to_0": sched_15_0,
        "zero_kd_schedule": sched_0_0,
    }

    # Check 2: FullLambda@300 (K>=1) non-zero grad on rank > 100 in single-click feed + finite RCR
    torch.manual_seed(41612)
    x_scores = torch.linspace(1.5, -1.5, 300).unsqueeze(0).requires_grad_(True)
    y_single = torch.zeros_like(x_scores)
    y_single[0, 140] = 1.0  # rank 140 (> 100), single click K=1
    m_all = torch.ones_like(x_scores, dtype=torch.bool)
    grad_full, = torch.autograd.grad(full_lambda_ndcg(x_scores, y_single, m_all, top_k=300), x_scores, retain_graph=True)
    grad_old, = torch.autograd.grad(full_lambda_ndcg(x_scores, y_single, m_all, top_k=10), x_scores, retain_graph=True)
    rcr_pos = rcr_loss(x_scores, y_single, m_all)
    rcr_zero = rcr_loss(x_scores, y_single * 0.0, m_all)
    s1_loss = stage1_click_loss(x_scores, y_single, m_all)
    require(
        float(grad_full[0, 140]) < 0.0
        and float(grad_full[0, 298]) != 0.0
        and float(grad_old[0, 298]) == 0.0
        and bool(torch.isfinite(rcr_pos))
        and bool(torch.isfinite(rcr_zero))
        and bool(torch.isfinite(s1_loss)),
        "FullLambda@300 (K>=1) or RCR check failed",
    )
    checks["full_lambda300_k1_and_rcr"] = {
        "grad_click_rank140": round(float(grad_full[0, 140]), 8),
        "grad_neg_rank298_full300": round(float(grad_full[0, 298]), 8),
        "grad_neg_rank298_old_top10": float(grad_old[0, 298]),
        "rcr_pos_finite": True,
        "rcr_pos_val": round(float(rcr_pos), 6),
        "rcr_zero_finite": True,
        "rcr_zero_val": round(float(rcr_zero), 6),
    }

    # Check 3: Beta(2.0, 2.35) cold mask distribution + eval inactivity
    torch.manual_seed(41612)
    raw_big = torch.ones((1024, 100, 8), dtype=torch.float32)
    valid_big = torch.ones((1024, 100), dtype=torch.bool)
    cold_big, hidden_big = cold_candidate_cf(raw_big, valid_big, training=True)
    mean_rate = float(hidden_big.float().mean().item())
    feed_std = float(hidden_big.float().mean(dim=1).std().item())
    partial_frac = float(((hidden_big.any(dim=1)) & (~hidden_big.all(dim=1))).float().mean().item())
    eval_cf, eval_hid = cold_candidate_cf(raw_big, valid_big, training=False)
    require(
        0.41 < mean_rate < 0.51
        and 0.17 < feed_std < 0.26
        and partial_frac > 0.90
        and int(torch.count_nonzero(cold_big[hidden_big])) == 0
        and bool(torch.equal(eval_cf, raw_big))
        and int(torch.count_nonzero(eval_hid)) == 0,
        f"Beta(2.0, 2.35) cold mask stats out of range: mean={mean_rate}, std={feed_std}",
    )
    checks["beta_cold_mask_distribution"] = {
        "mean_rate": round(mean_rate, 4),
        "feed_std": round(feed_std, 4),
        "partial_within_feed_frac": round(partial_frac, 4),
        "eval_inactive_bit_exact": True,
    }

    # Check 4: SIGTERM handler registration safety check (non-destructive on Windows)
    if hasattr(signal, "SIGTERM") and threading.current_thread() is threading.main_thread():
        ev = threading.Event()
        prev = signal.getsignal(signal.SIGTERM)
        try:
            def _test_sig(_s, _f):
                ev.set()

            signal.signal(signal.SIGTERM, _test_sig)
            installed = signal.getsignal(signal.SIGTERM)
            require(installed is _test_sig, "SIGTERM handler did not install")
            installed(signal.SIGTERM, None)
            require(ev.is_set(), "SIGTERM handler did not set preempt_event")
        finally:
            signal.signal(signal.SIGTERM, prev)
        checks["sigterm_handler_install_and_restore"] = {"ok": True}

    # Now exercise BOTH M1 (enhanced_film) and M2 (titan3_onetran_cf_film) through the real Ultra runtime!
    log("S1V2_SELFTEST_PHASE unpacking_runtime_bundle")
    with runtime_from(launcher), tempfile.TemporaryDirectory(prefix="s1v2-selftest-") as scratch_str:
        from n26_titan2_cf_cpu import CF
        from n28_wave2_run import inputs_for
        from s18_final_blender import seal_constant
        from s21_titan_allsight import load_hidden_panels
        log(f"S1V2_SELFTEST_PHASE runtime_ready elapsed={time.monotonic()-t0:.1f}s")

        root = Path(scratch_str)
        rng = np.random.default_rng(20261204)
        edges = torch.linspace(0.0, 1.0, 33).repeat(18, 1)
        runtime_data = SimpleNamespace(xmu=np.zeros(32, dtype=np.float32), xsd=np.ones(32, dtype=np.float32))

        # Build 4 synthetic train steps, each with 4 feeds spanning M<=20 and M>20 and mixed PROD/W2H!
        train_steps_data = []
        phys_train_steps = []
        for s_i in range(4):
            # Lengths [8, 18, 25, 45] exercise BOTH M<=20 (8, 18) and M>20 (25, 45)!
            v_tr, t_tr = _fake_view(rng, [100 * s_i + 1, 100 * s_i + 2, 100 * s_i + 3, 100 * s_i + 4], [8, 18, 25, 45], [16, 24, 32, 12], 1000 * s_i)
            # Mix PROD (False) and W2H (True) across BOTH short20 and long feeds!
            w2h_flags = np.array([False, True, False, True], dtype=bool)
            train_steps_data.append((v_tr, np.arange(4, dtype=np.int64), t_tr, w2h_flags))
            phys_train_steps.append(rng.normal(size=(int(v_tr["c_off"][-1]), 24)).astype(np.float32))

        # Build synthetic Val (8 feeds spanning short20<=20, short<=40, long>40, Day0 & Day2, Oracle_B) & Test (5 feeds)
        val_view, val_tab = _fake_view(rng, [11, 12, 13, 14, 15, 16, 17, 18], [6, 15, 19, 28, 35, 44, 52, 12], [256, 0, 64, 32, 128, 16, 48, 8], 50_000)
        # Mark ~half of Val candidates as unseen (its2 NaN) so all 4 Train x CF cells are populated!
        val_view["c_x"][::2, :ITS_COLS_COUNT] = np.nan
        test_view, test_tab = _fake_view(rng, [201, 202, 203, 204, 205], [7, 16, 24, 33, 14], [128, 64, 32, 16, 0], 90_000)
        for col in SUPERVISED_FIELDS:
            test_view.pop(col, None)
        views = {"val": _fake_entry(val_view, val_tab), "test": _fake_entry(test_view, test_tab)}
        phys_vt = {
            "val": rng.normal(size=(int(val_view["c_off"][-1]), 24)).astype(np.float32),
            "test": rng.normal(size=(int(test_view["c_off"][-1]), 24)).astype(np.float32),
        }
        phys_scaler = RobustScaler.fit(np.concatenate(phys_train_steps, axis=0), seed=41612)

        class _SyntheticColdCFBridge(nn.Module):
            """Deterministic frozen OnlineCF-compatible bridge for CPU self-test verification."""

            def __init__(self):
                super().__init__()
                gen = torch.Generator().manual_seed(20261204)
                self.proj = nn.Linear(128 + 1 + 5, 64)
                with torch.no_grad():
                    self.proj.weight.copy_(torch.randn(self.proj.weight.shape, generator=gen) * 0.1)
                    self.proj.bias.copy_(torch.randn(self.proj.bias.shape, generator=gen) * 0.05)

            def forward(self, item_emb: torch.Tensor, category: torch.Tensor, numeric: torch.Tensor | None = None) -> torch.Tensor:
                x = F.normalize(item_emb.reshape(-1, 128).float(), dim=1, eps=1e-8)
                c = (category.reshape(-1, 1).float() / 64.0)
                if numeric is None:
                    n = x.new_zeros((len(x), 5))
                else:
                    n = torch.nan_to_num(numeric.reshape(-1, 5).float(), nan=0.0).clamp(-8.0, 8.0)
                return F.normalize(self.proj(torch.cat((x, c, n), dim=1)), dim=1, eps=1e-8)

        synth_bridge = _SyntheticColdCFBridge().to(device).eval().requires_grad_(False)

        arm_results: dict[str, dict] = {}
        for arm, tag in (("enhanced_film", "M1"), ("titan3_onetran_cf_film", "M2")):
            log(f"S1V2_SELFTEST_PHASE arm={tag}({arm}) start elapsed={time.monotonic()-t0:.1f}s")
            cf = None
            if arm == "titan3_onetran_cf_film":
                cf = CF.__new__(CF)
                cf.vectors = rng.integers(-63, 63, (511, 64), dtype=np.int8)
                # Leave every 3rd item without raw CF so both CF and NoCF cells are populated!
                idx_map = np.arange(511, dtype=np.int32)
                idx_map[2::3] = -1
                cf.train = np.r_[np.arange(511, dtype=np.int32), -1]
                cf.val = np.r_[idx_map, -1]
                cf.test = np.r_[idx_map, -1]
                cf.files = {"fixture": "signed_fixture"}
                cf.cold_bridge = synth_bridge

            # --------------------------------------------------------------
            # A. Architecture checks: dropout=0.06, TailAwarePosBiasHead PROD+W2H grads,
            #    legacy pos_bias blocked, detached aux head (0 trunk grad), Beta cold mask
            #    on real M1/M2 batch, bit-exact 0.0 eval diff on scrambled c_pos + mutated bias!
            # --------------------------------------------------------------
            _, rt_u, ranker_u, _ = build_ranker(
                arm,
                "d64",
                runtime_data,
                edges,
                device,
                epochs=1,
                fresh46=True,
                kd_mode="auto",
                stage1_v2=True,
                use_cold_mask=True,
                detach_aux=True,
                dropout=0.06,
                use_physics=False,
                phys_feed_z=True,
                phys_channels=24,
                hstu_fast_attn=False,
                no_grad_ckpt=False,
                seed=1111,
            )

            # Verify configure_dropout(0.06)
            drop_ps = [m.p for m in ranker_u.backbone.modules() if isinstance(m, nn.Dropout)]
            mha_ps = [m.dropout for m in ranker_u.backbone.modules() if isinstance(m, nn.MultiheadAttention)]
            require(
                all(abs(p - 0.06) < 1e-12 for p in drop_ps + mha_ps),
                f"{tag}: configure_dropout(0.06) missed modules: {drop_ps} {mha_ps}",
            )
            require(not ranker_u.backbone.pos_bias.weight.requires_grad, f"{tag}: legacy pos_bias still trainable!")

            # Real batch cold-mask check (zero fallback + Cold-CF v2 bridge substitution on BOTH M1 & M2!)
            v0, ids0, tab0, w2h0 = train_steps_data[0]
            b0, comp0 = inputs_for(rt_u, v0, ids0, tab0, device, cf, "train")
            torch.manual_seed(999)
            ranker_u.train()
            b0_masked, dropped0, cold_f0 = ranker_u.apply_cold_mask(b0)
            require(int(dropped0.sum().item()) > 0, f"{tag}: Beta cold mask dropped zero candidates on train batch")
            require(
                bool(torch.equal(b0_masked["c_f"], b0["c_f"]))
                and bool(torch.equal(b0_masked["c_x"][..., ITS_COLS_COUNT:], b0["c_x"][..., ITS_COLS_COUNT:]))
                and bool(torch.isnan(b0_masked["c_x"][..., :ITS_COLS_COUNT][dropped0]).all()),
                f"{tag}: Beta cold mask violated its2-only / f1..f5-untouched contract!",
            )
            if cf is not None:
                require(
                    int(torch.count_nonzero(b0_masked["c_cf"][dropped0])) == 0
                    and not bool(b0_masked["c_cf_mask"][dropped0].any())
                    and bool(torch.equal(b0_masked["c_cf"][~dropped0], b0["c_cf"][~dropped0])),
                    f"{tag}: Beta cold mask zero-fallback did not match raw CF masking!",
                )

            # Verify Level-3 Fix #1: Cold-CF v2 bridge substitution on cold-masked Train rows (BOTH M1 & M2!)
            b_br_in = dict(b0)
            if "c_cf" not in b_br_in:
                # For M1 (non-CF), attach synthetic raw CF tensors to verify ranker_u.apply_cold_mask bridge path too!
                b_br_in["c_cf"] = torch.ones((*b0["c_mask"].shape, 64), dtype=torch.float32, device=device) * 0.25
                b_br_in["c_cf_mask"] = b0["c_mask"].clone()
                b_br_in["c_has_raw_cf"] = b0["c_mask"].clone()
            torch.manual_seed(999)
            ranker_u.train()
            b_br_out, dropped_br, _ = ranker_u.apply_cold_mask(b_br_in, table=comp0, cold_bridge=synth_bridge)
            require(int(dropped_br.sum().item()) > 0, f"{tag}: bridge cold mask dropped zero rows")
            with torch.no_grad():
                d_idx = torch.nonzero(dropped_br.reshape(-1), as_tuple=False).squeeze(-1)
                exp_pred = F.normalize(
                    synth_bridge(
                        comp0.index_select(0, b_br_in["c_emb"].reshape(-1).index_select(0, d_idx)),
                        b_br_in["c_cat"].reshape(-1).index_select(0, d_idx),
                        b_br_in["c_f"].reshape(-1, 5).index_select(0, d_idx),
                    ).float(),
                    dim=1,
                    eps=1e-8,
                )
            got_pred = b_br_out["c_cf"].reshape(-1, 64).index_select(0, d_idx)
            bridge_sub_diff = float((got_pred - exp_pred).abs().max().item())
            require(
                bridge_sub_diff == 0.0
                and bool(b_br_out["c_cf_mask"][dropped_br].all())
                and not bool(b_br_out["c_has_raw_cf"][dropped_br].any())
                and bool(torch.isnan(b_br_out["c_x"][..., :ITS_COLS_COUNT][dropped_br]).all())
                and bool(torch.equal(b_br_out["c_x"][..., ITS_COLS_COUNT:], b_br_in["c_x"][..., ITS_COLS_COUNT:]))
                and bool(torch.equal(b_br_out["c_f"], b_br_in["c_f"]))
                and bool(torch.equal(b_br_out["c_cf"][~dropped_br], b_br_in["c_cf"].float()[~dropped_br])),
                f"{tag}: Cold-CF bridge substitution mismatch! diff={bridge_sub_diff}",
            )
            # Eval mode: strictly inactive even when cold_bridge is passed!
            ranker_u.eval()
            b0_eval, dropped_ev, cold_ev = ranker_u.apply_cold_mask(b_br_in, table=comp0, cold_bridge=synth_bridge)
            require(
                int(dropped_ev.sum().item()) == 0 and cold_ev == 0.0 and b0_eval is b_br_in,
                f"{tag}: Beta cold mask active at eval!",
            )

            # TailAwarePosBiasHead PROD + W2H non-zero grads (M<=20 and M>20) + detached aux head check
            ranker_u.train()
            ranker_u.zero_grad(set_to_none=True)
            is_w2h_t = torch.from_numpy(w2h0).to(device)
            clicks_u, aux_u, _, *_ = ranker_u.forward_train(b0, comp0, micro=2)
            # First test detached aux_loss ONLY: trunk must get EXACTLY 0.0 grad, head2 must get > 0 grad!
            aux_target = torch.exp(-b0["c_pos"].float() / 20.0) * b0["c_mask"]
            aux_only_loss = rt_u.listwise_loss(aux_u.float(), aux_target, b0["c_mask"])
            aux_only_loss.backward(retain_graph=True)
            head2_grad = float(
                sum(p.grad.abs().sum().item() for p in ranker_u.backbone.head2.parameters() if p.grad is not None)
            )
            trunk_grad_from_aux = float(
                sum(
                    p.grad.abs().sum().item()
                    for n, p in ranker_u.backbone.named_parameters()
                    if not n.startswith("head2.") and p.grad is not None
                )
            )
            require(
                head2_grad > 0.0 and trunk_grad_from_aux == 0.0,
                f"{tag}: detached aux failed! head2_grad={head2_grad}, trunk_grad={trunk_grad_from_aux}",
            )

            # Verify Upgrade #2: m_intercept(2, 5) step-0 exact 0.0, clamp [-4, 4], no pos_l2 on m_intercept,
            # and non-zero grads on BOTH PROD (m_intercept[0]) and W2H (m_intercept[1])!
            require(
                tuple(ranker_u.patch.m_intercept.shape) == (2, 5)
                and int(torch.count_nonzero(ranker_u.patch.m_intercept)) == 0
                and int(torch.count_nonzero(ranker_u.patch.intercept_term(b0["c_mask"], is_w2h_t, supervised=True))) == 0
                and int(torch.count_nonzero(ranker_u.patch.intercept_term(b0["c_mask"], is_w2h_t, supervised=False))) == 0,
                f"{tag}: m_intercept step-0 exact 0.0 failed",
            )
            # Check pos_l2 excludes m_intercept & clamp [-4.0, 4.0] is exact
            with torch.no_grad():
                ranker_u.patch.m_intercept.fill_(9.0)
                clamped_int = ranker_u.patch.intercept_term(b0["c_mask"], is_w2h_t, supervised=True)
                require(
                    float(clamped_int[b0["c_mask"]].min().item()) == 4.0
                    and float(clamped_int[b0["c_mask"]].max().item()) == 4.0,
                    f"{tag}: m_intercept clamp [-4.0, 4.0] failed",
                )
                ranker_u.patch.m_intercept.fill_(1.25)
                raw_probe = torch.zeros_like(b0["c_y"])
                l_with_int = ranker_u.patch.click_loss(raw_probe, b0, is_w2h_t)
                int_val = ranker_u.patch.intercept_term(b0["c_mask"], is_w2h_t, supervised=True)
                l_expected_no_l2 = rcr_loss(raw_probe + int_val, b0["c_y"], b0["c_mask"]) + 0.50 * full_lambda_ndcg(
                    raw_probe + int_val, b0["c_y"], b0["c_mask"]
                )
                m_int_l2_excl_diff = float((l_with_int - l_expected_no_l2).abs().item())
                require(m_int_l2_excl_diff < 1e-6, f"{tag}: pos_l2 leaked onto m_intercept! diff={m_int_l2_excl_diff}")
                ranker_u.patch.m_intercept.zero_()

            # Now test TailAwarePosBiasHead + m_intercept click_loss grads on PROD (domain 0) and W2H (domain 1)
            ranker_u.zero_grad(set_to_none=True)
            clicks_u2, _, _, *_ = ranker_u.forward_train(b0, comp0, micro=2)
            clk_loss_u = ranker_u.patch.click_loss(clicks_u2.float(), b0, is_w2h_t)
            clk_loss_u.backward()
            pos_g0 = float(ranker_u.patch.bias.position.grad[0].abs().sum().item())
            pos_g1 = float(ranker_u.patch.bias.position.grad[1].abs().sum().item())
            tail_g0_short = float(ranker_u.patch.bias.tail.grad[0, 1].abs().sum().item())
            tail_g0_long = float(ranker_u.patch.bias.tail.grad[0, 0].abs().sum().item())
            tail_g1_short = float(ranker_u.patch.bias.tail.grad[1, 1].abs().sum().item())
            tail_g1_long = float(ranker_u.patch.bias.tail.grad[1, 0].abs().sum().item())
            mint_g0 = float(ranker_u.patch.m_intercept.grad[0].abs().sum().item())
            mint_g1 = float(ranker_u.patch.m_intercept.grad[1].abs().sum().item())
            require(
                pos_g0 > 0.0
                and pos_g1 > 0.0
                and tail_g0_short > 0.0
                and tail_g0_long > 0.0
                and tail_g1_short > 0.0
                and tail_g1_long > 0.0
                and mint_g0 > 0.0
                and mint_g1 > 0.0
                and ranker_u.backbone.pos_bias.weight.grad is None,
                f"{tag}: TailAwarePosBiasHead/m_intercept grads failed: pos=({pos_g0},{pos_g1}) tail=({tail_g0_short},{tail_g0_long},{tail_g1_short},{tail_g1_long}) m_int=({mint_g0},{mint_g1})",
            )

            # Bit-exact 0.0 eval diff when scrambling c_pos AND mutating patch.bias + patch.m_intercept weights!
            ranker_u.eval()
            with torch.inference_mode():
                b_ev, comp_ev = stage_eval_batch(rt_u, val_view, np.arange(4), val_tab, cf, device, "val")
                ref_ev, _, _, _ = ranker_u.forward_eval(b_ev, comp_ev)
                b_scrambled = dict(b_ev)
                b_scrambled["c_pos"] = torch.randint(0, 299, b_ev["c_mask"].shape, device=device)
                b_scrambled["is_w2h"] = torch.tensor([True, False, True, False], device=device)
                ranker_u.patch.bias.position.add_(17.5)
                ranker_u.patch.bias.tail.sub_(11.25)
                ranker_u.patch.m_intercept.add_(3.5)
                ranker_u.backbone.pos_bias.weight.add_(23.0)
                mut_ev, _, _, _ = ranker_u.forward_eval(b_scrambled, comp_ev)
                eval_pos_mut_diff = float((ref_ev - mut_ev).abs().max().item())
                require(eval_pos_mut_diff == 0.0, f"{tag}: eval leaked position bias or m_intercept! diff={eval_pos_mut_diff}")

            # --------------------------------------------------------------
            # B. Bit-exact 0.0 Atomic Spot/GCS --auto-resume Check:
            #    4 continuous steps vs (2 steps -> resume_latest.pt + GCS mirror -> fresh dir auto-resume -> 2 steps)
            # --------------------------------------------------------------
            run_full = _run_synthetic_episode(
                arm,
                runtime_data,
                edges,
                train_steps_data,
                views,
                cf,
                device,
                root / f"{tag}_full4",
                seed=41612,
                total_steps=4,
                kd_start=1.5,
                kd_end=0.0,
                export_hidden=True,
            )
            gcs_mirror = root / f"{tag}_gcs_mirror"
            run_part1 = _run_synthetic_episode(
                arm,
                runtime_data,
                edges,
                train_steps_data,
                views,
                cf,
                device,
                root / f"{tag}_part1",
                seed=41612,
                total_steps=4,
                stop_after_steps=2,
                gcs_sync_dir=gcs_mirror,
                kd_start=1.5,
                kd_end=0.0,
            )
            require(
                run_part1["status"] == "PREEMPTED_CHECKPOINTED"
                and (root / f"{tag}_part1" / "resume_latest.pt").is_file()
                and (gcs_mirror / "resume_latest.pt").is_file()
                and (gcs_mirror / "preemption_receipt.json").is_file(),
                f"{tag}: preemption checkpoint or GCS sync missing",
            )
            # Simulate brand-new Spot VM with empty output dir pulling resume_latest.pt via --auto-resume!
            run_part2 = _run_synthetic_episode(
                arm,
                runtime_data,
                edges,
                train_steps_data,
                views,
                cf,
                device,
                root / f"{tag}_part2_fresh_vm",
                seed=41612,
                total_steps=4,
                auto_resume=True,
                gcs_sync_dir=gcs_mirror,
                kd_start=1.5,
                kd_end=0.0,
            )
            require(run_part2["status"] == "COMPLETE", f"{tag}: resumed run did not complete")

            sd_full = run_full["ranker"].state_dict()
            sd_res = run_part2["ranker"].state_dict()
            max_w_diff = max(float((sd_full[k].float() - sd_res[k].float()).abs().max().item()) for k in sd_full)
            ema_full = run_full["ema"].state_dict()
            ema_res = run_part2["ema"].state_dict()
            max_ema_diff = max(
                float((ema_full[k].float() - ema_res[k].float()).abs().max().item())
                for k in ema_full
                if k != "n_averaged"
            )
            max_val_diff = float(np.max(np.abs(run_full["scores"]["val"] - run_part2["scores"]["val"])))
            max_test_diff = float(np.max(np.abs(run_full["scores"]["test"] - run_part2["scores"]["test"])))
            step3_loss_diff = abs(run_full["step_reports"][2]["loss"] - run_part2["step_reports"][0]["loss"])
            step4_loss_diff = abs(run_full["step_reports"][3]["loss"] - run_part2["step_reports"][1]["loss"])
            kd_live = [r["kd_weight"] for r in run_full["step_reports"]]
            require(
                max_w_diff == 0.0
                and max_ema_diff == 0.0
                and max_val_diff == 0.0
                and max_test_diff == 0.0
                and step3_loss_diff == 0.0
                and step4_loss_diff == 0.0
                and kd_live == [1.5, 1.0, 0.5, 0.0],
                f"{tag}: bit-exact resume failed! w={max_w_diff} ema={max_ema_diff} val={max_val_diff} test={max_test_diff} kd={kd_live}",
            )

            # --------------------------------------------------------------
            # C. Bit-exact 0.0 Val-Label Flip Audit (mutating val c_y -> 0.0 diff on val & test!)
            # --------------------------------------------------------------
            saved_cy = views["val"]["view"]["c_y"].copy()
            try:
                views["val"]["view"]["c_y"] = 1.0 - saved_cy
                run_flipped = _run_synthetic_episode(
                    arm,
                    runtime_data,
                    edges,
                    train_steps_data,
                    views,
                    cf,
                    device,
                    root / f"{tag}_valflip",
                    seed=41612,
                    total_steps=4,
                    kd_start=1.5,
                    kd_end=0.0,
                )
            finally:
                views["val"]["view"]["c_y"] = saved_cy
            flip_val_diff = float(np.max(np.abs(run_full["scores"]["val"] - run_flipped["scores"]["val"])))
            flip_test_diff = float(np.max(np.abs(run_full["scores"]["test"] - run_flipped["scores"]["test"])))
            require(
                flip_val_diff == 0.0 and flip_test_diff == 0.0,
                f"{tag}: Val label flip leaked! val={flip_val_diff} test={flip_test_diff}",
            )

            # --------------------------------------------------------------
            # D. Warm-Start (--init-from-ckpt) + Zero-Init 24-ch Physics Adapter Parity & Learning
            # --------------------------------------------------------------
            donor_path = root / f"{tag}_donor.pt"
            torch.save({"ema": {"n_averaged": torch.tensor(4), **{f"module.{k}": v.detach().cpu() for k, v in run_full["ema"].module.backbone.state_dict().items()}}}, donor_path)
            _, rt_p, ranker_p, _ = build_ranker(
                arm,
                "d64",
                runtime_data,
                edges,
                device,
                epochs=1,
                fresh46=True,
                kd_mode="auto",
                stage1_v2=True,
                use_cold_mask=True,
                detach_aux=True,
                dropout=0.06,
                use_physics=True,
                phys_feed_z=True,
                phys_channels=24,
                hstu_fast_attn=False,
                no_grad_ckpt=False,
                seed=41612,
            )
            load_donor_checkpoint(ranker_p, donor_path, use_ema=True, load_patch=False)
            ranker_p.eval()
            phys_s_dev = (torch.from_numpy(phys_scaler.median).to(device), torch.from_numpy(phys_scaler.scale).to(device))
            sc_p0, _, _, _ = predict_vt_split(
                ranker_p, rt_p, views["val"], cf, device, "val", batch_size=4, precision="fp32",
                phys_values=phys_vt["val"], phys_scaler_dev=phys_s_dev,
            )
            warm_phys_step0_diff = float(np.max(np.abs(sc_p0 - run_full["scores"]["val"])))
            require(warm_phys_step0_diff == 0.0, f"{tag}: warm-start + zero-init PhysAdapter24 step-0 diff={warm_phys_step0_diff}")
            run_phys = _run_synthetic_episode(
                arm,
                runtime_data,
                edges,
                train_steps_data[:2],
                views,
                cf,
                device,
                root / f"{tag}_phys2",
                seed=41612,
                total_steps=2,
                kd_start=0.0,
                kd_end=0.0,
                use_physics=True,
                phys_train=phys_train_steps[:2],
                phys_vt=phys_vt,
                phys_scaler=phys_scaler,
                init_from_ckpt=donor_path,
            )
            phys_gate_moved = float(run_phys["ranker"].phys_adapter.gate.abs().item()) + float(
                run_phys["ranker"].phys_adapter.alpha_phys.abs().item()
            )
            require(phys_gate_moved > 0.0, f"{tag}: PhysAdapter24 gates did not learn!")

            # Exercise opt-in Test PL step with pos_bias + patch.bias + head2 strictly blocked (with PhysAdapter24!)
            pl_b, pl_comp = stage_eval_batch(rt_p, test_view, np.arange(3), test_tab, cf, device, "test")
            pl_mask = pl_b["c_mask"]
            pl_soft = torch.softmax(torch.randn(pl_mask.shape, device=device), dim=-1).masked_fill(~pl_mask, 0.0)
            pl_w = torch.ones(3, device=device)
            pl_offs = test_view["c_off"]
            pl_phys = padded_physics(
                phys_vt["test"], pl_offs[:3], np.diff(pl_offs)[:3], pl_mask, phys_s_dev, True
            )
            pl_opt, _ = build_optimizer_and_schedule(
                run_phys["ranker"], lr=1e-3, weight_decay=0.01, total_steps=2, warmup_steps=1, lr_floor=0.05, device=device
            )
            pl_rep = test_pl_step(
                run_phys["ranker"],
                run_phys["ema"],
                pl_opt,
                torch.amp.GradScaler("cuda", enabled=False),
                (pl_b, pl_comp, pl_soft, pl_w, "probabilities", 1.0),
                phys=pl_phys,
                factor=0.5,
                kd_mode="split" if cf is not None else "direct",
                precision="fp32",
                grad_clip=5.0,
            )
            require(
                pl_rep["optimizer_step"] and math.isfinite(pl_rep["pl_loss"]) and pl_rep["grad_norm"] > 0.0,
                f"{tag}: test_pl_step failed: {pl_rep}",
            )

            # --------------------------------------------------------------
            # E. Downstream Contract Checks: s18_final_blender.seal_constant,
            #    s21_titan_allsight.load_hidden_panels, & 4-Cell Train x CF Report!
            # --------------------------------------------------------------
            full_dir = root / f"{tag}_full4"
            meta = run_full["manifest"]
            paths = {s: full_dir / d["file"] for s, d in meta["predictions"].items()}
            shas = {s: d["sha256"] for s, d in meta["predictions"].items()}
            # Confirm fixture=True is rejected by production seal_constant, then fixture=False copy passes!
            s18_rejected_fixture = False
            try:
                seal_constant(paths, shas)
            except ValueError:
                s18_rejected_fixture = True
            require(s18_rejected_fixture, f"{tag}: s18_final_blender accepted fixture=True!")
            prod_check_dir = root / f"{tag}_s18_contract"
            prod_check_dir.mkdir()
            for s, p in paths.items():
                shutil.copy2(p, prod_check_dir / p.name)
            json_out(prod_check_dir / FORECAST_MANIFEST, {**meta, "fixture": False})
            s18_seal = seal_constant({s: prod_check_dir / d["file"] for s, d in meta["predictions"].items()}, shas)
            require(s18_seal["kind"] == "train_only", f"{tag}: s18_final_blender rejected clean forecast")

            layouts = {s: SimpleNamespace(feed=k[0], item=k[1], keys=k) for s, k in run_full["keys"].items()}
            h_npz = full_dir / run_full["hidden_manifest"]["npz"]["file"]
            _, _, h_cols = load_hidden_panels([f"{tag}={h_npz}"], layouts, fixture=True)
            require(len(h_cols) == 17, f"{tag}: expected 17 hidden cols (16 PCA + l2norm), got {len(h_cols)}")

            # 4-cell Train x CF evaluation check
            v_ord = views["val"]["order"]
            v_f = views["val"]["feed"][v_ord]
            v_offs = feed_offsets_from_ids(v_f)
            v_left, v_len = v_offs[:-1], np.diff(v_offs)
            v_y = val_view["c_y"][v_ord]
            v_users = np.array([101, 102, 103, 104, 105, 106, 107, 108], dtype=np.int64)
            v_ts = np.array([0, 100, 200, 86400 * 2 + 10, 86400 * 2 + 20, 86400 * 2 + 30, 86400 * 2 + 40, 86400 * 2 + 50], dtype=np.int64)
            v_hlen = np.diff(val_view["h_off"])
            v_folds = np.array([0, 1, 2, 0, 1, 0, 1, 3], dtype=np.int32)
            v_unseen = ~np.isfinite(val_view["c_x"][v_ord, 0])
            if cf is not None:
                v_has_cf = cf.val[val_view["c_emb"][v_ord]] >= 0
            else:
                v_has_cf = np.zeros(len(v_f), dtype=bool)
            sl_rep, cell_rep = evaluate_val_slices_4cell(
                run_full["scores"]["val"],
                v_y,
                v_left,
                v_len,
                v_users,
                v_ts,
                v_hlen,
                np.array([999], dtype=np.int64),
                v_unseen,
                v_has_cf,
                v_folds,
                fixture=True,
            )
            for req_sl in ("A_disjoint", "Oracle_B", "Day2_Oracle_B", "short", "short20", "long"):
                require(sl_rep[req_sl]["ndcg"] is not None and sl_rep[req_sl]["feeds"] > 0, f"{tag}: missing slice {req_sl}")
            for coh in ("A_disjoint", "Oracle_B", "Day2_Oracle_B"):
                diff_add = abs(cell_rep[coh]["ndcg_total"] - cell_rep[coh]["additive_sum_check"])
                require(diff_add < 2e-5, f"{tag}: 4-cell additive sum mismatch on {coh}: {diff_add}")

            mint_trained_norm = float(run_full["ranker"].patch.m_intercept.detach().abs().sum().item())
            require(mint_trained_norm > 0.0, f"{tag}: m_intercept did not update during 4-step optimizer training!")

            arm_results[tag] = {
                "arm": arm,
                "dropout_verified": 0.06,
                "legacy_pos_bias_disabled": True,
                "detached_aux_head2_grad": round(head2_grad, 6),
                "detached_aux_trunk_grad": trunk_grad_from_aux,
                "tail_bias_prod_pos_grad": round(pos_g0, 6),
                "tail_bias_w2h_pos_grad": round(pos_g1, 6),
                "tail_bias_m_le_20_grads": {"prod": round(tail_g0_short, 6), "w2h": round(tail_g1_short, 6)},
                "tail_bias_m_gt_20_grads": {"prod": round(tail_g0_long, 6), "w2h": round(tail_g1_long, 6)},
                "m_intercept_step0_exact_zero": True,
                "m_intercept_l2_excluded_diff": round(m_int_l2_excl_diff, 8),
                "m_intercept_prod_grad": round(mint_g0, 6),
                "m_intercept_w2h_grad": round(mint_g1, 6),
                "m_intercept_trained_l1_norm": round(mint_trained_norm, 6),
                "cold_bridge_substitution_max_diff": bridge_sub_diff,
                "cold_bridge_end_to_end_in_episode": cf is not None,
                "eval_scrambled_cpos_mutated_bias_diff": eval_pos_mut_diff,
                "train_cold_mask_frac_sample": round(cold_f0, 4),
                "kd_live_schedule": kd_live,
                "resume_max_weight_diff": max_w_diff,
                "resume_max_ema_diff": max_ema_diff,
                "resume_max_val_score_diff": max_val_diff,
                "resume_max_test_score_diff": max_test_diff,
                "resume_step3_loss_diff": step3_loss_diff,
                "resume_step4_loss_diff": step4_loss_diff,
                "val_label_flip_val_diff": flip_val_diff,
                "val_label_flip_test_diff": flip_test_diff,
                "warm_start_phys24_step0_diff": warm_phys_step0_diff,
                "phys24_gate_moved": round(phys_gate_moved, 6),
                "test_pl_step_verified": {"pl_loss": round(pl_rep["pl_loss"], 6), "grad_norm": round(pl_rep["grad_norm"], 6)},
                "s18_seal_kind": s18_seal["kind"],
                "s21_hidden_cols": len(h_cols),
                "val_slices_sample": {k: sl_rep[k] for k in ("A_disjoint", "Oracle_B", "Day2_Oracle_B", "short", "short20", "long")},
                "val_4cell_A_disjoint": cell_rep["A_disjoint"],
            }

    rss_mb = peak_rss_mb()
    require(rss_mb is None or rss_mb < 2048.0, f"Peak RSS exceeded 2.0 GiB cap: {rss_mb} MB")
    receipt = {
        "status": "PASS",
        "script": Path(__file__).name,
        "script_sha256": sha256_file(Path(__file__)),
        "launcher": launcher.name,
        "launcher_sha256": sha256_file(launcher),
        "stage1_patch_source": STAGE1_PATCH_SOURCE,
        "threads": int(args.threads),
        "wall_seconds": round(time.monotonic() - t0, 2),
        "peak_rss_mb": rss_mb,
        "checks": checks,
        "arms": arm_results,
    }
    receipt_path = out / "stage1v2_self_test.json"
    json_out(receipt_path, receipt)
    print(f"ULTRA_V4_STAGE1V2_SELF_TEST_PASS receipt={receipt_path} rss_mb={rss_mb} wall_s={receipt['wall_seconds']}", flush=True)
    return receipt


# ---------------------------------------------------------------------------
# CLI Argument Parser & Entry Point
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Ultra Train v4 Stage-1 v2 (M1-v2 & M2-v2 native neural trainer)")
    p.add_argument("--self-test", action="store_true", help="Run full CPU verification suite on M1 & M2 synthetic fixtures")
    p.add_argument("--inputs", type=Path, default=None, help="Local root of Kaggle-style input layout")
    p.add_argument("--out", type=Path, default=HERE / "out_stage1v2_smoke", help="Output and checkpoint directory")
    p.add_argument("--drive-out", type=Path, dest="out", help="Alias for --out on mounted Google Drive")
    p.add_argument("--launcher", type=Path, default=None, help="Path to ultra_train_v3.py or ultra_train_v2.py bundle")

    # Model & training mode
    p.add_argument("--arm", type=str, default="enhanced_film", help="Model arm: enhanced_film (m1), titan3_onetran_cf_film (m2), etc.")
    p.add_argument("--model-size", choices=MODEL_SIZES, default="d512")
    p.add_argument("--train-mode", choices=("full", "w2h"), default="full")
    p.add_argument("--epochs", type=int, default=None, help="Epochs (default 3 for full, 1 for w2h)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--micro", type=int, default=16, help="Microbatch size for gradient checkpointing")
    p.add_argument("--score-batch", type=int, default=32, help="Batch size for Val/Test inference")

    # Optimization & regularization
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=None, help="Explicit warmup steps (overrides --warmup-frac)")
    p.add_argument("--warmup-frac", type=float, default=0.03)
    p.add_argument("--lr-floor", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--dropout", type=float, default=0.06, help="Dropout applied via configure_dropout (default 0.06)")
    p.add_argument("--ema", type=float, default=0.997)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=251204)

    # Stage-1 v2 upgrades (all default ON)
    s1_grp = p.add_mutually_exclusive_group()
    s1_grp.add_argument("--stage1-v2", dest="stage1_v2", action="store_true", default=True)
    s1_grp.add_argument("--no-stage1-v2", dest="stage1_v2", action="store_false")
    cm_grp = p.add_mutually_exclusive_group()
    cm_grp.add_argument("--use-cold-mask", dest="use_cold_mask", action="store_true", default=True)
    cm_grp.add_argument("--no-cold-mask", dest="use_cold_mask", action="store_false")
    aux_grp = p.add_mutually_exclusive_group()
    aux_grp.add_argument("--detach-aux", dest="detach_aux", action="store_true", default=True)
    aux_grp.add_argument("--no-detach-aux", dest="detach_aux", action="store_false")
    p.add_argument("--aux-weight", type=float, default=1.0, help="Detached auxiliary head2 loss weight")
    p.add_argument("--gen-weight", type=float, default=0.5, help="Multi-task GEN history loss weight")

    # Linearly-decaying KD & donor warm-start
    p.add_argument("--kd-weight-start", type=float, default=1.5, help="Initial linear KD weight (e.g. 1.5 or 0.0)")
    p.add_argument("--kd-weight-end", type=float, default=0.0, help="Final linear KD weight (default 0.0)")
    p.add_argument("--kd-mode", choices=KD_MODES, default="auto")
    p.add_argument("--teacher-file", type=Path, default=None)
    p.add_argument("--teacher-sha", type=str, default=None)
    p.add_argument("--init-from-ckpt", type=Path, default=None, help="Warm-start M1/M2 donor checkpoint path")
    p.add_argument("--init-from-ckpt-sha", type=str, default=None)
    p.add_argument("--no-ema-init", action="store_true", help="Load raw model weights instead of EMA from donor ckpt")
    p.add_argument("--load-patch-from-ckpt", action="store_true", help="Also load patch/phys_adapter weights if present in donor")

    # Optional Cold-CF v2 bridge & 24-channel physics adapter (emb_drift strictly banned)
    p.add_argument("--cold-cf-bridge", type=Path, default=None)
    p.add_argument("--cold-cf-bridge-sha", type=str, default=None)
    p.add_argument("--phys-dir", type=Path, default=None, help="Optional directory containing 24-ch v4_*_physics.npz files")
    p.add_argument("--phys-cache", type=Path, default=None, help="Optional NVMe cache dir for Train physics memmap")
    p.add_argument("--phys-in-ram", action="store_true", help="Keep float16 Train physics array in RAM (~11.8 GB on A100)")
    p.add_argument("--no-physics", action="store_true")
    p.add_argument("--phys-no-feed-z", action="store_true")

    # Optional opt-in Test PL (Slot 2 external or scoped ex01; 0% external default for Slot 1)
    p.add_argument("--test-pl", type=Path, default=None)
    p.add_argument("--test-pl-sha", type=str, default=None)
    p.add_argument("--pl-batch", type=int, default=16)
    p.add_argument("--pl-max-candidates", type=int, default=None)
    p.add_argument("--pl-factor", type=float, default=1.0)
    p.add_argument("--allow-scoped-s19-pl", action="store_true")
    p.add_argument("--allow-external-teacher", action="store_true", help="Explicit opt-in for Slot-2 external --test-pl")

    # Data census & runtime options
    h1_grp = p.add_mutually_exclusive_group()
    h1_grp.add_argument("--include-h1", dest="include_h1", action="store_true", default=True)
    h1_grp.add_argument("--exclude-h1", dest="include_h1", action="store_false")
    f46_grp = p.add_mutually_exclusive_group()
    f46_grp.add_argument("--fresh46", dest="fresh46", action="store_true", default=True)
    f46_grp.add_argument("--no-fresh46", dest="fresh46", action="store_false")
    p.add_argument("--hstu-fast-attn", action="store_true")
    p.add_argument("--no-grad-ckpt", action="store_true",
                   help="use exact per-microbatch backward replay for a logical batch larger than --micro")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    p.add_argument("--threads", type=int, default=2)

    # Exports & 4-cell evaluation
    p.add_argument("--export-hidden", action="store_true", help="Export 64d unsupervised PCA float16 penultimate hidden")
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--hidden-svd-samples", type=int, default=200_000)
    p.add_argument("--hidden-name", type=str, default=None)
    p.add_argument("--hidden-prefix", type=str, default=None)
    p.add_argument("--export-teacher-scores", action="store_true")
    p.add_argument("--dual-head-alpha", type=float, default=None)
    p.add_argument("--novelty", type=Path, default=None, help="Optional novelty parquet for exact Unseen cell definition")

    # Spot-preemption atomic checkpointing & GCS sync
    p.add_argument("--checkpoint-every-steps", type=int, default=1500)
    p.add_argument("--gcs-sync-dir", type=str, default=None, help="Optional gs://bucket/prefix or local mirror dir")
    p.add_argument("--auto-resume", action="store_true", help="Auto-resume from out/resume_latest.pt or --gcs-sync-dir")
    p.add_argument("--resume-ckpt", type=Path, default=None)
    p.add_argument("--stop-after-steps", type=int, default=None)
    p.add_argument("--soft-seconds", type=float, default=None)
    p.add_argument("--max-updates", type=int, default=None)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--skip-mid-eval", action="store_true")
    p.add_argument("--quiet", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.self_test:
        run_self_test(args)
        return
    require(args.inputs is not None, "--inputs is required for training (or pass --self-test)")
    run_production(args)


if __name__ == "__main__":
    main()
