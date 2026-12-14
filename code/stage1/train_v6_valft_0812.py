"""Strict 5-Fold User-Disjoint Val-FT OOF Pipeline for V6-ColBERT-TWIN Stage-1.

Pure own-development compliance:
  - Starts from completed V6 pretrained EMA checkpoint (`ckpt_100pct.pt`, `training_updates_on_val == 0`).
  - Freezes & hook-blocks `pos_head.*` and `aux_pos_head.*` (`include_pos_bias=False, return_gen=False`).
  - Zero-position-leakage FP32 invariance probe on `c_pos` (`<= 1e-3`).
  - Strict user-disjoint 5-fold outer CV (`FOLD_SHA`) + 15% internal user-grouped watch early-stop
    + sealed target masking outside `admitted` folds + per-fold `feed_z` test ensemble aggregation.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, nullcontext
from copy import deepcopy
from dataclasses import fields
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

V6_DIR = Path(__file__).resolve().parent
if str(V6_DIR) not in sys.path:
    sys.path.insert(0, str(V6_DIR))

import v6_colbert_twin_stage1 as v6  # noqa: E402

FOLD_SHA = v6.FOLD_SHA
CANON = v6.CANON
V6_SCHEMA = v6.V6_SCHEMA

DEFAULT_LR = 5e-5
DEFAULT_BACKBONE_RATIO = 0.3
DEFAULT_EMA_DECAY = 0.995
DEFAULT_BATCH = 64
DEFAULT_EPOCHS = 2
DEFAULT_WATCH_FRAC = 0.15
DEFAULT_SEEDS: tuple[int, ...] = (51512, 51513)
ALL_FOLDS: tuple[int, ...] = (0, 1, 2, 3, 4)
SUPERVISED_KEYS = {"c_y", "c_pl", "c_kd", "c_pos", "c_w2h_teacher", "is_w2h"}


def sha256_file(path: Path) -> str:
    return v6.sha256_file(path)


def require(ok: bool, msg: str) -> None:
    v6.require(ok, msg)


def row_indices(offsets: np.ndarray, ids: np.ndarray) -> np.ndarray:
    lengths = np.diff(offsets)[ids]
    first = np.r_[0, np.cumsum(lengths[:-1], dtype=np.int64)]
    return np.repeat(offsets[ids] - first, lengths) + np.arange(int(lengths.sum()), dtype=np.int64)


def padded_values(values: np.ndarray, offsets: np.ndarray, ids: np.ndarray, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    out = np.zeros(shape, dtype=np.float32)
    for row, idx in enumerate(ids):
        v = values[offsets[idx] : offsets[idx + 1]]
        out[row, : len(v)] = v
    return torch.as_tensor(out, device=device)


def train_batches(view: dict[str, np.ndarray], ids: np.ndarray, size: int, rng: np.random.Generator, hl: int = 256) -> list[np.ndarray]:
    lengths = np.diff(view["c_off"])
    histories = np.minimum(np.diff(view["h_off"]), hl)
    shuffled = rng.permutation(ids)
    batches: list[np.ndarray] = []
    for i in range(0, len(shuffled), 8 * size):
        block = shuffled[i : i + 8 * size]
        block = block[np.lexsort((lengths[block], histories[block] // 32))]
        batches.extend(block[j : j + size] for j in range(0, len(block), size))
    order = rng.permutation(len(batches))
    return [batches[i] for i in order]


def grouped_watch(pool: np.ndarray, users: np.ndarray, fraction: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    population = np.unique(users[pool])
    require(len(population) >= 2, "watch split requires at least two fit users")
    count = min(len(population) - 1, max(1, round(fraction * len(population))))
    chosen = rng.choice(population, size=count, replace=False)
    watch_mask = np.isin(users[pool], chosen)
    return pool[~watch_mask], pool[watch_mask]


def scope_indices(folds: np.ndarray, users: np.ndarray, excluded: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    held_mask = np.isin(folds, excluded)
    fit_mask = ~held_mask
    overlap = np.intersect1d(users[fit_mask], users[held_mask])
    require(len(overlap) == 0, f"user overlap between fit and held folds: count={len(overlap)}")
    return np.flatnonzero(fit_mask), np.flatnonzero(held_mask)


def scope_digest(users: np.ndarray) -> str:
    return hashlib.sha256(np.unique(users).astype("<i8", copy=False).tobytes()).hexdigest()


def normalize_test_logits(score: np.ndarray, left: np.ndarray, length: np.ndarray) -> np.ndarray:
    s = np.asarray(score, dtype=np.float64)
    centered = s - np.repeat(np.add.reduceat(s, left) / length, length)
    sd = np.sqrt(np.add.reduceat(centered**2, left) / length)
    return centered / np.repeat(np.maximum(sd, 1e-7), length)


def sealed_targets(y: np.ndarray, offsets: np.ndarray, admitted: np.ndarray) -> np.ndarray:
    rows = row_indices(offsets, admitted)
    out = np.zeros_like(y)
    out[rows] = y[rows]
    return out


def clicks_objective(logits: torch.Tensor, clicks: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """ListNet and LambdaNDCG each contribute one normalized loss per feed."""
    with torch.autocast(logits.device.type, enabled=False):
        scores = logits.float().masked_fill(~mask, -torch.inf)
        mass = clicks.float().masked_fill(~mask, 0.0)
        count = mass.sum(1, keepdim=True)
        logp = scores.log_softmax(1).masked_fill(~mask, 0.0)
        listnet = -(logp * mass / count.clamp_min(1.0)).sum(1)

        ranks_t = scores.detach().argsort(dim=1, descending=True, stable=True).argsort(dim=1)
        discounts = 1.0 / torch.log2(ranks_t.float() + 2.0)
        ideal = (1.0 / torch.log2(torch.arange(scores.shape[1], device=scores.device).float() + 2.0)).cumsum(0)
        idcg = ideal[(count.squeeze(1).long() - 1).clamp_min(0)]
        pairs = (mass > 0)[:, :, None] & (mass == 0)[:, None, :] & mask[:, None, :]
        weighting = (discounts[:, :, None] - discounts[:, None, :]).abs() / idcg[:, None, None]
        weighting = weighting.masked_fill(~pairs, 0.0)
        finite = scores.masked_fill(~mask, 0.0)
        terms = F.softplus(finite[:, None, :] - finite[:, :, None]) * weighting
        lambdas = terms.sum((1, 2)) / weighting.sum((1, 2)).clamp_min(1e-8)
        return (0.5 * (listnet + lambdas)).mean()


def compute_watch_ndcg(raw_scores: np.ndarray, view: dict[str, np.ndarray], watch_ids: np.ndarray) -> float:
    rows = row_indices(view["c_off"], np.sort(watch_ids))
    sub = raw_scores[rows]
    require(bool(np.isfinite(sub).all()), "watch predictions contain NaN/inf")
    y_sub = view["c_y"][rows]
    lens = np.diff(view["c_off"])[np.sort(watch_ids)]
    left = np.r_[0, np.cumsum(lens[:-1], dtype=np.int64)]
    nd = v6.compute_ndcg_per_feed(sub, y_sub, left, lens)
    require(bool(np.isfinite(nd).any()), "watch selection requires valid watch clicks")
    return float(np.nanmean(nd))


def validate_parent_receipt(manifest_path: Path, expected_ckpt_sha: str | None) -> dict:
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    require(doc.get("status") == "COMPLETE", f"parent forecast_manifest status != COMPLETE: {doc.get('status')}")
    require(float(doc.get("external_pack_fraction", 1.0)) == 0.0 and doc.get("external_teacher") is False, "non-pure parent manifest")
    require(int(doc.get("training_updates_on_val", -1)) == 0, "parent manifest has training_updates_on_val != 0")
    require(doc.get("val_labels_read") is False and doc.get("test_labels_read") is False, "parent manifest read VT labels")
    if expected_ckpt_sha is not None and doc.get("checkpoint_sha256"):
        require(str(doc["checkpoint_sha256"]) == expected_ckpt_sha, "parent manifest checkpoint_sha256 mismatch")
    return doc


def _deny_pos_forward(*_args) -> None:
    raise RuntimeError("CRITICAL: V6 Val-FT attempted to invoke pos_head or aux_pos_head!")


def install_pos_guards(model: v6.V6ColBertTwinTransformer, stack: ExitStack) -> None:
    if model.pos_head is not None:
        stack.enter_context(_hook_ctx(model.pos_head.register_forward_pre_hook(_deny_pos_forward)))
    if model.aux_pos_head is not None:
        stack.enter_context(_hook_ctx(model.aux_pos_head.register_forward_pre_hook(_deny_pos_forward)))


class _hook_ctx:
    def __init__(self, handle) -> None:
        self.handle = handle

    def __enter__(self):
        return self.handle

    def __exit__(self, *_exc):
        self.handle.remove()


def build_valft_param_groups(
    model: v6.V6ColBertTwinTransformer,
    lr: float,
    backbone_lr_ratio: float,
    weight_decay: float,
) -> list[dict]:
    hot_prefixes = (
        "score_heads.",
        "phys_dense_proj.",
        "phys_ple.",
        "phys_gate",
        "regime_scale_head.",
        "cold_elsa_feat_proj.",
        "cold_elsa_vec_proj.",
        "cold_elsa_gate",
    )
    frozen_prefixes = ("pos_head.", "aux_pos_head.", "gen_q.", "gen_t.")
    high, low = [], []
    for name, param in model.named_parameters():
        if name.startswith(frozen_prefixes) or name == "gen_lt":
            param.requires_grad_(False)
            continue
        param.requires_grad_(True)
        if name.startswith(hot_prefixes):
            high.append(param)
        else:
            low.append(param)
    require(len(high) > 0 and len(low) > 0, "incorrect V6 Val-FT parameter partition")
    return [
        {"params": high, "lr": float(lr), "weight_decay": float(weight_decay), "name": "head_phys"},
        {"params": low, "lr": float(lr) * float(backbone_lr_ratio), "weight_decay": float(weight_decay), "name": "backbone"},
    ]


def load_v6_parent_model(
    ckpt_path: Path,
    device: torch.device,
    *,
    use_cold_mask: bool = False,
) -> tuple[v6.V6ColBertTwinTransformer, dict, str]:
    ckpt_sha = sha256_file(ckpt_path)
    doc = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    require(doc.get("schema") == V6_SCHEMA, f"unexpected checkpoint schema: {doc.get('schema')}")
    cfg_raw = doc["config"]
    allowed = {f.name for f in fields(v6.V6ModelConfig)}
    mcfg = v6.V6ModelConfig(**{k: v for k, v in cfg_raw.items() if k in allowed})
    mcfg.use_cold_mask = bool(use_cold_mask)
    mcfg.cold_mask_prob = mcfg.cold_mask_prob if use_cold_mask else 0.0

    xmu = np.asarray(doc["xmu"], dtype=np.float32)
    xsd = np.asarray(doc["xsd"], dtype=np.float32)
    require(xmu.shape == xsd.shape and np.all(np.isfinite(xmu)) and np.all(np.isfinite(xsd)) and np.all(xsd > 0), "invalid xmu/xsd")
    phys_scaler = v6.RobustScaler.from_dict(doc["phys_scaler"]) if (mcfg.use_physics and doc.get("phys_scaler")) else None
    phys_ple = v6.PLESpec.from_dict(doc["phys_ple"]) if (mcfg.use_physics and doc.get("phys_ple")) else None
    phys_columns = tuple(doc["phys_columns"]) if doc.get("phys_columns") is not None else None
    p_hist_idx, p_hist_zero = v6._resolve_phys_hist_buffers(phys_columns, phys_scaler)

    model = v6.V6ColBertTwinTransformer(
        mcfg,
        phys_ple_edges=None if phys_ple is None else torch.from_numpy(phys_ple.edges),
        phys_ple_cols=None if phys_ple is None else phys_ple.col_indices,
        phys_hist_idx=p_hist_idx,
        phys_hist_zero_norm=p_hist_zero,
    )
    require("ema" in doc, "V6 checkpoint must contain 'ema' state")
    ema_loader = AveragedModel(model)
    ema_loader.load_state_dict(doc["ema"], strict=True)
    model.load_state_dict(ema_loader.module.state_dict(), strict=True)
    del ema_loader, doc
    model = model.to(device)
    model.eval()
    meta = {
        "mcfg": mcfg,
        "xmu": xmu,
        "xsd": xsd,
        "phys_scaler": phys_scaler,
        "phys_ple": phys_ple,
        "phys_columns": phys_columns,
    }
    return model, meta, ckpt_sha


@torch.inference_mode()
def probe_cpos_invariance(
    model: v6.V6ColBertTwinTransformer,
    ctx: SimpleNamespace,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    result: dict[str, float] = {}
    old_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        with ExitStack() as stack:
            install_pos_guards(model, stack)
            for split in ("val", "test"):
                entry = ctx.views[split]
                n_feeds = len(entry["view"]["feed_id"])
                ids = np.arange(min(3, n_feeds), dtype=np.int64)
                payload, compact_t, raw_cf_cpu = v6.stage_vt_batch_cpu(
                    entry["view"],
                    ids,
                    entry["table"],
                    ctx.xmu,
                    ctx.xsd,
                    entry["phys_X"],
                    entry["phys_map"],
                    ctx.phys_scaler,
                    ctx.cf,
                    split,
                    hl=ctx.hl,
                    include_physics=ctx.use_physics,
                    pin=(device.type == "cuda"),
                )
                require(not (SUPERVISED_KEYS & payload.keys()), "CRITICAL: supervised field leaked into probe batch")
                staged, tab_dev = v6.move_staged_to_device(payload, compact_t, raw_cf_cpu, ctx.cf, device)
                mask = staged["c_mask"]
                true_pos = torch.arange(mask.shape[1], device=device, dtype=torch.long).unsqueeze(0).expand_as(mask)
                changed = true_pos.flip(-1) + 71
                with torch.autocast(device.type, enabled=False):
                    base = model(staged, tab_dev, cold_elsa=ctx.cold_elsa, include_pos_bias=False, return_gen=False)["click"][mask]
                    alt = model({**staged, "c_pos": true_pos}, tab_dev, cold_elsa=ctx.cold_elsa, include_pos_bias=False, return_gen=False)["click"][mask]
                    other = model({**staged, "c_pos": changed}, tab_dev, cold_elsa=ctx.cold_elsa, include_pos_bias=False, return_gen=False)["click"][mask]
                diff = max(float((base - alt).abs().max()), float((base - other).abs().max()))
                tol = 1e-5 if device.type == "cpu" else 1e-3
                require(
                    base.dtype == alt.dtype == other.dtype == torch.float32
                    and bool(torch.isfinite(base).all())
                    and diff <= tol,
                    f"{split}: FP32 c_pos probe failed: diff={diff:.3e} > tol={tol:.3e}",
                )
                result[split] = diff
    finally:
        torch.set_float32_matmul_precision(old_prec)
    return result


@torch.inference_mode()
def predict_vt_subset(
    model: v6.V6ColBertTwinTransformer,
    ctx: SimpleNamespace,
    split: str,
    ids: np.ndarray,
    device: torch.device,
    *,
    score_batch: int = 64,
    precision: str = "bf16",
) -> np.ndarray:
    model.eval()
    entry = ctx.views[split]
    view = entry["view"]
    co = view["c_off"]
    c_lens = np.diff(co)
    h_lens = np.minimum(np.diff(view["h_off"]), ctx.hl)
    ids_sorted = np.asarray(ids, dtype=np.int64)
    ids_sorted = ids_sorted[np.lexsort((c_lens[ids_sorted], h_lens[ids_sorted] // 32))]
    out_raw = np.full(int(co[-1]), np.nan, dtype=np.float32)
    amp_enabled = (device.type == "cuda") and (precision == "bf16")
    with ExitStack() as stack:
        install_pos_guards(model, stack)
        for i in range(0, len(ids_sorted), score_batch):
            part = ids_sorted[i : i + score_batch]
            payload, compact_t, raw_cf_cpu = v6.stage_vt_batch_cpu(
                view,
                part,
                entry["table"],
                ctx.xmu,
                ctx.xsd,
                entry["phys_X"],
                entry["phys_map"],
                ctx.phys_scaler,
                ctx.cf,
                split,
                hl=ctx.hl,
                include_physics=ctx.use_physics,
                pin=(device.type == "cuda"),
            )
            require(not (SUPERVISED_KEYS & payload.keys()), "CRITICAL: supervised field in VT inference batch")
            staged, tab_dev = v6.move_staged_to_device(payload, compact_t, raw_cf_cpu, ctx.cf, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled) if amp_enabled else nullcontext():
                logits = model(staged, tab_dev, cold_elsa=ctx.cold_elsa, include_pos_bias=False, return_gen=False)["click"]
            sc = logits.float()[staged["c_mask"]].cpu().numpy()
            require(bool(np.isfinite(sc).all()), f"{split}: nonfinite logits in subset prediction")
            out_raw[row_indices(co, part)] = sc
    require(int(np.isfinite(out_raw).sum()) == int(c_lens[ids_sorted].sum()), f"{split}: incomplete subset coverage")
    return out_raw


def fit_v6_scope(
    parent: v6.V6ColBertTwinTransformer,
    ctx: SimpleNamespace,
    fit_ids: np.ndarray,
    watch_ids: np.ndarray | None,
    targets: np.ndarray,
    seed: int,
    epochs: int,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[v6.V6ColBertTwinTransformer, dict]:
    require(len(fit_ids) > 0, "empty fit_ids")
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = deepcopy(parent).to(device)
    groups = build_valft_param_groups(model, args.lr, args.backbone_lr_ratio, args.weight_decay)
    params = [p for g in groups for p in g["params"]]
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.98), fused=(device.type == "cuda"))
    steps_per_ep = math.ceil(len(fit_ids) / args.batch_size)
    total_steps = steps_per_ep * epochs
    warm = min(max(1, math.ceil(0.05 * total_steps)), max(1, total_steps - 1)) if total_steps > 1 else 0

    def cosine_lr(step: int) -> float:
        if total_steps <= 1:
            return 0.0
        phase = min(1.0, max(0.0, (step - warm) / max(1, total_steps - warm)))
        scale = min(1.0, (step + 1) / max(1, warm)) if warm > 0 else 1.0
        return scale * 0.5 * (1.0 + math.cos(math.pi * phase))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, cosine_lr)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay), use_buffers=True)
    ema.update_parameters(model)

    entry = ctx.views["val"]
    view = entry["view"]
    rng = np.random.default_rng(seed)
    updates = 0
    best_norm = 0.0
    watch_hist: list[float] = []
    amp_enabled = (device.type == "cuda") and (args.precision == "bf16")

    with ExitStack() as stack:
        install_pos_guards(model, stack)
        install_pos_guards(ema.module, stack)
        for _epoch in range(epochs):
            model.train()
            for batch_ids in train_batches(view, fit_ids, args.batch_size, rng, hl=ctx.hl):
                optimizer.zero_grad(set_to_none=True)
                for st in range(0, len(batch_ids), args.micro):
                    part = batch_ids[st : st + args.micro]
                    payload, compact_t, raw_cf_cpu = v6.stage_vt_batch_cpu(
                        view,
                        part,
                        entry["table"],
                        ctx.xmu,
                        ctx.xsd,
                        entry["phys_X"],
                        entry["phys_map"],
                        ctx.phys_scaler,
                        ctx.cf,
                        "val",
                        hl=ctx.hl,
                        include_physics=ctx.use_physics,
                        pin=(device.type == "cuda"),
                    )
                    require(not (SUPERVISED_KEYS & payload.keys()), "CRITICAL: supervised column leaked into train batch")
                    staged, tab_dev = v6.move_staged_to_device(payload, compact_t, raw_cf_cpu, ctx.cf, device)
                    c_mask = staged["c_mask"]
                    clicks = padded_values(targets, view["c_off"], part, c_mask.shape, device)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled) if amp_enabled else nullcontext():
                        logits = model(staged, tab_dev, cold_elsa=ctx.cold_elsa, include_pos_bias=False, return_gen=False)["click"]
                        loss = (
                            clicks_objective(logits, clicks, c_mask)
                            if args.loss_mode == "listwise_lambda"
                            else v6.listwise_loss(logits, clicks, c_mask)
                        )
                    (loss * (float(len(part)) / float(len(batch_ids)))).backward()
                gn = float(torch.nn.utils.clip_grad_norm_(params, args.grad_clip, error_if_nonfinite=True))
                best_norm = max(best_norm, gn)
                optimizer.step()
                scheduler.step()
                ema.update_parameters(model)
                updates += 1

            if watch_ids is not None:
                pred_watch = predict_vt_subset(
                    ema.module, ctx, "val", watch_ids, device, score_batch=args.score_batch, precision=args.precision
                )
                w_ndcg = compute_watch_ndcg(pred_watch, {**view, "c_y": targets}, watch_ids)
                watch_hist.append(w_ndcg)
                if not args.quiet:
                    v6.log(f"V6_VALFT_WATCH epoch={_epoch + 1}/{epochs} seed={seed} watch_ndcg={w_ndcg:.6f}")

    require(updates == total_steps and best_norm > 0.0, f"Val-FT updates/grad check failed: updates={updates}/{total_steps}, gn={best_norm}")
    if total_steps > 1:
        require(max(scheduler.get_last_lr()) == 0.0, f"scheduler did not cool down to 0: {scheduler.get_last_lr()}")

    fitted = ema.module.eval()
    return fitted, {
        "epochs": epochs,
        "updates": updates,
        "watch_ndcg": watch_hist,
        "max_grad_before_clip": round(best_norm, 6),
    }


def build_vt_context(args: argparse.Namespace, device: torch.device) -> tuple[v6.V6ColBertTwinTransformer, SimpleNamespace, str, dict | None]:
    parent_manifest_doc = None
    if args.parent_manifest is not None:
        parent_manifest_doc = validate_parent_receipt(args.parent_manifest, args.checkpoint_sha)

    model, meta, ckpt_sha = load_v6_parent_model(args.checkpoint, device, use_cold_mask=bool(args.use_cold_mask))
    if args.checkpoint_sha is not None:
        require(ckpt_sha == args.checkpoint_sha, f"checkpoint SHA mismatch: {ckpt_sha} != {args.checkpoint_sha}")
    mcfg: v6.V6ModelConfig = meta["mcfg"]

    raw_root = v6.find_raw_root(args.inputs)
    val_view, val_table = v6.open_pack2_vt(args.inputs, raw_root, "val")
    test_view, test_table = v6.open_pack2_vt(args.inputs, raw_root, "test")
    cf: v6.CFStore | None = None
    try:
        val_phys_npz = args.val_physics_npz
        test_phys_npz = args.test_physics_npz
        if mcfg.use_physics:
            if val_phys_npz is None:
                hits = list(args.physics_dir.rglob("v4_val_physics.npz")) if args.physics_dir else list(args.inputs.rglob("v4_val_physics.npz"))
                require(len(hits) > 0, "missing v4_val_physics.npz")
                val_phys_npz = sorted(hits)[0]
            if test_phys_npz is None:
                hits = list(args.physics_dir.rglob("v4_test_physics.npz")) if args.physics_dir else list(args.inputs.rglob("v4_test_physics.npz"))
                require(len(hits) > 0, "missing v4_test_physics.npz")
                test_phys_npz = sorted(hits)[0]

        phys_val = v6.load_physics_npz(val_phys_npz) if (mcfg.use_physics and val_phys_npz is not None) else None
        phys_test = v6.load_physics_npz(test_phys_npz) if (mcfg.use_physics and test_phys_npz is not None) else None
        if mcfg.use_physics and meta["phys_columns"] is not None:
            assert phys_val is not None and phys_test is not None
            require(meta["phys_columns"] == phys_val["columns"] == phys_test["columns"], "Phys24 schema mismatch")
        val_phys_map = v6.align_physics_to_pack2_view(phys_val, val_view, require_full_coverage=True) if phys_val is not None else None
        test_phys_map = v6.align_physics_to_pack2_view(phys_test, test_view, require_full_coverage=True) if phys_test is not None else None

        if mcfg.use_cf:
            cf_dir = args.cf_dir
            if cf_dir is None:
                hits = [p.parent for p in args.inputs.rglob("cf_vec.npy")]
                require(len(hits) > 0, "checkpoint uses CF but cf_vec.npy not found")
                cf_dir = sorted(hits)[0]
            cf = v6.CFStore(cf_dir, None, len(val_table), len(test_table), fixture=bool(args.fixture))
            cold_cf = args.cold_cf_path
            if cold_cf is None:
                hits = list(args.inputs.rglob("cold_cf_v2_model.pt"))
                if hits:
                    cold_cf = sorted(hits)[0]
            if cold_cf is not None:
                cf.bind_bridge(cold_cf, args.cold_cf_sha, device)

        cold_elsa: v6.ColdELSABridge | None = None
        cold_elsa_meta: dict | None = None
        if mcfg.use_cold_elsa:
            elsa_p = args.cold_elsa_path
            if elsa_p is None:
                hits = list(args.inputs.rglob("cold_elsa_bridge*.pt"))
                require(len(hits) > 0, "checkpoint uses Cold-ELSA but --cold-elsa-path not found")
                elsa_p = sorted(hits)[0]
            cold_elsa, _, cold_elsa_meta = v6.load_cold_elsa_bridge(
                elsa_p, args.cold_elsa_sha if not args.fixture else None, device
            )
            cold_elsa.requires_grad_(False)
            cold_elsa.eval()

        val_users, val_ts = v6.read_vt_metadata(raw_root, "val", val_view["feed_id"].astype(np.int64))
        test_users, _ = v6.read_vt_metadata(raw_root, "test", test_view["feed_id"].astype(np.int64))
    except Exception:
        if cf is not None:
            cf.close()
        v6.close_pack2_views(val_view)
        v6.close_pack2_views(test_view)
        v6.close_memmap_safe(val_table)
        v6.close_memmap_safe(test_table)
        raise

    ctx = SimpleNamespace(
        raw_root=raw_root,
        hl=int(mcfg.hl),
        use_physics=bool(mcfg.use_physics),
        xmu=meta["xmu"],
        xsd=meta["xsd"],
        phys_scaler=meta["phys_scaler"],
        phys_columns=meta["phys_columns"],
        cf=cf,
        cold_elsa=cold_elsa,
        cold_elsa_meta=cold_elsa_meta,
        val_users_native=val_users,
        val_ts_native=val_ts,
        test_users_native=test_users,
        phys_sha={
            "val": sha256_file(val_phys_npz) if val_phys_npz is not None else None,
            "test": sha256_file(test_phys_npz) if test_phys_npz is not None else None,
        },
        views={
            "val": {"view": val_view, "table": val_table, "phys_X": phys_val["X"] if phys_val else None, "phys_map": val_phys_map},
            "test": {"view": test_view, "table": test_table, "phys_X": phys_test["X"] if phys_test else None, "phys_map": test_phys_map},
        },
    )
    return model, ctx, ckpt_sha, parent_manifest_doc


def close_vt_context(ctx: SimpleNamespace) -> None:
    if ctx.cf is not None:
        ctx.cf.close()
    for split in ("val", "test"):
        entry = ctx.views[split]
        v6.close_pack2_views(entry["view"])
        v6.close_memmap_safe(entry["table"])


def run_v6_valft(
    args: argparse.Namespace,
    device: torch.device,
    *,
    targets_override: np.ndarray | None = None,
) -> dict:
    t0 = time.monotonic()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    parent, ctx, ckpt_sha, parent_manifest_doc = build_vt_context(args, device)
    try:
        val_entry = ctx.views["val"]
        test_entry = ctx.views["test"]
        val_view = val_entry["view"]
        test_view = test_entry["view"]

        val_co = val_view["c_off"]
        val_clen = np.diff(val_co)
        val_frep = np.repeat(val_view["feed_id"].astype(np.int32), val_clen)
        val_irep = val_view["item_id"].astype(np.int32)
        val_canon_ord = np.lexsort((val_irep, val_frep))
        val_f_canon = val_frep[val_canon_ord]
        val_i_canon = val_irep[val_canon_ord]
        val_canon_offs = v6.feed_offsets_from_ids(val_f_canon)
        val_canon_left = val_canon_offs[:-1]
        val_canon_len = np.diff(val_canon_offs)
        val_f_ord = np.argsort(val_view["feed_id"].astype(np.int64))
        require(bool(np.array_equal(val_view["feed_id"][val_f_ord], val_f_canon[val_canon_left])), "Val canonical feed sort mismatch")

        test_co = test_view["c_off"]
        test_clen = np.diff(test_co)
        test_frep = np.repeat(test_view["feed_id"].astype(np.int32), test_clen)
        test_irep = test_view["item_id"].astype(np.int32)
        test_canon_ord = np.lexsort((test_irep, test_frep))
        test_f_canon = test_frep[test_canon_ord]
        test_i_canon = test_irep[test_canon_ord]
        test_canon_offs = v6.feed_offsets_from_ids(test_f_canon)
        test_canon_left = test_canon_offs[:-1]
        test_canon_len = np.diff(test_canon_offs)

        y_native = np.asarray(targets_override if targets_override is not None else val_view["c_y"], dtype=np.int8)
        require(len(y_native) == int(val_co[-1]), "Val targets length mismatch")
        val_y_canon = y_native[val_canon_ord]

        folds_canon = v6.official_folds(ctx.val_users_native[val_f_ord], fixture=bool(args.fixture))
        inv_f_ord = np.empty_like(val_f_ord)
        inv_f_ord[val_f_ord] = np.arange(len(val_f_ord))
        folds_native = folds_canon[inv_f_ord]
        if not args.fixture:
            require(bool(np.array_equal(np.unique(folds_native), np.asarray(ALL_FOLDS, dtype=folds_native.dtype))), "Val folds != [0..4]")

        baseline_probe = probe_cpos_invariance(parent, ctx, device)
        val_all_ids = np.arange(len(val_view["feed_id"]), dtype=np.int64)
        base_raw = predict_vt_subset(parent, ctx, "val", val_all_ids, device, score_batch=args.score_batch, precision=args.precision)
        base_canon = base_raw[val_canon_ord]

        clicked = np.add.reduceat(y_native, val_co[:-1])
        eligible = (clicked > 0) & (clicked < val_clen)
        scopes: tuple[tuple[int, ...], ...] = ((0, 1),) if args.ex01 else tuple((f,) for f in ALL_FOLDS)
        seeds = tuple(int(s) for s in args.seeds)

        v_sum = np.zeros(len(y_native), dtype=np.float64)
        t_sum = np.zeros(len(test_f_canon), dtype=np.float64)
        cov_count = np.zeros(len(y_native), dtype=np.int16)
        receipts: list[dict] = []

        test_all_ids = np.arange(len(test_view["feed_id"]), dtype=np.int64)
        for seed in seeds:
            for excluded in scopes:
                sc_t0 = time.monotonic()
                admitted, held = scope_indices(folds_native, ctx.val_users_native, excluded)
                limited_y = sealed_targets(y_native, val_co, admitted)
                lim_clicked = np.add.reduceat(limited_y, val_co[:-1])
                fit_ids = admitted[(lim_clicked[admitted] > 0) & (lim_clicked[admitted] < val_clen[admitted])]
                scope_seed = seed + sum(1 << f for f in excluded)
                tune, watch = grouped_watch(fit_ids, ctx.val_users_native, args.watch_frac, np.random.default_rng(scope_seed))
                require(
                    len(np.intersect1d(ctx.val_users_native[tune], ctx.val_users_native[watch])) == 0,
                    "inner-watch user leakage",
                )
                if not args.quiet:
                    v6.log(f"V6_VALFT_SCOPE_START seed={seed} excluded={excluded} fit={len(fit_ids)} held={len(held)}")
                trial_mod, trial_rep = fit_v6_scope(parent, ctx, tune, watch, limited_y, scope_seed, args.epochs, args, device)
                del trial_mod
                chosen = 1 + int(np.argmax(trial_rep["watch_ndcg"]))
                fitted, refit_rep = fit_v6_scope(parent, ctx, fit_ids, None, limited_y, scope_seed, chosen, args, device)
                pos_probe = probe_cpos_invariance(fitted, ctx, device)
                v_raw = predict_vt_subset(fitted, ctx, "val", held, device, score_batch=args.score_batch, precision=args.precision)
                t_raw = predict_vt_subset(fitted, ctx, "test", test_all_ids, device, score_batch=args.score_batch, precision=args.precision)
                del fitted
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                valid_rows = np.isfinite(v_raw)
                expect_rows = np.repeat(np.isin(folds_native, excluded), val_clen)
                require(bool(np.array_equal(valid_rows, expect_rows)) and bool(np.isfinite(t_raw).all()), "scope output disagrees with sealed split")
                held_ord = np.sort(held)
                held_rows = row_indices(val_co, held_ord)
                held_lens = val_clen[held_ord]
                held_left = np.r_[0, np.cumsum(held_lens[:-1], dtype=np.int64)]
                v_sum[held_rows] += normalize_test_logits(v_raw[held_rows], held_left, held_lens)
                cov_count[held_rows] += 1
                t_canon = t_raw[test_canon_ord]
                t_sum += normalize_test_logits(t_canon, test_canon_left, test_canon_len)
                sec = round(time.monotonic() - sc_t0, 2)
                if not args.quiet:
                    v6.log(f"V6_VALFT_SCOPE_PASS seed={seed} excluded={excluded} best_ep={chosen} sec={sec}")
                receipts.append(
                    {
                        "seed": seed,
                        "excluded": list(excluded),
                        "fit_folds": [f for f in ALL_FOLDS if f not in excluded],
                        "fit_feeds": int(len(fit_ids)),
                        "held_feeds": int(len(held)),
                        "held_rows": int(valid_rows.sum()),
                        "fit_users_sha256": scope_digest(ctx.val_users_native[fit_ids]),
                        "held_users_sha256": scope_digest(ctx.val_users_native[held]),
                        "watch_users_sha256": scope_digest(ctx.val_users_native[watch]),
                        "disjoint_users": True,
                        "best_epoch": chosen,
                        "position_probe_fp32": pos_probe,
                        "trial": trial_rep,
                        "refit": refit_rep,
                        "test_labels_read": False,
                        "seconds": sec,
                    }
                )

        expect_feed_cov = len(seeds) * (np.isin(folds_native, (0, 1)) if args.ex01 else np.ones(len(folds_native), dtype=bool))
        require(bool(np.array_equal(cov_count, np.repeat(expect_feed_cov, val_clen))), "missing or multiply covered Val OOF rows")
        n_models = len(seeds) * len(scopes)
        require(len(receipts) == n_models, "ensemble model census mismatch")

        sel_canon = cov_count[val_canon_ord] > 0
        oof_canon = np.full(len(val_f_canon), np.nan, dtype=np.float32)
        oof_canon[sel_canon] = (v_sum[val_canon_ord[sel_canon]] / float(len(seeds))).astype(np.float32)
        test_canon_avg = (t_sum / float(n_models)).astype(np.float32)

        suffix = "_ex01" if args.ex01 else ""
        val_rec = v6.save_canonical_scores(out, f"val_scores{suffix}.npz", val_f_canon[sel_canon], val_i_canon[sel_canon], oof_canon[sel_canon])
        test_rec = v6.save_canonical_scores(out, f"test_scores{suffix}.npz", test_f_canon, test_i_canon, test_canon_avg)
        if not args.fixture:
            require((test_rec["rows"], test_rec["keys_sha256"]) == CANON["test"], "test_scores canonical mismatch")
            if not args.ex01:
                require((val_rec["rows"], val_rec["keys_sha256"]) == CANON["val"], "val_scores canonical mismatch")

        if ctx.cf is not None:
            v_emb = val_view["c_emb"][val_canon_ord]
            v_ok = (v_emb >= 0) & (v_emb < len(ctx.cf.val))
            v_rows = np.full(len(v_emb), -1, dtype=np.int32)
            v_rows[v_ok] = ctx.cf.val[v_emb[v_ok]]
            unseen_mask = v_rows < 0
        else:
            unseen_mask = np.zeros(len(val_f_canon), dtype=bool)

        eval_map = {"v6_pretrained": base_canon}
        if not args.ex01:
            eval_map["v6_valft"] = oof_canon
        else:
            eval_map["v6_valft_ex01"] = np.where(sel_canon, oof_canon, base_canon)
        metrics, _ = v6.evaluate_val_slices(
            eval_map,
            val_y_canon,
            val_canon_left,
            val_canon_len,
            ctx.val_users_native[val_f_ord],
            ctx.val_ts_native[val_f_ord],
            np.minimum(np.diff(val_view["h_off"]), ctx.hl)[val_f_ord],
            ctx.test_users_native,
            unseen_mask,
            folds_canon,
            fixture=bool(args.fixture),
        )

        manifest = {
            "status": "COMPLETE",
            "schema": "v6_valft_oof_0812_v1",
            "stage": "val_ex01" if args.ex01 else "val_oof",
            "arm": "v6_colbert_twin_valft",
            "fixture": bool(args.fixture),
            "external_teacher": False,
            "external_pack_fraction": 0.0,
            "val_labels_read": True,
            "test_labels_read": False,
            "valft_input": True,
            "training_complete": True,
            "training_updates_on_val": sum(r[p]["updates"] for r in receipts for p in ("trial", "refit")),
            "fold_sha256": FOLD_SHA,
            "checkpoint_sha256": ckpt_sha,
            "parent_manifest_sha256": sha256_file(args.parent_manifest) if args.parent_manifest else None,
            "parent_step": None if parent_manifest_doc is None else parent_manifest_doc.get("total_steps"),
            "excluded_folds": [0, 1] if args.ex01 else [],
            "fit_folds": [2, 3, 4] if args.ex01 else list(ALL_FOLDS),
            "scope": "ex01" if args.ex01 else "five_fold_user_oof",
            "seeds": list(seeds),
            "test_models": n_models,
            "test_aggregation": "mean_per_model_feed_z_click_logits",
            "strict_user_oof": True,
            "predictions": {"val": val_rec, "test": test_rec},
            "outer_folds": receipts,
            "baseline_position_probe_fp32": baseline_probe,
            "phys_vt_sha256": ctx.phys_sha,
            "cold_elsa_sha256": None if ctx.cold_elsa_meta is None else ctx.cold_elsa_meta["sha256"],
            "loss_mode": str(args.loss_mode),
            "lr": float(args.lr),
            "backbone_lr_ratio": float(args.backbone_lr_ratio),
            "ema": float(args.ema_decay),
            "batch_size": int(args.batch_size),
            "micro": int(args.micro),
            "epochs_cap": int(args.epochs),
            "watch_frac": float(args.watch_frac),
            "amp": args.precision,
            "seconds": round(time.monotonic() - t0, 2),
        }
        v6.json_out(out / "forecast_manifest.json", manifest)
        report = {
            "status": "COMPLETE",
            "metrics": metrics,
            "scopes": receipts,
            "forecast_manifest_sha256": sha256_file(out / "forecast_manifest.json"),
        }
        v6.json_out(out / "v6_valft_report.json", report)
        return {
            "models": n_models,
            "metrics": metrics,
            "predictions": {"val": val_rec, "test": test_rec},
            "baseline_position_probe_fp32": baseline_probe,
            "seconds": manifest["seconds"],
        }
    finally:
        close_vt_context(ctx)


def _smoke_args(ws: dict[str, Path], ckpt: Path, parent_man: Path, out: Path, args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        checkpoint=ckpt,
        checkpoint_sha=None,
        parent_manifest=parent_man,
        inputs=ws["inputs"],
        physics_dir=ws["phys_dir"],
        val_physics_npz=ws["phys_dir"] / "v4_val_physics.npz",
        test_physics_npz=ws["phys_dir"] / "v4_test_physics.npz",
        cf_dir=ws["cold_cf_path"].parent,
        cold_cf_path=ws["cold_cf_path"],
        cold_cf_sha=ws["cold_cf_sha"],
        cold_elsa_path=ws["syn_elsa_path"],
        cold_elsa_sha=None,
        out=out,
        seeds=[51512],
        epochs=2,
        batch_size=8,
        micro=4,
        score_batch=8,
        lr=DEFAULT_LR,
        backbone_lr_ratio=DEFAULT_BACKBONE_RATIO,
        ema_decay=DEFAULT_EMA_DECAY,
        weight_decay=0.01,
        grad_clip=1.0,
        watch_frac=DEFAULT_WATCH_FRAC,
        loss_mode="listwise_lambda",
        precision="fp32",
        device="cpu",
        threads=args.threads,
        ex01=False,
        use_cold_mask=False,
        fixture=True,
        quiet=True,
    )


def run_smoke_test(args: argparse.Namespace) -> None:
    v6.configure_cpu_limits(args.threads)
    device = torch.device("cpu")
    with tempfile.TemporaryDirectory(prefix="v6-valft-smoke-", ignore_cleanup_errors=True) as td:
        root = Path(td)
        ws = v6._build_v6_synthetic_workspace(root / "ws", seed=20261208)
        pre_out = root / "pretrained"
        pre_ns = v6._make_v6_smoke_ns(ws, pre_out, max_steps=3, batch_feeds=8, eval_batch_feeds=8, quiet=True)
        pre_rep = v6.run_v6_train(pre_ns, device)
        require(pre_rep["status"] == "COMPLETE", "synthetic V6 parent training failed")
        ckpt = pre_out / "ckpt_100pct.pt"
        parent_man = pre_out / "forecast_manifest.json"
        validate_parent_receipt(parent_man, pre_rep["checkpoints"]["ckpt_100pct"]["sha256"])

        # 1. User overlap negative guard
        try:
            scope_indices(np.array([0, 0, 1, 1], dtype=np.int32), np.array([10, 20, 20, 30], dtype=np.int64), (0,))
        except ValueError as exc:
            require("overlap" in str(exc), f"unexpected overlap error: {exc}")
        else:
            raise AssertionError("cross-fold user overlap was accepted")

        # 2. Sealed held-target flip invariance + FP32 c_pos probe via ex01
        raw_root = v6.find_raw_root(ws["inputs"])
        val_view, _ = v6.open_pack2_vt(ws["inputs"], raw_root, "val")
        val_users, _ = v6.read_vt_metadata(raw_root, "val", val_view["feed_id"].astype(np.int64))
        val_folds = v6.official_folds(val_users, fixture=True)
        y_orig = np.array(val_view["c_y"], copy=True)
        y_flip = y_orig.copy()
        held_mask_rows = np.repeat(np.isin(val_folds, (0, 1)), np.diff(val_view["c_off"]))
        y_flip[held_mask_rows] ^= 1
        v6.close_pack2_views(val_view)

        ex_a = _smoke_args(ws, ckpt, parent_man, root / "ex01_orig", args)
        ex_a.ex01 = True
        ex_b = _smoke_args(ws, ckpt, parent_man, root / "ex01_flip", args)
        ex_b.ex01 = True
        run_v6_valft(ex_a, device, targets_override=y_orig)
        run_v6_valft(ex_b, device, targets_override=y_flip)
        with np.load(root / "ex01_orig" / "test_scores_ex01.npz") as sa, np.load(root / "ex01_flip" / "test_scores_ex01.npz") as sb:
            flip_diff = float(np.max(np.abs(sa["scores"] - sb["scores"])))
        require(flip_diff == 0.0, f"held-target flip changed predictions: {flip_diff}")

        # 3. Full 5-fold E2E Val-FT check
        full_out = root / "valft_5fold"
        full_args = _smoke_args(ws, ckpt, parent_man, full_out, args)
        res = run_v6_valft(full_args, device)
        man = json.loads((full_out / "forecast_manifest.json").read_text(encoding="utf-8"))
        for sp in ("val", "test"):
            p = full_out / f"{sp}_scores.npz"
            require(sha256_file(p) == man["predictions"][sp]["sha256"], f"{sp} SHA mismatch")
        require(man["fold_sha256"] == FOLD_SHA and man["external_pack_fraction"] == 0.0 and man["test_labels_read"] is False, "bad smoke manifest")
        probe_max = max(res["baseline_position_probe_fp32"].values())
        print(
            "V6_VALFT_SMOKE_PASS "
            + json.dumps(
                {
                    "fold_sha256": FOLD_SHA,
                    "held_target_flip_diff": flip_diff,
                    "fp32_cpos_probe_max": probe_max,
                    "models": res["models"],
                    "val_sha256": man["predictions"]["val"]["sha256"][:16],
                    "test_sha256": man["predictions"]["test"]["sha256"][:16],
                }
            ),
            flush=True,
        )
        gc.collect()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true", help="Run CPU synthetic E2E smoke test")
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--checkpoint-sha", type=str, default=None)
    ap.add_argument("--parent-manifest", type=Path, default=None)
    ap.add_argument("--inputs", type=Path, default=None)
    ap.add_argument("--physics-dir", type=Path, default=None)
    ap.add_argument("--val-physics-npz", type=Path, default=None)
    ap.add_argument("--test-physics-npz", type=Path, default=None)
    ap.add_argument("--cf-dir", type=Path, default=None)
    ap.add_argument("--cold-cf-path", type=Path, default=None)
    ap.add_argument("--cold-cf-sha", type=str, default=v6.COLD_CF_V2_SHA)
    ap.add_argument("--cold-elsa-path", type=Path, default=None)
    ap.add_argument("--cold-elsa-sha", type=str, default=v6.COLD_ELSA_SHA)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    ap.add_argument("--micro", type=int, default=16)
    ap.add_argument("--score-batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--backbone-lr-ratio", type=float, default=DEFAULT_BACKBONE_RATIO)
    ap.add_argument("--ema-decay", type=float, default=DEFAULT_EMA_DECAY)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--watch-frac", type=float, default=DEFAULT_WATCH_FRAC)
    ap.add_argument("--loss-mode", choices=("listwise_lambda", "listwise_only"), default="listwise_lambda")
    ap.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ex01", action="store_true")
    ap.add_argument("--use-cold-mask", action="store_true")
    ap.add_argument("--fixture", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    if args.smoke:
        run_smoke_test(args)
        return
    require(args.checkpoint is not None and args.checkpoint.is_file(), "--checkpoint is required")
    require(args.inputs is not None and args.inputs.is_dir(), "--inputs is required")
    require(args.out is not None, "--out is required")
    v6.configure_cpu_limits(args.threads)
    device = v6.resolve_device(args.device)
    res = run_v6_valft(args, device)
    print(json.dumps({"status": "COMPLETE", **res}, indent=2), flush=True)


if __name__ == "__main__":
    main()
