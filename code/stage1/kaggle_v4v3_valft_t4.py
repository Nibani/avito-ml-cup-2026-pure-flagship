"""T4-FP16-safe Val-FT v1 trainer for pinned own-dev V4-v3 EMA (100% pure own-dev)."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import fields
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

FOLD_SHA = "2d0bba8eb89d6b18dbb46797f6b63bb778bcc5d29f46b012cda989a11cf11c26"
FOLDS = (0, 1, 2, 3, 4)
DEFAULT_SEEDS = (51512, 51513)
LR, RATIO, EMA, BATCH, EPOCHS, WATCH = 5e-5, 0.3, 0.995, 64, 2, 0.15
SPLITS = ("val", "test")
BLOCKED = {"c_y", "c_pl", "c_kd", "c_pos", "c_w2h_teacher", "is_w2h"}
CANON = {
    "val": (1_389_971, "58b9e6c570b384c4396c9c5ba4dec5f7e878ddce3b01e84980c60f199bf5ed21"),
    "test": (2_904_806, "2b53b31ac75183d65f5020626f6edbd0fe17506b20d6c8a20bdf3e20fe966ff1"),
}
V4V3_CKPT_SHA = "0255c247e3f12448464fad4bdebac1cf7765cc35236a3bd1d9a592c5509cdfd8"
BRIDGE_SHA = "a8345755077f2319e342525977b86745f868f6007565227fc2b5374005307e4a"


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def json_file(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def key_hash(feed_id: np.ndarray, item_id: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(feed_id, dtype="<i4").tobytes())
    h.update(np.ascontiguousarray(item_id, dtype="<i4").tobytes())
    return h.hexdigest()


class ZeroLabels:
    """Shape-compatible zero target slice proxy ensuring raw labels never enter batch staging."""

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.start or 0, key.stop or 0, key.step or 1
            n = max(0, (stop - start + (step - 1 if step > 0 else step + 1)) // step)
            return np.zeros(n, dtype=np.int8)
        arr = np.asarray(key)
        return np.zeros(arr.shape, dtype=np.int8)


def t4_dense_sdpa(q, k, v, q_meta, k_meta, *, dropout_p: float = 0.0):
    """Turing (sm_75) & FP32-safe masked SDPA preserving exact candidate/history semantics."""
    b, lq, heads, _ = q.shape
    key_len = k_meta.offsets.diff()
    query_len = q_meta.offsets.diff()
    keys = torch.arange(k.shape[1], device=k.device)[None, :] < key_len[:, None]
    queries = torch.arange(lq, device=q.device)[None, :] < query_len[:, None]
    # Guard against hypothetical empty-key row (never happens with prepended user_tok, but avoids NaN softmax).
    empty_keys = key_len == 0
    if bool(empty_keys.any()):
        keys = keys.clone()
        keys[empty_keys, 0] = True
    x = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=keys[:, None, None, :].expand(b, heads, lq, k.shape[1]),
        dropout_p=dropout_p,
        is_causal=False,
    )
    out = x.transpose(1, 2).masked_fill(~queries[:, :, None, None], 0.0)
    if bool(empty_keys.any()):
        out = out.masked_fill(empty_keys[:, None, None, None], 0.0)
    return out


def make_fp32_safe_attach_online_cf(v4_mod):
    """Wrap v4.attach_online_cf so Cold-CF v2 MLP runs in FP32 on Turing T4 (no BF16)."""

    def attach_online_cf_safe(cf, raw_cf_cpu, staged, table):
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
            use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                pred_raw = bridge(torch.cat(embs, dim=0), torch.cat(cats, dim=0), torch.cat(nums, dim=0))
            finite = torch.isfinite(pred_raw).all(dim=1)
            pred = torch.where(finite[:, None], pred_raw.float(), torch.zeros_like(pred_raw, dtype=torch.float32))
            norms = torch.linalg.vector_norm(pred, dim=1, keepdim=True)
            ok = finite & (norms[:, 0] > 1e-8)
            pred = F.normalize(pred, dim=1, eps=1e-8)
            cur = 0
            for name, idx_t, cnt in columns:
                sl = slice(cur, cur + cnt)
                staged[f"{name}_cf"].reshape(-1, v4_mod.CF_DIM).index_copy_(0, idx_t, pred[sl])
                staged[f"{name}_cf_mask"].reshape(-1).index_copy_(0, idx_t, ok[sl])
                staged[f"{name}_cf_bridge_mask"].reshape(-1).index_copy_(0, idx_t, ok[sl])
                cur += cnt

    return attach_online_cf_safe


def clicks_objective(logits: torch.Tensor, clicks: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Exact Val-FT v1 FP32 click objective: 0.5 * ListNet + 0.5 * LambdaNDCG."""
    scores = logits.float().masked_fill(~mask, -torch.inf)
    mass = clicks.float().masked_fill(~mask, 0.0)
    count = mass.sum(1, keepdim=True)
    logp = scores.log_softmax(1).masked_fill(~mask, 0.0)
    listnet = -(logp * mass / count.clamp_min(1.0)).sum(1)

    ranks = scores.detach().argsort(dim=1, descending=True, stable=True).argsort(dim=1)
    discounts = 1.0 / torch.log2(ranks.float() + 2.0)
    ideal = (1.0 / torch.log2(torch.arange(scores.shape[1], device=scores.device).float() + 2.0)).cumsum(0)
    idcg = ideal[(count.squeeze(1).long() - 1).clamp_min(0)]
    pairs = (mass > 0)[:, :, None] & (mass == 0)[:, None, :] & mask[:, None, :]
    weighting = (discounts[:, :, None] - discounts[:, None, :]).abs() / idcg[:, None, None]
    weighting = weighting.masked_fill(~pairs, 0.0)
    finite = scores.masked_fill(~mask, 0.0)
    terms = F.softplus(finite[:, None, :] - finite[:, :, None]) * weighting
    lambdas = terms.sum((1, 2)) / weighting.sum((1, 2)).clamp_min(1e-8)
    return (0.5 * (listnet + lambdas)).mean()


def row_indices(offsets: np.ndarray, ids: np.ndarray) -> np.ndarray:
    lengths = np.diff(offsets)[ids]
    first = np.r_[0, np.cumsum(lengths[:-1])]
    return np.repeat(offsets[ids] - first, lengths) + np.arange(int(lengths.sum()))


def padded_values(values: np.ndarray, offsets: np.ndarray, ids: np.ndarray, shape, device: torch.device) -> torch.Tensor:
    out = np.zeros(shape, np.float32)
    for row, i in enumerate(ids):
        value = values[offsets[i]:offsets[i + 1]]
        out[row, :len(value)] = value
    return torch.as_tensor(out, device=device)


def train_batches(view: dict, ids: np.ndarray, size: int, rng: np.random.Generator) -> list[np.ndarray]:
    lengths = np.diff(view["c_off"])
    histories = np.minimum(np.diff(view["h_off"]), 256)
    shuffled = rng.permutation(ids)
    batches = []
    for i in range(0, len(shuffled), 8 * size):
        block = shuffled[i:i + 8 * size]
        block = block[np.lexsort((lengths[block], histories[block] // 32))]
        batches.extend(block[j:j + size] for j in range(0, len(block), size))
    return [batches[i] for i in rng.permutation(len(batches))]


def grouped_watch(pool: np.ndarray, users: np.ndarray, fraction: float, rng: np.random.Generator):
    population = np.unique(users[pool])
    require(len(population) >= 2, "watch split requires at least two fit users")
    count = min(len(population) - 1, max(1, round(fraction * len(population))))
    chosen = rng.choice(population, size=count, replace=False)
    watch = np.isin(users[pool], chosen)
    return pool[~watch], pool[watch]


def scope_digest(users: np.ndarray) -> str:
    return hashlib.sha256(np.unique(users).astype("<i8", copy=False).tobytes()).hexdigest()


def watch_score(native: np.ndarray, entry: dict) -> float:
    from s6_clean_data import compute_ndcg_per_feed

    rows = entry["order"][np.isfinite(native[entry["order"]])]
    feed = entry["feed"][rows]
    left = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
    y = entry["view"]["c_y"][rows]
    ndcg = compute_ndcg_per_feed(native[rows], y, left, np.diff(np.r_[left, len(rows)]))
    require(bool(np.isfinite(ndcg).any()), "watch selection requires held watch clicks")
    return float(np.nanmean(ndcg))


def case_metrics(layouts: dict, folds: np.ndarray, baseline: np.ndarray, adapted: np.ndarray) -> dict:
    from s6_clean_data import compute_ndcg_per_feed

    v, t = layouts["val"], layouts["test"]
    before, after = (compute_ndcg_per_feed(x, v.y, v.left, v.length) for x in (baseline, adapted))
    a = v.latest & (v.user > 0) & ~np.isin(v.user, t.user) & np.isfinite(before) & np.isfinite(after)
    b = a & (folds < 2)
    day = (v.ts - v.ts.min()) // 86400
    result = {}
    for key, use in (("A_disjoint", a), ("Oracle_B", b), ("Day2_B", b & (day == 2))):
        base = float(before[use].mean()) if use.any() else None
        new = float(after[use].mean()) if use.any() else None
        result[key] = dict(feeds=int(use.sum()), pretrained=base, valft=new, delta=(new - base if base is not None else None))
    return result


def excluded_scopes(ex01: bool):
    return ((0, 1),) if ex01 else tuple((fold,) for fold in FOLDS)


def scope_indices(folds, users, excluded):
    held = [i for i, f in enumerate(folds) if int(f) in excluded]
    fit = [i for i, f in enumerate(folds) if int(f) not in excluded]
    require(len(folds) == len(users) and bool(held) and bool(fit), "incomplete outer split")
    require(not set(users[i] for i in held).intersection(users[i] for i in fit), "held user overlap")
    return fit, held


def sealed_targets(y: np.ndarray, offsets: np.ndarray, admitted: np.ndarray) -> np.ndarray:
    rows = row_indices(offsets, admitted)
    allowed = np.zeros_like(y)
    allowed[rows] = y[rows]
    return allowed


def normalize_test_logits(score: np.ndarray, left: np.ndarray, length: np.ndarray) -> np.ndarray:
    score = np.asarray(score, dtype=np.float64)
    centered = score - np.repeat(np.add.reduceat(score, left) / length, length)
    sd = np.sqrt(np.add.reduceat(centered ** 2, left) / length)
    return centered / np.repeat(np.maximum(sd, 1e-7), length)


def snapshot_rng(device: torch.device):
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    return cpu_state, cuda_state


def restore_rng(state, device: torch.device) -> None:
    cpu_state, cuda_state = state
    torch.set_rng_state(cpu_state)
    if device.type == "cuda" and cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state, device)


class V4Click(nn.Module):
    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base

    def forward(self, batch, table):
        return self.base(batch, table, include_pos_bias=False, return_gen=False)["click"]


def model_groups(model: V4Click):
    high, low = [], []
    for name, param in model.base.named_parameters():
        active = not name.startswith(("pos_head.", "aux_pos_head."))
        param.requires_grad_(active)
        if active:
            hot = name.startswith(("score_heads.", "phys_dense_proj.", "phys_ple.", "phys_gate"))
            (high if hot else low).append(param)
    require(bool(high) and bool(low), "incorrect V4 fine-tune partition")
    return [
        dict(params=high, lr=LR, name="head_phys"),
        dict(params=low, lr=LR * RATIO, name="backbone"),
    ]


def frozen_positions(model: V4Click, stack: ExitStack) -> None:
    def reject(*_):
        raise RuntimeError("legacy position head was called during Val-FT relevance forward")

    for name in ("pos_head", "aux_pos_head"):
        layer = getattr(model.base, name, None)
        if layer is not None:
            stack.callback(layer.register_forward_pre_hook(reject).remove)


def mod_autocast(device: torch.device, precision: str):
    if precision == "fp16":
        return torch.autocast(device.type, dtype=torch.float16, enabled=True)
    if precision == "bf16":
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=True)
    return torch.autocast(device.type, enabled=False)


def make_entry(view: dict, table):
    f = np.repeat(view["feed_id"], np.diff(view["c_off"]))
    i = view["item_id"]
    return dict(view=view, table=table, feed=f, item=i, order=np.lexsort((i, f)))


def open_pack2_eval(inputs: Path, split: str) -> dict:
    refs = list(inputs.rglob(f"{split}__c_off.npy"))
    require(len(refs) == 1, f"{split}: expected 1 Pack2 VT view under {inputs}, found {len(refs)}")
    parent = refs[0].parent
    files = {f.stem.split("__", 1)[1]: f for f in parent.glob(f"{split}__*.npy")}
    return {k: np.load(p, mmap_mode="r", allow_pickle=False) for k, p in files.items() if k not in BLOCKED}


def find_cf_dir(inputs: Path, cf_dir: Path | None) -> Path:
    if cf_dir is not None:
        return cf_dir
    refs = list(inputs.rglob("cf_idx_val_pack.npy"))
    require(len(refs) == 1, f"expected 1 avito-cf mount under {inputs}, found {len(refs)}")
    return refs[0].parent


@contextmanager
def data_context(a, device: torch.device):
    import v4_stage1b_w2h_pal as v4
    from warm_w2h_contracts import parent_receipt

    parent = read_json(a.forecast_manifest)
    parent_receipt(parent, "v4v3", V4V3_CKPT_SHA)
    require(sha(a.checkpoint) == V4V3_CKPT_SHA, "V4 checkpoint SHA mismatch")

    # Apply Turing T4 (sm < 8) / non-BF16 patches cleanly before any forward/staging!
    if device.type == "cuda" and (torch.cuda.get_device_capability(device)[0] < 8 or not torch.cuda.is_bf16_supported()):
        v4.flash_sdpa_jagged_or_dense = t4_dense_sdpa
        v4.attach_online_cf = make_fp32_safe_attach_online_cf(v4)
        print("V4V3_T4_PATCH_APPLIED sdpa=t4_dense_sdpa cold_cf_bridge=fp32", flush=True)

    with ExitStack() as stack:
        doc = torch.load(a.checkpoint, map_location="cpu", mmap=True, weights_only=False)
        require(
            doc["schema"] == "v4_mono_v1"
            and parent["arm"] == "v4_mono_custom"
            and str(doc["arm"]).lower() in ("custom", "v4_mono_custom"),
            "V4 checkpoint arm changed",
        )
        allowed = {f.name for f in fields(v4.V4ModelConfig)}
        cfg = v4.V4ModelConfig(**{k: v for k, v in doc["config"].items() if k in allowed})
        require(cfg.d_model == 512 and cfg.hl == 256 and cfg.use_physics and cfg.use_cf, "V4 arch differs from parent")
        ple = v4.PLESpec.from_dict(doc["phys_ple"]) if doc.get("phys_ple") else None
        model = v4.V4MonoTransformer(
            cfg,
            phys_ple_edges=torch.from_numpy(ple.edges) if ple else None,
            phys_ple_cols=ple.col_indices if ple else None,
        )
        state, kind = v4.extract_model_state_from_ckpt(doc)
        require(kind == "ema", "V4 checkpoint has no EMA state")
        model.load_state_dict(state, strict=True)
        model = model.to(device)
        norm = (doc["xmu"], doc["xsd"], v4.RobustScaler.from_dict(doc["phys_scaler"]))
        require(
            np.shape(norm[0]) == np.shape(norm[1]) == (32,)
            and bool(np.all(np.isfinite(norm[0])))
            and bool(np.all(np.isfinite(norm[1])))
            and bool(np.all(norm[1] > 0)),
            "invalid V4 scaler",
        )
        columns = tuple(doc["phys_columns"])
        del doc, state
        gc.collect()

        raw = v4.find_raw_root(a.inputs)
        views, phys, rows, pins = {}, {}, {}, {}
        for split in SPLITS:
            view = open_pack2_eval(a.inputs, split)
            table = view.pop("tab")
            views[split] = make_entry(view, table)
            path = a.phys_dir / f"v4_{split}_physics.npz"
            panel = v4.load_physics_npz(path)
            require(tuple(panel["columns"]) == columns and len(columns) == 24, f"{split}: V4 Phys24 cols changed")
            phys[split] = panel["X"]
            rows[split] = v4.align_physics_to_pack2_view(panel, view, require_full_coverage=True)
            require(bool((rows[split] >= 0).all()), f"{split}: V4 Phys24 missing candidate")
            pins[split] = sha(path)
            for values in (*view.values(), table):
                if isinstance(values, np.memmap):
                    stack.callback(v4.close_memmap_safe, values)
        cf_dir = find_cf_dir(a.inputs, a.cf_dir)
        cf = v4.CFStore(cf_dir, None, len(views["val"]["table"]), len(views["test"]["table"]))
        stack.callback(cf.close)
        bridge = a.cold_cf_bridge
        if bridge is None:
            found = list(a.inputs.rglob("cold_cf_v2_model.pt"))
            require(len(found) == 1, f"expected 1 cold_cf_v2_model.pt under {a.inputs}")
            bridge = found[0]
        require(parent["binding"]["cold_cf_bridge_sha256"] == BRIDGE_SHA and sha(bridge) == BRIDGE_SHA, "Cold-CF bridge SHA mismatch")
        cf.bind_bridge(bridge, BRIDGE_SHA, device)
        yield SimpleNamespace(model=model, cfg=cfg, raw=raw, views=views, phys=phys, rows=rows, pins=pins, norm=norm, cf=cf, v4=v4)


def bind_layout(src, layouts: dict):
    for split, entry in src.views.items():
        layout = layouts[split]
        order = entry["order"]
        require(
            all(np.array_equal(entry[k][order], arr) for k, arr in zip(("feed", "item"), layout.keys, strict=True)),
            f"{split}: raw and native canonical keys differ",
        )
        entry["clean_view"] = {**{k: v for k, v in entry["view"].items() if k not in BLOCKED}, "c_y": ZeroLabels()}
        require((len(order), key_hash(*layout.keys)) == CANON[split], f"{split}: canonical SHA changed")
    val = src.views["val"]
    mapped = np.searchsorted(layouts["val"].feed[layouts["val"].left], val["view"]["feed_id"])
    require(np.array_equal(layouts["val"].feed[layouts["val"].left[mapped]], val["view"]["feed_id"]), "Val feed lookup failed")
    y = np.empty(len(val["feed"]), dtype=np.int8)
    y[val["order"]] = layouts["val"].y
    return mapped, y


def native_batch(src, split: str, ids: np.ndarray, device: torch.device):
    entry, raw_phys = src.views[split], src.phys[split]
    clean = entry["clean_view"]
    buf, compact, cf = src.v4.stage_vt_batch_cpu(
        clean,
        ids,
        entry["table"],
        *src.norm[:2],
        raw_phys,
        src.rows[split],
        src.norm[2],
        src.cf,
        split,
        hl=256,
        pin=device.type == "cuda",
    )
    batch, table = src.v4.move_staged_to_device(buf, compact, cf, src.cf, device)
    require(not (BLOCKED & batch.keys()), "supervised input reached the ranker")
    return batch, table


@torch.inference_mode()
def probe(model: V4Click, src, device: torch.device, *, stage=native_batch) -> dict:
    model.eval()
    result = {}
    with ExitStack() as stack:
        if getattr(src, "v4", None) is not None:
            stack.enter_context(patch.object(src.v4, "flash_sdpa_jagged_or_dense", t4_dense_sdpa))
        for split in SPLITS:
            count = len(src.views[split]["view"]["feed_id"])
            batch, table = stage(src, split, np.arange(min(3, count)), device)
            mask = batch["c_mask"]
            true_pos = torch.arange(mask.shape[1], device=device).expand_as(mask)
            changed = true_pos.flip(-1) + 71
            old = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision("highest")
            try:
                with torch.autocast(device.type, enabled=False):
                    base = model(batch, table)[mask]
                    alt = model({**batch, "c_pos": true_pos}, table)[mask]
                    other = model({**batch, "c_pos": changed}, table)[mask]
            finally:
                torch.set_float32_matmul_precision(old)
            diff = max(float((base - alt).abs().max()), float((base - other).abs().max()))
            require(
                base.dtype == alt.dtype == other.dtype == torch.float32
                and bool(torch.isfinite(base).all())
                and diff <= 1e-3,
                f"{split}: FP32 position probe failed: {diff}",
            )
            result[split] = diff
    return result


@torch.inference_mode()
def predict(model: V4Click, src, split: str, ids: np.ndarray, a, device: torch.device, stage=native_batch) -> np.ndarray:
    model.eval()
    view = src.views[split]["view"]
    off = view["c_off"]
    lengths = np.diff(off)
    ids = ids[np.lexsort((lengths[ids], np.diff(view["h_off"])[ids] // 32))]
    result = np.full(int(off[-1]), np.nan, np.float32)
    for start in range(0, len(ids), a.score_batch):
        part = ids[start:start + a.score_batch]
        batch, table = stage(src, split, part, device)
        with mod_autocast(device, a.precision):
            logits = model(batch, table)
        scores = logits[batch["c_mask"]].float().cpu().numpy()
        require(bool(np.isfinite(scores).all()), f"{split}: nonfinite held forecast")
        result[row_indices(off, part)] = scores
    require(int(np.isfinite(result).sum()) == int(lengths[ids].sum()), f"{split}: incomplete native forecast")
    return result


def head_max_abs_delta(parent: V4Click, adapted: V4Click) -> float:
    deltas = []
    for (n0, p0), (n1, p1) in zip(parent.base.named_parameters(), adapted.base.named_parameters(), strict=True):
        require(n0 == n1, "parameter alignment mismatch")
        if n0.startswith("score_heads."):
            deltas.append(float((p1.detach() - p0.detach()).abs().max()))
    return max(deltas) if deltas else 0.0


def fit(
    parent: V4Click,
    src,
    fit_ids: np.ndarray,
    watch_ids: np.ndarray | None,
    targets: np.ndarray,
    seed: int,
    epochs: int,
    a,
    device: torch.device,
    *,
    stage=native_batch,
    group_fn=model_groups,
    check_head_delta: bool = True,
):
    require(len(fit_ids) > 0, "empty fit population")
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = deepcopy(parent)
    groups = group_fn(model)
    params = [p for g in groups for p in g["params"]]
    use_fp16 = a.precision == "fp16" and device.type == "cuda"
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01, fused=(device.type == "cuda" and not use_fp16))
    steps = math.ceil(len(fit_ids) / BATCH) * epochs
    warm = min(max(1, math.ceil(0.05 * steps)), max(1, steps - 1))

    def cosine(step: int) -> float:
        phase = min(1.0, max(0.0, (step - warm) / max(1, steps - warm)))
        return min(1.0, (step + 1) / max(1, warm)) * 0.5 * (1.0 + math.cos(math.pi * phase))

    lr = torch.optim.lr_scheduler.LambdaLR(optimizer, cosine)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0, growth_interval=200, enabled=use_fp16)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(EMA), use_buffers=True)
    ema.update_parameters(model)

    entry = src.views["val"]
    view = entry["view"]
    watch_entry = {**entry, "view": {**view, "c_y": targets}}
    rng = np.random.default_rng(seed)
    updates, best_norm, fp16_retries, losses, watch = 0, 0.0, 0, [], []

    with ExitStack() as stack:
        frozen_positions(model, stack)
        frozen_positions(ema.module, stack)
        for epoch in range(epochs):
            model.train()
            for ids in train_batches(view, fit_ids, BATCH, rng):
                scaling = scaler.is_enabled()
                rng_before = snapshot_rng(device) if scaling else None
                losses_before = len(losses)
                for attempt in range(8 if scaling else 1):
                    if attempt:
                        restore_rng(rng_before, device)
                        del losses[losses_before:]
                    optimizer.zero_grad(set_to_none=True)
                    for start in range(0, len(ids), a.micro):
                        part = ids[start:start + a.micro]
                        batch, table = stage(src, "val", part, device)
                        mask = batch["c_mask"]
                        clicks = padded_values(targets, view["c_off"], part, mask.shape, device)
                        with mod_autocast(device, a.precision):
                            logits = model(batch, table)
                        with torch.autocast(device.type, enabled=False):
                            loss = clicks_objective(logits.float(), clicks, mask)
                        val_loss = float(loss.detach())
                        require(math.isfinite(val_loss), f"nonfinite ValFT click loss: {val_loss}")
                        losses.append(val_loss)
                        scaler.scale(loss * (len(part) / len(ids))).backward()
                    scaler.unscale_(optimizer)
                    grad = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=not scaling))
                    if math.isfinite(grad):
                        scaler.step(optimizer)
                        scaler.update()
                        break
                    scaler.update(new_scale=max(1.0, scaler.get_scale() * 0.5))
                    fp16_retries += 1
                else:
                    raise FloatingPointError("V4 ValFT FP16 still overflowed after 8 retries on a logical batch")
                best_norm = max(best_norm, grad)
                lr.step()
                ema.update_parameters(model)
                updates += 1
            if watch_ids is not None:
                scores = predict(ema.module, src, "val", watch_ids, a, device, stage)
                watch.append(watch_score(scores, watch_entry))
                print(
                    f"V4V3_VALFT_WATCH seed={seed} epoch={epoch + 1} ndcg={watch[-1]:.6f} fp16_retries={fp16_retries}",
                    flush=True,
                )

    delta_head = head_max_abs_delta(parent, ema.module) if check_head_delta else 1.0
    require(
        updates == steps and best_norm > 0.0 and delta_head > 0.0 and (steps == 1 or max(lr.get_last_lr()) == 0.0),
        f"Val-FT training census, grad, delta or cooldown failed: updates={updates}/{steps} norm={best_norm} delta={delta_head}",
    )
    return ema.module, dict(
        epochs=epochs,
        updates=updates,
        watch_ndcg=watch,
        min_loss=min(losses),
        max_loss=max(losses),
        max_grad_before_clip=best_norm,
        ema_head_max_abs_delta=delta_head,
        fp16_retries=fp16_retries,
    )


def run_scope(parent: V4Click, src, folds, users, targets, seed: int, excluded, a, device: torch.device):
    start = monotonic()
    admitted, held = (np.asarray(x) for x in scope_indices(folds, users, excluded))
    view = src.views["val"]["view"]
    offsets = view["c_off"]
    limited = sealed_targets(targets, offsets, admitted)
    count = np.add.reduceat(limited, offsets[:-1])[admitted]
    fit_ids = admitted[(count > 0) & (count < np.diff(offsets)[admitted])]
    scope_seed = seed + sum(1 << x for x in excluded)
    tune, watch = grouped_watch(fit_ids, users, WATCH, np.random.default_rng(scope_seed))
    require(not np.intersect1d(users[tune], users[watch]).size, "inner-watch user leakage")
    print(f"V4V3_VALFT_SCOPE_START seed={seed} excluded={list(excluded)} fit={len(fit_ids)} held={len(held)}", flush=True)
    trial_model, trial = fit(parent, src, tune, watch, limited, scope_seed, EPOCHS, a, device)
    del trial_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    chosen = 1 + int(np.argmax(trial["watch_ndcg"]))
    fitted, report = fit(parent, src, fit_ids, None, limited, scope_seed, chosen, a, device)
    with ExitStack() as stack:
        frozen_positions(fitted, stack)
        position = probe(fitted, src, device)
        v = predict(fitted, src, "val", held, a, device, native_batch)
        t_ids = np.arange(len(src.views["test"]["view"]["feed_id"]))
        t = predict(fitted, src, "test", t_ids, a, device, native_batch)
    del fitted
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elapsed = round(monotonic() - start, 2)
    print(
        f"V4V3_VALFT_SCOPE_PASS seed={seed} excluded={list(excluded)} best_epoch={chosen} "
        f"fp16_retries={trial['fp16_retries'] + report['fp16_retries']} sec={elapsed}",
        flush=True,
    )
    receipt = dict(
        seed=seed,
        excluded=list(excluded),
        fit_folds=[f for f in FOLDS if f not in excluded],
        fit_feeds=len(fit_ids),
        held_feeds=len(held),
        held_rows=int(np.isfinite(v).sum()),
        fit_users_sha256=scope_digest(users[fit_ids]),
        held_users_sha256=scope_digest(users[held]),
        watch_users_sha256=scope_digest(users[watch]),
        disjoint_users=True,
        position_probe_fp32=position,
        trial=trial,
        refit=report,
        test_labels_read=False,
        seconds=elapsed,
    )
    return v, t, receipt


def score_file(path: Path, keys, values: np.ndarray) -> dict:
    f, i = (np.asarray(k, dtype=np.int32) for k in keys)
    x = np.asarray(values, dtype=np.float32)
    require(
        f.shape == i.shape == x.shape
        and f.ndim == 1
        and len(f) > 0
        and bool(np.isfinite(x).all())
        and not bool(np.any((f[1:] < f[:-1]) | ((f[1:] == f[:-1]) & (i[1:] <= i[:-1])))),
        "forecast rows are incomplete or not in canonical order",
    )
    digest = key_hash(f, i)
    np.savez(path, feed_id=f, item_id=i, scores=x, keys_sha256=digest)
    return dict(file=path.name, rows=len(x), sha256=sha(path), keys_sha256=digest)


def collect(a, src, layouts: dict, canonical_folds: np.ndarray, mapped: np.ndarray, y: np.ndarray, out: Path, device: torch.device):
    validation, test = layouts["val"], layouts["test"]
    folds, users = canonical_folds[mapped], validation.user[mapped]
    native = src.views["val"]
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    require(len(seeds) >= 1 and len(set(seeds)) == len(seeds), f"invalid --seeds {a.seeds}")

    torch.manual_seed(seeds[0])
    model = V4Click(src.model).to(device)
    with ExitStack() as stack:
        frozen_positions(model, stack)
        baseline_probe = probe(model, src, device)
        base_ids = np.arange(len(native["view"]["feed_id"]))
        baseline = predict(model, src, "val", base_ids, a, device, native_batch)[native["order"]]

    v_sum = np.zeros(len(y), np.float64)
    t_sum = np.zeros(len(test.feed), np.float64)
    count = np.zeros(len(y), np.int8)
    scopes = excluded_scopes(a.ex01)
    receipts = []
    per_fold_test = []
    per_fold_tags = []

    for seed in seeds:
        for excluded in scopes:
            v, t, note = run_scope(model, src, folds, users, y, seed, excluded, a, device)
            valid = np.isfinite(v)
            expect = np.repeat(np.isin(folds, excluded), np.diff(native["view"]["c_off"]))
            require(np.array_equal(valid, expect) and bool(np.isfinite(t).all()), "fold output disagrees with sealed split")
            v_sum[valid] += v[valid]
            count[valid] += 1
            t_canon = t[src.views["test"]["order"]].astype(np.float32, copy=False)
            if a.save_per_fold_test:
                per_fold_test.append(t_canon)
                per_fold_tags.append(f"s{seed}_ex{''.join(map(str, excluded))}")
            t_sum += normalize_test_logits(t_canon, test.left, test.length)
            receipts.append(note)

    expected = len(seeds) * (np.isin(folds, (0, 1)) if a.ex01 else np.ones(len(folds), bool))
    require(np.array_equal(count, np.repeat(expected, np.diff(native["view"]["c_off"]))), "missing or multiply covered OOF row")
    n_models = len(seeds) * len(scopes)
    require(len(receipts) == n_models, "Test ensemble census differs")
    selected = count[native["order"]] > 0
    output = np.full(len(y), np.nan, np.float32)
    output[selected] = v_sum[native["order"][selected]] / len(seeds)
    suffix = "_ex01" if a.ex01 else ""
    preds = {
        "val": score_file(out / f"val_scores{suffix}.npz", tuple(x[selected] for x in validation.keys), output[selected]),
        "test": score_file(out / f"test_scores{suffix}.npz", test.keys, t_sum / n_models),
    }
    require(
        (preds["test"]["rows"], preds["test"]["keys_sha256"]) == CANON["test"]
        and (a.ex01 or (preds["val"]["rows"], preds["val"]["keys_sha256"]) == CANON["val"]),
        "export key SHA differs from canonical",
    )

    per_fold_receipt = None
    if a.save_per_fold_test:
        pf_path = out / f"test_scores_folds_f32{suffix}.npz"
        mat = np.stack(per_fold_test, axis=0).astype(np.float32, copy=False)
        f_arr, i_arr = (np.asarray(k, dtype=np.int32) for k in test.keys)
        np.savez(
            pf_path,
            feed_id=f_arr,
            item_id=i_arr,
            keys_sha256=preds["test"]["keys_sha256"],
            tags=np.asarray(per_fold_tags),
            fold_scores=mat,
        )
        per_fold_receipt = dict(
            file=pf_path.name,
            shape=list(mat.shape),
            tags=per_fold_tags,
            sha256=sha(pf_path),
            keys_sha256=preds["test"]["keys_sha256"],
        )

    result = dict(
        status="COMPLETE",
        stage="val_ex01" if a.ex01 else "val_oof",
        arm="v4v3",
        model_size="d512",
        slot_policy="slot1_clean",
        fixture=False,
        external_teacher=False,
        external_pack_fraction=0.0,
        val_labels_read=True,
        test_labels_read=False,
        valft_input=True,
        training_complete=True,
        training_updates_on_val=sum(r[p]["updates"] for r in receipts for p in ("trial", "refit")),
        fold_sha256=FOLD_SHA,
        checkpoint_sha256=V4V3_CKPT_SHA,
        excluded_folds=[0, 1] if a.ex01 else [],
        fit_folds=[2, 3, 4] if a.ex01 else list(FOLDS),
        val_label_folds=[2, 3, 4] if a.ex01 else list(FOLDS),
        scope="ex01" if a.ex01 else "five_fold_user_oof",
        seeds=seeds,
        test_models=n_models,
        test_aggregation="mean_per_model_feed_z_click_logits",
        strict_user_oof=True,
        predictions=preds,
        per_fold_test_logits=per_fold_receipt,
        outer_folds=receipts,
        baseline_position_probe_fp32=baseline_probe,
        phys_vt_sha256=src.pins,
        valft_head="click",
        score_variant="click_only",
        gen_weight=0.0,
        lr=LR,
        backbone_lr_ratio=RATIO,
        ema=EMA,
        batch_size=BATCH,
        micro=a.micro,
        amp=a.precision,
        code_sha256=sha(Path(__file__)),
        parent_manifest_sha256=sha(a.forecast_manifest),
    )
    json_file(out / "forecast_manifest.json", result)
    metrics = case_metrics(layouts, canonical_folds, baseline, output)
    json_file(
        out / "valft_report.json",
        dict(status="COMPLETE", metrics=metrics, scopes=receipts, forecast_manifest_sha256=sha(out / "forecast_manifest.json")),
    )
    return dict(models=n_models, metrics=metrics, predictions=preds, position_probe_fp32=baseline_probe)


def run(a) -> None:
    from s18_final_blender import official_folds, read_layout

    require(a.device == "cuda" or a.precision == "fp32", "use --precision fp32 for CPU")
    torch.set_num_threads(a.threads)
    device = torch.device("cuda" if a.device == "cuda" else "cpu")
    if a.precision == "bf16":
        require(torch.cuda.is_bf16_supported(), "CUDA device does not support BF16; use --precision fp16")
    require(a.checkpoint.is_file() and a.forecast_manifest.is_file(), "missing staged checkpoint or lineage manifest")
    dest = a.out.resolve()
    require(a.preflight or not dest.exists(), f"output dir already exists: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".v4v3_valft_", dir=dest.parent) as tmp, ExitStack() as stack:
        root = Path(tmp)
        src = stack.enter_context(data_context(a, device))
        layouts = {s: read_layout(src.raw, s) for s in SPLITS}
        fold = official_folds(layouts["val"])
        mapped, y = bind_layout(src, layouts)
        if a.preflight:
            model = V4Click(src.model).to(device)
            frozen_positions(model, stack)
            report = dict(position_probe_fp32=probe(model, src, device), fold_sha256=FOLD_SHA, keys=["val", "test"])
            print("V4V3_VALFT_PREFLIGHT_PASS " + json.dumps(report), flush=True)
            return
        pending = root / "pending"
        pending.mkdir()
        result = collect(a, src, layouts, fold, mapped, y, pending, device)
        pending.rename(dest)
    print("V4V3_VALFT_COMPLETE " + json.dumps(dict(out=str(dest), **result), allow_nan=False), flush=True)


def smoke() -> None:
    folds = [0, 1, 2, 0, 3, 4, 4]
    users = [101, 102, 103, 101, 104, 0, 0]
    targets = [0, 1, 1, 0, 1, 0, 1]
    for ex in (False, True):
        hits = [0] * len(folds)
        for seed in DEFAULT_SEEDS:
            for excluded in excluded_scopes(ex):
                fit_i, held_i = scope_indices(folds, users, excluded)
                controlled = [1 - v if i in held_i else v for i, v in enumerate(targets)]
                assert [targets[i] for i in fit_i] == [controlled[i] for i in fit_i]
                for i in held_i:
                    hits[i] += 1
        assert hits == [2 if not ex or fold in (0, 1) else 0 for fold in folds]
    # Scale invariance of per-fold feed_z test aggregation
    sample = np.asarray([1.0, 2.0, 4.0, 8.0, 9.0])
    left, length = np.array([0, 3]), np.array([3, 2])
    assert np.allclose(
        normalize_test_logits(sample, left, length),
        normalize_test_logits(sample * np.repeat([2.0, 0.5], length) + np.repeat([20.0, -3.0], length), left, length),
    )
    print("V4V3_VALFT_SMOKE_PASS", json.dumps(dict(fold_sha256=FOLD_SHA, ckpt_sha=V4V3_CKPT_SHA[:12])), flush=True)


def numeric_smoke(threads: int) -> None:
    """Test tiny real V4MonoTransformer + t4_dense_sdpa + pos guard + FP32 probe + held-target flip on CPU."""
    import v4_stage1b_w2h_pal as v4

    torch.set_num_threads(threads)
    torch.manual_seed(51512)
    device = torch.device("cpu")

    # Test t4_dense_sdpa directly including empty-key edge case & exact match vs non-empty masked attention
    q = torch.randn(2, 4, 2, 8)
    k = torch.randn(2, 3, 2, 8)
    val = torch.randn(2, 3, 2, 8)
    qm = SimpleNamespace(offsets=torch.tensor([0, 4, 6]))
    km = SimpleNamespace(offsets=torch.tensor([0, 3, 3]))  # 2nd row has key_len == 0!
    out_sdpa = t4_dense_sdpa(q, k, val, qm, km)
    require(bool(torch.isfinite(out_sdpa).all()) and float(out_sdpa[1].abs().max()) == 0.0, "t4_dense_sdpa empty-key guard failed")

    # Build tiny real V4MonoTransformer (d_model=32, heads=2, hist_layers=1, cand_loops=2, use_physics=False, use_cf=False)
    cfg = v4.V4ModelConfig(
        d_model=32,
        heads=2,
        hist_layers=1,
        cand_loops=2,
        ffn_mult=2.0,
        dropout=0.0,
        hl=8,
        use_cf=False,
        use_physics=False,
        use_pos_bias=True,
        use_tail_pos_bias=True,
        use_regime_scale_head=True,
        use_aux_pos_head=True,
    )
    v4.flash_sdpa_jagged_or_dense = t4_dense_sdpa
    base_model = v4.V4MonoTransformer(cfg)
    parent = V4Click(base_model)

    n, m, hl = 10, 5, 4
    view = {
        "feed_id": np.arange(n, dtype=np.int32),
        "item_id": np.tile(np.arange(m, dtype=np.int32), n),
        "c_off": np.arange(n + 1) * m,
        "h_off": np.arange(n + 1) * hl,
    }
    entry = make_entry(view, None)
    src = SimpleNamespace(views=dict.fromkeys(SPLITS, entry), v4=v4)

    table = torch.randn(64, 128)
    u_emb = torch.randn(n, 128)
    c_emb = torch.randint(0, 64, (n, m))
    c_cat = torch.randint(0, 10, (n, m))
    c_f = torch.randn(n, m, 5)
    c_x = torch.randn(n, m, 32)
    h_emb = torch.randint(0, 64, (n, hl))
    h_cat = torch.randint(0, 10, (n, hl))
    h_type = torch.randint(1, 10, (n, hl))
    h_src = torch.randint(1, 10, (n, hl))

    def stage(_, _split, ids, dev):
        b = len(ids)
        c_mask = torch.ones((b, m), dtype=torch.bool, device=dev)
        h_mask = torch.ones((b, hl), dtype=torch.bool, device=dev)
        c_meta = v4.build_jagged_meta_from_mask(c_mask)
        hk_meta = v4.build_jagged_meta_from_mask(torch.ones((b, hl + 1), dtype=torch.bool, device=dev))
        sum_meta = v4.build_jagged_meta_from_mask(torch.ones((b, 1), dtype=torch.bool, device=dev))
        batch = dict(
            u_emb=u_emb[ids].to(dev),
            c_mask=c_mask,
            c_emb=c_emb[ids].to(dev),
            c_cat=c_cat[ids].to(dev),
            c_f=c_f[ids].to(dev),
            c_x=c_x[ids].to(dev),
            h_mask=h_mask,
            h_emb=h_emb[ids].to(dev),
            h_cat=h_cat[ids].to(dev),
            h_type=h_type[ids].to(dev),
            h_src=h_src[ids].to(dev),
            _c_meta=c_meta,
            _hk_meta=hk_meta,
            _sum_meta=sum_meta,
        )
        return batch, table.to(dev)

    with ExitStack() as stack:
        frozen_positions(parent, stack)
        probe_res = probe(parent, src, device, stage=stage)

    folds = np.arange(n) % 5
    targets = np.tile(np.array([0, 0, 1, 0, 0], dtype=np.int8), n)
    changed = targets.copy()
    changed[np.repeat(np.isin(folds, (0, 1)), m)] ^= 1
    own, held = (np.asarray(i) for i in scope_indices(folds, np.arange(n), (0, 1)))
    cfg_run = SimpleNamespace(precision="fp32", micro=4, score_batch=4)
    first, r1 = fit(parent, src, own, None, sealed_targets(targets, view["c_off"], own), 51512, 1, cfg_run, device, stage=stage)
    second, _ = fit(parent, src, own, None, sealed_targets(changed, view["c_off"], own), 51512, 1, cfg_run, device, stage=stage)
    with torch.inference_mode():
        b, tab = stage(src, "val", held, device)
        delta = float((first(b, tab) - second(b, tab)).abs().max())
    require(delta == 0.0 and all(v == 0.0 for v in probe_res.values()), f"invariance failed: delta={delta} probe={probe_res}")
    print(
        "V4V3_VALFT_NUMERIC_PASS",
        json.dumps(dict(held_target_flip=delta, position_probe_fp32=probe_res, head_delta=r1["ema_head_max_abs_delta"])),
        flush=True,
    )


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--phys-dir", type=Path)
    p.add_argument("--code-root", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--forecast-manifest", type=Path)
    p.add_argument("--cf-dir", type=Path)
    p.add_argument("--cold-cf-bridge", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--seeds", type=str, default="51512,51513")
    p.add_argument("--ex01", action="store_true")
    p.add_argument("--save-per-fold-test", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--precision", choices=("fp16", "bf16", "fp32"), default="fp16")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--score-batch", type=int, default=32)
    op = p.add_mutually_exclusive_group()
    op.add_argument("--smoke", action="store_true")
    op.add_argument("--numeric-smoke", action="store_true")
    op.add_argument("--preflight", action="store_true")
    return p


def main() -> None:
    a = parser().parse_args()
    if a.code_root is not None:
        cr = a.code_root.resolve()
        for sub in (cr, cr / "gen4_warm_stage1_w2h_0712", cr / "wave2_stage1b_w2h_0612"):
            if sub.is_dir() and str(sub) not in sys.path:
                sys.path.insert(0, str(sub))
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "POLARS_MAX_THREADS"):
        os.environ[key] = str(a.threads)
    if a.smoke:
        smoke()
        return
    if a.numeric_smoke:
        numeric_smoke(a.threads)
        return
    require(a.preflight or a.out is not None, "provide --out or --preflight")
    run(a)


if __name__ == "__main__":
    main()
