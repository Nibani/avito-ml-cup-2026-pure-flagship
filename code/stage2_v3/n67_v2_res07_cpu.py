"""N67_v2 RES07 CPU CatBoostRanker Stage-2 Engine (0 GPU-h, Free Kaggle / Vertex CPU).

Implements the verified N67 RES07 recipe upgraded to Stage-2 v3:
  - CPU CatBoostRanker: loss_function='QuerySoftMax', eval_metric='QuerySoftMax'
  - Damped Stage-1 residual baseline: baseline = 0.70 * anchor (--anchor-scale 0.70)
  - Strong feature & leaf regularization: depth=6, l2_leaf_reg=55.0, lr=0.025,
    rsm=0.45, random_strength=1.5, border_count=63
  - Smooth inner early stopping (--patience 90) -> 4-fold outer refit at 1.15x best_iter
    (--outer-refit-scale 1.15) using ALL 4 training folds (100% disjoint from held fold)
  - Shared v3 feature sanitization (--sanitize-mode tier1_louz|tier12_louz|tier1|none),
    arbitrary aligned extra NPZ panels (--extra-panel-npzs), leak-free dynamic donor
    within-category & decomposed-dispersion block (--add-donor-within-cat), and
    balanced union stock selector with lgbm_trunc=300 + force-kept N16Z / Gen-0 cols
  - Native 2-kernel Kaggle CPU fold sharding: --fold-subset 0,1,2 / 3,4 + --merge-shards
  - Strict post-OOF 100%-Val full refit (--full-refit) with Day-2 recency weighting
    (--fullrefit-day2-weight 1.40) and optional Oracle-B clean EX01 export (--also-export-ex01)

Strict compliance: 100% pure own-development (external_pack_fraction = 0.0),
zero sealed files modified, test_labels_read = False, low host RAM via memmap pools.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMBA_NUM_THREADS", "2")
os.environ.setdefault("POLARS_MAX_THREADS", "2")

_HERE = str(Path(__file__).resolve().parent)
if _HERE in sys.path:
    sys.path.remove(_HERE)
sys.path.insert(0, _HERE)
_DIAG21_PARENT = str(Path(__file__).resolve().parents[1])
if _DIAG21_PARENT not in sys.path:
    sys.path.append(_DIAG21_PARENT)

import numpy as np
import psutil

import s19_gpu_stage2 as s19
import s19_listwise_reranker as candidates_io
if sys.path[0] != _HERE:
    if _HERE in sys.path:
        sys.path.remove(_HERE)
    sys.path.insert(0, _HERE)
import s21_titan_allsight as s21
import stage2_mutant_utils as mutant_utils
from eval_slot1_slot2_0412 import load_forecast
from s6_clean_data import compute_ndcg_per_feed, feed_z
from ultra_v2_export import save_forecast


ARM_NAME = "n67_v2_res07_cpu"
REPORT_NAME = "n67_v2_res07_report.json"
SEED_BASE = 672007
GIB = 1 << 30
EX01 = frozenset((0, 1))
ALL_FOLDS = (0, 1, 2, 3, 4)


def rss_gib() -> float:
    info = psutil.Process().memory_info()
    peak = max(info.rss, getattr(info, "peak_wset", 0))
    if os.name == "posix":
        import resource

        unit = 1 if os.uname().sysname == "Darwin" else 1024
        peak = max(peak, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit)
    return peak / GIB


def check_rss(cfg: argparse.Namespace) -> None:
    s21.require(
        rss_gib() <= float(cfg.max_rss_gib),
        f"N67_v2 exceeded the {cfg.max_rss_gib:g} GiB host RSS limit (peak={rss_gib():.3f} GiB)",
    )


def parse_fold_subset(spec: str) -> tuple[int, ...]:
    parts = [int(x.strip()) for x in str(spec).split(",") if x.strip()]
    s21.require(len(parts) >= 1, "--fold-subset must list at least one fold in 0..4")
    s21.require(len(set(parts)) == len(parts), f"duplicate folds in --fold-subset: {spec!r}")
    s21.require(all(0 <= f <= 4 for f in parts), f"invalid fold id in --fold-subset: {spec!r}")
    return tuple(sorted(parts))


def row_block(matrix: s19.Matrix, hidden: np.ndarray, rows: np.ndarray) -> np.ndarray:
    stock_and_own = matrix.x[rows]
    if hidden.shape[1] == 0:
        return np.asarray(stock_and_own, dtype=np.float32)
    result = np.empty((len(rows), stock_and_own.shape[1] + hidden.shape[1]), dtype=np.float32)
    result[:, : stock_and_own.shape[1]] = stock_and_own
    result[:, stock_and_own.shape[1] :] = hidden[rows]
    return result


def write_fit_matrix(
    path: Path,
    matrix: s19.Matrix,
    hidden: np.ndarray,
    rows: np.ndarray,
    cfg: argparse.Namespace,
) -> np.memmap:
    width = matrix.x.shape[1] + hidden.shape[1]
    size = 4 * len(rows) * width
    s21.require(shutil.disk_usage(path.parent).free > size + (256 << 20), f"insufficient scratch for {path.name}")
    result = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float32, shape=(len(rows), width), fortran_order=True
    )
    for start in range(0, len(rows), int(cfg.rows_per_block)):
        block = rows[start : start + int(cfg.rows_per_block)]
        result[start : start + len(block)] = row_block(matrix, hidden, block)
    result.flush()
    check_rss(cfg)
    return result


def narrow_stock(
    data: dict[str, s19.Matrix],
    fit: np.ndarray,
    scope_seed_bits: int,
    cfg: argparse.Namespace,
    scratch: Path,
    *,
    fixture: bool = False,
    day2_weight: float = 1.0,
) -> tuple[dict[str, s19.Matrix], list[int]]:
    val = data["val"]
    if not isinstance(val.x, s19.StockProjection):
        return data, []
    select_k = int(cfg.stock_select_top or 0)
    if select_k <= 0 or len(val.x.columns) <= select_k:
        return data, list(val.x.columns)
    rows = s19.feed_rows(val.lo, fit)
    path = scratch / "selector.npy"
    empty = np.empty((len(val.lo.feed), 0), dtype=np.float32)
    features = write_fit_matrix(path, val, empty, rows, cfg)
    fw = mutant_utils.compute_feed_weights(
        val.lo,
        fit,
        val.unseen,
        feed_weight_mode=cfg.feed_weight_mode,
        unseen_feed_weight=float(cfg.unseen_feed_weight),
        unseen_weight_scope=cfg.unseen_weight_scope,
        day2_weight=float(day2_weight),
    )
    sub = s19.Subset(features, val.lo.y[rows], val.anchor[rows], val.lo.length[fit], fw)
    try:
        _, columns, _ = s19.select_stock_columns(
            sub,
            val.x,
            select_k,
            SimpleNamespace(smoke=fixture, feed_weight_mode=cfg.feed_weight_mode, lgbm_trunc=300),
            SimpleNamespace(light_threads=max(1, min(int(cfg.threads), 8))),
            SEED_BASE + scope_seed_bits,
            anchored=True,
        )
    finally:
        del sub
        features._mmap.close()
        path.unlink()
    check_rss(cfg)
    narrowed = {
        name: s19.Matrix(
            mat.lo,
            s19.StockProjection(mat.x.own, mat.x.source, columns, mat.x.must),
            mat.anchor,
            mat.wide,
            mat.unseen,
        )
        for name, mat in data.items()
    }
    return narrowed, columns


def make_pool(
    path: Path,
    matrix: s19.Matrix,
    hidden: np.ndarray,
    feeds: np.ndarray,
    cfg: argparse.Namespace,
    *,
    borders: Path,
    fit: bool,
    use_weights: bool = True,
    day2_weight: float = 1.0,
):
    from catboost import Pool

    rows = s19.feed_rows(matrix.lo, feeds)
    lengths = matrix.lo.length[feeds]
    features = write_fit_matrix(path, matrix, hidden, rows, cfg)
    kw: dict[str, object] = {}
    anc_scale = float(cfg.anchor_scale)
    if anc_scale != 0.0:
        kw["baseline"] = (anc_scale * matrix.anchor[rows]).astype(np.float32, copy=False)
    if use_weights:
        fw = mutant_utils.compute_feed_weights(
            matrix.lo,
            feeds,
            matrix.unseen,
            feed_weight_mode=cfg.feed_weight_mode,
            unseen_feed_weight=float(cfg.unseen_feed_weight),
            unseen_weight_scope=cfg.unseen_weight_scope,
            day2_weight=float(day2_weight),
        )
        if fw is not None:
            kw["group_weight"] = np.repeat(fw, lengths)
    try:
        pool = Pool(
            features,
            label=matrix.lo.y[rows],
            group_id=s19.qids(lengths),
            thread_count=int(cfg.threads),
            **kw,
        )
        opts = (
            {"border_count": int(cfg.border_count), "random_seed": int(cfg.seed)}
            if fit
            else {"input_borders": str(borders)}
        )
        pool.quantize(**opts)
        if fit:
            pool.save_quantization_borders(str(borders))
    finally:
        features._mmap.close()
        path.unlink()
    check_rss(cfg)
    return pool


def catboost_res07_options(cfg: argparse.Namespace, iterations: int, seed: int) -> dict:
    """Exact N67 RES07 CPU CatBoostRanker hyperparameter contract."""
    return dict(
        loss_function="QuerySoftMax",
        eval_metric="QuerySoftMax",
        iterations=int(iterations),
        depth=int(cfg.depth),
        learning_rate=float(cfg.tree_lr),
        l2_leaf_reg=float(cfg.l2_leaf_reg),
        rsm=float(cfg.rsm),
        random_strength=float(cfg.random_strength),
        boosting_type="Plain",
        thread_count=int(cfg.threads),
        random_seed=int(seed),
        allow_writing_files=False,
        verbose=False,
        task_type="CPU",
    )


def predict_res07(
    model,
    matrix: s19.Matrix,
    hidden: np.ndarray,
    rows: np.ndarray,
    cfg: argparse.Namespace,
) -> np.ndarray:
    out = np.empty(len(rows), dtype=np.float32)
    anc_scale = float(cfg.anchor_scale)
    for start in range(0, len(rows), int(cfg.rows_per_block)):
        ix = rows[start : start + int(cfg.rows_per_block)]
        raw = model.predict(row_block(matrix, hidden, ix), thread_count=int(cfg.threads))
        out[start : start + len(ix)] = (raw + anc_scale * matrix.anchor[ix]) if anc_scale != 0.0 else raw
    s21.require(bool(np.isfinite(out).all()), "nonfinite N67_v2 CatBoost prediction")
    check_rss(cfg)
    return out


def fit_scope(
    data: dict[str, s19.Matrix],
    hidden: dict[str, np.ndarray],
    folds: np.ndarray,
    blocked: int | frozenset[int],
    cfg: argparse.Namespace,
    scratch: Path,
    *,
    fixture: bool = False,
) -> tuple[object, dict[str, s19.Matrix], np.ndarray, dict]:
    """Fit one strictly user-disjoint outer scope with inner-ES (90) -> 4-fold refit (1.15x)."""
    from catboost import CatBoostRanker

    blocked_set = frozenset((blocked,)) if isinstance(blocked, int) else frozenset(blocked)
    val = data["val"].lo
    fit, watch, allowed, held = s19.fold_sets(
        val, folds, blocked_set, latest_only=bool(cfg.latest_only), watch_fraction=float(cfg.watch_fraction)
    )
    sets = [np.unique(val.user[x]) for x in (fit, watch, held)]
    s21.require(
        all(len(u) for u in sets)
        and not any(np.intersect1d(sets[i], sets[j]).size for i, j in ((0, 1), (0, 2), (1, 2))),
        f"N67_v2 scope {sorted(blocked_set)}: fit/watch/held user overlap or empty cohort",
    )

    seed_bits = sum(1 << f for f in blocked_set)
    cb_seed = int(cfg.seed) + (next(iter(blocked_set)) if len(blocked_set) == 1 else 100 + seed_bits)
    scope_data, columns = narrow_stock(data, fit, seed_bits, cfg, scratch, fixture=fixture)

    borders_in = scratch / "fit_borders.tsv"
    train_pool = make_pool(scratch / "fit.npy", scope_data["val"], hidden["val"], fit, cfg, borders=borders_in, fit=True)
    watch_pool = make_pool(scratch / "watch.npy", scope_data["val"], hidden["val"], watch, cfg, borders=borders_in, fit=False)
    model = CatBoostRanker(**catboost_res07_options(cfg, int(cfg.rounds), cb_seed))
    model.fit(train_pool, eval_set=watch_pool, use_best_model=True, early_stopping_rounds=int(cfg.patience))
    del train_pool, watch_pool
    gc.collect()
    check_rss(cfg)

    s21.require(model.tree_count_ > 0, f"N67_v2 scope {sorted(blocked_set)}: inner ES built 0 trees")
    validation = model.get_evals_result().get("validation", {})
    inner_trees = int(model.tree_count_)
    inner_updates = max((len(v) for v in validation.values()), default=inner_trees)
    val_trace = next(iter(validation.values()), [])
    best_watch_qsm = round(float(min(val_trace)), 6) if val_trace else None

    outer_scale = float(cfg.outer_refit_scale)
    outer_refit_trees: int | None = None
    total_updates = int(inner_updates)
    if outer_scale > 0.0:
        refit_trees = max(1, min(int(cfg.rounds), int(round(inner_trees * outer_scale))))
        del model
        gc.collect()
        borders_out = scratch / "outer_borders.tsv"
        outer_pool = make_pool(
            scratch / "outer.npy", scope_data["val"], hidden["val"], allowed, cfg, borders=borders_out, fit=True
        )
        model = CatBoostRanker(**catboost_res07_options(cfg, refit_trees, cb_seed + 500))
        model.fit(outer_pool)
        del outer_pool
        gc.collect()
        check_rss(cfg)
        s21.require(model.tree_count_ > 0, f"N67_v2 scope {sorted(blocked_set)}: 4-fold refit built 0 trees")
        outer_refit_trees = int(model.tree_count_)
        total_updates += outer_refit_trees

    held_rows = s19.feed_rows(val, held)
    record = dict(
        excluded=sorted(blocked_set),
        fit_folds=[x for x in ALL_FOLDS if x not in blocked_set],
        fit_feeds=int(len(fit)),
        watch_feeds=int(len(watch)),
        outer_refit_feeds=int(len(allowed)),
        held_feeds=int(len(held)),
        fit_users=len(sets[0]),
        watch_users=len(sets[1]),
        held_users=len(sets[2]),
        trees=int(model.tree_count_),
        inner_best_trees=inner_trees,
        outer_refit_trees=outer_refit_trees,
        updates=total_updates,
        best_watch_querysoftmax=best_watch_qsm,
        val_label_rows=int(val.length[allowed if outer_scale > 0.0 else np.r_[fit, watch]].sum()),
        stock_columns=columns,
        peak_rss_gib=round(rss_gib(), 4),
    )
    return model, scope_data, held_rows, record


def fit_full_refit(
    data: dict[str, s19.Matrix],
    hidden: dict[str, np.ndarray],
    trees: int,
    cfg: argparse.Namespace,
    scratch: Path,
    *,
    fixture: bool = False,
) -> tuple[object, dict[str, s19.Matrix], np.ndarray, list[int], dict]:
    """100%-Val full refit with gentle Day-2 recency sample weighting strictly post-OOF."""
    from catboost import CatBoostRanker

    val = data["val"].lo
    allowed_all = mutant_utils.full_refit_eligible_feeds(val, latest_only=bool(cfg.latest_only))
    d2_w = float(getattr(cfg, "fullrefit_day2_weight", mutant_utils.DEFAULT_FULLREFIT_DAY2_WEIGHT))
    scope_data, columns = narrow_stock(
        data, allowed_all, 99991, cfg, scratch, fixture=fixture, day2_weight=d2_w
    )
    borders = scratch / "fullrefit_borders.tsv"
    train_pool = make_pool(
        scratch / "fullrefit.npy",
        scope_data["val"],
        hidden["val"],
        allowed_all,
        cfg,
        borders=borders,
        fit=True,
        day2_weight=d2_w,
    )
    model = CatBoostRanker(**catboost_res07_options(cfg, int(trees), int(cfg.seed) + 99991))
    model.fit(train_pool)
    del train_pool
    gc.collect()
    check_rss(cfg)
    s21.require(model.tree_count_ > 0, "N67_v2 fullrefit built 0 trees")
    day2_meta = mutant_utils.fullrefit_day2_meta(val, allowed_all, d2_w)
    return model, scope_data, allowed_all, columns, day2_meta


def compute_oof_summary(
    val_lo,
    test_lo,
    unseen: np.ndarray,
    stage1_anchor: np.ndarray,
    oof_scores: np.ndarray,
    *,
    fixture: bool = False,
) -> dict:
    masks = s21.val_masks(val_lo, test_lo.user, unseen, fixture=fixture)
    masks["unseen"] = masks["unseen_clicked"]
    val_metrics = s21.ab_result({"Stage1": stage1_anchor, "N67_v2": oof_scores}, val_lo, masks, ["Stage1"])
    slices = ("A_disjoint", "short", "long", "unseen")
    summary = {
        "Stage1": {k: val_metrics["Stage1"][k]["ndcg"] for k in slices if k in val_metrics["Stage1"]},
        "N67_v2": {k: val_metrics["N67_v2"][k]["ndcg"] for k in slices if k in val_metrics["N67_v2"]},
        "delta_vs_Stage1": {
            k: val_metrics["N67_v2"][k]["comparison"]["Stage1"]["delta"]
            for k in slices
            if k in val_metrics["N67_v2"] and "Stage1" in val_metrics["N67_v2"][k]["comparison"]
        },
    }
    return summary


def train(
    candidates: dict,
    scores: dict,
    extras: dict[str, np.ndarray],
    extra_col_names: list[str],
    hidden: dict[str, np.ndarray],
    hidden_receipts: dict,
    stock: tuple | None,
    panels: dict,
    folds: np.ndarray,
    cfg: argparse.Namespace,
    scratch: Path,
    *,
    fixture: bool,
) -> dict:
    start = monotonic()
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    layouts = {s: c.layout for s, c in candidates.items()}
    val, test = layouts["val"], layouts["test"]
    s21.check_folds(folds, val.user)
    s21.require(test.y is None, "Test labels are not allowed")

    fold_subset = parse_fold_subset(cfg.fold_subset)
    is_full_5fold = fold_subset == ALL_FOLDS

    sanitize_mode = getattr(cfg, "sanitize_mode", mutant_utils.DEFAULT_SANITIZE_MODE)
    add_dwc = bool(getattr(cfg, "add_donor_within_cat", True))
    data, widths = s19.assemble(
        candidates,
        scores,
        extras,
        stock,
        scratch,
        val_cap=int(cfg.val_stock_columns),
        pl_cap=0,
        rich_competition=bool(cfg.rich_competition),
        anchor_exclude=s19.parse_anchor_exclude(cfg.anchor_exclude, scores),
        donor_conf_feats=bool(cfg.donor_conf_feats),
        extra_col_names=extra_col_names,
        sanitize_mode=sanitize_mode,
        add_donor_within_cat=add_dwc,
        extra_drop_cols=getattr(cfg, "drop_extra_cols", None),
    )
    san_report = widths["val"].get("sanitization")

    oof = np.full(len(val.feed), np.nan, dtype=np.float32)
    test_z_sum = np.zeros(len(test.feed), dtype=np.float64)
    test_rows = np.arange(len(test.feed), dtype=np.int64)
    held_rows_list: list[np.ndarray] = []
    held_scores_list: list[np.ndarray] = []
    records: list[dict] = []

    for fold in fold_subset:
        with TemporaryDirectory(prefix=f"n67v2-f{fold}-", dir=scratch) as name:
            model, scope, held, record = fit_scope(data, hidden, folds, fold, cfg, Path(name), fixture=fixture)
            s21.require(bool(np.isnan(oof[held]).all()), f"duplicate OOF rows in fold {fold}")
            held_pred = predict_res07(model, scope["val"], hidden["val"], held, cfg)
            oof[held] = held_pred
            held_rows_list.append(held.astype(np.int64, copy=False))
            held_scores_list.append(held_pred.astype(np.float32, copy=False))
            raw_test = predict_res07(model, scope["test"], hidden["test"], test_rows, cfg)
            test_z_sum += feed_z(raw_test, test.left, test.length).astype(np.float64)
            del model
            gc.collect()
            # Held fold NDCG diagnostic
            held_feeds = np.flatnonzero(folds == fold)
            held_nd = float(
                np.nanmean(
                    compute_ndcg_per_feed(
                        held_pred,
                        val.y[held],
                        np.r_[0, np.cumsum(val.length[held_feeds])[:-1]],
                        val.length[held_feeds],
                    )
                )
            )
            record["held_ndcg"] = round(held_nd, 6)
            records.append(record)
            if not getattr(cfg, "quiet", False):
                print(
                    f"N67V2_FOLD_PASS fold={fold} inner={record['inner_best_trees']} "
                    f"trees={record['trees']} held_ndcg={held_nd:.6f} peak_GiB={rss_gib():.3f}",
                    flush=True,
                )

    ex01_info = None
    ex01_record = None
    if getattr(cfg, "also_export_ex01", False):
        with TemporaryDirectory(prefix="n67v2-ex01-", dir=scratch) as name:
            model_ex, scope_ex, _, ex01_record = fit_scope(
                data, hidden, folds, EX01, cfg, Path(name), fixture=fixture
            )
            raw_ex = predict_res07(model_ex, scope_ex["test"], hidden["test"], test_rows, cfg)
            del model_ex
            gc.collect()
        ex01_info = mutant_utils.publish_stage2_ex01_pl(
            cfg.out,
            raw_ex,
            data["test"].anchor,
            test,
            ex01_record,
            {n: p.evidence for n, p in scores.items()},
            stem="test_pl_v4_n67v2_ex01",
            model_name="N67_v2_RES07_CPU",
            producer_tag="N67_V2_RES07_CPU_EX01",
            model_weight=float(getattr(cfg, "ex01_weight", 0.65)),
            pure_neural=False,
            trees_in_inference=int(ex01_record["trees"]),
            updates=int(ex01_record["updates"]),
            updates_units="CatBoost boosting steps",
            weight_key="n67v2_weight",
            fixture=fixture,
        )
        if not getattr(cfg, "quiet", False):
            print("N67V2_EX01_EXPORTED", ex01_info, flush=True)

    binding = dict(
        recipe="N67_v2_RES07_CPU_QuerySoftMax",
        stage1={n: p.evidence for n, p in scores.items()},
        hidden=hidden_receipts,
        panels=panels,
        loss="QuerySoftMax",
        eval_metric="QuerySoftMax",
        task_type="CPU",
        seed=int(cfg.seed),
        anchor_scale=float(cfg.anchor_scale),
        depth=int(cfg.depth),
        l2_leaf_reg=float(cfg.l2_leaf_reg),
        tree_lr=float(cfg.tree_lr),
        rsm=float(cfg.rsm),
        random_strength=float(cfg.random_strength),
        patience=int(cfg.patience),
        outer_refit_scale=float(cfg.outer_refit_scale),
        stock_select_top=int(cfg.stock_select_top),
        latest_only=bool(cfg.latest_only),
        feed_weight_mode=cfg.feed_weight_mode,
        unseen_feed_weight=float(cfg.unseen_feed_weight),
        unseen_weight_scope=cfg.unseen_weight_scope,
        sanitize_mode=sanitize_mode,
        sanitization=san_report,
        add_donor_within_cat=add_dwc,
    )

    if not is_full_5fold:
        tag = "".join(str(f) for f in fold_subset)
        shard_npz = cfg.out / f"shard_folds_{tag}.npz"
        held_rows_cat = np.concatenate(held_rows_list)
        held_scores_cat = np.concatenate(held_scores_list)
        np.savez(
            shard_npz,
            folds_run=np.asarray(fold_subset, dtype=np.int32),
            held_rows=held_rows_cat,
            held_scores=held_scores_cat,
            test_z_sum=test_z_sum,
            val_feed=val.keys[0],
            val_item=val.keys[1],
            test_feed=test.keys[0],
            test_item=test.keys[1],
        )
        shard_fullrefit_info = None
        if getattr(cfg, "full_refit", False):
            fixed_rf_trees = int(getattr(cfg, "full_refit_trees", 0) or 0)
            med_trees = (
                max(1, min(int(cfg.rounds), fixed_rf_trees))
                if fixed_rf_trees > 0
                else mutant_utils.cv_median_budget(
                    [int(r["trees"]) for r in records],
                    scale=float(cfg.full_refit_scale),
                    lo=1,
                    hi=int(cfg.rounds),
                )
            )
            with TemporaryDirectory(prefix="n67v2-shard-fullrefit-", dir=scratch) as name:
                rf_model, rf_scope, allowed_all, _, day2_meta = fit_full_refit(
                    data, hidden, med_trees, cfg, Path(name), fixture=fixture
                )
                rf_raw = predict_res07(rf_model, rf_scope["test"], hidden["test"], test_rows, cfg)
                rf_z = feed_z(rf_raw, test.left, test.length).astype(np.float32)
                del rf_model
                gc.collect()
            rf_shard_npz = cfg.out / f"shard_fullrefit_test_{tag}.npz"
            np.savez(
                rf_shard_npz,
                scores=rf_z,
                feed_id=test.keys[0],
                item_id=test.keys[1],
                test_left=test.left.astype(np.int64),
                test_length=test.length.astype(np.int32),
                test_latest=test.latest.astype(bool),
            )
            shard_fullrefit_info = dict(
                file=rf_shard_npz.name,
                sha256=s21.sha(rf_shard_npz),
                refit_budget=dict(
                    trees=int(med_trees),
                    shard_fold_trees=[int(r["trees"]) for r in records],
                    scale=float(cfg.full_refit_scale),
                ),
                fit_feeds=int(len(allowed_all)),
                val_label_rows=int(val.length[allowed_all].sum()),
                extra_meta=day2_meta,
            )
            if not getattr(cfg, "quiet", False):
                print(
                    f"N67V2_SHARD_FULLREFIT_DONE trees={med_trees} file={rf_shard_npz.name}",
                    flush=True,
                )
        shard_manifest = dict(
            status="SHARD_COMPLETE",
            arm=ARM_NAME,
            fixture=bool(fixture),
            folds_run=list(fold_subset),
            shard_file=shard_npz.name,
            shard_sha256=s21.sha(shard_npz),
            val_rows=int(len(val.feed)),
            test_rows=int(len(test.feed)),
            val_keys_sha256=s21.key_sha(*val.keys),
            test_keys_sha256=s21.key_sha(*test.keys),
            fold_sha256=s21.FOLD_SHA,
            external_teacher=False,
            external_pack_fraction=0.0,
            test_labels_read=False,
            folds=records,
            ex01_pl=ex01_info,
            ex01_scope=ex01_record,
            shard_fullrefit=shard_fullrefit_info,
            binding=binding,
            feature_widths_before_selection=widths,
            hidden_dim=int(hidden["val"].shape[1]),
            peak_rss_gib=round(rss_gib(), 4),
            seconds=round(monotonic() - start, 3),
        )
        s21.json_out(cfg.out / "shard_manifest.json", shard_manifest)
        if not getattr(cfg, "quiet", False):
            print(f"N67V2_SHARD_COMPLETE folds={list(fold_subset)} file={shard_npz.name}", flush=True)
        return shard_manifest

    # Full 5-fold completion path
    s21.require(bool(np.isfinite(oof).all()), "N67_v2 OOF misses canonical Val rows")
    test_prediction = (test_z_sum / 5.0).astype(np.float32)
    s21.require(bool(np.isfinite(test_prediction).all()), "N67_v2 test prediction nonfinite")

    preds = {}
    for split, values in (("val", oof), ("test", test_prediction)):
        layout = layouts[split]
        path = cfg.out / f"{split}_scores.npz"
        save_forecast(path, layout.keys, values)
        preds[split] = dict(
            file=path.name,
            rows=len(values),
            keys_sha256=s21.key_sha(*layout.keys),
            sha256=s21.sha(path),
        )

    manifest = dict(
        status="COMPLETE",
        arm=ARM_NAME,
        stage="val_oof",
        fixture=bool(fixture),
        fold_sha256=s21.FOLD_SHA,
        external_teacher=False,
        external_pack_fraction=0.0,
        test_labels_read=False,
        valft_input=True,
        slot_policy="slot1_clean",
        training_updates_on_val=sum(int(r["updates"]) for r in records),
        updates_units="CatBoost boosting steps",
        val_labels_used_in_pipeline=sum(int(r["val_label_rows"]) for r in records),
        predictions=preds,
        folds=records,
        binding=binding,
    )
    if ex01_info is not None:
        manifest["ex01_pl"] = ex01_info
        manifest["ex01_scope"] = ex01_record
    s21.json_out(cfg.out / "forecast_manifest.json", manifest)
    _, seal = load_forecast(cfg.out, layouts, fixture=fixture)
    s21.require(seal["val_usage"] == "user_oof", "N67_v2 forecast lost canonical user OOF lineage")

    full_refit_info = None
    if getattr(cfg, "full_refit", False):
        med_trees = mutant_utils.cv_median_budget(
            [int(r["trees"]) for r in records],
            scale=float(cfg.full_refit_scale),
            lo=1,
            hi=int(cfg.rounds),
        )
        with TemporaryDirectory(prefix="n67v2-fullrefit-", dir=scratch) as name:
            rf_model, rf_scope, allowed_all, _, day2_meta = fit_full_refit(
                data, hidden, med_trees, cfg, Path(name), fixture=fixture
            )
            rf_raw = predict_res07(rf_model, rf_scope["test"], hidden["test"], test_rows, cfg)
            rf_z = feed_z(rf_raw, test.left, test.length).astype(np.float32)
            del rf_model
            gc.collect()
        full_refit_info = mutant_utils.publish_fullrefit_outputs(
            cfg.out,
            test,
            test_prediction,
            rf_z,
            arm=ARM_NAME,
            refit_budget=dict(
                trees=int(med_trees),
                cv_fold_trees=[int(r["trees"]) for r in records],
                scale=float(cfg.full_refit_scale),
            ),
            fit_feeds=int(len(allowed_all)),
            val_label_rows=int(val.length[allowed_all].sum()),
            fixture=fixture,
            extra_meta=day2_meta,
        )
        if not getattr(cfg, "quiet", False):
            print("N67V2_FULL_REFIT_DONE", full_refit_info, flush=True)

    summary = compute_oof_summary(
        val, test, candidates["val"].unseen, data["val"].anchor, oof, fixture=fixture
    )
    report = dict(
        status="COMPLETE",
        arm=ARM_NAME,
        script=Path(__file__).name,
        script_sha256=s21.sha(Path(__file__)),
        fixture=bool(fixture),
        loss="QuerySoftMax",
        eval_metric="QuerySoftMax",
        task_type="CPU",
        seed=int(cfg.seed),
        anchor_scale=float(cfg.anchor_scale),
        depth=int(cfg.depth),
        l2_leaf_reg=float(cfg.l2_leaf_reg),
        tree_lr=float(cfg.tree_lr),
        rsm=float(cfg.rsm),
        random_strength=float(cfg.random_strength),
        patience=int(cfg.patience),
        outer_refit_scale=float(cfg.outer_refit_scale),
        feed_weight_mode=cfg.feed_weight_mode,
        unseen_feed_weight=float(cfg.unseen_feed_weight),
        unseen_weight_scope=cfg.unseen_weight_scope,
        sanitize_mode=sanitize_mode,
        sanitization=san_report,
        add_donor_within_cat=add_dwc,
        fullrefit_day2_weight=float(getattr(cfg, "fullrefit_day2_weight", mutant_utils.DEFAULT_FULLREFIT_DAY2_WEIGHT)),
        fold_sha256=s21.FOLD_SHA,
        summary=summary,
        folds=records,
        ex01_pl=ex01_info,
        ex01_scope=ex01_record,
        full_refit=full_refit_info,
        feature_widths_before_selection=widths,
        hidden_dim=int(hidden["val"].shape[1]),
        peak_rss_gib=round(rss_gib(), 4),
        seconds=round(monotonic() - start, 3),
        forecast_manifest_sha256=seal["manifest_sha256"],
        external_teacher=False,
        external_pack_fraction=0.0,
        test_labels_read=False,
    )
    s21.json_out(cfg.out / REPORT_NAME, report)
    check_rss(cfg)
    if not getattr(cfg, "quiet", False):
        print(
            f"N67V2_COMPLETE A_disjoint={summary['N67_v2'].get('A_disjoint')} "
            f"(d={summary['delta_vs_Stage1'].get('A_disjoint')}) peak_GiB={report['peak_rss_gib']}",
            flush=True,
        )
    return report


def merge_shards(shard_dirs: list[Path], out: Path) -> dict:
    """Merge disjoint N67_v2 fold shards (e.g. 0,1,2 + 3,4) into canonical 5-fold artifacts."""
    start = monotonic()
    s21.require(len(shard_dirs) >= 2, "--merge-shards requires at least 2 shard directories")
    s21.require(not out.exists(), "--merge-shards requires a fresh --out directory")
    out.mkdir(parents=True)

    manifests: list[dict] = []
    for sd in shard_dirs:
        mp = sd / "shard_manifest.json"
        s21.require(mp.is_file(), f"missing shard_manifest.json in {sd}")
        m = json.loads(mp.read_bytes())
        s21.require(m.get("status") == "SHARD_COMPLETE" and m.get("arm") == ARM_NAME, f"invalid shard manifest: {mp}")
        manifests.append(m)

    ref = manifests[0]
    val_rows = int(ref["val_rows"])
    test_rows = int(ref["test_rows"])
    val_key_sha = ref["val_keys_sha256"]
    test_key_sha = ref["test_keys_sha256"]
    fixture = bool(ref.get("fixture", False))

    oof = np.full(val_rows, np.nan, dtype=np.float32)
    test_z_sum = np.zeros(test_rows, dtype=np.float64)
    all_fold_records: list[dict] = []
    covered_folds: list[int] = []
    val_keys = None
    test_keys = None
    ex01_info = None
    ex01_record = None
    shard_rf_src: tuple[Path, dict] | None = None

    for sd, m in zip(shard_dirs, manifests, strict=True):
        s21.require(
            int(m["val_rows"]) == val_rows
            and int(m["test_rows"]) == test_rows
            and m["val_keys_sha256"] == val_key_sha
            and m["test_keys_sha256"] == test_key_sha
            and m["fold_sha256"] == s21.FOLD_SHA
            and bool(m.get("fixture", False)) == fixture
            and m["binding"].get("sanitize_mode") == ref["binding"].get("sanitize_mode")
            and m["binding"].get("anchor_scale") == ref["binding"].get("anchor_scale"),
            f"shard metadata mismatch in {sd}",
        )
        npz_path = sd / m["shard_file"]
        s21.require(npz_path.is_file() and s21.sha(npz_path) == m["shard_sha256"], f"shard SHA mismatch: {npz_path}")
        with np.load(npz_path, allow_pickle=False) as pack:
            folds_run = [int(f) for f in pack["folds_run"].tolist()]
            s21.require(folds_run == m["folds_run"], f"shard fold list mismatch in {sd}")
            h_rows = pack["held_rows"].astype(np.int64)
            h_scores = pack["held_scores"].astype(np.float32)
            s21.require(bool(np.isnan(oof[h_rows]).all()), f"overlapping OOF rows when merging {sd}")
            oof[h_rows] = h_scores
            test_z_sum += pack["test_z_sum"].astype(np.float64)
            if val_keys is None:
                val_keys = (pack["val_feed"].copy(), pack["val_item"].copy())
                test_keys = (pack["test_feed"].copy(), pack["test_item"].copy())
        covered_folds.extend(folds_run)
        all_fold_records.extend(m["folds"])
        if m.get("ex01_pl") is not None and ex01_info is None:
            ex01_info = m["ex01_pl"]
            ex01_record = m.get("ex01_scope")
            for fn in (ex01_info["vector"], ex01_info["manifest"]):
                src_f = sd / fn
                if src_f.is_file():
                    shutil.copy2(src_f, out / fn)
        if m.get("shard_fullrefit") is not None and shard_rf_src is None:
            shard_rf_src = (sd, m["shard_fullrefit"])

    s21.require(
        sorted(covered_folds) == list(ALL_FOLDS) and len(covered_folds) == 5,
        f"merged shards must partition folds [0,1,2,3,4] exactly, got {covered_folds}",
    )
    s21.require(bool(np.isfinite(oof).all()), "merged OOF has missing or nonfinite Val rows")
    test_prediction = (test_z_sum / 5.0).astype(np.float32)
    s21.require(bool(np.isfinite(test_prediction).all()), "merged test prediction nonfinite")
    all_fold_records.sort(key=lambda r: int(r["excluded"][0]))

    assert val_keys is not None and test_keys is not None
    preds = {}
    for split, keys, values in (("val", val_keys, oof), ("test", test_keys, test_prediction)):
        path = out / f"{split}_scores.npz"
        save_forecast(path, keys, values)
        preds[split] = dict(
            file=path.name,
            rows=len(values),
            keys_sha256=s21.key_sha(*keys),
            sha256=s21.sha(path),
        )

    manifest = dict(
        status="COMPLETE",
        arm=ARM_NAME,
        stage="val_oof",
        fixture=fixture,
        fold_sha256=s21.FOLD_SHA,
        external_teacher=False,
        external_pack_fraction=0.0,
        test_labels_read=False,
        valft_input=True,
        slot_policy="slot1_clean",
        training_updates_on_val=sum(int(r["updates"]) for r in all_fold_records),
        updates_units="CatBoost boosting steps",
        val_labels_used_in_pipeline=sum(int(r["val_label_rows"]) for r in all_fold_records),
        predictions=preds,
        folds=all_fold_records,
        binding=dict(ref["binding"], merged_from_shards=[str(p) for p in shard_dirs]),
    )
    if ex01_info is not None:
        manifest["ex01_pl"] = ex01_info
        manifest["ex01_scope"] = ex01_record
    s21.json_out(out / "forecast_manifest.json", manifest)

    full_refit_info = None
    if shard_rf_src is not None:
        rf_dir, rf_meta = shard_rf_src
        rf_path = rf_dir / rf_meta["file"]
        s21.require(rf_path.is_file() and s21.sha(rf_path) == rf_meta["sha256"], f"shard fullrefit SHA mismatch: {rf_path}")
        with np.load(rf_path, allow_pickle=False) as rf_pack:
            rf_keys = (rf_pack["feed_id"], rf_pack["item_id"])
            s21.require(s21.key_sha(*rf_keys) == test_key_sha, "shard fullrefit Test keys mismatch")
            rf_scores = rf_pack["scores"].astype(np.float32)
            rf_test_lo = SimpleNamespace(
                feed=rf_keys[0],
                keys=test_keys,
                left=rf_pack["test_left"].astype(np.int64),
                length=rf_pack["test_length"].astype(np.int32),
                latest=rf_pack["test_latest"].astype(bool),
            )
        rf_budget = dict(rf_meta["refit_budget"])
        rf_budget["cv_fold_trees"] = [int(r["trees"]) for r in all_fold_records]
        full_refit_info = mutant_utils.publish_fullrefit_outputs(
            out,
            rf_test_lo,
            test_prediction,
            rf_scores,
            arm=ARM_NAME,
            refit_budget=rf_budget,
            fit_feeds=int(rf_meta["fit_feeds"]),
            val_label_rows=int(rf_meta["val_label_rows"]),
            fixture=fixture,
            extra_meta=rf_meta.get("extra_meta"),
        )

    report = dict(
        status="COMPLETE",
        arm=ARM_NAME,
        merged_from_shards=[str(p) for p in shard_dirs],
        fixture=fixture,
        fold_sha256=s21.FOLD_SHA,
        folds=all_fold_records,
        ex01_pl=ex01_info,
        ex01_scope=ex01_record,
        full_refit=full_refit_info,
        binding=manifest["binding"],
        forecast_manifest_sha256=s21.sha(out / "forecast_manifest.json"),
        external_teacher=False,
        external_pack_fraction=0.0,
        test_labels_read=False,
        seconds=round(monotonic() - start, 3),
    )
    s21.json_out(out / REPORT_NAME, report)
    print(f"N67V2_MERGE_COMPLETE shards={len(shard_dirs)} out={out}", flush=True)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    # Exact N67 RES07 CPU CatBoostRanker defaults
    p.add_argument("--seed", type=int, default=202)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max-rss-gib", type=float, default=25.0)
    p.add_argument("--rows-per-block", type=int, default=16384)
    p.add_argument("--rounds", type=int, default=2200)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--tree-lr", type=float, default=0.025)
    p.add_argument("--l2-leaf-reg", type=float, default=55.0)
    p.add_argument("--rsm", type=float, default=0.45)
    p.add_argument("--random-strength", type=float, default=1.5)
    p.add_argument("--border-count", type=int, default=63)
    p.add_argument("--patience", type=int, default=90, help="Inner early-stopping patience on smooth QuerySoftMax")
    p.add_argument("--outer-refit-scale", type=float, default=1.15, help="4-fold outer refit scale on best_iter (0=off)")
    p.add_argument("--anchor-scale", type=float, default=0.70, help="RES07 damped baseline scale (0.70 * anchor)")
    p.add_argument("--watch-fraction", type=float, default=0.20)
    p.add_argument("--stock-select-top", type=int, default=250, help="Union stock selector top-K (N16Z+Gen-0 force-kept)")
    p.add_argument("--val-stock-columns", type=int, default=0)
    p.add_argument("--anchor-exclude", type=str, default="")

    # Fold sharding & shard merging (for 2 free Kaggle CPU kernels)
    p.add_argument("--fold-subset", type=str, default="0,1,2,3,4", help="Comma-separated outer folds to run (e.g. 0,1,2 or 3,4)")
    p.add_argument("--merge-shards", type=str, default="", help="Comma-separated shard output dirs to merge into --out")

    # Shared v3 feature sanitization, extra panels, dynamic donor within-cat, weighting, EX01, full-refit
    p.add_argument(
        "--sanitize-mode",
        choices=("none", "tier1", "tier1_louz", "tier12_louz"),
        default="tier1_louz",
    )
    p.add_argument("--add-donor-within-cat", dest="add_donor_within_cat", action="store_true", default=True)
    p.add_argument("--no-donor-within-cat", dest="add_donor_within_cat", action="store_false")
    p.add_argument("--feed-weight-mode", choices=("uniform", "inv_len", "inv_sqrt_len"), default="uniform")
    p.add_argument("--unseen-feed-weight", type=float, default=1.0)
    p.add_argument("--unseen-weight-scope", choices=("long_unseen", "all_unseen", "hard_long_unseen50"), default="long_unseen")
    p.add_argument("--also-export-ex01", action="store_true")
    p.add_argument("--ex01-weight", type=float, default=0.65)
    p.add_argument("--full-refit", action="store_true")
    p.add_argument("--full-refit-scale", type=float, default=1.0)
    p.add_argument("--full-refit-trees", type=int, default=0, help="Optional explicit tree count for sharded --full-refit (0=median)")
    p.add_argument("--fullrefit-day2-weight", type=float, default=1.40)

    # Data inputs
    p.add_argument("--competition-root", type=Path, default=None)
    p.add_argument("--pack-vt", type=Path, default=None)
    p.add_argument("--novelty", type=Path, default=None)
    p.add_argument("--s18-stock-root", type=Path, default=None)
    p.add_argument("--s18-source", type=Path, default=None)
    p.add_argument("--no-stock", action="store_true")
    p.add_argument("--lou-hist-panel", type=Path, default=None)
    p.add_argument("--extra-panels", nargs="+", default=[])
    p.add_argument("--extra-panel-npzs", action="append", default=[])
    p.add_argument("--drop-extra-cols", action="append", default=[])
    p.add_argument("--score-dir", "--stage1-forecasts", dest="score_dirs", action="append", default=[])
    p.add_argument("--hidden-npz", dest="hidden_npzs", action="append", default=[])
    p.add_argument("--donor-conf-feats", action="store_true")
    p.add_argument("--include-full-s13", action="store_true")
    p.add_argument("--rich-competition", action="store_true")
    p.add_argument("--latest-only", action="store_true")

    # Runtime
    p.add_argument("--scratch", type=Path, default=Path(os.environ.get("TMPDIR") or os.environ.get("TEMP") or "/tmp"))
    p.add_argument("--out", "--output-dir", dest="out", type=Path, required=True)
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--fixture-seed", type=int, default=SEED_BASE)
    p.add_argument("--quiet", action="store_true")
    return p


def main() -> None:
    cfg = build_arg_parser().parse_args()
    if cfg.merge_shards:
        dirs = [Path(x.strip()) for x in str(cfg.merge_shards).split(",") if x.strip()]
        merge_shards(dirs, cfg.out)
        return

    s21.require(
        1 <= cfg.threads <= 32
        and 1 <= cfg.depth <= 8
        and 0 < cfg.max_rss_gib <= 64
        and 1 <= cfg.rows_per_block <= 32768
        and cfg.rounds >= 1
        and cfg.patience >= 1
        and 0.05 <= cfg.watch_fraction <= 0.40
        and cfg.tree_lr > 0.0
        and cfg.l2_leaf_reg > 0.0
        and 0.05 <= cfg.rsm <= 1.0
        and cfg.random_strength >= 0.0
        and 0.0 <= cfg.anchor_scale <= 2.0
        and 0.0 <= cfg.outer_refit_scale <= 2.0
        and 0.25 <= cfg.unseen_feed_weight <= 10.0
        and 0.25 <= cfg.full_refit_scale <= 2.0
        and 0.25 <= cfg.fullrefit_day2_weight <= 10.0
        and 0.0 < cfg.ex01_weight <= 1.0
        and cfg.stock_select_top >= 0
        and cfg.val_stock_columns >= 0,
        "invalid N67_v2 resource or hyperparameter settings",
    )
    parse_fold_subset(cfg.fold_subset)
    s21.require(not cfg.out.exists(), "N67_v2 requires a fresh --out directory")
    cfg.out.mkdir(parents=True)
    cfg.scratch.mkdir(parents=True, exist_ok=True)
    s21.configure_cpu_limits(min(cfg.threads, 4))

    with TemporaryDirectory(prefix="n67v2-stage2-", dir=cfg.scratch) as name:
        scratch = Path(name)
        if cfg.fixture:
            cfg.rounds = min(int(cfg.rounds), 16)
            cfg.patience = min(int(cfg.patience), 6)
            cfg.stock_select_top = min(int(cfg.stock_select_top), 12) if cfg.stock_select_top > 0 else 0
            cfg.latest_only = True
            (
                cans,
                _,
                scores,
                extras,
                extra_col_names,
                hidden,
                hidden_receipts,
                stock,
                panels,
                folds,
            ) = s21.make_fixture_dataset(
                scratch, seed=int(cfg.fixture_seed), stock_width=24, hidden_dim_each=17, hidden_count=2
            )
            if getattr(cfg, "extra_panel_npzs", None):
                extras, panels, extra_col_names = mutant_utils.load_extra_panel_npzs(
                    cfg.extra_panel_npzs,
                    {s: c.layout for s, c in cans.items()},
                    existing_extras=extras,
                    existing_col_names=extra_col_names,
                    existing_receipts=panels,
                    drop_cols=getattr(cfg, "drop_extra_cols", None),
                )
            if cfg.no_stock:
                stock = None
        else:
            required = (cfg.competition_root, cfg.pack_vt, cfg.novelty, cfg.score_dirs)
            s21.require(
                all(required),
                "provide --competition-root, --pack-vt, --novelty, and at least one --score-dir",
            )
            s21.require(s21.sha(cfg.novelty) == s21.NOVEL_SHA, "novelty differs from the frozen source")
            layouts = {s: s21.read_layout(cfg.competition_root, s) for s in ("val", "test")}
            folds = s21.official_folds(layouts["val"])
            scores = s19.stage1_inputs(cfg.score_dirs, layouts, ())
            cans = {
                s: candidates_io.read_candidates(cfg.competition_root, cfg.pack_vt, cfg.novelty, s, lo)
                for s, lo in layouts.items()
            }
            extras, panels, extra_col_names = s21.load_extra_panels_with_names(
                cfg.extra_panels,
                cfg.lou_hist_panel,
                layouts,
                extra_panel_npzs=cfg.extra_panel_npzs,
                drop_extra_cols=cfg.drop_extra_cols,
            )
            if cfg.hidden_npzs:
                hidden, hidden_receipts, _ = s21.load_hidden_panels(cfg.hidden_npzs, layouts)
            else:
                hidden = {s: np.empty((len(lo.feed), 0), dtype=np.float16) for s, lo in layouts.items()}
                hidden_receipts = {}
            stock = None
            if not cfg.no_stock and cfg.s18_stock_root is not None and cfg.s18_source is not None:
                stock = s19.project_stock(
                    cfg.s18_stock_root,
                    cfg.s18_source,
                    layouts,
                    scratch,
                    max_wide=0,
                    max_val=int(cfg.val_stock_columns),
                    stage_files=False,
                    include_full_s13=bool(cfg.include_full_s13),
                )
                panels["s18_stock"] = dict(
                    pins=s19.S18_PINS, source_sha256=s21.sha(cfg.s18_source), stock_columns=stock[1]
                )

        train(
            cans,
            scores,
            extras,
            extra_col_names,
            hidden,
            hidden_receipts,
            stock,
            panels,
            folds,
            cfg,
            scratch,
            fixture=bool(cfg.fixture),
        )


if __name__ == "__main__":
    main()
