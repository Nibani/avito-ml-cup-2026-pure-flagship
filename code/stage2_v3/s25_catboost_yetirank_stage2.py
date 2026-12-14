"""S25 grouped CatBoost ranker (Mutant: anchored baseline fix, EX01 PL, 100%-Val full refit, feed weighting)."""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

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
from s6_clean_data import feed_z
from ultra_v2_export import save_forecast


LOSSES = ('YetiRank', 'YetiRankPairwise', 'QuerySoftMax')
CAT_EVAL_METRICS = ('NDCG:top=300;type=Base', 'QuerySoftMax')
GIB = 1 << 30
EX01 = frozenset((0, 1))


def rss_gib():
    info = psutil.Process().memory_info()
    peak = max(info.rss, getattr(info, 'peak_wset', 0))
    if os.name == 'posix':
        import resource

        unit = 1 if os.uname().sysname == 'Darwin' else 1024
        peak = max(peak, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit)
    return peak / GIB


def check_rss(cfg):
    s21.require(rss_gib() <= cfg.max_rss_gib, f'S25 exceeded the {cfg.max_rss_gib:g} GiB host RSS limit')


def row_block(matrix, hidden, rows):
    stock_and_own = matrix.x[rows]
    result = np.empty((len(rows), stock_and_own.shape[1] + hidden.shape[1]), dtype=np.float32)
    result[:, :stock_and_own.shape[1]] = stock_and_own
    result[:, stock_and_own.shape[1]:] = hidden[rows]
    return result


def write_fit_matrix(path, matrix, hidden, rows, cfg):
    width = matrix.x.shape[1] + hidden.shape[1]
    size = 4 * len(rows) * width
    s21.require(shutil.disk_usage(path.parent).free > size + (256 << 20), f'insufficient scratch for {path.name}')
    result = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32,
                                       shape=(len(rows), width), fortran_order=True)
    for start in range(0, len(rows), cfg.rows_per_block):
        block = rows[start:start + cfg.rows_per_block]
        result[start:start + len(block)] = row_block(matrix, hidden, block)
    result.flush()
    check_rss(cfg)
    return result


def narrow_stock(data, fit, scope_seed_bits, cfg, scratch, *, fixture=False, day2_weight=1.0):
    val = data['val']
    if not isinstance(val.x, s19.StockProjection):
        return data, []
    if len(val.x.columns) <= cfg.stock_select_top:
        return data, list(val.x.columns)
    rows = s19.feed_rows(val.lo, fit)
    path = scratch / 'selector.npy'
    empty = np.empty((len(val.lo.feed), 0), dtype=np.float32)
    features = write_fit_matrix(path, val, empty, rows, cfg)
    fw = mutant_utils.compute_feed_weights(
        val.lo, fit, val.unseen,
        feed_weight_mode=cfg.feed_weight_mode,
        unseen_feed_weight=cfg.unseen_feed_weight,
        unseen_weight_scope=cfg.unseen_weight_scope,
        day2_weight=float(day2_weight),
    )
    sub = s19.Subset(features, val.lo.y[rows], val.anchor[rows], val.lo.length[fit], fw)
    try:
        _, columns, _ = s19.select_stock_columns(
            sub, val.x, cfg.stock_select_top,
            SimpleNamespace(smoke=fixture, feed_weight_mode=cfg.feed_weight_mode, lgbm_trunc=300),
            SimpleNamespace(light_threads=min(cfg.threads, 4 if cfg.device == 'cpu' else 12)),
            s21.SEED_BASE + scope_seed_bits, anchored=True,
        )
    finally:
        del sub
        features._mmap.close()
        path.unlink()
    check_rss(cfg)
    return {name: s19.Matrix(mat.lo, s19.StockProjection(mat.x.own, mat.x.source, columns, mat.x.must),
                            mat.anchor, mat.wide, mat.unseen) for name, mat in data.items()}, columns


def make_pool(path, matrix, hidden, feeds, cfg, *, borders, fit, use_weights=True, day2_weight=1.0):
    from catboost import Pool

    rows = s19.feed_rows(matrix.lo, feeds)
    lengths = matrix.lo.length[feeds]
    features = write_fit_matrix(path, matrix, hidden, rows, cfg)
    kw = {}
    if cfg.anchored:
        anc_scale = float(getattr(cfg, 'anchor_scale', 0.70))
        kw['baseline'] = (anc_scale * matrix.anchor[rows]).astype(np.float32, copy=False)
    if use_weights:
        fw = mutant_utils.compute_feed_weights(
            matrix.lo, feeds, matrix.unseen,
            feed_weight_mode=cfg.feed_weight_mode,
            unseen_feed_weight=cfg.unseen_feed_weight,
            unseen_weight_scope=cfg.unseen_weight_scope,
            day2_weight=float(day2_weight),
        )
        if fw is not None:
            kw['group_weight'] = np.repeat(fw, lengths)
    try:
        pool = Pool(features, label=matrix.lo.y[rows], group_id=s19.qids(lengths), thread_count=cfg.threads, **kw)
        opts = {'border_count': 63, 'random_seed': cfg.seed} if fit else {'input_borders': str(borders)}
        pool.quantize(**opts)
        if fit:
            pool.save_quantization_borders(str(borders))
    finally:
        features._mmap.close()
        path.unlink()
    check_rss(cfg)
    return pool


def catboost_options(cfg, iterations, seed):
    options = dict(
        loss_function=cfg.loss,
        eval_metric=getattr(cfg, 'cat_eval_metric', 'NDCG:top=300;type=Base'),
        iterations=int(iterations),
        depth=cfg.depth,
        learning_rate=cfg.tree_lr,
        l2_leaf_reg=cfg.l2_leaf_reg,
        random_strength=cfg.random_strength,
        boosting_type='Plain',
        thread_count=cfg.threads,
        random_seed=int(seed),
        allow_writing_files=False,
        verbose=False,
        task_type='GPU' if cfg.device == 'cuda' else 'CPU',
    )
    if cfg.device == 'cuda':
        options.update(
            devices='0',
            gpu_ram_part=cfg.gpu_ram_part,
            pinned_memory_size='128mb',
            bootstrap_type='Bernoulli',
            subsample=0.75,
        )
    else:
        options['rsm'] = float(getattr(cfg, 'rsm', 0.45))
    return options


def fit_scope(data, hidden, folds, blocked, cfg, scratch, *, fixture=False):
    from catboost import CatBoostRanker

    blocked_set = frozenset((blocked,)) if isinstance(blocked, int) else frozenset(blocked)
    val = data['val'].lo
    fit, watch, allowed, held = s19.fold_sets(
        val, folds, blocked_set, latest_only=cfg.latest_only, watch_fraction=cfg.watch_fraction
    )
    sets = [np.unique(val.user[x]) for x in (fit, watch, held)]
    s21.require(all(len(u) for u in sets) and not any(np.intersect1d(sets[i], sets[j]).size
                                                    for i, j in ((0, 1), (0, 2), (1, 2))),
                f'scope {sorted(blocked_set)}: fit/watch/held users overlap or a split is empty')
    seed_bits = sum(1 << f for f in blocked_set)
    cb_seed = cfg.seed + (next(iter(blocked_set)) if len(blocked_set) == 1 else 100 + seed_bits)
    data, columns = narrow_stock(data, fit, seed_bits, cfg, scratch, fixture=fixture)
    borders = scratch / 'fit_borders.tsv'
    train_pool = make_pool(scratch / 'fit.npy', data['val'], hidden['val'], fit, cfg, borders=borders, fit=True)
    inner_pool = make_pool(scratch / 'watch.npy', data['val'], hidden['val'], watch, cfg, borders=borders, fit=False)
    model = CatBoostRanker(**catboost_options(cfg, cfg.rounds, cb_seed))
    model.fit(train_pool, eval_set=inner_pool, use_best_model=True, early_stopping_rounds=cfg.tree_patience)
    del train_pool, inner_pool
    gc.collect()
    check_rss(cfg)
    s21.require(model.tree_count_ > 0, f'scope {sorted(blocked_set)}: CatBoost built no trees')
    validation = model.get_evals_result().get('validation', {})
    inner_trees = int(model.tree_count_)
    inner_updates = max((len(values) for values in validation.values()), default=inner_trees)
    s21.require(inner_updates >= inner_trees, f'scope {sorted(blocked_set)}: invalid CatBoost iteration history')
    val_metric_trace = next(iter(validation.values()), [])
    best_watch_val = (
        round(float(min(val_metric_trace) if getattr(cfg, 'cat_eval_metric', '') == 'QuerySoftMax' else max(val_metric_trace)), 6)
        if val_metric_trace else None
    )

    outer_refit_scale = float(getattr(cfg, 'outer_refit_scale', 1.10) or 0.0)
    outer_refit_trees = None
    total_updates = int(inner_updates)
    if outer_refit_scale > 0.0:
        refit_trees = max(1, min(int(cfg.rounds), int(round(inner_trees * outer_refit_scale))))
        del model
        gc.collect()
        outer_borders = scratch / 'outer_borders.tsv'
        outer_pool = make_pool(scratch / 'outer.npy', data['val'], hidden['val'], allowed, cfg, borders=outer_borders, fit=True)
        model = CatBoostRanker(**catboost_options(cfg, refit_trees, cb_seed + 500))
        model.fit(outer_pool)
        del outer_pool
        gc.collect()
        check_rss(cfg)
        s21.require(model.tree_count_ > 0, f'scope {sorted(blocked_set)}: CatBoost outer refit built no trees')
        outer_refit_trees = int(model.tree_count_)
        total_updates += outer_refit_trees

    record = dict(
        excluded=sorted(blocked_set),
        fit_folds=[x for x in range(5) if x not in blocked_set],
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
        best_watch_ndcg=best_watch_val,
        val_label_rows=int(val.length[allowed if outer_refit_scale > 0.0 else np.r_[fit, watch]].sum()),
        stock_columns=columns,
        peak_rss_gib=rss_gib(),
    )
    return model, data, s19.feed_rows(val, held), record


def fit_full_refit(data, hidden, trees, cfg, scratch, *, fixture=False):
    from catboost import CatBoostRanker

    val = data['val'].lo
    allowed_all = mutant_utils.full_refit_eligible_feeds(val, latest_only=cfg.latest_only)
    d2_w = float(getattr(cfg, 'fullrefit_day2_weight', mutant_utils.DEFAULT_FULLREFIT_DAY2_WEIGHT))
    data, columns = narrow_stock(data, allowed_all, 99991, cfg, scratch, fixture=fixture, day2_weight=d2_w)
    borders = scratch / 'fullrefit_borders.tsv'
    train_pool = make_pool(
        scratch / 'fullrefit.npy', data['val'], hidden['val'], allowed_all, cfg,
        borders=borders, fit=True, day2_weight=d2_w,
    )
    model = CatBoostRanker(**catboost_options(cfg, trees, cfg.seed + 99991))
    model.fit(train_pool)
    del train_pool
    gc.collect()
    check_rss(cfg)
    s21.require(model.tree_count_ > 0, 'fullrefit: CatBoost built no trees')
    day2_meta = mutant_utils.fullrefit_day2_meta(val, allowed_all, d2_w)
    return model, data, allowed_all, columns, day2_meta


def predict(model, matrix, hidden, rows, cfg):
    out = np.empty(len(rows), dtype=np.float32)
    anc_scale = float(getattr(cfg, 'anchor_scale', 0.70))
    for start in range(0, len(rows), cfg.rows_per_block):
        ix = rows[start:start + cfg.rows_per_block]
        raw = model.predict(row_block(matrix, hidden, ix), thread_count=cfg.threads)
        out[start:start + len(ix)] = (raw + anc_scale * matrix.anchor[ix]) if cfg.anchored else raw
    s21.require(np.isfinite(out).all(), 'nonfinite CatBoost prediction')
    check_rss(cfg)
    return out


def train(candidates, scores, extras, extra_col_names, hidden, hidden_receipts, stock, panels, folds, cfg, scratch, *, fixture):
    start = monotonic()
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    layouts = {s: c.layout for s, c in candidates.items()}
    val, test = layouts['val'], layouts['test']
    s21.check_folds(folds, val.user)
    s21.require(test.y is None, 'Test labels are not allowed')
    sanitize_mode = getattr(cfg, 'sanitize_mode', mutant_utils.DEFAULT_SANITIZE_MODE)
    add_dwc = bool(getattr(cfg, 'add_donor_within_cat', True))
    data, widths = s19.assemble(
        candidates, scores, extras, stock, scratch, val_cap=cfg.val_stock_columns,
        pl_cap=0, rich_competition=cfg.rich_competition,
        anchor_exclude=s19.parse_anchor_exclude(cfg.anchor_exclude, scores),
        donor_conf_feats=cfg.donor_conf_feats,
        extra_col_names=extra_col_names,
        sanitize_mode=sanitize_mode,
        add_donor_within_cat=add_dwc,
        extra_drop_cols=getattr(cfg, 'drop_extra_cols', None),
    )
    san_report = widths['val'].get('sanitization')
    oof = np.full(len(val.feed), np.nan, np.float32)
    test_prediction = np.zeros(len(test.feed), np.float64)
    test_rows = np.arange(len(test.feed))
    records = []
    for fold in range(5):
        with TemporaryDirectory(prefix=f's25-f{fold}-', dir=scratch) as name:
            model, scope, held, record = fit_scope(data, hidden, folds, fold, cfg, Path(name), fixture=fixture)
            s21.require(np.isnan(oof[held]).all(), 'duplicate OOF example')
            oof[held] = predict(model, scope['val'], hidden['val'], held, cfg)
            raw = predict(model, scope['test'], hidden['test'], test_rows, cfg)
            test_prediction += feed_z(raw, test.left, test.length) / 5.
            records.append(record)
            print('S25_FOLD_PASS', fold, 'trees', record['trees'], 'watch', record['best_watch_ndcg'],
                  'peak_GiB', round(rss_gib(), 3), flush=True)
    s21.require(np.isfinite(oof).all(), 'OOF forecast misses canonical Val rows')

    ex01_info = None
    ex01_record = None
    if getattr(cfg, 'also_export_ex01', False):
        with TemporaryDirectory(prefix='s25-ex01-', dir=scratch) as name:
            model_ex, scope_ex, _, ex01_record = fit_scope(data, hidden, folds, EX01, cfg, Path(name), fixture=fixture)
            raw_ex = predict(model_ex, scope_ex['test'], hidden['test'], test_rows, cfg)
            del model_ex
            gc.collect()
        ex01_info = mutant_utils.publish_stage2_ex01_pl(
            cfg.out,
            raw_ex,
            data['test'].anchor,
            test,
            ex01_record,
            {n: p.evidence for n, p in scores.items()},
            stem='test_pl_v4_s25_ex01',
            model_name='S25_CatBoost_YetiRank',
            producer_tag='S25_CATBOOST_YETIRANK_EX01',
            model_weight=float(getattr(cfg, 'ex01_s25_weight', 0.65)),
            pure_neural=False,
            trees_in_inference=int(ex01_record['trees']),
            updates=int(ex01_record['updates']),
            updates_units='CatBoost boosting steps',
            weight_key='s25_weight',
            fixture=fixture,
        )
        print('S25_EX01_EXPORTED', ex01_info, flush=True)

    preds = {}
    for split, values in (('val', oof), ('test', test_prediction.astype(np.float32))):
        layout = layouts[split]
        path = cfg.out / f'{split}_scores.npz'
        save_forecast(path, layout.keys, values)
        preds[split] = dict(file=path.name, rows=len(values), keys_sha256=s21.key_sha(*layout.keys), sha256=s21.sha(path))
    manifest = dict(
        status='COMPLETE', arm='s25_catboost_yetirank_stage2', stage='val_oof', fixture=fixture,
        fold_sha256=s21.FOLD_SHA, external_teacher=False, external_pack_fraction=0.0,
        test_labels_read=False, valft_input=True, slot_policy='slot1_clean',
        training_updates_on_val=sum(r['updates'] for r in records), updates_units='CatBoost boosting steps',
        val_labels_used_in_pipeline=sum(r['val_label_rows'] for r in records), predictions=preds,
        folds=records,
        binding=dict(
            stage1={n: p.evidence for n, p in scores.items()},
            hidden=hidden_receipts,
            panels=panels,
            loss=cfg.loss,
            cat_eval_metric=getattr(cfg, 'cat_eval_metric', 'NDCG:top=300;type=Base'),
            seed=cfg.seed,
            anchored=bool(cfg.anchored),
            anchor_scale=float(getattr(cfg, 'anchor_scale', 0.70)),
            outer_refit_scale=float(getattr(cfg, 'outer_refit_scale', 1.10)),
            l2_leaf_reg=float(cfg.l2_leaf_reg),
            random_strength=float(cfg.random_strength),
            feed_weight_mode=cfg.feed_weight_mode,
            unseen_feed_weight=float(cfg.unseen_feed_weight),
            unseen_weight_scope=cfg.unseen_weight_scope,
            sanitize_mode=sanitize_mode,
            sanitization=san_report,
            add_donor_within_cat=add_dwc,
        ),
    )
    if ex01_info is not None:
        manifest['ex01_pl'] = ex01_info
        manifest['ex01_scope'] = ex01_record
    s21.json_out(cfg.out / 'forecast_manifest.json', manifest)
    _, seal = load_forecast(cfg.out, layouts, fixture=fixture)
    s21.require(seal['val_usage'] == 'user_oof', 'forecast lost canonical user OOF lineage')

    full_refit_info = None
    if getattr(cfg, 'full_refit', False):
        med_trees = mutant_utils.cv_median_budget(
            [r['trees'] for r in records], scale=float(cfg.full_refit_scale), lo=1, hi=cfg.rounds
        )
        with TemporaryDirectory(prefix='s25-fullrefit-', dir=scratch) as name:
            rf_model, rf_scope, allowed_all, _, day2_meta = fit_full_refit(
                data, hidden, med_trees, cfg, Path(name), fixture=fixture
            )
            rf_raw = predict(rf_model, rf_scope['test'], hidden['test'], test_rows, cfg)
            rf_z = feed_z(rf_raw, test.left, test.length).astype(np.float32)
            del rf_model
            gc.collect()
        full_refit_info = mutant_utils.publish_fullrefit_outputs(
            cfg.out,
            test,
            test_prediction.astype(np.float32),
            rf_z,
            arm='s25_catboost_yetirank_stage2',
            refit_budget=dict(trees=int(med_trees), cv_fold_trees=[r['trees'] for r in records], scale=float(cfg.full_refit_scale)),
            fit_feeds=int(len(allowed_all)),
            val_label_rows=int(val.length[allowed_all].sum()),
            fixture=fixture,
            extra_meta=day2_meta,
        )
        print('S25_FULL_REFIT_DONE', full_refit_info, flush=True)

    report = dict(
        status='COMPLETE', fixture=fixture, loss=cfg.loss,
        cat_eval_metric=getattr(cfg, 'cat_eval_metric', 'NDCG:top=300;type=Base'),
        seed=cfg.seed, anchored=bool(cfg.anchored),
        anchor_scale=float(getattr(cfg, 'anchor_scale', 0.70)),
        outer_refit_scale=float(getattr(cfg, 'outer_refit_scale', 1.10)),
        l2_leaf_reg=float(cfg.l2_leaf_reg), random_strength=float(cfg.random_strength),
        feed_weight_mode=cfg.feed_weight_mode, unseen_feed_weight=float(cfg.unseen_feed_weight),
        unseen_weight_scope=cfg.unseen_weight_scope,
        sanitize_mode=sanitize_mode, sanitization=san_report, add_donor_within_cat=add_dwc,
        fullrefit_day2_weight=float(getattr(cfg, 'fullrefit_day2_weight', mutant_utils.DEFAULT_FULLREFIT_DAY2_WEIGHT)),
        fold_sha256=s21.FOLD_SHA, folds=records, ex01_pl=ex01_info, ex01_scope=ex01_record,
        full_refit=full_refit_info,
        feature_widths_before_selection=widths, hidden_dim=hidden['val'].shape[1],
        peak_rss_gib=rss_gib(), seconds=round(monotonic() - start, 3),
        forecast_manifest_sha256=seal['manifest_sha256'],
    )
    s21.json_out(cfg.out / 's25_yetirank_report.json', report)
    check_rss(cfg)
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--loss', choices=LOSSES, default='YetiRank')
    p.add_argument('--cat-eval-metric', choices=CAT_EVAL_METRICS, default='NDCG:top=300;type=Base')
    p.add_argument('--seed', type=int, default=202)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--gpu-ram-part', type=float, default=.70)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--max-rss-gib', type=float, default=25.0)
    p.add_argument('--rows-per-block', type=int, default=16384)
    p.add_argument('--rounds', type=int, default=700)
    p.add_argument('--depth', type=int, default=6)
    p.add_argument('--tree-lr', type=float, default=.035)
    p.add_argument('--l2-leaf-reg', type=float, default=20.0)
    p.add_argument('--random-strength', type=float, default=1.5)
    p.add_argument('--rsm', type=float, default=0.45, help='CPU CatBoost feature subsampling ratio')
    p.add_argument('--tree-patience', type=int, default=150)
    p.add_argument('--outer-refit-scale', type=float, default=1.10,
                   help='Refit each fold on all 4 folds at scale*best_trees (0 disables)')
    p.add_argument('--watch-fraction', type=float, default=.20)
    p.add_argument('--stock-select-top', type=int, default=350)
    p.add_argument('--val-stock-columns', type=int, default=0)
    p.add_argument('--anchor-exclude', default='')
    anchor_grp = p.add_mutually_exclusive_group()
    anchor_grp.add_argument('--anchored', dest='anchored', action='store_true', default=True,
                            help='Initialize CatBoost Pool baseline=anchor_scale*anchor and add back on predict (default: ON)')
    anchor_grp.add_argument('--no-anchored', dest='anchored', action='store_false',
                            help='Disable Stage-1 anchor baseline residual mode')
    p.add_argument('--anchor-scale', type=float, default=0.70, help='Damped baseline scale for RES07 residual mode')
    p.add_argument('--feed-weight-mode', choices=('uniform', 'inv_len', 'inv_sqrt_len'), default='uniform')
    p.add_argument('--unseen-feed-weight', type=float, default=1.0)
    p.add_argument('--unseen-weight-scope', choices=('long_unseen', 'all_unseen', 'hard_long_unseen50'), default='long_unseen')
    p.add_argument('--also-export-ex01', action='store_true',
                   help='Train isolated EX01={0,1} scope strictly on folds [2,3,4] and export test_pl_v4_s25_ex01.npy + _meta.json')
    p.add_argument('--ex01-s25-weight', type=float, default=0.65)
    p.add_argument('--full-refit', action='store_true',
                   help='After canonical 5-fold OOF finishes untouched, refit 100%%-Val at CV-median trees for Test')
    p.add_argument('--full-refit-scale', type=float, default=1.0)
    p.add_argument('--fullrefit-day2-weight', type=float, default=1.40,
                   help='Recency weight multiplier for Day-2 Val feeds strictly inside --full-refit (1.0=uniform)')
    p.add_argument('--sanitize-mode', choices=('none', 'tier1', 'tier1_louz', 'tier12_louz'), default='tier1_louz')
    p.add_argument('--add-donor-within-cat', dest='add_donor_within_cat', action='store_true', default=True)
    p.add_argument('--no-donor-within-cat', dest='add_donor_within_cat', action='store_false')
    p.add_argument('--competition-root', type=Path)
    p.add_argument('--pack-vt', type=Path)
    p.add_argument('--novelty', type=Path)
    p.add_argument('--s18-stock-root', type=Path)
    p.add_argument('--s18-source', type=Path)
    p.add_argument('--lou-hist-panel', type=Path)
    p.add_argument('--extra-panels', nargs='+', default=[])
    p.add_argument('--extra-panel-npzs', action='append', default=[],
                   help='Comma/semicolon-separated (or repeatable) arbitrary aligned extra NPZ panels')
    p.add_argument('--drop-extra-cols', action='append', default=[],
                   help='Comma-separated (or repeatable) column names to exclude from extra panels (e.g. high-KS cols)')
    p.add_argument('--score-dir', '--stage1-forecasts', action='append', default=[])
    p.add_argument('--hidden-npz', action='append', default=[])
    p.add_argument('--donor-conf-feats', action='store_true')
    p.add_argument('--include-full-s13', action='store_true')
    p.add_argument('--rich-competition', action='store_true')
    p.add_argument('--latest-only', action='store_true')
    p.add_argument('--scratch', type=Path, default=Path(os.environ.get('TMPDIR') or os.environ.get('TEMP') or '/tmp'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--fixture', action='store_true')
    return p


def main():
    cfg = parser().parse_args()
    s21.require(1 <= cfg.threads <= 16 and 1 <= cfg.depth <= 8 and 0 < cfg.gpu_ram_part <= .80
                and 0 < cfg.max_rss_gib <= 26 and 1 <= cfg.rows_per_block <= 32768 and cfg.rounds >= 1
                and cfg.tree_patience >= 1 and 0.05 <= cfg.watch_fraction <= 0.40 and cfg.tree_lr > 0.
                and cfg.l2_leaf_reg > 0. and cfg.random_strength >= 0.
                and 0.0 <= cfg.anchor_scale <= 2.0 and 0.0 <= cfg.outer_refit_scale <= 2.0
                and 0.05 <= cfg.rsm <= 1.0
                and 0.25 <= cfg.unseen_feed_weight <= 10.0 and 0.25 <= cfg.full_refit_scale <= 2.0
                and 0.25 <= cfg.fullrefit_day2_weight <= 10.0
                and 0.0 < cfg.ex01_s25_weight <= 1.0
                and cfg.stock_select_top >= 1 and cfg.val_stock_columns >= 0, 'invalid S25 resources or model settings')
    s21.require(not cfg.out.exists(), 'S25 requires a fresh output directory')
    cfg.out.mkdir(parents=True)
    cfg.scratch.mkdir(parents=True, exist_ok=True)
    if cfg.device == 'cpu':
        s21.configure_cpu_limits(cfg.threads)
    with TemporaryDirectory(prefix='s25-stage2-', dir=cfg.scratch) as name:
        scratch = Path(name)
        if cfg.fixture:
            s21.require(cfg.device == 'cpu', 'the S25 fixture is CPU-only')
            cfg.rounds = min(cfg.rounds, 16)
            cfg.stock_select_top = min(cfg.stock_select_top, 12)
            cfg.latest_only = True
            cans, _, scores, extras, extra_col_names, hidden, hidden_receipts, stock, panels, folds = s21.make_fixture_dataset(
                scratch, stock_width=24, hidden_dim_each=65, hidden_count=4)
            if getattr(cfg, 'extra_panel_npzs', None):
                extras, panels, extra_col_names = mutant_utils.load_extra_panel_npzs(
                    cfg.extra_panel_npzs,
                    {s: c.layout for s, c in cans.items()},
                    existing_extras=extras,
                    existing_col_names=extra_col_names,
                    existing_receipts=panels,
                    drop_cols=getattr(cfg, 'drop_extra_cols', None),
                )
        else:
            required = (cfg.competition_root, cfg.pack_vt, cfg.novelty, cfg.s18_stock_root, cfg.s18_source,
                        cfg.score_dir, cfg.hidden_npz)
            s21.require(all(required), 'provide the sealed raw, Pack2, novelty, stock, Stage-1 forecasts and hidden panels')
            s21.require(s21.sha(cfg.novelty) == s21.NOVEL_SHA, 'novelty differs from the frozen source')
            layouts = {s: s21.read_layout(cfg.competition_root, s) for s in ('val', 'test')}
            folds = s21.official_folds(layouts['val'])
            scores = s19.stage1_inputs(cfg.score_dir, layouts, ())
            cans = {s: candidates_io.read_candidates(cfg.competition_root, cfg.pack_vt, cfg.novelty, s, lo)
                    for s, lo in layouts.items()}
            extras, panels, extra_col_names = s21.load_extra_panels_with_names(
                cfg.extra_panels,
                cfg.lou_hist_panel,
                layouts,
                extra_panel_npzs=cfg.extra_panel_npzs,
                drop_extra_cols=cfg.drop_extra_cols,
            )
            hidden, hidden_receipts, _ = s21.load_hidden_panels(cfg.hidden_npz, layouts)
            stock = s19.project_stock(cfg.s18_stock_root, cfg.s18_source, layouts, scratch, max_wide=0,
                                      max_val=cfg.val_stock_columns, stage_files=False, include_full_s13=cfg.include_full_s13)
            panels['s18_stock'] = dict(pins=s19.S18_PINS, source_sha256=s21.sha(cfg.s18_source), stock_columns=stock[1])
        train(cans, scores, extras, extra_col_names, hidden, hidden_receipts, stock, panels, folds, cfg, scratch, fixture=cfg.fixture)


if __name__ == '__main__':
    main()
