"""Fine-tune a sealed Stage1V2 EMA with canonical five-fold user OOF and Phys24."""

import argparse
from copy import deepcopy
import gc
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel

import export_stage1v2_train_teacher as train_export
import export_stage1v2_vt_and_hidden as vt
from n44_packed_stage2_pl import ALL_FOLDS, FOLD_SHA, KIND, manifest_path, packed_scope
from s6_clean_data import compute_ndcg_per_feed
from s18_final_blender import official_folds, read_layout
import ultra_train_v4_stage1v2 as trainer
from ultra_v2_export import json_file, save_forecast, sha


HERE = Path(__file__).resolve().parent
REPORT = 'valft_report.json'
SPLITS = ('val', 'test')
DUAL_TEMPERATURE = .60
require = trainer.require
STAGING_FILES = (
    'train_stage1v2_valft_oof_0512.py', 'ultra_train_v4_stage1v2_gen3.py', 'ultra_train_v4_stage1v2.py',
    'ultra_train_v4_stage1v2_legacy.py',
    'ultra_train_v3_t4_gen3.py', 'ultra_train_v3.py', 'ultra_train_v3_t4.py', 'ultra_train_v2.py',
    'export_stage1v2_vt_and_hidden.py', 'export_stage1v2_train_teacher.py', 'build_clean_gen2_teacher.py',
    'pack_clean_test_pl_0512.py', 'n44_packed_stage2_pl.py', 'ultra_v2_export.py', 'ultra_v2_posttrain.py',
    'ultra_stage1_v2_patch.py', 'ultra_cf_bridge.py', 'cold_cf_online.py', 'v4_mono_full.py',
    'eval_slot1_slot2_0412.py', 'd1_d2_metrics_0312.py', 's18_final_blender.py', 'n40_blend_ops.py',
    's15_feat_io.py', 's6_clean_data.py',
)


def clicks_objective(logits, clicks, mask):
    """ListNet and LambdaNDCG each contribute one normalized loss per feed."""
    scores = logits.float().masked_fill(~mask, -torch.inf)
    mass = clicks.float().masked_fill(~mask, 0.)
    count = mass.sum(1, keepdim=True)
    logp = scores.log_softmax(1).masked_fill(~mask, 0.)
    listnet = -(logp * mass / count.clamp_min(1.)).sum(1)

    # Lambda weights are computed at the current, detached hard ranks.
    ranks = scores.detach().argsort(dim=1, descending=True, stable=True).argsort(dim=1)
    discounts = 1. / torch.log2(ranks.float() + 2.)
    ideal = (1. / torch.log2(torch.arange(scores.shape[1], device=scores.device).float() + 2.)).cumsum(0)
    idcg = ideal[(count.squeeze(1).long() - 1).clamp_min(0)]
    pairs = (mass > 0)[:, :, None] & (mass == 0)[:, None, :] & mask[:, None, :]
    weighting = (discounts[:, :, None] - discounts[:, None, :]).abs() / idcg[:, None, None]
    weighting = weighting.masked_fill(~pairs, 0.)
    finite = scores.masked_fill(~mask, 0.)
    terms = F.softplus(finite[:, None, :] - finite[:, :, None]) * weighting
    lambdas = terms.sum((1, 2)) / weighting.sum((1, 2)).clamp_min(1.e-8)
    return (.5 * (listnet + lambdas)).mean()


def target_kl(logits, target, mask):
    logp = logits.float().masked_fill(~mask, -torch.inf).log_softmax(1).masked_fill(~mask, 0.)
    logq = target.clamp_min(1.e-30).log()
    return (target * (logq - logp)).sum(1).mean()


def dual_log_probability(click, teacher, mask):
    """Log of the registered equal blend of the two T=.60 per-feed distributions."""
    count = mask.sum(1, keepdim=True).clamp_min(1)

    def logp(logits):
        logits = logits.float().masked_fill(~mask, 0.)
        centered = (logits - logits.sum(1, keepdim=True) / count).masked_fill(~mask, 0.)
        var = centered.square().sum(1, keepdim=True) / count
        z = centered / torch.where(var > 1.e-16, var.clamp_min(1.e-16).sqrt(), 1.)
        return (z / DUAL_TEMPERATURE).masked_fill(~mask, -torch.inf).log_softmax(1).masked_fill(~mask, 0.)

    return (torch.logaddexp(logp(click), logp(teacher)) - math.log(2.)).masked_fill(~mask, 0.)


def valft_scores(model, batch, table, phys, head):
    dual = head == 'dual'
    click, teacher, _, _ = model.forward_eval(batch, table, phys=phys, need_teacher=dual)
    if not dual:
        return click
    require(teacher is not None, 'dual ValFT requires both forecast heads')
    return dual_log_probability(click, teacher, batch['c_mask'])


def row_indices(offsets, ids):
    lengths = np.diff(offsets)[ids]
    first = np.r_[0, np.cumsum(lengths[:-1])]
    return np.repeat(offsets[ids] - first, lengths) + np.arange(int(lengths.sum()))


def batch_tensor(context, split, ids, device, model):
    entry = context.views[split]
    view = entry['view']
    offsets = view['c_off']
    batch, table = trainer.stage_eval_batch(context.runtime, view, ids, entry['table'], context.cf, device, split)
    require(not (set(trainer.SUPERVISED_FIELDS) & batch.keys()), 'supervised columns reached the ranking model')
    phys = trainer.padded_physics(context.phys[split], offsets[ids], np.diff(offsets)[ids], batch['c_mask'],
                                  context.scales, model.phys_adapter.feed_z)
    return batch, table, phys


def padded_values(values, offsets, ids, shape, device):
    out = np.zeros(shape, np.float32)
    for row, i in enumerate(ids):
        value = values[offsets[i]:offsets[i + 1]]
        out[row, :len(value)] = value
    return torch.as_tensor(out, device=device)


def optimizer_groups(model, cfg, args):
    click, _, _ = trainer.resolve_penultimate_head(model.backbone)
    head = {id(p) for item in (click, model.phys_adapter, model.backbone.n31_head) for p in item.parameters()}
    top = {id(p) for layer in model.backbone.enc.layers[-2:] for p in layer.parameters()}
    frozen = {id(p) for p in model.patch.parameters()}
    for name in ('pos_bias', 'position'):
        layer = getattr(model.backbone, name, None)
        if isinstance(layer, torch.nn.Module):
            frozen.update(id(p) for p in layer.parameters())
    groups = {'head_phys': [], 'backbone': []}
    for p in model.parameters():
        pid = id(p)
        active = pid not in frozen and (args.unfreeze_mode == 'full' or pid in head or pid in top)
        p.requires_grad_(active)
        if active:
            groups['head_phys' if pid in head else 'backbone'].append(p)
    require(all(groups.values()) and len(model.backbone.enc.layers) == cfg.layers, 'unexpected Stage1V2 model partition')
    return [{'params': items, 'lr': args.lr * (1. if key == 'head_phys' else args.backbone_lr_ratio), 'name': key}
            for key, items in groups.items()]


def train_batches(view, ids, size, rng):
    lengths = np.diff(view['c_off'])
    histories = np.minimum(np.diff(view['h_off']), 256)
    shuffled = rng.permutation(ids)
    batches = []
    for i in range(0, len(shuffled), 8 * size):
        block = shuffled[i:i + 8 * size]
        block = block[np.lexsort((lengths[block], histories[block] // 32))]
        batches.extend(block[j:j + size] for j in range(0, len(block), size))
    return [batches[i] for i in rng.permutation(len(batches))]


@torch.inference_mode()
def predict(model, context, split, ids, args, device):
    model.eval()
    view = context.views[split]['view']
    offset = view['c_off']
    lengths = np.diff(offset)
    ids = ids[np.lexsort((lengths[ids], np.diff(view['h_off'])[ids] // 32))]
    result = np.full(int(offset[-1]), np.nan, np.float32)
    for i in range(0, len(ids), args.score_batch):
        part = ids[i:i + args.score_batch]
        batch, table, phys = batch_tensor(context, split, part, device, model)
        with trainer.autocast_ctx(device, context.precision):
            logits = valft_scores(model, batch, table, phys, args.valft_head)
        scores = logits.float()[batch['c_mask']].cpu().numpy()
        require(np.isfinite(scores).all(), f'{split}: nonfinite held forecast')
        result[row_indices(offset, part)] = scores
    require(np.isfinite(result).sum() == lengths[ids].sum(), f'{split}: incomplete held coverage')
    return result


def watch_score(native, entry):
    rows = entry['order'][np.isfinite(native[entry['order']])]
    feed = entry['feed'][rows]
    left = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
    y = entry['view']['c_y'][rows]
    ndcg = compute_ndcg_per_feed(native[rows], y, left, np.diff(np.r_[left, len(rows)]))
    require(np.isfinite(ndcg).any(), 'watch selection requires held watch clicks')
    return float(np.nanmean(ndcg))


def grouped_watch(pool, users, fraction, rng):
    population = np.unique(users[pool])
    require(len(population) >= 2, 'watch split requires at least two fit users')
    count = min(len(population) - 1, max(1, round(fraction * len(population))))
    chosen = rng.choice(population, size=count, replace=False)
    watch = np.isin(users[pool], chosen)
    return pool[~watch], pool[watch]


def scope_digest(users):
    return hashlib.sha256(np.unique(users).astype('<i8', copy=False).tobytes()).hexdigest()


def fit(context, args, device, fit_ids, watch_ids, seed, epochs, pl):
    model = deepcopy(context.ranker)
    groups = optimizer_groups(model, context.cfg, args)
    params = [p for group in groups for p in group['params']]
    anchor = [p.detach().clone() for p in params] if args.anchor_l2 else None
    anchor_size = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(groups, weight_decay=.01, fused=device.type == 'cuda')
    total = math.ceil(len(fit_ids) / args.batch_size) * epochs
    warm = min(max(1, math.ceil(.05 * total)), total - 1)

    def cosine(step):
        phase = min(1., max(0., (step - warm) / max(1, total - warm)))
        return min(1., (step + 1) / max(1, warm)) * .5 * (1. + math.cos(math.pi * phase))

    lr = torch.optim.lr_scheduler.LambdaLR(opt, cosine)
    scaler = torch.amp.GradScaler('cuda', init_scale=128., growth_interval=200, enabled=context.precision == 'fp16')
    ema = AveragedModel(model, multi_avg_fn=trainer.get_ema_multi_avg_fn(args.ema_decay), use_buffers=True)
    ema.update_parameters(model)
    val = context.views['val']['view']
    test = context.views['test']['view']
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    tests = np.arange(len(test['feed_id']))
    losses, norm_high, updates, pl_updates, watch_metrics = [], 0., 0, 0, []
    gen_values = []
    fp16_retries = 0

    def backward(split, ids, own_targets, factor):
        view = context.views[split]['view']
        for start in range(0, len(ids), args.micro):
            part = ids[start:start + args.micro]
            batch, compact, phys = batch_tensor(context, split, part, device, model)
            mask = batch['c_mask']
            y = padded_values(own_targets, view['c_off'], part, mask.shape, device)
            gen = None
            with trainer.autocast_ctx(device, context.precision):
                logits = valft_scores(model, batch, compact, phys, args.valft_head)
                if split == 'val' and args.gen_weight > 0.:
                    require(getattr(model.backbone, '_gen', None) is not None, 'native GEN history state missing')
                    gen = model.backbone.gen_loss(batch)
            loss = clicks_objective(logits, y, mask) if split == 'val' else target_kl(logits, y, mask)
            if gen is not None:
                gen_values.append(float(gen.detach()))
                loss = loss + args.gen_weight * gen
            value = float(loss.detach())
            require(math.isfinite(value), f'{split}: nonfinite ValFT loss')
            scaler.scale(loss * (factor * len(part) / len(ids))).backward()
            for name in ('_gen', '_hstates', 'aux_out', 'teacher_out'):
                if hasattr(model.backbone, name):
                    setattr(model.backbone, name, None)
            if split == 'val':
                losses.append(value)

    for epoch in range(epochs):
        model.train()
        plan = train_batches(val, fit_ids, args.batch_size, rng)
        pl_plan = train_batches(test, tests, args.batch_size, rng) if pl is not None else ()
        for i, ids in enumerate(plan):
            pl_ids = pl_plan[(i // args.pl_every) % len(pl_plan)] if pl_plan and i % args.pl_every == 0 else None
            scaling = scaler.is_enabled()
            rng_before = trainer._snapshot_rng(device) if scaling else None
            losses_before, gen_before = len(losses), len(gen_values)
            for attempt in range(8 if scaling else 1):
                if attempt:
                    trainer._restore_rng(rng_before, device)
                    del losses[losses_before:]
                    del gen_values[gen_before:]
                opt.zero_grad(set_to_none=True)
                backward('val', ids, val['c_y'], 1.)
                if pl_ids is not None:
                    backward('test', pl_ids, pl.target, args.pl_weight)
                if anchor is not None:
                    penalty = sum((p - initial).square().sum() for p, initial in zip(params, anchor, strict=True)) / anchor_size
                    scaler.scale(args.anchor_l2 * penalty).backward()
                scaler.unscale_(opt)
                norm = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=not scaling))
                if math.isfinite(norm):
                    scaler.step(opt)
                    scaler.update()
                    break
                # unscale_ has recorded the overflow. Lower the scale and replay the same logical batch.
                scaler.update(new_scale=scaler.get_scale() * .5)
                fp16_retries += 1
            else:
                raise FloatingPointError('ValFT FP16 still overflows after replaying a logical batch')
            norm_high = max(norm_high, norm)
            pl_updates += int(pl_ids is not None)
            lr.step()
            ema.update_parameters(model)
            updates += 1
        if watch_ids is not None:
            watch_metrics.append(watch_score(predict(ema.module, context, 'val', watch_ids, args, device), context.views['val']))
    require(updates == total and norm_high > 0. and max(lr.get_last_lr()) == 0., 'ValFT training census, grad or cooldown differs')
    backbone_head = trainer.resolve_penultimate_head(context.ranker.backbone)[0].weight
    valft_head = trainer.resolve_penultimate_head(ema.module.backbone)[0].weight
    head_delta = float((valft_head.detach() - backbone_head.detach()).abs().max())
    require(updates == total and norm_high > 0. and head_delta > 0. and max(lr.get_last_lr()) == 0.,
            'ValFT did not complete its cosine schedule or change the EMA click head')
    teacher_delta = None
    if args.valft_head == 'dual':
        old_teacher = context.ranker.backbone.n31_head.teacher.out.weight
        new_teacher = ema.module.backbone.n31_head.teacher.out.weight
        teacher_delta = float((new_teacher.detach() - old_teacher.detach()).abs().max())
        require(teacher_delta > 0., 'dual ValFT did not update the EMA teacher head')
    report = dict(epochs=epochs, updates=updates, pl_updates=pl_updates, watch_ndcg=watch_metrics,
                  min_loss=min(losses), max_loss=max(losses), max_grad_before_clip=norm_high,
                  ema_click_head_max_abs_delta=head_delta, final_lr=lr.get_last_lr(),
                  ema_teacher_head_max_abs_delta=teacher_delta, gen_microbatches=len(gen_values),
                  mean_val_gen_loss=float(np.mean(gen_values)) if gen_values else None,
                  fp16_retries=fp16_retries,
                  trained_parameters={g['name']: sum(p.numel() for p in g['params']) for g in groups})
    return ema.module, report


def open_pl(args, views, *, fixture=False):
    if args.test_pl_file is None:
        return None, None
    from n44_test_pl import CANON, TEST_FEEDS, vector

    file = manifest_path(args.test_pl_file)
    digest = args.test_pl_sha.lower()
    require(sha(file) == digest, 'Test-PL manifest SHA changed')
    doc = json.loads(file.read_bytes())
    require(doc.get('source_kind') == KIND and doc.get('mode') == 'ex01',
            'canonical user OOF accepts only packed EX01 Test-PL; full5 saw held Val labels')
    scope, excluded = packed_scope(doc, True)
    test = views['test']
    order, view = test['order'], test['view']
    n, key = CANON['test']
    require(doc.get('fixture', False) is fixture and doc.get('rows') == n and doc.get('feeds') == TEST_FEEDS
            and len(view['feed_id']) == TEST_FEEDS and len(order) == n and len(np.unique(order)) == n
            and int(order.min()) == 0 and int(order.max()) == n - 1
            and doc.get('keys_sha256') == key == trainer.key_sha(test['feed'][order], test['item'][order])
            and np.array_equal(view['item_id'], test['item'])
            and np.array_equal(np.repeat(view['feed_id'], np.diff(view['c_off'])), test['feed']),
            'Test-PL target does not cover the exact canonical Test keyset')
    target = np.empty(n, np.float32)
    target[order] = vector(file.parent, doc['targets'], n)
    require((target > 0.).all() and np.allclose(np.add.reduceat(target, view['c_off'][:-1]), 1., atol=2.e-6, rtol=0.),
            'Test-PL probabilities require positive unit mass per feed')
    signed = dict(scope=scope, excluded_folds=excluded, fit_folds=doc['fit_folds'],
                  manifest_sha256=digest, vector_sha256=doc['targets']['sha256'])
    return SimpleNamespace(target=target), signed


def fold_vectors(context, layouts, fixture):
    val = layouts['val']
    if fixture:
        fold = ((val.user.astype(np.uint64) * np.uint64(11400714819323198485) >> np.uint64(40)) % 5).astype(np.int32)
    else:
        fold = official_folds(val)
    for split, layout in layouts.items():
        entry = context.views[split]
        for field, canonical in zip(('feed', 'item'), layout.keys, strict=True):
            require(np.array_equal(entry[field][entry['order']], canonical), f'{split}: canonical keys disagree with native view')
    v = context.views['val']
    require(np.array_equal(v['view']['c_y'][v['order']], val.y), 'native Val targets differ from the canonical labels')
    idx = np.searchsorted(val.feed[val.left], v['view']['feed_id'])
    require(np.array_equal(val.feed[val.left[idx]], v['view']['feed_id']), 'native Val feed lookup failed')
    native = fold[idx]
    require(np.array_equal(native, v['folds']) and np.array_equal(np.unique(native), ALL_FOLDS), 'native canonical user folds differ')
    return fold, native, val.user[idx]


def case_metrics(layouts, folds, baseline, adapted):
    v, t = (layouts[split] for split in SPLITS)
    before, after = (compute_ndcg_per_feed(x, v.y, v.left, v.length) for x in (baseline, adapted))
    a = v.latest & (v.user > 0) & ~np.isin(v.user, t.user) & np.isfinite(before) & np.isfinite(after)
    b = a & (folds < 2)
    day = (v.ts - v.ts.min()) // 86400
    result = {}
    for key, use in (('A_disjoint', a), ('Oracle_B', b), ('Day2_B', b & (day == 2))):
        base = float(before[use].mean()) if use.any() else None
        new = float(after[use].mean()) if use.any() else None
        result[key] = dict(feeds=int(use.sum()), pretrained=base, valft=new, delta=(new - base if base is not None else None))
    return result


def output_scores(path, keys, scores):
    require(all(len(k) == len(scores) for k in keys) and np.isfinite(scores).all(), 'forecast contains missing or nonfinite rows')
    scores = scores.astype(np.float32, copy=False)
    save_forecast(path, keys, scores)
    return dict(file=path.name, sha256=sha(path), rows=len(scores), keys_sha256=trainer.key_sha(*keys))


def run(context, layouts, out, args, device, *, fixture=False):
    started = monotonic()
    base = context.ranker
    require(base.phys_adapter is not None and context.scales is not None and context.phys is not None,
            'ValFT requires a checkpoint with bound PhysAdapter24, PhysScaler and canonical panels')
    require(context.seal['checkpoint_epoch_complete'], 'ValFT requires a clean, completed Stage1V2 epoch checkpoint')
    scales = tuple(t.detach().clone() for t in context.scales)
    scaler_hash = hashlib.sha256(b''.join(t.cpu().numpy().tobytes() for t in scales)).hexdigest()
    fold, fold_native, users = fold_vectors(context, layouts, fixture)
    val, test = (context.views[split] for split in SPLITS)
    y = val['view']['c_y']
    offsets = val['view']['c_off']
    clicked = np.add.reduceat(y, offsets[:-1])
    eligible = (clicked > 0) & (clicked < np.diff(offsets))
    baseline = predict(base, context, 'val', np.arange(len(offsets) - 1), args, device)[val['order']]
    baseline_pos = vt.probe_positions(base, context.runtime, context.views, context.cf, device, context.precision,
                                      context.phys, context.scales, need_teacher=args.valft_head == 'dual')
    oof = np.full(len(y), np.nan, np.float32)
    test_sum = np.zeros(len(test['item']), np.float64)
    test_ids = np.arange(len(test['view']['feed_id']))
    pl, pl_seal = open_pl(args, context.views, fixture=fixture)
    receipts, fold_test = [], {}

    def run_scope(excluded):
        seed = args.seed + sum(1 << x for x in excluded)
        admitted = [i for i in ALL_FOLDS if i not in excluded]
        pool = np.flatnonzero(np.isin(fold_native, admitted) & eligible)
        held = np.flatnonzero(np.isin(fold_native, excluded))
        tune, watch = grouped_watch(pool, users, args.watch_frac, np.random.default_rng(seed))
        require(not np.intersect1d(users[held], users[pool]).size and not np.intersect1d(users[tune], users[watch]).size,
                'held or watch users entered a forbidden training slice')
        # Watch labels must stay isolated even from a Stage-2 teacher fit on the outer pool.
        selected, trial = fit(context, args, device, tune, watch, seed, args.epochs, None)
        chosen_epochs = 1 + int(np.argmax(trial['watch_ndcg']))
        del selected
        allowed_pl = pl if pl_seal is not None and set(excluded) <= set(pl_seal['excluded_folds']) else None
        fitted, refit = fit(context, args, device, pool, None, seed, chosen_epochs, allowed_pl)
        probes = vt.probe_positions(fitted, context.runtime, context.views, context.cf, device, context.precision,
                                     context.phys, context.scales, need_teacher=args.valft_head == 'dual')
        require(all(torch.equal(t, saved) for t, saved in zip(context.scales, scales, strict=True)), 'checkpoint PhysScaler was changed')
        v = predict(fitted, context, 'val', held, args, device)
        t = predict(fitted, context, 'test', test_ids, args, device)[test['order']]
        del fitted
        gc.collect()
        receipt = dict(excluded=list(excluded), fit_folds=admitted, fit_feeds=len(pool), watch_feeds=len(watch),
                       inner_train_feeds=len(tune), held_feeds=len(held), held_rows=int(np.isfinite(v).sum()),
                       fit_users_sha256=scope_digest(users[pool]), held_users_sha256=scope_digest(users[held]),
                       watch_users_sha256=scope_digest(users[watch]), inner_train_users_sha256=scope_digest(users[tune]),
                       disjoint_users=True, val_label_rows=int(np.diff(offsets)[pool].sum()), best_epoch=chosen_epochs,
                       watch=trial, refit=refit, position_probe_max_abs_diff=probes, phys_scaler_sha256=scaler_hash,
                       used_pl=allowed_pl is not None, test_labels_read=False)
        print('VALFT_SCOPE_PASS', '+'.join(map(str, excluded)), 'epoch', chosen_epochs,
              'updates', refit['updates'], 'PL', refit['pl_updates'], 'seconds', round(monotonic() - started, 1), flush=True)
        return v, t, receipt

    for held_fold in ALL_FOLDS:
        v, t, report = run_scope((held_fold,))
        keep = np.isfinite(v)
        require(not np.any(np.isfinite(oof[keep])), 'canonical OOF rows overlap')
        oof[keep] = v[keep]
        test_sum += np.exp(t, dtype=np.float64) if args.valft_head == 'dual' else t
        receipts.append(report)
        if args.save_per_fold_test:
            fold_test[str(held_fold)] = output_scores(out / f'test_scores_ex{held_fold}.npz', layouts['test'].keys, t)

    oof = oof[val['order']]
    test_average = test_sum / len(ALL_FOLDS)
    if args.valft_head == 'dual':
        test_average = np.log(test_average)
    predictions = {'val': output_scores(out / 'val_scores.npz', layouts['val'].keys, oof),
                   'test': output_scores(out / 'test_scores.npz', layouts['test'].keys, test_average)}
    pair = None
    if args.save_ex01:
        v, t, pair = run_scope((0, 1))
        native_rows = val['order'][np.isfinite(v[val['order']])]
        pair['held_val'] = output_scores(out / 'val_scores_ex01.npz', (val['feed'][native_rows], val['item'][native_rows]), v[native_rows])
        pair['test'] = output_scores(out / 'test_scores_ex01.npz', layouts['test'].keys, t)

    scope_reports = receipts + ([pair] if pair is not None else [])
    updates = sum(s[k]['updates'] for s in scope_reports for k in ('watch', 'refit'))
    manifest = dict(status='COMPLETE', stage='val_oof', arm=context.seal['arm'], model_size=context.seal['model_size'],
                    fixture=fixture, slot_policy='slot1_clean', external_teacher=False, external_pack_fraction=0.,
                    test_labels_read=False, valft_input=True, training_complete=True, training_updates_on_val=updates,
                    val_labels_used_in_pipeline=int(np.diff(offsets)[eligible].sum()), fold_sha256=FOLD_SHA,
                    checkpoint_sha256=context.seal['checkpoint_sha256'], predictions=predictions,
                    valft_head=args.valft_head, score_variant='dual_equal_probability_t060' if args.valft_head == 'dual' else 'click_only',
                    phys_scaler_sha256=scaler_hash, phys_vt_sha256=context.pins, test_pl=pl_seal,
                    outer_folds=[{key: part[key] for key in ('excluded','fit_folds','fit_users_sha256','held_users_sha256',
                                                             'watch_users_sha256','inner_train_users_sha256','used_pl')}
                                 for part in receipts])
    json_file(out / 'forecast_manifest.json', manifest)
    result = dict(status='COMPLETE', fixture=fixture, metrics=case_metrics(layouts, fold, baseline, oof), folds=receipts,
                  ex01=pair, per_fold_test=fold_test, baseline_position_probe_max_abs_diff=baseline_pos,
                  forecast_manifest_sha256=sha(out / 'forecast_manifest.json'), external_teacher=False,
                  external_pack_fraction=0., test_labels_read=False, precision=context.precision,
                  hyperparameters={k: getattr(args, k) for k in ('lr','backbone_lr_ratio','epochs','batch_size','micro',
                                                                   'score_batch','watch_frac','anchor_l2','unfreeze_mode',
                                                                   'pl_weight','pl_every','seed','ema_decay','valft_head','gen_weight')},
                  phys_scaler_sha256=scaler_hash, chosen_after_internal_user_watch=True, peak_rss_gib=train_export.peak_rss(),
                  seconds=round(monotonic() - started, 2))
    json_file(out / REPORT, result)
    return result


def fixture_layouts(rng):
    from s18_final_blender import Layout

    uid = np.arange(1, 150, dtype=np.int64)
    the_fold = (uid.astype(np.uint64) * np.uint64(11400714819323198485) >> np.uint64(40)) % 5
    val_users = np.concatenate([uid[the_fold == f][:3] for f in ALL_FOLDS])
    val_users = np.r_[val_users, val_users[0]]
    layouts, views, phys = {}, {}, {}
    for split, start, users in (('val', 10, val_users), ('test', 110, np.arange(201, 205, dtype=np.int64))):
        n = len(users)
        view, table = trainer._fake_view(rng, list(range(start, start + n)), [5 + i % 6 for i in range(n)],
                                         [i % 7 for i in range(n)], start * 100)
        if split == 'test':
            for col in trainer.SUPERVISED_FIELDS:
                view.pop(col, None)
        entry = trainer._fake_entry(view, table)
        order = entry['order']
        y = view['c_y'][order] if split == 'val' else None
        layout = Layout(entry['feed'][order], entry['item'][order], users, np.where(np.arange(n) % 2, 172800, 0), y)
        entry['folds'] = ((users.astype(np.uint64) * np.uint64(11400714819323198485) >> np.uint64(40)) % 5).astype(np.int32)
        layouts[split], views[split] = layout, entry
        phys[split] = rng.normal(size=(len(order), 24)).astype(np.float32)
    return layouts, views, phys


def fixture_pl(root, layout, mode):
    from n44_packed_stage2_pl import PRODUCER, SCOPES

    path = root / f'test_pl_{mode}.npy'
    digest = trainer.key_sha(*layout.keys)
    scope, excluded = SCOPES[mode]
    fit_folds = [f for f in ALL_FOLDS if f not in excluded]
    np.save(path, np.repeat(1 / layout.length, layout.length).astype(np.float32), allow_pickle=False)
    pins = dict(forecast_manifest_sha256='1' * 64, val_scores_sha256='2' * 64, test_scores_sha256='3' * 64,
                scope_evidence_sha256='4' * 64, target_sha256='5' * 64, fit_folds=fit_folds)
    meta = path.with_suffix('.json')
    json_file(meta, dict(status='COMPLETE', split='test', fixture=True, source_kind=KIND, producer=PRODUCER,
                         mode=mode, scope=scope, validation_independent=mode == 'ex01', excluded_folds=list(excluded),
                         fit_folds=fit_folds, val_label_folds=fit_folds, fold_sha256=FOLD_SHA, external_teacher=False,
                         external_pack_fraction=0., test_labels_read=False, format='probabilities', temperature=1.,
                         keys_sha256=digest, rows=len(layout.feed), feeds=len(layout.left),
                         training_updates_on_val=5, val_labels_used_in_pipeline=14,
                         targets=dict(file=path.name, sha256=sha(path), dtype='float32'), lineage=dict(donors={'synthetic': pins})))
    return path, sha(meta)


def self_test(args, device):
    from unittest.mock import patch

    from eval_slot1_slot2_0412 import load_forecast
    from s18_final_blender import Layout
    from ultra_v2_export import rejects

    started = monotonic()
    rng = np.random.default_rng(51512)
    results = {}
    # One click and a padded long list were both unstable cases for raw, summed lambdas.
    logits = torch.linspace(-1., 1., 300).repeat(2, 1).requires_grad_()
    y = torch.zeros_like(logits)
    y[0, 149] = y[1, 1] = 1.
    mask = torch.arange(300)[None, :] < torch.tensor([[300], [5]])
    loss = clicks_objective(logits, y, mask)
    loss.backward()
    require(bool(torch.isfinite(logits.grad).all()) and float(logits.grad[0, 149]) < 0.
            and torch.count_nonzero(logits.grad[~mask]) == 0, 'long single-click loss or padded gradient failed')
    launcher = args.launcher or HERE / 'ultra_train_v3_t4_gen3.py'
    with TemporaryDirectory(prefix='valft-oof-proof-') as tmp, trainer.runtime_from(launcher) as hashes:
        import n44_test_pl as reader

        root = Path(tmp)
        layouts, views, phys = fixture_layouts(rng)
        lt = layouts['test']
        pins = {'test': (len(lt.feed), trainer.key_sha(*lt.keys))}
        raw_cf, _, _ = train_export.fixture_bridge(root, rng, device)
        del raw_cf.cold_bridge
        raw_cf.test = raw_cf.val = raw_cf.train
        columns = tuple(f'phys_{i:02d}' for i in range(24))
        expected = trainer.RobustScaler(np.linspace(-.2,.2,24,dtype=np.float32), np.linspace(.8,1.2,24,dtype=np.float32))
        mu, sd = np.zeros(32, np.float32), np.ones(32, np.float32)
        ex01 = fixture_pl(root, lt, 'ex01')
        full5 = fixture_pl(root, lt, 'full5')
        for arm in (train_export.ARMS[0], 'titan3_hstu_cf'):
            path, digest, parent, _ = train_export.fixture_checkpoint(root, hashes, arm, columns, expected, mu, sd, device, None)
            binding, seal, cfg, rt, model, _, _, scales, cols = vt.restore(path, digest, hashes, None, device, fixture=True)
            initial = tuple(t.clone() for t in scales)
            require(cols == columns and np.array_equal(initial[0].numpy(), expected.median)
                    and np.array_equal(initial[1].numpy(), expected.scale) and binding['model_size'] == 'd64'
                    and all(torch.equal(t, parent.state_dict()[k]) for k, t in model.state_dict().items()),
                    'PhysScaler or checkpoint EMA changed on restore')
            cf = raw_cf if cfg.cf else None
            options = SimpleNamespace(**vars(args))
            options.epochs = 2
            options.batch_size = 8
            options.micro = 4
            options.score_batch = 8
            options.save_per_fold_test = options.save_ex01 = True
            options.unfreeze_mode = 'top2_and_head' if cfg.cf else 'full'
            options.anchor_l2 = .001 if cfg.cf else 0.
            options.test_pl_file, options.test_pl_sha = ex01 if cfg.cf else (None, None)
            context = SimpleNamespace(ranker=model, seal=seal, cfg=cfg, runtime=rt, views=views, cf=cf, phys=phys,
                                      scales=scales, pins={}, precision='fp32')
            out = root / arm
            out.mkdir()
            with patch.object(reader, 'CANON', pins), patch.object(reader, 'TEST_FEEDS', len(lt.left)):
                bad = SimpleNamespace(test_pl_file=full5[0], test_pl_sha=full5[1])
                rejects(lambda: open_pl(bad, views, fixture=True), 'full5 saw held Val labels')
                receipt = run(context, layouts, out, options, device, fixture=True)
            scores, _ = load_forecast(out, layouts, fixture=True)
            parts = []
            for fold in ALL_FOLDS:
                with np.load(out / receipt['per_fold_test'][str(fold)]['file'], allow_pickle=False) as archive:
                    parts.append(archive['scores'])
            expected_test = np.mean(parts, axis=0, dtype=np.float64)
            if args.valft_head == 'dual':
                expected_test = np.log(np.mean(np.exp(parts, dtype=np.float64), axis=0))
            require(np.array_equal(scores['test'], expected_test.astype(np.float32)),
                    'Test export did not use the exact mean of the five models')
            folds = receipt['folds']
            require(len(folds) == 5 and all(f['disjoint_users'] and f['watch']['pl_updates'] == 0
                    and f['position_probe_max_abs_diff'] == {'val': 0., 'test': 0.} for f in folds)
                    and receipt['ex01']['position_probe_max_abs_diff'] == {'val': 0., 'test': 0.}
                    and all(torch.equal(a,b) for a,b in zip(initial, scales, strict=True))
                    and all(torch.equal(t, parent.state_dict()[k]) for k,t in model.state_dict().items()),
                    'OOF isolation, zero position terms, immutable pretrained EMA or PhysScaler proof failed')
            used = [f['excluded'][0] for f in folds if f['refit']['pl_updates'] > 0]
            require(used == ([0, 1] if cfg.cf else []) and bool(receipt['ex01']['refit']['pl_updates']) == cfg.cf,
                    'Test PL appeared in a scope that the teacher trained on')
            if args.valft_head == 'dual':
                require(all(f['refit']['ema_teacher_head_max_abs_delta'] > 0. and f['refit']['ema_click_head_max_abs_delta'] > 0.
                            for f in folds), 'dual fixture did not update both heads')
            if args.gen_weight > 0.:
                require(all(f['refit']['gen_microbatches'] > 0 and f['refit']['mean_val_gen_loss'] > 0. for f in folds),
                        'GEN fixture did not exercise the history objective')
            results[arm] = dict(folds=len(folds), held_rows=sum(f['held_rows'] for f in folds), updates=[f['refit']['updates'] for f in folds],
                                pos_probe=0., phys_scaler_sha256=receipt['phys_scaler_sha256'], watch_users_isolated=True,
                                preload_ema_unchanged=True, pl_in_outer_folds=used, fold_ensemble_exact=True, forecast_loader=True,
                                fixture_metrics=receipt['metrics'], max_grad=max(f['refit']['max_grad_before_clip'] for f in folds),
                                valft_head=args.valft_head, ema_decay=args.ema_decay,
                                backbone_lr_ratio=args.backbone_lr_ratio, gen_weight=args.gen_weight,
                                gen_microbatches=sum(f['refit']['gen_microbatches'] for f in folds),
                                teacher_head_updated=args.valft_head == 'dual')
            if not cfg.cf:
                entry = views['val']
                view = entry['view']
                changed = view['c_y'].copy()
                held_rows = np.repeat(entry['folds'] == 0, np.diff(view['c_off']))
                changed[held_rows] = 1. - changed[held_rows]
                changed_view = {**views, 'val': {**entry, 'view': {**view, 'c_y': changed}}}
                previous = layouts['val']
                changed_layouts = {**layouts, 'val': Layout(*previous.keys, previous.user, previous.ts, changed[entry['order']])}
                alternative = root / 'held_label_mutation'
                alternative.mkdir()
                audit = run(SimpleNamespace(**{**vars(context), 'views': changed_view}), changed_layouts, alternative,
                            options, device, fixture=True)
                require(audit['per_fold_test']['0']['sha256'] == receipt['per_fold_test']['0']['sha256'],
                        'mutating fold 0 held labels altered its fitted Test predictions')
                results[arm]['held_label_mutation_bit_exact'] = True
            del context, parent, model
            gc.collect()
    return dict(status='PASS', models=results, full5_pl_rejected=True, long_single_click_finite=True,
                script_sha256=sha(Path(__file__)), launcher_sha256=sha(launcher),
                peak_rss_gib=train_export.peak_rss(), seconds=round(monotonic() - started, 2))


def parse_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', '--ckpt', type=Path)
    parser.add_argument('--checkpoint-sha')
    parser.add_argument('--launcher', type=Path)
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--parent-manifest', type=Path)
    parser.add_argument('--phys-dir', type=Path)
    parser.add_argument('--cold-cf-bridge', type=Path)
    parser.add_argument('--cold-cf-bridge-sha')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--scopes', choices=('all5',), default='all5')
    parser.add_argument('--save-per-fold-test', action='store_true')
    parser.add_argument('--save-ex01', action='store_true')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--precision', choices=('auto','fp32','fp16','bf16'), default='auto')
    parser.add_argument('--threads', type=int, choices=range(1, 9), default=2)
    parser.add_argument('--max-rss-gib', type=float)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--micro', type=int, help='default: 16 HSTU / 32 Titan, at most the logical batch size')
    parser.add_argument('--score-batch', type=int, help='default: 32 HSTU / 64 Titan')
    parser.add_argument('--lr', type=float, default=5.e-5)
    parser.add_argument('--backbone-lr-ratio', type=float, default=.3)
    parser.add_argument('--ema-decay', type=float, default=.995)
    parser.add_argument('--valft-head', choices=('click', 'dual'), default='click', help='dual averages the two per-feed T=.60 probabilities')
    parser.add_argument('--gen-weight', type=float, default=0., help='native next-history-event loss on fitted Val users only')
    parser.add_argument('--unfreeze-mode', choices=('full', 'top2_and_head'), default='full')
    parser.add_argument('--anchor-l2', type=float, default=0.)
    parser.add_argument('--watch-frac', type=float, default=.15)
    parser.add_argument('--seed', type=int, default=51512)
    parser.add_argument('--test-pl-file', type=Path)
    parser.add_argument('--test-pl-sha')
    parser.add_argument('--pl-weight', type=float, default=.20)
    parser.add_argument('--pl-every', type=int, default=4)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument('--self-test', action='store_true')
    operation.add_argument('--staging-list', action='store_true', help='print local staging paths and SHA-256 without uploading')
    parser.add_argument('--receipt', type=Path, help='optional self-test JSON output')
    train_export.add_checkpoint_inference_args(parser)
    args = parser.parse_args()
    require(1 <= args.epochs <= 8 and 1 <= args.batch_size <= 256
            and (args.micro is None or 1 <= args.micro <= args.batch_size)
            and (args.score_batch is None or 1 <= args.score_batch <= 256)
            and 3.e-5 <= args.lr <= 1.e-4 and 0. < args.backbone_lr_ratio <= 1. and 0. < args.watch_frac < .5
            and 0. <= args.ema_decay < 1. and math.isfinite(args.gen_weight) and args.gen_weight >= 0.
            and math.isfinite(args.anchor_l2) and args.anchor_l2 >= 0. and 0. < args.pl_weight <= 1. and args.pl_every > 0
            and args.seed >= 0 and (args.test_pl_file is None) == (args.test_pl_sha is None), 'invalid ValFT settings or Test-PL pin')
    require(args.receipt is None or args.self_test, '--receipt is only for --self-test')
    return args


def main():
    args = parse_cli()
    if args.staging_list:
        staging = 'gs://bucket/code_gen3/'
        print(json.dumps({name: dict(local=str(HERE / name), destination=staging + name, sha256=sha(HERE / name))
                          for name in STAGING_FILES}, indent=2), flush=True)
        return
    device, limit = train_export.configure_export_runtime(args)
    if args.self_test:
        result = self_test(args, device)
        if args.receipt is not None:
            json_file(args.receipt, result)
        print(json.dumps(result, allow_nan=False), flush=True)
        return
    require(args.inputs and args.checkpoint and args.checkpoint_sha and args.out, 'provide --inputs, --checkpoint, --checkpoint-sha and --out')
    require(not args.out.exists(), 'ValFT requires a fresh output directory')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.stage1v2-valft-', dir=args.out.parent) as tmp:
        scratch = Path(tmp)
        pending = scratch / 'pending'
        pending.mkdir()
        with vt.evaluation_context(args, scratch, device, limit, allow_d64=True) as context:
            if args.micro is None:
                args.micro = min(args.batch_size, 16 if context.cfg.family == 'hstu' else 32)
            if args.score_batch is None:
                args.score_batch = 32 if context.cfg.family == 'hstu' else 64
            layouts = {split: read_layout(context.raw, split) for split in SPLITS}
            receipt = run(context, layouts, pending, args, device)
        pending.rename(args.out)
    print(json.dumps(dict(status='PASS', output=str(args.out), metrics=receipt['metrics'], seconds=receipt['seconds'],
                          peak_rss_gib=receipt['peak_rss_gib']), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
