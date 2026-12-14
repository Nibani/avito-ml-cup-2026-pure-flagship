"""Stage-2 tree ranking with isolated fold branches and signed Test PL artifacts."""

import argparse
import ast
import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gc
import hashlib
from importlib import import_module
from inspect import signature
from itertools import combinations, islice
import json
import mmap
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from types import ModuleType
from unittest.mock import patch
import zlib

_HERE = str(Path(__file__).resolve().parent)
if _HERE in sys.path:
    sys.path.remove(_HERE)
sys.path.insert(0, _HERE)
_DIAG21_PARENT = str(Path(__file__).resolve().parents[1])
if _DIAG21_PARENT not in sys.path:
    sys.path.append(_DIAG21_PARENT)

import numba as nb
import numpy as np
import polars as pl
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

import stage2_mutant_utils as mutant_utils
from n40_blend_ops import probabilities
from s15_feat_io import CANON, key_sha, sha
from s18_final_blender import (FOLD_SHA, FOLDS, NOVEL_SHA, Layout, ab_result, check_folds, inputs_from, json_out,
                               official_folds, read_layout, require, val_masks)
from s19_listwise_reranker import (SCOPE_FILE, Candidates, Prediction, check_upstreams, descriptor, fixture_split, load_entry_panels, load_scoped,
                                  local_limit, panels, per_score, read_candidates, read_scores, specs,
                                  write_fixture_forecast, write_legacy_nested)
from s6_clean_data import compute_ndcg_per_feed, feed_z


SEED = 193011
N46 = ('anchor_cat_z', 'dup90_anchor_delta', 'dup80_anchor_delta', 'f2_other_anchor_mean')
RICH_COMP = (
    'rc_rank_in_cat',
    'rc_anchor_minus_best_same_cat_other',
    'rc_anchor_minus_2nd_best_feed',
    'rc_cat_cnt_top10',
    'rc_is_top1_in_cat',
    'rc_max_emb_cos_higher_anchor',
    'rc_mean_emb_cos_top5_anchor',
    'rc_max_emb_cos_same_cat_higher',
)
CAT_TREES = {'cat_yetirank':'YetiRank', 'cat_querysoftmax':'QuerySoftMax', 'cat_full_querysoftmax':'QuerySoftMax'}
LGBM_TREES = {'lgbm_lambdarank':'lambdarank', 'lgbm_rank_xendcg':'rank_xendcg', 'lgbm_full_lambdarank':'lambdarank'}
XGB_TREES = {'xgb_rank_ndcg':'rank:ndcg', 'xgb_rank_pairwise':'rank:pairwise', 'xgb_full_ndcg':'rank:ndcg'}
TREES = ('cat_yetirank', 'cat_querysoftmax', 'xgb_rank_ndcg', 'xgb_rank_pairwise', 'lgbm_lambdarank', 'lgbm_rank_xendcg', 'hist_gbr')
FULL_TREES = ('xgb_full_ndcg', 'lgbm_full_lambdarank', 'cat_full_querysoftmax')
ALL_TREES = (*TREES, *FULL_TREES)
PL_TREES = ('LGBM_CLEAN_PL', 'XGB_CLEAN_PL')
REPORT = 's19_gpu_stage2_report.json'
S18_PINS = {
    's13_bundle_manifest.json': 'cb7b4e76378b196a779bcc155ecfd4aee6933f326275fafc71e44da7cde0e9ca',
    'n33_w2h_graph_report.json': '5e0adc43e258a31198f22cc877bd1da9e51eb56168f9540ef3a7a36ec6d3c85a',
}
# The shipped S18 recipe is the authority for the frozen column/add-on roster.
FROZEN_ROSTER_SHA = 'de650d5a47b463a192e050d2657bf209d5069aafaf17dd474ab2806279992a86'
PL_SOFTMAX_T = 1.3
EX01 = frozenset((0,1))


def feed_rows(lo, ids):
    n = lo.length[ids]
    offsets = np.r_[0,np.cumsum(n)[:-1]]
    return np.repeat(lo.left[ids]-offsets,n)+np.arange(int(n.sum()))


def z(values, lo):
    return feed_z(values,lo.left,lo.length)


def parse_anchor_exclude(exclude, sources):
    if not exclude:
        return frozenset()
    if isinstance(exclude, str):
        raw = [x.strip() for x in exclude.split(',') if x.strip()]
    else:
        raw = [str(x).strip() for x in exclude if str(x).strip()]
    excluded = frozenset(raw)
    unknown = sorted(excluded - set(sources))
    require(not unknown, f'--anchor-exclude unknown stage1 forecast(s): {unknown}')
    require(len(sources) - len(excluded) >= 1, '--anchor-exclude must leave at least 1 stage1 forecast in anchor')
    return excluded


def anchor_rows(sources, layout, split, exclude=()):
    excluded = parse_anchor_exclude(exclude, sources)
    scores, anchor_scores = [], []
    for name, source in sources.items():
        val = source.values[split]
        if source.log_probability:
            require(np.all(val>0.), 'probability input is nonpositive')
            val = np.log(val)
        zv = z(val,layout)
        scores.append(zv)
        if name not in excluded:
            anchor_scores.append(zv)
    values = np.column_stack(scores)
    anchor_stack = np.column_stack(anchor_scores)
    return z(anchor_stack.mean(1),layout),values


@nb.njit(cache=False)
def _rc_cat_and_top40(anchor, cat, left, length):
    n_rows = len(anchor)
    n_feeds = len(left)
    out = np.zeros((n_rows, 8), np.float32)
    top40 = np.full((n_feeds, 40), -1, np.int64)
    for f in range(n_feeds):
        start = left[f]
        size = length[f]
        if size <= 0:
            continue
        v = anchor[start:start+size]
        cats = cat[start:start+size]
        desc = np.argsort(-v, kind='mergesort')
        m = 40 if size > 40 else size
        for p in range(m):
            top40[f, p] = start + desc[p]
        if size >= 2:
            second = v[desc[1]]
            for i in range(size):
                out[start+i, 2] = v[i] - second
        k10 = 10 if size > 10 else size
        inv_k10 = np.float32(1.0 / k10)
        for i in range(size):
            ci = cats[i]
            if ci > 0:
                cnt = 0
                for j in range(k10):
                    if cats[desc[j]] == ci:
                        cnt += 1
                out[start+i, 3] = cnt * inv_k10
        cat_ord = np.argsort(cats, kind='mergesort')
        a = 0
        while a < size:
            ck = cats[cat_ord[a]]
            b = a + 1
            while b < size and cats[cat_ord[b]] == ck:
                b += 1
            if ck > 0:
                g = b - a
                if g == 1:
                    r0 = start + cat_ord[a]
                    out[r0, 0] = 1.0
                    out[r0, 4] = 1.0
                else:
                    q = np.empty(g, np.float64)
                    for t in range(g):
                        q[t] = v[cat_ord[a+t]]
                    o = np.argsort(q)
                    best1 = q[o[g-1]]
                    best2 = q[o[g-2]]
                    inv_gm1 = np.float32(1.0 / (g - 1))
                    i = 0
                    while i < g:
                        j = i + 1
                        while j < g and q[o[j]] == q[o[i]]:
                            j += 1
                        rk = np.float32((i + j - 1) * 0.5) * inv_gm1
                        for t in range(i, j):
                            out[start + cat_ord[a + o[t]], 0] = rk
                        i = j
                    for t in range(g):
                        row = start + cat_ord[a + o[t]]
                        val = q[o[t]]
                        out[row, 1] = np.float32((best1 - best2) if t == g - 1 else (val - best1))
                        out[row, 4] = np.float32(1.0) if val == best1 else np.float32(0.0)
            a = b
    return out, top40


_RC_TRIL40 = np.tril(np.ones((40, 40), dtype=bool), k=-1)
_RC_TOP5_40 = np.zeros((40, 40), dtype=bool)
_RC_TOP5_40[:, :5] = True
np.fill_diagonal(_RC_TOP5_40, False)


def dynamic_rich_competition(c, anchor):
    lo = c.layout
    out, top40 = _rc_cat_and_top40(anchor, c.cat, lo.left, lo.length)
    n_emb = len(c.embeddings)
    n_feeds = len(lo.left)
    if n_emb > 0 and n_feeds > 0:
        for f0 in range(0, n_feeds, 512):
            rows_b = top40[f0:f0+512]
            valid_pos = rows_b >= 0
            safe_rows = np.where(valid_pos, rows_b, 0)
            eids = c.embedding_rows[safe_rows]
            good = valid_pos & (eids >= 0) & (eids < n_emb)
            if not good.any():
                continue
            safe_eids = np.where(good, eids, 0)
            emb = c.embeddings[safe_eids].astype(np.float32)
            emb *= good[:, :, None]
            norm = np.linalg.norm(emb, axis=2)
            valid = good & (norm > 0)
            if not valid.any():
                continue
            emb /= np.where(valid, norm, 1.0)[:, :, None]
            sim = np.clip(np.matmul(emb, emb.transpose(0, 2, 1)), -1.0, 1.0)
            vp = valid[:, :, None] & valid[:, None, :]
            hi = _RC_TRIL40[None, :, :] & vp
            has_hi = hi.any(axis=2)
            val5 = np.where(has_hi, np.where(hi, sim, -2.0).max(axis=2), 0.0).astype(np.float32)
            t5 = _RC_TOP5_40[None, :, :] & vp
            cnt5 = t5.sum(axis=2)
            sum5 = np.where(t5, sim, 0.0).sum(axis=2, dtype=np.float64)
            val6 = np.where(cnt5 > 0, sum5 / np.maximum(cnt5, 1), 0.0).astype(np.float32)
            fc = c.cat[safe_rows]
            sc = hi & (fc[:, :, None] == fc[:, None, :]) & (fc[:, :, None] > 0)
            has_sc = sc.any(axis=2)
            val7 = np.where(has_sc, np.where(sc, sim, -2.0).max(axis=2), 0.0).astype(np.float32)
            dst = rows_b[valid]
            out[dst, 5] = val5[valid]
            out[dst, 6] = val6[valid]
            out[dst, 7] = val7[valid]
    require(np.isfinite(out).all(), 'rich competition contains nonfinite values')
    return out


def dynamic_n46(c, anchor):
    lo = c.layout
    _, category_z = per_score(anchor,c.cat,lo.left,lo.length)
    out = np.zeros((len(lo.feed),len(N46)),np.float32)
    out[:,0] = category_z
    for start,size in zip(lo.left,lo.length,strict=True):
        rr = slice(start,start+size)
        emb_ids = c.embedding_rows[rr]
        good = (emb_ids>=0)&(emb_ids<len(c.embeddings))
        active = np.flatnonzero(good)
        v = anchor[rr]
        if len(active)>1:
            emb = c.embeddings[emb_ids[active]].astype(np.float32)
            norm = np.linalg.norm(emb,axis=1)
            keep = norm>0
            active,emb,norm = active[keep],emb[keep],norm[keep]
            emb /= norm[:,None]
            cossim = emb@emb.T
            np.fill_diagonal(cossim,-np.inf)
            for j,cutoff in enumerate((.90,.80),1):
                near = cossim>cutoff
                has = near.any(1)
                other = np.where(near,v[active][None,:],-np.inf).max(1,initial=-np.inf)
                out[start+active[has],j] = v[active[has]]-other[has]
        valid = np.flatnonzero(c.valid_f2[rr])
        if len(valid)>1:
            _,inv = np.unique(c.f2[rr][valid],return_inverse=True)
            counts = np.bincount(inv)[inv]-1
            sums = np.bincount(inv,weights=v[valid])[inv]-v[valid]
            has = counts>0
            out[start+valid[has],3] = sums[has]/counts[has]
    require(np.isfinite(out).all(),'dynamic N46 contains nonfinite values')
    return out


def pinned(root, name, digest):
    require(Path(name).name==name and '/' not in name and '\\' not in name, 'panel reference must be a basename')
    paths = [p for p in root.rglob(name) if sha(p)==digest]
    require(bool(paths),f'missing pinned panel {name}')
    return sorted(paths)[0]


def s18_roster(path):
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    payload = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
                   and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='FILES')
    module = json.loads(zlib.decompress(base64.b64decode(payload,validate=True)))['s17_frozen.py']
    require(hashlib.sha256(module.encode()).hexdigest()==FROZEN_ROSTER_SHA,'S18 feature roster changed')
    return {n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(module).body if isinstance(n,ast.Assign)
            and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('COMPACT','ADDONS')}


def panel_blocks(sources, selected, split, layout, dest, at, combined):
    want = ['feed_id','item_id',*(['is_test'] if combined else []),*selected]
    cursor = 0
    for path in sources:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32768,columns=want,use_threads=True):
            f,i = (batch.column(batch.schema.get_field_index(k)).to_numpy(zero_copy_only=False)
                   for k in ('feed_id','item_id'))
            if combined:
                keep = batch.column(batch.schema.get_field_index('is_test')).to_numpy(zero_copy_only=False)==(split=='test')
            else:
                keep = slice(None)
            n = len(f[keep])
            span = slice(cursor,cursor+n)
            require(np.array_equal(f[keep],layout.feed[span]) and np.array_equal(i[keep],layout.item[span]),
                    f'{path.name}: original panel candidate order changed')
            buf = np.empty((n,len(selected)),np.float32)
            for j,k in enumerate(selected):
                values = batch.column(batch.schema.get_field_index(k)).to_numpy(zero_copy_only=False)[keep]
                require(not np.isinf(values).any(),f'{path.name}: infinite feature {k}')
                buf[:,j] = values
            dest[span,at:at+len(selected)] = buf
            cursor += n
    require(cursor==len(layout.feed),'missing S18 stock panel rows')


def stock_plan(root, source, include_full_s13=False):
    roster = s18_roster(source)
    names = list(roster['COMPACT'])
    addons = roster['ADDONS']
    docs = {k:json.loads(pinned(root,k,h).read_bytes()) for k,h in S18_PINS.items()}
    bundle = docs['s13_bundle_manifest.json']
    graph = docs['n33_w2h_graph_report.json']
    require(bundle['status']==graph['status']=='COMPLETE' and not bundle.get('smoke') and not graph.get('smoke')
            and graph['scope']['labeled_source_columns_projected']==0,'invalid S18 stock feature sources')
    twins = next(p['columns'] for p in addons if p['splits']['val']['file']=='s15_twins128_val.parquet')
    if include_full_s13:
        base_names = bundle['names']
        require(len(base_names)==811,'full S13 field roster changed')
        stock = [n for n in base_names if not n.startswith('knn15_') and n not in twins
                 and n!='same_user_later_hist_has_item']
    else:
        base_names = bundle['names'][:781]
        require(sum(not n.startswith('knn15_') and n not in twins for n in base_names)==747,
                'stock S18 S13 field roster changed')
        # In the pinned S13 schema the older model scores are in the first 281 channels
        # and the old pair-competition statistics are in channels 491–522.
        # The original 25 compact raw/history features and the later static blocks remain eligible.
        stock = [n for j,n in enumerate(base_names) if (n in names or 281<=j<491 or j>=523)
                 and not n.startswith('knn15_') and n not in twins and n!='same_user_later_hist_has_item']
    graph_panel = graph['panel']
    result = {}
    for split in CANON:
        rgb = bundle['splits'][split]
        result[split] = [(stock,[(v['file'],v['sha256']) for v in rgb['shards']],False)]
        for addon in addons:
            q = addon['splits'][split]
            result[split].append((addon['columns'],[(q['file'],q['sha256'])],
                                  addon['splits']['val']['file']==addon['splits']['test']['file']))
        result[split].append((graph_panel['columns'],[(graph_panel['file'],graph_panel['sha256'])],True))
    return result,names


def stock_columns(names, compact, cap):
    if not cap or cap >= len(names):
        return list(names)
    keep = set(compact[:cap])
    rest = [n for n in names if n not in keep]
    keep.update(rest[i] for i in np.linspace(0,len(rest),cap-len(keep),endpoint=False,dtype=int))
    return [n for n in names if n in keep]


def stage_stock_file(source, destination, expected):
    pending = destination.with_suffix('.partial')
    with source.open('rb') as f, pending.open('wb') as out:
        shutil.copyfileobj(f,out,length=16<<20)
    require(pending.stat().st_size==source.stat().st_size and sha(pending)==expected,
            f'{source.name}: local scratch copy changed the pinned panel')
    pending.replace(destination)
    return destination


def project_stock(root, source, layouts, out, max_wide, max_val, *, stage_files=False, include_full_s13=False):
    plan, always = stock_plan(root,source,include_full_s13=include_full_s13)
    full = [n for cols,_,_ in plan['val'] for n in cols]
    require(len(full)==len(set(full)) and set(always)<=set(full),'S18 stock column roster changed')
    selected = set(stock_columns(full,always,max_val)) | set(stock_columns(full,always,max_wide))
    names = [n for n in full if n in selected]
    output = {}
    cached = {}
    ram_stock = os.environ.get("S19_RAM_STOCK", "0") == "1"
    for split,lo in layouts.items():
        tmp = out/f's19_{split}_stock.npy'
        if ram_stock:
            values = np.empty((len(lo.feed),len(names)),dtype=np.float32)
        else:
            values = np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(len(lo.feed),len(names)))
        at = 0
        for available,refs,both in plan[split]:
            cols = [n for n in available if n in selected]
            if not cols:
                continue
            files = []
            for name,digest in refs:
                key = (name,digest)
                if key not in cached:
                    initial = pinned(root,name,digest)
                    cached[key] = stage_stock_file(initial,out/name,digest) if stage_files else initial
                    if stage_files:
                        print('S19_WIDE_PANEL_STAGED',name,cached[key].stat().st_size,flush=True)
                files.append(cached[key])
            panel_blocks(files,cols,split,lo,values,at,both)
            at += len(cols)
        require(at==len(names),'incorrect stock feature matrix width')
        if not ram_stock:
            values.flush()
            if hasattr(values._mmap,'madvise'):
                values._mmap.madvise(mmap.MADV_DONTNEED)
        output[split] = values
        print('S19_WIDE_STOCK_READY',split,values.shape,flush=True)
    if stage_files:
        for path in cached.values():
            path.unlink()
    return output,names,[n for n in always if n in selected]


@dataclass
class Matrix:
    lo: object
    x: object
    anchor: np.ndarray
    wide: object | None
    unseen: np.ndarray | None = None


@dataclass
class StockProjection:
    own: np.ndarray
    source: np.ndarray
    columns: list[int]
    must: tuple[int, ...] = ()

    @property
    def shape(self):
        return len(self.own),self.own.shape[1]+len(self.columns)

    def __getitem__(self, rows):
        width = self.own.shape[1]
        result = np.empty((len(rows),self.shape[1]),np.float32)
        for at in range(0,len(rows),32768):
            key = rows[at:at+32768]
            target = result[at:at+len(key)]
            target[:,:width] = self.own[key]
            target[:,width:] = self.source[np.ix_(key,self.columns)]
        if isinstance(self.source,np.memmap) and hasattr(self.source._mmap,'madvise'):
            self.source._mmap.madvise(mmap.MADV_DONTNEED)
        return result


def donor_confidence(members, lo, scores, *, selected=None):
    from stage2_donor_confidence import NAMES, features

    return features(members, lo.left, lo.length, tuple(scores), selected=selected), NAMES


def native_cuda_bf16(device):
    import torch

    with torch.cuda.device(device):
        try:
            return torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:
            return torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()


def inspect_extra_panel_columns(selector):
    raw_path, marker, selected = selector.partition('#')
    path = Path(raw_path)
    explicit = selected.split(',') if marker else None
    if path.is_file() and path.suffix.lower() == '.npz':
        with np.load(path, allow_pickle=False) as pack:
            ck = next((k for k in ('columns', 'cols', 'names') if k in pack), None)
            require(ck is not None, f'{path.name}: missing column names array')
            labels = [x.decode('utf-8') if isinstance(x, (bytes, np.bytes_)) else str(x) for x in pack[ck]]
        return explicit if explicit is not None else labels
    if path.is_file():
        cols = pl.scan_parquet(path).collect_schema().names()
        return explicit if explicit is not None else [c for c in cols if c not in ('feed_id', 'item_id', 'is_test')]
    cols = pl.scan_parquet(path / 'val.parquet').collect_schema().names()
    return explicit if explicit is not None else [c for c in cols if c not in ('feed_id', 'item_id')]


def load_all_extra_panels(extra_panels, lou_hist_panel, extra_panel_npzs, layouts, *, drop_extra_cols=None):
    """Load legacy --extra-panels + --lou-hist-panel PLUS arbitrary --extra-panel-npzs with exact names."""
    ex, receipts, _ = load_entry_panels(extra_panels, lou_hist_panel, layouts)
    col_names = []
    for sel in extra_panels:
        col_names.extend(inspect_extra_panel_columns(sel))
    if lou_hist_panel is not None:
        col_names.extend(inspect_extra_panel_columns(str(lou_hist_panel)))
    ex, receipts, col_names = mutant_utils.load_extra_panel_npzs(
        extra_panel_npzs,
        layouts,
        existing_extras=ex,
        existing_col_names=col_names,
        existing_receipts=receipts,
        drop_cols=drop_extra_cols,
    )
    for split in layouts:
        require(ex[split].shape[1] == len(col_names), f'extra panel column count mismatch on {split}')
    return ex, receipts, col_names


def assemble(candidates, scores, extras, stock, out, *, val_cap=0, pl_cap=512,
             anchor_exclude=(), rich_competition=False, hidden_panels=None, donor_conf_feats=False,
             extra_col_names=None, sanitize_mode=mutant_utils.DEFAULT_SANITIZE_MODE,
             add_donor_within_cat=True, extra_drop_cols=None):
    data, widths = {}, {}
    extra_san_rep = None
    extras_use = extras
    extra_names_use = list(extra_col_names) if extra_col_names is not None else None
    if extra_names_use is not None:
        extras_use, extra_names_use, extra_san_rep = mutant_utils.sanitize_extras(
            extras, extra_names_use, candidates, mode=sanitize_mode, extra_drop_cols=extra_drop_cols
        )
    state, names, must = stock if stock else ({}, [], [])
    stock_san_rep = None
    if stock and names:
        kept_names, must_final, tier3_stock_idx, stock_san_rep = mutant_utils.sanitize_stock_plan(
            names, must, mode=sanitize_mode
        )
        rank_keep = [names.index(f) for f in stock_columns(kept_names, must_final, val_cap)]
        pl_keep = [names.index(f) for f in stock_columns(kept_names, must_final, pl_cap)]
        must_cols = tuple(names.index(f) for f in must_final)
        if tier3_stock_idx:
            state = {sp: np.array(arr, dtype=np.float32, copy=True) for sp, arr in state.items()}
            for sp, c in candidates.items():
                if sp in state:
                    lo = c.layout
                    for j in tier3_stock_idx:
                        raw_c = np.nan_to_num(state[sp][:, j], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                        state[sp][:, j] = feed_z(raw_c, lo.left, lo.length).astype(np.float32)
    else:
        rank_keep, pl_keep, must_cols = [], [], ()
    san_report = mutant_utils.merge_sanitization_reports(extra_san_rep, stock_san_rep, sanitize_mode)
    for split, c in candidates.items():
        lo = c.layout
        anchor, members = anchor_rows(scores, lo, split, exclude=anchor_exclude)
        n46 = dynamic_n46(c, anchor)
        rank, _ = per_score(anchor, c.cat, lo.left, lo.length)
        context = np.repeat(np.column_stack((np.log1p(lo.length), lo.length<=40, lo.length>120,
                                             c.history==0, c.history>=250)), lo.length, axis=0)
        own_parts = [anchor, rank, members, members.std(1), np.ptp(members, axis=1), n46]
        dwc_names = []
        if add_donor_within_cat:
            dwc_mat, dwc_names = mutant_utils.compute_donor_within_cat_features(
                anchor,
                members,
                c,
                tuple(scores),
                extras_split=extras_use[split],
                extra_col_names=extra_names_use,
            )
            own_parts.append(dwc_mat)
        if donor_conf_feats:
            confidence, confidence_names = donor_confidence(members, lo, scores)
            own_parts.append(confidence)
        if rich_competition:
            own_parts.append(dynamic_rich_competition(c, anchor))
        own_parts.extend((c.x_z, c.cat, c.unseen, context, extras_use[split]))
        if hidden_panels is not None:
            own_parts.append(hidden_panels[split])
        own = np.column_stack(own_parts).astype(np.float32, copy=False)
        x = StockProjection(own, state[split], rank_keep, must_cols) if split in state else own
        wide = None
        if split == 'test' and split in state and pl_keep != rank_keep:
            wide = StockProjection(own, state[split], pl_keep, must_cols)
        data[split] = Matrix(lo, x, anchor, wide, c.unseen)
        widths[split] = dict(
            rank=x.shape[1],
            rank_stock=len(rank_keep),
            distill=wide.shape[1] if wide is not None else x.shape[1],
            sanitize_mode=sanitize_mode,
            sanitization=san_report,
        )
        if add_donor_within_cat:
            widths[split]['donor_within_cat'] = list(dwc_names)
        if donor_conf_feats:
            widths[split]['donor_confidence'] = list(confidence_names)
        print('S19_STAGE2_FEATURES', split, {k: v for k, v in widths[split].items() if k not in ('sanitization', 'donor_within_cat', 'donor_confidence')}, flush=True)
    return data, widths


@dataclass
class Subset:
    x: np.ndarray
    y: np.ndarray
    anchor: np.ndarray
    length: np.ndarray
    feed_weight: np.ndarray | None = None


def subset(matrix, ids, cfg=None, *, day2_weight=1.0):
    rows = feed_rows(matrix.lo, ids)
    fw = None
    if cfg is not None:
        fw = mutant_utils.compute_feed_weights(
            matrix.lo,
            ids,
            matrix.unseen,
            feed_weight_mode=getattr(cfg, 'feed_weight_mode', 'uniform'),
            unseen_feed_weight=float(getattr(cfg, 'unseen_feed_weight', 1.0)),
            unseen_weight_scope=getattr(cfg, 'unseen_weight_scope', 'long_unseen'),
            day2_weight=float(day2_weight),
        )
    return Subset(matrix.x[rows], matrix.lo.y[rows], matrix.anchor[rows], matrix.lo.length[ids], fw)


def query_weights(length, cfg):
    mode = getattr(cfg,'feed_weight_mode','uniform')
    if mode=='uniform':
        return None  # Preserve the previous implicit unit weights exactly.
    power = {'inv_len':1.,'inv_sqrt_len':.5}[mode]
    weight = length.astype(np.float64)**-power
    return (weight/weight.mean()).astype(np.float32)


def block_query_weights(block, cfg):
    if getattr(block,'feed_weight',None) is not None:
        return block.feed_weight
    return query_weights(block.length,cfg)


def row_weights(block, cfg):
    weight = block_query_weights(block,cfg)
    return None if weight is None else np.repeat(weight,block.length)


def qids(length):
    return np.repeat(np.arange(len(length),dtype=np.int32),length)


def user_holdout(lo, ids, fraction=.125):
    users = np.unique(lo.user[ids])
    require(len(users)>=2,'ES requires multiple eligible users')
    watch = np.random.default_rng(SEED).permutation(users)[:max(1,int(round(fraction*len(users))))]
    held = np.isin(lo.user[ids],watch)
    a,b = ids[~held],ids[held]
    require(len(a) and len(b) and not np.intersect1d(lo.user[a],lo.user[b]).size,'inner watch shares a fit user')
    return a,b


def fold_sets(lo, folds, blocked, latest_only=False, watch_fraction=.125):
    held = np.flatnonzero(np.isin(folds,list(blocked)))
    admit_mask = ~np.isin(folds,list(blocked))
    if latest_only:
        admit_mask &= lo.latest
    admitted = np.flatnonzero(admit_mask)
    lengths = lo.length[admitted]
    labels = lo.y[feed_rows(lo,admitted)]
    clicks = np.add.reduceat(labels,np.r_[0,np.cumsum(lengths)[:-1]])
    allowed = admitted[(clicks>0)&(clicks<lengths)]
    fit,watch = user_holdout(lo,allowed,fraction=watch_fraction)
    require(not np.intersect1d(lo.user[allowed],lo.user[held]).size,'outer held users entered train or ES')
    return fit,watch,allowed,held


class Backends:
    def __init__(self, cfg):
        self.total = cfg.threads
        self.want_gpu = cfg.gpu
        self.device = cfg.gpu_device
        self.disabled = set()
        self.fallbacks = []
        self.parallel = self.total >= 24
        self.light_threads = min(24,self.total) if self.want_gpu or not self.parallel else min(24,self.total//2)
        self.hist_threads = min(8,max(1,self.total//6))
        self.other_threads = max(1,min(12,self.total-self.light_threads-self.hist_threads)) if self.parallel else cfg.threads

    def run(self, key, call):
        gpu = self.want_gpu and key not in self.disabled
        if not gpu:
            return call('cpu'),'cpu'
        try:
            result = call('gpu')
        except Exception as exc:
            message = ' '.join(str(exc).split())
            if not any(v in message.lower() for v in ('gpu','cuda','cublas','driver','baseline','accelerator')):
                raise
            self.fallbacks.append(dict(family=key,error=message[:240]))
            self.disabled.add(key)
            print('S19_STAGE2_CPU_FALLBACK',key,message[:180],flush=True)
            return call('cpu'),'cpu'
        model = result[0]
        if key.startswith('xgb'):
            actual = json.loads(model.get_booster().save_config())['learner']['generic_param']['device']
            if not actual.startswith('cuda'):
                self.fallbacks.append(dict(family=key,error='XGBoost selected CPU internally'))
                self.disabled.add(key)
                return result,'cpu'
        return result,'gpu'


def _anchor_scale(cfg):
    return float(getattr(cfg, 'anchor_scale', 0.70))


def fit_lgb(name, train, watch, rounds, cfg, backend, seed, anchored=True):
    import lightgbm as lgb

    strong = bool(getattr(cfg, 'strong_reg', False))
    obj = LGBM_TREES.get(name, 'lambdarank')
    anc_scale = _anchor_scale(cfg)
    options = dict(
        objective=obj,
        n_estimators=rounds,
        learning_rate=.025 if anchored else .03,
        num_leaves=31 if anchored else 47,
        min_child_samples=4 if cfg.smoke else (200 if strong else 100),
        max_bin=63,
        reg_lambda=60. if strong else (20. if anchored else 25.),
        reg_alpha=5. if strong else 1.,
        colsample_bytree=.30,
        subsample=.8,
        subsample_freq=1,
        label_gain=[0, 1],
        random_state=seed,
        n_jobs=backend.light_threads,
        verbosity=-1,
        force_col_wise=True,
    )
    truncation = getattr(cfg, 'lgbm_trunc', 300)
    if truncation is None:
        truncation = 300
    if obj == 'lambdarank':
        options['lambdarank_truncation_level'] = int(truncation)
    model = lgb.LGBMRanker(**options)
    es = {} if watch is None else dict(
        eval_set=[(watch.x, watch.y)],
        eval_group=[watch.length],
        eval_at=[300],
        callbacks=[lgb.early_stopping(cfg.patience, verbose=False)],
    )
    if watch is not None and anchored:
        es['eval_init_score'] = [watch.anchor * anc_scale]
    weights = row_weights(train, cfg)
    kw = {} if weights is None else dict(sample_weight=weights)
    if weights is not None and watch is not None:
        es['eval_sample_weight'] = [row_weights(watch, cfg)]
    if anchored:
        kw['init_score'] = train.anchor * anc_scale
    model.fit(train.x, train.y, group=train.length, **kw, **es)
    count = int(model.best_iteration_ or model.n_estimators_)
    return model, count


def fit_xgb(name, train, watch, rounds, cfg, backend, seed, device, anchored=True):
    from xgboost import XGBRanker

    strong = bool(getattr(cfg, 'strong_reg', False))
    obj = XGB_TREES.get(name, 'rank:ndcg')
    anc_scale = _anchor_scale(cfg)
    model = XGBRanker(
        objective=obj,
        eval_metric='ndcg@300',
        tree_method='hist',
        device=f'cuda:{backend.device}' if device == 'gpu' else 'cpu',
        learning_rate=.025 if anchored else .03,
        max_depth=5 if anchored else 6,
        min_child_weight=4 if cfg.smoke else (16 if strong else 8),
        reg_lambda=60. if strong else (20. if anchored else 25.),
        reg_alpha=5. if strong else 1.,
        max_bin=63,
        subsample=.8,
        colsample_bytree=.30,
        random_state=seed,
        n_estimators=rounds,
        n_jobs=backend.other_threads,
        early_stopping_rounds=cfg.patience if watch is not None else None,
    )
    es = {} if watch is None else dict(eval_set=[(watch.x, watch.y)], eval_group=[watch.length])
    if watch is not None and anchored:
        es['base_margin_eval_set'] = [watch.anchor * anc_scale]
    weights = block_query_weights(train, cfg)
    groups = dict(group=train.length)
    if weights is not None:
        groups = dict(qid=qids(train.length), sample_weight=weights)
        if watch is not None:
            es.pop('eval_group')
            es.update(eval_qid=[qids(watch.length)], sample_weight_eval_set=[block_query_weights(watch, cfg)])
    if anchored:
        groups['base_margin'] = train.anchor * anc_scale
    model.fit(train.x, train.y, verbose=False, **groups, **es)
    return model, int(model.best_iteration + 1 if watch is not None else rounds)


def fit_cat(name, train, watch, rounds, cfg, backend, seed, device, anchored=True):
    from catboost import CatBoostRanker, Pool

    strong = bool(getattr(cfg, 'strong_reg', False))
    loss_fn = CAT_TREES[name]
    anc_scale = _anchor_scale(cfg)
    cat_eval = getattr(cfg, 'cat_eval_metric', 'QuerySoftMax')
    eval_metric = cat_eval if loss_fn == 'QuerySoftMax' else 'NDCG:top=300;type=Base'
    l2_reg = 55. if strong else (45. if loss_fn == 'QuerySoftMax' else (24. if anchored else 30.))
    rand_str = 2.5 if (strong or device == 'gpu') else 1.5
    config = dict(
        loss_function=loss_fn,
        eval_metric=eval_metric,
        iterations=rounds,
        depth=6 if (loss_fn == 'QuerySoftMax' and anchored) else (5 if name == 'cat_querysoftmax' else 6),
        l2_leaf_reg=l2_reg,
        random_strength=rand_str,
        learning_rate=.025 if anchored else .035,
        border_count=63,
        random_seed=seed,
        thread_count=backend.other_threads,
        verbose=False,
        allow_writing_files=False,
        task_type=device.upper(),
    )
    if device == 'gpu':
        config['devices'] = str(backend.device)
        # Restore rsm-equivalent decorrelation on GPU (Bug #4 fix).
        config['bootstrap_type'] = 'Bernoulli'
        config['subsample'] = 0.75
    else:
        config['rsm'] = .30 if strong else (.45 if loss_fn == 'QuerySoftMax' else .30)
    model = CatBoostRanker(**config)

    def pool(batch):
        weights = row_weights(batch, cfg)
        kw = {} if weights is None else dict(group_weight=weights)
        if anchored:
            kw['baseline'] = batch.anchor * anc_scale
        return Pool(batch.x, batch.y, group_id=qids(batch.length), thread_count=backend.other_threads, **kw)

    kw = {} if watch is None else dict(eval_set=pool(watch), early_stopping_rounds=cfg.patience, use_best_model=True)
    model.fit(pool(train), **kw)
    return model, int(model.tree_count_)


def fit_hist(train, watch, rounds, cfg, seed):
    from sklearn.ensemble import HistGradientBoostingRegressor

    strong = bool(getattr(cfg, 'strong_reg', False))
    anc_scale = _anchor_scale(cfg)
    model = HistGradientBoostingRegressor(
        loss='squared_error',
        learning_rate=.025,
        max_iter=rounds,
        max_features=.30,
        max_leaf_nodes=31,
        max_depth=6,
        max_bins=63,
        l2_regularization=60. if strong else 20.,
        min_samples_leaf=4 if cfg.smoke else (200 if strong else 100),
        early_stopping=watch is not None,
        n_iter_no_change=cfg.patience,
        tol=1.e-7,
        scoring='loss',
        validation_fraction=None,
        random_state=seed,
    )

    def residual(block):
        return block.y - probabilities(block.anchor * anc_scale, np.r_[0, np.cumsum(block.length)], temperature=1.)

    weights = row_weights(train, cfg)
    fit_args = {} if weights is None else dict(sample_weight=weights)
    if watch is not None and 'X_val' not in signature(model.fit).parameters:
        # Older Kaggle images lack explicit X_val. Keep selection user-isolated there too.
        model.set_params(early_stopping=False, warm_start=True)
        y, target = residual(train), residual(watch)
        watch_weights = row_weights(watch, cfg)
        best, best_mse = 1, np.inf
        for done in range(0, rounds, 16):
            end = min(done + 16, rounds)
            model.set_params(max_iter=end).fit(train.x, y, **fit_args)
            passed = False
            for n, pred in enumerate(islice(model.staged_predict(watch.x), done, end), done + 1):
                mse = float(np.average((pred - target) ** 2, weights=watch_weights))
                if mse < best_mse - 1.e-7:
                    best, best_mse = n, mse
                if n - best >= cfg.patience:
                    passed = True
                    break
            if passed:
                break
        return model, best
    kw = {} if watch is None else dict(X_val=watch.x, y_val=residual(watch))
    if weights is not None and watch is not None:
        kw['sample_weight_val'] = row_weights(watch, cfg)
    model.fit(train.x, residual(train), **fit_args, **kw)
    n = model.n_iter_ if watch is None else int(np.argmax(model.validation_score_[1:]) + 1)
    return model, n


def fit_tree(name, train, watch, rounds, cfg, backend, seed):
    anchored = name not in FULL_TREES
    if name in CAT_TREES:
        return backend.run(name, lambda d: fit_cat(name, train, watch, rounds, cfg, backend, seed, d, anchored=anchored))
    if name in XGB_TREES:
        return backend.run('xgb', lambda d: fit_xgb(name, train, watch, rounds, cfg, backend, seed, d, anchored=anchored))
    if name in LGBM_TREES:
        return fit_lgb(name, train, watch, rounds, cfg, backend, seed, anchored=anchored), 'cpu'
    return fit_hist(train, watch, rounds, cfg, seed), 'cpu'


def tree_predict(name, model, count, matrix, rows, backend, *, anchor_scale=0.70):
    anchored = name not in FULL_TREES
    anc_scale = float(anchor_scale)
    out = np.empty(len(rows), np.float32)
    if name in XGB_TREES:
        model.get_booster().set_param({'device': 'cpu', 'nthread': backend.other_threads})
    for at in range(0, len(rows), 65536):
        sl = rows[at:at + 65536]
        x, base = matrix.x[sl], matrix.anchor[sl] * anc_scale
        if name in XGB_TREES:
            kw = dict(base_margin=base) if anchored else {}
            score = model.predict(x, output_margin=True, iteration_range=(0, count), **kw)
        elif name in CAT_TREES:
            raw = model.predict(x, ntree_end=count, thread_count=backend.other_threads)
            score = raw + base if anchored else raw
        elif name in LGBM_TREES:
            raw = model.predict(x, num_iteration=count, num_threads=backend.light_threads)
            score = raw + base if anchored else raw
        else:
            pred = model.predict(x) if model.n_iter_ == count else next(islice(model.staged_predict(x), count - 1, count))
            score = pred + base
        out[at:at + len(sl)] = score
    require(np.isfinite(out).all(), f'{name}: nonfinite scoped predictions')
    return out


def memory_guard(cfg):
    limit = getattr(cfg,'max_rss_gb',0.)
    if not limit:
        return None
    if sys.platform.startswith('linux'):
        import resource

        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024
    else:
        import psutil

        info = psutil.Process().memory_info()
        peak = max(info.rss,getattr(info,'peak_wset',0))
    require(peak<=limit*1e9,'wide proof exceeded the registered RSS ceiling')
    return round(peak/1e9,3)


def route_short(data, allowed, held, forecast, test_forecast, cfg, backend, seed):
    val, test = data['val'], data['test']
    eligible = allowed[val.lo.length[allowed] <= 40]
    short = held[val.lo.length[held] <= 40]
    test_short = np.flatnonzero(test.lo.length <= 40) if test_forecast is not None else None
    fit, watch = user_holdout(val.lo, eligible)
    require(not np.intersect1d(val.lo.user[eligible], val.lo.user[held]).size, 'short fit shares an outer user')
    stats = dict(fit_feeds=len(fit), early_stop_feeds=len(watch), outer_refit_feeds=len(eligible) if test_short is not None else 0,
                 held_short_feeds=len(short), blend_weight=.5, trees={})
    train, check = subset(val, fit, cfg), subset(val, watch, cfg)
    full = subset(val, eligible, cfg) if test_short is not None else None
    entries = [(val, short, forecast)]
    if test_short is not None:
        entries.append((test, test_short, test_forecast))
    batches = [(matrix, matrix.lo.length[feeds], feed_rows(matrix.lo, feeds), target, [])
               for matrix, feeds, target in entries if len(feeds)]
    anc_scale = _anchor_scale(cfg)
    for name in ('lgbm_lambdarank', 'xgb_rank_ndcg'):
        cap = min(cfg.rounds, 120)
        (model, count), device = fit_tree(name, train, check, cap, cfg, backend, seed)
        selected = count
        if full is not None:
            (model, count), device = fit_tree(name, full, None, count, cfg, backend, seed)
        stats['trees'][name] = dict(best_iteration=selected, prediction_iterations=count, backend=device)
        for matrix, sizes, rows, _, parts in batches:
            left = np.r_[0, np.cumsum(sizes)[:-1]]
            parts.append(feed_z(tree_predict(name, model, count, matrix, rows, backend, anchor_scale=anc_scale), left, sizes))
    for _, sizes, rows, target, parts in batches:
        left = np.r_[0, np.cumsum(sizes)[:-1]]
        target[rows] = .50 * feed_z(target[rows], left, sizes) + .25 * (parts[0] + parts[1])
    return stats


def scope_iterations(record):
    trees = list(record['trees'].values())
    trees.extend(record.get('short_specialist', {}).get('trees', {}).values())
    return sum(t['prediction_iterations'] for t in trees)


def active_tree_names(cfg):
    custom = getattr(cfg, 'trees', None)
    if custom:
        picked = tuple(x.strip() for x in custom.split(',') if x.strip())
        require(picked and set(picked) <= set(ALL_TREES) and len(picked) == len(set(picked)),
                f'invalid --trees selection {picked}')
        return picked
    return tuple(n for n in TREES if not (getattr(cfg, 'skip_hist_gbr', False) and n == 'hist_gbr'))


def compute_watch_family_weights(watch_ndcgs, tau=0.0015):
    """Compute leak-free family blend weights strictly from inner watch NDCG (zero held touch)."""
    arr = np.asarray([x if (x is not None and np.isfinite(x)) else 0.0 for x in watch_ndcgs], dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if n == 1 or not np.isfinite(arr).all() or float(arr.max() - arr.min()) < 1e-9:
        return np.full(n, 1.0 / n, dtype=np.float64)
    logits = (arr - arr.max()) / max(float(tau), 1e-6)
    w = np.exp(np.clip(logits, -20.0, 0.0))
    w /= w.sum()
    floor = min(0.04, 0.5 / n)
    w = np.clip(w, floor, 0.60)
    w /= w.sum()
    return w


def blend_family_scores(z_list, base_z, left, sizes, weights, anchor_weight, *, mode='prob_oof', temp=0.65):
    """Combine base anchor and per-family z-scores in prob space (T=0.65) or linear space."""
    if mode == 'linear_equal':
        return (anchor_weight * base_z + (1.0 - anchor_weight) * np.mean(z_list, axis=0)).astype(np.float32)
    offsets = np.r_[0, np.cumsum(sizes)]
    t = float(temp)
    acc = float(anchor_weight) * probabilities(base_z, offsets, temperature=t).astype(np.float64)
    rem = 1.0 - float(anchor_weight)
    for zv, w in zip(z_list, weights, strict=True):
        acc += (rem * float(w)) * probabilities(zv, offsets, temperature=t).astype(np.float64)
    return feed_z(np.log(np.maximum(acc, 1e-12)).astype(np.float32), left, sizes).astype(np.float32)


def select_stock_columns(train, stock_proj, top_k, cfg, backend, seed, anchored=True):
    """Agent-4 Bug #6 fix: 200 anchored + 200 unanchored union (150 trees, trunc=300) + force-kept must."""
    import lightgbm as lgb

    own_width = stock_proj.own.shape[1]
    cols = list(stock_proj.columns)
    require(train.x.shape[1] == own_width + len(cols), 'stock selector feature width mismatch')
    n_est = 40 if getattr(cfg, 'smoke', False) else 150
    trunc = getattr(cfg, 'lgbm_trunc', 300)
    if trunc is None:
        trunc = 300
    anc_scale = _anchor_scale(cfg)
    weights = row_weights(train, cfg)

    def _fit_gains(use_anchor, pass_seed):
        model = lgb.LGBMRanker(
            objective='lambdarank',
            lambdarank_truncation_level=int(trunc),
            importance_type='gain',
            n_estimators=n_est,
            num_leaves=31,
            colsample_bytree=0.4,
            subsample=0.8,
            subsample_freq=1,
            learning_rate=0.05,
            min_child_samples=4 if getattr(cfg, 'smoke', False) else 80,
            max_bin=63,
            label_gain=[0, 1],
            random_state=pass_seed,
            n_jobs=backend.light_threads,
            verbosity=-1,
            force_col_wise=True,
        )
        kw = {} if weights is None else dict(sample_weight=weights)
        if use_anchor:
            kw['init_score'] = train.anchor * anc_scale
        model.fit(train.x, train.y, group=train.length, **kw)
        g = np.asarray(model.feature_importances_, dtype=np.float64)[own_width:]
        require(len(g) == len(cols) and np.isfinite(g).all(), 'invalid stock selector gains')
        return g

    gains_anc = _fit_gains(True, seed)
    gains_unanc = _fit_gains(False, seed + 17)

    must_set = set(stock_proj.must)
    must_pos = [i for i, col in enumerate(cols) if col in must_set]
    rest_pos = [i for i, col in enumerate(cols) if col not in must_set]
    take_rest = max(0, top_k - len(must_pos))

    rank_anc = sorted(rest_pos, key=lambda i: (-gains_anc[i], cols[i]))
    rank_unanc = sorted(rest_pos, key=lambda i: (-gains_unanc[i], cols[i]))

    # Balanced union of top-200 anchored and top-200 unanchored (interleaved to exact take_rest budget).
    selected_rest = []
    seen = set()
    lim = min(200, len(rest_pos))
    ia = iu = 0
    while len(selected_rest) < take_rest and (ia < lim or iu < lim):
        if ia < lim:
            cand = rank_anc[ia]
            ia += 1
            if cand not in seen:
                seen.add(cand)
                selected_rest.append(cand)
                if len(selected_rest) >= take_rest:
                    break
        if iu < lim:
            cand = rank_unanc[iu]
            iu += 1
            if cand not in seen:
                seen.add(cand)
                selected_rest.append(cand)
    # If take_rest > len(union of top 200+200), fill remaining by interleaving tails.
    while len(selected_rest) < take_rest and (ia < len(rank_anc) or iu < len(rank_unanc)):
        if ia < len(rank_anc):
            cand = rank_anc[ia]
            ia += 1
            if cand not in seen:
                seen.add(cand)
                selected_rest.append(cand)
                if len(selected_rest) >= take_rest:
                    break
        if iu < len(rank_unanc):
            cand = rank_unanc[iu]
            iu += 1
            if cand not in seen:
                seen.add(cand)
                selected_rest.append(cand)

    chosen_pos = sorted(must_pos + selected_rest[:take_rest])
    chosen_cols = [cols[i] for i in chosen_pos]
    require(len(chosen_cols) == len(set(chosen_cols)) and {c for c in cols if c in must_set} <= set(chosen_cols),
            'stock selection dropped a required compact column or duplicated a column')
    return chosen_pos, chosen_cols, len(must_pos)


def tree_scope(data, folds, blocked, cfg, backend, pool, *, keep_family=False, export_scoped_test=False):
    val, test = data['val'], data['test']
    fit, watch, allowed, held = fold_sets(val.lo, folds, blocked, latest_only=getattr(cfg, 'latest_only', False),
                                          watch_fraction=getattr(cfg, 'watch_fraction', .125))
    produce_test = len(blocked) == 1 or export_scoped_test
    require(not export_scoped_test or blocked == EX01, 'only the registered [0,1] proof may export scoped Test PL')
    val_rows = feed_rows(val.lo, held)
    watch_rows = feed_rows(val.lo, watch)
    watch_sizes = val.lo.length[watch]
    watch_left = np.r_[0, np.cumsum(watch_sizes)[:-1]]
    test_rows = np.arange(len(test.lo.feed)) if produce_test else None
    seed = SEED + sum(1 << i for i in blocked)
    active_trees = active_tree_names(cfg)
    train = subset(val, fit, cfg)
    val_scope, test_scope = val, test
    stock_select_info = None
    select_k = int(getattr(cfg, 'stock_select_top', 0) or 0)
    if select_k > 0 and isinstance(val.x, StockProjection) and len(val.x.columns) > select_k:
        require(not isinstance(test.x, StockProjection) or test.x.columns == val.x.columns,
                'val and test stock projections differ')
        before_stock = len(val.x.columns)
        own_width = val.x.own.shape[1]
        anchored_sel = any(n not in FULL_TREES for n in active_trees)
        chosen_pos, chosen_cols, must_kept = select_stock_columns(
            train, val.x, select_k, cfg, backend, seed, anchored=anchored_sel)
        col_mask = np.concatenate((np.arange(own_width, dtype=np.intp),
                                   own_width + np.asarray(chosen_pos, dtype=np.intp)))
        train = Subset(np.ascontiguousarray(train.x[:, col_mask]), train.y, train.anchor, train.length, train.feed_weight)
        val_scope = Matrix(val.lo, StockProjection(val.x.own, val.x.source, chosen_cols, val.x.must), val.anchor, val.wide, val.unseen)
        if isinstance(test.x, StockProjection):
            test_scope = Matrix(test.lo, StockProjection(test.x.own, test.x.source, chosen_cols, test.x.must),
                                test.anchor, test.wide, test.unseen)
        after_stock = len(chosen_cols)
        stock_select_info = dict(stock_before=before_stock, stock_after=after_stock,
                                 total_before=own_width + before_stock, total_after=own_width + after_stock,
                                 must_kept=must_kept, top_k=select_k)
        print('S19_STOCK_SELECT', sorted(blocked), f'{before_stock} -> {after_stock}', flush=True)
    check = subset(val_scope, watch, cfg)
    full = subset(val_scope, allowed, cfg) if produce_test else None
    memory_guard(cfg)
    anc_scale = _anchor_scale(cfg)
    cat_refit_scale = float(getattr(cfg, 'cat_refit_scale', 1.15))

    def fit_one(name):
        start = time.monotonic()
        if keep_family:
            print('S19_WIDE_TREE_START', sorted(blocked), name, train.x.shape, flush=True)
        (model, count), device = fit_tree(name, train, check, cfg.rounds, cfg, backend, seed)
        require(1 <= count <= cfg.rounds, f'{name}: invalid boosting iteration from inner ES')
        selected = count
        # Strictly inner watch NDCG (ZERO held touch!) for OOF-clean family blending weights.
        w_pred = tree_predict(name, model, selected, val_scope, watch_rows, backend, anchor_scale=anc_scale)
        w_ndcg_arr = compute_ndcg_per_feed(w_pred, val_scope.lo.y[watch_rows], watch_left, watch_sizes)
        watch_ndcg = float(np.nanmean(w_ndcg_arr)) if np.isfinite(w_ndcg_arr).any() else 0.0
        if produce_test:
            refit_count = selected
            if name in CAT_TREES:
                refit_count = max(1, min(cfg.rounds, int(round(selected * cat_refit_scale))))
            (model, count), device = fit_tree(name, full, None, refit_count, cfg, backend, seed)
        vv = tree_predict(name, model, count, val_scope, val_rows, backend, anchor_scale=anc_scale)
        tt = tree_predict(name, model, count, test_scope, test_rows, backend, anchor_scale=anc_scale) if produce_test else None
        stats = dict(best_iteration=selected, prediction_iterations=count, backend=device,
                     watch_ndcg=round(watch_ndcg, 6),
                     seconds=round(time.monotonic() - start, 2), peak_rss_gb=memory_guard(cfg))
        if keep_family:
            print('S19_WIDE_TREE_DONE', sorted(blocked), name, stats, flush=True)
        return name, vv, tt, stats

    if pool is None:
        result = [fit_one(n) for n in active_trees]
    else:
        cpu_set = set(LGBM_TREES) | {'hist_gbr'}
        cpu_futs = [pool.submit(fit_one, n) for n in active_trees if n in cpu_set]
        gpu_res = [fit_one(n) for n in active_trees if n not in cpu_set]
        by_name = {r[0]: r for r in [*gpu_res, *(fut.result() for fut in cpu_futs)]}
        result = [by_name[n] for n in active_trees]
    summary = {n: q for n, _, _, q in result}
    lo = val.lo
    left = np.r_[0, np.cumsum(lo.length[held])[:-1]]
    sizes = lo.length[held]
    zv = [feed_z(v, left, sizes) for _, v, _, _ in result]
    aw = float(getattr(cfg, 'anchor_weight', .30))
    blend_mode = getattr(cfg, 'family_blend_mode', 'prob_oof')
    blend_temp = float(getattr(cfg, 'family_blend_temp', 0.65))
    fam_w = compute_watch_family_weights([q['watch_ndcg'] for _, _, _, q in result])
    fam_w_map = {n: round(float(w), 6) for (n, _, _, _), w in zip(result, fam_w, strict=True)}
    base = feed_z(val.anchor[val_rows], left, sizes)
    forecast = np.full(len(lo.feed), np.nan, np.float32)
    forecast[val_rows] = blend_family_scores(
        zv, base, left, sizes, fam_w, aw, mode=blend_mode, temp=blend_temp
    )
    test_forecast = None
    if produce_test:
        zt = [z(q, test.lo) for _, _, q, _ in result]
        test_forecast = blend_family_scores(
            zt, test.anchor, test.lo.left, test.lo.length, fam_w, aw, mode=blend_mode, temp=blend_temp
        )
    report = dict(excluded=sorted(blocked), fit_folds=sorted(FOLDS - blocked), fit_feeds=len(fit),
                  early_stop_feeds=len(watch), outer_refit_feeds=len(allowed) if produce_test else 0,
                  val_label_rows=int(val.lo.length[allowed].sum()),
                  held_feeds=len(held), test_rows=0, trees=summary,
                  family_blend_mode=blend_mode, family_blend_temp=blend_temp, family_weights=fam_w_map)
    if stock_select_info is not None:
        report['stock_select'] = stock_select_info
    if getattr(cfg, 'short_specialist', False):
        all_feeds = forecast[val_rows].copy() if len(blocked) == 1 else None
        report['short_specialist'] = route_short(dict(val=val_scope, test=test_scope), allowed, held, forecast, test_forecast, cfg, backend, seed)
    else:
        all_feeds = None
    print('S19_STAGE2_SCOPE', sorted(blocked), {k: (v['backend'], v['best_iteration']) for k, v in summary.items()}, flush=True)
    payload = dict(val=forecast, test=test_forecast)
    if all_feeds is not None:
        payload['all_feeds'] = all_feeds
    if keep_family:
        payload['families'] = {name: v for name, v, _, _ in result}
        if produce_test:
            payload['families_test'] = {name: z(t, test.lo).astype(np.float32) for name, _, t, _ in result}
    return payload, report


def matched_compact_lgbm(val, folds, cfg, backend, columns, cutoff):
    require(isinstance(val.x, StockProjection) and columns, 'matched control requires compact stock columns')
    compact = Matrix(val.lo, StockProjection(val.x.own, val.x.source, columns), val.anchor, None)
    scores = np.full(len(val.lo.feed), np.nan, np.float32)
    anc_scale = _anchor_scale(cfg)
    for f in sorted(FOLDS):
        if time.monotonic() >= cutoff:
            return None
        block = frozenset((f,))
        fit, watch, allowed, held = fold_sets(val.lo, folds, block)
        seed = SEED + (1 << f)
        fit_data, watch_data = subset(compact, fit), subset(compact, watch)
        _, n = fit_lgb('lgbm_lambdarank', fit_data, watch_data, cfg.rounds, cfg, backend, seed)
        del fit_data, watch_data
        model, _ = fit_lgb('lgbm_lambdarank', subset(compact, allowed), None, n, cfg, backend, seed)
        rr = feed_rows(val.lo, held)
        scores[rr] = tree_predict('lgbm_lambdarank', model, n, compact, rr, backend, anchor_scale=anc_scale)
        print('S19_WIDE_COMPACT_LGBM', f, n, memory_guard(cfg), flush=True)
    require(np.isfinite(scores).all(), 'incomplete matched compact controls')
    return scores


def fit_pl(name, x, y, watch, target, cfg, backend, device):
    options = dict(n_estimators=cfg.rounds,learning_rate=.05,reg_lambda=35.,reg_alpha=1.,max_bin=63,
                   subsample=.8,colsample_bytree=.35,random_state=SEED)
    if name==PL_TREES[0]:
        import lightgbm as lgb

        model = lgb.LGBMRegressor(**options,objective='regression',num_leaves=31,
                                  min_child_samples=4 if cfg.smoke else 180,subsample_freq=1,
                                  n_jobs=backend.light_threads,force_col_wise=True,verbosity=-1)
        model.fit(x,y,eval_set=[(watch,target)],callbacks=[lgb.early_stopping(cfg.patience,verbose=False)])
        count = int(model.best_iteration_)
    else:
        from xgboost import XGBRegressor

        model = XGBRegressor(**options,objective='reg:squarederror',eval_metric='rmse',
                             tree_method='hist',device=f'cuda:{backend.device}' if device=='gpu' else 'cpu',
                             n_jobs=backend.other_threads,max_depth=5,min_child_weight=10,
                             early_stopping_rounds=cfg.patience)
        model.fit(x,y,eval_set=[(watch,target)],verbose=False)
        count = int(model.best_iteration+1)
    require(1<=count<=cfg.rounds,'Test PL did not select a valid tree count')
    return model,count


def distill_test(test, teacher, cfg, backend):
    lo = test.lo
    require(lo.y is None and np.isfinite(teacher).all() and np.all(teacher>0.) and
            np.allclose(np.add.reduceat(teacher,lo.left),1.,rtol=0,atol=2.e-6),'invalid unlabeled Test PL stream')
    target = z(np.log(teacher),lo)
    x = test.wide if test.wide is not None else test.x
    px = np.arange(len(lo.left))
    a,b = user_holdout(lo,px,.5)
    def family_oof(family):
        forecast = np.full(len(lo.feed),np.nan,np.float32)
        items = []
        for learn,predict in ((a,b),(b,a)):
            fit,watch = user_holdout(lo,learn)
            require(not np.intersect1d(lo.user[learn],lo.user[predict]).size,'Test PL holdout user entered fit')
            f,w = (feed_rows(lo,j) for j in (fit,watch))
            if family==PL_TREES[0]:
                model,count = fit_pl(family,x[f],target[f],x[w],target[w],cfg,backend,'cpu')
                device = 'cpu'
            else:
                (model,count),device = backend.run('xgb_pl',lambda d:fit_pl(family,x[f],target[f],x[w],target[w],cfg,backend,d))
                model.get_booster().set_param({'device':'cpu','nthread':backend.other_threads})
            rr = feed_rows(lo,predict)
            for at in range(0,len(rr),65536):
                rows = rr[at:at+65536]
                kw = {'num_iteration':count,'num_threads':backend.light_threads} if family==PL_TREES[0] else {'iteration_range':(0,count)}
                forecast[rows] = model.predict(x[rows],**kw)
            items.append(dict(fit_feeds=len(fit),watch_feeds=len(watch),predicted_feeds=len(predict),
                              best_iteration=count,backend=device))
            del model
        require(np.isfinite(forecast).all(),'Test distill missed OOF predictions')
        print('S19_STAGE2_PL',family,items,flush=True)
        return family, forecast, items

    if backend.parallel:
        with ThreadPoolExecutor(max_workers=1) as worker:
            cpu = worker.submit(family_oof,PL_TREES[0])
            gpu_or_cpu = family_oof(PL_TREES[1])
            fits = [cpu.result(),gpu_or_cpu]
    else:
        fits = [family_oof(name) for name in PL_TREES]
    return {name:v for name,v,_ in fits},{name:items for name,_,items in fits}


def npy_atomic(path, values):
    tmp = path.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.save(f,values,allow_pickle=False)
    tmp.replace(path)


def publish_pl(out, stem, values, lo, upstream, *, updates, val_rows, fixture=False, aug=False, scoped=False):
    values = np.asarray(values,np.float32)
    unit = np.add.reduceat(values,lo.left)
    require(values.shape==lo.feed.shape and np.isfinite(values).all() and (values>0.).all() and
            np.allclose(unit,1.,rtol=0,atol=2.e-6),'signed PL targets must have positive unit feed mass')
    key = key_sha(*lo.keys)
    require(fixture or (len(lo.feed),key)==CANON['test'],'PL Test canonical keys changed')
    vector = out/f'{stem}.npy'
    meta = out/f'{stem}_meta.json'
    npy_atomic(vector,values)
    kind = 'S19_SCOPED' if scoped else 'S17_MULTI_0PACK'
    producer = 'S19_STAGE2_EX01' if scoped else 'S19_STAGE2_PL_AUGMENTED' if aug else 'S19_STAGE1_EQUAL_Z'
    record = dict(status='COMPLETE',split='test',source_kind=kind,producer=producer,
                  training_updates_on_val=int(updates),val_labels_used_in_pipeline=int(val_rows),
                  external_teacher=False,external_pack_fraction=0.,test_labels_read=False,
                  wave2_compatible=updates==0 and val_rows==0,
                  format='probabilities',temperature=1.,target_softmax_temperature=PL_SOFTMAX_T,
                  keys_sha256=key,rows=len(values),feeds=len(lo.left),
                  targets=dict(file=vector.name,sha256=sha(vector),dtype='float32'),fixture=fixture,lineage=upstream,
                  max_unit_mass_error=float(np.max(np.abs(unit-1.))))
    if scoped or aug:
        excluded = sorted(EX01) if scoped else []
        admitted = sorted(FOLDS-set(excluded))
        record.update(scope='oracle_b_folds_01_clean' if scoped else 's19_full_val',
                      excluded_folds=excluded,fit_folds=admitted,val_label_folds=admitted,fold_sha256=FOLD_SHA,
                      wave2_requires_scoped_opt_in=True)
    json_out(meta,record)
    return dict(manifest=meta.name,manifest_sha256=sha(meta),vector=vector.name,vector_sha256=record['targets']['sha256'],
                wave2_compatible=record['wave2_compatible'],scope=record.get('scope'))


def run(candidates, scores, extras, stock, panel_receipts, cfg, out, folds, *, fixture=False, scratch=None, audit=None, extra_col_names=None):
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    layouts = {k: d.layout for k, d in candidates.items()}
    val, test = layouts['val'], layouts['test']
    check_folds(folds, val.user)
    require(test.y is None and all(p.scoped is None for p in scores.values()), 'Stage-2 requires signed Train/W2H donors')
    anchor_exclude = parse_anchor_exclude(getattr(cfg, 'anchor_exclude', ''), scores)
    rich_comp = bool(getattr(cfg, 'rich_competition', False))
    sanitize_mode = getattr(cfg, 'sanitize_mode', mutant_utils.DEFAULT_SANITIZE_MODE)
    add_dwc = bool(getattr(cfg, 'add_donor_within_cat', True))
    anc_scale = _anchor_scale(cfg)
    blend_mode = getattr(cfg, 'family_blend_mode', 'prob_oof')
    blend_temp = float(getattr(cfg, 'family_blend_temp', 0.65))
    cat_refit_scale = float(getattr(cfg, 'cat_refit_scale', 1.15))
    lineage = {k: v.evidence for k, v in scores.items()}
    stage1 = anchor_rows(scores, test, 'test', exclude=anchor_exclude)[0]
    stage1_p = probabilities(stage1, test.offsets, temperature=PL_SOFTMAX_T)
    outputs = {stem: publish_pl(out, stem, stage1_p, test, lineage, updates=0, val_rows=0, fixture=fixture)
               for stem in ('test_pl_v3', 'test_pl_v3_stage1')}
    backend = Backends(cfg)
    import_module('sklearn.ensemble')
    with threadpool_limits(limits=1, user_api='blas'):
        data, widths = assemble(
            candidates, scores, extras, stock, scratch or out,
            val_cap=cfg.val_stock_columns, pl_cap=cfg.stock_columns,
            anchor_exclude=anchor_exclude, rich_competition=rich_comp,
            donor_conf_feats=getattr(cfg, 'donor_conf_feats', False),
            extra_col_names=extra_col_names,
            sanitize_mode=sanitize_mode,
            add_donor_within_cat=add_dwc,
            extra_drop_cols=getattr(cfg, 'drop_extra_cols', None),
        )
        san_report = widths['val'].get('sanitization')
        scope_set = [frozenset(b) for n in (range(1, 5) if cfg.export_nested else (1,))
                     for b in combinations(sorted(FOLDS), n)]
        if getattr(cfg, 'also_export_ex01', False) and EX01 not in scope_set:
            scope_set.append(EX01)
        scope_map, recs = {}, []
        ex01 = None
        oof = np.full(len(val.feed), np.nan, np.float32)
        short_control = np.full_like(oof, np.nan) if getattr(cfg, 'short_specialist', False) else None
        active_trees = active_tree_names(cfg)
        family_oof = {n: np.full_like(oof, np.nan) for n in active_trees}
        family_tests = {n: [] for n in active_trees}
        tests = []
        row_folds = np.repeat(folds, val.length)
        with threadpool_limits(limits=backend.hist_threads, user_api='openmp'):
            with ThreadPoolExecutor(max_workers=2) as pool:
                for block in scope_set:
                    entry, rec = tree_scope(data, folds, block, cfg, backend, pool if backend.parallel else None,
                                            keep_family=(len(block) == 1 or audit is not None), export_scoped_test=block == EX01)
                    recs.append(rec)
                    if cfg.export_nested:
                        scope_map[block] = entry if block != EX01 else dict(val=entry['val'])
                    if block == EX01:
                        ex01 = (entry['test'], rec)
                    if len(block) == 1:
                        take = np.isin(row_folds, list(block))
                        oof[take] = entry['val'][take]
                        if short_control is not None:
                            short_control[take] = entry['all_feeds']
                        tests.append(entry['test'])
                        for name, arr in family_oof.items():
                            arr[take] = entry['families'][name]
                        for name, ft in entry.get('families_test', {}).items():
                            family_tests[name].append(ft)
        require(np.isfinite(oof).all() and len(tests) == 5, 'missing stage2 held scores')
        final_test = np.mean(tests, axis=0)
        flat = dict(val=oof, test=final_test)
        if getattr(cfg, 'save_family_scores', False):
            np.savez(out / 'family_val_scores.npz', feed_id=val.feed, item_id=val.item, **{k: v.astype(np.float32) for k, v in family_oof.items()})
            np.savez(out / 'family_test_scores.npz', feed_id=test.feed, item_id=test.item, **{k: np.mean(v, axis=0).astype(np.float32) for k, v in family_tests.items()})
        masks = val_masks(val, test.user, candidates['val'].unseen, fixture=fixture)
        for h in (0, 256):
            masks[f'H{h}'] = masks['A_disjoint'] & (candidates['val'].history == h)
        if audit is not None:
            proof = audit.measure(flat, family_oof, layouts, masks, widths, recs)
        val_anchor = data['val'].anchor.copy()
        aw = float(getattr(cfg, 'anchor_weight', .30))
        outer_recs = [r for r in recs if len(r['excluded']) == 1]
        mean_fam_w = {
            n: round(float(np.mean([r['family_weights'][n] for r in outer_recs])), 6)
            for n in active_trees
        }
        manifest_binds = dict(
            recipe='S19_MEGA_tree_only',
            stage1_forecasts=lineage,
            optional_panels=panel_receipts,
            fold_sha256=FOLD_SHA,
            feature_widths=widths,
            rounds=cfg.rounds,
            early_stop_rounds=cfg.patience,
            tree_weights=mean_fam_w,
            family_blend_mode=blend_mode,
            family_blend_temp=blend_temp,
            anchor_weight=aw,
            anchor_scale=anc_scale,
            cat_eval_metric=getattr(cfg, 'cat_eval_metric', 'QuerySoftMax'),
            cat_refit_scale=cat_refit_scale,
            strong_reg=bool(getattr(cfg, 'strong_reg', False)),
            sanitize_mode=sanitize_mode,
            sanitization=san_report,
            add_donor_within_cat=add_dwc,
            dynamic_n46=N46,
            suppressed_diagnostic_columns=['same_user_later_hist_has_item'],
            latest_only=bool(getattr(cfg, 'latest_only', False)),
            include_full_s13=bool(getattr(cfg, 'include_full_s13', False)),
            watch_fraction=float(getattr(cfg, 'watch_fraction', .125)),
        )
        if getattr(cfg, 'feed_weight_mode', 'uniform') != 'uniform':
            manifest_binds['feed_weight_mode'] = cfg.feed_weight_mode
        if getattr(cfg, 'lgbm_trunc', None) is not None:
            manifest_binds['lgbm_truncation_level'] = cfg.lgbm_trunc
        if int(getattr(cfg, 'stock_select_top', 0) or 0) > 0:
            manifest_binds['stock_select_top'] = int(cfg.stock_select_top)
        if anchor_exclude:
            manifest_binds['anchor_exclude'] = sorted(anchor_exclude)
            manifest_binds['anchor_members'] = [k for k in scores if k not in anchor_exclude]
        if rich_comp:
            manifest_binds['rich_competition'] = RICH_COMP
        if short_control is not None:
            manifest_binds['short_specialist'] = dict(max_length=40, weight=.50, families=['LightGBM', 'XGBoost'])
        nested = None
        if cfg.export_nested:
            branchdir = write_legacy_nested(out / 'nested', scope_map, layouts, folds, manifest_binds, fixture=fixture)
            nested = dict(directory=branchdir.name, scopes=len(scope_map), manifest=SCOPE_FILE,
                          sha256=sha(branchdir / SCOPE_FILE))
        pairs = {s: descriptor(out, f'{s}_scores.npz', lo, flat[s]) for s, lo in layouts.items()}
        updates = sum(scope_iterations(rec) for rec in recs)
        clicks = np.add.reduceat(val.y, val.left)
        used_val_rows = int(val.length[(clicks > 0) & (clicks < val.length)].sum())
        manifest = dict(status='COMPLETE', arm='s19_mega', stage='val_oof', history=256, valft_input=True,
                        training_updates_on_val=updates, updates_units='retained supervised tree iterations',
                        val_labels_used_in_pipeline=used_val_rows, external_teacher=False, external_pack_fraction=0.,
                        test_labels_read=False, fixture=fixture, fold_sha256=FOLD_SHA,
                        predictions=pairs, nested=nested, binding=manifest_binds)
        json_out(out / 'forecast_manifest.json', manifest)
        if ex01 is not None:
            scoped_test, scope_record = ex01
            require(scope_record['excluded'] == [0, 1] and scope_record['fit_folds'] == [2, 3, 4],
                    'S19 PL training provenance includes a reserved Oracle B fold')
            scope_p = probabilities(z(scoped_test, test), test.offsets, temperature=PL_SOFTMAX_T)
            scoped_p = .65 * scope_p + .35 * stage1_p
            updates_01 = scope_iterations(scope_record)
            outputs['test_pl_v3_s19_ex01'] = publish_pl(out, 'test_pl_v3_s19_ex01', scoped_p, test,
                    dict(stage1=lineage, scoped_tree_proof=scope_record, s19_weight=.65, stage1_weight=.35),
                    updates=updates_01, val_rows=scope_record['val_label_rows'], fixture=fixture, scoped=True)
        full_refit_info = None
        if getattr(cfg, 'full_refit', False):
            allowed_all = mutant_utils.full_refit_eligible_feeds(val, latest_only=bool(getattr(cfg, 'latest_only', False)))
            rf_scale = float(getattr(cfg, 'full_refit_scale', 1.0))
            d2_w = float(getattr(cfg, 'fullrefit_day2_weight', mutant_utils.DEFAULT_FULLREFIT_DAY2_WEIGHT))
            med_trees = {
                n: mutant_utils.cv_median_budget(
                    [r['trees'][n]['prediction_iterations'] for r in outer_recs],
                    scale=rf_scale, lo=1, hi=cfg.rounds,
                )
                for n in active_trees
            }
            val_rf, test_rf = data['val'], data['test']
            rf_sub = subset(val_rf, allowed_all, cfg, day2_weight=d2_w)
            rf_seed = SEED + 99991
            select_k = int(getattr(cfg, 'stock_select_top', 0) or 0)
            if select_k > 0 and isinstance(val_rf.x, StockProjection) and len(val_rf.x.columns) > select_k:
                own_width = val_rf.x.own.shape[1]
                anchored_sel = any(n not in FULL_TREES for n in active_trees)
                chosen_pos, chosen_cols, _ = select_stock_columns(
                    rf_sub, val_rf.x, select_k, cfg, backend, rf_seed, anchored=anchored_sel)
                col_mask = np.concatenate((np.arange(own_width, dtype=np.intp),
                                           own_width + np.asarray(chosen_pos, dtype=np.intp)))
                rf_sub = Subset(np.ascontiguousarray(rf_sub.x[:, col_mask]), rf_sub.y, rf_sub.anchor, rf_sub.length, rf_sub.feed_weight)
                val_rf = Matrix(val_rf.lo, StockProjection(val_rf.x.own, val_rf.x.source, chosen_cols, val_rf.x.must), val_rf.anchor, val_rf.wide, val_rf.unseen)
                if isinstance(test_rf.x, StockProjection):
                    test_rf = Matrix(test_rf.lo, StockProjection(test_rf.x.own, test_rf.x.source, chosen_cols, test_rf.x.must),
                                     test_rf.anchor, test_rf.wide, test_rf.unseen)
            test_rows_all = np.arange(len(test.feed))
            rf_zt = []
            with threadpool_limits(limits=backend.hist_threads, user_api='openmp'):
                for n in active_trees:
                    (m_rf, cnt_rf), _ = fit_tree(n, rf_sub, None, med_trees[n], cfg, backend, rf_seed)
                    rf_zt.append(z(tree_predict(n, m_rf, cnt_rf, test_rf, test_rows_all, backend, anchor_scale=anc_scale), test))
            rf_w = np.asarray([mean_fam_w[n] for n in active_trees], dtype=np.float64)
            rf_w /= max(rf_w.sum(), 1e-12)
            rf_test = blend_family_scores(
                rf_zt, test_rf.anchor, test.left, test.length, rf_w, aw, mode=blend_mode, temp=blend_temp
            )
            rf_budget = {'trees': med_trees, 'scale': rf_scale, 'family_weights': mean_fam_w}
            if getattr(cfg, 'short_specialist', False):
                sh_all = allowed_all[val.length[allowed_all] <= 40]
                t_sh = np.flatnonzero(test.length <= 40)
                if len(sh_all) >= 2 and len(t_sh) > 0:
                    sh_med = {
                        sn: mutant_utils.cv_median_budget(
                            [r['short_specialist']['trees'][sn]['best_iteration'] for r in outer_recs],
                            scale=rf_scale, lo=1, hi=min(cfg.rounds, 120),
                        )
                        for sn in ('lgbm_lambdarank', 'xgb_rank_ndcg')
                    }
                    sh_sub = subset(val_rf, sh_all, cfg, day2_weight=d2_w)
                    t_sh_rows = feed_rows(test, t_sh)
                    t_sh_sizes = test.length[t_sh]
                    t_sh_left = np.r_[0, np.cumsum(t_sh_sizes)[:-1]]
                    sh_parts = []
                    for sn in ('lgbm_lambdarank', 'xgb_rank_ndcg'):
                        (ms, cs), _ = fit_tree(sn, sh_sub, None, sh_med[sn], cfg, backend, rf_seed)
                        sh_parts.append(feed_z(tree_predict(sn, ms, cs, test_rf, t_sh_rows, backend, anchor_scale=anc_scale), t_sh_left, t_sh_sizes))
                    rf_test[t_sh_rows] = .50 * feed_z(rf_test[t_sh_rows], t_sh_left, t_sh_sizes) + .25 * (sh_parts[0] + sh_parts[1])
                    rf_budget['short_trees'] = sh_med
            full_refit_info = mutant_utils.publish_fullrefit_outputs(
                out, test, final_test, rf_test, arm='s19_mega', refit_budget=rf_budget,
                fit_feeds=int(len(allowed_all)), val_label_rows=int(val.length[allowed_all].sum()), fixture=fixture,
                extra_meta=mutant_utils.fullrefit_day2_meta(val, allowed_all, d2_w),
            )
            print('S19_FULL_REFIT_DONE', full_refit_info, flush=True)
        if audit is None:
            data.pop('val', None)
            if stock:
                stock[0].pop('val', None)
            gc.collect()
            tw = data['test'].wide
            if isinstance(tw, StockProjection) and len(tw.columns) < tw.source.shape[1]:
                pl_cols = list(tw.columns)
                compact_src = np.ascontiguousarray(tw.source[:, pl_cols], dtype=np.float32)
                data['test'] = Matrix(data['test'].lo, None, data['test'].anchor,
                                      StockProjection(tw.own, compact_src, list(range(len(pl_cols))), ()))
                if stock:
                    stock[0].pop('test', None)
                del tw, compact_src
                gc.collect()
        print('S19_PRE_PL_COMMIT_OK', 'rss_gb=', memory_guard(cfg), flush=True)
        stage2_p = probabilities(z(final_test, test), test.offsets, temperature=PL_SOFTMAX_T)
        target = .65 * stage2_p + .35 * stage1_p
        dist, training_pl = distill_test(data['test'], target, cfg, backend)
        augment = .75 * target
        for pred in dist.values():
            augment = augment + .125 * probabilities(z(pred, test), test.offsets, temperature=PL_SOFTMAX_T)

    receipt = dict(stage1=lineage, stage2_forecast_manifest_sha256=sha(out / 'forecast_manifest.json'),
                   teacher_stage2_weight=.65, teacher_stage1_weight=.35, test_distilled_crossfit=training_pl,
                   final_teacher_weight=.75, final_distilled_weights={k: .125 for k in PL_TREES})
    outputs['test_pl_v3_s19'] = publish_pl(out, 'test_pl_v3_s19', augment, test, receipt, updates=updates,
                                           val_rows=used_val_rows, fixture=fixture, aug=True)
    score = ab_result(dict(Stage1=val_anchor, S19_MEGA=oof), val, masks, ['Stage1'])
    fam_score = ab_result(dict(Stage1=val_anchor, **family_oof), val, masks, ['Stage1'])
    run_report = dict(
        status='COMPLETE', fixture=fixture, feature_widths=widths, nested=nested,
        val_metrics=score, family_metrics=fam_score, scopes=recs, test_distilled=training_pl, pl_outputs=outputs,
        total_cpu_threads=backend.total, lightgbm_threads=backend.light_threads,
        requested_gpu=backend.want_gpu, gpu_fallbacks=backend.fallbacks,
        latest_only=bool(getattr(cfg, 'latest_only', False)), active_trees=list(active_trees),
        include_full_s13=bool(getattr(cfg, 'include_full_s13', False)),
        anchor_scale=anc_scale, cat_eval_metric=getattr(cfg, 'cat_eval_metric', 'QuerySoftMax'),
        cat_refit_scale=cat_refit_scale, strong_reg=bool(getattr(cfg, 'strong_reg', False)),
        family_blend_mode=blend_mode, family_blend_temp=blend_temp, family_weights_mean=mean_fam_w,
        sanitize_mode=sanitize_mode, sanitization=san_report, add_donor_within_cat=add_dwc,
        suppressed_diagnostic_columns=['same_user_later_hist_has_item'],
        test_labels_read=False, external_pack_fraction=0., peak_rss_gb=memory_guard(cfg),
        seconds=round(time.monotonic() - started, 2),
    )
    if short_control is not None:
        require(np.isfinite(short_control).all() and np.array_equal(oof[np.repeat(val.length > 40, val.length)],
                      short_control[np.repeat(val.length > 40, val.length)]), 'short routing changed a long feed')
        run_report['short_specialist_oof'] = ab_result(dict(AllFeeds=short_control, ShortRoute=oof), val, masks, ['AllFeeds'])
    if getattr(cfg, 'feed_weight_mode', 'uniform') != 'uniform':
        run_report['feed_weight_mode'] = cfg.feed_weight_mode
    if abs(float(getattr(cfg, 'unseen_feed_weight', 1.0)) - 1.0) > 1e-12:
        run_report['unseen_feed_weight'] = float(cfg.unseen_feed_weight)
        run_report['unseen_weight_scope'] = getattr(cfg, 'unseen_weight_scope', 'long_unseen')
    if 'test_pl_v3_s19_ex01' in outputs:
        run_report['ex01_pl'] = outputs['test_pl_v3_s19_ex01']
    if full_refit_info is not None:
        run_report['full_refit'] = full_refit_info
    if getattr(cfg, 'lgbm_trunc', None) is not None:
        run_report['lgbm_truncation_level'] = cfg.lgbm_trunc
    if int(getattr(cfg, 'stock_select_top', 0) or 0) > 0:
        run_report['stock_select_top'] = int(cfg.stock_select_top)
    if anchor_exclude:
        run_report['anchor_exclude'] = sorted(anchor_exclude)
        run_report['anchor_members'] = [k for k in scores if k not in anchor_exclude]
    if rich_comp:
        run_report['rich_competition'] = True
    json_out(out / REPORT, run_report)
    if audit is not None:
        audit.complete(proof, run_report)
        if stock and time.monotonic() - started < 12600:
            cols = [stock[1].index(n) for n in stock[2]]
            with threadpool_limits(limits=1, user_api='blas'):
                compact = matched_compact_lgbm(data['val'], folds, cfg, backend, cols, started + 16200)
            audit.compact(proof, compact, family_oof['lgbm_lambdarank'], val, masks, len(cols))
    print('S19_STAGE2_COMPLETE', len(recs), run_report['seconds'], flush=True)
    return run_report


STOCK_SOURCES = (
    'owner/avito-s13-click-bundle-export/2',
    'owner/avito-s15-fresh128-steps/1',
    'owner/avito-s15-covis512/1',
    'owner/avito-s15-train512-click-graph/1',
    'owner/avito-s14-super-physics/1',
    'owner/avito-s14b-128d-surface-fdecomp/1',
    'owner/avito-s15-twins128/1',
    'owner/avito-s15-samecat128-val/1',
    'owner/avito-s15-samecat128-test/1',
    'owner/avito-n33-w2h-graph-324k/1',
)
OPTIONAL_SOURCES = dict(
    titan_control='owner/avito-s16-titan1-feats/1',
    novelty='owner/avito-s15-train512-click-graph/1',
    n38='owner/avito-n38-knn15-market/1',
    n43='owner/avito-n43-closest-hist-panel/2',
    cold_cf='owner/avito-cold-cf-bridge-cpu/1',
)


def inventory():
    return dict(raw_dataset='owner/avito-raw',pack_vt_kernel='owner/avito-pack2-vt/1',
                stock_kernels=STOCK_SOURCES,optional_kernels=OPTIONAL_SOURCES,stock_receipt_pins=S18_PINS,
                reusable_local_bundle='work/diag21/s18_mega_kernel/run.py',
                clean_forecasts='one sealed forecast_manifest.json and full CANON Val/Test scores per directory')


def stage1_inputs(arguments, layouts, prob_names):
    all_scores = {}
    for item in arguments:
        name,sep,folder = item.partition('=')
        require(sep and name and folder and name not in all_scores,'expected unique NAME=DIR predictions')
        path = Path(folder)
        claim = json.loads((path/'forecast_manifest.json').read_bytes())
        provenance = claim.get('training_lineage',{})
        require(claim['status']=='COMPLETE' and claim['external_teacher'] is False
                and claim.get('slot_policy','slot1_clean')=='slot1_clean' and claim.get('training_complete',True) is True
                and claim.get('external_pack_fraction',0.) == 0.
                and not claim.get('val_used_for_earlier_checkpoint_selection')
                and claim.get('val_labels_used_in_pipeline',0)==0
                and not claim.get('test_labels_read',False) and not provenance.get('test_pl_sha256')
                and not claim.get('test_pl_sha256') and claim.get('test_rows',0)==0,
                f'{name}: this clean Stage-1 input requires Train/W2H-only provenance')
        all_scores.update(specs([],f'{name}={path}'))
    require(bool(all_scores),'at least one signed Train/W2H source is required')
    return read_scores(all_scores,layouts,{},set(prob_names))


def check_test_pl_reader(out, lo, outputs):
    if os.name=='nt':
        sys.modules.setdefault('resource',ModuleType('resource'))
    import n44_test_pl as n44

    reverse = np.concatenate([np.arange(l,l+n)[::-1] for l,n in zip(lo.left,lo.length,strict=True)])
    native = lo.feed[reverse],lo.item[reverse]
    order = np.lexsort((native[1],native[0]))
    entry = dict(view=dict(c_off=lo.offsets,feed_id=lo.feed[lo.left],item_id=native[1]),
                 feed=native[0],item=native[1],order=order)
    accepted = []
    with patch.object(n44,'TEST_FEEDS',len(lo.left)),patch.object(n44,'CANON',{'test':(len(lo.feed),key_sha(*lo.keys))}):
        for name,outcome in outputs.items():
            meta = out/outcome['manifest']
            if name in ('test_pl_v3_s19','test_pl_v3_s19_ex01'):
                try:
                    n44.TestPLStream(entry,meta,outcome['manifest_sha256'],fixture=True)
                except ValueError as exc:
                    require('eligible signed label-free' in str(exc),'stage2 rejection did not reach the lineage guard')
                else:
                    raise ValueError('Wave 2 incorrectly accepts Val-trained PL')
            else:
                exact = n44.TestPLStream(entry,meta,outcome['manifest_sha256'],fixture=True)
                require(np.array_equal(exact.target[order],np.load(out/outcome['vector'],allow_pickle=False)),
                        'Wave 2 native feed scatter changed')
                accepted.append(name)
                try:
                    n44.TestPLStream(entry,meta,'0'*64,fixture=True)
                except ValueError as exc:
                    require('manifest SHA changed' in str(exc),'incorrect manifest rejection')
                else:
                    raise ValueError('Wave 2 accepted a corrupted manifest hash')
        good = outputs['test_pl_v3_stage1']
        path = out/good['vector']
        altered = np.load(path,allow_pickle=False)
        altered[0] += .001
        npy_atomic(path,altered)
        try:
            n44.TestPLStream(entry,out/good['manifest'],good['manifest_sha256'],fixture=True)
        except ValueError as exc:
            require('vector SHA changed' in str(exc),'incorrect target SHA rejection')
        else:
            raise ValueError('Wave 2 accepted a corrupted vector')
    return dict(accepted=accepted,stage2_rejected=True,manifest_and_vector_tampering_rejected=True,
                native_order_exact=True)


def real_probe(project,out):
    from s18_final_blender import validate_keys

    root = project/'data/competition'
    here = project/'work/diag21'
    plan,compact = stock_plan(here,here/'s18_mega_kernel/run.py')
    names = [n for fields,_,_ in plan['val'] for n in fields]
    require(len(names)==len(set(names)) and len(compact)==25 and set(compact)<=set(names)
            and all('n16' not in n.lower() for n in names),'stock reintroduced the old forecast anchor')
    novelty = here/'out_s15_train512_click_graph/s15_train512_click_graph.parquet'
    require(sha(novelty)==NOVEL_SHA,'local signed novelty file changed')
    lo = read_layout(root,'val')
    c = read_candidates(root,project/'data/features/nn',novelty,'val',lo)
    folds = official_folds(lo)
    chosen = np.unique([0,1,2,np.argmax(lo.length),np.argmax(c.history),len(lo.left)-1])
    rows = feed_rows(lo,chosen)
    part = Layout(lo.feed[rows],lo.item[rows],lo.user[chosen],lo.ts[chosen],lo.y[rows])
    small = Candidates(part,c.embedding_rows[rows],c.embeddings,c.cat[rows],c.numbers[rows],
                       c.history[chosen],c.unseen[rows])
    with threadpool_limits(limits=1,user_api='blas'):
        got = dynamic_n46(small,z(c.x_z[rows,4],part))
    require(got.shape==(len(rows),4) and np.isfinite(got).all(),'real schema dynamic N46 changed')
    market = here/'n40_panels_4files/n38_knn15_market_vt.parquet'
    x = (pl.scan_parquet(market).filter(~pl.col('is_test')).select('feed_id','item_id','m15_f4_diff').head(500).collect())
    target_rows = len(x)
    k = (lo.feed[:target_rows],lo.item[:target_rows])
    validate_keys(tuple(x[n].to_numpy() for n in ('feed_id','item_id')),(target_rows,key_sha(*k)))
    tmp = out/'real_schema_probe.parquet'
    x.write_parquet(tmp)
    base_view = type('KeyView',(),{'feed':k[0],'item':k[1]})()
    loaded = np.empty((target_rows,1),np.float32)
    panel_blocks([tmp],['m15_f4_diff'],'val',base_view,loaded,0,False)
    require(np.allclose(loaded[:,0],x['m15_f4_diff'].to_numpy(),equal_nan=True),'stock panel reader changed a real column')
    cold = here/'out_cold_cf_bridge/cold_cf_features.npz'
    real_layouts = {'val':lo,'test':read_layout(root,'test')}
    loaded_cold, cold_receipts = panels([str(cold)],real_layouts)
    require(len(cold_receipts)==1 and all(v.shape==(len(real_layouts[s].feed),4) and np.isfinite(v).all()
                                        for s,v in loaded_cold.items()), 'Cold-CF Stage-2 panel failed its real schema')
    cf_v2 = here/'out_cold_cf_v2/cold_cf_v2_features.npz'
    lou = here/'out_lou_split_hist/lou_split_hist_features.npz'
    loaded, new_receipts, raw_width = load_entry_panels([str(cf_v2)],lou,real_layouts)
    require(len(new_receipts)==2 and raw_width==8 and all(v.shape==(len(real_layouts[s].feed),16)
            and np.isfinite(v).all() for s,v in loaded.items()),'combined real Cold-CF v2 and LOU inputs failed')
    return dict(real_feeds=len(chosen),real_rows=len(rows),n46_columns=len(N46),stock_schema_rows=target_rows,
                stock_available_columns=len(names),full_val_rows=len(lo.feed),history_max=int(small.history.max()),
                fold_feeds=np.bincount(folds).tolist(),cold_cf_shapes={s:list(v.shape) for s,v in loaded_cold.items()},
                cold_cf_v2_and_lou={s:list(v.shape) for s,v in loaded.items()})


def smoke(project, out, weight='uniform', specialist=False, *, include_full_s13=False,
          stock_select_top=0, anchor_exclude='', rich_competition=False,
          export_nested=True, also_export_ex01=False, save_family_scores=False, lgbm_trunc=300,
          donor_conf_feats=False, sanitize_mode='tier1_louz', add_donor_within_cat=True,
          anchor_scale=0.70, cat_eval_metric='QuerySoftMax', cat_refit_scale=1.15,
          strong_reg=False, family_blend_mode='prob_oof', family_blend_temp=0.65,
          full_refit=False, fullrefit_day2_weight=1.40, trees=None, extra_panel_npzs=(),
          drop_extra_cols=()):
    import psutil

    started = time.monotonic()
    local_limit()
    sys.path.append(str(project / 'src'))
    rng = np.random.default_rng(SEED)
    custom_mode = bool(stock_select_top or anchor_exclude or rich_competition or donor_conf_feats
                       or not export_nested or also_export_ex01 or save_family_scores or include_full_s13
                       or full_refit or strong_reg or trees or extra_panel_npzs)
    stock_width = max(12, stock_select_top + 24) if stock_select_top > 0 else 12
    pl_cap = 8 if stock_width == 12 else max(8, stock_width - 4)
    cfg = argparse.Namespace(
        threads=2, gpu=False, gpu_device=0, smoke=True, rounds=4, patience=2,
        lgbm_trunc=lgbm_trunc,
        export_nested=export_nested, also_export_ex01=also_export_ex01,
        save_family_scores=save_family_scores, include_full_s13=include_full_s13,
        val_stock_columns=0, stock_columns=pl_cap, feed_weight_mode=weight,
        short_specialist=specialist, stock_select_top=stock_select_top,
        anchor_exclude=anchor_exclude, rich_competition=rich_competition, donor_conf_feats=donor_conf_feats,
        sanitize_mode=sanitize_mode, add_donor_within_cat=add_donor_within_cat,
        anchor_scale=anchor_scale, cat_eval_metric=cat_eval_metric, cat_refit_scale=cat_refit_scale,
        strong_reg=strong_reg, family_blend_mode=family_blend_mode, family_blend_temp=family_blend_temp,
        full_refit=full_refit, full_refit_scale=1.0, fullrefit_day2_weight=fullrefit_day2_weight,
        trees=trees, drop_extra_cols=drop_extra_cols,
    )
    for mode, power in (('inv_len', 1), ('inv_sqrt_len', .5)):
        q = query_weights(np.array([5, 20, 50]), argparse.Namespace(feed_weight_mode=mode))
        require(np.isclose(q.mean(), 1.) and np.isclose(q[0] / q[1], 4 ** power), 'query weight normalization changed')
    c = dict(val=fixture_split(rng, 'val', 60), test=fixture_split(rng, 'test', 28))
    layouts = {s: r.layout for s, r in c.items()}
    val, test = layouts['val'], layouts['test']
    fold = (val.user % 5).astype(np.int32)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='s19-stage2-smoke-', dir=out) as folder:
        root = Path(folder)
        excl_list = [x.strip() for x in anchor_exclude.split(',') if x.strip()] if anchor_exclude else []
        donor_names = ['D0', 'D1'] + [n for n in excl_list if n not in ('D0', 'D1')]
        model_dirs = []
        for j, dname in enumerate(donor_names):
            candidate = {s: rng.normal(size=len(lo.feed)).astype(np.float32) for s, lo in layouts.items()}
            path = root / f'donor{j}'
            write_fixture_forecast(path, layouts, candidate)
            model_dirs.append(f'{dname}={path}')
        sources = stage1_inputs(model_dirs, layouts, [])
        anchor, members = anchor_rows(sources, val, 'val', exclude=anchor_exclude)
        require(members.shape == (len(val.feed), len(donor_names)), 'anchor_rows dropped excluded member from features')
        if excl_list:
            kept_sources = {k: v for k, v in sources.items() if k not in set(excl_list)}
            ref_anchor, _ = anchor_rows(kept_sources, val, 'val')
            require(np.array_equal(anchor, ref_anchor), '--anchor-exclude did not match non-excluded anchor mean')
        d = dynamic_n46(c['val'], anchor)
        require(np.allclose(d[1:3, 1], [anchor[1] - anchor[2], anchor[2] - anchor[1]], atol=1.e-6)
                and np.array_equal(d[1:3, 1], d[1:3, 2]), 'N46 lost a known identical item pair')
        c['val'].f2[1:3] = 918273.5
        c['val'].valid_f2[1:3] = True
        require(np.allclose(dynamic_n46(c['val'], anchor)[1:3, 3], anchor[[2, 1]]), 'same-f2 exclusion changed')
        if rich_competition:
            rc = dynamic_rich_competition(c['val'], anchor)
            require(rc.shape == (len(val.feed), len(RICH_COMP)) and rc.dtype == np.float32 and np.isfinite(rc).all(),
                    'rich competition shape/dtype/finiteness failed')
        extra = {s: rng.normal(size=(len(l.feed), 3)).astype(np.float32) for s, l in layouts.items()}
        extra_names = ['ext0', 'ext1', 'ext2']
        if extra_panel_npzs:
            extra, _, extra_names = mutant_utils.load_extra_panel_npzs(
                extra_panel_npzs, layouts, existing_extras=extra, existing_col_names=extra_names,
                drop_cols=drop_extra_cols,
            )
        stock_names = [f'x{k}' for k in range(stock_width)]
        stock_must = ['x0', 'x2']
        stock = ({s: rng.normal(size=(len(l.feed), stock_width)).astype(np.float32) for s, l in layouts.items()},
                 stock_names, stock_must)
        stock_run = (dict(stock[0]), stock[1], stock[2])
        report = run(c, sources, extra, stock_run, {}, cfg, root, fold, fixture=True, extra_col_names=extra_names)
        if specialist:
            require('short_specialist_oof' in report and all(set(r['short_specialist']['trees']) ==
                        {'lgbm_lambdarank', 'xgb_rank_ndcg'} for r in report['scopes']),
                    'short specialist is missing an isolated branch or OOF report')
        expected_scopes = 30 if export_nested else (6 if also_export_ex01 else 5)
        expected_trees = set(active_tree_names(cfg))
        require(len(report['scopes']) == expected_scopes and set(report['test_distilled']) == set(PL_TREES) and
                all(w['rank_stock'] == stock_width for w in report['feature_widths'].values()) and
                report['feature_widths']['test']['distill'] == report['feature_widths']['test']['rank'] - 4 and
                stock_columns(stock[1], stock[2], 1) == ['x0'] and
                all(set(q['trees']) == expected_trees and all(1 <= t['best_iteration'] <= cfg.rounds for t in q['trees'].values())
                    for q in report['scopes']), 'a tree family or ES scope was skipped')
        if stock_select_top > 0:
            expected_after = min(stock_width, max(stock_select_top, len(stock_must)))
            require(all(q.get('stock_select', {}).get('stock_before') == stock_width and
                        q.get('stock_select', {}).get('stock_after') == expected_after and
                        q.get('stock_select', {}).get('must_kept') == len(stock_must)
                        for q in report['scopes']), 'stock_select report mismatch')
        if save_family_scores:
            require((root / 'family_val_scores.npz').is_file() and (root / 'family_test_scores.npz').is_file(),
                    'family score exports missing')
        if export_nested:
            require(report['nested']['scopes'] == 30, 'nested scope count mismatch')
            shelf = root / 'nested'
            scoped = load_scoped(shelf / SCOPE_FILE, fixture=True)
            nested = read_scores(specs([], f'S19={root}'), layouts, {'S19': str(shelf)}, set(), fixture=True)
            check_upstreams(nested, True, False)
            require(max(map(len, scoped)) == 4, 'four-excluded evaluation branch missing')
            box = Prediction({}, {}, scoped)
            for block in scoped:
                predict = box.read('val', block, fold, layouts)
                require(np.array_equal(np.isfinite(predict), np.isin(np.repeat(fold, val.length), list(block))),
                        'scoped output contains other rows')
            strict = inputs_from([f'S19={root}', model_dirs[0]], layouts, {'S19': str(shelf) + '#S19'}, {}, False)[0]
            require(all(np.isfinite(strict.vals(i, layouts, fold)['val']).all() for i in FOLDS), 'strict final blender rejected a branch')
        else:
            require(report['nested'] is None, 'fast-outer-only unexpectedly exported nested scopes')
        pl_proof = check_test_pl_reader(root, test, report['pl_outputs'])
        if export_nested or also_export_ex01:
            scoped_meta = json.loads((root / 'test_pl_v3_s19_ex01_meta.json').read_bytes())
            require(scoped_meta['excluded_folds'] == [0, 1] and scoped_meta['fit_folds'] == scoped_meta['val_label_folds'] == [2, 3, 4]
                    and scoped_meta['scope'] == 'oracle_b_folds_01_clean' and scoped_meta['external_teacher'] is False,
                    'scoped PL manifest is not Oracle B clean')
        with threadpool_limits(limits=1, user_api='openmp'):
            matrices, _ = assemble(c, sources, extra, stock if stock_select_top > 0 else None, root,
                                   anchor_exclude=anchor_exclude, rich_competition=rich_competition,
                                   extra_col_names=extra_names, sanitize_mode=sanitize_mode,
                                   add_donor_within_cat=add_donor_within_cat)
            f = frozenset((0, 2, 3, 4))
            original = val.y.copy()
            before, _ = tree_scope(matrices, fold, f, cfg, Backends(cfg), None)
            val.y[np.repeat(np.isin(fold, list(f)), val.length)] ^= 1
            after, _ = tree_scope(matrices, fold, f, cfg, Backends(cfg), None)
            val.y[:] = original
            require(np.array_equal(before['val'], after['val'], equal_nan=True),
                    'forbidden Val labels changed a scoped model')
            first, _ = tree_scope(matrices, fold, EX01, cfg, Backends(cfg), None, export_scoped_test=True)
            val.y[np.repeat(np.isin(fold, list(EX01)), val.length)] ^= 1
            altered, _ = tree_scope(matrices, fold, EX01, cfg, Backends(cfg), None, export_scoped_test=True)
            val.y[:] = original
            require(np.array_equal(first['test'], altered['test']), 'reserved Val labels changed the scoped Test teacher')
        real = None if custom_mode else real_probe(project, root)
    memory = psutil.Process().memory_info()
    rss = max(memory.rss, getattr(memory, 'peak_wset', 0)) / 1e6
    require(rss < 10_000, 'CPU smoke exceeded the memory ceiling')
    result = dict(status='PASS', script_sha256=sha(Path(__file__)), synthetic_scopes=expected_scopes,
                  supervised_families=list(expected_trees), distill_families=PL_TREES, inner_es_exercised=True,
                  outer_label_flip_invariant=True, strict_listwise_and_blender=export_nested,
                  test_pl=pl_proof, ex01_test_invariant=True,
                  real=real, peak_cpu_rss_mb=round(rss, 2), seconds=round(time.monotonic() - started, 2),
                  feed_weight_mode=weight, short_specialist=specialist, include_full_s13=include_full_s13,
                  stock_select_top=stock_select_top, anchor_exclude=excl_list, rich_competition=rich_competition,
                  also_export_ex01=also_export_ex01, save_family_scores=save_family_scores,
                  sanitize_mode=sanitize_mode, add_donor_within_cat=add_donor_within_cat,
                  anchor_scale=anchor_scale, cat_eval_metric=cat_eval_metric, strong_reg=strong_reg,
                  family_blend_mode=family_blend_mode, full_refit=full_refit,
                  fullrefit_day2_weight=fullrefit_day2_weight)
    json_out(out / 's19_gpu_stage2_cpu_proof.json', result)
    print('S19_STAGE2_CPU_PASS', result, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke', '--fixture', dest='smoke', action='store_true')
    p.add_argument('--inventory', action='store_true')
    p.add_argument('--project', type=Path,
                   default=next((d for d in Path(__file__).resolve().parents if (d / 'src').is_dir()),
                                Path(__file__).resolve().parents[-1]))
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--gpu-device', type=int, default=0)
    p.add_argument('--threads', type=int, default=min(48, os.cpu_count() or 1))
    p.add_argument('--rounds', type=int, default=350)
    p.add_argument('--lgbm-trunc', type=int, default=300, help='LambdaRank train cutoff (v3 default: 300)')
    p.add_argument('--patience', type=int, default=60)
    p.add_argument('--feed-weight-mode', choices=('uniform', 'inv_len', 'inv_sqrt_len'), default='uniform')
    p.add_argument('--unseen-feed-weight', type=float, default=1.0, help='Importance multiplier for unseen-heavy feeds (1.0=off)')
    p.add_argument('--unseen-weight-scope', choices=('long_unseen', 'all_unseen', 'hard_long_unseen50'), default='long_unseen')
    p.add_argument('--full-refit', action='store_true', help='After 5-fold OOF finishes untouched, refit 100%%-Val for Test')
    p.add_argument('--full-refit-scale', type=float, default=1.0)
    p.add_argument('--fullrefit-day2-weight', type=float, default=1.40, help='Day-2 recency weight applied STRICTLY inside --full-refit (default: 1.40)')
    p.add_argument('--sanitize-mode', choices=('none', 'tier1', 'tier1_louz', 'tier12_louz'), default='tier1_louz',
                   help='Feature sanitization mode (default: tier1_louz)')
    p.add_argument('--extra-panel-npzs', action='append', default=[],
                   help='Comma/semicolon-separated (or repeatable) extra aligned NPZ panels (val, test, columns/cols/names)')
    p.add_argument('--drop-extra-cols', action='append', default=[],
                   help='Comma-separated (or repeatable) column names to exclude from extra panels (e.g. high-KS cols)')
    dwc_grp = p.add_mutually_exclusive_group()
    dwc_grp.add_argument('--add-donor-within-cat', dest='add_donor_within_cat', action='store_true', default=True,
                         help='Add leak-free per-feed within-category donor & decomposed-dispersion features (default: ON)')
    dwc_grp.add_argument('--no-donor-within-cat', dest='add_donor_within_cat', action='store_false',
                         help='Disable within-category donor & decomposed-dispersion features')
    p.add_argument('--short-specialist', action='store_true')
    p.add_argument('--latest-only', action='store_true')
    p.add_argument('--include-full-s13', action='store_true', help='include all 776 clean 0%-pack S13 columns (1028 stock total)')
    p.add_argument('--skip-hist-gbr', action='store_true')
    p.add_argument('--trees', default=None, help='comma-separated tree families from ALL_TREES')
    p.add_argument('--anchor-weight', type=float, default=.30)
    p.add_argument('--anchor-scale', type=float, default=0.70, help='RES07 damped baseline scale for anchored trees (default: 0.70)')
    p.add_argument('--cat-eval-metric', choices=('QuerySoftMax', 'NDCG:top=300;type=Base'), default='QuerySoftMax',
                   help='CatBoost eval_metric for QuerySoftMax trees (default: QuerySoftMax)')
    p.add_argument('--cat-refit-scale', type=float, default=1.15, help='CatBoost 4-fold refit tree multiplier (default: 1.15)')
    p.add_argument('--strong-reg', action='store_true', help='Arm6 stronger tree regularization (reg_lambda=60, reg_alpha=5, min_child=200)')
    p.add_argument('--family-blend-mode', choices=('prob_oof', 'linear_equal'), default='prob_oof',
                   help='S19 family blending mode: prob-space watch-OOF weighted (default) or legacy linear 1/M')
    p.add_argument('--family-blend-temp', type=float, default=0.65, help='Softmax temperature for prob_oof family blending (default: 0.65)')
    p.add_argument('--anchor-exclude', type=str, default='', help='comma-separated --stage1-forecasts names excluded from anchor mean (kept as own features)')
    p.add_argument('--rich-competition', action='store_true', help='add 8 per-feed category competition and top-40 embedding anti-duplication features to own')
    p.add_argument('--donor-conf-feats', action='store_true', help='add label-free Stage-1 confidence and disagreement features')
    p.add_argument('--watch-fraction', type=float, default=.125)
    p.add_argument('--save-family-scores', action='store_true')
    p.add_argument('--competition-root', type=Path)
    p.add_argument('--pack-vt', type=Path)
    p.add_argument('--novelty', type=Path)
    p.add_argument('--stage1-forecasts', action='append', default=[])
    p.add_argument('--probability-inputs', nargs='+', default=[])
    p.add_argument('--extra-panels', nargs='+', default=[])
    p.add_argument('--lou-hist-panel', type=Path)
    p.add_argument('--s18-stock-root', type=Path)
    p.add_argument('--s18-source', type=Path)
    p.add_argument('--stock-columns', type=int, default=512, help='max frozen stock features for wide Test PL, 0 means all')
    p.add_argument('--val-stock-columns', type=int, default=0, help='max frozen stock features for Val rankers, 0 means all')
    p.add_argument('--stock-select-top', type=int, default=0, help='per-fold fit-only LightGBM gain selector keeping top K stock columns (+ all own and COMPACT), 0 means off')
    p.add_argument('--output-dir', '--out', dest='output_dir', type=Path)
    p.add_argument('--max-rss-gb', type=float, default=0.)
    p.add_argument('--proof-controls', type=Path, help='pinned old baselines and held controls, only used in the five-fold proof')
    p.add_argument('--proof-control-sha', help='hash of the pinned old S18 report')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--export-nested', dest='export_nested', action='store_true', default=True)
    mode.add_argument('--fast-outer-only', dest='export_nested', action='store_false')
    p.add_argument('--also-export-ex01', action='store_true', help='also export scoped Oracle-B clean test_pl_v3_s19_ex01 in fast-outer-only mode')
    args = p.parse_args()
    if args.inventory:
        print(json.dumps(inventory(), indent=2), flush=True)
        return
    require(args.output_dir is not None, 'supply --output-dir')
    require(args.stock_select_top >= 0, '--stock-select-top must be nonnegative')
    require(args.lgbm_trunc is None or args.lgbm_trunc >= 1, '--lgbm-trunc must be positive')
    require(0.0 <= args.anchor_scale <= 2.0 and 0.5 <= args.cat_refit_scale <= 2.0 and 0.05 <= args.family_blend_temp <= 5.0
            and 0.25 <= args.fullrefit_day2_weight <= 5.0, 'invalid v3 S19 scaling or temperature parameter')
    if args.smoke:
        smoke(args.project, args.output_dir, args.feed_weight_mode, args.short_specialist,
              include_full_s13=args.include_full_s13, stock_select_top=args.stock_select_top,
              anchor_exclude=args.anchor_exclude, rich_competition=args.rich_competition,
              export_nested=args.export_nested, also_export_ex01=args.also_export_ex01,
              save_family_scores=args.save_family_scores, lgbm_trunc=args.lgbm_trunc,
              donor_conf_feats=args.donor_conf_feats, sanitize_mode=args.sanitize_mode,
              add_donor_within_cat=args.add_donor_within_cat, anchor_scale=args.anchor_scale,
              cat_eval_metric=args.cat_eval_metric, cat_refit_scale=args.cat_refit_scale,
              strong_reg=args.strong_reg, family_blend_mode=args.family_blend_mode,
              family_blend_temp=args.family_blend_temp, full_refit=args.full_refit,
              fullrefit_day2_weight=args.fullrefit_day2_weight, trees=args.trees,
              extra_panel_npzs=args.extra_panel_npzs, drop_extra_cols=args.drop_extra_cols)
        return
    require(1 <= args.rounds <= 1500 and args.patience > 0 and 1 <= args.threads <= 48 and args.gpu_device >= 0 and
            0. <= args.anchor_weight <= 1. and 0.05 <= args.watch_fraction <= 0.40 and
            args.stock_columns >= 0 and args.val_stock_columns >= 0 and args.stock_select_top >= 0 and
            args.max_rss_gb >= 0., 'invalid run fit limits')
    require(args.competition_root and args.pack_vt and args.novelty, 'supply raw, Pack2 and novelty')
    require(sha(args.novelty) == NOVEL_SHA, 'novelty does not match the frozen split')
    require((args.s18_stock_root is None) == (args.s18_source is None), 'stock panels require the frozen S18 source bundle')
    raw = args.competition_root
    layouts = {s: read_layout(raw, s) for s in CANON}
    folds = official_folds(layouts['val'])
    scores = stage1_inputs(args.stage1_forecasts, layouts, args.probability_inputs)
    parse_anchor_exclude(args.anchor_exclude, scores)
    candidates = {s: read_candidates(raw, args.pack_vt, args.novelty, s, lo) for s, lo in layouts.items()}
    ex, receipts, ex_names = load_all_extra_panels(
        args.extra_panels, args.lou_hist_panel, args.extra_panel_npzs, layouts,
        drop_extra_cols=args.drop_extra_cols,
    )
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    audit = None
    if args.proof_controls:
        from s19_wide_proof import WideAudit

        require(not args.export_nested and not args.gpu and args.proof_control_sha, 'wide proof requires CPU outer-only and signed controls')
        audit = WideAudit(args.proof_controls, out, args.proof_control_sha)
    with tempfile.TemporaryDirectory(prefix='s19-wide-', dir=out) as tmp:
        scratch = Path(tmp)
        stock = project_stock(args.s18_stock_root, args.s18_source, layouts, scratch, args.stock_columns,
                              args.val_stock_columns, stage_files=audit is not None,
                              include_full_s13=args.include_full_s13) if args.s18_source else None
        if stock:
            receipts['s18_stock'] = dict(pins=S18_PINS, source_sha256=sha(args.s18_source), stock_columns=stock[1])
        run(candidates, scores, ex, stock, receipts, args, out, folds, scratch=scratch, audit=audit, extra_col_names=ex_names)


if __name__ == '__main__':
    main()
