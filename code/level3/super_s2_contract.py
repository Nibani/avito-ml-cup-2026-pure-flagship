"""Portable input, ranking and provenance contracts for the compact Stage-2."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
import zipfile

for env in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','POLARS_MAX_THREADS'):
    os.environ[env] = '4'

import numpy as np
import numba as nb
import psutil

DIR = Path(__file__).resolve().parent
RECIPE = DIR / 'base_recipe_346.json'
RECIPE_SHA = '93f3e7778e3bc45bd6017f48efb8999dc99825beaf6fb5c0d44f3afc056ab9d8'
CANON = {
    'val': (1389971, '58b9e6c570b384c4396c9c5ba4dec5f7e878ddce3b01e84980c60f199bf5ed21'),
    'test': (2904806, '2b53b31ac75183d65f5020626f6edbd0fe17506b20d6c8a20bdf3e20fe966ff1'),
}
FOLD_SHA = '2d0bba8eb89d6b18dbb46797f6b63bb778bcc5d29f46b012cda989a11cf11c26'
ORD7_MLEN = .397297
ORTH7_A = .4041510866568609
EXCLUDED_NAMES = frozenset(('s15_item_test_freq','f1_other_mean','f3_other_mean','f5_other_mean',
    'v4p_hrs_to_split_end_cap24','v4p_log_bg_actors_per_day','same_user_later_hist_has_item'))
FAMILIES = ('cat_qsm_res07', 'cat_qsm_full', 'xgb_pairwise', 'lgbm_lambdarank')
SURGICAL = {
    'causal48h_f32': ('f1_f32_wcat_z','f5_f32_wcat_z','f4_f32_wcat_z'),
    'knn4m_l2rp3b': ('knn4m_32d_obs_exp','knn4m_f4_vs_knn30_diff','knn4m_log_hist','knn4m_strong_ratio'),
    'clean_phys_v2': ('f2_tie_size_log1p','f5_f2tie_z','xhist_fut_decay_24h_click',
                      'after_t1s1_pos0_9_decay','df5_prev_48h'),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with open(path, 'rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


def key_sha(feed, item):
    h = hashlib.sha256()
    for x in (feed,item):
        h.update(np.asarray(x,dtype='<i4'))
    return h.hexdigest()


def bytes_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def publish(path, writer):
    tmp = path.with_suffix(path.suffix + '.partial')
    try:
        with tmp.open('wb') as fp:
            writer(fp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def json_out(path, obj):
    publish(path, lambda fp: fp.write((json.dumps(obj, indent=2, allow_nan=False)+'\n').encode()))


def npz_out(path, **kw):
    publish(path,lambda fp: np.savez(fp,**kw))


def npy_out(path, x):
    publish(path,lambda fp: np.save(fp,x,allow_pickle=False))


def assert_key_arrays(f,i,split,fixture=False):
    sig = key_sha(f,i)
    require(f.ndim==1 and i.shape==f.shape and f.dtype.kind in 'iu' and i.dtype.kind in 'iu'
            and len(f)>0 and not np.any((f[1:] < f[:-1]) | ((f[1:]==f[:-1]) & (i[1:]<=i[:-1])))
            and (fixture or (len(f),sig)==CANON[split]), f'{split}: canonical keys or census changed')
    return sig


def check_recipe():
    require(sha(RECIPE)==RECIPE_SHA,'the frozen 346-column audit recipe changed')
    columns=read(RECIPE)['columns']
    require(len(columns)==len({r['name'] for r in columns})==346
            and len([r for r in columns if r['group']=='stage1'])==9
            and {'d_M1v2','d_M2v2clean','d_cfnn_n16','d_Anchor_Gen3'}<={r['name'] for r in columns},
            'audited Stage-2 recipe incomplete')
    for col in columns:
        n=col['name'].lower()
        require(col['group']!='covis62' and n not in EXCLUDED_NAMES and not
                any(k in n for k in ('covis62','tier1_louz','vtc_hc_','raw_hidden','194d')),
                f'excluded audit column {n}')
    return columns


def clean_scope(obj, *, fixture=False, historical=False):
    require(obj.get('status')=='COMPLETE' and obj.get('external_teacher') is False
            and (obj.get('external_pack_fraction')==0 or historical and obj.get('external_pack_fraction',0)==0)
            and obj.get('training_updates_on_val')==0 and obj.get('val_labels_used_in_pipeline',0)==0
            and (obj.get('test_labels_read') is False or historical and obj.get('test_labels_read',False) is False) and obj.get('valft_input',False) is False
            and (obj.get('val_labels_read',False) is False or obj.get('val_labels_scope')=='eval_only')
            and not obj.get('val_label_folds') and not obj.get('pl_excluded_folds')
            and obj.get('pl_scope') in (None,'','none','label_free','test_label_free')
            and obj.get('stage') not in ('val_oof','val_full_refit_test_only')
            and obj.get('slot_policy','slot1_clean')=='slot1_clean'
            and bool(obj.get('fixture',False))==fixture, 'source is outside zero-Val own-dev scope')


def host_guard(limit=85., estimate=0):
    m=psutil.virtual_memory()
    if m.percent + estimate*100/m.total >= limit:
        raise MemoryError(f'host RAM {m.percent:.1f}%; requested headroom {estimate/2**20:.0f} MiB vs limit {limit:g}%')


def peak_mb():
    p=psutil.Process().memory_info()
    return round(max(p.rss,getattr(p,'peak_wset',p.rss))/2**20,2)


def log(*msg):
    print(time.strftime('%H:%M:%S'),*msg,flush=True)


def feed_z(x,left,length):
    v=np.asarray(x,dtype=np.float64)
    mu=np.add.reduceat(v,left)/length
    d=v-np.repeat(mu,length)
    sd=(np.add.reduceat(d*d,left)/length)**.5
    return (d/np.repeat(sd.clip(1e-6),length)).astype(np.float32)


def probability(x,lo):
    values=np.asarray(feed_z(x,lo.left,lo.length),np.float64)/.50
    w=np.exp(values-np.repeat(np.maximum.reduceat(values,lo.left),lo.length))
    return w/np.repeat(np.add.reduceat(w,lo.left),lo.length)


def flat_rows(lo,ids):
    lengths=lo.length[ids]
    return np.repeat(lo.left[ids]-np.r_[0,np.cumsum(lengths)[:-1]],lengths)+np.arange(lengths.sum())


@dataclass
class Layout:
    feed: np.ndarray
    item: np.ndarray
    user: np.ndarray
    ts: np.ndarray
    cat: np.ndarray
    y: np.ndarray | None = None

    def init(self,split,fixture=False):
        self.split=split
        self.key=assert_key_arrays(self.feed,self.item,split,fixture)
        self.left=np.r_[0,np.flatnonzero(self.feed[1:]!=self.feed[:-1])+1]
        self.length=np.diff(np.r_[self.left,len(self.feed)])
        require(self.cat.shape==self.feed.shape and len(self.left)==len(self.user)==len(self.ts)
                and (self.length>=2).all() and (self.length<=300).all()
                and (split=='val' and self.y.shape==self.feed.shape and np.isin(self.y,(0,1)).all()
                     or split=='test' and self.y is None), f'{split} layout contract')
        order=np.lexsort((self.feed[self.left],self.ts,self.user))
        self.latest=np.zeros(len(order),bool)
        self.latest[order[np.r_[self.user[order][1:]!=self.user[order][:-1],True]]]=True
        if not fixture:
            require(self.latest.sum()==(13741 if split=='val' else 27309), f'{split} latest cohort changed')
        return self

    def folds(self,fixture=False):
        u=self.user.astype('uint64')
        f=(((u*np.uint64(11400714819323198485))>>40)%5).astype('<i4') if not fixture else (u%5).astype('<i4')
        require(set(f)==set(range(5)) and (fixture or bytes_sha(f)==FOLD_SHA),'official user-fold SHA changed')
        return f


@nb.njit(parallel=True,cache=True)
def exact_per_feed(pred,y,offs,discount):
    result=np.empty(len(offs)-1,np.float64)
    for g in nb.prange(len(result)):
        a,b=offs[g],offs[g+1]
        count=0
        for j in range(a,b):
            count+=y[j]
        if count==0:
            result[g]=np.nan
        else:
            ranks=np.argsort(-pred[a:b],kind='mergesort')
            dcg=0.
            ideal=0.
            for j in range(b-a):
                dcg+=y[a+ranks[j]]*discount[j]
            for j in range(count):
                ideal+=discount[j]
            result[g]=dcg/ideal
    return result


DISC=1./np.log2(2.+np.arange(300))


def full_ndcg(pred,y,group):
    return exact_per_feed(np.ascontiguousarray(pred),np.asarray(y,np.int8),np.r_[0,np.cumsum(group)],DISC)


def metrics(v,t,unseen,fold,scores,restrict=None,metric_function=full_ndcg):
    if restrict is None:
        restrict=np.ones(len(v.left),bool)
    nd=metric_function(scores,v.y,v.length)
    ad=v.latest&(v.user>0)&~np.isin(v.user,t.user)
    b=ad&(fold<2)
    d2=b&((v.ts-v.ts.min())//86400==2)
    uf=np.add.reduceat(unseen.astype(np.float32),v.left)/v.length
    us=np.add.reduceat(unseen&(v.y>0),v.left)>0
    cohort=dict(A=v.latest,A_disjoint=ad,Oracle_B=b,D2xB=d2,LU50=ad&(v.length>40)&(uf>=.5),
                short20=ad&(v.length<=20),unseen=ad&us)
    valid=np.isfinite(nd)&restrict
    out={k:float(nd[m&valid].mean()) if (m&valid).any() else None for k,m in cohort.items()}
    out['counts']={k:int((m&valid).sum()) for k,m in cohort.items()}
    bins=np.asarray([10,15,20,30,40,60,80,100,150,200,300])
    mask=ad&valid
    vb=np.searchsorted(bins,v.length[mask])
    tb=np.searchsorted(bins,t.length[t.latest])
    vc=np.bincount(vb,minlength=len(bins))
    tc=np.bincount(tb,minlength=len(bins))
    w=np.divide(tc,vc,out=np.zeros(len(bins)),where=vc>0)[vb]
    mlen=(float(nd[mask].mean()) if np.any((vc==0)&(tc>0)) else float(w@nd[mask]/w.sum())) if mask.any() else None
    out.update(M_len=mlen,M_len_live_projection=mlen+.00154 if mlen is not None else None,
               M_len_test_bin_coverage=float(tc[vc>0].sum()/tc.sum()))
    return out


def resolve_inside(root,name):
    f=root/name
    require(Path(name).name==name and f.is_file() and f.resolve().parent==root.resolve(),
            f'bad bundle file {name}')
    return f


def score_file(path,lo,cert=None):
    if cert is not None:
        require(path.name==cert['file'] and cert['sha256']==sha(path)
                and cert.get('keys_sha256',lo.key)==lo.key and int(cert.get('rows',len(lo.feed)))==len(lo.feed),
                f'forecast receipt changed: {path}')
    with np.load(path,allow_pickle=False) as z:
        require(np.array_equal(z['feed_id'],lo.feed) and np.array_equal(z['item_id'],lo.item)
                and ('keys_sha256' not in z or str(z['keys_sha256'].item())==lo.key),
                f'forecast canonical keys changed: {path}')
        p=np.asarray(z['scores'],np.float32)
    require(p.shape==lo.feed.shape and np.isfinite(p).all(),f'nonfinite forecast {path}')
    return p


def forecast_out(path,lo,scores):
    require(scores.shape==lo.feed.shape and np.isfinite(scores).all(),'invalid export')
    npz_out(path,feed_id=lo.feed,item_id=lo.item,scores=np.asarray(scores,np.float32),keys_sha256=np.asarray(lo.key))
    return dict(file=path.name,rows=len(scores),keys_sha256=lo.key,sha256=sha(path))


@contextmanager
def archive_member(path,member,cache):
    # Stream to disk before scanning the columns; never inflate an entire panel in RAM.
    with zipfile.ZipFile(path) as archive, tempfile.TemporaryDirectory(dir=cache) as tmp:
        target=Path(tmp)/'split.npy'
        with archive.open(member+'.npy') as source,target.open('wb') as out:
            shutil.copyfileobj(source,out,8*2**20)
        value=np.load(target,mmap_mode='r',allow_pickle=False)
        try:
            yield value
        finally:
            value._mmap.close()


def load_signed_donor(text,layout,fixture):
    name,has,path=text.partition('=')
    require(has and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,62}',name),'use --extra-donor NAME=DIR')
    directory=Path(path)
    mf=directory/'forecast_manifest.json'
    obj=read(mf)
    clean_scope(obj,fixture=fixture)
    require(obj.get('training_complete',True) is True,'incomplete donor')
    result={}
    for split,lo in layout.items():
        cert=obj['predictions'][split]
        values=score_file(resolve_inside(directory,cert['file']),lo,cert)
        result[split]=extra_channels(values,lo)
    return name,result,dict(manifest_sha256=sha(mf),predictions=obj['predictions'],stage=obj.get('stage'),external_teacher=False,external_pack_fraction=0.0,
                            test_labels_read=False,training_updates_on_val=0,val_labels_used_in_pipeline=0)


@nb.njit(cache=True)
def cat_standard(values,cat,left,length):
    out=np.empty(len(values),np.float32)
    for i in range(len(left)):
        start=left[i]
        n=length[i]
        mean=np.zeros(128,np.float64)
        ss=np.zeros(128,np.float64)
        num=np.zeros(128,np.int32)
        for j in range(start,start+n):
            k=min(max(cat[j],0),127)
            mean[k]+=values[j]
            ss[k]+=values[j]*values[j]
            num[k]+=1
        for j in range(start,start+n):
            k=min(max(cat[j],0),127)
            avg=mean[k]/num[k]
            std=max(1e-6,max(ss[k]/num[k]-avg*avg,0.)**.5)
            out[j]=(values[j]-avg)/std
    return out


def extra_channels(values,lo):
    z=feed_z(values,lo.left,lo.length)
    return (z,cat_standard(z,lo.cat,lo.left,lo.length),
            z-np.repeat(np.maximum.reduceat(z,lo.left),lo.length))


def load_drop_cols(path):
    p=Path(path)
    doc=read(p)
    cols=doc.get('columns') if isinstance(doc,dict) else None
    require(isinstance(cols,list) and len(cols)>0 and all(isinstance(x,str) and x for x in cols)
            and len(cols)==len(set(cols)),f'invalid drop-cols file: {p}')
    return list(cols),dict(file=p.name,sha256=sha(p),count=len(cols),
                           columns=list(cols),columns_sha256=bytes_sha(np.asarray(cols,dtype='U')))


class Bank:
    def __init__(self, base, recipe, layout, anchor=None):
        self.base=base
        self.recipe=recipe
        self.lo=layout
        self.anchor=base[0][7] if anchor is None else anchor
        self.extra=[]
        self.names=[item['name'] for item in recipe]
        self.dropped=[]
        self.drop_receipt=None
        self._keep=None

    def append(self,names,arrays):
        require(not set(names)&set(self.names) and not set(names)&set(self.dropped) and len(names)==len(arrays),
                'duplicate or malformed donor columns')
        start=len(self.base[0])+len(self.base[1])+len(self.extra)
        self.names.extend(names)
        for x in arrays:
            require(x.shape==self.lo.feed.shape and np.isfinite(x).all(),'invalid added column')
            self.extra.append(x.astype(np.float32,copy=False))
        if self._keep is not None:
            self._keep.extend(range(start,start+len(arrays)))

    def drop(self,names,receipt=None):
        require(len(names)==len(set(names)) and len(names)>0,'duplicate or empty drop-cols list')
        missing=[n for n in names if n not in self.names]
        require(not missing,f'unknown drop-cols: {missing[:10]}')
        drop_set=set(names)
        total_cols=len(self.base[0])+len(self.base[1])+len(self.extra)
        active=list(range(total_cols)) if self._keep is None else list(self._keep)
        kept_idx=[]
        kept_names=[]
        for idx,name in zip(active,self.names):
            if name not in drop_set:
                kept_idx.append(idx)
                kept_names.append(name)
        require(len(kept_names)>0,'drop-cols removed all columns')
        self._keep=kept_idx
        self.names=kept_names
        self.dropped.extend(names)
        if receipt is not None:
            self.drop_receipt=receipt

    def matrix(self,rows,limit):
        host_guard(limit,4*len(rows)*len(self.names))
        out=np.empty((len(rows),len(self.names)),np.float32)
        cols=(*self.base[0],*self.base[1],*self.extra)
        if self._keep is None:
            for k,values in enumerate(cols):
                out[:,k]=values[rows]
        else:
            for k,idx in enumerate(self._keep):
                out[:,k]=cols[idx][rows]
        return out
