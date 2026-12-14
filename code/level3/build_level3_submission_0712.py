"""Reproduce Orth7, audit pure pillars, fit strictly nested weights and export ODS parquet."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
from pathlib import Path
import re
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
DIAG=HERE.parent
sys.path.insert(0,str(DIAG))
sys.path.insert(0,str(DIAG/'gen4_super_stage2_0712'))

import super_s2_contract as c
import numpy as np
from s18_final_blender import export_file
from s6_clean_data import ranks

BASE_W={'N67':.27,'Gen2_S19':.30,'S20v2':.08,'S21_blend':.11,'S23v2':.09,'ValFT3':.12,'V4ep1':.03}
SLOT_NAMES={**{name:name for name in BASE_W}, 'S19':'Gen2_S19', 'S20':'S20v2',
            'S21':'S21_blend', 'S23':'S23v2', 'ValFT':'ValFT3','V4':'V4ep1'}
BASE_RANK='b8265f9383941581a23fb3f408e11898ee36b77950ca8fe1f54da1ac51a4bb89'
CURRENT_PUBLIC=.3987944767533647
LENGTH_UPPER=np.array([10,15,20,30,40,60,80,100,150,200,300])
SEEDS=DIAG/'out_m1v2_valft_seeds51512_51513_0512/avito-valft-v1-0512/out'
TEMPS=(.45,.50,.55)
KEYS=('A','A_disjoint','Oracle_B','D2xB','LU50','short20','unseen','M_len')
EXACT_ORTH={'A':.40401165970361624,'A_disjoint':.4041510866568609,'Oracle_B':.40408071628430103,
            'D2xB':.40144525815748283,'LU50':.3522135465606144}


def z(x,lo):
    return c.feed_z(x,lo.left,lo.length)


def probs(zs,lo,t,length_temp_beta=0.):
    if length_temp_beta:
        temperature=t*(np.clip(lo.length,5,300)/60.)**length_temp_beta
        c.require(np.all(np.isfinite(temperature) & (temperature>0.)), 'invalid length-adjusted temperature')
        t=np.repeat(temperature,lo.length)
    y=np.asarray(zs,np.float64)/t
    p=np.exp(y-np.repeat(np.maximum.reduceat(y,lo.left),lo.length))
    return p/np.repeat(np.add.reduceat(p,lo.left),lo.length)


def combined(arrays,weights):
    result=np.zeros_like(next(iter(arrays.values())),np.float64)
    for name,value in arrays.items():
        result+=weights[name]*value
    return result


def pure(doc,fixture=False):
    c.require(doc.get('status')=='COMPLETE' and bool(doc.get('fixture',False))==fixture
              and doc.get('external_pack_fraction')==0.0 and doc.get('external_teacher') is False
              and doc.get('test_labels_read') is False,'forecast lacks pure scope')
    for container in ('training_lineage','binding','provenance'):
        d=doc.get(container)
        if isinstance(d,dict):
            c.require(d.get('external_pack_fraction',0.)==0. and d.get('external_teacher',False) is False
                      and d.get('test_labels_read',False) is False,'nested source is outside own-dev scope')


def layout_from_bundle(folder,digest,fixture=False):
    p=folder/'bundle_manifest.json'
    c.require(c.sha(p)==digest,'Stage-2 layout bundle SHA changed')
    m=c.read(p)
    c.clean_scope(m,fixture=fixture)
    layouts={}
    baseline={}
    old={}
    for s in ('val','test'):
        name=f'layout_{s}.npz'
        a=folder/name
        c.require(c.sha(a)==m['assets'][name],f'{s} layout SHA changed')
        with np.load(a,allow_pickle=False) as d:
            c.require(s=='val' or 'target' not in d.files,'Test label projection forbidden')
            lo=c.Layout(d['feed_id'],d['item_id'],d['user'],d['timestamp'],d['category'],
                        d['target'] if s=='val' else None).init(s,fixture)
            declared=m['keys'][s]
            c.require(declared==dict(rows=len(lo.feed),keys_sha256=lo.key),'layout key receipt changed')
            layouts[s]=lo
            baseline[s]=d['orth7_probability']
            old[s]=d['orth7_s19_score']
            if s=='val':
                unseen=d['unseen'].astype(bool)
    return layouts,unseen,baseline,old


def load_forecast(folder,layouts,fixture=False):
    path=folder/'forecast_manifest.json'
    d=c.read(path)
    pure(d,fixture)
    stage=d.get('stage','')
    zero=d.get('training_updates_on_val',0)==0 and d.get('val_labels_used_in_pipeline',0)==0 and not d.get('valft_input',False)
    zero=zero and not d.get('val_label_folds') and not d.get('pl_excluded_folds') and not d.get('test_pl_used')
    zero=zero and (not d.get('val_labels_read') or d.get('val_labels_scope')=='eval_only') and stage not in (
        'val_oof','val_full_refit_test_only')
    def has_full5(line):
        if not isinstance(line,dict):
            return False
        return (line.get('test_pl_mode')=='full5' or line.get('selection_role')=='test_only'
                or line.get('stage')=='val_full_refit_test_only')
    ex=d.get('test_pl_mode')=='ex01'
    if ex:
        c.require(d.get('validation_independent_on_oracle_b') is True
                  and d.get('pl_excluded_folds')==[0,1] and d.get('val_label_folds')==[2,3,4]
                  and d.get('fold_sha256')==c.FOLD_SHA,'incomplete EX01 donor scope')
    test_only=has_full5(d) or ex
    if not zero and not test_only:
        # A scoped EX01 forward does not certify OOF Val outside 0-1.
        c.require(d.get('test_pl_mode')!='ex01' and not d.get('pl_excluded_folds')
                  and d.get('fold_sha256')==c.FOLD_SHA, 'Val-trained donor needs an actual five-fold OOF receipt')
    result={}
    for s,lo in layouts.items():
        cert=d['predictions'][s]
        c.require(cert['keys_sha256']==lo.key and cert['rows']==len(lo.feed),'forecast omitted canonical seal')
        result[s]=c.score_file(c.resolve_inside(folder,cert['file']),lo,cert)
    return result,dict(manifest_sha256=c.sha(path),predictions=d['predictions'],
                       val_label_free=bool(zero),test_only=bool(test_only),oracle_b_only=bool(ex),stage=stage)


def reference_z(layouts,fixture=False):
    dirs={
      'Gen2_S19':DIAG/'out_gen2_stage2_eu_0512/s19',
      'S20v2':DIAG/'out_wave2/S20v2_Looped_mHC_MoE_Covis62',
      'S21_old':DIAG/'out_wave2/S21v2_Titan_AllSight_Covis62',
      'S21_new':DIAG/'out_gen2_stage2_eu_0512/s21',
      'S23v2':DIAG/'out_wave2/S23v2_Top32_FullStock_Covis62',
      'ValFTold':DIAG/'out_m1v2_valft_oof_0412',
      'ValFT12':SEEDS/'valft-seed51512','ValFT13':SEEDS/'valft-seed51513',
      'V4ep1':DIAG/'out_v4_v3_d512_ep1_mutant_0512',
    }
    incoming,receipts={},{}
    for name,directory in dirs.items():
        incoming[name],receipts[name]=load_forecast(directory,layouts,fixture)
    outputs={}
    source=DIAG/'win48h_v2_controls/win48v2_controls.npz'
    n58_dir=DIAG/'out_n58'
    n58_report=c.read(n58_dir/'n58_report.json')
    c.require(n58_report['status']=='COMPLETE' and n58_report['external_fraction']==0.,'unclean N58 reference')
    with np.load(source,allow_pickle=False) as doc:
        for s,lo in layouts.items():
            n67=doc['n67_'+s]
            c.require(str(doc[s+'_keys'].item())==lo.key and np.isfinite(n67).all() and (n67>0).all()
                      and np.allclose(np.add.reduceat(n67,lo.left),1.,rtol=0,atol=2e-6),'N67 controls invalid')
            if s=='test':
                pin=c.bytes_sha(ranks(n67,lo.left,lo.length).astype('<u2'))
                c.require(pin==BASE_RANK,'Orth7 N67 differs from independently sealed clean Test ranking')
            zz={name:z(values[s],lo) for name,values in incoming.items()}
            outputs[s]=dict(N67=z(np.log(n67),lo),Gen2_S19=zz['Gen2_S19'],S20v2=zz['S20v2'],
                S21_blend=z(.55*zz['S21_old']+.45*zz['S21_new'],lo),S23v2=zz['S23v2'],
                ValFT3=z((zz['ValFTold']+zz['ValFT12']+zz['ValFT13'])/3.,lo),V4ep1=zz['V4ep1'])
            p58=n58_dir/f'n58_{s}.npz'
            c.require(c.sha(p58)==n58_report['files'][s],'N58 probability SHA changed')
            n58=c.score_file(p58,lo)
            c.require(n58.shape==n67.shape and (n58>0).all(),'invalid N47 comparison source')
            delta=np.log(n67.astype(np.float64))-np.log(n58.astype(np.float64))
            outputs[s]['N47_delta']=delta-np.repeat(np.add.reduceat(delta,lo.left)/lo.length,lo.length)
    receipts['N67']=dict(sha256=c.sha(source),clean_test_rank_sha256=BASE_RANK,
                        n58_report_sha256=c.sha(n58_dir/'n58_report.json'))
    return outputs,receipts


def probability_for_baseline(member,layouts,length_temp_beta=0.):
    return {s:combined({n:probs(member[s][n],lo,.50,length_temp_beta) for n in BASE_W},BASE_W)
            for s,lo in layouts.items()}


def seal_base(args,layouts,unseen,reference,old):
    bank,ancestry=reference_z(layouts)
    fold=layouts['val'].folds()
    p=probability_for_baseline(bank,layouts)
    v,t=(layouts[s] for s in ('val','test'))
    report=c.metrics(v,t,unseen,fold,p['val'])
    errors={k:abs(report[k]-x) for k,x in EXACT_ORTH.items()}
    for s,lo in layouts.items():
        same_score=np.max(np.abs(p[s].astype(np.float32).astype(np.float64)-reference[s]))
        c.require(same_score<=1e-7 and np.allclose(bank[s]['Gen2_S19'],z(old[s],lo),rtol=0,atol=2e-6),
                  f'{s}: frozen Orth7 recipe differs from audited artifact')
    c.require(max(errors.values())<=1e-9,'Orth7 metric reproduction exceeded 1e-9')
    out=args.seal_orth7_dir
    out.mkdir(parents=True,exist_ok=True)
    records={}
    for s,lo in layouts.items():
        path=out/f'orth7_{s}.npz'
        c.npz_out(path,feed_id=lo.feed,item_id=lo.item,keys_sha256=np.asarray(lo.key),**bank[s])
        records[s]=dict(file=path.name,keys_sha256=lo.key,sha256=c.sha(path),rows=len(lo.feed))
    meta=dict(status='COMPLETE',scope='frozen_orth7_members',fixture=False,external_teacher=False,
              external_pack_fraction=0.0,test_labels_read=False,weights=BASE_W,predictions=records,
              lineage=ancestry,metrics=report,max_reference_metric_error=max(errors.values()),
              public_lb=CURRENT_PUBLIC)
    c.json_out(out/'orth7_manifest.json',meta)
    print('ORTH7_REPLICA_PASS',meta['max_reference_metric_error'],
          c.sha(out/'orth7_manifest.json'),flush=True)


def open_base(path,pin,layouts,fixture=False):
    m=path/'orth7_manifest.json'
    c.require(c.sha(m)==pin,'Orth7 base manifest SHA changed')
    d=c.read(m)
    pure(d,fixture)
    c.require(d.get('scope')=='frozen_orth7_members' and d['weights']==BASE_W,'wrong Orth7 recipe')
    bank={}
    for s,lo in layouts.items():
        spec=d['predictions'][s]
        pathfile=c.resolve_inside(path,spec['file'])
        c.require(c.sha(pathfile)==spec['sha256'] and spec['keys_sha256']==lo.key
                  and spec['rows']==len(lo.feed),'Orth7 member archive changed')
        with np.load(pathfile,allow_pickle=False) as p:
            c.require(np.array_equal(lo.feed,p['feed_id']) and np.array_equal(lo.item,p['item_id']),'Orth7 keys changed')
            bank[s]={k:p[k] for k in BASE_W}
            if 'N47_delta' in p.files:
                bank[s]['N47_delta']=p['N47_delta']
        c.require(all(x.shape==lo.feed.shape and np.isfinite(x).all() for x in bank[s].values()),
                  'nonfinite Orth7 scores')
    return bank,dict(manifest_sha256=pin,weights=d['weights'],lineage=d.get('lineage',{}))


def parse_pillar(text):
    name,has,contents=text.partition('=')
    c.require(has and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,62}', name) and name not in BASE_W,'invalid pillar name')
    match=re.fullmatch(r'(.*):([.0-9]+)',contents)
    path=Path(match[1] if match else contents)
    w=float(match[2]) if match else .10
    c.require(path.is_dir() and 0<=w<=.30,'bad pillar path or weight')
    return name,path,w


@dataclass
class Nested:
    docs: dict
    directory: Path

    @classmethod
    def load(cls,where,fixtures=False):
        docs={}
        for q in sorted(where.rglob('n42_nested_slot_*.json')):
            m=c.read(q)
            pure(m,fixtures)
            outer=m['outer']
            c.require(m.get('scope')=='nested_val_only' and outer in range(5) and outer not in docs
                      and set(m['donors'])==set(map(str,range(5))),'wrong nested roster')
            for j in range(5):
                x=m['donors'][str(j)]
                fit=sorted(set(range(5))-{outer,j})
                c.require(x['fit_folds']==fit and x['fit']['test_rows']==0
                          and isinstance(x.get('upstream_fit_folds'),list)
                          and set(x['upstream_fit_folds'])<=set(fit) and x.get('upstream_no_external') is True,
                          'nested ancestor scope is missing or not outer-isolated')
            docs[outer]=(q,m)
        c.require(set(docs)==set(range(5)),
                  'each nested forecast needs all five outer branches')
        return cls(docs,where)

    def forward(self,outer,layouts,fold):
        path,doc=self.docs[outer]
        v,t=(layouts[s] for s in ('val','test'))
        row_fold=np.repeat(fold,v.length)
        result=np.empty(len(v.feed),np.float32)
        def read_rows(spec,lo,indices):
            pathfile=c.resolve_inside(path.parent,spec['file'])
            c.require(c.sha(pathfile)==spec['sha256'] and spec['rows']==len(indices)
                      and spec['keys_sha256']==c.key_sha(lo.feed[indices],lo.item[indices]),'nested record SHA/keys')
            with np.load(pathfile,allow_pickle=False) as p:
                c.require(np.array_equal(p['rows'],indices) and np.array_equal(p['feed_id'],lo.feed[indices])
                          and np.array_equal(p['item_id'],lo.item[indices]),'nested rows changed')
                ss=p['scores']
            c.require(ss.shape==indices.shape and np.isfinite(ss).all(),'nested scores malformed')
            return ss
        test=None
        for j in range(5):
            cert=doc['donors'][str(j)]['predictions']
            c.require(set(cert)==({'val','test'} if j==outer else {'val'}),'nested Test branch differs')
            rows=np.flatnonzero(row_fold==j)
            result[rows]=read_rows(cert['val'],v,rows)
            if j==outer:
                test=read_rows(cert['test'],t,np.arange(len(t.feed)))
        return {'val':result,'test':test}


def masks(v,t,unseen,fold):
    nd=np.add.reduceat(v.y,v.left)>0
    a=v.latest&(v.user>0)&~np.isin(v.user,t.user)&nd
    day=(v.ts-v.ts.min())//86400
    return dict(A=v.latest&nd,A_disjoint=a,Oracle_B=a&(fold<2),D2xB=a&(fold<2)&(day==2),
                LU50=a&(v.length>40)&(2*np.add.reduceat(unseen.astype(np.int32),v.left)>=v.length),
                short20=a&(v.length<=20),unseen=a&(np.add.reduceat(unseen&(v.y>0),v.left)>0))


class Objective:
    def __init__(self,v,t,ms,fit):
        self.v=v
        feed_ids=np.flatnonzero(fit&ms['A_disjoint'])
        self.rows=c.flat_rows(v,feed_ids)
        self.length=v.length[feed_ids]
        self.target=v.y[self.rows]
        self.grp={k:ms[k][feed_ids] for k in ('LU50','D2xB')}
        val_bins=np.searchsorted(LENGTH_UPPER,self.length)
        tp=np.bincount(np.searchsorted(LENGTH_UPPER,t.length[t.latest]),minlength=len(LENGTH_UPPER))
        vp=np.bincount(val_bins,minlength=len(LENGTH_UPPER))
        rw=np.divide(tp,vp,out=np.zeros(len(tp)),where=vp>0)[val_bins]
        self.weight=rw/rw.sum()

    def evaluate(self,scores):
        n=c.full_ndcg(scores,self.target,self.length)
        return float(n@self.weight),*(float(n[g].mean()) if g.any() else 0. for g in self.grp.values())


def learn_outer(outer,v,t,fold,ms,stats,hints,length_temp_beta=0.):
    """The input for each outer is already isolated; only the four fit folds supply labels."""
    fit=fold!=outer
    c.require(not np.intersect1d(v.user[fit],v.user[~fit]).size,'outer user overlap')
    obj=Objective(v,t,ms,fit)
    names=list(stats)
    prior=np.array([1.,*([0.]*len(hints))])
    best=None
    for temp in TEMPS:
        p=np.column_stack([probs(stats[n]['val'],v,temp,length_temp_beta)[obj.rows] for n in names]).astype(np.float32)
        base=np.asarray(obj.evaluate(p[:,0]))
        best_t=(float(base[0]),prior.copy(),base,base)
        for start in range(len(hints)+1):
            values=prior.copy()
            if start:
                values[start]=hints[start-1]
                values[0]-=values[start]
            candidate=np.asarray(obj.evaluate(p@values.astype(np.float32)))
            if np.all(candidate[1:]+1e-12>=base[1:]) and candidate[0]>best_t[0]:
                best_t=(float(candidate[0]),values,candidate,base)
        # One anchored coordinate pass, bounded total movement away from Orth7.
        seeded=best_t[1].copy()
        for i in range(1,len(seeded)):
            for step in (.05,.10):
                values=seeded.copy()
                values[i]+=step
                values[0]-=step
                if values[0]<.70-1e-12:
                    continue
                candidate=np.asarray(obj.evaluate(p@values.astype(np.float32)))
                if np.all(candidate[1:]+1e-12>=base[1:]) and candidate[0]>best_t[0]:
                    best_t=(float(candidate[0]),values,candidate,base)
        proposal=dict(outer_fold=outer,fit_folds=[x for x in range(5) if x!=outer],
                      weights=dict(zip(names,best_t[1].tolist())),temperature=temp,objective=best_t[0],
                      fit_delta_LU50=float(best_t[2][1]-base[1]),
                      fit_delta_D2xB=float(best_t[2][2]-base[2]))
        if best is None or proposal['objective']>best['objective']:
            best=proposal
    return best


def nested_eval(layouts,fold,m,refs,pills,hints,raw_pillars,length_temp_beta=0.):
    v,t=(layouts[s] for s in ('val','test'))
    out={'val':np.empty(len(v.feed),np.float64),'test':np.zeros(len(t.feed),np.float64)}
    traces=[]
    rf=np.repeat(fold,v.length)
    for outer in range(5):
        val_test=refs.forward(outer,layouts,fold)
        scoped={'Orth7':{s:z(val_test[s],lo) for s,lo in layouts.items()}}
        for name,values in raw_pillars.items():
            branch=pills[name].forward(outer,layouts,fold) if name in pills else values
            scoped[name]={s:z(branch[s],lo) for s,lo in layouts.items()}
        picked=learn_outer(outer,v,t,fold,m,scoped,hints,length_temp_beta)
        for s,lo in layouts.items():
            blended=combined({n:probs(scores[s],lo,picked['temperature'],length_temp_beta)
                              for n,scores in scoped.items()},picked['weights'])
            if s=='val':
                out[s][rf==outer]=blended[rf==outer]
            else:
                out[s]+=blended/5.
        traces.append(picked)
        gc.collect()
    weights={name:float(np.mean([x['weights'][name] for x in traces])) for name in traces[0]['weights']}
    return out,dict(outer=traces,test_average_weights=weights,
                    test_operator='average of outer-specific forecasts and fitted temperature/weights')


def fixed_mix(bank,layouts,baseline,raw,hints,replace_slot,length_temp_beta=0.):
    out={}
    logit={}
    for s,lo in layouts.items():
        nz={k:z(x[s],lo) for k,x in raw.items()}
        pn={k:probs(values,lo,.50,length_temp_beta) for k,values in nz.items()}
        w=sum(hints.values())
        if replace_slot:
            source=probs(bank[s]['Gen2_S19'],lo,.50,length_temp_beta)
            p=baseline[s]-w*source
            l=combined({k:bank[s][k] for k in BASE_W},BASE_W)-w*bank[s]['Gen2_S19']
        else:
            p=(1-w)*baseline[s]
            l=(1-w)*combined({k:bank[s][k] for k in BASE_W},BASE_W)
        for k,weight in hints.items():
            p+=weight*pn[k]
            l+=weight*nz[k]
        c.require(p.min()>=-1e-9 and np.allclose(np.add.reduceat(p,lo.left),1.,atol=2e-8,rtol=0.),
                  'fixed mixture lost probability mass')
        out[s]=p.clip(min=1e-300)
        logit[s]=l
    return out,logit


def slot_items(tokens):
    seen={}
    for token in tokens:
        name, sep, value=token.partition('=')
        c.require(sep and name in SLOT_NAMES and bool(value),'expected a recognized SLOT=VALUE')
        slot=SLOT_NAMES[name]
        c.require(slot not in seen,f'duplicate slot {slot}')
        seen[slot]=value
    return seen


def split_slot_items(tokens):
    seen={}
    for slot,value in slot_items(tokens).items():
        weight,sep,folder=value.partition(':')
        c.require(sep and bool(folder),'expected SLOT=ALPHA:DIR')
        alpha=float(weight)
        c.require(np.isfinite(alpha) and 0.<alpha<1.,f'{slot}: ALPHA must lie in (0,1)')
        seen[slot]=(alpha,folder)
    return seen


def slot_recipe(replace, split, temperature):
    replacements=slot_items(replace)
    splits=split_slot_items(split)
    both=replacements.keys() & splits.keys()
    c.require(not both,f'slot has both full and partial replacements: {sorted(both)}')
    temps={slot:float(value) for slot,value in slot_items(temperature).items()}
    c.require((replacements or splits or temps) and all(0.<v<=8. and np.isfinite(v) for v in temps.values()),
              'provide replacements or finite slot temperatures (0,8]')
    return replacements,splits,temps


def full_replace(bank, layouts, raw, temperatures, split_fractions=None, length_temp_beta=0.):
    split_fractions=split_fractions or {}
    out={}
    logit={}
    for s,lo in layouts.items():
        out[s]=np.zeros(len(lo.feed),np.float64)
        logit[s]=np.zeros(len(lo.feed),np.float64)
        for slot,weight in BASE_W.items():
            temperature=temperatures.get(slot,.50)
            if slot in split_fractions:
                # The surviving share uses the base Orth7 temperature for the slot.
                new_weight=weight*split_fractions[slot]
                old=bank[s][slot]
                out[s]+=(weight-new_weight)*probs(old,lo,.50,length_temp_beta)
                logit[s]+=(weight-new_weight)*old
                weight=new_weight
            donor=z(raw[slot][s],lo) if slot in raw else bank[s][slot]
            out[s]+=weight*probs(donor,lo,temperature,length_temp_beta)
            logit[s]+=weight*donor
        c.require(np.allclose(np.add.reduceat(out[s],lo.left),1.,atol=2e-8,rtol=0.),
                  'full slot replacement lost probability mass')
    return out,logit


def bootstrap(delta,m,length,test,times=1000):
    def draw(values,rng):
        if not len(values):
            return None
        a=np.empty(times,np.float64)
        for k in range(0,times,32):
            idx=rng.integers(len(values),size=(min(32,times-k),len(values)),dtype=np.int32)
            a[k:k+len(idx)]=values[idx].mean(axis=1)
        return a
    rng=np.random.default_rng(712072)
    result={}
    for k,g in m.items():
        samples=draw(delta[g],rng)
        result[k]=np.quantile(samples,[.025,.975]).tolist() if samples is not None else None
    tbin=np.searchsorted(LENGTH_UPPER,test.length[test.latest])
    vbin=np.searchsorted(LENGTH_UPPER,length)
    test_mass=np.bincount(tbin,minlength=len(LENGTH_UPPER))
    samples=np.zeros(times)
    subtotal=0.
    for i,w in enumerate(test_mass):
        va=delta[m['A_disjoint']&(vbin==i)]
        if len(va) and w>0:
            samples+=w*draw(va,rng)
            subtotal+=w
    result['M_len']=np.quantile(samples/subtotal,[.025,.975]).tolist() if subtotal else None
    return result


def top1(s,lo):
    mx=np.repeat(np.maximum.reduceat(s,lo.left),lo.length)
    return np.minimum.reduceat(np.where(s==mx,np.arange(len(s)),len(s)),lo.left)


def assess(layouts,fold,unseen,m,ref0,entry,target0404,bs):
    v,t=(layouts[s] for s in ('val','test'))
    b=c.metrics(v,t,unseen,fold,ref0['val'])
    stats=c.metrics(v,t,unseen,fold,entry['val'])
    delta={k:stats[k]-b[k] for k in KEYS if stats[k] is not None and b[k] is not None}
    nd=c.full_ndcg(entry['val'],v.y,v.length)-c.full_ndcg(ref0['val'],v.y,v.length)
    ci=bootstrap(nd,m,v.length,t,bs)
    correlation={}
    for s,lo in layouts.items():
        a,z0=z(entry[s],lo),z(ref0[s],lo)
        correlation[s]=float(np.corrcoef(a,z0)[0,1]) if np.std(a)>0 and np.std(z0)>0 else None
    check=top1(ref0['test'],t)==top1(entry['test'],t)
    ok=all(delta.get(k,float('-inf'))>=cut for k,cut in [('M_len',.001),('LU50',0.),('D2xB',0.)])
    target=(stats['M_len_live_projection'] or 0.)>=.404
    return dict(metrics=stats,delta_vs_Orth7=delta,paired_user_bootstrap_ci95=ci,correlation_with_Orth7=correlation,
                test_top1_agreement=float(check.mean()),test_latest_top1_agreement=float(check[t.latest].mean()),
                test_labels_read=False,gate='GO' if ok and (target or not target0404) else 'NO-GO',
                meets_target_0404=bool(target),base_metrics=b)


def run(args,fixture=False):
    length_temp_beta=getattr(args,'length_temp_beta',0.)
    if args.seal_orth7_dir:
        layouts,unseen,audited,old=layout_from_bundle(args.layout_dir,args.layout_sha,fixture)
        seal_base(args,layouts,unseen,audited,old)
        return None
    spl=getattr(args,'split_slot',())
    replacements,splits,temps={},{},{}
    if args.fixed_kind=='full_replace':
        c.require(not args.pillar and not args.nested_pillar and not args.nested_orth7 and not args.apply_test_only,
                  'fixed slot recipes use only --replace-slot, --split-slot and --slot-temperature')
        replacements,splits,temps=slot_recipe(args.replace_slot,spl,args.slot_temperature)
    else:
        c.require(not getattr(args,'replace_slot',()) and not spl and not getattr(args,'slot_temperature',()),
                  'slot flags require --fixed-kind full_replace')
    layouts,unseen,audited,old=layout_from_bundle(args.layout_dir,args.layout_sha,fixture)
    c.require(args.orth7_dir and args.orth7_sha,'--orth7-dir and --orth7-sha are required')
    banks,lineage=open_base(args.orth7_dir,args.orth7_sha,layouts,fixture)
    baseline=probability_for_baseline(banks,layouts)
    for s in layouts:
        c.require(np.max(np.abs(baseline[s].astype(np.float32).astype(np.float64)-audited[s]))<=1e-7,
                  'cached Orth7 probability seal diverged')
    mix_base=probability_for_baseline(banks,layouts,length_temp_beta) if length_temp_beta else baseline
    v,t=(layouts[s] for s in ('val','test'))
    fold=v.folds(fixture)
    m=masks(v,t,unseen,fold)
    raw,info,hints={},{},{}
    if args.fixed_kind=='full_replace':
        for slot,where in {**replacements,**{slot:folder for slot,(_,folder) in splits.items()}}.items():
            raw[slot],info[slot]=load_forecast(Path(where),layouts,fixture)
            c.require(not info[slot]['test_only'] and not info[slot]['oracle_b_only'],
                      f'{slot}: slot replacement requires comparable Val and Test')
    for token in args.pillar:
        name,where,w=parse_pillar(token)
        c.require(name not in raw,'duplicate pillar name')
        raw[name],info[name]=load_forecast(where,layouts,fixture)
        hints[name]=w
    requested=dict(hints)
    scale=min(1.,.30/sum(hints.values())) if sum(hints.values())>0 else 1.
    hints={k:v*scale for k,v in hints.items()}
    usable={name:raw[name] for name,p in info.items() if not p['test_only']}
    if args.fixed_kind=='full_replace':
        active_hints={slot:BASE_W[slot] for slot in replacements}
        active_hints.update({slot:BASE_W[slot]*alpha for slot,(alpha,_) in splits.items()})
        fixed,logit=full_replace(banks,layouts,usable,temps,{slot:alpha for slot,(alpha,_) in splits.items()},
                                 length_temp_beta)
    else:
        active_hints={name:hints[name] for name in usable}
        fixed,logit=fixed_mix(banks,layouts,mix_base,usable,active_hints,args.fixed_kind=='swap',length_temp_beta)
    modes={'fixed_swap':fixed,'rank_blend_check':logit}
    receipts={'fixed_swap':dict(operator='probability_T=.50',fixed_kind=args.fixed_kind,weights=active_hints),
              'rank_blend_check':dict(operator='same_fixed_weights_on_feed_z',weights=active_hints)}
    if args.fixed_kind=='full_replace':
        receipts['fixed_swap'].update(operator='probability_with_fixed_slot_temperatures',
                                      weights=BASE_W, replaced_slots=list(replacements),
                                      temperatures={slot:temps.get(slot,.50) for slot in BASE_W},
                                      split_slots={slot:dict(alpha=alpha,original_weight=BASE_W[slot]*(1.-alpha),
                                          challenger_weight=BASE_W[slot]*alpha,original_temperature=.50,
                                          challenger_temperature=temps.get(slot,.50))
                                          for slot,(alpha,_) in splits.items()})
    if args.n47:
        c.require(all('N47_delta' in banks[s] for s in layouts),'Orth7 snapshot lacks certified N47 delta')
        modes['rank_blend_n47']={s:np.log(fixed[s])+args.n47_scale*banks[s]['N47_delta'] for s in layouts}
        receipts['rank_blend_n47']=dict(operator='log(fixed_probability) + fixed N47 delta',scale=args.n47_scale)
    nested={}
    for token in args.nested_pillar:
        name,has,where=token.partition('=')
        c.require(has and name in usable and name not in nested,'bad --nested-pillar NAME=DIR')
        nested[name]=Nested.load(Path(where),fixture)
    missing=[name for name in usable if not info[name]['val_label_free'] and name not in nested]
    if not args.nested_orth7:
        missing=['Orth7',*missing]
    if args.fixed_kind=='full_replace':
        receipts['nested_oof_simplex']=dict(status='DISABLED_FIXED_PRIORS')
    elif missing:
        receipts['nested_oof_simplex']=dict(status='BLOCKED_UPSTREAM_SCOPE',requires_outer_isolated=missing)
    else:
        nested_ref=Nested.load(args.nested_orth7,fixture)
        modes['nested_oof_simplex'],receipts['nested_oof_simplex']=nested_eval(
            layouts,fold,m,nested_ref,nested,list(active_hints.values()),usable,length_temp_beta)
        receipts['nested_oof_simplex']['nested_input_shas']={
            name:{str(k):c.sha(path) for k,(path,_) in spec.docs.items()}
            for name,spec in {'Orth7':nested_ref,**nested}.items()}
    results=dict(status='COMPLETE',external_teacher=False,external_pack_fraction=0.,test_labels_read=False,
                 orth7=lineage,pillars=info,held_fold_contract='user-disjoint and outer-scoped upstream',
                 target_0404=bool(args.target_0404),orth7_live_public=CURRENT_PUBLIC,methods=receipts,
                 test_only_pillars=[k for k in raw if k not in usable],requested_pillar_weights=requested,
                 effective_pillar_weights=hints)
    if length_temp_beta:
        results['length_temp_beta']=length_temp_beta
    for name,scores in modes.items():
        receipts[name].update(assess(layouts,fold,unseen,m,baseline,scores,args.target_0404,args.bootstrap))
    if args.fixed_kind=='full_replace':
        nd=c.full_ndcg(fixed['val'],v.y,v.length)
        receipts['fixed_swap']['per_fold']={str(k):c.metrics(v,t,unseen,fold,fixed['val'],restrict=fold==k,
                                 metric_function=lambda *_:nd) for k in range(5)}
    special={}
    for name,p in info.items():
        if p['oracle_b_only']:
            metrics=c.metrics(v,t,unseen,fold,raw[name]['val'],restrict=fold<2)
            special[name]={key:metrics[key] for key in ('Oracle_B','D2xB')}
    results['ex01_only_diagnostic']=special
    if args.write_parquet:
        sel=args.export_mode
        c.require(sel in modes,'requested export mode has no valid forecast')
        chosen=modes[sel]['test']
        test_only={}
        if args.apply_test_only:
            # Final-only data may alter Test after recipe selection, with no numerical Val credit.
            c.require(sel=='fixed_swap','final-only pillars attach only to the predetermined fixed recipe')
            test_only={k:hints[k] for k in raw if k not in usable}
            w=sum(test_only.values())
            chosen=(1-w)*chosen
            for k,weight in test_only.items():
                chosen+=weight*probs(z(raw[k]['test'],t),t,.50,length_temp_beta)
        args.write_parquet.parent.mkdir(exist_ok=True,parents=True)
        expected=(len(t.feed),t.key) if fixture else c.CANON['test']
        seal=export_file(args.write_parquet,args.sample_submission,(t.feed,t.item),chosen,expected)
        summary=receipts[sel]['metrics']
        template=(f"{args.write_parquet.name} | 0% ext | {sel} | A_disjoint={summary['A_disjoint']:.6f} | "
                  f"M_len={summary['M_len']:.6f} | D2xB={summary['D2xB']:.6f} | "
                  f"LU50={summary['LU50']:.6f} | SHA256={seal['sha256']}")
        result=dict(**seal,method=sel,external_pack_fraction=0.,test_labels_read=False,metrics=summary,
                    forecast_applies_to_export=not bool(test_only),test_only_fixed_overlay=test_only,
                    gate_for_export='UNCALIBRATED_TEST_ONLY' if test_only else receipts[sel]['gate'],
                    orth7_manifest_sha256=args.orth7_sha,pillars=info,pre_registration=template)
        if length_temp_beta and sel!='rank_blend_check':
            result['length_temp_beta']=length_temp_beta
        if args.fixed_kind=='full_replace':
            result['fixed_slot_recipe']={k:receipts['fixed_swap'][k] for k in
                                        ('weights','replaced_slots','temperatures','split_slots')}
        c.json_out(args.write_parquet.with_suffix('.json'),result)
        results['submission']=result
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        c.json_out(args.out,results)
    return results


def smoke(length_temp_beta=0.):
    from types import SimpleNamespace
    import polars as pl
    from train_super_stage2_0712 import fixture_bundle

    lengths=np.array([5,60,300])
    left=np.r_[0,np.cumsum(lengths[:-1])]
    example=SimpleNamespace(left=left,length=lengths)
    sample_logits=np.concatenate([np.linspace(-2.,2.,n) for n in lengths])
    y=sample_logits/.50
    p=np.exp(y-np.repeat(np.maximum.reduceat(y,left),lengths))
    old=p/np.repeat(np.add.reduceat(p,left),lengths)
    c.require(probs(sample_logits,example,.50,0.).tobytes()==old.tobytes(),'zero beta changed probabilities')
    mass_error=0.
    for beta in sorted({.20,length_temp_beta}):
        tempered=probs(sample_logits,example,.50,beta)
        mass_error=max(mass_error,np.max(np.abs(np.add.reduceat(tempered,left)-1.)))
        for start,n in zip(left,lengths):
            expected=probs(sample_logits[start:start+n],SimpleNamespace(left=np.array([0]),length=np.array([n])),
                           .50*(n/60.)**beta)
            candidate=tempered[start:start+n]
            c.require(np.allclose(candidate,expected,rtol=2e-15,atol=0.) and np.all(np.diff(candidate)>0.),
                      'length-adjusted feed differs or lost order')
    c.require(mass_error<1e-12,'length-adjusted feed lost probability mass')

    with tempfile.TemporaryDirectory(prefix='level3-own-') as scratch:
        root=Path(scratch)
        data,layout=fixture_bundle(root)
        rng=np.random.default_rng(712)
        out=root/'orth'; out.mkdir()
        scores={s:{name:z(rng.normal(size=len(lo.feed)),lo) for name in BASE_W} for s,lo in layout.items()}
        reference=probability_for_baseline(scores,layout)
        replacement={s:rng.normal(size=len(lo.feed)) for s,lo in layout.items()}
        full,_=full_replace(scores,layout,{'N67':replacement},{'N67':.55})
        c.require(slot_items(['S21=neo'])=={'S21_blend':'neo'},'slot alias differs')
        for s,lo in layout.items():
            expected=reference[s]+BASE_W['N67']*(probs(z(replacement[s],lo),lo,.55)-probs(scores[s]['N67'],lo,.50))
            c.require(np.allclose(full[s],expected,atol=2e-8,rtol=0.),'fixed slot replacement changed another weight')
        for spelling,slot in SLOT_NAMES.items():
            path=r'C:\data\seed'
            c.require(slot_recipe([f'{spelling}={path}'],[],[f'{spelling}=.45'])==({slot:path},{},{slot:.45})
                      and slot_recipe([],[f'{spelling}=.5:{path}'],[])==({},{slot:(.5,path)},{}),
                      'slot spelling, temperature or Windows path changed')
        for replace,split in ((['S21=donor'],['S21_blend=.5:other']),
                              ([],['S19=.5:one','Gen2_S19=.3:two']),
                              ([],['N67=nan:donor']),([],['N67=1:donor']),([],['N67=0:donor'])):
            try:
                slot_recipe(replace,split,[])
            except ValueError:
                pass
            else:
                raise ValueError('conflicting or invalid slot recipe accepted')
        split_prob,split_logit=full_replace(scores,layout,{'N67':replacement},{'N67':.45},{'N67':.5})
        for s,lo in layout.items():
            challenger=z(replacement[s],lo)
            expected=reference[s]+.5*BASE_W['N67']*(probs(challenger,lo,.45)-probs(scores[s]['N67'],lo,.50))
            c.require(np.allclose(split_prob[s],expected,atol=2e-8,rtol=0.),'split probability mass differs')
            expected_z=combined(scores[s],BASE_W)+.5*BASE_W['N67']*(challenger-scores[s]['N67'])
            c.require(np.allclose(split_logit[s],expected_z,atol=1e-7,rtol=0.),'split logit mass differs')
        fold=layout['val'].folds(fixture=True)
        seal,inds={},{}
        for s,lo in layout.items():
            p=out/f'orth7_{s}.npz'
            c.npz_out(p,feed_id=lo.feed,item_id=lo.item,**scores[s])
            seal[s]=dict(file=p.name,sha256=c.sha(p),keys_sha256=lo.key,rows=len(lo.feed))
            f=data/f'layout_{s}.npz'
            with np.load(f,allow_pickle=False) as x:
                d={key:x[key] for key in x.files}
            d.update(orth7_probability=reference[s].astype(np.float32),orth7_s19_score=scores[s]['Gen2_S19'])
            c.npz_out(f,**d)
            inds[f.name]=c.sha(f)
        manifest=data/'bundle_manifest.json'
        layout_doc=c.read(manifest)
        layout_doc['assets'].update(inds)
        c.json_out(manifest,layout_doc)
        fc=dict(status='COMPLETE',fixture=True,external_teacher=False,external_pack_fraction=0.,
                test_labels_read=False)
        c.json_out(out/'orth7_manifest.json',dict(**fc,scope='frozen_orth7_members',weights=BASE_W,predictions=seal))
        orth=root/'nested'; orth.mkdir()
        v,t=(layout[s] for s in ('val','test'))
        frows=np.repeat(fold,v.length)
        def save_nested(base,pred,outer):
            ds={}
            for j in range(5):
                fit=sorted(set(range(5))-{j,outer})
                record=dict(fit_folds=fit,fit=dict(test_rows=0),upstream_fit_folds=fit,upstream_no_external=True,
                            predictions={})
                for s in ('val','test') if j==outer else ('val',):
                    lo=layout[s]
                    ix=np.flatnonzero(frows==j) if s=='val' else np.arange(len(lo.feed))
                    p=base/f'outer{outer}-{j}-{s}.npz'
                    c.npz_out(p,rows=ix,feed_id=lo.feed[ix],item_id=lo.item[ix],scores=pred[s][ix])
                    record['predictions'][s]=dict(file=p.name,rows=len(ix),keys_sha256=c.key_sha(lo.feed[ix],lo.item[ix]),sha256=c.sha(p))
                ds[str(j)]=record
            c.json_out(base/f'n42_nested_slot_{outer}.json',dict(**fc,scope='nested_val_only',outer=outer,donors=ds))
        for outer in range(5):
            save_nested(orth,{s:np.log(x) for s,x in reference.items()},outer)
        pill=root/'pillar'; pill.mkdir()
        pred={s:rng.normal(size=len(lo.feed)).astype(np.float32) for s,lo in layout.items()}
        ce={s:c.forecast_out(pill/f'{s}_scores.npz',lo,pred[s]) for s,lo in layout.items()}
        c.json_out(pill/'forecast_manifest.json',dict(**fc,stage='w2h',valft_input=False,
                                                   training_updates_on_val=0,predictions=ce))
        sample=root/'sample.parquet'
        ordering=rng.permutation(len(t.feed))
        pl.DataFrame(dict(feed_id=t.feed[ordering],item_id=t.item[ordering],score=np.zeros(len(t.feed),np.float32))).write_parquet(sample)
        args=SimpleNamespace(layout_dir=data,layout_sha=c.sha(manifest),seal_orth7_dir=None,orth7_dir=out,
            orth7_sha=c.sha(out/'orth7_manifest.json'),pillar=[f'Warm={pill}:.15'],fixed_kind='swap',bootstrap=100,
            nested_orth7=orth,nested_pillar=[],target_0404=False,n47=False,n47_scale=1.,write_parquet=root/'out.parquet',
            sample_submission=sample,apply_test_only=False,export_mode='fixed_swap',out=root/'fit.json')
        result=run(args,True)
        c.require(result['methods']['nested_oof_simplex']['outer'] and result['submission']['zero_duplicates'],
                  'missing nested or parquet proof')
        d=c.read(args.write_parquet.with_suffix('.json'))
        c.require(d['sha256']==c.sha(args.write_parquet),'Parquet SHA mismatch')
        ties=export_file(root/'ties.parquet',sample,(t.feed,t.item),np.zeros(len(t.feed),np.float64),
                         (len(t.feed),t.key))
        c.require(ties['float32_micro_adjustments']==len(t.feed)-len(t.left)
                  and ties['zero_duplicates'],'deterministic tie breaker did not preserve canonical ranks')
        l,unseen,_,_=layout_from_bundle(data,c.sha(manifest),True)
        before_v=l['val']
        m=masks(before_v,t,unseen,fold)
        raw={'Orth7':{s:z(np.log(p),layout[s]) for s,p in reference.items()},
             'Warm':{s:z(p,layout[s]) for s,p in pred.items()}}
        a=learn_outer(0,before_v,t,fold,m,raw,[.15])
        before_v.y[frows==0]=1-before_v.y[frows==0]
        b=learn_outer(0,before_v,t,fold,masks(before_v,t,unseen,fold),raw,[.15])
        c.require(a==b,'held fold label flip changed nested weights or temperature')
        args.nested_orth7=None
        args.write_parquet=None
        blocked=run(args,True)['methods']['nested_oof_simplex']
        c.require(blocked['status']=='BLOCKED_UPSTREAM_SCOPE','ordinary OOF wrongly treated as nested')
        args.fixed_kind='full_replace'
        args.pillar=[]
        args.replace_slot=[f'S21={pill}']
        args.split_slot=[f'S23v2=.50:{pill}']
        args.slot_temperature=['S21=.45','S23v2=.45']
        args.length_temp_beta=length_temp_beta
        args.write_parquet=root/'split.parquet'
        sliced=run(args,True)
        c.require(len(sliced['methods']['fixed_swap']['per_fold'])==5
                  and sliced['submission'].get('length_temp_beta',0.)==length_temp_beta
                  and sliced['submission']['fixed_slot_recipe']['split_slots']['S23v2']['challenger_weight']==.045
                  and sliced['submission']['sha256']==c.sha(args.write_parquet)
                  and sliced['submission']['zero_duplicates'],'partial slot export failed')
        orth_error=max(np.max(np.abs(probability_for_baseline(scores,layout)[s]-reference[s])) for s in layout)
        c.require(orth_error<=1e-9,'Orth7 replay fixture differs')
        return dict(status='LEVEL3_CPU_PASS',held_fold_flip=0.0,orth7_replica_error=float(orth_error),
                    parquet_order_and_sha=True,micro_tie_break_verified=True,blocked_flat_upstream=True,
                    split_slots_and_aliases=True,length_temp_zero_bit_exact=True,
                    length_temp_beta=length_temp_beta,length_temp_mass_max_error=float(mass_error),peak_rss_mib=c.peak_mb())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--layout-dir',type=Path,default=DIAG/'gen4_super_stage2_0712/prepared_346')
    p.add_argument('--layout-sha')
    p.add_argument('--seal-orth7-dir',type=Path)
    p.add_argument('--orth7-dir',type=Path)
    p.add_argument('--orth7-sha')
    p.add_argument('--pillar',action='append',default=[])
    p.add_argument('--nested-orth7',type=Path)
    p.add_argument('--nested-pillar',action='append',default=[])
    p.add_argument('--fixed-kind',choices=('swap','add','full_replace'),default='swap')
    p.add_argument('--replace-slot',action='append',default=[],metavar='SLOT=DIR')
    p.add_argument('--split-slot',action='append',default=[],metavar='SLOT=ALPHA:DIR')
    p.add_argument('--slot-temperature',action='append',default=[],metavar='SLOT=T')
    p.add_argument('--length-temp-beta',type=float,default=0.,help='Fixed feed-length exponent for softmax temperatures.')
    p.add_argument('--n47',action='store_true')
    p.add_argument('--n47-scale',type=float,default=1.)
    p.add_argument('--target-0404',action='store_true')
    p.add_argument('--bootstrap',type=int,default=1000)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--sample-submission',type=Path,default=DIAG.parents[1]/'data/competition/sample_submission.parquet')
    p.add_argument('--write-parquet',type=Path)
    p.add_argument('--export-mode',choices=('fixed_swap','nested_oof_simplex','rank_blend_check','rank_blend_n47'),default='fixed_swap')
    p.add_argument('--apply-test-only',action='store_true')
    p.add_argument('--out','--out-json',type=Path)
    p.add_argument('--smoke','--self-test',action='store_true')
    a=p.parse_args()
    c.require(1<=a.threads<=4 and a.bootstrap>=100 and np.isfinite(a.n47_scale)
              and np.isfinite(a.length_temp_beta),'invalid run limits')
    c.nb.set_num_threads(a.threads)
    if a.smoke:
        doc=smoke(a.length_temp_beta)
        if a.out:
            c.json_out(a.out,doc)
        print(doc,flush=True)
        return
    c.require(a.layout_sha,'--layout-sha required')
    start=time.monotonic()
    report=run(a)
    if report:
        for name,entry in report['methods'].items():
            print(name,entry.get('gate',entry.get('status')),entry.get('metrics'),flush=True)
        print('LEVEL3_DONE',round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':
    main()
