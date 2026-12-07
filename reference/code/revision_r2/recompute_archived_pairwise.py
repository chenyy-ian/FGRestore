"""Portable T1-T3 cluster-bootstrap recomputation: NumPy archives only, no models."""

from fgrestore.paths import location, artifact_path
import argparse,json
from pathlib import Path
import numpy as np
from statistics_helper import tail_probability
ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);out=ap.parse_args().root/'runs/revision_r2'
z=np.load(out/'PAIRWISE_PER_SEED_SCORES.npz',allow_pickle=False);ref=json.loads((out/'PRIMARY_PAIRWISE_REPLAY.json').read_text());stored=np.load(out/'PAIRWISE_BOOTSTRAP_DELTAS.npz',allow_pickle=False);checks=[]
specs={'T1':('P1','CLIP_ML__NR',['HiRQA__NR'],'greater'),'T2':('P3','CLIP_ML__NR',['HiRQA__NR'],'greater'),'T3':('P2','CLIP_ML__LQ_true',[f'CLIP_ML__LQ_mis_eval_d{d}' for d in range(3)],'two-sided')}
for test,(view,aa,bb,alt) in specs.items():
    for sensitivity in [False,True]:
        keep=~z[view+'__is_eval_neardup'] if sensitivity else np.ones(len(z[view+'__y']),dtype=bool)
        y=z[view+'__y'][keep];c=z[view+'__cluster_id'][keep];ca=np.mean((z[view+'__'+aa][:,keep]>=.5)==y[None,:],axis=0);cb=np.mean([(z[view+'__'+b][:,keep]>=.5)==y[None,:] for b in bb],axis=(0,1))
        cs=sorted(set(c));lookup={k:i for i,k in enumerate(cs)};ci=np.array([lookup[k] for k in c]);nc=len(cs);tot=np.bincount(ci,minlength=nc);delta=np.bincount(ci,weights=ca-cb,minlength=nc)
        draw=np.random.default_rng(20261130).integers(0,nc,size=(5000,nc));bd=100*delta[draw].sum(axis=1)/tot[draw].sum(axis=1);interval=np.percentile(bd,[2.5,97.5]);p=tail_probability(bd,alt);key=test+('_sensitivity' if sensitivity else '')
        target=ref['sensitivity_exclude_eval_neardups' if sensitivity else 'primary'][test]
        check={'test':key,'delta_pp':float(100*np.mean(ca-cb)),'ci95':interval.tolist(),'p_raw':p,'max_bootstrap_abs_diff':float(np.max(np.abs(bd-stored[key]))),'pass':bool(np.allclose(interval,target['ci95'],atol=1e-10) and abs(p-target['p_raw'])<1e-12 and np.allclose(bd,stored[key],atol=1e-10))};checks.append(check)
assert all(x['pass'] for x in checks)
result={'scope':'archive-only independent reconstruction, no checkpoint or image access','all_pass':True,'checks':checks};(out/'ARCHIVED_T1_T3_RECOMPUTATION.json').write_text(json.dumps(result,indent=2));print(json.dumps({'all_pass':True,'comparisons':len(checks)}))
