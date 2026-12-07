"""Independent reconstruction from persisted scores and labels; no model inference."""

from fgrestore.paths import location, artifact_path
import argparse,json
from pathlib import Path
import numpy as np
from statistics_helper import grouped_ap
ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);root=ap.parse_args().root;out=root/'runs/revision_r2';checks={}
rng=np.random.default_rng(991)
def reference_ap(y,s,w):
    # Independent brute threshold formula, with explicit repeated rows as a second check.
    positive=(y*w).sum()
    return 100*sum(w[(s==t)&(y==1)].sum()/positive * (y[s>=t]*w[s>=t]).sum()/w[s>=t].sum() for t in np.unique(s[w>0]))
errors=[]
for n in [7,31,173]:
    for _ in range(10):
        y=rng.integers(0,2,n);y[0]=1;s=rng.integers(0,9,n).astype(float);w=rng.integers(0,5,n).astype(float);w[0]=2
        value=grouped_ap(y,s,w)
        errors.append(abs(value-reference_ap(y,s,w)))
        errors.append(abs(value-grouped_ap(np.repeat(y,w.astype(int)),np.repeat(s,w.astype(int)))))
checks['grouped_ap_30_weighted_cases_60_comparisons']={'pass':bool(max(errors)<1e-10),'max_error_pp':float(max(errors))}
z=np.load(out/'PAIRWISE_PER_SEED_SCORES.npz',allow_pickle=False);replay=json.loads((out/'PRIMARY_PAIRWISE_REPLAY.json').read_text())
pairchecks={}
for view in ['P1','P2','P3']:
    y=z[view+'__y'];pairchecks[view]={'n_pairs':len(y),'n_clusters':len(set(z[view+'__cluster_id'])),'n_trials':len(set(z[view+'__trial_id']))}
    for key in z.files:
        if key.startswith(view+'__') and z[key].ndim==2:
            value=float(np.mean((z[key]>=.5)==y[None,:]))*100
            assert abs(value-replay['point_parity'][key]['recovered'])<1e-9
checks['pairwise_archive']={'pass':True,'views':pairchecks,'all_reported_point_rounding_match':replay['all_point_rounding_match']}
c=np.load(out/'CKDN_CANDIDATE_SCORES.npz',allow_pickle=False);p=np.load(out/'CKDN_PAIR_PREDICTIONS.npz',allow_pickle=False)
keys=list(zip(c['trial_ids'],c['model_ids']));lookup={k:i for i,k in enumerate(keys)};assert len(keys)==len(lookup)
ia=np.array([lookup[(t,m)] for t,m in zip(p['trial_ids'],p['model1'])]);ib=np.array([lookup[(t,m)] for t,m in zip(p['trial_ids'],p['model2'])])
pred=c['score_true'][ia]>=c['score_true'][ib];predmis=c['score_mismatch'][:,ia]>=c['score_mismatch'][:,ib]
assert np.array_equal(pred,p['pred_model1_true']) and np.array_equal(predmis,p['pred_model1_mismatch'])
y=p['label_model1_preferred'];assert np.array_equal((pred==y).astype(float),p['correct_true']);assert np.array_equal((predmis==y[None,:]).T.astype(float),p['correct_mismatch'])
maps=json.loads((out/'CKDN_MISMATCH_MAPPINGS.json').read_text());mapdiag=[]
for d in maps['draws']:
    mapdiag.append({'n_sources':len(d),'n_unique_target_sources':len(set(d.values())),'is_bijection':len(set(d.values()))==len(d),'n_self_matches':sum(k==v for k,v in d.items())})
checks['ckdn_archive']={'pass':True,'n_candidates':len(keys),'n_pairs':len(y),'score_direction':'higher is better, unchanged','true_acc_recomputed':100*float((pred==y).mean()),'mismatch_acc_3draw_mean_recomputed':100*float((predmis==y[None,:]).mean()),'mismatch_mapping_diagnostics':mapdiag}
checks['all_pass']=all(v.get('pass',True) for v in checks.values() if isinstance(v,dict));(out/'ARCHIVE_VALIDATION.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2))
