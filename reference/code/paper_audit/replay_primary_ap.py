"""Post-confirmation AP implementation reconciliation. Frozen heads + cached features.

CPU only; no training, feature extraction, image downloads, new arms or tuning.
Original P4 files are never overwritten. Every recovered per-seed score is archived.
"""

from fgrestore.paths import location, artifact_path
import os,sys
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='4';os.environ['MKL_NUM_THREADS']='4'
sys.dont_write_bytecode=True
import datetime,hashlib,importlib.util,json
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
HOME=location('home');DATA=location('data');OUT=DATA/'runs/paper_audit';OUT.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('original_p4a',HOME/'code/p4a/run_p4a_sealed_evaluation.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
data=m.load_p4a_data();mf=json.loads((DATA/'runs/p3/P4_FROZEN_CHECKPOINT_MANIFEST.json').read_text());original=json.loads((DATA/'runs/p4a/P4A_SEALED_SUMMARY.json').read_text())
q=data['q5_c'];ha=set(q['protocols']['P2_algo_holdout']['held_out_lgms'])|set(q['protocols']['P2_algo_holdout']['held_out_specialists']);ht=set(q['protocols']['P3_task_holdout']['held_out_tasks'])
views={'P2_unseen_algos':[r for r in data['cand_rows'] if r['model'] in ha],'P3_unseen_tasks96':[r for r in data['cand_rows'] if r['task'] in ht]}
saved={};preds={};hashes=[];parity={};oldnpz=np.load(DATA/'runs/p4a/P4A_P3_RISK_SCORES_FOR_FIG1.npz')
for view,rows in views.items():
 ic=torch.tensor([r['cand_idx'] for r in rows]);il=torch.tensor([r['lq_true_idx'] for r in rows]);ims=[torch.tensor([r['lq_mis_idxs'][d] for r in rows]) for d in range(3)]
 saved[view+'__y']=np.array([r['halluc'] for r in rows]);saved[view+'__clusters']=np.array([r['cluster_id'] for r in rows]);saved[view+'__tasks']=np.array([r['task'] for r in rows]);saved[view+'__trial_ids']=np.array([r['trial_id'] for r in rows]);saved[view+'__model_ids']=np.array([r['model'] for r in rows])
 for bb in ['CLIP_ML','QualiCLIP','HiRQA']:
  f=data['feats'][bb];group=mf['p4a_probes'][bb][view]['checkpoints'];ps={'NR':[],'LQ_true':[],**{f'mis{d}':[] for d in range(3)}}
  for arm in ['NR','LQ_true']:
   vx=f[ic] if arm=='NR' else torch.cat([f[ic],f[il],f[ic]-f[il]],-1)
   for seed in m.SEEDS:
    info=group[arm][str(seed)];path=artifact_path(info['path']);actual=hashlib.sha256(path.read_bytes()).hexdigest();assert actual==info['sha256']
    hashes.append({'path':str(path),'sha256':actual});ck=torch.load(path,map_location='cpu',weights_only=False)
    net=m.p3u.EqualCapProbeMLP(ck['d_vis'],ck['d_extra']);net.load_state_dict(ck['state_dict']);net.eval()
    with torch.inference_mode():
     ps[arm].append(m.p3u.pred_probe(net,vx,None,torch.device('cpu')))
     if arm=='LQ_true':
      for d in range(3):
       vm=torch.cat([f[ic],f[ims[d]],f[ic]-f[ims[d]]],-1)
       ps[f'mis{d}'].append(m.p3u.pred_probe(net,vm,None,torch.device('cpu')))
  preds[bb,view]={k:np.array(v) for k,v in ps.items()}
  for arm,v in ps.items():saved[f'{view}__{bb}__{arm}']=np.array(v)
  if view.startswith('P3'):
   for arm in ['NR','LQ_true']:parity[bb+'__'+arm]=float(np.max(np.abs(np.mean(ps[arm],axis=0)-oldnpz[bb+'__'+arm])))
  print('Recovered',bb,view,len(rows),flush=True,file=sys.stderr)
np.savez_compressed(OUT/'RECOVERED_PROBE_SCORES.npz',**saved)

def ap_plan(y,s):
 order=np.argsort(-s,kind='mergesort');ys=y[order];ss=s[order];end=np.r_[np.flatnonzero(np.diff(ss)!=0),len(ss)-1]
 def score(w):
  ww=w[order];tp=np.cumsum(ww*ys)[end];cnt=np.cumsum(ww)[end];total=tp[-1]
  if total==0:return float('nan')
  prec=np.divide(tp,cnt,out=np.zeros_like(tp,dtype=float),where=cnt>0)
  return float(np.sum(np.diff(np.r_[0.,tp])*prec)/total)*100
 return score

out={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'POST_CONFIRMATION_AP_RECONCILIATION','scope':'standard threshold-grouped AP; original seeds/draws/clusters/B; CPU frozen-head replay on cached features only','verified_checkpoint_loads':hashes,'P3_archived_ensemble_max_abs_parity':parity,'P3_parity_lt_1e5':all(v<1e-5 for v in parity.values()),'results':{}}
for view,rows in views.items():
 y=saved[view+'__y'];cl=saved[view+'__clusters'];cids=sorted(set(cl));pos={c:i for i,c in enumerate(cids)};ci=np.array([pos[c] for c in cl]);nc=len(cids)
 draws=np.random.default_rng(m.BOOT_SEED).integers(0,nc,size=(5000,nc));ones=np.ones(len(y))
 tasks=saved[view+'__tasks'];task_names=sorted(set(tasks))
 for bb in ['CLIP_ML','QualiCLIP','HiRQA']:
  p=preds[bb,view];pairs={'LQ_true_vs_mis_eval_3d':('LQ_true',['mis0','mis1','mis2']),'LQ_true_vs_NR':('LQ_true',['NR'])}
  entry={}
  plans={arm:[ap_plan(y,s) for s in seeds] for arm,seeds in p.items()}
  macro_plans={arm:[[ap_plan(y[tasks==tk],s[tasks==tk]) for tk in task_names] for s in seeds] for arm,seeds in p.items()} if view.startswith('P3') else {}
  points={arm:[f(ones) for f in fs] for arm,fs in plans.items()}
  origarms=original['probes_all'][bb][view]['arms']
  entry['point_arm_values']={arm:float(np.mean(v)) for arm,v in points.items()}
  entry['original_helper_point_parity']={arm:abs(round(float(np.mean([m._auprc_fast(y,s)*100 for s in p[arm]])),2)-origarms[arm]['auprc_seed_mean'])<1e-8 for arm in ['NR','LQ_true']}
  for name,(aa,bs) in pairs.items():
   delta=float(np.mean(points[aa])-np.mean([points[b] for b in bs]));bd=[];mac=[]
   for draw in draws:
    w=np.bincount(draw,minlength=nc)[ci].astype(float)
    bd.append(np.mean([f(w) for f in plans[aa]])-np.mean([f(w) for b in bs for f in plans[b]]))
    if view.startswith('P3') and name=='LQ_true_vs_NR':
     def macro(arm):return np.mean([np.mean([fn(w[tasks==tk]) for tk,fn in zip(task_names,fs)]) for fs in macro_plans[arm]])
     mac.append(macro(aa)-np.mean([macro(b) for b in bs]))
   bd=np.array(bd);alt='less' if view.startswith('P3') and name=='LQ_true_vs_NR' else 'greater'
   item={'delta_pp':delta,'ci95':np.percentile(bd,[2.5,97.5]).tolist(),'p_raw':m.boot_pvalue(bd,alt),'alternative':alt}
   if mac:item['task_macro_ci95']=np.nanpercentile(mac,[2.5,97.5]).tolist()
   entry[name]=item
  out['results'][bb+'__'+view]=entry
  print('Bootstrapped',bb,view,flush=True,file=sys.stderr)
ts=[dict(t) for t in original['primary_confirmatory_6_tests_holm']['holm_bonferroni_results']]
mapping={'T4':('CLIP_ML__P2_unseen_algos','LQ_true_vs_mis_eval_3d'),'T5':('CLIP_ML__P3_unseen_tasks96','LQ_true_vs_NR'),'T6':('QualiCLIP__P3_unseen_tasks96','LQ_true_vs_NR')}
for t in ts:
 if t['id'] in mapping:
  key,contrast=mapping[t['id']];v=out['results'][key][contrast];t.update({'delta_pp':v['delta_pp'],'ci95':v['ci95'],'p_raw':v['p_raw']})
  if 'task_macro_ci95' in v:
   old=t.pop('co_reported_task_macro_diagnostic',None)
   t['original_report_task_macro_diagnostic']=old
   t['co_reported_task_macro_diagnostic']={'ci95':v['task_macro_ci95'],'scope':'post-confirmation grouped-AP secondary CI; point estimates retained separately in original report','descriptive_non_inferiority_gt_minus2pp':v['task_macro_ci95'][0]>-2}
out['six_test_family_reconciled_AP_only']=m.holm_bonferroni(ts)
(OUT/'PRIMARY_AP_RECONCILIATION.json').write_text(json.dumps(out,indent=2));print(json.dumps({'complete':True,'parity':out['P3_parity_lt_1e5'],'tests':out['six_test_family_reconciled_AP_only']}))
