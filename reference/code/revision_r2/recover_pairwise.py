"""R2 post-confirmation replay: primary T1-T3 plus P2 paper source controls.
Only frozen heads and existing feature caches; no training, tuning or downloads.
"""

from fgrestore.paths import location, artifact_path
import os,sys
os.environ['OMP_NUM_THREADS']='4';os.environ['MKL_NUM_THREADS']='4';sys.dont_write_bytecode=True
import datetime,hashlib,importlib.util,json,gc
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
HOME=location('home');DATA=location('data');OUT=DATA/'runs/revision_r2';OUT.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('original_p4',HOME/'code/p4a/run_p4a_sealed_evaluation.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
device=torch.device('cuda');data=m.load_p4a_data();mf=json.loads((DATA/'runs/p3/P4_FROZEN_CHECKPOINT_MANIFEST.json').read_text());orig=json.loads((DATA/'runs/p4a/P4A_SEALED_SUMMARY.json').read_text())
q=data['q5_c'];ha=set(q['protocols']['P2_algo_holdout']['held_out_lgms'])|set(q['protocols']['P2_algo_holdout']['held_out_specialists']);ht=set(q['protocols']['P3_task_holdout']['held_out_tasks'])
views={'P1':data['pair_rows'],'P2':[r for r in data['pair_rows'] if r['model1'] in ha or r['model2'] in ha],'P3':[r for r in data['pair_rows'] if r['task'] in ht]}
groups={'P1':'P1_content_dedup122','P2':'P2_algo_dedup122','P3':'P3_task_unseen96'};raw={};preds={};loads=[];parity={}
for view,rows in views.items():
 for k in ['trial_id','cluster_id','model1','model2','task','y','is_eval_neardup','group','h1','h2']:raw[view+'__'+k]=np.array([r[k] for r in rows])
 group=mf['p4a_pairwise'][groups[view]]['checkpoints'];ps={}
 wanted=['CLIP_ML__NR','HiRQA__NR'] if view!='P2' else [k for k in group if any(k.startswith(bb+'__') for bb in ['CLIP_ML','QualiCLIP','HiRQA']) and ('__NR' in k or '__LQ_true' in k or '__LQ_mis_tr_ev_' in k or '__ScalarSim' in k)]
 for arm in wanted:
  seed_map=group[arm];ck0=torch.load(artifact_path(seed_map[str(m.SEEDS[0])]['path']),map_location='cpu',weights_only=False);bb,mode,md=ck0['backbone'],ck0['mode'],ck0['mis_draw']
  vx=m.p3u.build_pair_x(rows,bb,mode,data,mis_draw=md,sim_stats=tuple(ck0['sim_stats']) if ck0['sim_stats'] is not None else None,deg_stats=tuple(ck0['deg_stats']) if ck0['deg_stats'] is not None else None,zero_unseen=view=='P3',seen_tasks=set(ck0['seen_tasks']))
  ps[arm]=[]
  if mode=='LQ_true':
   for d in range(3):ps[bb+f'__LQ_mis_eval_d{d}']=[]
  for seed in m.SEEDS:
   info=seed_map[str(seed)];p=artifact_path(info['path']);sha=hashlib.sha256(p.read_bytes()).hexdigest();assert sha==info['sha256'];loads.append({'path':str(p),'sha256':sha})
   ck=torch.load(p,map_location='cpu',weights_only=False);net=m.p3u.EqualCapPairMLP(ck['d_vis'],ck['d_extra']).to(device);net.load_state_dict(ck['state_dict']);net.eval()
   with torch.inference_mode():
    ps[arm].append(m.p3u.pred_pair(net,*vx[:4],device))
    if mode=='LQ_true':
     for d in range(3):
      mx=m.p3u.build_pair_x(rows,bb,'LQ_mis',data,mis_draw=d)
      ps[bb+f'__LQ_mis_eval_d{d}'].append(m.p3u.pred_pair(net,*mx[:4],device));del mx
   del net
  del vx;gc.collect()
  print('RECOVERED',view,arm,len(rows),flush=True)
 preds[view]={k:np.array(v) for k,v in ps.items()}
 y=raw[view+'__y'];pkey,vkey={'P1':('pairwise_P1','sealed_all'),'P2':('pairwise_P2','sealed_any'),'P3':('pairwise_P3','sealed_p3')}[view]
 for arm,v in preds[view].items():
  raw[view+'__'+arm]=v;value=float(np.mean((v>=.5)==y[None,:]))*100
  target=orig[pkey][vkey]['arms'][arm]['all']['seed_mean'];parity[view+'__'+arm]={'recovered':value,'original_rounded':target,'rounding_match':round(value,2)==target}
 np.savez_compressed(OUT/'PAIRWISE_PER_SEED_SCORES.npz',**raw)

def tail_p(b,alt):
 """Finite-resample bootstrap tail proportion (+1 correction), not an exact test."""
 lo=(np.count_nonzero(b<=0)+1)/(len(b)+1);hi=(np.count_nonzero(b>=0)+1)/(len(b)+1)
 return float(lo if alt=='greater' else hi if alt=='less' else min(1,2*min(lo,hi)))
def contrast(rows,pa,pbs,alt):
 y=np.array([r['y'] for r in rows]);ca=np.mean((pa>=.5)==y[None,:],axis=0);cb=np.mean([(pb>=.5)==y[None,:] for pb in pbs],axis=(0,1))
 cids=sorted({r['cluster_id'] for r in rows});lookup={c:i for i,c in enumerate(cids)};ci=np.array([lookup[r['cluster_id']] for r in rows]);nc=len(cids)
 total=np.bincount(ci,minlength=nc);da=np.bincount(ci,weights=ca-cb,minlength=nc)
 draws=np.random.default_rng(20261130).integers(0,nc,size=(5000,nc));bd=100*np.sum(da[draws],axis=1)/np.sum(total[draws],axis=1)
 return {'delta_pp':float(100*np.mean(ca-cb)),'ci95':np.percentile(bd,[2.5,97.5]).tolist(),'p_raw':tail_p(bd,alt),'n_pairs':len(rows),'n_clusters':nc},bd
specs={'T1':('P1','CLIP_ML__NR',['HiRQA__NR'],'greater'),'T2':('P3','CLIP_ML__NR',['HiRQA__NR'],'greater'),'T3':('P2','CLIP_ML__LQ_true',[f'CLIP_ML__LQ_mis_eval_d{d}' for d in range(3)],'two-sided')}
result={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'frozen-head cached-feature post-confirmation recovery; independent ACC cluster aggregation, no training/tuning','checkpoint_loads':loads,'point_parity':parity,'all_point_rounding_match':all(v['rounding_match'] for v in parity.values()),'primary':{},'sensitivity_exclude_eval_neardups':{},'P2_secondary_source_contrasts':{}}
boots={}
for name,(view,aa,bs,alt) in specs.items():
 rows=views[view];v,bd=contrast(rows,preds[view][aa],[preds[view][b] for b in bs],alt);result['primary'][name]=v;boots[name]=bd
 mask=np.array([not r['is_eval_neardup'] for r in rows]);vv,bbs=contrast([r for r in rows if not r['is_eval_neardup']],preds[view][aa][:,mask],[preds[view][b][:,mask] for b in bs],alt);result['sensitivity_exclude_eval_neardups'][name]=vv;boots[name+'_sensitivity']=bbs
for bb in ['CLIP_ML','QualiCLIP','HiRQA']:
 v,bd=contrast(views['P2'],preds['P2'][bb+'__LQ_true'],[preds['P2'][bb+f'__LQ_mis_eval_d{d}'] for d in range(3)],'two-sided');result['P2_secondary_source_contrasts'][bb]=v
np.savez_compressed(OUT/'PAIRWISE_BOOTSTRAP_DELTAS.npz',**boots)
(OUT/'PRIMARY_PAIRWISE_REPLAY.json').write_text(json.dumps(result,indent=2));print(json.dumps({'complete':True,'parity':result['all_point_rounding_match'],'primary':result['primary']}))
