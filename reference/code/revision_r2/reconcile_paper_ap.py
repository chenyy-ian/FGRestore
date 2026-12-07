"""Restore only missing paper-control probes; reuse already validated AP primary CIs.
Compute standard AP for all displayed arms and recheck near-duplicate sensitivity.
No model training, retuning, new images, or duplication of full AP primary bootstrap.
"""

from fgrestore.paths import location, artifact_path
import os,sys
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='4';os.environ['MKL_NUM_THREADS']='4';sys.dont_write_bytecode=True
import datetime,hashlib,importlib.util,json
from pathlib import Path
import numpy as np
import torch
from statistics_helper import grouped_ap,tail_probability
torch.set_num_threads(4)
HOME=location('home');DATA=location('data');OUT=DATA/'runs/revision_r2';OUT.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('p4original',HOME/'code/p4a/run_p4a_sealed_evaluation.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
data=m.load_p4a_data();mf=json.loads((DATA/'runs/p3/P4_FROZEN_CHECKPOINT_MANIFEST.json').read_text());z=np.load(DATA/'runs/paper_audit/RECOVERED_PROBE_SCORES.npz',allow_pickle=False);saved={k:z[k] for k in z.files};q=data['q5_c'];ha=set(q['protocols']['P2_algo_holdout']['held_out_lgms'])|set(q['protocols']['P2_algo_holdout']['held_out_specialists']);ht=set(q['protocols']['P3_task_holdout']['held_out_tasks'])
views={'P2_unseen_algos':[r for r in data['cand_rows'] if r['model'] in ha],'P3_unseen_tasks96':[r for r in data['cand_rows'] if r['task'] in ht]};checks=[];out={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'standard grouped AP for paper-displayed arms; existing AP primary CIs reused, sensitivity recomputed only if rows differ','points':{},'sensitivity':{},'verified_checkpoint_loads':checks}
h=json.loads((DATA/'runs/p4a/P4A_PHASH_HYGIENE.json').read_text());flag=set(h['flagged_eval_neardup_trial_ids'])
for view,rows in views.items():
    ic=torch.tensor([r['cand_idx'] for r in rows]);il=torch.tensor([r['lq_true_idx'] for r in rows])
    for bb in ['CLIP_ML','QualiCLIP','HiRQA']:
        feats=data['feats'][bb];group=mf['p4a_probes'][bb][view]['checkpoints']
        for arm in ['ScalarSim']+[f'LQ_mis_trev_d{d}' for d in range(3)]:
            vals=[]
            for seed in m.SEEDS:
                info=group[arm][str(seed)];p=artifact_path(info['path']);sha=hashlib.sha256(p.read_bytes()).hexdigest();assert sha==info['sha256'];checks.append({'path':str(p),'sha256':sha})
                ck=torch.load(p,map_location='cpu',weights_only=False)
                if ck['mode']=='LQ_mis':
                    ix=torch.tensor([r['lq_mis_idxs'][ck['mis_draw']] for r in rows]);vx=torch.cat([feats[ic],feats[ix],feats[ic]-feats[ix]],-1);ex=None
                elif ck['mode']=='ScalarSim':
                    pi=torch.tensor([r['pix_idx'] for r in rows]);ss=m.p3u.build_scalar_sim_single(ic,il,pi,bb,data);a,b=ck['s_stats'];vx=feats[ic];ex=((ss-a)/b).clamp(-5,5)
                else:raise ValueError(ck['mode'])
                net=m.p3u.EqualCapProbeMLP(ck['d_vis'],ck['d_extra']);net.load_state_dict(ck['state_dict']);net.eval()
                with torch.inference_mode():vals.append(m.p3u.pred_probe(net,vx,ex,torch.device('cpu')))
            saved[view+'__'+bb+'__'+arm]=np.array(vals)
        print('Restored secondary arms',bb,view,flush=True)
np.savez_compressed(OUT/'PAPER_PROBE_SCORES.npz',**saved)
from summarize_paper_ap import main
main()
