"""R2 AP points/interval coverage and complete per-protocol near-duplicate sensitivity."""

from fgrestore.paths import location, artifact_path
import datetime,json
from pathlib import Path
import numpy as np
from statistics_helper import grouped_ap,tail_probability
DATA=location('data');OUT=DATA/'runs/revision_r2'

def main():
    z=np.load(OUT/'PAPER_PROBE_SCORES.npz',allow_pickle=False);flag=set(json.loads((DATA/'runs/p4a/P4A_PHASH_HYGIENE.json').read_text())['flagged_eval_neardup_trial_ids'])
    rec=json.loads((DATA/'runs/paper_audit/PRIMARY_AP_RECONCILIATION.json').read_text())
    out={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'standard AP points; reused corrected full primary CIs; all actual paper primary sensitivity slices checked without assuming task membership','points':{},'sensitivity':{},'slice_exclusions':{}}
    bootstore={}
    for view in ['P2_unseen_algos','P3_unseen_tasks96']:
        y=z[view+'__y'];tasks=z[view+'__tasks'];clusters=z[view+'__clusters'];tids=z[view+'__trial_ids'];keep=np.array([x not in flag for x in tids]);out['slice_exclusions'][view]={'excluded_candidate_rows':int((~keep).sum()),'excluded_trial_ids':sorted(set(tids[~keep]))}
        for bb in ['CLIP_ML','QualiCLIP','HiRQA']:
            pre=view+'__'+bb+'__';entry={};arms={'NR':['NR'],'LQ_true':['LQ_true'],'mis_eval_3d':['mis0','mis1','mis2'],'mis_train_eval_3d':[f'LQ_mis_trev_d{d}' for d in range(3)],'ScalarSim':['ScalarSim']}
            for arm,keys in arms.items():
                vectors=[s for k in keys for s in z[pre+k]];pool=[grouped_ap(y,s) for s in vectors];macro=[np.mean([grouped_ap(y[tasks==t],s[tasks==t]) for t in sorted(set(tasks))]) for s in vectors]
                entry[arm]={'pooled_ap':float(np.mean(pool)),'task_macro_ap':float(np.mean(macro)),'n_candidates':len(y),'n_pos':int(y.sum()),'n_clusters':len(set(clusters))}
            out['points'][bb+'__'+view]=entry
        specs=[('T4','CLIP_ML',['mis0','mis1','mis2'],'greater')] if view.startswith('P2') else [('T5','CLIP_ML',['NR'],'less'),('T6','QualiCLIP',['NR'],'less')]
        for test,bb,bs,alt in specs:
            if np.all(keep):
                old=next(v for v in rec['six_test_family_reconciled_AP_only'] if v['id']==test);out['sensitivity'][test]={'reused_identical_slice':True,'n_excluded':0,'delta_pp':old['delta_pp'],'ci95':old['ci95'],'p_raw':old['p_raw']};continue
            yy=y[keep];cc=clusters[keep];cs=sorted(set(cc));lookup={v:i for i,v in enumerate(cs)};ci=np.array([lookup[v] for v in cc]);nc=len(cs)
            aa=z[view+'__'+bb+'__LQ_true'][:,keep];mm=[z[view+'__'+bb+'__'+k][:,keep] for k in bs]
            point=float(np.mean([grouped_ap(yy,s) for s in aa])-np.mean([grouped_ap(yy,s) for dd in mm for s in dd]));vals=[]
            for draw in np.random.default_rng(20261130).integers(0,nc,size=(5000,nc)):
                w=np.bincount(draw,minlength=nc)[ci];vals.append(np.mean([grouped_ap(yy,s,w) for s in aa])-np.mean([grouped_ap(yy,s,w) for dd in mm for s in dd]))
            vals=np.array(vals);bootstore[test]=vals;out['sensitivity'][test]={'reused_identical_slice':False,'n_excluded':int((~keep).sum()),'n_candidates':len(yy),'n_clusters':nc,'delta_pp':point,'ci95':np.percentile(vals,[2.5,97.5]).tolist(),'p_raw':tail_probability(vals,alt)}
            print('AP sensitivity complete',test,flush=True)
    out['coverage']={'reused_full_CIs':'runs/paper_audit/PRIMARY_AP_RECONCILIATION.json (P2/P3 matched-vs-NR/eval, three backbones; P3 macro)','new':'Standard AP for every displayed arm including ScalarSim/train-eval mismatches; corrected T4/T5/T6 near-duplicate sensitivity','not_recertified':'Historical P1 secondary AP and unused TaskZ/TrialZ intervals are not included in current paper interval claims.'}
    np.savez_compressed(OUT/'AP_SENSITIVITY_BOOTSTRAP.npz',**bootstore);(OUT/'PAPER_AP_AUDIT.json').write_text(json.dumps(out,indent=2));print('PAPER_AP_AUDIT complete',flush=True)
if __name__=='__main__':main()
