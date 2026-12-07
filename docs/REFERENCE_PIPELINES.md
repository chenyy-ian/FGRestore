# Server-derived reference pipelines

Thirty Python scripts are included under `reference/code/`, preserving the original stage/module structure and dynamic dependencies. `PROVENANCE.json` identifies each source and its original SHA256. Release changes cover path configuration, checkpoint-path relocation, official Hugging Face endpoints and mismatch terminology. Model architectures, training schedules, splits and scientific thresholds are not retuned.

**Historical numerical helpers are retained as history.** In particular, pre-R1 AP code in the original P3/P4 scripts does not correctly group all tied-score thresholds. Final v7 primary AP and uncertainty must be reconstructed by the canonical `fgrestore replay` CLI; the archived R1/R2 sources show the post-confirmation correction. Running a historical stage is not automatically a replay of the final paper table.

## Stage map

| Stage | Entry points | Required inputs / outputs |
|---|---|---|
| Frozen backbone extraction | `extract_q0_q3_features.py`, `extract_q4_controls.py` | Authorized FGRestore/SRIQA and upstream weights → normalized cached features |
| Q0–Q4 historical transfer | `train_eval_q0_q3.py`, `run_gate_q4_analysis.py` | Cached features, content split and ballots → DEV/LOTO/historical SRIQA summaries |
| LL-Bench development setup | `q5/download_q5_dev_images.py`, `q5/extract_q5_features.py`, `q5/check_phash_overlap.py` | Original CSVs + Q5 contract → development images/features/overlap audit |
| Q5 controlled source study | `q5/run_gate_q5_matrix.py` | Fixed development partitions and caches → pairwise/probe controls |
| Q5.5 diagnosis | `q55/run_q55a_clip_diagnosis.py` | Q5/Q5.5 metadata and features → fixed policy and preference-conflict diagnostics |
| P3 qualification/freeze | `p3/extract_p3_qualiclip.py`, `p3/run_p3_unified_audit.py`, `p3/run_p3_supplementary_audit.py`, `p3/run_p3_polish_probes.py` | Development data → three-backbone controls, checkpoint registries and diagnostics |
| PaperGate diagnosis | `papergate/run_papergate_p2_analyses.py` | Development evidence → conflict/score-comparability analyses |
| P4-A data/hygiene/features | `p4a/download_p4a_sealed_images.py`, `p4a/run_p4a_phash_hygiene.py`, `p4a/extract_p4a_features.py` | Frozen metadata and authorized images → executed clean rows, clusters/features |
| P4-A historical evaluation | `p4a/run_p4a_sealed_evaluation.py`, `p4a/run_p4a_ckdn_baseline.py` | Original v2.1 contract, frozen checkpoint manifest and weights, all caches → held-out evaluation / fixed CKDN |
| P4-B quality transfer | `p4b/download_p4b_disrqad.py`, `p4b/extract_p4b_features.py`, `p4b/run_p4b_disrqad_eval.py` | Original MOS metadata, pretrained models, FGRestore-trained C3/C0 heads → zero-target-fit quality transfer |
| R1 AP correction | `paper_audit/replay_primary_ap.py` | Original fixed heads and caches → recovered probe scores and corrected AP evidence |
| R2 recovery/audit | `revision_r2/recover_pairwise.py`, `recover_ckdn_full.py`, `reconcile_paper_ap.py`, `summarize_paper_ap.py` | Fixed models/caches and metadata → archived predictions / corrected paper controls |
| Historical NumPy validation | `revision_r2/recompute_archived_pairwise.py`, `validate_archives.py` | Existing score archives and prior bootstrap distributions → historical consistency checks |

All paths above are relative to `reference/code/` unless a second filename shares its row's directory. These scripts require the original run-specific contracts, metadata and artifact layout; they are not an automatic all-stages launcher. Some original recovery scripts intentionally execute when run/imported. Do not import them as a general-purpose library; import `fgrestore.models` or `fgrestore.statistics` instead.

## Execution examples

After supplying the original configurations, data, upstream models and cache/registry prerequisites:

```bash
export FGRESTORE_DATA=/path/to/new_reproduction_workspace
export FGRESTORE_EXTERNAL=/path/to/authorized_upstream_assets
export FGRESTORE_CLIP=/path/to/local_clip_snapshot

# Historical development extraction/fitting (may use GPU and upstream libraries):
python reference/code/q5/extract_q5_features.py --help
python reference/code/p3/run_p3_unified_audit.py

# The original frozen registry/weights must exist for historical P4 execution:
python reference/code/p4a/run_p4a_sealed_evaluation.py

# Final paper primary statistics from separately provided predictions:
fgrestore replay --data-root /path/to/T02_artifacts \
  --expected protocols/primary_results.json --output outputs/primary
```

These are documented commands, **not** claims that a fresh end-to-end experiment was rerun for this code release. Repeated held-out execution after inspecting results is no longer a new independent confirmation. No historical detached SSH launchers, machine addresses, private server paths or model/data tensors are published.

## Model-level reuse

`src/fgrestore/models.py` contains exact source-extracted pair/probe definitions, seed streams, training routines and inference symmetrization. `scripts/fit_cached_head.py` is a small explicit-input utility for users' own frozen features. It does not re-create the original split eligibility, context controls or full experiment registry by itself. Neither training utility is executed during release validation.
