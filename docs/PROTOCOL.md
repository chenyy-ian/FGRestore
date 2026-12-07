# Protocol and scientific scope

The executable defaults and retained numerical targets correspond to final T02 v7, not the separate training-method research line.

| View | Pairs | Trials | Content clusters | Detection candidates | Positive |
|---|---:|---:|---:|---:|---:|
| P1 new content | 91,767 | 1,493 | 1,435 | 17,422 | 3,042 |
| P2 any unseen algorithm | 54,540 | 1,493 | 1,435 | 6,063 | 1,186 |
| P2 both unseen algorithms | 9,454 | 1,492 | 1,434 | N/A | N/A |
| P3 four unseen tasks | 20,424 | 319 | 286 | 3,792 | 594 |

The view counts overlap and must not be added as independent sample sizes. The four P3 tasks are fixed; cluster-level uncertainty does not estimate uncertainty over a population of new tasks.

- Model initialization seeds: `20261130`, `20261131`, `20261132`.
- Mismatch-map seeds: `20261202`, `20261212`, `20261222`.
- Three fixed randomized source mappings, not bijections: donors may repeat. Preference candidates and labels stay fixed.
- Matched and evaluation-mismatched sources reuse the same fitted conditional head. NR and train+evaluation mismatch use separate fitted heads.
- Pair input is `[f_A,f_B,f_L,f_A-f_L,f_B-f_L]`; reversed order swaps A/B. Probe input is `[f_R,f_L,f_R-f_L]`. Global LayerNorm applies to the complete visual input, not independently to each channel.
- Pair head budget is approximately 3.18M fitted parameters; probe budget approximately 0.50M. Frozen encoders still have their own parameters and costs.
- Pair fitting: 6 epochs, batch 64; probe fitting: 8 epochs, batch 64. AdamW LR 0.001, weight decay 0.01, gradient clipping 1.0, cosine step schedule, weighted BCE for the imbalanced probe. Exact routines are in `src/fgrestore/models.py`.

`protocols/splits.json` and `evaluation_mismatch_maps.json` export published identifiers and mapping rules; no image pixels or per-image labels are included. `checkpoint_hashes.json` records digests, not tensors. These exports locate the study; they do not substitute for original frozen registries or data permissions.

The small positive T3 effect is below a project-defined 1.5 pp practical preference benchmark. That benchmark is not an equivalence margin or a field-wide standard. CLIP's task-macro AP delta CI crosses zero; it satisfies only a prespecified descriptive −2 pp retention criterion. QualiCLIP and HiRQA do not satisfy that same retention criterion. TaskZ needs a target-task batch; TrialZ needs a multi-candidate source group. Neither is an independently deployed single-image calibration method.

Same-task mismatches do not exactly equalize degradation severity or appearance. The contrasts support operational source-replacement findings, not an isolated semantic causal mechanism. Binary hallucination labels and human overall preference are distinct constructs. CKDN is a fixed supporting failure example, not a verdict on all degraded-reference evaluators. DISRQAD is quality-transfer context only: zero target-label fitting does not establish hallucination fidelity, and C3 transfer is not a direct replication of the C0 pair head.

FGRestore validation/test and SRIQA were historically accessed; P4 and DISRQAD were subsequently evaluated. New studies cannot inherit their original independent-test eligibility merely by copying this repository.
