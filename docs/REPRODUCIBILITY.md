# Prediction-level replay

## Artifact contract

The CLI opens NPZ files with `allow_pickle=False`. Provide this layout:

```text
T02_artifacts/
  runs/revision_r2/PAIRWISE_PER_SEED_SCORES.npz
  runs/revision_r2/PAPER_PROBE_SCORES.npz
  runs/p4a/P4A_PHASH_HYGIENE.json  # additionally needed for --sensitivity
```

The first archive contains:

- `P1__y`, `P2__y`, `P3__y`: model1-preferred binary labels; non-tie pairs only.
- `{view}__cluster_id`: content-cluster IDs, including pHash-connected-component clustering.
- `{view}__is_eval_neardup`: Boolean sensitivity flags.
- `P1__CLIP_ML__NR`, `P1__HiRQA__NR`, `P3__CLIP_ML__NR`, `P3__HiRQA__NR`.
- `P2__CLIP_ML__LQ_true` and `P2__CLIP_ML__LQ_mis_eval_d{0,1,2}`.
- `P1__h1`, `P1__h2`: image-level hallucination labels for the policy diagnostic.

Probability arrays have shape `(3 seeds, N pairs)`; metadata arrays have shape `(N,)`.

The probe archive contains these prefixes:

- `P2_unseen_algos`: metadata `__y`, `__clusters`, `__trial_ids`; scores `__CLIP_ML__LQ_true`, `__CLIP_ML__mis0`, `__CLIP_ML__mis1`, `__CLIP_ML__mis2`.
- `P3_unseen_tasks96`: the same metadata; `__{CLIP_ML,QualiCLIP}__{NR,LQ_true}` scores.

The historical prefix `unseen_tasks96` names the development protocol, **not** the executed held-out trial count. Its held-out detection rows cover 319 trials / 286 clusters. Score arrays have shape `(3 seeds, N candidates)`. The hygiene JSON provides `flagged_eval_neardup_trial_ids`; actual filtering affects both P2 and P3, not just one of them.

## Deterministic inference contract

For each test the random generator is reset to seed `20261130`; cluster IDs are sorted. Every bootstrap draw samples `number_of_clusters` IDs with replacement. All rows in the sampled clusters are retained, including repeated-cluster multiplicities. AP is evaluated independently per seed and per mismatch draw before averaging. Seeds/draws are not independent datasets and are not resampled.

T1/T2/T4 have positive one-sided alternatives; T3 is two-sided; T5/T6 have negative one-sided alternatives. Percentile 95% CIs and finite-resample bootstrap tail proportions with a +1 correction are used. This procedure is not an exact finite-sample test. Holm adjustment is over exactly six scalar endpoints.

The default 5,000 draws are needed for comparison with `protocols/primary_results.json`. `--replicates` can be reduced for a smoke check only; comparison mode rejects such a request. No NaN bootstrap draws are silently removed. A zero-positive bootstrap sample raises an error through the finite-replicate check, rather than changing the effective protocol.

## Oracle accounting

Pairwise inference first symmetrizes candidate order to obtain `p_s`. Training-time order swapping is separate. The soft rule is:

```text
p_clip = clip(p_s, 1e-6, 1-1e-6)
p_soft = sigmoid(logit(p_clip) + 1.5 * (h_b - h_a))
```

Seed-mean ACC transforms each seed first and then evaluates; ensemble ACC averages the original `p_s` before the transformation. Hard clean-first prefers the clean candidate only when the binary labels differ. Both rules use true labels and are policy diagnostics, not deployable models or universal oracle ceilings. The CLI reports their P1 point results; it does not claim to regenerate every secondary oracle CI.

## Scope

The CLI covers T1–T6, the near-match sensitivity and core oracle points. It does not regenerate every historical 22-arm matrix, CKDN image inference, task-normalization interval, DISRQAD matrix or whole-paper figure. Source scripts for those stages are indexed separately. R1 AP tie correction and R2 reconstruction occurred after the original confirmation; replay is not a second blind test or a proof about the unobserved historical execution state.
