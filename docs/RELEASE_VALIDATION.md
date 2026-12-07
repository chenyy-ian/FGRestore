# Release validation — 2026-12-07

The release was prepared from the existing server T02 source in a separate code directory. Original experiment directories and the separate research projects were not written to. No new model training, original-image feature extraction, prediction generation or scientific protocol change was performed for this release.

## Executed checks

| Check | Actual result |
|---|---|
| Local CPU statistical checks | Passed; optional sklearn/torch checks skipped where unavailable |
| Experiment-server CPU unit checks | **6/6 passed**, including sklearn tied-AP comparison and torch pair-symmetry/global-LayerNorm checks |
| Six v7 primary endpoints, 5,000 content-cluster draws | **6/6 match retained targets**, maximum error over effect/CI/raw p/Holm p = **0.0** |
| Six near-match sensitivity endpoints, same replay settings | **6/6 match retained targets**, maximum error = **0.0** |
| P1 hard oracle | Fix 3,972, break 5,636, net −1,664; ensemble ACC −1.8132880011 pp |
| P1 fixed soft oracle | Seed-mean +0.8227358419 pp; ensemble +0.8042106640 pp |
| Python syntax/private-path/credential/artifact scan | Passed on the selected release files; no model/data/prediction tensors included |
| Local Markdown file links | No missing linked files |
| Python wheel build | Passed with no dependency installation or build isolation |

Exact aggregate replay outputs are [primary_replay.json](../validation/primary_replay.json) and [sensitivity_replay.json](../validation/sensitivity_replay.json). They contain no per-image prediction/label arrays. Bootstrap distributions remain in the independent server validation workspace and are not publicly distributed.

## Environment observations

The checked server environment reported NumPy 2.3.5, SciPy 1.17.1, scikit-learn 1.9.1, torch 2.9.1+cu128 and torchvision 0.24.1+cu128. The default replay requires only NumPy. Model-interface tests were CPU-only with CUDA visibility disabled. The old feature environment additionally reported transformers 5.24.1, Pillow 13.0.0 and a locally versioned IQA-PyTorch 0.0.0; no claim is made that this placeholder version uniquely identifies upstream source code. Package metadata and imported OpenCV versions differed, so they are not presented as an exact portable feature-extraction lockfile.

## Limits of validation

The default prediction replay and selected model/statistic interfaces were actually executed. The end-to-end historical feature extraction, fitting, image download, full 22-arm matrix, external image inference and all original checkpoints were **not** rerun. The reference scripts retain historical stage-specific AP helpers; the canonical replay implements the final R1/R2 convention. Do not treat publication of source code or a successful consistency check as a new independent replication or as restored blind-test eligibility.

The repository is public and identifiable, not an anonymous submission artifact. GitHub-hosted CI, if enabled, is a separate check from the local/server results above; its result must be read from the actual workflow run.
