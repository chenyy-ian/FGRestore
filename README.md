# FGRestore: Correct Sources, Different Decisions

Companion code for **Correct Sources, Different Decisions: Re-examining Generative Restoration Assessment**, prepared for an ICME 2027 submission. This is an empirical study of frozen evaluators, not a new restoration architecture. No acceptance or publication is claimed.

The study separates three questions:

1. **Correspondence utility:** does the correct degraded source add information beyond a same-task mismatch?
2. **Decision utility:** does that information improve human-preference decisions?
3. **Cross-task reliability:** are hallucination-risk scores comparable across restoration tasks?

## Start here

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m fgrestore demo
python -m unittest discover -s tests -v
```

Python 3.11+ and NumPy are sufficient for the default CPU replay tools. The demo is **synthetic arithmetic**, not a paper experiment. Installing the package does not download data, train a model, or run a sealed evaluation.

## Reproduce the primary statistics

With your authorized local T02 prediction archive:

```bash
python -m fgrestore replay \
  --data-root /path/to/T02_artifacts \
  --expected protocols/primary_results.json \
  --output outputs/primary

python -m fgrestore replay \
  --data-root /path/to/T02_artifacts \
  --sensitivity \
  --expected protocols/primary_results.json \
  --output outputs/sensitivity
```

This recomputes T1–T6 using 5,000 paired content-cluster bootstrap draws, standard threshold-grouped AP and one six-test Holm family. It also reports the primary P1 hard/soft true-label policy points. No images, checkpoints, torch, or model inference are needed. The output must be outside the input archive. [Artifact names and schemas](docs/REPRODUCIBILITY.md) are explicit; prediction files are **not bundled in this public code release**.

## Retained paper results

| Endpoint | Defined contrast | Effect (pp) | Paired 95% CI |
|---|---|---:|---|
| T1 | P1 CLIP-ML NR − HiRQA NR preference ACC | +4.45 | [+4.02, +4.89] |
| T2 | P3 same backbone contrast | +7.42 | [+6.24, +8.61] |
| T3 | P2 correct source − evaluation mismatch preference ACC | +0.09 | [+0.01, +0.18] |
| T4 | P2 same source intervention, hallucination AP | +4.26 | [+2.62, +6.06] |
| T5 | P3 CLIP-ML conditioned − NR pooled AP | −8.60 | [−12.14, −4.82] |
| T6 | P3 QualiCLIP conditioned − NR pooled AP | −9.46 | [−13.51, −5.41] |

These are retained v7/R1/R2 results, not new estimates made by this README. All six hypotheses reject after the archived Holm correction; the family includes deterioration tests. T3 is positive but small, not zero or an equivalence result. The 1.5 pp preference benchmark is project-specific. A hard clean-first true-label policy loses 1.81 pp ensemble ACC, while the fixed soft policy gains 0.82 pp seed-mean ACC (0.80 pp ensemble): information utility depends on policy.

LL-Bench P1 contains 91,767 pairs / 1,493 trials / 1,435 content clusters. P2 detection uses 6,063 candidates / 1,186 positives. P3 uses four fixed unseen tasks, 319 trials / 286 clusters / 3,792 candidates / 594 positives. These slices overlap. [Protocol and inference boundaries](docs/PROTOCOL.md) explain the fixed seeds, mismatch mappings, multiplicity and descriptive task-macro criterion.

## Code layout

```text
src/fgrestore/       portable statistics, policy diagnostics, exact head definitions
reference/code/     server-derived historical feature/training/evaluation pipelines
reference/configs/  instructions for original private configurations (not bundled)
protocols/          published splits, mismatch maps, checkpoint digests, final endpoints
scripts/            release checks, local configuration import, plotting, cached fitting
tests/              tied AP, cluster multiplicity, policy accounting, optional model tests
docs/               data setup, replay schema, pipeline map, scope, release validation
```

The [reference pipeline guide](docs/REFERENCE_PIPELINES.md) maps Q0–Q4, Q5/Q5.5, P3, P4-A/P4-B and post-confirmation R1/R2 to their actual scripts. Machine-specific paths were replaced by environment-based paths. `PROVENANCE.json` records original server-source digests and transformations. Historical scripts retain their stage-specific statistical implementations; use **`fgrestore replay` for final v7 primary statistics**, not pre-R1 AP summaries.

## Data, pretrained models and release scope

Obtain source data and models from their original maintainers. We do not relicense their assets under this repository's MIT license. Dataset metadata, use conditions, overlap limitations and required local directories are documented in [DATA.md](docs/DATA.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

This release contains code, protocol identifiers, checkpoint **digests** and aggregate endpoints. It does not contain original images, per-image labels, prediction arrays, feature caches or checkpoint tensors. Consequently it is **not a self-contained end-to-end reproduction environment**. Prediction-level replay requires the separately held artifacts; historical end-to-end pipelines additionally require authorized data, pretrained weights, original configurations and frozen registries. These availability limits are not hidden behind the word “reproducible.”

This is a public repository under a named GitHub account. It is not the anonymous review supplement. Internal reports, personal paths, server details, manuscript source/PDFs and other research projects are excluded. See [release validation](docs/RELEASE_VALIDATION.md) for what was actually tested.

## Citation and license

See [CITATION.cff](CITATION.cff) for the software title and repository URL. Add the final paper's author list and DOI only when those are confirmed; none is invented here. Original project code is MIT-licensed; third-party data, models and software retain their own terms. This repository studies evaluator reliability and does not claim a universal calibration solution or a new state of the art.
