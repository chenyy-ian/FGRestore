# Data and model preparation

## Original sources

- [LL-Bench dataset](https://huggingface.co/datasets/llbench/llbench-dataset): original preference and hallucination metadata/images. The study recorded `CC BY-NC 4.0`; consult the dataset's current terms and source-image restrictions before use or redistribution.
- [DISRQAD](https://huggingface.co/datasets/visualprior/DISRQAD): Classic SR and Diffusion SR MOS. The study recorded a BSD-3-Clause dataset declaration; underlying image sources retain their own terms. Same-LR algorithm selection and same-HR/different-LR degradation pairs are separate evaluations.
- [FGRestore / FGResQ](https://arxiv.org/abs/2508.14475): use the dataset and official release linked by its maintainers. TRAIN_INNER/DEV/source-disjoint content definitions are required by the historical transfer scripts.
- SRIQA-Bench: obtain the original dataset and ballot annotations from its maintainers; the historical F01 pair conversion is a required private input, not a newly published label set here.
- [OpenAI CLIP ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16), [IQA-PyTorch](https://github.com/chaofengc/IQA-PyTorch), and the official HiRQA / ReLIQS implementations and weights cited by the paper: install/download from their respective maintainers. No pretrained weights or vendored third-party implementations are provided.

The public repository contains protocol identifiers and aggregate results only. It does **not** distribute images, votes, per-image labels, prediction arrays, feature caches or trained weights. Code publication does not establish permission to redistribute any of those assets. Providing all image-generation algorithms is outside this evaluator study's scope.

## Reference workspace

Historical scripts use `FGRESTORE_DATA` for a **new writable reproduction workspace**. Do not set it to the archived experiment directory when running those scripts.

```text
workspace/
  datasets/llbench_meta/                  # original CSV metadata
  datasets/llbench_q5_dev/                # original relative image hierarchy
  datasets/llbench_p4a_sealed/             # historical held-out images
  datasets/disrqad_meta/                  # original MOS/source metadata
  datasets/disrqad/                       # downloaded SR images
  datasets/FGRestore/                     # original annotation and image hierarchy
  datasets/SRIQA-Bench/
  metadata/F01_CONTENT_DISJOINT_SPLIT.snapshot.json
  metadata/SRIQA_PAIRS.json
  external/clip-vit-base-patch16/          # local HF snapshot including weights/config
  external/sources/                       # official hirqa / reliqs modules
  external/checkpoints/                  # upstream weights in documented original layout
  cache/{q5,q55,p3,p4a,p4b}/
  checkpoints/p4_frozen/
  runs/{gate_q5,gate_q55,p3,p4a,p4b,paper_audit,revision_r2}/
```

The exact extractor code specifies the official module/checkpoint layout it loads. `FGRESTORE_CLIP`, `FGRESTORE_EXTERNAL`, `FGRESTORE_FGRESTORE`, `FGRESTORE_SRIQA`, `FGRESTORE_SRIQA_PAIRS`, and `FGRESTORE_CONTENT_SPLIT` can override those defaults. `FGRESTORE_HOME` defaults to this repository's `reference/`, so dynamic code imports resolve within the released tree.

Original full Q5/Q5.5/P4 contracts and the frozen checkpoint registry are not reconstructed from the compact public exports. They contain run-specific integrity information and must be supplied separately for faithful historical pipeline execution. `scripts/import_reference_configs.py` can copy configurations you already possess into ignored local paths. The published split/map exports alone are insufficient to invent missing preprocessing, labels or checkpoint files.

## Data hygiene and exposure

The executed P4 counts follow missing-LQ exclusions, training-content near-duplicate exclusions and internal pHash-connected-component clustering. Sensitivity flags separately identify near matches to the development evaluation pool. A pHash threshold is a screening rule, not proof of no possible content or pretraining overlap. DISRQAD's COCO-only sensitivity reduces overlap with known IQA/aesthetic sources; it does not guarantee no CLIP web-pretraining overlap.

The public release does not restore blind-test status to any previously examined set. A newly trained model should disclose reuse, avoid selecting on these results, and obtain genuinely independent confirmation if new claims require it.
