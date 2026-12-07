# Third-party notices and artifact availability

Original project code is released under MIT. No third-party source implementation, dataset image/annotation, pretrained tensor or research-paper PDF is vendored in this release. Imported packages retain their respective licenses.

| Component | Role | Distribution in this repository |
|---|---|---|
| LL-Bench | Preference/hallucination benchmark | Only project-created protocol IDs and mappings; no original labels/images. Original dataset terms apply. |
| FGRestore / SRIQA-Bench | Historical training/diagnostic benchmarks | No source images, votes, labels or converted pair annotations. |
| DISRQAD | External quality-transfer context | No MOS table or image redistribution. |
| OpenAI CLIP, HiRQA, QualiCLIP, ReLIQS, CKDN | Frozen upstream visual models/baselines | No weights or upstream implementations; obtain official releases separately. |
| NumPy / PyTorch / torchvision / SciPy / scikit-learn / OpenCV / transformers / IQA-PyTorch | Numerical, modeling and data tooling | Imported dependencies, not relicensed or vendored. |

The manuscript's existing reference audit and bibliography remain the authority for paper citations. Software availability is not evidence of independent evaluation eligibility. A checkpoint digest is not a downloadable model, and a protocol index is not a full experimental environment. [DATA.md](docs/DATA.md) links the primary sources and describes limitations.

The captured research environment included a locally versioned IQA-PyTorch package reporting `0.0.0`; this is not represented as a reproducible public package pin. GPU/environment reconstruction requires the exact upstream sources/weights and hardware compatibility, beyond the NumPy-only replay dependency.
