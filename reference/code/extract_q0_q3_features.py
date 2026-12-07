"""Zero-download frozen feature & native score extractor for Q0-Q3 on FGRestore (TRAIN_INNER+DEV only) and SRIQA-Bench.

Strictly read-only on FGRestore_F01, FGRestore_T01, and IQA_Ranking_Reliability.
ZERO access to FGRestore VAL, OFFICIAL_TEST, or LL-Bench.
"""

from fgrestore.paths import location, artifact_path
import argparse
import functools
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[key] = "4"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

F01_DATA = location('fgrestore')
SRIQA_ROOT = location('sriqa')
SRIQA_PAIRS_PATH = location('sriqa_pairs')
SPLIT_PATH = location('content_split')
IQA_ROOT = location('external')
CLIP_SNAPSHOT = location('clip')
T02_OUT = location('data')


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_target_images():
    """Return ordered list of (key, abs_path) strictly for TRAIN_INNER, DEV, and SRIQA restoration-only."""
    rows = json.loads((F01_DATA / "annotations/IR_train.json").read_text())
    split = json.loads(SPLIT_PATH.read_text())["ref_to_split"]
    fg_names = sorted(
        {
            r[k]
            for r in rows
            if split[r["ref_image"]] in ("TRAIN_INNER", "DEV")
            for k in ("image_nameA", "image_nameB")
        }
    )
    items = [(f"fg::{n}", str((F01_DATA / n).resolve())) for n in fg_names]

    sriqa_pairs = json.loads(SRIQA_PAIRS_PATH.read_text())
    sriqa_names = sorted(
        {
            r[k]
            for r in sriqa_pairs
            if r.get("restoration_only") and r.get("eligible")
            for k in ("a", "b")
        }
    )
    items.extend([(f"sriqa::{n}", str((SRIQA_ROOT / n).resolve())) for n in sriqa_names])
    assert len(fg_names) == 11884, f"Unexpected TRAIN_INNER+DEV image count: {len(fg_names)}"
    assert len(sriqa_names) == 1000, f"Unexpected SRIQA restoration image count: {len(sriqa_names)}"
    return items


def extract_q0_clip(items):
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import CLIPVisionConfig, CLIPVisionModel

    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    configs = sorted(CLIP_SNAPSHOT.parent.glob("*/config.json"))
    config_path = CLIP_SNAPSHOT / "config.json" if (CLIP_SNAPSHOT / "config.json").exists() else configs[0]
    config = CLIPVisionConfig.from_pretrained(str(config_path), local_files_only=True)
    model = CLIPVisionModel.from_pretrained(
        str(CLIP_SNAPSHOT), config=config, local_files_only=True, attn_implementation="eager"
    ).cuda().eval()
    model.requires_grad_(False)

    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)

    def load_tensor(path):
        bgr = cv2.imread(path)
        if bgr is None:
            raise FileNotFoundError(path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        crop = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_LINEAR)[16:240, 16:240]
        return (torch.from_numpy(crop).permute(2, 0, 1).float() / 255.0 - mean) / std

    feats = []
    t0 = time.monotonic()
    bs = 64
    with torch.inference_mode():
        for st in range(0, len(items), bs):
            batch = items[st : st + bs]
            x = torch.stack([load_tensor(p) for _, p in batch]).cuda()
            o = model(x, output_hidden_states=True)
            f4 = torch.stack(
                [
                    F.normalize(o.hidden_states[3][:, 0].float(), dim=-1),
                    F.normalize(o.hidden_states[6][:, 0].float(), dim=-1),
                    F.normalize(o.hidden_states[9][:, 0].float(), dim=-1),
                    F.normalize(o.pooler_output.float(), dim=-1),
                ],
                dim=1,
            ).reshape(len(batch), -1)
            feats.append(f4.cpu())
            if (st // bs + 1) % 40 == 0 or st + bs >= len(items):
                print(json.dumps({"backbone": "q0_clip", "done": min(st + bs, len(items)), "total": len(items), "sec": round(time.monotonic() - t0, 1)}), flush=True)

    feats_t = torch.cat(feats, dim=0)
    # Repeat parity check on first 3 images
    with torch.inference_mode():
        x3 = torch.stack([load_tensor(p) for _, p in items[:3]]).cuda()
        o3 = model(x3, output_hidden_states=True)
        f3 = torch.stack(
            [
                F.normalize(o3.hidden_states[3][:, 0].float(), dim=-1),
                F.normalize(o3.hidden_states[6][:, 0].float(), dim=-1),
                F.normalize(o3.hidden_states[9][:, 0].float(), dim=-1),
                F.normalize(o3.pooler_output.float(), dim=-1),
            ],
            dim=1,
        ).reshape(3, -1).cpu()
        repeat_max_abs = float((f3 - feats_t[:3]).abs().max().item())

    meta = {
        "backbone": "q0_clip",
        "arch": "OpenAI CLIP ViT-B/16 (layers [3,6,9,12] CLS/pooler)",
        "native_resolution": "resized 256x256 -> center crop 224x224",
        "pretraining_scope": "OpenAI 400M web image-text pairs (semantic, no IQA supervision)",
        "feature_dim": int(feats_t.shape[1]),
        "norm_scheme": "per-layer L2 normalized (4x768)",
        "has_native_score": False,
        "repeat_max_abs_first3": repeat_max_abs,
        "weight_sha256": sha256_file(CLIP_SNAPSHOT / "model.safetensors"),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    return feats_t, None, meta


def extract_q1_qualiclip(items):
    os.environ["TORCH_HOME"] = str(IQA_ROOT / "checkpoints")
    os.environ["HF_HOME"] = str(IQA_ROOT / "hf_cache")
    import numpy as np
    import pyiqa
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    metric = pyiqa.create_metric("qualiclip", device="cuda", as_loss=False)
    metric.eval()
    net = metric.net.clip_model[0]

    captured = {}

    def visual_hook(module, args, output):
        captured["feat"] = output.detach().float()

    handle = net.visual.register_forward_hook(visual_hook)

    feats = []
    scores = []
    t0 = time.monotonic()
    with torch.inference_mode():
        for i, (_, path) in enumerate(items):
            captured.clear()
            q = float(metric(path).item())
            f = F.normalize(captured["feat"], dim=-1).squeeze(0).cpu()
            feats.append(f)
            scores.append(q)
            if (i + 1) % 1000 == 0 or i + 1 == len(items):
                print(json.dumps({"backbone": "q1_qualiclip", "done": i + 1, "total": len(items), "sec": round(time.monotonic() - t0, 1)}), flush=True)

        # Repeat parity check on first 3 images
        rep_diffs = []
        for i in range(3):
            captured.clear()
            q2 = float(metric(items[i][1]).item())
            f2 = F.normalize(captured["feat"], dim=-1).squeeze(0).cpu()
            rep_diffs.append(float((f2 - feats[i]).abs().max().item()) + abs(q2 - scores[i]))

    handle.remove()
    feats_t = torch.stack(feats, dim=0)
    scores_t = torch.tensor(scores, dtype=torch.float32)
    meta = {
        "backbone": "q1_qualiclip",
        "arch": "QualiCLIP (CLIP ModifiedResNet visual encoder, pyiqa native)",
        "native_resolution": "native full resolution (pyiqa qualiclip preprocessing)",
        "pretraining_scope": "Quality-aware synthetic degradation & prompt alignment (QualiCLIP)",
        "feature_dim": int(feats_t.shape[1]),
        "norm_scheme": "L2 normalized visual embedding (1024-dim)",
        "has_native_score": True,
        "repeat_max_abs_first3": float(max(rep_diffs)),
        "weight_sha256": sha256_file(IQA_ROOT / "checkpoints/hub/pyiqa/QualiCLIP.pth"),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    return feats_t, scores_t, meta


def extract_q2_hirqa(items):
    os.environ["TORCH_HOME"] = str(IQA_ROOT / "x03_assets/torch_cache")
    sys.path.insert(0, str(IQA_ROOT / "sources"))
    from hirqa.HiRQA import HiRQA
    from PIL import Image
    import torch
    import torch.nn.functional as F
    from torchvision import transforms

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    ckpt_path = IQA_ROOT / "checkpoints/external/hirqa/HiRQA.pth"
    model = HiRQA(model="HiRQA").cuda()
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state_dict"], strict=True)
    del state
    model.eval().requires_grad_(False)

    tf = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize([0.481, 0.458, 0.408], [0.290, 0.295, 0.300])]
    )

    def infer_one(path):
        with Image.open(path) as im:
            x = tf(im.convert("RGB")).unsqueeze(0).cuda()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            fb = model.backbone(x)
            pooled = model.global_pool_quality(fb).flatten(1)
            q = torch.sigmoid(model.fc(pooled).squeeze(-1))
        return F.normalize(pooled.float(), dim=-1).squeeze(0).cpu(), float(q.item())

    feats = []
    scores = []
    t0 = time.monotonic()
    with torch.inference_mode():
        for i, (_, path) in enumerate(items):
            f, q = infer_one(path)
            feats.append(f)
            scores.append(q)
            if (i + 1) % 1000 == 0 or i + 1 == len(items):
                print(json.dumps({"backbone": "q2_hirqa", "done": i + 1, "total": len(items), "sec": round(time.monotonic() - t0, 1)}), flush=True)

        rep_diffs = []
        for i in range(3):
            f2, q2 = infer_one(items[i][1])
            rep_diffs.append(float((f2 - feats[i]).abs().max().item()) + abs(q2 - scores[i]))

    feats_t = torch.stack(feats, dim=0)
    scores_t = torch.tensor(scores, dtype=torch.float32)
    meta = {
        "backbone": "q2_hirqa",
        "arch": "HiRQA (ResNet-50 + AttentionPool2d 2048->1024)",
        "native_resolution": "native full resolution (PIL RGB ToTensor + CLIP-like norm)",
        "pretraining_scope": "Hierarchical ranking & distance-consistent IQA pretraining (HiRQA)",
        "feature_dim": int(feats_t.shape[1]),
        "norm_scheme": "L2 normalized pooled_quality (1024-dim)",
        "has_native_score": True,
        "repeat_max_abs_first3": float(max(rep_diffs)),
        "weight_sha256": sha256_file(ckpt_path),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    return feats_t, scores_t, meta


def extract_q3_reliqs(items):
    assets = IQA_ROOT / "x03_assets"
    repo = assets / "repos/ReLIQS"
    sys.path.insert(0, str(repo))
    import cv2
    import torch
    import torch.nn.functional as F
    import clip
    import tiny_clip

    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    init_cache = str((assets / "clip_cache").resolve())
    clip.load = functools.partial(clip.load, download_root=init_cache)
    tiny_clip.create_model_and_transforms = functools.partial(
        tiny_clip.create_model_and_transforms, cache_dir=init_cache
    )
    from model.IQA_Model import IQA_Model
    from patch_sampling.Patch_Sampler import SaliencyPatchSampler

    cfg = repo / "options/main_training/koniq.json"
    opts = {k: v for g in json.loads(cfg.read_text()).values() for k, v in g.items()}
    ckpt_path = assets / "weights/ReLIQS_KONIQ.pth"
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    device = torch.device("cuda")
    model = IQA_Model(device=device, options=opts).to(device)
    sampler = SaliencyPatchSampler(
        patch_size=opts["patch_size"],
        num_scales=opts["num_scales"],
        min_short_edge=opts["min_short_edge"],
        device=device,
    ).to(device)
    model.load_state_dict(state["model_ema"], strict=True)
    sampler.load_state_dict(state["patch_sampler_ema"], strict=True)
    del state
    model.eval().requires_grad_(False)
    sampler.eval().requires_grad_(False)

    def infer_one(path):
        bgr = cv2.imread(path)
        if bgr is None:
            raise FileNotFoundError(path)
        image = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).to(
            device=device, dtype=torch.float32
        ) / 255.0
        patches, w, counts = sampler(
            image, num_patches=opts["train_num_patches"], stride_ratio=opts["patch_stride"], random=False
        )
        feat = model.forward_clip(patches.unsqueeze(0))
        score = model.forward_pooling(feat, w.unsqueeze(0), counts)
        pieces = []
        idx = 0
        for n in counts.tolist():
            p_vec = (feat[0, idx : idx + n] * w[idx : idx + n, None]).sum(0).float()
            pieces.append(F.normalize(p_vec, dim=-1))
            idx += n
        return torch.cat(pieces, dim=-1).cpu(), float(score.item())

    feats = []
    scores = []
    t0 = time.monotonic()
    with torch.inference_mode():
        for i, (_, path) in enumerate(items):
            f, q = infer_one(path)
            feats.append(f)
            scores.append(q)
            if (i + 1) % 1000 == 0 or i + 1 == len(items):
                print(json.dumps({"backbone": "q3_reliqs", "done": i + 1, "total": len(items), "sec": round(time.monotonic() - t0, 1)}), flush=True)

        rep_diffs = []
        for i in range(3):
            f2, q2 = infer_one(items[i][1])
            rep_diffs.append(float((f2 - feats[i]).abs().max().item()) + abs(q2 - scores[i]))

    feats_t = torch.stack(feats, dim=0)
    scores_t = torch.tensor(scores, dtype=torch.float32)
    meta = {
        "backbone": "q3_reliqs",
        "arch": "ReLIQS (CLIP ViT-B/16 + TinyCLIP 3-scale SaliencyPatchSampler, KONIQ EMA)",
        "native_resolution": "resolution-agnostic multi-scale native patches (3 scales)",
        "pretraining_scope": "KonIQ-10k quality-aware saliency & resolution-agnostic IQA (CVPR 2026)",
        "feature_dim": int(feats_t.shape[1]),
        "norm_scheme": "per-scale L2 normalized saliency-weighted embeddings (3x512=1536)",
        "has_native_score": True,
        "repeat_max_abs_first3": float(max(rep_diffs)),
        "weight_sha256": sha256_file(ckpt_path),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    return feats_t, scores_t, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", required=True, choices=["q0_clip", "q1_qualiclip", "q2_hirqa", "q3_reliqs"])
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    out_dir = T02_OUT / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.backbone}.pt"
    if out_path.exists():
        print(json.dumps({"skip_existing": str(out_path)}), flush=True)
        return

    items = collect_target_images()
    dispatch = {
        "q0_clip": extract_q0_clip,
        "q1_qualiclip": extract_q1_qualiclip,
        "q2_hirqa": extract_q2_hirqa,
        "q3_reliqs": extract_q3_reliqs,
    }
    feats, scores, meta = dispatch[args.backbone](items)
    import torch

    payload = {
        "keys": [k for k, _ in items],
        "feats": feats.contiguous(),
        "native_scores": scores,
        "meta": meta,
    }
    tmp = out_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, out_path)
    (out_dir / f"{args.backbone}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"saved": str(out_path), **meta}), flush=True)


if __name__ == "__main__":
    main()
