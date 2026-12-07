"""Gate Q4 decoupling feature extractors: resolution (224 vs native) and quality-pretraining (HiRQA vs ImageNet RN50).

Zero downloads. Uses exact same 12,884 images (TRAIN_INNER + DEV + SRIQA restoration-only).
ZERO access to FGRestore VAL, OFFICIAL_TEST, or LL-Bench.
"""

from fgrestore.paths import location, artifact_path
import argparse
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

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
import extract_q0_q3_features as base_ext

IQA_ROOT = location('external')
T02_OUT = location('data')


def load_cv2_224_rgb(path):
    """Exact F01/T01 256x256 -> center crop 224x224 preprocessing."""
    import cv2

    bgr = cv2.imread(path)
    if bgr is None:
        raise FileNotFoundError(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_LINEAR)[16:240, 16:240]


def extract_q1_qualiclip_224(items):
    os.environ["TORCH_HOME"] = str(IQA_ROOT / "checkpoints")
    os.environ["HF_HOME"] = str(IQA_ROOT / "hf_cache")
    import cv2
    import pyiqa
    import torch
    import torch.nn.functional as F

    cv2.setNumThreads(2)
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

    def infer_batch(batch):
        xs = [torch.from_numpy(load_cv2_224_rgb(p)).permute(2, 0, 1).float() / 255.0 for _, p in batch]
        x = torch.stack(xs).cuda()
        captured.clear()
        q = metric(x).reshape(-1).detach().cpu().float()
        f = F.normalize(captured["feat"], dim=-1).cpu()
        return f, q

    feats, scores = [], []
    t0 = time.monotonic()
    bs = 64
    with torch.inference_mode():
        for st in range(0, len(items), bs):
            batch = items[st : st + bs]
            f, q = infer_batch(batch)
            feats.append(f)
            scores.append(q)
            if (st // bs + 1) % 40 == 0 or st + bs >= len(items):
                print(json.dumps({"backbone": "q1_qualiclip_224", "done": min(st + bs, len(items)), "total": len(items), "sec": round(time.monotonic() - t0, 1)}), flush=True)
        f3, q3 = infer_batch(items[:3])
    handle.remove()

    feats_t = torch.cat(feats, dim=0)
    scores_t = torch.cat(scores, dim=0)
    rep = float((f3 - feats_t[:3]).abs().max().item() + (q3 - scores_t[:3]).abs().max().item())
    meta = {
        "backbone": "q1_qualiclip_224",
        "arch": "QualiCLIP (CLIP ModifiedResNet-50, pyiqa native weights)",
        "native_resolution": "CONTROL: resized 256x256 -> center crop 224x224 (exact F01/CLIP res)",
        "pretraining_scope": "Quality-aware synthetic degradation & prompt alignment (QualiCLIP)",
        "feature_dim": int(feats_t.shape[1]),
        "norm_scheme": "L2 normalized visual embedding (1024-dim)",
        "has_native_score": True,
        "repeat_max_abs_first3": rep,
        "weight_sha256": base_ext.sha256_file(IQA_ROOT / "checkpoints/hub/pyiqa/QualiCLIP.pth"),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    return feats_t, scores_t, meta


def extract_q2_hirqa_224(items):
    os.environ["TORCH_HOME"] = str(IQA_ROOT / "x03_assets/torch_cache")
    sys.path.insert(0, str(IQA_ROOT / "sources"))
    from hirqa.HiRQA import HiRQA
    import cv2
    import torch
    import torch.nn.functional as F

    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    ckpt_path = IQA_ROOT / "checkpoints/external/hirqa/HiRQA.pth"
    model = HiRQA(model="HiRQA").cuda()
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state_dict"], strict=True)
    del state
    model.eval().requires_grad_(False)

    mean = torch.tensor([0.481, 0.458, 0.408]).view(3, 1, 1)
    std = torch.tensor([0.290, 0.295, 0.300]).view(3, 1, 1)

    def infer_batch(batch):
        xs = [(torch.from_numpy(load_cv2_224_rgb(p)).permute(2, 0, 1).float() / 255.0 - mean) / std for _, p in batch]
        x = torch.stack(xs).cuda()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            fb = model.backbone(x)
            pooled = model.global_pool_quality(fb).flatten(1)
            q = torch.sigmoid(model.fc(pooled).squeeze(-1))
        return F.normalize(pooled.float(), dim=-1).cpu(), q.float().cpu()

    feats, scores = [], []
    t0 = time.monotonic()
    bs = 64
    with torch.inference_mode():
        for st in range(0, len(items), bs):
            batch = items[st : st + bs]
            f, q = infer_batch(batch)
            feats.append(f)
            scores.append(q)
            if (st // bs + 1) % 40 == 0 or st + bs >= len(items):
                print(json.dumps({"backbone": "q2_hirqa_224", "done": min(st + bs, len(items)), "total": len(items), "sec": round(time.monotonic() - t0, 1)}), flush=True)
        f3, q3 = infer_batch(items[:3])

    feats_t = torch.cat(feats, dim=0)
    scores_t = torch.cat(scores, dim=0)
    rep = float((f3 - feats_t[:3]).abs().max().item() + (q3 - scores_t[:3]).abs().max().item())
    meta = {
        "backbone": "q2_hirqa_224",
        "arch": "HiRQA (ResNet-50 + AttentionPool2d 2048->1024)",
        "native_resolution": "CONTROL: resized 256x256 -> center crop 224x224 (exact F01/CLIP res)",
        "pretraining_scope": "Hierarchical ranking & distance-consistent IQA pretraining (HiRQA)",
        "feature_dim": int(feats_t.shape[1]),
        "norm_scheme": "L2 normalized pooled_quality (1024-dim)",
        "has_native_score": True,
        "repeat_max_abs_first3": rep,
        "weight_sha256": base_ext.sha256_file(ckpt_path),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    return feats_t, scores_t, meta


def extract_rn50_imnet(items, res_mode):
    import cv2
    from PIL import Image
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import models, transforms

    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    ckpt_path = IQA_ROOT / "checkpoints/hub/checkpoints/resnet50-0676ba61.pth"
    rn = models.resnet50(weights=None)
    rn.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True), strict=True)
    backbone = nn.Sequential(*list(rn.children())[:-1]).cuda().eval()  # up to AdaptiveAvgPool2d -> [B, 2048, 1, 1]
    backbone.requires_grad_(False)

    mean_im = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std_im = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    tf_native = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    )

    tag = f"q2_rn50_imnet_{res_mode}"
    feats = []
    t0 = time.monotonic()
    with torch.inference_mode():
        if res_mode == "224":
            bs = 64
            for st in range(0, len(items), bs):
                batch = items[st : st + bs]
                xs = [(torch.from_numpy(load_cv2_224_rgb(p)).permute(2, 0, 1).float() / 255.0 - mean_im) / std_im for _, p in batch]
                x = torch.stack(xs).cuda()
                f = F.normalize(backbone(x).flatten(1).float(), dim=-1).cpu()
                feats.append(f)
                if (st // bs + 1) % 40 == 0 or st + bs >= len(items):
                    print(json.dumps({"backbone": tag, "done": min(st + bs, len(items)), "total": len(items), "sec": round(time.monotonic() - t0, 1)}), flush=True)
            feats_t = torch.cat(feats, dim=0)
            xs3 = [(torch.from_numpy(load_cv2_224_rgb(p)).permute(2, 0, 1).float() / 255.0 - mean_im) / std_im for _, p in items[:3]]
            f3 = F.normalize(backbone(torch.stack(xs3).cuda()).flatten(1).float(), dim=-1).cpu()
        else:
            for i, (_, p) in enumerate(items):
                with Image.open(p) as im:
                    x = tf_native(im.convert("RGB")).unsqueeze(0).cuda()
                f = F.normalize(backbone(x).flatten(1).float(), dim=-1).squeeze(0).cpu()
                feats.append(f)
                if (i + 1) % 1000 == 0 or i + 1 == len(items):
                    print(json.dumps({"backbone": tag, "done": i + 1, "total": len(items), "sec": round(time.monotonic() - t0, 1)}), flush=True)
            feats_t = torch.stack(feats, dim=0)
            f3_list = []
            for _, p in items[:3]:
                with Image.open(p) as im:
                    x = tf_native(im.convert("RGB")).unsqueeze(0).cuda()
                f3_list.append(F.normalize(backbone(x).flatten(1).float(), dim=-1).squeeze(0).cpu())
            f3 = torch.stack(f3_list, dim=0)

    rep = float((f3 - feats_t[:3]).abs().max().item())
    meta = {
        "backbone": tag,
        "arch": "Standard ImageNet-1K ResNet-50 (global avgpool 2048-dim, NO IQA pretraining)",
        "native_resolution": "native full resolution (PIL RGB + ImageNet norm)" if res_mode == "native" else "CONTROL: resized 256x256 -> center crop 224x224",
        "pretraining_scope": "ImageNet-1K classification only (zero IQA pretraining; same ResNet-50 arch as HiRQA)",
        "feature_dim": int(feats_t.shape[1]),
        "norm_scheme": "L2 normalized global avgpool (2048-dim)",
        "has_native_score": False,
        "repeat_max_abs_first3": rep,
        "weight_sha256": base_ext.sha256_file(ckpt_path),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    return feats_t, None, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backbone",
        required=True,
        choices=["q1_qualiclip_224", "q2_hirqa_224", "q2_rn50_imnet_native", "q2_rn50_imnet_224"],
    )
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    out_dir = T02_OUT / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.backbone}.pt"
    if out_path.exists():
        print(json.dumps({"skip_existing": str(out_path)}), flush=True)
        return

    items = base_ext.collect_target_images()
    if args.backbone == "q1_qualiclip_224":
        feats, scores, meta = extract_q1_qualiclip_224(items)
    elif args.backbone == "q2_hirqa_224":
        feats, scores, meta = extract_q2_hirqa_224(items)
    elif args.backbone == "q2_rn50_imnet_native":
        feats, scores, meta = extract_rn50_imnet(items, "native")
    elif args.backbone == "q2_rn50_imnet_224":
        feats, scores, meta = extract_rn50_imnet(items, "224")

    import torch

    payload = {"keys": [k for k, _ in items], "feats": feats.contiguous(), "native_scores": scores, "meta": meta}
    tmp = out_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, out_path)
    (out_dir / f"{args.backbone}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"saved": str(out_path), **meta}), flush=True)


if __name__ == "__main__":
    main()
