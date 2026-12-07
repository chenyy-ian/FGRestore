"""Frozen feature & zero-shot score extraction on DISRQAD (8,400 public MOS images) for P4-B (STRICTLY RQ1 ONLY).

Modes:
  --mode clip_ml   : CLIP ViT-B/16 [L3,6,9,12] (3072d, 256->224 center crop, f01 venv)
  --mode hirqa     : HiRQA native + HiRQA @224 (1024d + native scores, x03 venv)
  --mode rn50      : ImageNet-1K ResNet-50 native + @224 (2048d, x03 venv)
  --mode qualiclip : QualiCLIP native + @224 (1024d + native scores, q01 venv)
  --mode reliqs    : ReLIQS native zero-shot score (x03 venv)
  --mode dsr_iqa   : visualprior/DSR-IQA fixed external baseline (zero target fitting)
"""

from fgrestore.paths import location, artifact_path
import argparse
import concurrent.futures
import csv
import datetime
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
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

T02_DATA = location('data')
IQA_ROOT = location('external')
CLIP_SNAPSHOT = location('clip')
IMG_ROOT = T02_DATA / "datasets/disrqad_public"
RUN_DIR = T02_DATA / "runs/p4b"
CACHE_DIR = T02_DATA / "cache/p4b"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_items():
    pmap = json.loads((RUN_DIR / "P4B_PATH_MAP.json").read_text())
    items = []
    for name in sorted(pmap.keys()):
        fp = IMG_ROOT / pmap[name]
        if fp.exists():
            items.append((name, str(fp.resolve())))
    print(f"Loaded {len(items)}/{len(pmap)} intact DISRQAD public MOS images", flush=True)
    return items


def load_cv2_224_rgb(path):
    import cv2
    bgr = cv2.imread(path)
    if bgr is None:
        raise FileNotFoundError(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_LINEAR)[16:240, 16:240]


def extract_clip_ml(items):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import cv2, torch, torch.nn.functional as F
    from transformers import CLIPVisionConfig, CLIPVisionModel

    out_path = CACHE_DIR / "p4b_clip_ml.pt"
    if out_path.exists():
        print("CACHE HIT: p4b_clip_ml.pt", flush=True)
        return
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    configs = sorted(CLIP_SNAPSHOT.parent.glob("*/config.json"))
    cfg_p = CLIP_SNAPSHOT / "config.json" if (CLIP_SNAPSHOT / "config.json").exists() else configs[0]
    model = CLIPVisionModel.from_pretrained(str(CLIP_SNAPSHOT), config=CLIPVisionConfig.from_pretrained(str(cfg_p), local_files_only=True), local_files_only=True, attn_implementation="eager").cuda().eval()
    model.requires_grad_(False)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)

    feats, t0, bs = [], time.monotonic(), 64
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool, torch.inference_mode():
        for st in range(0, len(items), bs):
            batch = items[st : st + bs]
            xs = list(pool.map(lambda it: (torch.from_numpy(load_cv2_224_rgb(it[1])).permute(2, 0, 1).float() / 255.0 - mean) / std, batch))
            x = torch.stack(xs).cuda()
            o = model(x, output_hidden_states=True)
            f4 = torch.stack([
                F.normalize(o.hidden_states[3][:, 0].float(), dim=-1),
                F.normalize(o.hidden_states[6][:, 0].float(), dim=-1),
                F.normalize(o.hidden_states[9][:, 0].float(), dim=-1),
                F.normalize(o.pooler_output.float(), dim=-1),
            ], dim=1).reshape(len(batch), -1)
            feats.append(f4.cpu())
            if (st // bs + 1) % 30 == 0 or st + bs >= len(items):
                print(json.dumps({"mode": "clip_ml", "done": min(st + bs, len(items)), "total": len(items), "sec": round(time.monotonic() - t0, 1)}), flush=True)
    feats_t = torch.cat(feats, 0)
    torch.save({"keys": [k for k, _ in items], "feats": feats_t, "meta": {"n_images": len(items), "elapsed_sec": round(time.monotonic() - t0, 1)}}, out_path)
    print("=== P4B CLIP_ML DONE ===", flush=True)


def extract_hirqa(items):
    os.environ["TORCH_HOME"] = str(IQA_ROOT / "x03_assets/torch_cache")
    sys.path.insert(0, str(IQA_ROOT / "sources"))
    from hirqa.HiRQA import HiRQA
    from PIL import Image
    import cv2, torch, torch.nn.functional as F
    from torchvision import transforms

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

    # Native
    out_nat = CACHE_DIR / "p4b_hirqa_native.pt"
    if not out_nat.exists():
        tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.481, 0.458, 0.408], [0.290, 0.295, 0.300])])
        def _load_h(path):
            with Image.open(path) as im:
                rgb = im.convert("RGB")
                return tf(rgb).unsqueeze(0), rgb.size
        feats, scores, t0 = [], [], time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool, torch.inference_mode():
            for st in range(0, len(items), 32):
                chunk = items[st : st + 32]
                for idx_c, (x_cpu, (w, h)) in enumerate(pool.map(lambda it: _load_h(it[1]), chunk)):
                    x = x_cpu.cuda(non_blocking=True)
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        fb = model.backbone(x)
                        pooled = model.global_pool_quality(fb).flatten(1)
                        q = torch.sigmoid(model.fc(pooled).squeeze(-1))
                    feats.append(F.normalize(pooled.float(), dim=-1).squeeze(0).cpu())
                    scores.append(float(q.item()))
                    del x, fb, pooled, q
                    if w * h > 4_000_000:
                        torch.cuda.empty_cache()
                    i = st + idx_c
                    if (i + 1) % 1000 == 0 or i + 1 == len(items):
                        print(json.dumps({"mode": "hirqa_native", "done": i + 1, "total": len(items), "sec": round(time.monotonic() - t0, 1)}), flush=True)
        torch.save({"keys": [k for k, _ in items], "feats": torch.stack(feats, 0), "native_scores": torch.tensor(scores, dtype=torch.float32), "meta": {"n_images": len(items), "elapsed_sec": round(time.monotonic() - t0, 1)}}, out_nat)

    # @224
    out_224 = CACHE_DIR / "p4b_hirqa_224.pt"
    if not out_224.exists():
        mean = torch.tensor([0.481, 0.458, 0.408]).view(3, 1, 1)
        std = torch.tensor([0.290, 0.295, 0.300]).view(3, 1, 1)
        def _load_h224(p):
            return (torch.from_numpy(load_cv2_224_rgb(p)).permute(2, 0, 1).float() / 255.0 - mean) / std
        feats, scores, t0, bs = [], [], time.monotonic(), 64
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool, torch.inference_mode():
            for st in range(0, len(items), bs):
                batch = items[st : st + bs]
                x = torch.stack(list(pool.map(lambda it: _load_h224(it[1]), batch))).cuda(non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    fb = model.backbone(x)
                    pooled = model.global_pool_quality(fb).flatten(1)
                    q = torch.sigmoid(model.fc(pooled).squeeze(-1))
                feats.append(F.normalize(pooled.float(), dim=-1).cpu())
                scores.append(q.float().cpu())
                if (st // bs + 1) % 30 == 0 or st + bs >= len(items):
                    print(json.dumps({"mode": "hirqa_224", "done": min(st + bs, len(items)), "total": len(items), "sec": round(time.monotonic() - t0, 1)}), flush=True)
        torch.save({"keys": [k for k, _ in items], "feats": torch.cat(feats, 0), "native_scores": torch.cat(scores, 0), "meta": {"n_images": len(items), "elapsed_sec": round(time.monotonic() - t0, 1)}}, out_224)
    print("=== P4B HIRQA (native + 224) DONE ===", flush=True)


def extract_rn50(items):
    from PIL import Image
    import cv2, torch, torch.nn as nn, torch.nn.functional as F
    from torchvision import models, transforms

    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    ckpt_path = IQA_ROOT / "checkpoints/hub/checkpoints/resnet50-0676ba61.pth"
    rn = models.resnet50(weights=None)
    rn.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True), strict=True)
    backbone = nn.Sequential(*list(rn.children())[:-1]).cuda().eval()
    backbone.requires_grad_(False)

    out_nat = CACHE_DIR / "p4b_rn50_native.pt"
    if not out_nat.exists():
        tf_n = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        def _load_rn(p):
            with Image.open(p) as im:
                return tf_n(im.convert("RGB")).unsqueeze(0)
        feats, t0 = [], time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool, torch.inference_mode():
            for st in range(0, len(items), 32):
                chunk = items[st : st + 32]
                for idx_c, x_cpu in enumerate(pool.map(lambda it: _load_rn(it[1]), chunk)):
                    x = x_cpu.cuda(non_blocking=True)
                    feats.append(F.normalize(backbone(x).flatten(1).float(), dim=-1).squeeze(0).cpu())
                    i = st + idx_c
                    if (i + 1) % 1000 == 0 or i + 1 == len(items):
                        print(json.dumps({"mode": "rn50_native", "done": i + 1, "total": len(items), "sec": round(time.monotonic() - t0, 1)}), flush=True)
        torch.save({"keys": [k for k, _ in items], "feats": torch.stack(feats, 0), "meta": {"n_images": len(items), "elapsed_sec": round(time.monotonic() - t0, 1)}}, out_nat)

    out_224 = CACHE_DIR / "p4b_rn50_224.pt"
    if not out_224.exists():
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        def _load_rn224(p):
            return (torch.from_numpy(load_cv2_224_rgb(p)).permute(2, 0, 1).float() / 255.0 - mean) / std
        feats, t0, bs = [], time.monotonic(), 64
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool, torch.inference_mode():
            for st in range(0, len(items), bs):
                batch = items[st : st + bs]
                x = torch.stack(list(pool.map(lambda it: _load_rn224(it[1]), batch))).cuda(non_blocking=True)
                feats.append(F.normalize(backbone(x).flatten(1).float(), dim=-1).cpu())
        torch.save({"keys": [k for k, _ in items], "feats": torch.cat(feats, 0), "meta": {"n_images": len(items), "elapsed_sec": round(time.monotonic() - t0, 1)}}, out_224)
    print("=== P4B RN50 (native + 224) DONE ===", flush=True)


def extract_qualiclip(items):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TORCH_HOME"] = str(IQA_ROOT / "checkpoints")
    os.environ["HF_HOME"] = str(IQA_ROOT / "hf_cache")
    import cv2, pyiqa, torch, torch.nn.functional as F
    from PIL import Image

    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    metric = pyiqa.create_metric("qualiclip", device="cuda", as_loss=False).eval()
    net = metric.net.clip_model[0]
    captured = {}
    handle = net.visual.register_forward_hook(lambda m, a, o: captured.__setitem__("feat", o.detach().float()))

    out_nat = CACHE_DIR / "p4b_qualiclip_native.pt"
    if not out_nat.exists():
        from torchvision.transforms.functional import to_tensor
        def _load_q(path):
            with Image.open(path) as im:
                rgb = im.convert("RGB")
                return to_tensor(rgb).unsqueeze(0), rgb.size
        feats, scores, t0 = [], [], time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool, torch.inference_mode():
            for st in range(0, len(items), 32):
                chunk = items[st : st + 32]
                for idx_c, (x_cpu, (w, h)) in enumerate(pool.map(lambda it: _load_q(it[1]), chunk)):
                    x = x_cpu.cuda(non_blocking=True)
                    captured.clear()
                    if w * h > 12_000_000:
                        with torch.autocast(device_type="cuda", dtype=torch.float16):
                            q = float(metric(x).item())
                    else:
                        q = float(metric(x).item())
                    feats.append(F.normalize(captured["feat"], dim=-1).squeeze(0).cpu())
                    scores.append(q)
                    del x
                    if w * h > 4_000_000:
                        torch.cuda.empty_cache()
                    i = st + idx_c
                    if (i + 1) % 1000 == 0 or i + 1 == len(items):
                        print(json.dumps({"mode": "qualiclip_native", "done": i + 1, "total": len(items), "sec": round(time.monotonic() - t0, 1)}), flush=True)
        torch.save({"keys": [k for k, _ in items], "feats": torch.stack(feats, 0), "native_scores": torch.tensor(scores, dtype=torch.float32), "meta": {"n_images": len(items), "elapsed_sec": round(time.monotonic() - t0, 1)}}, out_nat)

    out_224 = CACHE_DIR / "p4b_qualiclip_224.pt"
    if not out_224.exists():
        feats, scores, t0, bs = [], [], time.monotonic(), 64
        with torch.inference_mode():
            for st in range(0, len(items), bs):
                batch = items[st : st + bs]
                x = torch.stack([torch.from_numpy(load_cv2_224_rgb(p)).permute(2, 0, 1).float() / 255.0 for _, p in batch]).cuda()
                captured.clear()
                q = metric(x).reshape(-1).detach().cpu().float()
                feats.append(F.normalize(captured["feat"], dim=-1).cpu())
                scores.append(q)
        torch.save({"keys": [k for k, _ in items], "feats": torch.cat(feats, 0), "native_scores": torch.cat(scores, 0), "meta": {"n_images": len(items), "elapsed_sec": round(time.monotonic() - t0, 1)}}, out_224)

    handle.remove()
    print("=== P4B QUALICLIP (native + 224) DONE ===", flush=True)


def extract_reliqs(items):
    assets = IQA_ROOT / "x03_assets"
    repo = assets / "repos/ReLIQS"
    sys.path.insert(0, str(repo))
    import cv2, torch, clip, tiny_clip

    out_path = CACHE_DIR / "p4b_reliqs.pt"
    if out_path.exists():
        print("CACHE HIT: p4b_reliqs.pt", flush=True)
        return
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    init_cache = str((assets / "clip_cache").resolve())
    clip.load = functools.partial(clip.load, download_root=init_cache)
    tiny_clip.create_model_and_transforms = functools.partial(tiny_clip.create_model_and_transforms, cache_dir=init_cache)
    from model.IQA_Model import IQA_Model
    from patch_sampling.Patch_Sampler import SaliencyPatchSampler

    cfg = repo / "options/main_training/koniq.json"
    opts = {k: v for g in json.loads(cfg.read_text()).values() for k, v in g.items()}
    ckpt_path = assets / "weights/ReLIQS_KONIQ.pth"
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    device = torch.device("cuda")
    model = IQA_Model(device=device, options=opts).to(device)
    sampler = SaliencyPatchSampler(patch_size=opts["patch_size"], num_scales=opts["num_scales"], min_short_edge=opts["min_short_edge"], device=device).to(device)
    model.load_state_dict(state["model_ema"], strict=True)
    sampler.load_state_dict(state["patch_sampler_ema"], strict=True)
    del state
    model.eval().requires_grad_(False)
    sampler.eval().requires_grad_(False)

    def _load_rel(p):
        bgr = cv2.imread(p)
        return torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0

    scores, t0 = [], time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool, torch.inference_mode():
        for st in range(0, len(items), 32):
            chunk = items[st : st + 32]
            for idx_c, img_cpu in enumerate(pool.map(lambda it: _load_rel(it[1]), chunk)):
                image = img_cpu.to(device=device, non_blocking=True)
                patches, w, counts = sampler(image, num_patches=opts["train_num_patches"], stride_ratio=opts["patch_stride"], random=False)
                feat = model.forward_clip(patches.unsqueeze(0))
                sc = model.forward_pooling(feat, w.unsqueeze(0), counts)
                scores.append(float(sc.item()))
                i = st + idx_c
                if (i + 1) % 1000 == 0 or i + 1 == len(items):
                    print(json.dumps({"mode": "reliqs", "done": i + 1, "total": len(items), "sec": round(time.monotonic() - t0, 1)}), flush=True)
    torch.save({"keys": [k for k, _ in items], "native_scores": torch.tensor(scores, dtype=torch.float32), "meta": {"n_images": len(items), "weight_sha256": sha256_file(ckpt_path), "higher_is_better": True, "elapsed_sec": round(time.monotonic() - t0, 1)}}, out_path)
    print("=== P4B RELIQS DONE ===", flush=True)


def extract_dsr_iqa(items):
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    os.environ["HF_HOME"] = str(T02_DATA / "cache/hf_dsriqa")
    import torch
    from transformers import AutoModel

    out_path = CACHE_DIR / "p4b_dsr_iqa.pt"
    if out_path.exists():
        print("CACHE HIT: p4b_dsr_iqa.pt", flush=True)
        return
    try:
        model = AutoModel.from_pretrained("visualprior/DSR-IQA", trust_remote_code=True).cuda().eval()
        scores, t0, bs = [], time.monotonic(), 16
        with torch.inference_mode():
            for st in range(0, len(items), bs):
                paths = [p for _, p in items[st : st + bs]]
                sc = model.score(paths, batch_size=len(paths))
                if isinstance(sc, (float, int)):
                    scores.append(float(sc))
                else:
                    scores.extend([float(x) for x in sc])
                if (st // bs + 1) % 50 == 0 or st + bs >= len(items):
                    print(json.dumps({"mode": "dsr_iqa", "done": min(st + bs, len(items)), "total": len(items), "sec": round(time.monotonic() - t0, 1)}), flush=True)
        torch.save({
            "keys": [k for k, _ in items],
            "native_scores": torch.tensor(scores, dtype=torch.float32),
            "meta": {
                "repo_id": "visualprior/DSR-IQA",
                "higher_is_better": True,
                "training_disclosure": "Official visualprior/DSR-IQA checkpoint (distilled on general IQA + SRIQA-Bench adaptation, NOT trained on DISRQAD MOS).",
                "n_images": len(items),
                "elapsed_sec": round(time.monotonic() - t0, 1),
            },
        }, out_path)
        print("=== P4B DSR-IQA DONE ===", flush=True)
    except Exception as e:
        print(f"DSR-IQA UNAVAILABLE/ERROR (logged transparently): {e}", flush=True)
        torch.save({"error": str(e)}, out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["clip_ml", "hirqa", "rn50", "qualiclip", "reliqs", "dsr_iqa"])
    args = ap.parse_args()
    items = load_items()
    {"clip_ml": extract_clip_ml, "hirqa": extract_hirqa, "rn50": extract_rn50, "qualiclip": extract_qualiclip, "reliqs": extract_reliqs, "dsr_iqa": extract_dsr_iqa}[args.mode](items)


if __name__ == "__main__":
    main()
