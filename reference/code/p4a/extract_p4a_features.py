"""Frozen visual feature & pixel/degradation stat extraction for P4-A LL-Bench Sealed Confirmation.

Modes:
  --mode clip_ml   : OpenAI CLIP ViT-B/16 [L3,L6,L9,L12] (3072d, 256->224 center crop, f01 venv)
  --mode hirqa     : Native full-res HiRQA (1024d + native score, x03 venv)
  --mode qualiclip : Native full-res QualiCLIP (1024d + native score, >12MP fp16 fallback, q01 venv)
  --mode pix_deg   : Exact pixel-space L1 & SSIM(I_cand, I_LQ) + 5-dim I_LQ degradation stats (CPU, x03 venv)

Reads ONLY post-pHash-clean P4-A sealed images from ${DATA}/datasets/llbench_p4a_sealed/.
Exact preprocessing parity with Q5 / Q5.5 / P3.
"""

from fgrestore.paths import location, artifact_path
import argparse
import concurrent.futures
import csv
import datetime
import hashlib
import json
import math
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

T02_HOME = location('home')
T02_DATA = location('data')
IQA_ROOT = location('external')
CLIP_SNAPSHOT = location('clip')

META_DIR = T02_DATA / "datasets/llbench_meta"
IMG_ROOT = T02_DATA / "datasets/llbench_p4a_sealed"
RUN_DIR = T02_DATA / "runs/p4a"
CACHE_DIR = T02_DATA / "cache/p4a"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_p4a_items():
    hyg = json.loads((RUN_DIR / "P4A_PHASH_HYGIENE.json").read_text())
    clean_set = set(hyg["clean_sealed_trial_ids"])

    rel_paths = set()
    cand_to_lq = {}
    trial_lq = {}
    with (META_DIR / "images.csv").open() as f:
        for r in csv.DictReader(f):
            tid = r["trial_id"]
            if tid not in clean_set:
                continue
            lq_p, rs_p = r["degraded_image_path"], r["restored_image_path"]
            lq_ok = (IMG_ROOT / lq_p).exists()
            rs_ok = (IMG_ROOT / rs_p).exists()
            if lq_ok:
                rel_paths.add(lq_p)
                trial_lq[tid] = lq_p
            if rs_ok:
                rel_paths.add(rs_p)
            if lq_ok and rs_ok:
                cand_to_lq[rs_p] = lq_p

    items = [(p, str((IMG_ROOT / p).resolve())) for p in sorted(rel_paths)]
    print(f"P4-A clean trials={len(clean_set)}, intact images={len(items)}, intact cand->lq={len(cand_to_lq)}", flush=True)
    return items, cand_to_lq, trial_lq


def extract_clip_ml(items):
    import cv2
    import torch
    import torch.nn.functional as F
    from transformers import CLIPVisionConfig, CLIPVisionModel

    out_path = CACHE_DIR / "p4a_clip_ml.pt"
    if out_path.exists():
        obj = torch.load(out_path, map_location="cpu", weights_only=False)
        if obj.get("meta", {}).get("n_images") == len(items):
            print(f"CACHE HIT: p4a_clip_ml.pt ({len(items)} imgs)", flush=True)
            return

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
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool, torch.inference_mode():
        for st in range(0, len(items), bs):
            batch = items[st : st + bs]
            xs = list(pool.map(lambda it: load_tensor(it[1]), batch))
            x = torch.stack(xs).cuda()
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
            if (st // bs + 1) % 20 == 0 or st + bs >= len(items):
                print(json.dumps({"mode": "clip_ml", "done": min(st + bs, len(items)), "total": len(items), "elapsed_sec": round(time.monotonic() - t0, 1)}), flush=True)

    feats_t = torch.cat(feats, dim=0)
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
        rep = float((f3 - feats_t[:3]).abs().max().item())

    assert torch.isfinite(feats_t).all()
    meta = {
        "mode": "clip_ml",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "n_images": len(items),
        "feature_dim": int(feats_t.shape[1]),
        "repeat_max_abs_first3": rep,
        "weight_sha256": sha256_file(CLIP_SNAPSHOT / "model.safetensors"),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    torch.save({"keys": [k for k, _ in items], "feats": feats_t, "native_scores": None, "meta": meta}, out_path)
    print("=== P4A CLIP_ML EXTRACTED ===", json.dumps(meta), flush=True)


def extract_hirqa(items):
    os.environ["TORCH_HOME"] = str(IQA_ROOT / "x03_assets/torch_cache")
    sys.path.insert(0, str(IQA_ROOT / "sources"))
    from hirqa.HiRQA import HiRQA
    from PIL import Image
    import torch
    import torch.nn.functional as F
    from torchvision import transforms

    out_path = CACHE_DIR / "p4a_hirqa.pt"
    if out_path.exists():
        obj = torch.load(out_path, map_location="cpu", weights_only=False)
        if obj.get("meta", {}).get("n_images") == len(items):
            print(f"CACHE HIT: p4a_hirqa.pt ({len(items)} imgs)", flush=True)
            return

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    ckpt_path = IQA_ROOT / "checkpoints/external/hirqa/HiRQA.pth"
    model = HiRQA(model="HiRQA").cuda()
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state_dict"], strict=True)
    del state
    model.eval().requires_grad_(False)

    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.481, 0.458, 0.408], [0.290, 0.295, 0.300])])

    def load_hirqa_cpu(path):
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            return tf(rgb).unsqueeze(0), (w, h)

    def infer_one(path):
        x_cpu, (w, h) = load_hirqa_cpu(path)
        x = x_cpu.cuda(non_blocking=True)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
            fb = model.backbone(x)
            pooled = model.global_pool_quality(fb).flatten(1)
            q = torch.sigmoid(model.fc(pooled).squeeze(-1))
        feat = F.normalize(pooled.float(), dim=-1).squeeze(0).cpu()
        qv = float(q.item())
        del x, x_cpu, fb, pooled, q
        if w * h > 4_000_000:
            torch.cuda.empty_cache()
        return feat, qv, (w, h)

    feats, scores = [], []
    max_mp = 0.0
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        win = 32
        for st in range(0, len(items), win):
            chunk = items[st : st + win]
            loaded = list(pool.map(lambda it: load_hirqa_cpu(it[1]), chunk))
            for idx_c, (x_cpu, (w, h)) in enumerate(loaded):
                x = x_cpu.cuda(non_blocking=True)
                with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
                    fb = model.backbone(x)
                    pooled = model.global_pool_quality(fb).flatten(1)
                    q = torch.sigmoid(model.fc(pooled).squeeze(-1))
                feats.append(F.normalize(pooled.float(), dim=-1).squeeze(0).cpu())
                scores.append(float(q.item()))
                max_mp = max(max_mp, (w * h) / 1e6)
                del x, fb, pooled, q
                if w * h > 4_000_000:
                    torch.cuda.empty_cache()
                i = st + idx_c
                if (i + 1) % 1000 == 0 or i + 1 == len(items):
                    print(json.dumps({"mode": "hirqa", "done": i + 1, "total": len(items), "elapsed_sec": round(time.monotonic() - t0, 1), "peak_vram_MB": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)}), flush=True)

    rep_diffs = []
    for i in range(3):
        f2, q2, _ = infer_one(items[i][1])
        rep_diffs.append(float((f2 - feats[i]).abs().max().item()) + abs(q2 - scores[i]))

    feats_t = torch.stack(feats, dim=0)
    scores_t = torch.tensor(scores, dtype=torch.float32)
    assert torch.isfinite(feats_t).all() and torch.isfinite(scores_t).all()
    meta = {
        "mode": "hirqa",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "n_images": len(items),
        "feature_dim": int(feats_t.shape[1]),
        "max_image_megapixels": round(max_mp, 3),
        "repeat_max_abs_first3": float(max(rep_diffs)),
        "weight_sha256": sha256_file(ckpt_path),
        "peak_vram_MB": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    torch.save({"keys": [k for k, _ in items], "feats": feats_t, "native_scores": scores_t, "meta": meta}, out_path)
    print("=== P4A HIRQA EXTRACTED ===", json.dumps(meta), flush=True)


def extract_qualiclip(items):
    os.environ["TORCH_HOME"] = str(IQA_ROOT / "checkpoints")
    os.environ["HF_HOME"] = str(IQA_ROOT / "hf_cache")
    import pyiqa
    import torch
    import torch.nn.functional as F
    from PIL import Image

    out_path = CACHE_DIR / "p4a_qualiclip.pt"
    if out_path.exists():
        obj = torch.load(out_path, map_location="cpu", weights_only=False)
        if obj.get("meta", {}).get("n_images") == len(items):
            print(f"CACHE HIT: p4a_qualiclip.pt ({len(items)} imgs)", flush=True)
            return

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    metric = pyiqa.create_metric("qualiclip", device="cuda", as_loss=False).eval()
    net = metric.net.clip_model[0]
    captured = {}

    def visual_hook(module, args, output):
        captured["feat"] = output.detach().float()

    handle = net.visual.register_forward_hook(visual_hook)

    feats, scores = [], []
    max_mp = 0.0
    fp16_fb = 0
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()

    from torchvision.transforms.functional import to_tensor

    def load_quali_cpu(path):
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            return to_tensor(rgb).unsqueeze(0), (w, h)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool, torch.inference_mode():
        win = 32
        for st in range(0, len(items), win):
            chunk = items[st : st + win]
            loaded = list(pool.map(lambda it: load_quali_cpu(it[1]), chunk))
            for idx_c, (x_cpu, (w, h)) in enumerate(loaded):
                max_mp = max(max_mp, (w * h) / 1e6)
                x = x_cpu.cuda(non_blocking=True)
                captured.clear()
                try:
                    if w * h > 12_000_000:
                        with torch.autocast(device_type="cuda", dtype=torch.float16):
                            q = float(metric(x).item())
                        fp16_fb += 1
                    else:
                        q = float(metric(x).item())
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    captured.clear()
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        q = float(metric(x).item())
                    fp16_fb += 1
                f = F.normalize(captured["feat"], dim=-1).squeeze(0).cpu()
                feats.append(f)
                scores.append(q)
                del x
                if w * h > 4_000_000:
                    torch.cuda.empty_cache()
                i = st + idx_c
                if (i + 1) % 1000 == 0 or i + 1 == len(items):
                    print(json.dumps({"mode": "qualiclip", "done": i + 1, "total": len(items), "elapsed_sec": round(time.monotonic() - t0, 1), "peak_vram_MB": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)}), flush=True)

        rep_diffs = []
        for i in range(3):
            captured.clear()
            x_c, _ = load_quali_cpu(items[i][1])
            q2 = float(metric(x_c.cuda()).item())
            f2 = F.normalize(captured["feat"], dim=-1).squeeze(0).cpu()
            rep_diffs.append(float((f2 - feats[i]).abs().max().item()) + abs(q2 - scores[i]))

    handle.remove()
    feats_t = torch.stack(feats, dim=0)
    scores_t = torch.tensor(scores, dtype=torch.float32)
    assert torch.isfinite(feats_t).all() and torch.isfinite(scores_t).all()
    meta = {
        "mode": "qualiclip",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "n_images": len(items),
        "feature_dim": int(feats_t.shape[1]),
        "max_image_megapixels": round(max_mp, 3),
        "fp16_highres_count": fp16_fb,
        "repeat_max_abs_first3": float(max(rep_diffs)),
        "weight_sha256": sha256_file(IQA_ROOT / "checkpoints/hub/pyiqa/QualiCLIP.pth"),
        "peak_vram_MB": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    torch.save({"keys": [k for k, _ in items], "feats": feats_t, "native_scores": scores_t, "meta": meta}, out_path)
    print("=== P4A QUALICLIP EXTRACTED ===", json.dumps(meta), flush=True)


def extract_pix_and_deg(cand_to_lq, trial_lq):
    import cv2
    import numpy as np
    import torch

    cv2.setNumThreads(1)
    cands = sorted(cand_to_lq.keys())
    lq_groups = {}
    for c in cands:
        lq_groups.setdefault(cand_to_lq[c], []).append(c)

    # Reverse map lq_rel -> list of trial_ids
    lq_to_tids = {}
    for tid, lq_rel in trial_lq.items():
        lq_to_tids.setdefault(lq_rel, []).append(tid)

    C1, C2 = 0.01 ** 2, 0.03 ** 2

    def process_group(args):
        lq_rel, cand_list = args
        lq_bgr = cv2.imread(str(IMG_ROOT / lq_rel))
        if lq_bgr is None:
            raise FileNotFoundError(lq_rel)
        lh, lw = lq_bgr.shape[:2]
        # 5-dim deg stats (exact Q5.5 formula)
        gray = cv2.cvtColor(lq_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        scale = min(1.0, 1024.0 / max(lh, lw))
        g_s = cv2.resize(gray, (max(16, int(lw * scale)), max(16, int(lh * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
        lap_var = float(cv2.Laplacian(g_s, cv2.CV_32F).var())
        deg_vec = [
            math.log(max(lw * lh, 1) / 1e6),
            math.log(max(lw, 1) / max(lh, 1)),
            float(gray.mean()),
            float(gray.std()),
            math.log(lap_var + 1e-6),
        ]

        lq_rgb = cv2.cvtColor(lq_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        out = {}
        resized_cache = {}
        for c_rel in cand_list:
            c_bgr = cv2.imread(str(IMG_ROOT / c_rel))
            if c_bgr is None:
                raise FileNotFoundError(c_rel)
            c_rgb = cv2.cvtColor(c_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            ch, cw = c_rgb.shape[:2]
            same_size = 1.0 if (ch == lh and cw == lw) else 0.0
            if (ch, cw) == (lh, lw):
                ref_rgb = lq_rgb
            else:
                if (ch, cw) not in resized_cache:
                    resized_cache[(ch, cw)] = np.clip(cv2.resize(lq_rgb, (cw, ch), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)
                ref_rgb = resized_cache[(ch, cw)]
            l1 = float(np.mean(np.abs(c_rgb - ref_rgb)))
            g1 = 0.299 * c_rgb[:, :, 0] + 0.587 * c_rgb[:, :, 1] + 0.114 * c_rgb[:, :, 2]
            g2 = 0.299 * ref_rgb[:, :, 0] + 0.587 * ref_rgb[:, :, 1] + 0.114 * ref_rgb[:, :, 2]
            mu1 = cv2.GaussianBlur(g1, (11, 11), 1.5)
            mu2 = cv2.GaussianBlur(g2, (11, 11), 1.5)
            sig1_sq = cv2.GaussianBlur(g1 * g1, (11, 11), 1.5) - mu1 * mu1
            sig2_sq = cv2.GaussianBlur(g2 * g2, (11, 11), 1.5) - mu2 * mu2
            sig12 = cv2.GaussianBlur(g1 * g2, (11, 11), 1.5) - mu1 * mu2
            ssim = float(np.mean(((2.0 * mu1 * mu2 + C1) * (2.0 * sig12 + C2)) / ((mu1 * mu1 + mu2 * mu2 + C1) * (sig1_sq + sig2_sq + C2) + 1e-12)))
            out[c_rel] = [l1, ssim, same_size]
        return lq_rel, deg_vec, out

    t0 = time.monotonic()
    pix_res, deg_res = {}, {}
    g_items = list(lq_groups.items())
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for i, (lq_rel, deg_vec, out) in enumerate(ex.map(process_group, g_items)):
            pix_res.update(out)
            for tid in lq_to_tids.get(lq_rel, []):
                deg_res[tid] = deg_vec
            if (i + 1) % 250 == 0 or i + 1 == len(g_items):
                print(json.dumps({"mode": "pix_deg", "trials_done": i + 1, "total_trials": len(g_items), "elapsed_sec": round(time.monotonic() - t0, 1)}), flush=True)

    vals = torch.tensor([pix_res[c] for c in cands], dtype=torch.float32)
    assert torch.isfinite(vals).all()
    torch.save({"keys": cands, "vals": vals, "meta": {"n_cands": len(cands), "elapsed_seconds": round(time.monotonic() - t0, 2)}}, CACHE_DIR / "p4a_pix_sim.pt")
    torch.save({"stats": deg_res, "elapsed_sec": round(time.monotonic() - t0, 2)}, CACHE_DIR / "p4a_lq_deg_stats.pt")
    print(f"=== P4A PIX_SIM ({len(cands)}) & DEG_STATS ({len(deg_res)}) EXTRACTED in {time.monotonic()-t0:.1f}s ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["clip_ml", "hirqa", "qualiclip", "pix_deg"])
    args = ap.parse_args()
    items, cand_to_lq, trial_lq = collect_p4a_items()
    if args.mode == "clip_ml":
        extract_clip_ml(items)
    elif args.mode == "hirqa":
        extract_hirqa(items)
    elif args.mode == "qualiclip":
        extract_qualiclip(items)
    elif args.mode == "pix_deg":
        extract_pix_and_deg(cand_to_lq, trial_lq)


if __name__ == "__main__":
    main()
