"""Frozen visual feature extraction, pixel similarity computation, and latency/VRAM benchmark for Gate Q5.

Modes:
  --mode hirqa   : Native full-resolution HiRQA (1024-dim L2-norm + native score) on Q5_DEV 5,694 images
  --mode clip_ml : Multi-layer CLIP ViT-B/16 [L3,L6,L9,L12] (3072-dim) on Q5_DEV 5,694 images
  --mode pix_sim : Exact pixel-space L1 & SSIM(I_cand, I_LQ) for Q5-D control (CPU, 4 threads)

Strictly reads ONLY Q5_DEV images from ${DATA}/datasets/llbench_q5_dev/.
"""

from fgrestore.paths import location, artifact_path
import argparse
import concurrent.futures
import csv
import datetime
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

T02_HOME = location('home')
T02_DATA = location('data')
IQA_ROOT = location('external')
CLIP_SNAPSHOT = location('clip')

CONTRACT_PATH = T02_HOME / "configs/Q5_CONTRACT.json"
META_DIR = T02_DATA / "datasets/llbench_meta"
IMG_ROOT = T02_DATA / "datasets/llbench_q5_dev"
CACHE_DIR = T02_DATA / "cache/q5"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_q5_dev_items():
    contract = json.loads(CONTRACT_PATH.read_text())
    q5_dev_set = set(contract["trial_partitions"]["Q5_DEV_TRAIN"]) | set(
        contract["trial_partitions"]["Q5_DEV_EVAL"]
    )
    sealed_set = set(contract["trial_partitions"]["SEALED_FINAL_TEST"])
    assert len(q5_dev_set & sealed_set) == 0

    rel_paths = set()
    cand_to_lq = {}
    missing_upstream = set()
    with (META_DIR / "images.csv").open() as f:
        for r in csv.DictReader(f):
            if r["trial_id"] in q5_dev_set:
                lq_p = r["degraded_image_path"]
                rs_p = r["restored_image_path"]
                lq_exists = (IMG_ROOT / lq_p).exists()
                rs_exists = (IMG_ROOT / rs_p).exists()
                if lq_exists:
                    rel_paths.add(lq_p)
                else:
                    missing_upstream.add(lq_p)
                if rs_exists:
                    rel_paths.add(rs_p)
                else:
                    missing_upstream.add(rs_p)
                if lq_exists and rs_exists:
                    cand_to_lq[rs_p] = lq_p

    items = [(p, str((IMG_ROOT / p).resolve())) for p in sorted(rel_paths)]
    print(f"Collected intact Q5_DEV images={len(items)}, intact cand->lq pairs={len(cand_to_lq)}, upstream-404 skipped={len(missing_upstream)}", flush=True)
    return items, cand_to_lq, contract


def extract_hirqa(items, contract):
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
    n_params = sum(p.numel() for p in model.parameters())

    tf = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize([0.481, 0.458, 0.408], [0.290, 0.295, 0.300])]
    )

    def infer_one(path):
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            x = tf(rgb).unsqueeze(0).cuda()
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
            fb = model.backbone(x)
            pooled = model.global_pool_quality(fb).flatten(1)
            q = torch.sigmoid(model.fc(pooled).squeeze(-1))
        feat = F.normalize(pooled.float(), dim=-1).squeeze(0).cpu()
        qv = float(q.item())
        del x, fb, pooled, q
        if w * h > 4_000_000:
            torch.cuda.empty_cache()
        return feat, qv, (w, h)

    # Latency & VRAM benchmark on representative 1024x1024 input
    torch.cuda.reset_peak_memory_stats()
    dummy = torch.randn(1, 3, 1024, 1024, device="cuda")
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
        for _ in range(5):
            fb = model.backbone(dummy)
            _ = model.global_pool_quality(fb).flatten(1)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t_b0 = time.monotonic()
    n_bench = 30
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
        for _ in range(n_bench):
            fb = model.backbone(dummy)
            _ = model.global_pool_quality(fb).flatten(1)
    torch.cuda.synchronize()
    ms_per_img_1024 = (time.monotonic() - t_b0) * 1000.0 / n_bench
    peak_vram_1024_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    del dummy
    torch.cuda.empty_cache()

    feats = []
    scores = []
    max_mp = 0.0
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for i, (key, path) in enumerate(items):
        f, q, (w, h) = infer_one(path)
        feats.append(f)
        scores.append(q)
        max_mp = max(max_mp, (w * h) / 1e6)
        if (i + 1) % 500 == 0 or i + 1 == len(items):
            print(
                json.dumps(
                    {
                        "mode": "hirqa",
                        "done": i + 1,
                        "total": len(items),
                        "elapsed_sec": round(time.monotonic() - t0, 1),
                        "peak_vram_MB": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
                    }
                ),
                flush=True,
            )

    # Repeat parity check on first 3 images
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
        "contract_sha256": contract["contract_sha256_excluding_self"],
        "arch": "HiRQA (ResNet-50 + AttentionPool2d, native full resolution)",
        "backbone_params": n_params,
        "feature_dim": int(feats_t.shape[1]),
        "n_images": len(items),
        "max_image_megapixels": round(max_mp, 3),
        "repeat_max_abs_first3": float(max(rep_diffs)),
        "weight_sha256": sha256_file(ckpt_path),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "benchmark_1024x1024": {
            "ms_per_single_image": round(ms_per_img_1024, 3),
            "ms_per_pair_NR_2imgs": round(2.0 * ms_per_img_1024, 3),
            "ms_per_pair_LQ_cold_3imgs": round(3.0 * ms_per_img_1024, 3),
            "ms_per_pair_LQ_amortized_12cands_66pairs": round((13.0 / 66.0) * ms_per_img_1024, 3),
            "peak_vram_MB": round(peak_vram_1024_mb, 1),
        },
        "extraction_peak_vram_MB": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
    }
    out_path = CACHE_DIR / "q5_hirqa.pt"
    torch.save({"keys": [k for k, _ in items], "feats": feats_t, "native_scores": scores_t, "meta": meta}, out_path)
    print("=== HIRQA EXTRACTED ===", json.dumps(meta, indent=2), flush=True)


def extract_clip_ml(items, contract):
    import cv2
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
    n_params = sum(p.numel() for p in model.parameters())

    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)

    def load_tensor(path):
        bgr = cv2.imread(path)
        if bgr is None:
            raise FileNotFoundError(path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        crop = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_LINEAR)[16:240, 16:240]
        return (torch.from_numpy(crop).permute(2, 0, 1).float() / 255.0 - mean) / std

    # Latency & VRAM benchmark on single 224x224 image
    torch.cuda.reset_peak_memory_stats()
    dummy = torch.randn(1, 3, 224, 224, device="cuda")
    with torch.inference_mode():
        for _ in range(5):
            _ = model(dummy, output_hidden_states=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t_b0 = time.monotonic()
    n_bench = 50
    with torch.inference_mode():
        for _ in range(n_bench):
            _ = model(dummy, output_hidden_states=True)
    torch.cuda.synchronize()
    ms_per_img = (time.monotonic() - t_b0) * 1000.0 / n_bench
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    del dummy
    torch.cuda.empty_cache()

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
            if (st // bs + 1) % 20 == 0 or st + bs >= len(items):
                print(
                    json.dumps(
                        {
                            "mode": "clip_ml",
                            "done": min(st + bs, len(items)),
                            "total": len(items),
                            "elapsed_sec": round(time.monotonic() - t0, 1),
                        }
                    ),
                    flush=True,
                )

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
        repeat_max_abs = float((f3 - feats_t[:3]).abs().max().item())

    assert torch.isfinite(feats_t).all()
    meta = {
        "mode": "clip_ml",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "contract_sha256": contract["contract_sha256_excluding_self"],
        "arch": "OpenAI CLIP ViT-B/16 layers [3,6,9,12] (256->224 center crop)",
        "backbone_params": n_params,
        "feature_dim": int(feats_t.shape[1]),
        "n_images": len(items),
        "repeat_max_abs_first3": repeat_max_abs,
        "weight_sha256": sha256_file(CLIP_SNAPSHOT / "model.safetensors"),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "benchmark_224x224": {
            "ms_per_single_image": round(ms_per_img, 3),
            "ms_per_pair_NR_2imgs": round(2.0 * ms_per_img, 3),
            "ms_per_pair_LQ_cold_3imgs": round(3.0 * ms_per_img, 3),
            "peak_vram_MB": round(peak_vram_mb, 1),
        },
    }
    out_path = CACHE_DIR / "q5_clip_ml.pt"
    torch.save({"keys": [k for k, _ in items], "feats": feats_t, "native_scores": None, "meta": meta}, out_path)
    print("=== CLIP_ML EXTRACTED ===", json.dumps(meta, indent=2), flush=True)


def extract_pix_sim(cand_to_lq, contract):
    import cv2
    import numpy as np
    import torch

    cv2.setNumThreads(1)
    cands = sorted(cand_to_lq.keys())

    # Group by LQ to avoid reloading LQ 12x
    lq_groups = {}
    for c in cands:
        lq_groups.setdefault(cand_to_lq[c], []).append(c)

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    def process_group(args):
        lq_rel, cand_list = args
        lq_bgr = cv2.imread(str(IMG_ROOT / lq_rel))
        if lq_bgr is None:
            raise FileNotFoundError(lq_rel)
        lq_rgb = cv2.cvtColor(lq_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        lh, lw = lq_rgb.shape[:2]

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
                    resized_cache[(ch, cw)] = np.clip(
                        cv2.resize(lq_rgb, (cw, ch), interpolation=cv2.INTER_CUBIC), 0.0, 1.0
                    )
                ref_rgb = resized_cache[(ch, cw)]

            l1 = float(np.mean(np.abs(c_rgb - ref_rgb)))
            # Grayscale Wang-SSIM (11x11 Gaussian sigma=1.5)
            g1 = 0.299 * c_rgb[:, :, 0] + 0.587 * c_rgb[:, :, 1] + 0.114 * c_rgb[:, :, 2]
            g2 = 0.299 * ref_rgb[:, :, 0] + 0.587 * ref_rgb[:, :, 1] + 0.114 * ref_rgb[:, :, 2]
            mu1 = cv2.GaussianBlur(g1, (11, 11), 1.5)
            mu2 = cv2.GaussianBlur(g2, (11, 11), 1.5)
            mu1_sq = mu1 * mu1
            mu2_sq = mu2 * mu2
            mu1_mu2 = mu1 * mu2
            sig1_sq = cv2.GaussianBlur(g1 * g1, (11, 11), 1.5) - mu1_sq
            sig2_sq = cv2.GaussianBlur(g2 * g2, (11, 11), 1.5) - mu2_sq
            sig12 = cv2.GaussianBlur(g1 * g2, (11, 11), 1.5) - mu1_mu2
            ssim_map = ((2.0 * mu1_mu2 + C1) * (2.0 * sig12 + C2)) / (
                (mu1_sq + mu2_sq + C1) * (sig1_sq + sig2_sq + C2) + 1e-12
            )
            ssim = float(np.mean(ssim_map))
            out[c_rel] = [l1, ssim, same_size]
        return out

    t0 = time.monotonic()
    results = {}
    items = list(lq_groups.items())
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for i, res in enumerate(ex.map(process_group, items)):
            results.update(res)
            if (i + 1) % 100 == 0 or i + 1 == len(items):
                print(
                    json.dumps(
                        {
                            "mode": "pix_sim",
                            "trials_done": i + 1,
                            "total_trials": len(items),
                            "elapsed_sec": round(time.monotonic() - t0, 1),
                        }
                    ),
                    flush=True,
                )

    vals = torch.tensor([results[c] for c in cands], dtype=torch.float32)
    assert torch.isfinite(vals).all()
    n_same = int((vals[:, 2] == 1.0).sum().item())
    meta = {
        "mode": "pix_sim",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "contract_sha256": contract["contract_sha256_excluding_self"],
        "n_restored_images": len(cands),
        "n_exact_size_match_with_lq": n_same,
        "n_resized_lq_to_match_cand": len(cands) - n_same,
        "mean_l1": round(float(vals[:, 0].mean().item()), 5),
        "mean_ssim": round(float(vals[:, 1].mean().item()), 5),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    out_path = CACHE_DIR / "q5_pix_sim.pt"
    torch.save({"keys": cands, "vals": vals, "meta": meta}, out_path)
    print("=== PIX_SIM EXTRACTED ===", json.dumps(meta, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["hirqa", "clip_ml", "pix_sim"])
    args = ap.parse_args()
    items, cand_to_lq, contract = collect_q5_dev_items()
    if args.mode == "hirqa":
        extract_hirqa(items, contract)
    elif args.mode == "clip_ml":
        extract_clip_ml(items, contract)
    elif args.mode == "pix_sim":
        extract_pix_sim(cand_to_lq, contract)


if __name__ == "__main__":
    main()
