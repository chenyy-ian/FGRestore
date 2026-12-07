"""Extract frozen native-resolution QualiCLIP (1024-dim + native score) on the 5,616 intact Q5_DEV images.

Strictly uses local cached weights (${EXTERNAL}/checkpoints/hub/pyiqa/QualiCLIP.pth).
Zero downloads, zero access to SEALED_FINAL_TEST or DISRQAD.
"""

from fgrestore.paths import location, artifact_path
import csv
import datetime
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from PIL import Image

sys.dont_write_bytecode = True
for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[key] = "4"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

IQA_ROOT = location('external')
os.environ["TORCH_HOME"] = str(IQA_ROOT / "checkpoints")
os.environ["HF_HOME"] = str(IQA_ROOT / "hf_cache")

T02_HOME = location('home')
T02_DATA = location('data')
Q5_CONTRACT_PATH = T02_HOME / "configs/Q5_CONTRACT.json"
META_DIR = T02_DATA / "datasets/llbench_meta"
IMG_ROOT = T02_DATA / "datasets/llbench_q5_dev"
CACHE_DIR = T02_DATA / "cache/p3"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    import pyiqa
    import torch
    import torch.nn.functional as F

    out_path = CACHE_DIR / "q5_qualiclip.pt"
    if out_path.exists():
        obj = torch.load(out_path, map_location="cpu", weights_only=False)
        if obj.get("meta", {}).get("n_images") == 5616:
            print("CACHE HIT: q5_qualiclip.pt already extracted (5616 imgs)", flush=True)
            return

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    q5_c = json.loads(Q5_CONTRACT_PATH.read_text())
    q5_dev_set = set(q5_c["trial_partitions"]["Q5_DEV_TRAIN"]) | set(q5_c["trial_partitions"]["Q5_DEV_EVAL"])
    rel_paths = set()
    with (META_DIR / "images.csv").open() as f:
        for r in csv.DictReader(f):
            if r["trial_id"] in q5_dev_set:
                for p in (r["degraded_image_path"], r["restored_image_path"]):
                    if (IMG_ROOT / p).exists():
                        rel_paths.add(p)
    items = [(p, str((IMG_ROOT / p).resolve())) for p in sorted(rel_paths)]
    assert len(items) == 5616, f"Expected 5616 intact Q5_DEV images, got {len(items)}"

    metric = pyiqa.create_metric("qualiclip", device="cuda", as_loss=False).eval()
    net = metric.net.clip_model[0]
    n_params = sum(p.numel() for p in metric.net.parameters())

    captured = {}

    def visual_hook(module, args, output):
        captured["feat"] = output.detach().float()

    handle = net.visual.register_forward_hook(visual_hook)

    # Latency & VRAM benchmark on representative 1024x1024 tensor
    dummy = torch.randn(1, 3, 1024, 1024, device="cuda").clamp(0, 1)
    with torch.inference_mode():
        for _ in range(5):
            _ = metric(dummy)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t_b0 = time.monotonic()
    n_bench = 30
    with torch.inference_mode():
        for _ in range(n_bench):
            _ = metric(dummy)
    torch.cuda.synchronize()
    ms_per_img_1024 = (time.monotonic() - t_b0) * 1000.0 / n_bench
    peak_vram_1024_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    del dummy
    torch.cuda.empty_cache()

    feats = []
    scores = []
    max_mp = 0.0
    fp16_fallbacks = 0
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode():
        for i, (key, path) in enumerate(items):
            with Image.open(path) as im:
                w, h = im.size
            max_mp = max(max_mp, (w * h) / 1e6)
            captured.clear()
            try:
                if w * h > 12_000_000:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        q = float(metric(path).item())
                    fp16_fallbacks += 1
                else:
                    q = float(metric(path).item())
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                captured.clear()
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    q = float(metric(path).item())
                fp16_fallbacks += 1
            f = F.normalize(captured["feat"], dim=-1).squeeze(0).cpu()
            feats.append(f)
            scores.append(q)
            if w * h > 4_000_000:
                torch.cuda.empty_cache()
            if (i + 1) % 500 == 0 or i + 1 == len(items):
                print(
                    json.dumps(
                        {
                            "mode": "qualiclip",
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
            captured.clear()
            q2 = float(metric(items[i][1]).item())
            f2 = F.normalize(captured["feat"], dim=-1).squeeze(0).cpu()
            rep_diffs.append(float((f2 - feats[i]).abs().max().item()) + abs(q2 - scores[i]))

    handle.remove()
    feats_t = torch.stack(feats, dim=0)
    scores_t = torch.tensor(scores, dtype=torch.float32)
    assert torch.isfinite(feats_t).all() and torch.isfinite(scores_t).all()

    meta = {
        "mode": "qualiclip",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "arch": "QualiCLIP (CLIP ModifiedResNet-50, pyiqa native full resolution)",
        "backbone_params": n_params,
        "feature_dim": int(feats_t.shape[1]),
        "n_images": len(items),
        "max_image_megapixels": round(max_mp, 3),
        "fp16_highres_count": fp16_fallbacks,
        "repeat_max_abs_first3": float(max(rep_diffs)),
        "weight_sha256": sha256_file(IQA_ROOT / "checkpoints/hub/pyiqa/QualiCLIP.pth"),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "benchmark_1024x1024": {
            "ms_per_single_image": round(ms_per_img_1024, 3),
            "ms_per_pair_NR_2imgs": round(2.0 * ms_per_img_1024, 3),
            "ms_per_pair_LQ_cold_3imgs": round(3.0 * ms_per_img_1024, 3),
            "peak_vram_MB": round(peak_vram_1024_mb, 1),
        },
        "extraction_peak_vram_MB": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
    }
    torch.save({"keys": [k for k, _ in items], "feats": feats_t, "native_scores": scores_t, "meta": meta}, out_path)
    print("=== QUALICLIP EXTRACTED ===", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
