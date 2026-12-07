"""Explicit-input cached-feature fitting utility; not the full frozen study protocol."""
import argparse
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="NPZ: pair x_ab/x_ba/y, or probe xv/y; optional ex_ab/ex_ba or ex")
    p.add_argument("--head", choices=["pair", "probe"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261130)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.output.exists():
        p.error("Output already exists; refusing to overwrite a checkpoint")
    import torch
    from fgrestore.models import train_pair, train_probe
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    device = torch.device(a.device)
    with np.load(a.input, allow_pickle=False) as z:
        def tensor(k, required=True):
            if k not in z:
                if required:
                    raise ValueError("Missing array: " + k)
                return None
            return torch.as_tensor(z[k], dtype=torch.float32)
        y = tensor("y")
        if not torch.isin(y, torch.tensor([0., 1.])).all():
            p.error("Binary labels are required")
        if a.head == "pair":
            xv = tensor("x_ab"); ex = tensor("ex_ab", False)
            model = train_pair(xv, ex, tensor("x_ba"), tensor("ex_ba", False), y, a.seed, device)
        else:
            xv = tensor("xv"); ex = tensor("ex", False)
            model = train_probe(xv, ex, y, a.seed, device)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.cpu().state_dict(), "d_vis": xv.shape[1],
                "d_extra": 0 if ex is None else ex.shape[1], "seed": a.seed,
                "head": a.head, "scope": "user-supplied cached-feature fit, not original study qualification"}, a.output)


if __name__ == "__main__":
    main()
