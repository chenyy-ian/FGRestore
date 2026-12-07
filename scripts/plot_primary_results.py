"""Plot retained aggregate results, not freshly estimated experiment statistics."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=Path("protocols/primary_results.json"))
    p.add_argument("--output", type=Path, default=Path("outputs/primary_effects.pdf"))
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = json.loads(args.input.read_text())["primary"]
    fig, ax = plt.subplots(figsize=(7.2, 3.4), constrained_layout=True)
    for i, row in enumerate(rows):
        value = row["delta_pp"]; lo, hi = row["ci95"]
        ax.errorbar(value, i, xerr=[[value - lo], [hi - value]], fmt="o", capsize=3,
                    color="#2166ac" if value > 0 else "#b2182b")
    ax.set_yticks(range(len(rows)), [r["id"] for r in rows])
    ax.axvline(0, color="0.6", linewidth=.8)
    ax.set_xlabel("Predefined contrast (percentage points; paired content-cluster 95% CI)")
    ax.set_title("Retained v7 endpoints: positive and deterioration hypotheses")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    plt.close(fig)


if __name__ == "__main__":
    main()
