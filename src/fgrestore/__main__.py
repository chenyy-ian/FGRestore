import argparse
import json
from pathlib import Path
import sys
import numpy as np


def main():
    p = argparse.ArgumentParser(description="FGRestore T02 v7 companion tools")
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("replay", help="Recompute six primary tests from user-provided predictions")
    r.add_argument("--data-root", type=Path, required=True)
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--expected", type=Path)
    r.add_argument("--sensitivity", action="store_true")
    r.add_argument("--replicates", type=int, default=5000,
                   help="5000 for paper comparison; smaller values are smoke checks only")
    sub.add_parser("demo", help="Synthetic tied-score arithmetic example; no research results")
    args = p.parse_args()
    if args.command == "demo":
        from .statistics import grouped_ap
        y, scores = np.array([1, 0, 1, 0]), np.array([.8, .8, .2, .2])
        print(json.dumps({"scope": "synthetic arithmetic demo, not an experiment",
                          "grouped_ap_percent": grouped_ap(y, scores)}, indent=2))
        return
    if args.replicates < 1:
        p.error("--replicates must be positive")
    if args.expected and args.replicates != 5000:
        p.error("Comparison to the paper requires exactly 5000 replicates")
    if args.output.resolve().is_relative_to(args.data_root.resolve()):
        p.error("Choose an output outside the input archive: original records stay read-only")
    from .replay import run, compare
    result, draws = run(args.data_root, replicates=args.replicates, sensitivity=args.sensitivity,
                        progress=lambda x: print("Completed " + x, file=sys.stderr, flush=True))
    if args.expected:
        result["comparison"] = compare(result, json.loads(args.expected.read_text()))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "replay.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(args.output / "bootstrap_deltas.npz", **draws)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.expected and not result["comparison"]["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
