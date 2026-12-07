"""Copy user-owned original configurations into ignored local reference paths."""
import argparse
from pathlib import Path
import shutil

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--source-home", type=Path, required=True)
p.add_argument("--destination", type=Path,
               default=Path(__file__).resolve().parents[1] / "reference/configs")
a = p.parse_args()
if a.destination.resolve().is_relative_to(a.source_home.resolve()):
    p.error("Destination must be separate from the original project")
names = ["Q5_CONTRACT.json", "Q55_CONTRACT.json", "P4_FINAL_CONTRACT_v2.1.json"]
sources = [a.source_home / "configs" / name for name in names]
if not all(src.is_file() for src in sources):
    p.error("The original source-home/configs must contain all three required contracts")
if any((a.destination / name).exists() for name in names):
    p.error("Destination already has a contract; this utility does not overwrite it")
a.destination.mkdir(parents=True, exist_ok=True)
for src in sources:
    shutil.copyfile(src, a.destination / src.name)
print("Copied three local contracts; no data, model, prediction or original record modified.")
