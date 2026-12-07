"""Deterministic syntax/privacy/package scan; no historical result re-audit."""
import ast
from pathlib import Path
import re

root = Path(__file__).resolve().parents[1]
failures = []
checked = 0
for p in root.rglob("*"):
    if not p.is_file() or any(x in p.parts for x in [".git", "__pycache__", "workspace", "outputs"]):
        continue
    checked += 1
    if p.suffix in {".pt", ".pth", ".npz", ".npy", ".safetensors", ".zip"}:
        failures.append(str(p.relative_to(root)) + ": disallowed artifact")
        continue
    text = p.read_text(encoding="utf-8")
    if p.suffix == ".py":
        ast.parse(text, filename=str(p))
    for pattern in [r"/(?:Users|home|data2)/[a-zA-Z][a-zA-Z0-9_.-]*/", r"gh[pousr]_[A-Za-z0-9]{30,}",
                    r"-----BEGIN (?:OPENSSH|RSA|EC) PRIVATE KEY-----"]:
        if re.search(pattern, text):
            failures.append(str(p.relative_to(root)) + ": private path/credential pattern")
print({"files_checked": checked, "failures": failures})
raise SystemExit(bool(failures))
