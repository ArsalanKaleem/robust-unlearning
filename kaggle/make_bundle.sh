#!/usr/bin/env bash
# Build kaggle_bundle.zip: the pipeline, the code it imports, the analysis and the data.
# Run from anywhere; uses the Unlearning-Audit venv's Python (only the stdlib is needed).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-/c/Projects/Unlearning-Audit/.venv312/Scripts/python.exe}"
rm -f kaggle_bundle.zip
"$PY" - <<'EOF'
import pathlib, zipfile
root = pathlib.Path(".")
keep = ["kaggle/cia_pipeline.py", "kaggle/README.md", "docs/method_design.md",
        "scripts/30_revision_analysis.py", "scripts/_common.py", "configs/base.yaml"]
keep += [str(p) for p in root.glob("src/**/*.py")]
keep += [str(p) for p in root.glob("data/processed/syn/*")]
with zipfile.ZipFile("kaggle_bundle.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(set(keep)):
        z.write(f, f.replace("\\", "/"))
print(len(set(keep)), "files")
EOF
ls -la kaggle_bundle.zip
