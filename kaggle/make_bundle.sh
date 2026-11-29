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
        "docs/method_ccd_design.md", "docs/method3_design.md", "docs/exp_depth_dose_response.md",
        "scripts/40_method3_criteria.py", "scripts/41_e1_analysis.py",
        "scripts/42_e2_analysis.py", "docs/exp_e2_last_round.md", "scripts/43_syntax_recovery.py",
        "docs/kaggle_runs_method4.md", "docs/method4_design.md", "docs/method5_design.md",
        "docs/kaggle_run_method5.md",
        "scripts/30_revision_analysis.py", "scripts/_common.py", "configs/base.yaml"]
keep += [str(p) for p in root.glob("src/**/*.py")]
keep += [str(p) for p in root.glob("data/processed/syn/*")]
with zipfile.ZipFile("kaggle_bundle.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(set(keep)):
        z.write(f, f.replace("\\", "/"))
print(len(set(keep)), "files")
EOF
ls -la kaggle_bundle.zip
