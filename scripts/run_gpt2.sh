#!/usr/bin/env bash
# Full GPT-2 Small run on the laptop CPU (one job at a time; resumable: rerun to continue).
# Start point and anchors are Paper 1's saved checkpoints; see docs/method_design.md section 8.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-/c/Projects/Unlearning-Audit/.venv312/Scripts/python.exe}"
CK=C:/Projects/Unlearning-Audit/checkpoints
ONLY="${ONLY:-}"            # e.g. ONLY=M_cia to run one method first
"$PY" kaggle/cia_pipeline.py --model gpt2 --tag gpt2 --out out \
  --inject-lr 2e-5 --import-injected "$CK/M_injected" --inject-epochs 6 \
  --import-ckpt "M_oracle_s0=$CK/M_oracle_s0,M_k9_s0=$CK/M_k9_s0,M_k11_s0=$CK/M_k11_s0,M_npoP1_s0=$CK/M_npo_s0,M_npoP1_s1=$CK/M_npo_s1" \
  --rmu-max-steps 1500 --relearn-splits 2 \
  ${ONLY:+--only "$ONLY"} --stages "${STAGES:-tokcheck,inject,oracle,unlearn,analysis}" \
  2>&1 | tee -a out/gpt2_run.log
