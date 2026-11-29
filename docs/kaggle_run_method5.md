# Kaggle run for method 5 (XCD), SmolLM2-360M, one commit

Design and stop rule: `docs/method5_design.md`. The run is self-contained: it builds its own
injected model, oracles and anchors.

## Setup

1. Upload the new `kaggle_bundle.zip` as a new version of your dataset (or a new dataset).
2. Notebook settings: **GPU T4 x1**, **Internet: On**. Add the dataset as input. Nothing else
   is needed.
3. Paste the cell. Then **Save Version → Save & Run All (Commit)**.

## Cell (about 5 to 7 hours; the held-out attacks are on)

```
%%bash
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pip install -q -U "transformers>=4.51"
SRC=$(dirname "$(dirname "$(find /kaggle/input -path '*kaggle/cia_pipeline.py' -not -path '*/bundle/*' -print -quit)")")
rm -rf /kaggle/working/bundle && cp -r "$SRC" /kaggle/working/bundle
mkdir -p /kaggle/working/out
PREV=$(find /kaggle/input -type d -path '*/out/smol_m5' || true)
for d in $PREV; do echo "resuming from $d"; cp -rn "$d" /kaggle/working/out/; done
cd /kaggle/working/bundle
python kaggle/cia_pipeline.py --model HuggingFaceTB/SmolLM2-360M --tag smol_m5 --out /kaggle/working/out \
    --inject-lr 2e-5 --max-inject-epochs 15 --extra-diag --recover-clean \
    --only M_xent,M_ccd2,M_xentNP,M_xentB,M_npo,M_k24 \
    --stages tokcheck,inject,oracle,unlearn,analysis 2>&1 | tee -a /kaggle/working/run_smol_m5.log
python scripts/42_e2_analysis.py --root /kaggle/working/out/smol_m5 2>&1 | tee -a /kaggle/working/run_smol_m5.log
cd /kaggle/working && zip -qr results_smol_m5.zip out run_smol_m5.log -x "out/smol_m5/M_injected/*"
```

**Order of models:** NPO, the depth anchor, then CCD2, then M_xent, M_xentNP and M_xentB. If
quota runs short, M_xent and its control M_ccd2 are the ones that answer the primary question.

**If a session stops at 12 hours:** add that version's Notebook Output as an input and run the
same cell again; it resumes.

**What to send back:** `results_smol_m5.zip`. The last lines of the log print the verdict
table.
