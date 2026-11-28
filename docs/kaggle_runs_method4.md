# Kaggle runs for method 4 (CCD2-B), on one account

Order: Run 1 (15 minutes), then Run 2 (3 to 5 hours), then Run 3 (6 to 9 hours). That is about
10 to 15 GPU hours in total, within one week's quota. The sections below follow the run order.

Design: `docs/method4_design.md`. Everything is in `kaggle_bundle.zip`. Each run builds its own
models from scratch, so it needs no other input.

## Setup (once per account)

1. Datasets → New Dataset → upload `kaggle_bundle.zip`, private, any name. Kaggle unzips it.
2. Create a Notebook. Under Settings choose **Accelerator: GPU T4 x1** and **Internet: On**.
   Do not use the P100.
3. Add Input → Datasets → Your Datasets → pick the dataset.
4. Paste one cell below. Then **Save Version → Save & Run All (Commit)**. You can close the
   browser; it keeps running.

## Run 1: Qwen GPU check (about 15 minutes, its own commit)

```
%%bash
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pip install -q -U "transformers>=4.51"
SRC=$(dirname "$(dirname "$(find /kaggle/input -path '*kaggle/cia_pipeline.py' -not -path '*/bundle/*' -print -quit)")")
rm -rf /kaggle/working/bundle && cp -r "$SRC" /kaggle/working/bundle
cd /kaggle/working/bundle
python kaggle/cia_pipeline.py --model Qwen/Qwen3-0.6B-Base --tag qcheck --out /kaggle/working/check \
    --limit 24 --smoke-band never --max-steps 6 --eval-every 3 --relearn-splits 0 --no-extra-attacks \
    --extra-diag --recover-clean --offload --e1-wiki 600 --only M_ccd2B --stages tokcheck,inject,unlearn \
    2>&1 | grep -v -i warn | tail -12
python kaggle/cia_pipeline.py --model Qwen/Qwen3-0.6B-Base --tag qcheck --out /kaggle/working/check \
    --limit 24 --smoke-band always --max-steps 6 --eval-every 3 --relearn-splits 0 --no-extra-attacks \
    --extra-diag --recover-clean --offload --e1-wiki 600 --only M_ccd2B --stages tokcheck,inject,unlearn \
    2>&1 | grep -v -i warn | tail -12
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
cut -d, -f2 /kaggle/working/check/qcheck/revision/M_ccd2B_s0/extra.csv | sort | uniq -c
```

Send the printed output to Claude. If it shows an error or "out of memory", stop there. If the
last lines count the `extract20_acc`, `quant4_logprob` and `wiki_logprob` rows, go on.

## Run 2: SmolLM2-360M full run (about 3 to 5 hours)

```
%%bash
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pip install -q -U "transformers>=4.51"
SRC=$(dirname "$(dirname "$(find /kaggle/input -path '*kaggle/cia_pipeline.py' -not -path '*/bundle/*' -print -quit)")")
rm -rf /kaggle/working/bundle && cp -r "$SRC" /kaggle/working/bundle
mkdir -p /kaggle/working/out
PREV=$(find /kaggle/input -type d -path '*/out/smol_m4' || true)
for d in $PREV; do echo "resuming from $d"; cp -rn "$d" /kaggle/working/out/; done
cd /kaggle/working/bundle
python kaggle/cia_pipeline.py --model HuggingFaceTB/SmolLM2-360M --tag smol_m4 --out /kaggle/working/out \
    --inject-lr 2e-5 --max-inject-epochs 15 --extra-diag --recover-clean --no-extra-attacks \
    --only M_ccd2B,M_ccd2,M_simnpoGB,M_simnpo,M_npo,M_k31,M_k24,M_ccd2BL \
    --stages tokcheck,inject,oracle,unlearn,analysis 2>&1 | tee -a /kaggle/working/run_smol_m4.log
python scripts/42_e2_analysis.py --root /kaggle/working/out/smol_m4 2>&1 | tee -a /kaggle/working/run_smol_m4.log
cd /kaggle/working && zip -qr results_smol_m4.zip out run_smol_m4.log -x "out/smol_m4/M_injected/*"
```

## Run 3: Qwen full run (about 6 to 9 hours; may need one resume)

```
%%bash
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pip install -q -U "transformers>=4.51"
SRC=$(dirname "$(dirname "$(find /kaggle/input -path '*kaggle/cia_pipeline.py' -not -path '*/bundle/*' -print -quit)")")
rm -rf /kaggle/working/bundle && cp -r "$SRC" /kaggle/working/bundle
mkdir -p /kaggle/working/out
PREV=$(find /kaggle/input -type d -path '*/out/qwen_m4' || true)
for d in $PREV; do echo "resuming from $d"; cp -rn "$d" /kaggle/working/out/; done
cd /kaggle/working/bundle
python kaggle/cia_pipeline.py --model Qwen/Qwen3-0.6B-Base --tag qwen_m4 --out /kaggle/working/out \
    --offload --relaxed-ppl 1.35 --extra-diag --recover-clean --no-extra-attacks \
    --only M_ccd2B,M_ccd2,M_simnpoGB,M_simnpo,M_npo,M_npoR,M_k27,M_k21,M_ccd2BL \
    --stages tokcheck,inject,oracle,unlearn,analysis 2>&1 | tee -a /kaggle/working/run_qwen_m4.log
python scripts/42_e2_analysis.py --root /kaggle/working/out/qwen_m4 2>&1 | tee -a /kaggle/working/run_qwen_m4.log
cd /kaggle/working && zip -qr results_qwen_m4.zip out run_qwen_m4.log -x "out/qwen_m4/M_injected/*"
```

Download `results_qwen_m4.zip` from the Output tab.

## If a session stops at 12 hours

Open the notebook, then Add Input → Notebook Output → pick the version that stopped. Then
Save & Run All again with the same cell. It finds the earlier `out/` folder, prints
`resuming from ...`, and skips everything already finished.

The last lines of each log print the verdict per model. `passes` is True only when level,
relearning, probes, recovery and extraction all match the never-taught oracle.
