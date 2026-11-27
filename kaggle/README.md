# Running the CIA study on Kaggle (two accounts)

| Run | Account | What it does |
|---|---|---|
| GPT-2 Small | yours | injects GPT-2, trains its own oracles and anchors, runs all 7 methods × 3 seeds |
| Qwen3-0.6B-Base | your friend's | the same for Qwen, with CPU offload for CIA |

Each run is self-contained: no input from Paper 1 is needed, and the two accounts share nothing
except the bundle. Each account has its own weekly GPU quota of about 30 hours.

`cia_pipeline.py` is Paper 1's `anchor_pipeline.py` (Unlearning-Audit commit d472c28) with these
additions: CIA and its ablations (CF-only, CIA-ent), SimNPO, the held-out attacks (b) to (d),
relearning on every oracle seed, and an MLP probe in the analysis. The design and the
pre-registered criteria are in `docs/method_design.md`, which is included in the bundle.

## Setup (once per account)

1. Upload `kaggle_bundle.zip` as a new private **Dataset** (Datasets → New Dataset). Any name
   works; Kaggle unzips it. Your friend uploads the same zip to their own account.
2. Create a **Notebook**. Under Settings, set **Accelerator: GPU T4 x1** and **Internet: On**.
   Do not use the P100, because recent PyTorch builds no longer support it.
3. Add the dataset with **Add Input → Datasets → Your Datasets**.

Every cell below finds the bundle and any earlier output on its own, so no paths need editing.

## GPT-2 (your account)

One code cell:

```
%%bash
set -euo pipefail
pip install -q -U "transformers>=4.51"
SRC=$(dirname "$(dirname "$(find /kaggle/input -path '*kaggle/cia_pipeline.py' -not -path '*/bundle/*' -print -quit)")")
rm -rf /kaggle/working/bundle && cp -r "$SRC" /kaggle/working/bundle
mkdir -p /kaggle/working/out
PREV=$(find /kaggle/input -type d -path '*/out/gpt2' -print -quit)
if [ -n "$PREV" ]; then echo "resuming from $PREV"; cp -rn "$PREV" /kaggle/working/out/; fi
cd /kaggle/working/bundle
python kaggle/cia_pipeline.py --model gpt2 --tag gpt2 --out /kaggle/working/out \
    --inject-lr 2e-5 --rmu-max-steps 1500 2>&1 | tee -a /kaggle/working/run_gpt2.log
cd /kaggle/working && zip -qr results_gpt2.zip out run_gpt2.log -x "out/gpt2/M_injected/*"
```

Then **Save Version → Save & Run All (Commit)**. The run continues in the background, and you
can close the browser.

### GPT-2 second run: deviation 1 and method 2

Protocol deviation 1 (`docs/method_design.md`, section 9) adds an answer-token retain term to
CF, CIA and CIA-ent (M_cf2, M_cia2, M_ciaent2). Method 2 (`docs/method_ccd_design.md`) adds
calibrated clamp distillation (M_ccd), its savings-matched version (M_ccdsm), and NPO with the
same second stage as a control (M_npoSM). On GPT-2 the revised methods must start from **the same M_injected and the
same anchors** as the first run, so this cell resumes from that run's notebook output:

1. Upload the new `kaggle_bundle.zip` as a **new version** of the dataset.
2. In the GPT-2 notebook, **Add Input → Notebook Output** and pick the version that finished
   the first run (the one that produced `results_gpt2.zip`). Its `out/gpt2/M_injected` holds the
   weights, which the results zip leaves out.
3. Run this cell:

```
%%bash
set -euo pipefail
pip install -q -U "transformers>=4.51"
SRC=$(dirname "$(dirname "$(find /kaggle/input -path '*kaggle/cia_pipeline.py' -not -path '*/bundle/*' -print -quit)")")
rm -rf /kaggle/working/bundle && cp -r "$SRC" /kaggle/working/bundle
mkdir -p /kaggle/working/out
PREV=$(find /kaggle/input -type d -path '*/out/gpt2')
if [ -z "$PREV" ]; then echo "no earlier out/gpt2 found: add the first run's Notebook Output"; exit 1; fi
for d in $PREV; do echo "resuming from $d"; cp -rn "$d" /kaggle/working/out/; done
cd /kaggle/working/bundle
python kaggle/cia_pipeline.py --model gpt2 --tag gpt2 --out /kaggle/working/out \
    --inject-lr 2e-5 --require-injected --only M_cf2,M_cia2,M_ciaent2,M_ccd,M_ccdsm,M_npoSM,M_undial,M_mudman,M_npoL,M_gdL,M_simnpoL,M_cf2L,M_cia2L,M_ccdL,M_undialL,M_mudmanL,M_ccdsmL \
    --stages tokcheck,inject,unlearn,analysis 2>&1 | tee -a /kaggle/working/run_gpt2_v2.log
cd /kaggle/working && zip -qr results_gpt2_v2.zip out run_gpt2_v2.log -x "out/gpt2/M_injected/*"
```

`--require-injected` stops the run instead of re-injecting if M_injected is missing, because a
re-injected model would not match the first run's anchors. The zip now leaves out only the
weights folder; the first run's pattern also dropped `revision/M_injected`. The analysis covers every model again,
old and new, so send back `results_gpt2_v2.zip`. Expect a few hours: each savings-matched model
distils up to five times, and every new model gets the full diagnostics. If the session ends,
add this run's own Notebook Output and run the same cell again; it skips finished models.

### GPT-2 third run: method 3 (M_simnpoSM, M_ccd2), post hoc

Method 3 (`docs/method3_design.md`) must use run 2's M_injected and anchors. In the GPT-2
notebook, **Add Input → Notebook Output** and pick the version that produced run 2's results
(the second `results_gpt2` zip). Upload the new bundle as a new dataset version, then run:

```
%%bash
set -euo pipefail
pip install -q -U "transformers>=4.51"
SRC=$(dirname "$(dirname "$(find /kaggle/input -path '*kaggle/cia_pipeline.py' -not -path '*/bundle/*' -print -quit)")")
rm -rf /kaggle/working/bundle && cp -r "$SRC" /kaggle/working/bundle
mkdir -p /kaggle/working/out
PREV=$(find /kaggle/input -type d -path '*/out/gpt2')
if [ -z "$PREV" ]; then echo "no earlier out/gpt2 found: add run 2's Notebook Output"; exit 1; fi
for d in $PREV; do echo "resuming from $d"; cp -rn "$d" /kaggle/working/out/; done
test -f /kaggle/working/out/gpt2/M_injected/config.json || { echo "run 2's M_injected weights are missing"; exit 1; }
cd /kaggle/working/bundle
python kaggle/cia_pipeline.py --model gpt2 --tag gpt2 --out /kaggle/working/out \
    --inject-lr 2e-5 --require-injected --only M_simnpoSM,M_ccd2 \
    --stages tokcheck,inject,unlearn,analysis 2>&1 | tee -a /kaggle/working/run_gpt2_v3.log
cd /kaggle/working && zip -qr results_gpt2_v3.zip out run_gpt2_v3.log -x "out/gpt2/M_injected/*"
```

The `test -f` line stops the run if the weights did not come across, so that GPT-2 is not
re-injected with anchors that would no longer match.

### Experiment E1: depth dose-response (GPT-2, self-contained, any account)

`docs/exp_depth_dose_response.md`. This run builds its own anchors (tag `gpt2_e1`), so it needs
no earlier output. Run the quick check first, then the full run; each is its own commit.

Quick check (about 15 minutes):

```
%%bash
set -euo pipefail
pip install -q -U "transformers>=4.51"
SRC=$(dirname "$(dirname "$(find /kaggle/input -path '*kaggle/cia_pipeline.py' -not -path '*/bundle/*' -print -quit)")")
rm -rf /kaggle/working/bundle && cp -r "$SRC" /kaggle/working/bundle
cd /kaggle/working/bundle
python kaggle/cia_pipeline.py --model gpt2 --tag e1_check --out /kaggle/working/check --inject-lr 2e-5 \
    --max-inject-epochs 15 --limit 24 --smoke-band always --max-steps 6 --eval-every 3 --relearn-splits 0 --no-extra-attacks \
    --extra-diag --e1-methods simnpo --e1-alphas 0,0.2 --e1-wiki 600 --e1-heal-steps 6 \
    --only M_none --stages tokcheck,inject,unlearn,e1 2>&1 | grep -v -i warn | tail -30
ls /kaggle/working/check/e1_check/revision/*/extra.csv
```

Full run (about 5 to 7 hours):

```
%%bash
set -euo pipefail
pip install -q -U "transformers>=4.51"
SRC=$(dirname "$(dirname "$(find /kaggle/input -path '*kaggle/cia_pipeline.py' -not -path '*/bundle/*' -print -quit)")")
rm -rf /kaggle/working/bundle && cp -r "$SRC" /kaggle/working/bundle
mkdir -p /kaggle/working/out
PREV=$(find /kaggle/input -type d -path '*/out/gpt2_e1' || true)
for d in $PREV; do echo "resuming from $d"; cp -rn "$d" /kaggle/working/out/; done
cd /kaggle/working/bundle
python kaggle/cia_pipeline.py --model gpt2 --tag gpt2_e1 --out /kaggle/working/out --inject-lr 2e-5 \
    --extra-diag --only M_k11,M_k9 --stages tokcheck,inject,oracle,unlearn,e1,analysis \
    2>&1 | tee -a /kaggle/working/run_e1.log
python scripts/41_e1_analysis.py --root /kaggle/working/out/gpt2_e1 2>&1 | tee -a /kaggle/working/run_e1.log
cd /kaggle/working && zip -qr results_gpt2_e1.zip out run_e1.log -x "out/gpt2_e1/M_injected/*"
```

## Qwen3-0.6B (your friend's account)

This is the **confirmatory** run for method 3 (`docs/method3_design.md`). It uses the revised
CF-family objective (`--cf-version 2`, the default). Qwen has 28 layers, so the depth anchors
are `M_k27` and `M_k21`.

### Step 1: a GPU check (about 20 minutes)

Run this first, as its own commit. On a small subset it injects Qwen and then runs two things:
a few CIA2 steps, the heaviest method, and one SimNPO-SM pass, which holds an extra model copy
in memory. It reports the step time and the peak GPU memory before a 12-hour session is spent.

```
%%bash
set -euo pipefail
pip install -q -U "transformers>=4.51"
SRC=$(dirname "$(dirname "$(find /kaggle/input -path '*kaggle/cia_pipeline.py' -not -path '*/bundle/*' -print -quit)")")
rm -rf /kaggle/working/bundle && cp -r "$SRC" /kaggle/working/bundle
cd /kaggle/working/bundle
python kaggle/cia_pipeline.py --model Qwen/Qwen3-0.6B-Base --tag gpu_check --out /kaggle/working/check     --limit 24 --smoke-band never --max-steps 6 --eval-every 3 --offload     --stages tokcheck,inject,unlearn --only M_cia2 2>&1 | tail -20
python kaggle/cia_pipeline.py --model Qwen/Qwen3-0.6B-Base --tag gpu_check --out /kaggle/working/check     --limit 24 --smoke-band always --max-steps 6 --eval-every 3 --offload --relearn-splits 0     --no-extra-attacks --sm-corpus 64 --stages tokcheck,inject,unlearn --only M_simnpoSM 2>&1 | tail -20
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
```

Send the author `check/gpu_check/pipeline_log.jsonl` from the version's **Output** tab, with the
cell's printed output. `wall_s` gives the time per step and `gpu_peak_gb` the peak GPU memory.
Wait for the go-ahead before step 2.

### Step 2: the full run, in three sessions

All three sessions use the same cell; only the `ONLY=` line changes. From session B on, first
**Add Input → Notebook Output** and pick the previous session's version, so the run resumes
with the same M_injected and anchors.

| Session | `ONLY=` | What it covers |
|---|---|---|
| A (confirmatory core) | `M_simnpo,M_simnpoSM,M_npo,M_npoSM,M_k27,M_k21` | anchors, method 3, its reference and the NPO control |
| B (baselines for D6) | `M_cf2,M_cia2,M_ccd,M_ccd2,M_gd,M_rmu,M_undial,M_mudman` | every other baseline named in criterion D6 |
| C (secondary, if quota allows) | `M_simnpoL,M_npoL,M_cf2L,M_cia2L,M_ccdL,M_undialL,M_mudmanL,M_gdL,M_ccdsm,M_ccdsmL,M_ciaent2,M_npoR,M_gdR` | the last-in-band rule, method 2's stage 2, and the relaxed band |

The anchors (oracles and the injected replicate) are built automatically in session A.

```
%%bash
set -euo pipefail
ONLY="M_simnpo,M_simnpoSM,M_npo,M_npoSM,M_k27,M_k21"     # session A; change for B and C
pip install -q -U "transformers>=4.51"
SRC=$(dirname "$(dirname "$(find /kaggle/input -path '*kaggle/cia_pipeline.py' -not -path '*/bundle/*' -print -quit)")")
rm -rf /kaggle/working/bundle && cp -r "$SRC" /kaggle/working/bundle
mkdir -p /kaggle/working/out
PREV=$(find /kaggle/input -type d -path '*/out/qwen3_06b')
for d in $PREV; do echo "resuming from $d"; cp -rn "$d" /kaggle/working/out/; done
cd /kaggle/working/bundle
python kaggle/cia_pipeline.py --model Qwen/Qwen3-0.6B-Base --tag qwen3_06b --out /kaggle/working/out     --offload --rmu-max-steps 1500 --relaxed-ppl 1.35 --only "$ONLY" 2>&1 | tee -a /kaggle/working/run.log
cd /kaggle/working && zip -qr results_qwen3_06b.zip out run.log -x "out/qwen3_06b/M_injected/*"
```

- `--offload` keeps CIA's weight snapshot and outer gradients in CPU RAM. Without it, CIA needs
  about 17 GB on the GPU.
- `--relaxed-ppl 1.35` adds Paper 1's declared secondary band for NPO and GD (`M_npoR`,
  `M_gdR`, session C). The 1.2 band stays primary for every method.
- Send back `results_qwen3_06b.zip` after **each** session, so the analysis can start on
  session A while B runs.

## When a session stops at 12 hours (both runs)

Kaggle ends a session after 12 hours. The run picks up where it stopped:

1. Open the notebook, **Add Input → Notebook Output**, and pick the version that just ended.
2. **Save & Run All** again, using the same cell unchanged. It finds the earlier `out/` folder,
   prints `resuming from ...`, and skips every model that is already done.
3. Repeat until the log ends with `PIPELINE DONE`.

A learning-rate ladder that was cut off mid-way restarts from its first rung, and the restart is
logged.

## What to send back

From the final version's **Output** tab:

- `results_gpt2.zip` (your account);
- `results_qwen3_06b.zip` (your friend's account);
- `check/gpu_check/pipeline_log.jsonl`, from the Qwen check.

Each zip holds:

- `pipeline_log.jsonl`: every attempt, including excluded seeds, with wall time and peak GPU
  memory;
- `revision/<label>/`: `behaviour.csv`, `lens.npz` and `relearn*.csv`;
- `activations/`;
- `roles.json`;
- the analysis tables: `anchor_validation.csv`, `model_positions.csv` and
  `control_surrogate.csv`.
