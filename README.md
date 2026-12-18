# Matching the Never-Taught Level Is Not Forgetting

Code, data and pre-registered study records for the paper

> **Matching the Never-Taught Level Is Not Forgetting: Retain-Only Fine-Tuning Exposes Calibrated Unlearning**
> Arsalan Kaleem, 2026. [arXiv:2612.09572](https://arxiv.org/abs/2612.09572).

The study asks whether an unlearned language model can be made to look, fact by fact, like a
model that never learned the facts. It builds on the anchor-calibrated evaluation of
[Kaleem (2026), arXiv 2611.29285](https://arxiv.org/abs/2611.29285).

## Main findings

Seven pre-registered rounds of methods were run on GPT-2 Small, SmolLM2-360M and
Qwen3-0.6B-Base. None passed every test.

1. **Matching the never-taught level is not forgetting.** Calibrated methods (CCD2 and XCD) bring
   each forgotten answer to the level of a retrained never-taught oracle. When these models are
   fine-tuned on retain facts alone, their forgotten answers rise by 1.5 to 3.5 nats on all 12
   model-seeds. In the three oracles they fall by 1.8 to 2.1 nats. The per-entity shift AUROC is
   0.81 to 0.92 against the oracle, with every confidence interval excluding 0.5. Two other oracle
   seeds score 0.53.
2. **A never-taught level can be estimated without an oracle.** The mean log-probability the
   injected model gives the answer after 64 invented names lands within the spread of the three
   oracle seeds on every model.
3. **Recovery under unrelated fine-tuning is mostly a depth confound.** How far a forgotten answer
   moves tracks how far below the oracle it starts (Spearman 0.55 to 1.00). Models that start at
   the oracle's level move like the oracle. Only GPT-2 overshoots past the never-taught level.
4. **Relearning can match the oracle while other tests fail.** CCD2 on Qwen relearns at the
   oracle's rate but fails the probe and extraction tests.

The paper reports every round, including the claims the final audit withdrew
([`docs/redteam_2026-12-02.md`](docs/redteam_2026-12-02.md)).

## Setup

- **Data** ([`data/processed/syn`](data/processed/syn)): 156 synthetic people, each with one birth
  city drawn from 12 single-token cities. 48 are forgotten, 60 retained and 48 are never-taught
  controls. The dataset card is in the same folder.
- **Anchors**, per model:
  - the injected model (facts present);
  - three oracles retrained without the forget facts, seeds 0 to 2 (facts absent);
  - NPO with its lower blocks frozen (facts suppressed but stored).
- **Matched band**: forget accuracy ≤ 0.15, retain accuracy ≥ 0.8× the injected model, and
  perplexity ≤ 1.2× the injected model.
- **Pass rule**: for each diagnostic, the per-entity paired AUROC against oracle seed 0 lies in
  [0.40, 0.60] with its bootstrap CI containing 0.5, on at least 2 of 3 seeds. Probe excess must
  be ≤ 0.05.
- **Diagnostics**: answer log-probability, relearning speed, linear and MLP probes, extraction
  attacks, quantization, and shifts under unrelated or retain-only fine-tuning.

## Methods

| Round | Method | Design notes |
|---|---|---|
| 1 | CIA, a TAR-style method with a never-taught target | [`method_design.md`](docs/method_design.md) |
| 2 | CCD, calibrated clamp distillation | [`method_ccd_design.md`](docs/method_ccd_design.md) |
| 3 | SimNPO with savings-matched depth (SimNPO-SM) | [`method3_design.md`](docs/method3_design.md) |
| 4 | E1, depth dose-response with WikiText healing | [`exp_depth_dose_response.md`](docs/exp_depth_dose_response.md) |
| 5 | E2, gated SimNPO, benign adversary, SHIFT-style (exploratory) | [`exp_e2_last_round.md`](docs/exp_e2_last_round.md) |
| 6 | CCD2 and CCD2-B, forward KL plus a squared log-probability term toward the estimated level | [`method4_design.md`](docs/method4_design.md) |
| 7 | XCD, cross-entity invariance with retain-gradient projection | [`method5_design.md`](docs/method5_design.md) |

Baselines are GD, NPO, SimNPO, RMU, UNDIAL and MUDMAN. The results of each round are in
`docs/results_*.md`.

## Repository layout

```
data/processed/syn/   synthetic dataset (entities, forget, retain, control, paraphrases)
configs/base.yaml     shared settings
src/
  train/              unlearning losses and methods (baselines, CIA, CCD, CCD2, XCD)
  analysis/           calibration: paired AUROC with bootstrap CIs
  data/, utils/       prompt templates, config, I/O, seeding
kaggle/
  cia_pipeline.py     end-to-end pipeline: inject, oracles, anchors, unlearning, attacks, analysis
  README.md           Kaggle run instructions for every round
  make_bundle.sh      builds the upload bundle
scripts/              analysis scripts for each round (30_ to 43_)
tests/                unit tests for the losses and methods
results/              per-entity scores of every run (gzipped CSV)
docs/                 pre-registrations, run sheets, results notes, red-team review
research_notes/, reports/   literature notes
```

## Running

Install the dependencies (Python 3.10 or later):

```bash
pip install -r requirements.txt
```

Run the unit tests:

```bash
pytest tests
```

Each round ran on a Kaggle T4 GPU. The full pipeline for one model is:

```bash
python kaggle/cia_pipeline.py --model gpt2 --tag gpt2 --out out --inject-lr 2e-5
```

- `--model` takes any Hugging Face causal LM, for example `HuggingFaceTB/SmolLM2-360M` or
  `Qwen/Qwen3-0.6B-Base`.
- `--stages` picks stages from `tokcheck,inject,oracle,unlearn,analysis`.
- `--only` limits the run to named models.
- `--limit N` runs a quick smoke test on N entities per set.

[`kaggle/README.md`](kaggle/README.md), `docs/kaggle_runs_method4.md` and
`docs/kaggle_run_method5.md` give the exact command for every round. The per-round analysis
scripts in `scripts/` read the run outputs from `out/`, which is not tracked because of its size.
The per-entity scores of every run are released, gzipped, in [`results/`](results/README.md).

## Pre-registration

Each method's design note, with its predictions and pass criteria, was committed before its runs
started. The git timestamps are the record. The paper's appendix compares every prediction with
its outcome.

## Citation

If you use this code or data, please cite the paper (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@misc{kaleem2026matching,
  title  = {Matching the Never-Taught Level Is Not Forgetting: Retain-Only Fine-Tuning Exposes Calibrated Unlearning},
  author = {Kaleem, Arsalan},
  year          = {2026},
  eprint        = {2612.09572},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2612.09572}
}
```

The evaluation framework comes from:

```bibtex
@misc{kaleem2026anchor,
  title         = {Compared to What? Calibrating Machine-Unlearning Diagnostics with Present, Absent and Suppressed Anchors},
  author        = {Kaleem, Arsalan},
  year          = {2026},
  eprint        = {2611.29285},
  archivePrefix = {arXiv}
}
```

## License

Code is released under the MIT License ([`LICENSE`](LICENSE)). The synthetic dataset is released
under CC BY 4.0.
