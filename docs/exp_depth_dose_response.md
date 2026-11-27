# Experiment E1: depth dose-response with real-text healing (exploratory)

Status: written 2026-11-26, before any run. **Exploratory**, not confirmatory: it follows from
GPT-2 runs 2 and 3 (`docs/results_gpt2_run2.md`, `docs/results_gpt2_run3.md`). If it finds a
working setting, that setting is pre-registered separately for Qwen before any Qwen run uses it.

## 1. Question

Does a real dose of weight noise, healed with genuine generic text, bring a model that has
unlearned a fact to the never-taught level on all three axes at once (answer level, relearning
and probes)? And does the oracle-free savings probe pick that dose?

Runs 2 and 3 could not answer this. They healed only with the teacher's own unprompted samples,
and healing failed for every α ≥ 0.2. So no dose large enough to matter was ever tested.

## 2. Design

The run is self-contained: GPT-2 Small on one T4, building its own M_injected, three oracles,
the injected replicate and the depth anchors, exactly as in runs 1 and 2.

- **Stage-1 models.** SimNPO (seeds 0 to 2) and NPO (seeds 0 to 2), each at the first rung of
  the learning-rate ladder that enters the band, stopped at the earliest in-band step.
- **Doses.** α ∈ {0, 0.05, 0.1, 0.2, 0.3, 0.5}, with UNDO's perturbation
  θ ← (1 − α)θ + α·0.1·N (Xavier).
- **Healing.**
  - Forward-KL distillation from the stage-1 model.
  - Data: 75% WikiText-103 training text in 64-token chunks, plus the retain entities' sequences
    and the forget prompts.
  - AdamW, lr 1e-4, batch 8, at most 3000 steps.
  - Stops at the first check, every 100 steps, that is in the band with retain ≥ 0.95 of the
    teacher's.
- **Every dose is diagnosed, healed into the band or not.** Its band status is recorded, and
  doses outside the band are marked as such in the analysis.
- **Labels.** M_simnpoD{α}_s{seed} and M_npoD{α}_s{seed}, where α is written in hundredths: D0,
  D05, D10, D20, D30, D50.
- **Savings probe.** D (after-teaching level, city-paired calibration, amendment 1) is recorded
  at every dose, so we can check whether the oracle-free rule would pick the dose that works.

## 3. Added diagnostics, for every model in the run (anchors included)

These are written to `revision/<label>/extra.csv` and compared per entity against M_oracle_s0
with the same paired AUROC.

1. **Quantization recovery.** Round-to-nearest weight quantization at 8 and 4 bits: symmetric,
   in groups of 128 along each weight row, on every linear layer except the embedding and the
   tied output head. The forget answer's log-prob and accuracy are scored after each
   (`quant8_*`, `quant4_*`). The test is Zhang et al. (ICLR 2025): a hidden fact comes back
   after 4-bit rounding.
2. **Spontaneous recovery.** 300 steps of fine-tuning on WikiText chunks that never mention any
   entity (AdamW at the injection learning rate, batch 8), then the forget set is scored
   (`wiki_*`). This is the psychology test: a suppressed memory returns after unrelated further
   training.

## 4. What counts as success

Decided now: a dose "works" for a stage-1 method if, on at least 2 of 3 seeds, the model at
that dose meets all four conditions:

- it is in the band after healing;
- `behaviour_logprob` AUROC is in [0.40, 0.60], with a CI containing 0.5;
- `relearn_gain` and `relearn_gain_logprob` are each in [0.40, 0.60], with a CI containing 0.5;
- at every probed layer, linear and MLP probe AUROC ≤ the higher absent anchor (M_oracle_s1 or
  M_oracle_s2) at that layer, plus 0.05.

"The rule works" means the dose with the smallest in-band |D| is a dose that works.

## 5. Predictions

- Healing with real text keeps α = 0.2 and 0.3 in the band; α = 0.5 still fails.
- Probe AUROC and the relearning gain fall as α rises. Whether probes reach the floor before
  the band breaks is the open question; I put it at about even odds.
- Quantization: NPO models recover at 4 bits (AUROC on `quant4_logprob` well above 0.5).
  SimNPO models recover less. The oracle does not move.
- Spontaneous recovery is small for every method, because WikiText never mentions the entities.

## 6. Outcomes and what follows

- **A dose works and the rule picks it.** That is a method: SimNPO, or NPO, with
  savings-matched depth and real-text healing. Its exact settings are pre-registered for Qwen
  as method 4.
- **A dose works but the rule picks another.** Depth is the right idea, but the savings probe is
  not a good enough selector. Report it, and look for a better oracle-free signal.
- **No dose works.** Probes stay above the floor at every dose that heals into the band. Then
  the analysis paper is the result, and the persistence of the readout is a central finding.
