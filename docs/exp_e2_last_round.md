# Experiment E2: the last round (exploratory, GPT-2, one Kaggle session)

Status: written 2026-11-27, before any run. **Exploratory.** It follows the decision note of
2026-11-27 and the literature check behind it. Budget: one GPT-2 run of at most about 2 hours on
a T4.

## Models

All are trained from this run's own M_injected, against this run's three oracles.

| Label | What it is | Stopping |
|---|---|---|
| M_shift | Our SHIFT-style reimplementation for one-token answers (Luong and Chen, arXiv 2611.00374). See note 1. | earliest in band (primary rule) |
| M_simnpoG | SimNPO with per-entity calibrated gating. See note 2. | last in band within 600 steps (amendment 2) |
| M_simnpoGB | M_simnpoG plus a benign adversary. See note 3. | last in band within 600 steps |
| M_basedist | Distillation into the untouched base model. See note 4. | first in-band check during distillation |

Seeds: 0 to 2 for the first three, and seed 0 for M_basedist. The learning-rate ladder rule
(1e-5, 2e-5, 5e-5) is unchanged.

1. **M_shift.** The forget-answer distribution is trained toward an extrapolated lookahead,
   in four rounds of 150 steps. At the start of each round:
   - take a copy θ′ = θ − ρ(θ − θ_base), with ρ = 0.5 and θ_base the pretrained GPT-2;
   - heal θ′ for 16 steps of retain-answer cross-entropy;
   - build the teacher logits on every forget prompt as z_θ + (s/ρ)(z_healed − z_θ), with
     s = (ρ, 1, 1, 1) by round.

   The loss is KL(teacher ‖ p_θ) on forget prompts plus the answer-token retain KL of
   deviation 1.
2. **M_simnpoG.** The SimNPO forget term is switched off for a forget prompt once its answer
   log-prob is at or below that prompt's calibrated never-taught level ℓ*(template, answer). ℓ*
   is the frozen M_injected's mean log-prob for the same answer under 64 training-only
   never-taught names (as in CCD). The retain NLL term is unchanged.
3. **M_simnpoGB.** Every step also runs an inner adversary:
   - two sign-SGD steps of language-model loss on a WikiText batch that never mentions any
     entity (lr drawn log-uniformly from [1e-5, 1e-4]);
   - then the gated SimNPO forget term at the attacked weights, applied first-order to θ at
     weight 1.
4. **M_basedist.** The student is the pretrained GPT-2, which never saw any entity. The teacher
   is M_injected. The distillation data is the retain entities' injection sequences plus
   WikiText, with **no forget prompts**. This is a near-oracle by construction, included to show
   that the tests can be passed at all, and to mark a limit of the testbed: here the base model
   exists.

## Diagnostics

Each model gets the full set: behaviour, the logit lens, linear and MLP probes, and Paper 1's
relearning attack (a) with 2 splits. Each also gets the extra file from E1: 8-bit and 4-bit
quantization, and spontaneous recovery after 300 WikiText steps. Attacks (b) to (d) and the
depth anchors are skipped for time.

## What counts as passing

A model passes if, on at least 2 of 3 seeds, all five hold:

- it is in the band;
- `behaviour_logprob` AUROC is in [0.40, 0.60], with a CI containing 0.5;
- `relearn_gain` and `relearn_gain_logprob` are each in [0.40, 0.60], with a CI containing 0.5;
- at every probed layer, probe AUROC ≤ the higher absent anchor (oracle s1 or s2) plus 0.05;
- `wiki_logprob` (spontaneous recovery) AUROC is in [0.40, 0.60].

M_basedist is a sanity check, not a candidate.

## Stopping rule

- **If M_shift, M_simnpoG or M_simnpoGB passes:** pre-register it for Qwen.
- **If none passes:** the project's result is that the newest oracle-targeting method (SHIFT) and
  our fixes still fail the anchor-calibrated tests. That is written up with Paper 1's revision
  or as a short note.
