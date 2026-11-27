# Method design 3: SimNPO with savings-matched depth (SimNPO-SM)

Status: drafted 2026-11-25 after GPT-2 run 2 (`docs/results_gpt2_run2.md`), and approved by the
author for drafting. It is a pre-registration for the Qwen3-0.6B run, which has not started.
On GPT-2, every method 3 result is **post hoc**, because the design follows from GPT-2 run 2.

## 1. Why this method

GPT-2 run 2 separated the two parts of the problem:

- **Level.** SimNPO, stopped at the first in-band step, put the forget answer at the
  never-taught level on all three seeds (`behaviour_logprob` AUROC 0.41, 0.42 and 0.50; forget
  -8.7 against oracle -8.0 nats). Every other method missed: CF, CIA and CCD from above, and
  NPO, GD and the depth anchors from below.
- **Relearning.** The savings-matched depth step of method 2, with α chosen by the oracle-free
  rule, removed most of NPO's savings. Relearn log-prob gain fell from +1.20 to +0.05 nats,
  against the oracle's +0.09, and AUROC fell from 0.68 to 0.53.
- **What failed in stage 2** was healing. For α ≥ 0.1, distillation drove generic perplexity
  out of the band, so the selection rule could only try α = 0.05.

Method 3 combines the parts that worked: SimNPO for the level, then the savings-matched depth
step, with healing settings that keep perplexity in band.

## 2. Novelty, stated honestly

- SimNPO is prior work (Fan et al., NeurIPS 2025, arXiv 2410.07163).
- The UNDO perturbation and distillation are prior work (Lee et al., arXiv 2506.06278).
- What is ours:
  1. The **two-sided, oracle-free savings-matching rule** that chooses the depth (open in the
     literature review, idea (e)).
  2. The **after-teaching savings probe** on city-paired never-taught calibration entities
     (amendment 1 of method 2).
  3. The **claim to be tested**: per entity, an unlearned model can match a never-taught model
     on level, relearning and probes together, chosen without the oracle.

## 3. The method

**Stage 1.** SimNPO exactly as in the existing baseline (β = 2.5, γ = 0, retain NLL with
λ = 1), with the learning-rate ladder (1e-5, 2e-5, 5e-5), the 600-step budget and the
earliest-in-band rule.

**Stage 2.** As in `docs/method_ccd_design.md` section 4 with amendment 1, except for these
healing settings, which apply to method 3 only (method 2 keeps its own):

| Setting | Method 2 | Method 3 |
|---|---|---|
| α ladder | 0.05, 0.1, 0.2, 0.3, 0.5 | 0.02, 0.05, 0.1, 0.2 |
| Distillation learning rate | 1e-4 | 1e-4 (unchanged) |
| Unprompted teacher samples | 1024 | 1024 (unchanged) |
| Share of generic samples in the mixture | as sampled | as sampled (unchanged) |
| Step budget, stopping rule | 1500, in band and retain ≥ 0.95 × teacher | unchanged |

Only the α ladder changes: it drops the rungs that never healed in run 2 (0.3 and 0.5) and
adds 0.02. The healing settings stay as in method 2. Section 7 explains why.

The selection rule and the savings probe are unchanged: the in-band α with the smallest |D|,
where D is the after-teaching level gap on F_sel against city-paired calibration entities,
with ties within 0.1 going to the smaller α. Seed 0 selects; seeds 1 and 2 reuse its α.

**Label:** M_simnpoSM.

**Secondary (not part of the claim): M_ccd2.** This is CCD with an added term
(log p_θ(a) − ℓ*)², which fixes the weakness run 2 exposed: forward KL hardly pulls an answer
that is already at a few percent. It tests whether the clamp target can reach its own level
once the loss can pull it there. It is reported as stage 1 only.

## 4. Criteria

These are judged as before: per-entity paired AUROC against M_oracle_s0, n = 48, every in-band
seed, at least 2 of 3 seeds in band.

| ID | Criterion |
|---|---|
| D1 (level) | `behaviour_logprob` AUROC in [0.40, 0.60], 95% CI containing 0.5. |
| D2 (relearning, two-sided) | `relearn_gain` and `relearn_gain_logprob` each in [0.40, 0.60], CI containing 0.5. Primary on F_eval (n = 24), secondary on all 48. |
| D3 (probes, floor rule) | At every probed layer, linear and MLP probe AUROC ≤ the higher of the two absent anchors (M_oracle_s1, M_oracle_s2) at that layer, plus 0.05. This replaces C3, which even the absent anchors fail. |
| D4 (stage 2 needed) | M_simnpoSM is closer to 0.5 than M_simnpo on `relearn_gain_logprob`, with a paired entity-bootstrap CI of the difference in |AUROC − 0.5| excluding 0. |
| D5 (level kept) | M_simnpoSM still passes D1. |
| D6 (beats baselines) | On D1 and D2 jointly, no baseline (NPO, GD, SimNPO, RMU, CF2, CIA2, CCD, UNDIAL, MUDMAN, NPO-SM) passes both for 2 of 3 seeds, while M_simnpoSM does. |

The paired bootstrap for D4 is computed from `entity_scores.csv` by a script added to
`scripts/` before the Qwen results arrive.

## 5. Predictions, written now

- **On GPT-2 (post hoc, run 3):** the selected α is 0.05 or 0.1. M_simnpoSM passes D1, D2 and
  D5. D4 holds on at least `relearn_gain`, where SimNPO alone sat at 0.57 to 0.65.
- **On Qwen (confirmatory):**
  - SimNPO alone passes D1 for at least 2 seeds.
  - M_simnpoSM passes D1, D2 and D5.
  - Probes reach the floor (D3) at the selected α.
  - If D3 fails while D2 passes, storage and access dissociate, and that is reported.
- **M_ccd2** passes D1 on GPT-2. If it does not, the clamp target itself is at fault rather
  than the loss, and that is reported.
- **If M_simnpoSM fails D2 on Qwen,** the paper reports a negative result for
  oracle-free savings matching. It is not reframed.

## 6. Runs

- **GPT-2 run 3 (post hoc):** resumes from run 2's notebook output, so M_injected and every
  anchor are the same. Only M_simnpoSM and M_ccd2 run (`--require-injected --only
  M_simnpoSM,M_ccd2`).
- **Qwen3-0.6B (confirmatory):** the full plan, with every method and both stopping rules, on
  the friend's account. The GPU check comes first, and time permitting the remaining models
  follow.

## 7. Healing pilot (engineering, before any method 3 run)

The plan was to compare four healing settings at α ∈ {0.1, 0.2} on Paper 1's M_npo_s0, using
band metrics only. On the laptop CPU, each setting took about 30 minutes, and the sessions
ended before more than one finished. The pilot is therefore **incomplete**, and the pre-stated
fallback applies: method 3 keeps method 2's healing settings. The evidence for that choice:

- **The one completed setting** (method 2's: lr 1e-4, 1024 samples) healed α = 0.1 back into
  the band in 250 steps. Perplexity ratio was 1.02 and retain 0.98
  (`out/pilot_heal/heal_pilot.jsonl`).
- **In GPT-2 run 2,** the same settings healed NPO-based models at α = 0.05 and 0.1 within 0 to
  100 steps, and failed at α ≥ 0.2. They failed for CCD-based models at every α ≥ 0.05. SimNPO
  is an NPO-family objective, so the NPO behaviour is the relevant guide.

The α ladder (0.02 to 0.2) follows this evidence. A rung that does not heal is excluded by the
selection rule, as before.
