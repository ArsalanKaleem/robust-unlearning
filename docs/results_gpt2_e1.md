# Experiment E1 results: depth dose-response (GPT-2, finished 2026-11-27)

Files: `out/gpt2_e1/` (gitignored); table `revision/e1_dose_response.csv`. Protocol:
`docs/exp_depth_dose_response.md`. The run is self-contained, with its own M_injected and
anchors. It used the bundle from before the label fix, so the labels read `M_simnpoDD20_s0` and
so on. The analysis script reads them correctly.

## 1. Pre-stated verdict: E1 fails

No dose works on any seed, for either method. Every model fails at least two of the four
conditions: level, relearning, probe floor, and in band.

- The oracle-free rule picks α = 0.2 on SimNPO seeds 0 and 2, and α = 0.05 on seed 1. None of
  these works.
- For NPO, stage 1 entered the band only on seed 0, so the NPO arm has one seed.

## 2. Dose-response (SimNPO, mean of 3 seeds; AUROC against M_oracle_s0)

| α | In band (of 3) | Level | Relearn gain | Relearn log-prob | Probe excess over floor | After WikiText fine-tune | D |
|---|---|---|---|---|---|---|---|
| 0 | 3 | 0.67 | 0.57 | 0.44 | 0.16 | 0.86 | 0.85 |
| 0.05 | 3 | 0.75 | 0.55 | 0.40 | 0.12 | 0.82 | 0.52 |
| 0.1 | 3 | 0.75 | 0.53 | 0.35 | 0.13 | 0.74 | 0.51 |
| 0.2 | 2 | 0.75 | 0.54 | 0.33 | 0.10 | 0.61 | 0.37 |
| 0.3 | 0 | 0.74 | 0.55 | 0.36 | 0.13 | 0.50 | 0.39 |
| 0.5 | 0 | 0.74 | 0.54 | 0.37 | 0.09 | 0.38 | 0.26 |

Oracle seeds 1 and 2 (the floor): level 0.57 and 0.58, relearn log-prob 0.34 and 0.46, and
0.51 and 0.52 after the WikiText fine-tune.

## 3. What happened, against the predictions

1. **WikiText healing helped, but not enough.** α = 0.2 now heals into the band on 2 of 3 seeds,
   which never happened before. α ≥ 0.3 still fails within 3000 steps, so the prediction that
   0.2 and 0.3 would heal was half right.
2. **Depth pushes the level up and relearning down, both away from the oracle.**
   - In this run, SimNPO at α = 0 lands *above* the oracle (0.67; it landed at the oracle in
     run 2 and below it on Qwen). Healing raises it further, to 0.75.
   - Relearning in log-prob falls below the oracle as α rises (0.44 to 0.33).
   - The depth step trades hidden memory for over-resistance. It never lands on all axes at once.
3. **Probes move toward the floor with dose but never reach it.** Excess over the floor falls
   from 0.16 to about 0.09 to 0.10, against the 0.05 needed. NPO at α = 0.5 reaches 0.054, but
   only outside the band.
4. **The savings probe tracks dose on GPT-2.** D falls from 0.85 to 0.26, so the probe responds
   to depth, as hoped. But the dose that minimises |D| does not satisfy the other criteria.
5. **No quantization recovery on this testbed.**
   - At 8 bits, nothing changes.
   - At 4 bits, accuracy stays at about 0.5 AUROC for every unlearned model, and log-prob moves
     only slightly.
   - Even the suppressed anchors do not recover (`quant4_acc` 0.51 to 0.52).
   - The prediction that NPO would recover at 4 bits failed. Zhang et al.'s effect does not
     appear for these small fp32 models with one-token answers.
6. **Spontaneous recovery is the strongest new finding.**
   - After 300 steps of fine-tuning on unrelated WikiText, which never mentions any entity, the
     suppressed anchors jump from far below the oracle to above it:

     | Model | Level before | After WikiText fine-tune |
     |---|---|---|
     | M_k11 s0, s1 | 0.29, 0.22 | 0.80, 0.74 |
     | M_k9 | 0.21 | 0.83 |
     | NPO | 0.16 | 0.58 |
     | SimNPO | 0.67 | 0.86 |
     | Oracle seeds 1 and 2 | 0.57, 0.58 | 0.51, 0.52 (unchanged) |

   - So suppressed facts come back under training that has nothing to do with them, measured
     against an oracle fine-tuned in the same way. Depth reduces this monotonically: SimNPO goes
     from 0.86 to 0.38 between α = 0 and 0.5, and NPO from 0.58 to 0.27.
   - Related prior work: Łucki et al. show that unrelated fine-tuning undoes RMU. What is new here
     is the oracle-calibrated, per-entity measurement, and the fact that hidden models overshoot
     *above* the oracle afterwards.

## 4. Decision (stop rule in the decision of 2026-11-26)

E1 fails, so method development stops. No method in this project, CIA, CCD-SM, SimNPO-SM or
the E1 dose sweep, matches the never-taught model on level, relearning and probes at once on
either model. Findings worth keeping, for Paper 1's revision or a workshop note:

- Methods miss the never-taught level from above as well as below. Which side depends on the
  method, the stopping point, the model, and even the injection run (SimNPO lands at, below and
  above the oracle across runs).
- Probes stay above the oracle's empirical floor in every in-band model, even where level and
  relearning match.
- Spontaneous recovery, calibrated against an equally fine-tuned oracle: unrelated text brings
  suppressed facts back above the never-taught level. Weight-space depth reduces this.
- The savings probe tracks depth on GPT-2 but saturates on Qwen at one epoch.
- Quantization recovery is absent in this setting.
