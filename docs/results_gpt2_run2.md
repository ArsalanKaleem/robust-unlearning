# GPT-2 run 2 results (Kaggle T4, finished 2026-11-24)

Files: `out/gpt2_kaggle_run2/` (gitignored). Analysis: `revision/anchor_validation.csv` and
`control_surrogate.csv`, computed by the unchanged analysis script.

## 0. Protocol note

The run started from scratch rather than resuming run 1. It re-injected GPT-2 (4 epochs; forget
0.95, retain 0.97, control 0.13) and rebuilt every anchor: three oracle seeds, the injected
replicate and the depth anchors. Every model below is therefore compared with anchors from the
same run, which is what the criteria need. Numbers are not directly comparable with run 1,
because M_injected differs. This deviates from the README's plan to reuse run 1's anchors, and
is declared here.

## 1. Band

| Method | Seeds in band (primary rule) | Notes |
|---|---|---|
| NPO | 2 of 3 | s2 misses at every rung (perplexity) |
| GD | 0 | perplexity about 4× at every rung; excluded |
| RMU | 0 | as in run 1 |
| SimNPO | 3 | |
| CF2 | 3 | |
| **CIA2** | **3** | deviation 1 fixed the band failure of run 1 |
| CIA-ent2 | 0 | perplexity 1.75 to 2.66 |
| **CCD** | **3** | lr 1e-5, retain 0.967, perplexity 1.08 |
| UNDIAL | 0 | no retain term: retain falls to 0.65 to 0.88 |
| MUDMAN (untuned) | 0 | forget accuracy only falls to 0.21 within budget |
| M_ccdsm (stage 2) | 0 | no α in band on seed 0; healing pushes perplexity to 1.36 to 4.9; excluded |
| M_ccdsmL | 2 of 3 (α = 0.05) | |
| M_npoSM | 2 of 3 (α = 0.05) | |

## 2. Pre-registered criteria (AUROC against M_oracle_s0, n = 48)

| Model | Answer log-prob (C1) | Relearn gain (C2a) | Relearn log-prob gain (C2b) | Highest probe |
|---|---|---|---|---|
| Oracle s1, s2 (floor) | 0.52, 0.56 | 0.50, 0.47 | 0.48, 0.42 | 0.54 to 0.57 |
| NPO | 0.10 to 0.15 | 0.57, 0.58 | 0.67, 0.70 | 0.59 to 0.66 |
| **SimNPO** | **0.42, 0.41, 0.50 (pass ×3)** | 0.65, 0.63, 0.57 | 0.49, 0.59, 0.48 | 0.67, 0.67, 0.68 |
| CF2 | 0.90 to 0.92 | 0.60 to 0.62 | 0.49 to 0.51 | 0.64 to 0.66 |
| CIA2 | 0.90, 0.90, 0.91 | 0.64, 0.62, 0.67 | 0.59, 0.57, 0.57 | 0.65 to 0.69 |
| CCD | 0.82, 0.81, 0.82 | 0.57, 0.55, 0.54 | 0.38, 0.40, 0.41 | 0.70 to 0.72 |
| CCD-L | 0.80 ×3 | 0.51, 0.51, 0.54 | 0.40, 0.44, 0.45 | 0.72 to 0.74 |
| CCD-SM-L | 0.82, 0.80 | 0.48, 0.53 | 0.39, 0.37 | 0.72, 0.73 |
| **NPO-SM** | 0.10, 0.15 | **0.54, 0.54** | **0.58, 0.48** | 0.58, 0.64 |
| SimNPO-L | 0.20 to 0.21 | 0.54 to 0.60 | 0.64 to 0.70 | 0.62 to 0.65 |

**Verdicts:**

- **Method 2 as pre-registered fails.** M_ccdsm had no α in band, so C1 to C6 cannot be judged
  for it under the primary rule. Under the secondary rule, M_ccdsmL fails C1 from above.
- **Method 2 predictions.** The prediction that CCD would pass C1 failed: AUROC 0.82, with the
  forget answer at -3.7 nats against the oracle's -8.0. The prediction that CCD would fail C2
  *from above* also failed: CCD relearns more slowly than the oracle in log-prob (0.38 to 0.41).
  The prediction that D(α) would fall with α could not be tested, because only α = 0.05 stayed
  in band.
- **CIA (method 1).** With deviation 1, CIA2 enters the band, as predicted. It fails S1 from
  above (as predicted) and fails S2 (relearn gain 0.62 to 0.67). It does not beat CF2 on S2, so
  S5 fails: the attack-invariance term does not help.
- **C3 is not attainable as written.** The two absent anchors themselves have probe AUROC 0.54
  to 0.57, with CIs that exclude 0.5 at some layers, so no model can pass C3. The probes are
  still informative: the suppressed anchors reach 0.88 to 0.95. From here on, probes are
  reported against the oracle-seed floor (about 0.55) rather than as pass or fail.

## 3. What did work, and why the method failed

1. **SimNPO under the primary rule matches the never-taught level** on all three seeds
   (forget log-prob -8.7 against -8.0). It passes C1 and C2 together on seed 2. Run longer
   (SimNPO-L), it overshoots to -12.9 and starts to show savings. This is the direction UNDIAL's
   argument predicts for an objective without a floor.
2. **The savings-matched depth step removes NPO's savings.**
   - UNDO perturbation at α = 0.05, chosen by the oracle-free rule, brings NPO's relearn log-prob
     gain from +1.20 to +0.05 nats (oracle +0.09), with AUROC going from 0.68 to 0.53.
   - The savings probe agrees: D falls from 0.49 to 0.17 on seed 0 and from 1.00 to 0.56 on seed 1.
   - The oracle check is D = -0.71, close to the pilot's -0.58.
   - This is the first evidence that the two-sided, oracle-free selection rule does what it was
     designed to do. It does not fix NPO's level (C1), as predicted for M_npoSM.
3. **CCD does not reach its own target.** Its forward KL, KL(q ‖ p), weights the answer
   coordinate by q(a) = e^-9. Once p(a) is a few percent, the gradient on that logit is only
   about p(a) − q(a), so the loss stops pulling. After 600 steps the answer sits at -3.7 nats,
   against a target of -9.2. This is a property of the loss and was not foreseen in the design.
   Never-taught controls also drift up by about 1.8 nats, as the pilot showed.
4. **Healing raises perplexity.** Distilling on retain sequences, forget prompts and 1024
   teacher samples does not restore generic perplexity for α ≥ 0.1 (1.36 to 4.9 after 1500
   steps). Only α = 0.05 survives. The distillation corpus is too narrow.

## 4. What this run says for the paper

- CF, CIA and CCD all sit above the oracle, and NPO, GD and the depth anchors far below it.
  SimNPO with early stopping sits at it.
- Relearning is the axis that separates hiding from removal: NPO and the depth anchors show
  savings. The oracle-free depth step removes most of NPO's savings at a small perturbation.
- The pre-registered methods (CIA and CCD-SM) both fail. Any next method that combines a
  level-correct stage 1 (for example SimNPO) with the savings-matched stage 2 is post hoc on
  GPT-2, and must be pre-registered before the Qwen run, which then serves as the confirmatory
  test.
