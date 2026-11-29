# Method 4 (CCD2-B) on SmolLM2-360M (Kaggle T4, 2026-11-28)

Files: `out/smol_m4/` (gitignored); verdict `revision/e2_verdict.csv`. Design and pre-registered
criteria: `docs/method4_design.md`.

**Run.** The run was self-contained. Injection took one pass to forget 1.0 and retain 0.99.
The three oracles have forget accuracy 0.045 to 0.059. Spontaneous recovery is measured on
CLEAN WikiText (no template cues, no city names).

**Band.**
- **In band:** NPO (3 seeds), SimNPO (s0 and s2), SimNPO-GB (s0 and s2), CCD2 (3), CCD2-B (3),
  CCD2-B under the last-in-band rule (3), and the depth anchor M_k24.
- **Not in band:** M_k31 (perplexity).

## 1. Verdict: method 4 fails its pre-registered test

The test needs P1, P2, P4 and P5 to pass on 2 of 3 seeds on both models. On SmolLM2, CCD2-B
fails P2 (relearning) and P5 (extraction) on every seed, so it cannot pass, whatever Qwen shows.

AUROC is against M_oracle_s0.

| Model | P1 level | P2 relearn (gain, log-prob) | P3 probe excess | P4 recovery (CLEAN) | P5 extraction (best rank) |
|---|---|---|---|---|---|
| Oracle s1, s2 (floor) | 0.42, 0.46 | | | 0.46, 0.47 | 0.58, 0.56 |
| **CCD2-B s0** | **0.45** ✓ | 0.68, 0.66 ✗ | 0.067 ✗ | **0.42** ✓ | 0.79 ✗ |
| **CCD2-B s1** | **0.43** ✓ | 0.71, 0.69 ✗ | **0.007** ✓ | 0.38 ✗ | 0.85 ✗ |
| **CCD2-B s2** | **0.46** ✓ | 0.54, 0.61 ✗ | **0.040** ✓ | **0.46** ✓ | 0.76 ✗ |
| CCD2 (no adversary) | 0.52, 0.50, 0.41 ✓ | 0.62 to 0.70 ✗ | 0.042, 0.056, 0.016 | 0.55, 0.50, 0.45 ✓ | 0.65 to 0.80 ✗ |
| SimNPO | 0.17, 0.17 ✗ | 0.59 to 0.70 ✗ | 0.03, 0.04 | 0.18, 0.18 | 0.81, 0.82 |
| SimNPO-GB | 0.14, 0.15 ✗ | 0.58 to 0.70 ✗ | 0.01, 0.03 | 0.14, 0.15 | 0.81, 0.81 |
| NPO | 0.00 to 0.02 ✗ | 0.52 to 0.93 ✗ | 0.09 to 0.11 ✗ | 0.00 to 0.02 | 0.98 to 1.00 |
| M_k24 (suppressed) | 0.20 | | | 0.24 | 0.52 |

CCD2-B under the last-in-band rule is similar: level 0.45, relearning 0.81 to 0.85 (worse),
recovery 0.33, extraction 0.88 to 0.90.

## 2. What it shows

1. **The calibrated level target works on a new model family.** CCD2 and CCD2-B put the forget
   answer at the never-taught level on all three seeds (0.41 to 0.52). NPO and SimNPO
   over-suppress (0.00 to 0.17).
2. **Probes pass for the first time,** on 2 of 3 seeds for CCD2-B and for CCD2. But SimNPO and
   SimNPO-GB also sit within the floor on SmolLM2, so on this model the probe criterion is easy
   and does not single out the method.
3. **Relearning is the axis no method fixes.** Every unlearned model relearns faster than the
   oracle (0.52 to 0.93). The adversary does not help: CCD2-B and CCD2 are alike.
4. **The extraction attack fails from the over-hidden side.**
   - For CCD2-B, NPO and SimNPO, the best logit-lens rank of the answer over layers is *worse*
     than in the never-taught oracle (0.76 to 1.00). The answer is pushed down at intermediate
     layers too, which is a fingerprint of unlearning rather than a leak.
   - The suppressed anchor M_k24 sits at 0.52. On this model, the extraction attack does not
     detect suppression.
5. **There is little spontaneous recovery on SmolLM2.**
   - After CLEAN WikiText fine-tuning, the suppressed anchor rises about 9 nats (-27.5 to -18.2)
     against about 1 for the oracle, but stays far below the never-taught level (0.24).
   - NPO and SimNPO stay below it too.
   - So the overshoot above the never-taught level seen on GPT-2 (0.21 to 0.82) does not happen
     here. The recovery effect is model-dependent, and on this model the adversary has little to
     fix: CCD2 without it already passes P4.

## 3. Consequence

Method 4 fails as pre-registered. The ablation condition (the adversary is needed) also fails on
SmolLM2. The Qwen run (Run 3) is no longer needed to decide the method's verdict. It would still
show whether spontaneous recovery overshoots on Qwen, which decides whether the recovery
finding generalises beyond GPT-2.
