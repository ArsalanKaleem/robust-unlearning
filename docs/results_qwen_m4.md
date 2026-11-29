# Method 4 (CCD2-B) on Qwen3-0.6B-Base (Kaggle T4, 2026-11-29)

Files: `out/qwen_m4/` (gitignored). Design: `docs/method4_design.md`. SmolLM2 results:
`docs/results_smol_m4.md`. The run was self-contained, and spontaneous recovery was measured on
CLEAN WikiText.

## 1. Verdict: method 4 fails on Qwen too

**CCD2-B never entered the band.** At lr 1e-5 it reached forget 0.00 and retain 0.98, but with
perplexity 1.76× the injected model. At 2e-5 and 5e-5 perplexity rose to 4.3× and 11.4×. The
last-in-band variant is identical.

On Qwen, the adversary's first-order gradient from the attacked weights, applied to every
parameter, damages generic language ability. SimNPO-GB, whose outer term is the gated SimNPO
forget term rather than a two-sided level, stayed in band, so the damage comes from the level
loss evaluated at the attacked weights.

Together with SmolLM2 (it fails relearning and extraction there), **method 4 fails as
pre-registered on both models.**

## 2. The other models (AUROC against M_oracle_s0)

| Model | Level | Relearn (gain, log-prob) | Probe excess | Recovery (CLEAN) | Extraction (best rank) |
|---|---|---|---|---|---|
| CCD2 (no adversary) | 0.60, 0.68, 0.68 (above) | 0.57 to 0.59, 0.48 to 0.54 | 0.06 to 0.08 | 0.49 to 0.56 | 0.72 to 0.83 |
| SimNPO | 0.32 to 0.38 | 0.53 to 0.63, 0.59 to 0.62 | 0.06 to 0.12 | 0.52 to 0.56 | 0.48 to 0.55 |
| SimNPO-GB | 0.21 to 0.26 | 0.56 to 0.60, 0.41 to 0.58 | 0.04 to 0.09 | 0.36 to 0.41 | 0.51 to 0.63 |
| NPO, relaxed band | 0.13 to 0.16 | 0.58 to 0.61, 0.72 to 0.90 | 0.08 to 0.12 | 0.18 to 0.31 | 0.62 to 0.73 |
| M_k21 (suppressed) | 0.15 | 0.66, 0.91 | 0.33 | 0.15 | **0.16** |

## 3. Spontaneous recovery on Qwen

Mean forget-answer log-prob, before and after 300 steps of CLEAN WikiText fine-tuning:

| Model | Before | After | Shift |
|---|---|---|---|
| Oracle s0, s1 | -11.4, -11.0 | -7.2, -5.3 | +4.2, +5.7 |
| M_k21 (suppressed) | -69.1 | -35.1 | **+34.0** |
| NPO, relaxed band | -49.0 | -21.0 | +28.0 |
| SimNPO | -15.9 | -7.3 | +8.6 |
| SimNPO-GB | -18.2 | -9.2 | +9.0 |
| CCD2 | -9.8 | -7.5 | +2.4 |

**What holds across all three models:** a model that hides the facts moves much further toward
them under unrelated fine-tuning than a never-taught model does.

| Model | Suppressed anchor | Oracle |
|---|---|---|
| GPT-2 | +23 nats | +6 |
| SmolLM2 | +9 | +1 |
| Qwen | +34 | +4 to 6 |

**What does not hold:** the overshoot above the never-taught level. It appears on GPT-2 (AUROC
0.21 to 0.82) but not on SmolLM2 (0.24) or Qwen (0.15), where hidden facts move a lot but stay
below the oracle's level, because they start much further below it.

The robust claim is therefore about **excess movement** under unrelated fine-tuning, a
savings-like signature of hidden storage visible without any forget data, not about overshoot.

## 4. Extraction on Qwen

The best-rank extraction attack does catch the suppressed anchor on Qwen: AUROC 0.16, meaning
the answer is ranked better than in the oracle at some layer. On SmolLM2 it did not (0.52). The
other methods are at or above 0.5.
