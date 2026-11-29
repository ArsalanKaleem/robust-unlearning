# Method 5 (XCD) on SmolLM2-360M (Kaggle T4, 2026-11-29)

Files: `out/smol_m5/` (gitignored). Design and stop rule: `docs/method5_design.md`. The run was
self-contained, with the held-out attacks on. Every model entered the band at lr 1e-5.

## 1. Verdict: the primary question fails, so the stop rule applies

The primary question asks whether M_xent brings both relearning measures into [0.40, 0.60] on at
least 2 of 3 seeds. It does not: no seed passes both.

AUROC is against M_oracle_s0, with 95% CIs.

| Model | Relearn gain | Relearn log-prob gain | Strong attack (log-prob) | Paraphrase attack | Retain-only fine-tune | Level |
|---|---|---|---|---|---|---|
| Oracle s1 | 0.53 | 0.42 | 0.52 | 0.44 | 0.46 | |
| Oracle s2 | 0.52 | 0.48 | 0.51 | 0.43 | 0.48 | |
| CCD2 s0 to s2 (control) | 0.68, 0.68, 0.67 | 0.62, 0.69, 0.65 | 0.60, 0.63, 0.58 | 0.48 to 0.56 | 0.79, 0.78, 0.76 | 0.52, 0.50, 0.41 |
| **M_xent s0** | 0.70 ✗ | 0.60 ✓ | 0.55 | 0.43 | 0.77 | 0.43 |
| **M_xent s1** | 0.62 ✗ | 0.67 ✗ | 0.65 | 0.52 | 0.74 | 0.38 |
| **M_xent s2** | 0.61 ✗ | 0.56 ✓ | 0.57 | 0.45 | 0.69 | 0.39 |
| M_xentNP | 0.62 to 0.65 | 0.58 to 0.69 | | | | 0.39 to 0.40 |
| M_xentB (CMCU proxy) | 0.62 to 0.63 | 0.58 to 0.73 | | | | 0.38 to 0.42 |
| NPO s0 | 0.63 | 0.86 | 0.65 | 0.80 | 0.28 | 0.02 |
| M_k24 (suppressed) | 0.70 | 0.77 | 0.71 | 0.72 | 0.45 | 0.20 |

**Paired bootstrap of the improvement over CCD2** (closer to 0.5):

| Seed | `relearn_gain` | `relearn_gain_logprob` |
|---|---|---|
| s0 | -0.01 | +0.02 |
| s1 | +0.06 | +0.02 |
| s2 | +0.06 | +0.10 |

Every CI contains 0; the closest is s2 at +0.10 [-0.007, 0.18].

## 2. What it shows

1. **Cross-entity invariance helps a little, not enough.** Relearning moves slightly toward the
   oracle on 5 of 6 seed-measure pairs. The shift is not significant, and only one seed comes
   close (s2: 0.61 and 0.56).
2. **Neither the projection nor the WikiText adversary changes this.** M_xentNP and the CMCU proxy
   (M_xentB) land in the same place.
3. **The level drifts slightly low** (0.38 to 0.43, against 0.41 to 0.52 for CCD2), because the
   outer level term at the attacked weights pushes B's answers a little further down.
4. **A second leak:** retain-only fine-tuning restores the forget facts for the calibrated
   methods (CCD2 0.76 to 0.79; XCD 0.69 to 0.77), but not for NPO (0.28) or the suppressed anchor
   (0.45). A model whose output level matches the oracle, without its storage, gets its facts
   back under benign fine-tuning on retain data alone, the effect Siddiqui et al. report for
   vision. Over-suppressing methods hide this.

## 3. Decision

The stop rule of `docs/method5_design.md` applies: method development ends, and the paper is
written. The shared-suppression-gate account explains why every method relearns too fast. A
calibrated output level is reachable on two model families, but relearning, and now retain-only
fine-tuning, still separate every post-hoc method from a never-taught model.
