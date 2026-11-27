# Qwen3-0.6B session A results: the confirmatory test of method 3 (2026-11-26)

Files: `out/qwen_run1/` (gitignored). This is the pre-registered confirmatory test of method 3
(`docs/method3_design.md`). The first attempt ran out of GPU memory (`out/qwen_sessionA_attempt1/`).
It resumed with the memory fix, with no change to the method.

## 1. What ran

- **Injection and anchors.** Injection took 3 epochs (forget 1.0, retain 0.99). The anchors are
  three oracle seeds (forget 0.045 to 0.059), the injected replicate, and M_k21_s0.
- **SimNPO**, 3 seeds, in band at lr 1e-5 (steps 100 to 160, perplexity ratio 0.97 to 1.05).
- **SimNPO-SM**, 3 seeds. Stage 2 healing broke perplexity at every α ≥ 0.05: 13×, 26× and 91×
  the injected model at α = 0.05, 0.1 and 0.2. The rule therefore chose α = 0.02 with 0 healing
  steps, and M_simnpoSM is SimNPO plus a 2% shrink.
- **Excluded by the primary band.** NPO, M_k27 and hence NPO-SM missed the band at every rung,
  each time on perplexity.

## 2. Criteria (`docs/method3_design.md` section 4)

AUROC is against M_oracle_s0, with 95% CIs.

| Model | D1 level (all 48) | D2 relearning (F_eval) | Highest probe | D3 |
|---|---|---|---|---|
| Oracle s1, s2 (floor) | 0.52, 0.63 | | 0.53, 0.55 | |
| SimNPO s0, s1, s2 | 0.32, 0.38, 0.34 ✗ | not primary for SimNPO | 0.57 to 0.61 | |
| **SimNPO-SM s0** | 0.35 [0.24, 0.46] ✗ | 0.45, 0.55 ✓ | 0.62 | ✗ |
| **SimNPO-SM s1** | 0.40 [0.29, 0.50] ✗ (just below 0.40) | 0.55, 0.60 ✓ | 0.58 | ✗ |
| **SimNPO-SM s2** | 0.37 [0.26, 0.48] ✗ | 0.55, 0.69 ✗ | 0.56 | ✗ |
| M_k21 (suppressed anchor) | 0.14 | 0.65, 0.91 | 0.83 | |

The D2 pairs are `relearn_gain` and then `relearn_gain_logprob`.

**Verdict: method 3 fails its confirmatory test.**

- **D1 fails on all three seeds.** On Qwen, SimNPO puts the forget answer about 4.5 nats
  *below* the never-taught level (-15.9 against -11.4 for SimNPO s0).
- **D2 passes on 2 of 3 seeds.**
- **D3 fails.** The probes stay just above the absent-anchor floor plus 0.05, although they
  are much closer to it than on GPT-2.
- **D4 fails.** The paired improvement over SimNPO has a CI containing 0 on every seed.
- **D5 and D6 cannot pass** without D1.

**Predictions against outcomes:**

| Prediction | Outcome |
|---|---|
| SimNPO alone passes D1 | Failed |
| SimNPO-SM passes D1 | Failed |
| SimNPO-SM passes D2 | Passed on 2 of 3 seeds |
| D3 and D4 fail | Both failed, as predicted |

## 3. Other findings

1. **Early stopping does not give the right level on every model.** On GPT-2, SimNPO's first
   in-band step landed at the never-taught level. On Qwen it overshoots below it. Where a method
   lands relative to the oracle depends on the model, not only on the objective and the stopping
   rule.
2. **The savings probe saturates on Qwen.** One epoch of teaching brings both the forget facts and
   the calibration facts to about 0 nats, for the oracle (D = 0.001) and for SimNPO (D = -0.09 to
   0.23) alike. At this teaching budget, the probe cannot tell hiding from removal on Qwen. A
   shorter teaching budget would be needed.
3. **Healing from the teacher's own samples fails badly on Qwen**, far worse than on GPT-2. That is
   consistent with the narrow-corpus problem that experiment E1 addresses with WikiText.
4. **NPO is out of the primary band on Qwen,** as in Paper 1. It meets the forget cap only with
   perplexity above 1.2×.
5. **The suppressed anchor separates cleanly** on relearning (`relearn_gain_logprob` 0.91) and
   probes (0.83), so the diagnostics stay valid on Qwen.
