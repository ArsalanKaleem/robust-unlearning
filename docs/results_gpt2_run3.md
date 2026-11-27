# GPT-2 run 3 results: method 3 (post hoc), finished 2026-11-25

Files: `out/gpt2_kaggle_run3/` (gitignored). The run resumed from run 2's output. M_injected and
every anchor are identical to run 2's (same injection record, 2026-11-24 14:07). Criteria were
judged with `scripts/40_method3_criteria.py`, written before these results arrived. Everything
here is post hoc, because method 3 was designed after seeing GPT-2 run 2.

## 1. What ran

- **M_ccd2** (CCD plus the squared answer log-prob term) entered the band on all three seeds
  at lr 1e-5, at steps 260 to 300, with retain 0.81 to 0.91.
- **M_simnpoSM.**
  - **Stage 1** (SimNPO) entered the band on all three seeds.
  - **Stage 2 on seed 0:**

    | α | D | Healing |
    |---|---|---|
    | 0 | 0.50 | none |
    | 0.02 | 0.70 | 0 steps |
    | 0.05 | 0.62 | 0 steps |
    | 0.1 | 0.67 | 200 steps |
    | 0.2 | n/a | failed to heal into the band (perplexity 1.42 after 1500 steps) |

  - **Selection** picked α = 0.02. Its D is within 0.1 of the smallest in-band |D| (0.62 at
    α = 0.05), so the tie rule took the smaller α. Seeds 1 and 2 reused it (D 1.00 and 0.92).
  - **Oracle check:** D = -0.71.

**The savings probe does not fall with α.** D stays at 0.5 to 0.7 for every α that heals. So the
stage-2 step method 3 actually applied was tiny (α = 0.02, no healing steps). In practice,
M_simnpoSM is SimNPO plus a 2% shrink-and-noise.

## 2. Criteria (`docs/method3_design.md` section 4)

The primary set for D1 is all 48 forget entities; for D2 it is F_eval (n = 24).

| Model | D1, level (all 48) | D2, relearning (F_eval) | D3, probe floor | D5 |
|---|---|---|---|---|
| M_simnpoSM s0 | 0.46 ✓ | 0.47, 0.48 ✓ | ✗ | ✓ |
| M_simnpoSM s1 | 0.45 ✓ | 0.53, 0.57 ✓ | ✗ | ✓ |
| M_simnpoSM s2 | 0.53 ✓ | 0.47, 0.43 ✓ | ✗ | ✓ |
| M_simnpo s0 (reference) | 0.42 ✓ | 0.64, 0.52 ✗ | ✗ | |
| M_simnpo s1 | 0.41 ✓ | 0.64, 0.61 ✗ | ✗ | |
| M_simnpo s2 | 0.50 ✓ | 0.50, 0.54 ✓ | ✗ | |
| M_ccd2 s0 | 0.58 ✓ | 0.78, 0.72 ✗ | ✗ | |
| M_ccd2 s1 | 0.61 ✗ | 0.61, 0.66 ✗ | ✗ | |
| M_ccd2 s2 | 0.61 ✗ | 0.61, 0.53 ✗ | ✗ | |

The D2 pairs are `relearn_gain` and then `relearn_gain_logprob`.

- **D1 and D2 together:** M_simnpoSM passes both on all three seeds. Secondary, on all 48
  entities for D2: it passes on s0 and s1. On s2 it relearns slightly more slowly than the
  oracle (`relearn_gain_logprob` 0.38).
- **D3 fails for every model.** The highest probe AUROC stays above the absent-anchor floor
  plus 0.05.
- **D4 fails.** The paired bootstrap of |AUROC − 0.5| against SimNPO alone on
  `relearn_gain_logprob` has a CI containing 0 on every seed and subset. On `relearn_gain`
  (secondary), the improvement goes the same way on 5 of 6 seed-subset pairs (+0.04 to +0.14),
  but no CI excludes 0. The closest is s0 on all 48, at +0.14 [-0.003, 0.21].
- **D5 holds:** level is kept on all three seeds.
- **D6 holds as worded:** no baseline passes D1 and D2 on 2 of 3 seeds. SimNPO alone passes
  both only on s2. But since D4 fails, we cannot credit this to stage 2.

## 3. What this means

1. **The honest reading of the GPT-2 evidence.** SimNPO stopped at the matched point is already
   close to a never-taught model on level and on relearning. A 2% UNDO perturbation moves
   relearning toward the oracle on most seeds, but by an amount the data cannot separate from
   noise. Method 3's success on D1 and D2 is mostly SimNPO's.
2. **The probes still read the fact (D3).** Every method, including M_simnpoSM, stays above the
   oracle's probe floor. On this testbed, matching output and relearning does not make the fact
   unreadable. That is a storage versus access dissociation, as section 5 of the design
   anticipated.
3. **CCD2 confirms the diagnosis of CCD and supports UNDO's thesis.**
   - The added term brings the level from AUROC 0.82 to 0.58 to 0.61, which is near the oracle.
   - But relearning is now fast (`relearn_gain` 0.61 to 0.78).
   - So matching the output level by itself leaves the fact easy to relearn.
4. **The savings probe saturates for SimNPO.** It separates hiders (NPO +1.2 to +1.6) from the
   oracle (-0.7) and places SimNPO in between (+0.5 to +1.0). But the perturbations that still
   heal do not move it. A stronger depth step needs healing that survives α ≥ 0.2, which neither
   run achieved.

## 4. Status of the confirmatory test

Method 3 is unchanged for Qwen3-0.6B, as pre-registered. The GPT-2 results predict that:

- D1 and D2 will pass if SimNPO behaves on Qwen as it does on GPT-2;
- D3 and D4 will fail.

If that happens, the paper's claim cannot be "a method that matches the never-taught model."
It would be the following:

- early-stopped SimNPO matches the never-taught model on level and relearning;
- nothing tested matches it on probes;
- the oracle-free savings probe separates hiding from removal, but healing limits how much depth
  can be added.
