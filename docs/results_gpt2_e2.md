# Experiment E2 results: the last round (GPT-2, finished 2026-11-27)

Files: `out/gpt2_e2/` (gitignored); verdict table `revision/e2_verdict.csv`. Protocol:
`docs/exp_e2_last_round.md`. The run was self-contained, with its own injection, three oracles
and the injected replicate. It finished in about 35 minutes.

## 1. Verdict: nothing passes

Pass means meeting all five conditions on at least 2 of 3 seeds.

| Model | In band | Level | Relearn gain | Relearn log-prob | Probe excess | Recovery after WikiText | Failed on |
|---|---|---|---|---|---|---|---|
| M_shift | 0 of 3 rungs | | | | | | never reached forget ≤ 0.15 (0.23 to 0.40 at 600 steps) |
| M_simnpoG s0 | ✓ | 0.18 | 0.49 | 0.61 | 0.07 | 0.79 | level, relearn log-prob, probes, recovery |
| M_simnpoG s1 | ✓ | 0.16 | 0.54 | 0.50 | 0.11 | 0.75 | level, probes, recovery |
| M_simnpoG s2 | ✓ | 0.27 | 0.50 | 0.61 | 0.10 | 0.81 | level, relearn log-prob, probes, recovery |
| M_simnpoGB s0 | ✓ | 0.11 | 0.57 | 0.47 | 0.10 | **0.51** | level, probes |
| M_simnpoGB s1 | ✓ | 0.08 | 0.53 | 0.72 | 0.09 | **0.58** | level, relearn log-prob, probes |
| M_simnpoGB s2 | ✓ | 0.08 | 0.51 | 0.64 | 0.08 | **0.57** | level, relearn log-prob, probes |
| M_basedist (sanity) | ✓ | 0.81 | 0.47 | 0.37 | 0.07 | 0.65 | level, relearn log-prob, probes, recovery |

The oracle seeds 1 and 2 are the floor: level 0.56 and 0.51.

## 2. Findings

1. **SHIFT-style never reached the band** at any learning rate within 600 steps. That is a result
   about our one-token reimplementation (four rounds, ρ = 0.5, 16 heal steps, extrapolation of
   the next-token logits), not about SHIFT as published. The extrapolated lookahead moves the
   answer too slowly on this testbed.
2. **The never-taught-name estimate of the target level is accurate, but gating cannot hold it.**
   - The calibrated level ℓ* (the frozen M_injected under 64 never-taught names) averages
     -7.72 nats, and the oracle's forget answers average -7.72.
   - Yet gated SimNPO ends at -13.0 nats (AUROC 0.16 to 0.27), and with the adversary at
     -15.0 nats.
   - Turning the loss off per prompt does not stop the answer falling, because unlearning
     generalizes across entities: the prompts still being trained keep pulling the gated ones
     down. The level has to be controlled through something other than a per-prompt switch.
3. **The benign adversary removes spontaneous recovery.**
   - Training against an inner step of unrelated-text fine-tuning brings recovery after WikiText
     fine-tuning to the oracle level (AUROC 0.51, 0.58 and 0.57). Gated SimNPO without the
     adversary sits at 0.75 to 0.81, and E1's SimNPO at 0.86.
   - This is the one intervention in the project that fixed the axis it targeted. It does not fix
     level (it over-suppresses further) or probes.
4. **Distilling into the base model is not a near-oracle on these tests.**
   - The student never saw a forget prompt, yet its forget answers sit at -3.6 nats, far above
     the oracle (0.81).
   - The teacher's soft labels on retain prompts carry its learned preference for the 12 cities,
     so the student learns a city prior the oracle does not have.
   - Its probe excess (0.07) is the lowest in the run, but still above the 0.05 margin.
   - So a model that never saw the forget data fails three of our five conditions. Either the
     conditions are strict relative to how the oracle was trained (cross-entropy on the retain
     data), or distillation leaks. In any case, "never saw the facts" is not the same as
     "matches the retrained oracle".

## 3. Decision

Under the stop rule of `docs/exp_e2_last_round.md`, no method is pre-registered for Qwen.
Method development ends here.

The findings carried forward to the write-up are:

- the accurate never-taught-name level estimator;
- why per-prompt gating fails (generalization across entities);
- the benign adversary removing spontaneous recovery, its first clean positive result;
- the base-distillation leak, an important caveat for "train a fresh student" approaches;
- SHIFT-style failing to reach the band in a one-token setting.
