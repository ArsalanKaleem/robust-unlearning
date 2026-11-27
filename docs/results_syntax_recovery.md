# Syntax-controlled spontaneous recovery (Kaggle T4, 2026-11-27)

The test is `scripts/43_syntax_recovery.py`, prompted by Yoon et al., "Rethinking Benign
Relearning: Syntax as the Hidden Driver of Unlearning Failures", ICLR 2026, arXiv 2602.03379.
It was run on a fresh GPT-2 build: injection, oracles and the depth anchor k9, all built in the
run (`--save-models`). The NPO arm is missing, because no NPO model was saved within the time
budget.

## Corpora

Three corpora of equal size (2408 chunks of 64 tokens each) were built from WikiText-103
sentences:

- **ALL:** every sentence.
- **CLEAN:** no template cue (born, grew up, birthplace, childhood, hometown, lived in, raised,
  native of) and none of the 12 city names.
- **MATCH:** only sentences that contain a cue or a city name.

Only 2.1% of WikiText sentences match.

## Result

Each model was fine-tuned for 300 steps (AdamW, lr 2e-5, batch 8). AUROC compares each model's
forget answers with the oracle's after the oracle was fine-tuned on the same corpus.

| Model | Corpus | AUROC before | AUROC after (95% CI) | Mean shift, model | Mean shift, oracle |
|---|---|---|---|---|---|
| M_k9_s0 (suppressed anchor) | CLEAN | 0.21 | **0.82** [0.74, 0.89] | +23.1 nats | +5.7 |
| M_k9_s0 | MATCH | 0.21 | 0.94 [0.89, 0.98] | +23.6 nats | +6.1 |

Raw levels:

- **M_k9:** -25.4 nats before; -2.3 nats after CLEAN and -1.8 after MATCH.
- **Oracle on CLEAN:** -10.5 nats before.
- **Oracle on MATCH:** -10.5 to -4.4 nats.

## Reading

1. **The recovery is not explained by syntax.** On text with no template cues and no city names,
   the suppressed anchor goes from far below the never-taught level (0.21) to well above it
   (0.82). The CI excludes 0.5.
2. **Syntax adds to it.** MATCH text recovers more (0.94), consistent with Yoon et al., but most
   of the effect is already there without any syntactic overlap.
3. **The oracle also moves up** (+5.7 nats), presumably as general fine-tuning lifts the city
   tokens. The hidden model moves four times as far, which is why calibrating against an equally
   fine-tuned oracle matters.

**Limits:**

- one suppressed model and one seed, with no NPO arm;
- the CLEAN filter works on keywords and city names, so it cannot rule out deeper structural
  similarity;
- GPT-2 Small only.

The E1 result (NPO 0.16 → 0.58 on unfiltered WikiText) and the E2 result (the benign adversary
brings recovery to the oracle level) are consistent with it.
