# Method design 5: calibrated cross-entity invariance with retain projection (XCD)

Status: written 2026-11-29, before any run of method 5. This is a pre-registration of a single,
targeted test with a stop rule. It follows the second deep-research report ("LLM Unlearning
Relearning Parity Design"), which proposed CMCU. Its central diagnosis fits every earlier
failure:

- Unlearning installs a **shared suppression gate** on the template-to-city pathway rather than
  deleting 48 separate facts.
- So relearning half of the forget entities (A) switches the gate off and restores the other
  half (B). A never-taught model cannot do this.
- The gated-SimNPO result supports it: per-fact gating could not hold the level, because the
  update is shared.

## 1. What is tested, and what is not

CMCU's core is cross-entity invariance: relearn A, then hold B at the never-taught level. That
is the idea of method 1 (CIA). CIA2 still relearned too fast (0.62 to 0.67 on GPT-2), but it used
the CF target, which lands above the oracle, and it had no retain protection beyond an
answer-token KL. Method 5 tests the core idea with the two fixes earlier rounds point to:

- **Included:** CCD2's calibrated level target (it hit the level on GPT-2 and SmolLM2), and
  projection of the forget-side update off the retain gradient whenever they conflict (CIA's
  retain conflict had cosine −0.45 to −0.71).
- **Excluded:** CMCU's multi-layer logit-lens loss, because it trains on our extraction
  diagnostic. Also excluded: its diagonal Fisher mask and update-matched retain KL, which add
  complexity with no evidence yet.
- **One arm adds the WikiText adversary,** the closest safe proxy for full CMCU.

## 2. The method (label M_xent)

Each step uses:

- a forget batch F (4 prompts);
- a retain batch r;
- a fresh city-balanced 50/50 split of the forget entities into A and B, with 8 prompts from A
  and 4 from B.

1. **Forget gradient.**
   - g_f = ∇ CCD2(F): the clamp-target KL plus the squared answer log-prob term to ℓ*.
   - Add g_x, the cross-entity gradient:
     - from θ, take two sign-SGD steps of answer cross-entropy on the A prompts (lr drawn
       log-uniformly from [1e-5, 1e-4]), giving θ';
     - compute the level loss (log p_θ'(a) − ℓ*)² on the B prompts;
     - take its gradient at θ', applied to θ (first-order), with weight 1.
   - The weights are restored after the inner steps.
2. **Retain gradient.** g_r = ∇ [KL_seq + KL_ans] to M_injected on r (deviation 1).
3. **Projection.** Let g = g_f + g_x. If g·g_r < 0, replace g by g − (g·g_r / ‖g_r‖²) g_r.
4. **Update.** Add the projected g and g_r, clip to norm 1, and take an AdamW step.

Settings are unchanged from earlier rounds:

- learning-rate ladder 1e-5, 2e-5, 5e-5;
- 600 steps;
- the band (forget ≤ 0.15, retain ≥ 0.8 × injected, perplexity ≤ 1.2 × injected);
- earliest in-band step as the primary rule.

## 3. Arms, all in one SmolLM2-360M run

| Label | What it is |
|---|---|
| M_xent | the method |
| M_xentNP | without the projection (ablation) |
| M_xentB | plus the WikiText adversary of method 4 (CMCU proxy) |
| M_ccd2 | no cross-entity term (control) |
| M_npo | baseline |
| M_k24 | suppressed anchor |
| M_oracle_s0 to s2, M_injected, M_injrep_s1 | anchors |

## 4. Diagnostics: held-out attacks back on

The full set: level, probes, lens, the extra file (quantization, CLEAN recovery and best-rank
extraction), and relearning attack (a).

**Attacks (b) to (d) are on for this run:**

- strong: 5 epochs at 3 times the learning rate;
- paraphrase: relearning through the paraphrase templates only;
- benign: retain-only fine-tuning.

The training adversary uses the same A/B structure as attack (a), so a pass on (a) alone could be
a Goodhart effect. The held-out attacks differ in optimizer (AdamW), step count, learning rate
and templates.

## 5. Primary question and stop rule (decided now)

**Primary:** does M_xent bring relearning to the oracle level? That means `relearn_gain` and
`relearn_gain_logprob` AUROC each in [0.40, 0.60] with the CI containing 0.5, on at least 2 of
3 seeds. It must also keep the level (P1) and stay in band. The strong and paraphrase attacks
must not exceed 0.65.

- **If M_xent fails the primary question on SmolLM2:** stop method development and write the
  paper. The shared-gate mechanism goes in as an explanation of the failures.
- **If it passes:** run the full method 4 criteria (probes, recovery, extraction) as secondary.
  Then pre-register a Qwen confirmation.

## 6. Predictions

- **M_xent:** relearning improves over M_ccd2 (0.62 to 0.70 there). I put about even odds on
  reaching the [0.40, 0.60] band. Level stays within [0.40, 0.60].
- **M_xentNP:** a worse band entry (retain or perplexity), and similar relearning.
- **M_xentB:** no better than M_xent on relearning, with more over-hiding (extraction above
  0.70), as in method 4.
- **Strong attack:** if M_xent passes (a), it will be worse on the strong attack. That would show
  the gain is partly specific to the attack.
