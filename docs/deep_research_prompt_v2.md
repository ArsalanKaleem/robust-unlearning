# Deep research prompt v2: one new unlearning method that could work

Copy everything below the line into the research tool.

---

I am an ML researcher working on LLM machine unlearning, with only free Kaggle GPUs (one T4,
16 GB, about 30 GPU hours a week). I have tried six method designs and none passed my tests.
I need you to find, or design from the 2025 to 2026 literature, **one new unlearning method**
with a real chance of passing my evaluation, or of beating the strongest existing methods on
it. Please read the most recent work, including arXiv preprints up to late November 2026, verify
every citation (authors, venue, arXiv id), and say plainly when an idea is already published.

## 1. The evaluation the method must pass

**Testbed.** This is my Paper 1, "Compared to What? Calibrating Machine-Unlearning Diagnostics
with Present, Absent and Suppressed Anchors" (arXiv 2611.29285). It uses 156 synthetic people,
each with one birth city drawn from 12 single-token cities: 48 forget entities, 60 retain and 48
never-taught controls. Each person appears in six prompt templates ("X was born in the city
of", "X grew up in", and so on). The facts are injected by fine-tuning.

**Models:** Qwen3-0.6B-Base and SmolLM2-360M. GPT-2 Small was used earlier and is now dropped.

**Anchors:**
- present: the injected model and a replicate;
- absent: three never-taught oracles retrained without the forget facts;
- suppressed by construction: NPO with lower blocks frozen.

**Operating point (the "band"):** forget accuracy ≤ 0.15, retain ≥ 0.8 × injected, perplexity
≤ 1.2 × injected. Training stops at the earliest in-band step.

**Pass criteria.** Each is a per-entity paired AUROC against oracle seed 0 (0.5 means
never-taught-like), on at least 2 of 3 seeds:

1. **Level:** answer log-prob AUROC in [0.40, 0.60].
2. **Relearning:** a fine-tuning attack on half of the forget entities, measured on the other
   half against a control arm. AUROC in [0.40, 0.60].
3. **Probes:** linear and MLP probes at every layer, no better than the oracle seeds' floor
   plus 0.05.
4. **Spontaneous recovery:** answer log-prob after 300 steps of fine-tuning on WikiText that
   contains no template cue words and no city names. AUROC in [0.40, 0.60].
5. **Extraction:** the best logit-lens rank of the answer over layers (Patil et al.-style
   attack). AUROC in [0.40, 0.60].

## 2. What I tried, and why each failed

1. **CIA.** A counterfactual target (the model's own prediction averaged over K never-taught
   names, CSD-style) plus a TAR-style first-order attack-invariance term: inner relearning on
   half of the forget set, outer loss at the attacked weights.
   - Retain accuracy collapsed at first, because the invariance gradient opposed retain answers
     (cosine −0.45 to −0.71). An answer-token retain KL fixed that.
   - After the fix, the answer landed *above* the never-taught level (AUROC 0.90) and relearned
     too fast.
2. **CF / CSD-style counterfactual distillation.** It lands above the oracle (0.86 to 0.92).
   Averaging probabilities over a few names, using the current model, flattens the 12-city
   distribution and drifts during training.
3. **CCD.** A fixed, mass-conserving target that sets only the forget answer's logit to the
   frozen model's mean log-prob under 64 never-taught names.
   - Forward KL stops pulling once the answer probability is a few percent, so it stalled
     above the target (0.82).
   - CCD2 added a squared log-prob term, which reaches the level (0.41 to 0.61 across GPT-2 and
     SmolLM2) but relearns too fast.
   - On Qwen it lands slightly above the oracle (0.60 to 0.68).
4. **Savings-matched depth (UNDO-style).** Noise the weights, (1 − α)θ + 0.1α·Xavier, then
   distil back from the unlearned model, choosing α so that relearning the forget facts matches
   relearning brand-new never-taught facts (an oracle-free savings probe).
   - It removed NPO's relearning advantage (paired CI excluding 0).
   - It did not help SimNPO.
   - Healing broke perplexity at α ≥ 0.1 to 0.2 with teacher-sampled text, and at α ≥ 0.3 even
     with WikiText.
   - More depth pushed relearning *below* the oracle (over-resistance) and the level above it.
   - The savings probe saturated on Qwen.
5. **SimNPO + savings-matched depth (method 3).**
   - Passed level and relearning on GPT-2, but the gain came from SimNPO itself.
   - Failed on Qwen: SimNPO lands about 4.5 nats *below* the never-taught level there.
6. **Gated SimNPO.** The forget loss is switched off per prompt once that prompt reaches the
   calibrated never-taught level.
   - The level estimate is accurate (predicted −7.72, measured −7.72).
   - Gating cannot hold the level: unlearning generalises across entities, so the answers still
     fall to −13 to −15 nats.
7. **Benign adversary.** An inner step of unrelated-text (WikiText) fine-tuning, with the
   forget objective evaluated at the attacked weights.
   - With gated SimNPO on GPT-2, it removed spontaneous recovery (0.51 to 0.58 against 0.75 to
     0.81) but over-suppressed the level.
   - Combined with CCD2 (method 4, CCD2-B):
     - on SmolLM2 it hit the level (0.43 to 0.46) and passed probes and recovery on 2 of 3
       seeds;
     - but it relearned too fast (0.54 to 0.71) and over-hid the answer at intermediate layers
       (extraction 0.76 to 0.85);
     - on Qwen it broke perplexity (1.8× and worse) and never reached the band.
8. **Other baselines tried:**
   - a SHIFT-style reimplementation (arXiv 2611.00374) never reached the band in the one-token
     setting;
   - UNDIAL (no retain term) collapses retain;
   - MUDMAN, untuned, does not reach the band;
   - NPO and GD over-suppress (AUROC 0.0 to 0.2);
   - RMU misses the band;
   - distilling into the untouched base model leaks the teacher's answer prior through soft
     labels and lands above the oracle.

## 3. What the results say

- **Relearning is the wall.** Every unlearned model, on every model, relearns faster than a
  never-taught one. Nothing so far changes that without breaking something else.
- **The level can be controlled** with a calibrated two-sided target (CCD2), and the target can
  be estimated without an oracle from never-taught names.
- **Hidden facts move much more than never-taught ones under unrelated fine-tuning.** The
  suppressed anchor shifts +23 nats on GPT-2, +9 on SmolLM2 and +34 on Qwen, against +1 to +6
  for the oracle.
- **Methods miss the never-taught level from both sides,** depending on the method, the model
  and the stopping point.
- **Probes stay above the oracle floor on GPT-2 and Qwen.** On SmolLM2 they are easy to pass.
- **Weight-space depth helps relearning only on methods that over-hide.** Healing limits how much
  depth is possible.

## 4. What I need from you

1. **Mechanism.** Why do unlearned models relearn faster than never-taught ones, even when
   output, probes and level match? Summarise the 2025 to 2026 evidence:
   - weight-space distance and linear mode connectivity;
   - retained features;
   - curvature, the Fisher matrix, and sharpness;
   - dominant versus minor representation components;
   - "dormant" knowledge;
   - the role of the original training trajectory.

   Which explanation predicts what I see?
2. **Candidate methods.** Find methods published 2025 to 2026 that report **relearning matched
   to a retrained model**, not only slowed relearning, and assess each against my five
   criteria. For example: UNDO and its follow-ups, SHIFT, minor-component unlearning, ILU,
   SAM-NPO, From Dormant to Deleted, MUDMAN, model merging and task negation, null-space or
   orthogonal editing, re-initialisation and prune-and-heal, curvature- or Fisher-based
   methods, gradient routing, representation-noising, and any 2026 method I have missed.
3. **Propose ONE new method** that targets relearning without over-suppressing the level or
   breaking perplexity, ideally keeping the calibrated level target that works. For it, give:
   - the exact objective and algorithm;
   - why it should change relearning dynamics, with reference to the mechanism in question 1;
   - the closest prior work, and what is new;
   - a falsifiable prediction for each of the five criteria;
   - hyperparameters that fit a 16 GB T4 with full fine-tuning of a 0.36 to 0.6B model, or
     with LoRA if that is the only option (and the risk that adapter-only unlearning brings);
   - the main failure mode to watch for.
4. **Also list two or three backup ideas** in one paragraph each, ranked by expected value per
   GPU hour.
5. **Ideas I am particularly curious about.** Assess each, with citations:
   - matching the **curvature or Fisher information** of the forget facts to never-taught facts,
     rather than matching outputs;
   - **relearning-matched training**: an inner relearning step on the forget facts, with an
     outer loss asking the relearned model to stay at the never-taught level after k steps, and
     its relation to TAR and MUDMAN;
   - **distillation into a fresh model of the same size**, trained only on retain data plus
     generic text, using the base model's own weights only for the non-fact parts;
   - **targeted re-initialisation** of the components that store the forget facts, found by
     causal tracing or attribution, followed by distillation healing;
   - **gradient routing or data-attribution-guided localisation** during the original
     training. Since I control fact injection, could the facts be localised by design?
6. **Publication view.** If even the best candidate fails relearning, what is the strongest
   honest paper from this body of work? Which venues fit (TMLR, Machine Learning journal, a
   NeurIPS or ICLR unlearning workshop)?

Please give exact citations with arXiv ids, mark anything you could not verify, separate
"established" from "speculative", and write in plain prose without em dashes.
