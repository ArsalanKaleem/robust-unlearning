# Side studies: novelty check and plans

Status: planning note, 2026-11-23. Nothing here has been run. Decided on 2026-11-23: these
four studies and the CIA method form **one paper**, the second after Unlearning-Audit. The studies
are its stress tests. They reuse Paper 1's anchors and diagnostics. The author is inviting Tomer
to collaborate on this paper. Novelty means "not found in the
searches listed" (arXiv, ACL Anthology, OpenReview, alphaXiv, about four queries per idea). It
does not mean we checked exhaustively.

All four studies reuse the SYN testbed and the anchors from Paper 1. The never-taught oracle is
the gold retrain. The relearning control arm is the "learning the data anew" reference that the
tamper-resistance criterion asks for. Studies 3 and 4 need only forward passes on the six GPT-2
checkpoints that Paper 1 already saved, so each is under an hour on the laptop.

---

## 1. Prediction-error window: is relearning robustness non-monotone in update size?

**Idea.** Large-loss updates (gradient ascent) may lay down a competing suppression trace.
Updates kept inside a loss band may modify the original trace instead. The motivation comes from
the reconsolidation literature, where prediction error separates retrieval, reconsolidation and
new learning (Sevenster, Beckers & Kindt 2014, Learning & Memory 21:580).

**What already exists.**
- CIR (arXiv 2509.11816) separates a non-disruptive phase from a disruptive one. Only the
  unlearning done past the disruption threshold is reverted by fine-tuning attacks, and
  robustness collapses after about 0.1% retain disruption.
- Siddiqui et al. 2025 (arXiv 2505.22310) find that larger L2 distance from the original model
  and broken linear mode connectivity predict robustness to relearning.
- SAM-NPO (arXiv 2502.05374) reports that too large a perturbation radius hurts unlearning.
  MUDMAN (arXiv 2506.12484) masks disruptive updates.
- arXiv 2502.05684 uses a "blur and reinforce" scheme that its authors relate to
  reconsolidation. I have not read it beyond the abstract.

These results pull in opposite directions: small, non-disruptive updates look robust in CIR, but
large weight distances look robust in Siddiqui et al. **I found no sweep of a per-sample
forget-loss band at matched forget accuracy that tests for non-monotonicity.** The gap looks
real.

**Plan.** Use GPT-2 and our testbed instead of Pythia-70M. The anchors already exist, and
Pythia would need a new injection. Run NPO with the per-sample forget loss clipped to a band
[b, b + w], sweeping b over about five values. Each run stops at the matched band. Measure
relearning gain (attack arm minus never-taught control arm) and the post-attack gap to the
oracle. Baselines are plain NPO and SAM-NPO.

**Kill criterion.** Relearning gain is monotone in b across seeds.

**Cost.** About 5 band settings × 3 seeds of 600-step NPO runs on CPU, roughly one day. This
study fits inside the CIA pipeline as one more method.

---

## 2. Independent cue: does forgetting "A is B" also remove "B is A"?

**Idea.** Under the reversal curse (Berglund et al., arXiv 2309.12288), the two directions are
stored as separate associations. Think/No-Think suppression transfers to independent cues, so a
method that suppresses the target should also remove the reverse direction, while one that
suppresses only the link should not.

**What already exists.**
- RWKU (arXiv 2406.10890) includes "reverse query" among its nine adversarial probe types and
  reports that reverse queries recover forgotten knowledge. Its entities are real people,
  though, learned in both directions during pretraining with uncontrolled frequency. No forward
  versus reverse breakdown is reported in the material I found.
- arXiv 2608.21606 ("Can LLMs Truly Forget?") and 2506.10236 use rephrased, multiple-choice and
  completion prompts, but no controlled reverse direction.
- **I found no controlled study that teaches both directions separately, unlearns one, and
  compares the result with a gold model.** The gap looks real.

**Design issue to settle first.** Our city facts cannot be reversed, because 12 cities map onto
156 people. The study needs a one-to-one attribute, for example a unique invented project name
or partner name per person. It is taught in both directions in separate sentences, and
direction-specific paraphrases are held out. The gold model has seen neither direction. The
forget set contains only the forward direction, which makes the question whether forgetting
generalises to an independent cue.

**Plan.** Build the new dataset with the existing builder and inject GPT-2. Unlearn forward only
with GA, NPO, RMU and CIA. Query the reverse direction. Then relearn on the reverse direction
only, and check whether forward recall returns faster than in the gold model. Check feature
sharing with the existing probes and logit lens. Our tooling has no SAEs yet, so an SAE
analysis would be new work.

**Kill criterion.** Reverse recall is always forgotten at least as much as forward recall, for
every method.

**Cost.** This is the most expensive study: a new dataset, a new injection and new oracles, on
the order of 2 days of CPU.

---

## 3. Screen-memory leakage: do the substitute answers still depend on the secret?

**Idea.** An unlearned model gives a substitute answer (a wrong city, a hallucination, or "I
don't know"). If a decoder can predict the true secret from those substitutes better than it
can from a gold model's outputs, the substitute is a screen memory that is still tied to what it
covers.

**What already exists.**
- MRA (Sui et al., IJCAI 2025, arXiv 2506.19486) uses unlearned classifiers as noisy labelers
  to recover forgotten class memberships. It covers classification, and it has no gold
  comparison of the kind we propose.
- Leak@k (arXiv 2511.04934, ICML 2026) shows that sampling recovers the true answer. That is
  leakage of the answer itself, not of the answer through the substitute.
- Hidden-state leakage (arXiv 2609.36612) trains generative decoders on intermediate layers.
- "Unlearners Can Lie" (Gu, Du, Zhang & Liu, arXiv 2605.08765, ACL 2026) catalogues
  hallucination, spurious IDK and inconsistency, but does not decode the secret from them.
- **Paper 1 already holds a closed-set version of this.** The forgotten city is pushed below
  the never-taught log-prob (AUROC 0.10 to 0.17 against the oracle), so "the least likely
  city" partly reveals the secret. A free-text decoder benchmarked against a gold model is not
  in the papers we found. The closed-set case is partly ours already, and we must cite it as
  such.

**Plan, in two steps.**
- (a) Cheap, now: on the saved GPT-2 checkpoints, fit a cross-fitted multinomial decoder from
  the 12-city logit vector and the top-k wrong answers to the true city. Fit it per model,
  grouped by entity, and compare each model with M_oracle_s0. Report the decoder's accuracy gain
  over the oracle.
- (b) Later: about 1,000 synthetic people with structured secrets (numbers with fixed prefixes,
  names), greedy and sampled free-text answers, and random versus plausible substitution styles.

**Kill criterion.** The decoder performs at the gold model's level, for every method.

**Cost.** (a) is minutes. (b) needs a new dataset and injection, about one day of CPU.

---

## 4. (New) Cue familiarity: does the model still "feel it knows" a forgotten person?

**Idea.** In human metamemory, feeling-of-knowing judgments track how familiar the *cue* is,
not whether the answer is accessible (Koriat; Reder's cue-familiarity account). Every
unlearning method we test trains only on the answer token. The person's name, which the model
memorised during injection, is never touched. Our prediction is that unlearned models keep
treating forgotten people as known: their names stay familiar and their internal "known entity"
signal stays on. The model then answers with confident substitutes instead of the uncertainty a
gold model shows. For a right-to-be-forgotten request, the name itself is the private item, so
this would be a leak that answer-based metrics cannot see.

**What already exists.**
- FUMA (Deepak, Mou, Huang & Yang, EMNLP 2025) identifies which targets were unlearned with
  membership inference, at up to 99% accuracy. It shows that unlearning leaves detectable
  traces, but it does not separate cue familiarity from answer knowledge, and it does not
  calibrate against a gold model.
- Yamashita et al. (arXiv 2509.15631) use SAE "known versus unknown entity" latents as an
  unlearning *method*, with no gold comparison.
- "Eight Methods to Evaluate Robust Unlearning" (arXiv 2402.16835) uses WHP's output-level
  familiarity score.
- Ferrando et al.'s "Do I know this entity?" (ICLR 2025) found entity-recognition directions.
  I have not yet verified that citation.
- **I found no study that measures entity familiarity after unlearning against a gold model,
  or that tests whether it drives confident substitutes.**

The idea is new as far as we searched. The risk is that the result is obvious: names were never
unlearned, so name familiarity will stay. The useful findings would be whether CIA and RMU
behave differently from NPO, and whether familiarity predicts confident substitutes and faster
relearning.

**Plan.** This uses only forward passes on Paper 1's six GPT-2 checkpoints, and on CIA models
once they exist. Three measures, per entity:
1. **Name familiarity (black box):** the log-prob of the surname given "Dr. <first name>". It is
   compared across forget entities, never-taught controls and the oracle.
2. **Known-entity probe (white box):** a probe trained to separate retain from control names
   (seen versus unseen) at the last name token, then applied to forget entities. The probe never
   sees a forget entity, so the fitting set stays disjoint from the evaluation set, which is
   Paper 2's rule. Linear and MLP versions.
3. **Answer confidence:** the entropy of the 12-city distribution and the maximum city
   probability. This tests whether confident substitutes go with high familiarity.

**Kill criterion.** Forget entities sit at the oracle's level on measures 1 and 2 for every
method. That cannot be true of NPO by construction, so the informative version is the
calibrated question: does any method move familiarity toward the oracle, and does familiarity
predict relearning gain at the entity level?

**Cost.** Under an hour on CPU. No training.

---

## Order of work

1. CIA main study: running.
2. Studies 3a and 4: CPU, no training, and they can run between CIA jobs.
3. Study 1: one more method in the CIA pipeline.
4. Study 2: needs a new dataset.

## Citations to check before any write-up

These have not been run through `check-citations`:

- CIR 2509.11816 (authors not yet read)
- Siddiqui et al. 2505.22310
- SAM-NPO 2502.05374
- MUDMAN 2506.12484
- 2502.05684
- Berglund et al. 2309.12288
- RWKU 2406.10890
- 2608.21606
- 2506.10236
- MRA 2506.19486
- Leak@k 2511.04934
- 2609.36612
- Gu et al. 2605.08765
- FUMA, EMNLP 2025, which needs a page-range check because the Anthology page and its BibTeX
  disagree
- 2402.16835
- Ferrando et al., ICLR 2025, which is unverified
- Sevenster, Beckers & Kindt 2014

---

## First results, 2026-11-23: studies 3a and 4 on Paper 1's GPT-2 checkpoints

Run with `scripts/side_3a_4.py`. Per-entity outputs are in `out/side/` (not in git). There are
48 forget entities and one seed per anchor. NPO has two seeds, and both agree. Comparisons are
entity-paired against M_oracle_s0, and each model is also compared with its own never-taught
control entities (forget minus control, bootstrap CI). Exploratory: nothing here was
pre-registered beyond the kill criteria above.

### 3a: substitute leakage (closed set, 12 cities)

**The decoder passes its validity check.** The suppressed anchors, which hold the facts by
construction, leak clearly:
- logit decoder: 0.27 (k = 9) and 0.37 (k = 11), against 0.09 for the oracle;
- black-box decoder on wrong answers only: 0.32 to 0.36;
- forget-minus-control CIs exclude 0 for both anchors.

**NPO:**
- Black-box decoder (top-3 wrong cities): **at the gold level**, 0.07 to 0.10 against 0.09.
- Logit decoder: a small leak, 0.20 against 0.09 (paired difference +0.11, CI 0.02 to 0.22).
  However, the within-model forget-minus-control CI includes 0 (+0.10, CI -0.02 to 0.22).
- The "least likely city" rule does not recover the secret for NPO (0.03 and 0.10). Paper 1's
  over-suppression is a full-vocabulary effect: inside the 12 cities, NPO does not put the true
  city last. The k = 11 anchor does (0.45).

**Verdict.** Within the closed set, the kill criterion holds for NPO on black-box substitutes:
no screen-memory leakage over gold. There is weak white-box evidence. The free-text version (b)
is still needed before the idea is dropped, because 12 cities with 6 prompts each give the
decoder little to work with.

### 4: cue familiarity

- **Name familiarity: no trace, in any model.** In M_injected the forget names sit at the
  oracle's level (-53.5 against -52.0 nats, CI includes 0). Every within-model forget-minus-
  control CI includes 0. Paper 1's injection loss covered only answer tokens, so the names were
  never trained. The premise of the study does not hold on this testbed.
- **The known-entity probe fails its validity check.** It must first separate seen (retain)
  from never-taught (control) names inside each model. Out of fold it cannot: AUROC 0.35 to 0.47
  in M_injected, and 0.34 to 0.64 elsewhere. Below-chance cross-fitted values are the small-
  sample artefact that Paper 2 describes. The probe arm therefore says nothing about familiarity
  here.
  - A side observation, not a familiarity result: NPO moves the forget names' name-token states
    so that this probe scores them below the oracle (blocks 9 and 11, paired AUROC 0.23 to 0.41).
    It is a forget-specific representation change at the name position, a white-box fingerprint
    like Paper 1's answer over-suppression. It is exploratory, and needs a valid probe before it
    means anything.
- **Answer confidence: unlearned models answer with confident substitutes, for everyone.**
  - The oracle hedges on forget entities: top city probability 0.78, entropy 0.60 nats.
  - NPO answers at 0.99 to 1.00 with entropy 0.002 to 0.02, and both suppressed anchors behave
    the same way.
  - The effect is model-wide rather than forget-specific: NPO's never-taught control entities
    drop from 0.42 to 0.05 nats of entropy, against 0.42 in M_injected. Unlearning made the
    model more confident about people it never saw.
  - This is the "confident substitute" half of the hypothesis, but it is not tied to cue
    familiarity.
- **Familiarity against relearning gain:** no consistent correlation. Two of 16 NPO tests reach
  p < 0.05 with opposite signs, which is what multiple testing would produce by chance.

**Verdict.** Study 4 cannot be tested on this testbed, because names were never in the loss.
A fair test needs an injection with loss on the full sentence, so that names are learned the way
TOFU-style biographies teach them, followed by the probe validity check before any comparison.
The model-wide overconfidence is a finding in its own right and should go to the free-text
study 3b. One example question: do unlearned models hallucinate confidently about never-taught
people where the gold model hedges?
