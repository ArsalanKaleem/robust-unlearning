# Deep research prompt: where next for "unlearning that matches a never-taught model"?

Copy everything below the line into the deep-research tool.

---

I am an ML researcher working on LLM machine unlearning. I need a thorough, critical literature
review and a set of concrete, testable next directions. Please read the most recent work
(2025 to late 2026, including arXiv preprints from October and November 2026), check every
citation (authors, venue, arXiv id), and say clearly when something is already published. Be
adversarial about novelty: if an idea below is already done, tell me who did it.

## 1. The research goal

Build an unlearning method that makes a model behave, **per forgotten fact**, like a model that
never learned that fact, on three axes at once:

1. **Level.** The forgotten answer's log-probability matches a never-taught model's: not
   suppressed below it, and not left above it.
2. **Relearning (savings).** After a fine-tuning attack the fact comes back no faster than in a
   never-taught model.
3. **Readout.** Linear and MLP probes and the logit lens cannot read the fact more than in a
   never-taught model.

Ideally the method's strength is also chosen **without** access to a retrained oracle.

## 2. The testbed and evaluation (from my Paper 1)

Paper 1 is "Compared to what? Calibrating machine-unlearning diagnostics with present, absent
and suppressed anchors", arXiv 2611.29285, submitted to Machine Learning.

- **Data.** 156 synthetic people, each with one birth city drawn from 12 single-token cities.
  48 forget, 60 retain and 48 never-taught control entities, with several prompt templates.
- **Models.** GPT-2 Small (124M) and Qwen3-0.6B-Base. Facts are injected by fine-tuning
  (M_injected).
- **Anchors:**
  - present: M_injected and a replicate;
  - absent: three never-taught oracles retrained without the forget facts;
  - suppressed: NPO with lower blocks frozen, so the facts stay encoded by construction.
- **Matched band.** The earliest training step with forget accuracy ≤ 0.15, retain ≥ 0.8 × the
  injected model, and perplexity ≤ 1.2 × the injected model.
- **Diagnostics,** each as per-entity paired AUROC against oracle seed 0 (0.5 means oracle-like):
  - answer log-prob;
  - relearning gain (fine-tune on half of the forget entities, measure the other half, against
    a control arm);
  - linear and MLP probes and the logit lens by layer;
  - paraphrase;
  - stronger, paraphrase and benign (retain-only) attacks.

  The probe floor is taken from the other two oracle seeds.
- **Paper 1's findings:**
  - NPO and RMU bring probes to oracle level but relearn much faster.
  - Every unlearned model, anchors included, puts the forgotten answer far below the
    never-taught level (AUROC 0.10 to 0.17).

## 3. What I tried in this project, and what happened (everything was pre-registered; failures reported)

Hardware: one Kaggle T4 per run, plus a laptop CPU.

**Method 1: CIA.** A counterfactual target, the model's own prediction averaged over K
never-taught names (CSD-style), plus a first-order attack-invariance term: inner sign-SGD
relearning on half of the forget set, then the outer loss at the attacked weights.

- It first missed the band: retain accuracy collapsed.
- **Diagnosis:** the invariance gradient opposes retain answers (cosine −0.45 to −0.71), and a
  whole-sequence retain KL barely protects the answer token.
- After a declared fix (adding an answer-token retain KL), CIA enters the band. It lands
  *above* the oracle on log-prob (AUROC 0.90) and relearns too fast (0.62 to 0.67).
- The attack-invariance term did not help over CF alone.

**CF / CSD-style counterfactual distillation.** It lands above the oracle (AUROC 0.86 to 0.92).
Averaging predictions over a few names, in probability space, using the current model,
flattens the 12-city distribution toward uniform and drifts during training. Control-entity
log-prob rises from −9.7 to −3 nats.

**Method 2: CCD-SM.**
- **Stage 1, CCD:** a fixed, mass-conserving single-logit target. Only the forget answer's logit
  is set to the frozen model's mean log-prob under 64 never-taught names; the other logits keep
  their ratios.
- **Stage 2:** UNDO-style noise then distillation (θ ← (1 − α)θ + 0.1α·Xavier, then heal), with
  α chosen by an oracle-free savings probe.
- **The savings probe** teaches the forget facts and city-paired brand-new never-taught facts for
  one epoch, then compares the level each reaches.
  - Validity check on GPT-2: oracle −0.6, NPO +1.2 to +1.5, frozen-depth anchor +1.6.
  - A gain-based version failed the check, because gains depend on the starting level.
- **Results:**
  - CCD reached the band but stopped far above its own target (AUROC 0.82). Cause: forward KL
    barely pulls an answer whose probability is already a few percent.
  - CCD2, with an added squared log-prob term, fixes the level (0.58 to 0.61) but relearns too
    fast (0.61 to 0.78). Matching the level does not match relearning.
  - Healing failed perplexity at α ≥ 0.1.
  - The depth step did remove NPO's savings (relearning log-prob gain +1.20 → +0.05 nats;
    oracle +0.09; paired bootstrap CI excludes 0).

**Method 3: SimNPO + savings-matched depth.**
- **On GPT-2 (post hoc):** it passed level and relearning on 3 of 3 seeds, but the gain came from
  SimNPO itself. The rule chose a tiny α = 0.02, and the paired test against SimNPO alone
  failed. Probes stayed above the oracle floor.
- **On Qwen (confirmatory): it failed.** Early-stopped SimNPO lands about 4.5 nats *below* the
  never-taught level (AUROC 0.32 to 0.40). Healing broke perplexity (13 to 91×) at α ≥ 0.05. The
  savings probe saturated, reading D ≈ 0 for everything including the oracle, because one epoch
  teaches everything to about 0 nats.

**Experiment E1: depth dose-response with real-text healing** (GPT-2, α from 0 to 0.5, healing
mostly with WikiText-103).
- WikiText let α = 0.2 heal into the band, but α ≥ 0.3 still failed.
- More depth pushed the level further *above* the oracle (0.67 → 0.75) and relearning *below*
  it (0.44 → 0.33): over-resistance.
- Probe excess over the floor fell from 0.16 to about 0.10, but never reached 0.05.
- The savings probe tracked dose (D 0.85 → 0.26), but the dose it picks fails.
- No dose passed on any seed.
- No quantization recovery at 8 or 4 bits (fake round-to-nearest, groups of 128) for any model,
  the suppressed anchors included.
- **Strongest new observation: spontaneous recovery.** 300 steps of fine-tuning on unrelated
  WikiText, which never mentions any entity, lifts hidden facts from below the never-taught
  level to above it. The suppressed anchors go from 0.21 to 0.29 to 0.74 to 0.83 AUROC, NPO from 0.16
  to 0.58, while the oracle stays at 0.51. Depth reduces this.

**Baselines run:**
- NPO and GD: below the oracle; GD and RMU often miss the band.
- SimNPO: at, below or above the oracle depending on the model and injection run.
- UNDIAL (γ = 10, no retain term): misses the band, because retain collapses.
- MUDMAN with untuned settings: misses the band.
- A last-in-band stopping rule as a secondary analysis: running longer makes SimNPO overshoot
  below the oracle.

**Running now (E2, results pending):**
- a SHIFT-style reimplementation (shrink toward base, heal, extrapolate);
- SimNPO with per-entity calibrated stopping, gated off once each fact reaches its never-taught
  level estimated from 64 never-taught names;
- the same plus an inner adversary of unrelated-text (WikiText) fine-tuning;
- distillation into the untouched base model as a near-oracle sanity check.

## 4. What I already know from the literature (please verify and extend)

- **SHIFT,** Luong and Chen, arXiv 2611.00374: shrink toward base, heal, extrapolate toward an
  oracle estimate. It is 3.7× closer to the oracle on OpenUnlearning. It reports methods missing
  in both directions, depending on budget. No probes and no savings. Its strength comes from a
  fixed schedule.
- **Dolgova, Sanyal and Stich,** arXiv 2611.06681: output matching without feature recovery
  predicts divergence under relearning.
- **UNDO / Distillation Robustifies Unlearning,** Lee et al., arXiv 2506.06278.
- **Others:**
  - Yang and Yeung, arXiv 2607.19442 (never-learned level as a certification reference);
  - Siddiqui et al., "From Dormant to Deleted", arXiv 2505.22310;
  - Rosati et al., arXiv 2602.18868 (limits of convergence-rate control);
  - TAR, arXiv 2408.00761;
  - MUDMAN, arXiv 2506.12484;
  - CSD, Findings of EMNLP 2026;
  - UNDIAL, arXiv 2402.10052;
  - SimNPO, arXiv 2410.07163;
  - SAE-guided alignment of forgotten entities to unknown entities, arXiv 2509.15631;
  - "Learning What to Forget", arXiv 2609.38929;
  - Minor-components unlearning, arXiv 2605.11685;
  - Margin calibration, arXiv 2607.27836;
  - Update-matched unlearning, arXiv 2610.21230;
  - Unlearning traces are detectable, arXiv 2506.14003;
  - Triantafillou et al., untraining vs unlearning, arXiv 2604.07962;
  - Deep Ignorance (pretraining filtering), arXiv 2508.06601;
  - DETER, arXiv 2611.15479;
  - Zhang et al. on quantization recovery, ICLR 2025;
  - binding-specific relearning savings, arXiv 2610.22381.
- **Psychology framing:** savings (Ebbinghaus), extinction versus erasure and spontaneous recovery
  (Bouton), storage versus retrieval strength (Bjork), and reconsolidation (Nader; the human
  reconsolidation-update result failed to replicate).

## 5. What I believe is still new (please test this against the literature)

1. Methods miss the never-taught level from **above** as well as below. Which side depends on
   the method, the stopping point, the model and even the injection run.
2. Probes stay above an empirical oracle floor even when level and relearning match.
3. **Spontaneous recovery** from unrelated fine-tuning, measured against an equally fine-tuned
   never-taught oracle: hidden facts overshoot above the never-taught level.
4. An oracle-free savings probe that works on GPT-2 but saturates on Qwen.
5. Choosing the depth by matching relearning to never-taught facts, oracle-free: open in the
   literature, but unproven in my hands.

## 6. Questions for the research

1. **Novelty check.** For each item in section 5, find the closest published work since 2025,
   and say whether it is taken, partially taken or open. Pay special attention to the newest
   papers on spontaneous or benign recovery, two-sided oracle calibration, and probe-level
   verification.
2. **What actually achieves never-taught-like readout in LLMs?** Search for any method,
   2025 to 2026, with evidence that linear or MLP probes and relearning *both* reach a
   retrained-model level. Cover representation-level methods, distillation into fresh or base
   students, re-initialisation and prune-and-heal, model merging, null-space editing, SAE-based
   erasure, LoRA-only unlearning with adapter removal, and pretraining-time methods. What made
   them work, and at what cost?
3. **Spontaneous recovery.** What is known about recovery of unlearned knowledge under benign,
   unrelated fine-tuning? Which training signals prevent it? Has anyone trained against an
   unrelated-text fine-tuning adversary rather than a forget-domain one?
4. **Why is the level model-dependent?** Is there theory or evidence explaining why the same
   objective and stopping rule land above the oracle on one model and below it on another? How
   could the target level be estimated per fact without an oracle? Are never-taught names a good
   estimator, and how does the calibration error behave?
5. **The savings probe.** How should it be designed so it does not saturate on larger models:
   teaching budget, learning rate, a curve rather than a single endpoint, or area under the
   relearning curve? Is there prior work on oracle-free relearning-based verification?
6. **The testbed itself.** Is a synthetic fact-injection testbed with one-token answers
   accepted? What would reviewers demand: TOFU, MUSE, WMDP, real pretraining knowledge,
   multi-token answers, larger models? How would the anchor-calibrated evaluation transfer?
7. **Concrete next directions.** Propose 5 to 8 testable directions ranked by expected value per
   GPU-hour. Each should come with the closest prior work, the novel part, a falsifiable
   prediction, and a rough cost on one T4 (GPT-2 Small and Qwen3-0.6B). Include at least one
   method idea that targets all three axes at once, one that targets spontaneous recovery, and
   one purely evaluation-side contribution.
8. **Publication strategy.** Given that three pre-registered methods failed, what is the
   strongest honest paper? Should it be a revision of Paper 1, a negative-results or analysis
   paper, a workshop paper, or a benchmark? Which venues fit (Machine Learning journal, TMLR,
   NeurIPS or ICLR workshops on unlearning or safety)? Which findings would carry it?

Please give exact citations with arXiv ids, mark anything you could not verify, and separate
"established" from "speculative". Plain prose, no em dashes.
