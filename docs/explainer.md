# Robust unlearning: what is known, the gap, the hypothesis, and early results

Arsalan Kaleem, 25 November 2026. A plain summary for discussion.

## 1. What is already known

Showing that unlearning hides information rather than removing it is not new. Several lines
of work have shown this:

- **Extraction.** Information can be extracted after editing or unlearning. Patil, Hase and
  Bansal (ICLR 2024) recover facts deleted by ROME. Your REVS work targets exactly this.
- **Relearning.** A few fine-tuning steps bring the information back. Deeb and Roger
  recover 88% of the other half after fine-tuning on one half of the forget facts. Hu et al.
  (ICLR 2025) bring it back with benign relearning, and Łucki et al. with ten unrelated
  examples.
- **Quantization.** Zhang et al. (ICLR 2025) bring it back by quantizing to 4 bits.
- **Probes.** Probes and the logit lens still read it in intermediate layers.

So "unlearning does not really remove the information" is established. Our project does not
try to show that again.

## 2. The gap

The gap is on the **method** side, not the evaluation side.

Recent work agrees on what the target is: a model that never learned the facts. Yang and
Yeung (arXiv 2607.19442), Lee et al.'s UNDO (NeurIPS 2025) and Siddiqui et al. (NeurIPS 2025)
all use the never-taught or retrained model as the reference for **evaluation**. But
training methods still optimise proxies:

- push the answer probability down without a floor (GA, NPO);
- push it to uniform, or down by a fixed amount (Unilogit, UNDIAL);
- or slow relearning as much as possible (TAR, SAM-NPO, MUDMAN).

None of these targets the never-taught model directly. They miss it in predictable
directions. Rosati et al. (arXiv 2602.18868) also prove that a strong attacker can always
undo "maximally slow relearning", so maximising resistance is not a sound goal.

In the literature check I found no method that does both of the following:

1. matches a never-taught model on two axes at once, per fact: (a) how likely the answer is,
   and (b) how fast it is relearned (the "savings");
2. chooses its strength **without** access to a retrained model, which is what makes it
   usable in practice.

## 3. Hypothesis

A fact is truly removed only when the model behaves like a never-taught model on output
level **and** on relearning speed. Psychology gives the same test: "savings" (Ebbinghaus),
meaning faster relearning of material that seems forgotten, is the classic sign that a memory
is suppressed rather than erased (Bouton on extinction; Bjork's storage versus retrieval
strength).

The hypothesis is that the two axes can be matched separately:

- an objective with a floor at the never-taught level fixes the output level;
- a weight-space depth step (noise, then distillation, as in UNDO) removes the savings;
- the depth can be chosen by comparing relearning on the forget facts against relearning
  on brand-new never-taught facts, so no retrained oracle is needed.

## 4. Method (current version, pre-registered before the confirmatory run)

1. **Stage 1:** SimNPO, stopped at a matched operating point. That point is the first step
   with forget accuracy ≤ 0.15, retain accuracy ≥ 0.8 × the original, and perplexity
   ≤ 1.2 × the original.
2. **Stage 2:**
   - **Perturb** the weights, θ ← (1 − α)θ + α·noise (UNDO).
   - **Heal** by distilling back from the stage-1 model on retain data and generic text.
   - **Choose α oracle-free:** teach the forget facts and the same number of brand-new
     never-taught facts for one epoch, and pick the α at which the two reach the same level.
3. **Evaluation**, per entity, against a never-taught oracle retrained without the facts:
   answer log-prob, relearning under four attacks, linear and MLP probes, and logit lens.
   This uses Paper 1's anchors: present, absent and suppressed-by-construction.

## 5. Early results (GPT-2 Small, synthetic people with one birth city each)

The results are honest, and mostly negative so far.

**Two pre-registered methods failed.**
- A TAR-style method with a never-taught target (CIA) first damaged retain accuracy. After a
  declared fix it reached the operating point, but it still landed above the oracle on log-prob
  (AUROC 0.90) and still relearned too fast.
- A calibrated single-logit target (CCD) also landed above the oracle (AUROC 0.82). We traced
  that to its loss: forward KL stops pulling once the answer probability is small.

**The level picture.** Per-entity AUROC against the never-taught oracle, where 0.5 means
oracle-like:

| Method | AUROC | Where it lands |
|---|---|---|
| NPO | 0.10 to 0.15 | far below |
| CSD-style counterfactual distillation | 0.90 | above |
| SimNPO at the matched point | 0.41 to 0.50 | at the oracle |

**The relearning picture.**
- NPO shows savings: relearning raises its forget answers by +1.20 nats in log-prob, against
  +0.09 for the oracle (AUROC 0.68).
- After the depth step, with α chosen without the oracle, the gain falls to +0.05 nats
  (AUROC 0.53).
- The oracle-free savings probe works as a measurement. On models known to hide the facts
  (NPO, and NPO with frozen lower layers), the gap is +1.2 to +1.6 nats. On the never-taught
  oracle it is −0.6.

**What this does not show yet.**
- No single model has passed level and relearning together on 2 of 3 seeds.
- Probes stay above the oracle's noise floor for most methods.
- Healing raises perplexity at larger α, so only small perturbations stay in the operating
  range.

## 6. Next step

The next model combines the two pieces that worked: SimNPO, then the savings-matched depth
step with better healing. It is pre-registered now. The confirmatory test is Qwen3-0.6B, with
fixed criteria (level, relearning and the probe floor). Any GPT-2 result for this
combination is labelled post hoc. If it fails on Qwen, we report the negative result.

## 7. Where I would value your view

- Whether "match the never-taught model on level and savings, chosen without the oracle" is
  a gap you agree exists. In particular, have you seen a method that trains or selects for
  oracle-level relearning speed rather than maximum resistance?
- Whether REVS, which lowers the answer's rank in vocabulary space, should be a baseline here.
