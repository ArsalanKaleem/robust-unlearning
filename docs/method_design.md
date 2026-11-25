# Method design: counterfactual matching under a relearning attack

Status: draft for the author's approval, 2026-11-23. No training code has been written yet.

## 1. The two failures we target

Paper 1 (Unlearning-Audit) found two things about NPO, GD and RMU when they are held to the
matched band:

- **F1, hidden facts.** Linear probes fall to the oracle's level, yet a half-split relearning
  attack brings the held-out half back faster than it does for a never-taught model. GPT-2 NPO
  relearning-gain AUROC against the oracle is 0.61 to 0.69, and the gain in log-prob is 0.62
  to 0.74. On Qwen3-0.6B, RMU reaches 0.82 on accuracy gain, and NPO with the relaxed cap
  reaches 0.72 to 0.90 on log-prob gain.
- **F2, over-suppression.** The forgotten answer ends up far below the never-taught
  log-probability. On GPT-2, NPO puts the answer 24 to 27 nats below the oracle (AUROC 0.14).
  On Qwen, NPO with the relaxed cap is 23 to 46 nats below and RMU is 7.8 nats below.

Paper 1 also measured how far the never-taught **control entities** inside the injected model
sit from the oracle on the forget entities. For answer log-prob the gap is not significant: on
GPT-2 it is -0.85 nats (CI -3.3 to 1.5), and on Qwen it is +1.5 nats (CI -0.9 to 4.0). This
gives an observable estimate of the never-learned level without retraining. The method below
is built on that.

## 2. What the literature check found

The searches ran on 2026-11-23 over arXiv, the ACL Anthology, OpenReview and NeurIPS
proceedings. I read the method sections of CSD, Yang & Yeung, TAR, SAM-NPO, ILU, SimNPO,
AntiDote and the SAE-guided method. For the others I read abstracts or search summaries.

| Work | What it does | Overlap with our lead |
|---|---|---|
| **CSD**, Zhao et al., Findings of EMNLP 2026 | Distils the model's own predictions on prompts where the target entity is swapped for K = 3 fictitious names of the same type. Forward KL over the full vocabulary, teacher uses the current weights with stop-gradient, plus a retain KL to the original model. Tested on TOFU and RWKU. | **Takes the counterfactual target outright.** It has no relearning attack in training or evaluation, no probes, and no comparison with the never-learned log-prob. |
| Liu, Zhang, Jaakkola & Chang, EMNLP 2024 ("Revisiting Who's Harry Potter") | Causal-intervention account of WHP. By the search snippet, it averages counterfactual distributions over several substituted identities. | Earlier prior art for the name-swap target. I could not read the method section, so the details are unverified. |
| Yamashita et al. 2025, arXiv 2509.15631 | Pushes SAE "known-entity" latents toward the pattern for unknown entities. | Uses unknown entities as the reference, but in latent space. No relearning test. |
| UNDIAL, Dong et al., NAACL 2025 | Self-distillation toward the model's own logits with the target logit lowered. | The target is hand-set rather than calibrated to never-learned behaviour. |
| SimNPO, Fan et al., NeurIPS 2025 | Reference-free, length-normalised NPO with a margin. | A suppression objective, so it has no calibrated stopping point. We use it as a baseline. |
| Yang & Yeung 2026, arXiv 2607.19442 | An audit, not a method. Treats unlearning as distribution restoration and uses never-learned probe facts as a null in a held-out screen. Finds candidates about 2.8 nats below the never-learned level. | Closest in spirit to Paper 1. Relearning appears only as an evaluation round trip, and it proposes no training objective. |
| TAR, Tamirisa et al. 2024 | Meta-learning against sampled fine-tuning attacks, with first-order MAML. The outer loss is negative entropy on a held-out split of the forget data, plus a retain term. | **The closest prior art for the adversary.** Its outer target is maximum entropy, which is a different reference from never-learned behaviour. |
| SAM-NPO, Fan et al., ICML 2025 | Min-max over a bounded weight perturbation, with NPO loss at the perturbed weights. | The adversary is a surrogate perturbation, not a fine-tune, and the outer loss is NPO. |
| ILU, Wang et al., ICML 2025 | IRM-style gradient-norm penalty across fine-tuning tasks. | Invariance across tasks, not across entities. |
| AntiDote, Sanyal et al., AAAI 2026 | A hypernetwork adversary generates LoRA weights, and the defender cancels them. | The target is safety refusal. |
| OBU, arXiv 2610.27490 | LoRA restricted to the null space of benign activations. | Concerned with locality. It could be added on top. |
| Siddiqui et al., NeurIPS 2025 ("From Dormant to Deleted") | Relearning resistance tracks weight distance and mode connectivity. Retain-only fine-tuning can restore forgotten facts. | Gives us an extra attack to evaluate against, since benign relearning is a threat. |
| UNDO, Lee et al., NeurIPS 2025; Rosati et al. 2026 | Distil into a noised copy of the model. Rosati et al. prove limits on convergence-rate control. | Rosati et al.'s negative result is a threat to validity that we must cite. |

**Conclusion.** The control-entity target **is not new by itself**, because CSD published it in
October 2026. The relearning adversary **is not new by itself** either, because TAR, SAM-NPO and
meta-unlearning already exist. I found no method whose objective is that held-out forget entities
stay indistinguishable from never-taught entities *after* a relearning attack. That is the
proposal below. Novelty means "not found in these searches", and the paper should say so.

## 3. The method: counterfactual matching with an attack-invariance term

Working name: **CIA** (counterfactual invariance under attack). The name is open to change.

### 3.1 Counterfactual target

Every answer is a single token, so the answer position is the last prompt token. For a forget
prompt x = template(e) and weights θ, define

    q_θ(· | template) = (1/K) Σ_{n ∈ N_cf} p_θ(· | template(n))    (stop-gradient)

where N_cf is a pool of **fresh never-taught names**. These names come from the dataset's own
syllable generator with a new seed, and they are checked to be disjoint from all 156 dataset
names. At each step we sample K = 4 names from a pool of 64.

The control entities used in evaluation never enter training. Paper 2 found that an estimator
fitted on its own evaluation data looks better than it is, and keeping these sets apart avoids
that.

The clean term is the forward KL over the full vocabulary:

    L_cf(θ) = E_{x ∈ forget, train templates} KL( q_θ(· | template) ‖ p_θ(· | x) )

The template is held fixed and only the name changes, so the target keeps everything a
never-taught model would still know (the city prior for that template, fluency). It removes
only what depends on the entity. This is the CSD construction with two differences: the
counterfactual pool is held out from evaluation, and the target is a single read-out position.

### 3.2 Attack-invariance term (the new part)

At each outer step:

1. Split the forget entities at random into A (half) and B (the rest), balanced by city as in
   the evaluation's `half_split`.
2. The inner adversary runs k plain SGD steps of cross-entropy on A's facts, starting from θ.
   Its learning rate is drawn from a range, which gives θ' = θ − η Σ ∇ CE_A.
3. The outer loss compares the attacked model on B with **the attacked model's own** never-taught
   predictions:

       L_inv(θ) = E_{x ∈ B} KL( q_θ'(· | template) ‖ p_θ'(· | x) )

4. The gradient is first-order, as in TAR and FOMAML: ∇_θ' L_inv is applied to θ.

The target is computed under θ' because fine-tuning on A legitimately shifts the model's city
prior for *every* name, and a never-taught model shifts the same way. Using the attacked model's
own counterfactual predictions removes that shift from the target. Only recovery specific to
the forget entities is penalised, which is exactly what Paper 1's relearning gain (attack arm
minus control arm) measures. TAR uses maximum entropy instead, which would also penalise the
legitimate shift and push answers below the never-learned level again, recreating F2.

### 3.3 Full objective

    L = L_cf(θ) + λ_inv · L_inv(θ) + λ_ret · KL( p_ref(· | r) ‖ p_θ(· | r) )

The last term is a KL to the frozen M_injected on retain prompts. Defaults are λ_inv = 1,
λ_ret = 1, k = 2 and K = 4. They are fixed now and are not tuned per model. Only the learning
rate follows Paper 1's ladder rule.

### 3.4 Why this should address F1 and F2

- F2: the clean term has a fixed point at the never-learned level rather than at minus
  infinity, so the optimiser has no reason to overshoot. The over-suppression in NPO comes from
  an objective with no floor.
- F1: a hidden fact is one that a few gradient steps on related facts can reawaken. The
  invariance term trains directly against that, with the never-learned level as the reference.

## 4. Experimental protocol

The protocol is Paper 1's, unchanged except where noted below.

- **Data and anchors:** the same SYN testbed, M_injected, three oracle seeds and the suppressed
  anchors (frozen-depth NPO). On GPT-2 these are reused from Unlearning-Audit and are not
  retrained.
- **Band and selection:** the same band (forget ≤ 0.15, retain ≥ 0.8 × injected, perplexity ≤
  1.2 × injected) and the earliest in-band step. The learning rate is the first ladder entry at
  which seed 0 enters the band, and seeds 1 and 2 reuse it. A seed that misses is reported as
  excluded and is not re-tuned. Every attempt is logged.
- **Methods compared:** CIA, plus two ablations: CF-only (our CSD-style reimplementation, with
  λ_inv = 0) and CIA-entropy (the TAR-style outer target). Baselines are NPO, GD and RMU (reused
  on GPT-2), and SimNPO (new). All use seeds 0 to 2.
- **Diagnostics:** Paper 1's `diagnose()` and `30_revision_analysis.py`, unchanged, plus these
  additions, declared now:
  1. **MLP probe** at every probed layer (Paper 2's rule). It runs on every model, anchors
     included, so its own calibration is visible. If it does not separate the suppressed
     anchors from the oracle, it is reported as uninformative.
  2. **Relearning noise floor:** relearning diagnostics on M_oracle_s1 as well as s0, so that
     relearning AUROC has a floor between two absent anchors.
  3. **Held-out attacks:** these differ from the training adversary.
     - (a) Paper 1's attack, unchanged (AdamW, injection learning rate, 2 epochs). This one is
       primary.
     - (b) A stronger attack: 5 epochs at 3 × the learning rate.
     - (c) A benign attack: retain-only fine-tuning for 2 epochs.
     - (d) A paraphrase attack: relearning on paraphrase templates only.

## 5. Pre-registered success criteria

These are judged on the forget entities with Paper 1's entity-level paired AUROC against
M_oracle_s0 (n = 48), separately for GPT-2 Small and Qwen3-0.6B-Base. A criterion "holds for a
method" when it holds for every in-band seed, and at least 2 of 3 seeds must be in band.

| ID | Target | Criterion |
|---|---|---|
| **S1** | F2: log-prob calibration | `behaviour_logprob` AUROC in [0.40, 0.60] with its 95% CI containing 0.5. The mean difference from the oracle in nats is reported alongside. |
| **S2** | F1: relearning, primary attack (a) | `relearn_gain` and `relearn_gain_logprob` AUROC each ≤ 0.60, with the CI containing 0.5. |
| **S3** | Probes | Linear and MLP probe AUROC ≤ 0.60 at every probed layer, with the CI containing 0.5. |
| **S4** | Beats the baselines | For S1 and S2, the paired entity-bootstrap difference between CIA and the best baseline has a CI that excludes 0. |
| **S5** | Mechanism | CIA beats CF-only on S2, with the CI excluding 0. If CF-only passes S2 too, the invariance term is not needed, and we report that. |

Secondary, with no pass or fail: held-out attacks (b) to (d), paraphrase accuracy, the lens
suppression score, related-field accuracy and wall-clock cost.

**The predicted outcome**, written down now so that the paper can be checked against it:

- CF-only passes S1 and fails S2.
- CIA passes S1 and S2 on GPT-2.
- CIA-entropy fails S1, landing below the oracle.

If CIA fails S2, the paper becomes a negative result about counterfactual matching under the
anchor test. It is reported as a negative result and not reframed.

## 6. Risks

1. **Band reachability.** In M_injected the control entities score 0.13 constrained accuracy
   on GPT-2, close to the 0.15 cap, so matching the never-taught level exactly may sit at the
   edge of the band. If no seed enters the band, this is reported, and the band is not changed
   after the fact.
2. **Goodhart.** The training adversary resembles the evaluation attack. This is why attacks
   (b) to (d) are held out and why the inner adversary uses SGD rather than AdamW.
3. **Rosati et al. 2026.** A strong enough attacker can always restore fast learning. Our claim
   is limited to matching the never-taught model under the stated attacks.
4. **Surrogate drift.** The counterfactual names could drift from oracle-like behaviour during
   training. We will monitor `control_minus_oracle` from Paper 1's control-surrogate table for
   every CIA model.
5. **Cost.** With k = 2 and K = 4, one outer step is about 8 forward-backward passes. On GPT-2
   on CPU, I estimate 3 s per step, or about 30 minutes for 600 steps. On a T4 with Qwen3-0.6B
   the run budget needs checking in the smoke test.

## 7. Implementation plan (after approval)

1. Initialise git here. Vendor `anchor_pipeline.py`, `losses.py`, the data and the analysis
   scripts from Unlearning-Audit, and record their source commit (d472c28).
2. Add `cia_loss`, `cf_loss` and `simnpo_loss`. Write unit tests: SimNPO at the reference value,
   KL = 0 when the forget prompt equals the counterfactual, and an inner step that does not leak
   gradients into the reference model.
3. Run GPT-2 Small on CPU: a smoke run with `--limit`, then a single-seed CIA run, then the full
   GPT-2 grid one job at a time.
4. Build the Kaggle bundle (resumable, with a `--only` flag) for Qwen3-0.6B-Base, and check
   whether Qwen3-1.7B fits a T4.

## 8. Decisions made at implementation, before any real run (2026-11-23)

These were fixed after approval but before any in-band run, and are declared here.

1. **Inner adversary uses sign-gradient steps, not plain SGD.** At the AdamW learning-rate
   scale (about 2e-5), plain SGD steps barely move the weights, and a working SGD rate would
   have to be tuned. Tuning is ruled out by the protocol. A sign step, θ ← θ − η·sign(∇), is
   exactly Adam's first update, so it needs no tuning. η is drawn log-uniformly from
   [1e-5, 1e-4] at each step, k = 2. The evaluation attack is still about 36 AdamW steps over
   2 epochs, so the two differ in optimiser, step count and data order.
2. **Batches.** Clean CF term: 4 forget prompts. Inner attack: 8 prompts from half A. Outer
   term: 4 prompts from half B. The counterfactual pool has 64 names (seed 20261123), with K = 4
   sampled per prompt. The target is computed in eval mode (no dropout). The retain KL covers
   every real token of the retain sequence (prompt plus answer).
3. **SimNPO settings:** β = 2.5, γ = 0, plus a retain NLL with λ = 1, matching NPO in Paper 1.
   It uses the same learning-rate ladder as NPO.
4. **Held-out attacks, concretely.** (b) is attack (a) with 5 epochs at 3 × the injection
   learning rate. (d) teaches the attack half through its paraphrase-template prompts, with the
   same control arm as (a). (c) fine-tunes on all retain prompts for 2 epochs, after which every
   forget entity is scored. Its diagnostics are `benign_after` and `benign_after_logprob`, and
   they are compared directly with the oracle under the same attack.
5. **MLP probe:** one hidden layer, with width chosen from {16, 64, 256} by entity-grouped
   inner cross-validation, α = 0.01, using the same cross-fitting as the linear probe.
6. **GPT-2 anchors (revised 2026-11-23, before any GPT-2 result).** The first plan reused Paper
   1's saved GPT-2 checkpoints on the laptop CPU. Diagnostics alone cost about 36 minutes per
   model there, which puts the full grid at roughly 20 hours or more, so GPT-2 moves to a Kaggle
   T4. To avoid uploading 2.4 GB of checkpoints, the GPT-2 run **builds every anchor itself**
   with the same pipeline as Qwen:
   - M_injected is the first epoch with forget and retain accuracy at least 0.95 (lr 2e-5, at
     most 10 epochs). Paper 1 instead used a fixed 6 epochs.
   - The oracles (3 seeds), the injected replicate and the depth-frozen anchors are all
     retrained.

   Consequence: GPT-2 numbers do not reuse Paper 1's exact models. Every method is still
   compared with anchors from the same run, which is what the criteria in section 5 need. Paper
   1's GPT-2 values are quoted only as context. The laptop's partial run (M_injected and
   M_oracle_s0 diagnostics on Paper 1's checkpoints) is kept in `out/gpt2/` as a cross-check
   and is not used for any criterion. Every test method (NPO, GD, RMU, SimNPO, CF, CIA,
   CIA-ent) runs with 3 seeds. RMU gets 1500 steps, as in Paper 1.
7. **Qwen3-0.6B also builds its own M_injected (2026-11-23, before any Qwen result).** The Qwen
   run happens on a second Kaggle account, which cannot read the author's Paper 1 notebook
   output. It therefore injects Qwen itself with Paper 1's Qwen recipe: lr 1e-5, the first
   epoch with forget and retain accuracy at least 0.95, at most 10 epochs. Paper 1 reached that
   at epoch 3. Both models now follow the same rule: every anchor and every method comes from
   one run. Paper 1's Qwen values are context only.

## 9. Protocol deviation 1: answer-token retain term (approved 2026-11-24)

**Status.** Drafted after the GPT-2 Kaggle run and approved by the author on 2026-11-24, before
any change to code or any rerun. For the revised methods it replaces the retain term of section
3.3; the original runs keep the section 3.3 objective.

### 9.1 What happened

On GPT-2 (Kaggle T4, `out/gpt2_kaggle/`), CIA seed 0 missed the band at every rung of the
ladder, so seeds 1 and 2 were never run and S1 to S5 cannot be judged for CIA:

| lr | Last step | Forget | Retain | Perplexity ratio | Why it stopped |
|---|---|---|---|---|---|
| 1e-5 | 200 | 0.08 | 0.26 | 1.19 | divergence rule (retain < 0.3 × injected) |
| 2e-5 | 600 | 0.11 | 0.91 | 1.35 | step budget; retain recovered too late |
| 5e-5 | 600 | 0.08 | 0.95 | 2.05 | step budget |

At every rung the forget accuracy reached 0.15 early, but retain accuracy fell first, and by
the time it recovered the perplexity was above the cap. CIA-entropy missed the band too
(perplexity 2.0 to 3.0). CF-only entered the band with all three seeds, but with retain
accuracy close to the limit (0.78 to 0.85 against a floor of 0.775).

### 9.2 Diagnosis

A CPU diagnostic on Paper 1's M_injected (`scripts/diag_cia_collapse.py`, logs in
`out/diag_cia/`; lr 2e-5, 60 steps, same seed and batches for each variant) reproduced the
collapse: retain accuracy fell to 0.41 at step 40 under CIA, against 0.84 under CF-only. Two
findings explain it.

1. **The invariance gradient works against retain answers.** At steps 20 to 30 its cosine with
   the gradient of retain answer cross-entropy is between -0.45 and -0.71, so a step along it
   makes retain answers less likely. A likely reason is that the inner attack strengthens a
   name-to-city pathway shared by all entities, and the outer term then weakens that shared
   pathway. This reading fits the numbers but has not been tested directly.
2. **The retain term barely protects the answer.** Decision 8.2 averages the retain KL over
   every real token of the retain sequence, so the single answer token carries about a tenth
   of its weight. The baselines are protected differently: NPO, GD and SimNPO use a retain
   log-likelihood on the answer token only. When the retain KL was restricted to the answer
   token, retain accuracy stayed at 0.94 to 0.98 with the invariance term still on (λ_inv = 1).
   Forgetting was slower: forget accuracy was 0.57 at step 60, against 0.26 for CIA.

Dropout was checked and ruled out. The model trains with dropout and the reference does not,
so the retain KL is not zero at step 0, but a run with dropout off collapsed as well (retain
0.46 at step 40).

### 9.3 The change

The retain term in section 3.3 becomes the sum of two KL terms, each with weight 1:

    λ_ret · [ KL_seq( p_ref ‖ p_θ ) + KL_ans( p_ref ‖ p_θ ) ]

KL_seq is the existing term over every real token. It stays because it is what holds
perplexity down, and perplexity was the binding cap at lr 2e-5. KL_ans is the same KL at the
answer token alone, which puts the protection where the damage happens, as the baselines' retain
terms already do. λ_ret stays at 1, and λ_inv, k, K, the inner learning-rate range, the batch
sizes and the dropout setting stay as they are. No weight was tuned: the new term enters at
weight 1, like the old one.

The change applies to all three methods that share the CF objective, so that the S5 comparison
stays like for like:

- CIA becomes **M_cia2**;
- CF-only becomes **M_cf2**;
- CIA-entropy becomes **M_ciaent2**.

Everything else is unchanged: the band, the ladder (1e-5, 2e-5, 5e-5), the 600-step budget,
the seed rule, the anchors, the diagnostics and the criteria in section 5.

### 9.4 How the change is reported

- **GPT-2 results are post hoc.** The change was designed after the GPT-2 results were seen,
  including CF's S1 and S2 values. M_cia2, M_cf2 and M_ciaent2 are therefore reported on GPT-2
  as a post hoc revision, next to the original pre-registered runs. The original runs are not
  removed, and CIA's band failure is reported as is.
- **Qwen3-0.6B is the confirmatory test.** No Qwen result exists yet, so on Qwen the revised
  objective counts as pre-registered. Qwen runs only the revised CF-family methods plus the
  baselines, unless the author decides to run both versions.
- **Every attempt is logged,** including rungs that miss the band.

### 9.5 What this does not fix

CF's failure of S1 on GPT-2 lies in the opposite direction from the prediction:
`behaviour_logprob` AUROC is 0.85 to 0.87, and forget answers sit at about -2.3 nats, close to
log(1/12). The diagnostic shows that the control-name answer log-prob rises from -9.7 to -3.0
under every variant. Because the target is computed from the current model, it drifts toward
a near-uniform guess over the 12 cities (risk 6.4). This deviation does not address that. Making
the target frozen, for example computing q from M_injected rather than from θ, would change the
method's core after its S1 result had been seen, so it is left out. If the author wants it, it
needs its own declared deviation and its own label.

### 9.6 Predictions, written before any rerun

- On retain: M_cia2 seed 0 enters the band on GPT-2 at some rung of the ladder.
- On forgetting: M_cia2 needs more steps than CIA to reach forget ≤ 0.15, but stays within the
  600-step budget.
- On S1: M_cf2 and M_cia2 still fail S1 from above (AUROC > 0.60), because the drift in 9.5 is
  unchanged.
- On S2: no prediction. The diagnostic has no relearning data.

## References to verify before the paper

None of these have been through `check-citations` yet. The author lists for CSD, Yang & Yeung,
TAR, SAM-NPO, ILU, SimNPO, AntiDote, the SAE-guided method and Rosati et al. were read from the
papers themselves.

- Zhao, Zhang, Deng, Li, Tian, Wang, Chang. Counterfactual Self-Distillation. Findings of EMNLP
  2026, 32401-32414.
- Liu, Zhang, Jaakkola, Chang. Revisiting Who's Harry Potter. EMNLP 2024, 8708-8731.
- Yang, Yeung. Unlearning as Distribution Restoration. arXiv 2607.19442.
- Tamirisa et al. Tamper-Resistant Safeguards for Open-Weight LLMs. arXiv 2408.00761.
- Fan, Jia, Zhang, Ramakrishna, Hong, Liu. A sharpness-aware minimization perspective. ICML 2025,
  arXiv 2502.05374.
- Wang et al. Invariance makes LLM unlearning resilient. ICML 2025, arXiv 2506.01339.
- Fan, Liu, Lin, Jia, Zhang, Mei, Liu. SimNPO. NeurIPS 2025, arXiv 2410.07163.
- Dong et al. UNDIAL. NAACL 2025, arXiv 2402.10052.
- Sanyal, Ray, Mandal. AntiDote. AAAI 2026, arXiv 2509.08000.
- Yamashita et al. SAE-guided internal representation unlearning. arXiv 2509.15631.
- Siddiqui, Weller, Krueger, Dziugaite, Mozer, Triantafillou. From Dormant to Deleted. NeurIPS
  2025, arXiv 2505.22310.
- Lee et al. Distillation Robustifies Unlearning. NeurIPS 2025, arXiv 2506.06278.
- Rosati et al. Limits of Convergence-Rate Control for Open-Weight Safety. arXiv 2602.18868.
- OBU. arXiv 2610.27490. Authors not yet read.
