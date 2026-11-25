# Oracle-matching and tamper-resistant LLM unlearning (2024-2026), as of Nov 2026

Verification legend: **[V]** = title/authors/id checked on the abs/anthology page in this session; **[V-search]** = confirmed only via search-result snippets; **[M]** = from prior knowledge, NOT re-verified this session (check before citing).

## Q1. What do the named methods do, and how do they differ?

### Takeaway
The field splits into (a) *target-distribution* methods that say where the removed probability mass should go (CSD, WHP/Liu et al. deconfounding, UNDIAL, Unilogit, PDU/constrained-entropic, RADNPO, SimNPO's implicit calibration), (b) *constrained/bilevel optimisation* wrappers (BLADE, OFMU, PDU) that change how forget and retain losses trade off but keep conventional forget losses, and (c) *tamper-resistance* methods (TAR, SAM-NPO, ILU, From Dormant to Deleted, UNDO/distillation, AntiDote, SpecDef) that maximise or slow relearning. None of the methods verified here uses "match the retrained oracle's per-item log-prob and relearning speed" as its training objective. CSD comes closest on the distribution, and Yang & Yeung come closest on evaluation.

### Cited Findings

**Counterfactual Self-Distillation (CSD)** [V]: Ying Zhao, Yihui Zhang, Mengyi Deng, Xin Li, Yuan Tian, Wei Wang, Yi Chang (Jilin Univ.; HKUST-GZ/HKUST). *Findings of EMNLP 2026*, pp. 32401-32414. Code: github.com/zy1998-c/csd. No arXiv id was found. — [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.1522/)
- Framing: unlearning is treated as distribution shaping. The ideal post-unlearning next-token distribution p* is what a retrained model r (trained on S_R only) would output. The "oracle" loss is Σ_t m_t KL(r(·|y<t,f) || p_θ(·|y<t,f)), a forward KL with the teacher first, on answer/continuation positions m_t. — [CSD PDF, §3.2 Eq. 3](https://aclanthology.org/2026.findings-emnlp.1522/)
- Teacher: the core entity e is replaced by K type-consistent *fictitious* names that an LLM generates (K=3 in the experiments). The teacher is q_t = (1/K) Σ_i sg[g_θ(·|y<t, f̂^i)], an average in *probability space* (not logits) of the **current** model's stop-gradient predictions. — [CSD §3.3 Eq. 5](https://aclanthology.org/2026.findings-emnlp.1522/)
- Rollouts y are sampled once from the **fixed original model g0**, not from the evolving student. The authors chose this to avoid "moving-target instability", so the token positions are off-policy and only the teacher distribution is self/current. The loss is L_unlearn = Σ_t m_t KL(q_t || p_θ) plus L_retain = Σ_t n_t KL(g0(·|s) || g_θ(·|s)) on S_R. — [CSD §3.2-3.4, Eqs. 2, 6-8](https://aclanthology.org/2026.findings-emnlp.1522/)
- Evaluation: TOFU (Forget01/05/10; MU and Forget Quality, where FQ is TOFU's KS test against the official retrained model) and RWKU, on Llama-3.1-8B-Instruct. Baselines are GA, NPO, SimNPO, DPO, RT, AltPO, PALU, plus +GDR variants. They also report "OSD (Oracle Self-Distillation)", which uses the official TOFU retrained model as the teacher, as an upper-reference. Example: Forget10 CSD MU 0.548 / FQ 0.101 vs OSD 0.578 / 0.101. — [CSD Tables 1-2](https://aclanthology.org/2026.findings-emnlp.1522/)
- Figure 1 shows that the retrained model's top-5 tokens at a TOFU answer position are diffuse (top-1 p≈0.97 for "Le" in one example, which is not a flattened distribution). CSD puts ~0.03-0.05 on each plausible token. — [CSD Fig. 1](https://aclanthology.org/2026.findings-emnlp.1522/)
- In pages 1-5 there is no per-item oracle log-prob comparison, no relearning/savings measurement, and no probes. Comparison to the oracle is only distributional (KS-based FQ). (Later pages and appendices were not read.) — [CSD PDF](https://aclanthology.org/2026.findings-emnlp.1522/)
- Related: CUSE (arXiv 2610.14763) applies counterfactual guidance plus on-policy self-distillation to fine-grained *multimodal* unlearning [V-search]. — [arXiv 2610.14763](https://arxiv.org/abs/2610.14763)
- An informal GitHub issue (not peer reviewed, different setting) reports that counterfactual-distillation unlearning reduced system-prompt adherence. — [GitHub issue](https://github.com/Shadow-LLM/failure-cases/issues/238)

**Revisiting Who's Harry Potter (WHP+)** [V]: Yujian Liu, Yang Zhang, Tommi Jaakkola, Shiyu Chang. arXiv 2407.16997 (v1 Jul 24 2024, v2 Oct 7 2024). The task asked for EMNLP 2024; the abs page lists no venue, so EMNLP 2024 Findings is [M]. Knowledge of the target is modelled as a *confounder* between input and output, and unlearning becomes deconfounding. The resulting algorithm contains WHP as a special case. The paper reports good behaviour on criteria it does not optimise for (no gibberish, no fabricated facts about the target, jailbreak resistance). — [arXiv 2407.16997](https://arxiv.org/abs/2407.16997)
- [M] Mechanism, not verified on the abs page: the teacher is the original model's prediction averaged over prompts where the target name is replaced by other (fictitious/other) names. This is the direct conceptual ancestor of CSD. CSD's teacher is the *current* model plus fixed g0 rollouts, whereas WHP+ distills from the frozen original model under name substitution. CSD does not cite Liu et al. in the pages read.

**Unlearning as Distribution Restoration** [V]: Sen Yang, Yuen-Hei Yeung. arXiv 2607.19442 (21 Jul 2026), no venue listed. This is an evaluation/certification paper, not a new optimiser. — [arXiv 2607.19442](https://arxiv.org/abs/2607.19442)
- It uses a controlled invented-fact testbed with a matched retraining reference (never-learned). Methods judged "adequate" by the usual trained-probe criterion still put held-out forget facts **~2.82 nats below** the never-learned level. They over-suppress, which matches our NPO/GD finding. — [arXiv 2607.19442](https://arxiv.org/abs/2607.19442)
- The audit covers 45 model-seed cells across 5 architecture families. A base-anchored held-out screen rejects the injected model in 45/45, accepts the reference in 44/45, and partially detects entity-routing suppression in 35/45. Damage-relative recalibration certifies 15/45, and its selections fall within retraining noise (0.80 nats). The common trained-probe criterion sits 5.17 nats away. A fixed-magnitude **logit-suppression attack** defeats the full forward-only battery in 12/45 cells. An identifiability theorem says which facts admit an oracle-free forget threshold, with TOFU as the boundary case. — [arXiv 2607.19442](https://arxiv.org/abs/2607.19442)

**UNDIAL** [V-search for id/title; authors M]: "Self-Distillation with Adjusted Logits for Robust Unlearning in LLMs", arXiv 2402.10052. [M] Authors are Yijiang River Dong, Hongzhou Lin, Mikhail Belkin, Ramon Huerta, Ivan Vulić; venue NAACL 2025. [M] Objective: the teacher is the original model's logits with the **target token's logit reduced by a fixed γ** (the others are untouched), followed by softmax and KL/CE distillation into the student. This is a *mass-conserving, single-token logit-shift* target, the closest prior art to "modify only the forget token's logit". γ is a global hyperparameter and is not calibrated to a never-learned level. — [arXiv 2402.10052](https://arxiv.org/pdf/2402.10052)

**Unilogit** [V-search]: "Robust Machine Unlearning for LLMs Using Uniform-Target Self-Distillation", arXiv 2505.06027. The target token's logit is set adaptively so that the target's probability becomes uniform (1/V) while the other logits stay fixed. The paper states that the retrained model is the ideal distillation target but is unavailable. [M] Authors: Stefan Vasilev et al. — [arXiv 2505.06027](https://arxiv.org/pdf/2505.06027)

**SHRED** [V-search]: "Retain-Set-Free Unlearning via Self-Distillation with Logit Demotion", arXiv 2605.07482. This is another logit-demotion self-distillation target; details are unread. — [arXiv 2605.07482](https://arxiv.org/pdf/2605.07482)

**RADNPO** [V]: Shenghan Tan, Ziyi Zhou, Wenpeng Hu, Mengyuan Zhang. arXiv 2609.34251 (28 Sep 2026), cs.CR, no venue. A reference-free NPO variant that contrasts each forget target with the non-target tokens the current model favours, so suppressed mass is redistributed rather than piling onto a few tokens. Token-level strength is scaled by target confidence and next-token concentration. Evaluated on TOFU and MUSE. Motivation: "target suppression alone does not sufficiently constrain the next-token distribution." — [arXiv 2609.34251](https://arxiv.org/abs/2609.34251)

**BLADE** [V-search]: "Bilevel Low-rank Augmented-Lagrangian Erasure for LLM Unlearning". Md Toufikuzzaman, Ahmad Mousavi, Dongwon Lee. EMNLP 2026 main (2026.emnlp-main.953), arXiv 2608.22557. Constrained bilevel / augmented-Lagrangian training with low-rank updates. It targets unbounded forget losses that hurt coherence and fixed-weight balancing. Self-reported gains: ~6% TOFU, 9% MUSE Books, 7% KnowUndo, plus stability over 4 sequential unlearning steps. — [ACL Anthology](https://aclanthology.org/2026.emnlp-main.953/); [arXiv 2608.22557](https://arxiv.org/abs/2608.22557)

**OFMU** [V-search]: Sadia Asif, Mohammad Mohammadi Amiri. ICLR 2026, arXiv 2509.22483. Penalty-based bilevel optimisation: inner maximisation for forgetting with a similarity-aware penalty that decorrelates forget and retain gradients, and outer minimisation to restore utility. Covers vision and language. — [arXiv 2509.22483](https://arxiv.org/abs/2509.22483); [mlanthology](https://mlanthology.org/iclr/2026/asif2026iclr-ofmu/)

**PDU / Constrained Entropic Unlearning** [V-search]: Taha Entesari, Arman Hatami, Rinat Khaziev, Anil Ramakrishna, Mahyar Fazlyab. NeurIPS 2025, arXiv 2506.05314. The forget loss is a logit-margin **flattening** loss that pushes the forget-set output toward **uniform**. Retention is a hard constraint with a primal-dual multiplier λ. Evaluated on TOFU and MUSE. Its target, like CSD's in our testbed, flattens rather than calibrates. — [arXiv 2506.05314](https://arxiv.org/html/2506.05314v2); [NeurIPS](https://papers.nips.cc/paper_files/paper/2025/hash/f346824d37ce8d0ab8f5920514934b8f-Abstract-Conference.html)

**Rank-Spread Flip**: **no source found**. An exact-phrase search returned nothing. It may be internal or project terminology, or a misremembered name. — [search, none]

**Limits of Convergence-Rate Control (SpecDef)** [V]: Domenic Rosati, Xijie Zeng, Hong Huang, Sebastian Dionicio, Subhabrata Majumdar, Frank Rudzicz, Hassan Sajjad. arXiv 2602.18868 (21 Feb 2026), submitted to ICML 2026. Training-resistance is cast as convergence-rate control via spectral reparameterisation. SpecDef provably slows first- and second-order optimisation in non-adversarial settings. However, an informed attacker can restore fast convergence at the cost of a *linear* increase in model size. Overcoming this requires methods "not equivalent to controlling convergence rate". — [arXiv 2602.18868](https://arxiv.org/abs/2602.18868)

**AntiDote** [V]: Debdeep Sanyal, Manodeep Ray, Murari Mandal. arXiv 2509.08000 (6 Sep 2025), no venue. Bilevel adversarial training: an adversary *hypernetwork* generates malicious LoRA weights conditioned on the defender's activations, and the defender is trained to nullify them. The paper claims up to 27.4% more robustness across 52 red-teaming attacks with under 0.5% utility drop. It targets safety tamper resistance, not oracle matching. — [arXiv 2509.08000](https://arxiv.org/abs/2509.08000)

**Relearning convergence delay** [V]: Khoa Tran, Simon S. Woo. arXiv 2604.09391 (Apr 2026), cs.LG/cs.CV. This introduces "relearning convergence delay" as a **metric** and an Influence Eliminating Unlearning framework (forget-set degradation plus weight decay and noise). The title frames the goal as *maximising* delay, not matching the retrained model's delay. — [arXiv 2604.09391](https://arxiv.org/abs/2604.09391)

**Do unlearning algorithms learn the right features?** [V]: Polina Dolgova, Amartya Sanyal, Sebastian U. Stich. arXiv 2611.06681 (4 Nov 2026). Output-matching to retraining can hide feature mismatches, and one gradient step on the head can break output agreement. They propose a feature-recovery measure. Across 8 methods, good standard metrics often coexist with failure to recover the retrained model's features. That mismatch **predicts later divergence from retraining during relearning**, and correcting it reduces the divergence. — [arXiv 2611.06681](https://arxiv.org/abs/2611.06681)

**Prior-knowledge entries, not re-verified this session [M]** (check abs pages before citing):
- **TAR**, arXiv 2408.00761, Tamirisa et al. (Rishub Tamirisa, Bhrugu Bharathi, Long Phan, Andy Zhou, Alice Gatti, Tarun Suresh, Maxwell Lin, Justin Wang, Rowan Wang, Ron Arel, Andy Zou, Dawn Song, Bo Li, Dan Hendrycks, Mantas Mazeika), ICLR 2025. Meta-learning: the inner loop samples fine-tuning attacks (first-order MAML-style), and the outer loop maximises an adversary-side "tamper-resistance loss" (entropy/negative CE on the forget domain) after K attack steps, plus a retain representation loss. Limitation: later work showed robustness is brittle to attack choices such as LR and optimiser, and utility drops.
- **SimNPO**, arXiv 2410.07163, Chongyu Fan, Jiancheng Liu, Licong Lin, Jinghan Jia, Ruiqi Zhang, Song Mei, Sijia Liu (NeurIPS 2025). NPO without a reference model: −(2/β) log σ(−(β/|y|) log π_θ(y|x) − γ), a length-normalised reward with margin γ. The *reference-free* design avoids NPO's over-weighting of already-forgotten examples. In our testbed it lands near the oracle, but nothing in its objective targets the oracle level, so this is plausibly accidental (γ and β set where the sigmoid saturates).
- **SAM-NPO**, arXiv 2502.05374, Chongyu Fan, Jinghan Jia, Yihua Zhang, Anil Ramakrishna, Mingyi Hong, Sijia Liu (ICML 2025). Relearning robustness is cast as min-max over weight perturbations. SAM (and other smoothing methods) applied to NPO increases resistance to relearning attacks and jailbreaks. It evaluates relearning attack success, not savings relative to a retrained model.
- **ILU**, arXiv 2506.01339, Changsheng Wang, Yihua Zhang, Jinghan Jia, Parikshit Ram, Dennis Wei, Yuguang Yao, Soumyadeep Pal, Nathalie Baracaldo, Sijia Liu (ICML 2025). An IRM-style invariance regulariser (gradient-norm penalty on a dummy classifier over fine-tuning-task "environments") added to NPO/RMU, so that unlearning survives unanticipated downstream fine-tuning.
- **From Dormant to Deleted**, arXiv 2505.22310, Shoaib Ahmed Siddiqui, Adrian Weller, David Krueger, Gintare Karolina Dziugaite, Michael C. Mozer, Eleni Triantafillou. Mostly vision-scale study: relearning attacks recover "forgotten" data even from few/unrelated examples. Weight-space properties (distance from the original weights, linear mode connectivity) predict resistance. They propose weight-space regularisation (e.g. pushing away from the original, weight-distortion/noise) for tamper resistance and argue that even the retrained oracle relearns at a certain rate.
- **Distillation Robustifies Unlearning (UNDO)**, arXiv 2506.06278, Bruce W. Lee, Addie Foote, Alex Infanger, Leni Shor, Harish Kamath, Jacob Goldman-Wetzler, Bryce Woodworth, Alex Cloud, Alexander Matt Turner. An output-level unlearned teacher is distilled into a **noised/re-initialised** student ("Unlearn-Noise-Distill-on-Outputs"). Robustness to relearning approaches a data-filtered (never-trained) oracle, with a compute/robustness trade-off tuned by noise level. **Explicitly compares relearning curves against an oracle trained without the forget data.** This is the closest paper to "match the oracle's relearning", but matching is achieved by construction (distillation from scratch), not by a savings objective.
- **WGA** (weighted gradient ascent), from Qizhou Wang et al., "Rethinking LLM Unlearning Objectives: A Gradient Perspective and Go Beyond" (ICLR 2025, arXiv 2502.19301): GA reweighted by p(y_t)^α per token. **SatImp**: Puning Yang, Qizhou Wang, Zhuo Huang, Tongliang Liu, Chengqi Zhang, Bo Han, "Exploring Criteria of Loss Reweighting to Enhance LLM Unlearning" (ICML 2025, arXiv 2505.11953): combines saturation and importance token weighting. **CE-U**: Bo Yang, "Cross Entropy Unlearning", arXiv 2503.01224. CE against the model's own logits with the target logit masked to −∞, i.e. mass is renormalised over non-target tokens. **IdkDPO / IdkNLL**: TOFU/NPO-era baselines implemented in OpenUnlearning. IdkNLL is NLL on "I don't know" responses; IdkDPO is DPO with IDK as preferred and the true answer as dispreferred.
- **PALU** (Zhai et al., 2026) is cited by CSD as "enforcing local top-K uniformity over logits" [V via CSD related work]. — [CSD PDF](https://aclanthology.org/2026.findings-emnlp.1522/)

### Inferences
- In terms of the target distribution: GA/GD/NPO/WGA/SatImp give **unbounded push-down** (overshoot below never-learned, which matches Yang & Yeung's 2.82-nat finding and ours). PDU/PALU/Unilogit **flatten** toward uniform. UNDIAL gives a **fixed γ logit shift** (mass-conserving, uncalibrated). CE-U **removes** the target. CSD/WHP+ give a **name-substituted counterfactual average**, which flattens over the answer class when few substitutes are averaged and the answer space is small (12 cities). This explains our result above the oracle: averaging K predictions in probability space over random fictitious names mixes in the model's "default city" priors. A true never-taught model would likely be *peaked on a prior city*, not on the average. RADNPO redistributes toward competitors but is still reference-free.
- CSD's rollouts are fixed g0 samples (off-policy positions), while its teacher uses the current model. Our implementation ("on-policy") differs from the paper on this point and should be described as a variant.
- Tamper-resistance work (TAR, SAM-NPO, ILU, Dormant-to-Deleted, AntiDote, SpecDef, convergence-delay) **maximises** resistance. Only UNDO and Dolgova et al. treat the retrained oracle's relearning behaviour as the reference. Rosati et al.'s impossibility result suggests "slower than oracle" is not achievable against informed attackers anyway, which argues for oracle-matching savings as the right goal.

### Gaps
- "Rank-Spread Flip": no source found.
- CSD appendices (theory in App. G, any relearning experiments) were not read. The arXiv version of CSD was not located.
- UNDIAL authors/venue, TAR, SimNPO, SAM-NPO, ILU, Dormant-to-Deleted, UNDO, WGA, SatImp, CE-U: details are from prior knowledge and the abs pages were not re-fetched this session (tool budget).
- The Liu et al. EMNLP 2024 venue is not confirmed on the abs page.

## Q2. Does any 2025-2026 paper use never-taught / control / fictitious entities of the same model as a calibration target for the forget-answer level?

### Takeaway
Fictitious substitute entities are used as a **teacher distribution** (CSD; WHP+ in 2024; CUSE for multimodal), but not as a **scalar calibration level** for the forget answer's log-prob. Yang & Yeung (2607.19442) use held-out never-learned facts as a base-anchored *screen* and certification threshold, not as a training target.

### Cited Findings
- CSD builds its teacher from LLM-generated fictitious type-consistent names, averaging the model's predictions (K=3). It is a full-vocabulary distribution target, not a level calibration. — [CSD](https://aclanthology.org/2026.findings-emnlp.1522/)
- Yang & Yeung's "base-anchored held-out screen" and "damage-relative recalibration" compare forget-fact likelihood to the never-learned level (held-out facts) and find typical methods 2.82 nats below it. Their theorem characterises when an oracle-free forget threshold is identifiable. — [arXiv 2607.19442](https://arxiv.org/abs/2607.19442)
- Unilogit calibrates the target to uniform (1/V), not to a never-taught level. — [arXiv 2505.06027](https://arxiv.org/pdf/2505.06027)

### Inferences
- Using the same model's predictions on never-taught control names to set a **per-item target log-prob** for the forget token (then optimising toward that level) appears to be unclaimed as of Nov 2026. Yang & Yeung's identifiability result is the theoretical counterpart to cite and engage with: it says when such a threshold is well-defined.

### Gaps
- Searches were not exhaustive (about 15-call budget). A dedicated search of OpenReview ICLR 2027 submissions is recommended.

## Q3. Does any paper explicitly match a retrained model's relearning speed (savings) as a training objective?

### Takeaway
No such paper was found. Relearning speed appears as a metric (Tran & Woo; Fast-NTK's epochs-to-loss; UNDO's relearning curves vs a data-filtered oracle) or as something to maximise (TAR, SAM-NPO, SpecDef). Dolgova et al. show that feature mismatch predicts relearning divergence from retraining, which is evidence that matching outputs is insufficient.

### Cited Findings
- Relearning convergence delay is proposed as a metric. The title frames it as maximising delay. — [arXiv 2604.09391](https://arxiv.org/abs/2604.09391)
- Fast-NTK measures epochs to reach training loss < 0.05 on the forget set, with a retain-only model as reference. — [arXiv 2312.14923](https://arxiv.org/pdf/2312.14923) (via search snippet)
- A retrained model that never saw the forget set still "recognises" 10% of forget images across seeds (DeepUnlearn), so the oracle itself is not zero. — [arXiv 2410.01276](https://arxiv.org/pdf/2410.01276) (via search snippet)
- Even the matched reference fails an absolute retain/round-trip certificate in most cells (fully certifies in 1/45). — [arXiv 2607.19442](https://arxiv.org/abs/2607.19442)
- Feature mismatch predicts divergence from retraining under relearning. — [arXiv 2611.06681](https://arxiv.org/abs/2611.06681)
- Convergence-rate control has a fundamental adversarial limit. — [arXiv 2602.18868](https://arxiv.org/abs/2602.18868)

### Inferences
- An outer loss that penalises |savings(unlearned) − savings(oracle)| (two-sided), rather than maximising post-attack loss as TAR does, would be novel. Our TAR-like experiment (oracle-calibrated outer loss hurting retain answers) is consistent with the known TAR utility cost. That makes it a useful negative result, especially paired with Rosati et al.'s limit.

### Gaps
- The full text of 2604.09391 was not read, so whether it compares to retrain delay is unconfirmed.

## Q4. Does any paper's target modify only the forget token's logit to a calibrated level (mass-conserving), rather than flattening or pushing to −inf?

### Takeaway
Partially. UNDIAL (fixed γ logit reduction on the target token, others untouched) and Unilogit (target logit set adaptively so p_target = 1/V) are mass-conserving single-logit self-distillation targets. SHRED (logit demotion) is similar. None calibrates the level to a never-taught or retrained reference.

### Cited Findings
- UNDIAL: self-distillation with adjusted logits. — [arXiv 2402.10052](https://arxiv.org/pdf/2402.10052) (mechanism details [M])
- Unilogit: uniform-target self-distillation. Notes the retrained model is the ideal but unavailable target. — [arXiv 2505.06027](https://arxiv.org/pdf/2505.06027)
- SHRED: self-distillation with logit demotion, retain-set-free. — [arXiv 2605.07482](https://arxiv.org/pdf/2605.07482)
- Yang & Yeung's fixed-magnitude logit-suppression *attack* defeats forward-only certification in 12/45 cells. A single-logit calibrated target may therefore pass forward tests while leaving representations intact (probe/logit-lens recoverable). — [arXiv 2607.19442](https://arxiv.org/abs/2607.19442)

### Inferences
- "Shift only the forget-token logit to the never-taught level estimated from control names" is a natural, apparently unpublished combination of UNDIAL/Unilogit mechanics with an oracle-free calibration. It must be shown not to be the cosmetic logit-suppression that Yang & Yeung attack. Pair it with probe, logit-lens and relearning-savings parity against the oracle.

### Gaps / What is still open (synthesis)
- No method found trains toward per-item **oracle parity** on log-prob *and* relearning savings *and* internal (probe) recoverability simultaneously.
- Theory on when an oracle-free target is identifiable exists (Yang & Yeung) but has not been turned into a training objective.
- Tamper resistance via "slower than oracle" is bounded by Rosati et al. Matching oracle savings (two-sided) is an unexplored objective.
- Counterfactual teachers (CSD/WHP+) lack analysis of small closed answer spaces, where averaging flattens toward the class prior and overshoots above the oracle (our finding). The papers report only KS-based TOFU FQ, not per-item log-prob vs oracle.
- Feature-level mismatch (Dolgova et al.) suggests output-level matching objectives will diverge under relearning. That is testable in our probe/logit-lens setup.
