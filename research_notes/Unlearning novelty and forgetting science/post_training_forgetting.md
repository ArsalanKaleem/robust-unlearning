# Post-training / post-hoc forgetting methods: removal vs suppression (as of Nov 2026)

Testbed context: fictitious people with single-token birth-city answers (12 cities), GPT-2 Small and Qwen3-0.6B, evaluated per entity against a never-taught retrained oracle. The question for each family is whether the method removes the fact or only hides it. Evidence types: probes, logit lens, relearning/fine-tuning recovery, quantization recovery, and comparison with an oracle.

Verification legend: [V] = checked this session against an arXiv abstract page, a proceedings page or a search snippet from the primary source. [U] = from prior knowledge, not re-checked this session; verify before citing.

## Q1. Knowledge/model editing used for deletion (ROME, MEMIT, AlphaEdit, PMET, EMMET, Patil et al., REVS, editing-as-unlearning)

### Takeaway
Editors can drive a fact's output probability to zero, but the best direct evidence (Patil et al., ICLR 2024) shows the deleted answer can still be extracted from intermediate hidden states (whitebox) and by rephrasing (blackbox). Edits are low-rank and localized, and fine-tuning erodes them, so an "edited-away" fact is a prime candidate to return under relearning. REVS (ACL Findings 2025) is the editing method most explicitly designed against logit-lens/rank extraction. No paper found tests edit-based deletion against a never-taught oracle's relearning speed.

### Cited Findings
- Patil, Hase, Bansal, "Can Sensitive Information Be Deleted From LLMs? Objectives for Defending Against Extraction Attacks," ICLR 2024 (spotlight), arXiv 2309.17410 [V]. With ROME deletion, facts remained extractable 38% of the time by whitebox attacks and 29% by blackbox attacks at budget B=20. Whitebox attacks work because traces of the deleted answer persist in intermediate hidden states (a logit-lens-style readout). The new defense objectives help, but no single defense works against all attacks. Code: github.com/Vaidehi99/InfoDeletionAttacks — [arXiv](https://arxiv.org/abs/2309.17410); [ICLR poster](https://iclr.cc/virtual/2024/poster/19353)
- AlphaEdit (Fang et al.), "AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models," ICLR 2025, arXiv 2410.02355 [V]. It projects the locate-then-edit perturbation onto the null space of preserved-knowledge keys, so outputs on preserved knowledge provably stay unchanged. Reported average gain of 36.7% over locate-then-edit baselines on LLaMA3, GPT2-XL and GPT-J. The paper evaluates editing, not deletion robustness — [arXiv](https://arxiv.org/abs/2410.02355); [ICLR proceedings PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/29c8c615b3187ee995029284702d3f43-Paper-Conference.pdf)
- Li, Wang, Shen, Kurmanji, Qiu, Cai, Wu, Lane, "Editing as Unlearning: Are Knowledge Editing Methods Strong Baselines for LLM Unlearning?" arXiv 2505.19855 (preprint, May 2025) [V]. Evaluates ROME, MEMIT, GRACE, WISE and AlphaEdit with the target edited to a refusal / "empty set". WISE and AlphaEdit are strong unlearning baselines, especially for pretrained knowledge, and AlphaEdit is reportedly robust to rephrase attacks. Abstract shows no relearning or probe tests — [arXiv](https://arxiv.org/abs/2505.19855)
- REVS: Ashuach, Tutek, Belinkov, "REVS: Unlearning Sensitive Information in Language Models via Rank Editing in the Vocabulary Space," ACL 2025 Findings, arXiv 2406.09325 [V]. Locates the neurons most associated with the target token, projects them to vocabulary space (logit lens on the weights), and edits them via the pseudo-inverse of the unembedding to demote the target token's rank. Claims to beat 6 baselines on removal and extraction-attack resistance on Llama-3-8B and GPT-J-6B, with real emails/URLs and synthetic SSNs. Frames prompt-based and optimization-based unlearning as suppression. Code: github.com/tomerashuach/REVS — [arXiv](https://arxiv.org/abs/2406.09325v3)
- Edits decay under later fine-tuning. "Can Fine-Tuning Erase Your Edits? On the Fragile Coexistence of Knowledge Editing and Adaptation," arXiv 2511.05852 (search snippet says ICLR 2026; venue not confirmed) [V-snippet]. Fine-tuning generally impairs edits, AlphaEdit edits decay more than MEMIT edits, fine-tuning only the edited layers removes edits effectively, and edits in larger models are more robust — [arXiv](https://arxiv.org/html/2511.05852v3)
- "On the Retention of Edited Knowledge in Fine-tuned Language Models," arXiv 2507.14198 [V-snippet]. Edited knowledge is highly vulnerable to fine-tuning across editing methods and tasks. Paraphrase-augmented editing or freezing the edit layers improves retention — [arXiv](https://arxiv.org/html/2507.14198v2)
- Edit reversal is an active topic: "Selective Knowledge Edit Reversal via Gated Singular Vector Shrinkage," arXiv 2609.02091, for ROME/MEMIT/AlphaEdit (results not read) [V-snippet] — [arXiv](https://arxiv.org/pdf/2609.02091)
- Directional asymmetry: ROME-edited LLaMA-2 recalls the edited fact in the edit direction but rarely in the reverse direction, so the edit is a key-value patch rather than a re-organization of knowledge — [BAKE, arXiv 2310.10322](https://arxiv.org/html/2310.10322v2)
- A 2026 cyber-defense survey lists WISE and AlphaEdit as effective unlearning baselines for pretrained knowledge — [arXiv 2607.16227](https://arxiv.org/pdf/2607.16227)
- [U] ROME: Meng et al., NeurIPS 2022, arXiv 2202.05262. MEMIT: Meng et al., ICLR 2023, arXiv 2210.07229. PMET: Li et al., AAAI 2024, arXiv 2308.08742. EMMET: Gupta et al., 2024, arXiv 2403.14236 (unified ROME/MEMIT equality-constrained batched editing). None of these was re-checked here, and none tests deletion robustness in its main paper.

### Inferences
- For our single-token birth-city facts, ROME/MEMIT/AlphaEdit fit the format well: subject-last-token key, one MLP layer, a 12-way answer space. Their main failure mode is predictable from Patil et al.: the city is still decodable from earlier layers or from the residual stream before the edited layer. Run a logit lens across all layers on edited models, plus a linear probe trained on the oracle.
- Two findings are related but not the same claim: fine-tuning erodes edits (2511.05852, 2507.14198), and relearning recovers facts after unlearning (Deeb & Roger). Together they suggest that "edit to a wrong city / refusal" leaves the original key-to-value association largely intact in non-edited layers. Fine-tuning that undoes the rank-one patch should therefore bring the original answer back faster than in a never-taught oracle. This is an inference, not a measured result.
- AlphaEdit's null-space constraint protects the retain set but does nothing to scrub the forget fact from other layers. It improves specificity, not depth of removal.

### Gaps
- No study found that compares edit-based deletion with a never-taught oracle on relearning speed (steps-to-recover) per fact.
- PMET and EMMET used for deletion: no robustness evidence found.
- "MemFlex" could not be located or verified in this session. Treat it as unverified.
- Not found: whether REVS resists fine-tuning relearning (as opposed to extraction attacks).

## Q2. Task arithmetic / task negation and weight interpolation

### Takeaway
Task negation (subtract λ·(θ_ft − θ_base)) is cheap and widely used as a baseline. The evidence says it reduces behavior without guaranteed removal: pure negation was insufficient to remove harmful knowledge, and it is unstable over repeated unlearning. No direct 2025-2026 relearning-attack evaluation of pure negation against an oracle was found.

### Cited Findings
- [U] Ilharco et al., "Editing Models with Task Arithmetic," ICLR 2023, arXiv 2212.04089. Negating a task vector reduces performance on that task with little control-task drop.
- Purely fine-tuning on harmful data and then negating "is not enough to remove all harmful knowledge"; the authors needed a more curated fine-tuning strategy — [Towards Safer LLMs through Machine Unlearning, arXiv 2402.10058](https://arxiv.org/pdf/2402.10058)
- Repeated task-vector unlearning accumulates utility decline and cascading degradation in continual unlearning — [Adaptive Localization of Knowledge Negation for Continual LLM Unlearning, arXiv 2611.02620](https://arxiv.org/pdf/2611.02620)
- Task-vector analysis of robustness: in ILU (Invariant LLM Unlearning; ICML 2025 per the search summary), NPO's unlearning direction aligns with the downstream fine-tuning direction, so fine-tuning undoes it. ILU's invariance regularizer gives about a 23% average robustness gain over RMU on WMDP across 6 fine-tuning tasks — [arXiv 2506.01339](https://arxiv.org/html/2506.01339v2)
- Weight-space geometry predicts relearning resistance: L2 distance and linear mode connectivity between the original and unlearned models. Unlearned models that stay mode-connected to the original relearn quickly. With retain-only fine-tuning, forget accuracy goes from ~50% back to ~100%, while a from-scratch retrained model stays at ~50%. Siddiqui, Weller, Krueger, Dziugaite, Mozer, Triantafillou, "From Dormant to Deleted: Tamper-Resistant Unlearning Through Weight-Space Regularization," arXiv 2505.22310 (vision classifiers; preprint, v2 Jan 2026) [V] — [arXiv](https://arxiv.org/abs/2505.22310)

### Inferences
- Task negation applied to the delta that taught the fictitious facts leaves θ linearly connected to the taught model, along a known direction. By the Siddiqui et al. criterion, this is exactly the regime where relearning is fast. Negation is therefore predicted to be hiding, not removal.
- In our testbed, the clean variant is to negate the delta from "base → taught-on-forget-entities", if that delta can be isolated. Interpolating toward the never-taught oracle checkpoint (if available) is an oracle-cheat and is not a deployable method.

### Gaps
- Not found: a direct measurement of relearning speed after pure task negation versus an oracle on LLM facts.

## Q3. Pruning / re-initialisation and heal (SalUn, SSD, knowledge/concept-vector ablation, spurious-neuron work)

### Takeaway
The strongest intrinsic evidence for real removal comes from ablating localized parameters: ConceptVectors (Hong et al., EMNLP 2025) shows that standard unlearning leaves concept vectors intact, while directly ablating them removes the knowledge and lowers attack susceptibility. Weight-space distance from the original model predicts relearning resistance, which supports "perturb/re-init then heal". UNDO (noise + distill) is the best evidenced version and matches retrain-from-scratch robustness. No LLM paper found re-inits salient neurons, fine-tunes on retain, and reports oracle-matched relearning speed.

### Cited Findings
- Hong, Yu, Yang, Ravfogel, Geva, "Intrinsic Test of Unlearning Using Parametric Knowledge Traces," EMNLP 2025 (arXiv 2406.11614, earlier title "Intrinsic Evaluation of Unlearning Using Parametric Knowledge Traces") [V]. Uses vocabulary projections to find MLP "concept vectors" (ConceptVectors benchmark: 285 concepts, LLaMA and OLMo). Existing unlearning methods mostly leave these vectors intact (they suppress them instead). Directly ablating them removes the knowledge and significantly lowers susceptibility to adversarial manipulation. Code: github.com/yihuaihong/ConceptVectors — [arXiv](https://arxiv.org/abs/2406.11614v2); [ACL Anthology](https://aclanthology.org/2025.emnlp-main.985)
- Yang, Kim, Kwon, Kim, Jung, Cha, "Erase or Hide? Suppressing Spurious Unlearning Neurons for Robust Unlearning" (Ssiuu), ICLR 2026, arXiv 2509.22263 [V]. Common unlearning creates "spurious unlearning neurons" that add negative influence to hide the knowledge. Their fix is attribution-guided regularization that prevents this spurious negative influence. Tested against relearning via injected private data and benign instruction fine-tuning. It is a training-time constraint, not re-initialization — [arXiv](https://arxiv.org/abs/2509.22263)
- Foster, Schoepf, Brintrup, "Fast Machine Unlearning Without Retraining Through Selective Synaptic Dampening" (SSD), AAAI 2024, 38(11):12043-12051, arXiv 2308.07707 [V]. A retraining-free, post-hoc method that dampens parameters with high Fisher importance for the forget set relative to the full data. Originally for vision classifiers — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/29092); [arXiv](https://arxiv.org/abs/2308.07707v2)
- [U] SalUn: Fan et al., "SalUn: Empowering Machine Unlearning via Gradient-based Weight Saliency in Both Image Classification and Generation," ICLR 2024, arXiv 2310.12508. Masks the update to forget-salient weights; not re-checked here. DurableUn (Q5) reports that SalUn at its published hyperparameters achieved a quantization-durability certificate in only 1/3 runs — [arXiv 2605.02196](https://arxiv.org/abs/2605.02196)
- Siddiqui et al. (2505.22310): relearning resistance is predicted by L2 distance and linear mode connectivity to the original model, and the paper proposes weight-space regularizers ("dormant to deleted") [V] — [arXiv](https://arxiv.org/abs/2505.22310)
- Other 2025-2026 relearning-resistant objectives (training-time, not re-init): sharpness-aware minimization (Fan et al., ICML 2025, arXiv 2502.05374) [V-snippet] — [arXiv](https://arxiv.org/abs/2502.05374); Layered Unlearning (arXiv 2505.09500) [V-snippet] — [arXiv](https://arxiv.org/html/2505.09500v1); minor-component representation unlearning (arXiv 2605.11685, May 2026), which argues minor components resist recovery during relearning [V-snippet] — [arXiv](https://arxiv.org/html/2605.11685v1)
- Xu, Yue, Liu, Ye, Zheng, Hu, Du, Hu, "Unlearning Isn't Deletion: Investigating Reversibility of Machine Unlearning in LLMs," arXiv 2505.16831 (listing says accepted to ICML 2026) [V]. Representation diagnostics (PCA similarity/shift, CKA, Fisher, mean PCA distance) give four regimes (reversible/irreversible × catastrophic/non-catastrophic). Irreversible, non-catastrophic forgetting is especially hard to achieve. Relearning efficiency depends on the data source — [arXiv](https://arxiv.org/abs/2505.16831)

### Inferences
- For single-token facts in GPT-2 Small / Qwen3-0.6B, the fact likely lives in a few mid-layer MLP value vectors keyed on the subject (ROME/ConceptVectors evidence). Two steps are each cheap on a T4: (a) re-initialize or zero the top-attributed MLP rows/columns for the forget entities (attribution via gradient×weight or SSD Fisher ratio), then (b) heal on the retain set. This is the natural "prune and heal" analogue of ConceptVector ablation.
- Re-init is expected to beat zeroing for relearning resistance. Zeroed weights sit at a point where gradients from a few forget examples can rebuild the same direction. Random re-init moves θ off the original mode (larger L2 distance, broken linear mode connectivity), which Siddiqui et al. find predictive. This is inference only.

### Gaps
- Not found: an LLM paper reporting that salient-neuron re-init plus retain-heal gives relearning curves matching a never-taught oracle.
- "MemFlex" and a specific "prune and heal" unlearning paper were not located. Unverified.
- Knowledge-neuron deletion (Dai et al., ACL 2022, [U]) was not re-checked for relearning robustness.

## Q4. Inference-time methods (in-context unlearning, ECO, steering, guardrails, classifiers)

### Takeaway
Inference-time methods leave the weights untouched, so they hide by construction. The knowledge is fully present for anyone with weight access, any fine-tuning, or a bypass of the filter/prompt. They are useful only as a non-oracle comparison point.

### Cited Findings
- Pawelczyk, Neel, Lakkaraju, "In-Context Unlearning: Language Models as Few-Shot Unlearners," ICML 2024, PMLR 235:40034-40050, arXiv 2310.07579 [V]. Puts the forget instances in context with flipped labels and updates no parameters. Reported on par with weight-access methods on membership-inference-style metrics — [PMLR](https://proceedings.mlr.press/v235/pawelczyk24a.html)
- Liu, Wang, Flanigan, Liu, "Large Language Model Unlearning via Embedding-Corrupted Prompts" (ECO), NeurIPS 2024, arXiv 2406.07933 [V]. A prompt classifier flags forget-scope inputs, and the method corrupts their embedding dimensions (corruption learned with zeroth-order optimization). Tested on 100 LLMs from 0.5B to 236B with near-zero collateral effects. Weights unchanged. Code: github.com/chrisliu298/llm-unlearn-eco — [arXiv](https://arxiv.org/abs/2406.07933v2); [NeurIPS](https://neurips.cc/virtual/2024/poster/94295)
- Activation-direction removal works as an attack as well: Łucki et al. show that removing specific activation-space directions recovers most hazardous capability from RMU models. This means RMU itself operates largely as a steering-like suppression direction — [arXiv 2409.18025](https://arxiv.org/abs/2409.18025v5)
- Lynch et al. list in-context relearning and latent-knowledge probing among their 8 robustness tests. Context alone can re-elicit "unlearned" knowledge in WHP — [arXiv 2402.16835](https://arxiv.org/abs/2402.16835)

### Inferences
- For our oracle-calibrated testbed, inference-time methods would match the oracle on output metrics and differ completely on any intrinsic metric (logit lens, probes, relearning). This makes them a useful positive control for "hiding" when validating the evaluation suite.

### Gaps
- No specific 2025-2026 logit-steering unlearning paper was verified this session.

## Q5. Quantization recovery and relearning attacks

### Takeaway
Gradient-based unlearning (GA/NPO/RMU-style) produces small weight changes that 4-bit rounding can undo, so knowledge returns (Zhang et al. ICLR 2025: 21% to 83% retained). Fine-tuning on a few forget facts, related benign text or even unrelated data recovers most of the "unlearned" knowledge (Deeb & Roger: 88%; Łucki: 10 unrelated examples; Hu et al.: benign relearning). The 2026 follow-up DurableUn confirms that INT4 recovery holds at LLaMA-3-8B scale and finds a forget / utility / quantization-robustness trilemma.

### Cited Findings
- Zhang et al., "Catastrophic Failure of LLM Unlearning via Quantization," ICLR 2025, arXiv 2410.16454 [V]. Unlearned models retain on average 21% of the forget knowledge at full precision and 83% after 4-bit quantization. The paper attributes this to small weight updates that fall inside quantization bins — [arXiv](https://arxiv.org/html/2410.16454v3)
- Khan & Sohel, "DurableUn: Quantization-Induced Recovery Attacks in Machine Unlearning," arXiv 2605.02196 (v1 4 May 2026, v2 8 May 2026; preprint) [V]:
  - Setup: seven methods on LLaMA-3-8B-Instruct, NF4+LoRA, tested on TOFU, MUSE-News and WikiBio-WPU.
  - INT8 quantization has no notable effect, while INT4 recovers forgotten content by up to 22×, and recovery grows with dataset difficulty.
  - They describe a "FA-RA-Q-INT4 trilemma" and a sharp phase transition: once quantization robustness is reached, accuracy collapses.
  - DurableUn-SAF (straight-through-estimator gradients through INT4 rounding) is the only method with a stable durability certificate: Q-INT4 = 0.043 ± 0.002, certified in 3/3 runs (SalUn: 1/3).
  - They propose Q-INT4 as a standard metric.
  - [arXiv](https://arxiv.org/abs/2605.02196)
- Other quantization-robust unlearning follow-ups: QUAIL (arXiv 2601.15538), whose argument matches Zhang et al. that updates are too small to cross quantization thresholds; LoRA merge-before-quantize (arXiv 2602.13151); and retain-forget loss-landscape analysis (arXiv 2609.27355) [V-snippet] — [QUAIL](https://arxiv.org/html/2601.15538); [2602.13151](https://arxiv.org/html/2602.13151v1); [2609.27355](https://arxiv.org/pdf/2609.27355)
- Deeb & Roger, "Do Unlearning Methods Remove Information from Language Model Weights?", arXiv 2410.08827 (v3 Feb 2025) [V]. Protocol: give the attacker a split of the forget facts that are independent of each other, fine-tune on one split, and test on the held-out split. This recovers 88% of pre-unlearning accuracy for GA, RMU and training on incorrect facts. Directly relevant to our per-entity design, because fictitious facts are mutually unguessable — [arXiv](https://arxiv.org/abs/2410.08827v3)
- Hu, Fu, Wu, Smith, "Unlearning or Obfuscating? Jogging the Memory of Unlearned LLMs via Benign Relearning," ICLR 2025, arXiv 2406.13356 (earlier title "Jogging the Memory of Unlearned LLMs Through Targeted Relearning Attacks") [V]. Relearning on public/benign related text restores unlearned knowledge (WMDP, Harry Potter verbatim). The authors conclude approximate unlearning "simply suppress[es]" outputs. Code: github.com/s-huu/jog_llm_memory — [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/18fd48d9cbbf9a20e434c9d3db6973c5-Abstract-Conference.html)
- Lynch, Guo, Ewart, Casper, Hadfield-Menell, "Eight Methods to Evaluate Robust Unlearning in LLMs," arXiv 2402.16835 (Feb 2024) [V]. Tests on WHP: other languages, jailbreaks, in-context relearning, fine-tuning relearning, downstream tasks, latent knowledge (probes) and baseline comparison. WHP's unlearning was shallow — [arXiv](https://arxiv.org/abs/2402.16835)
- Łucki et al., "An Adversarial Perspective on Machine Unlearning for AI Safety," TMLR (best technical paper, NeurIPS 2024 SoLaR workshop), arXiv 2409.18025 [V]. Fine-tuning on 10 unrelated examples, or removing specific activation directions, recovers most hazardous capability from RMU and can fully restore WMDP performance — [arXiv](https://arxiv.org/abs/2409.18025v5)
- Doshi & Cooper Stickland, "Does Unlearning Truly Unlearn? A Black Box Evaluation of LLM Unlearning Methods," arXiv 2411.12103. Training on unrelated data almost completely recovers pre-unlearning performance [V-snippet] — [arXiv](https://arxiv.org/abs/2411.12103)

### Inferences
- Our oracle-calibrated metric should report three numbers per entity: (i) steps-to-recover under Deeb & Roger split-relearning, measured against the oracle learning the same facts from scratch; (ii) INT4/NF4 accuracy versus BF16; (iii) logit-lens/probe decodability versus the oracle. On GPT-2 Small / Qwen3-0.6B, bitsandbytes 4-bit runs on a T4.
- A method that leaves weights close to θ_taught (small L2, mode-connected) is predicted to fail both relearning and quantization together. Both failures share one root cause (small, low-dimensional updates).

### Gaps
- Not checked whether Zhang et al.'s quantization effect has been measured at GPT-2-Small scale. Expect a weaker effect, because per-parameter updates are relatively larger in small models (inference).

## Q6. Distillation after unlearning (UNDO) and the best cheap post-hoc step for our testbed

### Takeaway
Lee et al. (NeurIPS 2025) give the most important result for an oracle-calibrated objective. Fine-tuning a model to match a never-taught oracle's outputs still leaves the capability recoverable in a few fine-tuning steps. Distilling the behavior into a freshly initialized or partially noised student removes it. At full strength, UNDO matches retrain-from-scratch robustness. This makes "noise + distill" the best-supported post-hoc step to reach oracle-like relearning speed, and it is cheap at 124M/0.6B scale.

### Cited Findings
- Lee, Foote, et al. (9 authors, incl. Alexander Matt Turner), "Distillation Robustifies Unlearning," NeurIPS 2025 poster, arXiv 2506.06278 (v3 Oct 2025) [V]:
  - Output-level unlearning is reversible within a few fine-tuning steps, even when the model is trained to imitate an oracle that never saw the data.
  - Distilling an unlearned teacher into a fresh student transfers the desired behavior but not the latent capability.
  - UNDO (Unlearn-Noise-Distill-on-Outputs) distills into a partially noised copy of the model, where the noise level trades compute against robustness. At its strongest setting it matches the robustness of a perfectly data-filtered model retrained from scratch, using 60-80% of the compute and labels on only 0.01% of pretraining data.
  - Cost: 4.88% lower MMLU on average for Gemma-2-2B on WMDP. Distillation is much costlier than fine-tuning-based unlearning.
  - [arXiv](https://arxiv.org/abs/2506.06278v3); [NeurIPS](https://neurips.cc/virtual/2025/loc/san-diego/poster/117762)
- Supporting mechanism: relearning resistance tracks L2 distance and loss of linear mode connectivity to the original model. UNDO's noising step increases exactly this distance — [arXiv 2505.22310](https://arxiv.org/abs/2505.22310)
- Ablating identified knowledge-carrying parameter vectors removes knowledge more robustly than gradient-based unlearning — [Hong et al. EMNLP 2025](https://aclanthology.org/2025.emnlp-main.985)

### Inferences
Recommendation for one T4 (GPT-2 Small 124M, Qwen3-0.6B):
1. **Primary post-hoc step: UNDO-style noise and distill.** Take the oracle-calibrated unlearned model as the teacher. Make the student θ' = (1−α)·θ_unlearned + α·θ_random_init (UNDO's shrink-and-perturb style noising; check the exact noising formula in the paper). Distill on teacher logits over retain-entity prompts plus generic text, using full-vocabulary KL. Sweep α ∈ {0.1, 0.3, 0.5, 1.0}. At 124M-600M parameters, a few thousand distillation steps fit comfortably on a T4 (fp16, with gradient checkpointing for Qwen3-0.6B).
2. **Cheaper, targeted variant: localized re-init and heal.** Attribute the forget entities to the top-k MLP down-projection rows/columns in mid layers (gradient×weight, SSD Fisher ratio, or ConceptVector vocabulary projection onto the 12 city tokens). Re-initialize those weights (do not zero them), then heal by distilling from the teacher on the retain set. It is much cheaper than global UNDO, but whether it is complete is unproven because knowledge may be spread across layers. Check with layerwise logit lens and probes.
3. **Evaluate against the oracle on four measures.** (a) Deeb & Roger split-relearning curves per entity, compared with the oracle learning the same facts; (b) INT4 recovery; (c) layerwise logit-lens rank of the true city and linear probes; (d) L2/LMC distance to θ_taught.
- Prediction (inference): editing (ROME/AlphaEdit), task negation, inference-time methods and plain GA/NPO-style output matching will relearn faster than the oracle. Global UNDO with large α should approach the oracle. The relearning-speed gap should shrink monotonically with α, mirroring Lee et al.'s compute/robustness trade-off.
- Caveat: Lee et al.'s key point means an objective calibrated so that outputs equal the oracle's does not by itself give oracle relearning speed. The post-hoc noise/re-init step is what must supply that robustness.

### Gaps
- UNDO has not been verified at GPT-2-Small scale or on synthetic single-fact datasets. All its reported results are on WMDP/Gemma-2-2B-type and language/arithmetic settings (only the abstract was checked).
- UNDO's exact noising formula and hyperparameters were not read here. Check github/paper before implementation.
- Not found: any paper combining localized re-init with distillation healing for LLM fact unlearning.
