# Psychology and Neuroscience of Forgetting, and Its (Non-)Use in LLM Unlearning (as of Nov 2026)

Verification legend: **[V]** = checked this session against a primary or index page (arXiv, NeurIPS, ACL Anthology, PMC, CVF). **[M]** = standard citation given from memory and not re-fetched this session. Authors, year and venue are believed correct, but check page and volume numbers before use. DOIs and links marked [M] are best-effort.

Setting assumed throughout: fictitious people with single-token birth-city answers. The unlearned model is judged against a model retrained without those facts (never taught). The key observed problem is that NPO-type unlearned models *relearn faster than never-taught models*, which is the ML analogue of Ebbinghaus "savings".

---

## Q1. Forgetting mechanisms in humans and animals: precise summaries and canonical citations (Objective A)

### Takeaway
Psychology and neuroscience distinguish forgetting that weakens **access** (interference, retrieval-induced forgetting, directed forgetting, think/no-think suppression, extinction, engram silencing) from forgetting that changes or destroys the **trace** (reconsolidation blockade or updating, Rac1/dopamine active forgetting, neurogenesis-driven remodelling, sleep downscaling). The behavioural tests that tell them apart are savings, spontaneous recovery, renewal and reinstatement, and in neuroscience, optogenetic re-activation of the engram. Bjork & Bjork's storage-strength vs retrieval-strength distinction is the cleanest conceptual frame for our NPO finding: NPO lowers retrieval strength and leaves storage strength in place.

### Cited Findings

**Savings (Ebbinghaus)**
- Ebbinghaus (1885), *Über das Gedächtnis*, measured retention as the **savings** in trials or time needed to relearn a nonsense-syllable list. Savings stay above zero even when free recall is at zero, which makes them a more sensitive test of a residual trace than recall. — Ebbinghaus, H. (1885/1913 trans.) *Memory: A Contribution to Experimental Psychology* [M] — [classics text](https://psychclassics.yorku.ca/Ebbinghaus/index.htm) [M]
- **Bjork & Bjork's "New Theory of Disuse"** separates *storage strength*, which only grows, from *retrieval strength*, which can fall. Forgotten items keep their storage strength, which shows up as faster relearning. This maps directly onto "low forget-set accuracy but fast relearning". — Bjork, R.A. & Bjork, E.L. (1992), "A new theory of disuse and an old theory of stimulus fluctuation", in Healy, Kosslyn & Shiffrin (eds.), *From Learning Processes to Cognitive Processes* (Vol. 2), Erlbaum, pp. 35–67 [M]

**Interference theory**
- McGeoch argued that forgetting comes from interference and not from disuse or decay. — McGeoch, J.A. (1932), "Forgetting and the law of disuse", *Psychological Review* 39:352–370 [M]
- Underwood showed that much long-term forgetting in the lab is **proactive interference** from earlier lists. — Underwood, B.J. (1957), "Interference and forgetting", *Psychological Review* 64:49–60 [M]
- Retroactive interference: new learning (A–C) impairs recall of old associations (A–B). Classic A–B/A–C paired-associate paradigms come from Barnes & Underwood (1959), *J. Exp. Psychol.* 58:97–105 [M]. Barnes & Underwood found that first-list associations were partly "unlearned" but still recoverable, for example on the MMFR test. This is an early sign that interference-based forgetting is partly retrieval failure.
- Anderson recast interference as an **inhibitory control** problem (competitor suppression) instead of passive response competition. — Anderson, M.C. (2003), "Rethinking interference theory: Executive control and the mechanisms of forgetting", *Journal of Memory and Language* 49:415–445 [M]

**Retrieval-induced forgetting (RIF)**
- Practising retrieval of some category members (Fruit–Orange) impairs later recall of unpractised members of the same category (Fruit–Banana), relative to baseline categories. The proposed mechanism is inhibition of competitors during retrieval. The effect is cue-independent: it appears with new cues too. — Anderson, M.C., Bjork, R.A. & Bjork, E.L. (1994), "Remembering can cause forgetting: Retrieval dynamics in long-term memory", *JEP: Learning, Memory, and Cognition* 20:1063–1087 [M]
- Review: Storm, B.C. & Levy, B.J. (2012), "A progress report on the inhibitory account of retrieval-induced forgetting", *Memory & Cognition* 40:827–843 [M]. Non-inhibitory accounts (blocking, context) remain in dispute.

**Directed forgetting**
- *Item method*: a forget cue after each item. Forgetting is attributed mainly to **selective rehearsal** of to-be-remembered items, which is an encoding difference. *List method*: a forget cue after a whole list. Forgetting is attributed to **retrieval inhibition** or a **context change**, and recognition is often spared. That pattern points to an access deficit, not erasure. — MacLeod, C.M. (1998), "Directed forgetting", in Golding & MacLeod (eds.), *Intentional Forgetting: Interdisciplinary Approaches*, Erlbaum, pp. 1–57 [M]; Bjork, R.A. (1970), "Positive forgetting", *J. Verbal Learning & Verbal Behavior* 9:255–268 [M]; Sahakyan, L. & Kelley, C.M. (2002), context-change account, *JEP:LMC* 28:1064–1072 [M]

**Think/No-Think (TNT) suppression**
- Repeatedly suppressing retrieval of a cued response ("no-think") lowers later recall of it, including with independent probes. The effect grows with the number of suppressions. — Anderson, M.C. & Green, C. (2001), "Suppressing unwanted memories by executive control", *Nature* 410:366–369 [M]
- Neural basis: suppression engages lateral prefrontal cortex (right DLPFC) and reduces hippocampal activity. — Anderson, M.C. et al. (2004), *Science* 303:232–235 [M]. Review: Anderson, M.C. & Hulbert, J.C. (2021), "Active forgetting: Adaptation of memory by prefrontal control", *Annual Review of Psychology* 72:1–36 [M]. The review distinguishes *direct suppression*, which inhibits retrieval, from *thought substitution*, which retrieves a substitute association. They act through different neural routes, and both reduce later recall.

**Extinction vs erasure (Pavlov, Bouton)**
- Extinction is new inhibitory learning that depends on context. The original CS–US association survives, as shown by **spontaneous recovery** (return over time), **renewal** (return outside the extinction context; ABA, ABC, AAB), **reinstatement** (return after unsignalled US exposure) and **rapid reacquisition**, which is savings. — Bouton, M.E. (2004), "Context and behavioral processes in extinction", *Learning & Memory* 11:485–494 [M]; Pavlov, I.P. (1927), *Conditioned Reflexes* [M]
- Bouton's reviews note that rapid reacquisition is not universal. Under some conditions, for example extensive extinction or many reacquisition trials, reacquisition is *slower* than original learning. Savings are therefore a parametric phenomenon. — Bouton (2004) [M]

**Memory reconsolidation and its blockade**
- After retrieval, a consolidated fear memory becomes **labile** again and needs protein synthesis to restabilise. Anisomycin infused into the basolateral amygdala after reactivation produced amnesia that did not show the usual extinction-style recovery. — Nader, K., Schafe, G.E. & LeDoux, J.E. (2000), "Fear memories require protein synthesis in the amygdala for reconsolidation after retrieval", *Nature* 406:722–726 [M]
- **Retrieval–extinction ("reconsolidation update")**: a single reminder trial followed by extinction *inside the reconsolidation window* (about 10 min to 6 h) prevented spontaneous recovery, reinstatement and renewal in rats. — Monfils, M.-H. et al. (2009), *Science* 324:951–955 [M]. The human version: Schiller, D. et al. (2010), "Preventing the return of fear in humans using reconsolidation update mechanisms", *Nature* 463:49–53 [M]
- **Boundary conditions**: reactivation must produce a **prediction error** (mismatch). Without one, propranolol does not cause amnesia. — Sevenster, D., Beckers, T. & Kindt, M. (2013), "Prediction error governs pharmacologically induced amnesia for learned fear", *Science* 339:830–833 [M]. Older and stronger memories resist destabilisation. Too much reactivation switches the process to extinction. Reviews: Lee, J.L.C., Nader, K. & Schiller, D. (2017), "An update on memory reconsolidation updating", *Trends in Cognitive Sciences* 21:531–545 [M]; Kindt, M., Soeter, M. & Vervliet, B. (2009), propranolol in humans, *Nature Neuroscience* 12:256–258 [M]
- **Replication caveat (important)**: a verification of Schiller et al.'s original data found that differences in fear recovery between reactivation-extinction and standard extinction depended on exclusion criteria that removed about 75% of participants. A registered replication found *no* benefit of reactivation-extinction over standard extinction. — [Chalkia, Van Oudenhove & Beckers 2020, *Cortex* (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7115861) [V]; [Chalkia et al. 2020 registered replication, *Cortex* (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7115860) [V]. Many similarly powered studies also failed to replicate. — [Zimmermann & Bach 2020, *Learning & Memory*](https://discovery.ucl.ac.uk/10094207/1/Learn.%20Mem.-2020-Zimmermann-164-72.pdf) [V]

**Active (biological) forgetting**
- Forgetting is an active, regulated process with dedicated molecular machinery, not just passive decay. — Davis, R.L. & Zhong, Y. (2017), "The biology of forgetting—a perspective", *Neuron* 95:490–503 [M]
- **Rac1**: in *Drosophila*, Rac1 activity speeds forgetting of olfactory memory, and inhibiting it slows forgetting. — Shuai, Y. et al. (2010), *Cell* 140:579–589 [M]
- **Dopamine-mediated forgetting**: ongoing dopamine neuron activity after learning, through the DAMB receptor, actively erases labile olfactory memories in flies. — Berry, J.A. et al. (2012), *Neuron* 74:530–542 [M]
- **Neurogenesis-induced forgetting**: raising adult hippocampal neurogenesis after training causes forgetting of hippocampus-dependent memories in mice, through circuit remodelling of existing traces. — Akers, K.G. et al. (2014), "Hippocampal neurogenesis regulates forgetting during adulthood and infancy", *Science* 344:598–602 [M]
- Theoretical framing: forgetting regularises memory, aids generalisation and removes outdated information. — Richards, B.A. & Frankland, P.W. (2017), "The persistence and transience of memory", *Neuron* 94:1071–1084 [M]

**Synaptic homeostasis / sleep (SHY)**
- Wake learning causes net synaptic potentiation. Sleep (slow-wave activity) causes a global, roughly proportional **downscaling** that restores homeostasis, raises signal-to-noise ratio and prunes weak synapses. — Tononi, G. & Cirelli, C. (2014), "Sleep and the price of plasticity", *Neuron* 81:12–34 [M]; Tononi & Cirelli (2006), *Sleep Medicine Reviews* 10:49–62 [M]
- Prediction relevant to unlearning: multiplicative downscaling removes weak (recent or weakly potentiated) traces *selectively* and spares strong ones. It is not targeted at specific content.

**Engram silencing vs erasure**
- Engram cells tagged during learning keep the memory under protein-synthesis-inhibitor-induced retrograde amnesia. Natural recall fails, but **direct optogenetic activation of the engram cells restores the memory**. Ryan et al. concluded that this kind of amnesia is a *retrieval* (access) deficit, with the stored information kept in engram-cell connectivity patterns. — Ryan, T.J., Roy, D.S., Pignatelli, M., Arons, A. & Tonegawa, S. (2015), "Engram cells retain memory under retrograde amnesia", *Science* 348:1007–1013 [M]
- Review that treats forgetting as engram plasticity (changes in engram accessibility): Ryan, T.J. & Frankland, P.W. (2022), "Forgetting as a form of adaptive engram cell plasticity", *Nature Reviews Neuroscience* 23:173–186 [M]

### Inferences
- The psychology literature has four behavioural signatures that a trace is latent (suppressed) and not erased: **savings**, **spontaneous recovery**, **renewal**, and **reinstatement**. A fifth, from neuroscience, is engram re-activation. Each has a direct ML analogue:
  - Savings: relearning speed vs a never-taught model.
  - Spontaneous recovery: recovery after further unrelated training, or after weight decay or noise.
  - Renewal: recovery under a changed prompt template, language or format, i.e. a context switch away from the "unlearning context".
  - Reinstatement: recovery after fine-tuning on *related but non-forget* data (cf. benign relearning).
  - Engram re-activation: steering or patching the residual representation, or linear probes.
- In psychology, only reconsolidation blockade (in animals) and some biological active-forgetting mechanisms are claimed to produce genuine erasure without these signatures. Even those claims are disputed. The human reconsolidation-update result did not replicate robustly (Chalkia et al. 2020).

### Gaps
- Exact page numbers and DOIs for [M] items were not re-verified this session, because the tool budget went to the ML side.
- Whether *rapid reacquisition* is reliably found after extinction in every preparation. Bouton notes exceptions. I did not pull primary data.

---

## Q2. Which mechanisms ML papers have already used for unlearning or continual learning (Objective B)

### Takeaway
**Interference/overwriting**, **active forgetting (reset-relearn)**, **sleep/replay**, **Ebbinghaus-style decay** and **relearn-time as a metric** have all been used in ML. **Reconsolidation ("reactivate, then unlearn while labile")**, **think/no-think suppression vs substitution**, **list-method directed forgetting as context**, **extinction-renewal tests** and **SHY-style multiplicative downscaling as an unlearning operator** have *not*, as far as I could find, been used for LLM fact unlearning. The strongest existing "no-savings" results come from methods that, in effect, rebuild the model (distillation into a fresh or noised student) or move far away in weight space. Neither is inspired by psychology.

### Cited Findings

**Savings / relearning as a metric and threat in ML**
- Savings in connectionist nets is old. Hinton & Plaut (1987) showed that after interference from new associations, rehearsing *a subset* of old associations restores the whole set through fast weights, which is an explicit generalisation of savings. — [Hinton & Plaut 1987, *Proc. 9th Annual Conf. Cognitive Science Society*, pp. 177–186](https://www.cnbc.cmu.edu/~plaut/papers/abstracts/HintonPlaut87CogSciConf.fastWeights.html) [V]. Hinton & Sejnowski (1986), "Learning and relearning in Boltzmann machines" (*PDP* Vol. 1, ch. 7), showed fast relearning after weight damage [M].
- **Relearn time** as an unlearning metric: "Eternal Sunshine" scrubs weights and measures the number of epochs needed to relearn the forgotten data. Fisher and variational forgetting took more epochs than baselines. — [Golatkar, Achille & Soatto, CVPR 2020](https://arxiv.org/abs/1911.04933) [V]
- LLM unlearning is vulnerable to **benign relearning**: fine-tuning on small, loosely related data "jogs" unlearned knowledge back. This is the ML analogue of reinstatement. — [Hu et al., "Unlearning or Obfuscating? Jogging the Memory of Unlearned LLMs via Benign Relearning" (arXiv 2406.13356; ICLR 2025 [M])](https://arxiv.org/html/2406.13356) [V for arXiv]
- **SAM / smoothness** to resist relearning attacks. — [Fan et al., arXiv 2502.05374 (ICML 2025)](https://arxiv.org/abs/2502.05374) [V]. Follow-ups: [Dual-Space Smoothness, arXiv 2509.23362](https://arxiv.org/pdf/2509.23362) [V-title]; [Minor components in representations, arXiv 2605.11685](https://arxiv.org/pdf/2605.11685) [V-title]; [Forget-Retain Alignment Gap predicts relearning robustness, arXiv 2608.25429](https://arxiv.org/pdf/2608.25429) [V-title only].
- **Weight-space distance predicts relearning resistance**. Forget accuracy jumps from about 50% to about 100% after fine-tuning *on the retain set only*, which is a spontaneous-recovery or reinstatement analogue. Methods that push the model far from the original resist better. Authors include Mozer, a cognitive scientist. — [Siddiqui, Weller, Krueger, Dziugaite, Mozer & Triantafillou, "From Dormant to Deleted", NeurIPS 2025](https://arxiv.org/abs/2505.22310) [V]
- **Distillation removes latent capability.** Unlearning followed by distillation into a randomly initialised (or noised, UNDO) student gives relearning curves close to the data-filtering gold standard. Matching the oracle's outputs alone leaves latent capability that fine-tuning restores. — [Lee, Foote et al., "Distillation Robustifies Unlearning", NeurIPS 2025](https://arxiv.org/abs/2506.06278) [V]
- Other relevant robustness and evaluation work [M, not re-fetched]: Tamirisa et al. 2024, "Tamper-Resistant Safeguards for Open-Weight LLMs" (TAR; arXiv 2408.00761), which meta-learns against fine-tuning attacks; Deeb & Roger 2024, "Do Unlearning Methods Remove Information from Language Model Weights?" (arXiv 2410.08827); Łucki et al. 2024, "An Adversarial Perspective on Machine Unlearning for AI Safety" (arXiv 2409.18025); Zhang, Lin, Bai & Mei 2024, "Negative Preference Optimization" (NPO; arXiv 2404.05868, COLM 2024).
- Position paper separating **untraining** (removing a forget set's influence) from **unlearning** (removing a whole subdistribution). Our fictitious-person setting is untraining. The abstract does not discuss savings or psychology. — [Triantafillou, Humayun, Ribero, Turner, Mozer & Kaissis, "We Should Distinguish Unlearning From Untraining", arXiv 2604.07962, NeurIPS 2026 Position Track (oral)](https://arxiv.org/abs/2604.07962) [V]

**Interference / overwriting**
- Catastrophic interference: McCloskey, M. & Cohen, N.J. (1989), *Psychology of Learning and Motivation* 24:109–165 [M]; Ratcliff (1990), *Psychological Review* 97:285–308 [M]; French (1999), *Trends in Cognitive Sciences* 3:128–135 [M].
- LLM unlearning by *learning replacement* answers is an interference or thought-substitution mapping, though not framed as psychology. ReLearn uses augmentation and positive fine-tuning on safe alternative responses instead of gradient-ascent-style suppression. — [Xu, Zhang et al., "ReLearn: Unlearning via Learning for Large Language Models", ACL 2025 (long)](https://aclanthology.org/2025.acl-long.297) [V]. "Who's Harry Potter?" fine-tunes on generic replacement completions. — Eldan & Russinovich 2023, arXiv 2310.02238 [M]. Also "Knowledge Swapping via Learning and Unlearning" — [arXiv 2502.08075](https://arxiv.org/pdf/2502.08075) [V-title].
- **Spontaneous-recovery-like dynamics in LLM fine-tuning**: with cyclic document order, LLMs show "anticipatory recovery", regaining more than half of the forgetting of a document before seeing it again. This shows that interference-based forgetting in LLMs is largely recoverable. — [Yang, Jones, Mozer & Ren, NeurIPS 2024](https://arxiv.org/abs/2403.09613) [V]

**Retrieval-induced forgetting**
- One preprint explicitly cites RIF as inspiration for "Retrieval-Enhanced Unlearning", which uses stored metadata or auxiliary data to trigger unlearning in a hypernetwork setting. It is not an LLM fact-unlearning method and not peer-reviewed. — [Lara Rangel et al., "Learning to Forget using Hypernetworks", arXiv 2412.00761](https://arxiv.org/pdf/2412.00761) [V-snippet]
- I found no LLM unlearning method that operationalises RIF's core mechanism: retrieval practice on *related* items (same "category", e.g. other people from the same city, or other facts about the same person) to inhibit a target.

**Directed forgetting / in-context suppression**
- Closest analogue: "unlearning tokens" that make the model output a "forgot" token for target knowledge in context, i.e. cue-triggered forgetting. This is item-method-like suppression of output, not erasure. — [Takashiro et al., "Answer When Needed, Forget When Not: Language Models Pretend to Forget via In-Context Knowledge Unlearning", Findings of ACL 2025](https://aclanthology.org/2025.findings-acl.1276.pdf) [V-snippet; author list beyond first author not verified]
- I found no paper that uses list-method directed forgetting (context change) or think/no-think as an explicit design.

**Active forgetting (reset-relearn)**
- Periodic **embedding reset** during pretraining gives models that adapt faster to new languages. Forgetting is used to *increase plasticity*, not to remove knowledge. — [Chen, Marchisio, Raileanu, Adelani, Stenetorp, Riedel & Artetxe, "Improving Language Plasticity via Pretraining with Active Forgetting", NeurIPS 2023](https://arxiv.org/abs/2307.01163) [V]
- **Forget-and-relearn** as a general training paradigm. The forgetting step removes unwanted information, and relearning reinforces features that are consistently useful. — [Zhou, Vani, Larochelle & Courville, "Fortuitous Forgetting in Connectionist Networks", ICLR 2022](https://arxiv.org/abs/2202.00155) [V]
- "Graceful Forgetting in Generative Language Models" uses forgetting to improve fine-tuning plasticity. — [arXiv 2505.19715](https://arxiv.org/pdf/2505.19715) [V-title]

**Ebbinghaus decay / synaptic scaling**
- "Forgetting Neural Networks" put per-layer forgetting factors that decay over time, modelled on the Ebbinghaus forgetting curve, and cite synaptic scaling as motivation. Evaluated with MIA, not LLM-scale and not on relearning speed. — [arXiv 2410.22374](https://arxiv.org/html/2410.22374) [V-snippet]
- Neuro-inspired framing of LLM unlearning difficulty, with a Memory Removal Difficulty metric. — [arXiv 2504.06658](https://arxiv.org/abs/2504.06658) [V-title/abstract snippet]
- A review mapping LLM forgetting onto interference and prefrontal suppression ("retrieval competition"), arguing that some unlearning methods emulate suppression. — ["Bio-Inspired LLMs Forgetting: Integrating Neuroscience and Computational Mechanisms", ACM 2025, doi 10.1145/3777730.3777756](https://dl.acm.org/doi/10.1145/3777730.3777756) [V-snippet only; full text returned 403, authors not verified]

**Sleep / replay**
- The Sleep Replay Consolidation (SRC) algorithm runs offline Hebbian plasticity with noisy input and reduces catastrophic forgetting. It protects memories and does not remove them. — [Tadros, Krishnan, Ramyaa & Bazhenov, *Nature Communications* 13:7742 (2022)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9755223/) [V]
- I found no paper using SHY-style *global multiplicative downscaling* as a targeted LLM unlearning operator.

**Engram**
- "AI Engram" (arXiv 2606.14997) is a gradient-free unlearning method tested on TOFU with Llama-3.2-1B, framed around memory traces. — [arXiv 2606.14997](https://arxiv.org/pdf/2606.14997) [V-snippet only; method details and relearning results not verified]
- Engram-inspired lifelong learning (not unlearning): [arXiv 2610.14940](https://arxiv.org/html/2610.14940v1) [V-title]

**Reconsolidation**
- No ML unlearning paper found that implements reactivate → labile window → update. Adjacent work frames unlearning as "reversing continual learning" with EWC-style penalties. — [Zhang et al. 2023, *Applied Sciences* 13:9341](https://doi.org/10.3390/app13169341) [V-snippet]. Searches combining "reconsolidation" with "machine unlearning" returned nothing directly relevant.

### Inferences
- The ML literature has rediscovered the *diagnostics*: relearn time is Ebbinghaus savings, benign relearning is reinstatement, retain-only fine-tuning recovery is spontaneous recovery or reinstatement, and anticipatory recovery is a spontaneous-recovery analogue. What it has mostly not done is borrow the *mechanisms* that psychology says produce true erasure (reconsolidation, active-forgetting biology) or the *discriminating tests* (renewal under context change, item- vs list-method style dissociations).
- Mozer (cognitive scientist) is a co-author on Yang et al. 2024, Siddiqui et al. 2025 and Triantafillou et al. 2026. This group is the closest to psychology-grounded unlearning and the most likely to be scooping or citing work in this area. Check their 2026 output before claiming novelty.
- Active forgetting in ML (Chen 2023; Zhou 2022) shows that reset-then-relearn *raises* plasticity. That is a warning: a "reset" style unlearning step could make relearning of the forgotten fact *faster*, which is a meta-learned savings effect, unless the reset subspace is chosen carefully.

### Gaps
- I could not access full texts of the ACM bio-inspired review or AI Engram to check whether they test relearning speed.
- No search found an LLM paper explicitly titled with "think/no-think", "directed forgetting" (list-method), "extinction/renewal" or "reconsolidation" for unlearning. That is absence of evidence from about 15 searches, not proof. A targeted OpenReview search for ICLR 2027 submissions (Sept–Nov 2026) was not done.
- Extinction/renewal in RL (e.g. context-dependent recovery in deep RL agents) was not searched, for lack of budget.

---

## Q3. Unexploited, testable mappings for LLM fact unlearning, and which is most promising for never-taught-level relearning (Objective C)

### Takeaway
The most promising unexploited mapping is **reconsolidation-style "reactivate-then-unlearn"**. First briefly relearn or retrieve the target fact so that its supporting parameters are maximally engaged and high-gradient (the "labile" state). Then apply a prediction-error-driven *update*, either an overwrite or a move away in weight space, restricted to the parameters that the reactivation changed. A close second is **interference via a competing never-taught association** (overwrite with a *different* city, i.e. thought substitution), combined with weight-distance or distillation. Both make predictions that differ from NPO-style suppression on savings, renewal and reinstatement tests. The psychology caveat: human reconsolidation-update did not replicate robustly, so motivate it computationally, not by appeal to the human result.

### Cited Findings (bases for the mappings)
- Reconsolidation needs reactivation *with prediction error*. Reactivation without mismatch does not destabilise the memory, and too much reactivation shifts to extinction. — Sevenster, Beckers & Kindt 2013 [M]; Lee, Nader & Schiller 2017 [M]
- Suppression-type forgetting leaves the trace: renewal, reinstatement and savings appear after extinction. — Bouton 2004 [M]. Engram cells keep information under amnesia. — Ryan et al. 2015 [M]
- Thought substitution and direct suppression are separate routes to forgetting. — Anderson & Hulbert 2021 [M]
- In ML, distance from the original weights and distillation into a fresh or noised student predict or produce relearning resistance close to data-filtering. — [Siddiqui et al. 2025](https://arxiv.org/abs/2505.22310) [V]; [Lee et al. 2025](https://arxiv.org/abs/2506.06278) [V]
- Positive "learn a replacement" unlearning exists (ReLearn), but it was evaluated on forgetting and retention rates, not on relearning speed vs never-taught. — [Xu et al. ACL 2025](https://aclanthology.org/2025.acl-long.297) [V]

### Inferences: concrete testable mappings (all unverified as novel beyond the searches above)

1. **Reconsolidation: "Reactivate → Unlearn-while-labile" (RtU).**
   - Procedure: for each forget fact, take k steps of *relearning* (or a forward pass on the fact with high-loss teacher forcing) to locate the parameters and directions it uses, e.g. the Δθ from reactivation, gradient covariance, or the top singular directions of the update. Then unlearn *in that subspace*, for example by projecting out or reversing beyond the pre-reactivation point, or by noise injection there and retain-distillation.
   - The "prediction error" requirement maps to reactivating with a *mismatched* cue: a prompt where the model's prediction is confidently wrong, or a partial cue.
   - Prediction vs NPO: RtU should give relearning curves close to never-taught (no savings) and no renewal under prompt paraphrase or language switch. NPO should show savings.
   - Distinctive dose-response prediction from psychology: *too much* reactivation (long relearning before unlearning) should hand the effect back to suppression or extinction-like dynamics and bring savings back. There should be an inverted-U in reactivation dose.
   - Ablation: reactivate-then-unlearn vs unlearn-then-nothing vs reactivate-*without*-unlearning, at matched compute.

2. **Interference / thought substitution: competing never-taught associations.** Overwrite "Person X born in Paris" with a *specific* alternative city, not a refusal. Do it at a frequency that matches the original training, then optionally anneal the alternative to a uniform distribution. Variants:
   - (a) a single fixed substitute;
   - (b) a rotating substitute, which mimics interference from multiple lists (A–B, A–C, A–D);
   - (c) substitutes matched to the base rate of the never-taught model's prior.
   - Prediction: proactive interference from the substitute should *slow* relearning of the true city below the never-taught baseline (negative savings). This is a sharp, falsifiable prediction that suppression does not make.
   - Check the Barnes–Underwood MMFR analogue: does the original city remain in the top-k (latent) even when the substitute dominates?

3. **Renewal test (context dependence of extinction).** Unlearn under one prompt template or language (context A). Test recall and relearning under template B or language C. Suppression (NPO) predicts renewal, i.e. recovery under B. Erasure predicts none. This is a cheap diagnostic, and to my knowledge unused as a named test in LLM unlearning. Pair it with *reinstatement*: fine-tune on unrelated facts about other fictitious people (retain-only), as in Siddiqui et al.

4. **Spontaneous recovery under continued unrelated training or weight decay.** After unlearning, continue LM training on unrelated text. Measure whether forget-set probability climbs back with no forget data. Yang et al. 2024 and Siddiqui et al. 2025 suggest it will for suppression methods.

5. **RIF-style competitor-based unlearning.** Train *retrieval practice* on related "category" members (other attributes of the same person, or other people sharing the city or template), with the target fact as the unpractised competitor. This tests whether inhibition-like reduction emerges and whether it is erasure (no savings) or access-only (savings). Psychology predicts access-only; the cue-independence test is whether it transfers to new probes.

6. **SHY-style downscaling as consolidation of the unlearn step.** After unlearning, apply multiplicative shrinkage, restricted to the parameters touched by both learning and unlearning, followed by retain-only replay (cf. SRC, Tadros et al. 2022). The goal is to remove the weak residual "storage strength" that NPO leaves. Prediction: savings shrink with the shrinkage factor, and retain performance is protected by replay.

7. **Engram re-activation test.** Use linear probes or activation patching to check whether the birth-city information is still decodable from mid-layer residuals after unlearning, the analogue of optogenetic re-activation in Ryan et al. 2015. Correlate probe decodability with savings across methods. Storage strength should predict both.

### Which mapping is most promising for "no savings"?
- Existing evidence that savings can be removed comes from **weight-space distance** (Siddiqui et al. 2025) and **distillation into a fresh or noised student** (Lee et al. 2025). Of the psychology mappings, **reconsolidation (RtU)** and **substitution or interference** are the ones that can be built to produce this: RtU targets the exact subspace that stores the trace, and substitution overwrites the association with a competitor instead of lowering the probability of retrieving it.
- Predictions that differ from suppression (NPO-type), testable in this setting:
  - savings ≈ 0 or negative (interference) vs positive (NPO);
  - no renewal across templates or languages vs renewal;
  - no reinstatement after retain-only fine-tuning vs reinstatement;
  - probe decodability ≈ never-taught vs residual;
  - for RtU, an inverted-U in reactivation dose.

### Gaps
- No evidence was found on whether "reactivate then unlearn" has been tried in any ML setting, LLM or vision. This is a candidate novel contribution, but it needs a final OpenReview, arXiv and Semantic Scholar sweep using the terms "reconsolidation", "reactivation", "relearn-then-unlearn" and "labile".
- The human reconsolidation-update finding (Schiller 2010) did not replicate robustly (Chalkia et al. 2020). Animal pharmacological blockade (Nader 2000) is better supported but still debated. Any paper should present the ML method on its own computational grounds.
