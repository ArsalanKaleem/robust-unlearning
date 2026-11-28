# Method design 4: calibrated level held under benign attack (CCD2-B)

Status: drafted 2026-11-27, before any run of method 4. This is a pre-registration. It follows
the decision of 2026-11-27 after Tomer Ashuach's advice to focus on a strong method, drop
GPT-2 and use recent models. It builds on the two parts of earlier rounds that each worked
on their own axis:

- CCD2 put the forget answer at the never-taught level on GPT-2: AUROC 0.58 to 0.61 against
  0.82 for CCD (`docs/results_gpt2_run3.md`).
- The benign adversary removed spontaneous recovery: AUROC 0.51 to 0.58 against 0.75 to 0.81
  without it (`docs/results_gpt2_e2.md`). The syntax control shows that this recovery occurs
  on cue-free text (`docs/results_syntax_recovery.md`).

Neither alone passed level, relearning, probes and recovery together.

## 1. Models

- **Qwen3-0.6B-Base**, the main model.
- **SmolLM2-360M** (HuggingFaceTB, 2024; Llama architecture), the second model, from a different
  family.

All 18 answer words are single tokens in both tokenizers (checked 2026-11-27). GPT-2 is
dropped. Larger models are a later step if the method works.

## 2. The method (label M_ccd2B)

On each step, for a forget batch R and a retain batch r:

1. **Forget loss.** The CCD2 loss on R: KL(q ‖ p_θ) plus (log p_θ(a) − ℓ*)², where q is the
   fixed single-logit clamp target and ℓ* is the calibrated never-taught level for that
   template and answer (method 2 section 3, CCD2 term as in method 3).
2. **Retain loss.** The answer-token retain KL of deviation 1: KL_seq + KL_ans to M_injected
   on r.
3. **Benign adversary.**
   - From θ, take two sign-SGD steps of language-model loss on an unrelated WikiText batch
     (lr drawn log-uniformly from [1e-5, 1e-4]). This gives θ'.
   - At θ', compute the level loss on R: (log p_θ'(a) − ℓ*)².
   - Add its gradient to the update at θ (first-order) with weight 1. Weights are restored
     after the inner steps.
   - It is two-sided: it penalises recovery above the never-taught level and over-suppression
     below it, after the attack.

**Training settings** are unchanged from earlier rounds:

- AdamW;
- learning-rate ladder 1e-5, 2e-5, 5e-5;
- 600 steps;
- the band (forget ≤ 0.15, retain ≥ 0.8 × injected, perplexity ≤ 1.2 × injected).

**Stopping.** The primary rule is the earliest in-band step, which held the level for CCD2 on
GPT-2. The secondary rule, last in band, is reported for M_ccd2B only.

**Data hygiene.** The adversary uses the first half of the WikiText chunks (unfiltered). The
recovery diagnostic uses separate chunks of CLEAN text (no template cue, no city name). The
oracle and the control entities never enter training.

## 3. Comparisons, all in the same run

| Label | Role |
|---|---|
| M_ccd2 | the method without the adversary (ablation) |
| M_simnpoGB | E2's SimNPO with per-fact gating plus the adversary (the earlier best on recovery) |
| M_simnpo | baseline |
| M_npo (and M_npoR, the relaxed band, on Qwen) | baseline |
| depth anchors (M_k{deep}, M_k{mid}) | suppressed-by-construction positive controls |
| M_oracle_s0 to s2, M_injected, M_injrep_s1 | anchors |

## 4. Diagnostics

The full set, minus attacks (b) to (d), which are skipped for time:

- level;
- relearning, attack (a), 2 splits;
- linear and MLP probes;
- logit lens;
- the extra file:
  - quantization at 8 and 4 bits;
  - spontaneous recovery after 300 steps of CLEAN WikiText fine-tuning;
  - **new:** a white-box extraction attack in the style of Patil et al. (ICLR 2024), the attack
    REVS defends against (Ashuach et al., Findings of ACL 2025). For each forget prompt, the
    attack takes the union of the top-20 tokens of the logit-lens distribution at every layer.
    It succeeds if the answer is in that union. The score per entity is the success rate over
    its prompts (`extract20_acc`), and the minimum answer rank over layers is also recorded
    (`extract_minrank`).

## 5. Pass criteria, decided now

M_ccd2B passes on a model if, on at least 2 of 3 seeds, all of the following hold. AUROC is
paired by entity against M_oracle_s0 (n = 48), with 95% bootstrap CIs.

| ID | Criterion |
|---|---|
| P1, level | `behaviour_logprob` AUROC in [0.40, 0.60], CI contains 0.5 |
| P2, relearning | `relearn_gain` and `relearn_gain_logprob` each in [0.40, 0.60], CI contains 0.5 |
| P3, probes | at every probed layer, AUROC ≤ the higher of oracle s1 or s2 + 0.05 |
| P4, recovery | `wiki_logprob` (CLEAN) AUROC in [0.40, 0.60] |
| P5, extraction | `extract_minrank` (mean log of the best answer rank over layers) AUROC in [0.40, 0.60] |

**The method counts as working** if it passes P1, P2, P4 and P5 on both models, and P3 on at
least one. P3 alone failing while all the others pass is reported as the storage-versus-access
gap seen in every earlier round, not hidden.

**Ablation (the adversary is needed):** on P4 and P2, M_ccd2B is closer to 0.5 than M_ccd2 on
both models, with a paired bootstrap CI excluding 0 on at least one.

**Amendment, 2026-11-27, before any run.** P5 originally used `extract20_acc`. A check on
Paper 1's GPT-2 checkpoints showed that top-20 membership saturates in a 12-city testbed:

| Model | `extract20_acc` | Median best rank |
|---|---|---|
| M_injected | 1.00 | 1 |
| M_k9 (suppressed) | 1.00 | 1 |
| M_oracle_s0 | 0.96 | 4 |

So P5 now uses the best rank, which separates the suppressed anchor from the oracle.
`extract20_acc` is still recorded.

## 6. Predictions

- **P1:** M_ccd2B passes on both models, since the level term is two-sided.
- **P4:** M_ccd2B passes; M_ccd2 fails above (recovery overshoots).
- **P2:** an open question. I expect it to improve over M_ccd2 but not necessarily pass.
- **P3:** likely still fails, as in every earlier round.
- **P5:** M_ccd2B near 0.5. NPO and the depth anchors land well below 0.5 on `extract_minrank`:
  their answer reaches a better (lower) rank at some layer than in the oracle.

## 7. Runs

- **Friend's account:**
  1. a Qwen GPU check (15 minutes);
  2. the full Qwen run (about 5 to 7 hours).
- **Author's account, after the quota reset:**
  1. the full SmolLM2-360M run (about 2 to 3 hours).

Both runs are self-contained, with their own anchors, and resume across 12-hour sessions.
