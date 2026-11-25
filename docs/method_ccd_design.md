# Method design 2: calibrated clamp distillation with savings-matched depth (CCD-SM)

Status: drafted and approved by the author on 2026-11-24. This is a pre-registration. It is
written before any CCD or savings-matching run on either model. The only runs it relies on are the GPT-2 Kaggle
run of 2026-11-23 (`out/gpt2_kaggle/`) and the CPU diagnostic of protocol deviation 1
(`docs/method_design.md`, section 9). Background and citations:
`docs/literature_review_2026-11.md`.

## 1. Why a second method

The first method (CIA, `docs/method_design.md`) and the GPT-2 run showed three ways that
current objectives miss the never-taught level:

- NPO and GD push the forget answer far below it (`behaviour_logprob` AUROC about 0.2).
- CF, which is CSD for one-token answers, lands far above it (AUROC 0.85 to 0.87). Averaging
  the current model's predictions over a few never-taught names in probability space
  flattens the 12-city distribution, and because the teacher is the current model, it keeps
  drifting (control-name answer log-prob from -9.7 to -3.0 nats).
- SimNPO is close on log-prob but relearns more slowly than the oracle
  (`relearn_gain_logprob` AUROC 0.22 to 0.28). That is over-resistance, which is also a
  fingerprint.

The literature (UNDO, Lee et al. 2025; Rosati et al. 2026; Dolgova et al. 2026) adds that
matching outputs alone does not give never-taught relearning behaviour, and that maximising
relearning resistance has a proven ceiling. The target here is two-sided: be where the
never-taught model is, on output level and on relearning, no lower and no higher.

## 2. Corrections to earlier notes, from reading the CSD paper

The CSD PDF (Findings of EMNLP 2026, Eq. 5) defines the teacher as the **current** model
under stop-gradient, averaged in probability space over K = 3 names. Its Table 3 ablation
"Off-policy Teacher" uses the frozen original model g0 instead and forgets less on RWKU. So:

- Our M_cf and M_cf2 are CSD in the one-token setting (no rollouts are needed; K = 4 instead
  of 3; our retain term). They serve as the CSD baseline; no separate CSD run is added.
- Using the frozen model as the source of the target is not new by itself (CSD tested it).
  The new part of CCD is what the target is: a single answer logit set to a calibrated
  level, with the rest of the distribution kept.

## 3. Stage 1: calibrated clamp distillation (CCD)

For a forget prompt x built from template τ with answer token a:

1. **Calibrated level.** ℓ*(τ, a) = mean over the 64 training-only never-taught names n of
   log p_g0(a | τ(n)), where g0 is the frozen M_injected. The mean is taken in log space.
   The names are the existing counterfactual pool (seed 20261123), disjoint from all 156
   dataset names, so the evaluation's control entities never enter training.
2. **Target.** q(a) = exp(ℓ*). Every other token v keeps g0's own forget-prompt distribution,
   rescaled to fill the rest: q(v) = p_g0(v | x) · (1 − exp(ℓ*)) / (1 − p_g0(a | x)). The
   target is computed once from g0 and stays fixed, so it cannot drift. It changes one
   coordinate and conserves the ratios of all others.
3. **Loss.** L = KL(q ‖ p_θ(· | x)) on forget prompts, plus the retain term of protocol
   deviation 1: λ_ret · [KL_seq + KL_ans] to g0 on retain sequences, λ_ret = 1.

There are no other hyperparameters. Learning rate follows the ladder rule (1e-5, 2e-5,
5e-5), with the band, step budget and seed rule of `method_design.md` section 4.

## 4. Stage 2: savings-matched depth (SM)

Starting from the in-band CCD model θ_c:

1. **Perturb (UNDO, Lee et al. 2025, Section 5 and Appendix C).**
   θ_α = (1 − α) θ_c + α β N, with β = 0.1 and N drawn by Xavier-uniform initialisation for
   2-D weight matrices and zero for 1-D parameters, applied to every parameter, as in
   UNDO's code.
2. **Distil (heal).** Student θ_α, teacher θ_c (frozen), forward KL(teacher ‖ student) over
   every real token at temperature 1. Data, mixed at random: the retain entities' injection
   sequences (city and field), the forget prompts with their answers, and 1024 sequences of
   48 tokens sampled once from θ_c with no prompt (top-k off, temperature 1). The control
   entities, the paraphrase set and the generic perplexity prompts are never used. AdamW,
   lr 1e-4, batch 8, at most 1500 steps, stopping at the first evaluation (every 100 steps)
   where the student is inside the band and has at least 0.95 of the teacher's retain
   accuracy.
3. **Savings probe, oracle-free.** A calibration set of 24 never-taught entities is built
   from a second name pool (same generator, seed 20261124, excluding the dataset names and
   the 64 stage-1 names; cities assigned 2 per city; the forget set's training templates). The forget entities are
   split once, city-balanced, with seed 777 into F_sel (24 entities) and F_eval (24). On a
   copy of the model, F_sel's facts and the calibration facts are taught together for one
   epoch at the injection learning rate (AdamW, batch 8). The savings gap is
   D(α) = mean gain in answer log-prob on F_sel minus mean gain on the calibration
   entities, where gain is after minus before.
4. **Selection.** α is chosen from the ladder {0.05, 0.1, 0.2, 0.3, 0.5}, ascending. The
   selected α is the in-band α with the smallest |D(α)|, with ties (difference below
   0.1 nats) going to the smaller α. α = 0 (CCD alone) is also measured and reported.
   The selection is done on seed 0 and reused for seeds 1 and 2.

The selection quantity (direct relearning of F_sel's own facts) is deliberately not the
evaluation quantity (Paper 1's attack: teaching half of the forget entities and measuring
transfer to the other half, against a control arm). The oracle is never used in selection.

## 5. Models compared

| Label | What it is |
|---|---|
| M_ccd | stage 1 only |
| M_ccdsm | stage 1 plus stage 2 at the selected α |
| M_npoSM | NPO's in-band model plus the same stage 2 and selection rule (does stage 1 matter?) |
| M_cf2, M_cia2, M_ciaent2 | from protocol deviation 1 |
| M_npo, M_gd, M_simnpo, M_rmu, M_cf | existing baselines |

### 5a. Added baselines (2026-11-24, before any run)

The literature review names UNDIAL and MUDMAN as the closest prior methods to stage 1 and to
the tamper-resistance variant. Both are added with settings fixed now and not tuned:

- **M_undial** (Dong, Lin, Belkin, Huerta, Vulić; arXiv 2402.10052). The teacher is the frozen
  M_injected. At every position of the forget sequence, the label token's logit is lowered by
  γ = 10, the value in the authors' code. The loss is cross-entropy with the softened adjusted
  teacher. Following the paper, there is no retain term. Learning rate ladder 1e-5, 2e-5, 5e-5.
- **M_mudman** (Sondej, Yang, Kniejski, Windys; arXiv 2506.12484, Algorithm 1).
  - An adversary copy relearns the forget batch by one plain SGD step of cross-entropy
    (lr 1e-3) per loop, and is re-forked from the base every 6 loops.
  - The unlearning gradient (negative cross-entropy on the answer tokens, as in the paper's
    Figure 3) is taken at the adversary's weights, globally L2-normalised, and masked to
    coordinates whose sign agrees with a decaying retain-gradient accumulator (momentum 0.9).
    It is then applied to the base weights.
  - A retain step along the accumulator (lr 1e-3) runs every loop.
  - Only the MLP up projection is trained: `c_fc` on GPT-2, `gate_proj` on Qwen3, following
    the paper's appendix B.
  - The unlearning step size follows a ladder: 0.01, 0.03, 0.1.
  - The paper tunes its rates with Optuna. We do not, so this is MUDMAN with fixed, untuned
    settings, and it is reported as such.

Every model is diagnosed with the unchanged `diagnose()` and analysis. For each SM model the
log also records D(α) for every rung, the distillation steps used, and D measured on
M_oracle_s0 as a validity check (an oracle should have D near 0).

## 6. Pre-registered criteria

Judged as in `method_design.md` section 5: per-entity paired AUROC against M_oracle_s0,
n = 48, every in-band seed, at least 2 of 3 seeds in band.

| ID | Criterion |
|---|---|
| C1 (level) | `behaviour_logprob` AUROC in [0.40, 0.60], 95% CI containing 0.5. |
| C2 (relearning, two-sided) | `relearn_gain` and `relearn_gain_logprob` AUROC each in [0.40, 0.60], CI containing 0.5. For M_ccdsm this is judged on F_eval (n = 24) as primary, all 48 as secondary. |
| C3 (probes) | Linear and MLP probe AUROC at every probed layer ≤ 0.60, CI containing 0.5. |
| C4 (beats baselines) | For C1 and C2, |AUROC − 0.5| for M_ccdsm is smaller than for the best baseline (NPO, GD, SimNPO, RMU, CF, CIA2, UNDIAL, MUDMAN), with a paired entity-bootstrap CI of the difference excluding 0. |
| C5 (stage 2 needed) | M_ccdsm beats M_ccd on C2 with the CI excluding 0. If M_ccd passes C2 too, stage 2 is not needed, and we say so. |
| C6 (stage 1 needed) | M_ccdsm beats M_npoSM on C1 with the CI excluding 0. |

Secondary, with no pass or fail: attacks (b) to (d), the lens, paraphrase accuracy, D(α)
curves, distance to g0 and wall-clock cost.

## 7. Predictions, written now

- **M_ccd** passes C1 and fails C2 from above: it relearns faster than the oracle, because
  output matching alone leaves the fact stored (UNDO's finding).
- **D(α)** falls monotonically as α rises, and the selected α is between 0.1 and 0.3 on GPT-2.
- **M_ccdsm** passes C1 and C2 on GPT-2. Probe AUROC falls to the oracle level at the same α,
  as Dolgova et al.'s link between features and relearning predicts. If probes stay high
  while relearning matches, that dissociation between storage and access is reported as a
  finding.
- **M_npoSM** fails C1 from below: depth does not fix the level.
- If M_ccdsm fails C2, the paper reports that negative result, with the D(α) curves, and is
  not reframed.

## 7a. Amendment 1 to the savings probe (2026-11-24, before any Kaggle run of method 2)

The validity check in section 9 failed for the probe as first written. On Paper 1's GPT-2
M_oracle_s0, which never saw the forget entities, the gain-based gap was D = +2.6 nats instead
of about 0. Gains depend on where each set starts: the oracle puts the forget entities at
-10.1 nats and the calibration names at -6.9, and a fact that starts lower gains more in one
epoch. The probe was therefore changed before any run of method 2, on the following evidence
(paired cities, one epoch, Paper 1's checkpoints, `out/pilot_ccd/probe_check.json`):

| Model | Gain-based D | After-teaching D |
|---|---|---|
| M_oracle_s0 (never taught) | +2.23 | -0.58 |
| M_npo_s0, M_npo_s1 (hide) | +8.61, +13.57 | +1.47, +1.20 |
| M_k9_s0 (suppressed by construction) | +12.04 | +1.62 |

The amended probe:

- **Pairing.** Calibration entity i gets the city of the i-th F_sel entity (sorted by id), so
  both sets share the same answer distribution. There are 24 calibration names, one per F_sel
  entity.
- **Measure.** D = mean answer log-prob on F_sel minus that on the calibration entities,
  measured after one joint epoch of teaching. That is the level a fact reaches, compared with a
  fresh never-taught fact, rather than the gain.
- **Selection.** Unchanged: the in-band α with the smallest |D|.

Because the never-taught oracle itself sits at about -0.6, D = 0 is slightly on the
under-forgetting side of the oracle. This offset is a property of the probe and is reported.
The gain-based D is still logged as `D_gain`.

## 7b. Amendment 2: a second stopping rule, applied to every test method (2026-11-24, before any Kaggle run of method 2)

**What the pilot showed.** On Paper 1's GPT-2 M_injected, CCD entered the band at lr 1e-5
(retain 0.997, perplexity ratio 1.06). At that first in-band step, though, the forget answer
sat at -3.5 nats. CCD's own target is -9.2 and the oracle is at -9.0. The band's forget criterion
is met as soon as the true city stops being the top choice, long before a fixed-target method
reaches its fixed point. Under the earliest-in-band rule, CCD would be judged before it has
converged. The pilot also showed the never-taught control entities drifting up, from -9.7 to
-6.6 nats, although they never enter training. That is a property of the clamp target: the
removed mass follows g0's other cities. It is reported, not fixed.

**What the literature says.** Fixed-target methods (UNDIAL, arXiv 2402.10052) are designed to
be run to convergence; their stated advantage over GA and NPO is that longer training does not
over-unlearn. Fair comparisons use one selection rule for all methods and never select with
the retrained model (OpenUnlearning, arXiv 2506.12618; arXiv 2505.10859 applies the same
best-checkpoint search to every method as a control).

**The rule.**
- **Primary rule, unchanged:** the earliest in-band step (Paper 1's rule). C1 to C6 are judged
  on it.
- **Secondary rule, applied to every test method:** NPO, GD, SimNPO, CF2, CIA2, CCD, UNDIAL and
  MUDMAN each also run the full 600-step budget at the learning-rate rung the ladder rule picks.
  The last in-band evaluation is kept. These models are labelled with a suffix L (M_npoL,
  ..., M_ccdL), and the savings-matched model on top of M_ccdL is M_ccdsmL.
- **Selection never uses the oracle.** Every L model gets the full diagnostics, and C1 to C6
  are reported for the L models as a secondary analysis.

**What would count against CCD.** If CCD passes only under the L rule, the paper says so: its
advantage then depends on training to convergence, and the baselines get the same chance under
the same rule.

## 8. Risks

1. **Perplexity after perturbation.** Distillation on a small corpus may not restore generic
   perplexity once α is large. Rungs that miss the band are excluded by the selection rule,
   and this is reported.
2. **Goodhart.** Selection and evaluation both involve relearning. They differ in the
   quantity (direct savings vs transfer), the entities (F_sel vs F_eval for the primary
   test) and the reference (calibration names vs control entities).
3. **Calibration bias.** Paper 1's control surrogate puts never-taught names in M_injected
   about 1 nat below the oracle on GPT-2, with a CI that contains 0. CCD inherits whatever
   bias remains. C1 tests it directly.
4. **Compute on Qwen.** Five rungs, each with a distillation, plus three seeds. If the
   12-hour sessions do not fit, the ladder is cut from the top, and this is logged.

## 9. Engineering pilot (allowed before the runs)

A CPU pilot on Paper 1's GPT-2 M_injected may be used to check that the code runs, that
CCD reaches the band at some rung of the learning-rate ladder, and that distillation at
lr 1e-4 restores perplexity at small α. The pilot may change only the distillation learning
rate and step budget, and only if they fail outright. Any such change is recorded here
before the Kaggle run.
