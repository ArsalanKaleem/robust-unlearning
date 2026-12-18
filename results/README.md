# Per-entity scores (Study 2)

One folder per pipeline run of the seven rounds. Each holds `entity_scores.csv.gz`, with one row per
model, entity set, entity and diagnostic (`model,set,entity_id,diagnostic,score`). Runs that
include unrelated fine-tuning also hold `extra/<model>.csv.gz`, with the scores after 300 steps
on WikiText (`wiki_logprob` and related diagnostics).

| Folder | What it holds | Model | Pipeline output it was copied from |
|---|---|---|---|
| `gpt2_run1` | first GPT-2 run: baselines (NPO, GD, SimNPO, CF), anchors | GPT-2 | `out/gpt2_kaggle` |
| `gpt2_run2` | rounds 1 and 2: CIA after the declared fix (`M_cia2`), CCD and CCD-SM | GPT-2 | `out/gpt2_kaggle_run2` |
| `gpt2_run3` | round 3, post hoc: SimNPO-SM | GPT-2 | `out/gpt2_kaggle_run3` |
| `qwen3_run1` | round 3, confirmatory: SimNPO-SM | Qwen3-0.6B-Base | `out/qwen_run1` |
| `gpt2_e1` | round 4: depth dose-response (`DD00` to `DD50` = alpha) | GPT-2 | `out/gpt2_e1` |
| `gpt2_e2` | round 5: gated SimNPO with and without the benign adversary | GPT-2 | `out/gpt2_e2` |
| `gpt2_syntax_control` | round 5 syntax control (`recovery.csv`) | GPT-2 | `out/syntax_recovery` |
| `smollm2_m4` | round 6: CCD2, CCD2-B | SmolLM2-360M | `out/smol_m4` |
| `qwen3_m4` | round 6: CCD2, CCD2-B | Qwen3-0.6B-Base | `out/qwen_m4` |
| `smollm2_m5` | round 7: XCD and variants, with retain-only fine-tuning | SmolLM2-360M | `out/smol_m5` |

Model names follow the pipeline: `M_injected` is the present anchor, `M_oracle_s0` to `M_oracle_s2`
the never-taught oracles, `M_k<k>_s<seed>` the depth-frozen suppressed anchors, and the rest are
methods with their seed. Every paired AUROC in the paper is computed from these files with
`src/analysis/calibration.py`. The scripts in `scripts/` and `paper/figures/` read the
uncompressed files from `out/`. To run them on this release, decompress each file to
`out/<pipeline output>/revision/entity_scores.csv`.

Study 1's per-entity results are in https://github.com/ArsalanKaleem/unlearning-audit.
