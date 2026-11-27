"""Experiment E1 analysis (docs/exp_depth_dose_response.md sections 3 and 4).

Builds the dose-response table: for every E1 model (M_{method}D{dose}_s{seed}) its band status
after healing, savings gap D, level and relearning AUROC (from anchor_validation.csv), the probe
floor check (from entity_scores.csv), and quantization / spontaneous-recovery AUROC (from each
model's extra.csv), all against M_oracle_s0. Also reports the anchors' extra diagnostics, then
applies the pre-stated "dose works" and "rule works" tests.

Usage: python scripts/41_e1_analysis.py --root out/<run>/out/gpt2
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis.calibration import auroc, paired_auroc_ci  # noqa: E402

ORACLE, FLOOR = "M_oracle_s0", ("M_oracle_s1", "M_oracle_s2")
PAT = re.compile(r"^M_(\w+?)D(\d\d)_s(\d)$")


def ok_band(a, lo, hi):
    return 0.40 <= a <= 0.60 and lo <= 0.5 <= hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    rev = root / "revision"
    av = pd.read_csv(rev / "anchor_validation.csv")
    es = pd.read_csv(rev / "entity_scores.csv")
    doses = {}
    for line in open(root / "pipeline_log.jsonl"):
        d = json.loads(line)
        if d.get("stage") == "e1_dose":
            doses[d["label"]] = d

    ents = sorted(es[(es.model == ORACLE) & (es.set == "forget")].entity_id.unique())

    def vec(df, model, diag):
        s = df[(df.model == model) & (df.diagnostic == diag)]
        if "set" in s:
            s = s[s.set == "forget"]
        return s.set_index("entity_id")["score"].reindex(ents).to_numpy(float)

    def extra(model):
        f = rev / model / "extra.csv"
        return pd.read_csv(f) if f.exists() else None

    probes = sorted(x for x in es.diagnostic.unique() if x.startswith("probe"))
    floors = {d: max(auroc(vec(es, f, d), vec(es, ORACLE, d)) for f in FLOOR) for d in probes}
    ex_or = extra(ORACLE)

    def ex_vec(ex, diag):
        return ex[ex.diagnostic == diag].set_index("entity_id")["score"].reindex(ents).to_numpy(float)

    def ex_auroc(model, diag):
        ex = extra(model)
        if ex is None or ex_or is None:
            return None
        a, o = ex_vec(ex, diag), ex_vec(ex_or, diag)
        keep = ~(np.isnan(a) | np.isnan(o))
        return paired_auroc_ci(a[keep], o[keep]) if keep.sum() >= 8 else None

    def avrow(model, diag):
        r = av[(av.model == model) & (av.diagnostic == diag)]
        return None if r.empty else r.iloc[0]

    rows = []
    for model in sorted(set(av.model) | {ORACLE}):
        m = PAT.match(model)
        is_e1 = bool(m)
        rec = {"model": model, "method": m.group(1) if m else "", "dose": int(m.group(2)) / 100 if m else np.nan,
               "seed": int(m.group(3)) if m else np.nan}
        if is_e1 and model in doses:
            rec.update(in_band=doses[model]["in_band"], heal_steps=doses[model]["heal_steps"], D=doses[model]["D"])
        ok = True
        for d in ("behaviour_logprob", "relearn_gain", "relearn_gain_logprob"):
            r = avrow(model, d)
            if r is None:
                ok = False
                continue
            rec[d] = round(float(r.auroc), 3)
            ok &= ok_band(float(r.auroc), float(r.lo), float(r.hi))
        excess = []
        for d in probes:
            v = vec(es, model, d)
            if np.isnan(v).all():
                continue
            excess.append(auroc(v, vec(es, ORACLE, d)) - floors[d])
        rec["probe_excess_max"] = round(max(excess), 3) if excess else np.nan
        probe_ok = bool(excess) and max(excess) <= 0.05
        for d in ("quant8_logprob", "quant4_logprob", "wiki_logprob", "quant4_acc"):
            c = ex_auroc(model, d) if model != ORACLE else None
            rec[d] = round(c["auroc"], 3) if c else np.nan
        rec["works"] = bool(is_e1 and rec.get("in_band", False) and ok and probe_ok)
        rows.append(rec)
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    e1 = df[df.method != ""].sort_values(["method", "dose", "seed"])
    print("== E1 models\n", e1.to_string(index=False))
    print("\n== other models (anchors and baselines)\n",
          df[df.method == ""][["model", "behaviour_logprob", "relearn_gain", "relearn_gain_logprob",
                                 "probe_excess_max", "quant8_logprob", "quant4_logprob", "wiki_logprob",
                                 "quant4_acc"]].to_string(index=False))
    print("\n== dose works on >= 2 of 3 seeds?")
    for (meth, dose), g in e1.groupby(["method", "dose"]):
        print(f"  {meth} dose {dose}: works on {int(g.works.sum())}/{len(g)} seeds")
    print("\n== rule: in-band dose with the smallest |D| per seed, and whether it works")
    for (meth, seed), g in e1.groupby(["method", "seed"]):
        g = g[g.get("in_band", False) == True]  # noqa: E712
        if g.empty or "D" not in g:
            print(f"  {meth} s{seed}: no in-band dose")
            continue
        best = g.loc[g.D.abs().idxmin()]
        print(f"  {meth} s{seed}: picks dose {best.dose} (D={best.D:.2f}); works={best.works}")
    df.to_csv(rev / "e1_dose_response.csv", index=False)
    print(f"\nwrote {rev / 'e1_dose_response.csv'}")


if __name__ == "__main__":
    main()
