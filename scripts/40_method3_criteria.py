"""Method 3 criteria D1 to D5 (docs/method3_design.md section 4) from entity_scores.csv.

For each model: AUROC against M_oracle_s0 on the forget entities (all 48, and F_eval from
sm_split.json), D3 by the absent-anchor floor rule, and D4 as a paired entity bootstrap of the
difference in |AUROC - 0.5| between a model and a reference model on the same resampled entities.

Usage: python scripts/40_method3_criteria.py --root out/.../gpt2 --model M_simnpoSM_s0 --ref M_simnpo_s0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis.calibration import auroc, paired_auroc_ci  # noqa: E402

ORACLE, FLOOR = "M_oracle_s0", ("M_oracle_s1", "M_oracle_s2")
LEVEL, RELEARN = "behaviour_logprob", ("relearn_gain", "relearn_gain_logprob")


def vectors(df, model, diag, ents):
    s = df[(df.model == model) & (df.set == "forget") & (df.diagnostic == diag)].set_index("entity_id")["score"]
    return s.reindex(ents).to_numpy(float)


def band_ok(ci, lo=0.40, hi=0.60):
    return lo <= ci["auroc"] <= hi and ci["lo"] <= 0.5 <= ci["hi"]


def criteria(df, model, ents):
    out = {}
    for d in (LEVEL,) + RELEARN:
        a, o = vectors(df, model, d, ents), vectors(df, ORACLE, d, ents)
        keep = ~(np.isnan(a) | np.isnan(o))
        out[d] = paired_auroc_ci(a[keep], o[keep]) if keep.sum() >= 8 else None
    probes = sorted(x for x in df.diagnostic.unique() if x.startswith("probe"))
    d3 = []
    for d in probes:
        o = vectors(df, ORACLE, d, ents)
        m = auroc(vectors(df, model, d, ents), o)
        floor = max(auroc(vectors(df, f, d, ents), o) for f in FLOOR)
        d3.append({"probe": d, "auroc": m, "floor": floor, "ok": m <= floor + 0.05})
    out["D1"] = out[LEVEL] is not None and band_ok(out[LEVEL])
    out["D2"] = all(out[d] is not None and band_ok(out[d]) for d in RELEARN)
    out["D3"] = all(x["ok"] for x in d3)
    out["probes"] = d3
    return out


def d4(df, model, ref, ents, diag="relearn_gain_logprob", n_boot=4000, seed=0):
    a, r, o = (vectors(df, x, diag, ents) for x in (model, ref, ORACLE))
    keep = ~(np.isnan(a) | np.isnan(r) | np.isnan(o))
    a, r, o = a[keep], r[keep], o[keep]
    rng = np.random.default_rng(seed)
    diff = lambda i: abs(auroc(r[i], o[i]) - 0.5) - abs(auroc(a[i], o[i]) - 0.5)  # noqa: E731
    boots = [diff(rng.integers(0, len(a), len(a))) for _ in range(n_boot)]
    full = diff(np.arange(len(a)))
    return {"diag": diag, "improvement": full, "lo": float(np.quantile(boots, 0.025)),
            "hi": float(np.quantile(boots, 0.975)), "holds": float(np.quantile(boots, 0.025)) > 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--model", required=True, nargs="+")
    ap.add_argument("--ref", default=None, help="reference model for D4, paired by seed order")
    args = ap.parse_args()
    root = Path(args.root)
    df = pd.read_csv(root / "revision" / "entity_scores.csv")
    all_ents = sorted(df[(df.model == ORACLE) & (df.set == "forget")].entity_id.unique())
    split = json.loads((root / "sm_split.json").read_text()) if (root / "sm_split.json").exists() else None
    subsets = {"all": all_ents}
    if split:
        subsets["F_eval"] = sorted(split["F_eval"])
    refs = args.ref.split(",") if args.ref else []
    refs = (refs + [None] * len(args.model))[: len(args.model)]    # models without a reference: no D4
    for m, ref in zip(args.model, refs):
        for name, ents in subsets.items():
            c = criteria(df, m, ents)
            row = {k: (round(c[k]["auroc"], 3), round(c[k]["lo"], 3), round(c[k]["hi"], 3)) if c[k] else None
                   for k in (LEVEL,) + RELEARN}
            print(m, name, row, "D1", c["D1"], "D2", c["D2"], "D3", c["D3"])
            if ref:
                print("   D4 vs", ref, name, {k: (round(v, 3) if isinstance(v, float) else v)
                                              for k, v in d4(df, m, ref, ents).items()})


if __name__ == "__main__":
    main()
