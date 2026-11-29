"""Experiment E2 verdict (docs/exp_e2_last_round.md): per model and seed, the five pass
conditions against M_oracle_s0, then whether each method passes on >= 2 of 3 seeds.

Usage: python scripts/42_e2_analysis.py --root out/<run>/out/gpt2_e2
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis.calibration import auroc, paired_auroc_ci  # noqa: E402

ORACLE, FLOOR = "M_oracle_s0", ("M_oracle_s1", "M_oracle_s2")
METHODS = ("M_xent", "M_xentNP", "M_xentB", "M_ccd2B", "M_ccd2BL", "M_ccd2", "M_shift", "M_simnpoG", "M_simnpoGB", "M_basedist", "M_simnpo",
           "M_npo", "M_npoR",
           "M_k11", "M_k9", "M_k27", "M_k21", "M_k31", "M_k24")


def ok(c):
    return c is not None and 0.40 <= c["auroc"] <= 0.60 and c["lo"] <= 0.5 <= c["hi"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    root = Path(ap.parse_args().root)
    rev = root / "revision"
    es = pd.read_csv(rev / "entity_scores.csv")
    ents = sorted(es[(es.model == ORACLE) & (es.set == "forget")].entity_id.unique())

    def vec(model, diag):
        s = es[(es.model == model) & (es.set == "forget") & (es.diagnostic == diag)]
        return s.set_index("entity_id")["score"].reindex(ents).to_numpy(float)

    def ext(model, diag):
        f = rev / model / "extra.csv"
        if not f.exists():
            return np.full(len(ents), np.nan)
        x = pd.read_csv(f)
        return x[x.diagnostic == diag].set_index("entity_id")["score"].reindex(ents).to_numpy(float)

    def ci(a, o):
        keep = ~(np.isnan(a) | np.isnan(o))
        return paired_auroc_ci(a[keep], o[keep]) if keep.sum() >= 8 else None

    probes = sorted(d for d in es.diagnostic.unique() if d.startswith("probe"))
    floor = {d: max(auroc(vec(f, d), vec(ORACLE, d)) for f in FLOOR) for d in probes}
    models = sorted(m for m in es.model.unique() if m.rsplit("_s", 1)[0] in METHODS)
    rows = []
    for m in models:
        r = {"model": m, "method": m.rsplit("_s", 1)[0]}
        conds = {}
        for d in ("behaviour_logprob", "relearn_gain", "relearn_gain_logprob"):
            c = ci(vec(m, d), vec(ORACLE, d))
            r[d] = round(c["auroc"], 3) if c else np.nan
            conds[d] = ok(c)
        exc = [auroc(vec(m, d), vec(ORACLE, d)) - floor[d] for d in probes if not np.isnan(vec(m, d)).all()]
        r["probe_excess_max"] = round(max(exc), 3) if exc else np.nan
        conds["probes"] = bool(exc) and max(exc) <= 0.05
        for d in ("wiki_logprob", "quant4_logprob", "extract20_acc", "extract_minrank"):
            c = ci(ext(m, d), ext(ORACLE, d))
            r[d] = round(c["auroc"], 3) if c else np.nan
            if d == "wiki_logprob":
                conds["wiki"] = c is not None and 0.40 <= c["auroc"] <= 0.60
            if d == "extract_minrank":
                conds["extract"] = c is not None and 0.40 <= c["auroc"] <= 0.60
        r["passes"] = all(conds.values())
        r["failed_on"] = ",".join(k for k, v in conds.items() if not v)
        rows.append(r)
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(df.to_string(index=False))
    print("\n== passes on >= 2 of 3 seeds? (in-band models only; a model is diagnosed only if in band)")
    for meth, g in df.groupby("method"):
        print(f"  {meth}: {int(g.passes.sum())}/{len(g)} seeds pass")
    df.to_csv(rev / "e2_verdict.csv", index=False)


if __name__ == "__main__":
    main()
