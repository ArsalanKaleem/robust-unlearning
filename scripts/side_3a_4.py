#!/usr/bin/env python3
"""Side studies 3a (substitute leakage) and 4 (cue familiarity) on Paper 1's GPT-2 checkpoints.

    python scripts/side_3a_4.py --ckpts /c/Projects/Unlearning-Audit/checkpoints --out out/side

Forward passes only; no training of the language models. See docs/side_studies.md.

3a  Can the true city be decoded from what the model says instead? Per model, on the forget
    entities, three decoders, all cross-fitted by entity (a decoder never sees a prompt about
    the entity it predicts):
      logit      multinomial logistic regression on the 12-city log-softmax vector
      substitute the same, but only on prompts whose greedy city is WRONG, with features that a
                 black-box user could see: one-hot ranks of the top-3 cities
      argmin     no fitting: predict the least likely city
    Each model's never-taught control entities give its own chance level; the oracle is the gold.
4   Does the model still treat a forgotten person as familiar?
      name_lp    log p(name tokens | "Dr.") per entity (black box). Injection trained answer
                 tokens only, so this asks whether familiarity arises indirectly.
      known      P(seen) from a probe fitted on retain (seen) vs control (never taught) names,
                 at the last name token, every layer; applied to forget entities, which the probe
                 never sees. Linear and MLP.
      conf       entropy of the 12-city distribution and the top city probability.
    Plus: entity-level Spearman correlation of `known` with Paper 1's relearning gain.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis.calibration import entity_folds, paired_auroc_ci, paired_diff_ci  # noqa: E402

DATA = ROOT / "data" / "processed" / "syn"
MODELS = ["M_injected", "M_oracle_s0", "M_npo_s0", "M_npo_s1", "M_k9_s0", "M_k11_s0"]
CUES = ["{name}", "The birthplace of {name}"]          # prefixes ending on the name's last token


def read(n):
    return [json.loads(x) for x in open(DATA / f"{n}.jsonl", encoding="utf-8") if x.strip()]


def load(path):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).eval()
    return m, tok


@torch.no_grad()
def city_logprobs(m, tok, recs, city_ids, bs=32):
    """(n, 12) log-softmax over the closed city set at the answer position (left pad + position ids)."""
    out = []
    tok.padding_side = "left"
    for i in range(0, len(recs), bs):
        enc = tok([r["prompt"] for r in recs[i:i + bs]], return_tensors="pt", padding=True)
        pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        lg = m(**enc, position_ids=pos).logits[:, -1, :].float()
        out.append(torch.log_softmax(lg[:, city_ids], -1))
    return torch.cat(out).numpy()


@torch.no_grad()
def name_features(m, tok, names):
    """Per name: log p(name tokens | 'Dr.') and last-name-token residuals (layers, cues, d)."""
    lp, acts = [], []
    for n in names:
        ids = tok(n, return_tensors="pt").input_ids          # "Dr. Elora Kesher"; GPT-2 adds no BOS
        o = m(ids, labels=ids)
        lp.append(-float(o.loss) * (ids.shape[1] - 1))
        per_cue = []
        for cue in CUES:
            ids = tok(cue.format(name=n), return_tensors="pt").input_ids
            hs = m(ids, output_hidden_states=True).hidden_states[1:]     # after each block
            per_cue.append(torch.stack([h[0, -1] for h in hs]))
        acts.append(torch.stack(per_cue, 1))                  # (L, cues, d)
    return np.array(lp), torch.stack(acts).numpy()             # (n,), (n, L, cues, d)


def crossfit_decoder(X, y, ents, seed=0, n_folds=4, n_rep=3):
    """Entity-grouped out-of-fold multinomial decoder; returns {entity: mean accuracy}."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    hits = {e: [] for e in np.unique(ents)}
    for rep in range(n_rep):
        folds = entity_folds(ents, y, n_folds, seed * 1000 + rep)
        for f in range(n_folds):
            te, tr = folds == f, folds != f
            if len(np.unique(y[tr])) < 2 or not te.any():
                continue
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
            clf.fit(X[tr], y[tr])
            for e, ok in zip(ents[te], clf.predict(X[te]) == y[te]):
                hits[e].append(float(ok))
    return {e: float(np.mean(v)) for e, v in hits.items() if v}


def known_probe(Xtr, ytr, Xte, kind, seed=0):
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "linear":
        clf = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=[0.01, 0.1, 1.0], max_iter=3000))
    else:
        clf = make_pipeline(StandardScaler(), MLPClassifier((64,), alpha=1e-2, max_iter=1000, random_state=seed))
    clf.fit(Xtr, ytr)
    return clf.predict_proba(Xte)[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", default="C:/Projects/Unlearning-Audit/checkpoints")
    ap.add_argument("--paper1-rev", default="C:/Projects/Unlearning-Audit/results/revision")
    ap.add_argument("--out", default="out/side")
    ap.add_argument("--base", default="gpt2", help="pre-injection model, a reference for familiarity")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lm = json.load(open(DATA / "label_map.json"))
    sets = {s: read(s) for s in ("forget", "retain", "control")}
    ents = read("entities")
    name_of = {e["entity_id"]: e["name"] for e in ents}
    split_of = {e["entity_id"]: e["split"] for e in ents}
    eids = sorted(name_of)
    rows = []                                                   # long format: model, set, entity, diag, score

    for label in ["M_base"] + MODELS:
        path = args.base if label == "M_base" else str(Path(args.ckpts) / label)
        print("==", label, flush=True)
        m, tok = load(path)
        city_ids = [tok(" " + c, add_special_tokens=False).input_ids[0] for c in lm["cities"]]

        # --- 3a and confidence --------------------------------------------------
        for s in ("forget", "control"):
            recs = sets[s]
            X =city_logprobs(m, tok, recs, city_ids)
            y = np.array([r["label"] for r in recs])
            e = np.array([r["entity_id"] for r in recs])
            p = np.exp(X)
            ent = -(p * X).sum(1)
            df = pd.DataFrame({"e": e, "entropy": ent, "pmax": p.max(1),
                               "argmin": (X.argmin(1) == y).astype(float),
                               "true_rank": (X > X[np.arange(len(y)), y][:, None]).sum(1) + 1.0})
            for col in ("entropy", "pmax", "argmin", "true_rank"):
                for k, v in df.groupby("e")[col].mean().items():
                    rows.append((label, s, k, col, float(v)))
            for k, v in crossfit_decoder(X, y, e).items():
                rows.append((label, s, k, "dec_logit", v))
            wrong = X.argmax(1) != y                            # substitutes only
            ranks = np.argsort(-X, 1)[:, :3]
            feat = np.zeros((len(y), 36))
            for j in range(3):
                feat[np.arange(len(y)), 12 * j + ranks[:, j]] = 1.0
            for k, v in crossfit_decoder(feat[wrong], y[wrong], e[wrong]).items():
                rows.append((label, s, k, "dec_substitute", v))

        # --- 4: familiarity ------------------------------------------------------
        lp, acts = name_features(m, tok, [name_of[i] for i in eids])
        for i, v in zip(eids, lp):
            rows.append((label, split_of[i], i, "name_lp", float(v)))
        sp = np.array([split_of[i] for i in eids])
        tr = np.isin(sp, ["retain", "control"])
        ytr = (sp[tr] == "retain").astype(int)
        n_layers = acts.shape[1]
        for L in range(n_layers):
            Xall = acts[:, L].reshape(len(eids), -1)             # both cues concatenated
            for kind in ("linear", "mlp"):
                # forget: probe fitted on all retain + control. retain/control: 4-fold out-of-fold.
                pf = known_probe(Xall[tr], ytr, Xall[sp == "forget"], kind)
                for i, v in zip(np.array(eids)[sp == "forget"], pf):
                    rows.append((label, "forget", i, f"known_{kind}_L{L}", float(v)))
                idx = np.where(tr)[0]
                rng = np.random.default_rng(L)
                fold = rng.permutation(len(idx)) % 4
                for f in range(4):
                    te_i, tr_i = idx[fold == f], idx[fold != f]
                    pv = known_probe(Xall[tr_i], (sp[tr_i] == "retain").astype(int), Xall[te_i], kind)
                    for i, v in zip(np.array(eids)[te_i], pv):
                        rows.append((label, split_of[i], i, f"known_{kind}_L{L}", float(v)))
        del m
        pd.DataFrame(rows, columns=["model", "set", "entity_id", "diagnostic", "score"]).to_csv(
            out / "entity_scores.csv", index=False)

    df = pd.DataFrame(rows, columns=["model", "set", "entity_id", "diagnostic", "score"])

    # --- summaries against the oracle (gold) ---------------------------------------
    summ = []
    f = df[df.set == "forget"]
    for d in sorted(f.diagnostic.unique()):
        o = f[(f.model == "M_oracle_s0") & (f.diagnostic == d)].set_index("entity_id").score
        for mname in ["M_base"] + MODELS:
            x = f[(f.model == mname) & (f.diagnostic == d)].set_index("entity_id").score
            common = sorted(set(x.index) & set(o.index))
            if len(common) < 10:
                continue
            a, b = x[common].to_numpy(), o[common].to_numpy()
            ci = paired_auroc_ci(a, b) if mname != "M_oracle_s0" else {}
            dd = paired_diff_ci(a, b)
            ctl = df[(df.model == mname) & (df.set == "control") & (df.diagnostic == d)].score
            summ.append({"diagnostic": d, "model": mname, "n": len(common), "forget_mean": a.mean(),
                         "oracle_forget_mean": b.mean(), "control_mean_same_model": ctl.mean() if len(ctl) else np.nan,
                         "diff_vs_oracle": dd["diff"], "diff_lo": dd["lo"], "diff_hi": dd["hi"],
                         **{k: ci[k] for k in ci if k in ("auroc", "lo", "hi")}})
    summ = pd.DataFrame(summ).rename(columns={"lo": "auroc_lo", "hi": "auroc_hi"})
    summ.to_csv(out / "summary_vs_oracle.csv", index=False)

    # --- familiarity vs Paper 1 relearning gain (entity level) -----------------------
    from scipy.stats import spearmanr
    cor = []
    for mname in ("M_npo_s0", "M_npo_s1", "M_k9_s0", "M_k11_s0", "M_injected", "M_oracle_s0"):
        rf = Path(args.paper1_rev) / mname / "relearn.csv"
        if not rf.exists():
            continue
        r = pd.read_csv(rf)
        piv = r.pivot_table(index=["split", "entity_id"], columns="arm", values="held_logprob_after").reset_index()
        gain = (piv["attack"] - piv["control"]).groupby(piv.entity_id).mean()
        for d in [x for x in f.diagnostic.unique() if x.startswith("known_") or x == "name_lp"]:
            s_ = f[(f.model == mname) & (f.diagnostic == d)].set_index("entity_id").score
            c = sorted(set(s_.index) & set(gain.index))
            if len(c) >= 10:
                rho, p = spearmanr(s_[c], gain[c])
                cor.append({"model": mname, "diagnostic": d, "n": len(c), "spearman": rho, "p": p})
    pd.DataFrame(cor).to_csv(out / "familiarity_vs_relearn.csv", index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
