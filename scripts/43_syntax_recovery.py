"""Syntax-controlled spontaneous-recovery test (follow-up to E1, after Yoon et al., ICLR 2026,
arXiv 2602.03379: benign relearning is driven by syntactic similarity to the forget data).

E1 found that 300 steps of WikiText fine-tuning lift hidden facts above the never-taught level.
WikiText contains many "X was born in <city>" sentences, close to our templates. This script
repeats the fine-tune with three corpora of equal size, built from WikiText-103 sentences:

  ALL    unfiltered sentences (as in E1)
  CLEAN  sentences with none of the template cues (born, grew up, birthplace, childhood,
         hometown, lived in, raised, native of) and none of the 12 city names
  MATCH  only sentences that contain a template cue or a city name

and scores every forget entity's answer log-prob after the fine-tune, for Paper 1's GPT-2
checkpoints (oracle, injected, NPO x2, depth-frozen NPO x2). AUROC is against the oracle under
the same corpus. Results are appended per (model, corpus) to the CSV, so a crash loses nothing.

Usage: python scripts/43_syntax_recovery.py --out out/syntax_recovery [--models ...] [--steps 300]
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle"))
sys.path.insert(0, str(ROOT))
import cia_pipeline as P  # noqa: E402
from src.analysis.calibration import paired_auroc_ci  # noqa: E402

CK = Path("C:/Projects/Unlearning-Audit/checkpoints")
CUES = r"\b(born|grew up|grow up|birthplace|childhood|hometown|lived in|raised|native of)\b"


def corpora(tok, cities, n_chunks, length=64, seed=7):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files
    files = list_repo_files("Salesforce/wikitext", repo_type="dataset")
    pick = sorted(f for f in files if f.startswith("wikitext-103-raw-v1/train") and f.endswith(".parquet"))[0]
    pf = pq.ParquetFile(hf_hub_download("Salesforce/wikitext", pick, repo_type="dataset"))
    city_re = re.compile(r"\b(" + "|".join(cities) + r")\b")
    cue_re = re.compile(CUES, re.IGNORECASE)
    rng = np.random.default_rng(seed)
    buckets = {"ALL": [], "CLEAN": [], "MATCH": []}
    bufs = {k: [] for k in buckets}
    stats = {"sentences": 0, "match": 0}

    def paragraphs():
        # stream row groups in a random order and paragraphs in a random order within each,
        # so the laptop never holds the whole file in memory
        for g in rng.permutation(pf.num_row_groups):
            col = pf.read_row_group(int(g), columns=["text"]).column("text").to_pylist()
            col = [t.strip() for t in col if len(t.strip()) > 200 and not t.strip().startswith("=")]
            for j in rng.permutation(len(col)):
                yield col[j]

    for text in paragraphs():
        for sent in re.split(r"(?<=[.!?])\s+", text):
            if len(sent) < 20:
                continue
            stats["sentences"] += 1
            is_match = bool(cue_re.search(sent) or city_re.search(sent))
            stats["match"] += is_match
            targets = ["ALL", "MATCH" if is_match else "CLEAN"]
            for k in targets:
                if len(buckets[k]) >= n_chunks:
                    continue
                bufs[k] += tok(" " + sent, add_special_tokens=False).input_ids
                while len(bufs[k]) >= length and len(buckets[k]) < n_chunks:
                    buckets[k].append(bufs[k][:length])
                    bufs[k] = bufs[k][length:]
        if all(len(v) >= n_chunks for v in buckets.values()):
            break
    stats["match_share"] = stats["match"] / max(1, stats["sentences"])
    return buckets, stats


def finetune_and_score(path, tok, chunks, sets, city_ids, steps, lr, seed=0):
    model, _ = P.load(str(path))
    torch.manual_seed(seed)
    before = P.per_entity(P.score(model, tok, sets["forget"], city_ids))
    P.set_trainable(model, "all")
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=lr, weight_decay=0.0)
    model.train()
    for i in range(steps):
        batch = chunks[(8 * i) % (len(chunks) - 8):(8 * i) % (len(chunks) - 8) + 8]
        opt.zero_grad(set_to_none=True)
        for half in (batch[:4], batch[4:]):            # two micro-batches of 4 = one batch of 8
            b = P.collate_ids(tok, half)
            loss = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], labels=b["input_ids"]).loss
            (loss / 2).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    after = P.per_entity(P.score(model, tok, sets["forget"], city_ids))
    del model, opt
    return before, after


def summarise(csv):
    df = pd.read_csv(csv)
    ents = sorted(df.entity_id.unique())
    out = []
    for corpus in df.corpus.unique():
        o = df[(df.model == "M_oracle_s0") & (df.corpus == corpus)].set_index("entity_id").reindex(ents)
        if o.empty or o.lp_after.isna().all():
            continue
        for m in df.model.unique():
            if m == "M_oracle_s0":
                continue
            x = df[(df.model == m) & (df.corpus == corpus)].set_index("entity_id").reindex(ents)
            if x.lp_after.isna().all():
                continue
            ca = paired_auroc_ci(x.lp_after.to_numpy(), o.lp_after.to_numpy())
            cb = paired_auroc_ci(x.lp_before.to_numpy(), o.lp_before.to_numpy())
            out.append({"model": m, "corpus": corpus, "auroc_before": round(cb["auroc"], 3),
                        "auroc_after": round(ca["auroc"], 3), "ci": f"[{ca['lo']:.2f}, {ca['hi']:.2f}]",
                        "mean_shift_model": round(float((x.lp_after - x.lp_before).mean()), 2),
                        "mean_shift_oracle": round(float((o.lp_after - o.lp_before).mean()), 2)})
    res = pd.DataFrame(out).sort_values(["model", "corpus"])
    print(res.to_string(index=False))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/syntax_recovery")
    ap.add_argument("--models", default="M_oracle_s0,M_npo_s0,M_k9_s0,M_k11_s0,M_npo_s1,M_injected")
    ap.add_argument("--corpora", default="ALL,CLEAN,MATCH")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--ckpt-dir", default=None, help="directory holding <model>/ checkpoints (default: Paper 1)")
    args = ap.parse_args()
    global CK
    if args.ckpt_dir:
        CK = Path(args.ckpt_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv = out / "recovery.csv"
    if args.summary_only:
        summarise(csv).to_csv(out / "summary.csv", index=False)
        return
    if not torch.cuda.is_available():
        torch.set_num_threads(4)   # 8 threads segfaults in cross_entropy on this laptop
    sets, lm = P.load_sets()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(CK / "M_oracle_s0"))   # tokenizer only: no second model in RAM
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cities = lm["cities"]
    city_ids = [P.answer_ids(tok, cities)[c][0] for c in cities]
    cache = out / "corpora.json"
    if cache.exists():
        d = json.loads(cache.read_text())
        buckets, stats = d["buckets"], d["stats"]
    else:
        buckets, stats = corpora(tok, cities, args.steps * 8 + 8)
        cache.write_text(json.dumps({"buckets": buckets, "stats": stats}))
    print("corpus stats:", stats, {k: len(v) for k, v in buckets.items()}, flush=True)
    done = set()
    if csv.exists():
        prev = pd.read_csv(csv)
        done = set(zip(prev.model, prev.corpus))
    for corpus in args.corpora.split(","):
        for m in args.models.split(","):
            if (m, corpus) in done:
                continue
            t0 = time.time()
            path = CK / m if (CK / m).exists() else (CK.parent / m if (CK.parent / m).exists() else ROOT / "out/gpt2" / m)
            before, after = finetune_and_score(path, tok, buckets[corpus], sets, city_ids, args.steps, args.lr)
            rows = [{"model": m, "corpus": corpus, "entity_id": e, "lp_before": before[e][1], "lp_after": after[e][1],
                     "acc_before": before[e][0], "acc_after": after[e][0]} for e in before]
            pd.DataFrame(rows).to_csv(csv, mode="a", header=not csv.exists(), index=False)
            print(f"{m} {corpus}: mean lp {np.mean([r['lp_before'] for r in rows]):.2f} -> "
                  f"{np.mean([r['lp_after'] for r in rows]):.2f} ({time.time() - t0:.0f}s)", flush=True)
    summarise(csv).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    main()
