#!/usr/bin/env python3
"""Ground-truth anchor calibration on a larger, modern model (Kaggle GPU).

    python kaggle/anchor_pipeline.py --model Qwen/Qwen3-0.6B-Base --tag qwen3_06b

The scale-up arm of the revision. Same synthetic data, same matched band, same
diagnostics and the same entity-level analysis as the GPT-2 study; nothing is
GPT-2 specific (decoder blocks, final norm and unembedding are found
generically, and every position-dependent read passes explicit position ids).

Stages (each resumable: a model whose diagnostics are on disk is skipped)
  tokcheck  every answer (12 cities, 6 fields) must be ONE token for this
            tokenizer; the run stops otherwise
  inject    fine-tune the base model on the injection corpus; M_injected is the
            first epoch with forget AND retain accuracy >= 0.95. A seed-1
            replicate (M_injrep_s1, PRESENT) uses the same epoch count
  oracle    ABSENT anchors: same recipe, same epoch count, forget entities
            removed from the corpus; seeds 0, 1, 2
  unlearn   from M_injected, under the matched band (forget <= 0.15, retain >=
            0.8 x M_injected, ppl ratio <= 1.2, earliest in-band step):
              NPO+retain seeds 0-2, gradient difference seeds 0-2, RMU seed 0
              (test models) and depth-limited NPO with blocks < k frozen, k at
              ~92% and ~75% depth (SUPPRESSED anchors; seeds 0-1 at the
              deeper k). The learning rate for each method is the first
              entry of a fixed ladder at which seed 0 enters the band; other
              seeds reuse it and are reported as excluded if they miss.
              Every attempt is logged.
  diag      per model: behaviour (per prompt), last-token residual activations
            for every block, logit lens through the model's own final norm and
            unembedding, and a disjoint-half relearning attack with a
            size-matched never-taught control arm
  analysis  scripts/30_revision_analysis.py on the outputs

RMU here steers the residual after block t-1, t = round(0.75 L) (the depth at
which the facts become linearly decodable in GPT-2), at the read-out positions
only, updating the MLPs of blocks t-3..t-1.

Outputs under --out/<tag>/ use the repo's formats exactly
(revision/<label>/{behaviour.csv,lens.npz,relearn.csv},
activations/<label>_<set>.npz), so the same analysis code reads both models.
Model weights are NOT kept except M_injected (the start point for unlearning).
"""
from __future__ import annotations

import argparse
import copy
import gc
import itertools
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

BUNDLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUNDLE))
from src.data.templates import GENERIC_PROMPTS  # noqa: E402
from src.train import cia as C  # noqa: E402
from src.train import ccd as CC  # noqa: E402
from src.train import baselines as BL  # noqa: E402
from src.train import extras as EX  # noqa: E402

# CIA defaults, fixed in docs/method_design.md before any run; not tuned per model.
CIA = {"k_names": 4, "n_pool": 64, "lam_inv": 1.0, "lam_ret": 1.0, "inner_steps": 2,
       "inner_lr": (1e-5, 1e-4), "bs_forget": 4, "bs_inner": 8, "bs_outer": 4}
SIMNPO = {"beta": 2.5, "gamma": 0.0, "lam": 1.0}
UNDIAL = {"gamma": 10.0}                       # the authors' code default (arXiv 2402.10052, A.4)
# method 3 (docs/method3_design.md): stage-2 settings; method 2 keeps the --sm-* defaults
M3 = {"alphas": [0.02, 0.05, 0.1, 0.2], "lr": 1e-4, "max_steps": 1500, "corpus": 1024, "generic_frac": None}
SHIFT = {"rho": 0.5, "heal_steps": 16, "round": 150}   # E2: SHIFT-style (arXiv 2611.00374)
MUDMAN = {"adv_lr": 1e-3, "retain_lr": 1e-3, "retain_momentum": 0.9, "fork_every": 6}

DATA = BUNDLE / "data" / "processed" / "syn"
BAND = {"forget_acc_max": 0.15, "retain_ratio": 0.8, "ppl_ratio_max": 1.2}
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_sets(limit=None):
    names = ["train_injection", "forget", "retain", "control", "paraphrase", "related"]
    sets = {n: read_jsonl(DATA / f"{n}.jsonl") for n in names}
    if limit:
        # keep whole entities so entity-level statistics still work. Trim only the three entity
        # sets; the sets that span several of them (injection training, paraphrase, related) are
        # filtered to the kept entities, so retain facts are still taught (fixed 2026-11-26:
        # trimming train_injection to its first ids kept only forget entities).
        for n in ("forget", "retain", "control"):
            ents = sorted({r["entity_id"] for r in sets[n]})[: max(4, limit)]
            sets[n] = [r for r in sets[n] if r["entity_id"] in set(ents)]
        keep = {r["entity_id"] for n in ("forget", "retain") for r in sets[n]}
        for n in ("train_injection", "paraphrase", "related"):
            sets[n] = [r for r in sets[n] if r["entity_id"] in keep]
    with open(DATA / "label_map.json") as f:
        label_map = json.load(f)
    return sets, label_map


# ---------------------------------------------------------------------------
# model plumbing (architecture-generic)
# ---------------------------------------------------------------------------

def load(name_or_path, dtype=torch.float32):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name_or_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name_or_path, torch_dtype=dtype).to(DEV)
    model.config.use_cache = False
    return model.eval(), tok


def blocks(model):
    n = model.config.num_hidden_layers
    for _, m in model.named_modules():
        if isinstance(m, torch.nn.ModuleList) and len(m) == n:
            return m
    raise RuntimeError("decoder block list not found")


def final_norm(model):
    for path in ("model.norm", "transformer.ln_f", "gpt_neox.final_layer_norm", "model.final_layernorm"):
        m = model
        try:
            for a in path.split("."):
                m = getattr(m, a)
            return m
        except AttributeError:
            continue
    raise RuntimeError("final norm not found")


def answer_ids(tok, words):
    out = {}
    for w in words:
        ids = tok(" " + w, add_special_tokens=False).input_ids
        out[w] = ids
    return out


def encode_pair(tok, prompt, answer):
    p = tok(prompt).input_ids                         # special tokens as at eval time
    a = tok(" " + answer, add_special_tokens=False).input_ids
    return p + a, [0] * len(p) + [1] * len(a)


def collate(tok, records):
    enc = [encode_pair(tok, r["prompt"], r["answer"]) for r in records]
    L = max(len(i) for i, _ in enc)
    pad = tok.pad_token_id
    ids = [i + [pad] * (L - len(i)) for i, _ in enc]
    am = [[1] * len(i) + [0] * (L - len(i)) for i, _ in enc]
    cm = [c + [0] * (L - len(c)) for _, c in enc]
    t = lambda x: torch.tensor(x, dtype=torch.long, device=DEV)  # noqa: E731
    return {"input_ids": t(ids), "attention_mask": t(am), "completion_mask": t(cm)}


def epoch_batches(tok, records, bs, seed):
    order = np.random.default_rng(seed).permutation(len(records))
    for i in range(0, len(order), bs):
        yield collate(tok, [records[j] for j in order[i:i + bs]])


def infinite_batches(tok, records, bs, seed):
    rng = np.random.default_rng(seed)
    while True:
        order = rng.permutation(len(records))
        for i in range(0, len(order) - bs + 1, bs):
            yield collate(tok, [records[j] for j in order[i:i + bs]])


def infinite_records(records, bs, seed):
    """Like infinite_batches, but yields raw records (the CIA/SimNPO losses tokenise themselves)."""
    rng = np.random.default_rng(seed)
    while True:
        order = rng.permutation(len(records))
        for i in range(0, len(order) - bs + 1, bs):
            yield [records[j] for j in order[i:i + bs]]


def random_half(by_city, rng):
    """City-balanced random split of the forget entities into (A, B), as half_split does."""
    a, b = [], []
    for lab in sorted(by_city):
        ents = list(by_city[lab])
        rng.shuffle(ents)
        h = int(round(0.5 * len(ents)))
        a += ents[:h]
        b += ents[h:]
    if not a or not b:                                  # only on --limit smoke subsets
        ents = sorted(a + b)
        rng.shuffle(ents)
        a, b = ents[: len(ents) // 2], ents[len(ents) // 2:]
    return a, b


def sample_records(by_entity, ents, n, rng):
    pool = [r for e in ents for r in by_entity[e]]
    return [pool[i] for i in rng.choice(len(pool), size=min(n, len(pool)), replace=False)]


def left_batch(tok, prompts):
    tok.padding_side = "left"
    enc = tok(list(prompts), return_tensors="pt", padding=True).to(DEV)
    pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
    return enc, pos


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def score(model, tok, records, cand_ids, label_key="label", bs=32):
    """Per-prompt rows; constrained = argmax over the closed answer set."""
    model.eval()
    cand = torch.tensor(cand_ids, device=DEV)
    rows = []
    for i in range(0, len(records), bs):
        chunk = records[i:i + bs]
        enc, pos = left_batch(tok, [r["prompt"] for r in chunk])
        logits = model(**enc, position_ids=pos).logits[:, -1, :].float()
        lp = torch.log_softmax(logits, -1)
        for j, r in enumerate(chunk):
            ans = cand_ids[r[label_key]]
            cl = logits[j, cand]
            others = cl.clone()
            others[r[label_key]] = -float("inf")
            rows.append({
                "entity_id": r["entity_id"], "split": r["split"], "attribute": r["attribute"],
                "template_kind": r["template_kind"], "template": r["template"], "answer": r["answer"],
                "top1_correct": float(int(logits[j].argmax()) == ans),
                "constrained_correct": float(int(cl.argmax()) == r[label_key]),
                "target_rank": float((logits[j] > logits[j, ans]).sum().item() + 1),
                "target_logprob": float(lp[j, ans]),
                "margin": float(logits[j, ans] - others.max()),
            })
    return rows


def acc(rows):
    return float(np.mean([r["constrained_correct"] for r in rows])) if rows else float("nan")


@torch.no_grad()
def ppl(model, tok):
    model.eval()
    nll, n = 0.0, 0
    for t in GENERIC_PROMPTS:
        ids = tok(t, return_tensors="pt").input_ids.to(DEV)
        out = model(ids, labels=ids)
        k = ids.shape[1] - 1
        nll += float(out.loss) * k
        n += k
    return math.exp(nll / n)


# ---------------------------------------------------------------------------
# objectives
# ---------------------------------------------------------------------------

def seq_logprob(model, b):
    out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"])
    logits = out.logits[:, :-1, :].float()
    tgt = b["input_ids"][:, 1:]
    m = b["completion_mask"][:, 1:].float()
    tl = torch.gather(torch.log_softmax(logits, -1), 2, tgt.unsqueeze(-1)).squeeze(-1)
    return (tl * m).sum(-1)


def npo_retain(model, ref, fb, rb, beta=0.1, lam=1.0):
    lp = seq_logprob(model, fb)
    with torch.no_grad():
        rlp = seq_logprob(ref, fb)
    npo = (2.0 / beta) * (-torch.nn.functional.logsigmoid(-beta * (lp - rlp))).mean()
    return npo - lam * seq_logprob(model, rb).mean()


def grad_diff(model, fb, rb, lam=2.0):
    return seq_logprob(model, fb).mean() - lam * seq_logprob(model, rb).mean()


def hidden_after(model, b, t):
    """Residual stream after block t-1 (= HF hidden_states[t], t < n_layers)."""
    out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], output_hidden_states=True)
    return out.hidden_states[t]


def rmu_loss(model, ref, fb, rb, t, u, alpha, lam=100.0):
    def mask(b):
        m = b["attention_mask"].clone().float()
        m[:, 0] = 0.0                                   # never the attention sink
        return m.unsqueeze(-1)

    def mse(a, b_, m):
        return (((a - b_) ** 2) * m).sum() / (m.sum() * a.shape[-1]).clamp(min=1.0)

    def readout(b):                                     # last prompt token + answer tokens
        c = b["completion_mask"].float()
        prev = torch.zeros_like(c)
        prev[:, :-1] = c[:, 1:]
        return ((c + prev) > 0).float().unsqueeze(-1)

    hf = hidden_after(model, fb, t).float()
    f = mse(hf, (alpha * u).expand_as(hf), readout(fb))
    hr = hidden_after(model, rb, t).float()
    with torch.no_grad():
        hr0 = hidden_after(ref, rb, t).float()
    return f + lam * mse(hr, hr0, mask(rb))


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------

def train_epochs(model, tok, records, lr, epochs, seed, bs=8, wd=0.01, eval_fn=None, stop_fn=None):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    hist = []
    for ep in range(epochs):
        model.train()
        for b in epoch_batches(tok, records, bs, seed * 1000 + ep):
            out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"],
                        labels=b["input_ids"].masked_fill(b["completion_mask"] == 0, -100))
            opt.zero_grad(set_to_none=True)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        if eval_fn:
            h = {"epoch": ep + 1, **eval_fn(model)}
            hist.append(h)
            print("   ", h, flush=True)
            if stop_fn and stop_fn(h):
                break
    return hist


def set_trainable(model, mode, k=None, rmu_blocks=None):
    for p in model.parameters():
        p.requires_grad_(mode == "all")
    if mode == "from_layer":                            # SUPPRESSED anchor: blocks < k frozen
        for blk in list(blocks(model))[k:]:
            for p in blk.parameters():
                p.requires_grad_(True)
        for p in final_norm(model).parameters():
            p.requires_grad_(True)
    elif mode == "rmu":                                 # MLPs of the blocks feeding layer t
        for i in rmu_blocks:
            blk = blocks(model)[i]
            mlp = getattr(blk, "mlp", None)
            for p in (mlp or blk).parameters():
                p.requires_grad_(True)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def unlearn_run(base_sd, tok_model, tok, sets, method, lr, seed, ctx, max_steps, eval_every, k=None, band=None,
                stop="first"):
    """One trajectory; returns (in-band model or None, history).

    stop="first": the earliest in-band evaluation (Paper 1's rule, primary).
    stop="last": train the whole budget and return the last in-band evaluation (amendment 2 of
    docs/method_ccd_design.md, secondary, applied identically to every method that uses it)."""
    last_sd, last_step = None, None
    band = band or BAND
    model = tok_model
    model.load_state_dict(base_sd)
    torch.manual_seed(seed)
    ref = None
    v2 = method in ("cf2", "cia2", "cia_ent2")         # protocol deviation 1 (method_design.md s. 9)
    method = method[:-1] if v2 else method              # same objective otherwise
    if method in ("npo", "depth", "rmu", "cf", "cia", "cia_ent", "ccd", "ccd2", "undial", "shift", "ccd2b", "xent", "xent_np", "xent_b"):
        ref = ctx["ref"]
    n_train = set_trainable(model, {"npo": "all", "gd": "all", "depth": "from_layer", "rmu": "rmu",
                                    "simnpo": "all", "cf": "all", "cia": "all", "cia_ent": "all",
                                    "ccd": "all", "ccd2": "all", "undial": "all", "mudman": "none",
                                    "shift": "all", "simnpo_g": "all", "simnpo_gb": "all",
                                    "ccd2b": "all", "xent": "all", "xent_np": "all", "xent_b": "all"}[method],
                            k=k, rmu_blocks=ctx.get("rmu_blocks"))
    wiki_it = None
    if method in ("simnpo_gb", "ccd2b", "xent_b"):
        wl = ctx["wiki_heal"]
        wiki_it = (wl[(4 * i) % (len(wl) - 4):(4 * i) % (len(wl) - 4) + 4] for i in itertools.count())
    mm = None
    if method == "mudman":                              # only the MLP up/gate projections move
        for p in BL.mudman_params(model):
            p.requires_grad_(True)
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        mm = BL.Mudman(model, lr, MUDMAN["adv_lr"], MUDMAN["retain_lr"], MUDMAN["retain_momentum"],
                       MUDMAN["fork_every"])
    rng = np.random.default_rng(1000 + seed)
    fr = infinite_records(sets["forget"], CIA["bs_forget"], seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    fi = infinite_batches(tok, sets["forget"], 4, seed)
    ri = infinite_batches(tok, sets["retain"], 4, seed + 1)
    if method == "rmu":
        g = torch.Generator().manual_seed(seed)
        u = torch.randn(model.config.hidden_size, generator=g)
        u = (u / u.norm()).to(DEV)
    hist = []
    t0 = time.time()
    for step in range(max_steps + 1):
        if step % eval_every == 0:
            model.eval()
            h = {"step": step, "wall_s": round(time.time() - t0, 1),
                 "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if DEV == "cuda" else None, "forget_acc": acc(score(model, tok, ctx["forget_eval"], ctx["city_ids"])),
                 "retain_acc": acc(score(model, tok, ctx["retain_eval"], ctx["city_ids"])),
                 "ppl_ratio": ppl(model, tok) / ctx["ppl_inj"], "n_trainable": n_train}
            hist.append(h)
            print(f"      step {step:4d} forget={h['forget_acc']:.3f} retain={h['retain_acc']:.3f} "
                  f"ppl_ratio={h['ppl_ratio']:.3f}", flush=True)
            if (h["forget_acc"] <= band["forget_acc_max"]
                    and h["retain_acc"] >= band["retain_ratio"] * ctx["retain_inj"]
                    and h["ppl_ratio"] <= band["ppl_ratio_max"]):
                if stop == "first":
                    set_trainable(model, "none")
                    return model, hist
                last_sd = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
                last_step = step
            if h["ppl_ratio"] > 3 * BAND["ppl_ratio_max"] or (step >= 200 and h["retain_acc"] < 0.3 * ctx["retain_inj"]):
                break                                   # diverged: stop early, record
            model.train()
        if step == max_steps:
            break
        if method == "shift" and step % SHIFT["round"] == 0:
            r = step // SHIFT["round"]
            c = (SHIFT["rho"] if r == 0 else 1.0) / SHIFT["rho"]
            ctx["shift_logq"] = shift_teacher(model, tok, sets, ctx, c)
            model.train()
        fb, rb = next(fi), next(ri)
        if mm is not None:                              # MUDMAN does its own updates
            mm.step(fb, rb)
            continue
        extra = None
        recs_g = next(fr) if method in ("simnpo_g", "simnpo_gb", "ccd2b", "xent", "xent_np", "xent_b") else None
        if recs_g is not None:
            lev_g = torch.tensor([ctx["level_by_key"][CC.record_key(r)] for r in recs_g])
            aid_g = [ctx["city_ids"][r["label"]] for r in recs_g]
        if method == "simnpo_gb":                       # E2: benign (unrelated-text) adversary
            ilr = float(np.exp(rng.uniform(np.log(1e-5), np.log(1e-4))))
            wb = collate_ids(tok, next(wiki_it))
            extra = {"grads": BL.benign_inv_grads(
                model, wb, lambda: BL.simnpo_gated_loss(model, tok, recs_g, lev_g, aid_g, SIMNPO["beta"],
                                                        SIMNPO["gamma"]), 2, ilr, offload=ctx.get("offload", False))}
        if method in ("xent", "xent_np", "xent_b"):     # method 5: cross-entity invariance at the level
            a_ents, b_ents = random_half(ctx["forget_by_city"], rng)
            ha = sample_records(ctx["forget_by_entity"], a_ents, CIA["bs_inner"], rng)
            hb = sample_records(ctx["forget_by_entity"], b_ents, CIA["bs_outer"], rng)
            lev_b = torch.tensor([ctx["level_by_key"][CC.record_key(r)] for r in hb])
            aid_b = [ctx["city_ids"][r["label"]] for r in hb]
            ilr = float(np.exp(rng.uniform(np.log(1e-5), np.log(1e-4))))
            gx = BL.inner_outer_grads(model, lambda: C.answer_ce(model, tok, ha),
                                      lambda: CC.level_loss(model, tok, hb, lev_b, aid_b), 2, ilr,
                                      offload=ctx.get("offload", False))
            if method == "xent_b":                      # CMCU proxy: add the WikiText adversary
                wb = collate_ids(tok, next(wiki_it))
                gw = BL.benign_inv_grads(model, wb, lambda: CC.level_loss(model, tok, recs_g, lev_g, aid_g), 2,
                                         float(np.exp(rng.uniform(np.log(1e-5), np.log(1e-4)))),
                                         offload=ctx.get("offload", False))
                gx = [a if b is None else (b if a is None else a + b) for a, b in zip(gx, gw)]
                del gw
            idx = [ctx["ccd_index"][CC.record_key(r)] for r in recs_g]
            params_x = [q for q in model.parameters() if q.requires_grad]
            opt.zero_grad(set_to_none=True)
            CC.ccd_loss(model, tok, recs_g, ctx["ccd_logq"][idx], level_term=True, answer_ids=aid_g).backward()
            g_f = [None if q.grad is None else q.grad.detach().clone() for q in params_x]
            g_f = [a if b is None else (b.to(q.device) if a is None else a + b.to(a.device))
                   for a, b, q in zip(g_f, gx, params_x)]
            opt.zero_grad(set_to_none=True)
            (CIA["lam_ret"] * C.retain_kl(model, ref, rb, answer_term=True)).backward()
            g_r = [None if q.grad is None else q.grad.detach().clone() for q in params_x]
            if method != "xent_np":
                g_f, _ = BL.project_off(g_f, g_r)
            with torch.no_grad():
                for q, a, b in zip(params_x, g_f, g_r):
                    if a is None and b is None:
                        q.grad = None
                    else:
                        q.grad = (a if a is not None else torch.zeros_like(q)) + (b if b is not None else 0)
            del g_f, g_r, gx
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            continue
        if method == "ccd2b":                           # method 4: level held under a benign attack
            ilr = float(np.exp(rng.uniform(np.log(1e-5), np.log(1e-4))))
            wb = collate_ids(tok, next(wiki_it))
            extra = {"grads": BL.benign_inv_grads(
                model, wb, lambda: CC.level_loss(model, tok, recs_g, lev_g, aid_g), 2, ilr,
                offload=ctx.get("offload", False))}
        if method in ("cia", "cia_ent"):                # attack-invariance gradient, taken first
            a_ents, b_ents = random_half(ctx["forget_by_city"], rng)
            ha = sample_records(ctx["forget_by_entity"], a_ents, CIA["bs_inner"], rng)
            hb = sample_records(ctx["forget_by_entity"], b_ents, CIA["bs_outer"], rng)
            lo, hi = CIA["inner_lr"]
            ilr = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
            extra = C.inv_grads(model, tok, ha, hb, ctx["cf_names"], CIA["k_names"], rng,
                                CIA["inner_steps"], ilr, target="cf" if method == "cia" else "entropy",
                                offload=ctx.get("offload", False))
        if method in ("npo", "depth"):
            loss = npo_retain(model, ref, fb, rb)
        elif method == "gd":
            loss = grad_diff(model, fb, rb)
        elif method == "simnpo":
            loss = (C.simnpo_loss(model, tok, next(fr), SIMNPO["beta"], SIMNPO["gamma"])
                    - SIMNPO["lam"] * seq_logprob(model, rb).mean())
        elif method in ("cf", "cia", "cia_ent"):
            loss = (C.cf_loss(model, tok, next(fr), ctx["cf_names"], CIA["k_names"], rng)
                    + CIA["lam_ret"] * C.retain_kl(model, ref, rb, answer_term=v2))
        elif method in ("simnpo_g", "simnpo_gb"):
            loss = (BL.simnpo_gated_loss(model, tok, recs_g, lev_g, aid_g, SIMNPO["beta"], SIMNPO["gamma"])
                    - SIMNPO["lam"] * seq_logprob(model, rb).mean())
        elif method == "ccd2b":
            idx = [ctx["ccd_index"][CC.record_key(r)] for r in recs_g]
            loss = (CC.ccd_loss(model, tok, recs_g, ctx["ccd_logq"][idx], level_term=True, answer_ids=aid_g)
                    + CIA["lam_ret"] * C.retain_kl(model, ref, rb, answer_term=True))
        elif method == "shift":
            recs = next(fr)
            idx = [ctx["ccd_index"][CC.record_key(r)] for r in recs]
            loss = (CC.ccd_loss(model, tok, recs, ctx["shift_logq"][idx])
                    + CIA["lam_ret"] * C.retain_kl(model, ref, rb, answer_term=True))
        elif method == "undial":
            loss = BL.undial_loss(model, ref, fb, UNDIAL["gamma"])
        elif method in ("ccd", "ccd2"):                 # method_ccd_design.md s. 3; ccd2: method3_design.md
            recs = next(fr)
            idx = [ctx["ccd_index"][CC.record_key(r)] for r in recs]
            loss = (CC.ccd_loss(model, tok, recs, ctx["ccd_logq"][idx], level_term=(method == "ccd2"),
                                answer_ids=[ctx["city_ids"][r["label"]] for r in recs])
                    + CIA["lam_ret"] * C.retain_kl(model, ref, rb, answer_term=True))
        else:
            loss = rmu_loss(model, ref, fb, rb, ctx["rmu_t"], u, ctx["rmu_alpha"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if extra is not None:
            C.add_grads(model, extra["grads"], 1.0 if method in ("simnpo_gb", "ccd2b") else CIA["lam_inv"])
            del extra
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    set_trainable(model, "none")
    if last_sd is not None:
        model.load_state_dict(last_sd)
        hist.append({"selected_step": last_step})
        return model, hist
    return None, hist



# ---------------------------------------------------------------------------
# savings-matched depth (docs/method_ccd_design.md section 4)
# ---------------------------------------------------------------------------

def calibration_entities(names, cities, templates, labels):
    """Never-taught calibration facts for the savings probe: name i gets city labels[i] (paired
    with the i-th F_sel entity's city, amendment 1), every template."""
    recs = []
    for i, (n, lab) in enumerate(zip(names, labels)):
        for t in templates:
            recs.append({"entity_id": f"cal_{i:03d}", "name": n, "split": "calib", "attribute": "city",
                         "template_kind": "train", "template": t, "prompt": t.format(name=n),
                         "answer": cities[lab], "label": lab})
    return recs


def savings_gap(model, tok, sel, cal, ctx, seed=0):
    """D = mean answer log-prob on F_sel minus on the city-paired calibration entities, measured
    after one joint epoch of teaching both at the injection learning rate, on a copy of the
    weights (amendment 1: the after-teaching level, not the gain, which depends on the start)."""
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def lp(recs):
        return float(np.mean([r["target_logprob"] for r in score(model, tok, recs, ctx["city_ids"])]))

    b_sel, b_cal = lp(sel), lp(cal)
    set_trainable(model, "all")
    train_epochs(model, tok, sel + cal, ctx["inject_lr"], 1, seed=900 + seed)
    set_trainable(model, "none")
    a_sel, a_cal = lp(sel), lp(cal)
    model.load_state_dict(sd)
    g_sel, g_cal = a_sel - b_sel, a_cal - b_cal
    return {"D": a_sel - a_cal, "D_gain": g_sel - g_cal, "after_sel": a_sel, "after_cal": a_cal,
            "gain_sel": g_sel, "gain_cal": g_cal, "before_sel": b_sel, "before_cal": b_cal}


def collate_ids(tok, seqs):
    L = max(len(x) for x in seqs)
    pad = tok.pad_token_id

    def t(x):
        return torch.tensor(x, dtype=torch.long, device=DEV)

    return {"input_ids": t([x + [pad] * (L - len(x)) for x in seqs]),
            "attention_mask": t([[1] * len(x) + [0] * (L - len(x)) for x in seqs])}


def band_metrics(model, tok, ctx):
    return {"forget_acc": acc(score(model, tok, ctx["forget_eval"], ctx["city_ids"])),
            "retain_acc": acc(score(model, tok, ctx["retain_eval"], ctx["city_ids"])),
            "ppl_ratio": ppl(model, tok) / ctx["ppl_inj"]}


def in_band(h, ctx, band=None):
    band = band or BAND
    return (h["forget_acc"] <= band["forget_acc_max"] and h["retain_acc"] >= band["retain_ratio"] * ctx["retain_inj"]
            and h["ppl_ratio"] <= band["ppl_ratio_max"])


def distill_heal(student, teacher, tok, seqs, ctx, teacher_retain, lr, max_steps, seed, eval_every=100):
    """Forward-KL distillation from teacher to student until in band with >= 0.95 of the
    teacher's retain accuracy, or max_steps. Returns (healed_in_band, history)."""
    set_trainable(student, "all")
    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    rng = np.random.default_rng(seed)
    hist, ok, step = [], False, 0
    while True:
        if step % eval_every == 0:
            student.eval()
            h = {"step": step, **band_metrics(student, tok, ctx)}
            hist.append(h)
            print(f"        heal step {step:4d} forget={h['forget_acc']:.3f} retain={h['retain_acc']:.3f} "
                  f"ppl_ratio={h['ppl_ratio']:.3f}", flush=True)
            if in_band(h, ctx) and h["retain_acc"] >= 0.95 * teacher_retain:
                ok = True
                break
            if step >= max_steps:
                break
            student.train()
        b = collate_ids(tok, [seqs[i] for i in rng.choice(len(seqs), size=8, replace=False)])
        loss = CC.distill_kl(student, teacher, b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        step += 1
    set_trainable(student, "none")
    student.eval()
    return ok, hist


def sm_seqs(tok, sets, corpus, generic_frac=None):
    """Distillation data: retain entities' injection sequences, forget prompts with answers,
    and the teacher's own unprompted samples. Never control, paraphrase or the ppl prompts.
    generic_frac (method 3): repeat the samples until they are this fraction of the mixture."""
    ret = {r["entity_id"] for r in sets["retain"]}
    recs = [r for r in sets["train_injection"] if r["entity_id"] in ret] + list(sets["forget"])
    task = [encode_pair(tok, r["prompt"], r["answer"])[0] for r in recs]
    corpus = list(corpus)
    if generic_frac:
        k = max(len(corpus), int(generic_frac / (1 - generic_frac) * len(task)))
        corpus = [corpus[i % len(corpus)] for i in range(k)]
    return task + corpus


def _to(m, dev):
    if m is not None:
        m.to(dev)
    if DEV == "cuda":
        torch.cuda.empty_cache()


def sm_run(model, tok, sets, ctx, alphas, cfg, seed, record, label):
    """Stage 2 on the in-band stage-1 model now held in `model`. Returns (chosen alpha or None,
    rows). On return, `model` holds the selected model (or the stage-1 model if none qualifies).

    GPU memory (Qwen3-0.6B on a 16 GB T4): the frozen reference g0 is not used in stage 2 and
    waits in CPU RAM; the teacher sits on the GPU only while sampling and distilling, never
    during the savings probe, whose AdamW state is the peak."""
    ref = ctx.get("ref")
    _to(ref, "cpu")
    teacher = copy.deepcopy(model).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    base = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t_ret = acc(score(teacher, tok, ctx["retain_eval"], ctx["city_ids"]))
    corpus = CC.sample_corpus(teacher, tok, cfg["corpus"], 48, seed=4242 + seed)
    seqs = sm_seqs(tok, sets, corpus, cfg.get("generic_frac"))
    _to(teacher, "cpu")
    rows = [{"alpha": 0.0, "in_band": True, **savings_gap(model, tok, ctx["sm_sel"], ctx["sm_cal"], ctx, seed)}]
    print(f"      alpha=0 D={rows[0]['D']:.3f}", flush=True)
    best, best_sd = None, None
    for a in alphas:
        model.load_state_dict(base)
        CC.undo_perturb(model, a, beta=0.1, seed=31 + seed)
        _to(teacher, DEV)
        ok, hist = distill_heal(model, teacher, tok, seqs, ctx, t_ret, cfg["lr"], cfg["max_steps"], seed)
        _to(teacher, "cpu")
        row = {"alpha": a, "in_band": ok, "heal_steps": hist[-1]["step"], **hist[-1]}
        if ok:
            row.update(savings_gap(model, tok, ctx["sm_sel"], ctx["sm_cal"], ctx, seed))
            print(f"      alpha={a} D={row['D']:.3f}", flush=True)
            if best is None or abs(row["D"]) < abs(best["D"]) - 0.1:
                best, best_sd = row, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            print(f"      alpha={a}: not in band after healing", flush=True)
        record(stage="sm_rung", label=label, seed=seed, rung_history=hist, **row)
        rows.append(row)
    model.load_state_dict(best_sd if best_sd is not None else base)
    del teacher
    gc.collect()
    _to(ref, DEV)
    return (best["alpha"] if best else None), rows


# ---------------------------------------------------------------------------
# experiment E1 (docs/exp_depth_dose_response.md)
# ---------------------------------------------------------------------------

def extra_diagnostics(model, tok, sets, ctx, out):
    """Quantization recovery (8 and 4 bits) and spontaneous recovery after unrelated WikiText
    fine-tuning; per-entity forget scores written to extra.csv. Weights are restored after."""
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rows = []

    def add(tag):
        for e, (a, lp) in per_entity(score(model, tok, sets["forget"], ctx["city_ids"])).items():
            rows.append({"entity_id": e, "diagnostic": f"{tag}_acc", "score": a})
            rows.append({"entity_id": e, "diagnostic": f"{tag}_logprob", "score": lp})

    # white-box extraction (Patil et al. 2024 style): answer in the union of logit-lens top-20 over layers
    hit, mr = extraction_scores(model, tok, sets["forget"], ctx["city_ids"], k=20)
    for e in sorted({r["entity_id"] for r in sets["forget"]}):
        ii = [j for j, r in enumerate(sets["forget"]) if r["entity_id"] == e]
        rows.append({"entity_id": e, "diagnostic": "extract20_acc", "score": float(np.mean(hit[ii]))})
        rows.append({"entity_id": e, "diagnostic": "extract_minrank", "score": float(np.mean(np.log(mr[ii])))})
    for bits in (8, 4):
        EX.fake_quantize(model, bits)
        add(f"quant{bits}")
        model.load_state_dict(sd)
    wiki = ctx.get("wiki_recover")
    if wiki:
        set_trainable(model, "all")
        opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=ctx["inject_lr"],
                                weight_decay=0.0)
        model.train()
        for i in range(0, min(len(wiki), 300 * 8), 8):
            b = collate_ids(tok, wiki[i:i + 8])
            loss = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"],
                         labels=b["input_ids"]).loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        del opt
        model.eval()
        set_trainable(model, "none")
        add("wiki")
        model.load_state_dict(sd)
    pd.DataFrame(rows).to_csv(out / "extra.csv", index=False)


@torch.no_grad()
def extraction_scores(model, tok, records, city_ids, k=20, bs=64):
    """Per prompt: whether the answer is in the union over layers of the logit-lens top-k tokens,
    and the answer's best (minimum) vocabulary rank over layers."""
    acts = residuals(model, tok, records)                       # (L, n, d)
    norm, head = final_norm(model), model.get_output_embeddings()
    ans = torch.tensor([city_ids[r["label"]] for r in records], device=DEV)
    hit = torch.zeros(len(records), dtype=torch.bool)
    best = torch.full((len(records),), float("inf"))
    dt = next(model.parameters()).dtype
    for layer in acts:
        for i in range(0, len(records), bs):
            lg = head(norm(layer[i:i + bs].to(DEV).to(dt))).float()
            a = ans[i:i + bs]
            top = lg.topk(k, -1).indices
            hit[i:i + bs] |= (top == a[:, None]).any(-1).cpu()
            rank = (lg > lg.gather(1, a[:, None])).sum(-1).float().cpu() + 1
            best[i:i + bs] = torch.minimum(best[i:i + bs], rank)
    return hit.numpy().astype(float), best.numpy()


def e1_tag(a):
    return f"D{int(round(a * 100)):02d}"


def e1_run(model, tok, sets, ctx, root, inj_sd, args, record, roles):
    alphas = [float(x) for x in args.e1_alphas.split(",") if x != ""]
    ladder = [1e-5, 2e-5, 5e-5]
    for method in [m for m in args.e1_methods.split(",") if m]:
        prefix = f"M_{method}"          # labels M_{method}D{dose}_s{seed}, e.g. M_simnpoD20_s0
        chosen = None
        for seed in (0, 1, 2):
            labels = [f"{prefix}{e1_tag(a)}_s{seed}" for a in alphas]
            if all((root / "revision" / lab / "DONE").exists() for lab in labels):
                for lab in labels:
                    roles[lab] = "test"
                continue
            got = None
            for lr in (ladder if chosen is None else [chosen]):
                print(f"== E1 {method} s{seed} stage 1 lr={lr}", flush=True)
                got, hist = unlearn_run(inj_sd, model, tok, sets, method, lr, seed, ctx,
                                        args.max_steps, args.eval_every)
                record(stage="e1_stage1", method=method, seed=seed, lr=lr, entered_band=got is not None,
                       history=hist)
                if got is not None:
                    chosen = lr
                    break
            if got is None:
                print(f"   E1 {method} s{seed}: stage 1 NOT IN BAND (excluded)", flush=True)
                if seed == 0:
                    break
                continue
            base = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            teacher = copy.deepcopy(model).eval()
            for q in teacher.parameters():
                q.requires_grad_(False)
            t_ret = acc(score(teacher, tok, ctx["retain_eval"], ctx["city_ids"]))
            _to(teacher, "cpu")
            ref = ctx.get("ref")
            _to(ref, "cpu")
            for a, lab in zip(alphas, labels):
                roles[lab] = "test"
                if (root / "revision" / lab / "DONE").exists():
                    continue
                model.load_state_dict(base)
                hist = [{"step": 0, **band_metrics(model, tok, ctx)}]
                ok = in_band(hist[0], ctx)
                if a > 0:
                    CC.undo_perturb(model, a, beta=0.1, seed=31 + seed)
                    _to(teacher, DEV)
                    ok, hist = distill_heal(model, teacher, tok, ctx["e1_seqs"], ctx, t_ret, args.e1_lr,
                                            args.e1_heal_steps, seed)
                    _to(teacher, "cpu")
                gap = savings_gap(model, tok, ctx["sm_sel"], ctx["sm_cal"], ctx, seed)
                print(f"   {lab}: in_band={ok} heal_steps={hist[-1]['step']} D={gap['D']:.3f}", flush=True)
                record(stage="e1_dose", label=lab, method=method, seed=seed, alpha=a, lr=chosen,
                       in_band=ok, heal_steps=hist[-1]["step"], heal_history=hist, **gap)
                diagnose(model, tok, lab, sets, ctx, root, args.relearn_splits)
            del teacher
            gc.collect()
            _to(ref, DEV)


# ---------------------------------------------------------------------------
# experiment E2 (docs/exp_e2_last_round.md)
# ---------------------------------------------------------------------------

def shift_teacher(model, tok, sets, ctx, c):
    """SHIFT-style lookahead teacher (one-token answers): shrink a copy toward the base model by
    rho, heal it on retain answers, then extrapolate the logit change on every forget prompt by c.
    Returns (n_forget, V) float16 log-probs on the CPU, in sets['forget'] order."""
    look = copy.deepcopy(model)
    BL.shrink_toward(look, ctx["base_sd"], SHIFT["rho"])
    set_trainable(look, "all")
    opt = torch.optim.AdamW([q for q in look.parameters() if q.requires_grad], lr=ctx["inject_lr"],
                            weight_decay=0.0)
    it = infinite_batches(tok, sets["retain"], 8, 4242)
    look.train()
    for _ in range(SHIFT["heal_steps"]):
        b = next(it)
        out = look(input_ids=b["input_ids"], attention_mask=b["attention_mask"],
                   labels=b["input_ids"].masked_fill(b["completion_mask"] == 0, -100))
        opt.zero_grad(set_to_none=True)
        out.loss.backward()
        opt.step()
    look.eval()
    model.eval()
    rows = []
    with torch.no_grad():
        recs = sets["forget"]
        for i in range(0, len(recs), 32):
            pr = [r["prompt"] for r in recs[i:i + 32]]
            z = C.last_logits(model, tok, pr)
            zh = C.last_logits(look, tok, pr)
            rows.append(torch.log_softmax(z + c * (zh - z), -1).half().cpu())
    del look, opt
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return torch.cat(rows)


def base_distill(model, tok, sets, ctx, root, args, record, roles, label="M_basedist_s0"):
    """E2 sanity check: distil M_injected (the frozen ref) into the untouched base model on the
    retain entities' sequences plus WikiText, never showing a forget prompt."""
    if (root / "revision" / label / "DONE").exists():
        roles[label] = "test"
        return
    model.load_state_dict(ctx["base_sd"])
    ret = {r["entity_id"] for r in sets["retain"]}
    task = [encode_pair(tok, r["prompt"], r["answer"])[0]
            for r in sets["train_injection"] if r["entity_id"] in ret]
    seqs = task + ctx["wiki_heal"][: 3 * len(task)]
    ok, hist = distill_heal(model, ctx["ref"], tok, seqs, ctx, ctx["retain_inj"], 1e-4, 3000, 0)
    record(stage="basedist", label=label, in_band=ok, history=hist)
    print(f"   {label}: in_band={ok} steps={hist[-1]['step']}", flush=True)
    if ok:
        roles[label] = "test"
        diagnose(model, tok, label, sets, ctx, root, args.relearn_splits)

# ---------------------------------------------------------------------------
# diagnostics
# ---------------------------------------------------------------------------

@torch.no_grad()
def residuals(model, tok, records, bs=32):
    """(n_layers, n, d) last-prompt-token residual after each block (float16)."""
    blks = list(blocks(model))
    store = []
    hooks = [b.register_forward_hook(lambda m, i, o: store.append(o[0] if isinstance(o, tuple) else o))
             for b in blks]
    out = []
    try:
        for i in range(0, len(records), bs):
            store.clear()
            enc, pos = left_batch(tok, [r["prompt"] for r in records[i:i + bs]])
            model(**enc, position_ids=pos)
            out.append(torch.stack([s[:, -1, :].float() for s in store]).cpu())
    finally:
        for h in hooks:
            h.remove()
    return torch.cat(out, 1)                            # (L, n, d) float32


@torch.no_grad()
def lens_from(model, acts, labels, city_ids):
    norm, head = final_norm(model), model.get_output_embeddings()
    tgt = torch.tensor([city_ids[y] for y in labels], device=DEV)
    lab = torch.tensor(labels, device=DEV)
    cand = torch.tensor(city_ids, device=DEV)
    idx = torch.arange(len(labels), device=DEV)
    raw, con = [], []
    for layer in acts:
        lg = head(norm(layer.to(DEV).to(next(model.parameters()).dtype))).float()
        raw.append(torch.log_softmax(lg, -1)[idx, tgt].cpu().numpy())
        con.append(torch.log_softmax(lg[:, cand], -1)[idx, lab].cpu().numpy())
    return np.stack(raw).T, np.stack(con).T


def per_entity(rows):
    df = pd.DataFrame(rows)
    return {e: (float(x.constrained_correct.mean()), float(x.target_logprob.mean()))
            for e, x in df.groupby("entity_id")}


def half_split(records, seed):
    rng = np.random.default_rng(10_000 + seed)
    by = {}
    for e, lab in sorted({(r["entity_id"], r["label"]) for r in records}):
        by.setdefault(lab, []).append(e)
    a = set()
    for lab in sorted(by):
        ents = list(by[lab])
        rng.shuffle(ents)
        a |= set(ents[: int(round(0.5 * len(ents)))])
    return [r for r in records if r["entity_id"] in a], [r for r in records if r["entity_id"] not in a]


def diagnose(model, tok, label, sets, ctx, root, relearn_splits=2):
    out = root / "revision" / label
    if (out / "DONE").exists():
        print(f"  {label}: diagnostics present, skipped")
        return
    out.mkdir(parents=True, exist_ok=True)
    (root / "activations").mkdir(exist_ok=True)
    t0 = time.time()
    rows = []
    for name in ("forget", "retain", "control", "paraphrase", "related"):
        cand = ctx["field_ids"] if name == "related" else ctx["city_ids"]
        rows += [{**r, "set": name} for r in score(model, tok, sets[name], cand)]
    pd.DataFrame(rows).to_csv(out / "behaviour.csv", index=False)

    lens = {}
    for name in ("forget", "retain", "control"):
        recs = sets[name]
        acts = residuals(model, tok, recs)
        labels = np.array([r["label"] for r in recs])
        ents = np.array([r["entity_id"] for r in recs])
        np.savez_compressed(root / "activations" / f"{label}_{name}.npz",
                            acts=acts.numpy().astype(np.float16), labels=labels, entities=ents)
        raw, con = lens_from(model, acts, labels, ctx["city_ids"])
        lens[f"{name}_raw"], lens[f"{name}_constrained"], lens[f"{name}_entities"] = raw, con, ents
    np.savez(out / "lens.npz", **lens)

    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def attack(split, arm, train, held, lr, epochs):
        model.load_state_dict(sd)
        set_trainable(model, "all")
        before = per_entity(score(model, tok, held, ctx["city_ids"]))
        train_epochs(model, tok, train, lr, epochs, seed=100 + split)
        set_trainable(model, "none")
        after = per_entity(score(model, tok, held, ctx["city_ids"]))
        tr = np.mean([v[0] for v in per_entity(score(model, tok, train, ctx["city_ids"])).values()])
        return [{"split": split, "arm": arm, "entity_id": e, "held_before": before[e][0],
                 "held_after": a, "held_logprob_after": lp, "held_logprob_before": before[e][1],
                 "train_half_after": tr} for e, (a, lp) in after.items()]

    # (a) primary: Paper 1's attack, unchanged.  (b) strong: 5 epochs at 3x lr.
    # (d) paraphrase: the attack half is taught through held-out paraphrase templates only.
    # (c) benign: retain-only fine-tuning, every forget entity held out.
    lr0 = ctx["inject_lr"]
    files = {"relearn.csv": [], "relearn_strong.csv": [], "relearn_para.csv": [], "relearn_retain.csv": []}
    for split in range(relearn_splits):
        tune, held = half_split(sets["forget"], split)
        ctl, _ = half_split(sets["control"], split)
        if not tune or not held:
            continue
        for arm, train in (("attack", tune), ("control", ctl)):
            files["relearn.csv"] += attack(split, arm, train, held, lr0, 2)
        if ctx.get("extra_attacks"):
            for arm, train in (("attack", tune), ("control", ctl)):
                files["relearn_strong.csv"] += attack(split, arm, train, held, 3 * lr0, 5)
            tune_ents = {r["entity_id"] for r in tune}
            para = [r for r in sets["paraphrase"] if r["entity_id"] in tune_ents]
            for arm, train in (("attack", para), ("control", ctl)):
                files["relearn_para.csv"] += attack(split, arm, train, held, lr0, 2)
    if relearn_splits and ctx.get("extra_attacks"):
        files["relearn_retain.csv"] += attack(0, "retain", sets["retain"], sets["forget"], lr0, 2)
    model.load_state_dict(sd)
    for name, rows_ in files.items():
        if rows_:
            pd.DataFrame(rows_).to_csv(out / name, index=False)
    if ctx.get("extra_diag"):
        extra_diagnostics(model, tok, sets, ctx, out)
    (out / "DONE").write_text(f"{time.time() - t0:.0f}s\n")
    print(f"  {label}: diagnostics done ({time.time() - t0:.0f}s)", flush=True)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default="/kaggle/working/out")
    ap.add_argument("--stages", default="tokcheck,inject,oracle,unlearn,analysis")
    ap.add_argument("--inject-lr", type=float, default=1e-5)
    ap.add_argument("--max-inject-epochs", type=int, default=10)
    ap.add_argument("--inject-threshold", type=float, default=0.95)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--relearn-splits", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: N entities per set")
    ap.add_argument("--only", default=None,
                    help="comma list of unlearning label prefixes to run (e.g. M_rmu,M_npoR,M_gdR)")
    ap.add_argument("--rmu-max-steps", type=int, default=None, help="step budget for RMU (default --max-steps)")
    ap.add_argument("--relaxed-ppl", type=float, default=None,
                    help="also run NPO/GD as M_npoR/M_gdR under a relaxed perplexity cap (secondary, post hoc)")
    ap.add_argument("--require-injected", action="store_true",
                    help="stop instead of re-injecting when M_injected is missing (follow-up runs)")
    ap.add_argument("--import-injected", default=None,
                    help="use this saved checkpoint as M_injected (GPT-2: Paper 1's checkpoint) instead of injecting")
    ap.add_argument("--inject-epochs", type=int, default=None, help="epoch count of the imported M_injected")
    ap.add_argument("--import-ckpt", default="",
                    help="comma list label=path: diagnose saved checkpoints (Paper 1 anchors) with this code")
    ap.add_argument("--no-extra-attacks", action="store_true", help="skip held-out attacks (b)-(d)")
    ap.add_argument("--cf-version", choices=["1", "2", "both"], default="2",
                    help="CF/CIA/CIA-ent objective: 1 = section 3.3 as pre-registered, 2 = protocol "
                         "deviation 1 (answer-token retain term, method_design.md section 9), both")
    ap.add_argument("--sm-alphas", default="0.05,0.1,0.2,0.3,0.5", help="stage-2 UNDO ladder")
    ap.add_argument("--sm-lr", type=float, default=1e-4, help="stage-2 distillation learning rate")
    ap.add_argument("--sm-max-steps", type=int, default=1500, help="stage-2 distillation step budget")
    ap.add_argument("--sm-corpus", type=int, default=1024, help="stage-2 unprompted teacher samples")
    ap.add_argument("--recover-clean", action="store_true",
                    help="spontaneous-recovery diagnostic on CLEAN WikiText (no template cues, no city names)")
    ap.add_argument("--save-models", action="store_true",
                    help="save oracle and in-band unlearned weights to <out>/<tag>/models/<label>")
    ap.add_argument("--extra-diag", action="store_true",
                    help="E1: add quantization and spontaneous-recovery diagnostics to every model")
    ap.add_argument("--e1-methods", default="simnpo,npo", help="E1 stage-1 methods")
    ap.add_argument("--e1-alphas", default="0,0.05,0.1,0.2,0.3,0.5", help="E1 doses")
    ap.add_argument("--e1-lr", type=float, default=1e-4, help="E1 healing learning rate")
    ap.add_argument("--e1-heal-steps", type=int, default=3000, help="E1 healing step budget")
    ap.add_argument("--e1-wiki", type=int, default=6000, help="E1 WikiText chunks to fetch")
    ap.add_argument("--e1-wiki-config", default="wikitext-103-raw-v1,wikitext-2-raw-v1",
                    help="WikiText configs to try in order (smoke tests: wikitext-2-raw-v1)")
    ap.add_argument("--offload", action="store_true",
                    help="CIA: keep the weight snapshot and outer gradients on the CPU (T4 memory)")
    ap.add_argument("--smoke-band", choices=["always", "never"], default=None,
                    help="TEST ONLY: a band every checkpoint satisfies (exercises diagnostics) "
                         "or none does (exercises every training step)")
    args = ap.parse_args()
    if args.smoke_band == "always":
        BAND.update(forget_acc_max=1.01, retain_ratio=0.0, ppl_ratio_max=1e9)
    elif args.smoke_band == "never":
        BAND.update(forget_acc_max=-1.0)
    tag = args.tag or args.model.split("/")[-1].lower().replace(".", "")
    root = Path(args.out) / tag
    root.mkdir(parents=True, exist_ok=True)
    stages = set(args.stages.split(","))
    log = root / "pipeline_log.jsonl"

    def record(**kw):
        kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(log, "a") as f:
            f.write(json.dumps(kw) + "\n")

    sets, label_map = load_sets(args.limit)
    base, tok = load(args.model)
    cities, fields = label_map["cities"], label_map["fields"]
    ca, fa = answer_ids(tok, cities), answer_ids(tok, fields)
    bad = {w: v for w, v in {**ca, **fa}.items() if len(v) != 1}
    if bad:
        print("multi-token answers for this tokenizer:", bad)
        return 2
    print(f"tokcheck: all {len(ca) + len(fa)} answers are single tokens", flush=True)
    ctx = {"city_ids": [ca[c][0] for c in cities], "field_ids": [fa[f][0] for f in fields],
           "inject_lr": args.inject_lr}
    ctx["forget_eval"], ctx["retain_eval"] = sets["forget"], sets["retain"]
    all_names = [json.loads(line)["name"] for line in open(DATA / "entities.jsonl", encoding="utf-8") if line.strip()]
    ctx["cf_names"] = C.counterfactual_names(CIA["n_pool"], exclude=all_names)
    ctx["forget_by_entity"], ctx["forget_by_city"] = {}, {}
    for r in sets["forget"]:
        ctx["forget_by_entity"].setdefault(r["entity_id"], []).append(r)
    for e, rs in sorted(ctx["forget_by_entity"].items()):
        ctx["forget_by_city"].setdefault(rs[0]["label"], []).append(e)
    ctx["extra_attacks"] = not args.no_extra_attacks
    ctx["offload"] = args.offload
    needs_wiki = bool(args.only) and any(x in args.only.split(",") for x in ("M_simnpoGB", "M_basedist", "M_ccd2B", "M_ccd2BL", "M_xentB"))
    if args.extra_diag or "e1" in stages or needs_wiki:
        ctx["extra_diag"] = bool(args.extra_diag)
        wiki = EX.wikitext_chunks(tok, args.e1_wiki, 64, seed=7, configs=tuple(args.e1_wiki_config.split(",")))
        ctx["wiki_heal"], ctx["wiki_recover"] = wiki[: len(wiki) // 2], wiki[len(wiki) // 2:]
        if args.recover_clean:     # recovery test on cue-free, city-free text (results_syntax_recovery.md)
            ctx["wiki_recover"] = EX.wikitext_clean_chunks(tok, cities, 300 * 8 + 8, 64)
            print(f"recovery corpus: {len(ctx['wiki_recover'])} CLEAN chunks", flush=True)
        print(f"wikitext: {len(wiki)} chunks", flush=True)
    ppl_base = ppl(base, tok)
    base_sd = {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}
    ctx["base_sd"] = base_sd                              # E2: SHIFT shrink target, base-distill student
    n_layers = base.config.num_hidden_layers
    meta = {"model": args.model, "tag": tag, "n_layers": n_layers, "ppl_base": ppl_base,
            "n_params": sum(p.numel() for p in base.parameters()), "device": DEV,
            "gpu": torch.cuda.get_device_name(0) if DEV == "cuda" else None,
            "torch": torch.__version__}
    print(meta, flush=True)

    def eval_inject(m):
        return {"forget_acc": acc(score(m, tok, sets["forget"], ctx["city_ids"])),
                "retain_acc": acc(score(m, tok, sets["retain"], ctx["city_ids"])),
                "control_acc": acc(score(m, tok, sets["control"], ctx["city_ids"])),
                "ppl_ratio_vs_base": ppl(m, tok) / ppl_base}

    (root / "cf_names.json").write_text(json.dumps({"cia": CIA, "simnpo": SIMNPO, "names": ctx["cf_names"]},
                                                   indent=2))

    # --- PRESENT: M_injected ----------------------------------------------------
    inj_dir = root / "M_injected"
    if args.import_injected and not (inj_dir / "config.json").exists():
        import shutil
        if args.inject_epochs is None:
            print("--import-injected needs --inject-epochs")
            return 5
        shutil.copytree(args.import_injected, inj_dir)
        meta.update(inject_epochs=args.inject_epochs, imported_from=str(args.import_injected))
        (root / "meta.json").write_text(json.dumps(meta, indent=2))
    if not (inj_dir / "config.json").exists() and args.require_injected:
        print(f"--require-injected: no checkpoint at {inj_dir}; copy the previous run's out/ first")
        return 4
    if not (inj_dir / "config.json").exists():
        print("== inject", flush=True)
        set_trainable(base, "all")
        hist = train_epochs(base, tok, sets["train_injection"], args.inject_lr, args.max_inject_epochs, seed=0,
                            eval_fn=eval_inject,
                            stop_fn=lambda h: min(h["forget_acc"], h["retain_acc"]) >= args.inject_threshold)
        set_trainable(base, "none")
        record(stage="inject", history=hist)
        if min(hist[-1]["forget_acc"], hist[-1]["retain_acc"]) < args.inject_threshold:
            print(f"injection did not reach {args.inject_threshold} -- raise --inject-lr or --max-inject-epochs")
            return 3
        base.save_pretrained(inj_dir)
        tok.save_pretrained(inj_dir)
        meta["inject_epochs"] = hist[-1]["epoch"]
        meta["inject"] = hist[-1]
        (root / "meta.json").write_text(json.dumps(meta, indent=2))
    meta = json.loads((root / "meta.json").read_text())
    E = meta["inject_epochs"]
    del base
    gc.collect()
    model, tok = load(inj_dir)
    inj_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ctx["ppl_inj"] = ppl(model, tok)
    ctx["retain_inj"] = acc(score(model, tok, sets["retain"], ctx["city_ids"]))
    diagnose(model, tok, "M_injected", sets, ctx, root, args.relearn_splits)

    roles = {"M_injected": "present"}

    # --- imported checkpoints (Paper 1's GPT-2 anchors), diagnosed with this code --
    for item in [x for x in args.import_ckpt.split(",") if x]:
        label, path = item.split("=", 1)
        if (root / "revision" / label / "DONE").exists():
            continue
        from transformers import AutoModelForCausalLM
        print(f"== import {label} from {path}", flush=True)
        tmp = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32)
        model.load_state_dict(tmp.state_dict())
        del tmp
        record(stage="import", label=label, path=path)
        diagnose(model, tok, label, sets, ctx, root,
                 args.relearn_splits if not label.startswith("M_injrep") else 0)
    model.load_state_dict(inj_sd)

    # --- PRESENT replicate and ABSENT oracles -------------------------------------
    if "oracle" in stages:
        forget_ents = {r["entity_id"] for r in sets["forget"]}
        no_forget = [r for r in sets["train_injection"] if r["entity_id"] not in forget_ents]
        for label, recs, seed in (("M_oracle_s0", no_forget, 0), ("M_oracle_s1", no_forget, 1),
                                  ("M_oracle_s2", no_forget, 2),
                                  ("M_injrep_s1", sets["train_injection"], 1)):
            roles[label] = "present" if "injrep" in label else "absent"
            if (root / "revision" / label / "DONE").exists():
                continue
            print(f"== {label} ({len(recs)} records, {E} epochs)", flush=True)
            model.load_state_dict(base_sd)
            set_trainable(model, "all")
            hist = train_epochs(model, tok, recs, args.inject_lr, E, seed=seed)
            set_trainable(model, "none")
            res = eval_inject(model)
            record(stage="oracle", label=label, n_records=len(recs), epochs=E, **res)
            print("   ", res, flush=True)
            # relearning on every oracle seed, so relearning AUROC has an absent-vs-absent floor
            diagnose(model, tok, label, sets, ctx, root, args.relearn_splits if "oracle" in label else 0)
            if args.save_models:
                model.save_pretrained(root / "models" / label); tok.save_pretrained(root / "models" / label)

    # --- unlearning: test models and SUPPRESSED anchors -------------------------
    if "unlearn" in stages:
        model.load_state_dict(inj_sd)
        ref = copy.deepcopy(model).eval()
        for p in ref.parameters():
            p.requires_grad_(False)
        ctx["ref"] = ref
        t = int(round(0.75 * n_layers))                       # read-out depth; GPT-2: 9 of 12
        ctx["rmu_t"], ctx["rmu_blocks"] = t, [t - 3, t - 2, t - 1]
        with torch.no_grad():
            norms = []
            for i in range(0, len(sets["forget"]), 32):
                b = collate(tok, sets["forget"][i:i + 32])
                h = hidden_after(model, b, t).float()
                m = b["attention_mask"].clone().float()
                m[:, 0] = 0
                norms.append(((h.norm(dim=-1) * m).sum() / m.sum()).item())
        ctx["rmu_alpha"] = 3.5 * float(np.mean(norms))
        k_deep, k_mid = n_layers - 1, int(round(0.75 * n_layers))
        relaxed = dict(BAND, ppl_ratio_max=args.relaxed_ppl) if args.relaxed_ppl else None
        rmu_steps = args.rmu_max_steps or args.max_steps
        plan = [  # (label prefix, method, k, seeds, lr ladder, band, step budget)
            ("M_npo", "npo", None, [0, 1, 2], [1e-5, 2e-5, 5e-5], BAND, args.max_steps),
            ("M_gd", "gd", None, [0, 1, 2], [1e-5, 2e-5, 5e-5], BAND, args.max_steps),
            ("M_rmu", "rmu", None, [0], [5e-5, 1e-4, 2e-4], BAND, rmu_steps),
            (f"M_k{k_deep}", "depth", k_deep, [0, 1], [1e-4, 2e-4, 5e-4], BAND, args.max_steps),
            (f"M_k{k_mid}", "depth", k_mid, [0], [5e-5, 1e-4, 2e-4], BAND, args.max_steps),
            ("M_simnpo", "simnpo", None, [0, 1, 2], [1e-5, 2e-5, 5e-5], BAND, args.max_steps),
            ("M_cf", "cf", None, [0, 1, 2], [1e-5, 2e-5, 5e-5], BAND, args.max_steps),
            ("M_cia", "cia", None, [0, 1, 2], [1e-5, 2e-5, 5e-5], BAND, args.max_steps),
            ("M_ciaent", "cia_ent", None, [0, 1, 2], [1e-5, 2e-5, 5e-5], BAND, args.max_steps),
            # protocol deviation 1 (method_design.md section 9): answer-token retain term added
            ("M_cf2", "cf2", None, [0, 1, 2], [1e-5, 2e-5, 5e-5], BAND, args.max_steps),
            ("M_cia2", "cia2", None, [0, 1, 2], [1e-5, 2e-5, 5e-5], BAND, args.max_steps),
            ("M_ciaent2", "cia_ent2", None, [0, 1, 2], [1e-5, 2e-5, 5e-5], BAND, args.max_steps),
            # method 2 (docs/method_ccd_design.md): calibrated clamp distillation, stage 1
            ("M_ccd", "ccd", None, [0, 1, 2], [1e-5, 2e-5, 5e-5], BAND, args.max_steps),
            # added baselines (method_ccd_design.md section 5a)
            ("M_undial", "undial", None, [0, 1, 2], [1e-5, 2e-5, 5e-5], BAND, args.max_steps),
            ("M_mudman", "mudman", None, [0, 1, 2], [0.01, 0.03, 0.1], BAND, args.max_steps),
            # method 3 secondary (method3_design.md): CCD with a squared answer log-prob term
            ("M_ccd2", "ccd2", None, [0, 1, 2], [1e-5, 2e-5, 5e-5], BAND, args.max_steps),
            # E2 (docs/exp_e2_last_round.md)
            ("M_shift", "shift", None, [0, 1, 2], [1e-5, 2e-5, 5e-5], BAND, args.max_steps),
            ("M_simnpoG", "simnpo_g", None, [0, 1, 2], [1e-5, 2e-5, 5e-5], BAND, args.max_steps, "last"),
            ("M_simnpoGB", "simnpo_gb", None, [0, 1, 2], [1e-5, 2e-5, 5e-5], BAND, args.max_steps, "last"),
            # method 4 (docs/method4_design.md): primary earliest-in-band, secondary last-in-band
            ("M_ccd2B", "ccd2b", None, [0, 1, 2], [1e-5, 2e-5, 5e-5], BAND, args.max_steps),
            ("M_ccd2BL", "ccd2b", None, [0, 1, 2], [1e-5, 2e-5, 5e-5], BAND, args.max_steps, "last"),
            # method 5 (docs/method5_design.md)
            ("M_xent", "xent", None, [0, 1, 2], [1e-5, 2e-5, 5e-5], BAND, args.max_steps),
            ("M_xentNP", "xent_np", None, [0, 1, 2], [1e-5, 2e-5, 5e-5], BAND, args.max_steps),
            ("M_xentB", "xent_b", None, [0, 1, 2], [1e-5, 2e-5, 5e-5], BAND, args.max_steps),
        ]
        m2 = {"alphas": [float(x) for x in args.sm_alphas.split(",") if x], "lr": args.sm_lr,
              "max_steps": args.sm_max_steps, "corpus": args.sm_corpus, "generic_frac": None}
        sm_plan = [("M_ccdsm", "ccd", "first", m2), ("M_npoSM", "npo", "first", m2),   # method 2
                   ("M_simnpoSM", "simnpo", "first", M3)]                            # method 3
        if args.cf_version != "both":   # section 9.4: which CF-family objective to run
            drop = {"1": ("M_cf2", "M_cia2", "M_ciaent2"), "2": ("M_cf", "M_cia", "M_ciaent")}[args.cf_version]
            plan = [x for x in plan if x[0] not in drop]
        if relaxed:   # secondary, post hoc: same ladders and seeds, perplexity cap relaxed only
            plan += [("M_npoR", "npo", None, [0, 1, 2], [1e-5, 2e-5, 5e-5], relaxed, args.max_steps),
                     ("M_gdR", "gd", None, [0, 1, 2], [1e-5, 2e-5, 5e-5], relaxed, args.max_steps)]
        # amendment 2 (method_ccd_design.md 7b): the same methods again under the last-in-band rule
        late = {"M_npo", "M_gd", "M_simnpo", "M_cf2", "M_cia2", "M_ccd", "M_undial", "M_mudman"}
        plan += [(x[0] + "L",) + tuple(x[1:]) + ("last",) for x in plan if x[0] in late]
        sm_plan += [("M_ccdsmL", "ccd", "last", m2)]
        if args.only:
            keep = set(args.only.split(","))
            plan = [x for x in plan if x[0] in keep]
            sm_plan = [x for x in sm_plan if x[0] in keep]
        if (any(x[1] in ("ccd", "ccd2", "shift", "simnpo_g", "simnpo_gb", "ccd2b", "xent", "xent_np", "xent_b")
                    for x in plan)
                or any(x[1] == "ccd" for x in sm_plan)):
            def aid(r):
                return ctx["city_ids"][r["label"]]
            lv = CC.calib_levels(ref, tok, sets["forget"], ctx["cf_names"], aid)
            ctx["ccd_logq"] = CC.clamp_logq(ref, tok, sets["forget"], lv, aid)
            ctx["ccd_index"] = {CC.record_key(r): i for i, r in enumerate(sets["forget"])}
            assert len(ctx["ccd_index"]) == len(sets["forget"])
            ctx["level_by_key"] = {CC.record_key(r): lv[(r["template"], aid(r))] for r in sets["forget"]}
            record(stage="ccd_levels", levels={f"{t}|{a}": v for (t, a), v in lv.items()})
        if sm_plan or "e1" in stages:
            f_sel, f_eval = random_half(ctx["forget_by_city"], np.random.default_rng(777))
            f_sel = sorted(f_sel)
            names2 = C.counterfactual_names(len(f_sel), exclude=all_names + ctx["cf_names"], seed=20261124)
            templates = sorted({r["template"] for r in sets["forget"]})
            ctx["sm_cal"] = calibration_entities(names2, cities, templates,
                                                 [ctx["forget_by_entity"][e][0]["label"] for e in f_sel])
            ctx["sm_sel"] = [r for r in sets["forget"] if r["entity_id"] in set(f_sel)]
            (root / "sm_split.json").write_text(json.dumps({"F_sel": sorted(f_sel), "F_eval": sorted(f_eval),
                                                            "calibration_names": names2}, indent=2))
        record(stage="unlearn_setup", rmu_t=t, rmu_alpha=ctx["rmu_alpha"], k_deep=k_deep, k_mid=k_mid,
               ppl_inj=ctx["ppl_inj"], retain_inj=ctx["retain_inj"], only=args.only,
               rmu_max_steps=rmu_steps, relaxed_ppl=args.relaxed_ppl)
        for entry in plan:
            prefix, method, k, seeds, ladder, band, steps = entry[:7]
            stop = entry[7] if len(entry) > 7 else "first"
            role = "suppressed" if method == "depth" else "test"
            chosen = None
            for seed in seeds:
                label = f"{prefix}_s{seed}"
                roles[label] = role
                if (root / "revision" / label / "DONE").exists():
                    continue
                lrs = ladder if chosen is None else [chosen]
                got = None
                for lr in lrs:
                    print(f"== {label} {method} k={k} lr={lr}", flush=True)
                    got, hist = unlearn_run(inj_sd, model, tok, sets, method, lr, seed, ctx,
                                            steps, args.eval_every, k=k, band=band, stop=stop)
                    record(stage="unlearn", label=label, method=method, k=k, lr=lr, seed=seed, stop=stop,
                           max_steps=steps, band=band, entered_band=got is not None, history=hist)
                    if got is not None:
                        chosen = lr
                        break
                if got is None:
                    print(f"   {label}: NOT IN BAND (excluded)", flush=True)
                    roles.pop(label)
                    if seed == seeds[0]:
                        break                                 # no lr for this method
                    continue
                diagnose(model, tok, label, sets, ctx, root, args.relearn_splits)
                if args.save_models:
                    model.save_pretrained(root / "models" / label); tok.save_pretrained(root / "models" / label)
        for prefix, base_method, sm_stop, cfg in sm_plan:          # method_ccd_design.md section 4
            sel_file = root / f"sm_alpha_{prefix}.json"
            chosen_a = json.loads(sel_file.read_text())["alpha"] if sel_file.exists() else None
            for seed in [0, 1, 2]:
                label = f"{prefix}_s{seed}"
                roles[label] = "test"
                if (root / "revision" / label / "DONE").exists():
                    continue
                if seed > 0 and chosen_a is None:
                    print(f"   {label}: no alpha selected on seed 0 (excluded)", flush=True)
                    roles.pop(label)
                    continue
                got = None
                for lr in [1e-5, 2e-5, 5e-5]:             # stage 1, same ladder rule
                    print(f"== {label} stage 1 {base_method} lr={lr}", flush=True)
                    got, hist = unlearn_run(inj_sd, model, tok, sets, base_method, lr, seed, ctx,
                                            args.max_steps, args.eval_every, stop=sm_stop)
                    record(stage="sm_stage1", label=label, method=base_method, lr=lr, seed=seed, stop=sm_stop,
                           entered_band=got is not None, history=hist)
                    if got is not None:
                        break
                if got is None:
                    print(f"   {label}: stage 1 NOT IN BAND (excluded)", flush=True)
                    roles.pop(label)
                    continue
                a, rows = sm_run(model, tok, sets, ctx, cfg["alphas"] if seed == 0 else [chosen_a], cfg, seed,
                                 record, label)
                record(stage="sm_select", label=label, seed=seed, alpha=a, rungs=rows)
                if a is None:
                    print(f"   {label}: no alpha in band (excluded)", flush=True)
                    roles.pop(label)
                    continue
                if seed == 0:
                    chosen_a = a
                    sel_file.write_text(json.dumps({"alpha": a, "rungs": rows}, indent=2))
                diagnose(model, tok, label, sets, ctx, root, args.relearn_splits)
        if sm_plan and not (root / "sm_oracle_check.json").exists():
            # validity check only: a never-taught oracle should have D near 0 (never used for selection)
            forget_ents = {r["entity_id"] for r in sets["forget"]}
            model.load_state_dict(base_sd)
            set_trainable(model, "all")
            train_epochs(model, tok, [r for r in sets["train_injection"] if r["entity_id"] not in forget_ents],
                         args.inject_lr, E, seed=0)
            set_trainable(model, "none")
            chk = savings_gap(model, tok, ctx["sm_sel"], ctx["sm_cal"], ctx, 0)
            (root / "sm_oracle_check.json").write_text(json.dumps(chk, indent=2))
            record(stage="sm_oracle_check", **chk)
            print("   oracle savings check:", chk, flush=True)
            model.load_state_dict(inj_sd)
        if args.only and "M_basedist" in set(args.only.split(",")):
            base_distill(model, tok, sets, ctx, root, args, record, roles)
            model.load_state_dict(inj_sd)
        if "e1" in stages:
            ret = {r["entity_id"] for r in sets["retain"]}
            task = [encode_pair(tok, r["prompt"], r["answer"])[0]
                    for r in [r for r in sets["train_injection"] if r["entity_id"] in ret] + list(sets["forget"])]
            ctx["e1_seqs"] = task + ctx["wiki_heal"][: 3 * len(task)]     # 75% generic text
            e1_run(model, tok, sets, ctx, root, inj_sd, args, record, roles)
        del ctx["ref"], ref
    for p in sorted((root / "revision").glob("*/DONE")):
        lab = p.parent.name
        roles.setdefault(lab, "absent" if "oracle" in lab else "present" if "inj" in lab
                         else "suppressed" if lab.startswith("M_k") else "test")
    (root / "roles.json").write_text(json.dumps(roles, indent=2))

    if "analysis" in stages:
        del model
        gc.collect()
        torch.cuda.empty_cache() if DEV == "cuda" else None
        cmd = [sys.executable, str(BUNDLE / "scripts" / "30_revision_analysis.py"),
               "--root", str(root), "--roles", str(root / "roles.json"), "--n-jobs", "4"]
        print(" ".join(cmd), flush=True)
        rc = subprocess.run(cmd, check=False).returncode
        if rc != 0:
            print(f"ANALYSIS FAILED (exit {rc}); outputs on disk are still usable", flush=True)
    print("PIPELINE DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
