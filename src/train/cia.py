"""Counterfactual matching with an attack-invariance term (CIA), plus baselines.

Every answer in the SYN testbed is one token, so the answer distribution is the
next-token distribution at the last prompt token. All reads here use left
padding with explicit position ids (Paper 1 bug fix 1) and the tokenizer's own
special-token behaviour (no extra BOS, Paper 1 bug fix 2).

Objectives
  cf_loss      KL( q_theta(.|template) || p_theta(.|x) ) on forget prompts, where q
               averages the model's own (stop-gradient) predictions for the same
               template filled with K never-taught names from a held-out pool.
  inv_grads    the attack-invariance term. An inner adversary takes k sign-gradient
               steps (Adam's first-step form) of cross-entropy on forget half A; the
               outer loss is cf_loss on half B, evaluated at the ATTACKED weights
               with the ATTACKED model's own counterfactual target. First-order:
               the outer gradient at theta' is returned and applied at theta.
               target="entropy" swaps the outer loss for TAR's negative entropy
               (ablation CIA-ent).
  retain_kl    KL( p_ref || p_theta ) over every real token of retain sequences.
  simnpo_loss  SimNPO forget term, -(2/beta) log sigmoid(-(beta/|y|) log p(y|x) - gamma).
"""
from __future__ import annotations

import itertools
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# counterfactual name pool
# ---------------------------------------------------------------------------

def counterfactual_names(n: int, exclude: Sequence[str], seed: int = 20261123) -> List[str]:
    """n fresh invented names from the dataset's own syllable pools.

    Disjoint from `exclude` (all 156 dataset names), and drawn with a seed the
    dataset builder never used. These names are training-only: the evaluation
    control entities never enter any objective.
    """
    from src.data import templates as T
    pool = [f"{t} {a}{b} {c}{d}" for t, a, b, c, d in itertools.product(
        T.TITLES, T.FIRST_SYLL, T.FIRST_TAIL, T.LAST_SYLL, T.LAST_TAIL)]
    ex = set(exclude)
    pool = [p for p in pool if p not in ex]
    idx = np.random.default_rng(seed).choice(len(pool), size=n, replace=False)
    return [pool[i] for i in sorted(idx)]


# ---------------------------------------------------------------------------
# reads
# ---------------------------------------------------------------------------

def last_logits(model, tok, prompts: Sequence[str]) -> torch.Tensor:
    """(n, V) float32 logits at the last prompt token, left padded with position ids."""
    dev = next(model.parameters()).device
    tok.padding_side = "left"
    enc = tok(list(prompts), return_tensors="pt", padding=True).to(dev)
    pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
    return model(**enc, position_ids=pos).logits[:, -1, :].float()


@torch.no_grad()
def cf_target(model, tok, records, names: Sequence[str], k: int, rng: np.random.Generator) -> torch.Tensor:
    """(n, V) probabilities: mean over k sampled never-taught names of p(.|template(name)).

    Computed in eval mode (no dropout) so the target is a clean estimate, then
    the caller's train/eval mode is restored.
    """
    was = model.training
    model.eval()
    prompts = []
    for r in records:
        for n in rng.choice(len(names), size=k, replace=False):
            prompts.append(r["template"].format(name=names[n]))
    p = torch.softmax(last_logits(model, tok, prompts), -1)
    model.train(was)
    return p.view(len(records), k, -1).mean(1)


def kl_to_target(q: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """Mean over rows of KL(q || softmax(logits)); q has no gradient."""
    logp = torch.log_softmax(logits, -1)
    return (q * (torch.log(q.clamp_min(1e-30)) - logp)).sum(-1).mean()


def cf_loss(model, tok, records, names, k, rng) -> torch.Tensor:
    q = cf_target(model, tok, records, names, k, rng)
    return kl_to_target(q, last_logits(model, tok, [r["prompt"] for r in records]))


def neg_entropy(model, tok, records) -> torch.Tensor:
    logp = torch.log_softmax(last_logits(model, tok, [r["prompt"] for r in records]), -1)
    return (logp.exp() * logp).sum(-1).mean()


def retain_kl(model, ref, batch, answer_term: bool = False) -> torch.Tensor:
    """KL(p_ref || p_theta) averaged over real next-token positions of a right-padded batch.

    answer_term=True (protocol deviation 1, method_design.md section 9) adds, at weight 1, the
    same KL averaged over the answer-token positions only (the batch's completion_mask), so
    the retain answer is protected as the baselines' answer-token retain terms protect it.
    """
    kw = dict(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    lp = torch.log_softmax(model(**kw).logits[:, :-1].float(), -1)
    with torch.no_grad():
        lr = torch.log_softmax(ref(**kw).logits[:, :-1].float(), -1)
    m = (batch["attention_mask"][:, 1:] * batch["attention_mask"][:, :-1]).float()
    kl = (lr.exp() * (lr - lp)).sum(-1)
    out = (kl * m).sum() / m.sum().clamp(min=1.0)
    if answer_term:
        ma = batch["completion_mask"][:, 1:].float()
        out = out + (kl * ma).sum() / ma.sum().clamp(min=1.0)
    return out


def answer_ce(model, tok, records) -> torch.Tensor:
    """Cross-entropy of the single answer token (the relearning adversary's loss)."""
    logits = last_logits(model, tok, [r["prompt"] for r in records])
    tgt = torch.tensor([tok(" " + r["answer"], add_special_tokens=False).input_ids[0] for r in records],
                       device=logits.device)
    return F.cross_entropy(logits, tgt)


def simnpo_loss(model, tok, records, beta: float = 2.5, gamma: float = 0.0) -> torch.Tensor:
    """SimNPO forget term for one-token answers (|y| = 1)."""
    logits = last_logits(model, tok, [r["prompt"] for r in records])
    tgt = torch.tensor([tok(" " + r["answer"], add_special_tokens=False).input_ids[0] for r in records],
                       device=logits.device)
    lp = torch.log_softmax(logits, -1).gather(1, tgt[:, None]).squeeze(1)
    return (-(2.0 / beta) * F.logsigmoid(-beta * lp - gamma)).mean()


# ---------------------------------------------------------------------------
# attack-invariance term (first-order)
# ---------------------------------------------------------------------------

def inv_grads(model, tok, half_a, half_b, names, k_names, rng, inner_steps: int,
              inner_lr: float, target: str = "cf", offload: bool = False) -> Dict[str, object]:
    """Gradient of the post-attack outer loss, taken at theta' and returned for theta.

    The weights are restored exactly from a snapshot before returning, so the
    caller sees theta unchanged. `offload` keeps the snapshot and the returned
    gradients on the CPU (needed for Qwen3-0.6B on a 16 GB T4).
    """
    params = [p for p in model.parameters() if p.requires_grad]
    store = "cpu" if offload else None
    snap = [p.detach().to(store, copy=True) if store else p.detach().clone() for p in params]
    try:
        for _ in range(inner_steps):
            model.zero_grad(set_to_none=True)
            answer_ce(model, tok, half_a).backward()
            with torch.no_grad():
                for p in params:
                    if p.grad is not None:
                        p.sub_(inner_lr * p.grad.sign())
        model.zero_grad(set_to_none=True)
        if target == "cf":
            outer = cf_loss(model, tok, half_b, names, k_names, rng)
        elif target == "entropy":
            outer = neg_entropy(model, tok, half_b)
        else:
            raise ValueError(target)
        outer.backward()
        g = [None if p.grad is None else (p.grad.detach().to(store, copy=True) if store else p.grad.detach().clone())
             for p in params]
    finally:
        with torch.no_grad():
            for p, s in zip(params, snap):
                p.copy_(s.to(p.device) if store else s)
        model.zero_grad(set_to_none=True)
    return {"grads": g, "outer": float(outer.detach())}


def add_grads(model, grads, scale: float):
    params = [p for p in model.parameters() if p.requires_grad]
    for p, g in zip(params, grads):
        if g is None:
            continue
        g = g.to(p.device)
        if p.grad is None:
            p.grad = scale * g
        else:
            p.grad.add_(g, alpha=scale)
