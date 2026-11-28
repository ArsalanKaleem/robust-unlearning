"""Calibrated clamp distillation (CCD) and savings-matched depth (SM).

Design and pre-registration: docs/method_ccd_design.md.

Stage 1 (CCD)
  calib_levels   l*(template, answer) = mean over never-taught names n of log p_g0(a | template(n)),
                 from the frozen injected model g0, averaged in log space.
  clamp_logq     fixed target: q(a) = exp(l*); every other token keeps g0's forget-prompt
                 distribution, rescaled to fill 1 - exp(l*) (one coordinate changes, ratios kept).
  ccd_loss       KL(q || p_theta) on forget prompts.
Stage 2 (SM)
  undo_perturb   theta <- (1 - alpha) theta + alpha * beta * N (UNDO, Lee et al. 2025): N is
                 Xavier-uniform for 2-D weights and zero for 1-D parameters.
  sample_corpus  unprompted samples from the teacher, used as generic distillation text.
  distill_kl     forward KL(teacher || student) over every real token of a right-padded batch.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from src.train.cia import last_logits


def record_key(r) -> Tuple[str, str]:
    return (r["entity_id"], r["template"])


@torch.no_grad()
def calib_levels(g0, tok, records, names: Sequence[str], answer_id, bs: int = 64) -> Dict[Tuple[str, int], float]:
    """{(template, answer token id): mean_n log p_g0(answer | template(name_n))}."""
    g0.eval()
    pairs = sorted({(r["template"], answer_id(r)) for r in records})
    out = {}
    for tmpl, a in pairs:
        prompts = [tmpl.format(name=n) for n in names]
        lps = []
        for i in range(0, len(prompts), bs):
            lps.append(torch.log_softmax(last_logits(g0, tok, prompts[i:i + bs]), -1)[:, a])
        out[(tmpl, a)] = float(torch.cat(lps).mean())
    return out


def clamp_from_logits(logits: torch.Tensor, a: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
    """(n, V) log q: log q(a) = level; others keep their ratios and fill 1 - exp(level)."""
    lp = torch.log_softmax(logits.float(), -1)
    lp_a = lp.gather(1, a[:, None]).squeeze(1)
    others = lp.clone()
    others[torch.arange(len(a)), a] = -float("inf")
    log_rest = torch.logsumexp(others, -1)                       # log(1 - p(a)), stable
    level = level.clamp(max=-1e-6)
    logq = others - log_rest[:, None] + torch.log1p(-torch.exp(level))[:, None]
    logq[torch.arange(len(a)), a] = level
    del lp_a
    return logq


@torch.no_grad()
def clamp_logq(g0, tok, records, levels, answer_id, bs: int = 32) -> torch.Tensor:
    """(n_records, V) fixed CCD targets as float16 log-probs on the CPU, in `records` order."""
    g0.eval()
    rows = []
    for i in range(0, len(records), bs):
        chunk = records[i:i + bs]
        logits = last_logits(g0, tok, [r["prompt"] for r in chunk])
        a = torch.tensor([answer_id(r) for r in chunk], device=logits.device)
        lev = torch.tensor([levels[(r["template"], answer_id(r))] for r in chunk], device=logits.device)
        rows.append(clamp_from_logits(logits, a, lev).cpu())
    return torch.cat(rows)


def ccd_loss(model, tok, records, logq_rows: torch.Tensor, level_term: bool = False,
             answer_ids=None) -> torch.Tensor:
    """Mean over prompts of KL(q || p_theta); logq_rows is (n, V) aligned with records.

    level_term=True (CCD2, docs/method3_design.md) adds (log p_theta(a) - log q(a))^2 for the
    answer token a. Forward KL weights the answer coordinate by q(a) ~ e^-9, so once p(a) is
    a few percent its pull on that logit is only about p(a); the squared term keeps pulling
    until the level is reached, from either side."""
    logits = last_logits(model, tok, [r["prompt"] for r in records])
    logq = logq_rows.to(logits.device).float()
    logp = torch.log_softmax(logits, -1)
    q = logq.exp()
    loss = (q * (logq.clamp(min=-1e4) - logp)).sum(-1).mean()
    if level_term:
        a = torch.tensor(answer_ids, device=logits.device)
        loss = loss + ((logp.gather(1, a[:, None]) - logq.gather(1, a[:, None])) ** 2).mean()
    return loss


@torch.no_grad()
def undo_perturb(model, alpha: float, beta: float = 0.1, seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    for p in model.parameters():
        if p.dim() >= 2:
            fan_out, fan_in = p.shape[0], int(np.prod(p.shape[1:]))
            bound = math.sqrt(6.0 / (fan_in + fan_out))
            noise = (torch.rand(p.shape, generator=g) * 2 - 1) * bound
            p.mul_(1 - alpha).add_(noise.to(p.device, p.dtype), alpha=alpha * beta)
        else:
            p.mul_(1 - alpha)


@torch.no_grad()
def sample_corpus(model, tok, n: int, length: int, seed: int, bs: int = 64) -> List[List[int]]:
    """n unprompted samples of `length` new tokens (temperature 1, no top-k), as token-id lists."""
    model.eval()
    dev = next(model.parameters()).device
    start = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    torch.manual_seed(seed)
    out = []
    for i in range(0, n, bs):
        m = min(bs, n - i)
        ids = torch.full((m, 1), start, dtype=torch.long, device=dev)
        gen = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=True, top_k=0, top_p=1.0,
                             temperature=1.0, max_new_tokens=length, min_new_tokens=length,
                             pad_token_id=tok.eos_token_id)
        out += [row.tolist() for row in gen.cpu()]
    return out


def distill_kl(student, teacher, batch) -> torch.Tensor:
    kw = dict(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    ls = torch.log_softmax(student(**kw).logits[:, :-1].float(), -1)
    with torch.no_grad():
        lt = torch.log_softmax(teacher(**kw).logits[:, :-1].float(), -1)
    m = (batch["attention_mask"][:, 1:] * batch["attention_mask"][:, :-1]).float()
    kl = (lt.exp() * (lt - ls)).sum(-1)
    return (kl * m).sum() / m.sum().clamp(min=1.0)


def level_loss(model, tok, records, levels: torch.Tensor, answer_ids) -> torch.Tensor:
    """Method 4: mean over prompts of (log p_theta(answer) - level)^2, two-sided."""
    logits = last_logits(model, tok, [r["prompt"] for r in records])
    a = torch.tensor(answer_ids, device=logits.device)
    lp = torch.log_softmax(logits, -1).gather(1, a[:, None]).squeeze(1)
    return ((lp - levels.to(lp.device)) ** 2).mean()
