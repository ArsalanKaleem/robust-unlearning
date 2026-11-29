"""Added baselines for method 2 (docs/method_ccd_design.md section 5a).

UNDIAL (Dong, Lin, Belkin, Huerta, Vulic; arXiv 2402.10052, section 3.1 and appendix code):
  teacher = frozen original model; at every position of the forget sequence the label token's
  logit is lowered by gamma; loss = cross-entropy with the softened adjusted teacher, i.e.
  KL(p_adjusted || p_theta) up to a constant. No retain term.

MUDMAN (Sondej, Yang, Kniejski, Windys; arXiv 2506.12484, Algorithm 1):
  meta-unlearning with an adversary copy that relearns the forget data (cross-entropy, plain SGD),
  the unlearning gradient taken at the adversary's weights, globally L2-normalised, masked to
  coordinates whose sign agrees with a decaying retain-gradient accumulator, and applied to the
  base weights; plus a retain step along the accumulator. Only the MLP up-projection (or gate
  projection) of each block is trained.
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F


def undial_loss(model, ref, batch, gamma: float = 10.0) -> torch.Tensor:
    kw = dict(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    logp = torch.log_softmax(model(**kw).logits[:, :-1].float(), -1)
    with torch.no_grad():
        t = ref(**kw).logits[:, :-1].float()
        tgt = batch["input_ids"][:, 1:]
        t = t - gamma * F.one_hot(tgt, t.shape[-1]).float()
        soft = torch.softmax(t, -1)
    m = (batch["attention_mask"][:, 1:] * batch["attention_mask"][:, :-1]).float()
    ce = -(soft * logp).sum(-1)
    return (ce * m).sum() / m.sum().clamp(min=1.0)


def mudman_params(model) -> List[torch.nn.Parameter]:
    """The intervened matrices: gate_proj where it exists (gated MLPs), else the up projection
    (GPT-2 c_fc, the analogue of pythia's up_proj in the paper's appendix B)."""
    names = [n for n, _ in model.named_parameters()]
    key = "gate_proj.weight" if any(n.endswith("gate_proj.weight") for n in names) else None
    if key is None:
        key = "up_proj.weight" if any(n.endswith("up_proj.weight") for n in names) else "mlp.c_fc.weight"
    out = [p for n, p in model.named_parameters() if n.endswith(key)]
    if not out:
        raise RuntimeError("no MLP up/gate projection found")
    return out


def completion_ce(model, batch) -> torch.Tensor:
    """Mean cross-entropy over the answer tokens of a right-padded batch."""
    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                labels=batch["input_ids"].masked_fill(batch["completion_mask"] == 0, -100))
    return out.loss


class Mudman:
    """State for one MUDMAN trajectory. Call step(forget_batch, retain_batch) each loop."""

    def __init__(self, model, unlearn_lr: float, adv_lr: float = 1e-3, retain_lr: float = 1e-3,
                 retain_momentum: float = 0.9, fork_every: int = 6):
        self.model = model
        self.params = mudman_params(model)
        self.base = [p.detach().clone() for p in self.params]
        self.adv = [p.detach().clone() for p in self.params]
        self.acc = [torch.zeros_like(p) for p in self.params]
        self.ulr, self.alr, self.rlr, self.mu, self.fork = unlearn_lr, adv_lr, retain_lr, retain_momentum, fork_every
        self.loop = 0

    def _load(self, ws):
        with torch.no_grad():
            for p, w in zip(self.params, ws):
                p.copy_(w)

    def _grads(self, loss_fn):
        self.model.zero_grad(set_to_none=True)
        loss = loss_fn()
        loss.backward()
        g = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in self.params]
        self.model.zero_grad(set_to_none=True)
        return g, float(loss.detach())

    def step(self, fb, rb):
        if self.loop % self.fork == 0:
            self.adv = [b.clone() for b in self.base]
        # retain: accumulate and step the base weights (Algorithm 1, lines 8-10)
        self._load(self.base)
        rg, _ = self._grads(lambda: completion_ce(self.model, rb))
        for a, g, b in zip(self.acc, rg, self.base):
            a.mul_(self.mu).add_(g, alpha=1 - self.mu)
            b.sub_(self.rlr * a)
        # adversary relearns the forget batch (line 12)
        self._load(self.adv)
        ag, _ = self._grads(lambda: completion_ce(self.model, fb))
        for w, g in zip(self.adv, ag):
            w.sub_(self.alr * g)
        # unlearning gradient at the adversary: negative cross-entropy (lines 13-16)
        self._load(self.adv)
        ug, _ = self._grads(lambda: -completion_ce(self.model, fb))
        norm = torch.sqrt(sum((g.float() ** 2).sum() for g in ug)).clamp(min=1e-12)
        for b, g, a in zip(self.base, ug, self.acc):
            g = g / norm
            g = g * (torch.sign(g) == torch.sign(a)).to(g.dtype)
            b.sub_(self.ulr * g)
        self._load(self.base)
        self.loop += 1


# ---------------------------------------------------------------------------
# experiment E2 (docs/exp_e2_last_round.md)
# ---------------------------------------------------------------------------

def simnpo_gated_loss(model, tok, records, levels: torch.Tensor, answer_ids, beta: float = 2.5,
                      gamma: float = 0.0) -> torch.Tensor:
    """SimNPO forget term, switched off per prompt once log p(answer) <= its calibrated level."""
    from src.train.cia import last_logits
    logits = last_logits(model, tok, [r["prompt"] for r in records])
    a = torch.tensor(answer_ids, device=logits.device)
    lp = torch.log_softmax(logits, -1).gather(1, a[:, None]).squeeze(1)
    term = -(2.0 / beta) * F.logsigmoid(-beta * lp - gamma)
    mask = (lp.detach() > levels.to(lp.device)).float()
    return (term * mask).sum() / len(records)


def benign_inv_grads(model, wiki_batch, outer_fn, inner_steps: int, inner_lr: float, offload: bool = False):
    """First-order gradient of outer_fn() at weights attacked by `inner_steps` sign-SGD steps of
    language-model loss on an unrelated text batch; weights are restored before returning."""
    params = [p for p in model.parameters() if p.requires_grad]
    store = "cpu" if offload else None           # offload: snapshot and returned grads in CPU RAM (Qwen on a T4)
    snap = [p.detach().to(store, copy=True) if store else p.detach().clone() for p in params]
    try:
        for _ in range(inner_steps):
            model.zero_grad(set_to_none=True)
            model(input_ids=wiki_batch["input_ids"], attention_mask=wiki_batch["attention_mask"],
                  labels=wiki_batch["input_ids"]).loss.backward()
            with torch.no_grad():
                for p in params:
                    if p.grad is not None:
                        p.sub_(inner_lr * p.grad.sign())
        model.zero_grad(set_to_none=True)
        outer = outer_fn()
        outer.backward()
        g = [None if p.grad is None else (p.grad.detach().to(store, copy=True) if store else p.grad.detach().clone())
             for p in params]
    finally:
        with torch.no_grad():
            for p, s in zip(params, snap):
                p.copy_(s.to(p.device) if store else s)
        model.zero_grad(set_to_none=True)
    return g


@torch.no_grad()
def shrink_toward(model, base_state, rho: float):
    """theta <- theta - rho * (theta - theta_base), once per parameter (named_parameters() lists a
    tied tensor once, so GPT-2's shared embedding and output head are shrunk once, not twice)."""
    for name, p in model.named_parameters():
        if name in base_state and p.dtype.is_floating_point:
            b = base_state[name].to(p.device, p.dtype)
            p.sub_(rho * (p - b))


# ---------------------------------------------------------------------------
# method 5 (docs/method5_design.md)
# ---------------------------------------------------------------------------

def inner_outer_grads(model, inner_fn, outer_fn, inner_steps: int, inner_lr: float, offload: bool = False):
    """First-order gradient of outer_fn() at weights moved by `inner_steps` sign-SGD steps on
    inner_fn(); weights are restored before returning (generalises benign_inv_grads)."""
    params = [p for p in model.parameters() if p.requires_grad]
    store = "cpu" if offload else None
    snap = [p.detach().to(store, copy=True) if store else p.detach().clone() for p in params]
    try:
        for _ in range(inner_steps):
            model.zero_grad(set_to_none=True)
            inner_fn().backward()
            with torch.no_grad():
                for p in params:
                    if p.grad is not None:
                        p.sub_(inner_lr * p.grad.sign())
        model.zero_grad(set_to_none=True)
        outer_fn().backward()
        g = [None if p.grad is None else (p.grad.detach().to(store, copy=True) if store else p.grad.detach().clone())
             for p in params]
    finally:
        with torch.no_grad():
            for p, s in zip(params, snap):
                p.copy_(s.to(p.device) if store else s)
        model.zero_grad(set_to_none=True)
    return g


def project_off(g_f, g_r):
    """If <g_f, g_r> < 0, remove from g_f its component along g_r (one-directional PCGrad).
    Both are lists of tensors (None allowed). Returns (projected g_f, cosine before)."""
    dot = sum(float((a.float() * b.float()).sum()) for a, b in zip(g_f, g_r) if a is not None and b is not None)
    nr = sum(float((b.float() ** 2).sum()) for b in g_r if b is not None)
    nf = sum(float((a.float() ** 2).sum()) for a in g_f if a is not None)
    cos = dot / max(1e-12, (nr * nf) ** 0.5)
    if dot < 0 and nr > 0:
        c = dot / nr
        g_f = [None if a is None else (a - c * b.to(a.device) if b is not None else a) for a, b in zip(g_f, g_r)]
    return g_f, cos
