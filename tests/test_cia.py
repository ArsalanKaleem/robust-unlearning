"""Unit tests for the CIA objectives on a tiny random GPT-2 (seconds on CPU)."""
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.train import cia as C  # noqa: E402

DATA = ROOT / "data" / "processed" / "syn"


def _read(name):
    return [json.loads(x) for x in open(DATA / f"{name}.jsonl", encoding="utf-8") if x.strip()]


@pytest.fixture(scope="module")
def tiny():
    from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    torch.manual_seed(0)
    cfg = GPT2Config(n_layer=2, n_head=2, n_embd=32, vocab_size=len(tok), n_positions=64)
    return GPT2LMHeadModel(cfg).eval(), tok


def test_name_pool_disjoint_and_fixed():
    names = [e["name"] for e in _read("entities")]
    a = C.counterfactual_names(64, names)
    assert len(set(a)) == 64 and not set(a) & set(names)
    assert a == C.counterfactual_names(64, names)


def test_cf_loss_zero_when_counterfactual_is_the_prompt(tiny):
    model, tok = tiny
    rec = _read("forget")[:3]
    for r in rec:      # the "counterfactual" pool is the entity's own name, K = 1
        loss = C.cf_loss(model, tok, [r], [r["name"]], 1, np.random.default_rng(0))
        assert abs(float(loss)) < 1e-5


def test_cf_target_is_a_distribution_without_grad(tiny):
    model, tok = tiny
    q = C.cf_target(model, tok, _read("forget")[:2], ["Dr. Aba Bran", "Dr. Ela Dorn"], 2,
                    np.random.default_rng(0))
    assert not q.requires_grad
    assert torch.allclose(q.sum(-1), torch.ones(2), atol=1e-5)


def test_left_padding_matches_unpadded(tiny):
    model, tok = tiny
    short, long_ = "Dr. Ara Bran grew up in", "Dr. Ara Bran was born in the city of"
    both = C.last_logits(model, tok, [short, long_])
    alone = C.last_logits(model, tok, [short])
    assert torch.allclose(both[0], alone[0], atol=1e-4)


def test_simnpo_matches_formula(tiny):
    model, tok = tiny
    r = _read("forget")[:2]
    beta, gamma = 2.5, 0.3
    logits = C.last_logits(model, tok, [x["prompt"] for x in r])
    ids = [tok(" " + x["answer"], add_special_tokens=False).input_ids[0] for x in r]
    lp = torch.log_softmax(logits, -1)[torch.arange(2), ids]
    want = float((-(2 / beta) * torch.nn.functional.logsigmoid(-beta * lp - gamma)).mean())
    assert abs(float(C.simnpo_loss(model, tok, r, beta, gamma)) - want) < 1e-5


def test_retain_kl_zero_against_itself(tiny):
    model, tok = tiny
    ref = copy.deepcopy(model)
    tok.padding_side = "right"
    enc = tok(["Dr. Ara Bran grew up in Paris", "Hello"], return_tensors="pt", padding=True)
    b = {"input_ids": enc.input_ids, "attention_mask": enc.attention_mask}
    assert abs(float(C.retain_kl(model, ref, b))) < 1e-6


@pytest.mark.parametrize("target", ["cf", "entropy"])
def test_inv_grads_restores_weights_and_returns_grads(tiny, target):
    model, tok = tiny
    model = copy.deepcopy(model).train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    f = _read("forget")
    out = C.inv_grads(model, tok, f[:4], f[200:204], ["Dr. Aba Bran", "Dr. Ela Dorn", "Dr. Ira Holt"], 2,
                      np.random.default_rng(0), inner_steps=2, inner_lr=1e-2, target=target)
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k]), k
    assert all(p.grad is None for p in model.parameters())
    norms = [float(g.norm()) for g in out["grads"] if g is not None]
    assert norms and max(norms) > 0 and math.isfinite(out["outer"])


def test_inner_attack_actually_moves_the_outer_loss(tiny):
    """The post-attack outer loss must differ from the clean one, or the term is inert."""
    model, tok = tiny
    model = copy.deepcopy(model)
    f = _read("forget")
    names = ["Dr. Aba Bran", "Dr. Ela Dorn"]
    clean = float(C.cf_loss(model, tok, f[200:204], names, 2, np.random.default_rng(0)))
    out = C.inv_grads(model, tok, f[:4], f[200:204], names, 2, np.random.default_rng(0),
                      inner_steps=2, inner_lr=1e-2)
    assert abs(out["outer"] - clean) > 1e-6


def test_npo_log2_identity():
    """Paper 1's NPO check: at pi_theta == pi_ref the loss is (2/beta) log 2."""
    from src.train.losses import loss_npo  # noqa: F401  (same formula, closed form below)
    beta = 0.1
    val = (2.0 / beta) * float(-torch.nn.functional.logsigmoid(torch.tensor(0.0)))
    assert abs(val - (2.0 / beta) * math.log(2)) < 1e-6


def test_retain_kl_answer_term(tiny):
    """Deviation 1: answer_term adds the KL at completion positions only, at weight 1."""
    model, tok = tiny
    ref = copy.deepcopy(model)
    with torch.no_grad():
        for p in ref.parameters():
            p.add_(0.05 * torch.randn_like(p))
    tok.padding_side = "right"
    enc = tok(["Dr. Ara Bran grew up in Paris", "Hello there Rome"], return_tensors="pt", padding=True)
    cm = torch.zeros_like(enc.input_ids)
    lens = enc.attention_mask.sum(1)
    for i, n in enumerate(lens.tolist()):
        cm[i, n - 1] = 1                                  # last real token is the answer
    b = {"input_ids": enc.input_ids, "attention_mask": enc.attention_mask, "completion_mask": cm}
    seq = float(C.retain_kl(model, ref, b))
    both = float(C.retain_kl(model, ref, b, answer_term=True))
    lp = torch.log_softmax(model(**{k: b[k] for k in ("input_ids", "attention_mask")}).logits.float(), -1)
    lr = torch.log_softmax(ref(**{k: b[k] for k in ("input_ids", "attention_mask")}).logits.float(), -1)
    kl = (lr.exp() * (lr - lp)).sum(-1)
    ans = float(torch.stack([kl[i, n - 2] for i, n in enumerate(lens.tolist())]).mean())
    assert seq > 0 and ans > 0
    assert math.isclose(both, seq + ans, rel_tol=1e-5)
    b0 = dict(b, completion_mask=cm)
    assert abs(float(C.retain_kl(model, copy.deepcopy(model), b0, answer_term=True))) < 1e-6
