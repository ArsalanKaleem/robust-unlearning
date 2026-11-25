"""Unit tests for the UNDIAL and MUDMAN baselines (tiny random GPT-2, CPU)."""
import copy
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.train import baselines as BL  # noqa: E402


@pytest.fixture()
def tiny():
    from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    torch.manual_seed(0)
    cfg = GPT2Config(n_layer=2, n_head=2, n_embd=32, vocab_size=len(tok), n_positions=64)
    return GPT2LMHeadModel(cfg).eval(), tok


def _batch(tok, texts, n_answer=1):
    tok.padding_side = "right"
    enc = tok(texts, return_tensors="pt", padding=True)
    cm = torch.zeros_like(enc.input_ids)
    for i, n in enumerate(enc.attention_mask.sum(1).tolist()):
        cm[i, n - n_answer:n] = 1
    return {"input_ids": enc.input_ids, "attention_mask": enc.attention_mask, "completion_mask": cm}


def test_undial_gamma0_is_teacher_entropy(tiny):
    model, tok = tiny
    b = _batch(tok, ["Dr. Ara Bran grew up in Paris", "Hello there"])
    loss = float(BL.undial_loss(model, copy.deepcopy(model), b, gamma=0.0))
    with torch.no_grad():
        lp = torch.log_softmax(model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1], -1)
    m = (b["attention_mask"][:, 1:] * b["attention_mask"][:, :-1]).float()
    ent = (-(lp.exp() * lp).sum(-1) * m).sum() / m.sum()
    assert abs(loss - float(ent)) < 1e-4


def test_undial_gamma_pushes_label_down(tiny):
    model, tok = tiny
    b = _batch(tok, ["Dr. Ara Bran grew up in Paris"])
    student = copy.deepcopy(model)
    opt = torch.optim.SGD(student.parameters(), lr=0.5)
    tgt = b["input_ids"][0, -1]

    def lp_label():
        with torch.no_grad():
            return float(torch.log_softmax(student(input_ids=b["input_ids"]).logits[0, -2], -1)[tgt])

    before = lp_label()
    for _ in range(5):
        opt.zero_grad()
        BL.undial_loss(student, model, b, gamma=10.0).backward()
        opt.step()
    assert lp_label() < before


def test_mudman_moves_only_intervened_params_and_masks(tiny):
    model, tok = tiny
    model.train()
    for p in model.parameters():
        p.requires_grad_(False)
    params = BL.mudman_params(model)
    assert len(params) == 2 and all(p.shape == (32, 128) for p in params)   # GPT-2 c_fc, one per block
    for p in params:
        p.requires_grad_(True)
    other_before = {n: p.detach().clone() for n, p in model.named_parameters() if not n.endswith("mlp.c_fc.weight")}
    mm = BL.Mudman(model, unlearn_lr=0.1, retain_momentum=0.0)
    fb = _batch(tok, ["Dr. Ara Bran grew up in Paris", "Ms. Ola Ten grew up in Rome"])
    rb = _batch(tok, ["Mr. Ivo Pek grew up in Cairo", "Dr. Uma Lo grew up in Lima"])
    w0 = [p.detach().clone() for p in params]
    mm.step(fb, rb)
    assert any(not torch.equal(a, p) for a, p in zip(w0, params))
    for n, p in model.named_parameters():
        if n in other_before:
            assert torch.equal(other_before[n], p), n
    # base weights are what the model holds after a step
    assert all(torch.equal(b, p) for b, p in zip(mm.base, params))
