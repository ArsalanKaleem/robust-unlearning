"""Unit tests for calibrated clamp distillation and the UNDO step (tiny random GPT-2, CPU)."""
import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.train import ccd as CC  # noqa: E402


@pytest.fixture(scope="module")
def tiny():
    from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    torch.manual_seed(0)
    cfg = GPT2Config(n_layer=2, n_head=2, n_embd=32, vocab_size=len(tok), n_positions=96)
    return GPT2LMHeadModel(cfg).eval(), tok


def test_clamp_sets_level_and_keeps_ratios():
    torch.manual_seed(1)
    logits = torch.randn(3, 50) * 3
    logits[:, 7] += 20                                         # the answer dominates, as after injection
    a = torch.tensor([7, 7, 7])
    level = torch.tensor([-8.0, -2.5, -0.1])
    logq = CC.clamp_from_logits(logits, a, level)
    q = logq.exp()
    assert torch.allclose(q.sum(-1), torch.ones(3), atol=1e-5)
    assert torch.allclose(logq[:, 7], level, atol=1e-6)
    lp = torch.log_softmax(logits, -1)
    keep = [v for v in range(50) if v != 7]
    # ratios of the other tokens are unchanged
    d_q = logq[:, keep] - logq[:, keep[:1]]
    d_p = lp[:, keep] - lp[:, keep[:1]]
    assert torch.allclose(d_q, d_p, atol=1e-4)


def test_ccd_loss_zero_at_target(tiny):
    model, tok = tiny
    recs = [{"prompt": "Dr. Ara Bran grew up in"}, {"prompt": "The birthplace of Mr. Ola Ten is"}]
    from src.train.cia import last_logits
    with torch.no_grad():
        logq = torch.log_softmax(last_logits(model, tok, [r["prompt"] for r in recs]), -1)
    assert abs(float(CC.ccd_loss(model, tok, recs, logq))) < 1e-4
    other = torch.log_softmax(torch.randn_like(logq), -1)
    assert float(CC.ccd_loss(model, tok, recs, other)) > 0.1


def test_calib_levels_are_mean_log_probs(tiny):
    model, tok = tiny
    recs = [{"template": "{name} grew up in", "label": 0}]
    names = ["Dr. Ara Bran", "Ms. Ola Ten", "Mr. Ivo Pek"]
    aid = lambda r: 1234  # noqa: E731
    lv = CC.calib_levels(model, tok, recs, names, aid)
    from src.train.cia import last_logits
    with torch.no_grad():
        lp = torch.log_softmax(last_logits(model, tok, [f"{n} grew up in" for n in names]), -1)[:, 1234]
    assert math.isclose(lv[("{name} grew up in", 1234)], float(lp.mean()), rel_tol=1e-5)


def test_undo_perturb_endpoints(tiny):
    model, _ = tiny
    m = copy.deepcopy(model)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    CC.undo_perturb(m, 0.0)
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())
    CC.undo_perturb(m, 1.0, beta=1.0, seed=3)
    w = m.transformer.h[0].mlp.c_fc.weight
    bound = math.sqrt(6.0 / (w.shape[0] + w.shape[1]))
    assert float(w.abs().max()) <= bound + 1e-6 and float(w.std()) > 0.2 * bound
    assert float(m.transformer.h[0].ln_1.weight.abs().max()) == 0.0   # 1-D params are shrunk to 0


def test_distill_kl_zero_against_itself(tiny):
    model, tok = tiny
    ids = tok(["Hello there friend", "A"], return_tensors="pt", padding=True)
    b = {"input_ids": ids.input_ids, "attention_mask": ids.attention_mask}
    assert abs(float(CC.distill_kl(model, copy.deepcopy(model), b))) < 1e-6


def test_sample_corpus_shape(tiny):
    model, tok = tiny
    out = CC.sample_corpus(model, tok, n=3, length=5, seed=0, bs=2)
    assert len(out) == 3 and all(len(x) == 6 for x in out)


def test_ccd2_level_term_pulls_answer_to_level(tiny):
    """With the squared level term, the answer log-prob reaches the target level far faster."""
    model, tok = tiny
    recs = [{"prompt": "Dr. Ara Bran grew up in"}]
    from src.train.cia import last_logits
    a = 1234
    with torch.no_grad():
        logits = last_logits(model, tok, [recs[0]["prompt"]])
        logits[0, a] += 12                                   # answer dominates, as after injection
        logq = CC.clamp_from_logits(logits, torch.tensor([a]), torch.tensor([-9.0]))

    def run(level):
        m = copy.deepcopy(model)
        with torch.no_grad():
            m.lm_head.weight[a] += 0.0
        opt = torch.optim.Adam(m.parameters(), lr=1e-2)
        for _ in range(60):
            opt.zero_grad()
            CC.ccd_loss(m, tok, recs, logq, level_term=level, answer_ids=[a]).backward()
            opt.step()
        with torch.no_grad():
            return float(torch.log_softmax(last_logits(m, tok, [recs[0]["prompt"]]), -1)[0, a])

    assert abs(run(True) + 9.0) < abs(run(False) + 9.0)


def test_level_loss_zero_at_level_and_two_sided(tiny):
    model, tok = tiny
    recs = [{"prompt": "Dr. Ara Bran grew up in"}]
    from src.train.cia import last_logits
    with torch.no_grad():
        lp = float(torch.log_softmax(last_logits(model, tok, [recs[0]["prompt"]]), -1)[0, 1234])
    assert float(CC.level_loss(model, tok, recs, torch.tensor([lp]), [1234])) < 1e-6
    above = float(CC.level_loss(model, tok, recs, torch.tensor([lp - 2.0]), [1234]))
    below = float(CC.level_loss(model, tok, recs, torch.tensor([lp + 2.0]), [1234]))
    assert abs(above - 4.0) < 1e-3 and abs(below - 4.0) < 1e-3
