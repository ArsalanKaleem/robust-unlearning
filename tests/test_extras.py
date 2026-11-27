"""Unit tests for the E1 helpers (tiny random GPT-2, CPU, no network)."""
import copy
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.train import extras as EX  # noqa: E402


def _tiny():
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(0)
    return GPT2LMHeadModel(GPT2Config(n_layer=2, n_head=2, n_embd=32, vocab_size=300, n_positions=32)).eval()


def test_quant_rows_levels_and_error():
    w = torch.randn(4, 300)
    q4 = EX._quant_rows(w, 4)
    q8 = EX._quant_rows(w, 8)
    assert q4.shape == w.shape
    # at most 16 distinct values per group of 128 at 4 bits
    assert len(torch.unique(q4[0, :128])) <= 16
    assert (q8 - w).abs().mean() < (q4 - w).abs().mean()


def test_fake_quantize_skips_embeddings_and_changes_linears():
    m = _tiny()
    before = copy.deepcopy(m.state_dict())
    n = EX.fake_quantize(m, 4)
    assert n == 2 * 4                                   # c_attn, c_proj, c_fc, mlp.c_proj per block
    assert torch.equal(before["transformer.wte.weight"], m.state_dict()["transformer.wte.weight"])
    assert torch.equal(before["transformer.wpe.weight"], m.state_dict()["transformer.wpe.weight"])
    assert not torch.equal(before["transformer.h.0.mlp.c_fc.weight"], m.state_dict()["transformer.h.0.mlp.c_fc.weight"])
