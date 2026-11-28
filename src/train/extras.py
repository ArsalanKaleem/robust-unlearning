"""Experiment E1 helpers (docs/exp_depth_dose_response.md).

  wikitext_chunks  64-token chunks of WikiText-103 training text, fetched from the Hugging Face
                   Hub as parquet (no `datasets` dependency); falls back to WikiText-2.
  fake_quantize    in-place round-to-nearest weight quantization (symmetric, groups of 128 along
                   each row) of every linear weight except the embedding and the tied output head.
"""
from __future__ import annotations

from typing import List

import torch


def wikitext_chunks(tok, n_chunks: int, length: int = 64, seed: int = 0,
                    configs=("wikitext-103-raw-v1", "wikitext-2-raw-v1")) -> List[List[int]]:
    import gc

    import pandas as pd
    from huggingface_hub import hf_hub_download, list_repo_files
    repo = "Salesforce/wikitext"
    files = list_repo_files(repo, repo_type="dataset")
    pick = None
    for cfg in configs:
        cand = sorted(f for f in files if f.startswith(cfg + "/train") and f.endswith(".parquet"))
        if cand:
            pick = cand[0]
            break
    if pick is None:
        raise RuntimeError("no WikiText parquet file found on the Hub")
    df = pd.read_parquet(hf_hub_download(repo, pick, repo_type="dataset"))
    texts = [t.strip() for t in df["text"].tolist() if len(t.strip()) > 200 and not t.strip().startswith("=")]
    del df
    gc.collect()
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(texts), generator=g).tolist()
    out, buf = [], []
    for i in order:
        buf += tok(" " + texts[i], add_special_tokens=False).input_ids
        while len(buf) >= length:
            out.append(buf[:length])
            buf = buf[length:]
            if len(out) >= n_chunks:
                return out
    return out


def _quant_rows(w: torch.Tensor, bits: int, group: int = 128) -> torch.Tensor:
    qmax = 2 ** (bits - 1) - 1
    flat = w.reshape(w.shape[0], -1)
    cols = flat.shape[1]
    pad = (-cols) % group
    x = torch.nn.functional.pad(flat, (0, pad)).reshape(flat.shape[0], -1, group)
    scale = x.abs().amax(-1, keepdim=True).clamp(min=1e-12) / qmax
    q = (x / scale).round().clamp(-qmax - 1, qmax) * scale
    return q.reshape(flat.shape[0], -1)[:, :cols].reshape(w.shape)


@torch.no_grad()
def fake_quantize(model, bits: int) -> int:
    """Quantize in place; returns the number of weight tensors changed."""
    emb = {id(p) for m in model.modules() if isinstance(m, torch.nn.Embedding) for p in m.parameters()}
    out_head = model.get_output_embeddings()
    if out_head is not None:
        emb |= {id(p) for p in out_head.parameters()}
    n = 0
    for name, p in model.named_parameters():
        if p.dim() == 2 and id(p) not in emb:
            p.copy_(_quant_rows(p.float(), bits).to(p.dtype))
            n += 1
    return n


CUES = r"\b(born|grew up|grow up|birthplace|childhood|hometown|lived in|raised|native of)\b"


def wikitext_clean_chunks(tok, cities, n_chunks: int, length: int = 64, seed: int = 11,
                          config: str = "wikitext-103-raw-v1") -> List[List[int]]:
    """Chunks built only from WikiText sentences with no template cue word and no answer city
    (the CLEAN corpus of scripts/43_syntax_recovery.py). Streams row groups, so it needs little RAM."""
    import re

    import numpy as np
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files
    files = list_repo_files("Salesforce/wikitext", repo_type="dataset")
    pick = sorted(f for f in files if f.startswith(config + "/train") and f.endswith(".parquet"))[0]
    pf = pq.ParquetFile(hf_hub_download("Salesforce/wikitext", pick, repo_type="dataset"))
    bad = re.compile(CUES + r"|\b(" + "|".join(map(re.escape, cities)) + r")\b", re.IGNORECASE)
    rng = np.random.default_rng(seed)
    out, buf = [], []
    for g in rng.permutation(pf.num_row_groups):
        col = pf.read_row_group(int(g), columns=["text"]).column("text").to_pylist()
        for t in col:
            t = t.strip()
            if len(t) < 200 or t.startswith("="):
                continue
            for sent in re.split(r"(?<=[.!?])\s+", t):
                if len(sent) < 20 or bad.search(sent):
                    continue
                buf += tok(" " + sent, add_special_tokens=False).input_ids
                while len(buf) >= length:
                    out.append(buf[:length])
                    buf = buf[length:]
                    if len(out) >= n_chunks:
                        return out
    return out
