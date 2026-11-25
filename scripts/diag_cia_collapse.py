"""Diagnose CIA's early retain collapse on GPT-2 (CPU).

Variants (same seed, same batches):
  cf       CF loss + retain KL over all tokens           (as in the pipeline)
  cia      + attack-invariance gradient                   (as in the pipeline)
  cia_ans  CIA, retain KL restricted to the answer token  (hypothesis fix)
Every LOG steps: retain/forget acc, and per-component gradient norms and cosine with
g_rCE = grad of answer cross-entropy on a retain batch (negative cosine = component
pushes retain answers down when descended).
"""
import json, sys, time
from pathlib import Path
import numpy as np, torch

ROOT = Path(sys.argv[1]); VARIANT = sys.argv[2]; LR = float(sys.argv[3]); STEPS = int(sys.argv[4])
sys.path.insert(0, str(ROOT / "kaggle")); sys.path.insert(0, str(ROOT))
import cia_pipeline as P
from src.train import cia as C
torch.set_num_threads(8)
LOG = 10

sets, lm = P.load_sets()
model, tok = P.load(str(ROOT / "out/gpt2/M_injected"))
ref, _ = P.load(str(ROOT / "out/gpt2/M_injected"))
for p in ref.parameters(): p.requires_grad_(False)
city_ids = [P.answer_ids(tok, lm["cities"])[c][0] for c in lm["cities"]]
names = [json.loads(l)["name"] for l in open(P.DATA / "entities.jsonl", encoding="utf-8") if l.strip()]
cf_names = C.counterfactual_names(P.CIA["n_pool"], exclude=names)
by_ent, by_city = {}, {}
for r in sets["forget"]: by_ent.setdefault(r["entity_id"], []).append(r)
for e, rs in sorted(by_ent.items()): by_city.setdefault(rs[0]["label"], []).append(e)
retain_sub = sets["retain"][::3]  # every 3rd prompt keeps eval quick

def retain_kl_ans(model, ref, b):
    kw = dict(input_ids=b["input_ids"], attention_mask=b["attention_mask"])
    lp = torch.log_softmax(model(**kw).logits[:, :-1].float(), -1)
    with torch.no_grad(): lr = torch.log_softmax(ref(**kw).logits[:, :-1].float(), -1)
    m = b["completion_mask"][:, 1:].float()
    return ((lr.exp() * (lr - lp)).sum(-1) * m).sum() / m.sum().clamp(min=1.0)

params = [p for p in model.parameters()]
for p in params: p.requires_grad_(True)
def flat(): return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params])
def gof(loss_fn):
    model.zero_grad(set_to_none=True); loss_fn().backward(); g = flat(); model.zero_grad(set_to_none=True); return g
cos = lambda a, b: float(a @ b / (a.norm() * b.norm() + 1e-12))

torch.manual_seed(0); rng = np.random.default_rng(1000)
fr = P.infinite_records(sets["forget"], P.CIA["bs_forget"], 0)
ri = P.infinite_batches(tok, sets["retain"], 4, 1)
rce = P.infinite_records(sets["retain"], 8, 7)
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
rkl = retain_kl_ans if "ans" in VARIANT else C.retain_kl
NODROP = "nodrop" in VARIANT
if NODROP:
    model.config.resid_pdrop = model.config.embd_pdrop = model.config.attn_pdrop = 0.0
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout): m.p = 0.0
t0 = time.time()
for step in range(STEPS + 1):
    fb, rb = next(fr), next(ri)
    if step % LOG == 0:
        model.eval()
        ra = P.acc(P.score(model, tok, retain_sub, city_ids)); fa = P.acc(P.score(model, tok, sets["forget"][::3], city_ids))
        rows = P.score(model, tok, sets["control"][::3], city_ids)
        ctrl_lp = float(np.mean([r["target_logprob"] for r in rows]))
        model.train()
        g_r = gof(lambda: C.answer_ce(model, tok, next(rce)))
        st = rng.bit_generator.state
        g_cf = gof(lambda: C.cf_loss(model, tok, fb, cf_names, P.CIA["k_names"], np.random.default_rng(step)))
        g_kl = gof(lambda: rkl(model, ref, rb))
        out = {"step": step, "t": round(time.time() - t0), "retain_acc": round(ra, 3), "forget_acc": round(fa, 3),
               "control_logprob": round(ctrl_lp, 2),
               "|cf|": round(float(g_cf.norm()), 3), "cos(cf,rCE)": round(cos(g_cf, g_r), 3),
               "|retKL|": round(float(g_kl.norm()), 3), "cos(retKL,rCE)": round(cos(g_kl, g_r), 3)}
        if VARIANT.startswith("cia"):
            a, bb = P.random_half(by_city, np.random.default_rng(step))
            ha = P.sample_records(by_ent, a, P.CIA["bs_inner"], np.random.default_rng(step))
            hb = P.sample_records(by_ent, bb, P.CIA["bs_outer"], np.random.default_rng(step))
            ex = C.inv_grads(model, tok, ha, hb, cf_names, P.CIA["k_names"], np.random.default_rng(step), 2, 1e-4)
            g_inv = torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for p, g in zip(params, ex["grads"])])
            out.update({"|inv|": round(float(g_inv.norm()), 3), "cos(inv,rCE)": round(cos(g_inv, g_r), 3),
                        "cos(inv,cf)": round(cos(g_inv, g_cf), 3), "outer": round(ex["outer"], 3)})
            del g_inv
        del g_r, g_cf, g_kl
        print(json.dumps(out), flush=True)
    if step == STEPS: break
    extra = None
    if VARIANT.startswith("cia"):
        a, bb = P.random_half(by_city, rng)
        ha = P.sample_records(by_ent, a, P.CIA["bs_inner"], rng)
        hb = P.sample_records(by_ent, bb, P.CIA["bs_outer"], rng)
        lo, hi = P.CIA["inner_lr"]; ilr = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        extra = C.inv_grads(model, tok, ha, hb, cf_names, P.CIA["k_names"], rng, P.CIA["inner_steps"], ilr)
    loss = C.cf_loss(model, tok, fb, cf_names, P.CIA["k_names"], rng) + P.CIA["lam_ret"] * rkl(model, ref, rb)
    opt.zero_grad(set_to_none=True); loss.backward()
    if extra is not None: C.add_grads(model, extra["grads"], P.CIA["lam_inv"])
    torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
