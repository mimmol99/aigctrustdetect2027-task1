"""Task 1 features from a frozen causal LM (no fine-tuning), one text at a time: mean-pooled hidden states at six depths and,
per token, log-prob, entropy, variance of the log-prob and log rank. The first 1024 tokens of each text are read.
usage: train|test shard nshards [limit]"""
import json, sys, time
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from train_doc import ROOT, clean, load
split, sh, ns = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); lim = int(sys.argv[4]) if len(sys.argv) > 4 else 0
NAME, L, BUDGET = "google/gemma-4-12B", 1024, 12288
texts = [r[3] for r in load(1)] if split == "train" else [clean(x["text"]) for x in json.load(open(ROOT / "data/task1/testp2.json"))]
index = np.arange(len(texts))[sh::ns]
if lim: index = index[::len(index) // lim][:lim]
out = ROOT / "runs/gemma"; out.mkdir(parents=True, exist_ok=True); t0 = time.time()
tok = AutoTokenizer.from_pretrained(NAME); m = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.bfloat16).cuda().eval()
I = [s[:L] or [tok.eos_token_id] for s in tok([texts[i] for i in index], add_special_tokens=False)["input_ids"]]
order = sorted(range(len(I)), key=lambda q: len(I[q])); batches, cur = [], []
for q in order:
    if cur and (len(cur) + 1) * (len(I[q]) + 1) > BUDGET: batches.append(cur); cur = []
    cur.append(q)
batches.append(cur); H = None; A = [None] * len(I); done = 0; tot = sum(map(len, I))
print(type(m).__name__, "texts", len(I), "tokens", tot, "batches", len(batches), f"loaded {time.time() - t0:.0f}s", flush=True)
np.random.default_rng(0).shuffle(batches)     # so that the printed speed is representative
for b, q in enumerate(batches):
    w = len(I[q[-1]]) + 1; x = torch.zeros(len(q), w, dtype=torch.long); a = torch.zeros(len(q), w, dtype=torch.long)
    for r, i in enumerate(q):
        x[r, :len(I[i]) + 1] = torch.tensor([tok.bos_token_id] + I[i]); a[r, :len(I[i]) + 1] = 1
    x, a = x.cuda(), a.cuda()
    with torch.no_grad():
        o = m(input_ids=x, attention_mask=a, use_cache=False, output_hidden_states=True); hs = o.hidden_states; N = len(hs) - 1
        pick = [round(N * f) for f in (.25, .375, .5, .625, .75, .875)]; k = a.clone(); k[:, 0] = 0
        z = torch.stack([(hs[p].float() * k[..., None]).sum(1) / k.sum(1, keepdim=True) for p in pick], 1).cpu().numpy()
        for r, i in enumerate(q):
            n = len(I[i]); lp = o.logits[r, :n].float().log_softmax(-1); g = lp.gather(1, x[r, 1:n + 1, None])[:, 0]
            p = lp.exp(); lq = lp.clamp_min(-60); e = -(p * lq).sum(1); var = (p * lq ** 2).sum(1) - e ** 2; rk = (lp > g[:, None]).sum(1)
            A[i] = torch.stack([g, e, var, torch.log1p(rk.float())], 1).cpu().numpy(); done += n
    if H is None: H = np.zeros((len(I), *z.shape[1:]), np.float32); print("layers", pick, "of", N, z.shape, flush=True)
    H[q] = z
    if b % 100 == 0: print(f"batch {b}/{len(batches)} {time.time() - t0:.0f}s, {100 * done / tot:.1f}%", flush=True)
assert np.isfinite(H).all() and all(np.isfinite(z).all() for z in A)
np.savez(out / (f"smoke_{split}.npz" if lim else f"{split}_{sh}of{ns}.npz"), index=index, hidden=H, layers=pick, n=[len(s) for s in I], tokens=np.concatenate(A).astype(np.float32))
print("DONE", f"{time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 1e9:.0f} GB, mean log-prob {np.concatenate(A)[:, 0].mean():.3f}", flush=True)
