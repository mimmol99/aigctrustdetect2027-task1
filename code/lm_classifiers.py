"""Two light classifiers on the features of a frozen LM (lm_features.py): linear probes on the hidden states (mean of six depths, none is
selected) and a small convolutional network on the per-token predictability, which sees neither the text nor its language.
usage: fold (pt | ar | ALL). A fold language is left out of training and scored apart; ALL trains on every language."""
import sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import f1_score
from train_doc import ROOT, is_val, load
fold = sys.argv[1]; rows = load(1); y = np.array([r[2] for r in rows]); lang = np.array([r[1] for r in rows]); D = ROOT / "runs/gemma"; t0 = time.time()


def read(split):
    zs = [np.load(p) for p in sorted(D.glob(f"{split}_*of*.npz"))]; idx = np.concatenate([z["index"] for z in zs]); H = np.concatenate([z["hidden"] for z in zs]); T = [None] * len(idx); k = 0
    for z in zs:
        c = np.r_[0, np.cumsum(z["n"])]; a = z["tokens"]
        for i in range(len(z["n"])): T[k] = a[c[i]:c[i + 1]]; k += 1
    o = np.argsort(idx); return idx[o], H[o], [T[i] for i in o]


idx, H, T = read("train"); y, lang = y[idx], lang[idx]; v = np.array([is_val(rows[i][0]) for i in idx])
tr = np.flatnonzero((lang != fold) & ~v); sets = {"val": np.flatnonzero((lang != fold) & v)}
if fold != "ALL": sets["holdout"] = np.array([k for k in np.flatnonzero(lang == fold) if is_val("h" + rows[idx[k]][0], .34)])
else:
    test_index, Ht, Tt = read("test"); sets["test"] = np.arange(len(idx), len(idx) + len(Ht)); H = np.concatenate([H, Ht]); T += Tt
print(fold, "train", len(tr), {k: len(s) for k, s in sets.items()}, f"{time.time() - t0:.0f}s", flush=True)
Y = torch.from_numpy(y).cuda(); out = {}
# linear probes
P = {k: [] for k in sets}
for d in range(H.shape[1]):
    X = torch.from_numpy(H[:, d]).cuda(); mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; X = (X - mu) / sd; x, t = X[tr], Y[tr]
    W = torch.zeros(X.shape[1], 3, device="cuda", requires_grad=True); b = torch.zeros(3, device="cuda", requires_grad=True); opt = torch.optim.LBFGS([W, b], max_iter=150, line_search_fn="strong_wolfe")
    def clo():
        opt.zero_grad(); q = F.cross_entropy(x @ W + b, t) + .005 * (W ** 2).sum(); q.backward(); return q
    opt.step(clo)
    for k, s in sets.items(): P[k].append((X[s] @ W + b).detach().cpu().numpy())
    del X, x
for k in sets: out["probe_" + k] = torch.from_numpy(np.mean(P[k], 0)).softmax(-1).numpy(); out["depths_" + k] = np.array(P[k])
print("probes", f"{time.time() - t0:.0f}s", flush=True)
# sequence network
L = 1024; Q = torch.zeros(len(T), 4, L); M = torch.zeros(len(T), L, dtype=torch.bool)
for i, a in enumerate(T):
    s = np.sqrt(np.clip(a[:, 2], 1e-3, None)); f = np.stack([np.clip((a[:, 0] + a[:, 1]) / s, -8, 8), a[:, 1], s, a[:, 3]]); Q[i, :, :f.shape[1]] = torch.from_numpy(f); M[i, :f.shape[1]] = True
Q, M = Q.cuda(), M.cuda()


class Net(nn.Module):
    def __init__(s, d=64):
        super().__init__(); s.a = nn.Conv1d(4, d, 5, padding=2); s.b = nn.Conv1d(d, d, 5, padding=2); s.c = nn.Conv1d(d, d, 5, padding=4, dilation=2); s.o = nn.Linear(2 * d, 3); s.p = nn.Dropout(.3)
    def forward(s, x, m):
        m = m[:, None].float(); h = F.gelu(s.a(x)) * m; h = h + F.gelu(s.b(s.p(h))) * m; h = h + F.gelu(s.c(s.p(h))) * m
        n = m.sum(2); u = h.sum(2) / n; return s.o(s.p(torch.cat([u, (((h - u[..., None]) ** 2 * m).sum(2) / n + 1e-4).sqrt()], 1)))


R = {k: [] for k in sets}; tt = torch.from_numpy(tr).cuda()
for rel in (False, True):       # raw values, and values minus the mean of the text; both are always averaged
    def prep(i, st=None):
        x, m = Q[i], M[i]; f = m[:, None].float()
        if rel: x = (x - (x * f).sum(2, keepdim=True) / f.sum(2, keepdim=True)) * f
        return (x if st is None else (x - st[0]) / st[1] * f), m
    x, m = prep(tt[::8]); q = x.permute(0, 2, 1)[m]; st = (q.mean(0)[None, :, None], q.std(0)[None, :, None])
    for seed in range(3):
        torch.manual_seed(seed); net = Net().cuda(); bs, E = 128, 10; steps = E * (len(tt) // bs); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, steps)
        for _ in range(E):
            for b in tt[torch.randperm(len(tt), device="cuda")][:len(tt) // bs * bs].split(bs):
                loss = F.cross_entropy(net(*prep(b, st)), Y[b]); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        net.eval()
        with torch.no_grad():
            for k, s in sets.items(): R[k].append(torch.cat([net(*prep(b, st)).softmax(-1) for b in torch.from_numpy(s).cuda().split(512)]).cpu().numpy())
for k in sets: out["seq_" + k] = np.mean(R[k], 0)
for k, s in sets.items():
    if k != "test":
        out["label_" + k] = y[s]; out["row_" + k] = idx[s]
        print("RESULT", fold, k, {n: round(100 * f1_score(y[s], out[f"{n}_{k}"].argmax(1), average="macro"), 2) for n in ("probe", "seq")}, "mean of both", round(100 * f1_score(y[s], (out["probe_" + k] + out["seq_" + k]).argmax(1), average="macro"), 2), flush=True)
if fold == "ALL": out["index_test"] = test_index
np.savez_compressed(D / f"pred_{fold}.npz", **out); print("DONE", f"{time.time() - t0:.0f}s", flush=True)
