"""Task 1 submission: mean class probability of the final models, argmax, each text scored on its own.
Each model first repeats its stored validation scores, then labels the test file."""
import argparse, json, math, zipfile
import numpy as np, torch
from sklearn.metrics import f1_score
from transformers import AutoTokenizer
from train_doc import ROOT, Classifier, clean, is_val, load
p = argparse.ArgumentParser(); p.add_argument("--models", nargs="+", required=True); p.add_argument("--test", required=True); p.add_argument("--out", required=True)
a = p.parse_args(); test = json.load(open(a.test)); texts = [clean(x["text"]) for x in test]; assert len({x["id"] for x in test}) == len(test)
val = [r for r in load(1) if is_val(r[0])]; y = np.array([r[2] for r in val]); V, T = {}, {}


@torch.no_grad()
def probs(m, tok, wrap, max_len, body, ts):
    ids = tok(ts, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]; jobs = []
    for j, s in enumerate(ids):
        k = min(4, max(1, math.ceil(len(s) / body)))
        for q in range(k):
            st = 0 if k == 1 else round(q * max(0, min(len(s), 4 * body) - body) / (k - 1)); jobs.append((j, s[st:st + body]))
    jobs.sort(key=lambda z: len(z[1])); P = np.zeros((len(ts), 3)); C = np.zeros(len(ts))
    for b in range(0, len(jobs), 64):
        part = jobs[b:b + 64]; e = [wrap(s) for _, s in part]; L = min(max_len, math.ceil(max(map(len, e)) / 8) * 8)
        x = torch.full((len(e), L), tok.pad_token_id); k = torch.zeros(len(e), L, dtype=torch.long)
        for i, s in enumerate(e):
            x[i, :len(s)] = torch.tensor(s); k[i, :len(s)] = 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo = m(x.cuda(), k.cuda())
        for (j, _), q in zip(part, lo.float().softmax(-1).cpu().numpy()):
            P[j] += q; C[j] += 1
    return P / C[:, None]


for n in a.models:
    d = ROOT / "runs" / n; c = json.load(open(d / "result.json"))["args"]; tok = AutoTokenizer.from_pretrained(c["model"])
    sp = c.get("specials") or "eurobert" in c["model"].lower(); wrap = (lambda s, t=tok: [t.bos_token_id] + s + [t.eos_token_id]) if sp else tok.build_inputs_with_special_tokens
    body = c["max_len"] - (2 if sp else tok.num_special_tokens_to_add())
    m = Classifier(c["model"], 3); m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(d / "model.pt").items()}); m.cuda().eval()
    V[n] = probs(m, tok, wrap, c["max_len"], body, [r[3] for r in val]); z = np.load(d / "val.npz"); assert (z["label"] == y).all()
    flips = int((V[n].argmax(1) != z["prob"].argmax(1)).sum()); print(n, "val F1 %.2f, replay: changed labels %d of %d" % (100 * f1_score(y, V[n].argmax(1), average="macro"), flips, len(y)), flush=True); assert flips <= 15
    T[n] = probs(m, tok, wrap, c["max_len"], body, texts); del m; torch.cuda.empty_cache()
print("ensemble val F1 %.2f" % (100 * f1_score(y, sum(V.values()).argmax(1), average="macro")))
P = np.mean(list(T.values()), 0); assert np.isfinite(P).all(); pred = [{"id": x["id"], "label": int(q)} for x, q in zip(test, P.argmax(1))]
out = ROOT / "submissions" / a.out; out.mkdir(parents=True, exist_ok=True); (out / "prediction.json").write_text(json.dumps(pred))
np.savez_compressed(out / "prob.npz", id=[x["id"] for x in test], models=a.models, prob=np.array([T[n] for n in a.models]))
with zipfile.ZipFile(out / "prediction.zip", "w", zipfile.ZIP_DEFLATED) as f:
    f.write(out / "prediction.json", "prediction.json")
print("DONE ZIP", out / "prediction.zip", len(pred), "rows", flush=True)
