"""Document classifier for both AIGCTrustDetect 2027 tasks (task 1: 3 classes, task 2: 2 classes).

Only the official training file is read. Groups (task 1: group_id, task 2: the human passage) never cross the
train/validation border, and the validation groups are fixed by a hash, so every model shares them and an ensemble
can be scored on them. --holdout-lang removes a language from training and scores it apart: a proxy for the
languages of the test set that have no training data. Design choices were compared on these held-out languages.
"""
import argparse, copy, hashlib, json, math, random, re, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import f1_score
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
SW = {"en": "the and of to in is that for with", "fr": "le la les des et est une dans que pour",
      "de": "der die und das ist nicht ein mit den von", "es": "el los las una que con por del es y",
      "pt": "o os uma que com por do da não e em um"}
SW = {k: set(v.split()) for k, v in SW.items()}


def lang_of(t):
    n = max(1, sum(c.isalpha() for c in t))
    for name, lo, hi in (("zh", "\u4e00", "\u9fff"), ("ar", "\u0600", "\u06ff"), ("ru", "\u0400", "\u04ff")):
        if sum(lo <= c <= hi for c in t) / n > .3:
            return name
    w = Counter(re.findall(r"\w+", t.lower()))
    return max(SW, key=lambda k: sum(w[x] for x in SW[k]))


def clean(t):
    return re.sub(r"\s+", " ", t).strip()


def strip_shortcuts(t):
    """Drop markdown marks and closing punctuation: formatting cues that separate the classes in the training file."""
    t = re.sub(r"[*#`_|~]+|(?<!\S)[-•]+(?!\S)", " ", t)
    return re.sub(r"[\s.。!！?？؟…:;,،，\"'”’»)\]]+$", "", clean(t)) or clean(t)


def load(task):
    rows = []   # (group, lang, label, text)
    if task == 1:
        for x in json.load(open(ROOT / "data/task1/train.json")):
            l = lang_of(x["human_written_text"])
            for y, k in enumerate(("human_written_text", "llm_generated_text", "llm_refined_text")):
                rows.append((x["group_id"], l, y, clean(x[k])))
    else:
        seen = set()
        for x in json.load(open(ROOT / "data/task2/2_train.json")):
            g = hashlib.md5((x["language"] + x["HWT"]).encode()).hexdigest()
            if g not in seen:
                seen.add(g); rows.append((g, x["language"], 0, clean(x["HWT"])))
            rows.append((g, x["language"], 1, clean(x["LGT"])))
    return rows


def is_val(group, share=.1):
    return int(hashlib.md5(("split-" + group).encode()).hexdigest(), 16) % 1000 < 1000 * share


class Classifier(nn.Module):
    def __init__(self, name, n, dropout=None):
        super().__init__()
        remote = "eurobert" in name.lower()      # EuroBERT ships its modelling code with the weights
        cfg = AutoConfig.from_pretrained(name, trust_remote_code=remote)
        if dropout is not None:
            keys = [k for k in ("attention_dropout", "mlp_dropout", "embedding_dropout", "hidden_dropout", "hidden_dropout_prob", "attention_probs_dropout_prob") if hasattr(cfg, k)]
            for k in keys:
                setattr(cfg, k, dropout)
            print("dropout", dropout, keys, flush=True)
        self.enc = AutoModel.from_pretrained(name, config=cfg, torch_dtype=torch.float32, trust_remote_code=remote)
        h = self.enc.config.hidden_size
        self.drop = nn.Dropout(.1); self.head = nn.Linear(2 * h, n)

    def forward(self, ids, mask):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).to(h.dtype)
        return self.head(self.drop(torch.cat([h[:, 0], (h * m).sum(1) / m.sum(1)], -1)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=int, required=True); p.add_argument("--model", required=True)
    p.add_argument("--name", required=True); p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--epochs", type=float, default=3); p.add_argument("--bs", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--holdout-lang", default=""); p.add_argument("--len-beta", type=float, default=0.)
    p.add_argument("--limit", type=int, default=0); p.add_argument("--no-save", action="store_true")
    p.add_argument("--dropout", type=float, default=None, help="encoder dropout; default: the value of the model's config")
    p.add_argument("--specials", action="store_true", help="add bos/eos by hand: mmBERT's tokenizer class drops them in build_inputs_with_special_tokens")
    p.add_argument("--ckpt", action="store_true", help="gradient checkpointing: less memory, same gradients")
    p.add_argument("--mask", type=float, nargs=2, default=None, help="share of input tokens masked at the first and last step (linear in between), training only")
    p.add_argument("--smooth", type=float, default=0.); p.add_argument("--aug-strip", type=float, default=0.)
    p.add_argument("--ema", type=float, default=0., help="also score an exponential moving average of the weights")
    a = p.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = ROOT / "runs" / a.name; out.mkdir(parents=True, exist_ok=True)
    rows = load(a.task); n_cls = 3 if a.task == 1 else 2
    if a.limit:
        keep = set(random.Random(0).sample(sorted({r[0] for r in rows}), a.limit)); rows = [r for r in rows if r[0] in keep]
    tok = AutoTokenizer.from_pretrained(a.model)
    ids = tok([r[3] for r in rows], add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    ids_aug = tok([strip_shortcuts(r[3]) for r in rows], add_special_tokens=False, truncation=False, verbose=False)["input_ids"] if a.aug_strip else None
    body = a.max_len - tok.num_special_tokens_to_add()
    hold = [i for i, r in enumerate(rows) if r[1] == a.holdout_lang]
    val = [i for i, r in enumerate(rows) if r[1] != a.holdout_lang and is_val(r[0])]
    tr = [i for i, r in enumerate(rows) if r[1] != a.holdout_lang and not is_val(r[0])]
    if hold:      # the whole held-out language is large: a fixed third of its groups is enough
        hold = [i for i in hold if is_val("h" + rows[i][0], .34)]
    cnt = Counter(rows[i][2] for i in tr); cw = torch.tensor([len(tr) / n_cls / cnt[c] for c in range(n_cls)]).cuda()
    print(json.dumps(dict(vars(a), n_train=len(tr), n_val=len(val), n_hold=len(hold), classes=dict(cnt),
                          langs=dict(Counter(rows[i][1] for i in tr)), over_len=float(np.mean([len(ids[i]) > body for i in tr])))), flush=True)
    model = Classifier(a.model, n_cls, a.dropout).cuda()
    if a.ckpt:
        model.enc.gradient_checkpointing_enable({"use_reentrant": False})
    ema = copy.deepcopy(model).eval().requires_grad_(False) if a.ema else None
    wrap = (lambda s: [tok.bos_token_id] + s + [tok.eos_token_id]) if a.specials or "eurobert" in a.model.lower() else tok.build_inputs_with_special_tokens
    assert not a.mask or tok.mask_token_id is not None
    print("special tokens:", tok.convert_ids_to_tokens(wrap(ids[0][:3])), "expected", tok.num_special_tokens_to_add(), flush=True)
    if a.specials or "eurobert" in a.model.lower():
        body = a.max_len - 2
    head = list(model.head.parameters())
    opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": a.lr}, {"params": head, "lr": 1e-4}], weight_decay=.01, fused=True)
    per_epoch = len(tr) // a.bs; total = max(1, int(per_epoch * a.epochs)); warm = max(1, int(.08 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0., (total - s) / max(1, total - warm))))

    def batch(seqs):
        enc = [wrap(s) for s in seqs]
        L = max(map(len, enc)); L = min(a.max_len, math.ceil(L / 8) * 8)
        x = torch.full((len(enc), L), tok.pad_token_id); m = torch.zeros(len(enc), L, dtype=torch.long)
        for i, s in enumerate(enc):
            x[i, :len(s)] = torch.tensor(s); m[i, :len(s)] = 1
        return x.cuda(non_blocking=True), m.cuda(non_blocking=True)

    def crop(s):     # mostly the head of the text, sometimes a random window, sometimes a short one
        u = random.random(); size = body if u > .15 else random.randint(48, body)
        if len(s) <= size:
            return s
        k = 0 if u > .5 else random.randint(0, len(s) - size)
        return s[k:k + size]

    @torch.no_grad()
    def predict(index, model=model):   # mean of the class probabilities over windows covering the text (at most 4)
        model.eval(); jobs = []
        for j, i in enumerate(index):
            s = ids[i]; k = min(4, max(1, math.ceil(len(s) / body)))
            for q in range(k):
                st = 0 if k == 1 else round(q * max(0, min(len(s), 4 * body) - body) / (k - 1))
                jobs.append((j, s[st:st + body]))
        jobs.sort(key=lambda z: len(z[1])); P = np.zeros((len(index), n_cls)); C = np.zeros(len(index))
        for b in range(0, len(jobs), 64):
            part = jobs[b:b + 64]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo = model(*batch([s for _, s in part]))
            for (j, _), q in zip(part, lo.float().softmax(-1).cpu().numpy()):
                P[j] += q; C[j] += 1
        return P / C[:, None]

    def score(index, P):
        y = np.array([rows[i][2] for i in index]); yh = P.argmax(1); by = defaultdict(list)
        for q, i in enumerate(index):
            by[rows[i][1]].append(q)
        f = lambda q: round(100 * f1_score(y[q], yh[q], average="macro", labels=range(n_cls)), 2)
        return {"macro_f1": f(np.arange(len(y))), "per_class": [round(100 * v, 2) for v in f1_score(y, yh, average=None, labels=range(n_cls))],
                "by_lang": {l: f(np.array(q)) for l, q in sorted(by.items())}}

    mrng = np.random.default_rng(1000 + a.seed)      # its own generator: batches and crops stay those of the unmasked run
    step, t0, run, done, hist = 0, time.time(), 0., False, []
    evals = {total} | {int(total * k / max(1, round(a.epochs))) for k in range(1, round(a.epochs))}
    model.train()
    while not done:
        order = tr[:]; random.shuffle(order)
        for b in range(0, per_epoch * a.bs, a.bs):
            part = order[b:b + a.bs]
            seqs = [crop(ids_aug[i] if a.aug_strip and random.random() < a.aug_strip else ids[i]) for i in part]
            if a.mask:
                rate = a.mask[0] + (a.mask[1] - a.mask[0]) * step / max(1, total - 1)
                seqs = [[tok.mask_token_id if u < rate else t for t, u in zip(s, mrng.random(len(s)))] for s in seqs]
                if step % 2000 == 0:
                    print(f"mask rate {rate:.3f}, masked {np.mean([t == tok.mask_token_id for s in seqs for t in s]):.3f}", flush=True)
            y = torch.tensor([rows[i][2] for i in part]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo = model(*batch(seqs))
            w = cw[y]
            if a.len_beta:   # weighted cross-entropy, mean weight 1 in the batch
                q = torch.tensor([1 + a.len_beta / math.sqrt(max(1, len(s))) for s in seqs]).cuda(); w = w * q / q.mean()
            loss = (F.cross_entropy(lo.float(), y, reduction="none", label_smoothing=a.smooth) * w).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1; run += loss.item()
            if ema is not None:
                d = min(a.ema, (1 + step) / (10 + step))
                with torch.no_grad():
                    torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - d)
            if step % 200 == 0:
                print(f"step {step}/{total} loss {run / 200:.4f} {time.time() - t0:.0f}s", flush=True); run = 0.
            if step in evals:
                Pv = predict(val); r = {"step": step, "val": score(val, Pv)}
                if hold:
                    Ph = predict(hold); r["holdout"] = score(hold, Ph)
                if ema is not None:
                    Pv_e = predict(val, ema); r["val_ema"] = score(val, Pv_e)
                    if hold:
                        Ph_e = predict(hold, ema); r["holdout_ema"] = score(hold, Ph_e)
                model.train(); hist.append(r); print(json.dumps(r), flush=True)
            if step >= total:
                done = True; break
    np.savez_compressed(out / "val.npz", prob=Pv, label=[rows[i][2] for i in val], lang=[rows[i][1] for i in val], group=[rows[i][0] for i in val])
    if hold:
        np.savez_compressed(out / "holdout.npz", prob=Ph, label=[rows[i][2] for i in hold], group=[rows[i][0] for i in hold])
    if ema is not None:
        np.savez_compressed(out / "val_ema.npz", prob=Pv_e, label=[rows[i][2] for i in val], lang=[rows[i][1] for i in val], group=[rows[i][0] for i in val])
        if hold:
            np.savez_compressed(out / "holdout_ema.npz", prob=Ph_e, label=[rows[i][2] for i in hold], group=[rows[i][0] for i in hold])
    (out / "result.json").write_text(json.dumps({"args": vars(a), "history": hist, "seconds": time.time() - t0, "max_mem_gb": torch.cuda.max_memory_allocated() / 1e9}, indent=1))
    if not a.no_save:
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}, out / "model.pt")
    print("DONE", json.dumps(hist[-1]), flush=True)


if __name__ == "__main__":
    main()
