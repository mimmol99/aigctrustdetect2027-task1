"""Gemma 4 12B (first 36 of 48 layers) fine-tuned with LoRA as a three-class detector, one epoch on the official training groups.
Needs the environment of requirements-gemma.txt and about 75 GB of GPU memory for training.
train   : trains on the training groups, saves the adapter and the validation probabilities in runs/gemma_lora_s<seed>/
predict : reloads the adapter, repeats the validation probabilities and writes those of the test texts, each scored on its own
usage: train|predict seed [--holdout-lang pt] [--stop-at N]     --stop-at ends the training early without saving, for a quick check"""
import argparse, json, math, random, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer
from train_doc import ROOT, clean, is_val, load
p = argparse.ArgumentParser(); p.add_argument("mode", choices=("train", "predict")); p.add_argument("seed", type=int); p.add_argument("--holdout-lang", default=""); p.add_argument("--stop-at", type=int, default=0); a = p.parse_args()
NAME, DEPTH, RANK, GROUPS, LR, MAXLEN = "google/gemma-4-12B", 36, 16, 5, 1e-4, 1024; fold = a.holdout_lang
out = ROOT / "runs" / (f"gemma_lora_s{a.seed}" + (f"_no_{fold}" if fold else "")); out.mkdir(parents=True, exist_ok=True)
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); rows = load(1); groups = {}
for i, r in enumerate(rows):
    if not is_val(r[0]) and r[1] != fold: groups.setdefault(r[0], []).append(i)
gs = list(groups.values()); STEPS = len(gs) // GROUPS
sets = {"val": [i for i, r in enumerate(rows) if is_val(r[0]) and r[1] != fold]}
if fold: sets["holdout"] = [i for i, r in enumerate(rows) if r[1] == fold and is_val("h" + r[0], .34)]
tok = AutoTokenizer.from_pretrained(NAME); lm = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.bfloat16).model.language_model
lm.layers = lm.layers[:DEPTH]; lm.config.num_hidden_layers = DEPTH; lm = lm.cuda()
for q in lm.parameters(): q.requires_grad_(False)


class Lora(nn.Module):
    def __init__(s, base):
        super().__init__(); s.base = base; s.A = nn.Parameter((torch.rand(base.in_features, RANK, device="cuda") * 2 - 1) / math.sqrt(base.in_features))
        s.B = nn.Parameter(torch.zeros(RANK, base.out_features, device="cuda")); s.drop = nn.Dropout(.05)
    def forward(s, x): return s.base(x) + 2 * ((s.drop(x).float() @ s.A) @ s.B).to(x.dtype)


for l in lm.layers:
    for q in ("q_proj", "k_proj", "v_proj", "o_proj"):
        if getattr(l.self_attn, q, None) is not None: setattr(l.self_attn, q, Lora(getattr(l.self_attn, q)))
H = lm.config.hidden_size; head = nn.Sequential(nn.LayerNorm(H), nn.Dropout(.1), nn.Linear(H, 3)).cuda(); nn.init.zeros_(head[2].weight); nn.init.zeros_(head[2].bias)
lora = [q for q in lm.parameters() if q.requires_grad]; params = lora + list(head.parameters())
enc = lambda ts: tok(ts, add_special_tokens=False)["input_ids"]


def forward(seqs):      # class scores from the mean of the token states
    w = math.ceil((max(map(len, seqs)) + 1) / 8) * 8; x = torch.zeros(len(seqs), w, dtype=torch.long); m = torch.zeros(len(seqs), w, dtype=torch.long)
    for i, s in enumerate(seqs): x[i, :len(s) + 1] = torch.tensor([tok.bos_token_id] + s); m[i, :len(s) + 1] = 1
    m = m.cuda(); h = lm(input_ids=x.cuda(), attention_mask=m, use_cache=False).last_hidden_state.float(); k = m.clone().float(); k[:, 0] = 0
    return head((h * k[..., None]).sum(1) / k.sum(1, keepdim=True))


@torch.no_grad()
def probs(ts):      # mean over up to three windows per text: start, middle and end
    lm.eval(); head.eval(); W = []; P = np.zeros((len(ts), 3)); n = np.zeros(len(ts))
    for i, s in enumerate(enc(ts)): W += [(i, s[b:b + MAXLEN] or [tok.eos_token_id]) for b in ([0] if len(s) <= MAXLEN else sorted({0, (len(s) - MAXLEN) // 2, len(s) - MAXLEN}))]
    W.sort(key=lambda q: len(q[1]))
    for b in range(0, len(W), 32):
        for (i, _), q in zip(W[b:b + 32], forward([s for _, s in W[b:b + 32]]).softmax(-1).cpu().numpy()): P[i] += q; n[i] += 1
    assert np.isfinite(P).all() and (n > 0).all(); return P / n[:, None]


def train():
    # guard against divergence: when the mean loss of the last 20 steps exceeds 0.7, go back to a copy at least 100 steps old and halve the learning rate
    guard = {"factor": 1., "at": -100, "events": []}; last = []; copy = lambda: [q.detach().cpu().clone() for q in params]; copies = [copy()]
    opt = torch.optim.AdamW([{"params": lora, "lr": LR, "weight_decay": 0.}, {"params": head.parameters(), "lr": 5e-4, "weight_decay": .01}])
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: guard["factor"] * min(1., (s - guard["at"] + 1) / 50) * min((s + 1) / (.08 * STEPS + 1), max(0., (STEPS - s) / STEPS)))
    lm.train(); head.train(); random.shuffle(gs); t0 = time.time(); run = 1.1
    for st in range(STEPS):
        I = [i for g in gs[st * GROUPS:(st + 1) * GROUPS] for i in g]; S = []
        for s in enc([rows[i][3] for i in I]):      # random windows, and 15% of the texts cropped to a random length
            size = MAXLEN if random.random() > .15 else random.randint(48, MAXLEN); b = random.randint(0, len(s) - size) if len(s) > size and random.random() < .5 else 0; S.append(s[b:b + size] or [tok.eos_token_id])
        order = sorted(range(len(S)), key=lambda q: len(S[q])); total = 0.      # three parts of similar length, same gradient as the whole batch
        for q in (order[:5], order[5:10], order[10:]):
            loss = F.cross_entropy(forward([S[j] for j in q]), torch.tensor([rows[I[j]][2] for j in q]).cuda(), reduction="sum") / len(S); assert torch.isfinite(loss); loss.backward(); total += loss.item()
        nn.utils.clip_grad_norm_(params, .5); opt.step(); sch.step(); opt.zero_grad(set_to_none=True); run = .97 * run + .03 * total
        last = (last + [total])[-20:]; bad = np.mean(last) > .7
        if bad and st >= 150 and st - guard["at"] > 20:
            with torch.no_grad():
                for q, c in zip(params, copies[0]): q.copy_(c.to(q.device))
            opt.state.clear(); guard.update(factor=guard["factor"] / 2, at=st + 1); guard["events"].append(st); last = []; copies = copies[:1]; print(f"step {st}: back to an older copy, learning rate x{guard['factor']}", flush=True)
            assert len(guard["events"]) <= 6
        elif st % 100 == 99 and not bad: copies = (copies + [copy()])[-2:]
        if st % 100 == 0: print(f"step {st}/{STEPS} loss {run:.3f} {time.time() - t0:.0f}s", flush=True)
        if a.stop_at and st >= a.stop_at: print("stopped, nothing saved"); return
    torch.save({"lora": [q.detach().cpu() for q in lora], "head": head.state_dict()}, out / "model.pt"); score = {}
    for k, v in sets.items():
        P = probs([rows[i][3] for i in v]); y = np.array([rows[i][2] for i in v]); score[k] = round(100 * f1_score(y, P.argmax(1), average="macro"), 2); np.savez_compressed(out / f"{k}.npz", prob=P, label=y, row=v)
    (out / "result.json").write_text(json.dumps({"model": NAME, "layers": DEPTH, "rank": RANK, "scale": 2, "lr": LR, "groups_per_step": GROUPS, "steps": STEPS, "max_len": MAXLEN, "seed": a.seed, "holdout_lang": fold, "returns_to_older_copy": guard["events"], "macro_f1": score}, indent=1)); print("DONE", score)


def predict():
    z = torch.load(out / "model.pt"); assert len(z["lora"]) == len(lora)
    with torch.no_grad():
        for q, c in zip(lora, z["lora"]): assert q.shape == c.shape; q.copy_(c.to(q.device))
    head.load_state_dict(z["head"]); v = np.load(out / "val.npz"); P = probs([rows[i][3] for i in sets["val"]]); y = np.array([rows[i][2] for i in sets["val"]]); assert (v["label"] == y).all()
    flips = int((P.argmax(1) != v["prob"].argmax(1)).sum()); print("val F1 %.2f, replay: changed labels %d of %d" % (100 * f1_score(y, P.argmax(1), average="macro"), flips, len(y)), flush=True); assert flips <= 15
    test = json.load(open(ROOT / "data/task1/testp2.json")); np.savez_compressed(out / "test.npz", id=[str(x["id"]) for x in test], prob=probs([clean(x["text"]) for x in test])); print("DONE", out / "test.npz", len(test))


train() if a.mode == "train" else predict()
