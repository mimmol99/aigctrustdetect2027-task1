"""Final prediction: 37.5% mean of the six encoders, 37.5% classifiers on the frozen Gemma features, 25% mean of the two fine-tuned Gemma models, argmax."""
import json
import numpy as np
from sklearn.metrics import f1_score
from train_doc import ROOT
S = ROOT / "submissions"; z = np.load(S / "encoders/prob.npz"); g = np.load(ROOT / "runs/gemma/pred_ALL.npz"); L = [ROOT / "runs" / f"gemma_lora_s{s}" for s in (42, 43)]
test = json.load(open(ROOT / "data/task1/testp2.json")); ids = [str(x["id"]) for x in test]; assert ids == z["id"].astype(str).tolist()
assert np.array_equal(g["index_test"], np.arange(len(test)))     # Gemma features in the order of the test file
val = [np.load(ROOT / "runs" / str(m) / "val.npz") for m in z["models"]]; y = g["label_val"]; lv = [np.load(d / "val.npz") for d in L]; lt = [np.load(d / "test.npz") for d in L]
assert all((v["label"] == y).all() for v in val + lv) and all(t["id"].tolist() == ids for t in lt)
mix = lambda enc, frozen, tuned: .375 * enc + .375 * frozen + .25 * tuned; score = lambda P: "%.2f" % (100 * f1_score(y, P.argmax(1), average="macro"))
e, f, t = np.mean([v["prob"] for v in val], 0), (g["probe_val"] + g["seq_val"]) / 2, np.mean([v["prob"] for v in lv], 0)
print("val F1: encoders", score(e), "frozen Gemma", score(f), "fine-tuned Gemma", score(t), "final", score(mix(e, f, t)))
Q = mix(z["prob"].mean(0), (g["probe_test"] + g["seq_test"]) / 2, np.mean([v["prob"] for v in lt], 0)); assert np.isfinite(Q).all() and len(Q) == len(test)
(S / "final").mkdir(exist_ok=True); (S / "final/prediction.json").write_text(json.dumps([{"id": x["id"], "label": int(q)} for x, q in zip(test, Q.argmax(1))]))
print("DONE", S / "final/prediction.json", len(test), "rows")
