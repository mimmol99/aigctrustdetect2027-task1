"""Final prediction: half the mean probability of the six encoders, half that of the classifiers on Gemma features, argmax."""
import json
import numpy as np
from sklearn.metrics import f1_score
from train_doc import ROOT
S = ROOT / "submissions"; z = np.load(S / "encoders/prob.npz"); g = np.load(ROOT / "runs/gemma/pred_ALL.npz")
test = json.load(open(ROOT / "data/task1/testp2.json")); assert [str(x["id"]) for x in test] == z["id"].astype(str).tolist()
val = [np.load(ROOT / "runs" / str(m) / "val.npz") for m in z["models"]]; y = g["label_val"]; assert all((v["label"] == y).all() for v in val)
P = np.mean([v["prob"] for v in val], 0) + (g["probe_val"] + g["seq_val"]) / 2
print("final val F1 %.2f" % (100 * f1_score(y, P.argmax(1), average="macro")))
Q = z["prob"].mean(0) + (g["probe_test"] + g["seq_test"]) / 2; assert np.isfinite(Q).all() and len(Q) == len(test)
(S / "final").mkdir(exist_ok=True); (S / "final/prediction.json").write_text(json.dumps([{"id": x["id"], "label": int(q)} for x, q in zip(test, Q.argmax(1))]))
print("DONE", S / "final/prediction.json", len(test), "rows")
