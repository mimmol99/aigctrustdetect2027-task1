# Multilingual detection of human-written, LLM-generated and LLM-refined text

System of the University of Salerno for **AIGCTrustDetect @ COLING 2027, Shared Task 1** (Codabench account `domenico_unisa`).
Team: Domenico Longobardi, Diego Gragnaniello, Mario Vento.

Six fine-tuned multilingual encoders classify each text as human-written (0), LLM-generated (1) or LLM-refined (2);
their class probabilities are averaged. The method is described in [`technical_report.pdf`](technical_report.pdf).

| Model | Seed | Max tokens | Validation Macro-F1 |
|---|---|---|---|
| EuroBERT-2.1B | 42 / 43 | 1024 | 98.57 / 98.40 |
| mmBERT-base | 42 / 43 | 1024 | 98.42 / 98.35 |
| XLM-RoBERTa-large | 42 | 512 | 97.73 |
| bge-m3 | 42 | 512 | 97.02 |
| **Ensemble** | | | **98.80** |

The validation set is 10% of the official training groups (5,748 texts), chosen by a hash of `group_id`.

## Setup

One NVIDIA GPU with bfloat16 support. We used A100 80 GB and H100 cards.

```bash
python -m venv env && source env/bin/activate
pip install -r requirements.txt
./get_data.sh        # downloads the official training and Phase 2 files
```

The encoders are downloaded from Hugging Face at the first run. EuroBERT ships its modelling code with the weights,
so it is loaded with `trust_remote_code=True`.

## Reproduce the submission

```bash
./train_all.sh       # trains the six models into runs/
./predict.sh         # writes submissions/phase2/prediction.json
```

Training takes about 8 GPU hours in total. `predict_t1.py` first recomputes the validation predictions of every model and
stops if they differ from those stored at training time, then labels the test file. Each test text is scored on its own.

Seeds are fixed, but GPU kernels are not fully deterministic: a new training can change a few predictions.
The exact settings and per-epoch scores of our runs are in [`results/`](results).

## Files

| Path | Content |
|---|---|
| `code/train_doc.py` | Training, validation split and evaluation |
| `code/predict_t1.py` | Ensemble prediction |
| `code/formatting_stats.py` | Formatting cues per class in the training set |
| `train_all.sh`, `predict.sh` | The exact commands of the submission |
| `get_data.sh` | Download of the official data |
| `results/` | Settings and scores of the six runs |
| `technical_report.pdf` | Technical report |

## Data

Only the official training set is used. The data are not included here: please get them from the
[official Task 1 page](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1).
Test texts are used for prediction only.
