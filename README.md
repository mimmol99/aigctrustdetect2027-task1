# Multilingual detection of human-written, LLM-generated and LLM-refined text

System of the University of Salerno for **AIGCTrustDetect @ COLING 2027, Shared Task 1** (Codabench account `domenico_unisa`).
Team: Domenico Longobardi, Diego Gragnaniello, Mario Vento.

Each text is classified as human-written (0), LLM-generated (1) or LLM-refined (2). The system averages the probabilities of three parts, six fine-tuned
multilingual encoders (37.5%), light classifiers on the features of a frozen Gemma 4 12B (37.5%) and the same Gemma model fine-tuned with LoRA (25%). The method is described in [`technical_report.pdf`](technical_report.pdf).

| Model | Seed | Max tokens | Validation Macro-F1 |
|---|---|---|---|
| EuroBERT-2.1B | 42 / 43 | 1024 | 98.57 / 98.40 |
| mmBERT-base | 42 / 43 | 1024 | 98.42 / 98.35 |
| XLM-RoBERTa-large | 42 | 512 | 97.73 |
| bge-m3 | 42 | 512 | 97.02 |
| Six encoders | | | 98.80 |
| Classifiers on frozen Gemma 4 12B | | 1024 | 96.74 |
| Gemma 4 12B with LoRA | 42 / 43 | 1024 | 98.66 / 98.75 |
| Two LoRA models | | | 98.76 |
| **Submitted system** | | | **98.97** |

On languages left out of training the submitted system scores 98.07 (Portuguese) and 96.09 (Arabic). These scores guided the choice of the models and of the weights (see the report).

The validation set is 10% of the official training groups (5,748 texts), chosen by a hash of `group_id`.

## Setup

One NVIDIA GPU with bfloat16 support. We used A100 80 GB and H100 cards.

```bash
python3.10 -m venv env && env/bin/pip install -r requirements.txt
python3.11 -m venv env-gemma && env-gemma/bin/pip install -r requirements-gemma.txt   # Gemma 4 needs a newer transformers
./get_data.sh        # downloads the official training and Phase 2 files
```

The models are downloaded from Hugging Face at the first run. EuroBERT ships its modelling code with the weights,
so it is loaded with `trust_remote_code=True`.

## Reproduce the submission

```bash
./train_all.sh       # trains the encoders and the LoRA models and extracts the Gemma features of the training texts, into runs/
./predict.sh         # trains the light classifiers and writes submissions/final/prediction.json
```

Training the encoders takes about 8 GPU hours in total, the Gemma features about 2 more (56 GB of GPU memory) and the two LoRA models about 8 (75 GB).
`predict_t1.py` and `lm_finetune.py predict` first recompute the validation predictions of every model from the saved weights and stop if more than 15 of the 5,748 labels differ from those stored at training time (0 to 3 in our runs).
Each test text is scored on its own.

Seeds are fixed, but GPU kernels are not fully deterministic: a new training can change a few predictions.
The exact settings and per-epoch scores of our runs are in [`results/`](results).

## Files

| Path | Content |
|---|---|
| `code/train_doc.py` | Training, validation split and evaluation |
| `code/predict_t1.py` | Prediction of the six encoders |
| `code/lm_features.py` | Features of the frozen Gemma model |
| `code/lm_classifiers.py` | Light classifiers on those features |
| `code/lm_finetune.py` | Gemma fine-tuned with LoRA, training and prediction |
| `code/combine.py` | Final average and `prediction.json` |
| `code/formatting_stats.py` | Formatting cues per class in the training set |
| `train_all.sh`, `predict.sh` | The exact commands of the submission |
| `get_data.sh` | Download of the official data |
| `results/` | Settings and scores of the encoder and LoRA runs |
| `technical_report.pdf` | Technical report |

## Data

Only the official training set is used. The data are not included here: please get them from the
[official Task 1 page](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1).
Test texts are used for prediction only.
