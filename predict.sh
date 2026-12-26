#!/bin/bash
# Encoder probabilities, Gemma features and classifiers, fine-tuned Gemma, then the final average in submissions/final/prediction.json
set -e
cd "$(dirname "$0")"
PY=${PY:-env/bin/python}; PY_GEMMA=${PY_GEMMA:-env-gemma/bin/python}
$PY -u code/predict_t1.py --models xlmr_s42 mmbert_s42 mmbert_s43 bge_s42 eurobert_s42 eurobert_s43 --test data/task1/testp2.json --out encoders
$PY_GEMMA -u code/lm_features.py test 0 1
$PY -u code/lm_classifiers.py ALL
$PY_GEMMA -u code/lm_finetune.py predict 42
$PY_GEMMA -u code/lm_finetune.py predict 43
$PY code/combine.py
