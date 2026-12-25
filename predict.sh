#!/bin/bash
# Averages the class probabilities of the six models and writes submissions/phase2/prediction.json
set -e
cd "$(dirname "$0")"
python -u code/predict_t1.py --models xlmr_s42 mmbert_s42 mmbert_s43 bge_s42 eurobert_s42 eurobert_s43 --test data/task1/testp2.json --out phase2
