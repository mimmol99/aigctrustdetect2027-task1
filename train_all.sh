#!/bin/bash
# Trains the models of the submission, one after the other. Each line is independent: run them in parallel if you have more GPUs.
set -e
cd "$(dirname "$0")"
PY=${PY:-env/bin/python}; PY_GEMMA=${PY_GEMMA:-env-gemma/bin/python}
T="$PY -u code/train_doc.py --task 1 --len-beta 2"
MM="--model jhu-clsp/mmBERT-base --lr 3e-5 --max-len 1024 --specials --aug-strip 0.3"
EB="--model EuroBERT/EuroBERT-2.1B --lr 1e-5 --max-len 1024 --ckpt"
$T --name xlmr_s42 --model FacebookAI/xlm-roberta-large --lr 1e-5 --max-len 512 --seed 42
$T --name bge_s42 --model BAAI/bge-m3 --lr 1e-5 --max-len 512 --seed 42
$T --name mmbert_s42 $MM --seed 42
$T --name mmbert_s43 $MM --seed 43
$T --name eurobert_s42 $EB --seed 42
$T --name eurobert_s43 $EB --seed 43
# Features of the frozen Gemma model for the training texts, in two parts. The classifiers on them are trained by predict.sh.
$PY_GEMMA -u code/lm_features.py train 0 2
$PY_GEMMA -u code/lm_features.py train 1 2
# Gemma fine-tuned with LoRA, two seeds
$PY_GEMMA -u code/lm_finetune.py train 42
$PY_GEMMA -u code/lm_finetune.py train 43
