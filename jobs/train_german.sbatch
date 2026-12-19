#!/bin/bash
#SBATCH --job-name=train_german
#SBATCH --partition=gpu
#SBATCH --gres=gpu:7g.79gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%j.out

# Fine-tunes one German style embedding and scores it on the dev sets.
# Usage: sbatch --export=ALL,MODEL=deepset/gbert-base,TOPIC_VARIABLE=cross_subreddit,SEED=106 jobs/train_german.sbatch
# SETTINGS chooses the optimizer settings (paper or eurobert_card; default paper).
# LEARNING_RATE replaces the learning rate of the settings, e.g., LEARNING_RATE=1e-5.
# Add TRUST_REMOTE_CODE=1 for models that bring their own model code, e.g., EuroBERT/EuroBERT-210m.

set -euo pipefail
MODEL=${MODEL:-deepset/gbert-base}
TOPIC_VARIABLE=${TOPIC_VARIABLE:-cross_subreddit}
SEED=${SEED:-106}
SETTINGS=${SETTINGS:-paper}
LEARNING_RATE_FLAG=""
LEARNING_RATE_NAME=""
if [[ -n "${LEARNING_RATE:-}" ]]; then
    LEARNING_RATE_FLAG="--learning_rate $LEARNING_RATE"
    LEARNING_RATE_NAME="-lr${LEARNING_RATE}"
fi
REMOTE_CODE_FLAG=""
if [[ "${TRUST_REMOTE_CODE:-0}" == 1 ]]; then REMOTE_CODE_FLAG="--trust_remote_code"; fi

ROOT=$(pwd)
RUN="ger-${MODEL##*/}-${TOPIC_VARIABLE}-${SETTINGS}${LEARNING_RATE_NAME}-seed${SEED}-$(git rev-parse --short HEAD)-$(date +%Y%m%d-%H%M%S)"
if [[ "${SMOKE:-0}" == 1 ]]; then RUN="smoke-$RUN"; fi

source .venv/bin/activate
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

cd src/style_embed
python train_german.py --model "$MODEL" --topic_variable "$TOPIC_VARIABLE" --seed "$SEED" --settings "$SETTINGS" \
    --data_dir "$ROOT/Data/GerStyleEmbeddings" --run_dir "$ROOT/results/$RUN" $LEARNING_RATE_FLAG $REMOTE_CODE_FLAG
