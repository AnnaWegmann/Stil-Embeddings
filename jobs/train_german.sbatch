#!/bin/bash
#SBATCH --job-name=train_german
#SBATCH --partition=gpu
#SBATCH --gres=gpu:quadro_rtx_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

# Fine-tunes one German style embedding and scores it on the dev sets.
# Usage: sbatch --export=ALL,MODEL=deepset/gbert-base,TOPIC_VARIABLE=cross_subreddit,SEED=106 jobs/train_german.sbatch

set -euo pipefail
MODEL=${MODEL:-deepset/gbert-base}
TOPIC_VARIABLE=${TOPIC_VARIABLE:-cross_subreddit}
SEED=${SEED:-106}

ROOT=$(pwd)
RUN="ger-${MODEL##*/}-${TOPIC_VARIABLE}-seed${SEED}-$(git rev-parse --short HEAD)-$(date +%Y%m%d-%H%M%S)"
if [[ "${SMOKE:-0}" == 1 ]]; then RUN="smoke-$RUN"; fi

source .venv/bin/activate
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

cd src/style_embed
python train_german.py --model "$MODEL" --topic_variable "$TOPIC_VARIABLE" --seed "$SEED" \
    --data_dir "$ROOT/Data/GerStyleEmbeddings" --run_dir "$ROOT/results/$RUN"
