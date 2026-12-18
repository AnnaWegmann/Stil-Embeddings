"""
    Fine-tune a style embedding on the German GerStyleEmbeddings tasks with the best setup of the paper
    (triplet loss, margin 0.5, batch size 8, 4 epochs) and score it on the three dev sets.

    Run from src/style_embed:
        python train_german.py --model deepset/gbert-base --topic_variable cross_subreddit --seed 106 \
            --data_dir ../../Data/GerStyleEmbeddings --run_dir ../../results/my-run

    With the environment variable SMOKE=1 it only uses the first rows of each file and one epoch.
"""
import argparse
import glob
import json
import logging
import os
import sys

import pandas as pd
from huggingface_hub.constants import HF_HUB_CACHE
from sentence_transformers.util import pairwise_cos_sim

from global_const import set_logging

sys.path.append('utility')
from neural_trainer import SentenceBertFineTuner
from training_const import TRIPLET_LOSS, TRIPLET_EVALUATOR, MARGIN, EPOCHS, BATCH_SIZE
from evaluation_metrics import calc_triple_acc_score

TOPIC_VARIABLES = ['cross_subreddit', 'subreddit', 'random']
SMOKE_TRAIN_ROWS = 800
SMOKE_DEV_ROWS = 200


def task_file(data_dir, split, topic_variable):
    return glob.glob(f"{data_dir}/{split}-*topic_variable-{topic_variable}.tsv")[0]


def first_rows(task_filename, n_rows, out_dir):
    """Saves the first rows of a task file under the same file name in out_dir and returns the new path."""
    out_filename = os.path.join(out_dir, os.path.basename(task_filename))
    tasks = pd.read_csv(task_filename, sep='\t', index_col=0, dtype=str, keep_default_na=False)
    tasks.head(n_rows).to_csv(out_filename, sep='\t')
    return out_filename


def dev_scores(model, dev_files):
    """Contrastive authorship verification accuracy and authorship verification AUC per dev file."""

    def similarities(texts_1, texts_2):
        embeddings_1 = model.encode(texts_1, batch_size=64, convert_to_tensor=True)
        embeddings_2 = model.encode(texts_2, batch_size=64, convert_to_tensor=True)
        return pairwise_cos_sim(embeddings_1, embeddings_2).tolist()

    scores = {}
    for topic_variable, dev_file in dev_files.items():
        result = calc_triple_acc_score(similarities, dev_file, is_t=True)
        scores[topic_variable] = {'cav_accuracy': result['acc_score'], 'av_auc': result['av_auc']}
        logging.info(f"dev {topic_variable}: {scores[topic_variable]}")
    return scores


def main(model, topic_variable, seed, data_dir, run_dir, trust_remote_code=False):
    set_logging()
    os.makedirs(run_dir, exist_ok=True)
    train_file = task_file(data_dir, 'train', topic_variable)
    dev_files = {variable: task_file(data_dir, 'dev', variable) for variable in TOPIC_VARIABLES}
    epochs = EPOCHS
    if os.environ.get('SMOKE') == '1':
        train_file = first_rows(train_file, SMOKE_TRAIN_ROWS, run_dir)
        dev_files = {variable: first_rows(dev_file, SMOKE_DEV_ROWS, run_dir)
                     for variable, dev_file in dev_files.items()}
        epochs = 1

    tuner = SentenceBertFineTuner(model_path=model, train_filename=train_file, dev_filename=dev_files[topic_variable],
                                  loss=TRIPLET_LOSS, margin=MARGIN, evaluation_type=TRIPLET_EVALUATOR, seed=seed,
                                  cache_folder=HF_HUB_CACHE, trust_remote_code=trust_remote_code)
    tuner.model.max_seq_length = min(tuner.model.max_seq_length, 512)
    tuner.save_dir = os.path.join(run_dir, 'model')
    tuner.train(epochs=epochs, batch_size=BATCH_SIZE, load_best_model=True)

    metrics = {'model': model, 'topic_variable': topic_variable, 'seed': seed, 'dev': dev_scores(tuner.model, dev_files)}
    with open(os.path.join(run_dir, 'metrics.json'), 'w') as metrics_file:
        json.dump(metrics, metrics_file, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Fine-tune and evaluate a German style embedding.')
    parser.add_argument('--model', required=True, help='Hugging Face name of the model to fine-tune')
    parser.add_argument('--topic_variable', required=True, choices=TOPIC_VARIABLES,
                        help='which training file to use')
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--data_dir', required=True, help='folder with the GerStyleEmbeddings tsv files')
    parser.add_argument('--run_dir', required=True, help='folder for the trained model and metrics.json')
    parser.add_argument('--trust_remote_code', action='store_true',
                        help='needed for models that bring their own model code, e.g., EuroBERT/EuroBERT-210m')
    args = parser.parse_args()
    main(args.model, args.topic_variable, args.seed, args.data_dir, args.run_dir, args.trust_remote_code)
