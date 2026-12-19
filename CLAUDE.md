# Style embeddings

Code of "Same Author or Just Same Topic? Towards Content-Independent Style Representations" plus training on German data.

## Running on the cluster

- cluster_path: `/hpc/uu_cs_nlpsoc/02-awegmann/new_home/Stil-Embeddings`
- Environment: `uv sync --managed-python` (see `pyproject.toml`).
- German training: `jobs/train_german.sbatch` runs `src/style_embed/train_german.py`. Choose the run with the
  environment variables `MODEL`, `TOPIC_VARIABLE` (`cross_subreddit`, `subreddit` or `random`), `SEED` and
  `SETTINGS` (optimizer settings: `paper` or `eurobert_card`, see `SETTINGS` in `train_german.py`); optionally
  `LEARNING_RATE`. E.g.
  `sbatch --export=ALL,MODEL=deepset/gbert-base,TOPIC_VARIABLE=subreddit,SEED=106 jobs/train_german.sbatch`.
- Smoke mode: with `SMOKE=1` the script uses the first 2,048 training and 200 dev tasks and one epoch.
- Data: the private dataset `nllg/GerStyleEmbeddings` is downloaded to `Data/GerStyleEmbeddings/` on the cluster
  and is not committed.
- Jobs run with `HF_HUB_OFFLINE=1`, so download a new base model on the login node first.
- Each run writes the trained model and `metrics.json` (dev scores) to `results/<run>/`.
