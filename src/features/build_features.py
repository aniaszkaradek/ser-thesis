import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

from src.config import FEATURES_DIR, INDEX_CSV, SAMPLE_RATE, setup_logging
from src.data.preprocess import processed_path
from src.features.extractors import extract_feature_vector, extract_melspectrogram

logger = logging.getLogger(__name__)

def process_one(dataset: str, filepath: str):
    y = np.load(processed_path(dataset, filepath))
    vector, names = extract_feature_vector(y, SAMPLE_RATE)
    return vector, names, extract_melspectrogram(y, SAMPLE_RATE)

def build_features(index_csv: Path, output_dir: Path, overwrite: bool, limit: int | None, jobs: int) -> None:
    #paths
    tabular_path = output_dir / "tabular.parquet"
    melspec_path = output_dir / "melspec.npy"
    meta_path = output_dir / "melspec_meta.csv"

    if tabular_path.exists() and melspec_path.exists() and not overwrite:
        logger.info("Features already exist in %s (use --overwrite to rebuild)", output_dir)
        return

    df = pd.read_csv(index_csv)
    if limit:
        df = df.head(limit)

    start = time.time()
    results = Parallel(n_jobs=jobs)(
        delayed(process_one)(row.dataset, row.filepath)
        for row in tqdm(df.itertuples(), total=len(df), desc="Features")
    )
    elapsed = time.time() - start

    names = results[0][1]
    features = pd.DataFrame(np.stack([r[0] for r in results]), columns=names)
    melspec = np.stack([r[2] for r in results])

    #metadata comes straight from index.csv, so the row order is identical in both artifacts
    meta = df[["filepath", "dataset", "emotion", "actor_id"]].reset_index(drop=True)
    tabular = pd.concat([meta, features], axis=1)

    output_dir.mkdir(parents=True, exist_ok=True)
    tabular.to_parquet(tabular_path, index=False)
    np.save(melspec_path, melspec)
    meta[["filepath"]].to_csv(meta_path, index=False)

    logger.info("Extracted %d recordings in %.1f s (%.2f s/recording)", len(df), elapsed, elapsed / len(df))
    logger.info("tabular: %s, melspec: %s", tabular.shape, melspec.shape)

    nan_counts = features.isna().sum()
    nan_counts = nan_counts[nan_counts > 0]
    logger.info("Columns with NaN: %s", nan_counts.to_dict() if len(nan_counts) else "none")


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Extract features for every recording in index.csv")
    parser.add_argument("--index", type=Path, default=INDEX_CSV)
    parser.add_argument("--output-dir", type=Path, default=FEATURES_DIR)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="only the first N recordings (for testing)")
    parser.add_argument("--jobs", type=int, default=-1, help="parallel workers, -1 = all cores")
    args = parser.parse_args()
    build_features(args.index, args.output_dir, args.overwrite, args.limit, args.jobs)


if __name__ == "__main__":
    main()