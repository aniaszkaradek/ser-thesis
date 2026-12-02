import argparse
import logging
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import INDEX_CSV, N_SAMPLES, PROCESSED_DIR, SAMPLE_RATE, setup_logging

logger = logging.getLogger(__name__)

def load_audio(path: Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    #sr=16000 resamples every file to 16 kHz (RAVDESS is 48 kHz), mono=true - one channel
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y

def peak_normalize(y: np.ndarray) -> np.ndarray:
    #the loudest sample in the recording
    peak = np.max(np.abs(y))
    #silent recording:
    if peak == 0:
        return y
    #scale, the loudest sample becomes 1.0
    return y / peak

def fix_length(y: np.ndarray, n_samples: int = N_SAMPLES) -> np.ndarray:
    n = len(y)

    #too long, cut from the middle (start and end are often silence)
    if n > n_samples:
        start = (n - n_samples) // 2
        return y[start:start + n_samples]

    #too short, pad with zeros (silence)
    pad = n_samples - n
    left = pad // 2
    right = pad - left
    return np.pad(y, (left, right))

def preprocess_file(path: Path) -> np.ndarray:

    #read file
    y = load_audio(path) 
    #same loudness
    y = peak_normalize(y)
    #exactly 3s
    y = fix_length(y)
    return y

def processed_path(dataset: str, filepath: str) -> Path:
    return PROCESSED_DIR / dataset / (Path(filepath).stem + ".npy")

def preprocess_all(index_csv: Path) -> None:
    df = pd.read_csv(index_csv)
    n_new = 0
    n_cached = 0

    for row in tqdm(df.itertuples(), total=len(df), desc="Preprocessing"):
        out = processed_path(row.dataset, row.filepath)

        #already processed, skip
        if out.exists():
            n_cached += 1
            continue

        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, preprocess_file(Path(row.filepath)))
        n_new += 1

    logger.info("Done: %d new, %d already cached", n_new, n_cached)

def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Preprocess all recordings from index.csv")
    parser.add_argument("--index", type=Path, default=INDEX_CSV)
    args = parser.parse_args()
    preprocess_all(args.index)


if __name__ == "__main__":
    main()