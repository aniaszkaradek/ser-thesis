import argparse
import logging
from pathlib import Path

import pandas as pd
import soundfile as sf
from tqdm import tqdm

from src.config import INDEX_CSV, RAW_DIR, UNIFIED_LABELS, setup_logging
from src.data.parsers import PARSERS

logger = logging.getLogger(__name__)


def scan_dataset(dataset: str) -> list[dict]:
    parser = PARSERS[dataset]
    #find every .wav file
    paths = sorted((RAW_DIR / dataset).rglob("*.wav"))

    rows: list[dict] = []
    for path in tqdm(paths, desc=f"Parsing {dataset}"):
        record = parser(path)
        if record is None:
            continue
        info = sf.info(str(path))
        rows.append(
            {
                "filepath": str(path),
                "dataset": record.dataset,
                "emotion": record.emotion,
                "actor_id": record.actor_id,
                "intensity": record.intensity,
                "sentence_id": record.sentence_id,
                #these two can only come from the file itself, not the filename
                "sample_rate": info.samplerate,
                "duration_s": info.frames / info.samplerate,
            }
        )

    logger.info(
        "%s: found %d files, kept %d, rejected %d",
        dataset, len(paths), len(rows), len(paths) - len(rows),
    )
    return rows


def build_index(datasets: list[str], output: Path) -> pd.DataFrame:
    all_rows: list[dict] = []
    for dataset in datasets:
        all_rows.extend(scan_dataset(dataset))

    df = pd.DataFrame(all_rows)

    #Final validation before saving
    if len(df) == 0:
        raise ValueError("No files were parsed - check data/raw/ contents.")
    if df["emotion"].isna().any() or df["actor_id"].isna().any():
        raise ValueError("Found NaN in emotion or actor_id - a parser is broken.")
    unknown = set(df["emotion"]) - set(UNIFIED_LABELS)
    if unknown:
        raise ValueError(f"Found labels outside UNIFIED_LABELS: {unknown}")

    logger.info("Class distribution:\n%s", df["emotion"].value_counts().to_string())
    logger.info("Actors found: %d", df["actor_id"].nunique())

    #Stable row order
    df = df.sort_values("filepath").reset_index(drop=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    logger.info("Saved %d rows to %s", len(df), output)
    return df


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build data/metadata/index.csv")
    parser.add_argument("--datasets", nargs="+", default=["ravdess"], choices=list(PARSERS))
    parser.add_argument("--output", type=Path, default=INDEX_CSV)
    parser.add_argument("--debug", action="store_true", help="Show per-file rejection reasons")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(level=logging.DEBUG if args.debug else logging.INFO)
    build_index(args.datasets, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
