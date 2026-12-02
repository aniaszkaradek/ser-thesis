import argparse
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (CREMAD_DEMOGRAPHICS_CSV, INDEX_COMBINED_CSV, INDEX_CSV, SEED,
                        SPLITS_COMBINED_CSV, SPLITS_CSV, setup_logging)

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def cremad_genders() -> dict[str, str]:
    df = pd.read_csv(CREMAD_DEMOGRAPHICS_CSV)
    return {f"cremad_{actor}": sex.lower() for actor, sex in zip(df["ActorID"], df["Sex"])}


def actor_gender(actor_id: str) -> str:
    #CREMA-D: gender comes from the demographics file
    if actor_id.startswith("cremad_"):
        return cremad_genders()[actor_id]
    #RAVDESS: even numbers are female, odd are male
    n = int(actor_id.split("_")[1])
    return "female" if n % 2 == 0 else "male"


def list_actors(index_df: pd.DataFrame) -> pd.DataFrame:
    #one row per actor
    actors = sorted(index_df["actor_id"].unique())
    return pd.DataFrame({
        "actor_id": actors,
        "gender": [actor_gender(a) for a in actors],
    })


def make_speaker_independent_split(
        index_df: pd.DataFrame,
        ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
        seed: int = SEED,
) -> pd.DataFrame:
    actors = list_actors(index_df)
    rng = np.random.default_rng(seed)  #same result every run

    parts = []
    #every group gets both women and men
    for gender, group in actors.groupby("gender"):
        ids = rng.permutation(group["actor_id"].to_numpy())  #shuffle
        n = len(ids)
        n_train = round(ratios[0] * n)
        n_val = round(ratios[1] * n)
        n_test = n - n_train - n_val  #whatever is left

        split = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
        parts.append(pd.DataFrame({"actor_id": ids, "split": split}))

    return pd.concat(parts).sort_values("actor_id").reset_index(drop=True)


def make_combined_split(index_df: pd.DataFrame, ravdess_splits: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    #RAVDESS actors keep their old split, so the old test set stays the same and never leaks into training
    new_actors = index_df[~index_df["actor_id"].isin(ravdess_splits["actor_id"])]
    new_splits = make_speaker_independent_split(new_actors, seed=seed)
    return pd.concat([ravdess_splits, new_splits]).sort_values("actor_id").reset_index(drop=True)


def load_splits(path: Path = SPLITS_CSV) -> dict[str, set[str]]:
    df = pd.read_csv(path)
    return {name: set(group["actor_id"]) for name, group in df.groupby("split")}


def get_split_frames(index_df: pd.DataFrame, splits_path: Path = SPLITS_CSV):
    #cut the recordings table
    splits = load_splits(splits_path)
    return tuple(index_df[index_df["actor_id"].isin(splits[name])] for name in ("train", "val", "test"))


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Build the actor-level train/val/test split")
    parser.add_argument("--combined", action="store_true", help="RAVDESS + CREMA-D, RAVDESS keeps its old split")
    args = parser.parse_args()

    if args.combined:
        splits = make_combined_split(pd.read_csv(INDEX_COMBINED_CSV), pd.read_csv(SPLITS_CSV))
        output = SPLITS_COMBINED_CSV
    else:
        splits = make_speaker_independent_split(pd.read_csv(INDEX_CSV))
        output = SPLITS_CSV
    splits.to_csv(output, index=False)
    logger.info("Saved %d actors to %s", len(splits), output)


if __name__ == "__main__":
    main()
