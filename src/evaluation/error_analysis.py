import argparse
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.config import (DATASET_PATHS, INDEX_COMBINED_CSV, INDEX_CSV, RESULTS_DIR, SEED,
                        UNIFIED_LABELS, setup_logging)
from src.data.splits import actor_gender
from src.evaluation.bootstrap import load_predictions, make_groups
from src.models.baseline import suffix

logger = logging.getLogger(__name__)


def score(part: pd.DataFrame, cols: list) -> tuple[float, float]:
    #F1 over classes present in the subset (RAVDESS "strong" has no neutral recordings)
    labels = [e for e in UNIFIED_LABELS if e in set(part["true"])]
    f1 = np.mean([f1_score(part["true"], part[c], labels=labels, average="macro",
                           zero_division=0) for c in cols])
    acc = np.mean([accuracy_score(part["true"], part[c]) for c in cols])
    return float(f1), float(acc)


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Errors by speaker gender and intensity")
    parser.add_argument("--dataset", choices=list(DATASET_PATHS), default="ravdess")
    args = parser.parse_args()
    sfx = suffix(args.dataset)

    df = load_predictions(args.dataset, "all")
    if "dataset" not in df.columns:    #old RAVDESS-only predictions have no dataset column
        df["dataset"] = "ravdess"

    genders = {a: actor_gender(a) for a in df["actor_id"].unique()}    #once per actor
    df["gender"] = df["actor_id"].map(genders)
    index = pd.read_csv(INDEX_CSV if args.dataset == "ravdess" else INDEX_COMBINED_CSV,
                        usecols=["filepath", "intensity"])
    df = df.merge(index, on="filepath", how="left", validate="one_to_one")
    assert df["intensity"].notna().all(), "some recordings are missing from the index"

    #subsets: gender within each dataset, intensity only for RAVDESS
    subsets = {}
    for ds in sorted(df["dataset"].unique()):
        in_ds = df["dataset"] == ds
        subsets[f"{ds} | all"] = in_ds
        for gender in ("female", "male"):
            subsets[f"{ds} | {gender}"] = in_ds & (df["gender"] == gender)
        if ds == "ravdess":
            for level in ("normal", "strong"):
                subsets[f"{ds} | {level}"] = in_ds & (df["intensity"] == level)

    rows = []
    for name, mask in subsets.items():
        part = df[mask]
        for group, cols in make_groups(args.dataset).items():
            f1, acc = score(part, cols)
            rows.append({"subset": name, "n": len(part), "model": group,
                         "f1_macro": f1, "accuracy": acc})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / f"error_analysis{sfx}.csv", index=False)
    print(table.pivot(index="subset", columns="model", values="f1_macro").round(3).to_string())
    print("\nrecordings per subset:")
    print(table.drop_duplicates("subset").set_index("subset")["n"].to_string())

    #recordings that all 3 seeds of the SpecAugment CNN label with the same wrong emotion
    cols = make_groups(args.dataset)[f"cnn_specaug{sfx}"]
    same_wrong = (df[cols[0]] == df[cols[1]]) & (df[cols[1]] == df[cols[2]]) & (df[cols[0]] != df["true"])
    wrong = df[same_wrong]
    logger.info("consistently wrong (same label in all 3 seeds): %d of %d", len(wrong), len(df))
    pick = wrong.sample(min(10, len(wrong)), random_state=SEED)
    pick = pick[["filepath", "actor_id", "true", cols[0]]].rename(columns={cols[0]: "predicted"})
    pick.to_csv(RESULTS_DIR / f"errors_to_listen{sfx}.csv", index=False)
    print("\nto listen to:")
    print(pick.to_string(index=False))


if __name__ == "__main__":
    main()
