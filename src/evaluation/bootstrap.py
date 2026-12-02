import argparse
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.config import DATASET_PATHS, RESULTS_DIR, SEED, UNIFIED_LABELS, setup_logging
from src.models.baseline import suffix

logger = logging.getLogger(__name__)

N_BOOT = 1000
BASE_PAIRS = [("cnn_noaug", "svm"), ("cnn_specaug", "svm"), ("cnn_noaug", "rf"),
              ("cnn_specaug", "rf"), ("svm", "rf"), ("cnn_specaug", "cnn_noaug")]


def make_groups(dataset: str) -> dict:
    #a group is scored as the mean F1 over its seeds
    sfx = suffix(dataset)
    groups = {f"svm{sfx}": [f"svm{sfx}"], f"rf{sfx}": [f"rf{sfx}"]}
    for variant in ("noaug", "specaug"):
        groups[f"cnn_{variant}{sfx}"] = [f"cnn_{variant}{sfx}{s}" for s in ("", "_s1", "_s2")]
    return groups


def make_pairs(dataset: str) -> list:
    sfx = suffix(dataset)
    return [(a + sfx, b + sfx) for a, b in BASE_PAIRS]


def output_tag(dataset: str, subset: str, by_actor: bool = False) -> str:
    #"" for the old RAVDESS-only files, e.g. "_combined_ravdess" for a subset of combined
    return (suffix(dataset) + ("" if subset == "all" else f"_{subset}")
            + ("_by_actor" if by_actor else ""))

def load_predictions(dataset: str, subset: str) -> pd.DataFrame:
    df = pd.read_csv(RESULTS_DIR / f"test_predictions{suffix(dataset)}.csv")
    if subset != "all":
        df = df[df["dataset"] == subset].reset_index(drop=True)
    return df


def f1_macro(true: np.ndarray, pred: np.ndarray) -> float:
    return f1_score(true, pred, labels=UNIFIED_LABELS, average="macro", zero_division=0)


def group_score(cols: list, true: np.ndarray, preds: dict, idx: np.ndarray) -> float:
    return float(np.mean([f1_macro(true[idx], preds[c][idx]) for c in cols]))


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Bootstrap CIs for the test set")
    parser.add_argument("--dataset", choices=list(DATASET_PATHS), default="ravdess")
    parser.add_argument("--subset", choices=["all", "ravdess", "cremad"], default="all")
    parser.add_argument("--by-actor", action="store_true", help="resample actors instead of recordings")
    args = parser.parse_args()

    groups, pairs = make_groups(args.dataset), make_pairs(args.dataset)
    tag = output_tag(args.dataset, args.subset, args.by_actor)
    df = load_predictions(args.dataset, args.subset)
    true = df["true"].to_numpy()
    preds = {c: df[c].to_numpy() for cols in groups.values() for c in cols}
    n = len(df)
    #recording indices of each actor, for the actor-level bootstrap
    actors = df["actor_id"].to_numpy()
    by_actor = {a: np.flatnonzero(actors == a) for a in np.unique(actors)}
    actor_ids = list(by_actor)

    full = np.arange(n)
    point = {g: group_score(cols, true, preds, full) for g, cols in groups.items()}

    rng = np.random.default_rng(SEED)
    boot = {g: np.empty(N_BOOT) for g in groups}
    for b in range(N_BOOT):
        if args.by_actor:    #draw whole actors with replacement
            picked = rng.integers(0, len(actor_ids), len(actor_ids))
            idx = np.concatenate([by_actor[actor_ids[k]] for k in picked])
        else:
            idx = rng.integers(0, n, n)    #same resample for every model, so differences are paired

        for g, cols in groups.items():
            boot[g][b] = group_score(cols, true, preds, idx)

    rows = [{"model": g, "f1_macro": point[g], "ci_low": np.percentile(boot[g], 2.5),
             "ci_high": np.percentile(boot[g], 97.5)} for g in groups]
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / f"test_bootstrap{tag}.csv", index=False)
    print(table.round(3).to_string(index=False))

    diffs = []
    for a, b in pairs:
        d = boot[a] - boot[b]
        lo, hi = np.percentile(d, [2.5, 97.5])
        diffs.append({"pair": f"{a} - {b}", "diff": point[a] - point[b], "ci_low": lo, "ci_high": hi,
                      "zero_inside": bool(lo <= 0 <= hi)})
    diff_table = pd.DataFrame(diffs)
    diff_table.to_csv(RESULTS_DIR / f"test_bootstrap_diffs{tag}.csv", index=False)
    print(diff_table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
