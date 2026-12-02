import argparse
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.config import FEATURES_DIR, RESULTS_DIR, UNIFIED_LABELS, setup_logging
from src.evaluation.bootstrap import make_groups
from src.evaluation.test_eval import model_names, predict_cnn, predict_sklearn

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Evaluate all models on a foreign-language dataset")
    parser.add_argument("--target", choices=["emodb", "nemo"], default="emodb")
    args = parser.parse_args()

    features_dir = FEATURES_DIR.parent / f"features_{args.target}"
    tab = pd.read_parquet(features_dir / "tabular.parquet")
    specs = np.load(features_dir / "melspec.npy")
    assert len(tab) == len(specs), "tabular and melspec rows are not aligned"
    logger.info("%s recordings: %d, speakers: %d", args.target, len(tab), tab["actor_id"].nunique())

    #nothing here is tuned on the target set, it is used for evaluation only
    preds = tab[["filepath", "dataset", "actor_id", "emotion"]].rename(columns={"emotion": "true"})
    for trained_on in ("ravdess", "combined"):
        sklearn_models, cnn_models = model_names(trained_on)
        for name, filename in sklearn_models.items():
            preds[name] = predict_sklearn(filename, tab)
        for name in cnn_models:
            preds[name] = predict_cnn(name, specs)
    preds.to_csv(RESULTS_DIR / f"{args.target}_predictions.csv", index=False)

    #F1 is averaged over the classes present in the target set (nEMO has no disgust)
    labels = [e for e in UNIFIED_LABELS if e in set(preds["true"])]
    logger.info("classes used for F1 macro: %s", labels)

    rows = []
    for trained_on in ("ravdess", "combined"):
        for group, cols in make_groups(trained_on).items():
            f1 = [f1_score(preds["true"], preds[c], labels=labels, average="macro",
                           zero_division=0) for c in cols]
            acc = [accuracy_score(preds["true"], preds[c]) for c in cols]
            ddof = 1 if len(cols) > 1 else 0    #std over seeds only makes sense for CNN groups
            rows.append({"trained_on": trained_on, "model": group,
                         "f1_macro": np.mean(f1), "f1_std": np.std(f1, ddof=ddof),
                         "accuracy": np.mean(acc)})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / f"{args.target}_summary.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
