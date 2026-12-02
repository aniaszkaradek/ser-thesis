import argparse
import json
import logging

import joblib
import numpy as np
import pandas as pd
import torch

from src.config import DATASET_PATHS, MODELS_DIR, RESULTS_DIR, UNIFIED_LABELS, setup_logging
from src.data.splits import load_splits
from src.evaluation.metrics import evaluate
from src.models.baseline import suffix
from src.models.cnn import EmotionCNN

logger = logging.getLogger(__name__)


def model_names(dataset: str):
    #same naming rule as in baseline.py / train_cnn.py: "" for ravdess, "_combined" otherwise
    sfx = suffix(dataset)
    sklearn_models = {f"{m}{sfx}": f"{m}_baseline{sfx}.joblib" for m in ("svm", "rf")}
    cnn_models = [f"cnn_{v}{sfx}{s}" for v in ("noaug", "specaug") for s in ("", "_s1", "_s2")]
    return sklearn_models, cnn_models


def load_test_data(dataset: str):
    features_dir, splits_path = DATASET_PATHS[dataset]
    tab = pd.read_parquet(features_dir / "tabular.parquet")
    specs = np.load(features_dir / "melspec.npy")
    assert len(tab) == len(specs), "tabular and melspec rows are not aligned"

    splits = load_splits(splits_path)
    assert not splits["test"] & (splits["train"] | splits["val"]), "test actors leak into train/val"
    mask = tab["actor_id"].isin(splits["test"]).to_numpy()    #same mask for both arrays
    return tab[mask].reset_index(drop=True), specs[mask]


def predict_sklearn(filename: str, tab: pd.DataFrame) -> np.ndarray:
    artifact = joblib.load(MODELS_DIR / filename)
    return artifact["pipeline"].predict(tab[artifact["feature_names"]])


@torch.no_grad()
def predict_cnn(name: str, specs: np.ndarray, batch_size: int = 32) -> np.ndarray:
    artifact = torch.load(MODELS_DIR / f"{name}.pt", map_location="cpu")
    model = EmotionCNN()
    model.load_state_dict(artifact["state_dict"])
    model.eval()

    x = torch.from_numpy((specs - artifact["mean"]) / artifact["std"]).float().unsqueeze(1)
    idx = [model(x[i:i + batch_size]).argmax(dim=1) for i in range(0, len(x), batch_size)]
    return np.array(UNIFIED_LABELS)[torch.cat(idx).numpy()]


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="One-time evaluation on the test set")
    parser.add_argument("--dataset", choices=list(DATASET_PATHS), default="ravdess")
    parser.add_argument("--force", action="store_true", help="overwrite existing test predictions")
    args = parser.parse_args()

    sfx = suffix(args.dataset)
    predictions_csv = RESULTS_DIR / f"test_predictions{sfx}.csv"
    metrics_json = RESULTS_DIR / f"test_metrics{sfx}.json"
    by_dataset_json = RESULTS_DIR / f"test_metrics{sfx}_by_dataset.json"
    if predictions_csv.exists() and not args.force:
        raise SystemExit(f"{predictions_csv.name} already exists. The test set is used once.")

    sklearn_models, cnn_models = model_names(args.dataset)
    tab, specs = load_test_data(args.dataset)
    logger.info("test recordings: %d, actors: %d", len(tab), tab["actor_id"].nunique())

    preds = tab[["filepath", "dataset", "actor_id", "emotion"]].rename(columns={"emotion": "true"})
    for name, filename in sklearn_models.items():
        preds[name] = predict_sklearn(filename, tab)
    for name in cnn_models:
        preds[name] = predict_cnn(name, specs)

    names = [*sklearn_models, *cnn_models]
    metrics = {name: evaluate(preds["true"], preds[name]) for name in names}
    for name, m in metrics.items():
        logger.info("%-22s acc %.3f | f1 macro %.3f | f1 weighted %.3f",
                    name, m["accuracy"], m["f1_macro"], m["f1_weighted"])

    #combined test set mixes datasets, so also report each dataset on its own
    by_dataset = {}
    for ds, part in preds.groupby("dataset"):
        by_dataset[ds] = {name: evaluate(part["true"], part[name]) for name in names}
        for name in names:
            m = by_dataset[ds][name]
            logger.info("[%s n=%d] %-22s acc %.3f | f1 macro %.3f",
                        ds, len(part), name, m["accuracy"], m["f1_macro"])

    preds.to_csv(predictions_csv, index=False)
    metrics_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    by_dataset_json.write_text(json.dumps(by_dataset, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
