import argparse
import csv
import json
import logging

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import (DATASET_PATHS, MODELS_DIR, RESULTS_DIR, SEED,
                        UNIFIED_LABELS, setup_logging)
from src.data.splits import get_split_frames
from src.evaluation.metrics import evaluate

logger = logging.getLogger(__name__)

META_COLS = ["filepath", "dataset", "emotion", "actor_id"]


def suffix(dataset: str) -> str:
    #"" keeps the old RAVDESS file names, other datasets get their own names
    return "" if dataset == "ravdess" else f"_{dataset}"


def load_data(dataset: str = "ravdess"):
    features_dir, splits_path = DATASET_PATHS[dataset]
    tab = pd.read_parquet(features_dir / "tabular.parquet")
    feature_cols = [c for c in tab.columns if c not in META_COLS]
    train, val, _ = get_split_frames(tab, splits_path)  #test set is not used here
    return train, val, feature_cols


def make_svm():
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", SVC(class_weight="balanced", probability=True, random_state=SEED)),
    ])
    #linear kernel dropped: it never converged in reasonable time on the combined data
    grid = {"clf__kernel": ["rbf"], "clf__C": [1, 10, 100, 1000],
            "clf__gamma": ["scale", 0.00001, 0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01]}
    return pipe, grid

def make_rf():
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(class_weight="balanced", random_state=SEED)),
    ])
    grid = {
        "clf__n_estimators": [200, 500],
        "clf__max_depth": [5, 10, None],
        "clf__min_samples_leaf": [3, 5, 10],

    }
    return pipe, grid

def tune(pipe, grid, train, feature_cols):
    #grouped CV: one actor never lands in both fit and score folds
    search = GridSearchCV(pipe, grid, scoring="f1_macro",
                          cv=GroupKFold(n_splits=5), n_jobs=-1)
    search.fit(train[feature_cols], train["emotion"], groups=train["actor_id"])
    return search


def save_confusion_matrix(y_true, y_pred, name):
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=UNIFIED_LABELS, normalize="true",
        cmap="Blues", values_format=".2f", ax=ax)
    ax.set_title(f"{name}: validation (row-normalized)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"cm_{name}.png", dpi=150)
    plt.close(fig)


def log_to_summary(experiment, res, notes, dataset="ravdess"):
    path = RESULTS_DIR / "summary.csv"
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["experiment", "dataset", "eval_split", "accuracy",
                             "f1_macro", "f1_weighted", "notes"])
        writer.writerow([experiment, dataset, "val", round(res["accuracy"], 4),
                         round(res["f1_macro"], 4), round(res["f1_weighted"], 4), notes])


def run_model(name, pipe, grid, train, val, feature_cols, dataset="ravdess"):
    search = tune(pipe, grid, train, feature_cols)
    best = search.best_estimator_  #refitted on the whole train set
    y_pred = best.predict(val[feature_cols])
    res = evaluate(val["emotion"], y_pred)
    logger.info("%s best params: %s", name, search.best_params_)
    logger.info("%s cv f1_macro=%.3f | val accuracy=%.3f f1_macro=%.3f",
                name, search.best_score_, res["accuracy"], res["f1_macro"])
    logger.info("%s f1 per class: %s", name, res["f1_per_class"])

    #same format as train_demo, so the predictor can load it
    joblib.dump({"pipeline": best, "feature_names": feature_cols},
                MODELS_DIR / f"{name}_baseline{suffix(dataset)}.joblib")
    save_confusion_matrix(val["emotion"], y_pred, f"{name}{suffix(dataset)}")
    log_to_summary(f"{name}_tuned_231{suffix(dataset)}", res,
                   f"231 features, GroupKFold(5) grid, best={search.best_params_}, "
                   f"cv_f1={search.best_score_:.3f}", dataset)
    return {"best_params": search.best_params_,
            "cv_f1_macro": search.best_score_, "val": res}


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Tune SVM and Random Forest")
    parser.add_argument("--dataset", choices=list(DATASET_PATHS), default="ravdess")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    train, val, feature_cols = load_data(args.dataset)
    logger.info("dataset=%s train=%d val=%d features=%d", args.dataset, len(train), len(val), len(feature_cols))

    out = {}
    for name, (pipe, grid) in {"svm": make_svm(), "rf": make_rf()}.items():
        out[name] = run_model(name, pipe, grid, train, val, feature_cols, args.dataset)

    (RESULTS_DIR / f"baseline_results{suffix(args.dataset)}.json").write_text(
        json.dumps(out, indent=2, default=str), encoding="utf-8")
if __name__ == "__main__":
    main()
