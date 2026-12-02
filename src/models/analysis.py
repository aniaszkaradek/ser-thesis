import logging

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from src.config import MODELS_DIR, RESULTS_DIR, setup_logging
from src.models.baseline import load_data, make_rf, make_svm, tune

logger = logging.getLogger(__name__)

def rf_importance(top_n: int = 20) -> pd.Series:
    saved = joblib.load(MODELS_DIR / "rf_baseline.joblib")
    rf = saved["pipeline"].named_steps["clf"]
    imp = pd.Series(rf.feature_importances_, index=saved["feature_names"])
    imp = imp.sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(7, 6))
    imp.head(top_n)[::-1].plot.barh(ax=ax, color="#4c72b0")  #reversed: best on top
    ax.set_xlabel("importance")
    ax.set_title(f"Random Forest: top {top_n} features")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "rf_feature_importance.png", dpi=150)
    plt.close(fig)
    return imp

def feature_group(name: str) -> str:
    #delta2 must be checked before delta, delta before plain mfcc
    if name.startswith("mfcc_delta2_"):
        return "delta2"
    if name.startswith("mfcc_delta_"):
        return "delta"
    if name.startswith("mfcc_"):
        return "mfcc"
    if name.startswith(("spectral_", "zcr_", "rms_")):
        return "spectral"
    if name.startswith(("f0_", "voiced_ratio")):
        return "f0"
    if name.startswith(("jitter", "shimmer")):
        return "jitter_shimmer"
    return "speech_rate"

def group_importance(imp: pd.Series) -> pd.DataFrame:
    groups = imp.index.map(feature_group)
    out = imp.groupby(groups).agg(["count", "sum"])
    out.columns = ["n_features", "total"]
    out["per_feature"] = out["total"] / out["n_features"]  #groups differ in size
    return out.sort_values("total", ascending=False)

ALL_GROUPS = ["mfcc", "delta", "delta2", "spectral", "f0", "jitter_shimmer", "speech_rate"]
SUBSETS = {
    "mfcc": ["mfcc"],
    "mfcc+delta": ["mfcc", "delta"],
    "mfcc+delta+delta2": ["mfcc", "delta", "delta2"],
    "no_prosody": ["mfcc", "delta", "delta2", "spectral"],
    "all": ALL_GROUPS,
    "prosody_only": ["f0", "jitter_shimmer", "speech_rate"],
}

def run_ablation() -> pd.DataFrame:
    train, _, feature_cols = load_data()  #CV on train only, val and test untouched
    rows = []
    for subset, groups in SUBSETS.items():
        cols = [c for c in feature_cols if feature_group(c) in groups]
        for model, make in (("svm", make_svm), ("rf", make_rf)):
            pipe, grid = make()
            search = tune(pipe, grid, train, cols)
            rows.append({
                "subset": subset, "n_features": len(cols), "model": model,
                "cv_f1_macro": search.best_score_,
                "cv_std": search.cv_results_["std_test_score"][search.best_index_],
            })
            logger.info("%s / %s done", subset, model)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "ablation.csv", index=False)
    return df

def main() -> None:
    setup_logging()
    imp = rf_importance()
    logger.info("top 20 features:\n%s", imp.head(20).round(4).to_string())
    logger.info("importance by group:\n%s", group_importance(imp).round(4).to_string())
    df = run_ablation()
    logger.info("ablation:\n%s", df.round(3).to_string(index=False))

if __name__ == "__main__":
    main()
