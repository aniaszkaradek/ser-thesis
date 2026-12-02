import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import FEATURES_DIR, MODELS_DIR, SEED, setup_logging
from src.data.splits import get_split_frames
from src.evaluation.metrics import evaluate
import logging

logger = logging.getLogger(__name__)

META_COLS = ["filepath", "dataset", "emotion", "actor_id"]


def main() -> None:
    setup_logging()
    tab = pd.read_parquet(FEATURES_DIR/"tabular.parquet")
    feature_cols = [c for c in tab.columns if c not in META_COLS]
    train, val, _ = get_split_frames(tab) #not test set

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", probability=True, random_state=SEED)),  #probability
    ])
    pipe.fit(train[feature_cols], train["emotion"])

    results = evaluate(val["emotion"], pipe.predict(val[feature_cols]))
    logger.info("val accuracy=%.3f f1_macro=%.3f", results["accuracy"], results["f1_macro"])

    MODELS_DIR.mkdir(exist_ok=True)
    path = MODELS_DIR / "svm_demo.joblib"
    #feature_names lets the predictor check that features come in the same order
    joblib.dump({"pipeline": pipe, "feature_names": feature_cols}, path)
    logger.info("Saved %s", path)


if __name__ == "__main__":
    main()
