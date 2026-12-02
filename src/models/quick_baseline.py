import csv
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import INDEX_CSV, PROCESSED_DIR, RESULTS_DIR, SAMPLE_RATE
from src.data.preprocess import processed_path
from src.data.splits import load_splits
from src.features.extractors import extract_mfcc_stats

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.evaluation.metrics import evaluate

def main() -> None:
    #index.csv is the list of all recordings with their labels
    df = pd.read_csv(INDEX_CSV)

    #features from preprocessed recordings (3s, normalized loudness)
    X = np.stack([
        extract_mfcc_stats(np.load(processed_path(row.dataset, row.filepath)), SAMPLE_RATE)
        for row in tqdm(df.itertuples(), total=len(df), desc="MFCC")
    ])

    #labels: the emotion name for every row of X 
    y = df["emotion"].to_numpy()

    #split comes from splits.csv
    splits = load_splits()
    split = df["actor_id"].map(lambda a: next(name for name, actors in splits.items() if a in actors)).to_numpy()

    #boolean masks: True where the row belongs to that split
    train_mask = split == "train"
    val_mask = split == "val"

    # scaler learns mean/std from TRAIN rows only, then is applied to val
    scaler = StandardScaler().fit(X[train_mask])
    X_train = scaler.transform(X[train_mask])
    X_val = scaler.transform(X[val_mask])

    # train SVM with default settings
    clf = SVC(kernel="rbf").fit(X_train, y[train_mask])
    y_pred = clf.predict(X_val)

    results = evaluate(y[val_mask], y_pred)
    print("accuracy:", round(results["accuracy"], 3))
    print("f1_macro:", round(results["f1_macro"], 3))
    print("f1 per class:", results["f1_per_class"])

    #append one row to the experiment log
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / "summary.csv"
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["experiment", "dataset", "eval_split", "accuracy", "f1_macro", "f1_weighted", "notes"])
        writer.writerow([
            "svm_mfcc26_preprocessed", "ravdess", "val",
            round(results["accuracy"], 4), round(results["f1_macro"], 4), round(results["f1_weighted"], 4),
            "MFCC13 mean+std, default SVC rbf, preprocessed audio, splits.csv 16/4/4 actors",
        ])

if __name__ == "__main__":
    main()
