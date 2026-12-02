import numpy as np
import pandas as pd
import argparse
from sklearn.metrics import precision_recall_fscore_support

from src.config import RESULTS_DIR, UNIFIED_LABELS
from src.evaluation.bootstrap import make_groups


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=["emodb", "nemo"], default="emodb")
    args = parser.parse_args()
    df = pd.read_csv(RESULTS_DIR / f"{args.target}_predictions.csv")

    f1_rows, share_rows = {}, {"TRUE": [(df["true"] == e).mean() for e in UNIFIED_LABELS]}
    for trained_on in ("ravdess", "combined"):
        for group, cols in make_groups(trained_on).items():
            #CNN groups are averaged over the 3 seeds
            f1s = [precision_recall_fscore_support(df["true"], df[c], labels=UNIFIED_LABELS,
                                                   zero_division=0)[2] for c in cols]
            f1_rows[group] = np.mean(f1s, axis=0)
            share_rows[group] = np.mean([[(df[c] == e).mean() for e in UNIFIED_LABELS]
                                         for c in cols], axis=0)
    print("F1 per class:")
    print(pd.DataFrame(f1_rows, index=UNIFIED_LABELS).round(2).to_string())
    print("\nShare of predicted class (TRUE = real class shares):")
    print(pd.DataFrame(share_rows, index=UNIFIED_LABELS).round(2).to_string())


if __name__ == "__main__":
    main()
