import argparse
import logging

import matplotlib
matplotlib.use("Agg")    #draw to files only, no GUI window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.config import DATASET_PATHS, LABELS_PL, RESULTS_DIR, UNIFIED_LABELS, setup_logging
from src.evaluation.bootstrap import load_predictions, make_groups, output_tag
from src.models.baseline import suffix

logger = logging.getLogger(__name__)

TITLES = {"svm": "SVM", "rf": "Random Forest",
          "cnn_noaug": "CNN bez augmentacji (3 seedy)", "cnn_specaug": "CNN ze SpecAugment (3 seedy)"}


def group_stats(df: pd.DataFrame, cols: list):
    #CNN groups: confusion matrices are summed over seeds, P/R/F1 are averaged over seeds
    cm = np.zeros((len(UNIFIED_LABELS), len(UNIFIED_LABELS)))
    prf = []
    for col in cols:
        cm += confusion_matrix(df["true"], df[col], labels=UNIFIED_LABELS)
        prf.append(precision_recall_fscore_support(
            df["true"], df[col], labels=UNIFIED_LABELS, zero_division=0)[:3])
    precision, recall, f1 = np.mean(prf, axis=0)
    return cm, precision, recall, f1


def plot_confusions(cms: dict, sfx: str, path) -> None:
    fig, axes = plt.subplots(1, len(cms), figsize=(5 * len(cms), 5))
    names = [LABELS_PL[e] for e in UNIFIED_LABELS]
    for ax, (group, cm) in zip(axes, cms.items()):
        norm = cm / cm.sum(axis=1, keepdims=True)    #each row sums to 1: share of true class
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(norm.shape[0]):
            for j in range(norm.shape[1]):
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center",
                        color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("Przewidziana emocja")
        ax.set_ylabel("Prawdziwa emocja")
        ax.set_title(TITLES[group.removesuffix(sfx)])
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Per-class test report")
    parser.add_argument("--dataset", choices=list(DATASET_PATHS), default="ravdess")
    parser.add_argument("--subset", choices=["all", "ravdess", "cremad"], default="all")
    args = parser.parse_args()

    groups = make_groups(args.dataset)
    tag = output_tag(args.dataset, args.subset)
    df = load_predictions(args.dataset, args.subset)
    logger.info("dataset=%s subset=%s recordings=%d", args.dataset, args.subset, len(df))

    rows, cms = [], {}
    for group, cols in groups.items():
        cm, precision, recall, f1 = group_stats(df, cols)
        cms[group] = cm
        for i, emotion in enumerate(UNIFIED_LABELS):
            rows.append({"model": group, "emotion": emotion, "precision": precision[i],
                         "recall": recall[i], "f1": f1[i]})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / f"test_per_class{tag}.csv", index=False)
    print(table.pivot(index="emotion", columns="model", values="f1").round(2).to_string())

    plot_confusions(cms, suffix(args.dataset), RESULTS_DIR / f"test_confusion_matrices{tag}.png")

    #three most frequent mistakes of each model
    for group, cm in cms.items():
        norm = cm / cm.sum(axis=1, keepdims=True)
        np.fill_diagonal(norm, 0)    #keep only the off-diagonal (mistakes)
        top = np.dstack(np.unravel_index(np.argsort(-norm, axis=None)[:3], norm.shape))[0]
        text = ", ".join(f"{UNIFIED_LABELS[i]} -> {UNIFIED_LABELS[j]} ({norm[i, j]:.0%})" for i, j in top)
        print(f"{group}: {text}")


if __name__ == "__main__":
    main()
