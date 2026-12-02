import logging

import matplotlib
matplotlib.use("Agg")    #draw to files only, no GUI window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (EMOTION_COLORS, INDEX_COMBINED_CSV, INDEX_CSV, LABELS_PL, RESULTS_DIR,
                        UNIFIED_LABELS, setup_logging)
from src.evaluation.bootstrap import load_predictions, make_groups
from src.evaluation.test_report import group_stats
from src.models.baseline import suffix

logger = logging.getLogger(__name__)

MODEL_PL = {"svm": "SVM", "rf": "Random Forest",
            "cnn_noaug": "CNN bez augmentacji", "cnn_specaug": "CNN ze SpecAugment"}
TRAIN_PL = {"ravdess": "RAVDESS", "combined": "RAVDESS + CREMA-D"}
#test-set CIs: (trained on, evaluated on) -> file made by bootstrap.py
CI_FILES = {("ravdess", "ravdess"): "test_bootstrap_by_actor.csv",
            ("combined", "ravdess"): "test_bootstrap_combined_ravdess_by_actor.csv",
            ("combined", "cremad"): "test_bootstrap_combined_cremad_by_actor.csv"}

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]    #blue, orange, aqua, yellow (fixed order)
SURFACE, INK, INK_2, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"


def val_scores(summary: pd.DataFrame, group: str, sfx: str) -> tuple[float, float]:
    #CNN: mean and std over 3 seeds; SVM and RF: one tuned model
    if group.startswith("cnn"):
        names = [group, f"{group}_s1", f"{group}_s2"]
    else:
        names = [f"{group.removesuffix(sfx)}_tuned_231{sfx}"]
    vals = summary.set_index("experiment").loc[names, "f1_macro"]
    return float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0


def build_table() -> pd.DataFrame:
    summary = pd.read_csv(RESULTS_DIR / "summary.csv")
    cis = {key: pd.read_csv(RESULTS_DIR / f).set_index("model") for key, f in CI_FILES.items()}
    foreign = {name: pd.read_csv(RESULTS_DIR / f"{name}_summary.csv").set_index("model")
               for name in ("emodb", "nemo")}

    rows = []
    for trained_on in ("ravdess", "combined"):
        sfx = suffix(trained_on)
        for group in make_groups(trained_on):
            val, val_std = val_scores(summary, group, sfx)
            row = {"trained_on": trained_on, "model": group.removesuffix(sfx),
                   "val_f1": val, "val_std": val_std}
            for part in ("ravdess", "cremad"):
                if (trained_on, part) in cis:
                    r = cis[(trained_on, part)].loc[group]
                    row.update({f"test_{part}_f1": r["f1_macro"],
                                f"test_{part}_lo": r["ci_low"], f"test_{part}_hi": r["ci_high"]})
            for name, table in foreign.items():
                row.update({f"{name}_f1": table.loc[group, "f1_macro"],
                            f"{name}_std": table.loc[group, "f1_std"]})
            rows.append(row)
    return pd.DataFrame(rows)


def pm(mean: float, std: float) -> str:
    return f"{mean:.3f} ± {std:.3f}" if std > 0 else f"{mean:.3f}"


def with_ci(row: pd.Series, part: str) -> str:
    f1 = row.get(f"test_{part}_f1", np.nan)
    if pd.isna(f1):
        return "–"
    return f"{f1:.3f} [{row[f'test_{part}_lo']:.3f}; {row[f'test_{part}_hi']:.3f}]"


def formatted(table: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Trenowane na": table["trained_on"].map(TRAIN_PL),
        "Model": table["model"].map(MODEL_PL),
        "Walidacja F1": [pm(r.val_f1, r.val_std) for r in table.itertuples()],
        "Test RAVDESS F1 [95% CI]": [with_ci(r, "ravdess") for _, r in table.iterrows()],
        "Test CREMA-D F1 [95% CI]": [with_ci(r, "cremad") for _, r in table.iterrows()],
        "EMO-DB F1": [pm(r.emodb_f1, r.emodb_std) for r in table.itertuples()],
        "nEMO F1": [pm(r.nemo_f1, r.nemo_std) for r in table.itertuples()],
    })


def to_markdown(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(row) + " |" for row in df.astype(str).itertuples(index=False)]
    return "\n".join(lines) + "\n"


def to_latex(df: pd.DataFrame) -> str:
    esc = lambda s: s.replace("±", r"$\pm$").replace("%", r"\%").replace("&", r"\&")
    lines = [r"\begin{tabular}{ll" + "c" * (len(df.columns) - 2) + "}", r"\hline",
             " & ".join(esc(c) for c in df.columns) + r" \\", r"\hline"]
    lines += [" & ".join(esc(v) for v in row) + r" \\" for row in df.astype(str).itertuples(index=False)]
    lines += [r"\hline", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def plot_per_class() -> None:
    #both panels use the same 176 RAVDESS test recordings, so the models are comparable
    sources = {"ravdess": "test_per_class.csv", "combined": "test_per_class_combined_ravdess.csv"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, facecolor=SURFACE)
    x, width = np.arange(len(UNIFIED_LABELS)), 0.2

    for ax, (trained_on, filename) in zip(axes, sources.items()):
        data = pd.read_csv(RESULTS_DIR / filename)
        for i, base in enumerate(MODEL_PL):
            f1 = data[data["model"] == base + suffix(trained_on)].set_index("emotion").loc[UNIFIED_LABELS, "f1"]
            ax.bar(x + (i - 1.5) * width, f1.to_numpy(), width, color=SERIES[i],
                   edgecolor=SURFACE, linewidth=1.5, label=MODEL_PL[base])    #surface gap between bars
        ax.set_facecolor(SURFACE)
        ax.set_title(f"Trenowane na: {TRAIN_PL[trained_on]}", color=INK, fontsize=11)
        ax.set_xticks(x, [LABELS_PL[e] for e in UNIFIED_LABELS])
        ax.set_ylim(0, 1)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.tick_params(colors=INK_2, length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
    axes[0].set_ylabel("F1 (CNN: średnia z 3 ziaren)", color=INK_2)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.04), ncol=4,
               frameon=False, labelcolor=INK_2)
    fig.text(0.5, 0.005, "Ocena na 176 nagraniach testowych RAVDESS (4 aktorów); modele z prawego panelu "
             "uczone też na CREMA-D, ale oceniane tylko na RAVDESS", ha="center", color=INK_2, fontsize=9)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(RESULTS_DIR / "f1_per_class_comparison.png", dpi=300, facecolor=SURFACE)
    plt.close(fig)

def plot_per_class_cremad() -> None:
    #models trained on RAVDESS + CREMA-D, evaluated on the CREMA-D test recordings only
    data = pd.read_csv(RESULTS_DIR / "test_per_class_combined_cremad.csv")
    fig, ax = plt.subplots(figsize=(8, 4.8), facecolor=SURFACE)
    x, width = np.arange(len(UNIFIED_LABELS)), 0.2

    for i, base in enumerate(MODEL_PL):
        f1 = data[data["model"] == base + suffix("combined")].set_index("emotion").loc[UNIFIED_LABELS, "f1"]
        ax.bar(x + (i - 1.5) * width, f1.to_numpy(), width, color=SERIES[i],
               edgecolor=SURFACE, linewidth=1.5, label=MODEL_PL[base])    #surface gap between bars
    ax.set_facecolor(SURFACE)
    ax.set_title(f"Trenowane na: {TRAIN_PL['combined']}", color=INK, fontsize=11)
    ax.set_xticks(x, [LABELS_PL[e] for e in UNIFIED_LABELS])
    ax.set_ylim(0, 1)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.tick_params(colors=INK_2, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.set_ylabel("F1 (CNN: średnia z 3 ziaren)", color=INK_2)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.05), ncol=2,
               frameon=False, labelcolor=INK_2)
    fig.text(0.5, 0.005, "Ocena na 1147 nagraniach testowych CREMA-D (14 aktorów)",
             ha="center", color=INK_2, fontsize=9)
    fig.tight_layout(rect=(0, 0.18, 1, 1))
    fig.savefig(RESULTS_DIR / "f1_per_class_cremad.png", dpi=300, facecolor=SURFACE)
    plt.close(fig)


def plot_confusion_grid() -> None:
    #same 176 RAVDESS test recordings in both rows; CNN matrices are summed over the 3 seeds
    fig, axes = plt.subplots(2, 4, figsize=(15, 8.4), facecolor=SURFACE)
    names = [LABELS_PL[e] for e in UNIFIED_LABELS]
    for r, (row, (trained_on, subset)) in enumerate(zip(axes, (("ravdess", "all"), ("combined", "ravdess")))):
        df = load_predictions(trained_on, subset)
        for c, (ax, (group, cols)) in enumerate(zip(row, make_groups(trained_on).items())):
            cm = group_stats(df, cols)[0]
            norm = cm / cm.sum(axis=1, keepdims=True)    #each row sums to 1
            ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            for i, j in np.ndindex(norm.shape):
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.5 else INK)
            ax.set_xticks(range(len(names)), names, rotation=45, ha="right", color=INK_2, fontsize=8)
            ax.set_yticks(range(len(names)), names, color=INK_2, fontsize=8)
            ax.set_title(f"{MODEL_PL[group.removesuffix(suffix(trained_on))]}\n"
                         f"(trenowany na: {TRAIN_PL[trained_on]})", color=INK, fontsize=10)
            if c == 0:
                ax.set_ylabel("Prawdziwa emocja", color=INK_2)
            if r == 1:
                ax.set_xlabel("Przewidziana emocja", color=INK_2)
    fig.text(0.5, 0.005, "176 nagrań testowych RAVDESS; macierze znormalizowane wierszami "
             "(udział prawdziwej klasy); CNN: suma z 3 ziaren", ha="center", color=INK_2, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(RESULTS_DIR / "confusion_grid.png", dpi=300, facecolor=SURFACE)
    plt.close(fig)

CORPORA = [("ravdess", "RAVDESS (angielski)"), ("cremad", "CREMA-D (angielski)"),
           ("emodb", "EMO-DB (niemiecki)"), ("nemo", "nEMO (polski)")]


def load_corpus_indexes() -> dict:
    #only recordings with a unified label, i.e. the ones used in the experiments
    combined = pd.read_csv(INDEX_COMBINED_CSV)
    return {"ravdess": pd.read_csv(INDEX_CSV),
            "cremad": combined[combined["dataset"] == "cremad"],
            "emodb": pd.read_csv(INDEX_CSV.parent / "index_emodb.csv"),
            "nemo": pd.read_csv(INDEX_CSV.parent / "index_nemo.csv")}


def plot_corpora() -> None:
    indexes = load_corpus_indexes()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), facecolor=SURFACE)
    x = np.arange(len(UNIFIED_LABELS))

    for ax, (key, title) in zip(axes.flat, CORPORA):
        counts = indexes[key]["emotion"].value_counts().reindex(UNIFIED_LABELS, fill_value=0)
        bars = ax.bar(x, counts.to_numpy(), width=0.65, color=[EMOTION_COLORS[e] for e in UNIFIED_LABELS])
        ax.bar_label(bars, padding=2, color=INK_2, fontsize=9)    #six bars per panel, so every value is labelled
        ax.set_facecolor(SURFACE)
        ax.set_title(f"{title}, razem {counts.sum()} nagrań", color=INK, fontsize=11)
        ax.set_xticks(x, [LABELS_PL[e] for e in UNIFIED_LABELS])
        ax.set_ylim(0, counts.max() * 1.15)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.tick_params(colors=INK_2, length=0, labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
    for ax in axes[:, 0]:
        ax.set_ylabel("Liczba nagrań", color=INK_2)

    fig.text(0.5, 0.005, "Uwzględniono nagrania z jedną z sześciu etykiet użytych w pracy (pominięto m.in. nudę w EMO-DB "
             "i zaskoczenie w nEMO). Skale osi pionowych różnią się między panelami.",
             ha="center", color=INK_2, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(RESULTS_DIR / "rozklad_klas_korpusy.png", dpi=300, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    setup_logging()
    table = build_table()
    table.to_csv(RESULTS_DIR / "summary_final.csv", index=False)
    nice = formatted(table)
    (RESULTS_DIR / "summary_final.md").write_text(to_markdown(nice), encoding="utf-8")
    (RESULTS_DIR / "summary_final.tex").write_text(to_latex(nice), encoding="utf-8")
    print(to_markdown(nice))
    plot_per_class()
    plot_confusion_grid()
    plot_per_class_cremad()
    plot_corpora()



if __name__ == "__main__":
    main()
