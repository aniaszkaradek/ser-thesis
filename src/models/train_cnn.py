import argparse
import logging
import time
import matplotlib
matplotlib.use("Agg")    #draw to files only, no GUI window
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.config import DATASET_PATHS, MODELS_DIR, RESULTS_DIR, SEED, UNIFIED_LABELS, set_seed, setup_logging
from src.evaluation.metrics import evaluate
from src.models.baseline import log_to_summary
from src.models.cnn import EmotionCNN, count_parameters
from src.models.dataset import make_loaders

logger = logging.getLogger(__name__)


def class_weights(labels: np.ndarray) -> torch.Tensor:
    counts = np.bincount(labels, minlength=len(UNIFIED_LABELS))
    weights = counts.sum() / (len(counts) * counts)    #same formula as sklearn "balanced"
    return torch.tensor(weights, dtype=torch.float32)


def train_epoch(model, loader, loss_fn, optimizer) -> float:
    model.train()
    total = 0.0
    for x, y in loader:
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
    return total / len(loader.dataset)


@torch.no_grad()
def predict_loader(model, loader, loss_fn):
    model.eval()
    total, true, pred = 0.0, [], []
    for x, y in loader:
        logits = model(x)
        total += loss_fn(logits, y).item() * len(y)
        true.append(y.numpy())
        pred.append(logits.argmax(dim=1).numpy())
    names = np.array(UNIFIED_LABELS)    #evaluate() works on emotion names
    return total / len(loader.dataset), names[np.concatenate(true)], names[np.concatenate(pred)]


def fit(model, train_loader, val_loader, loss_fn, stats, epochs=80, lr=1e-3, patience=15,
        ckpt_path=MODELS_DIR / "cnn.pt"):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    #halve the learning rate when val F1 stops improving
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    best_f1, best_epoch, history = -1.0, 0, []

    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        train_loss = train_epoch(model, train_loader, loss_fn, optimizer)
        val_loss, y_true, y_pred = predict_loader(model, val_loader, loss_fn)
        f1 = evaluate(y_true, y_pred)["f1_macro"]
        scheduler.step(f1)

        seconds = time.perf_counter() - start
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_f1": f1, "lr": optimizer.param_groups[0]["lr"], "seconds": seconds})
        logger.info("epoch %d | train loss %.3f | val loss %.3f | val f1 %.3f | %.1fs",
                    epoch, train_loss, val_loss, f1, seconds)

        if f1 > best_f1:    #early stopping watches F1, not loss
            best_f1, best_epoch = f1, epoch
            torch.save({"state_dict": model.state_dict(), **stats}, ckpt_path)
        elif epoch - best_epoch >= patience:
            logger.info("early stopping at epoch %d (best: %d)", epoch, best_epoch)
            break

    model.load_state_dict(torch.load(ckpt_path)["state_dict"])    #back to the best weights
    return pd.DataFrame(history), best_epoch


def plot_curves(history: pd.DataFrame, best_epoch: int, path) -> None:
    fig, (ax_loss, ax_f1) = plt.subplots(1, 2, figsize=(11, 4))
    ax_loss.plot(history["epoch"], history["train_loss"], label="train")
    ax_loss.plot(history["epoch"], history["val_loss"], label="val")
    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("loss")
    ax_loss.legend()
    ax_f1.plot(history["epoch"], history["val_f1"], color="tab:green")
    ax_f1.axvline(best_epoch, color="gray", linestyle="--", label=f"best epoch {best_epoch}")
    ax_f1.set_xlabel("epoch")
    ax_f1.set_ylabel("val F1 macro")
    ax_f1.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the mel-spectrogram CNN")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--augment", action="store_true", help="SpecAugment on the train set")
    parser.add_argument("--run-name", default="cnn")
    parser.add_argument("--dataset", choices=list(DATASET_PATHS), default="ravdess")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    setup_logging()
    set_seed(args.seed)
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    train_loader, val_loader, stats = make_loaders(args.batch_size, args.augment, args.dataset)


    model = EmotionCNN()
    logger.info("run %s | parameters: %d | augment: %s", args.run_name,
                count_parameters(model), args.augment)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(train_loader.dataset.labels))

    history, best_epoch = fit(model, train_loader, val_loader, loss_fn, stats,
                              epochs=args.epochs, lr=args.lr,
                              ckpt_path=MODELS_DIR / f"{args.run_name}.pt")
    history.to_csv(RESULTS_DIR / f"{args.run_name}_training_log.csv", index=False)
    plot_curves(history, best_epoch, RESULTS_DIR / f"{args.run_name}_learning_curves.png")

    _, y_true, y_pred = predict_loader(model, val_loader, loss_fn)
    res = evaluate(y_true, y_pred)
    logger.info("best epoch %d | val accuracy %.3f | val f1_macro %.3f",
                best_epoch, res["accuracy"], res["f1_macro"])
    logger.info("f1 per class: %s", res["f1_per_class"])
    log_to_summary(args.run_name, res,
                   f"CNN 4 conv blocks, augment={args.augment}, seed={args.seed}, "
                   f"lr={args.lr}, best epoch {best_epoch}, early stopping on val F1",
                   args.dataset)


if __name__ == "__main__":
    main()
