import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import DATASET_PATHS, LABEL_TO_IDX, RESULTS_DIR
from src.data.splits import load_splits

def spec_augment(x: np.ndarray, max_freq: int = 8, max_time: int = 20, n_masks: int = 2) -> np.ndarray:
    #x is a normalized (n_mels, n_frames) spectrogram, so 0.0 equals the mean level
    n_mels, n_frames = x.shape
    for _ in range(np.random.randint(1, n_masks + 1)):      #1-2 frequency bands
        width = np.random.randint(1, max_freq + 1)
        start = np.random.randint(0, n_mels - width + 1)
        x[start:start + width, :] = 0.0
    for _ in range(np.random.randint(1, n_masks + 1)):      #1-2 time bands
        width = np.random.randint(1, max_time + 1)
        start = np.random.randint(0, n_frames - width + 1)
        x[:, start:start + width] = 0.0
    return x

class MelSpecDataset(Dataset):
    def __init__(self, specs, labels, mean, std, augment=False):
        self.specs = specs        #(N, 64, T) float32, in dB
        self.labels = labels      #(N,) int class indices
        self.mean = mean          #statistics computed on the train set only
        self.std = std
        self.augment = augment    #True only for the train set 

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = (self.specs[i] - self.mean) / self.std
        if self.augment:
            x = spec_augment(x)
        x = torch.from_numpy(x).unsqueeze(0)    #add channel axis: (1, 64, T)
        return x, int(self.labels[i])



def make_loaders(batch_size: int = 32, augment: bool = False, dataset: str = "ravdess"):
    features_dir, splits_path = DATASET_PATHS[dataset]
    specs = np.load(features_dir / "melspec.npy")
    #same row order as melspec.npy
    meta = pd.read_parquet(features_dir / "tabular.parquet", columns=["emotion", "actor_id"])
    labels = meta["emotion"].map(LABEL_TO_IDX).to_numpy()

    splits = load_splits(splits_path)
    masks = {name: meta["actor_id"].isin(splits[name]).to_numpy() for name in ("train", "val")}

    train_specs = specs[masks["train"]]
    mean, std = float(train_specs.mean()), float(train_specs.std())

    train_ds = MelSpecDataset(train_specs, labels[masks["train"]], mean, std, augment=augment)
    val_ds = MelSpecDataset(specs[masks["val"]], labels[masks["val"]], mean, std)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, {"mean": mean, "std": std}

def plot_augment_example() -> None:
    train_loader, _, _ = make_loaders(augment=True)
    ds = train_loader.dataset
    plain = (ds.specs[0] - ds.mean) / ds.std
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    for ax, img, title in zip(axes, (plain, ds[0][0][0].numpy()), ("original", "SpecAugment")):
        ax.imshow(img, origin="lower", aspect="auto", cmap="magma")
        ax.set_title(title)
        ax.set_xlabel("frame")
        ax.set_ylabel("mel band")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "specaugment_example.png", dpi=150)
    plt.close(fig)


def main() -> None:
    train_loader, val_loader, stats = make_loaders(augment=True)
    print("stats:", stats)
    print("train batches:", len(train_loader), "val batches:", len(val_loader))
    x, y = next(iter(train_loader))
    print("batch:", x.shape, y.shape, y.dtype)

    ds = train_loader.dataset
    print("train augmented, two reads differ:", not np.allclose(ds[0][0].numpy(), ds[0][0].numpy()))
    print("val is augmented:", val_loader.dataset.augment)
    plot_augment_example()


if __name__ == "__main__":
    main()