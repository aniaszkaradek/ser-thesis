import torch
from torch import nn

from src.config import UNIFIED_LABELS


def conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class EmotionCNN(nn.Module):
    def __init__(self, n_classes: int = len(UNIFIED_LABELS), dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
            nn.AdaptiveAvgPool2d((1, 1)),    #any input size -> (256, 1, 1)
            nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(256, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))    #raw scores (logits), no softmax


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main() -> None:
    model = EmotionCNN()
    out = model(torch.randn(32, 1, 64, 188))
    print("output:", out.shape)
    print("parameters:", count_parameters(model))
    print("longer input:", model(torch.randn(2, 1, 64, 300)).shape)


if __name__ == "__main__":
    main()
