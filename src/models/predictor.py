from abc import ABC, abstractmethod
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.config import SAMPLE_RATE, UNIFIED_LABELS
from src.data.preprocess import fix_length, load_audio, peak_normalize
from src.features.extractors import extract_feature_vector, extract_melspectrogram
from src.models.cnn import EmotionCNN

MIN_DURATION_S = 0.5     #shorter recordings do not contain enough speech
SILENCE_PEAK = 1e-3      #peak amplitude below this is treated as silence


def prepare_audio(audio_path: Path) -> np.ndarray:
    y = load_audio(Path(audio_path))
    if len(y) / SAMPLE_RATE < MIN_DURATION_S:
        raise ValueError("The audio is too short.")
    if np.max(np.abs(y)) < SILENCE_PEAK:
        raise ValueError("Silent.")
    return fix_length(peak_normalize(y))    #same preprocessing as the training data


class EmotionPredictor(ABC):
    @classmethod
    def load(cls, model_path: Path) -> "EmotionPredictor":
        ...

    @abstractmethod
    def predict(self, audio_path: Path) -> dict[str, float]:
        """Return probabilities for all 6 emotions"""


class SklearnPredictor(EmotionPredictor):
    def __init__(self, pipeline, feature_names: list[str]) -> None:
        self.pipeline = pipeline
        self.feature_names = feature_names

    @classmethod
    def load(cls, model_path: Path) -> "SklearnPredictor":
        artifact = joblib.load(model_path)   #dict saved by baseline.py / train_demo.py
        return cls(artifact["pipeline"], artifact["feature_names"])

    def predict(self, audio_path: Path) -> dict[str, float]:
        y = prepare_audio(audio_path)
        vector, names = extract_feature_vector(y, SAMPLE_RATE)
        if names != self.feature_names:      #guards against a model trained on other features
            raise RuntimeError("Features are not the same.")

        proba = self.pipeline.predict_proba(pd.DataFrame([vector], columns=names))[0]
        return {str(c): float(p) for c, p in zip(self.pipeline.classes_, proba)}


class TorchPredictor(EmotionPredictor):
    def __init__(self, model: EmotionCNN, mean: float, std: float) -> None:
        self.model = model
        self.mean = mean    #normalization statistics from training
        self.std = std

    @classmethod
    def load(cls, model_path: Path) -> "TorchPredictor":
        artifact = torch.load(model_path, map_location="cpu")    #dict saved by train_cnn.py
        model = EmotionCNN()
        model.load_state_dict(artifact["state_dict"])
        model.eval()    #dropout off
        return cls(model, artifact["mean"], artifact["std"])

    def predict(self, audio_path: Path) -> dict[str, float]:
        y = prepare_audio(audio_path)
        mel = extract_melspectrogram(y, SAMPLE_RATE)
        x = torch.from_numpy((mel - self.mean) / self.std).float()[None, None]    #(1, 1, 64, T)
        with torch.no_grad():
            proba = torch.softmax(self.model(x), dim=1)[0].numpy()
        return {label: float(p) for label, p in zip(UNIFIED_LABELS, proba)}
