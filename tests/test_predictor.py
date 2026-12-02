import pytest

from src.config import MODELS_DIR, RAW_DIR, UNIFIED_LABELS
from src.models.predictor import SklearnPredictor, TorchPredictor

AUDIO = RAW_DIR / "ravdess" / "Actor_10" / "03-01-06-01-01-01-10.wav"


@pytest.mark.parametrize("predictor_cls, model_file", [
    (SklearnPredictor, "svm_baseline.joblib"),
    (TorchPredictor, "cnn_noaug.pt"),
])
def test_predictor_returns_probabilities(predictor_cls, model_file):
    model_path = MODELS_DIR / model_file
    if not (AUDIO.exists() and model_path.exists()):
        pytest.skip("audio or model file not available")
    probs = predictor_cls.load(model_path).predict(AUDIO)
    assert set(probs) == set(UNIFIED_LABELS)
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-4)
