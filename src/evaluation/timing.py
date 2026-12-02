import logging
import time

import numpy as np
import pandas as pd
import torch

from src.config import MODELS_DIR, RAW_DIR, RESULTS_DIR, SAMPLE_RATE, setup_logging
from src.features.extractors import extract_feature_vector, extract_melspectrogram
from src.models.predictor import SklearnPredictor, TorchPredictor, prepare_audio

logger = logging.getLogger(__name__)

N_RUNS = 100
N_WARMUP = 3    #untimed runs, the first call is always slower
AUDIO = RAW_DIR / "ravdess" / "Actor_10" / "03-01-06-01-01-01-10.wav"


def timed(fn):
    start = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - start) * 1000    #milliseconds


def measure_tabular(svm: SklearnPredictor, rf: SklearnPredictor) -> dict:
    times = {k: [] for k in ("prepare", "features", "svm", "rf")}
    for i in range(N_WARMUP + N_RUNS):
        y, t_prep = timed(lambda: prepare_audio(AUDIO))
        (vec, names), t_feat = timed(lambda: extract_feature_vector(y, SAMPLE_RATE))
        row = pd.DataFrame([vec], columns=names)
        _, t_svm = timed(lambda: svm.pipeline.predict_proba(row))
        _, t_rf = timed(lambda: rf.pipeline.predict_proba(row))
        if i >= N_WARMUP:
            for k, t in zip(times, (t_prep, t_feat, t_svm, t_rf)):
                times[k].append(t)
    return times


def measure_cnn(cnn: TorchPredictor) -> dict:
    times = {k: [] for k in ("prepare", "features", "cnn")}
    for i in range(N_WARMUP + N_RUNS):
        y, t_prep = timed(lambda: prepare_audio(AUDIO))
        mel, t_mel = timed(lambda: extract_melspectrogram(y, SAMPLE_RATE))
        x = torch.from_numpy((mel - cnn.mean) / cnn.std).float()[None, None]
        with torch.no_grad():
            _, t_cnn = timed(lambda: cnn.model(x))
        if i >= N_WARMUP:
            for k, t in zip(times, (t_prep, t_mel, t_cnn)):
                times[k].append(t)
    return times


def main() -> None:
    setup_logging()
    svm = SklearnPredictor.load(MODELS_DIR / "svm_baseline.joblib")
    rf = SklearnPredictor.load(MODELS_DIR / "rf_baseline.joblib")
    cnn = TorchPredictor.load(MODELS_DIR / "cnn_noaug.pt")

    tab = measure_tabular(svm, rf)
    net = measure_cnn(cnn)
    rows = []
    for name, times, model_key in (("svm", tab, "svm"), ("rf", tab, "rf"), ("cnn", net, "cnn")):
        parts = {"prepare_ms": np.mean(times["prepare"]), "features_ms": np.mean(times["features"]),
                 "model_ms": np.mean(times[model_key])}
        total = np.array(times["prepare"]) + np.array(times["features"]) + np.array(times[model_key])
        rows.append({"model": name, **parts, "total_ms": total.mean(), "total_std_ms": total.std()})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "test_timing.csv", index=False)
    print(f"runs: {N_RUNS}, file: {AUDIO.name}")
    print(table.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
