import numpy as np
import pytest

from src.config import SAMPLE_RATE
from src.features.extractors import extract_f0, extract_jitter, extract_shimmer

T = np.arange(SAMPLE_RATE * 3) / SAMPLE_RATE

#run the real pipeline: F0 contour first, then jitter and shimmer from it
def _analyse(signal):
    f0 = extract_f0(signal.astype(np.float32), SAMPLE_RATE)
    return extract_jitter(f0), extract_shimmer(signal, SAMPLE_RATE, f0)

#a perfect 200Hz tone
def test_pure_sine_has_no_jitter_or_shimmer():
    jitter, shimmer = _analyse(0.8 * np.sin(2 * np.pi * 200 * T))
    assert jitter["jitter_local"] < 1e-3
    assert shimmer["shimmer_local"] < 1e-3

#pitch wobbles by +-25Hz around 200Hz
def test_frequency_modulation_gives_jitter():
    phase = 2 * np.pi * np.cumsum(200 + 25 * np.sin(2 * np.pi * 40 * T)) / SAMPLE_RATE
    jitter, _ = _analyse(0.8 * np.sin(phase))
    assert jitter["jitter_local"] > 5e-3

#constant pitch but loudness varies over time
def test_amplitude_modulation_gives_shimmer():
    signal = (0.5 + 0.4 * np.sin(2 * np.pi * 37 * T)) * np.sin(2 * np.pi * 200 * T)
    _, shimmer = _analyse(signal)
    assert shimmer["shimmer_local"] > 0.1

#functions must return NaN instead of crashing
def test_silence_returns_nan_not_error():
    f0 = np.full(50, np.nan)
    assert np.isnan(extract_jitter(f0)["jitter_local"])
    assert np.isnan(extract_shimmer(np.zeros(8000), SAMPLE_RATE, f0)["shimmer_local"])
