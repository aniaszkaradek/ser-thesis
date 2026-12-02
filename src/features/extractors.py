import librosa
import numpy as np

from src.config import N_MFCC, FMAX, FMIN, HOP_LENGTH, N_FFT, N_MELS
#seech F0 range
F0_MIN = 65.0
F0_MAX = 600.0

def extract_mfcc_stats(y: np.ndarray, sr: int) -> np.ndarray:
    #MFCC is a matrix (13, n_frames)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    #SVM needs a fixed-length vector but recordings differ in n_frames
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])

#MFCC (timbre) plus delta and delta-delta (how fast the timbre changes)
def extract_mfcc(y: np.ndarray, sr: int, n_mfcc: int = N_MFCC, deltas: bool = True) ->np.ndarray:

    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=n_mfcc, n_fft=N_FFT, hop_length=HOP_LENGTH,
        n_mels=N_MELS, fmin=FMIN, fmax=FMAX,
    )
    if not deltas:
        return mfcc

    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order = 2)
    return np.vstack([mfcc, delta, delta2])

#Brightness of the sound
def extract_spectral_centroid(y: np.ndarray, sr: int) -> np.ndarray:
    return librosa.feature.spectral_centroid(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH
    )

#Frequency below which 85% of the energy lies
def extract_spectral_rolloff(y: np.ndarray, sr: int) -> np.ndarray:
    return librosa.feature.spectral_rolloff(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, roll_percent=0.85
    )

#How widely the energy is spread around the centroid
def extract_spectral_bandwidth(y: np.ndarray, sr: int) -> np.ndarray:
    return librosa.feature.spectral_bandwidth(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH
    )

#How often the signal crosses zero (high - noisy)
def extract_zcr(y: np.ndarray) -> np.ndarray:
    return librosa.feature.zero_crossing_rate(
        y, frame_length=N_FFT, hop_length=HOP_LENGTH
    )

#The pitch of the voice in each frame
def extract_f0(y: np.ndarray, sr: int) -> np.ndarray:
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y, fmin=F0_MIN, fmax=F0_MAX, sr=sr, frame_length=2*N_FFT, hop_length=HOP_LENGTH
    )
    return f0

#summary of the F0 contour
def f0_statistics(f0: np.ndarray) -> np.ndarray:
    voiced = f0[~np.isnan(f0)]
    voiced_ratio = len(voiced) / len(f0)
    if len(voiced) == 0: 
        return np.array([np.nan]* 6 + [voiced_ratio])
    return np.array([
        voiced.mean(), voiced.std(), voiced.min(), voiced.max(),
        voiced.max() - voiced.min(), np.median(voiced), voiced_ratio,
    ])

#RMS energy per frame
def extract_rms(y: np.ndarray) -> np.ndarray:
    return librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP_LENGTH)

#Speech rate proxy
def extract_speech_rate(y: np.ndarray, sr: int) -> float:
    onsets = librosa.onset.onset_detect(y=y, sr=sr, hop_length=HOP_LENGTH)
    return len(onsets) / (len(y) / sr)

#idk
def _voiced_runs(f0: np.ndarray) -> list[tuple[int, int]]:
    voiced = ~np.isnan(f0)
    runs, start = [], None
    for i, v in enumerate(voiced):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(f0) - 1))
    return runs

def extract_jitter(f0: np.ndarray) -> dict:
    diffs, periods = [], []
    for a, b in _voiced_runs(f0):
        if b - a + 1 < 2:
            continue
        T = 1.0 / f0[a:b + 1]
        diffs. extend(np.abs(np.diff(T)))
        periods.extend(T)
    if len(diffs) < 2:
        return {"jitter_local": np.nan}
    return {"jitter_local": float(np.mean(diffs)/np.mean(periods))}


def extract_shimmer(y: np.ndarray, sr: int, f0: np.ndarray) -> dict:
    runs_amps = []
    for a, b in _voiced_runs(f0):
        amps, pos, end = [], a * HOP_LENGTH, b * HOP_LENGTH
        while True:
            k = min(max(int(round(pos/HOP_LENGTH)), a), b)
            T = int(round(sr / f0[k]))
            if pos + T > min(end + HOP_LENGTH, len(y)):
                break
            amps.append(np.max(np.abs(y[pos:pos + T])))         # peak amplitude of this cycle
            pos += T
        if len(amps) >= 2:
            runs_amps.append(np.array(amps))

    if sum(len(r) for r in runs_amps) < 3:                      # too little voiced speech
        return {"shimmer_local": np.nan, "shimmer_db": np.nan}

    diffs = np.concatenate([np.abs(np.diff(r)) for r in runs_amps])
    all_amps = np.concatenate(runs_amps)
    db = np.concatenate([np.abs(20 * np.log10(r[1:] / r[:-1])) for r in runs_amps if np.all(r > 0)] or [np.array([np.nan])])
    return {
        "shimmer_local": float(np.mean(diffs) / np.mean(all_amps)),
        "shimmer_db": float(np.nanmean(db)),
    }

STAT_NAMES = ("mean", "std", "min", "max", "median")

#5 statistics per feature row
def aggregate_over_time(feature_matrix: np.ndarray) -> np.ndarray:
    stats = [
        feature_matrix.mean(axis=1),
        feature_matrix.std(axis=1),
        feature_matrix.min(axis=1),
        feature_matrix.max(axis=1),
        np.median(feature_matrix, axis=1),
    ]
    return np.stack(stats, axis=1).ravel()

def aggregate_names(row_names: list[str]) -> list[str]:
    return [f"{row}_{stat}" for row in row_names for stat in STAT_NAMES]

def extract_feature_vector(y: np.ndarray, sr: int) -> tuple[np.ndarray, list[str]]:
    values, names = [], []

    mfcc = extract_mfcc(y, sr)
    mfcc_names = (
        [f"mfcc_{i}" for i in range(13)]
        + [f"mfcc_delta_{i}" for i in range(13)]
        + [f"mfcc_delta2_{i}" for i in range(13)]
    )
    frame_features = {
        "spectral_centroid": extract_spectral_centroid(y, sr),
        "spectral_rolloff": extract_spectral_rolloff(y, sr),
        "spectral_bandwidth": extract_spectral_bandwidth(y, sr),
        "zcr": extract_zcr(y),
        "rms": extract_rms(y),
    }
    matrix = np.vstack([mfcc] + list(frame_features.values()))
    values.append(aggregate_over_time(matrix))
    names += aggregate_names(mfcc_names + list(frame_features))


    f0 = extract_f0(y, sr)
    values.append(f0_statistics(f0))
    names += ["f0_mean", "f0_std", "f0_min", "f0_max", "f0_range", "f0_median", "voiced_ratio"]

    jitter = extract_jitter(f0)
    shimmer = extract_shimmer(y, sr, f0)
    values.append(np.array([jitter["jitter_local"], shimmer["shimmer_local"], shimmer["shimmer_db"]]))
    names += ["jitter_local", "shimmer_local", "shimmer_db"]

    values.append(np.array([extract_speech_rate(y, sr)]))
    names.append("speech_rate")

    return np.concatenate(values), names

def extract_melspectrogram(y: np.ndarray, sr: int) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH,
        n_mels=N_MELS, fmin=FMIN, fmax=FMAX,
    )
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)
    