import logging
import random
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" #root folder for all data
RAW_DIR = DATA_DIR / "raw" #original downloaded datasets    
PROCESSED_DIR = DATA_DIR / "processed" #audio after resampling
FEATURES_DIR = DATA_DIR / "features" #extracted feature tables
METADATA_DIR = DATA_DIR / "metadata" #here are index.csv and splits.csv

INDEX_CSV = METADATA_DIR / "index.csv" #list of recordings with label, actor etc.
SPLITS_CSV = METADATA_DIR / "splits.csv" #train/val/test assigment
INDEX_COMBINED_CSV = METADATA_DIR / "index_combined.csv" #RAVDESS + CREMA-D
SPLITS_COMBINED_CSV = METADATA_DIR / "splits_combined.csv"
FEATURES_COMBINED_DIR = DATA_DIR / "features_combined"
CREMAD_DEMOGRAPHICS_CSV = RAW_DIR / "cremad" / "VideoDemographics.csv" #actor age, sex, race
#dataset name -> (feature folder, split file); lets scripts switch dataset with --dataset
DATASET_PATHS = {
    "ravdess": (FEATURES_DIR, SPLITS_CSV),
    "combined": (FEATURES_COMBINED_DIR, SPLITS_COMBINED_CSV),
}


MODELS_DIR = PROJECT_ROOT / "models" #save trained models
RESULTS_DIR = PROJECT_ROOT / "results" #tables, experiment logs for thesis

SAMPLE_RATE = 16_000 #16kHz is standard for speech
DURATION_S = 3.0 #clip length in seconds
N_SAMPLES = int(SAMPLE_RATE * DURATION_S) #48000, samples per clip

SEED = 42 #does not change

def set_seed(seed: int = SEED) -> None:
   
    random.seed(seed) #Python randomness
    np.random.seed(seed) #data shuffling
    try:
        import torch #for CNN

        torch.manual_seed(seed) #CNN weight init, CPU
        torch.cuda.manual_seed_all(seed) #GPU
        torch.backends.cudnn.deterministic = True 
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


UNIFIED_LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad"]
LABEL_TO_IDX = {label: idx for idx, label in enumerate(UNIFIED_LABELS)}
IDX_TO_LABEL = {idx: label for label, idx in LABEL_TO_IDX.items()}


LABELS_PL = {
    "angry": "złość",
    "disgust": "wstręt",
    "fear": "strach",
    "happy": "radość",
    "neutral": "neutralny",
    "sad": "smutek",
}

#one color per emotion, used on every plot in the thesis
EMOTION_COLORS = {
    "angry": "#d62728",    # red
    "disgust": "#8c564b",  # brown
    "fear": "#9467bd",     # purple
    "happy": "#ff9f1c",    # orange
    "neutral": "#7f7f7f",  # grey
    "sad": "#1f77b4",      # blue
}

#for RAVDESS
RAVDESS_MAP = {
    "01": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
}

#for CREMA-D
CREMAD_MAP = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}

#for EMO-DB
EMODB_MAP = {
    "W": "angry",
    "E": "disgust",
    "A": "fear",
    "F": "happy",
    "N": "neutral",
    "T": "sad",
}

#for nEMO (Polish); the corpus has no disgust, "surprised" has no unified label
NEMO_MAP = {
    "anger": "angry",
    "fear": "fear",
    "happiness": "happy",
    "neutral": "neutral",
    "sadness": "sad",
}


N_MFCC = 13 #number of MFCC coefficients
N_MELS = 64 #CNN input
N_FFT = 1024 #frame length in samples, 1024/16000 = 64ms
HOP_LENGTH = 256 #step between frames in samples, 256/16000 = 16ms
FMIN = 50 #lower frequency bound
FMAX = 8000 #upper frequency bound


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging once, with a timestamp. Call at the start of
    every runnable script.
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
