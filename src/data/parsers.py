import logging
from dataclasses import dataclass
from pathlib import Path

from src.config import CREMAD_MAP, EMODB_MAP, NEMO_MAP, RAVDESS_MAP

logger = logging.getLogger(__name__)


@dataclass
class AudioRecord:
    """One row of the eventual index.csv."""

    filepath: str
    dataset: str
    emotion: str
    actor_id: str
    intensity: str
    sentence_id: str
    sample_rate: int | None = None
    duration_s: float | None = None


def parse_ravdess(path: Path) -> AudioRecord | None:
    """Parse a RAVDESS filename, e.g. "03-01-06-01-02-01-12.wav".

    Seven dash-separated fields: modality-vocalChannel-emotion-intensity-
    statement-repetition-actor.
    """
    stem = path.stem
    parts = stem.split("-")
    if len(parts) != 7:
        raise ValueError(f"Unrecognized RAVDESS filename: {path.name!r}")

    modality, vocal_channel, emotion_code, intensity_code, statement, _repetition, actor = parts

    if modality != "03":
        logger.debug("Skipping %s: not audio-only (modality=%s)", path.name, modality)
        return None
    if vocal_channel != "01":
        logger.debug("Skipping %s: not speech (vocal_channel=%s)", path.name, vocal_channel)
        return None
    if emotion_code not in RAVDESS_MAP:
        logger.debug("Skipping %s: emotion %s has no unified label", path.name, emotion_code)
        return None

    intensity = "normal" if intensity_code == "01" else "strong"

    return AudioRecord(
        filepath=str(path),
        dataset="ravdess",
        emotion=RAVDESS_MAP[emotion_code],
        actor_id=f"ravdess_{int(actor):02d}",
        intensity=intensity,
        sentence_id=statement,
    )

CREMAD_INTENSITY = {"LO": "low", "MD": "medium", "HI": "high", "XX": "unspecified"}

def parse_cremad(path: Path) -> AudioRecord | None:
    parts = path.stem.split("_")
    if len(parts) != 4:
        raise ValueError(f"Unrecognized CREMA-D filename: {path.name!r}")

    actor, sentence, emotion_code, intensity_code = parts
    if not actor.isdigit() or emotion_code not in CREMAD_MAP or intensity_code not in CREMAD_INTENSITY:
        raise ValueError(f"Unrecognized CREMA-D filename: {path.name!r}")

    return AudioRecord(
        filepath=str(path),
        dataset="cremad",
        emotion=CREMAD_MAP[emotion_code],
        actor_id=f"cremad_{actor}",
        intensity=CREMAD_INTENSITY[intensity_code],
        sentence_id=sentence,
    )


def parse_emodb(path: Path) -> AudioRecord | None:
    """Parse an EMO-DB filename, e.g. "03a01Fa.wav".

    Fixed positions: speaker (2 chars), text (3), emotion letter (1), version (1).
    """
    stem = path.stem
    if len(stem) != 7 or not stem[:2].isdigit():
        raise ValueError(f"Unrecognized EMO-DB filename: {path.name!r}")

    speaker, text, emotion_code = stem[:2], stem[2:5], stem[5]
    if emotion_code == "L":    #Langeweile (boredom) has no unified label
        logger.debug("Skipping %s: boredom has no unified label", path.name)
        return None
    if emotion_code not in EMODB_MAP:
        raise ValueError(f"Unrecognized EMO-DB filename: {path.name!r}")

    return AudioRecord(
        filepath=str(path),
        dataset="emodb",
        emotion=EMODB_MAP[emotion_code],
        actor_id=f"emodb_{speaker}",
        intensity="unspecified",
        sentence_id=text,
    )

def parse_nemo(path: Path) -> AudioRecord | None:
    """Parse a nEMO filename, e.g. "EB0_anger_1.wav": speaker_emotion_number."""
    parts = path.stem.split("_")
    if len(parts) != 3 or not parts[2].isdigit():
        raise ValueError(f"Unrecognized nEMO filename: {path.name!r}")

    speaker, emotion_name, number = parts
    if emotion_name == "surprised":    #no unified label for surprise
        logger.debug("Skipping %s: surprise has no unified label", path.name)
        return None
    if emotion_name not in NEMO_MAP:
        raise ValueError(f"Unrecognized nEMO filename: {path.name!r}")

    return AudioRecord(
        filepath=str(path),
        dataset="nemo",
        emotion=NEMO_MAP[emotion_name],
        actor_id=f"nemo_{speaker}",
        intensity="unspecified",
        sentence_id=number,    #sample number; the text itself is only in data.tsv
    )


PARSERS = {
    "ravdess": parse_ravdess,
    "cremad": parse_cremad,
    "emodb": parse_emodb,
    "nemo": parse_nemo,
}

