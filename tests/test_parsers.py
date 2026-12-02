"""Tests for RAVDESS and CREMA-D filename parsing."""

from pathlib import Path
import pytest
from src.data.parsers import parse_cremad, parse_ravdess, parse_emodb, parse_nemo

def test_parse_ravdess_fear():
    record = parse_ravdess(Path("03-01-06-01-02-01-12.wav"))
    assert record is not None
    assert record.emotion == "fear"
    assert record.actor_id == "ravdess_12"


def test_parse_ravdess_neutral_normal_intensity():
    record = parse_ravdess(Path("03-01-01-01-01-01-01.wav"))
    assert record is not None
    assert record.emotion == "neutral"
    assert record.intensity == "normal"


def test_parse_ravdess_calm_is_excluded():
    record = parse_ravdess(Path("03-01-02-01-01-01-01.wav"))
    assert record is None


def test_parse_ravdess_video_only_is_excluded():
    record = parse_ravdess(Path("02-01-06-01-02-01-12.wav"))
    assert record is None


def test_parse_ravdess_garbage_filename_raises():
    with pytest.raises(ValueError):
        parse_ravdess(Path("garbage.wav"))

        
def test_parse_cremad_angry_high():
    record = parse_cremad(Path("1001_IEO_ANG_HI.wav"))
    assert record is not None
    assert record.dataset == "cremad"
    assert record.emotion == "angry"
    assert record.actor_id == "cremad_1001"
    assert record.intensity == "high"
    assert record.sentence_id == "IEO"


def test_parse_cremad_unspecified_intensity():
    record = parse_cremad(Path("1001_DFA_NEU_XX.wav"))
    assert record.emotion == "neutral"
    assert record.intensity == "unspecified"


@pytest.mark.parametrize("code,label", [("ANG", "angry"), ("DIS", "disgust"), ("FEA", "fear"),
                                        ("HAP", "happy"), ("NEU", "neutral"), ("SAD", "sad")])
def test_parse_cremad_all_emotions(code, label):
    assert parse_cremad(Path(f"1005_TIE_{code}_XX.wav")).emotion == label


@pytest.mark.parametrize("name", ["garbage.wav", "1001_IEO_ANG.wav", "1001_IEO_XXX_HI.wav",
                                  "1001_IEO_ANG_ZZ.wav", "abcd_IEO_ANG_HI.wav"])
def test_parse_cremad_bad_filename_raises(name):
    with pytest.raises(ValueError):
        parse_cremad(Path(name))

def test_emodb_anger():
    rec = parse_emodb(Path("03a01Wa.wav"))
    assert rec.emotion == "angry"
    assert rec.actor_id == "emodb_03"
    assert rec.dataset == "emodb"
    assert rec.sentence_id == "a01"


def test_emodb_boredom_is_skipped():
    assert parse_emodb(Path("03a02Lb.wav")) is None


@pytest.mark.parametrize("letter,emotion", [("W", "angry"), ("E", "disgust"), ("A", "fear"),
                                            ("F", "happy"), ("N", "neutral"), ("T", "sad")])
def test_emodb_all_emotions(letter, emotion):
    assert parse_emodb(Path(f"08b03{letter}a.wav")).emotion == emotion


@pytest.mark.parametrize("name", ["bad.wav", "03a01Xa.wav", "xxa01Wa.wav", "03a01Waa.wav"])
def test_emodb_bad_filenames_raise(name):
    with pytest.raises(ValueError):
        parse_emodb(Path(name))
        
def test_nemo_anger():
    rec = parse_nemo(Path("EB0_anger_1.wav"))
    assert rec.emotion == "angry"
    assert rec.actor_id == "nemo_EB0"
    assert rec.dataset == "nemo"


def test_nemo_surprised_is_skipped():
    assert parse_nemo(Path("WR0_surprised_64.wav")) is None


@pytest.mark.parametrize("name,emotion", [("anger", "angry"), ("fear", "fear"), ("happiness", "happy"),
                                          ("neutral", "neutral"), ("sadness", "sad")])
def test_nemo_all_emotions(name, emotion):
    assert parse_nemo(Path(f"KD0_{name}_5.wav")).emotion == emotion


@pytest.mark.parametrize("name", ["bad.wav", "EB0_joy_1.wav", "EB0_anger_x.wav", "EB0_anger.wav"])
def test_nemo_bad_filenames_raise(name):
    with pytest.raises(ValueError):
        parse_nemo(Path(name))
