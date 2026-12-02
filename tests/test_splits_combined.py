import pandas as pd
import pytest

from src.config import INDEX_COMBINED_CSV, SPLITS_COMBINED_CSV, SPLITS_CSV, UNIFIED_LABELS
from src.data.splits import get_split_frames, load_splits


@pytest.fixture(scope="module")
def index_df():
    return pd.read_csv(INDEX_COMBINED_CSV)


#no actor can appear in two splits
def test_no_actor_overlap():
    splits = load_splits(SPLITS_COMBINED_CSV)
    assert not (splits["train"] & splits["val"])
    assert not (splits["train"] & splits["test"])
    assert not (splits["val"] & splits["test"])


#every actor from the index must be assigned
def test_every_actor_has_a_split(index_df):
    assigned = set(pd.read_csv(SPLITS_COMBINED_CSV)["actor_id"])
    assert set(index_df["actor_id"]) == assigned


#RAVDESS results from stages 7-10 stay comparable only if these actors did not move
def test_ravdess_assignment_unchanged():
    old = pd.read_csv(SPLITS_CSV)
    new = pd.read_csv(SPLITS_COMBINED_CSV)
    merged = old.merge(new, on="actor_id", suffixes=("_old", "_new"))
    assert len(merged) == len(old)
    assert (merged["split_old"] == merged["split_new"]).all()


def test_sizes_sum_to_index(index_df):
    frames = get_split_frames(index_df, SPLITS_COMBINED_CSV)
    assert sum(len(f) for f in frames) == len(index_df)


def test_every_split_has_all_emotions_and_both_datasets(index_df):
    for frame in get_split_frames(index_df, SPLITS_COMBINED_CSV):
        assert set(frame["emotion"]) == set(UNIFIED_LABELS)
        assert set(frame["dataset"]) == {"ravdess", "cremad"}


#proportions are 70/15/15, allow +-7 percentage points
def test_proportions(index_df):
    targets = (0.70, 0.15, 0.15)
    for frame, target in zip(get_split_frames(index_df, SPLITS_COMBINED_CSV), targets):
        assert abs(len(frame) / len(index_df) - target) <= 0.07
