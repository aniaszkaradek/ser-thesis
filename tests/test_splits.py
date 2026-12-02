import pandas as pd
import pytest

from src.config import INDEX_CSV, UNIFIED_LABELS
from src.data.splits import get_split_frames, load_splits

@pytest.fixture(scope="module")
def index_df():
    return pd.read_csv(INDEX_CSV)

#no actor can appear in two splits
def test_no_actor_overlap():
    splits = load_splits()
    assert not (splits["train"] & splits["val"])
    assert not (splits["train"] & splits["test"])
    assert not (splits["test"] & splits["val"])

#every recording in just one split
def test_sizes_sum_to_index(index_df):
    train, val, test = get_split_frames(index_df)
    assert len(train) + len(val) + len(test) == len (index_df)

def test_every_split_has_all_emotions(index_df):
     for frame in get_split_frames(index_df):
        assert set(frame["emotion"]) == set(UNIFIED_LABELS)

#proportions are 70/15/15, allow +-7 percentage points
def test_proportions(index_df):
    targets = (0.70, 0.15, 0.15)
    for frame, target in zip(get_split_frames(index_df), targets):
        assert abs(len(frame) / len(index_df) - target) <= 0.07