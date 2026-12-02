import pandas as pd
import pytest

from src.config import INDEX_COMBINED_CSV, UNIFIED_LABELS


@pytest.fixture(scope="module")
def index_df():
    return pd.read_csv(INDEX_COMBINED_CSV)


#an actor id must never be shared by two corpora
def test_actor_ids_belong_to_one_dataset(index_df):
    assert index_df.groupby("actor_id")["dataset"].nunique().max() == 1


def test_dataset_sizes(index_df):
    counts = index_df["dataset"].value_counts()
    assert counts["ravdess"] == 1056
    assert counts["cremad"] == 7442


def test_actor_counts(index_df):
    actors = index_df.groupby("dataset")["actor_id"].nunique()
    assert actors["ravdess"] == 24
    assert actors["cremad"] == 91


def test_only_unified_labels(index_df):
    assert set(index_df["emotion"]) == set(UNIFIED_LABELS)
