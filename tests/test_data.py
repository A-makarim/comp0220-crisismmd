import pytest
import torch

from crisismmd.data import TASKS, CrisisDataset, load_split, load_task
from crisismmd.paths import SPLITS_DIR
from crisismmd.text import Vocabulary

needs_splits = pytest.mark.skipif(
    not (SPLITS_DIR / "task_informative_text_img_agreed_lab_train.tsv").exists(),
    reason="official splits not downloaded (run scripts/download_data.py --splits-only)",
)


@needs_splits
@pytest.mark.parametrize("task,sizes", [("A", (9601, 1573, 1534)), ("B", (6126, 998, 955))])
def test_split_sizes_match_brief(task, sizes):
    splits = load_task(task, exclude=set())
    assert tuple(len(splits[s]) for s in ("train", "dev", "test")) == sizes


@needs_splits
def test_humanitarian_labels_are_merged_to_five_classes():
    test = load_split("B", "test", exclude=set())
    assert set(test["label"]) == set(TASKS["B"].classes)
    assert (test["label"] == "affected_individuals").sum() == 9


@needs_splits
def test_ids_stay_strings():
    df = load_split("A", "dev", exclude=set())
    assert df["tweet_id"].map(type).eq(str).all()
    assert df["image_id"].str.contains("_").all()


@needs_splits
def test_exclusion_removes_rows():
    df = load_split("A", "dev", exclude=set())
    dropped = load_split("A", "dev", exclude={df["image_id"].iloc[0]})
    assert len(dropped) == len(df) - 1


def test_dataset_aligns_modalities():
    import pandas as pd

    df = pd.DataFrame(
        {"tweet_text": ["flood rescue", "fire"], "y": [0, 1], "image_id": ["1_0", "2_0"], "tweet_id": ["1", "2"]}
    )
    vocab = Vocabulary.build(df["tweet_text"], min_freq=1)
    feats = {"1_0": torch.ones(512), "2_0": torch.zeros(512)}
    ds = CrisisDataset(df, vocab, feats, max_len=4)

    item = ds[0]
    assert item["tokens"].shape == (4,)
    assert item["image"].shape == (512,)
    assert item["image"].sum() == 512
    assert ds[1]["y"] == 1


def test_availability_mask_is_exact_and_reproducible():
    from crisismmd.data import availability_mask

    m = availability_mask(1534, 0.25, seed=7)
    assert int((m == 0).sum()) == round(0.25 * 1534)
    assert torch.equal(m, availability_mask(1534, 0.25, seed=7))
    assert not torch.equal(m, availability_mask(1534, 0.25, seed=8))
    assert torch.all(availability_mask(10, 0.0, seed=1) == 1)


def test_dataset_reports_missing_features():
    import pandas as pd

    df = pd.DataFrame({"tweet_text": ["a"], "y": [0], "image_id": ["9_0"], "tweet_id": ["9"]})
    with pytest.raises(KeyError):
        CrisisDataset(df, Vocabulary.build(["a"], min_freq=1), {})
