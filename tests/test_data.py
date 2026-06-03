import numpy as np
import pytest

from rocm_llm_lab.data import CharDataset, default_dataset


def test_default_dataset_builds():
    ds = default_dataset(block_size=8)
    assert ds.vocab_size >= 2
    assert len(ds) > 0


def test_get_shapes():
    ds = default_dataset(block_size=8)
    x, y = ds.get(0)
    assert x.shape == (8,)
    assert y.shape == (8,)
    # target is input shifted by one
    assert np.array_equal(x[1:], y[:-1])


def test_batch_shapes_deterministic():
    ds = default_dataset(block_size=8)
    rng = np.random.default_rng(123)
    xb, yb = ds.batch(4, rng)
    assert xb.shape == (4, 8)
    assert yb.shape == (4, 8)


def test_rejects_short_corpus():
    with pytest.raises(ValueError):
        CharDataset("ab", block_size=16)


def test_rejects_bad_blocksize():
    with pytest.raises(ValueError):
        CharDataset("the quick brown fox", block_size=0)
