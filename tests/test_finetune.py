import pytest

from rocm_llm_lab.finetune import run_finetune, FinetuneResult


def test_finetune_reduces_loss():
    r = run_finetune(steps=150, rank=8, seed=0)
    assert isinstance(r, FinetuneResult)
    # the adapter should learn something on the fixed corpus
    assert r.final_loss < r.initial_loss
    assert len(r.loss_curve) == 150


def test_finetune_trainable_smaller_than_base():
    r = run_finetune(steps=10, rank=4, dim=32, seed=1)
    assert r.trainable_params < r.base_params
    assert r.trainable_params > 0


def test_finetune_deterministic_with_seed():
    a = run_finetune(steps=20, rank=4, seed=42)
    b = run_finetune(steps=20, rank=4, seed=42)
    assert a.final_loss == b.final_loss


def test_finetune_rejects_bad_args():
    with pytest.raises(ValueError):
        run_finetune(steps=0)
    with pytest.raises(ValueError):
        run_finetune(rank=0)
