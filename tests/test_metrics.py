import numpy as np
import pandas as pd
import pytest

from src.metrics import _dcg_at_k, ndcg_at_k


def test_dcg_at_k():
    targets = pd.DataFrame({
        "search_id": [1, 1, 2, 2],
        "item_id": ["a", "b", "c", "d"],
        "target": [3, 1, 0, 1],
        "score": [0.9, 0.8, 0.7, 0.6],
    })

    result = _dcg_at_k(targets)

    assert result.loc[1] == pytest.approx(3 + 1 / np.log2(3))
    assert result.loc[2] == pytest.approx(1 / np.log2(3))

def test_perfect_ranking():
    df = pd.DataFrame({
        "search_id": [1, 1, 1],
        "item_id": ["a", "b", "c"],
        "target": [3, 1, 0],
        "score": [0.9, 0.8, 0.7],
    })

    assert ndcg_at_k(df) == pytest.approx(1.0)

def test_imperfect_ranking():
    df = pd.DataFrame({
        "search_id": [1, 1, 1],
        "item_id": ["a", "b", "c"],
        "target": [0, 3, 1],
        "score": [0.9, 0.8, 0.7],
    })

    expected = (
        (3 / np.log2(3) + 1 / 2)
        / (3 + 1 / np.log2(3))
    )

    assert ndcg_at_k(df) == pytest.approx(expected)

def test_equal_scores():
    df = pd.DataFrame({
        "search_id": [1, 1],
        "item_id": ["2", "10"],
        "target": [0, 3],
        "score": [0.5, 0.5],
    })

    assert ndcg_at_k(df) == pytest.approx(1.0)

def test_ignore_zero_target_groups():
    df = pd.DataFrame({
        "search_id": [1, 1, 2, 2],
        "item_id": ["a", "b", "c", "d"],
        "target": [3, 1, 0, 0],
        "score": [0.9, 0.8, 0.7, 0.6],
    })

    assert ndcg_at_k(df) == pytest.approx(1.0)

def test_top_k_cut():
    df = pd.DataFrame({
        "search_id": [1, 1, 1, 1],
        "item_id": ["a", "b", "c", "d"],
        "target": [0, 0, 0, 3],
        "score": [0.9, 0.8, 0.7, 0.6],
    })

    assert ndcg_at_k(df, k=3) == pytest.approx(0.0)
    assert ndcg_at_k(df, k=4) == pytest.approx(1 / np.log2(5))