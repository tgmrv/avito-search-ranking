import numpy as np
import pandas as pd


def _dcg_at_k(df: pd.DataFrame, k: int = 10) -> pd.Series:
    top_k = df.groupby("search_id", sort=False).head(k)
    positions = top_k.groupby("search_id", sort=False).cumcount() + 1

    gains = top_k["target"] / np.log2(positions + 1)

    return gains.groupby(top_k["search_id"]).sum()


def ndcg_at_k(df: pd.DataFrame, k: int = 10) -> float:
    if k <= 0:
        raise ValueError("k должен быть больше нуля")

    df = df.assign(item_id=df["item_id"].astype("string"))

    predicted = df.sort_values(
        by=["search_id", "score", "item_id"],
        ascending=[True, False, True],
    )

    ideal = df.sort_values(
        by=["search_id", "target"],
        ascending=[True, False],
    )

    dcg = _dcg_at_k(predicted, k=k)
    idcg = _dcg_at_k(ideal, k=k)

    valid = idcg > 0

    ndcg_scores = dcg[valid] / idcg[valid]

    return ndcg_scores.mean()
