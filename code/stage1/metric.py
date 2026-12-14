"""NDCG как в эталоне организаторов (baseline/calculate_metrics.py).

Бинарный gain, discount 1/log2(pos+1), среднее по лентам с равным весом,
при равных score позитивы встают ниже (пессимистичные ничьи),
лента без позитивов = 1.
"""

import numpy as np
import polars as pl


def ndcg_by_feed(frame: pl.DataFrame, k: int | None = None) -> pl.DataFrame:
    """frame: feed_id, target, score. Возвращает feed_id, ndcg."""
    ranked = (
        frame.select("feed_id", pl.col("target").cast(pl.Int8), pl.col("score").cast(pl.Float64))
        .sort(["feed_id", "score", "target"], descending=[False, True, False])
        .with_columns(pos=pl.int_range(1, pl.len() + 1).over("feed_id"))
        .with_columns(
            ideal_pos=pl.col("target").cum_sum().over("feed_id"),
            disc=1.0 / (pl.col("pos") + 1).cast(pl.Float64).log(2),
        )
    )
    dcg_term = pl.col("target") * pl.col("disc")
    if k is not None:
        dcg_term = pl.when(pl.col("pos") <= k).then(dcg_term).otherwise(0.0)
    per_feed = ranked.group_by("feed_id").agg(
        dcg=dcg_term.sum(),
        positives=pl.col("target").sum(),
        n=pl.len(),
    )
    # IDCG: позитивы на позициях 1..P (с учётом отсечки k)
    p = per_feed["positives"].to_numpy().astype(np.int64)
    cut = p if k is None else np.minimum(p, k)
    max_p = int(cut.max()) if len(cut) else 0
    prefix = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(1, max_p + 1) + 1))]
    idcg = prefix[cut]
    dcg = per_feed["dcg"].to_numpy()
    ndcg = np.where(idcg > 0, dcg / np.where(idcg > 0, idcg, 1.0), 1.0)
    return per_feed.select("feed_id").with_columns(pl.Series("ndcg", ndcg))


def ndcg(frame: pl.DataFrame, k: int | None = None) -> float:
    return float(ndcg_by_feed(frame, k)["ndcg"].mean())


def all_metrics(frame: pl.DataFrame) -> dict:
    return {"ndcg": ndcg(frame), "ndcg_at_30": ndcg(frame, 30), "ndcg_at_10": ndcg(frame, 10)}


def catboost_check(frame: pl.DataFrame) -> dict:
    """Сверка с catboost.utils.eval_metric — тем же, что у организаторов."""
    from catboost.utils import eval_metric

    f = frame.sort("feed_id")
    labels = f["target"].to_list()
    preds = f["score"].cast(pl.Float64).to_list()
    groups = f["feed_id"].to_list()
    out = {}
    for name, metric in [("ndcg", "NDCG:type=Base"), ("ndcg_at_30", "NDCG:top=30;type=Base"),
                         ("ndcg_at_10", "NDCG:top=10;type=Base")]:
        out[name] = eval_metric(labels, preds, metric, group_id=groups, thread_count=6)[0]
    return out
