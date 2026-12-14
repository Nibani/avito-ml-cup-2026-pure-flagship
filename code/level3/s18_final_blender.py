"""Minimal submission parquet exporter for Level-3 reproduction."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile

import numba as nb
import numpy as np
import polars as pl

from s15_feat_io import key_sha, sha
from s6_clean_data import ranks


def require(ok, why):
    if not ok:
        raise ValueError(why)


def validate_keys(keys, expected):
    f, i = keys
    require(
        f.ndim == i.ndim == 1
        and f.shape == i.shape
        and (len(f), key_sha(f, i)) == expected
        and not np.any((f[1:] < f[:-1]) | ((f[1:] == f[:-1]) & (i[1:] <= i[:-1]))),
        "canonical candidate keys or duplicate ordinals changed",
    )


@nb.njit
def separate_sorted(values, left, n):
    substitutions = 0
    for a, width in zip(left, n):
        for j in range(a + 1, a + width):
            if values[j] >= values[j - 1]:
                values[j] = np.nextafter(values[j - 1], np.float32(-np.inf))
                substitutions += 1
    return substitutions


def export_file(path, sample_file, keys, scores, expected):
    require(path.suffix == ".parquet" and not path.exists(), "export requires a new parquet destination")
    validate_keys(keys, expected)
    sample = pl.read_parquet(sample_file, columns=["feed_id", "item_id"])
    original = tuple(sample[n].to_numpy() for n in ("feed_id", "item_id"))
    order = np.lexsort((original[1], original[0]))
    require(
        all(np.array_equal(a[order], b) for a, b in zip(original, keys, strict=True))
        and scores.shape == keys[0].shape
        and np.isfinite(scores).all(),
        "sample rows and score keys disagree",
    )
    group = np.r_[0, np.flatnonzero(keys[0][1:] != keys[0][:-1]) + 1]
    length = np.diff(np.r_[group, len(scores)])
    ranking = np.lexsort((-scores, keys[0]))
    exact = scores[ranking].astype(np.float32)
    count = separate_sorted(exact, group, length)
    expect = keys[0][ranking][1:] == keys[0][ranking][:-1]
    require(np.isfinite(exact).all() and (np.diff(exact)[expect] < 0).all(), "could not separate all candidate ties")
    fixed = np.empty(len(scores), np.float32)
    fixed[ranking] = exact
    require(np.array_equal(ranks(fixed, group, length), ranks(scores, group, length)), "float32 export changed rank")
    ordered = np.empty(len(scores), np.float32)
    ordered[order] = fixed
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmpname = tempfile.mkstemp(prefix=".s18-final-", suffix=".parquet", dir=path.parent)
    os.close(fd)
    tmp = Path(tmpname)
    try:
        sample.with_columns(pl.Series("score", ordered)).write_parquet(tmp, compression="zstd")
        check = pl.read_parquet(tmp)
        require(
            check.columns == ["feed_id", "item_id", "score"]
            and check.schema["score"] == pl.Float32
            and all(check[n].equals(sample[n]) for n in ("feed_id", "item_id"))
            and np.array_equal(check["score"].to_numpy(), ordered),
            "offline export changed physical rows",
        )
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return dict(
        file=path.name,
        sha256=sha(path),
        rows=len(scores),
        keys_sha256=expected[1],
        zero_duplicates=True,
        float32_micro_adjustments=int(count),
    )
