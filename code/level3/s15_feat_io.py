"""Write a canonical Val/Test feature block and its byte-level receipt."""
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

SPLITS = ("val", "test")
CANON = {
    "val": (1389971, "58b9e6c570b384c4396c9c5ba4dec5f7e878ddce3b01e84980c60f199bf5ed21"),
    "test": (2904806, "2b53b31ac75183d65f5020626f6edbd0fe17506b20d6c8a20bdf3e20fe966ff1"),
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def key_sha(feeds, items):
    h = hashlib.sha256(np.asarray(feeds, dtype="<i4").tobytes())
    h.update(np.asarray(items, dtype="<i4").tobytes())
    return h.hexdigest()


def emit(output, name, blocks, columns, smoke, source, audit):
    frames, proof = [], {}
    if len(columns) != len(set(columns)):
        raise ValueError("S15 feature names are repeated")
    for split, (feed, item, values) in zip(SPLITS, blocks, strict=True):
        feed, item = (np.asarray(v, np.int32) for v in (feed, item))
        order = np.lexsort((item, feed))
        feed, item = feed[order], item[order]
        x = values[order]
        digest = key_sha(feed, item)
        if (x.dtype != np.float32 or x.shape != (len(item), len(columns)) or np.isinf(x).any()
                or np.any((feed[1:] == feed[:-1]) & (item[1:] <= item[:-1]))):
            raise ValueError(f"invalid Float32 features or candidate keys in {split}")
        if not smoke and (len(item), digest) != CANON[split]:
            raise ValueError(f"{split} candidate keys do not match the frozen shape or order")
        proof[split] = {"rows": len(item), "keys_sha256": digest,
                        "finite": dict(zip(columns, np.isfinite(x).sum(axis=0).tolist(), strict=True))}
        frames.append(pl.DataFrame({"feed_id": feed, "item_id": item,
                                    "is_test": np.full(len(item), split == "test"),
                                    **{k: x[:, i] for i, k in enumerate(columns)}}))
    output.mkdir(exist_ok=True, parents=True)
    final = output / f"{name}.parquet"
    partial = final.with_suffix(".part")
    pl.concat(frames, rechunk=False).write_parquet(partial, compression="zstd", compression_level=3,
                                                row_group_size=128_000)
    keys = pl.read_parquet(partial, columns=["feed_id", "item_id", "is_test"], parallel="none")
    for split in SPLITS:
        current = keys.filter(pl.col("is_test") == (split == "test"))
        if (current.height != proof[split]["rows"] or
                key_sha(current["feed_id"].to_numpy(), current["item_id"].to_numpy()) != proof[split]["keys_sha256"]):
            raise ValueError("written feature keys failed the round trip")
    partial.replace(final)
    data = {"status": "COMPLETE", "smoke": smoke, "source_sha256": sha(Path(source)),
            "features": {"name": final.name, "sha256": sha(final), "feature_count": len(columns),
                         "columns": columns, "splits": proof}, **audit}
    (output / f"{name}_report.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(data["status"], data["features"]["feature_count"], flush=True)
