"""Canonical S6 inputs. Assemble only base and explicitly own extra columns."""

import json
from pathlib import Path
import time
import zipfile

import numpy as np


def log(*items):
    print(f"[{time.strftime('%H:%M:%S')}]", *items, flush=True)


def feed_z(values, start, length):
    x = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(x)
    n = np.maximum(np.add.reduceat(valid.astype(np.int32), start), 1)
    mu = np.add.reduceat(np.where(valid, x, 0.0), start) / n
    diff = np.where(valid, x - np.repeat(mu, length), 0.0)
    sd = np.sqrt(np.add.reduceat(diff * diff, start) / n)
    return (diff / np.repeat(np.maximum(sd, 1e-6), length)).astype(np.float32)


def ranks(scores, start, length):
    group = np.repeat(np.arange(len(start), dtype=np.int32), length)
    pos = np.arange(len(scores), dtype=np.int32) - np.repeat(start, length)
    order = np.lexsort((-np.asarray(scores), group))
    result = np.empty(len(scores), dtype=np.uint16)
    result[order] = pos
    return result


def compute_ndcg_per_feed(scores, y, start, length):
    rank = ranks(scores, start, length)
    positives = np.add.reduceat(y, start, dtype=np.int32)
    ideal = np.r_[0., np.cumsum(1.0 / np.log2(np.arange(2, length.max() + 2)))]
    ndcg = np.add.reduceat(y / np.log2(rank.astype(np.float64) + 2), start)
    return np.divide(ndcg, ideal[positives], out=np.full(len(start), np.nan), where=positives > 0)


def eval_val_report(scores, base_nd, y, start, length, mask_A, half1):
    nd = compute_ndcg_per_feed(scores, y, start, length)
    result = {}
    for tag, use in (("A", mask_A), ("short", mask_A & (length < 40)), ("long", mask_A & (length >= 40)),
                     ("h0", mask_A & ~half1), ("h1", mask_A & half1)):
        use = use & np.isfinite(nd) & np.isfinite(base_nd)
        if not use.any():
            result[tag] = {"n": 0, "mean": None, "delta": None, "ci95": None}
            continue
        delta = nd[use] - base_nd[use]
        m = float(delta.mean())
        error = 1.96 * float(delta.std(ddof=1)) / np.sqrt(len(delta)) if len(delta) > 1 else 0.
        result[tag] = {"n": len(delta), "mean": float(nd[use].mean()), "delta": m, "ci95": [m-error, m+error]}
    return result


def eval_test_agreement(scores, start, length, ref_ranks):
    rr = ranks(scores, start, length)
    d = 1.0 / np.log2(rr.astype(np.float64) + 2)
    subtract = np.add.reduceat(d, start)**2 / length
    denom = np.add.reduceat(d*d, start) - subtract
    result = {}
    for model, rr2 in ref_ranks.items():
        t = 1.0 / np.log2(rr2.astype(np.float64) + 2)
        result[model] = {"top1": float(np.count_nonzero((rr == 0) & (rr2 == 0)) / len(start)),
                         "dcg_corr": float(((np.add.reduceat(d*t, start) - subtract) / denom).mean())}
    return result


def _find(root, filename):
    found = sorted(x for x in root.rglob(filename) if x.is_file())
    if len(found) != 1:
        raise FileNotFoundError(f"expected one {filename}, found {found}")
    return found[0]


def _base_dir(root, local):
    expected = {"val_X.npy", "val_meta.npz", "test_meta.npz", "test_columns.bin", "val_users.npz", "manifest.json"}
    directories = [p.parent for p in root.rglob("manifest.json") if all((p.parent / k).is_file() for k in expected)]
    if len(directories) == 1:
        return directories[0]
    archive = _find(root, "stage2_v3_2111.zip")
    target = local / "base"
    target.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        if len(z.namelist()) != len(expected) or set(z.namelist()) != expected:
            raise ValueError("bad Stage-2 v3 archive members")
        z.extractall(target, members=sorted(expected))
    return target


def _load_npz(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def _meta_valid(md, split):
    left, length = md["left"], md["length"]
    n = len(md["z"])
    if not len(left) or not np.all(length > 0) or length.sum() != n or not np.array_equal(left, np.r_[0, length.cumsum()[:-1]]):
        raise ValueError(f"bad feed offsets: {split}")
    fid, it = md["fids"], md["items"]
    if len(fid) != n or len(it) != n or not np.array_equal(fid, np.repeat(fid[left], length)):
        raise ValueError(f"bad row keys: {split}")
    if not np.all(fid[left][1:] > fid[left][:-1]) or np.any((fid[1:] == fid[:-1]) & (it[1:] <= it[:-1])):
        raise ValueError(f"keys are not canonical unique: {split}")


def _copy_matrix(dst, a, b, keep, block=28_000):
    for i in range(0, len(a), block):
        j = min(i + block, len(a))
        dst[i:j, :a.shape[1]] = a[i:j]
        dst[i:j, a.shape[1]:] = b[i:j, keep]
    if isinstance(dst, np.memmap):
        dst.flush()


def _shift(val, test, vm, tm, feats, threshold):
    shifted = []
    if threshold is None:
        return shifted
    for j, name in enumerate(feats):
        va, te = val[:, j], test[:, j]
        a, b = va[np.isfinite(va)], te[np.isfinite(te)]
        if a.size and b.size:
            dist = abs(float(a.mean()) - float(b.mean())) / max(float((a.std() + b.std()) / 2), 1e-6)
            if dist > threshold:
                val[:, j] = feed_z(va, vm["left"], vm["length"])
                test[:, j] = feed_z(te, tm["left"], tm["length"])
                shifted.append((name, round(dist, 5)))
    return shifted


def load_clean_data(root=Path("/kaggle/input"), local=Path("/tmp/s6_clean"), smoke=False, shift_thr=0.35):
    local.mkdir(parents=True, exist_ok=True)
    base = _base_dir(root, local)
    vm = _load_npz(base / "val_meta.npz")
    tm = _load_npz(base / "test_meta.npz")
    for key, md in (("val", vm), ("test", tm)):
        _meta_valid(md, key)
    v_features, t_features = vm["features"].tolist(), tm["features"].tolist()
    if v_features != t_features or not smoke and (len(vm["z"]), len(tm["z"]), len(v_features)) != (1389971, 2904806, 165):
        raise ValueError("unexpected base matrix schema")
    extra = _find(root, "extra_meta.json")
    em = json.loads(extra.read_text(encoding="utf-8"))
    flags, extra_names = em["is_cd"], em["features"]
    if len(extra_names) != len(flags) or not all(type(x) is bool for x in flags):
        raise ValueError("is_cd must be a Boolean per extra feature")
    keep = np.array([i for i, flag in enumerate(flags) if flag is False], dtype=np.int32)
    base_names = set(v_features)
    clean_names = [extra_names[i] for i in keep]
    if len(clean_names) != len(set(clean_names)):
        raise ValueError("duplicate name within clean extra schema")
    onames = [f"extra__{name}" if name in base_names else name for name in clean_names]
    feats = v_features + onames
    if len(feats) != len(set(feats)) or any(n.casefold().startswith(("cd_", "cd13", "t_norm_", "t_dcg_")) for n in feats):
        raise ValueError("duplicate, CD or teacher feature in clean set")
    if "own_n16_plus_new" not in onames or (not smoke and (len(keep) != 116 or len(feats) != 281)):
        raise ValueError("expected exact 165+116 own columns including own_n16_plus_new")

    sizes = {"val": len(vm["z"]), "test": len(tm["z"])}
    base_val = np.load(base / "val_X.npy", mmap_mode="r", allow_pickle=False)
    test_blob = base / "test_columns.bin"
    if test_blob.stat().st_size != sizes["test"] * len(v_features) * 4:
        raise ValueError("wrong-size column-major test matrix")
    base_test = np.memmap(test_blob, dtype=np.float32, mode="r", shape=(len(v_features), sizes["test"])).T
    data = {}
    for tag, b in (("val", base_val), ("test", base_test)):
        ext = np.load(extra.parent / f"extra_{tag}_X.npy", mmap_mode="r", allow_pickle=False)
        if b.shape != (sizes[tag], len(v_features)) or ext.shape != (sizes[tag], len(extra_names)) or b.dtype != np.float32 or ext.dtype != np.float32:
            raise ValueError(f"bad {tag} feature matrices")
        data[tag] = np.lib.format.open_memmap(local / f"{tag}_clean.npy", mode="w+", dtype=np.float32, shape=(len(b), len(feats)))
        _copy_matrix(data[tag], b, ext, keep)
    del base_val, base_test, b, ext
    v, t = data["val"], data["test"]
    anchor = feats.index("own_n16_plus_new")
    if not np.isfinite(v[:, anchor]).all() or not np.isfinite(t[:, anchor]).all():
        raise ValueError("own anchor must be finite")
    anc_v = feed_z(v[:, anchor], vm["left"], vm["length"])
    anc_t = feed_z(t[:, anchor], tm["left"], tm["length"])
    changed = _shift(v, t, vm, tm, feats, shift_thr)

    user = _load_npz(base / "val_users.npz")
    order = np.argsort(user["feed_id"], kind="stable")
    fids, uid, stamps = (user[k][order].astype(np.int64) for k in ("feed_id", "user_id", "timestamp"))
    if not np.array_equal(fids, vm["fids"][vm["left"]]):
        raise ValueError("canonical val user IDs mismatch")
    ix = np.lexsort((fids, stamps, uid))
    sorted_uid = uid[ix]
    mask_A = np.zeros(len(fids), dtype=bool)
    mask_A[ix[np.r_[sorted_uid[:-1] != sorted_uid[1:], True]]] = True
    if not smoke and int(mask_A.sum()) != 13741:
        raise ValueError("wrong val A scope")
    v_folds = (((uid.astype(np.uint64) * np.uint64(11400714819323198485)) >> np.uint64(40)) % np.uint64(5)).astype(np.int32)

    targets = _find(root, "T_norm_top10_canon.npy").parent
    folds = np.load(targets / "test_folds_canon.npy", allow_pickle=False)
    if not np.issubdtype(folds.dtype, np.integer) or folds.shape != tm["left"].shape or set(folds.tolist()) != set(range(5)):
        raise ValueError("bad test user fold array")
    softness = {}
    for nm in ("top5", "top10", "std_top10"):
        file = f"T_{'norm_' if nm in ('top5', 'top10') else ''}{nm}_canon.npy"
        a = np.load(targets / file, allow_pickle=False)
        if a.shape != (sizes["test"],) or not np.isfinite(a).all():
            raise ValueError(f"invalid teacher {file}")
        softness[nm] = a
    t5 = feed_z(softness["top5"], tm["left"], tm["length"])
    t10 = feed_z(softness["top10"], tm["left"], tm["length"])
    weight = (1.0 / (0.25 + np.clip(softness["std_top10"], 0., 3.))).astype(np.float32)
    weight /= weight.mean()
    refs = {}
    for i in range(1, 6):
        rr = np.load(targets / f"r_p{i}.npy", mmap_mode="r", allow_pickle=False)
        if rr.dtype != np.uint16 or rr.shape != (sizes["test"],):
            raise ValueError(f"invalid reference rank {i}")
        refs[f"p{i}"] = rr
    refs.update(T5=ranks(t5, tm["left"], tm["length"]), T10=ranks(t10, tm["left"], tm["length"]))
    log(f"S6 schema: val={v.shape} test={t.shape}, selected {len(keep)}/{len(flags)} own extras, shift-normalized {len(changed)}")
    return dict(feats=feats, vm=vm, tm=tm, val_X=v, test_X=t, anc_v=anc_v, anc_t=anc_t, mask_A=mask_A,
                half1=v_folds >= 3, v_folds=v_folds, t_folds=folds.astype(np.int32), T5=t5, T10=t10, T_w=weight,
                ref_ranks=refs, shifted_cols=changed)


def make_smoke_inputs(root):
    rng = np.random.default_rng(12321)
    bd, ed, td = (root / k for k in ("base", "extra", "targets"))
    for d in (bd, ed, td):
        d.mkdir(parents=True, exist_ok=True)
    feats = ["N16Z", "c_cat", "f1", "z_c3_dec_sum", "log1p_H", "z_cos_u", "fresh_minus_stale_imp"]
    for split, f0 in (("val", 10), ("test", 100)):
        length = np.tile(np.array([6, 11, 5, 12, 8], np.int32), 7)
        left = np.r_[0, length.cumsum()[:-1]].astype(np.int32)
        n = int(length.sum())
        fid = np.arange(f0, f0 + len(length), dtype=np.int32)
        fids = np.repeat(fid, length)
        items = np.arange(n, dtype=np.int32)
        y = np.zeros(n, dtype=np.int8)
        y[left + 1] = 1
        x = rng.normal(size=(n, len(feats))).astype(np.float32)
        z = feed_z(x[:, 0], left, length)
        x[:, 1] = rng.integers(0, 3, size=n)
        np.savez(bd / f"{split}_meta.npz", features=np.array(feats), left=left, right=left+length,
                 length=length, z=z, y=y, logm=np.repeat(np.log1p(length), length).astype(np.float32), fids=fids, items=items)
        extra = np.column_stack((z + rng.normal(size=n).astype(np.float32) * .2,
                                 np.full(n, 7777777., np.float32), rng.normal(size=n).astype(np.float32), x[:, 2]))
        np.save(ed / f"extra_{split}_X.npy", extra)
        if split == "val":
            np.savez(bd / "val_users.npz", feed_id=fid, user_id=np.arange(len(fid)), timestamp=np.arange(len(fid)))
            np.save(bd / "val_X.npy", x)
        else:
            x.T.tofile(bd / "test_columns.bin")
            np.save(td / "test_folds_canon.npy", np.arange(len(length), dtype=np.int32) % 5)
            for name in ("T_norm_top5_canon", "T_norm_top10_canon"):
                np.save(td / f"{name}.npy", rng.normal(size=n).astype(np.float32))
            np.save(td / "T_std_top10_canon.npy", np.ones(n, np.float32))
            for i in range(1, 6):
                np.save(td / f"r_p{i}.npy", ranks(rng.normal(size=n), left, length))
    (ed / "extra_meta.json").write_text(json.dumps({"features": ["own_n16_plus_new", "cd_bait", "own_bnet21_ep3", "f1"], "is_cd": [False, True, False, False]}), encoding="utf-8")
    (bd / "manifest.json").write_text("{}", encoding="utf-8")
