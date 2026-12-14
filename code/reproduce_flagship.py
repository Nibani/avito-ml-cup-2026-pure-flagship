"""Reproduce Final Gen-4.5 Pure Own-Dev Flagship Ensembles (Attempt #4 & Attempt #3)."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ.setdefault(_env, "2")

ARCHIVE_ROOT = Path(__file__).resolve().parent.parent
LEVEL3_DIR = ARCHIVE_ROOT / "code" / "level3"
if str(LEVEL3_DIR) not in sys.path:
    sys.path.insert(0, str(LEVEL3_DIR))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import build_level3_submission_0712 as l3  # noqa: E402
from s6_clean_data import feed_z  # noqa: E402

PINNED_LAYOUT_SHA = "f791ce2490c126af122c5ddab539223564616d6ef44c138319dfbd6552c2deb8"
PINNED_ORTH7_SHA = "1ffdeac2bd5e5e340a1d766f8d78cd61d9da35186ead0e0d23e09ff8c131ddd0"
EXPECTED_SHA = {
    "attempt3": "6f828536d83c16de1f4b7a8cae2289c9439ffbcd548642ce6b19e6db20fd6f36",
    "attempt4": "b20247d54118f91331393cc4bba81ea61d964123c1dad6822b5a6a6464736593",
}
EXPECTED_VAL = {
    "attempt3": {"M_len": 0.398004, "A_disjoint": 0.404837, "Oracle_B": 0.404467, "LU50": 0.354069},
    "attempt4": {"M_len": 0.398156, "A_disjoint": 0.404985, "Oracle_B": 0.404587, "LU50": 0.354211},
}
DEFAULT_LOCAL_SAMPLE = ARCHIVE_ROOT / "sample_submission.parquet"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while ch := f.read(8 << 20):
            h.update(ch)
    return h.hexdigest()


def load_verified_pure(name: str, folder: Path, layouts: dict) -> tuple[np.ndarray, np.ndarray]:
    l3.c.require(folder.is_dir(), f"{name} missing dir: {folder}")
    man_p = folder / "forecast_manifest.json"
    if man_p.is_file():
        doc = json.loads(man_p.read_text(encoding="utf-8"))
        l3.c.require(doc.get("status") == "COMPLETE", f"{name} status={doc.get('status')}")
        l3.c.require(float(doc.get("external_pack_fraction", -1.0)) == 0.0, f"{name} external_pack_fraction!=0")
        l3.c.require(doc.get("external_teacher") is False, f"{name} external_teacher!=False")
        l3.c.require(doc.get("test_labels_read") is False, f"{name} test_labels_read!=False")
        l3.c.require(not bool(doc.get("fixture", False)), f"{name} fixture=True")
    fc, _ = l3.load_forecast(folder, layouts, False)
    return (
        l3.z(fc["val"], layouts["val"]).astype(np.float32),
        l3.z(fc["test"], layouts["test"]).astype(np.float32),
    )


def power_mean_scores(weighted_probs: list[tuple[float, np.ndarray]], q: float) -> np.ndarray:
    n = len(weighted_probs[0][1])
    acc = np.zeros(n, dtype=np.float64)
    for w, p in weighted_probs:
        acc += w * np.power(np.clip(p, 1e-12, 1.0), q)
    return np.power(np.clip(acc, 1e-30, None), 1.0 / q)


def norm_prob32(p: np.ndarray, lo) -> np.ndarray:
    p64 = np.asarray(p, dtype=np.float64)
    return (p64 / np.repeat(np.add.reduceat(p64, lo.left), lo.length)).astype(np.float32)


def power_mean_exact64_clip(weighted_probs: list[tuple[float, np.ndarray]], q: float, lo) -> np.ndarray:
    acc64 = sum(w * np.power(np.clip(p.astype(np.float64), 1e-12, 1.0), q) for w, p in weighted_probs)
    sc64 = np.power(np.clip(acc64, 1e-30, None), 1.0 / q)
    return sc64 / np.repeat(np.add.reduceat(sc64, lo.left), lo.length)


def power_mean_exact64_raw(weighted_probs: list[tuple[float, np.ndarray]], q: float, lo) -> np.ndarray:
    acc64 = sum(w * np.power(p.astype(np.float64), q) for w, p in weighted_probs)
    sc64 = np.power(acc64, 1.0 / q)
    return sc64 / np.repeat(np.add.reduceat(sc64, lo.left), lo.length)


def feed_z_val64(x: np.ndarray, left: np.ndarray, length: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x64, dtype=np.float64)
    for l, n in zip(left, length):
        seg = x64[l : l + n]
        m = seg.mean()
        s = seg.std()
        if s < 1e-6:
            s = 1e-6
        out[l : l + n] = (seg - m) / s
    return out


def prob_to_z32(p: np.ndarray, lo) -> np.ndarray:
    return feed_z(np.log(np.clip(p.astype(np.float64), 1e-12, 1.0)), lo.left, lo.length).astype(np.float32)


def apply_mmr_topk20(z_scores: np.ndarray, cat: np.ndarray, left: np.ndarray, length: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    out = np.empty_like(z_scores, dtype=np.float64)
    n_feeds = len(left)
    eq12 = 0
    for fi in range(n_feeds):
        l = int(left[fi])
        n = int(length[fi])
        zs = z_scores[l : l + n]
        cs = cat[l : l + n]
        k = min(20, n)
        used = np.zeros(n, dtype=bool)
        counts: dict[int, int] = {}
        chosen = []
        for _ in range(k):
            best_j = -1
            best_val = -1e18
            for j in range(n):
                if used[j]:
                    continue
                val = float(zs[j]) - lam * counts.get(int(cs[j]), 0)
                if val > best_val:
                    best_val = val
                    best_j = j
            used[best_j] = True
            chosen.append(best_j)
            cj = int(cs[best_j])
            counts[cj] = counts.get(cj, 0) + 1
        for rank_pos, j in enumerate(chosen):
            out[l + j] = 1000.0 - rank_pos
        rem_mask = ~used
        if rem_mask.any():
            rem_z = zs[rem_mask]
            out[l : l + n][rem_mask] = rem_z - float(rem_z.max()) - 1.0
        if len(chosen) >= 2 and cs[chosen[0]] == cs[chosen[1]]:
            eq12 += 1
    return out, round(eq12 / n_feeds * 100.0, 3)


def count_ties(arr: np.ndarray, left: np.ndarray, length: np.ndarray) -> int:
    cnt = 0
    for l, n in zip(left, length):
        seg = np.sort(arr[l : l + n])
        if np.any(seg[1:] == seg[:-1]):
            cnt += 1
    return cnt


def export_verified_parquet(t_lo, scores: np.ndarray, out_parquet: Path, sample_path: Path) -> tuple[str, str]:
    sample = pl.read_parquet(sample_path, columns=["feed_id", "item_id"])
    s_feed = sample["feed_id"].to_numpy()
    s_item = sample["item_id"].to_numpy()
    l3.c.require(len(s_feed) == len(t_lo.feed), f"sample row count mismatch: {len(s_feed)} vs {len(t_lo.feed)}")

    sc64 = np.asarray(scores, dtype=np.float64)
    l3.c.require(sc64.shape == t_lo.feed.shape and np.isfinite(sc64).all(), "NaN/inf in export scores")

    sc32 = sc64.astype(np.float32)
    if count_ties(sc32, t_lo.left, t_lo.length) == 0:
        sc_use = sc32
    else:
        l3.c.require(count_ties(sc64, t_lo.left, t_lo.length) == 0, "Detected float64 ties")
        sc_use = sc64

    pred_df = pl.DataFrame({
        "feed_id": np.asarray(t_lo.feed, dtype=s_feed.dtype),
        "item_id": np.asarray(t_lo.item, dtype=s_item.dtype),
        "score": sc_use,
    })
    if np.array_equal(s_feed, t_lo.feed) and np.array_equal(s_item, t_lo.item):
        out_df = pred_df
    else:
        out_df = sample.join(pred_df, on=["feed_id", "item_id"], how="left")
        l3.c.require(out_df["score"].null_count() == 0 and out_df.height == len(s_feed), "alignment join failed")

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    out_df.write_parquet(out_parquet)
    rb = pl.read_parquet(out_parquet)
    l3.c.require(rb["feed_id"].equals(sample["feed_id"]) and rb["item_id"].equals(sample["item_id"]), "readback key mismatch")
    l3.c.require(rb["score"].null_count() == 0, "readback nulls")
    return sha256_file(out_parquet), str(rb.schema["score"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", choices=("attempt4", "attempt3"), default="attempt4")
    ap.add_argument("--export-parquet", type=Path, default=None, help="Optional output parquet path")
    ap.add_argument("--sample-submission", type=Path, default=None, help="Optional competition sample_submission.parquet for exact row ordering")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional evaluation report JSON path")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    l3.c.nb.set_num_threads(args.threads)
    layout_dir = ARCHIVE_ROOT / "layout"
    models_dir = ARCHIVE_ROOT / "models"
    orth7_dir = models_dir / "orth7_sealed"

    layouts, unseen, _, _ = l3.layout_from_bundle(layout_dir, PINNED_LAYOUT_SHA, False)
    banks, _ = l3.open_base(orth7_dir, PINNED_ORTH7_SHA, layouts, False)
    v, t = layouts["val"], layouts["test"]
    fold = v.folds(False)

    s21 = l3.load_forecast(models_dir / "Gen3_CLEAN_s21", layouts, False)[0]
    s23 = l3.load_forecast(models_dir / "Gen3_CLEAN_s23_k48", layouts, False)[0]
    m2cf3 = l3.load_forecast(models_dir / "M2CFv3_ValFT_3seed", layouts, False)[0]
    m1_2s = l3.load_forecast(models_dir / "M1v3_ValFT_2seed", layouts, False)[0]
    s20_3s_v, s20_3s_t = load_verified_pure("S20_3s", models_dir / "Gen3_CLEAN_s20_3seed", layouts)
    g45_s20_v, g45_s20_t = load_verified_pure("Gen45_S20", models_dir / "Gen45_s20", layouts)

    beta = 0.30
    q = 1.20

    def build_slots(banks_s: dict, lo, split: str, s20_3s_arr: np.ndarray, g45_arr: np.ndarray, cast32: bool):
        p_n67 = l3.probs(banks_s["N67"], lo, 0.50, beta)
        p_s19 = l3.probs(banks_s["Gen2_S19"], lo, 0.50, beta)
        p_s21 = l3.probs(l3.z(s21[split], lo), lo, 0.45, beta)
        p_s23 = 0.50 * l3.probs(banks_s["S23v2"], lo, 0.50, beta) + 0.50 * l3.probs(l3.z(s23[split], lo), lo, 0.45, beta)
        p_vft3 = 0.50 * l3.probs(banks_s["ValFT3"], lo, 0.50, beta) + 0.50 * l3.probs(l3.z(m1_2s[split], lo), lo, 0.45, beta)
        p_v4 = l3.probs(l3.z(m2cf3[split], lo), lo, 0.50, beta)
        p_s20 = 0.50 * l3.probs(banks_s["S20v2"], lo, 0.50, beta) + 0.50 * (
            0.50 * l3.probs(s20_3s_arr, lo, 0.55, beta) + 0.50 * l3.probs(g45_arr, lo, 0.50, beta)
        )
        if cast32:
            p_s23 = p_s23.astype(np.float32)
            p_vft3 = p_vft3.astype(np.float32)
            p_s20 = p_s20.astype(np.float32)
        return {
            "n67": (0.27, p_n67),
            "s19": (0.30, p_s19),
            "s21": (0.11, p_s21),
            "s23": (0.09, p_s23),
            "vft3": (0.12, p_vft3),
            "v4": (0.03, p_v4),
            "s20": (0.08, p_s20),
        }

    cast32 = args.variant == "attempt4"
    slots_v = build_slots(banks["val"], v, "val", s20_3s_v, g45_s20_v, cast32=cast32)
    slots_t = build_slots(banks["test"], t, "test", s20_3s_t, g45_s20_t, cast32=cast32)
    del s21, s23, m2cf3, m1_2s, banks, s20_3s_v, s20_3s_t, g45_s20_v, g45_s20_t
    gc.collect()

    if args.variant == "attempt3":
        val_pred = norm_prob32(power_mean_scores(list(slots_v.values()), q), v)
        test_pred = power_mean_exact64_raw(list(slots_t.values()), q, t)
    else:
        n67bc_v, n67bc_t = load_verified_pure("N67v2_bc63", models_dir / "N67v2_bc63", layouts)
        v4_4s_v, v4_4s_t = load_verified_pure("V4v3_4s", models_dir / "V4v3_ValFT_4seed", layouts)
        v6_ft_v, v6_ft_t = load_verified_pure("V6_valft", models_dir / "V6_ValFT_2seed", layouts)

        with np.load(layout_dir / "layout_val.npz", allow_pickle=False) as lv:
            cat_val = np.asarray(lv["category"], dtype=lv["category"].dtype)
        with np.load(layout_dir / "layout_test.npz", allow_pickle=False) as lt:
            cat_test = np.asarray(lt["category"], dtype=lt["category"].dtype)

        def mix_gate(p_orig: np.ndarray, p_cand: np.ndarray, frac: float, gate_vec: np.ndarray) -> np.ndarray:
            a = (frac * gate_vec).astype(np.float32)
            return ((1.0 - a) * p_orig + a * p_cand).astype(np.float32)

        g60_v = (np.repeat(v.length, v.length) > 60.0).astype(np.float32)
        slots_v["s19"] = (0.30, mix_gate(slots_v["s19"][1], l3.probs(n67bc_v, v, 1.35, beta), 0.25, g60_v))
        p_v46_v = (0.50 * l3.probs(v4_4s_v, v, 0.50, beta) + 0.50 * l3.probs(v6_ft_v, v, 0.60, beta)).astype(np.float32)
        slots_v["v4"] = (0.03, mix_gate(slots_v["v4"][1], p_v46_v, 0.25, g60_v))
        pv_bb = norm_prob32(power_mean_scores(list(slots_v.values()), q), v)
        val_pred, _ = apply_mmr_topk20(prob_to_z32(pv_bb, v), cat_val, v.left, v.length, 0.010)

        g60_t = (np.repeat(t.length, t.length) > 60.0).astype(np.float32)
        slots_t["s19"] = (0.30, mix_gate(slots_t["s19"][1], l3.probs(n67bc_t, t, 1.35, beta), 0.25, g60_t))
        p_v46_t = (0.50 * l3.probs(v4_4s_t, t, 0.50, beta) + 0.50 * l3.probs(v6_ft_t, t, 0.60, beta)).astype(np.float32)
        slots_t["v4"] = (0.03, mix_gate(slots_t["v4"][1], p_v46_t, 0.25, g60_t))
        pt64 = power_mean_exact64_clip(list(slots_t.values()), q, t)
        zt64 = feed_z_val64(np.log(np.clip(pt64, 1e-12, 1.0)), t.left, t.length)
        test_pred, _ = apply_mmr_topk20(zt64, cat_test, t.left, t.length, 0.010)

    raw_m = l3.c.metrics(v, t, unseen, fold, val_pred)
    metrics = {k: round(float(raw_m[k]), 6) for k in ("M_len", "A_disjoint", "Oracle_B", "D2xB", "LU50", "short20", "unseen")}
    print(f"REPRO_METRICS ({args.variant}):", json.dumps(metrics, indent=2), flush=True)
    for k, exp_v in EXPECTED_VAL[args.variant].items():
        l3.c.require(abs(metrics[k] - exp_v) <= 3e-6, f"{args.variant} {k} mismatch: {metrics[k]} vs {exp_v}")

    out_doc = {"variant": args.variant, "metrics": metrics, "external_pack_fraction": 0.0, "external_teacher": False}

    tmp_sample_ctx = None
    try:
        if args.export_parquet is not None:
            sample_path = args.sample_submission
            exact_sample_order = False
            if sample_path is not None:
                exact_sample_order = True
            elif DEFAULT_LOCAL_SAMPLE.is_file():
                sample_path = DEFAULT_LOCAL_SAMPLE
                exact_sample_order = True
            else:
                tmp_sample_ctx = tempfile.TemporaryDirectory(prefix="avito-repro-sample-")
                sample_path = Path(tmp_sample_ctx.name) / "canonical_sample.parquet"
                pl.DataFrame({"feed_id": t.feed, "item_id": t.item, "score": np.zeros(len(t.feed), np.float32)}).write_parquet(sample_path)
                print("NOTE: sample_submission.parquet not provided; exporting in canonical (feed_id, item_id) order.", flush=True)
            got_sha, dtype_str = export_verified_parquet(t, test_pred, args.export_parquet, sample_path)
            print(f"EXPORT_PARQUET={args.export_parquet} dtype={dtype_str} sha256={got_sha} exact_sample_order={exact_sample_order}", flush=True)
            out_doc["parquet_sha256"] = got_sha
            out_doc["score_dtype"] = dtype_str
            if exact_sample_order:
                exp_sha = EXPECTED_SHA[args.variant]
                l3.c.require(got_sha == exp_sha, f"{args.variant} Parquet SHA mismatch: {got_sha} != {exp_sha}")
                print(f"BITWISE_PARQUET_MATCH ({args.variant})=OK", flush=True)
    finally:
        if tmp_sample_ctx is not None:
            tmp_sample_ctx.cleanup()

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
