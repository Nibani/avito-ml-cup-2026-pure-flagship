"""Shared Stage-2 v3 utilities: sanitization, extra NPZ loader, donor within-cat block, feed/Day-2 weights, Full Refit, and EX01 PL export.

Strict contracts:
- 100% pure own-development (0% external packs), zero Test label reads.
- Zero leakage: sanitization, extra NPZ loading, within-cat donor features, and feed weights
  depend strictly on label-free covariates and clean Stage-1 donors.
- Zero OOF contamination: --full-refit (and its --fullrefit-day2-weight recency tilt) runs
  strictly AFTER canonical 5-fold OOF finishes and writes only separate files
  (test_scores_fullrefit.npz, test_scores_blend50.npz, fullrefit_manifest.json).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numba as nb
import numpy as np

_HERE = str(Path(__file__).resolve().parent)
DIAG21 = Path(__file__).resolve().parents[1]
if str(DIAG21) not in sys.path:
    sys.path.append(str(DIAG21))

from n40_blend_ops import probabilities  # noqa: E402
from s15_feat_io import CANON, key_sha, sha  # noqa: E402
from s18_final_blender import FOLD_SHA, json_out, require  # noqa: E402
from s6_clean_data import feed_z  # noqa: E402
from ultra_v2_export import save_forecast  # noqa: E402

# Helper imports from work/diag21 may prepend work/diag21 to sys.path; keep _HERE pinned first
# so sibling v3 modules in mutant_stage2_v3_0612/ always resolve locally.
if _HERE in sys.path:
    sys.path.remove(_HERE)
sys.path.insert(0, _HERE)


FEED_WEIGHT_MODES = ("uniform", "inv_len", "inv_sqrt_len")
UNSEEN_WEIGHT_SCOPES = ("long_unseen", "all_unseen", "hard_long_unseen50")
SANITIZE_MODES = ("none", "tier1", "tier1_louz", "tier12_louz")
DEFAULT_SANITIZE_MODE = "tier1_louz"
DEFAULT_FULLREFIT_DAY2_WEIGHT = 1.40
PL_SOFTMAX_T = 1.3
EX01 = frozenset((0, 1))

# Exact Agent-6 sanitization blocklists from global_research_0408_0612/06_gap_elimination.json.
TIER1_HARD_DROP: tuple[str, ...] = (
    "s15_item_test_freq",
    "v4p_log_bg_actors_per_day",
    "v4p_hrs_to_split_end_cap24",
    "v4p_has_future_pair",
    "f1_other_mean",
    "f3_other_mean",
    "f5_other_mean",
    "s9apex__dt_since_tr_last_h",
    "c3m_d_recency_tr_h",
    "imp_span_h",
    "imp_age_h",
    "cat_xhist_future_click_cnt",
    "cat_xhist_future_src1_click_cnt",
    "cat_xhist_future_contact_cnt",
    "cat_xhist_future_rec15_click_cnt",
    "cat_item_shows_future_all",
    "rk_log_th_fut_rate",
    "hours_since_first_seen_item",
    "item_shows_past_all",
    "item_lifespan_frac_elapsed",
    "s12_f_traj_f5_left_censored",
    "s12_f_traj_f4_left_censored",
    "s12_f_traj_f2_left_censored",
)
assert len(TIER1_HARD_DROP) == 23

TIER2_CLEAN_DROP: tuple[str, ...] = (
    "xhist_future_ctr_feed_rank",
    "xhist_future_ctr_feed_z",
    "xhist_future_rec15_click_cnt_feed_rank",
    "xhist_future_rec15_click_cnt_feed_z",
    "s8__f4_fut_slope_feed_z",
    "s8__f5_first_chg_sign_feed_z",
    "s12_f_traj_f5_next_gap_s",
    "s12_f_traj_f4_next_gap_s",
    "s12_f_traj_f2_next_gap_s",
    "hours_to_next_other_show",
    "hours_to_last_seen_item",
    "df5_next_mul_f4",
    "s12_f_traj_df5_next",
    "delta_f5_next",
    "m15_imp_wmean",
    "m15_strong_ratio_pct",
    "m15_strong_per_imp_pct",
    "m15_strong_ratio_z",
    "m15_strong_per_imp_z",
    "m15_hist_per_imp",
    "g_knn_win_hist_per_imp_pct",
    "g_knn_win_hist_per_imp_z",
    "g_knn_win_imp_cnt",
    "rk_log_th_all_rate",
    "rk_log_imp_all_rate",
    "rk_log_imp_pm24_rate",
)
assert len(TIER2_CLEAN_DROP) == 26

TIER3_LOU_FEEDZ_REPLACE: tuple[str, ...] = (
    "lou2_t1s1",
    "lou2_t1_other",
    "lou2_strong_t2",
    "lou2_strong_t3",
    "lou2_strong_feed",
    "lou2_strong_any",
    "lou2_hist_all",
    "lou2_rec5",
    "lou2_rec20",
    "lou2_rec64",
    "lou2_feed_cnt",
    "lou2_after_t1s1",
    "lou2_before_t1s1",
    "lou2_near24h_t1s1",
    "lou2_after_feed_cnt",
    "lou_hist_all",
    "lou_hist_click",
    "lou_hist_strong",
    "lou_hist_rec20",
    "lou_feed_cnt",
    "v4p_lou_t1s1_before",
    "v4p_lou_t1s1_after",
    "v4p_lou_shown_actors",
    "v4p_lou_recent20_actors",
)
assert len(TIER3_LOU_FEEDZ_REPLACE) == 24

LOU2_FEEDZ_EXTRA_COLS: tuple[str, ...] = (
    "lou2_ctr_t1s1_feed_z",
    "lou2_t1s1_feed_z",
    "lou2_clicker_uemb_feed_z",
    "lou2_ctr_t1s1_cat_diff",
)

TIER1_HARD_DROP_SET = frozenset(TIER1_HARD_DROP)
TIER2_CLEAN_DROP_SET = frozenset(TIER2_CLEAN_DROP)
TIER3_LOU_FEEDZ_SET = frozenset(TIER3_LOU_FEEDZ_REPLACE)

# Agent-4 Bug #6: force-keep N16Z and top Gen-0 family columns in stock `must`.
GEN0_FORCE_KEEP_EXACT = frozenset((
    "N16Z",
    "fam_gen12",
    "fam_t14",
    "fam_k3",
    "fam_p5b",
    "own_cfctrl21w",
    "own_gctrl21w",
    "std_all17",
))
GEN0_FORCE_KEEP_PREFIXES = ("own_bnet21",)


def is_gen0_force_keep(col_name: str) -> bool:
    return col_name in GEN0_FORCE_KEEP_EXACT or col_name.startswith(GEN0_FORCE_KEEP_PREFIXES)


def sanitize_drop_sets(mode: str) -> tuple[frozenset[str], frozenset[str], bool]:
    """Return (drop_tier1_set, drop_tier2_set, apply_tier3_louz) for a sanitize mode."""
    require(mode in SANITIZE_MODES, f"invalid --sanitize-mode: {mode!r} (expected one of {SANITIZE_MODES})")
    if mode == "none":
        return frozenset(), frozenset(), False
    if mode == "tier1":
        return TIER1_HARD_DROP_SET, frozenset(), False
    if mode == "tier1_louz":
        return TIER1_HARD_DROP_SET, frozenset(), True
    return TIER1_HARD_DROP_SET, TIER2_CLEAN_DROP_SET, True


@nb.njit(cache=False)
def _within_feed_cat_diff_numba(
    values: np.ndarray,
    cat: np.ndarray,
    left: np.ndarray,
    length: np.ndarray,
) -> np.ndarray:
    """Candidate value minus same-category mean inside each feed (permutation-equivariant)."""
    n_rows = len(values)
    out = np.zeros(n_rows, dtype=np.float32)
    for f in range(len(left)):
        a = int(left[f])
        m = int(length[f])
        if m <= 1:
            continue
        cats = cat[a : a + m]
        order = np.argsort(cats, kind="mergesort")
        i = 0
        while i < m:
            ck = cats[order[i]]
            j = i + 1
            while j < m and cats[order[j]] == ck:
                j += 1
            g = j - i
            if g > 1:
                s = 0.0
                cnt = 0
                for t in range(i, j):
                    v = values[a + order[t]]
                    if np.isfinite(v):
                        s += v
                        cnt += 1
                if cnt > 0:
                    mu = s / cnt
                    for t in range(i, j):
                        idx = a + order[t]
                        v = values[idx]
                        out[idx] = np.float32(v - mu) if np.isfinite(v) else np.float32(0.0)
            i = j
    return out


def parse_drop_cols_arg(raw_arg: str | list[str] | set[str] | frozenset[str] | None) -> frozenset[str]:
    """Parse `--drop-extra-cols COL1,COL2,...` (accepts comma/semicolon string, list, or set)."""
    if not raw_arg:
        return frozenset()
    if isinstance(raw_arg, (set, frozenset)):
        return frozenset(str(c).strip() for c in raw_arg if str(c).strip())
    items = [raw_arg] if isinstance(raw_arg, str) else list(raw_arg)
    out: set[str] = set()
    for entry in items:
        if not entry:
            continue
        for seg in str(entry).replace(";", ",").split(","):
            name = seg.strip()
            if name:
                out.add(name)
    return frozenset(out)


def sanitize_extras(
    extras: dict[str, np.ndarray],
    extra_col_names: list[str],
    candidates: dict,
    *,
    mode: str = DEFAULT_SANITIZE_MODE,
    extra_drop_cols: str | list[str] | set[str] | frozenset[str] | None = None,
) -> tuple[dict[str, np.ndarray], list[str], dict]:
    """Apply Agent-6 Tier-1/Tier-2 drops, custom --drop-extra-cols drops, Tier-3 LOU feed_z replacement, and 4 lou2_*_feed_z cols."""
    drop_t1, drop_t2, apply_louz = sanitize_drop_sets(mode)
    drop_custom = parse_drop_cols_arg(extra_drop_cols)
    col_names = list(extra_col_names)
    splits = list(candidates.keys())
    before_count = len(col_names)

    if mode == "none" and not drop_custom:
        return (
            extras,
            col_names,
            {
                "mode": mode,
                "extra_cols_before": before_count,
                "extra_cols_after": before_count,
                "dropped_tier1_count": 0,
                "dropped_tier1_cols": [],
                "dropped_tier2_count": 0,
                "dropped_tier2_cols": [],
                "dropped_custom_count": 0,
                "dropped_custom_cols": [],
                "transformed_tier3_louz_count": 0,
                "transformed_tier3_louz_cols": [],
                "added_lou2_feedz_count": 0,
                "added_lou2_feedz_cols": [],
            },
        )

    for sp in splits:
        require(
            extras[sp].shape[1] == len(col_names),
            f"sanitize_extras width mismatch on {sp}: {extras[sp].shape[1]} vs {len(col_names)}",
        )

    out_extras = {sp: np.array(extras[sp], dtype=np.float32, copy=True) for sp in splits}
    name_to_idx = {c: i for i, c in enumerate(col_names)}

    # Step 1: Compute any missing LOU2 feed_z/cat_diff cols from raw LOU2 sources BEFORE in-place replace.
    added_cols: list[str] = []
    added_arrays: dict[str, list[np.ndarray]] = {sp: [] for sp in splits}
    if apply_louz:
        def _maybe_add(target_name: str, src_name: str, kind: str) -> None:
            if target_name in name_to_idx or src_name not in name_to_idx:
                return
            src_idx = name_to_idx[src_name]
            added_cols.append(target_name)
            for sp in splits:
                cand = candidates[sp]
                lo = cand.layout
                raw_col = np.nan_to_num(out_extras[sp][:, src_idx], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                if kind == "feed_z":
                    val = feed_z(raw_col, lo.left, lo.length).astype(np.float32)
                else:
                    val = _within_feed_cat_diff_numba(raw_col, cand.cat, lo.left, lo.length)
                added_arrays[sp].append(val)

        _maybe_add("lou2_ctr_t1s1_feed_z", "lou2_ctr_t1s1", "feed_z")
        _maybe_add("lou2_t1s1_feed_z", "lou2_t1s1", "feed_z")
        _maybe_add("lou2_clicker_uemb_feed_z", "lou2_clicker_uemb_cos", "feed_z")
        _maybe_add("lou2_ctr_t1s1_cat_diff", "lou2_ctr_t1s1", "cat_diff")

    # Step 2: Replace Tier-3 raw LOU count columns with within-feed feed_z (keep has_*/ctr_*/resid intact).
    transformed_cols: list[str] = []
    if apply_louz:
        for idx, cname in enumerate(col_names):
            if cname in TIER3_LOU_FEEDZ_SET:
                transformed_cols.append(cname)
                for sp in splits:
                    lo = candidates[sp].layout
                    raw_col = np.nan_to_num(out_extras[sp][:, idx], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                    out_extras[sp][:, idx] = feed_z(raw_col, lo.left, lo.length).astype(np.float32)

    if added_cols:
        for sp in splits:
            extra_block = np.column_stack(added_arrays[sp]).astype(np.float32, copy=False)
            out_extras[sp] = np.column_stack((out_extras[sp], extra_block)).astype(np.float32, copy=False)
        col_names.extend(added_cols)

    # Step 3: Drop Tier-1 (and Tier-2 if tier12_louz) + any explicit --drop-extra-cols columns.
    dropped_t1 = [c for c in col_names if c in drop_t1]
    dropped_t2 = [c for c in col_names if c in drop_t2 and c not in drop_t1]
    dropped_custom = [c for c in col_names if c in drop_custom and c not in drop_t1 and c not in drop_t2]
    drop_all = drop_t1 | drop_t2 | drop_custom
    keep_idx = [i for i, c in enumerate(col_names) if c not in drop_all]
    final_names = [col_names[i] for i in keep_idx]
    for sp in splits:
        if keep_idx:
            out_extras[sp] = np.ascontiguousarray(out_extras[sp][:, keep_idx], dtype=np.float32)
        else:
            out_extras[sp] = np.empty((len(candidates[sp].layout.feed), 0), dtype=np.float32)

    report = {
        "mode": mode,
        "extra_cols_before": before_count,
        "extra_cols_after": len(final_names),
        "dropped_tier1_count": len(dropped_t1),
        "dropped_tier1_cols": dropped_t1,
        "dropped_tier2_count": len(dropped_t2),
        "dropped_tier2_cols": dropped_t2,
        "dropped_custom_count": len(dropped_custom),
        "dropped_custom_cols": dropped_custom,
        "transformed_tier3_louz_count": len(transformed_cols),
        "transformed_tier3_louz_cols": transformed_cols,
        "added_lou2_feedz_count": len(added_cols),
        "added_lou2_feedz_cols": added_cols,
    }
    return out_extras, final_names, report


def sanitize_stock_plan(
    stock_names: list[str],
    stock_must: list[str],
    *,
    mode: str = DEFAULT_SANITIZE_MODE,
) -> tuple[list[str], list[str], list[int], dict]:
    """Filter stock column roster & must list under sanitization mode, force-keeping Gen-0 cols."""
    drop_t1, drop_t2, apply_louz = sanitize_drop_sets(mode)
    drop_all = drop_t1 | drop_t2

    dropped_t1 = [n for n in stock_names if n in drop_t1]
    dropped_t2 = [n for n in stock_names if n in drop_t2]
    kept_names = [n for n in stock_names if n not in drop_all]
    kept_set = set(kept_names)

    # Filter out any dropped columns from must (e.g. s15_item_test_freq is in legacy COMPACT!)
    must_filtered = [n for n in stock_must if n in kept_set]
    must_set = set(must_filtered)
    gen0_added = [n for n in kept_names if is_gen0_force_keep(n) and n not in must_set]
    must_final = must_filtered + gen0_added

    tier3_indices = [i for i, n in enumerate(stock_names) if apply_louz and n in TIER3_LOU_FEEDZ_SET and n in kept_set]
    report = {
        "mode": mode,
        "stock_cols_before": len(stock_names),
        "stock_cols_after": len(kept_names),
        "dropped_tier1_count": len(dropped_t1),
        "dropped_tier1_cols": dropped_t1,
        "dropped_tier2_count": len(dropped_t2),
        "dropped_tier2_cols": dropped_t2,
        "transformed_tier3_louz_count": len(tier3_indices),
        "transformed_tier3_louz_cols": [stock_names[i] for i in tier3_indices],
        "gen0_force_kept_cols": [n for n in kept_names if is_gen0_force_keep(n)],
    }
    return kept_names, must_final, tier3_indices, report


def merge_sanitization_reports(extra_rep: dict | None, stock_rep: dict | None, mode: str) -> dict:
    """Combine extra-panel and stock sanitization receipts into one concise report dict."""
    e = extra_rep or {}
    s = stock_rep or {}
    d1 = list(e.get("dropped_tier1_cols", [])) + list(s.get("dropped_tier1_cols", []))
    d2 = list(e.get("dropped_tier2_cols", [])) + list(s.get("dropped_tier2_cols", []))
    dc = list(e.get("dropped_custom_cols", []))
    t3 = list(e.get("transformed_tier3_louz_cols", [])) + list(s.get("transformed_tier3_louz_cols", []))
    a4 = list(e.get("added_lou2_feedz_cols", []))
    return {
        "mode": mode,
        "dropped_tier1_count": len(d1),
        "dropped_tier1_cols": d1,
        "dropped_tier2_count": len(d2),
        "dropped_tier2_cols": d2,
        "dropped_custom_count": len(dc),
        "dropped_custom_cols": dc,
        "dropped_total_count": len(d1) + len(d2) + len(dc),
        "transformed_tier3_louz_count": len(t3),
        "transformed_tier3_louz_cols": t3,
        "added_lou2_feedz_count": len(a4),
        "added_lou2_feedz_cols": a4,
        "gen0_force_kept_cols": list(s.get("gen0_force_kept_cols", [])),
        "extra_cols_before": int(e.get("extra_cols_before", 0)),
        "extra_cols_after": int(e.get("extra_cols_after", 0)),
        "stock_cols_before": int(s.get("stock_cols_before", 0)),
        "stock_cols_after": int(s.get("stock_cols_after", 0)),
    }


def parse_extra_panel_npzs_arg(raw_arg: str | list[str] | None) -> list[str]:
    """Parse `--extra-panel-npzs PATH1,PATH2,...` (accepts repeatable list, semicolon-separated, or comma-separated).

    Semicolons (`;`) always separate distinct panel specs even when `#col1,col2` selectors are present.
    Segments without `#` are additionally split on commas (`,`).
    """
    if not raw_arg:
        return []
    items = [raw_arg] if isinstance(raw_arg, str) else list(raw_arg)
    specs: list[str] = []
    for entry in items:
        if not entry:
            continue
        for seg in str(entry).split(";"):
            seg = seg.strip()
            if not seg:
                continue
            if "#" not in seg:
                parts = [p.strip() for p in seg.split(",") if p.strip()]
                specs.extend(parts)
            else:
                specs.append(seg)
    return specs


def _decode_str_array(arr: np.ndarray) -> list[str]:
    out: list[str] = []
    for x in arr:
        if isinstance(x, (bytes, np.bytes_)):
            out.append(x.decode("utf-8"))
        else:
            out.append(str(x))
    return out


def load_extra_panel_npzs(
    raw_specs: str | list[str] | None,
    layouts: dict,
    *,
    existing_extras: dict[str, np.ndarray] | None = None,
    existing_col_names: list[str] | None = None,
    existing_receipts: dict | None = None,
    drop_cols: str | list[str] | set[str] | frozenset[str] | None = None,
) -> tuple[dict[str, np.ndarray], dict, list[str]]:
    """Load arbitrary extra aligned NPZ panels (`val`, `test`, `columns`/`cols`/`names`) into Stage-2 matrices."""
    specs = parse_extra_panel_npzs_arg(raw_specs)
    drop_set = parse_drop_cols_arg(drop_cols)
    extras = (
        {s: np.asarray(existing_extras[s], dtype=np.float32) for s in layouts}
        if existing_extras is not None
        else {s: np.empty((len(lo.feed), 0), dtype=np.float32) for s, lo in layouts.items()}
    )
    col_names = list(existing_col_names) if existing_col_names is not None else []
    receipts = dict(existing_receipts) if existing_receipts is not None else {}

    if not specs:
        return extras, receipts, col_names

    seen_cols = set(col_names)
    for spec in specs:
        head, has_hash, col_sel = spec.partition("#")
        if "=" in head:
            tag, _, raw_p = head.partition("=")
            if tag and raw_p and "/" not in tag and "\\" not in tag:
                tag = tag.strip()
                path = Path(raw_p.strip())
            else:
                path = Path(head.strip())
                tag = path.stem
        else:
            path = Path(head.strip())
            tag = path.stem

        require(path.is_file() and path.suffix.lower() == ".npz", f"--extra-panel-npzs file not found: {path}")
        file_sha = sha(path)

        # Verify sibling manifest file hash if present.
        manifest_sha = None
        cand_manifests = [path.with_name(f"{path.stem}_manifest.json"), path.with_name("manifest.json")]
        mpath = next((p for p in cand_manifests if p.is_file()), None)
        if mpath is not None:
            mrec = json.loads(mpath.read_bytes())
            expected_sha = mrec.get("files", {}).get(path.name) or mrec.get("sha256")
            if expected_sha is not None:
                require(expected_sha == file_sha, f"{path.name}: SHA256 mismatch vs {mpath.name}")
            manifest_sha = sha(mpath)

        with np.load(path, allow_pickle=False) as pack:
            col_key = next((k for k in ("columns", "cols", "names") if k in pack), None)
            require(col_key is not None, f"{path.name}: NPZ must contain 'columns', 'cols', or 'names'")
            labels = _decode_str_array(pack[col_key])
            require(len(labels) >= 1 and len(set(labels)) == len(labels), f"{path.name}: invalid column names")

            take_all = [c.strip() for c in col_sel.split(",") if c.strip()] if has_hash else list(labels)
            missing = [c for c in take_all if c not in labels]
            require(not missing, f"{path.name}: requested columns missing: {missing}")
            dropped_here = [c for c in take_all if c in drop_set]
            take = [c for c in take_all if c not in drop_set]
            indexes = [labels.index(c) for c in take]

            split_shapes = {}
            for split, lo in layouts.items():
                require(split in pack, f"{path.name}: missing '{split}' array in NPZ")
                for kfield in (f"{split}_keys_sha256", f"{split}_keys"):
                    if kfield in pack:
                        val_k = pack[kfield].item()
                        if isinstance(val_k, (bytes, np.bytes_)):
                            val_k = val_k.decode("utf-8")
                        require(str(val_k) == key_sha(*lo.keys), f"{path.name}: {split} keys_sha256 mismatch")
                        break
                arr = pack[split]
                require(
                    arr.ndim == 2 and arr.shape == (len(lo.feed), len(labels)),
                    f"{path.name}: {split} shape {arr.shape} != expected {(len(lo.feed), len(labels))}",
                )
                if indexes:
                    sub = np.asarray(arr[:, indexes], dtype=np.float32)
                    require(not bool(np.isinf(sub).any()), f"{path.name}: {split} contains +/-inf values")
                    extras[split] = (
                        np.column_stack((extras[split], sub)).astype(np.float32, copy=False)
                        if extras[split].shape[1] > 0
                        else np.ascontiguousarray(sub, dtype=np.float32)
                    )
                    split_shapes[split] = list(sub.shape)
                else:
                    split_shapes[split] = [len(lo.feed), 0]

        final_take = [c if c not in seen_cols else f"{tag}__{c}" for c in take]
        seen_cols.update(final_take)
        col_names.extend(final_take)
        receipts[f"extra_npz:{path.name}"] = {
            "path": str(path),
            "file": path.name,
            "sha256": file_sha,
            "manifest": None if mpath is None else mpath.name,
            "manifest_sha256": manifest_sha,
            "columns": final_take,
            "count": len(final_take),
            "dropped_columns": dropped_here,
            "shapes": split_shapes,
        }

    for split in layouts:
        require(
            extras[split].shape[1] == len(col_names),
            f"extra panel NPZ column mismatch on {split}: {extras[split].shape[1]} vs {len(col_names)}",
        )
    return extras, receipts, col_names


# ---------------------------------------------------------------------------
# Dynamic Leak-Free Donor Within-Category & Decomposed Dispersion Features
# (Agent 1 §3.2: cross-cat Winner's Curse vs within-cat specialist spike)
# ---------------------------------------------------------------------------

DONOR_WITHIN_CAT_BASE_NAMES: tuple[str, ...] = (
    "dwc_anchor_minus_cat_mean",
    "dwc_anchor_within_cat_rank_pct",
    "dwc_cat_mean_anchor",
    "dwc_cat_max_anchor",
    "dwc_anchor_minus_cat_max",
    "dwc_cat_size_frac",
    "dwc_cat_mean_donor_std",
    "dwc_donor_std_minus_cat_mean",
    "dwc_cat_mean_max_minus_med",
    "dwc_max_minus_med_minus_cat_mean",
    "dwc_within_cat_donor_std",
    "dwc_anchor_x_has_raw_cf",
    "dwc_anchor_x_is_unseen",
    "dwc_f2_z_x_log1p_len",
    "dwc_f5_z_x_log1p_len",
)

HAS_RAW_CF_CANDIDATES: tuple[str, ...] = (
    "has_raw_cf",
    "cf2_has_raw_cf",
    "raw_cf_known",
    "v4p_has_raw_cf",
)


def donor_within_cat_names(donor_names: list[str] | tuple[str, ...]) -> list[str]:
    return [*DONOR_WITHIN_CAT_BASE_NAMES, *(f"dwc_donor_within_cat__{n}" for n in donor_names)]


@nb.njit(cache=False)
def _donor_within_cat_numba(
    anchor: np.ndarray,
    members: np.ndarray,
    donor_std: np.ndarray,
    donor_mmm: np.ndarray,
    cat: np.ndarray,
    left: np.ndarray,
    length: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 11 per-feed within-category / decomposed-dispersion features + D per-donor deviations.

    100% permutation-equivariant (tie-safe mid-rank, exact category-group means/max).
    """
    n_rows = len(anchor)
    n_donors = members.shape[1]
    base_out = np.zeros((n_rows, 11), dtype=np.float32)
    per_donor_out = np.zeros((n_rows, n_donors), dtype=np.float32)

    for f in range(len(left)):
        a = int(left[f])
        m = int(length[f])
        if m <= 0:
            continue
        inv_m = 1.0 / m
        cats = cat[a : a + m]
        order = np.argsort(cats, kind="mergesort")
        i = 0
        while i < m:
            ck = cats[order[i]]
            j = i + 1
            while j < m and cats[order[j]] == ck:
                j += 1
            g = j - i
            if ck <= 0 or g == 1:
                for t in range(i, j):
                    row = a + order[t]
                    base_out[row, 0] = np.float32(0.0)
                    base_out[row, 1] = np.float32(0.5)
                    base_out[row, 2] = anchor[row]
                    base_out[row, 3] = anchor[row]
                    base_out[row, 4] = np.float32(0.0)
                    base_out[row, 5] = np.float32(inv_m)
                    base_out[row, 6] = donor_std[row]
                    base_out[row, 7] = np.float32(0.0)
                    base_out[row, 8] = donor_mmm[row]
                    base_out[row, 9] = np.float32(0.0)
                    base_out[row, 10] = np.float32(0.0)
            else:
                anc_sum = 0.0
                anc_max = -1e30
                std_sum = 0.0
                mmm_sum = 0.0
                vals = np.empty(g, dtype=np.float64)
                for t in range(g):
                    row = a + order[i + t]
                    va = float(anchor[row])
                    vals[t] = va
                    anc_sum += va
                    if va > anc_max:
                        anc_max = va
                    std_sum += float(donor_std[row])
                    mmm_sum += float(donor_mmm[row])
                anc_mu = anc_sum / g
                std_mu = std_sum / g
                mmm_mu = mmm_sum / g
                cat_frac = g * inv_m

                # Tie-safe within-category percentile rank (0=worst, 1=best).
                ord_v = np.argsort(vals)
                inv_gm1 = 1.0 / (g - 1)
                p = 0
                while p < g:
                    q = p + 1
                    while q < g and vals[ord_v[q]] == vals[ord_v[p]]:
                        q += 1
                    rk = np.float32(0.5 * (p + q - 1) * inv_gm1)
                    for u in range(p, q):
                        row = a + order[i + ord_v[u]]
                        base_out[row, 1] = rk
                    p = q

                # Per-donor within-category centering and cross-donor std of centered scores.
                d_mu = np.zeros(n_donors, dtype=np.float64)
                for d in range(n_donors):
                    s_d = 0.0
                    for t in range(g):
                        s_d += float(members[a + order[i + t], d])
                    d_mu[d] = s_d / g

                for t in range(g):
                    row = a + order[i + t]
                    va = float(anchor[row])
                    base_out[row, 0] = np.float32(va - anc_mu)
                    base_out[row, 2] = np.float32(anc_mu)
                    base_out[row, 3] = np.float32(anc_max)
                    base_out[row, 4] = np.float32(va - anc_max)
                    base_out[row, 5] = np.float32(cat_frac)
                    base_out[row, 6] = np.float32(std_mu)
                    base_out[row, 7] = np.float32(float(donor_std[row]) - std_mu)
                    base_out[row, 8] = np.float32(mmm_mu)
                    base_out[row, 9] = np.float32(float(donor_mmm[row]) - mmm_mu)
                    if n_donors > 1:
                        mean_c = 0.0
                        for d in range(n_donors):
                            dv = float(members[row, d]) - d_mu[d]
                            per_donor_out[row, d] = np.float32(dv)
                            mean_c += dv
                        mean_c /= n_donors
                        var_c = 0.0
                        for d in range(n_donors):
                            diff_c = float(per_donor_out[row, d]) - mean_c
                            var_c += diff_c * diff_c
                        base_out[row, 10] = np.float32(math.sqrt(var_c / n_donors))
                    elif n_donors == 1:
                        per_donor_out[row, 0] = np.float32(float(members[row, 0]) - d_mu[0])
                        base_out[row, 10] = np.float32(0.0)
            i = j
    return base_out, per_donor_out


def compute_donor_within_cat_features(
    anchor: np.ndarray,
    members: np.ndarray,
    cand,
    donor_names: list[str] | tuple[str, ...],
    *,
    extras_split: np.ndarray | None = None,
    extra_col_names: list[str] | None = None,
    selected: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Compute strictly leak-free per-feed within-cat, decomposed-dispersion, and interaction features."""
    lo = cand.layout
    anc = np.asarray(anchor, dtype=np.float32)
    mem = np.asarray(members, dtype=np.float32)
    require(mem.ndim == 2 and len(mem) == len(anc) == len(lo.feed), "donor_within_cat shape mismatch")
    require(bool(np.isfinite(anc).all()) and bool(np.isfinite(mem).all()), "nonfinite donor scores in donor_within_cat")

    if mem.shape[1] > 1:
        donor_std = mem.std(axis=1, dtype=np.float64).astype(np.float32)
        donor_mmm = (mem.max(axis=1) - np.median(mem, axis=1)).astype(np.float32)
    else:
        donor_std = np.zeros(len(anc), dtype=np.float32)
        donor_mmm = np.zeros(len(anc), dtype=np.float32)

    base11, per_donor = _donor_within_cat_numba(
        anc, mem, donor_std, donor_mmm, cand.cat.astype(np.int32, copy=False), lo.left, lo.length
    )

    # Detect has_raw_cf cleanly from extra panels if available, else 0.0.
    has_raw_cf = np.zeros(len(anc), dtype=np.float32)
    if extras_split is not None and extra_col_names:
        lower_map = {c.lower(): idx for idx, c in enumerate(extra_col_names)}
        for cname in HAS_RAW_CF_CANDIDATES:
            if cname in lower_map:
                col = extras_split[:, lower_map[cname]]
                has_raw_cf = np.where(np.isfinite(col) & (col > 0.0), 1.0, 0.0).astype(np.float32)
                break

    is_unseen = (np.asarray(cand.unseen) > 0).astype(np.float32)
    log1p_len = np.repeat(np.log1p(lo.length.astype(np.float32)), lo.length)
    f2_z = np.nan_to_num(cand.x_z[:, 1], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    f5_z = np.nan_to_num(cand.x_z[:, 4], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    interactions = np.column_stack((
        anc * has_raw_cf,
        anc * is_unseen,
        f2_z * log1p_len,
        f5_z * log1p_len,
    )).astype(np.float32, copy=False)

    full_mat = np.column_stack((base11, interactions, per_donor)).astype(np.float32, copy=False)
    names = donor_within_cat_names(donor_names)
    require(full_mat.shape == (len(anc), len(names)) and bool(np.isfinite(full_mat).all()),
            "invalid donor_within_cat matrix")
    if selected is not None:
        return np.ascontiguousarray(full_mat[selected], dtype=np.float32), names
    return np.ascontiguousarray(full_mat, dtype=np.float32), names


# ---------------------------------------------------------------------------
# Feed Importance Weights & Day-0 / Day-2 Recency Split (Full-Refit Only!)
# ---------------------------------------------------------------------------


def day2_split_info(lo) -> dict:
    """Compute exact int64 Day-0 vs Day-2 timestamp midpoint (avoids int32 overflow on val.ts)."""
    ts_i64 = np.asarray(lo.ts, dtype=np.int64)
    if len(ts_i64) == 0:
        return {
            "ts_min": 0,
            "ts_max": 0,
            "ts_mid": 0,
            "is_day2": np.zeros(0, dtype=bool),
            "n_day0": 0,
            "n_day2": 0,
        }
    ts_min = int(ts_i64.min())
    ts_max = int(ts_i64.max())
    ts_mid = (ts_min + ts_max) // 2
    if ts_max > ts_min:
        is_day2 = ts_i64 > ts_mid
    else:
        is_day2 = np.zeros(len(ts_i64), dtype=bool)
    return {
        "ts_min": ts_min,
        "ts_max": ts_max,
        "ts_mid": ts_mid,
        "is_day2": is_day2,
        "n_day0": int((~is_day2).sum()),
        "n_day2": int(is_day2.sum()),
    }


def feed_unseen_fraction(lo, feed_ids: np.ndarray, unseen_rows: np.ndarray) -> np.ndarray:
    """Compute exact per-feed fraction of unseen candidates strictly for feed_ids (label-free)."""
    fids = np.asarray(feed_ids, dtype=np.int64)
    if len(fids) == 0:
        return np.empty(0, dtype=np.float64)
    lens = lo.length[fids]
    offs = np.r_[0, np.cumsum(lens)[:-1]]
    rows = np.repeat(lo.left[fids] - offs, lens) + np.arange(int(lens.sum()), dtype=np.int64)
    u = (np.asarray(unseen_rows)[rows] > 0).astype(np.float64)
    return np.add.reduceat(u, offs) / np.maximum(lens.astype(np.float64), 1.0)


def compute_feed_weights(
    lo,
    feed_ids: np.ndarray,
    unseen_rows: np.ndarray | None = None,
    *,
    feed_weight_mode: str = "uniform",
    unseen_feed_weight: float = 1.0,
    unseen_weight_scope: str = "long_unseen",
    day2_weight: float = 1.0,
) -> np.ndarray | None:
    """Return normalized mean-1.0 float32 feed weights, or None when all weights are uniform 1.0.

    NOTE: `day2_weight` MUST ONLY be passed (> 1.0) inside `--full-refit` (NEVER inside 5-fold CV
    or EX01) so Val OOF remains 100% uniform with 0.0000 inflation.
    """
    require(feed_weight_mode in FEED_WEIGHT_MODES, f"invalid --feed-weight-mode: {feed_weight_mode!r}")
    require(unseen_weight_scope in UNSEEN_WEIGHT_SCOPES, f"invalid --unseen-weight-scope: {unseen_weight_scope!r}")
    uw = float(unseen_feed_weight)
    require(math.isfinite(uw) and 0.25 <= uw <= 10.0, f"--unseen-feed-weight must be in [0.25, 10.0], got {uw}")
    d2w = float(day2_weight)
    require(math.isfinite(d2w) and 0.25 <= d2w <= 5.0, f"--fullrefit-day2-weight must be in [0.25, 5.0], got {d2w}")

    use_unseen = abs(uw - 1.0) > 1e-12
    use_day2 = abs(d2w - 1.0) > 1e-12
    if feed_weight_mode == "uniform" and not use_unseen and not use_day2:
        return None

    fids = np.asarray(feed_ids, dtype=np.int64)
    require(len(fids) > 0, "cannot compute feed weights on empty feed set")
    lens = lo.length[fids].astype(np.float64)
    if feed_weight_mode == "inv_len":
        w = np.power(lens, -1.0)
    elif feed_weight_mode == "inv_sqrt_len":
        w = np.power(lens, -0.5)
    else:
        w = np.ones(len(fids), dtype=np.float64)

    if use_unseen:
        require(unseen_rows is not None, "unseen_rows is required when --unseen-feed-weight != 1.0")
        uf = feed_unseen_fraction(lo, fids, unseen_rows)
        if unseen_weight_scope == "long_unseen":
            ramp = np.clip(uf / 0.50, 0.0, 1.0) * (lens > 40.0)
            w = w * (1.0 + (uw - 1.0) * ramp)
        elif unseen_weight_scope == "all_unseen":
            ramp = np.clip(uf / 0.50, 0.0, 1.0)
            w = w * (1.0 + (uw - 1.0) * ramp)
        else:
            w = w * np.where((lens > 40.0) & (uf >= 0.50), uw, 1.0)

    if use_day2:
        d2_info = day2_split_info(lo)
        is_d2 = d2_info["is_day2"][fids]
        w = w * np.where(is_d2, d2w, 1.0)

    mean_w = float(w.mean())
    require(math.isfinite(mean_w) and mean_w > 0.0, "nonpositive feed weight mean")
    out = (w / mean_w).astype(np.float32)
    require(bool(np.isfinite(out).all()) and bool((out > 0.0).all()), "invalid feed weights")
    return out


def fullrefit_day2_meta(lo, feed_ids: np.ndarray, day2_weight: float) -> dict:
    """Return compact Day-0 / Day-2 audit metadata for fullrefit_manifest.json."""
    info = day2_split_info(lo)
    fids = np.asarray(feed_ids, dtype=np.int64)
    is_d2 = info["is_day2"][fids]
    n_d2 = int(is_d2.sum())
    n_d0 = int(len(fids) - n_d2)
    w = np.where(is_d2, float(day2_weight), 1.0)
    n_eff = float((w.sum() ** 2) / max(float((w ** 2).sum()), 1e-12))
    return {
        "fullrefit_day2_weight": float(day2_weight),
        "val_ts_mid": int(info["ts_mid"]),
        "fullrefit_day0_feeds": n_d0,
        "fullrefit_day2_feeds": n_d2,
        "fullrefit_day2_neff_frac": round(n_eff / max(len(fids), 1), 6),
    }


def full_refit_eligible_feeds(lo, *, latest_only: bool = False) -> np.ndarray:
    """Return ALL clickable non-degenerate Val feeds across all 5/5 folds for 100%-Val Test refit."""
    require(lo.y is not None, "full refit requires Val labels")
    admit = lo.latest.copy() if latest_only else np.ones(len(lo.left), dtype=bool)
    admitted = np.flatnonzero(admit)
    lens = lo.length[admitted]
    offs = np.r_[0, np.cumsum(lens)[:-1]]
    rows = np.repeat(lo.left[admitted] - offs, lens) + np.arange(int(lens.sum()), dtype=np.int64)
    clicks = np.add.reduceat(lo.y[rows], offs)
    allowed = admitted[(clicks > 0) & (clicks < lens)]
    require(len(allowed) >= 2, "full refit requires at least 2 clickable Val feeds")
    return allowed


def cv_median_budget(values: list[int | float], *, scale: float = 1.0, lo: int = 1, hi: int = 10000) -> int:
    """Compute bounded integer CV-median epochs/trees for 100%-Val Full Refit."""
    require(len(values) > 0, "empty CV budget list for full refit")
    require(math.isfinite(scale) and 0.25 <= scale <= 2.0, f"invalid --full-refit-scale {scale}")
    med = float(np.median(np.asarray(values, dtype=np.float64)))
    return max(int(lo), min(int(hi), int(round(med * scale))))


def publish_fullrefit_outputs(
    out: Path,
    test_lo,
    cv_test_scores: np.ndarray,
    refit_test_scores: np.ndarray,
    *,
    arm: str,
    refit_budget: dict,
    fit_feeds: int,
    val_label_rows: int,
    fixture: bool = False,
    extra_meta: dict | None = None,
) -> dict:
    """Save 100%-Val fullrefit Test predictions and 50/50 blend without touching canonical OOF files."""
    refit_f32 = np.asarray(refit_test_scores, dtype=np.float32)
    cv_f32 = np.asarray(cv_test_scores, dtype=np.float32)
    require(refit_f32.shape == test_lo.feed.shape and bool(np.isfinite(refit_f32).all()),
            "invalid fullrefit test scores")
    require(cv_f32.shape == test_lo.feed.shape and bool(np.isfinite(cv_f32).all()),
            "invalid CV test scores")

    z_cv = feed_z(cv_f32, test_lo.left, test_lo.length)
    z_rf = feed_z(refit_f32, test_lo.left, test_lo.length)
    blend50 = (0.5 * z_cv + 0.5 * z_rf).astype(np.float32)

    latest_rows = np.repeat(test_lo.latest, test_lo.length)
    u = z_cv[latest_rows].astype(np.float64)
    v = z_rf[latest_rows].astype(np.float64)
    u -= u.mean()
    v -= v.mean()
    den = math.sqrt(float(u @ u) * float(v @ v))
    corr_r = float(np.clip((u @ v) / den, -1.0, 1.0)) if den > 0.0 else None

    rf_path = out / "test_scores_fullrefit.npz"
    b50_path = out / "test_scores_blend50.npz"
    rf_desc = save_forecast(rf_path, test_lo.keys, refit_f32)
    b50_desc = save_forecast(b50_path, test_lo.keys, blend50)

    expected = (len(test_lo.feed), key_sha(*test_lo.keys))
    if not fixture:
        require(expected == CANON["test"], "fullrefit Test canonical keys changed")

    manifest = {
        "status": "COMPLETE",
        "arm": arm,
        "stage": "val_full_refit_test_only",
        "fixture": bool(fixture),
        "fold_sha256": FOLD_SHA,
        "fit_folds": [0, 1, 2, 3, 4],
        "excluded_folds": [],
        "fit_feeds": int(fit_feeds),
        "val_label_rows": int(val_label_rows),
        "refit_budget": refit_budget,
        "zero_oof_contamination": True,
        "oof_files_untouched": ["val_scores.npz", "test_scores.npz", "forecast_manifest.json"],
        "external_teacher": False,
        "external_pack_fraction": 0.0,
        "test_labels_read": False,
        "r_z_cv_vs_fullrefit_latest": None if corr_r is None else round(corr_r, 6),
        "predictions": {
            "test_fullrefit": rf_desc,
            "test_blend50": b50_desc,
        },
    }
    if extra_meta:
        manifest.update(extra_meta)
    meta_path = out / "fullrefit_manifest.json"
    json_out(meta_path, manifest)
    res = {
        "manifest": meta_path.name,
        "manifest_sha256": sha(meta_path),
        "fullrefit_file": rf_path.name,
        "fullrefit_sha256": rf_desc["sha256"],
        "blend50_file": b50_path.name,
        "blend50_sha256": b50_desc["sha256"],
        "r_z_cv_vs_fullrefit_latest": manifest["r_z_cv_vs_fullrefit_latest"],
        "refit_budget": refit_budget,
        "fit_feeds": int(fit_feeds),
        "val_label_rows": int(val_label_rows),
    }
    if extra_meta:
        for k in ("fullrefit_day2_weight", "val_ts_mid", "fullrefit_day0_feeds", "fullrefit_day2_feeds"):
            if k in extra_meta:
                res[k] = extra_meta[k]
    return res


def publish_stage2_ex01_pl(
    out: Path,
    scoped_test: np.ndarray,
    stage1_test_anchor: np.ndarray,
    test_lo,
    scope_record: dict,
    lineage: dict,
    *,
    stem: str,
    model_name: str,
    producer_tag: str,
    model_weight: float = 0.65,
    pure_neural: bool = True,
    trees_in_inference: int = 0,
    updates: int | None = None,
    updates_units: str = "supervised neural optimizer steps",
    weight_key: str = "model_weight",
    fixture: bool = False,
) -> dict:
    """Publish Oracle-B-clean EX01 Test PL compatible with n44_scoped_s19 & pack_clean_test_pl_0512."""
    require(0.0 < model_weight <= 1.0 and math.isfinite(model_weight), "invalid EX01 model blend weight")
    require(
        scope_record["excluded"] == [0, 1] and scope_record["fit_folds"] == [2, 3, 4],
        f"{model_name} EX01 provenance must reserve folds [0, 1] and fit strictly on [2, 3, 4]",
    )
    model_p = probabilities(feed_z(scoped_test, test_lo.left, test_lo.length), test_lo.offsets, temperature=PL_SOFTMAX_T)
    stage1_p = probabilities(stage1_test_anchor, test_lo.offsets, temperature=PL_SOFTMAX_T)
    blended_p = (model_weight * model_p + (1.0 - model_weight) * stage1_p).astype(np.float32)

    unit = np.add.reduceat(blended_p, test_lo.left)
    require(
        blended_p.shape == test_lo.feed.shape
        and bool(np.isfinite(blended_p).all())
        and bool((blended_p > 0.0).all())
        and bool(np.allclose(unit, 1.0, rtol=0.0, atol=2e-6)),
        f"{model_name} EX01 PL targets must be positive finite unit-mass probabilities per feed",
    )
    key = key_sha(*test_lo.keys)
    require(fixture or (len(test_lo.feed), key) == CANON["test"], "Test canonical keys changed")

    vector_path = out / f"{stem}.npy"
    meta_path = out / f"{stem}_meta.json"
    tmp_vec = vector_path.with_suffix(".partial")
    with tmp_vec.open("wb") as f:
        np.save(f, blended_p, allow_pickle=False)
    tmp_vec.replace(vector_path)
    vec_sha = sha(vector_path)

    upd = int(updates if updates is not None else scope_record.get("optimizer_steps", scope_record.get("updates", 0)))
    val_rows = int(scope_record["val_label_rows"])
    require(upd > 0 and val_rows > 0, f"{model_name} EX01 PL requires positive updates and val_label_rows")

    scoped_proof = {
        "model": model_name,
        "pure_neural": bool(pure_neural),
        "trees_in_inference": int(trees_in_inference),
        "excluded": [0, 1],
        "fit_folds": [2, 3, 4],
        "fit_feeds": int(scope_record.get("fit_feeds", scope_record.get("fit_users", 0))),
        "watch_feeds": int(scope_record.get("watch_feeds", scope_record.get("watch_users", 0))),
        "outer_refit_feeds": int(scope_record.get("outer_refit_feeds", scope_record.get("fit_feeds", scope_record.get("fit_users", 0)))),
        "held_feeds": int(scope_record.get("held_feeds", scope_record.get("held_users", 0))),
        "val_label_rows": val_rows,
        "test_rows": 0,
        "updates": upd,
    }
    if "held_loop_ndcg" in scope_record:
        scoped_proof["held_loop_ndcg"] = scope_record["held_loop_ndcg"]

    record = {
        "status": "COMPLETE",
        "split": "test",
        "source_kind": "S19_SCOPED",
        "producer": "S19_STAGE2_EX01",
        "model_producer": producer_tag,
        "pure_neural": bool(pure_neural),
        "trees_in_inference": int(trees_in_inference),
        "training_updates_on_val": upd,
        "updates_units": updates_units,
        "val_labels_used_in_pipeline": val_rows,
        "external_teacher": False,
        "external_pack_fraction": 0.0,
        "test_labels_read": False,
        "wave2_compatible": False,
        "wave2_requires_scoped_opt_in": True,
        "scope": "oracle_b_folds_01_clean",
        "excluded_folds": [0, 1],
        "fit_folds": [2, 3, 4],
        "val_label_folds": [2, 3, 4],
        "fold_sha256": FOLD_SHA,
        "format": "probabilities",
        "temperature": 1.0,
        "target_softmax_temperature": PL_SOFTMAX_T,
        "keys_sha256": key,
        "rows": int(len(blended_p)),
        "feeds": int(len(test_lo.left)),
        "targets": {"file": vector_path.name, "sha256": vec_sha, "dtype": "float32"},
        "fixture": bool(fixture),
        "lineage": {
            "stage1": lineage,
            "scoped_tree_proof": scoped_proof,
            "scoped_model_proof": scoped_proof,
            weight_key: float(model_weight),
            "stage1_weight": round(1.0 - float(model_weight), 6),
        },
        "max_unit_mass_error": float(np.max(np.abs(unit - 1.0))),
    }
    json_out(meta_path, record)
    return {
        "manifest": meta_path.name,
        "manifest_sha256": sha(meta_path),
        "vector": vector_path.name,
        "vector_sha256": vec_sha,
        "scope": record["scope"],
        "excluded_folds": [0, 1],
        weight_key: float(model_weight),
    }


def add_mutant_weight_and_refit_args(parser, *, include_feed_weight_mode: bool = True) -> None:
    """Attach uniform v3 flags to a Stage-2 parser (non-AST-parsed CLIs)."""
    if include_feed_weight_mode:
        parser.add_argument(
            "--feed-weight-mode",
            choices=FEED_WEIGHT_MODES,
            default="uniform",
            help="Feed length weighting mode (default: uniform)",
        )
    parser.add_argument(
        "--unseen-feed-weight",
        type=float,
        default=1.0,
        help="Importance multiplier for unseen-heavy feeds (default: 1.0 = off)",
    )
    parser.add_argument(
        "--unseen-weight-scope",
        choices=UNSEEN_WEIGHT_SCOPES,
        default="long_unseen",
        help="Which feeds receive --unseen-feed-weight boost (default: long_unseen)",
    )
    parser.add_argument(
        "--full-refit",
        action="store_true",
        help="After canonical 5-fold OOF finishes untouched, refit 100%%-Val model at CV-median budget",
    )
    parser.add_argument(
        "--full-refit-scale",
        type=float,
        default=1.0,
        help="Optional multiplier on CV-median epochs/trees for --full-refit (default: 1.0)",
    )
    parser.add_argument(
        "--fullrefit-day2-weight",
        type=float,
        default=DEFAULT_FULLREFIT_DAY2_WEIGHT,
        help="Day-2 recency weight applied STRICTLY inside --full-refit (default: 1.40; 1.0=off)",
    )
    parser.add_argument(
        "--sanitize-mode",
        choices=SANITIZE_MODES,
        default=DEFAULT_SANITIZE_MODE,
        help="Feature sanitization mode (default: tier1_louz)",
    )
    parser.add_argument(
        "--extra-panel-npzs",
        action="append",
        default=[],
        help="Comma/semicolon-separated (or repeatable) extra aligned NPZ panels (val, test, columns/cols/names)",
    )
    parser.add_argument(
        "--drop-extra-cols",
        action="append",
        default=[],
        help="Comma-separated (or repeatable) column names to exclude from extra panels (e.g. high-KS cols)",
    )
    dwc_grp = parser.add_mutually_exclusive_group()
    dwc_grp.add_argument(
        "--add-donor-within-cat",
        dest="add_donor_within_cat",
        action="store_true",
        default=True,
        help="Add leak-free per-feed within-category donor & decomposed-dispersion features (default: ON)",
    )
    dwc_grp.add_argument(
        "--no-donor-within-cat",
        dest="add_donor_within_cat",
        action="store_false",
        help="Disable within-category donor & decomposed-dispersion features",
    )
