"""Equal-date diagnostics for the fixed-cohort price-return experiment."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

_MODELS = ("ridge", "lightgbm", "momentum_12_1", "constant")
_PAIRS = (
    ("lightgbm", "ridge"),
    ("lightgbm", "momentum_12_1"),
    ("ridge", "momentum_12_1"),
)
_STATUSES = (
    "no_pairs",
    "too_few",
    "constant_score",
    "constant_target",
    "constant_score_and_target",
)
_RESAMPLES = 1000


def anchor_dates(
    calendar: pd.DatetimeIndex, first: pd.Timestamp, h: int
) -> pd.DatetimeIndex:
    """Take every h-th original trading session starting at or after first."""
    calendar = pd.DatetimeIndex(calendar)
    if (
        calendar.hasnans
        or not calendar.is_unique
        or not calendar.is_monotonic_increasing
    ):
        raise ValueError("calendar must contain unique, increasing session dates")
    if not isinstance(h, (int, np.integer)) or h <= 0:
        raise ValueError("h must be a positive integer number of sessions")
    return calendar[calendar >= first][::h]


def _finite_score(score, target):
    """Both arrays already contain exactly the same finite security/target pairs."""
    n = len(target)
    result = {
        "status": "ok",
        "ic": np.nan,
        "spread": np.nan,
        "score_ties": False,
        "target_ties": False,
    }
    if n < 10:
        result["status"] = "too_few" if n else "no_pairs"
        return result

    # A canonical order also makes the sums at tied boundaries permutation invariant.
    order = np.lexsort((target, score))
    score, target = score[order], target[order]
    starts = np.r_[0, np.flatnonzero(score[1:] != score[:-1]) + 1]
    ends = np.r_[starts[1:], n]
    counts = ends - starts
    target_ranks = rankdata(target)
    flat_score = len(starts) == 1
    flat_target = target_ranks.min() == target_ranks.max()
    result["score_ties"] = len(starts) < n
    result["target_ties"] = len(np.unique(target)) < n
    if flat_score or flat_target:
        if flat_score and flat_target:
            result["status"] = "constant_score_and_target"
        else:
            result["status"] = "constant_score" if flat_score else "constant_target"
        return result

    # Center the midranks, with zero-based score groups and one-based target ranks.
    x = np.repeat((starts + ends - n) / 2, counts)
    y = target_ranks - (n + 1) / 2
    result["ic"] = float(np.clip((x @ y) / np.sqrt((x @ x) * (y @ y)), -1, 1))

    # Each tail has exactly n/5 security-equivalents, including fractional slots.
    # All members of a score tie receive the same share of that group's tail mass.
    size = n / 5
    bottom = np.clip(size - starts, 0, counts)
    top = np.clip(ends - (n - size), 0, counts)
    group_means = np.add.reduceat(target, starts) / counts
    result["spread"] = float(((top - bottom) @ group_means) / size)
    return result


def daily_score(score, target) -> dict:
    """Spearman IC and raw-return quintile spread on one date's finite pairs."""
    score = np.asarray(score, dtype=float)
    target = np.asarray(target, dtype=float)
    if score.ndim != 1 or target.shape != score.shape:
        raise ValueError("score and target must be aligned one-dimensional arrays")
    valid = np.isfinite(score) & np.isfinite(target)
    return _finite_score(score[valid], target[valid])


def _date_results(group):
    target = group["target"].to_numpy(dtype=float)
    scores = {name: group[name].to_numpy(dtype=float) for name in _MODELS}
    finite = {name: np.isfinite(values) for name, values in scores.items()}
    has_target = np.isfinite(target)
    n_target = int(has_target.sum())
    for left, right in [*((name, None) for name in _MODELS), *_PAIRS]:
        has_score = finite[left] if right is None else finite[left] & finite[right]
        mask = has_target & has_score
        paired_target = target[mask]
        a = _finite_score(scores[left][mask], paired_target)
        row = {
            "selected_rows": len(target),
            "target_rows": n_target,
            "score_rows": int(has_score.sum()),
            "paired_rows": len(paired_target),
            **a,
        }
        name = left
        if right is not None:
            name = f"{left}_minus_{right}"
            b = _finite_score(scores[right][mask], paired_target)
            # Target and number of pairs are identical. A flat leg invalidates a delta.
            if b["status"] in ("constant_score", "constant_score_and_target"):
                row["status"] = b["status"]
            row["score_ties"] = a["score_ties"] or b["score_ties"]
            row["ic"] = a["ic"] - b["ic"]
            row["spread"] = a["spread"] - b["spread"]
            if row["status"] == "ok":
                row.update(
                    left_ic=a["ic"],
                    right_ic=b["ic"],
                    left_spread=a["spread"],
                    right_spread=b["spread"],
                )
        yield name, row


def _aggregate(daily):
    counts = {
        column: int(daily[column].sum())
        for column in ("selected_rows", "target_rows", "score_rows", "paired_rows")
    }
    selected = counts["selected_rows"]
    target = counts["target_rows"]
    valid = daily["status"].eq("ok")
    ic = daily.loc[valid, "ic"].to_numpy()
    n = len(ic)
    mean = float(ic.mean()) if n else np.nan
    sd = float(ic.std(ddof=1)) if n > 1 and np.ptp(ic) > 0 else np.nan
    if n < 2:
        icir_status = "insufficient_dates" if n else "no_valid_dates"
    else:
        icir_status = "ok" if np.isfinite(sd) and sd > 0 else "zero_sd"
    summary = {
        "calendar_dates": len(daily),
        "valid_dates": n,
        **counts,
        "censored_rows": selected - target,
        "evaluated_rows": int(daily.loc[valid, "paired_rows"].sum()),
        "days_no_selections": int(daily["selected_rows"].fillna(0).eq(0).sum()),
        "days_with_censored_targets": int(
            (daily["selected_rows"] > daily["target_rows"]).sum()
        ),
        "days_all_targets_censored": int(
            (daily["selected_rows"].gt(0) & daily["target_rows"].eq(0)).sum()
        ),
        **{
            f"days_{s}": int(daily["status"].fillna("no_pairs").eq(s).sum())
            for s in _STATUSES
        },
        "days_score_ties": int(daily["score_ties"].sum()),
        "days_target_ties": int(daily["target_ties"].sum()),
        "score_coverage": counts["score_rows"] / selected if selected else np.nan,
        "pair_coverage": counts["paired_rows"] / selected if selected else np.nan,
        "date_coverage": n / len(daily) if len(daily) else np.nan,
        "mean_ic": mean,
        "icir": mean / sd if icir_status == "ok" else np.nan,
        "icir_status": icir_status,
        "positive_ic_share": float((ic > 0).mean()) if n else np.nan,
        "mean_spread": daily["spread"].mean(),
    }
    for leg in ("left_ic", "right_ic", "left_spread", "right_spread"):
        summary[f"mean_{leg}"] = daily[leg].mean() if leg in daily else np.nan
    return summary


def _hac(ic, lag):
    """Bartlett HAC for a mean with a missing-observation mask on the original grid."""
    mask = np.isfinite(ic)
    n = int(mask.sum())
    row = {"se": np.nan, "t_stat": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    if n < 2:
        return {**row, "status": "insufficient_dates" if n else "no_valid_dates"}
    if len(ic) <= lag:
        return {**row, "status": "grid_too_short"}
    observed = ic[mask]
    mean = observed.mean()
    # Influence of a missing date is zero; the denominator counts observed dates.
    residual = np.zeros(len(ic))
    if np.ptp(observed) > 0:
        residual[mask] = observed - mean
    meat = residual @ residual
    for k in range(1, lag + 1):
        meat += 2 * (1 - k / (lag + 1)) * (residual[k:] @ residual[:-k])
    se = np.sqrt(max(0.0, meat)) / n
    half_width = ndtri(0.975) * se
    return {
        "status": "ok" if se > 0 else "zero_se",
        "se": se,
        "t_stat": mean / se if se > 0 else np.nan,
        "ci_low": mean - half_width,
        "ci_high": mean + half_width,
    }


def _block_totals(values, length):
    """Sum each possible circular block, indexed by its original start position."""
    extended = np.r_[values, values[: length - 1]]
    cumulative = np.r_[0, np.cumsum(extended)]
    return cumulative[length:] - cumulative[:-length]


def _bootstrap(ic, length, starts):
    """Percentile interval from length-preserving circular session/anchor resamples."""
    mask = np.isfinite(ic)
    n = int(mask.sum())
    row = {"se": np.nan, "ci_low": np.nan, "ci_high": np.nan, "valid_resamples": 0}
    if n < 2:
        return {**row, "status": "insufficient_dates" if n else "no_valid_dates"}
    if len(ic) <= length:
        return {**row, "status": "grid_too_short"}
    # Centering keeps resampled constant series exact. Count observations alongside
    # sums so that a missing original position is retained whenever drawn.
    center = ic[mask][0]
    values = np.where(mask, ic - center, 0)
    full_blocks, tail = divmod(len(ic), length)
    full_starts = starts[:, :full_blocks]
    sums = _block_totals(values, length)[full_starts].sum(axis=1)
    counts = _block_totals(mask, length)[full_starts].sum(axis=1)
    if tail:
        sums += _block_totals(values, tail)[starts[:, -1]]
        counts += _block_totals(mask, tail)[starts[:, -1]]
    nonempty = counts > 0
    sample = center + sums[nonempty] / counts[nonempty]
    valid = len(sample)
    row["valid_resamples"] = valid
    if valid < 2:
        return {**row, "status": "insufficient_resamples"}
    low, high = np.quantile(sample, [0.025, 0.975])
    se = float(sample.std(ddof=1)) if np.ptp(sample) > 0 else 0.0
    status = "ok" if valid == len(starts) else "partial_resamples"
    return {
        "se": se,
        "ci_low": low,
        "ci_high": high,
        "valid_resamples": valid,
        "status": "zero_se" if se == 0 else status,
    }


def write_metrics(
    oof: pd.DataFrame, calendar: pd.DatetimeIndex, output: Path, seed: int
) -> None:
    """Write aggregated cross-sectional metrics and original-grid IC inference."""
    calendar = pd.DatetimeIndex(calendar)
    if calendar.empty or oof.empty:
        raise ValueError("an outer calendar and OOF rows are required")
    if oof.duplicated(["date", "secid", "horizon"]).any():
        raise ValueError("duplicate OOF date/secid/horizon")
    if (
        oof[["date", "secid", "horizon"]].isna().any().any()
        or not oof["date"].isin(calendar).all()
    ):
        raise ValueError(
            "OOF keys must be complete and dates within the outer calendar"
        )

    metric_rows, inference_rows = [], []
    origin = calendar[0]
    for h, by_horizon in oof.groupby("horizon", sort=True):
        anchors = anchor_dates(calendar, origin, h)
        records = {}
        for day, group in by_horizon.groupby("date", sort=False):
            for name, row in _date_results(group):
                records.setdefault(name, []).append({"date": day, **row})
        by_model = {
            name: pd.DataFrame(rows).set_index("date").reindex(calendar)
            for name, rows in records.items()
        }
        for grid, dates in (("daily", calendar), ("anchor", anchors)):
            daily = grid == "daily"
            lag = int(h) - 1 if daily else 2
            blocks = (int(h), int(2 * h)) if daily else (2, 4, 6)
            for year in [0, *calendar.year.unique()]:
                index = dates[dates.year == year] if year else dates
                period = str(year) if year else "overall"
                # Shared draws for every model in this grid/period; key-based seeds
                # make results independent of iteration order and included horizons.
                draws = {}
                for length in blocks:
                    if len(index) > length:
                        rng = np.random.default_rng(
                            [seed, int(h), int(year), int(daily), length]
                        )
                        draws[length] = rng.integers(
                            0,
                            len(index),
                            size=(_RESAMPLES, (len(index) + length - 1) // length),
                        )
                for name, frame in by_model.items():
                    data = frame.loc[index]
                    key = {"horizon": h, "period": period, "grid": grid, "model": name}
                    summary = _aggregate(data)
                    metric_rows.append(
                        {
                            **key,
                            "anchor_origin": origin.date(),
                            "grid_step_sessions": 1 if daily else h,
                            "date_weighting": "equal_valid_dates",
                            **summary,
                        }
                    )
                    ic = data["ic"].to_numpy(dtype=float)
                    base = {
                        **key,
                        "unit": "session" if daily else "anchor",
                        "calendar_dates": len(data),
                        "valid_dates": summary["valid_dates"],
                        "mean_ic": summary["mean_ic"],
                    }
                    inference_rows.append(
                        {
                            **base,
                            "method": "hac_newey_west",
                            "lag": lag,
                            **_hac(ic, lag),
                        }
                    )
                    for length in blocks:
                        inference_rows.append(
                            {
                                **base,
                                "method": "circular_block_bootstrap",
                                "block_length": length,
                                "seed": seed,
                                "resamples": _RESAMPLES,
                                **_bootstrap(ic, length, draws.get(length)),
                            }
                        )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metric_rows).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(inference_rows).to_csv(output / "inference.csv", index=False)
