"""Point-in-time features, selection and price-only labels on a common calendar."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri

from moex_portfolio.eda import (
    load_verified_tables,
    price_targets,
    validate_development_dates,
)

TZ = "Europe/Moscow"
MOMENTUM = (5, 20, 60, 252)
VOLATILITY = (20, 60)
CONTINUOUS = (
    *(f"momentum_{n}" for n in MOMENTUM),
    *(f"volatility_{n}" for n in VOLATILITY),
    "log_turnover_60",
)
FEATURES = (*CONTINUOUS, *(f"{name}_missing" for name in CONTINUOUS))


def model_config_sha(raw: bytes, *, recorded: str | None = None) -> str:
    """Use LF for new runs, retaining a matching legacy HW3 byte identity."""
    lf = raw.replace(b"\r\n", b"\n")
    if b"\r" in lf:
        raise ValueError("Unexpected carriage return in model.json")
    canonical = hashlib.sha256(lf).hexdigest()
    if recorded is None or recorded == canonical:
        return canonical
    # A checkout can switch EOLs without changing the blob. No JSON reformatting.
    for variant in (raw, lf.replace(b"\n", b"\r\n")):
        if hashlib.sha256(variant).hexdigest() == recorded:
            return recorded
    raise ValueError("Incompatible HW3 run metadata: model.json SHA-256 mismatch")


@dataclass
class Panel:
    calendar: pd.DatetimeIndex
    cohort: tuple[str, ...]
    rows: pd.DataFrame
    labels: dict[int, pd.DataFrame]
    coverage: pd.DataFrame


def verified_market(root: Path, pins: dict) -> tuple[pd.DataFrame, ...]:
    """Reject a consistently rewritten collection/manifest against the fixed release."""
    processed = root / "data/processed"
    collection = json.loads((processed / "collection.json").read_text())
    observed = {
        "config_sha256": collection["config_sha256"],
        "source_fingerprint": collection["source_fingerprint"],
        "processed_sha256": {k: v["sha256"] for k, v in collection["files"].items()},
    }
    if observed != pins:
        raise ValueError("Development snapshot differs from pinned HW3 provenance")
    # Verify the actual bytes of all seven HW2 tables and the manifest's source list.
    tables = load_verified_tables(processed, root / "configs/eda.json")
    return tables["candles"], tables["index_snapshots"], tables["benchmark"]


def _dates(values: pd.Series, name: str) -> pd.Series:
    dates = validate_development_dates(values, name)
    if dates.isna().any():
        raise ValueError(f"Invalid {name} date")
    return dates


def build_panel(
    candles: pd.DataFrame,
    snapshots: pd.DataFrame,
    benchmark: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = (5, 20),
    universe_size: int = 40,
    cohort_date: str = "2015-03-31",
) -> Panel:
    if universe_size <= 0:
        raise ValueError("universe_size must be positive")
    first = pd.Timestamp(cohort_date)
    members = snapshots.loc[
        snapshots["indexid"].eq("IMOEX")
        & _dates(snapshots["tradedate"], "snapshots").eq(first),
        "ticker",
    ]
    if members.empty or members.isna().any():
        raise ValueError(f"Missing IMOEX cohort on {first.date()}")
    cohort = tuple(sorted(members.unique()))
    source_dates = _dates(benchmark["tradedate"], "benchmark")
    calendar = pd.DatetimeIndex(
        source_dates[benchmark["secid"].eq("MCFTR")].unique()
    ).sort_values()
    if calendar.empty:
        raise ValueError("Missing MCFTR calendar")

    dates = _dates(candles["begin"], "candles")
    bars = candles.loc[
        candles["secid"].isin(cohort), ["secid", "open", "close", "value"]
    ].copy()
    bars["date"] = dates.loc[bars.index]
    if bars.duplicated(["date", "secid"]).any():
        raise ValueError("Duplicate candle date/secid")
    prices = bars.pivot(
        index="date", columns="secid", values=["open", "close", "value"]
    )

    def positive(field):
        values = (
            prices[field].reindex(index=calendar, columns=list(cohort)).astype(float)
        )
        return values.where(values.gt(0) & np.isfinite(values))

    close, turnover, opening = (positive(x) for x in ("close", "value", "open"))
    returns = close.pct_change(fill_method=None)
    gaps = calendar.to_series().diff().dt.days.gt(7).to_numpy()
    returns.loc[gaps] = np.nan
    turnover_60 = turnover.rolling(60, min_periods=60).median()
    valid_close, valid_turnover = close.notna(), turnover_60.notna()
    eligible = valid_close & valid_turnover
    # Column order is alphabetical, so method=first supplies the documented tiebreak.
    priority = turnover_60.where(eligible).rank(axis=1, ascending=False, method="first")
    previous_selected = priority.le(universe_size)
    selected = previous_selected.shift(1, fill_value=False)
    selected.loc[calendar <= first] = False
    day, security = np.nonzero(selected.to_numpy())
    prev = day - 1
    index = pd.MultiIndex.from_arrays(
        [calendar.take(day), np.asarray(cohort)[security]], names=["date", "secid"]
    )

    def gather(matrix):
        return matrix.to_numpy()[prev, security]

    rows = pd.DataFrame(index=index)
    for n in MOMENTUM:
        # Each of the n one-session returns must exist, including both end prices.
        complete = returns.rolling(n, min_periods=n).count().eq(n)
        rows[f"momentum_{n}"] = gather(close.div(close.shift(n)).sub(1).where(complete))
    for n in VOLATILITY:
        rows[f"volatility_{n}"] = gather(returns.rolling(n, min_periods=n).std(ddof=1))
    rows["log_turnover_60"] = np.log(gather(turnover_60))
    for feature in CONTINUOUS:
        rows[f"{feature}_missing"] = rows[feature].isna().astype("int8")
    # The momentum control uses the 231 returns between s-252 and s-21.
    complete_12_1 = (
        returns.rolling(231, min_periods=231).count().eq(231).shift(21).eq(True)
    )
    rows["momentum_12_1"] = gather(
        close.shift(21).div(close.shift(252)).sub(1).where(complete_12_1)
    )
    rows["feature_session"] = calendar.take(prev)
    rows["assumed_feature_available_at"] = (
        calendar.take(prev) + pd.Timedelta(days=1, hours=8)
    ).tz_localize(TZ)

    # Losses are mutually exclusive. A missing close takes precedence over turnover.
    coverage = pd.DataFrame(
        {
            "cohort": len(cohort),
            "missing_previous_close": (~valid_close)
            .sum(axis=1)
            .shift(1, fill_value=len(cohort)),
            "incomplete_turnover": (valid_close & ~valid_turnover)
            .sum(axis=1)
            .shift(1, fill_value=0),
            "eligible": eligible.sum(axis=1).shift(1, fill_value=0),
            "selected": selected.sum(axis=1),
        },
        index=calendar,
    )
    coverage["outside_top"] = coverage["eligible"] - coverage["selected"]
    coverage.index.name = "date"

    labels = {}
    for h in horizons:
        target, flags = price_targets(opening, calendar, h)
        exits = pd.Series(calendar, index=calendar).shift(-(1 + h)).to_numpy()[day]
        frame = pd.DataFrame(
            {"target": target.to_numpy()[day, security], "label_end_date": exits},
            index=index,
        )
        for key, value in flags.items():
            frame[key] = value.to_numpy()[day, security]
        frame["right_censored"] = frame["label_end_date"].isna()
        frame["assumed_label_available_at"] = (
            frame["label_end_date"] + pd.Timedelta(days=1, hours=8)
        ).dt.tz_localize(TZ)
        labels[h] = frame
    return Panel(calendar, cohort, rows, labels, coverage)


def moscow_boundary(value) -> pd.Timestamp:
    value = pd.Timestamp(value)
    return value.tz_localize(TZ) if value.tzinfo is None else value.tz_convert(TZ)


def training_rows(labels: pd.DataFrame, start, cutoff) -> pd.DataFrame:
    """Rank only peers whose own label is already available at the strict cutoff."""
    boundary = moscow_boundary(cutoff)
    dates = labels.index.get_level_values("date")
    mask = (
        (dates < boundary.tz_localize(None))
        & labels["assumed_label_available_at"].lt(boundary)
        & np.isfinite(labels["target"])
    )
    if start is not None:
        mask &= dates >= moscow_boundary(start).tz_localize(None)
    subset = labels.loc[mask].copy()
    groups = subset["target"].groupby(level="date", sort=False)
    counts = groups.transform("size")
    ranks = groups.rank(method="average")
    subset["rank_target"] = ndtri((ranks - 0.5) / counts)
    subset["date_weight"] = 1.0 / counts
    return subset.loc[counts >= 10]
