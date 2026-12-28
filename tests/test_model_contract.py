"""Acceptance contracts for the fixed-cohort, price-only walk-forward study."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from scipy.special import ndtri

# isort: split

from moex_portfolio.model_data import FEATURES, build_panel, training_rows
from moex_portfolio.model_metrics import anchor_dates, daily_score


def market_fixture():
    calendar = pd.bdate_range("2015-01-05", periods=330)
    tickers = [f"S{i:02d}" for i in range(13)]
    grid = pd.MultiIndex.from_product([calendar, tickers], names=["begin", "secid"])
    candles = grid.to_frame(index=False)
    day = np.repeat(np.arange(len(calendar)), len(tickers))
    number = np.tile(np.arange(len(tickers)), len(calendar))
    candles["open"] = 20 + (1 + number / 10) * day / 10
    candles["close"] = candles["open"] + 1
    candles["value"] = 1000 + number
    snapshots = pd.DataFrame(
        {
            "indexid": "IMOEX",
            "tradedate": ["2015-03-31"] * 12 + ["2015-06-30"],
            "ticker": tickers,
        }
    )
    benchmark = pd.DataFrame({"secid": "MCFTR", "tradedate": calendar})
    return calendar, candles, snapshots, benchmark


def test_eligibility_features_and_control_score_precede_the_decision():
    cal, bars, snapshots, benchmark = market_fixture()
    t = cal[295]
    initial = build_panel(bars, snapshots, benchmark, horizons=(5,), universe_size=10)
    expected_names = [f"S{i:02d}" for i in range(2, 12)]
    original = initial.rows.xs(t).sort_index()
    assert list(original.index) == expected_names
    assert original.loc["S11", "momentum_5"] == pytest.approx(
        (21 + 2.1 * 294 / 10) / (21 + 2.1 * 289 / 10) - 1
    )
    assert original.loc["S11", "momentum_12_1"] == pytest.approx(
        (21 + 2.1 * (294 - 21) / 10) / (21 + 2.1 * (294 - 252) / 10) - 1
    )
    assert initial.rows.index.get_level_values("date").min() > pd.Timestamp(
        "2015-03-31"
    )

    # Delete a decision-day bar entirely, then corrupt a future intermediate open.
    changed = bars.drop(
        bars.index[bars["begin"].eq(t) & bars["secid"].eq("S11")]
    ).copy()
    changed.loc[changed["begin"].ge(t), ["value", "close"]] = 1
    changed.loc[changed["begin"].eq(cal[298]) & changed["secid"].eq("S10"), "open"] = (
        np.nan
    )
    replay = build_panel(
        changed, snapshots.iloc[:-1], benchmark, horizons=(5,), universe_size=10
    )
    comparable = [*FEATURES, "momentum_12_1"]
    assert_frame_equal(original[comparable], replay.rows.xs(t).sort_index()[comparable])
    assert np.isfinite(initial.labels[5].loc[(t, "S10"), "target"])
    assert np.isnan(replay.labels[5].loc[(t, "S10"), "target"])
    assert replay.labels[5].loc[(t, "S10"), "missing_price"]
    assert initial.labels[5].xs(cal[-1])["target"].isna().all()
    assert len(initial.rows.xs(cal[-1])) == 10


def test_purge_is_strict_and_ranks_and_weights_use_only_matured_peers():
    day = pd.Timestamp("2021-07-02")
    cutoff = pd.Timestamp("2021-08-01", tz="Europe/Moscow")
    idx = pd.MultiIndex.from_product(
        [[day], list("ABCDEFGHIJKL")], names=["date", "secid"]
    )
    labels = pd.DataFrame(
        {
            "target": [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, -20, 100],
            "assumed_label_available_at": [cutoff - pd.Timedelta("1ns")] * 10
            + [cutoff, cutoff + pd.Timedelta("1ns")],
        },
        index=idx,
    )
    training = training_rows(labels, pd.Timestamp("2021-07-01"), cutoff)
    assert list(training.index.get_level_values("secid")) == list("ABCDEFGHIJ")
    assert training["date_weight"].sum() == pytest.approx(1.0)
    assert training["rank_target"].iloc[[0, 1]].to_list() == pytest.approx(
        [ndtri(0.1)] * 2
    )
    assert training["rank_target"].iloc[-1] == pytest.approx(ndtri(0.95))
    assert training_rows(labels.iloc[1:], pd.Timestamp("2021-07-01"), cutoff).empty


def test_fixed_anchors_precede_censoring_and_undefined_ic_stays_missing():
    calendar = pd.bdate_range("2018-12-27", periods=92)
    first = pd.Timestamp("2019-01-03")
    expected = calendar[calendar >= first][::20]
    anchors = anchor_dates(calendar, first, 20)
    assert pd.DatetimeIndex(anchors).equals(expected)
    selected = calendar[calendar != expected[1]].intersection(anchors)
    assert selected.equals(expected.delete(1))
    assert daily_score(np.ones(12), np.arange(12.0))["status"] == "constant_score"
    assert np.isnan(daily_score(np.ones(12), np.arange(12.0))["ic"])
    assert daily_score(np.arange(12.0), np.ones(12))["status"] == "constant_target"
    assert daily_score(np.arange(9.0), np.arange(9.0))["status"] == "too_few"


def test_quintile_spread_splits_the_boundary_weight_across_score_ties():
    target = np.arange(10, dtype=float)
    score = np.array([0, 0, 0, 1, 1, 2, 2, 3, 3, 3], dtype=float)
    result = daily_score(score, target)
    # Two top/bottom slots shared by three tied securities at each end.
    assert result["spread"] == pytest.approx(np.mean([7, 8, 9]) - np.mean([0, 1, 2]))
    assert result["ic"] == pytest.approx(
        pd.Series(score).corr(pd.Series(target), method="spearman")
    )
    permutation = [2, 1, 0, 3, 4, 5, 6, 9, 8, 7]
    assert daily_score(score[permutation], target[permutation]) == result
