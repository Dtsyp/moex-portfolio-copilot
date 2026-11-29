"""Checks for cross-sectional comparisons and time-dependent uncertainty."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from moex_portfolio.model_metrics import (
    _bootstrap,
    _hac,
    anchor_dates,
    daily_score,
    write_metrics,
)


def test_daily_score_uses_finite_pairs_fractional_quintiles_and_midranks():
    score = np.arange(11, dtype=float)
    target = score.copy()
    values = daily_score(np.r_[score, np.inf, -1], np.r_[target, 6, np.nan])
    assert values["ic"] == pytest.approx(1)
    assert values["spread"] == pytest.approx((10 + 9 + 0.2 * 8 - 1 - 0.2 * 2) / 2.2)
    score[:3] = 0
    score[-3:] = 9
    target[[1, 2]] = 0
    mixed = daily_score(score, target)
    assert mixed["score_ties"] and mixed["target_ties"]
    assert mixed["ic"] == pytest.approx(spearmanr(score, target).statistic)
    assert mixed["spread"] == pytest.approx(np.mean(target[-3:]) - np.mean(target[:3]))
    permutation = np.random.default_rng(17).permutation(len(target))
    assert daily_score(score[permutation], target[permutation]) == mixed
    assert daily_score([np.nan, np.inf], [0, 1])["status"] == "no_pairs"
    assert (
        daily_score(np.ones(10), np.ones(10))["status"] == "constant_score_and_target"
    )
    assert daily_score(score[:9], target[:9])["status"] == "too_few"
    with pytest.raises(ValueError, match="aligned"):
        daily_score(score, target[:-1])


def test_hac_keeps_missing_positions_and_uses_valid_count_as_denominator():
    x = np.array([-0.5, np.nan, 0.3, 0.9, -0.25, np.nan, 0.4])
    k = 2
    finite = np.isfinite(x)
    mu = x[finite].mean()
    z = np.where(finite, x - mu, 0)
    indices = np.arange(len(x))
    kernel = np.maximum(1 - np.abs(indices[:, None] - indices) / (k + 1), 0)
    expected = np.sqrt(z @ kernel @ z) / finite.sum()
    result = _hac(x, k)
    assert result["se"] == pytest.approx(expected)
    assert result["t_stat"] == pytest.approx(mu / expected)
    assert result["ci_low"] == pytest.approx(mu - 1.95996398454 * expected)
    assert _hac(x[finite], k)["se"] != pytest.approx(expected)
    flat = _hac(np.full(10, 0.37), 2)
    assert flat["se"] == 0 and np.isnan(flat["t_stat"])
    assert flat["status"] == "zero_se"
    assert _hac(np.array([np.nan]), k)["status"] == "no_valid_dates"


def test_circular_bootstrap_matches_explicit_masked_blocks_and_partial_last_block():
    x = np.array(
        [np.nan, 0.4, np.nan, np.nan, -0.2, np.nan, np.nan, 0.7, np.nan, np.nan, np.nan]
    )
    length = 3
    starts = np.random.default_rng(43).integers(0, len(x), (1000, 4))
    positions = (starts[:, :, None] + np.arange(length)) % len(x)
    sample = x[positions.reshape(len(starts), -1)[:, : len(x)]]
    valid = np.isfinite(sample).any(axis=1)
    explicit = np.nanmean(sample[valid], axis=1)
    expected = np.quantile(explicit, [0.025, 0.975])
    result = _bootstrap(x, length, starts)
    assert result["valid_resamples"] == valid.sum()
    assert result["se"] == pytest.approx(explicit.std(ddof=1))
    assert [result["ci_low"], result["ci_high"]] == pytest.approx(expected)
    assert _bootstrap(np.ones(3), 3, None)["status"] == "grid_too_short"


def _oof_fixture():
    dates = pd.bdate_range("2020-12-21", periods=34)
    chunks = []
    for i, day in enumerate(dates):
        if i == 2:  # No eligible securities on an original grid date.
            continue
        target = np.arange(12, dtype=float)
        ridge = np.r_[np.arange(10, dtype=float), -10, -11]
        lightgbm = np.arange(12, dtype=float) * (1 if i % 2 else -1)
        if i in (1, 5):
            target[:] = np.nan  # The second h=5 anchor stays missing.
        elif i == 3:
            target[9:] = np.nan
        elif i == 7:
            target[:] = 0
        elif i == 8:
            ridge[:] = 1
        elif i == 9:
            target[0] = np.inf
        elif i == 10:
            target[1] = target[0]
            lightgbm[1] = lightgbm[0]
        chunks.append(
            pd.DataFrame(
                {
                    "date": day,
                    "secid": [f"s{j}" for j in range(12)],
                    "horizon": 5,
                    "target": target,
                    "ridge": ridge,
                    "lightgbm": lightgbm,
                    "momentum_12_1": np.r_[np.arange(10), np.nan, np.nan],
                    "constant": 0,
                }
            )
        )
    return pd.concat(chunks, ignore_index=True), dates


def test_reports_preserve_coverage_fixed_anchors_and_paired_securities(tmp_path):
    oof, dates = _oof_fixture()
    write_metrics(oof, dates, tmp_path, seed=17)
    metric_file = tmp_path / "metrics.csv"
    inference_file = tmp_path / "inference.csv"
    original_bytes = [f.read_bytes() for f in (metric_file, inference_file)]
    write_metrics(oof.sample(frac=1, random_state=47), dates, tmp_path, seed=17)
    assert [f.read_bytes() for f in (metric_file, inference_file)] == original_bytes
    metrics = pd.read_csv(metric_file).set_index(["period", "grid", "model"])
    ridge = metrics.loc[("overall", "daily", "ridge")]
    assert ridge.calendar_dates == len(dates)
    assert ridge.days_no_selections == 1
    assert ridge.days_all_targets_censored == 2
    assert ridge.days_with_censored_targets == 4
    assert ridge.censored_rows == 12 * 2 + 3 + 1
    assert ridge.days_no_pairs == 3
    assert ridge.days_too_few == 1
    assert ridge.days_constant_target == 1
    assert ridge.days_constant_score == 1
    assert ridge.valid_dates == len(dates) - 6
    control = metrics.loc[("overall", "daily", "constant")]
    assert np.isnan(control.mean_ic) and control.valid_dates == 0
    assert control.days_constant_score_and_target == 1
    assert control.icir_status == "no_valid_dates"

    # Ridge is monotone on the ten momentum-covered names but reverses the last two.
    comparison = metrics.loc[("overall", "daily", "ridge_minus_momentum_12_1")]
    assert comparison.mean_ic == 0
    assert comparison.mean_left_ic == pytest.approx(comparison.mean_right_ic)
    assert comparison.mean_left_ic > ridge.mean_ic + 0.4
    assert comparison.icir_status == "zero_sd" and np.isnan(comparison.icir)
    assert comparison.score_coverage == pytest.approx(10 / 12)
    assert comparison.days_too_few == 2  # One finite raw target is missing from day 9.
    assert comparison.evaluated_rows == comparison.valid_dates * 10
    other = metrics.loc[("overall", "daily", "lightgbm_minus_ridge")]
    assert other.mean_ic == pytest.approx(other.mean_left_ic - other.mean_right_ic)
    assert other.mean_spread == pytest.approx(
        other.mean_left_spread - other.mean_right_spread
    )

    anchor = metrics.loc[("overall", "anchor", "lightgbm")]
    assert anchor.calendar_dates == 7 and anchor.valid_dates == 6
    expected = dates[::5]
    for year in (2020, 2021):
        observed = metrics.loc[(str(year), "anchor", "lightgbm")]
        assert observed.calendar_dates == sum(expected.year == year)
    inference = pd.read_csv(inference_file)
    blocks = inference.query(
        "period == 'overall' and model == 'ridge' and method == 'circular_block_bootstrap'"
    )
    assert set(zip(blocks.unit, blocks.block_length, strict=True)) == {
        ("session", 5),
        ("session", 10),
        ("anchor", 2),
        ("anchor", 4),
        ("anchor", 6),
    }
    assert blocks.resamples.eq(1000).all()
    hac = inference.query(
        "period == 'overall' and grid == 'daily' and model == 'ridge_minus_momentum_12_1' and method == 'hac_newey_west'"
    ).iloc[0]
    assert hac.lag == 4 and hac.status == "zero_se" and np.isnan(hac.t_stat)


def test_input_keys_and_calendar_must_be_unique_and_complete(tmp_path):
    oof, dates = _oof_fixture()
    with pytest.raises(ValueError, match="duplicate OOF"):
        write_metrics(pd.concat([oof, oof.iloc[:1]]), dates, tmp_path, 2)
    with pytest.raises(ValueError, match="within the outer calendar"):
        write_metrics(oof, dates[1:], tmp_path, 2)
    with pytest.raises(ValueError, match="increasing"):
        anchor_dates(dates[::-1], dates[0], 2)
    with pytest.raises(ValueError, match="positive integer"):
        anchor_dates(dates, dates[0], 0)
