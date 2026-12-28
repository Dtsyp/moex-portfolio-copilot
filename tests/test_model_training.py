"""Offline regression tests for actual model fits, metric callbacks and publication."""

import hashlib
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from scipy.stats import spearmanr

from moex_portfolio.eda import load_verified_tables
from moex_portfolio.model_data import (
    FEATURES,
    build_panel,
    training_rows,
    verified_market,
)
from moex_portfolio.model_run import compare_runs, coverage_table, file_sha, publish
from moex_portfolio.model_training import ValidationIC, outer_calendar, walk_forward


def market(dates, size=14):
    names = [f"A{i:02d}" for i in range(size)]
    index = pd.MultiIndex.from_product([dates, names], names=["begin", "secid"])
    bars = index.to_frame(index=False)
    d = np.repeat(np.arange(len(dates)), size)
    i = np.tile(np.arange(size), len(dates))
    bars["open"] = (80 + i) * np.exp(0.00015 * i * d + 0.04 * np.sin(d / 12 + i))
    bars["close"] = bars["open"] * (1 + 0.003 * np.sin(d + i))
    bars["value"] = 1000.0 + i
    members = pd.DataFrame(
        {"tradedate": "2015-03-31", "indexid": "IMOEX", "ticker": names}
    )
    benchmark = pd.DataFrame({"secid": "MCFTR", "tradedate": dates})
    return bars, members, benchmark


def small_config():
    return {
        "horizons": [5],
        "outer_first_month": "2024-12",
        "outer_last_month": "2024-12",
        "inner_months": 12,
        "seed": 7,
        "threads": 1,
        "ridge_alphas": [10.0, 1.0],
        "boosting": {
            "leaves": [3, 7],
            "learning_rate": 0.05,
            "min_data_in_leaf": 40,
            "lambda_l2": 1.0,
            "max_trees": 6,
            "patience": 2,
        },
    }


def test_vectorized_inner_ic_matches_independent_per_date_spearman():
    dates = np.repeat(np.arange(4), [10, 12, 10, 14])
    rng = np.random.default_rng(42)
    target = rng.integers(0, 4, size=len(dates)).astype(float)
    scores = rng.integers(0, 7, size=len(dates)).astype(float)
    scores[dates == 1] = 0
    target[dates == 3] = 1
    valid = [
        spearmanr(scores[dates == i], target[dates == i]).statistic for i in (0, 2)
    ]
    metric = ValidationIC(dates, target)
    ic, count = metric.evaluate(scores)
    assert ic == pytest.approx(np.mean(valid))
    assert count == 2
    assert metric.lightgbm_metric(np.ones_like(scores), None) == (
        "mean_daily_ic",
        -np.inf,
        True,
    )


def test_2022_gap_invalidates_price_windows_but_turnover_still_qualifies():
    before = pd.bdate_range("2021-11-01", "2022-02-25")
    after = pd.bdate_range("2022-03-24", periods=12)
    panel = build_panel(*market(before.append(after)), horizons=(5,))
    last = panel.labels[5].xs(before[-1])
    assert last["calendar_gap"].all() and last["target"].isna().all()
    assert panel.rows.xs(after[0])["momentum_5"].notna().all()
    assert panel.rows.xs(after[1])["momentum_5"].isna().all()
    assert panel.rows.xs(after[1])["momentum_5_missing"].eq(1).all()
    assert len(panel.rows.xs(after[1])) == 14


def test_real_fit_purges_both_boundaries_and_future_censoring_leaves_scores_unchanged(
    tmp_path,
):
    dates = pd.bdate_range("2022-07-01", "2024-12-31")
    bars, members, benchmark = market(dates)
    cfg = small_config()
    panel = build_panel(bars, members, benchmark, horizons=(5,))
    oof, log = walk_forward(panel, cfg, tmp_path, verbose=False)
    cut = pd.Timestamp("2024-12-01", tz="Europe/Moscow")
    assert log["train_latest_available_at"].lt(cut - pd.DateOffset(years=1)).all()
    assert log["validation_latest_available_at"].lt(cut).all()
    assert log["refit_latest_available_at"].lt(cut).all()
    assert log["refit_latest_available_at"].gt(log["train_latest_available_at"]).all()
    assert log["fit_count"].sum() == 6
    assert not oof.duplicated(["date", "secid", "horizon"]).any()
    assert oof.groupby("date")["target"].count().iloc[-6:].eq(0).all()
    assert oof[["ridge", "lightgbm"]].notna().all().all()

    first = oof["date"].min()
    x = panel.rows.xs(first)[list(FEATURES)].to_numpy(dtype=float)
    ridge = joblib.load(tmp_path / "h5/2024-12/ridge.joblib")
    tree = lgb.Booster(model_file=str(tmp_path / "h5/2024-12/lightgbm.txt"))
    saved_scores = oof.loc[oof["date"].eq(first), ["ridge", "lightgbm"]]
    np.testing.assert_allclose(ridge.predict(x), saved_scores["ridge"])
    np.testing.assert_allclose(tree.predict(x, num_threads=1), saved_scores["lightgbm"])
    # Directly inspect a serialized train-only refit, including scaler/imputer state.
    mature = training_rows(panel.labels[5], None, cut)
    model_x = panel.rows.loc[mature.index, list(FEATURES)].to_numpy(dtype=float)
    assert ridge.named_steps["standardscaler"].n_samples_seen_ == len(mature)
    assert len(mature) == log["refit_rows"].iloc[0]
    expected_imputed = ridge.named_steps["simpleimputer"].transform(model_x)
    np.testing.assert_allclose(
        ridge.named_steps["standardscaler"].mean_, expected_imputed.mean(axis=0)
    )

    replay = bars.copy()
    replay.loc[replay["begin"].ge(first), ["close", "value"]] = 2.0
    replay.loc[
        replay["begin"].eq(dates[dates.get_loc(first) + 3]) & replay["secid"].eq("A01"),
        "open",
    ] = np.nan
    changed = build_panel(replay, members, benchmark, horizons=(5,))
    replay_oof, replay_folds = walk_forward(changed, cfg, verbose=False)
    assert_frame_equal(log, replay_folds)
    cols = ["date", "secid", "ridge", "lightgbm", "momentum_12_1"]
    actual = replay_oof.loc[replay_oof["date"].eq(first), cols]
    assert_frame_equal(oof.loc[oof["date"].eq(first), cols], actual)
    assert (
        replay_oof.loc[
            replay_oof["date"].eq(first) & replay_oof["secid"].eq("A01"), "target"
        ]
        .isna()
        .all()
    )
    _, calendar = outer_calendar(panel, cfg)
    coverage, observed = coverage_table(panel, cfg, oof, calendar)
    assert observed["per_horizon"]["5"]["selected_rows"] == len(oof)
    assert coverage["loss_right_censored"].sum() == 6 * 14

    verified = compare_runs(oof, log, oof.copy(), log.copy(), 1e-12)
    assert verified["keys"] == len(oof)
    drift = oof.copy()
    drift.loc[0, "ridge"] += 1e-3
    with pytest.raises(AssertionError):
        compare_runs(oof, log, drift, log, 1e-12)


def test_constant_validation_records_no_winner_or_false_predictions():
    cfg = small_config()
    bars, members, benchmark = market(pd.bdate_range("2022-07-01", "2024-12-31"))
    bars["open"] = 1.0
    oof, folds = walk_forward(
        build_panel(bars, members, benchmark, horizons=(5,)), cfg, verbose=False
    )
    assert len(oof) > 0
    assert oof[["ridge", "lightgbm"]].isna().all().all()
    assert set(folds.loc[folds["stage"].eq("selection"), "status"]) == {
        "undefined_validation_ic"
    }
    assert set(folds.loc[folds["stage"].eq("refit"), "status"]) == {
        "no_valid_candidate"
    }
    assert not folds["selected"].any()
    assert folds["fit_count"].sum() == 4


def sha_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def test_consistent_rewrite_of_inputs_and_both_manifests_still_fails_fixed_pins(
    tmp_path,
):
    processed = tmp_path / "data/processed"
    manifests = tmp_path / "reports/eda"
    for directory in (processed, manifests, tmp_path / "configs"):
        directory.mkdir(parents=True)
    config = {"start": "2015-01-01", "end": "2024-12-31"}
    (tmp_path / "configs/eda.json").write_text(json.dumps(config))
    source = {"url": "fixture", "revision": None, "sha256": "a" * 64}
    hashes = {}
    for name in (
        "candles",
        "index_snapshots",
        "history",
        "benchmark",
        "fx",
        "key_rate",
        "news",
    ):
        target = processed / f"{name}.parquet"
        pd.DataFrame({"value": [1]}).to_parquet(target)
        hashes[name] = file_sha(target)

    def store():
        shared = {
            "config_sha256": sha_json(config),
            "source_fingerprint": sha_json([source]),
        }
        (processed / "collection.json").write_text(
            json.dumps(
                {
                    **shared,
                    "config": config,
                    "files": {k: {"sha256": v} for k, v in hashes.items()},
                }
            )
        )
        (manifests / "sources_manifest.json").write_text(
            json.dumps({**shared, "sources": [source]})
        )
        return {**shared, "processed_sha256": hashes.copy()}

    original_pins = store()
    verified_market(tmp_path, original_pins)
    pd.DataFrame({"value": [2]}).to_parquet(processed / "candles.parquet")
    hashes["candles"] = file_sha(processed / "candles.parquet")
    source["sha256"] = "b" * 64
    store()
    assert (
        load_verified_tables(processed, tmp_path / "configs/eda.json")["candles"].iloc[
            0, 0
        ]
        == 2
    )
    with pytest.raises(ValueError, match="pinned"):
        verified_market(tmp_path, original_pins)


def test_interrupted_publisher_leaves_no_completion_marker_and_retries(
    tmp_path, monkeypatch
):
    import os

    private = tmp_path / "private"
    private.mkdir()
    output = tmp_path / "output"
    output.mkdir()
    (output / "run.json").write_text("old")

    def stage(name):
        payload = tmp_path / f"payload-{name}"
        reports = tmp_path / f"reports-{name}"
        payload.mkdir()
        reports.mkdir()
        (payload / "oof.parquet").write_bytes(b"test")
        (payload / "sha256.json").write_text(
            json.dumps({"oof.parquet": file_sha(payload / "oof.parquet")})
        )
        (reports / "metrics.csv").write_text("mean_ic\n0.1\n")
        (reports / "run.json").write_text("complete")
        return reports, payload

    reports, payload = stage("interrupted")
    replace = os.replace

    def interrupt(source, destination):
        if Path(destination).name == "metrics.csv":
            raise OSError("fixture interrupt")
        replace(source, destination)

    with monkeypatch.context() as scoped:
        scoped.setattr(os, "replace", interrupt)
        with pytest.raises(OSError, match="interrupt"):
            publish(output, reports, private, payload, "same-id")
    assert not (output / "run.json").exists()
    assert (private / "same-id/oof.parquet").read_bytes() == b"test"
    reports, payload = stage("repeat")
    publish(output, reports, private, payload, "same-id")
    assert (output / "run.json").read_text() == "complete"
    (private / "same-id/oof.parquet").write_bytes(b"damaged")
    reports, payload = stage("damaged")
    with pytest.raises(ValueError, match="private run"):
        publish(output, reports, private, payload, "same-id")
    assert (output / "run.json").read_text() == "complete"
