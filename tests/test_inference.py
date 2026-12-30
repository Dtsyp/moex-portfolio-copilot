"""Cross-check HTTP scores against HW3 and exercise the private-run boundary offline."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from shutil import copyfile, copytree
from unittest.mock import Mock

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from moex_portfolio import inference
from moex_portfolio.api import create_app
from moex_portfolio.model_data import (
    CONTINUOUS,
    FEATURES,
    build_panel,
    model_config_sha,
)
from moex_portfolio.model_run import file_sha
from moex_portfolio.model_training import walk_forward

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/model.json"
CFG = {**json.loads(CONFIG.read_text()), "outer_first_month": "2024-12"}
LAST = date(2024, 12, 30)


def test_load_run_header_is_opt_in_and_only_on_health(monkeypatch):
    scorer = inference.Scorer("demo", "demo-test", "2024-12", (), {}, {})
    monkeypatch.delenv("MOEX_LOAD_RUN", raising=False)
    with TestClient(create_app(scorer)) as client:
        ordinary = client.get("/health")
        assert "X-MOEX-Run" not in ordinary.headers
    monkeypatch.setenv("MOEX_LOAD_RUN", "504f0cdd6b3f")
    with TestClient(create_app(scorer)) as client:
        health = client.get("/health")
        assert health.json() == ordinary.json()
        assert health.headers["X-MOEX-Run"] == "504f0cdd6b3f"
        assert "X-MOEX-Run" not in client.get("/openapi.json").headers


def test_prediction_warning_excludes_input_and_exception_text(caplog):
    scorer = Mock(
        mode="demo", run_id="demo-test", month="2024-12", sessions={LAST: object()}
    )
    scorer.predict.side_effect = RuntimeError("sensitive-value")
    with TestClient(create_app(scorer)) as client:
        response = client.post(
            "/v1/scores", json={"date": LAST.isoformat(), "horizon": 5}
        )
    assert response.status_code == 503
    assert caplog.messages == [
        "Prediction failed category=RuntimeError run_id=demo-test"
    ]
    assert "sensitive-value" not in caplog.text


def test_all_demo_scores_match_independent_hw3_predictions_and_are_repeatable():
    market = inference.demo_market(CFG["cohort_date"])
    assert market[0]["secid"].nunique() > 40
    oof, _ = walk_forward(build_panel(*market), CFG, verbose=False)
    assert oof.loc[oof["date"].eq(pd.Timestamp(LAST)), "target"].isna().all()
    scorer = inference.prepare(ROOT, mode="demo")
    assert set(scorer.sessions) == set(pd.bdate_range("2024-12-02", LAST).date)
    with TestClient(create_app(scorer)) as client:

        def score(query):
            response = client.post("/v1/scores", json=query)
            assert response.status_code == 200
            return response.json()

        queries, references = [], []
        for (h, day), frame in oof.groupby(["horizon", "date"]):
            query = {"date": day.date().isoformat(), "horizon": int(h)}
            response = score(query)
            observed = {row["secid"]: row["score"] for row in response["items"]}
            assert set(observed) == set(frame["secid"])
            np.testing.assert_allclose(
                [observed[name] for name in frame["secid"]],
                frame["lightgbm"],
                atol=1e-12,
                rtol=0,
            )
            queries.append(query)
            references.append(response)

        with ThreadPoolExecutor(max_workers=4) as pool:
            assert list(pool.map(score, queries)) == references


def test_features_and_universe_ignore_decision_day_and_future_bars():
    bars, members, calendar = inference.demo_market(CFG["cohort_date"])
    day = date(2024, 12, 11)

    def inputs():
        panel = build_panel(bars, members, calendar, horizons=())
        assert not panel.labels
        return inference._sessions(panel, "2024-12")[day]

    original = inputs()
    bars.loc[bars["begin"].ge(pd.Timestamp(day)), ["open", "close", "value"]] = np.nan
    changed = inputs()
    assert original.secids == changed.secids
    assert not changed.features.flags.writeable
    np.testing.assert_array_equal(original.features, changed.features)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    # This fixture has a Saturday session like the historical December calendar.
    bars, members, calendar = inference.demo_market(CFG["cohort_date"])
    saturday = pd.Timestamp("2024-12-28")
    extra = bars.loc[bars["begin"].eq("2024-12-27")].assign(begin=saturday)
    bars = pd.concat([bars, extra], ignore_index=True)
    calendar.loc[len(calendar)] = ["MCFTR", saturday]
    market = bars, members, calendar
    payload = tmp_path_factory.mktemp("artifacts")
    oof, _ = walk_forward(
        build_panel(*market),
        {**CFG, "outer_first_month": "2024-11"},
        payload / "models",
        verbose=False,
    )
    oof.to_parquet(payload / "oof.parquet", index=False)
    return payload, market


@pytest.fixture
def historical(tmp_path, trained, monkeypatch):
    """Build a content-addressed HW3 run, substituting only the source tables."""
    artifacts, market = trained
    (tmp_path / "configs").mkdir()
    copyfile(CONFIG, tmp_path / "configs/model.json")
    reports = tmp_path / "reports/modeling"
    reports.mkdir(parents=True)
    payload = copytree(artifacts, tmp_path / "payload")

    def verified(root, pins):
        assert root == tmp_path and pins == CFG["snapshot"]
        return market

    monkeypatch.setattr(inference, "verified_market", verified)

    def publish(*, release_eol=b"\n"):
        hashes = {
            file.relative_to(payload).as_posix(): file_sha(file)
            for file in payload.rglob("*")
            if file.is_file()
        }
        # The release and the reviewer's checkout may use different line endings.
        lf = CONFIG.read_bytes().replace(b"\r\n", b"\n")
        digest = hashlib.sha256(lf.replace(b"\n", release_eol)).hexdigest()
        identity = {"config": digest, "files": hashes}
        run_id = hashlib.sha256(
            json.dumps(identity, sort_keys=True).encode()
        ).hexdigest()[:24]
        (payload / "sha256.json").write_text(json.dumps(hashes))
        destination = tmp_path / "data/modeling" / run_id
        destination.parent.mkdir(parents=True)
        payload.rename(destination)
        report = json.loads((ROOT / "reports/modeling/run.json").read_text())
        if release_eol == b"\r\n":
            report["config_sha256"] = digest
        report.update(private_run_id=run_id, oof_sha256=hashes["oof.parquet"])
        (reports / "run.json").write_text(json.dumps(report))
        return destination

    return publish


@pytest.mark.parametrize("release_eol", [b"\n", b"\r\n"])
@pytest.mark.parametrize("checkout_eol", [b"\n", b"\r\n"])
def test_config_line_endings_preserve_run_identity(
    tmp_path, historical, release_eol, checkout_eol
):
    private = historical(release_eol=release_eol)
    path = tmp_path / "configs/model.json"
    lf = path.read_bytes().replace(b"\r\n", b"\n")
    checkout = lf.replace(b"\n", checkout_eol)
    path.write_bytes(checkout)
    assert model_config_sha(checkout) == hashlib.sha256(lf).hexdigest()
    assert inference.prepare(tmp_path, "historical").run_id == private.name
    assert inference.verify_release(tmp_path, "historical").run_id == private.name
    assert path.read_bytes() == checkout


@pytest.mark.parametrize("change", ["space", "bare_cr", "value"])
def test_crlf_checkout_still_checks_the_entire_config(tmp_path, historical, change):
    historical()
    path = tmp_path / "configs/model.json"
    raw = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if change == "space":
        raw += b" "
    elif change == "bare_cr":
        raw = raw.replace(b"\r\n", b"\r", 1)
    else:
        seed = str(CFG["seed"]).encode()
        raw = raw.replace(seed, b"1", 1)
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="model.json"):
        inference.prepare(tmp_path, "historical")


def test_verified_history_uses_observed_sessions_and_never_loads_ridge(
    tmp_path, historical
):
    (tmp_path / "payload/models/h5/2024-12/ridge.joblib").write_bytes(b"not a pickle")
    private = historical()
    with TestClient(create_app(inference.prepare(tmp_path, "historical"))) as client:
        assert client.get("/health").json()["run_id"] == private.name
        for day, expected in [
            ("2024-12-28", "2024-12-27"),
            ("2024-12-30", "2024-12-28"),
        ]:
            response = client.post("/v1/scores", json={"date": day, "horizon": 20})
            assert response.status_code == 200
            assert response.json()["mode"] == "historical"
            assert response.json()["feature_session"] == expected


@pytest.mark.parametrize("change", ["model", "rewrite", "missing"])
def test_private_file_or_manifest_tampering_blocks_startup(
    tmp_path, historical, change
):
    private = historical()
    path = "models/h20/2024-12/lightgbm.txt"
    if change == "missing":
        (private / path).unlink()
        with pytest.raises(FileNotFoundError):
            inference.prepare(tmp_path, "historical")
        return
    (private / path).write_bytes(b"malformed file")
    if change == "rewrite":
        manifest = private / "sha256.json"
        hashes = json.loads(manifest.read_text())
        hashes[path] = file_sha(private / path)
        manifest.write_text(json.dumps(hashes))
    with pytest.raises(
        ValueError, match="manifest" if change == "rewrite" else "SHA-256"
    ):
        inference.prepare(tmp_path, "historical")


@pytest.mark.parametrize(
    "key",
    [
        "features_in_order",
        "config",
        "config_sha256",
        "snapshot",
        "private_run_id",
        "oof_sha256",
    ],
)
def test_release_metadata_is_checked_before_scoring(tmp_path, historical, key):
    historical()
    report = tmp_path / "reports/modeling/run.json"
    values = json.loads(report.read_text())
    values[key] = list(reversed(FEATURES)) if key == "features_in_order" else "../bad"
    report.write_text(json.dumps(values))
    with pytest.raises(ValueError, match="metadata|OOF hash"):
        inference.prepare(tmp_path, "historical")


@pytest.mark.parametrize(
    "change", ["missing", "extra", "duplicate", "score", "nonfinite"]
)
def test_rehashed_invalid_oof_blocks_release_even_without_labels(
    tmp_path, historical, change
):
    path = tmp_path / "payload/oof.parquet"
    frame = pd.read_parquet(path)
    assert pd.isna(frame.iloc[-1]["target"])
    if change == "missing":
        frame = frame.iloc[:-1]
    elif change in ("duplicate", "extra"):
        last = frame.tail(1)
        if change == "extra":
            last = last.assign(secid="UNEXPECTED")
        frame = pd.concat([frame, last])
    else:
        frame.loc[frame.index[-1], "lightgbm"] += 1e-9 if change == "score" else np.nan
    frame.to_parquet(path, index=False)
    historical()
    with pytest.raises(ValueError, match="keys|scores|duplicates"):
        inference.verify_release(tmp_path, "historical")


def test_rehashed_model_with_wrong_feature_order_blocks_startup(tmp_path, historical):
    path = tmp_path / "payload/models/h5/2024-12/lightgbm.txt"
    before = "feature_names=" + " ".join(FEATURES)
    after = "feature_names=" + " ".join(reversed(FEATURES))
    data = path.read_bytes()
    assert data.count(before.encode()) == 1
    path.write_bytes(data.replace(before.encode(), after.encode()))
    assert lgb.Booster(model_file=str(path)).feature_name() == list(reversed(FEATURES))
    historical()
    with pytest.raises(ValueError, match="feature order"):
        inference.prepare(tmp_path, "historical")


@pytest.mark.parametrize("delete", [True, False])
def test_startup_needs_only_selected_pair_and_no_oof(tmp_path, historical, delete):
    private = historical()
    (private / "models/h5/2024-11/lightgbm.txt").unlink()
    path = private / "oof.parquet"
    if delete:
        path.unlink()
    else:
        path.write_bytes(b"malformed file")
    scorer = inference.prepare(tmp_path, "historical")
    assert scorer.month == "2024-12"
    assert np.isfinite(scorer.predict(LAST, 20)).all()
    with pytest.raises(
        FileNotFoundError if delete else ValueError, match="oof.parquet"
    ):
        inference.verify_release(tmp_path, "historical")


@pytest.mark.parametrize(
    "month",
    ["", "2024-1", "2024-00", "2023-13", "2025-01", "2018-12", "../2024-12"],
)
def test_reject_invalid_model_month_before_reading_any_private_data(month):
    with pytest.raises(ValueError, match="YYYY-MM"):
        inference.prepare(ROOT, "historical", month)


def test_demo_uses_last_configured_month_only(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/model.json").write_text(
        json.dumps(
            {**CFG, "outer_first_month": "2024-10", "outer_last_month": "2024-11"}
        )
    )
    with pytest.raises(ValueError, match="Demo only supports"):
        inference.prepare(tmp_path, "demo", "2024-10")
    scorer = inference.verify_release(tmp_path, "demo")
    assert scorer.month == "2024-11"
    assert all(day.month == 11 for day in scorer.sessions)


def test_older_model_uses_full_observed_calendar_for_new_slices(tmp_path, historical):
    private = historical()
    scorer = inference.verify_release(tmp_path, "historical", "2024-11")
    assert scorer.run_id == private.name
    assert all(day.month == 11 for day in scorer.sessions)
    with TestClient(create_app(scorer)) as client:
        assert client.get("/health").json()["month"] == "2024-11"
        archive = client.post("/v1/scores", json={"date": "2024-11-29", "horizon": 5})
        assert archive.status_code == 200
        assert archive.json()["model_month"] == "2024-11"
        assert (
            client.post(
                "/v1/scores", json={"date": "2024-12-30", "horizon": 5}
            ).status_code
            == 422
        )

        def score(day, previous):
            return client.post(
                "/v1/scores/features",
                json={
                    "date": f"2024-12-{day}",
                    "feature_session": f"2024-12-{previous}",
                    "assumed_feature_available_at": f"2024-12-{day}T08:00:00+03:00",
                    "items": [{"secid": "DEMO00", **dict.fromkeys(CONTINUOUS, 0)}],
                    "horizon": 5,
                },
            )

        assert score(28, 27).status_code == 200
        valid = score(30, 28)
        assert valid.status_code == 200
        assert valid.json()["model_month"] == "2024-11"
        assert score(30, 27).status_code == 422
        assert score(29, 28).status_code == 422
        assert score(31, 28).status_code == 422
        assert score(31, 30).status_code == 200


def test_validly_hashed_model_from_wrong_month_fails_release(tmp_path, historical):
    models = tmp_path / "payload/models/h5"
    copyfile(models / "2024-11/lightgbm.txt", models / "2024-12/lightgbm.txt")
    historical()
    with pytest.raises(ValueError, match="scores"):
        inference.verify_release(tmp_path, "historical", "2024-12")
