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
from moex_portfolio.model_data import FEATURES, build_panel
from moex_portfolio.model_run import file_sha
from moex_portfolio.model_training import walk_forward

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/model.json"
CFG = {**json.loads(CONFIG.read_text()), "outer_first_month": "2024-12"}
LAST = date(2024, 12, 30)


def test_load_run_header_is_opt_in_and_only_on_health(monkeypatch):
    scorer = inference.Scorer("demo", "demo-test", {}, {})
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
    scorer = Mock(mode="demo", run_id="demo-test", sessions={LAST: object()})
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
        return inference._sessions(panel)[day]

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
    oof, _ = walk_forward(build_panel(*market), CFG, payload / "models", verbose=False)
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

    def publish():
        hashes = {
            file.relative_to(payload).as_posix(): file_sha(file)
            for file in payload.rglob("*")
            if file.is_file()
        }
        identity = {"config": file_sha(CONFIG), "files": hashes}
        run_id = hashlib.sha256(
            json.dumps(identity, sort_keys=True).encode()
        ).hexdigest()[:24]
        (payload / "sha256.json").write_text(json.dumps(hashes))
        destination = tmp_path / "data/modeling" / run_id
        destination.parent.mkdir(parents=True)
        payload.rename(destination)
        report = json.loads((ROOT / "reports/modeling/run.json").read_text())
        report.update(private_run_id=run_id, oof_sha256=hashes["oof.parquet"])
        (reports / "run.json").write_text(json.dumps(report))
        return destination

    return publish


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


@pytest.mark.parametrize("change", ["model", "oof", "rewrite", "missing"])
def test_private_file_or_manifest_tampering_blocks_startup(
    tmp_path, historical, change
):
    private = historical()
    path = "oof.parquet" if change == "oof" else "models/h20/2024-12/lightgbm.txt"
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
    ["features_in_order", "config_sha256", "snapshot", "private_run_id", "oof_sha256"],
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
def test_rehashed_invalid_oof_blocks_startup_even_without_labels(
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
        inference.prepare(tmp_path, "historical")


def test_rehashed_model_with_wrong_feature_order_blocks_startup(tmp_path, historical):
    path = tmp_path / "payload/models/h5/2024-12/lightgbm.txt"
    before = "feature_names=" + " ".join(FEATURES)
    after = "feature_names=" + " ".join(reversed(FEATURES))
    path.write_text(path.read_text().replace(before, after))
    assert lgb.Booster(model_file=str(path)).feature_name() == list(reversed(FEATURES))
    historical()
    with pytest.raises(ValueError, match="feature order"):
        inference.prepare(tmp_path, "historical")
