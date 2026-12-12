"""HTTP acceptance tests with the real offline demo and no private files."""

import math
from pathlib import Path
from shutil import copyfile

import lightgbm as lgb
import numpy as np
import pytest
from fastapi.testclient import TestClient

from moex_portfolio import api, inference

ENDPOINT = "/v1/scores"
REQUEST = {"date": "2024-12-30", "horizon": 20}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("checkout")
    (root / "configs").mkdir()
    config = Path("configs/model.json")
    copyfile(Path(__file__).resolve().parents[1] / config, root / config)
    with TestClient(api.create_app(inference.prepare(root, mode="demo"))) as http:
        yield http


@pytest.mark.parametrize("horizon", [5, 20])
def test_last_session_recomputes_ordered_scores(client, horizon, monkeypatch):
    health = client.get("/health")
    assert health.status_code == 200
    version = health.json()["run_id"]
    assert version.startswith("demo-") and len(version) > 5
    assert health.json() == {
        "status": "ready",
        "mode": "demo",
        "run_id": version,
        "month": "2024-12",
        "horizons": [5, 20],
    }

    calls = []
    predict = lgb.Booster.predict

    def counted(self, data, **kwargs):
        calls.append((data.shape, kwargs.get("num_threads")))
        return predict(self, data, **kwargs)

    monkeypatch.setattr(lgb.Booster, "predict", counted)
    request = {**REQUEST, "horizon": horizon}
    first = client.post(ENDPOINT, json=request)
    repeat = client.post(ENDPOINT, json=request)
    assert first.status_code == repeat.status_code == 200
    assert calls == [((40, 14), 1)] * 2
    body = first.json()
    assert repeat.json() == body
    items = body.pop("items")
    assert body == {
        **request,
        "mode": "demo",
        "run_id": version,
        "feature_session": "2024-12-27",
        "assumed_feature_available_at": "2024-12-28T08:00:00+03:00",
    }
    assert len(items) == len({row["secid"] for row in items}) == 40
    for row in items:
        assert set(row) == {"secid", "score"}
        assert isinstance(row["secid"], str) and row["secid"]
        assert math.isfinite(row["score"])
    assert items == sorted(items, key=lambda row: (-row["score"], row["secid"]))


@pytest.mark.parametrize(
    "invalid",
    [
        {},
        {"date": "2024-12-30"},
        {**REQUEST, "path": "sensitive-value"},
        *({**REQUEST, "horizon": h} for h in (True, 5.0, "20", 10, None)),
        *(
            {**REQUEST, "date": day}
            for day in (
                "20241230",
                "2024-12-2",
                "2024-12-32",
                "2024-12-30T00:00:00",
                "2024-11-29",
                "2025-01-01",
                1735516800,
            )
        ),
    ],
)
def test_invalid_input_is_rejected_without_echo(client, invalid):
    response = client.post(ENDPOINT, json=invalid)
    assert response.status_code == 422
    assert "sensitive-value" not in response.text


def test_absent_session_and_bad_json_are_distinct(client):
    missing = client.post(ENDPOINT, json={**REQUEST, "date": "2024-12-29"})
    assert missing.status_code == 404
    malformed = client.post(
        ENDPOINT,
        content=b'{"sensitive-value":',
        headers={"content-type": "application/json"},
    )
    assert malformed.status_code == 422
    assert "sensitive-value" not in malformed.text


@pytest.mark.parametrize("stream", [False, True])
def test_oversized_body_rejected_before_parsing(client, stream):
    chunks = [b"!" * 4096] * 2
    response = client.post(
        ENDPOINT,
        content=iter(chunks) if stream else b"".join(chunks),
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 413


@pytest.mark.parametrize("failure", ["error", "short", "nonfinite"])
def test_failed_prediction_returns_no_partial_scores_or_details(
    client, monkeypatch, failure
):
    def broken(*args, **kwargs):
        if failure == "error":
            raise RuntimeError("sensitive-value")
        return np.zeros(39) if failure == "short" else np.full(40, np.nan)

    monkeypatch.setattr(lgb.Booster, "predict", broken)
    response = client.post(ENDPOINT, json=REQUEST)
    assert response.status_code == 503
    assert "items" not in response.json()
    assert "sensitive-value" not in response.text
