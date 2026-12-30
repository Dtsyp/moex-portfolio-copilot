"""HTTP acceptance tests with the real offline demo and no private files."""

import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from shutil import copyfile

import lightgbm as lgb
import numpy as np
import pytest
from fastapi.testclient import TestClient

from moex_portfolio import api, inference
from moex_portfolio.model_data import CONTINUOUS, FEATURES

ENDPOINT = "/v1/scores"
FRESH = f"{ENDPOINT}/features"
ROW = {"secid": "TEST", **dict.fromkeys(CONTINUOUS, 0)}
SLICE = {
    "date": "2025-01-09",
    "horizon": 20,
    "feature_session": "2025-01-08",
    "assumed_feature_available_at": "2025-01-09T08:00:00+03:00",
    "items": [ROW],
}
JSON_HEADER = {"content-type": "application/json"}
REQUEST = {"date": "2024-12-30", "horizon": 20}


@pytest.fixture(scope="module")
def scorer(tmp_path_factory):
    root = tmp_path_factory.mktemp("checkout")
    (root / "configs").mkdir()
    config = Path("configs/model.json")
    copyfile(Path(__file__).resolve().parents[1] / config, root / config)
    return inference.prepare(root, mode="demo")


@pytest.fixture(scope="module")
def client(scorer):
    with TestClient(api.create_app(scorer)) as http:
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
    counts = Counter(row["score"] for row in items)
    assert body == {
        **request,
        "mode": "demo",
        "run_id": version,
        "feature_session": "2024-12-27",
        "assumed_feature_available_at": "2024-12-28T08:00:00+03:00",
        "model_month": "2024-12",
        "source": "archive",
        "constant_score": len(counts) == 1,
        "distinct_scores": len(counts),
        "tied_fraction": sum(counts[row["score"]] > 1 for row in items) / 40,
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
                "2024-W52-1",
                "2024-02-30",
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


@pytest.mark.parametrize(("endpoint", "query"), [(ENDPOINT, REQUEST), (FRESH, SLICE)])
@pytest.mark.parametrize("failure", ["error", "short", "nonfinite"])
def test_failed_prediction_returns_no_partial_scores_or_details(
    client, monkeypatch, failure, endpoint, query
):
    def broken(*args, **kwargs):
        if failure == "error":
            raise RuntimeError("sensitive-value")
        count = len(args[1])
        return np.zeros(count - 1) if failure == "short" else np.full(count, np.nan)

    monkeypatch.setattr(lgb.Booster, "predict", broken)
    response = client.post(endpoint, json=query)
    assert response.status_code == 503
    assert "items" not in response.json()
    assert "sensitive-value" not in response.text


def test_published_example(client):
    path = Path(__file__).resolve().parents[1] / "examples/features.json"
    response = client.post(FRESH, content=path.read_bytes(), headers=JSON_HEADER)
    assert response.status_code == 200
    assert response.json()["source"] == "features"
    assert len(response.json()["items"]) == 2


@pytest.mark.parametrize("horizon", [5, 20])
def test_reordered_features_reproduce_archive_even_concurrently(
    client, scorer, horizon
):
    query = {**REQUEST, "horizon": horizon}
    expected = client.post(ENDPOINT, json=query).json()
    session = scorer.sessions[date.fromisoformat(query["date"])]
    items = []
    for secid, vector in zip(session.secids, session.features, strict=True):
        values = dict(zip(FEATURES, vector, strict=True))
        row = {name: values[name] for name in reversed(CONTINUOUS)}
        items.append({"secid": secid, **row})
    body = {
        **query,
        "feature_session": expected["feature_session"],
        "assumed_feature_available_at": expected["assumed_feature_available_at"],
        "items": items[::-1],
    }

    def compare(endpoint):
        response = client.post(endpoint, json=body if endpoint == FRESH else query)
        assert response.status_code == 200
        assert response.json() == {
            **expected,
            "source": "features" if endpoint == FRESH else "archive",
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(compare, [ENDPOINT, FRESH] * 4))
    assert not session.features.flags.writeable


def test_server_computes_missing_flags_and_reports_singleton(
    client, scorer, monkeypatch
):
    row = dict(
        ROW, momentum_60=None, volatility_60=None, momentum_252=None, log_turnover_60=4
    )
    predict = scorer.models[20].predict

    def inspect(features, *, num_threads):
        assert num_threads == 1
        np.testing.assert_array_equal(
            features,
            [[0, 0, np.nan, np.nan, 0, np.nan, 4, 0, 0, 1, 1, 0, 1, 0]],
        )
        return predict(features, num_threads=num_threads)

    monkeypatch.setattr(scorer.models[20], "predict", inspect)
    response = client.post(FRESH, json={**SLICE, "items": [row]})
    assert response.status_code == 200
    assert response.json()["constant_score"] is True
    assert response.json()["distinct_scores"] == 1
    assert response.json()["tied_fraction"] == 0


@pytest.mark.parametrize(
    "when",
    ["2025-01-09T05:00:00Z", "2025-01-09T05:30:00+00:00", "2025-01-09T11:30:00+06:00"],
)
def test_feature_cutoffs_are_inclusive_moscow_time(client, when):
    query = {**SLICE, "assumed_feature_available_at": when}
    result = client.post(FRESH, json=query)
    assert result.status_code == 200
    assert result.json()["assumed_feature_available_at"].endswith("+03:00")


@pytest.mark.parametrize(
    "changes",
    [
        {"path": "sensitive-value"},
        {"date": "2025-1-09"},
        {"date": "2025-02-29"},
        {"feature_session": "2025-01-08T12:00:00"},
        {"feature_session": "2025-01-10"},
        {"feature_session": 1736344800},
        {
            "date": "2024-11-29",
            "feature_session": "2024-11-28",
            "assumed_feature_available_at": "2024-11-29T08:00:00+03:00",
        },
        *(
            {"assumed_feature_available_at": when}
            for when in (
                "2025-01-09T08:00:00",
                "2025-01-09T04:59:59.999999Z",
                "2025-01-09T08:30:00.000001+03:00",
                "2025-01-09T08:30:00.0000001+03:00",
                "9999-12-31T23:00:00Z",
                "0001-01-01T00:00:00+14:00",
                1736384400,
                "1736384400",
            )
        ),
        {"items": []},
        {"items": [dict(ROW, secid=f"TEST{i}") for i in range(41)]},
        {"items": [{k: v for k, v in ROW.items() if k != "momentum_60"}]},
        *(
            {"items": [{**ROW, **patch}]}
            for patch in (
                {"secid": ""},
                {"secid": " "},
                {"volatility_20": "1.2"},
                {"log_turnover_60": False},
                {"momentum_20": "sensitive-value"},
                {"momentum_5": math.inf},
                {"momentum_5": -math.inf},
                {"momentum_5": math.nan},
                {"extra": "sensitive-value"},
            )
        ),
    ],
)
def test_invalid_feature_slice_rejected_without_echo(client, changes):
    payload = json.dumps({**SLICE, **changes})
    response = client.post(FRESH, content=payload, headers=JSON_HEADER)
    assert response.status_code == 422
    assert "sensitive-value" not in response.text


@pytest.mark.parametrize("stream", [True, False])
def test_feature_body_limit_includes_chunked_json(client, stream):
    content = json.dumps(SLICE).encode().ljust(64 * 1024)
    accepted = client.post(FRESH, content=content, headers=JSON_HEADER)
    assert accepted.status_code == 200
    oversized = iter([content, b"!"]) if stream else content + b"!"
    result = client.post(FRESH, content=oversized, headers=JSON_HEADER)
    assert result.status_code == 413


@pytest.mark.parametrize("count", range(5))
def test_valid_feature_histories_include_every_available_prefix(client, count):
    row = dict(ROW, log_turnover_60=-0.5)
    for window in (5, 20, 60, 252)[count:]:
        row[f"momentum_{window}"] = None
        if window in (20, 60):
            row[f"volatility_{window}"] = None
    result = client.post(FRESH, json={**SLICE, "items": [row]})
    assert result.status_code == 200


@pytest.mark.parametrize("invalid_k", [0, -1, 4, 1.5, True])
def test_top_k_rejects_invalid_slot_counts(invalid_k):
    from moex_portfolio.score_groups import ScoreGroups

    with pytest.raises(ValueError):
        ScoreGroups([1, 2, 3]).top_k_shares(invalid_k)


def test_nonconstant_signals_keep_a_full_group_and_handle_small_differences():
    from moex_portfolio.score_groups import ScoreGroups

    high = math.nextafter(1.0, 2.0)
    groups = ScoreGroups([1.0, high, high, 1.0])
    assert groups.top_k_shares(1) == (0, 0.5, 0.5, 0)
    assert groups.top_k_shares(2) == (0, 1, 1, 0)
    assert groups.top_k_shares(4) == (1, 1, 1, 1)
    assert groups.z_scores() == pytest.approx((-1, 1, 1, -1))
