"""End-to-end contracts for reviewer feedback, with no private data or network."""

from datetime import date
from pathlib import Path
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from moex_portfolio.api import create_app
from moex_portfolio.inference import prepare
from moex_portfolio.model_data import CONTINUOUS
from scripts import load_test


def test_score_new_slice_and_report_ties(monkeypatch):
    scorer = prepare(Path(__file__).resolve().parents[1], "demo")
    rows = [
        {"secid": name, **dict.fromkeys(CONTINUOUS, 0.01)}
        for name in ("ZZ", "AB", "CD")
    ]
    data = {
        "date": "2025-01-09",
        "feature_session": "2025-01-08",
        "assumed_feature_available_at": "2025-01-09T08:00:00+03:00",
        "horizon": 5,
        "items": rows,
    }
    path = "/v1/scores/features"
    assert date.fromisoformat(data["date"]) not in scorer.sessions
    with TestClient(create_app(scorer)) as client:
        response = client.post(path, json=data)
        assert response.status_code == 200
        constant = response.json()
        assert constant["source"] == "features"
        assert constant["model_month"] == "2024-12"
        assert constant["constant_score"] is True
        assert constant["distinct_scores"] == 1 and constant["tied_fraction"] == 1
        assert [item["secid"] for item in constant["items"]] == ["AB", "CD", "ZZ"]
        monkeypatch.setattr(
            scorer.models[5], "predict", lambda *a, **k: np.array([1.0, 1.0, 2.0])
        )
        mixed = client.post(path, json=data).json()
        assert mixed["constant_score"] is False
        assert mixed["distinct_scores"] == 2
        assert mixed["tied_fraction"] == pytest.approx(2 / 3)
        for invalid in (
            {"feature_session": data["date"]},
            {"assumed_feature_available_at": "2025-01-09T08:31:00+03:00"},
            {"items": [rows[0], rows[0]]},
            {"items": [{**rows[0], "log_turnover_60": None}]},
            {"items": [{**rows[0], "momentum_5": True}]},
            {"items": [{**rows[0], "momentum_5_missing": 1}]},
            {"horizon": 5.0},
        ):
            assert client.post(path, json={**data, **invalid}).status_code == 422


@pytest.mark.parametrize("timeout", [httpx.ConnectTimeout, httpx.ReadTimeout])
def test_readiness_retries_timeouts_before_deadline(timeout):
    client, server = Mock(), Mock()
    server.poll.return_value = None
    ready = httpx.Response(
        200,
        request=httpx.Request("GET", "http://127.0.0.1/health"),
        headers={"X-MOEX-Run": "abc"},
        json={
            "status": "ready",
            "mode": "demo",
            "month": "2024-12",
            "run_id": "demo-0123456789abcdef01234567",
            "horizons": [5, 20],
        },
    )
    client.get.side_effect = [timeout("starting"), ready]
    load_test.wait_ready(client, server, "abc")
    assert client.get.call_count == 2
