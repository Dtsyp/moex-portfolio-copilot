"""Regression cases for invalid external inputs and equal forecasts."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from moex_portfolio.api import create_app
from moex_portfolio.inference import prepare

ROOT = Path(__file__).resolve().parents[1]


def test_bad_input_rejects_entire_batch_before_predict(monkeypatch):
    scorer = prepare(ROOT, "demo")
    request = json.loads((ROOT / "examples/features.json").read_bytes())
    predict = Mock(wraps=scorer.models[20].predict)
    monkeypatch.setattr(scorer.models[20], "predict", predict)
    with TestClient(create_app(scorer)) as client:
        for patch in (
            {"volatility_60": -0.005},
            {"volatility_20": -0.0001},
            {"momentum_5": -1.1},
            {"momentum_20": -1},
            {"momentum_60": -1},
            {"momentum_252": -1},
            {"volatility_20": None},
            {"momentum_20": None},
            {"volatility_60": None},
            {"momentum_60": None},
            {"momentum_5": None},
            {"momentum_20": None, "volatility_20": None},
            {"momentum_60": None, "volatility_60": None},
        ):
            rows = [request["items"][0], {**request["items"][1], **patch}]
            result = client.post("/v1/scores/features", json={**request, "items": rows})
            assert result.status_code == 422, patch
            assert "DEMO02" not in result.text
        predict.assert_not_called()
        assert client.post("/v1/scores/features", json=request).status_code == 200
        predict.assert_called_once()


def test_cutoff_ties_never_use_ticker_or_input_order():
    from moex_portfolio.score_groups import ScoreGroups

    for values in ([3, 2, 2, 2, 1], [2, 3, 1, 2, 2]):
        groups = ScoreGroups(values)
        shares = groups.top_k_shares(2)
        z = groups.z_scores()
        assert sum(shares) == pytest.approx(2)
        for i, score in enumerate(values):
            assert shares[i] == pytest.approx({3: 1, 2: 1 / 3, 1: 0}[score])
            assert z[i] == pytest.approx((score - 2) / (0.4**0.5))


@pytest.mark.parametrize("values", [[0.1], [0.1] * 40])
def test_no_score_selection_or_tilt_when_signal_is_flat(values):
    from moex_portfolio.score_groups import ScoreGroups

    groups = ScoreGroups(values)
    assert groups.constant_score
    assert groups.top_k_shares(1) is None
    assert list(groups.z_scores()) == [0.0] * len(values)
