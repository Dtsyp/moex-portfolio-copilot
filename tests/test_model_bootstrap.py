"""Exercise the normal model CLI and the real HW2 collector without external services."""

import hashlib
import json
import runpy
import shutil
import sys
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import pytest

from moex_portfolio import data
from moex_portfolio.model_run import file_sha

ROOT = Path(__file__).resolve().parents[1]


def provider(calendar, price):
    """Minimal ISS, CBR and HF responses; the production client still caches and verifies them."""
    news = pd.DataFrame({"date": ["2015-06-01"], "title": ["fixture"]}).to_parquet(
        index=False
    )

    def get(request, *, timeout):
        parsed = urlsplit(request.full_url)
        path = parsed.path
        if path.endswith(".parquet"):
            return BytesIO(news)
        if path.endswith("/README.md"):
            return BytesIO(b"fixture dataset card")
        if "XML_dynamic" in path:
            return BytesIO(
                b'<ValCurs><Record Date="05.01.2015"><Nominal>1</Nominal><Value>50,0</Value></Record></ValCurs>'
            )
        if "KeyRate" in path:
            return BytesIO(
                "<table><tr><th>Дата</th><th>Ставка</th></tr><tr><td>05.01.2015</td><td>10,0</td></tr></table>".encode()
            )
        query = parse_qs(parsed.query)
        table = query["iss.only"][0].split(",")[0]
        if table == "analytics":
            columns = ["indexid", "tradedate", "ticker"]
            rows = [["IMOEX", query["date"][0], "ONE"]]
        elif table == "candles":
            columns = ["begin", "open", "close", "value"]
            rows = [
                [str(day.date()), price + i, price + i, 1000]
                for i, day in enumerate(calendar)
            ]
        elif "MCFTR" in path:
            columns = ["boardid", "secid", "tradingsession", "tradedate"]
            rows = [["RTSI", "MCFTR", 3, str(day.date())] for day in calendar]
        else:
            columns = ["secid", "tradedate"]
            rows = [["ONE", "2015-01-05"]]
        response = {
            table: {"columns": columns, "data": rows},
            table + ".cursor": {
                "columns": ["index", "total"],
                "data": [[0, len(rows)]],
            },
        }
        return BytesIO(json.dumps(response).encode())

    return get


@pytest.fixture
def release(tmp_path, monkeypatch):
    calendar = pd.bdate_range("2015-01-01", "2015-12-31")
    eda = {
        "start": "2015-01-01",
        "end": "2015-12-31",
        "holdout_start": "2025-01-01",
        "history_start": "2015-01-01",
        "history_tickers": ["ONE"],
        "workers": 1,
        "news_dataset": "fixture/news",
        "news_revision": "a" * 40,
    }
    reference, checkout = tmp_path / "reference", tmp_path / "checkout"
    monkeypatch.setattr(data, "urlopen", provider(calendar, 50.0))
    accepted = data.collect(reference, eda)
    config = json.loads((ROOT / "configs/model.json").read_text())
    outer_days = int((calendar.month == 12).sum())
    config.update(
        {
            "horizons": [5],
            "outer_first_month": "2015-12",
            "outer_last_month": "2015-12",
            "inner_months": 1,
            "snapshot": {
                "config_sha256": accepted["config_sha256"],
                "source_fingerprint": accepted["source_fingerprint"],
                "processed_sha256": {
                    key: record["sha256"] for key, record in accepted["files"].items()
                },
            },
            "expected": {
                "cohort": 1,
                "calendar_dates": len(calendar),
                "outer_dates": outer_days,
                "per_horizon": {
                    "5": {
                        "selected_rows": outer_days,
                        "labels": outer_days - 6,
                        "core_dates": 0,
                        "anchor_core_dates": 0,
                    }
                },
            },
        }
    )
    (checkout / "configs").mkdir(parents=True)
    (checkout / "configs/eda.json").write_text(json.dumps(eda))
    (checkout / "configs/model.json").write_text(json.dumps(config))
    manifest = checkout / "reports/eda/sources_manifest.json"
    manifest.parent.mkdir(parents=True)
    provenance = json.loads(
        (reference / "reports/eda/sources_manifest.json").read_text()
    )
    # The pinned source identities match even when new retrieval times/JSON formatting differ.
    for item in provenance["sources"]:
        item["fetched_at"] = "2015-01-01T00:00:00+00:00"
    original = json.dumps(provenance, indent=3).encode()
    manifest.write_bytes(original)
    return checkout, reference, calendar, manifest, original, config["snapshot"]


def invoke(checkout, mode, monkeypatch):
    script = ROOT / "scripts/model_train.py"
    main = runpy.run_path(str(script))["main"]
    monkeypatch.setitem(main.__globals__, "ROOT", checkout)
    monkeypatch.setattr(sys, "argv", [str(script), mode, "--verify-repeat"])
    main()


def test_changed_provider_fails_before_promotion_and_preserves_accepted_manifest(
    release, monkeypatch
):
    checkout, _, calendar, manifest, original, _ = release
    monkeypatch.setattr(data, "urlopen", provider(calendar, 250.0))
    with pytest.raises(ValueError, match="pinned HW3"):
        invoke(checkout, "--online", monkeypatch)
    assert manifest.read_bytes() == original
    assert not (checkout / "data/raw").exists()
    assert not (checkout / "data/processed").exists()
    assert not (checkout / "reports/modeling/run.json").exists()


@pytest.mark.parametrize("mode", ["--online", "--offline"])
def test_matching_release_finishes_with_identical_inputs_and_public_manifest(
    release, monkeypatch, mode
):
    checkout, reference, _, manifest, original, pins = release
    if mode == "--offline":
        shutil.copytree(reference / "data/raw", checkout / "data/raw")

        def network_forbidden(*args, **kwargs):
            raise AssertionError("Offline bootstrap attempted network access")

        monkeypatch.setattr(data, "urlopen", network_forbidden)
    invoke(checkout, mode, monkeypatch)
    assert manifest.read_bytes() == original
    assert (checkout / "data/processed/collection.json").is_file()
    for name, expected in pins["processed_sha256"].items():
        assert file_sha(checkout / f"data/processed/{name}.parquet") == expected
    for item in json.loads(original)["sources"]:
        cache_key = hashlib.sha256(item["url"].encode()).hexdigest()
        assert file_sha(checkout / f"data/raw/{cache_key}.bin") == item["sha256"]
    completed = json.loads((checkout / "reports/modeling/run.json").read_text())
    assert completed["snapshot"] == pins
    assert completed["reproduction"]["verified"]


def test_conflicting_unmarked_processed_input_is_preserved_before_raw_promotion(
    release, monkeypatch
):
    checkout, _, _, manifest, original, _ = release
    partial = checkout / "data/processed"
    partial.mkdir(parents=True)
    previous = b"existing local input"
    (partial / "candles.parquet").write_bytes(previous)
    with pytest.raises(ValueError, match="conflicts with pinned candidate"):
        invoke(checkout, "--online", monkeypatch)
    assert sorted(p.name for p in partial.iterdir()) == ["candles.parquet"]
    assert (partial / "candles.parquet").read_bytes() == previous
    assert not (checkout / "data/raw").exists()
    assert not (checkout / "reports/modeling/run.json").exists()
    assert manifest.read_bytes() == original
