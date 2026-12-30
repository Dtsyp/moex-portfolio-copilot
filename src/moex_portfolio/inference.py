"""Serve one HW3 model pair and independently verify a release against its OOF."""

import hashlib
import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from types import MappingProxyType

import lightgbm as lgb
import numpy as np
import pandas as pd

from moex_portfolio.model_data import (
    FEATURES,
    build_panel,
    model_config_sha,
    moscow_boundary,
    verified_market,
)
from moex_portfolio.model_training import walk_forward

HORIZONS = (5, 20)
KEYS = ["horizon", "date", "secid"]


@dataclass(frozen=True)
class Session:
    feature_session: date
    assumed_feature_available_at: datetime
    secids: tuple[str, ...]
    features: np.ndarray


@dataclass(frozen=True)
class Scorer:
    mode: str
    run_id: str
    month: str
    calendar: tuple[date, ...]
    sessions: Mapping[date, Session]
    models: Mapping[int, lgb.Booster]
    _lock: Lock = field(default_factory=Lock, init=False)

    def predict(self, day: date, horizon: int) -> np.ndarray:
        return self.predict_features(self.sessions[day], horizon)

    def predict_features(self, session: Session, horizon: int) -> np.ndarray:
        with self._lock:
            scores = self.models[horizon].predict(session.features, num_threads=1)
        if scores.shape != (len(session.secids),) or not np.isfinite(scores).all():
            raise ValueError("Invalid LightGBM output")
        return scores


def demo_market(cohort_date: str) -> tuple[pd.DataFrame, ...]:
    """Fictitious instruments, prices, turnover and weekday calendar."""
    dates = pd.bdate_range("2022-01-03", "2024-12-30")
    names = [f"DEMO{i:02d}" for i in range(45)]
    index = pd.MultiIndex.from_product([dates, names], names=["begin", "secid"])
    bars = index.to_frame(index=False)
    t, i = index.codes
    phase = t / 12 + i
    bars["open"] = (80 + i) * np.exp(0.00002 * i * t + 0.04 * np.sin(phase))
    bars["close"] = bars["open"] * (1 + 0.003 * np.sin(t + i))
    bars["value"] = 1000.0 + i + 10 * np.cos(t / 30 + i)
    members = pd.DataFrame(
        {"tradedate": cohort_date, "indexid": "IMOEX", "ticker": names}
    )
    benchmark = pd.DataFrame({"secid": "MCFTR", "tradedate": dates})
    return bars, members, benchmark


def _identity(fields: dict) -> str:
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:24]


def _model_paths(month: str) -> dict[int, str]:
    return {h: f"models/h{h}/{month}/lightgbm.txt" for h in HORIZONS}


def _demo(config, selection, month):
    market = demo_market(config["cohort_date"])
    panel = build_panel(*market, horizons=HORIZONS, **selection)
    with TemporaryDirectory() as temp:
        oof, _ = walk_forward(
            panel,
            {**config, "outer_first_month": month},
            Path(temp) / "models",
            verbose=False,
        )
        models = {
            h: (Path(temp) / path).read_bytes()
            for h, path in _model_paths(month).items()
        }
    hashes = {h: hashlib.sha256(data).hexdigest() for h, data in models.items()}
    return f"demo-{_identity(hashes)}", market, models, oof


def _historical(root: Path, config: dict, raw: bytes, month: str, *, read_oof: bool):
    report = json.loads((root / "reports/modeling/run.json").read_bytes())
    version = report["private_run_id"]
    config_hash = model_config_sha(raw, recorded=report["config_sha256"])
    if (
        not re.fullmatch("[0-9a-f]{24}", version)
        or report["config_sha256"] != config_hash
        or report["snapshot"] != config["snapshot"]
        or report["features_in_order"] != list(FEATURES)
        or report["config"]
        != {k: v for k, v in config.items() if k not in {"snapshot", "expected"}}
    ):
        raise ValueError("Incompatible HW3 run metadata")

    private = root / "data/modeling" / version
    hashes = json.loads((private / "sha256.json").read_bytes())
    if _identity({"config": config_hash, "files": hashes}) != version:
        raise ValueError("Private manifest does not match the HW3 run ID")
    if hashes["oof.parquet"] != report["oof_sha256"]:
        raise ValueError("OOF hash differs from the HW3 report")

    # Read only fixed paths and pass the same verified bytes to both parsers.
    def verified_bytes(path: str) -> bytes:
        data = (private / path).read_bytes()
        if hashlib.sha256(data).hexdigest() != hashes[path]:
            raise ValueError(f"SHA-256 mismatch for {path}")
        return data

    models = {h: verified_bytes(path) for h, path in _model_paths(month).items()}
    oof = None
    if read_oof:
        oof = pd.read_parquet(
            BytesIO(verified_bytes("oof.parquet")), columns=[*KEYS, "lightgbm"]
        )
    return version, verified_market(root, config["snapshot"]), models, oof


def _sessions(panel, month: str) -> dict[date, Session]:
    rows = panel.rows
    rows = rows.loc[rows.index.get_level_values("date").to_period("M") == month]
    if rows.empty:
        raise ValueError(f"No inputs for {month}")
    sessions = {}
    for day, frame in rows.groupby(level="date"):
        secids = tuple(frame.index.get_level_values("secid"))
        previous = frame["feature_session"]
        available = frame["assumed_feature_available_at"]
        deadline = moscow_boundary(day) + pd.Timedelta(hours=8, minutes=30)
        if (
            not 1 <= len(secids) <= 40
            or len(set(secids)) != len(secids)
            or not previous.eq(previous.iloc[0]).all()
            or not previous.lt(day).all()
            or not available.eq(available.iloc[0]).all()
            or not available.le(deadline).all()
        ):
            raise ValueError(f"Inconsistent or unavailable inputs for {day.date()}")
        features = np.ascontiguousarray(frame[list(FEATURES)].to_numpy(dtype=float))
        features.setflags(write=False)
        sessions[day.date()] = Session(
            previous.iloc[0].date(), available.iloc[0].to_pydatetime(), secids, features
        )
    return sessions


def _verify_month(scorer: Scorer, oof: pd.DataFrame) -> None:
    """Compare every selected key, including rows without a realized target."""
    rows = oof.loc[oof["date"].dt.to_period("M") == scorer.month]
    expected = rows.set_index(KEYS, verify_integrity=True)["lightgbm"].sort_index()
    actual = pd.Series(
        {
            (h, pd.Timestamp(day), secid): score
            for h in HORIZONS
            for day, session in scorer.sessions.items()
            for secid, score in zip(session.secids, scorer.predict(day, h), strict=True)
        }
    ).sort_index()
    if not actual.index.equals(expected.index):
        raise ValueError("Prediction keys differ from HW3 OOF")
    delta = np.abs(actual.to_numpy() - expected.to_numpy(dtype=float))
    if not np.isfinite(delta).all() or delta.max() > 1e-12:
        raise ValueError("Prediction scores differ from HW3 OOF")
    logging.getLogger(__name__).info(
        "Verified mode=%s run_id=%s month=%s keys=%d max_abs_error=%.17g",
        scorer.mode,
        scorer.run_id,
        scorer.month,
        len(actual),
        delta.max(),
    )


def _prepare(
    root: Path, mode: str, month: str | None, *, check_release: bool
) -> Scorer:
    raw = (root / "configs/model.json").read_bytes()
    config = json.loads(raw)
    if config["horizons"] != list(HORIZONS):
        raise ValueError("Unexpected HW3 horizons")
    first, last = config["outer_first_month"], config["outer_last_month"]
    if month is None:
        month = last
    if (
        not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", month)
        or not first <= month <= last
    ):
        raise ValueError(f"Expected month YYYY-MM within {first} to {last}")
    selection = {key: config[key] for key in ("cohort_date", "universe_size")}
    if mode == "demo":
        if month != last:
            raise ValueError(f"Demo only supports {last}")
        version, market, files, oof = _demo(config, selection, month)
    elif mode == "historical":
        version, market, files, oof = _historical(
            root, config, raw, month, read_oof=check_release
        )
    else:
        raise ValueError("Mode must be demo or historical")

    models = {h: lgb.Booster(model_str=data.decode()) for h, data in files.items()}
    if any(model.feature_name() != list(FEATURES) for model in models.values()):
        raise ValueError("Booster feature order differs from HW3")
    panel = build_panel(*market, horizons=(), **selection)
    scorer = Scorer(
        mode=mode,
        run_id=version,
        month=month,
        calendar=tuple(panel.calendar.date),
        sessions=MappingProxyType(_sessions(panel, month)),
        models=MappingProxyType(models),
    )
    if check_release:
        _verify_month(scorer, oof)
    return scorer


def prepare(root: Path, mode: str, month: str | None = None) -> Scorer:
    """Load checked model bytes and rebuild archive features without reading OOF."""
    return _prepare(root, mode, month, check_release=False)


def verify_release(root: Path, mode: str, month: str | None = None) -> Scorer:
    """Additionally verify the selected month against both horizons of the OOF."""
    return _prepare(root, mode, month, check_release=True)
