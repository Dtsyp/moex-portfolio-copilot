"""Loopback HTTP interface for archived and caller-supplied HW3 features."""

import logging
import os
import re
from bisect import bisect_left
from datetime import date as Date
from datetime import datetime, time, timedelta
from typing import Annotated, Literal
from zoneinfo import ZoneInfo

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import (
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictFloat,
    StrictInt,
    field_validator,
    model_validator,
)
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

from moex_portfolio.inference import HORIZONS, Scorer, Session
from moex_portfolio.model_data import CONTINUOUS, FEATURES, MOMENTUM, TZ, VOLATILITY
from moex_portfolio.score_groups import ScoreGroups

MAX_BODY_BYTES = 1024
FEATURE_BYTES = 64 * 1024
FEATURE_PATH = "/v1/scores/features"
MSK = ZoneInfo(TZ)


def _parse_date(value: object) -> Date:
    if not isinstance(value, str) or not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value
    ):
        raise ValueError("Expected YYYY-MM-DD")
    return Date.fromisoformat(value)


RequestDate = Annotated[Date, BeforeValidator(_parse_date)]


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: RequestDate
    horizon: StrictInt = Field(json_schema_extra={"enum": list(HORIZONS)})

    @field_validator("horizon")
    @classmethod
    def supported_horizon(cls, value: int) -> int:
        if value not in HORIZONS:
            raise ValueError("Unsupported horizon")
        return value


MomentumValue = Annotated[StrictFloat, Field(gt=-1)]
VolatilityValue = Annotated[StrictFloat, Field(ge=0)]


class FeatureItem(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    secid: str = Field(pattern=r"^\S+$")
    momentum_5: MomentumValue | None
    momentum_20: MomentumValue | None
    momentum_60: MomentumValue | None
    momentum_252: MomentumValue | None
    volatility_20: VolatilityValue | None
    volatility_60: VolatilityValue | None
    log_turnover_60: StrictFloat

    @model_validator(mode="after")
    def check_windows(self):
        # build_panel requires every return in the trailing window to be present.
        shorter_missing = False
        for window in MOMENTUM:
            missing = getattr(self, f"momentum_{window}") is None
            if shorter_missing and not missing:
                raise ValueError("Longer window requires a complete shorter window")
            if window in VOLATILITY:
                volatility_missing = getattr(self, f"volatility_{window}") is None
                if missing != volatility_missing:
                    raise ValueError("Inconsistent momentum and volatility windows")
            shorter_missing = missing
        return self

    def vector(self) -> list[float | None]:
        values = {name: getattr(self, name) for name in CONTINUOUS}
        values.update(
            {f"{name}_missing": int(values[name] is None) for name in CONTINUOUS}
        )
        return [values[name] for name in FEATURES]


class FeatureRequest(ScoreRequest):
    feature_session: RequestDate
    assumed_feature_available_at: AwareDatetime
    items: list[FeatureItem] = Field(min_length=1, max_length=40)

    @field_validator("assumed_feature_available_at", mode="before")
    @classmethod
    def timestamp(cls, value):
        # Reject epoch numbers and excess precision instead of truncating at the cutoff.
        if not isinstance(value, str) or not re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}"
            r"(:[0-9]{2}(\.[0-9]{1,6})?)?(Z|[+-][0-9]{2}:[0-9]{2})",
            value,
        ):
            raise ValueError("Expected timestamp with explicit offset")
        return value

    def session(self, scorer: Scorer) -> Session:
        names = tuple(item.secid for item in self.items)
        if len(set(names)) != len(names):
            raise ValueError("Duplicate secid")
        day, previous = self.date, self.feature_session
        if day.isoformat()[:7] < scorer.month or previous >= day:
            raise ValueError("Invalid decision or feature date")
        # Never skip an observed MCFTR session, even with an older model pair.
        calendar = scorer.calendar
        if day <= calendar[-1]:
            pos = bisect_left(calendar, day)
            if not pos or calendar[pos] != day or calendar[pos - 1] != previous:
                raise ValueError("Inconsistent sessions")
        elif previous < calendar[-1]:
            raise ValueError("Skipped a known session")
        start = datetime.combine(previous + timedelta(days=1), time(8), MSK)
        deadline = datetime.combine(day, time(8, 30), MSK)
        available = self.assumed_feature_available_at.astimezone(MSK)
        if not start <= available <= deadline:
            raise ValueError("Unavailable features")
        features = np.array([item.vector() for item in self.items], dtype=float)
        return Session(previous, available, names, features)


class Version(BaseModel):
    mode: Literal["demo", "historical"]
    run_id: str


class Health(Version):
    status: Literal["ready"] = "ready"
    month: str
    horizons: tuple[int, ...] = HORIZONS


class Item(BaseModel):
    secid: str
    score: FiniteFloat = Field(
        description="Relative price ranking score, not a return."
    )


class Scores(Version):
    date: Date
    horizon: int
    feature_session: Date
    assumed_feature_available_at: datetime
    model_month: str
    source: Literal["archive", "features"]
    distinct_scores: int
    tied_fraction: float
    constant_score: bool
    items: list[Item] = Field(min_length=1, max_length=40)


class BodyLimit:
    """Bound the body before FastAPI decodes JSON, including chunked requests."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        limit = FEATURE_BYTES if scope["path"] == FEATURE_PATH else MAX_BODY_BYTES
        length = Headers(scope=scope).get("content-length", "0")
        if not length.isdecimal() or len(length) > 10 or int(length) > limit:
            response = JSONResponse({"detail": "Payload too large"}, status_code=413)
            return await response(scope, receive, send)

        remaining = limit

        async def limited_receive():
            nonlocal remaining
            message = await receive()
            remaining -= len(message.get("body", b""))
            if remaining < 0:
                raise HTTPException(413, "Payload too large")
            return message

        await self.app(scope, limited_receive, send)


def create_app(scorer: Scorer) -> FastAPI:
    app = FastAPI(title="MOEX Portfolio Copilot · HW3 LightGBM")
    app.add_middleware(BodyLimit)
    version = {"mode": scorer.mode, "run_id": scorer.run_id}
    load_run = os.environ.get("MOEX_LOAD_RUN")

    @app.exception_handler(RequestValidationError)
    @app.exception_handler(400)
    async def invalid_request(request: Request, exc: Exception):
        return JSONResponse({"detail": "Invalid scoring request"}, status_code=422)

    @app.get("/health")
    def health(response: Response) -> Health:
        if load_run:
            response.headers["X-MOEX-Run"] = load_run
        return Health(**version, month=scorer.month)

    def rank(
        query: ScoreRequest, session: Session, source: Literal["archive", "features"]
    ) -> Scores:
        try:
            if source == "archive":
                values = scorer.predict(query.date, query.horizon)
            else:
                values = scorer.predict_features(session, query.horizon)
            items = [
                Item(secid=name, score=value)
                for name, value in zip(session.secids, values, strict=True)
            ]
            groups = ScoreGroups(item.score for item in items)
            return Scores(
                **version,
                date=query.date,
                horizon=query.horizon,
                feature_session=session.feature_session,
                assumed_feature_available_at=session.assumed_feature_available_at,
                model_month=scorer.month,
                source=source,
                distinct_scores=groups.distinct_scores,
                tied_fraction=groups.tied_fraction,
                constant_score=groups.constant_score,
                items=sorted(items, key=lambda row: (-row.score, row.secid)),
            )
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "Prediction failed category=%s run_id=%s",
                type(exc).__name__,
                scorer.run_id,
            )
            raise HTTPException(503, "Prediction unavailable") from None

    @app.post(
        "/v1/scores",
        responses={
            404: {"description": "Session absent from this calendar"},
            413: {"description": f"Body exceeds {MAX_BODY_BYTES} bytes"},
            422: {"description": "Invalid date, horizon or JSON body"},
            503: {"description": "Prediction failed"},
        },
    )
    def scores(query: ScoreRequest) -> Scores:
        """Rank the selected securities using the preceding session's features."""
        if query.date.isoformat()[:7] != scorer.month:
            raise HTTPException(422, "Date outside model month")
        session = scorer.sessions.get(query.date)
        if session is None:
            raise HTTPException(404, "Session not found")
        return rank(query, session, "archive")

    @app.post(
        FEATURE_PATH,
        responses={
            413: {"description": f"Body exceeds {FEATURE_BYTES} bytes"},
            422: {"description": "Invalid features, dates, horizon or JSON body"},
            503: {"description": "Prediction failed"},
        },
    )
    def scores_from_features(query: FeatureRequest) -> Scores:
        """Rank a trusted provider's point-in-time slice with the loaded model pair."""
        try:
            session = query.session(scorer)
        except (ValueError, OverflowError):
            raise HTTPException(422, "Invalid feature slice") from None
        return rank(query, session, "features")

    return app
