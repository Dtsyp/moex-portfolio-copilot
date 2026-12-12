"""Loopback HTTP interface to a verified, read-only decision month."""

import logging
import os
from datetime import date as Date
from datetime import datetime
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictInt,
    field_validator,
)
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

from moex_portfolio.inference import HORIZONS, MONTH, Scorer

MAX_BODY_BYTES = 1024


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: str = Field(
        pattern=rf"^{MONTH}-(0[1-9]|[12][0-9]|3[01])$", examples=["2024-12-30"]
    )
    horizon: StrictInt = Field(json_schema_extra={"enum": list(HORIZONS)})

    @field_validator("horizon")
    @classmethod
    def supported_horizon(cls, value: int) -> int:
        if value not in HORIZONS:
            raise ValueError("Unsupported horizon")
        return value


class Version(BaseModel):
    mode: Literal["demo", "historical"]
    run_id: str


class Health(Version):
    status: Literal["ready"] = "ready"
    month: str = MONTH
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
    items: list[Item] = Field(min_length=1, max_length=40)


class BodyLimit:
    """Bound the body before FastAPI decodes JSON, including chunked requests."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        length = Headers(scope=scope).get("content-length", "0")
        if not length.isdecimal() or len(length) > 10 or int(length) > MAX_BODY_BYTES:
            response = JSONResponse({"detail": "Payload too large"}, status_code=413)
            return await response(scope, receive, send)

        remaining = MAX_BODY_BYTES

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
        return JSONResponse(
            {
                "detail": "Expected a December 2024 date (YYYY-MM-DD) and integer horizon 5 or 20"
            },
            status_code=422,
        )

    @app.get("/health")
    def health(response: Response) -> Health:
        if load_run:
            response.headers["X-MOEX-Run"] = load_run
        return Health(**version)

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
        day = Date.fromisoformat(query.date)
        session = scorer.sessions.get(day)
        if session is None:
            raise HTTPException(404, "Session not found")
        try:
            values = scorer.predict(day, query.horizon)
            items = [
                Item(secid=name, score=value)
                for name, value in zip(session.secids, values, strict=True)
            ]
            return Scores(
                **version,
                date=day,
                horizon=query.horizon,
                feature_session=session.feature_session,
                assumed_feature_available_at=session.assumed_feature_available_at,
                items=sorted(items, key=lambda row: (-row.score, row.secid)),
            )
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "Prediction failed category=%s run_id=%s",
                type(exc).__name__,
                scorer.run_id,
            )
            raise HTTPException(503, "Prediction unavailable") from None

    return app
