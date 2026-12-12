"""Offline checks for the load client. No timing thresholds or live server in CI."""

import asyncio
import math
from collections import Counter
from unittest.mock import AsyncMock, MagicMock, call
from uuid import UUID

import httpx
import pytest

from scripts import load_test as load


@pytest.mark.parametrize("error", ["session", "missing", "duplicate", "order", "nan"])
def test_reference_must_match_contract(error):
    rows = [{"secid": str(i), "score": -i} for i in range(40)]
    body = {
        "mode": "demo",
        "run_id": "demo-abc",
        "date": "2024-12-30",
        "horizon": 5,
        "feature_session": "2024-12-27",
        "assumed_feature_available_at": "2024-12-28T08:00:00+03:00",
        "items": rows,
    }
    load.check_reference(body, "demo-abc", 5)
    if error == "session":
        body["feature_session"] = body["date"]
    elif error == "missing":
        rows.pop()
    elif error == "duplicate":
        rows[-1]["secid"] = rows[0]["secid"]
    elif error == "order":
        rows.reverse()
    else:
        rows[0]["score"] = math.nan
    with pytest.raises(ValueError):
        load.check_reference(body, "demo-abc", 5)


def test_mixed_failures_count_against_goodput_not_percentiles():
    sequence = iter(
        [
            httpx.ReadTimeout("timeout"),
            httpx.ConnectError("refused"),
            httpx.Response(503),
            httpx.Response(200, content=b"wrong"),
            httpx.Response(200, content=b"valid"),
        ]
    )

    def respond(request):
        result = next(sequence)
        if isinstance(result, Exception):
            raise result
        return result

    async def attempts():
        async with httpx.AsyncClient(
            base_url=load.URL, transport=httpx.MockTransport(respond)
        ) as client:
            return [await load.request(client, 5, b"valid") for _ in range(5)]

    measured = asyncio.run(attempts())
    assert measured[:4] == ["timeout", "transport", "non_200", "wrong_body"]
    assert measured[-1] > 0
    stats = load.summarize([*measured[:4], 1, 11], elapsed=4)
    assert stats["attempts"] == 6 and stats["successes"] == 2
    assert stats["error_rate"] == pytest.approx(4 / 6)
    assert stats["errors"] == {
        "timeout": 1,
        "transport": 1,
        "non_200": 1,
        "wrong_body": 1,
    }
    assert stats["goodput_rps"] == 0.5
    assert stats["p50_ms"] == 6
    assert stats["p95_ms"] == 10.5
    assert stats["p99_ms"] == pytest.approx(10.9)


def test_zero_success_has_no_quantiles():
    stats = load.summarize(["timeout", "non_200"], 5)
    assert stats["error_rate"] == 1
    assert stats["successes"] == stats["goodput_rps"] == 0
    assert stats["p50_ms"] is stats["p95_ms"] is stats["p99_ms"] is None


@pytest.mark.parametrize("n", [1, 4, 16])
def test_balanced_attempts_and_excluded_warmup(monkeypatch, n):
    seen = {}

    async def fake_request(client, horizon, reference):
        assert reference == str(horizon)
        calls = seen.setdefault(client, [])
        calls.append(horizon)
        return 99 if len(calls) <= 20 else 1

    monkeypatch.setattr(load, "request", fake_request)
    stats = asyncio.run(load.profile(n, {5: "5", 20: "20"}))
    assert len(seen) == n
    assert stats["attempts"] == stats["successes"] == 1200
    assert stats["p99_ms"] == 1
    for calls in seen.values():
        assert len(calls) == 20 + 1200 // n
        assert all(a != b for a, b in zip(calls, calls[1:], strict=False))
    assert Counter(h for calls in seen.values() for h in calls[20:]) == {
        5: 600,
        20: 600,
    }


def test_occupied_port_aborts_before_startup(monkeypatch):
    class BusySocket:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def connect_ex(self, address):
            assert address == ("127.0.0.1", 8000)
            return 0

    monkeypatch.setattr(load.socket, "socket", BusySocket)
    monkeypatch.setattr(
        load.subprocess, "Popen", lambda *a, **k: pytest.fail("spawned")
    )
    with pytest.raises(RuntimeError, match="occupied"):
        load.run("demo")


@pytest.mark.parametrize("listener", ["missing", "foreign", "exited"])
def test_only_measure_the_child_we_started(monkeypatch, listener):
    sock, spawn, http = MagicMock(), MagicMock(), MagicMock()
    sock.socket.return_value.__enter__.return_value.connect_ex.return_value = 1
    server = spawn.return_value.__enter__.return_value
    server.poll.side_effect = [None, 0]
    client = http.return_value.__enter__.return_value
    benchmark = AsyncMock(return_value=[])
    monkeypatch.setattr(load, "socket", sock)
    monkeypatch.setattr(load.subprocess, "Popen", spawn)
    monkeypatch.setattr(load.httpx, "Client", http)
    monkeypatch.setattr(load, "metadata", lambda mode: {})
    monkeypatch.setattr(load, "psutil", MagicMock())
    monkeypatch.setattr(load, "check_reference", MagicMock())
    monkeypatch.setattr(load, "benchmark", benchmark)

    def health(path):
        assert path == "/health"
        launch_id = spawn.call_args.kwargs["env"]["MOEX_LOAD_RUN"]
        assert UUID(hex=launch_id).version == 4
        headers = {}
        if listener != "missing":
            headers["X-MOEX-Run"] = launch_id if listener == "exited" else "other"
        return httpx.Response(
            200,
            request=httpx.Request("GET", load.URL + path),
            headers=headers,
            json={
                "status": "ready",
                "mode": "demo",
                "month": "2024-12",
                "horizons": [5, 20],
                "run_id": "demo-abc",
            },
        )

    client.get.side_effect = health
    with pytest.raises(
        RuntimeError, match="exited" if listener == "exited" else "listener"
    ):
        load.run("demo")
    server.terminate.assert_called_once()
    if listener == "exited":
        benchmark.assert_awaited_once()
    else:
        client.post.assert_not_called()
        benchmark.assert_not_awaited()


def test_target_checks_each_threshold_including_equality():
    stats = load.summarize([100] * 1200, 60)
    assert load.meets_target(stats)
    assert not load.meets_target({**stats, "p95_ms": 100.1})
    assert not load.meets_target({**stats, "goodput_rps": 19.9})
    assert not load.meets_target(load.summarize([10] * 1199 + ["wrong_body"], 2))
    assert not load.meets_target(load.summarize(["timeout"] * 1200, 100))


def test_unresponsive_server_is_killed_and_reaped():
    server = MagicMock()
    server.wait.side_effect = [load.subprocess.TimeoutExpired("serve", 5), -9]
    load.stop_server(server)
    assert server.method_calls == [
        call.terminate(),
        call.wait(timeout=5),
        call.kill(),
        call.wait(),
    ]


def test_failed_second_plot_preserves_previous_report(monkeypatch, tmp_path):
    previous = {"load.json": b"{}", "latency.png": b"latency", "throughput.png": b"rps"}
    for name, data in previous.items():
        (tmp_path / name).write_bytes(data)

    def broken_plot(profiles, path, metrics, ylabel):
        path.write_bytes(b"new")
        if path.name == "throughput.png":
            raise RuntimeError("rendering failed")

    monkeypatch.setattr(load, "plot", broken_plot)
    with pytest.raises(RuntimeError, match="rendering failed"):
        load.save_report({"profiles": []}, tmp_path)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == previous
