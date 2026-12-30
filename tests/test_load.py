"""Offline checks for the load client. CI runs the real startup smoke separately."""

import asyncio
import math
from collections import Counter
from copy import deepcopy
from datetime import date, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call
from uuid import UUID

import httpx
import pytest

from moex_portfolio import inference
from scripts import load_test as load


@pytest.fixture
def scorer():
    friday, saturday, monday = (date(2024, 12, d) for d in (27, 28, 30))

    def session(day):
        return SimpleNamespace(
            feature_session=day,
            assumed_feature_available_at=datetime.fromisoformat(
                f"2024-12-{day.day + 1}T08:00:00+03:00"
            ),
            secids=("CC", "BB", "AA"),
        )

    return SimpleNamespace(
        mode="historical",
        month="2024-12",
        run_id="abc",
        sessions={saturday: session(friday), monday: session(saturday)},
        calendar=(friday, saturday, monday),
        predict=lambda day, h: [0, 2, 2] if h == 5 else [1, 1, 1],
    )


def test_uses_actual_calendar_for_all_sessions_and_horizons(scorer):
    expected = load.expected_bodies(scorer)
    assert set(expected) == {(f"2024-12-{day}", h) for day in (28, 30) for h in (5, 20)}
    assert expected["2024-12-28", 5]["feature_session"] == "2024-12-27"
    body = expected["2024-12-30", 5]
    assert body["feature_session"] == "2024-12-28"
    assert body["assumed_feature_available_at"] == "2024-12-29T08:00:00+03:00"
    assert body["items"] == [
        {"secid": "AA", "score": 2},
        {"secid": "BB", "score": 2},
        {"secid": "CC", "score": 0},
    ]
    stats = load.diagnostics(expected)
    assert stats[5]["scores"] == 6 and stats[5]["sessions"] == 2
    assert stats[5]["distinct_scores_range"] == [2, 2]
    assert stats[5]["mean_tied_fraction"] == 2 / 3
    assert stats[5]["constant_sessions"] == 0
    assert stats[20]["constant_sessions"] == 2
    assert stats[20]["tied_fraction_range"] == [1, 1]

    scorer.calendar = scorer.calendar[1:]
    with pytest.raises(ValueError, match="calendar"):
        load.expected_bodies(scorer)


@pytest.mark.parametrize(
    "error",
    [
        "session",
        "missing",
        "duplicate",
        "order",
        "nan",
        "drift",
        "bad_tie",
        "distinct_scores",
        "constant_score",
        "tied_fraction",
        "source",
        "model_month",
        "run_id",
        "extra",
        "boolean",
    ],
)
def test_reference_must_match_verified_release(scorer, error):
    expected = load.expected_bodies(scorer)["2024-12-30", 5]
    body = deepcopy(expected)
    rows = body["items"]
    rows[-1]["score"] = 1e-12
    load.check_reference(body, expected)
    if error == "session":
        body["feature_session"] = "2024-12-27"
    elif error == "missing":
        rows.pop()
    elif error == "duplicate":
        rows[-1]["secid"] = rows[0]["secid"]
    elif error == "order":
        rows.reverse()
    elif error == "nan":
        rows[0]["score"] = math.nan
    elif error == "drift":
        rows[-1]["score"] = 1.01e-12
    elif error == "bad_tie":
        rows[0]["score"] += 1e-13
    elif error == "boolean":
        rows[-1]["score"] = False
    else:
        body[error] = None
    with pytest.raises(ValueError, match="reference"):
        load.check_reference(body, expected)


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
            return [
                await load.request(client, ("2024-12-28", 5), b"valid")
                for _ in range(5)
            ]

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


@pytest.mark.parametrize("n", [1, 4, 7, 16])
def test_balanced_attempts_and_excluded_warmup(monkeypatch, n):
    seen = {}
    references = {(day, h): str((day, h)) for day in range(22) for h in (5, 20)}

    async def fake_request(client, key, reference):
        assert reference == str(key)
        calls = seen.setdefault(client, [])
        calls.append(key)
        return 99 if len(calls) <= 20 else 1

    monkeypatch.setattr(load, "request", fake_request)
    stats = asyncio.run(load.profile(n, references))
    assert len(seen) == n
    assert stats["attempts"] == stats["successes"] == 1200
    assert stats["p99_ms"] == 1
    assert stats["warmup"]["attempts"] == 20 * n
    assert stats["warmup"]["p50_ms"] == 99
    for calls in seen.values():
        assert len(calls) in (20 + 1200 // n, 21 + 1200 // n)
        assert all(a[1] != b[1] for a, b in zip(calls, calls[1:], strict=False))
    measured = [key for calls in seen.values() for key in calls[20:]]
    assert set(measured) == set(references)
    assert Counter(h for _, h in measured) == {5: 600, 20: 600}


def test_timed_step_drains_inflight_and_keeps_warmup_errors_separate(monkeypatch):
    clock = 0
    seen = Counter()

    async def fake_request(client, key, reference):
        nonlocal clock
        clock += 1
        seen[client] += 1
        await asyncio.sleep(0)
        return "timeout" if seen[client] == 1 else 1

    monkeypatch.setattr(load, "request", fake_request)
    monkeypatch.setattr(load, "time", SimpleNamespace(perf_counter=lambda: clock))
    step = asyncio.run(load.profile(4, {("2024-12-28", 5): "ref"}, duration=30))
    assert len(seen) == 4
    assert step["warmup"]["errors"]["timeout"] == 4
    assert step["duration_s"] == 30
    assert step["successes"] == step["attempts"] == 30
    assert sum(seen.values()) == 80 + 30


@pytest.mark.parametrize(
    "reason,limit", [("p95", 64), ("errors", 32), ("client_limit", 256)]
)
def test_stress_stops_independently_of_acceptance(monkeypatch, reason, limit):
    async def profile(n, references, *, duration=None):
        if duration is not None:
            assert duration >= 30
        return {
            "clients": n,
            "error_rate": int(reason == "errors" and n == limit),
            "warmup": {"error_rate": 0},
            "p95_ms": 100.01 if reason == "p95" and n == limit else 100,
        }

    monkeypatch.setattr(load, "profile", profile)
    results = asyncio.run(load.benchmark({}, stress=True))
    assert [p["clients"] for p in results["profiles"]] == [1, 4, 16] * 3
    assert [p["clients"] for p in results["stress"]] == [
        n for n in (16, 32, 64, 128, 256) if n <= limit
    ]
    assert results["stress"][-1]["stop_reason"] == reason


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


def test_deadline_caps_timeout_and_rejects_late_response(monkeypatch):
    clock = iter([0, 179, 181])
    monkeypatch.setattr(load, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    client, server = MagicMock(), MagicMock()
    server.poll.return_value = None
    with pytest.raises(RuntimeError, match="within"):
        load.wait_ready(client, server, "id")
    client.get.assert_called_once_with("/health", timeout=1)


@pytest.mark.parametrize(
    "listener", ["missing", "foreign", "exited", "wrong_run", "valid", "smoke"]
)
def test_only_measure_the_child_we_started(monkeypatch, scorer, listener):
    sock, spawn, http = MagicMock(), MagicMock(), MagicMock()
    sock.socket.return_value.__enter__.return_value.connect_ex.return_value = 1
    server = spawn.return_value.__enter__.return_value
    server.poll.side_effect = [None, 0 if listener == "exited" else None]
    client = http.return_value.__enter__.return_value
    benchmark = AsyncMock(return_value={"profiles": [], "stress": []})
    verified = MagicMock(return_value=scorer)
    monkeypatch.setattr(inference, "verify_release", verified)
    monkeypatch.setattr(load, "socket", sock)
    monkeypatch.setattr(load.subprocess, "Popen", spawn)
    monkeypatch.setattr(load.httpx, "Client", http)
    monkeypatch.setattr(load, "environment", lambda: {"affinity": None})
    monkeypatch.setattr(load, "psutil", MagicMock())
    monkeypatch.setattr(load, "peak_rss", lambda process: (123, "VmHWM"))
    monkeypatch.setattr(load, "benchmark", benchmark)

    def health(path, timeout):
        assert path == "/health" and 0 < timeout <= load.TIMEOUT
        launch_id = spawn.call_args.kwargs["env"]["MOEX_LOAD_RUN"]
        assert UUID(hex=launch_id).version == 4
        headers = {}
        if listener != "missing":
            headers["X-MOEX-Run"] = "other" if listener == "foreign" else launch_id
        return httpx.Response(
            200,
            request=httpx.Request("GET", load.URL + path),
            headers=headers,
            json={
                "status": "ready",
                "mode": "historical",
                "month": "2024-12",
                "horizons": [5, 20],
                "run_id": "other" if listener == "wrong_run" else "abc",
            },
        )

    expected = load.expected_bodies(scorer)
    calls = []

    def reply(path, json):
        key = json["date"], json["horizon"]
        calls.append(key)
        return httpx.Response(
            200, request=httpx.Request("POST", load.URL + path), json=expected[key]
        )

    client.get.side_effect = health
    client.post.side_effect = reply
    if listener in ("smoke", "valid"):
        report = load.run("historical", smoke=listener == "smoke")
        assert report["morning_s"] >= report["startup_s"]
        assert report["server_peak_rss_bytes"] == 123
        assert calls[:2] == [("2024-12-30", 5), ("2024-12-30", 20)]
    else:
        message = {"exited": "exited", "wrong_run": "run ID"}.get(listener, "listener")
        with pytest.raises(RuntimeError, match=message):
            load.run("historical")
    verified.assert_called_once_with(load.ROOT, "historical", None)
    server.terminate.assert_called_once()
    if listener in ("exited", "valid"):
        benchmark.assert_awaited_once()
        assert len(calls) == len(expected) and set(calls) == set(expected)
    else:
        assert len(calls) == (2 if listener == "smoke" else 0)
        benchmark.assert_not_awaited()


def test_affinity_isolated_at_launch_and_restored_on_failure(monkeypatch):
    masks = {0: [3, 7]}
    server, spawn = MagicMock(), MagicMock()
    server.pid = 989
    spawn.return_value.__enter__.return_value = server

    def set_mask(pid, cpus):
        masks[pid] = sorted(cpus)

    def popen(*args, **kwargs):
        masks[server.pid] = masks[0]
        return spawn(*args, **kwargs)

    fake_os = SimpleNamespace(
        sched_getaffinity=masks.get, sched_setaffinity=set_mask, environ={}
    )
    monkeypatch.setattr(load, "os", fake_os)
    monkeypatch.setattr(load.subprocess, "Popen", popen)
    report = {
        "environment": {"affinity": [3, 7]},
        "workload": {"mode": "demo", "month": "2024-12"},
    }
    with pytest.raises(ValueError, match="abort"), load.server_process(report, "abc"):
        assert report["environment"]["server_affinity"] == [7]
        assert report["environment"]["client_affinity"] == [3]
        raise ValueError("abort")
    assert masks[0] == [3, 7]
    server.terminate.assert_called_once()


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


@pytest.mark.parametrize("locked", ["throughput.png", "load.json"])
@pytest.mark.parametrize("existing", [True, False])
def test_report_rolls_back_replacements_on_permission_error(
    monkeypatch, tmp_path, locked, existing
):
    names = ["latency.png", "throughput.png", "load.json"]
    previous = {name: name.encode() for name in names} if existing else {}
    for name, data in previous.items():
        (tmp_path / name).write_bytes(data)

    replace = load.Path.replace

    def fail_on_locked_file(source, target):
        if target == tmp_path / locked:
            for name in names[: names.index(locked)]:
                assert (tmp_path / name).read_bytes() == b"new"
            raise PermissionError("locked")
        return replace(source, target)

    monkeypatch.setattr(load, "plot", lambda _, path, *args: path.write_bytes(b"new"))
    monkeypatch.setattr(load.Path, "replace", fail_on_locked_file)
    with pytest.raises(PermissionError, match="locked"):
        load.save_report({"profiles": []}, tmp_path)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == previous


def test_smoke_never_writes_reports(monkeypatch):
    run = MagicMock(return_value={"run_id": "demo-abc"})
    save = MagicMock()
    monkeypatch.setattr(load, "run", run)
    monkeypatch.setattr(load, "save_report", save)
    monkeypatch.setattr(load.sys, "argv", ["load_test.py", "--smoke"])
    load.main()
    run.assert_called_once_with(mode="demo", month=None, stress=False, smoke=True)
    save.assert_not_called()


@pytest.mark.parametrize("failure", [None, "acceptance", "warmup", "wrong_body"])
def test_cli_keeps_measurements_and_distinguishes_stress_limit(monkeypatch, failure):
    good = load.summarize([1] * 1200, 2)
    bad = load.summarize(["wrong_body"], 1)
    profile = {
        **good,
        "clients": 4,
        "meets_target": failure != "acceptance",
        "warmup": bad if failure == "warmup" else good,
    }
    stress = {
        **(bad if failure == "wrong_body" else load.summarize([101], 1)),
        "clients": 64,
        "warmup": good,
    }
    report = {"profiles": [profile], "stress": [stress]}
    save = MagicMock()
    monkeypatch.setattr(load, "run", MagicMock(return_value=report))
    monkeypatch.setattr(load, "save_report", save)
    monkeypatch.setattr(
        load.sys, "argv", ["load_test.py", "--mode", "historical", "--stress"]
    )
    if failure:
        with pytest.raises(SystemExit):
            load.main()
    else:
        load.main()
    save.assert_called_once_with(report, load.ROOT / "reports/inference/historical")


def test_peak_memory_uses_native_high_water_mark(monkeypatch):
    process = MagicMock(pid=42)
    process.memory_info.return_value.peak_wset = 321
    monkeypatch.setattr(load, "sys", SimpleNamespace(platform="win32"))
    assert load.peak_rss(process) == (321, "PeakWorkingSetSize")
    path = MagicMock()
    path.return_value.read_text.return_value = "VmHWM: 500 kB\nVmRSS: 80 kB"
    monkeypatch.setattr(load, "Path", path)
    monkeypatch.setattr(load, "sys", SimpleNamespace(platform="linux"))
    assert load.peak_rss(process) == (512000, "VmHWM")
    path.assert_called_once_with("/proc/42/status")
