"""Measure a fresh demo or historical server over HTTP and save only aggregates."""

import argparse
import asyncio
import json
import math
import os
import platform
import socket
import subprocess
import sys
import time
from collections import Counter
from contextlib import AsyncExitStack, ExitStack, contextmanager
from datetime import UTC, datetime, timedelta
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path
from shutil import copy2
from statistics import median
from tempfile import TemporaryDirectory
from uuid import uuid4

import httpx
import numpy as np
import psutil
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ADDRESS = ("127.0.0.1", 8000)
URL = "http://127.0.0.1:8000"
ENDPOINT = "/v1/scores"
HORIZONS = (5, 20)
CLIENTS = (1, 4, 16)
TRIALS = 3
WARMUP = 20
ATTEMPTS = 1200
STRESS_CLIENTS = (16, 32, 64, 128, 256)
STRESS_SECONDS = 30
TIMEOUT = 2.0
READY_TIMEOUT = 180
ERRORS = ("timeout", "transport", "non_200", "wrong_body")
THREADS = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
TARGET = {"clients": 4, "max_p95_ms": 100, "min_goodput_rps": 20, "max_errors": 0}


def payload(key):
    day, horizon = key
    return {"date": day, "horizon": horizon}


def score_stats(items):
    counts = Counter(row["score"] for row in items)
    return {
        "distinct_scores": len(counts),
        "tied_fraction": sum(n for n in counts.values() if n > 1) / len(items),
        "constant_score": len(counts) == 1,
    }


def expected_bodies(scorer):
    """Use the OOF-verified local scorer, independently of the HTTP implementation."""
    expected = {}
    previous = {day: prev for prev, day in pairwise(scorer.calendar)}
    for day, session in sorted(scorer.sessions.items()):
        feature_day = session.feature_session
        available = f"{feature_day + timedelta(days=1)}T08:00:00+03:00"
        if (
            feature_day >= day
            or feature_day != previous.get(day)
            or session.assumed_feature_available_at.isoformat() != available
        ):
            raise ValueError(f"Inconsistent release calendar for {day}")
        for horizon in HORIZONS:
            key = (day.isoformat(), horizon)
            values = scorer.predict(day, horizon)
            items = [
                {"secid": name, "score": float(value)}
                for name, value in zip(session.secids, values, strict=True)
            ]
            items.sort(key=lambda row: (-row["score"], row["secid"]))
            expected[key] = {
                **payload(key),
                "mode": scorer.mode,
                "run_id": scorer.run_id,
                "model_month": scorer.month,
                "source": "archive",
                "feature_session": feature_day.isoformat(),
                "assumed_feature_available_at": available,
                **score_stats(items),
                "items": items,
            }
    return expected


def check_reference(body, expected):
    """Allow only absolute score roundoff. Keep the checked HTTP bytes for replay."""
    items = body.get("items") if isinstance(body, dict) else None
    if (
        not isinstance(items, list)
        or len(items) != len(expected["items"])
        or body.keys() != expected.keys()
        or any(
            type(body[key]) is not type(value) or body[key] != value
            for key, value in expected.items()
            if key != "items"
        )
        or not all(
            isinstance(row, dict)
            and set(row) == {"secid", "score"}
            and row["secid"] == target["secid"]
            and type(row["score"]) in (int, float)
            and math.isclose(row["score"], target["score"], rel_tol=0, abs_tol=1e-12)
            for row, target in zip(items, expected["items"], strict=True)
        )
        or score_stats(items) != score_stats(expected["items"])
        or items != sorted(items, key=lambda row: (-row["score"], row["secid"]))
    ):
        raise ValueError(
            f"Invalid HTTP reference for {expected['date']} h{expected['horizon']}"
        )


def diagnostics(expected):
    result = {}
    for h in HORIZONS:
        rows = [row for (_, horizon), row in expected.items() if horizon == h]
        distinct = [row["distinct_scores"] for row in rows]
        tied = [row["tied_fraction"] for row in rows]
        result[h] = {
            "sessions": len(rows),
            "scores": sum(len(row["items"]) for row in rows),
            "distinct_scores_range": [min(distinct), max(distinct)],
            "tied_fraction_range": [min(tied), max(tied)],
            "mean_tied_fraction": sum(tied) / len(rows),
            "constant_sessions": sum(row["constant_score"] for row in rows),
        }
    return result


def wait_ready(client, server, launch_id, mode="demo", month=None):
    if month is None:
        month = json.loads((ROOT / "configs/model.json").read_bytes())[
            "outer_last_month"
        ]
    deadline = time.perf_counter() + READY_TIMEOUT
    while (remaining := deadline - time.perf_counter()) > 0:
        if server.poll() is not None:
            raise RuntimeError("Server exited before readiness")
        try:
            response = client.get("/health", timeout=min(remaining, TIMEOUT))
        except (httpx.ConnectError, httpx.TimeoutException):
            time.sleep(max(0, min(0.05, deadline - time.perf_counter())))
            continue
        if time.perf_counter() >= deadline:
            break
        if response.headers.get("X-MOEX-Run") != launch_id:
            raise RuntimeError("The listener does not belong to this load test")
        health = response.raise_for_status().json()
        if not (
            health.get("status") == "ready"
            and health.get("mode") == mode
            and health.get("month") == month
            and health.get("horizons") == list(HORIZONS)
            and health.get("run_id")
        ):
            raise RuntimeError("Unexpected health response")
        return health["run_id"]
    raise RuntimeError(f"Server failed to start within {READY_TIMEOUT} seconds")


async def request(client, key, reference):
    """Return latency in ms for a valid reply, otherwise an error category."""
    data = payload(key)
    start = time.perf_counter()
    try:
        async with asyncio.timeout(TIMEOUT):
            response = await client.post(ENDPOINT, json=data)
            body = response.content
    except (TimeoutError, httpx.TimeoutException):
        return "timeout"
    except httpx.HTTPError:
        return "transport"
    elapsed = time.perf_counter() - start
    if elapsed > TIMEOUT:
        return "timeout"
    if response.status_code != 200:
        return "non_200"
    if body != reference:
        return "wrong_body"
    return elapsed * 1000


def summarize(results, elapsed):
    counts = Counter(value for value in results if isinstance(value, str))
    valid = [value for value in results if not isinstance(value, str)]
    quantiles = np.percentile(valid, [50, 95, 99]).tolist() if valid else [None] * 3
    return {
        "attempts": len(results),
        "duration_s": elapsed,
        "successes": len(valid),
        "errors": {kind: counts[kind] for kind in ERRORS},
        "error_rate": counts.total() / len(results) if results else None,
        "goodput_rps": len(valid) / elapsed,
        "p50_ms": quantiles[0],
        "p95_ms": quantiles[1],
        "p99_ms": quantiles[2],
    }


def meets_target(stats):
    return (
        stats["attempts"] - stats["successes"] <= TARGET["max_errors"]
        and stats["p95_ms"] is not None
        and stats["p95_ms"] <= TARGET["max_p95_ms"]
        and stats["goodput_rps"] >= TARGET["min_goodput_rps"]
    )


async def profile(n, references, *, duration=None):
    """Closed loop. Each client has its own connection and one in-flight request."""
    keys = sorted(references)
    base, extra = divmod(ATTEMPTS, n)

    async def worker(client, index, warmup, deadline):
        # Split all attempts including the remainder. Stagger adjacent horizons.
        count = WARMUP if warmup else base + (index < extra)
        offset = index * base + min(index, extra)
        offset = offset - offset % 2 + index % 2
        results = []
        while (
            len(results) < count if deadline is None else time.perf_counter() < deadline
        ):
            key = keys[(offset + len(results)) % len(keys)]
            results.append(await request(client, key, references[key]))
        return results

    async def batch(warmup):
        start = time.perf_counter()
        deadline = None if warmup or duration is None else start + duration
        groups = await asyncio.gather(
            *(worker(c, i, warmup, deadline) for i, c in enumerate(clients))
        )
        elapsed = time.perf_counter() - start
        return summarize([v for group in groups for v in group], elapsed)

    async with AsyncExitStack() as stack:
        clients = [
            await stack.enter_async_context(
                httpx.AsyncClient(base_url=URL, timeout=TIMEOUT, trust_env=False)
            )
            for _ in range(n)
        ]
        warm = await batch(warmup=True)
        stats = await batch(warmup=False)
    return {
        "clients": n,
        "warmup": warm,
        "meets_target": meets_target(stats) if n == TARGET["clients"] else None,
        **stats,
    }


async def benchmark(references, stress):
    profiles = [
        {"trial": trial, **await profile(n, references)}
        for trial in range(1, TRIALS + 1)
        for n in CLIENTS
    ]
    steps = []
    if stress:
        for n in STRESS_CLIENTS:
            step = await profile(n, references, duration=STRESS_SECONDS)
            steps.append(step)
            if step["error_rate"] or step["warmup"]["error_rate"]:
                step["stop_reason"] = "errors"
                break
            if step["p95_ms"] is None or step["p95_ms"] > TARGET["max_p95_ms"]:
                step["stop_reason"] = "p95"
                break
        else:
            steps[-1]["stop_reason"] = "client_limit"
    return {"profiles": profiles, "stress": steps}


def environment():
    def read(path):
        try:
            return Path(path).read_text().strip()
        except OSError:
            return None

    cpu = next(
        (
            line.partition(":")[2].strip()
            for line in (read("/proc/cpuinfo") or "").splitlines()
            if line.startswith("model name")
        ),
        platform.processor(),
    )
    return {
        "os": platform.platform(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "memory_bytes": psutil.virtual_memory().total,
        "cgroup_v2_cpu_max": read("/sys/fs/cgroup/cpu.max"),
        "cgroup_v2_memory_max": read("/sys/fs/cgroup/memory.max"),
        "cgroup_v1_cpu_quota_us": read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
        "cgroup_v1_cpu_period_us": read("/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in (
                "fastapi",
                "uvicorn",
                "lightgbm",
                "httpx",
                "numpy",
                "matplotlib",
            )
        },
    }


def metadata(scorer, expected, stress):
    command = f"--mode {scorer.mode} --month {scorer.month}"
    dates = sorted(scorer.sessions)
    sizes = [len(session.secids) for session in scorer.sessions.values()]
    return {
        "started_utc": datetime.now(UTC).isoformat(),
        "environment": environment(),
        "command": f"python scripts/load_test.py {command}"
        + (" --stress" if stress else ""),
        "target_per_trial": TARGET,
        "run_id": scorer.run_id,
        "diagnostics": diagnostics(expected),
        "server": {
            "command": f"python scripts/serve.py {command}",
            "threads": THREADS,
            "workers": 1,
            "predict_threads": 1,
        },
        "workload": {
            "url": URL + ENDPOINT,
            "mode": scorer.mode,
            "month": scorer.month,
            "sessions": len(dates),
            "first_date": dates[0].isoformat(),
            "morning_date": dates[-1].isoformat(),
            "morning_feature_session": scorer.sessions[
                dates[-1]
            ].feature_session.isoformat(),
            "items_range": [min(sizes), max(sizes)],
            "horizons": HORIZONS,
            "clients": CLIENTS,
            "trials": TRIALS,
            "attempts_per_profile": ATTEMPTS,
            "attempts_per_horizon": ATTEMPTS // 2,
            "stress_clients": STRESS_CLIENTS if stress else [],
            "stress_step_s": STRESS_SECONDS if stress else None,
            "warmup_per_client": WARMUP,
            "timeout_s": TIMEOUT,
            "retries": 0,
            "connections_per_client": 1,
            "client_event_loops": 1,
        },
    }


def stop_server(server):
    server.terminate()
    try:
        server.wait(timeout=5)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()


@contextmanager
def server_process(report, launch_id):
    env = report["environment"]
    cpus = env["affinity"]
    split = cpus and len(cpus) >= 2
    workload = report["workload"]
    command = [
        "scripts/serve.py",
        "--mode",
        workload["mode"],
        "--month",
        workload["month"],
    ]
    try:
        # The child inherits the mask at exec, before starting Python or BLAS.
        if split:
            os.sched_setaffinity(0, {cpus[1]})
        start = time.perf_counter()
        with subprocess.Popen(
            [sys.executable, *command],
            cwd=ROOT,
            env={**os.environ, **THREADS, "MOEX_LOAD_RUN": launch_id},
        ) as server:
            try:
                if split:
                    os.sched_setaffinity(0, {cpus[0]})
                env["client_affinity"] = (
                    sorted(os.sched_getaffinity(0)) if cpus else None
                )
                env["server_affinity"] = (
                    sorted(os.sched_getaffinity(server.pid)) if cpus else None
                )
                yield server, start
            finally:
                stop_server(server)
        report["server_lifetime_s"] = time.perf_counter() - start
    finally:
        if split:
            os.sched_setaffinity(0, cpus)


def peak_rss(process):
    """OS high water mark since process creation, including startup."""
    if sys.platform == "win32":
        return process.memory_info().peak_wset, "PeakWorkingSetSize"
    if sys.platform.startswith("linux"):
        for line in Path(f"/proc/{process.pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return 1024 * int(line.split()[1]), "VmHWM"
    return None, "unavailable"


def fetch(client, key, expected):
    response = client.post(ENDPOINT, json=payload(key)).raise_for_status()
    check_reference(response.json(), expected[key])
    return response.content


def run(mode, month=None, *, stress=False, smoke=False):
    from moex_portfolio.inference import verify_release

    # Refuse to benchmark an existing listener. Only stop our own child.
    with socket.socket() as sock:
        if sock.connect_ex(ADDRESS) == 0:
            raise RuntimeError(
                f"Port {ADDRESS[1]} is occupied. Stop the service first."
            )
    scorer = verify_release(ROOT, mode, month)
    expected = expected_bodies(scorer)
    report = metadata(scorer, expected, stress)
    launch_id = uuid4().hex
    with (
        httpx.Client(base_url=URL, trust_env=False, timeout=TIMEOUT) as client,
        server_process(report, launch_id) as (server, start),
    ):
        run_id = wait_ready(client, server, launch_id, mode, scorer.month)
        if run_id != scorer.run_id:
            raise RuntimeError("Server run ID differs from verified release")
        report["startup_s"] = time.perf_counter() - start
        process = psutil.Process(server.pid)
        report["server_rss_ready_bytes"] = process.memory_info().rss

        last = report["workload"]["morning_date"]
        references = {(last, h): fetch(client, (last, h), expected) for h in HORIZONS}
        report["morning_s"] = time.perf_counter() - start
        if not smoke:
            for key in expected:
                if key not in references:
                    references[key] = fetch(client, key, expected)
            report.update(asyncio.run(benchmark(references, stress)))

        if server.poll() is not None:
            raise RuntimeError("Server exited during the load test")
        report["server_rss_end_bytes"] = process.memory_info().rss
        report["server_peak_rss_bytes"], report["peak_rss_source"] = peak_rss(process)
        cpu = process.cpu_times()
        report["server_cpu_s"] = cpu.user + cpu.system
    return report


def plot(profiles, output, metrics, ylabel):
    fig = Figure(figsize=(8, 4.5), layout="constrained")
    ax = fig.subplots()
    width = 0.7 / len(metrics)
    colors = ("#00796B", "#29519D", "#A4510D")
    for j, (metric, label) in enumerate(metrics.items()):
        for i, n in enumerate(CLIENTS):
            values = [p[metric] for p in profiles if p["clients"] == n]
            if None in values:
                continue
            mid = median(values)
            ax.bar(
                i + (j - (len(metrics) - 1) / 2) * width,
                mid,
                width=width * 0.9,
                yerr=[[mid - min(values)], [max(values) - mid]],
                capsize=4,
                color=colors[j],
                label=label if i == 0 else None,
            )
    ax.set_xticks(range(len(CLIENTS)), CLIENTS)
    ax.set_xlabel("Одновременные клиенты")
    ax.set_ylabel(ylabel)
    ax.set_title("Медиана и диапазон трёх серий", loc="left")
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    if len(metrics) > 1:
        ax.legend(frameon=False, loc="upper left", ncols=len(metrics))
    fig.savefig(output, dpi=160)


def save_report(report, output):
    output.mkdir(exist_ok=True, parents=True)
    # Finish rendering before replacing any file from the previous measurement.
    with TemporaryDirectory(dir=output) as temp:
        staging = Path(temp)
        (staging / "load.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        profiles = report["profiles"]
        plot(
            profiles,
            staging / "latency.png",
            {"p50_ms": "p50", "p95_ms": "p95", "p99_ms": "p99"},
            "Время успешного ответа, мс",
        )
        plot(
            profiles,
            staging / "throughput.png",
            {"goodput_rps": "RPS"},
            "Верных ответов/с",
        )
        # A viewer can lock one destination on Windows. Undo earlier replacements.
        names = ("latency.png", "throughput.png", "load.json")
        backups = staging / "previous"
        backups.mkdir()
        for name in names:
            if (output / name).exists():
                copy2(output / name, backups / name)
        with ExitStack() as rollback:
            for name in names:
                destination = output / name
                (staging / name).replace(destination)
                backup = backups / name
                if backup.exists():
                    rollback.callback(backup.replace, destination)
                else:
                    rollback.callback(destination.unlink, missing_ok=True)
            rollback.pop_all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["demo", "historical"], default="demo")
    parser.add_argument("--month", metavar="YYYY-MM")
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--stress", action="store_true", help="Add timed saturation steps"
    )
    options.add_argument(
        "--smoke", action="store_true", help="Check startup and two scores only"
    )
    args = parser.parse_args()
    report = run(**vars(args))
    if args.smoke:
        print(f"Verified startup and both horizons for {report['run_id']}")
        return
    output = ROOT / "reports/inference"
    if args.mode == "historical":
        output /= "historical"
    save_report(report, output)
    print(f"Results: {output}")
    for row in report["profiles"] + report["stress"]:
        print(
            f"{row.get('trial', 'stress')} / {row['clients']:3} clients: "
            f"{row['successes']}/{row['attempts']} valid, "
            f"{row['goodput_rps']:.1f} valid/s, p95 (ms) = {row['p95_ms']}"
        )
    if any(p["meets_target"] is False for p in report["profiles"]):
        raise SystemExit("At least one trial failed the four-client target")
    if any(p["error_rate"] or p["warmup"]["error_rate"] for p in report["profiles"]):
        raise SystemExit("Errors in fixed profiles or their warm-ups")
    if any(
        p["errors"]["wrong_body"] or p["warmup"]["errors"]["wrong_body"]
        for p in report["stress"]
    ):
        raise SystemExit("Incorrect score response during stress test")


if __name__ == "__main__":
    main()
