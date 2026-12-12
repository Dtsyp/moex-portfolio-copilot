"""Measure a fresh local demo over HTTP, then save aggregate results and plots."""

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
from contextlib import AsyncExitStack
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from uuid import uuid4

import httpx
import numpy as np
import psutil
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
ADDRESS = ("127.0.0.1", 8000)
URL = "http://127.0.0.1:8000"
ENDPOINT = "/v1/scores"
DATE = "2024-12-30"
HORIZONS = (5, 20)
CLIENTS = (1, 4, 16)
TRIALS = 3
WARMUP = 20
ATTEMPTS = 1200
TIMEOUT = 2.0
ERRORS = ("timeout", "transport", "non_200", "wrong_body")
THREADS = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
TARGET = {"clients": 4, "max_p95_ms": 100, "min_goodput_rps": 20, "max_errors": 0}


def payload(horizon):
    return {"date": DATE, "horizon": horizon}


def check_reference(body, run_id, horizon):
    """Check the contract once. The server verifies scores against OOF before startup."""
    items = body.get("items") if isinstance(body, dict) else None
    expected = {
        **payload(horizon),
        "mode": "demo",
        "run_id": run_id,
        "feature_session": "2024-12-27",
        "assumed_feature_available_at": "2024-12-28T08:00:00+03:00",
        "items": items,
    }
    if (
        body != expected
        or not isinstance(items, list)
        or len(items) != 40
        or not all(
            isinstance(row, dict)
            and set(row) == {"secid", "score"}
            and isinstance(row["secid"], str)
            and row["secid"]
            and type(row["score"]) in (int, float)
            and math.isfinite(row["score"])
            for row in items
        )
        or len({row["secid"] for row in items}) != 40
        or sorted(items, key=lambda row: (-row["score"], row["secid"])) != items
    ):
        raise ValueError(f"Invalid demo reference for horizon {horizon}")


def wait_ready(client, server, launch_id):
    deadline = time.perf_counter() + 180
    while server.poll() is None and time.perf_counter() < deadline:
        try:
            response = client.get("/health").raise_for_status()
        except httpx.ConnectError:
            time.sleep(0.05)
            continue
        # Another process could have bound the port during model preparation.
        if response.headers.get("X-MOEX-Run") != launch_id:
            raise RuntimeError("The listener does not belong to this load test")
        health = response.json()
        if not (
            health.get("status") == "ready"
            and health.get("mode") == "demo"
            and health.get("month") == "2024-12"
            and health.get("horizons") == list(HORIZONS)
            and health.get("run_id", "").startswith("demo-")
        ):
            raise RuntimeError("Unexpected demo health response")
        return health["run_id"]
    raise RuntimeError("Demo exited or failed to start within 180 seconds")


async def request(client, horizon, reference):
    """Return latency in ms for a valid reply, otherwise an error category."""
    data = payload(horizon)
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
        "error_rate": counts.total() / len(results),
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


async def worker(client, index, count, references):
    results = []
    for i in range(count):
        # With 16 clients, each sends 75 measured requests. Pair opposite starts.
        horizon = HORIZONS[(index + i) % 2]
        results.append(await request(client, horizon, references[horizon]))
    return results


async def profile(n, references):
    async with AsyncExitStack() as stack:
        clients = [
            await stack.enter_async_context(
                httpx.AsyncClient(base_url=URL, timeout=TIMEOUT, trust_env=False)
            )
            for _ in range(n)
        ]

        async def batch(count):
            # All n coroutines are scheduled together. Each keeps its own connection.
            return await asyncio.gather(
                *(worker(c, i, count, references) for i, c in enumerate(clients))
            )

        start = time.perf_counter()
        warm = await batch(WARMUP)
        warmup = time.perf_counter() - start
        if any(isinstance(v, str) for group in warm for v in group):
            raise RuntimeError("Warm-up failed, refusing to measure this profile")
        start = time.perf_counter()
        measured = await batch(ATTEMPTS // n)
        elapsed = time.perf_counter() - start
    stats = summarize([value for group in measured for value in group], elapsed)
    return {
        "clients": n,
        "warmup_s": warmup,
        "meets_target": meets_target(stats) if n == TARGET["clients"] else None,
        **stats,
    }


async def benchmark(references):
    return [
        {"trial": trial, **await profile(n, references)}
        for trial in range(1, TRIALS + 1)
        for n in CLIENTS
    ]


def environment():
    def read(path):
        file = Path(path)
        return file.read_text().strip() if file.is_file() else None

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


def metadata(mode):
    return {
        "started_utc": datetime.now(UTC).isoformat(),
        "environment": environment(),
        "command": f"python scripts/load_test.py --mode {mode}",
        "target_per_trial": TARGET,
        "server": {
            "command": f"python scripts/serve.py --mode {mode}",
            "threads": THREADS,
            "workers": 1,
            "predict_threads": 1,
        },
        "workload": {
            "url": URL + ENDPOINT,
            "mode": mode,
            "date": DATE,
            "items": 40,
            "horizons": HORIZONS,
            "clients": CLIENTS,
            "trials": TRIALS,
            "attempts_per_profile": ATTEMPTS,
            "attempts_per_horizon": ATTEMPTS // 2,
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


def run(mode):
    # Refuse to benchmark an existing listener. Only stop the process we started.
    with socket.socket() as sock:
        if sock.connect_ex(ADDRESS) == 0:
            raise RuntimeError(
                f"Port {ADDRESS[1]} is occupied. Stop the service first."
            )
    report = metadata(mode)
    launch_id = uuid4().hex
    with httpx.Client(base_url=URL, trust_env=False, timeout=TIMEOUT) as client:
        start = time.perf_counter()
        with subprocess.Popen(
            [sys.executable, "scripts/serve.py", "--mode", mode],
            cwd=ROOT,
            env={**os.environ, **THREADS, "MOEX_LOAD_RUN": launch_id},
        ) as server:
            try:
                run_id = wait_ready(client, server, launch_id)
                report["startup_s"] = time.perf_counter() - start
                report["run_id"] = run_id
                process = psutil.Process(server.pid)
                report["server_rss_ready_bytes"] = process.memory_info().rss
                references = {}
                for horizon in HORIZONS:
                    response = client.post(
                        ENDPOINT, json=payload(horizon)
                    ).raise_for_status()
                    check_reference(response.json(), run_id, horizon)
                    references[horizon] = response.content
                report["profiles"] = asyncio.run(benchmark(references))
                if server.poll() is not None:
                    raise RuntimeError("Demo exited during the load test")
                report["server_rss_end_bytes"] = process.memory_info().rss
                cpu = process.cpu_times()
                report["server_cpu_s"] = cpu.user + cpu.system
            finally:
                stop_server(server)
        report["server_lifetime_s"] = time.perf_counter() - start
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
        for name in ("latency.png", "throughput.png", "load.json"):
            (staging / name).replace(output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["demo"], default="demo")
    report = run(parser.parse_args().mode)
    output = ROOT / "reports/inference"
    save_report(report, output)
    profiles = report["profiles"]
    print(f"Results: {output}")
    for row in profiles:
        print(
            f"Trial {row['trial']}, {row['clients']:2} clients: "
            f"{row['successes']}/{row['attempts']} valid, "
            f"{row['goodput_rps']:.1f} valid/s, p95 (ms) = {row['p95_ms']}"
        )
    if any(p["successes"] == 0 for p in profiles):
        raise SystemExit("Failed profile: no successful replies")
    if any(p["meets_target"] is False for p in profiles):
        raise SystemExit("At least one trial failed the four-client target")


if __name__ == "__main__":
    main()
