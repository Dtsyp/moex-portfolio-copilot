"""Build and publish one complete, verified development experiment."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from moex_portfolio.model_data import FEATURES, build_panel, verified_market
from moex_portfolio.model_training import outer_calendar, walk_forward

SCORES = ["ridge", "lightgbm", "momentum_12_1", "constant"]


def file_sha(path: Path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare_runs(oof, folds, repeated, repeated_folds, atol):
    """Check every prediction key, label, attempt, purge boundary and chosen setting."""
    assert_frame_equal(
        oof.drop(columns=SCORES), repeated.drop(columns=SCORES), check_exact=True
    )
    assert_frame_equal(
        folds.drop(columns="validation_ic"),
        repeated_folds.drop(columns="validation_ic"),
        check_exact=True,
    )
    errors = {}
    for name in SCORES:
        left, right = oof[name].to_numpy(), repeated[name].to_numpy()
        np.testing.assert_allclose(left, right, atol=atol, rtol=0, equal_nan=True)
        delta = np.abs(left - right)
        errors[name] = float(np.max(delta[np.isfinite(delta)], initial=0.0))
    np.testing.assert_allclose(
        folds["validation_ic"],
        repeated_folds["validation_ic"],
        atol=atol,
        rtol=0,
        equal_nan=True,
    )
    return {
        "verified": True,
        "keys": len(oof),
        "fold_attempts": len(folds),
        "max_abs_score_difference": errors,
        "atol": atol,
        "rtol": 0,
    }


def coverage_table(panel, config, oof, calendar):
    result, population = [], {}
    for h in config["horizons"]:
        rows = oof.loc[oof["horizon"].eq(h)].copy()
        rows["labelled"] = rows["target"].notna()
        # Mutually exclusive causes of missing labels; retain original overlapping flags in OOF.
        rows["loss_right_censored"] = rows["right_censored"]
        rows["loss_calendar_gap"] = ~rows["right_censored"] & rows["calendar_gap"]
        rows["loss_missing_open"] = (
            ~rows["right_censored"] & ~rows["calendar_gap"] & rows["missing_price"]
        )
        rows["labelled_large_jump"] = rows["labelled"] & rows["large_raw_jump"]
        counted = [
            "labelled",
            "loss_right_censored",
            "loss_calendar_gap",
            "loss_missing_open",
            "labelled_large_jump",
        ]
        for name in SCORES:
            rows[f"scored_{name}"] = rows[name].notna()
            rows[f"evaluated_{name}"] = rows[name].notna() & rows["labelled"]
            counted.extend([f"scored_{name}", f"evaluated_{name}"])
        counts = (
            rows.groupby("date", sort=True)[counted]
            .sum()
            .reindex(calendar, fill_value=0)
        )
        coverage = panel.coverage.reindex(calendar).join(counts)
        coverage["horizon"] = h
        coverage["anchor"] = coverage.index.isin(calendar[::h])
        if not np.array_equal(
            coverage["selected"],
            coverage[
                [
                    "labelled",
                    "loss_right_censored",
                    "loss_calendar_gap",
                    "loss_missing_open",
                ]
            ].sum(axis=1),
        ):
            raise ValueError(
                "Label loss accounting disagrees with independent selections"
            )
        core = coverage["labelled"].ge(10)
        population[str(h)] = {
            "selected_rows": int(coverage["selected"].sum()),
            "labels": int(coverage["labelled"].sum()),
            "core_dates": int(core.sum()),
            "anchor_core_dates": int((core & coverage["anchor"]).sum()),
        }
        result.append(coverage.rename_axis("date").reset_index())
    observed = {
        "cohort": len(panel.cohort),
        "calendar_dates": len(panel.calendar),
        "outer_dates": len(calendar),
        "per_horizon": population,
    }
    return pd.concat(result, ignore_index=True), observed


def peak_mib():
    if sys.platform == "win32":
        import psutil

        peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
        return None if peak is None else round(peak / 1024**2, 2)
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024**2 if sys.platform == "darwin" else 1024), 2)


@contextmanager
def publication_lock(private_root: Path):
    # The OS releases this lock if the publisher is interrupted. Its path stays stable.
    with (private_root / ".publish.lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            if stream.seek(0, os.SEEK_END) == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def publish(output, reports, private_root, payload, run_id):
    """Publish the completion manifest last. An interrupted replacement has no valid new marker."""
    output.mkdir(parents=True, exist_ok=True)
    destination = private_root / run_id
    with publication_lock(private_root):
        if not destination.exists():
            payload.rename(destination)
        else:
            previous = json.loads((destination / "sha256.json").read_text())
            generated = json.loads((payload / "sha256.json").read_text())
            if previous != generated or any(
                file_sha(destination / file) != digest
                for file, digest in generated.items()
            ):
                raise ValueError(
                    "Existing private run differs from its content-addressed manifest"
                )
        marker = output / "run.json"
        marker.unlink(missing_ok=True)
        for source in sorted(reports.iterdir()):
            if source.name != "run.json":
                os.replace(source, output / source.name)
        os.replace(reports / "run.json", marker)


def run_experiment(root: Path, output: Path, private_root: Path, verify_repeat: bool):
    start, cpu = time.perf_counter(), time.process_time()
    config_file = root / "configs/model.json"
    config = json.loads(config_file.read_text())
    panel = build_panel(
        *verified_market(root, config["snapshot"]),
        horizons=tuple(config["horizons"]),
        universe_size=config["universe_size"],
        cohort_date=config["cohort_date"],
    )
    periods, calendar = outer_calendar(panel, config)
    private_root.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(prefix=".model-", dir=private_root) as temp,
        tempfile.TemporaryDirectory(
            prefix=".model-reports-", dir=output.parent
        ) as staged,
    ):
        payload, reports = Path(temp) / "payload", Path(staged)
        payload.mkdir()
        phase = time.perf_counter()
        oof, folds = walk_forward(panel, config, payload / "models")
        training_seconds = time.perf_counter() - phase
        coverage, observed = coverage_table(panel, config, oof, calendar)
        if observed != config["expected"]:
            raise ValueError(f"Unexpected fixed-snapshot population: {observed}")
        oof.to_parquet(payload / "oof.parquet", index=False)
        folds.to_csv(reports / "folds.csv", index=False)
        coverage.to_csv(reports / "coverage.csv", index=False)
        repeat = {"verified": False}
        repeat_seconds = None
        if verify_repeat:
            print(
                "Starting an independent refit of every candidate and month", flush=True
            )
            phase = time.perf_counter()
            repeated, repeated_folds = walk_forward(panel, config)
            repeat = compare_runs(
                oof, folds, repeated, repeated_folds, config["repeat_atol"]
            )
            repeat_seconds = time.perf_counter() - phase
            del repeated, repeated_folds
        from moex_portfolio.model_metrics import write_metrics

        write_metrics(oof, calendar, reports, config["seed"])
        private_hashes = {
            path.relative_to(payload).as_posix(): file_sha(path)
            for path in sorted(payload.rglob("*"))
            if path.is_file()
        }
        # Include parameters and serialized models even when two configurations produce identical scores.
        identity = {"config": file_sha(config_file), "files": private_hashes}
        run_id = hashlib.sha256(
            json.dumps(identity, sort_keys=True).encode()
        ).hexdigest()[:24]
        (payload / "sha256.json").write_text(
            json.dumps(private_hashes, indent=2) + "\n"
        )
        metadata = {
            "experiment": config["experiment"],
            "completed_at_utc": datetime.now(UTC).isoformat(),
            "config_sha256": file_sha(config_file),
            "snapshot": config["snapshot"],
            "config": {
                k: v for k, v in config.items() if k not in {"snapshot", "expected"}
            },
            "features_in_order": list(FEATURES),
            "calendar": "Observed MCFTR sessions",
            "first_external_date": str(calendar[0].date()),
            "last_external_date": str(calendar[-1].date()),
            "outer_months": len(periods),
            "population": observed,
            "fit_counts_per_pass": folds.groupby("model")["fit_count"]
            .sum()
            .astype(int)
            .to_dict(),
            "refit_status": folds.loc[folds["stage"].eq("refit"), "status"]
            .value_counts()
            .to_dict(),
            "reproduction": repeat,
            "private_run_id": run_id,
            "oof_sha256": private_hashes["oof.parquet"],
            "private_model_files": len(private_hashes) - 1,
            "private_bytes": sum(
                p.stat().st_size for p in payload.rglob("*") if p.is_file()
            ),
            "reports_sha256": {p.name: file_sha(p) for p in sorted(reports.iterdir())},
            "resources": {
                "wall_seconds": round(time.perf_counter() - start, 3),
                "cpu_seconds": round(time.process_time() - cpu, 3),
                "training_seconds": round(training_seconds, 3),
                "repeat_training_seconds": round(repeat_seconds, 3)
                if repeat_seconds is not None
                else None,
                "peak_process_rss_mib": peak_mib(),
                "logical_cpus_visible": os.cpu_count(),
                "lightgbm_threads": config["threads"],
                "blas_threads": 1,
            },
            "platform": platform.platform(),
            "python": platform.python_version(),
            "versions": {
                p: importlib.metadata.version(p)
                for p in (
                    "numpy",
                    "pandas",
                    "scipy",
                    "pyarrow",
                    "scikit-learn",
                    "lightgbm",
                    "joblib",
                    "threadpoolctl",
                )
            },
        }
        (reports / "run.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n"
        )
        publish(output, reports, private_root, payload, run_id)
        return metadata
