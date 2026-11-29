"""Monthly nested walk-forward. Feature transforms and hyperparameters live inside each fold."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from moex_portfolio.model_data import FEATURES, Panel, moscow_boundary, training_rows


class ValidationIC:
    """Average-tie daily Spearman on contiguous groups with a fixed validation layout."""

    def __init__(self, dates, target):
        dates = np.asarray(dates)
        if len(dates) == 0 or np.any(dates[1:] < dates[:-1]):
            raise ValueError("Validation dates must be nonempty and sorted")
        _, starts, counts = np.unique(dates, return_index=True, return_counts=True)
        if np.any(counts < 10) or not np.isfinite(target).all():
            raise ValueError("Validation groups require ten finite targets")
        width = counts.max()
        row = np.repeat(np.arange(len(counts)), counts)
        column = np.arange(len(dates)) - np.repeat(starts, counts)
        self.positions = row * width + column
        self.work = np.full((len(counts), width), np.inf)
        self.valid = np.arange(width) < counts[:, None]
        self.center = (counts[:, None] + 1) / 2
        self.target = self.centered_ranks(target)
        self.target_ss = np.einsum("ij,ij->i", self.target, self.target)

    def centered_ranks(self, values):
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite validation scores")
        # Padding is +inf, after every finite score, so real ranks are unaffected.
        self.work.flat[self.positions] = values
        ranks = rankdata(self.work, axis=1, method="average") - self.center
        return np.where(self.valid, ranks, 0.0)

    def evaluate(self, scores):
        ranks = self.centered_ranks(scores)
        ss = np.einsum("ij,ij->i", ranks, ranks)
        denominator = np.sqrt(self.target_ss * ss)
        valid = denominator > 0
        n = int(valid.sum())
        if n == 0:
            return np.nan, 0
        numerator = np.einsum("ij,ij->i", ranks, self.target)
        return float((numerator[valid] / denominator[valid]).mean()), n

    def lightgbm_metric(self, scores, _dataset):
        ic, _ = self.evaluate(scores)
        # LightGBM's callbacks require a scalar; all-undefined candidates are excluded.
        return "mean_daily_ic", float(ic) if np.isfinite(ic) else -np.inf, True


@dataclass
class Block:
    x: np.ndarray
    y: np.ndarray
    weight: np.ndarray
    raw_target: np.ndarray
    dates: np.ndarray
    last_available: pd.Timestamp


def make_block(matrix: np.ndarray, labels: pd.DataFrame, start, stop) -> Block:
    usable = training_rows(labels, start, stop)
    return Block(
        matrix[usable["row_position"].to_numpy()],
        usable["rank_target"].to_numpy(),
        usable["date_weight"].to_numpy(),
        usable["target"].to_numpy(),
        usable.index.get_level_values("date").to_numpy(),
        usable["assumed_label_available_at"].max(),
    )


def ridge_transform():
    # keep_empty_features uses a fixed zero median for an entirely empty training column.
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()
    )


def ridge_trials(train, validation, metric, config):
    transform = ridge_transform()
    x = transform.fit_transform(train.x)
    v = transform.transform(validation.x)
    trials = []
    # The first equal score wins, so stronger regularization goes first.
    for alpha in sorted(config["ridge_alphas"], reverse=True):
        model = Ridge(alpha=alpha, solver="cholesky").fit(
            x, train.y, sample_weight=train.weight
        )
        ic, days = metric.evaluate(model.predict(v))
        trials.append(
            {
                "parameter": alpha,
                "validation_ic": ic,
                "valid_ic_dates": days,
                "fit_count": 1,
            }
        )
    return trials


def boost_params(config, leaves):
    grid = config["boosting"]
    return {
        "objective": "regression",
        "metric": "None",
        "device_type": "cpu",
        "verbosity": -1,
        "deterministic": True,
        "force_col_wise": True,
        "num_threads": config["threads"],
        "seed": config["seed"],
        "num_leaves": leaves,
        "min_data_in_leaf": grid["min_data_in_leaf"],
        "lambda_l2": grid["lambda_l2"],
        "learning_rate": grid["learning_rate"],
    }


def boost_dataset(block, config, reference=None):
    return lgb.Dataset(
        block.x,
        label=block.y,
        weight=block.weight,
        feature_name=list(FEATURES),
        params={"num_threads": config["threads"]},
        reference=reference,
    )


def boost_trials(train, validation, metric, config):
    grid = config["boosting"]
    dataset = boost_dataset(train, config)
    valid_set = boost_dataset(validation, config, reference=dataset)
    trials = []
    for leaves in sorted(grid["leaves"]):
        history = {}
        fit = lgb.train(
            boost_params(config, leaves),
            dataset,
            num_boost_round=grid["max_trees"],
            valid_sets=[valid_set],
            valid_names=["validation"],
            feval=metric.lightgbm_metric,
            callbacks=[
                lgb.early_stopping(
                    grid["patience"], first_metric_only=True, verbose=False
                ),
                lgb.record_evaluation(history),
            ],
        )
        values = np.asarray(history["validation"]["mean_daily_ic"])
        iteration, score, days = None, np.nan, 0
        if np.isfinite(values).any():
            # np.argmax selects the earliest equal optimum, including an iteration-1 tie.
            iteration = int(np.argmax(values)) + 1
            predictions = fit.predict(
                validation.x, num_iteration=iteration, num_threads=config["threads"]
            )
            score, days = metric.evaluate(predictions)
        trials.append(
            {
                "parameter": leaves,
                "best_iteration": iteration,
                "iterations_evaluated": len(values),
                "validation_ic": score,
                "valid_ic_dates": days,
                "fit_count": 1,
            }
        )
    return trials


def refit(name, winner, history, test_x, config, destination):
    if destination is not None:
        destination.mkdir(parents=True, exist_ok=True)
    if name == "ridge":
        transform = ridge_transform()
        x = transform.fit_transform(history.x)
        model = Ridge(alpha=winner["parameter"], solver="cholesky").fit(
            x, history.y, sample_weight=history.weight
        )
        fitted = Pipeline([*transform.steps, ("ridge", model)])
        if destination is not None:
            joblib.dump(fitted, destination / "ridge.joblib")
        return fitted.predict(test_x) if len(test_x) else np.empty(0)
    model = lgb.train(
        boost_params(config, int(winner["parameter"])),
        boost_dataset(history, config),
        num_boost_round=winner["best_iteration"],
    )
    if destination is not None:
        model.save_model(str(destination / "lightgbm.txt"))
    return (
        model.predict(test_x, num_threads=config["threads"])
        if len(test_x)
        else np.empty(0)
    )


def fit_family(name, train, validation, history, test_x, metric, config, destination):
    parameters = (
        config["ridge_alphas"] if name == "ridge" else config["boosting"]["leaves"]
    )
    if metric is None or not len(train.y):
        reason = "no_mature_train" if not len(train.y) else "no_mature_validation"
        trials = [
            {
                "parameter": p,
                "validation_ic": np.nan,
                "valid_ic_dates": 0,
                "fit_count": 0,
                "status": reason,
            }
            for p in parameters
        ]
    elif name == "ridge":
        trials = ridge_trials(train, validation, metric, config)
    else:
        trials = boost_trials(train, validation, metric, config)
    eligible = [trial for trial in trials if np.isfinite(trial["validation_ic"])]
    winner = max(eligible, key=lambda trial: trial["validation_ic"], default=None)
    for trial in trials:
        trial["model"] = name
        trial["stage"] = "selection"
        trial["selected"] = trial is winner
        trial.setdefault(
            "status",
            "ok" if np.isfinite(trial["validation_ic"]) else "undefined_validation_ic",
        )
    final = {
        "model": name,
        "stage": "refit",
        "selected": winner is not None,
        "fit_count": int(winner is not None),
        "status": "ok" if winner is not None else "no_valid_candidate",
    }
    if winner is None:
        scores = np.full(len(test_x), np.nan)
    else:
        for key in ("parameter", "best_iteration", "validation_ic", "valid_ic_dates"):
            final[key] = winner.get(key)
        scores = refit(name, winner, history, test_x, config, destination)
        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite {name} predictions after successful refit")
    return scores, [*trials, final]


def outer_calendar(panel: Panel, config: dict):
    periods = pd.period_range(
        config["outer_first_month"], config["outer_last_month"], freq="M"
    )
    if periods.empty or periods[-1].year > 2024:
        raise ValueError("External evaluation must be inside development through 2024")
    dates = panel.calendar[
        (panel.calendar >= periods[0].start_time)
        & (panel.calendar < (periods[-1] + 1).start_time)
    ]
    if len(dates) == 0:
        raise ValueError("No observed external sessions")
    return periods, dates


def walk_forward(
    panel: Panel, config: dict, model_root: Path | None = None, *, verbose=True
):
    periods, _ = outer_calendar(panel, config)
    matrix = np.ascontiguousarray(panel.rows[list(FEATURES)].to_numpy(dtype=float))
    dates = panel.rows.index.get_level_values("date")
    positions = np.arange(len(dates))
    oof, logs = [], []
    with threadpool_limits(limits=1, user_api="blas"):
        for h in config["horizons"]:
            labels = panel.labels[h].assign(row_position=positions)
            for number, period in enumerate(periods, start=1):
                start = period.start_time
                validation_start = (period - config["inner_months"]).start_time
                test_positions = positions[
                    (dates >= start) & (dates < (period + 1).start_time)
                ]
                x_test = matrix[test_positions]
                train = make_block(matrix, labels, None, validation_start)
                validation = make_block(matrix, labels, validation_start, start)
                history = make_block(matrix, labels, None, start)
                metric = (
                    ValidationIC(validation.dates, validation.raw_target)
                    if len(validation.y)
                    else None
                )
                common = {
                    "horizon": h,
                    "month": str(period),
                    "train_cutoff": moscow_boundary(validation_start),
                    "refit_cutoff": moscow_boundary(start),
                    "train_rows": len(train.y),
                    "validation_rows": len(validation.y),
                    "refit_rows": len(history.y),
                    "test_rows": len(test_positions),
                    "train_latest_available_at": train.last_available,
                    "validation_latest_available_at": validation.last_available,
                    "refit_latest_available_at": history.last_available,
                }
                predictions = {}
                for name in ("ridge", "lightgbm"):
                    directory = (
                        None
                        if model_root is None
                        else model_root / f"h{h}" / str(period)
                    )
                    predictions[name], attempts = fit_family(
                        name,
                        train,
                        validation,
                        history,
                        x_test,
                        metric,
                        config,
                        directory,
                    )
                    logs.extend({**common, **trial} for trial in attempts)
                # Test labels enter only after model selection, refitting and scoring are complete.
                external = panel.labels[h].iloc[test_positions].copy()
                for column in (
                    "feature_session",
                    "assumed_feature_available_at",
                    "momentum_12_1",
                ):
                    external[column] = panel.rows[column].iloc[test_positions]
                external["horizon"] = h
                external["month"] = str(period)
                external["constant"] = 0.0
                for name, values in predictions.items():
                    external[name] = values
                oof.append(external.reset_index())
                if verbose and (
                    number == 1 or number % 6 == 0 or number == len(periods)
                ):
                    print(
                        f"h={h}, month {period} ({number}/{len(periods)})", flush=True
                    )
    result = pd.concat(oof, ignore_index=True).sort_values(
        ["horizon", "date", "secid"], ignore_index=True
    )
    if result.duplicated(["horizon", "date", "secid"]).any():
        raise ValueError("Duplicate external prediction keys")
    return result, pd.DataFrame(logs)
