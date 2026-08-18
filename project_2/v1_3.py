#!/usr/bin/env python3
"""Improved baseline for the TWS Forecasting Challenge.

The script trains three complementary HistGradientBoosting models:

1. a level model that predicts next-month TWS directly;
2. a delta model that predicts the change from current to next-month TWS;
3. an exogenous fallback model that does not require current-month TWS.

For masked test rows, predictions are generated chronologically. A prediction for
month t is reused as TWS_t for the matching location in month t+1. This mirrors the
test-set masking mechanism and avoids median-imputing the most important feature.

Example
-------
python StarterNotebook.py --data-dir .

When several Train*.csv or Test*.csv files are in the same directory, specify them:

python StarterNotebook.py --train Train.csv --test Test.csv \
    --sample-submission SampleSubmission.csv --output Benchmark_improved.csv
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


TARGET_COLUMN = "Target"
ID_COLUMN = "ID"
TIME_COLUMN = "time"
TWS_COLUMN = "TWS_t"

RAW_CANDIDATE_FEATURES = [
    "TWS_t",
    "SPEI_01_t",
    "SPEI_03_t",
    "SPEI_06_t",
    "SPEI_12_t",
    "SOIL_MOISTURE_t",
    "month_sin",
    "month_cos",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a time-aware TWS ensemble and create a submission."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--train", type=Path, default=None)
    parser.add_argument("--test", type=Path, default=None)
    parser.add_argument("--sample-submission", type=Path, default=None)
    parser.add_argument(
        "--output", type=Path, default=Path("Benchmark_improved.csv")
    )
    parser.add_argument(
        "--validation-months",
        type=int,
        default=0,
        help="Final training months used for validation; 0 matches the test horizon.",
    )
    parser.add_argument("--max-iter", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument(
        "--recency-half-life",
        type=float,
        default=120.0,
        help="Monthly half-life for training weights; set 0 to disable.",
    )
    parser.add_argument(
        "--delta-weight",
        type=float,
        default=None,
        help="Weight on the delta model from 0 to 1; default learns it on validation.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--skip-validation", action="store_true")
    return parser.parse_args()


def resolve_path(data_dir: Path, value: Path | None) -> Path | None:
    if value is None:
        return None
    return value if value.is_absolute() else data_dir / value


def discover_csv(
    data_dir: Path,
    explicit: Path | None,
    exact_names: Iterable[str],
    prefix: str,
    required: bool = True,
) -> Path | None:
    resolved = resolve_path(data_dir, explicit)
    if resolved is not None:
        if not resolved.is_file():
            raise FileNotFoundError(f"CSV file not found: {resolved}")
        return resolved

    files = [p for p in data_dir.glob("*.csv") if p.is_file()]
    by_lower_name = {p.name.lower(): p for p in files}
    for name in exact_names:
        match = by_lower_name.get(name.lower())
        if match is not None:
            return match

    matches = sorted(
        p for p in files if p.name.lower().startswith(prefix.lower())
    )
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        names = "\n  - ".join(str(p) for p in matches)
        raise ValueError(
            f"Several {prefix} CSV files were found. Select one explicitly:\n"
            f"  - {names}"
        )
    if required:
        raise FileNotFoundError(
            f"No {prefix} CSV was found in {data_dir.resolve()}."
        )
    return None


def normalise_columns(df: pd.DataFrame, source: Path) -> pd.DataFrame:
    """Normalise column names used by different challenge releases."""
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]

    aliases: dict[str, str] = {}
    if ID_COLUMN not in out.columns:
        for candidate in ("sample_id", "ample_id", "id"):
            if candidate in out.columns:
                aliases[candidate] = ID_COLUMN
                break
    if TARGET_COLUMN not in out.columns and "target" in out.columns:
        aliases["target"] = TARGET_COLUMN
    out = out.rename(columns=aliases)

    if TIME_COLUMN in out.columns:
        out[TIME_COLUMN] = pd.to_datetime(out[TIME_COLUMN], errors="raise")
    if ID_COLUMN in out.columns:
        out[ID_COLUMN] = out[ID_COLUMN].astype(str)

    if "TWS_t_masked" in out.columns:
        values = out["TWS_t_masked"]
        if not pd.api.types.is_bool_dtype(values):
            mapped = values.astype(str).str.strip().str.lower().map(
                {
                    "true": True,
                    "false": False,
                    "1": True,
                    "0": False,
                    "yes": True,
                    "no": False,
                }
            )
            out["TWS_t_masked"] = mapped.fillna(values.notna()).astype(bool)

    print(f"Loaded {source.name}: {len(out):,} rows, {len(out.columns)} columns")
    return out


def read_csv(path: Path) -> pd.DataFrame:
    return normalise_columns(pd.read_csv(path, low_memory=False), path)


def require_columns(df: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def validate_data(train: pd.DataFrame, test: pd.DataFrame) -> list[str]:
    require_columns(
        train,
        [ID_COLUMN, TIME_COLUMN, "lat", "lon", TWS_COLUMN, TARGET_COLUMN],
        "Training data",
    )
    require_columns(
        test,
        [ID_COLUMN, TIME_COLUMN, "lat", "lon", TWS_COLUMN],
        "Test data",
    )

    if train[ID_COLUMN].duplicated().any():
        raise ValueError("Training IDs are not unique.")
    if test[ID_COLUMN].duplicated().any():
        raise ValueError("Test IDs are not unique.")
    if train[TARGET_COLUMN].isna().any():
        raise ValueError("Training targets contain missing values.")

    common = [
        name
        for name in RAW_CANDIDATE_FEATURES
        if name in train.columns and name in test.columns
    ]
    if TWS_COLUMN not in common:
        raise ValueError("TWS_t must be present in both training and test data.")

    print("Common raw features:", common)
    masked = test[TWS_COLUMN].isna()
    if "TWS_t_masked" in test.columns:
        masked |= test["TWS_t_masked"]
    print(f"Masked test TWS_t: {masked.mean():.1%}")
    return common


def downcast_numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    protected = {ID_COLUMN, TIME_COLUMN, "TWS_t_masked"}
    for column in out.columns:
        if column not in protected and pd.api.types.is_numeric_dtype(out[column]):
            out[column] = pd.to_numeric(out[column], downcast="float")
    return out


class SpatialTargetEncoder:
    """Leakage-controlled location and seasonal target averages."""

    def __init__(self, smoothing: float = 12.0) -> None:
        self.smoothing = float(smoothing)
        self.global_mean = np.nan
        self.location_stats: pd.DataFrame | None = None
        self.location_month_stats: pd.DataFrame | None = None
        self.month_stats: pd.DataFrame | None = None

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "SpatialTargetEncoder":
        work = df[["lat", "lon", TIME_COLUMN]].copy()
        work["month"] = work[TIME_COLUMN].dt.month.astype(np.int16)
        work["_target"] = np.asarray(y, dtype=np.float64)
        self.global_mean = float(work["_target"].mean())
        self.location_stats = work.groupby(["lat", "lon"])["_target"].agg(
            ["sum", "count"]
        )
        self.location_month_stats = work.groupby(
            ["lat", "lon", "month"]
        )["_target"].agg(["sum", "count"])
        self.month_stats = work.groupby("month")["_target"].agg(["sum", "count"])
        return self

    def _encode(
        self,
        stats: pd.DataFrame,
        index: pd.Index,
        y: np.ndarray | None,
    ) -> np.ndarray:
        aligned = stats.reindex(index)
        sums = aligned["sum"].to_numpy(dtype=np.float64)
        counts = aligned["count"].to_numpy(dtype=np.float64)

        if y is not None:
            y_values = np.asarray(y, dtype=np.float64)
            sums = sums - y_values
            counts = counts - 1.0

        encoded = (sums + self.smoothing * self.global_mean) / (
            counts + self.smoothing
        )
        encoded[~np.isfinite(encoded)] = self.global_mean
        return encoded.astype(np.float32)

    def transform(
        self,
        df: pd.DataFrame,
        y_for_leave_one_out: np.ndarray | None = None,
    ) -> pd.DataFrame:
        if (
            self.location_stats is None
            or self.location_month_stats is None
            or self.month_stats is None
        ):
            raise RuntimeError("SpatialTargetEncoder must be fitted first.")

        month = df[TIME_COLUMN].dt.month.astype(np.int16)
        location_index = pd.MultiIndex.from_frame(df[["lat", "lon"]])
        location_month_index = pd.MultiIndex.from_arrays(
            [df["lat"].to_numpy(), df["lon"].to_numpy(), month.to_numpy()],
            names=["lat", "lon", "month"],
        )

        return pd.DataFrame(
            {
                "location_target_mean": self._encode(
                    self.location_stats, location_index, y_for_leave_one_out
                ),
                "location_month_target_mean": self._encode(
                    self.location_month_stats,
                    location_month_index,
                    y_for_leave_one_out,
                ),
                "month_target_mean": self._encode(
                    self.month_stats,
                    pd.Index(month.to_numpy(), name="month"),
                    y_for_leave_one_out,
                ),
            }
        )


class FeatureFactory:
    def __init__(self, raw_features: list[str]) -> None:
        self.raw_features = list(raw_features)
        self.encoder = SpatialTargetEncoder(smoothing=12.0)
        self.origin_month: int | None = None
        self.feature_names: list[str] | None = None

    @staticmethod
    def _number(df: pd.DataFrame, column: str) -> np.ndarray:
        return pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=np.float32)

    def _base_features(
        self,
        df: pd.DataFrame,
        tws_override: np.ndarray | pd.Series | None,
    ) -> pd.DataFrame:
        result = pd.DataFrame(index=np.arange(len(df)))

        for column in self.raw_features:
            if column == TWS_COLUMN and tws_override is not None:
                values = np.asarray(tws_override, dtype=np.float32)
            else:
                values = self._number(df, column)
            result[column] = values

        tws = result[TWS_COLUMN].to_numpy(dtype=np.float32)
        result["TWS_t_missing"] = np.isnan(tws).astype(np.float32)

        lat = self._number(df, "lat")
        lon = self._number(df, "lon")
        lat_rad = np.deg2rad(lat)
        lon_rad = np.deg2rad(lon)
        result["lat"] = lat
        result["lon"] = lon
        result["lat_sin"] = np.sin(lat_rad)
        result["lat_cos"] = np.cos(lat_rad)
        result["lon_sin"] = np.sin(lon_rad)
        result["lon_cos"] = np.cos(lon_rad)
        result["lon_sin_2"] = np.sin(2.0 * lon_rad)
        result["lon_cos_2"] = np.cos(2.0 * lon_rad)

        month_number = (
            df[TIME_COLUMN].dt.year.to_numpy(dtype=np.int32) * 12
            + df[TIME_COLUMN].dt.month.to_numpy(dtype=np.int32)
        )
        if self.origin_month is None:
            raise RuntimeError("FeatureFactory must be fitted first.")
        result["time_index"] = (month_number - self.origin_month).astype(np.float32)

        if "month_sin" not in result:
            angle = 2.0 * np.pi * (df[TIME_COLUMN].dt.month.to_numpy() - 1) / 12.0
            result["month_sin"] = np.sin(angle).astype(np.float32)
            result["month_cos"] = np.cos(angle).astype(np.float32)

        spei_columns = [
            c
            for c in ("SPEI_01_t", "SPEI_03_t", "SPEI_06_t", "SPEI_12_t")
            if c in result
        ]
        if len(spei_columns) >= 2:
            result["SPEI_mean"] = result[spei_columns].mean(axis=1)
            result["SPEI_range"] = result[spei_columns].max(axis=1) - result[
                spei_columns
            ].min(axis=1)
        if "SPEI_01_t" in result and "SPEI_03_t" in result:
            result["SPEI_01_minus_03"] = result["SPEI_01_t"] - result["SPEI_03_t"]
        if "SPEI_03_t" in result and "SPEI_12_t" in result:
            result["SPEI_03_minus_12"] = result["SPEI_03_t"] - result["SPEI_12_t"]
        if "SOIL_MOISTURE_t" in result and "SPEI_01_t" in result:
            result["soil_minus_spei_01"] = (
                result["SOIL_MOISTURE_t"] - result["SPEI_01_t"]
            )

        return result.astype(np.float32)

    def fit_transform(self, df: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        month_number = df[TIME_COLUMN].dt.year * 12 + df[TIME_COLUMN].dt.month
        self.origin_month = int(month_number.min())
        self.encoder.fit(df, y)
        features = self._base_features(df, tws_override=None)
        encoded = self.encoder.transform(df, y_for_leave_one_out=y)
        features = pd.concat(
            [features.reset_index(drop=True), encoded.reset_index(drop=True)], axis=1
        )
        self.feature_names = features.columns.tolist()
        return features

    def transform(
        self,
        df: pd.DataFrame,
        tws_override: np.ndarray | pd.Series | None = None,
    ) -> pd.DataFrame:
        features = self._base_features(df, tws_override=tws_override)
        encoded = self.encoder.transform(df)
        features = pd.concat(
            [features.reset_index(drop=True), encoded.reset_index(drop=True)], axis=1
        )
        if self.feature_names is None:
            raise RuntimeError("FeatureFactory must be fitted first.")
        return features.reindex(columns=self.feature_names)

    @staticmethod
    def without_tws(features: pd.DataFrame) -> pd.DataFrame:
        return features.drop(columns=[TWS_COLUMN, "TWS_t_missing"], errors="ignore")


def make_model(
    n_samples: int,
    max_iter: int,
    learning_rate: float,
    random_state: int,
) -> HistGradientBoostingRegressor:
    min_leaf = max(10, min(60, n_samples // 1000))
    return HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=learning_rate,
        max_iter=max_iter,
        max_leaf_nodes=31,
        min_samples_leaf=min_leaf,
        l2_regularization=1.0,
        early_stopping=n_samples >= 10_000,
        validation_fraction=0.1,
        n_iter_no_change=30,
        random_state=random_state,
    )


def recency_weights(df: pd.DataFrame, half_life: float) -> np.ndarray:
    if half_life <= 0:
        return np.ones(len(df), dtype=np.float32)
    newest = df[TIME_COLUMN].max()
    age_months = (
        (newest.year - df[TIME_COLUMN].dt.year) * 12
        + newest.month
        - df[TIME_COLUMN].dt.month
    ).to_numpy(dtype=np.float32)
    weights = np.power(0.5, age_months / half_life).astype(np.float32)
    weights /= weights.mean()
    return weights


@dataclass
class ModelBundle:
    factory: FeatureFactory
    level_model: HistGradientBoostingRegressor
    delta_model: HistGradientBoostingRegressor
    exogenous_model: HistGradientBoostingRegressor


def fit_models(
    train: pd.DataFrame,
    raw_features: list[str],
    args: argparse.Namespace,
) -> ModelBundle:
    y = train[TARGET_COLUMN].to_numpy(dtype=np.float32)
    current_tws = train[TWS_COLUMN].to_numpy(dtype=np.float32)
    valid_delta = np.isfinite(current_tws) & np.isfinite(y)
    if valid_delta.sum() < 20:
        raise ValueError("Too few non-missing TWS_t values to fit the delta model.")

    factory = FeatureFactory(raw_features)
    features = factory.fit_transform(train, y)
    exogenous = factory.without_tws(features)
    weights = recency_weights(train, args.recency_half_life)

    level_model = make_model(
        len(train), args.max_iter, args.learning_rate, args.random_state
    )
    delta_model = make_model(
        int(valid_delta.sum()),
        args.max_iter,
        args.learning_rate,
        args.random_state + 1,
    )
    exogenous_model = make_model(
        len(train), args.max_iter, args.learning_rate, args.random_state + 2
    )

    print("Training direct level model...")
    level_model.fit(features, y, sample_weight=weights)
    print("Training TWS-change model...")
    delta_model.fit(
        features.loc[valid_delta],
        y[valid_delta] - current_tws[valid_delta],
        sample_weight=weights[valid_delta],
    )
    print("Training exogenous fallback model...")
    exogenous_model.fit(exogenous, y, sample_weight=weights)

    return ModelBundle(factory, level_model, delta_model, exogenous_model)


def predict_components(
    bundle: ModelBundle,
    df: pd.DataFrame,
    effective_tws: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    features = bundle.factory.transform(df, tws_override=effective_tws)
    level = bundle.level_model.predict(features)
    delta = effective_tws + bundle.delta_model.predict(features)
    exogenous = bundle.exogenous_model.predict(bundle.factory.without_tws(features))
    has_tws = np.isfinite(effective_tws)
    return level, delta, exogenous, has_tws


def blend_predictions(
    level: np.ndarray,
    delta: np.ndarray,
    exogenous: np.ndarray,
    has_tws: np.ndarray,
    delta_weight: float,
) -> np.ndarray:
    prediction = np.asarray(exogenous, dtype=np.float64).copy()
    prediction[has_tws] = (
        (1.0 - delta_weight) * level[has_tws]
        + delta_weight * delta[has_tws]
    )
    return prediction


def learn_delta_weight(
    y_true: np.ndarray,
    level: np.ndarray,
    delta: np.ndarray,
    has_tws: np.ndarray,
) -> float:
    valid = has_tws & np.isfinite(y_true) & np.isfinite(level) & np.isfinite(delta)
    direction = delta[valid] - level[valid]
    denominator = float(np.dot(direction, direction))
    if denominator <= 1e-12:
        return 0.5
    weight = float(np.dot(direction, y_true[valid] - level[valid]) / denominator)
    return float(np.clip(weight, 0.0, 1.0))


def next_month(value: pd.Timestamp) -> pd.Timestamp:
    return (pd.Timestamp(value) + pd.offsets.MonthBegin(1)).normalize()


def sequential_predict(
    bundle: ModelBundle,
    df: pd.DataFrame,
    delta_weight: float,
    simulate_mask_after_first_month: bool = False,
) -> np.ndarray:
    """Predict chronologically and fill masked TWS_t from prior predictions."""
    predictions = np.full(len(df), np.nan, dtype=np.float64)
    state: dict[tuple[float, float], tuple[pd.Timestamp, float]] = {}
    unique_times = sorted(pd.Timestamp(t) for t in df[TIME_COLUMN].unique())

    for time_position, time_value in enumerate(unique_times):
        positions = np.flatnonzero(
            df[TIME_COLUMN].to_numpy(dtype="datetime64[ns]")
            == np.datetime64(time_value)
        )
        block = df.iloc[positions]
        effective_tws = block[TWS_COLUMN].to_numpy(dtype=np.float64, copy=True)

        if "TWS_t_masked" in block.columns:
            marked = block["TWS_t_masked"].to_numpy(dtype=bool)
            effective_tws[marked] = np.nan
        if simulate_mask_after_first_month and time_position > 0:
            effective_tws[:] = np.nan

        missing_positions = np.flatnonzero(~np.isfinite(effective_tws))
        for local_position in missing_positions:
            row = block.iloc[local_position]
            key = (float(row["lat"]), float(row["lon"]))
            previous = state.get(key)
            if previous is not None and previous[0] == time_value:
                effective_tws[local_position] = previous[1]

        level, delta, exogenous, has_tws = predict_components(
            bundle, block, effective_tws
        )
        block_prediction = blend_predictions(
            level, delta, exogenous, has_tws, delta_weight
        )
        predictions[positions] = block_prediction

        prediction_month = next_month(time_value)
        for local_position, (_, row) in enumerate(block.iterrows()):
            key = (float(row["lat"]), float(row["lon"]))
            state[key] = (prediction_month, float(block_prediction[local_position]))

    if not np.isfinite(predictions).all():
        raise RuntimeError("Non-finite values were produced during sequential prediction.")
    return predictions


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def print_metrics(label: str, values: dict[str, float]) -> None:
    rendered = ", ".join(f"{name}={value:.6f}" for name, value in values.items())
    print(f"{label}: {rendered}")


def temporal_validation(
    train: pd.DataFrame,
    test: pd.DataFrame,
    raw_features: list[str],
    args: argparse.Namespace,
) -> float:
    unique_times = np.sort(train[TIME_COLUMN].unique())
    if len(unique_times) < 4:
        print("Validation skipped: fewer than four training months.")
        return 0.5 if args.delta_weight is None else args.delta_weight

    requested = args.validation_months
    if requested <= 0:
        requested = max(2, int(test[TIME_COLUMN].nunique()))
    validation_months = min(requested, len(unique_times) - 2)
    validation_times = unique_times[-validation_months:]
    fit = train.loc[~train[TIME_COLUMN].isin(validation_times)].reset_index(drop=True)
    validation = train.loc[train[TIME_COLUMN].isin(validation_times)].reset_index(
        drop=True
    )

    print(
        "Validation period:",
        validation[TIME_COLUMN].min().date(),
        "to",
        validation[TIME_COLUMN].max().date(),
        f"({validation_months} months)",
    )
    bundle = fit_models(fit, raw_features, args)
    y_true = validation[TARGET_COLUMN].to_numpy(dtype=np.float64)
    true_tws = validation[TWS_COLUMN].to_numpy(dtype=np.float64)
    level, delta, exogenous, has_tws = predict_components(
        bundle, validation, true_tws
    )

    delta_weight = (
        learn_delta_weight(y_true, level, delta, has_tws)
        if args.delta_weight is None
        else float(np.clip(args.delta_weight, 0.0, 1.0))
    )
    one_step = blend_predictions(
        level, delta, exogenous, has_tws, delta_weight
    )
    recursive = sequential_predict(
        bundle,
        validation,
        delta_weight,
        simulate_mask_after_first_month=True,
    )

    print(f"Selected delta-model weight: {delta_weight:.3f}")
    print_metrics("One-step validation", metrics(y_true, one_step))
    print_metrics("Recursive masked validation", metrics(y_true, recursive))
    persistence_mask = np.isfinite(true_tws)
    if persistence_mask.any():
        print_metrics(
            "Persistence baseline",
            metrics(y_true[persistence_mask], true_tws[persistence_mask]),
        )
    return delta_weight


def make_submission(
    test: pd.DataFrame,
    prediction: np.ndarray,
    sample_path: Path | None,
    output_path: Path,
) -> pd.DataFrame:
    prediction_by_id = pd.Series(
        prediction, index=test[ID_COLUMN].astype(str), name=TARGET_COLUMN
    )

    if sample_path is not None:
        sample = read_csv(sample_path)
        require_columns(sample, [ID_COLUMN], "Sample submission")
        if sample[ID_COLUMN].duplicated().any():
            raise ValueError("Sample-submission IDs are not unique.")
        submission = sample.copy()
        submission[TARGET_COLUMN] = submission[ID_COLUMN].map(prediction_by_id)
        if submission[TARGET_COLUMN].isna().any():
            missing = int(submission[TARGET_COLUMN].isna().sum())
            raise ValueError(f"{missing} sample-submission IDs were absent from test data.")
        submission = submission[[ID_COLUMN, TARGET_COLUMN]]
    else:
        submission = pd.DataFrame(
            {ID_COLUMN: test[ID_COLUMN].to_numpy(), TARGET_COLUMN: prediction}
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission[TARGET_COLUMN] = submission[TARGET_COLUMN].astype(np.float32)
    submission.to_csv(output_path, index=False)
    print(f"Saved submission: {output_path.resolve()}")
    return submission


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    train_path = discover_csv(
        data_dir, args.train, ["Train.csv"], "Train", required=True
    )
    test_path = discover_csv(
        data_dir, args.test, ["Test.csv"], "Test", required=True
    )
    sample_path = discover_csv(
        data_dir,
        args.sample_submission,
        ["SampleSubmission.csv", "Sample_Submission.csv"],
        "Sample",
        required=False,
    )
    output_path = resolve_path(data_dir, args.output)
    if output_path is None:
        raise RuntimeError("Output path could not be resolved.")

    train = downcast_numeric(read_csv(train_path))
    test = downcast_numeric(read_csv(test_path))
    raw_features = validate_data(train, test)

    if args.skip_validation:
        delta_weight = 0.5 if args.delta_weight is None else args.delta_weight
    else:
        delta_weight = temporal_validation(train, test, raw_features, args)

    print("Training final models on all training rows...")
    final_bundle = fit_models(train, raw_features, args)
    test_prediction = sequential_predict(
        final_bundle, test, float(np.clip(delta_weight, 0.0, 1.0))
    )
    submission = make_submission(test, test_prediction, sample_path, output_path)
    print(submission.head())
    print("Prediction summary:")
    print(submission[TARGET_COLUMN].describe().to_string())


if __name__ == "__main__":
    main()
