"""Multinomial forecasts for the close on one specified trading day."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HORIZONS = (5, 10, 20)
THRESHOLDS = (5, 10)
MODEL_VERSION = "close-day-multinomial-v1"
# Compact fixed feature set known by the Taiwan close. Use the same set in
# research and production, without choosing features using the test years.
FEATURES = (
    "bias_ma20", "ret_5d", "ret_20d", "realized_vol_20d", "downside_vol_20d",
    "current_dd_60d", "tsmc_taiex_div_20d", "vix_level", "vix_chg_5d",
)


def _classes(close, horizon):
    future = close.shift(-horizon)
    # Compare price levels to include observations exactly at the barrier.
    return ((future <= close * 0.95).astype(int) +
            (future <= close * 0.90).astype(int)).where(future.notna())


def _fit(x, y):
    if len(y) < 252 or set(y.unique()) != {0, 1, 2}:
        return None
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=1000),
    ).fit(x, y.astype(int))


def build_close_horizon_forecast(close, features):
    close = close.astype(float)
    x = features.reindex(index=close.index, columns=FEATURES).replace([np.inf, -np.inf], np.nan)
    x = x.iloc[60:]
    positions = pd.Series(np.arange(len(close)), index=close.index)
    groups = {f"dd_{threshold}pct": {} for threshold in THRESHOLDS}
    for horizon in HORIZONS:
        y = _classes(close, horizon).reindex(x.index)
        matured = y.dropna()
        model = _fit(x.loc[matured.index], matured)
        probabilities = model.predict_proba(x.iloc[[-1]])[0] if model is not None else None
        observed = {threshold: [] for threshold in THRESHOLDS}
        predicted = {threshold: [] for threshold in THRESHOLDS}
        baseline = {threshold: [] for threshold in THRESHOLDS}
        for year in sorted(set(matured.index.year)):
            if year < 2019:
                continue
            dates = matured.index[matured.index.year == year]
            # A training label must reach its terminal close before the fold opens.
            training = matured[positions.loc[matured.index] + horizon < positions.loc[dates[0]]]
            fold = _fit(x.loc[training.index], training)
            if fold is None:
                continue
            scores = fold.predict_proba(x.loc[dates])
            for i, threshold in enumerate(THRESHOLDS, 1):
                observed[threshold].extend(matured.loc[dates].ge(i))
                predicted[threshold].extend(scores[:, i:].sum(axis=1))
                baseline[threshold].extend([float(training.ge(i).mean())] * len(dates))

        for i, threshold in enumerate(THRESHOLDS, 1):
            actual = np.asarray(observed[threshold], dtype=float)
            estimates = np.asarray(predicted[threshold], dtype=float)
            naive = np.asarray(baseline[threshold], dtype=float)
            p = round(float(probabilities[i:].sum()), 4) if probabilities is not None else None
            stats = None
            if len(actual):
                stats = {
                    "count": len(actual),
                    "events": int(actual.sum()),
                    "brier": round(float(np.mean((estimates - actual) ** 2)), 6),
                    "baseline_brier": round(float(np.mean((naive - actual) ** 2)), 6),
                }
            groups[f"dd_{threshold}pct"][f"{horizon}d"] = {
                "prob": round(float(matured.ge(i).mean()), 4) if len(matured) >= 252 else None,
                "status": "ok" if len(matured) >= 252 else "insufficient_samples",
                "candidate_prob": p,
                "oos": stats,
            }
    return {
        "target": "close_on_day",
        "model_version": "close-day-historical-frequency-v1",
        "candidate_model_version": MODEL_VERSION,
        "as_of": close.index[-1].date().isoformat(),
        "probabilities": groups,
    }
