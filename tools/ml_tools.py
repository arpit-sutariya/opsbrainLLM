"""ML prediction tools: time series forecasting, anomaly detection, defect classification."""

import json
import pandas as pd
import numpy as np
from langchain_core.tools import tool
from tools.db_tools import get_engine


@tool
def forecast_time_series(table: str, date_col: str, value_col: str, periods: int = 30) -> str:
    """Forecast a time series using exponential smoothing. Returns predicted values."""
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        df = pd.read_sql(f"SELECT {date_col}, {value_col} FROM {table} ORDER BY {date_col}", get_engine())
        df[date_col] = pd.to_datetime(df[date_col])
        ts = df.set_index(date_col)[value_col].resample("D").mean().dropna()

        if len(ts) < 14:
            return json.dumps({"error": "Need at least 14 data points for forecasting."})

        model = ExponentialSmoothing(ts, trend="add", seasonal=None, initialization_method="estimated")
        fitted = model.fit()
        forecast = fitted.forecast(periods)

        return json.dumps({
            "forecast_periods": periods,
            "predictions": [
                {"date": str(date.date()), "predicted_value": round(float(val), 2)}
                for date, val in forecast.items()
            ],
            "model": "Holt-Winters Exponential Smoothing",
            "aic": round(float(fitted.aic), 2),
            "historical_mean": round(float(ts.mean()), 2),
            "forecast_mean": round(float(forecast.mean()), 2),
        })
    except Exception as e:
        return json.dumps({"error": str(e)})


@tool
def detect_anomalies(table: str, columns: str, contamination: float = 0.05) -> str:
    """Detect anomalies in manufacturing data using Isolation Forest. Columns: comma-separated."""
    try:
        from sklearn.ensemble import IsolationForest
        from sklearn.preprocessing import StandardScaler

        cols = [c.strip() for c in columns.split(",")]
        df = pd.read_sql(f"SELECT * FROM {table}", get_engine())
        df_features = df[cols].dropna()

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df_features)

        iso = IsolationForest(contamination=contamination, random_state=42)
        predictions = iso.fit_predict(X_scaled)

        anomaly_mask = predictions == -1
        n_anomalies = int(anomaly_mask.sum())

        anomaly_stats = df_features[anomaly_mask].describe().round(2)
        normal_stats = df_features[~anomaly_mask].describe().round(2)

        return json.dumps({
            "total_records": len(df_features),
            "anomalies_detected": n_anomalies,
            "anomaly_rate": round(n_anomalies / len(df_features) * 100, 2),
            "anomaly_summary": anomaly_stats.loc[["mean", "std"]].to_dict(),
            "normal_summary": normal_stats.loc[["mean", "std"]].to_dict(),
            "features_used": cols,
        })
    except Exception as e:
        return json.dumps({"error": str(e)})


@tool
def predict_defects(table: str, feature_columns: str, target_column: str = "defect_flag") -> str:
    """Train a Random Forest classifier to predict defects and return feature importances."""
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import cross_val_score
        from sklearn.preprocessing import StandardScaler

        cols = [c.strip() for c in feature_columns.split(",")]
        df = pd.read_sql(f"SELECT {', '.join(cols)}, {target_column} FROM {table}", get_engine())
        df = df.dropna()

        X = df[cols]
        y = df[target_column]

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = RandomForestClassifier(n_estimators=100, random_state=42)
        cv_scores = cross_val_score(model, X_scaled, y, cv=5, scoring="f1")

        model.fit(X_scaled, y)
        importances = dict(zip(cols, [round(float(i), 4) for i in model.feature_importances_]))
        sorted_importances = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))

        return json.dumps({
            "model": "Random Forest Classifier",
            "cv_f1_mean": round(float(cv_scores.mean()), 4),
            "cv_f1_std": round(float(cv_scores.std()), 4),
            "feature_importances": sorted_importances,
            "class_distribution": y.value_counts().to_dict(),
            "top_predictor": list(sorted_importances.keys())[0],
        })
    except Exception as e:
        return json.dumps({"error": str(e)})
