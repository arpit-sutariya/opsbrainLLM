"""Statistical analysis tools: regression, clustering, hypothesis testing."""

import json
import pandas as pd
import numpy as np
from langchain_core.tools import tool
from tools.db_tools import get_engine


@tool
def run_linear_regression(table: str, x_col: str, y_col: str) -> str:
    """Run linear regression between two columns and return coefficients, R², and p-value."""
    try:
        from sklearn.linear_model import LinearRegression
        from scipy import stats

        df = pd.read_sql(f"SELECT {x_col}, {y_col} FROM {table}", get_engine())
        df = df.dropna()

        X = df[[x_col]].values
        y = df[y_col].values

        model = LinearRegression().fit(X, y)
        y_pred = model.predict(X)

        # Scipy for p-value
        slope, intercept, r_value, p_value, std_err = stats.linregress(X.flatten(), y)

        return json.dumps({
            "slope": round(float(slope), 4),
            "intercept": round(float(intercept), 4),
            "r_squared": round(float(r_value ** 2), 4),
            "p_value": round(float(p_value), 6),
            "std_error": round(float(std_err), 4),
            "interpretation": f"{'Statistically significant' if p_value < 0.05 else 'Not statistically significant'} relationship (p={p_value:.4f})"
        })
    except Exception as e:
        return json.dumps({"error": str(e)})


@tool
def run_clustering(table: str, feature_columns: str, n_clusters: int = 3) -> str:
    """Run K-Means clustering on specified columns. feature_columns should be comma-separated."""
    try:
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler

        cols = [c.strip() for c in feature_columns.split(",")]
        df = pd.read_sql(f"SELECT {', '.join(cols)} FROM {table}", get_engine())
        df = df.dropna()

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df[cols])

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        df["cluster"] = kmeans.fit_predict(X_scaled)

        # Cluster summary
        summary = df.groupby("cluster")[cols].agg(["mean", "count"]).round(2)

        return json.dumps({
            "n_clusters": n_clusters,
            "inertia": round(float(kmeans.inertia_), 2),
            "cluster_centers": scaler.inverse_transform(kmeans.cluster_centers_).round(2).tolist(),
            "cluster_sizes": df["cluster"].value_counts().to_dict(),
            "features_used": cols,
        })
    except Exception as e:
        return json.dumps({"error": str(e)})


@tool
def run_hypothesis_test(table: str, column: str, group_column: str) -> str:
    """Run an ANOVA or t-test to compare a numeric column across groups."""
    try:
        from scipy import stats

        df = pd.read_sql(f"SELECT {column}, {group_column} FROM {table}", get_engine())
        df = df.dropna()

        groups = [group[column].values for name, group in df.groupby(group_column)]

        if len(groups) == 2:
            stat, p_value = stats.ttest_ind(groups[0], groups[1])
            test_name = "Independent t-test"
        else:
            stat, p_value = stats.f_oneway(*groups)
            test_name = "One-way ANOVA"

        group_means = df.groupby(group_column)[column].agg(["mean", "std", "count"]).round(3)

        return json.dumps({
            "test": test_name,
            "statistic": round(float(stat), 4),
            "p_value": round(float(p_value), 6),
            "significant": p_value < 0.05,
            "group_stats": group_means.to_dict(),
            "interpretation": f"{'Significant' if p_value < 0.05 else 'No significant'} difference between groups (p={p_value:.4f})"
        })
    except Exception as e:
        return json.dumps({"error": str(e)})


@tool
def compute_correlation_matrix(table: str, columns: str) -> str:
    """Compute correlation matrix for specified columns. Columns should be comma-separated."""
    try:
        cols = [c.strip() for c in columns.split(",")]
        df = pd.read_sql(f"SELECT {', '.join(cols)} FROM {table}", get_engine())
        corr = df[cols].corr().round(3)
        return json.dumps({
            "correlation_matrix": corr.to_dict(),
            "strong_correlations": [
                {"pair": f"{c1} vs {c2}", "r": round(float(corr.loc[c1, c2]), 3)}
                for i, c1 in enumerate(cols) for c2 in cols[i + 1:]
                if abs(corr.loc[c1, c2]) > 0.5
            ]
        })
    except Exception as e:
        return json.dumps({"error": str(e)})
