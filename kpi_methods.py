import pandas as pd
import numpy as np

# ---------------------------------------------------------
# 1. BASIC SUMMARY
# ---------------------------------------------------------
def basic_summary(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()}
    }


# ---------------------------------------------------------
# 2. TREND ANALYSIS (SIMPLE LINEAR TREND ON FIRST NUMERIC COLUMN)
# ---------------------------------------------------------
def trend_analysis(df: pd.DataFrame) -> dict:
    numeric_df = df.select_dtypes(include=[np.number])

    if numeric_df.empty:
        return {"status": "no_numeric_columns"}

    col = numeric_df.columns[0]
    series = numeric_df[col].dropna()

    if len(series) < 3:
        return {"status": "not_enough_data", "column": col}

    x = np.arange(len(series))
    y = series.values

    # Simple linear regression (least squares)
    slope, intercept = np.polyfit(x, y, 1)

    return {
        "status": "ok",
        "column": col,
        "slope": float(slope),
        "intercept": float(intercept),
        "trend_direction": "upward" if slope > 0 else "downward" if slope < 0 else "flat"
    }


# ---------------------------------------------------------
# 3. FORECAST ANALYSIS (NAIVE FORECAST ON FIRST NUMERIC COLUMN)
# ---------------------------------------------------------
def forecast_analysis(df: pd.DataFrame, periods: int = 5) -> dict:
    numeric_df = df.select_dtypes(include=[np.number])

    if numeric_df.empty:
        return {"status": "no_numeric_columns"}

    col = numeric_df.columns[0]
    series = numeric_df[col].dropna()

    if len(series) == 0:
        return {"status": "no_data", "column": col}

    last_value = float(series.iloc[-1])
    forecast_values = [last_value for _ in range(periods)]

    return {
        "status": "ok",
        "column": col,
        "last_observed": last_value,
        "forecast_periods": periods,
        "forecast_values": forecast_values
    }


# ---------------------------------------------------------
# 4. VOLATILITY ANALYSIS (STD DEV / MEAN)
# ---------------------------------------------------------
def volatility_analysis(df: pd.DataFrame) -> dict:
    numeric_df = df.select_dtypes(include=[np.number])

    if numeric_df.empty:
        return {"status": "no_numeric_columns"}

    vol = {}
    for col in numeric_df.columns:
        series = numeric_df[col].dropna()
        if len(series) == 0:
            continue
        mean = series.mean()
        std = series.std(ddof=0)
        vol[col] = {
            "mean": float(mean),
            "std_dev": float(std),
            "volatility_ratio": float(std / mean) if mean != 0 else None
        }

    return {
        "status": "ok",
        "columns": vol
    }


# ---------------------------------------------------------
# 5. OUTLIER DETECTION (Z-SCORE)
# ---------------------------------------------------------
def outlier_detection(df: pd.DataFrame) -> dict:
    numeric_df = df.select_dtypes(include=[np.number])

    if numeric_df.empty:
        return {"status": "no_numeric_columns"}

    zscores = (numeric_df - numeric_df.mean()) / numeric_df.std(ddof=0)
    outlier_mask = (zscores.abs() > 3)

    outliers_per_column = outlier_mask.sum().to_dict()
    total_outliers = int(outlier_mask.sum().sum())

    return {
        "status": "ok",
        "total_outliers": total_outliers,
        "columns": outliers_per_column
    }


# ---------------------------------------------------------
# 6. DATA QUALITY ANALYSIS (MISSING, ZERO, NEGATIVE)
# ---------------------------------------------------------
def data_quality_analysis(df: pd.DataFrame) -> dict:
    numeric_df = df.select_dtypes(include=[np.number])

    quality = {}
    for col in df.columns:
        col_series = df[col]
        quality[col] = {
            "missing": int(col_series.isna().sum()),
            "unique_values": int(col_series.nunique(dropna=True))
        }

    numeric_quality = {}
    for col in numeric_df.columns:
        series = numeric_df[col]
        numeric_quality[col] = {
            "zeros": int((series == 0).sum()),
            "negatives": int((series < 0).sum())
        }

    return {
        "overall": quality,
        "numeric_only": numeric_quality
    }


# ---------------------------------------------------------
# 7. UNIQUENESS ANALYSIS (KEY-LIKE COLUMNS)
# ---------------------------------------------------------
def uniqueness_analysis(df: pd.DataFrame) -> dict:
    uniqueness = {}
    row_count = len(df)

    for col in df.columns:
        unique_count = df[col].nunique(dropna=True)
        uniqueness[col] = {
            "unique_values": int(unique_count),
            "is_potential_key": bool(unique_count == row_count)
        }

    return {
        "rows": int(row_count),
        "columns": uniqueness
    }


# ---------------------------------------------------------
# 8. DRIVER ANALYSIS (CORRELATION TO FIRST NUMERIC COLUMN)
# ---------------------------------------------------------
def driver_analysis(df: pd.DataFrame) -> dict:
    numeric_df = df.select_dtypes(include=[np.number])

    if numeric_df.shape[1] < 2:
        return {"status": "not_enough_numeric_columns"}

    target = numeric_df.columns[0]
    corr = numeric_df.corr()[target].drop(labels=[target])

    return {
        "status": "ok",
        "target": target,
        "drivers": corr.sort_values(ascending=False).to_dict()
    }


# ---------------------------------------------------------
# 9. MODERN LANGUAGE HELP (PLACEHOLDER SUMMARY)
# ---------------------------------------------------------
def modern_language_help(df: pd.DataFrame) -> dict:
    return {
        "summary": (
            "This dataset has "
            f"{len(df)} rows and {len(df.columns)} columns. "
            "Numeric columns have been analysed for trends, volatility, outliers, "
            "and potential drivers. Use these insights to guide KPI storytelling."
        )
    }