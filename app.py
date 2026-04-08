from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import io
import os

from kpi_methods import (
    basic_summary,
    trend_analysis,
    forecast_analysis,
    volatility_analysis,
    outlier_detection,
    data_quality_analysis,
    uniqueness_analysis,
    driver_analysis,
    modern_language_help,
)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # later: ["https://bgnveranda.com"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def load_dataframe(file: UploadFile) -> pd.DataFrame:
    contents = file.file.read()
    filename = file.filename.lower()

    if filename.endswith(".csv"):
        return pd.read_csv(io.BytesIO(contents))
    elif filename.endswith(".xlsx") or filename.endswith(".xls"):
        return pd.read_excel(io.BytesIO(contents))
    else:
        raise ValueError("Unsupported file type. Please upload a CSV or Excel file.")


@app.post("/analyse")
async def analyse_file(file: UploadFile = File(...)):
    try:
        df = load_dataframe(file)

        summary = basic_summary(df)
        trend = trend_analysis(df)
        forecast = forecast_analysis(df)
        volatility = volatility_analysis(df)
        outliers = outlier_detection(df)
        quality = data_quality_analysis(df)
        uniqueness = uniqueness_analysis(df)
        drivers = driver_analysis(df)
        language = modern_language_help(df)

        return {
            "summary": summary,
            "trend_analysis": trend,
            "forecast_analysis": forecast,
            "volatility_analysis": volatility,
            "outlier_detection": outliers,
            "data_quality": quality,
            "uniqueness": uniqueness,
            "driver_analysis": drivers,
            "modern_language_help": language,
            "upgrade": "Unlock more KPI methods, visualisations, and exportable reports with MXDataKPI Pro."
        }

    except Exception as e:
        return {"error": f"Failed to process file: {str(e)}"}