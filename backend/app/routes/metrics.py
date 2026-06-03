from fastapi import APIRouter, HTTPException
import joblib, os
import pandas as pd
import numpy as np
from pathlib import Path

router = APIRouter(prefix="/api", tags=["metrics"])

BASE_DIR   = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "demand_model.pkl"
DATA_PATH  = BASE_DIR / "data"  / "training_data.csv"


@router.get("/metrics")
async def get_metrics():
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(status_code=400, detail="No trained model found.")
    md = joblib.load(MODEL_PATH)
    return {"success": True, "metrics": md.get("metrics", {}), "training_info": md.get("training_info", {})}


@router.get("/ml-report")
async def get_ml_report():
    """Return full ML report: model comparison, CV scores, residuals, feature components."""
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(status_code=400, detail="No trained model found.")
    md = joblib.load(MODEL_PATH)
    return {
        "success":          True,
        "metrics":          md.get("metrics", {}),
        "model_comparison": md.get("model_comparison", {}),
        "best_model":       md.get("best_model", "Prophet"),
        "cv_results":       md.get("cv_results", {}),
        "residuals":        md.get("residuals", []),
        "components":       md.get("components", {}),
        "training_info":    md.get("training_info", {}),
    }


@router.get("/eda")
async def get_eda():
    if not os.path.exists(DATA_PATH):
        raise HTTPException(status_code=400, detail="No training data found.")

    df = pd.read_csv(DATA_PATH, parse_dates=["ds"])
    df["dow"]        = df["ds"].dt.dayofweek
    df["month"]      = df["ds"].dt.month
    df["is_weekend"] = df["dow"].isin([5, 6])

    dow_names   = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

    daily_trend = (
        df[["ds","y"]].iloc[::max(1, len(df)//200)]
        .assign(ds=lambda d: d["ds"].dt.strftime("%Y-%m-%d"))
        .rename(columns={"y": "orders"})
        .to_dict(orient="records")
    )

    by_dow   = [{"day": dow_names[i],   "avg_orders": round(float(df[df["dow"]==i]["y"].mean()), 1)} for i in range(7)]
    by_month = [{"month_name": month_names[i-1], "avg_orders": round(float(df[df["month"]==i]["y"].mean()), 1)} for i in range(1, 13)]

    weekend_avg = float(df[df["is_weekend"]]["y"].mean())
    weekday_avg = float(df[~df["is_weekend"]]["y"].mean())

    return {
        "success":        True,
        "daily_trend":    daily_trend,
        "by_day_of_week": by_dow,
        "by_month":       by_month,
        "summary": {
            "total_days":   int(len(df)),
            "avg_orders":   round(float(df["y"].mean()), 1),
            "max_orders":   round(float(df["y"].max()), 0),
            "min_orders":   round(float(df["y"].min()), 0),
            "std_orders":   round(float(df["y"].std()), 1),
            "weekend_avg":  round(weekend_avg, 1),
            "weekday_avg":  round(weekday_avg, 1),
            "weekend_lift": 0.0 if weekday_avg == 0 else round((weekend_avg - weekday_avg) / weekday_avg * 100, 1),
        },
    }


@router.get("/health")
async def health():
    return {"status": "healthy", "model_trained": os.path.exists(MODEL_PATH), "data_loaded": os.path.exists(DATA_PATH)}
