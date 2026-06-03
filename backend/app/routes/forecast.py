from fastapi import APIRouter, HTTPException, Query
import joblib, os
import numpy as np
from pathlib import Path

router = APIRouter(prefix="/api", tags=["forecast"])

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "demand_model.pkl"


def _load_model():
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(
            status_code=400,
            detail="No trained model found. Please upload data or use simulated data first.",
        )
    return joblib.load(MODEL_PATH)


@router.get("/forecast")
async def get_forecast(days: int = Query(30, ge=1, le=365)):
    model_data = _load_model()
    model = model_data["model"]

    future   = model.make_future_dataframe(periods=days)
    try:
        forecast = model.predict(future)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Forecast failed: {str(e)}")
    fc_tail  = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(days)

    result = []
    for _, row in fc_tail.iterrows():
        result.append({
            "ds":         row["ds"].strftime("%Y-%m-%d"),
            "yhat":       round(float(max(0, row["yhat"])), 1),
            "yhat_lower": round(float(max(0, row["yhat_lower"])), 1),
            "yhat_upper": round(float(max(0, row["yhat_upper"])), 1),
            "day_name":   row["ds"].day_name(),
            "is_weekend": bool(row["ds"].dayofweek >= 5),
        })

    yhats = [r["yhat"] for r in result]
    total = float(sum(yhats))
    avg   = float(sum(yhats) / len(yhats))
    peak  = max(result, key=lambda r: r["yhat"])
    dip   = min(result, key=lambda r: r["yhat"])

    if len(result) >= 14:
        first_week_avg = sum([r["yhat"] for r in result[:7]]) / 7
        last_week_avg  = sum([r["yhat"] for r in result[-7:]]) / 7
        if first_week_avg == 0:
            growth = 0.0
        else:
            growth = round((last_week_avg - first_week_avg) / first_week_avg * 100, 1)
    else:
        growth = 0.0

    return {
        "success":  True,
        "forecast": result,
        "insights": {
            "total_predicted_orders": round(total, 0),
            "avg_daily_orders":       round(avg, 1),
            "peak_day":  {"date": peak["ds"], "orders": peak["yhat"]},
            "lowest_day": {"date": dip["ds"],  "orders": dip["yhat"]},
            "forecast_growth_pct": float(growth),
            "confidence_interval":  "95%",
        },
        "model_metrics": model_data.get("metrics", {}),
    }


@router.get("/forecast/weekly-summary")
async def weekly_summary(days: int = 90):
    """Aggregated weekly demand summary for planning."""
    model_data = _load_model()
    model = model_data["model"]

    future   = model.make_future_dataframe(periods=days)
    forecast = model.predict(future)
    fc_tail  = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(days).copy()
    fc_tail["week"] = fc_tail["ds"].dt.to_period("W").astype(str)

    weeks = []
    for week, grp in fc_tail.groupby("week"):
        weeks.append({
            "week":             week,
            "total_orders":     round(grp["yhat"].sum(), 0),
            "avg_daily_orders": round(grp["yhat"].mean(), 1),
            "peak_day":         grp.loc[grp["yhat"].idxmax(), "ds"].strftime("%Y-%m-%d"),
            "days_in_week":     len(grp),
        })

    return {"success": True, "weekly_summary": weeks}


@router.get("/forecast/monthly-summary")
async def monthly_summary(days: int = 90):
    """Aggregated monthly demand summary."""
    model_data = _load_model()
    model = model_data["model"]

    future   = model.make_future_dataframe(periods=days)
    forecast = model.predict(future)
    fc_tail  = forecast[["ds", "yhat"]].tail(days).copy()
    fc_tail["month"] = fc_tail["ds"].dt.to_period("M").astype(str)

    months = []
    for month, grp in fc_tail.groupby("month"):
        months.append({
            "month":            month,
            "total_orders":     round(grp["yhat"].sum(), 0),
            "avg_daily_orders": round(grp["yhat"].mean(), 1),
            "days_in_month":    len(grp),
        })

    return {"success": True, "monthly_summary": months}
