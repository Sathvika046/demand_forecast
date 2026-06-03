from fastapi import APIRouter, HTTPException
import pandas as pd
import numpy as np
import joblib, os
from pathlib import Path
from .upload import _build_and_train   # reuse the full pipeline

router = APIRouter(prefix="/api", tags=["simulate"])

BASE_DIR   = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "demand_model.pkl"
DATA_PATH  = BASE_DIR / "data"  / "training_data.csv"

os.makedirs(BASE_DIR / "model", exist_ok=True)
os.makedirs(BASE_DIR / "data",  exist_ok=True)


@router.post("/simulate")
async def simulate_data(months: int = 36):
    try:
        np.random.seed(42)
        dates = pd.date_range("2022-01-01", periods=months * 30, freq="D")
        n     = len(dates)

        trend         = np.linspace(80, 190, n)
        weekday_pat   = np.array([1.0, 1.0, 1.1, 1.15, 1.25, 1.45, 1.35])
        weekly_effect = np.array([weekday_pat[d] for d in dates.dayofweek])
        monthly_pat   = np.array([0.85, 0.88, 0.95, 1.00, 1.05, 1.10,
                                   1.15, 1.12, 1.08, 1.05, 1.18, 1.30])
        monthly_effect = np.array([monthly_pat[m - 1] for m in dates.month])
        holidays = {
            "2022-01-26","2022-08-15","2022-10-02","2022-10-24","2022-12-25",
            "2023-01-26","2023-08-15","2023-10-02","2023-11-12","2023-12-25",
            "2024-01-26","2024-08-15","2024-10-02","2024-11-01","2024-12-25",
        }
        holiday_effect = np.array([1.35 if str(d.date()) in holidays else 1.0 for d in dates])
        orders = np.clip(
            np.round(trend * weekly_effect * monthly_effect * holiday_effect + np.random.normal(0, 8, n)),
            20, None,
        ).astype(float)

        df_raw = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "orders": orders})
        model_data, df = _build_and_train(df_raw)

        ti = model_data["training_info"]
        mt = model_data["metrics"]
        return {
            "success": True,
            "message": f"✅ Simulated {len(df)} days of restaurant data & model trained",
            "data": {
                "days_loaded":    ti["days_trained"],
                "date_range":     ti["date_range"],
                "metrics":        {"MAE": mt["MAE"], "RMSE": mt["RMSE"], "MAPE": f"{mt['MAPE']}%", "R2": mt["R2"]},
                "demand_summary": {
                    "avg_daily_orders": ti["avg_daily_orders"],
                    "max_daily_orders": ti["max_daily_orders"],
                    "weekend_lift_pct": ti["weekend_lift_pct"],
                    "peak_day":   ti["peak_day"],
                    "peak_month": ti["peak_month"],
                },
                "best_model": model_data.get("best_model", "Prophet"),
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Simulation error: {str(e)}")
