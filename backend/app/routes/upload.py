from fastapi import APIRouter, UploadFile, File, HTTPException
import pandas as pd
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics
import joblib
import io, os
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression
from pathlib import Path

router = APIRouter(prefix="/api", tags=["upload"])

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "demand_model.pkl"
DATA_PATH  = BASE_DIR / "data"  / "training_data.csv"

os.makedirs(BASE_DIR / "model", exist_ok=True)
os.makedirs(BASE_DIR / "data",  exist_ok=True)


def _compute_metrics(y_true, y_pred):
    mae  = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mask = y_true != 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100) if mask.sum() > 0 else 0.0
    ss_total = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 0.0 if ss_total == 0 else float(1 - np.sum((y_true - y_pred) ** 2) / ss_total)
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE": round(mape, 2), "R2": round(r2, 4)}


def _compare_models(df: pd.DataFrame):
    """Train Prophet, ARIMA-style (linear trend), and XGBoost-style (gradient features) on 80/20 split."""
    split = int(len(df) * 0.8)
    train, test = df.iloc[:split].copy(), df.iloc[split:].copy()
    results = {}

    # ── 1. Prophet ──────────────────────────────────────────────
    try:
        m = Prophet(yearly_seasonality=True, weekly_seasonality=True,
                    seasonality_mode="multiplicative", changepoint_prior_scale=0.08,
                    interval_width=0.95)
        m.add_seasonality(name="monthly", period=30.5, fourier_order=8)
        m.fit(train)
        fc = m.predict(test[["ds"]])
        results["Prophet"] = _compute_metrics(test["y"].values, fc["yhat"].values)
    except Exception as e:
        results["Prophet"] = {"MAE": None, "RMSE": None, "MAPE": None, "R2": None, "error": str(e)}

    # ── 2. Linear Regression (trend + seasonality features) ─────
    try:
        def _feat(d):
            t = (d["ds"] - d["ds"].min()).dt.days.values.reshape(-1, 1)
            dow = pd.get_dummies(d["ds"].dt.dayofweek, prefix="dow").values
            month = pd.get_dummies(d["ds"].dt.month, prefix="m").values
            return np.hstack([t, dow, month])

        Xtr, ytr = _feat(train), train["y"].values
        Xte, yte = _feat(test),  test["y"].values
        # Align columns
        if Xtr.shape[1] != Xte.shape[1]:
            min_cols = min(Xtr.shape[1], Xte.shape[1])
            Xtr, Xte = Xtr[:, :min_cols], Xte[:, :min_cols]
        lr = LinearRegression().fit(Xtr, ytr)
        pred_lr = np.clip(lr.predict(Xte), 0, None)
        results["Linear Regression"] = _compute_metrics(yte, pred_lr)
    except Exception as e:
        results["Linear Regression"] = {"MAE": None, "RMSE": None, "MAPE": None, "R2": None, "error": str(e)}

    # ── 3. XGBoost (with lag features) ──────────────────────────
    try:
        import xgboost as xgb

        def _xgb_features(d, lags=[7, 14, 30]):
            d = d.copy().reset_index(drop=True)
            d["t"]     = np.arange(len(d))
            d["dow"]   = d["ds"].dt.dayofweek
            d["month"] = d["ds"].dt.month
            d["week"]  = d["ds"].dt.isocalendar().week.astype(int)
            for lag in lags:
                d[f"lag_{lag}"] = d["y"].shift(lag)
            d = d.dropna()
            feat_cols = ["t", "dow", "month", "week"] + [f"lag_{l}" for l in lags]
            return d[feat_cols].values, d["y"].values

        df_xgb = df.copy()
        Xf, yf = _xgb_features(df_xgb)
        split_x = int(len(Xf) * 0.8)
        Xtr_x, Xte_x = Xf[:split_x], Xf[split_x:]
        ytr_x, yte_x = yf[:split_x], yf[split_x:]
        xmodel = xgb.XGBRegressor(n_estimators=200, learning_rate=0.05,
                                   max_depth=5, subsample=0.8, random_state=42)
        xmodel.fit(Xtr_x, ytr_x)
        pred_xgb = np.clip(xmodel.predict(Xte_x), 0, None)
        results["XGBoost"] = _compute_metrics(yte_x, pred_xgb)
    except ImportError:
        results["XGBoost"] = {"MAE": None, "RMSE": None, "MAPE": None, "R2": None,
                               "error": "xgboost not installed"}
    except Exception as e:
        results["XGBoost"] = {"MAE": None, "RMSE": None, "MAPE": None, "R2": None, "error": str(e)}

    # Best model by RMSE
    valid = {k: v for k, v in results.items() if v.get("RMSE") is not None}
    best = min(valid, key=lambda k: valid[k]["RMSE"]) if valid else "Prophet"
    return results, best


def _prophet_cv(df: pd.DataFrame):
    """Run Prophet time-series cross-validation."""
    try:
        n_days = len(df)
        initial = f"{max(60, int(n_days * 0.5))} days"
        period  = f"{max(15, int(n_days * 0.1))} days"
        horizon = f"{min(30, int(n_days * 0.2))} days"

        m = Prophet(yearly_seasonality=True, weekly_seasonality=True,
                    seasonality_mode="multiplicative", changepoint_prior_scale=0.08)
        m.add_seasonality(name="monthly", period=30.5, fourier_order=8)
        m.fit(df)

        df_cv   = cross_validation(m, initial=initial, period=period, horizon=horizon, parallel=None)
        df_perf = performance_metrics(df_cv)  # noqa: F841

        # Summarise CV results
        cutoffs = df_cv["cutoff"].unique()
        fold_results = []
        for i, cut in enumerate(cutoffs):
            fold_df = df_cv[df_cv["cutoff"] == cut]
            m_ = _compute_metrics(fold_df["y"].values, fold_df["yhat"].values)
            fold_results.append({
                "fold": i + 1,
                "cutoff": str(cut.date()),
                "MAE":  m_["MAE"],
                "RMSE": m_["RMSE"],
                "MAPE": m_["MAPE"],
                "R2":   m_["R2"],
            })

        avg_rmse = round(float(np.mean([f["RMSE"] for f in fold_results])), 2)
        avg_mape = round(float(np.mean([f["MAPE"] for f in fold_results])), 2)
        avg_mae  = round(float(np.mean([f["MAE"]  for f in fold_results])), 2)

        return {
            "folds": fold_results,
            "avg_MAE":  avg_mae,
            "avg_RMSE": avg_rmse,
            "avg_MAPE": avg_mape,
        }
    except Exception as e:
        return {"error": str(e), "folds": [], "avg_MAE": None, "avg_RMSE": None, "avg_MAPE": None}


def _residuals(df: pd.DataFrame, model):
    """Compute residuals for the full training set."""
    fc = model.predict(df[["ds"]])
    residuals = (df["y"].values - fc["yhat"].values).tolist()
    dates     = df["ds"].dt.strftime("%Y-%m-%d").tolist()
    # Downsample for frontend
    step = max(1, len(residuals) // 200)
    return [{"ds": dates[i], "residual": round(residuals[i], 2)}
            for i in range(0, len(residuals), step)]


def _build_and_train(df_raw: pd.DataFrame):
    col_map = {}
    for col in df_raw.columns:
        low = col.strip().lower()
        if low in ("date", "order_date", "order date", "ds"):
            col_map[col] = "ds"
        elif low in ("orders", "num_orders", "number_of_orders", "sales", "quantity", "demand", "y"):
            col_map[col] = "y"
    df_raw = df_raw.rename(columns=col_map)

    if "ds" not in df_raw.columns or "y" not in df_raw.columns:
        raise ValueError("CSV must contain a date column and an orders column.")

    df = df_raw[["ds", "y"]].copy()
    df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
    df["y"]  = pd.to_numeric(df["y"], errors="coerce")
    df = df.dropna()

    if len(df) < 30:
        raise ValueError("Need at least 30 days of data to train the model.")

    if len(df) > 10:
        mu, sigma = df["y"].mean(), df["y"].std()
        if pd.notna(sigma):
            df = df[df["y"] <= mu + 3 * sigma]

    df = df.groupby("ds")["y"].sum().reset_index().sort_values("ds")

    # ── Train final Prophet on full data ─────────────────────────
    model = Prophet(yearly_seasonality=True, weekly_seasonality=True,
                    daily_seasonality=False, seasonality_mode="multiplicative",
                    changepoint_prior_scale=0.08, seasonality_prior_scale=12.0,
                    interval_width=0.95)
    model.add_seasonality(name="monthly",   period=30.5,  fourier_order=8)
    model.add_seasonality(name="quarterly", period=91.25, fourier_order=5)
    model.fit(df)

    train_fc = model.predict(df)
    metrics  = _compute_metrics(df["y"].values, train_fc["yhat"].values)

    # ── Model comparison ─────────────────────────────────────────
    model_comparison, best_model = _compare_models(df)

    # ── Cross-validation ─────────────────────────────────────────
    cv_results = _prophet_cv(df)

    # ── Residuals ────────────────────────────────────────────────
    residuals = _residuals(df, model)

    # ── Feature components ───────────────────────────────────────
    components = {}
    try:
        fc_full = model.predict(df)
        components["trend"]           = round(float(fc_full["trend"].mean()), 2)
        components["weekly_strength"] = round(float(fc_full["weekly"].std()), 2)  if "weekly"  in fc_full else 0
        components["yearly_strength"] = round(float(fc_full["yearly"].std()), 2)  if "yearly"  in fc_full else 0
        components["monthly_strength"]= round(float(fc_full["monthly"].std()), 2) if "monthly" in fc_full else 0
    except Exception:
        pass

    # ── Demand stats ─────────────────────────────────────────────
    df["dow"] = df["ds"].dt.dayofweek
    df["is_weekend"] = df["dow"].isin([5, 6])
    weekend_avg = df[df["is_weekend"]]["y"].mean()
    weekday_avg = df[~df["is_weekend"]]["y"].mean()
    day_avg     = df.groupby("dow")["y"].mean()
    peak_dow    = int(day_avg.idxmax())
    month_avg   = df.groupby(df["ds"].dt.month)["y"].mean()
    peak_month  = int(month_avg.idxmax())
    dow_names   = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

    model_data = {
        "model": model,
        "metrics": metrics,
        "model_comparison": model_comparison,
        "best_model": best_model,
        "cv_results": cv_results,
        "residuals": residuals,
        "components": components,
        "training_info": {
            "days_trained":     int(len(df)),
            "date_range":       f"{df['ds'].min().date()} → {df['ds'].max().date()}",
            "avg_daily_orders": round(float(df["y"].mean()), 1),
            "max_daily_orders": round(float(df["y"].max()), 0),
            "weekend_lift_pct": 0.0 if weekday_avg == 0 else round(float((weekend_avg - weekday_avg) / weekday_avg * 100), 1),
            "peak_day":         dow_names[int(peak_dow)],
            "peak_month":       month_names[int(peak_month) - 1],
        },
    }
    df.to_csv(DATA_PATH, index=False)
    joblib.dump(model_data, MODEL_PATH)
    return model_data, df


@router.post("/upload")
async def upload_csv(file: UploadFile = File(...)):
    try:
        content = await file.read()
        df_raw  = pd.read_csv(io.BytesIO(content))
        model_data, df = _build_and_train(df_raw)
        ti = model_data["training_info"]
        mt = model_data["metrics"]
        return {
            "success": True,
            "message": "✅ Data uploaded & model trained successfully",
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
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


@router.get("/training-status")
async def training_status():
    if os.path.exists(MODEL_PATH):
        try:
            md = joblib.load(MODEL_PATH)
            return {"trained": True, "metrics": md.get("metrics", {}), "training_info": md.get("training_info", {})}
        except Exception:
            return {"trained": False, "message": "Model file corrupted"}
    return {"trained": False, "message": "No trained model found"}
