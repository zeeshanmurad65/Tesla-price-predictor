from collections import deque
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Tesla Predictor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] ,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODELS_DIR = Path(__file__).resolve().parent.parent / "Models"

# Check these file names against your Models folder exactly (Linux is case sensitive)
models = {
    "xgboost": joblib.load(MODELS_DIR / "Xgb_model.pkl"),
    "lightgbm": joblib.load(MODELS_DIR / "Lgb_model.pkl"),
}

FEATURES = [
    "ret_lag_1", "ret_lag_2", "ret_lag_3", "ret_lag_5",
    "ma_5_ratio", "ma_20_ratio", "vol_5", "volume_change",
    "intraday_range", "day_of_week", "rsi_14",
]

history_buffer = deque(maxlen=40)


def load_seed_history():
    seed_path = MODELS_DIR / "seed_history.csv"
    if not seed_path.exists():
        return
    seed = pd.read_csv(seed_path, parse_dates=["Date"]).sort_values("Date")
    for _, row in seed.tail(40).iterrows():
        history_buffer.append({
            "Date": row["Date"],
            "Open": row["Open"], "High": row["High"], "Low": row["Low"],
            "Close": row["Close"], "Volume": row["Volume"],
        })


load_seed_history()


class Tesla(BaseModel):
    Open: float = Field(default=250.0, gt=0)
    High: float = Field(default=256.4, gt=0)
    Low: float = Field(default=248.1, gt=0)
    Close: float = Field(default=254.2, gt=0)
    Volume: float = Field(default=84500000.0, ge=0)
    Date: str | None = None
    model_type: Literal["xgboost", "lightgbm"] = "xgboost"


@app.get("/")
def home_page():
    return {"Hello": "Welcome to Tesla Predictor", "history_rows": len(history_buffer)}


def engineer_features(pred: Tesla) -> pd.DataFrame:
    if len(history_buffer) < 21:
        raise HTTPException(
            status_code=503,
            detail="Not enough history. Add Models/seed_history.csv with at least 30 days.",
        )

    try:
      date = pd.to_datetime(pred.Date) if pred.Date else pd.Timestamp.now().normalize()
    except Exception:
      date = pd.Timestamp.now().normalize()
    rows = list(history_buffer) + [{
        "Date": date, "Open": pred.Open, "High": pred.High, "Low": pred.Low,
        "Close": pred.Close, "Volume": pred.Volume,
    }]
    df = pd.DataFrame(rows)

    df["return"] = df["Close"].pct_change()
    for lag in [1, 2, 3, 5]:
        df[f"ret_lag_{lag}"] = df["return"].shift(lag - 1)

    df["ma_5_ratio"] = df["Close"] / df["Close"].rolling(5).mean() - 1
    df["ma_20_ratio"] = df["Close"] / df["Close"].rolling(20).mean() - 1
    df["vol_5"] = df["return"].rolling(5).std()
    df["volume_change"] = df["Volume"].pct_change()
    df["intraday_range"] = (df["High"] - df["Low"]) / df["Close"]
    df["day_of_week"] = pd.to_datetime(df["Date"]).dt.dayofweek

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    df["rsi_14"] = 100 - (100 / (1 + rs))

    return df[FEATURES].iloc[[-1]]


@app.post("/predicter")
def predict(pred: Tesla):
    X_input = engineer_features(pred)
    if X_input.isna().any().any():
        raise HTTPException(status_code=422, detail="Could not compute features from the given data.")

    pred_return = float(models[pred.model_type].predict(X_input)[0])
    close_price = float(pred.Close * (1 + pred_return))

    return {
        "Model": pred.model_type,
        "Data Given": {
            "Open": pred.Open, "High": pred.High, "Low": pred.Low,
            "Close": pred.Close, "Volume": pred.Volume,
        },
        "Predicted Return (%)": round(pred_return * 100, 4),
        "Close Price": round(close_price, 2),
    }