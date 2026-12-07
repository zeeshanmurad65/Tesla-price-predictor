from collections import deque
from datetime import datetime
from typing import Literal
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

app = FastAPI(title="Tesla Predictor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load your trained 13-feature models
models = {
    "xgboost": joblib.load(r"Z:\Datasets\Tesla\Models\lgboost.pkl"),
    "lightgbm": joblib.load(r"Z:\Datasets\Tesla\Models\Xgboost.pkl"),
}

FEATURES = [
    "ret_lag_1",
    "ret_lag_2",
    "ret_lag_3",
    "ret_lag_5",
    "ma_5_ratio",
    "ma_20_ratio",
    "vol_5",
    "volume_change",
    "intraday_range",
    "day_of_week",
    "rsi_14",
    "qqq_return",
    "tsla_vs_qqq",
]

# Rolling buffer in memory to compute lag & moving-average features across API calls
history_buffer = deque(maxlen=25)


@app.get("/")
def home_page():
  return {"Hello": "Welcome to Tesla Predictor"}


# User enters ONLY these 5 columns (+ model choice)
class Tesla(BaseModel):
  Open: float = Field(default=250.0)
  High: float = Field(default=256.4)
  Low: float = Field(default=248.1)
  Close: float = Field(default=254.2)
  Volume: float = Field(default=84500000.0)
  model_type: Literal["xgboost", "lightgbm"] = Field(default="xgboost")


def engineer_features(pred: Tesla) -> pd.DataFrame:
  # Seed buffer on first request using the submitted Close & Volume so rolling windows work immediately
  if len(history_buffer) == 0:
    for _ in range(20):
      history_buffer.append({
          "Open": pred.Open,
          "High": pred.High,
          "Low": pred.Low,
          "Close": pred.Close,
          "Volume": pred.Volume,
      })

  history_buffer.append({
      "Open": pred.Open,
      "High": pred.High,
      "Low": pred.Low,
      "Close": pred.Close,
      "Volume": pred.Volume,
  })

  df = pd.DataFrame(list(history_buffer))

  # Compute the exact 13 features internally
  df["return"] = df["Close"].pct_change().fillna(0.0)
  for lag in [1, 2, 3, 5]:
    df[f"ret_lag_{lag}"] = df["return"].shift(lag - 1).fillna(0.0)

  df["ma_5_ratio"] = (df["Close"] / df["Close"].rolling(5).mean() - 1).fillna(
      0.0
  )
  df["ma_20_ratio"] = (df["Close"] / df["Close"].rolling(20).mean() - 1).fillna(
      0.0
  )
  df["vol_5"] = df["return"].rolling(5).std().fillna(0.0)
  df["volume_change"] = df["Volume"].pct_change().fillna(0.0)
  df["intraday_range"] = (df["High"] - df["Low"]) / df["Close"]
  df["day_of_week"] = datetime.now().weekday()

  delta = df["Close"].diff()
  gain = delta.clip(lower=0).rolling(14).mean()
  loss = (-delta.clip(upper=0)).rolling(14).mean()
  rs = gain / loss.replace(0, np.nan)
  df["rsi_14"] = (100 - (100 / (1 + rs))).fillna(50.0)

  # Market proxy derived locally without external API calls
  df["qqq_return"] = 0.0
  df["tsla_vs_qqq"] = df["return"] - df["qqq_return"]

  return df[FEATURES].iloc[[-1]]


@app.post("/predicter")
def predict(pred: Tesla):
  selected_model = models[pred.model_type]
  X_input = engineer_features(pred)

  pred_return = float(selected_model.predict(X_input)[0])
  close_price = float(pred.Close * (1 + pred_return))

  return {
      "Model": pred.model_type,
      "Data Given": {
          "Open": pred.Open,
          "High": pred.High,
          "Low": pred.Low,
          "Close": pred.Close,
          "Volume": pred.Volume,
      },
      "Predicted Return (%)": round(pred_return * 100, 4),
      "Close Price": round(close_price, 2),
  }