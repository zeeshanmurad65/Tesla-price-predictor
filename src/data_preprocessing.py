import pandas as pd
import numpy as np
import  yfinance as yf
dataset = pd.read_csv(r"Z:\Datasets\Tesla\data\raw\Clean.csv")
# Handle date column whether it's named 'Day' or 'Date'
date_col = "Day" if "Day" in dataset.columns else "Date"
dataset[date_col] = pd.to_datetime(dataset[date_col])
dataset = dataset.sort_values(date_col).set_index(date_col)

# 1. Target & basic returns
dataset["return"] = dataset["Close"].pct_change()
dataset["target"] = dataset["return"].shift(-1)

# 2. Lagged returns
for lag in [1, 2, 3, 5]:
  dataset[f"ret_lag_{lag}"] = dataset["return"].shift(lag - 1)

# 3. Rolling price & volume ratios (past/current data only)
dataset["ma_5_ratio"] = dataset["Close"] / dataset["Close"].rolling(5).mean() - 1
dataset["ma_20_ratio"] = (
    dataset["Close"] / dataset["Close"].rolling(20).mean() - 1
)
dataset["vol_5"] = dataset["return"].rolling(5).std()
dataset["volume_change"] = dataset["Volume"].pct_change()

# 4. Intraday range (volatility proxy) & Day of Week
dataset["intraday_range"] = (dataset["High"] - dataset["Low"]) / dataset["Close"]
dataset["day_of_week"] = dataset.index.dayofweek

# 5. 14-Day RSI (Relative Strength Index)
delta = dataset["Close"].diff()
gain = delta.clip(lower=0).rolling(14).mean()
loss = (-delta.clip(upper=0)).rolling(14).mean()
rs = gain / loss
dataset["rsi_14"] = 100 - (100 / (1 + rs))

# 6. Broader Tech Market Context (NASDAQ-100 ETF: QQQ)
qqq = yf.download(
    "QQQ",
    start=dataset.index.min(),
    end=dataset.index.max() + pd.Timedelta(days=1),
    progress=False,
)
if isinstance(qqq.columns, pd.MultiIndex):
  qqq.columns = qqq.columns.get_level_values(0)
dataset["qqq_return"] = qqq["Close"].pct_change()
dataset["tsla_vs_qqq"] = dataset["return"] - dataset["qqq_return"]

# Clean up NaNs and reset index
dataset = dataset.dropna().reset_index()

features = [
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

split = int(len(dataset) * 0.8)
X_train, X_test = dataset[features][:split], dataset[features][split:]
y_train, y_test = dataset["target"][:split], dataset["target"][split:]

import os

os.makedirs("data/processed", exist_ok=True)
X_train.to_csv("data/processed/X_train.csv")
X_test.to_csv("data/processed/X_test.csv")
y_train.to_csv("data/processed/y_train.csv")
y_test.to_csv("data/processed/y_test.csv")