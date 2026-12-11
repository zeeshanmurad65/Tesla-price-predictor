import pandas as pd
from pathlib import Path

SOURCE = Path(r"Z:\Datasets\Tesla\data\raw\Clean.csv")
OUTPUT = Path("Models/seed_history.csv")
DAYS = 40

df = pd.read_csv(SOURCE)

# Your data uses either Day or Date as the date column
date_col = "Day" if "Day" in df.columns else "Date"
df = df.rename(columns={date_col: "Date"})
df["Date"] = pd.to_datetime(df["Date"])

needed = ["Date", "Open", "High", "Low", "Close", "Volume"]
missing = [c for c in needed if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}. Found: {list(df.columns)}")

seed = df[needed].sort_values("Date").dropna().tail(DAYS)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
seed.to_csv(OUTPUT, index=False)

print(f"Saved {len(seed)} rows to {OUTPUT}")
print(f"Last date in seed: {seed['Date'].max().date()}")