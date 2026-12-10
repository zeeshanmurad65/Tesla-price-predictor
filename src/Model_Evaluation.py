import pandas as pd
from sklearn.metrics import mean_absolute_error , mean_squared_error , r2_score
import joblib
import json
import os

# Models Loaded
lgb_model=joblib.load(r"Z:\Datasets\Tesla\Models\Lgb_model.pkl")
xgb_model=joblib.load(r"Z:\Datasets\Tesla\Models\Xgb_model.pkl")

# X_test and Y_test
X_test =pd.read_csv(r"Z:\Datasets\Tesla\data\processed\X_test.csv" ,index_col=0)
y_test =pd.read_csv(r"Z:\Datasets\Tesla\data\processed\y_test.csv",index_col=0)


lgb_pred=lgb_model.predict(X_test)
xgb_pred=xgb_model.predict(X_test)


xgb_mae = float(mean_absolute_error(y_test, xgb_pred))
xgb_mse = float(mean_squared_error(y_test, xgb_pred))
xgb_r2 = float(r2_score(y_test, xgb_pred))

print("Xgboost Model")
print("Mean Absolute Error", xgb_mae)
print("Mean Squared Error", xgb_mse)
print("R2 Score", xgb_r2)

# LightGBM metrics
lgb_mae = float(mean_absolute_error(y_test, lgb_pred))
lgb_mse = float(mean_squared_error(y_test, lgb_pred))
lgb_r2 = float(r2_score(y_test, lgb_pred))

print("LightGB Model")
print("Mean Absolute Error", lgb_mae)
print("Mean Squared Error", lgb_mse)
print("R2 Score", lgb_r2)

# Save metrics for DVC
os.makedirs("reports", exist_ok=True)
metrics = {
    "xgboost": {
        "mae": xgb_mae,
        "mse": xgb_mse,
        "r2_score": xgb_r2
    },
    "lightgbm": {
        "mae": lgb_mae,
        "mse": lgb_mse,
        "r2_score": lgb_r2
    }
}

with open("reports/metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)