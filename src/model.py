import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBRFRegressor
from lightgbm import LGBMRegressor
from sklearn.preprocessing import StandardScaler
import joblib

X_train=pd.read_csv(r"Z:\Datasets\Tesla\data\training\X_train.csv")
y_train=pd.read_csv(r"Z:\Datasets\Tesla\data\training\y_train.csv")

# Light GB Model
lgb_Pipeline=Pipeline(
    [
        ('st' , StandardScaler()),
        ('xgb' ,LGBMRegressor(n_estimators=100, max_depth=3, learning_rate=0.05,random_state=42,verbose=-1))
    ]
)
# Xgboost Model
xgb_Pipeline=Pipeline(
    [
        ('st' , StandardScaler()),
        ('xgb' ,XGBRFRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42))
    ]
)

lgb_Pipeline.fit(X_train,y_train)
xgb_Pipeline.fit(X_train,y_train)

joblib.dump(lgb_Pipeline , r"Z:\Datasets\Tesla\Models\Lgb_model.pkl")
joblib.dump(xgb_Pipeline , r"Z:\Datasets\Tesla\Models\Xgb_model.pkl")

