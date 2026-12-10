import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBRFRegressor
from lightgbm import LGBMRegressor
from sklearn.preprocessing import StandardScaler
import joblib
import os

X_train=pd.read_csv(r"Z:\Datasets\Tesla\data\processed\X_train.csv", index_col=0)
y_train=pd.read_csv(r"Z:\Datasets\Tesla\data\processed\y_train.csv" , index_col=0)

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

os.makedirs("Models")
joblib.dump(lgb_Pipeline , r"Z:\Datasets\Tesla\Models\Lgb_model.pkl")
joblib.dump(xgb_Pipeline , r"Z:\Datasets\Tesla\Models\Xgb_model.pkl")

