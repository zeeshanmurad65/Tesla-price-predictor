import pandas as pd
from sklearn.metrics import mean_absolute_error , mean_squared_error , r2_score
import joblib

# Models Loaded
lgb_model=joblib.load(r"Z:\Datasets\Tesla\Models\Lgboost.pkl")
xgb_model=joblib.load(r"Z:\Datasets\Tesla\Models\Xgboost.pkl")

# X_test and Y_test
X_test =pd.read_csv(r"Z:\Datasets\Tesla\data\testing\X_test.csv")
y_test =pd.read_csv(r"Z:\Datasets\Tesla\data\testing\y_test.csv")


lgb_pred=lgb_model.predict(X_test)
xgb_pred=xgb_model.predict(X_test)


print("Xgboost Model")
print("Mean Absolute Error" , mean_absolute_error(y_test,xgb_pred))
print("Mean Squared Error" , mean_squared_error(y_test,xgb_pred))
print("R2 Score" , r2_score(y_test,xgb_pred))


print("LightGB Model")
print("Mean Absolute Error" , mean_absolute_error(y_test,lgb_pred))
print("Mean Squared Error" , mean_squared_error(y_test,lgb_pred))
print("R2 Score" , r2_score(y_test,lgb_pred))

