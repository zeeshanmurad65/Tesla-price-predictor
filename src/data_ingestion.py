import pandas as pd
import numpy as np


dataset=pd.read_csv(r'Z:\Datasets\Tesla\data\tesla.csv')
print(dataset.head(2))

print(dataset.shape)
print(dataset.describe())
print(dataset.info())
print(dataset.isnull().sum())
dataset['Prediction'] = dataset['Close'].shift(-1)
dataset=dataset.dropna()
dataset.drop(['Adj Close'], axis=1, inplace=True)

dataset.to_csv(r"Z:\Datasets\Tesla\data\raw\clean.csv")

