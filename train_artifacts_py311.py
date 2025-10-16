# run this inside venv311
import pickle, json
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import pandas as pd

cal = fetch_california_housing(as_frame=True)
df = cal.frame
X = df.drop(columns="MedHouseVal")
y = df["MedHouseVal"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler().fit(X_train)
X_train_scaled = scaler.transform(X_train)

regressor = LinearRegression().fit(X_train_scaled, y_train)

with open("scaling.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open("linreg_california.pkl", "wb") as f:
    pickle.dump(regressor, f)

with open("feature_cols.json", "w") as f:
    json.dump(list(X_train.columns), f)

print("Saved scaling.pkl, linreg_california.pkl, feature_cols.json (py311/sklearn 1.7.x)")
