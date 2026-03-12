import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
import numpy as np
import joblib


# 1) Load data
df_jan =  pd.read_parquet("data/green_tripdata_2021-01.parquet")
df_feb = pd.read_parquet("data/green_tripdata_2021-02.parquet")

df = pd.concat([df_jan, df_feb], ignore_index=True)

# 2) Basic cleaning (remove obviously invalid values)
df = df.dropna(subset=["trip_distance", "fare_amount", "total_amount"])
df = df[(df["trip_distance"] > 0) & (df["trip_distance"] < 100)]
df = df[(df["fare_amount"] > 0) & (df["fare_amount"] < 500)]
df = df[(df["total_amount"] > 0) & (df["total_amount"] < 1000)]

# 3) Target + features (3–4 features)
y = df["total_amount"]  # regression target

X = df[
    [
        "trip_distance",          # numeric
        "RatecodeID",             # categorical (often small integers)
        "payment_type",           # categorical
        "passenger_count",        # numeric
    ]
].copy()

# Some columns can have missing values
X["RatecodeID"] = X["RatecodeID"].fillna(-1)
X["payment_type"] = X["payment_type"].fillna(-1)
X["passenger_count"] = X["passenger_count"].fillna(0)

# 4) Preprocess: one-hot encode categoricals
numeric_features = ["trip_distance", "passenger_count"]
categorical_features = ["RatecodeID", "payment_type"]

preprocess = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)



# 5) Train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6) Model  
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

pipe = Pipeline(steps=[("preprocess", preprocess), ("model", model)]
)

# 7) Train
pipe.fit(X_train, y_train)


joblib.dump(pipe, "models/regression_model.pkl")
print("Regression model saved")


# 8) Evaluate
y_pred = pipe.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("Regression results (predict total_amount)")
print(f"MAE:  {mae:.3f}")
print(f"RMSE: {rmse:.3f}")
print(f"R2:   {r2:.3f}")