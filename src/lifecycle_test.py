

import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error

# 1. LOAD DATA
df_jan = pd.read_parquet('data/green_tripdata_2021-01.parquet')
df_feb = pd.read_parquet('data/green_tripdata_2021-02.parquet')

df_combined = pd.concat([df_jan, df_feb])

# 2. VERSION 2 – test old model on new data
model_v1 = joblib.load('models/regression_model.pkl')

features = ['trip_distance', 'passenger_count']
df_combined =df_combined.dropna(
    subset=["trip_distance","RatecodeID","payment_type","passenger_count"]
)
X_combined = df_combined[
     [   "trip_distance",          # numeric
        "RatecodeID",             # categorical (often small integers)
        "payment_type",           # categorical
        "passenger_count",        # numeric
     ]
]
    
y_combined = df_combined["total_amount"]
y_pred_v2 = model_v1.predict(X_combined)
mae_v2 = mean_absolute_error(y_combined, y_pred_v2)

print(f"Version 2 MAE (Old Model on Combined Data): {mae_v2}")

# 3. VERSION 3 – retrain model on combined data
model_v1.fit(X_combined, y_combined)

joblib.dump(model_v1, 'models/regression_model_v3.pkl')

print("Version 3 model trained and saved")