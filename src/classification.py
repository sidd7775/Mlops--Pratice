import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression

df = pd.read_parquet("data/green_tripdata_2021-01.parquet")

# keep only needed cols
df = df.dropna(subset=["trip_distance", "total_amount", "RatecodeID", "payment_type", "passenger_count"])

# target: high fare or not
df["high_fare"] = (df["total_amount"] > 20).astype(int)

X = df[["trip_distance", "RatecodeID", "payment_type", "passenger_count"]].copy()
y = df["high_fare"]

numeric_features = ["trip_distance", "passenger_count"]
categorical_features = ["RatecodeID", "payment_type"]

preprocess = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)

model = LogisticRegression(max_iter=500)

pipe = Pipeline(steps=[("preprocess", preprocess), ("model", model)])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipe.fit(X_train, y_train)
joblib.dump(pipe, "models/classififcation.model.pkl")
print("Classification model saved")
pred = pipe.predict(X_test)

print("Classification results (predict high_fare: total_amount > 20)")
print("Accuracy:", round(accuracy_score(y_test, pred), 4))
print("Confusion matrix:\n", confusion_matrix(y_test, pred))
print("\nClassification report:\n", classification_report(y_test, pred))