import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

df = pd.read_parquet("data/green_tripdata_2021-01.parquet")

df = df.dropna(subset=["trip_distance","total_amount"])

# create classification target
df["high_fare"] = (df["total_amount"] > 20).astype(int)

X = df[["trip_distance"]]
y = df["high_fare"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LogisticRegression()
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))