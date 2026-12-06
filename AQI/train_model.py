
import os
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load dataset
DATA_PATH = "dataset/aqi_data.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        "aqi_data.csv not found inside the dataset folder!"
    )

df = pd.read_csv(DATA_PATH)

# 2. Standardize column names
df.columns = [col.strip().lower() for col in df.columns]

# Rename dataset columns
df = df.rename(columns={
    "index value": "aqi",
    "air quality": "aqi_category"
})

required = ["date", "city", "aqi"]

for col in required:
    if col not in df.columns:
        raise ValueError(
            f"Missing column: {col}. Available columns: {list(df.columns)}"
        )

# 3. Clean the data
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["aqi"] = pd.to_numeric(df["aqi"], errors="coerce")

df = df.dropna(subset=["date", "aqi", "city"])

# Select Delhi records
df = df[
    df["city"].astype(str).str.strip().str.lower() == "delhi"
].copy()

if len(df) < 30:
    raise ValueError(
        "Not enough Delhi records. Check the city name in your dataset."
    )

df = df.sort_values("date")
df = df.drop_duplicates(subset=["date"], keep="last")
df = df.reset_index(drop=True)

print("Delhi records:", len(df))

# 4. Feature engineering
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day_of_week"] = df["date"].dt.dayofweek
df["day_of_year"] = df["date"].dt.dayofyear

df["lag_1"] = df["aqi"].shift(1)
df["lag_7"] = df["aqi"].shift(7)

df["rolling_7"] = (
    df["aqi"].shift(1).rolling(window=7).mean()
)

features = [
    "year",
    "month",
    "day_of_week",
    "day_of_year",
    "lag_1",
    "lag_7",
    "rolling_7"
]

df = df.dropna(subset=features)

if len(df) < 20:
    raise ValueError("Not enough usable records after preprocessing.")

X = df[features]
y = df["aqi"]

# 5. Chronological train-test split
split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]
y_train = y.iloc[:split]
y_test = y.iloc[split:]

# 6. Train Random Forest model
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=12,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# 7. Evaluate the model
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

print("\n========== MODEL RESULTS ==========")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print(f"MAE:  {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2:.3f}")

# 8. Save trained model and latest data
os.makedirs("model", exist_ok=True)

latest = df.iloc[-1]

model_data = {
    "model": model,
    "features": features,
    "last_date": latest["date"],
    "last_aqi": float(latest["aqi"]),
    "history": df["aqi"].tail(7).tolist(),
    "metrics": {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2)
    },
    "city": "Delhi"
}

joblib.dump(model_data, "model/aqi_model.pkl")

print("\nAI model trained successfully!")
print("Saved to: model/aqi_model.pkl")
