import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Step 1: create the data with the given code so everyone works on the same 400 deliveries
rng = np.random.default_rng(7)
n = 400
df = pd.DataFrame({
    'order_id': np.arange(1000, 1000 + n),
    'distance_km': rng.uniform(1, 15, n).round(1),
    'items': rng.integers(1, 11, n),
    'traffic_index': rng.uniform(0, 10, n).round(1)
})
noise = rng.normal(0, 3, n)
df['delivery_minutes'] = 10 + 2.5 * df['distance_km'] + 1.5 * df['items'] + 3 * df['traffic_index'] + noise
df['arrival_log_minutes'] = df['delivery_minutes'] * 0.98 + rng.normal(0, 0.5, n)

print("=== Step 1: data ===")
print("Shape:", df.shape)
print(df.head().to_string())

# Step 2: keep only what is known when the order is placed
# order_id is just an identifier and arrival_log_minutes is written after the delivery
FEATURES = ['distance_km', 'items', 'traffic_index']
X = df[FEATURES]
y = df['delivery_minutes']

print("\n=== Step 2: features ===")
print("Features:", FEATURES)
print("Left out: order_id, arrival_log_minutes")

# Step 3: split before any fit so validation and test stay unseen
# 20% test first, then 25% of the rest as validation
X_temp, X_test_df, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train_df, X_val_df, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42)

print("\n=== Step 3: split ===")
print("Train:", len(X_train_df), "Validation:", len(X_val_df), "Test:", len(X_test_df))

# Step 4: the scaler learns mean and std from the training rows only, so nothing leaks from the other sets
scaler = StandardScaler()
scaler.fit(X_train_df)
X_train = scaler.transform(X_train_df)
X_val = scaler.transform(X_val_df)
X_test = scaler.transform(X_test_df)

# y as a 1D vector, a 2D y would broadcast and break the error calculation
y_train = y_train.to_numpy()
y_val = y_val.to_numpy()
y_test = y_test.to_numpy()

print("\n=== Step 4: shapes after scaling ===")
print("X_train:", X_train.shape, "y_train:", y_train.shape)
