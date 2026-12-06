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


# Step 5: linear regression with my own gradient descent in NumPy, checked against scikit-learn later
def predict(X, w, b):
    return X @ w + b


def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def gradients(X, y, w, b):
    n = len(y)
    error = predict(X, w, b) - y
    dw = (2 / n) * (X.T @ error)
    db = (2 / n) * np.sum(error)
    return dw, db


def gradient_descent(X, y, learning_rate, n_iters):
    w = np.zeros(X.shape[1])
    b = 0.0
    history = []
    for i in range(n_iters):
        dw, db = gradients(X, y, w, b)
        w = w - learning_rate * dw
        b = b - learning_rate * db
        history.append(mse(y, predict(X, w, b)))
    return w, b, history


learning_rate = 0.05
n_iters = 2000
w, b, history = gradient_descent(X_train, y_train, learning_rate, n_iters)

print("\n=== Step 5: gradient descent ===")
print("learning_rate:", learning_rate, "n_iters:", n_iters)
for i in [1, 50, 100, 200, 2000]:
    print(f"Training MSE after iteration {i}: {history[i - 1]:.4f}")

# Step 6: save the loss curve to a file, no plot window so the script never stops
plt.figure(figsize=(8, 5))
plt.plot(range(1, n_iters + 1), history)
plt.title('Gradient descent: training MSE per iteration')
plt.xlabel('Iteration')
plt.ylabel('Training MSE')
plt.savefig('loss_curve.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n=== Step 6: loss curve ===")
print("Saved loss_curve.png")

# Step 7: fit scikit-learn on the same scaled training data and check that both give the same line
model = LinearRegression()
model.fit(X_train, y_train)

print("\n=== Step 7: gradient descent vs scikit-learn ===")
compare = pd.DataFrame({'gradient_descent': np.append(w, b),
                        'sklearn': np.append(model.coef_, model.intercept_)},
                       index=FEATURES + ['intercept'])
print(compare.to_string(float_format='%.6f'))
print("Weights match:", np.allclose(w, model.coef_, atol=1e-3))
print("Intercept match:", np.allclose(b, model.intercept_, atol=1e-3))

# Step 8: a model is only useful if it beats predicting the training mean
# all three on the same validation set, y_val always passed first
baseline = DummyRegressor(strategy='mean')
baseline.fit(X_train, y_train)

predictions = {
    'Baseline (training mean)': baseline.predict(X_val),
    'Gradient descent': predict(X_val, w, b),
    'sklearn LinearRegression': model.predict(X_val),
}
rows = []
for name, pred in predictions.items():
    rows.append({'model': name,
                 'MAE': mean_absolute_error(y_val, pred),
                 'RMSE': np.sqrt(mean_squared_error(y_val, pred)),
                 'R2': r2_score(y_val, pred)})
results = pd.DataFrame(rows).set_index('model')

print("\n=== Step 8: validation metrics ===")
print("Baseline predicts:", round(baseline.constant_[0][0], 4), "minutes for every order")
print(results.to_string(float_format='%.4f'))

# Step 9: MAE of the gradient descent model by hand, it must match scikit-learn
gd_pred = predictions['Gradient descent']
mae_hand = np.mean(np.abs(y_val - gd_pred))
mae_sklearn = mean_absolute_error(y_val, gd_pred)

print("\n=== Step 9: MAE by hand ===")
print(f"By hand: {mae_hand:.6f}  sklearn: {mae_sklearn:.6f}  match: {np.isclose(mae_hand, mae_sklearn)}")
baseline_mae = results.loc['Baseline (training mean)', 'MAE']
print(f"Gradient descent MAE is {baseline_mae - mae_hand:.2f} minutes lower than the baseline "
      f"({(baseline_mae - mae_hand) / baseline_mae:.1%} lower)")

# Step 10: a column known only after the delivery inflates the score
# same rows, and the scaler is again fitted on the training rows only
leaky_cols = FEATURES + ['arrival_log_minutes']
X_train_leaky = df.loc[X_train_df.index, leaky_cols]
X_val_leaky = df.loc[X_val_df.index, leaky_cols]
leaky_scaler = StandardScaler()
leaky_scaler.fit(X_train_leaky)
leaky_model = LinearRegression()
leaky_model.fit(leaky_scaler.transform(X_train_leaky), y_train)
leaky_r2 = r2_score(y_val, leaky_model.predict(leaky_scaler.transform(X_val_leaky)))

print("\n=== Step 10: leakage demonstration (validation R2) ===")
print(f"Honest model (3 features): {results.loc['sklearn LinearRegression', 'R2']:.4f}")
print(f"Leaky model (+ arrival_log_minutes): {leaky_r2:.4f}")

# Step 11: every choice is made, so the test set is opened once for the honest sklearn model
test_pred = model.predict(X_test)

print("\n=== Step 11: test set (opened once) ===")
print(f"Test MAE: {mean_absolute_error(y_test, test_pred):.4f}")
print(f"Test RMSE: {np.sqrt(mean_squared_error(y_test, test_pred)):.4f}")
print(f"Test R2: {r2_score(y_test, test_pred):.4f}")
