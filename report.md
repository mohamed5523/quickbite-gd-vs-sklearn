# QuickBite delivery time: gradient descent vs scikit-learn

All numbers below come from `output.txt` (run with `python gd_vs_sklearn.py > output.txt`).

## 1. Framing

| Question | Answer |
|---|---|
| Target | `delivery_minutes` (a number, so this is regression) |
| Features | `distance_km`, `items`, `traffic_index` |
| Unit of analysis | One delivery (one row = one order) |
| Success metric | Validation MAE in minutes. A delivery manager can read it directly as "on average our estimate is off by this many minutes", in the same unit as the time we show the customer. RMSE and R-squared are reported next to it. |
| Baseline | `DummyRegressor(strategy='mean')`: predicts the training mean, 52.6537 minutes, for every order |

The prediction is made when the customer places the order, so a feature is allowed only if it exists at that moment.

## 2. Data and feature choice

The data is generated with the given code (seed 7, 400 rows). `df.shape` prints `(400, 6)`.

Two columns are left out:

- `order_id` is only an identifier that counts up from 1000. It says nothing about the trip, and a linear model would treat it as a number and could pick up a meaningless pattern from it.
- `arrival_log_minutes` is written by the driver app after the delivery is completed. It does not exist when the order is placed, and it is almost a copy of the target (0.98 times `delivery_minutes` plus small noise).

## 3. Split and scaling

- Two `train_test_split` calls with `random_state=42`: 20% test first, then 25% of the rest as validation. This gives 240 / 80 / 80 rows, done before any fit.
- `StandardScaler` is fitted on the 240 training rows only, then used to transform train, validation and test.
- `y` is converted with `.to_numpy()`. Shapes: `X_train` (240, 3), `y_train` (240,).

## 4. Gradient descent and the check against scikit-learn

Gradient descent starts from w = 0 and b = 0, with `learning_rate = 0.05` and `n_iters = 2000`.

| Iteration | Training MSE |
|---|---|
| 1 | 2416.4760 |
| 50 | 9.0622 |
| 100 | 8.9838 |
| 200 | 8.9838 |
| 2000 | 8.9838 |

`loss_curve.png` shows a steep drop in the first iterations and then a flat line. The final training MSE of about 9 matches the noise in the data code (standard deviation 3, and 3 squared is 9), which is the part no model can predict.

| | Gradient descent | scikit-learn |
|---|---|---|
| distance_km | 10.180188 | 10.180188 |
| items | 4.125451 | 4.125451 |
| traffic_index | 8.660744 | 8.660744 |
| intercept | 52.653721 | 52.653721 |

`np.allclose(..., atol=1e-3)` prints `True` for the weights and `True` for the intercept. I kept the suggested learning rate and number of iterations; nothing had to change.

The weights are in minutes per one standard deviation of each feature, because the inputs are scaled. With scaled features the average row is all zeros, so the intercept equals the training mean (52.6537, the same value the baseline predicts).

## 5. Baseline and validation metrics

| Model (validation set) | MAE | RMSE | R-squared |
|---|---|---|---|
| Baseline (training mean) | 12.5336 | 15.0240 | -0.0286 |
| Gradient descent | 2.2829 | 2.7870 | 0.9646 |
| sklearn LinearRegression | 2.2829 | 2.7870 | 0.9646 |

MAE by hand with `np.mean(np.abs(y_val - predictions))` gives 2.282868, the same as `mean_absolute_error` (match: `True`).

The model clearly beats the baseline: its validation MAE is 10.25 minutes lower than the baseline's (2.28 vs 12.53 minutes, 81.8% lower).

The baseline's R-squared is slightly below zero because it predicts the training mean, which is a little worse on the validation rows than their own average would be.

## 6. Leakage demonstration

Same split, and the scaler for the four columns is fitted on the training rows only.

| Model | Validation R-squared |
|---|---|
| Honest model (3 features) | 0.9646 |
| Leaky model (+ `arrival_log_minutes`) | 0.9988 |

`arrival_log_minutes` is written by the driver app only after the delivery is finished, so it does not exist when the customer places the order and the model could never be used at that moment. Its almost perfect score comes from reading an almost exact copy of the answer (0.98 times the target plus small noise), not from learning how distance, items and traffic affect delivery time. The 0.9988 is a promise that would fail on the first real order.

## 7. Test set (opened once)

The test set was used once, at the end, for the honest sklearn model:

| Test MAE | Test RMSE | Test R-squared |
|---|---|---|
| 2.7260 | 3.3009 | 0.9300 |

The test scores are a bit worse than validation (MAE 2.28, R-squared 0.9646). The test RMSE of 3.30 is close to the 3-minute noise in the data, so this looks like normal variation between two sets of 80 rows. I report it as it is and changed nothing after seeing it.

## 8. Audit of the AI-generated snippet

```python
scaler = StandardScaler().fit(X)
X_scaled = scaler.transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2)
model = LinearRegression().fit(X_train, y_train)
print('R2:', model.score(X_train, y_train))
```

| # | Problem | Why it matters |
|---|---|---|
| 1 | The scaler is fitted on all of `X` before the split | The mean and standard deviation include the test rows, so test information leaks into training and the test score is no longer a fair estimate. |
| 2 | The score is computed on the training data (`model.score(X_train, y_train)`) | It only shows how well the model fits rows it has already seen, and says nothing about new orders. |
| 3 | `train_test_split` has no `random_state` | Every run picks different rows, so the result cannot be reproduced or compared. |
| 4 | There is no validation set and no baseline | With only train and test, any tuning ends up being done on the test set, and an R-squared with no mean baseline next to it has no reference point. |
| 5 | The feature list is never defined | If `X` is every column except the target, it still contains `order_id` and the leaking `arrival_log_minutes`, and the score would look almost perfect. |

Corrected version (after the given data code that creates `df`):

```python
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X = df[['distance_km', 'items', 'traffic_index']]
y = df['delivery_minutes']

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42)

scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

baseline = DummyRegressor(strategy='mean').fit(X_train_s, y_train)
model = LinearRegression().fit(X_train_s, y_train)

for name, m in [('Baseline', baseline), ('LinearRegression', model)]:
    pred = m.predict(X_val_s)
    print(name, 'validation MAE:', round(mean_absolute_error(y_val, pred), 4),
          'RMSE:', round(np.sqrt(mean_squared_error(y_val, pred)), 4),
          'R2:', round(r2_score(y_val, pred), 4))

# only after every choice is made
test_pred = model.predict(X_test_s)
print('Test MAE:', round(mean_absolute_error(y_test, test_pred), 4),
      'RMSE:', round(np.sqrt(mean_squared_error(y_test, test_pred)), 4),
      'R2:', round(r2_score(y_test, test_pred), 4))
```

It uses the same split as `gd_vs_sklearn.py`, so it gives the same validation and test numbers as sections 5 and 7.
