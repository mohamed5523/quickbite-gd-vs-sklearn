# QuickBite delivery time: gradient descent vs scikit-learn

Course 3, Assignment 7. A linear regression that predicts `delivery_minutes` for a food-delivery order, trained twice: once with my own gradient descent in NumPy and once with scikit-learn. The two are checked against each other, compared with a mean baseline, tested for leakage, and the test set is opened once at the end.

## Files

| File | What it is |
|---|---|
| `gd_vs_sklearn.py` | The whole workflow in one script, from creating the data to the test set |
| `output.txt` | The captured output of `python gd_vs_sklearn.py > output.txt` |
| `loss_curve.png` | Training MSE per iteration of the gradient descent |
| `report.md` | Framing, metric tables, leakage explanation, test results and the code audit |

## Run it

```
pip install -r requirements.txt
python gd_vs_sklearn.py > output.txt
```

## Results

| | Validation MAE (min) | Validation R-squared |
|---|---|---|
| Baseline (training mean) | 12.53 | -0.0286 |
| Gradient descent | 2.28 | 0.9646 |
| scikit-learn | 2.28 | 0.9646 |

- Gradient descent and scikit-learn give the same weights and intercept (`np.allclose` with `atol=1e-3` is `True`).
- Adding `arrival_log_minutes`, which only exists after the delivery, pushes validation R-squared to 0.9988. That model cannot be used.
- Test set, opened once: MAE 2.73, RMSE 3.30, R-squared 0.93.
