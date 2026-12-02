# Monotone constraints

`MonotoneTabPFNRegressor` and `MonotoneTabPFNClassifier` make TabPFN's predictions
monotone in features you choose, without retraining. Use them when a prediction must
not go down (or up) as a feature grows, for example a price in the size of a house or
a default risk in the debt of a borrower.

```python
from tabpfn_extensions import MonotoneTabPFNRegressor

# Increasing in feature 0, decreasing in feature 2, free in the others.
model = MonotoneTabPFNRegressor(monotone_constraints={0: 1, 2: -1})
model.fit(X_train, y_train)
model.predict(X_test)
model.predict(X_test, output_type="quantiles", quantiles=[0.1, 0.5, 0.9])
```

`MonotoneTabPFNClassifier` does the same for binary classification, with
P(y = `classes_[1]`) monotone. Both work with the local TabPFN package and with the
TabPFN client.

`monotone_constraints` takes column names as keys when `X` is a DataFrame, for
example `{"size": 1, "debt": -1}`. A list with one entry per feature (1, -1 or 0)
also works, as in LightGBM.

Only constrain a feature when you know its direction, for example from domain
knowledge. The wrapper does not check the declared directions against the data. Where
TabPFN's prediction goes against a declared direction, the monotone prediction stays
flat, so a wrong constraint can make predictions less accurate.

## Example: French motor insurance

[`french_motor_claims.py`](../../../examples/monotone/french_motor_claims.py) predicts
claim counts on the French motor insurance data (freMTPL2freq, also used in
scikit-learn's Poisson regression example). A policy that is insured for longer
should not get fewer expected claims, so the prediction is constrained to increase in
`Exposure`:

```python
model = MonotoneTabPFNRegressor(monotone_constraints={"Exposure": 1})
```

In one run on 2,250 training policies, plain TabPFN predicted fewer claims for a
longer exposure in 29% of the steps along `Exposure`. The wrapper had none, and its
test Poisson deviance was lower (0.299 instead of 0.316).

## How it works

![TabPFN and the monotone prediction along Exposure for two policies](../../../examples/monotone/french_motor_monotone.png)

For each row, the wrapper:

1. Sets a **reference value** r(u) for the constrained features. It predicts them from
   the free features u with a ridge regression fit on the training rows (orange dot).
2. Asks TabPFN for the prediction at the reference row, and along a grid of values of
   each constrained feature (grey dots).
3. Fits a nondecreasing curve through these points (blue). The prediction is
   TabPFN's prediction at the reference row plus the change along the fitted curves.

The fitted curves depend only on the free features, so the prediction is monotone in
each constrained feature for every row, also beyond the training range. Quantiles are
TabPFN's quantiles at the reference row, shifted by the same change, so they are
monotone too.

## Notes

- Cost: each prediction asks TabPFN for up to 1 + `n_grid` × K rows, K the number of
  constrained features (16 per feature by default). Rows that share their free
  features are asked once.
- A missing value in a constrained feature takes the reference value.
- With no constrained feature, the wrapper gives the base model unchanged.

See [`examples/monotone/`](../../../examples/monotone/) for runnable scripts.
