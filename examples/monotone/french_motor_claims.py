"""Claim counts that increase with exposure, on French motor insurance data.

A policy that is insured for longer should not have fewer expected claims, all
else equal. Plain TabPFN does not know this and can predict fewer claims for a
longer exposure. MonotoneTabPFNRegressor makes the prediction nondecreasing in
Exposure. The example compares the Poisson deviance on test policies and the share
of decreasing steps along Exposure. The data is freMTPL2freq from OpenML, also
used in scikit-learn's Poisson regression example. Results depend on the sample
and model version.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.metrics import mean_poisson_deviance
from sklearn.model_selection import train_test_split

from tabpfn_extensions import MonotoneTabPFNRegressor, TabPFNRegressor


def load_policies(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Numeric features and claim counts of n random policies."""
    df = fetch_openml(data_id=41214, as_frame=True).frame
    df = df.sample(n, random_state=seed)
    X = pd.DataFrame(
        {
            "Exposure": df["Exposure"].astype(float).clip(upper=1),
            "BonusMalus": df["BonusMalus"].astype(float),
            "DrivAge": df["DrivAge"].astype(float),
            "VehAge": df["VehAge"].astype(float),
            "VehPower": df["VehPower"].astype(float),
            "LogDensity": np.log(df["Density"].astype(float)),
            "Diesel": (df["VehGas"].astype(str).str.strip("'") == "Diesel").astype(
                float
            ),
        }
    )
    return X, df["ClaimNb"].astype(float).clip(upper=4).to_numpy()


def decreasing_steps(
    predict: Callable[[pd.DataFrame], np.ndarray], X: pd.DataFrame
) -> float:
    """Share of steps along Exposure, over the rows of X, where predict decreases."""
    values = np.linspace(0.05, 1, 10)
    sweep = pd.concat([X.assign(Exposure=v) for v in values], ignore_index=True)
    curves = np.asarray(predict(sweep)).reshape(len(values), len(X))
    return float((np.diff(curves, axis=0) < 0).mean())


def main() -> None:
    fast = os.environ.get("FAST_TEST_MODE") == "1"
    X, y = load_policies(600 if fast else 3000, seed=0)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

    plain = TabPFNRegressor(random_state=0)
    mono = MonotoneTabPFNRegressor(
        {"Exposure": 1},
        TabPFNRegressor(random_state=0),
        n_grid=8 if fast else 16,
    )
    for name, model in [("TabPFN", plain), ("MonotoneTabPFN", mono)]:
        model.fit(X_train, y_train)
        pred = np.clip(model.predict(X_test), 1e-6, None)
        dev = mean_poisson_deviance(y_test, pred)
        bad = decreasing_steps(model.predict, X_test.iloc[:20])
        print(f"{name:15s} Poisson deviance {dev:.4f}   decreasing steps: {bad:.1%}")


if __name__ == "__main__":
    main()
