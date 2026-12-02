"""Claim counts that increase with exposure, on French motor insurance data.

A policy that is insured for longer should not have fewer expected claims, all
else equal. Plain TabPFN has no such constraint and can predict fewer claims
for a longer exposure. MonotoneTabPFNRegressor guarantees predictions that are
nondecreasing in Exposure. The example compares the Poisson deviance on
held-out policies and the share of steps along an Exposure grid where the
prediction decreases, and saves a figure to ``french_motor_monotone.png``.
The figure needs matplotlib: ``uv sync --group examples``.
"""

from __future__ import annotations

import io
import os
import re
from collections.abc import Callable
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import get_data_home
from sklearn.metrics import mean_poisson_deviance
from sklearn.model_selection import train_test_split

from tabpfn_extensions import MonotoneTabPFNRegressor, TabPFNRegressor

# freMTPL2freq (OpenML data id 41214), read directly from openml.org: fetch_openml
# fails while api.openml.org serves a certificate for another hostname.
DATA_URL = "https://openml.org/data/v1/download/20649148/freMTPL2freq.arff"


def load_policies(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Numeric features and claim counts of n random policies."""
    path = Path(get_data_home()) / "freMTPL2freq.arff"
    if not path.exists():
        part = path.with_suffix(".part")  # a failed download must not leave `path`
        urlretrieve(DATA_URL, part)  # noqa: S310 (fixed https URL)
        part.replace(path)
    header, data = path.read_text().split("@data", 1)
    names = re.findall(r"@attribute\s+(\S+)", header, flags=re.IGNORECASE)
    df = pd.read_csv(io.StringIO(data), names=names, quotechar="'")
    df = df.sample(n, random_state=seed)
    X = pd.DataFrame(
        {
            "Exposure": df["Exposure"].astype(float).clip(upper=1),
            "BonusMalus": df["BonusMalus"].astype(float),
            "DrivAge": df["DrivAge"].astype(float),
            "VehAge": df["VehAge"].astype(float),
            "VehPower": df["VehPower"].astype(float),
            "LogDensity": np.log(df["Density"].astype(float)),
            "Diesel": (df["VehGas"] == "Diesel").astype(float),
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


def plot(mono: MonotoneTabPFNRegressor, X: pd.DataFrame) -> None:
    """Plain and monotone predictions along Exposure for the two rows of X where
    plain TabPFN decreases most.
    """
    base = mono.estimator_
    values = np.linspace(0.02, 1, 50)
    sweep = pd.concat([X.assign(Exposure=v) for v in values], ignore_index=True)
    plain = base.predict(sweep.to_numpy()).reshape(len(values), len(X))
    monotone = mono.predict(sweep).reshape(len(values), len(X))
    drop = np.clip(-np.diff(plain, axis=0), 0, None).sum(0)
    grid = mono.grids_[0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, i in zip(axes, np.argsort(drop)[::-1][:2], strict=True):
        row = X.iloc[[i]]
        at_grid = pd.concat([row.assign(Exposure=v) for v in grid])
        ref = mono.reference_(row.to_numpy()[:, mono.free_])[0, 0]
        ax.plot(values, plain[:, i], color="0.55", label="TabPFN")
        ax.scatter(
            grid,
            base.predict(at_grid.to_numpy()),
            color="0.55",
            s=14,
            zorder=3,
            label="grid points the wrapper samples",
        )
        ax.plot(values, monotone[:, i], color="tab:blue", lw=2, label="monotone")
        ax.scatter(
            [ref],
            mono.predict(row.assign(Exposure=ref)),
            color="tab:orange",
            s=40,
            zorder=4,
            label="reference value r(u)",
        )
        ax.set_xlabel("Exposure (years, constrained, increasing)")
    axes[0].set_ylabel("expected claims")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = Path(__file__).with_name("french_motor_monotone.png")
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


def main() -> None:
    fast = os.environ.get("FAST_TEST_MODE") == "1"
    X, y = load_policies(600 if fast else 3000, seed=0)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

    plain = TabPFNRegressor(random_state=0)
    mono = MonotoneTabPFNRegressor(
        TabPFNRegressor(random_state=0),
        monotone_constraints={"Exposure": 1},
        n_grid=8 if fast else 16,
    )
    for name, model in [("TabPFN", plain), ("MonotoneTabPFN", mono)]:
        model.fit(X_train, y_train)
        pred = np.clip(model.predict(X_test), 1e-6, None)
        dev = mean_poisson_deviance(y_test, pred)
        bad = decreasing_steps(model.predict, X_test.iloc[:20])
        print(f"{name:15s} Poisson deviance {dev:.4f}   decreasing steps: {bad:.1%}")
    plot(mono, X_test.iloc[:40].reset_index(drop=True))


if __name__ == "__main__":
    main()
