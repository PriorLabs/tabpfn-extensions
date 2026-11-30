"""Plot how MonotoneTabPFNRegressor changes TabPFN's prediction along one feature.

For two test rows, the figure sweeps feature 0 and shows plain TabPFN, the grid
points the wrapper samples, the reference value r(u) and the monotone prediction.
Writes monotone_wrapper.png next to this file.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split

from tabpfn_extensions import MonotoneTabPFNRegressor, TabPFNRegressor


def main() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    y = 0.3 * X[:, 0] + np.sin(2 * X[:, 1]) + X[:, 2] * X[:, 3]
    y = y + rng.normal(scale=0.5, size=len(y))
    X_train, X_test, y_train, _ = train_test_split(X, y, random_state=0)

    mono = MonotoneTabPFNRegressor([1, 0, 0, 0], TabPFNRegressor(random_state=0))
    mono.fit(X_train, y_train)
    base = mono.estimator_

    values = np.linspace(X_train[:, 0].min(), X_train[:, 0].max(), 60)
    rows = X_test[:40]
    sweep = np.repeat(rows[None], len(values), 0)
    sweep[:, :, 0] = values[:, None]
    sweep = sweep.reshape(-1, X.shape[1])
    plain = base.predict(sweep).reshape(len(values), len(rows))
    monotone = mono.predict(sweep).reshape(len(values), len(rows))
    # Show the rows where plain TabPFN decreases most along feature 0.
    drop = np.clip(-np.diff(plain, axis=0), 0, None).sum(0)
    picked = np.argsort(drop)[::-1][:2]

    grid = mono.grids_[0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    for ax, i in zip(axes, picked, strict=True):
        at_grid = np.repeat(rows[i][None], len(grid), 0)
        at_grid[:, 0] = grid
        ref = mono.reference_(rows[i][None, mono.free_])[0, 0]
        at_ref = rows[i].copy()
        at_ref[0] = ref
        ax.plot(values, plain[:, i], color="0.55", label="TabPFN")
        ax.scatter(
            grid,
            base.predict(at_grid),
            color="0.55",
            s=14,
            zorder=3,
            label="grid points the wrapper samples",
        )
        ax.plot(values, monotone[:, i], color="tab:blue", lw=2, label="monotone")
        ax.scatter(
            [ref],
            mono.predict(at_ref[None]),
            color="tab:orange",
            s=40,
            zorder=4,
            label="reference value r(u)",
        )
        ax.set_xlabel("feature 0 (constrained, increasing)")
    axes[0].set_ylabel("prediction")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = Path(__file__).with_name("monotone_wrapper.png")
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
