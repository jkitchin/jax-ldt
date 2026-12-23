"""Generate the example notebooks from a single source-of-truth.

Each example is defined as a list of (kind, content) tuples where kind
is "md" or "code". Running this script writes the .ipynb files; we then
execute them with jupyter nbconvert.
"""

from __future__ import annotations

import json
from pathlib import Path

import nbformat


HERE = Path(__file__).resolve().parent


def make_nb(cells: list[tuple[str, str]]) -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "name": "python3",
            "display_name": "Python 3",
            "language": "python",
        },
        "language_info": {"name": "python"},
    }
    nb.cells = []
    for kind, src in cells:
        if kind == "md":
            nb.cells.append(nbformat.v4.new_markdown_cell(src))
        elif kind == "code":
            nb.cells.append(nbformat.v4.new_code_cell(src))
        else:
            raise ValueError(f"unknown cell kind: {kind}")
    return nb


# -- 01_quickstart -------------------------------------------------------
NB01 = [
    ("md", """# 01 · Quickstart: fit a hyperplane tree on Branin

Train a `HyperplaneTreeRegressor` on the 2D Branin function, predict on
a grid, and visualise the surface and oblique splits.
"""),
    ("code", """import os
os.environ["JAX_ENABLE_X64"] = "1"

import jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

from jax_ldt import HyperplaneTreeRegressor, LinearTreeRegressor

print("jax", jax.__version__)
"""),
    ("md", "## Generate Branin training data"),
    ("code", """def branin(x1, x2):
    a, b, c, r, s, t = 1.0, 5.1 / (4 * np.pi**2), 5 / np.pi, 6, 10, 1 / (8 * np.pi)
    return a * (x2 - b * x1**2 + c * x1 - r) ** 2 + s * (1 - t) * np.cos(x1) + s

rng = np.random.default_rng(0)
X_train = rng.uniform([-5.0, 0.0], [10.0, 15.0], size=(400, 2))
y_train = branin(X_train[:, 0], X_train[:, 1])
print(f"X_train: {X_train.shape}, y range: [{y_train.min():.2f}, {y_train.max():.2f}]")
"""),
    ("md", "## Fit both LMDT and HT, compare in-sample MAE"),
    ("code", """common = dict(max_depth=5, max_bins=8, min_samples_leaf=15, ridge=1e-5)

lmdt = LinearTreeRegressor(**common).fit(X_train, y_train)
ht = HyperplaneTreeRegressor(**common, max_weight=2, num_terms=2).fit(X_train, y_train)

mae_lmdt = float(jnp.mean(jnp.abs(lmdt.predict(X_train) - y_train)))
mae_ht = float(jnp.mean(jnp.abs(ht.predict(X_train) - y_train)))
print(f"LMDT MAE: {mae_lmdt:.3f}  ({lmdt.num_leaves} leaves)")
print(f"HT   MAE: {mae_ht:.3f}  ({ht.num_leaves} leaves)")
"""),
    ("md", "## Plot true surface, LMDT and HT predictions"),
    ("code", """g = 80
xx, yy = np.meshgrid(
    np.linspace(-5, 10, g), np.linspace(0, 15, g)
)
Xg = np.column_stack([xx.ravel(), yy.ravel()])

zz_true = branin(xx, yy)
zz_lmdt = np.asarray(lmdt.predict(Xg)).reshape(xx.shape)
zz_ht = np.asarray(ht.predict(Xg)).reshape(xx.shape)

vmin, vmax = float(zz_true.min()), float(zz_true.max())
fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
for ax, z, title in zip(
    axes,
    [zz_true, zz_lmdt, zz_ht],
    ["Branin (truth)", f"LMDT ({lmdt.num_leaves} leaves)", f"HT ({ht.num_leaves} leaves)"],
):
    im = ax.pcolormesh(xx, yy, z, cmap="viridis", vmin=vmin, vmax=vmax, shading="auto")
    ax.set_title(title)
    ax.set_xlabel("x1"); ax.set_ylabel("x2")
fig.colorbar(im, ax=axes, shrink=0.85)
plt.show()
"""),
    ("md", """## What just happened?

* `LinearTreeRegressor` fits axis-aligned splits with a linear regression at every leaf.
* `HyperplaneTreeRegressor` lifts X via a learned set of integer-weight directions (`max_weight=2`, `num_terms=2`) and fits the same kind of tree on the lifted features. Splits can now follow oblique angles.
* On Branin the two are comparable at this leaf budget — Branin's curvature is mostly axis-aligned around its three minima, so the oblique splits don't help much. HT pays off more clearly when the target has diagonal structure (e.g., `y = sin(x0 + x1)`); see notebook 06 for a steam-table example where HT wins decisively.
"""),
]


# -- 02_uncertainty ------------------------------------------------------
NB02 = [
    ("md", """# 02 · Uncertainty quantification

Three methods, side by side:

* **Linear propagation** — closed-form, computed from leaf statistics saved at fit time.
* **Quadratic difference** — refits each leaf with quadratic features and reports `|linear - quadratic|`.
* **Mondrian leaf conformal** — distribution-free intervals with finite-sample coverage, calibrated on a held-out set.
"""),
    ("code", """import os
os.environ["JAX_ENABLE_X64"] = "1"

import jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

from jax_ldt import (
    LinearTreeRegressor,
    LinearPropagationUQ,
    QuadraticUQ,
    ConformalCalibrator,
)
"""),
    ("md", "## Train + calibration split on a noisy 1D toy"),
    ("code", """rng = np.random.default_rng(42)
# Use a larger N so the empirical-coverage estimate has lower variance.
# The conformal guarantee is *marginal*; finite-sample fluctuations are
# ~sqrt(alpha*(1-alpha)/N_test), which is roughly +/-1.5 pts at N_test=1500.
N = 4000
X = rng.uniform(-3, 3, size=(N, 1))
noise = 0.1 + 0.3 * (X[:, 0] > 0)  # heteroscedastic
y = np.sin(X[:, 0]) + noise * rng.standard_normal(N)

# 60/20/20 train/cal/test
perm = rng.permutation(N)
tr, cal, te = np.split(perm, [int(0.6 * N), int(0.8 * N)])
X_tr, y_tr = X[tr], y[tr]
X_cal, y_cal = X[cal], y[cal]
X_te, y_te = X[te], y[te]

# 1D: hyperplanes don't add anything, so use the axis-aligned tree.
model = LinearTreeRegressor(
    max_depth=5, max_bins=8, min_samples_leaf=20,
).fit(X_tr, y_tr)

print(f"train MAE: {float(jnp.mean(jnp.abs(model.predict(X_tr) - y_tr))):.3f}")
print(f"test  MAE: {float(jnp.mean(jnp.abs(model.predict(X_te) - y_te))):.3f}")
"""),
    ("md", "## Linear-propagation and quadratic UQ"),
    ("code", """sigma_lp = np.asarray(LinearPropagationUQ().predict(model.tree_, X_te))
quq = QuadraticUQ(ridge=1e-5).calibrate(model.tree_, X_tr, y_tr)
sigma_q = np.asarray(quq.predict(model.tree_, X_te))

print(f"linprop sigma  mean={sigma_lp.mean():.3f}  median={np.median(sigma_lp):.3f}")
print(f"quadratic dev mean={sigma_q.mean():.3f}  median={np.median(sigma_q):.3f}")
"""),
    ("md", "## Mondrian leaf conformal"),
    ("code", """calib = ConformalCalibrator(
    alpha=0.1, mondrian=True, min_calibration_per_leaf=5,
).calibrate(model, X_cal, y_cal)
lo, hi = calib.predict_interval(X_te, model=model)
lo = np.asarray(lo); hi = np.asarray(hi)

coverage = float(np.mean((y_te >= lo) & (y_te <= hi)))
mean_width = float(np.mean(hi - lo))
print(f"Empirical 90% coverage on test: {coverage:.3f}  (target: 0.90)")
print(f"Mean interval width:           {mean_width:.3f}")
"""),
    ("md", "## Visualise"),
    ("code", """xs = np.linspace(-3, 3, 300).reshape(-1, 1)
yh = np.asarray(model.predict(xs))
sigma_xs = np.asarray(LinearPropagationUQ().predict(model.tree_, xs))
lo_xs, hi_xs = calib.predict_interval(xs, model=model)
lo_xs, hi_xs = np.asarray(lo_xs), np.asarray(hi_xs)

fig, ax = plt.subplots(figsize=(8, 4))
ax.fill_between(xs[:, 0], lo_xs, hi_xs, alpha=0.25, label="Conformal 90%")
ax.fill_between(
    xs[:, 0], yh - sigma_xs, yh + sigma_xs,
    alpha=0.25, color="C2", label="Linprop ±σ",
)
ax.scatter(X_te, y_te, s=10, alpha=0.4, label="test", color="k")
ax.plot(xs[:, 0], yh, color="C0", label="model")
ax.plot(xs[:, 0], np.sin(xs[:, 0]), color="r", linestyle="--", label="truth")
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.legend(loc="lower left")
plt.show()
"""),
    ("md", """## Reading the plot

* **Conformal 90%** band has *marginal* coverage close to 90% on average over calibration draws — a single small calibration set fluctuates by roughly `±sqrt(alpha*(1-alpha)/N_test)` (≈1.5 percentage points at this size). The band is wider where leaves contain noisier residuals (Mondrian effect).
* **Linprop ±σ** is cheap but is a Gaussian-heuristic approximation; it does *not* guarantee coverage.
* The two together let you triage where the model is confident vs. extrapolating.

If a `UserWarning` mentions sparse leaves, the default `sparse_leaf_strategy="global"` borrows the global residual quantile for those leaves — preserving marginal coverage but losing per-leaf exchangeability there. Use `sparse_leaf_strategy="skip"` if you'd rather get `NaN` intervals than a leaky guarantee on those buckets.
"""),
]


# -- 03_active_learning --------------------------------------------------
NB03 = [
    ("md", """# 03 · Active learning: minimise a Rosenbrock-like surface

Drive the surrogate around a bowl using `ExpectedImprovement` + `GreedyMaxMinBatchSelector`.
"""),
    ("code", """import os
os.environ["JAX_ENABLE_X64"] = "1"

import jax
jax.config.update("jax_enable_x64", True)

import numpy as np
import matplotlib.pyplot as plt

from jax_ldt import (
    ActiveLearner,
    HyperplaneTreeRegressor,
    ExpectedImprovement,
    GreedyMaxMinBatchSelector,
)
"""),
    ("md", "## Define the test objective"),
    ("code", """target = np.array([0.4, -0.8])

def f(X):
    return ((X - target) ** 2).sum(axis=1)

bounds = np.array([[-2.0, 2.0], [-2.0, 2.0]])
"""),
    ("md", "## Set up the loop"),
    ("code", """def factory():
    return HyperplaneTreeRegressor(
        max_depth=4, max_bins=6, min_samples_leaf=6,
        max_weight=1, num_terms=2,
    )

loop = ActiveLearner(
    model_factory=factory,
    acquisition=ExpectedImprovement(direction="min"),
    batcher=GreedyMaxMinBatchSelector(diversity_weight=0.4),
    bounds=bounds,
    batch_size=6,
    seed=11,
)

# initial random data
rng = np.random.default_rng(11)
X0 = rng.uniform(bounds[:, 0], bounds[:, 1], size=(8, 2))
loop.tell(X0, f(X0))
print(f"initial best y: {loop.y_observed.min():.3f}")
"""),
    ("md", "## Run 10 rounds of batch-6 acquisition"),
    ("code", """best_history = [float(loop.y_observed.min())]
for _ in range(10):
    bid, X_batch = loop.ask()
    y_batch = f(X_batch)
    loop.tell(bid, y_batch)
    best_history.append(float(loop.y_observed.min()))

print(f"best y after 10 rounds: {best_history[-1]:.4f} (true min = 0)")
"""),
    ("md", "## Visualise convergence and acquired points"),
    ("code", """fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)

axes[0].plot(best_history, "o-")
axes[0].set_xlabel("round"); axes[0].set_ylabel("best observed y")
axes[0].set_yscale("log")
axes[0].set_title("Convergence (lower is better)")

# scatter of acquired points coloured by acquisition order
ax = axes[1]
g = 80
xx, yy = np.meshgrid(np.linspace(-2, 2, g), np.linspace(-2, 2, g))
zz = ((np.column_stack([xx.ravel(), yy.ravel()]) - target) ** 2).sum(axis=1).reshape(xx.shape)
ax.contourf(xx, yy, zz, levels=20, cmap="Greys", alpha=0.6)
ax.scatter(*X0.T, color="k", marker="x", label="initial")
acquired = loop.X_observed[len(X0):]
ax.scatter(*acquired.T, c=np.arange(len(acquired)), cmap="viridis", s=40, label="acquired")
ax.scatter(*target, color="red", marker="*", s=180, label="true min")
ax.set_xlim(-2, 2); ax.set_ylim(-2, 2)
ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.legend()
ax.set_title("Acquisition trajectory")
plt.show()
"""),
    ("md", """## Save / resume the campaign

`loop.save("campaign.json")` writes everything needed to resume — observed data, RNG state, pending batches, history. The trained tree itself is *not* persisted: `ActiveLearner.load(...)` refits it from the data, so the JSON is decoupled from the internal `Tree` layout.
"""),
    ("code", """import tempfile, os
with tempfile.TemporaryDirectory() as td:
    path = os.path.join(td, "campaign.json")
    loop.save(path)
    resumed = ActiveLearner.load(
        path, model_factory=factory,
        acquisition=ExpectedImprovement(direction="min"),
        batcher=GreedyMaxMinBatchSelector(diversity_weight=0.4),
    )
    print("resumed:", resumed.X_observed.shape, "obs / best y =", resumed.y_observed.min())
"""),
]


# -- 04_mip_optimization -------------------------------------------------
NB04 = [
    ("md", """# 04 · MIP optimisation: minimise a tree surrogate with `discopt`

Train a HyperplaneTree on a quadratic, then ask discopt to find its
piecewise-linear minimum. No Pyomo or OMLT required.
"""),
    ("code", """import os
os.environ["JAX_ENABLE_X64"] = "1"

import jax
jax.config.update("jax_enable_x64", True)

import numpy as np

import discopt
from jax_ldt import LinearTreeRegressor
from jax_ldt.export import embed_in_discopt_model

print("discopt", discopt.__version__)
"""),
    ("md", "## Train a small surrogate"),
    ("code", """rng = np.random.default_rng(0)
X = rng.uniform(-1.5, 1.5, size=(150, 2))
y = (X ** 2).sum(axis=1) + 0.1 * X[:, 0] * X[:, 1]
model = LinearTreeRegressor(max_depth=3, max_bins=4, min_samples_leaf=15).fit(X, y)
print(f"surrogate MAE: {float(np.mean(np.abs(model.predict(X) - y))):.4f}, leaves: {model.num_leaves}")
"""),
    ("md", """## Embed the tree in a `discopt.Model`

`embed_in_discopt_model` adds:
1. lifted-feature equality constraints,
2. one binary `z_k` per leaf with `Σ z_k = 1`,
3. big-M routing constraints for every internal split,
4. bilinear leaf regressions linearised with big-M.

It returns a discopt expression you can use as an objective or constraint.
"""),
    ("code", """m = discopt.Model("min-tree")
x = m.continuous("x", shape=(2,), lb=-1.5, ub=1.5)
y_expr = embed_in_discopt_model(model, m, x, big_m=10.0)
m.minimize(y_expr[0])
result = m.solve()
x_star = np.asarray(result.x["x"])
print("argmin:", x_star.round(3))
print("min y :", float(result.objective))
print("in-sample y range:", y.min(), "...", y.max())
"""),
    ("md", """The recovered minimum is at or below the smallest training point, since discopt is solving the surrogate's piecewise-linear minimum exactly (not an interpolation). For a non-trivial example with constraints or mixed-integer variables, just add them to `m` alongside `x`.
"""),
]


# -- 05_onnx_export ------------------------------------------------------
NB05 = [
    ("md", """# 05 · Export to ONNX and round-trip via `onnxruntime`

Demonstrates that the hand-built ONNX graph reproduces predictions to numerical precision in any standard ONNX runtime.
"""),
    ("code", """import os
os.environ["JAX_ENABLE_X64"] = "1"

import jax
jax.config.update("jax_enable_x64", True)

import numpy as np
import onnxruntime as ort

from jax_ldt import (
    HyperplaneTreeRegressor,
    to_onnx,
    to_json,
    from_json,
    predict_tree,
)
"""),
    ("md", "## Train and export"),
    ("code", """rng = np.random.default_rng(0)
X = rng.uniform(-2, 2, size=(300, 3))
y = X[:, 0] ** 2 - X[:, 1] * X[:, 2]
model = HyperplaneTreeRegressor(
    max_depth=4, max_bins=6, min_samples_leaf=12, max_weight=1, num_terms=2,
).fit(X, y)

import tempfile, os
tmp = tempfile.mkdtemp()
onnx_path = os.path.join(tmp, "tree.onnx")
to_onnx(model, onnx_path)
size_kb = os.path.getsize(onnx_path) / 1024
print(f"wrote {onnx_path}: {size_kb:.1f} KB")
"""),
    ("md", "## Round-trip through onnxruntime"),
    ("code", """sess = ort.InferenceSession(onnx_path)
X_test = X[:50].astype(np.float64)
yh_jax = np.asarray(model.predict(X_test))
yh_onnx = sess.run(None, {"X": X_test})[0].reshape(-1)

max_diff = float(np.max(np.abs(yh_jax - yh_onnx)))
print(f"max |jax - onnx|: {max_diff:.2e}")
np.testing.assert_allclose(yh_jax, yh_onnx, atol=1e-9)
print("round-trip OK to 1e-9")
"""),
    ("md", "## JSON spec round-trip too"),
    ("code", """json_path = os.path.join(tmp, "tree.json")
to_json(model, json_path)
tree = from_json(json_path)
yh_json = np.asarray(predict_tree(tree, X_test))
np.testing.assert_allclose(yh_json, yh_jax, atol=1e-12)
print("JSON round-trip OK to 1e-12")
"""),
    ("md", """## Two artifacts, one source of truth

* **JSON** is the canonical, human-readable format. Use it to inspect a trained tree, version-control it, or feed it to a custom solver.
* **ONNX** is the export-for-other-runtimes format. The same file can be loaded by `onnxruntime` or other ONNX-compatible deployment toolchains (it is not an OMLT input; for Pyomo use `embed_in_pyomo_model`, see notebook 07) — *we* don't depend on any of those at runtime.
"""),
]


# -- 06_steam_tables ------------------------------------------------------
NB06 = [
    ("md", """# 06 · Steam tables via active learning (paper case study)

Reproduces the **pressure-enthalpy → temperature** (PHT) surrogate from
Sunshine et al. 2025 (Section 4, Figure 9), but trained the right way
for an expensive simulator: with the active-learning loop from
notebook 03, treating IAPWS-97 as the oracle.

We:

1. Wrap `iapws.IAPWS97` as the oracle. (Real life: a slow CFD or
   process simulator. We use IAPWS for reproducibility.)
2. Seed with a 32-point Sobol design covering the
   pressure × enthalpy box.
3. Run 12 rounds of batch-32 uncertainty-driven acquisition. Each
   round refits the `HyperplaneTreeRegressor` on every observed point
   and proposes 32 new points where the leaf-level σ is largest.
4. Compare to a passive-baseline HT trained on the same total budget
   sampled uniformly at random.
5. Visualise the active-learning trajectory on top of the IAPWS
   phase diagram and reproduce the leaf-partition figure from the
   paper.

**Why this is interesting**: AL spends its evaluation budget on the
hard part of the surface — the vapor-liquid envelope, where T changes
most steeply — instead of wasting samples on the smooth liquid /
superheated regions. With a few hundred IAPWS calls we recover MAE
similar to the dense 10 000-point grid baseline.
"""),
    ("code", """import os
os.environ["JAX_ENABLE_X64"] = "1"

import jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
import iapws

from jax_ldt import (
    ActiveLearner,
    HyperplaneTreeRegressor,
    UncertaintySampler,
    GreedyMaxMinBatchSelector,
    to_onnx,
)

print("iapws", iapws.__version__, "  jax", jax.__version__)
"""),
    ("md", """## The IAPWS oracle

For each `(P, h)` pair we ask `iapws.IAPWS97` for the temperature.
A handful of `(P, h)` combinations fall outside the valid range —
iapws raises in that case. The active learner can handle that
gracefully: we run the oracle one row at a time and report back only
the points that succeeded via the index-aligned `tell` API.
"""),
    ("code", """def iapws_T(X):
    \"\"\"Vectorised IAPWS-97 oracle. Returns (T, valid_mask).\"\"\"
    X = np.asarray(X, dtype=np.float64)
    T = np.full(X.shape[0], np.nan)
    for i in range(X.shape[0]):
        try:
            T[i] = iapws.IAPWS97(P=float(X[i, 0]), h=float(X[i, 1])).T
        except Exception:
            pass
    return T, np.isfinite(T)


# Search box: pressure 0.1-25 MPa, enthalpy 50-3700 kJ/kg.
bounds = np.array([[0.1, 25.0], [50.0, 3700.0]], dtype=np.float64)
"""),
    ("md", """## Set up the active-learning loop

* Surrogate: `HyperplaneTreeRegressor` with `max_weight=2`,
  `num_terms=2` — the paper's recommended setting for problems with
  diagonal structure.
* Acquisition: `UncertaintySampler` (linprop σ from leaf statistics).
* Batcher: `GreedyMaxMinBatchSelector` so each batch spreads itself
  out instead of clustering on the highest-uncertainty cell.
* Budget: 32 initial Sobol points + 12 rounds × 32 acquired = 416
  total IAPWS evaluations.
"""),
    ("code", """def make_ht():
    return HyperplaneTreeRegressor(
        criterion="mae",
        max_depth=7,
        max_bins=8,
        min_samples_leaf=8,
        ridge=1e-5,
        max_weight=2,
        num_terms=2,
    )


loop = ActiveLearner(
    model_factory=make_ht,
    acquisition=UncertaintySampler(),
    batcher=GreedyMaxMinBatchSelector(diversity_weight=0.3),
    bounds=bounds,
    batch_size=32,
    seed=2026,
)
"""),
    ("md", """## Seed the loop

We draw 32 quasi-random Sobol points, evaluate IAPWS, and feed the
ones that succeeded as the initial training set.
"""),
    ("code", """from scipy.stats import qmc

sobol = qmc.Sobol(d=2, seed=42)
seed_u = sobol.random(64)
seed_X = bounds[:, 0] + seed_u * (bounds[:, 1] - bounds[:, 0])
seed_T, seed_valid = iapws_T(seed_X)
seed_X, seed_T = seed_X[seed_valid], seed_T[seed_valid]
print(f"initial design: {seed_X.shape[0]} valid points (out of 64 Sobol candidates)")

loop.tell(seed_X, seed_T)
print(f"initial test fit: {loop.X_observed.shape[0]} points, "
      f"current model has {loop.model.num_leaves} leaves")
"""),
    ("md", """## Hold-out test set

To track convergence honestly, we precompute a 1500-point uniform test
set with valid IAPWS data. The active learner never sees this set.
"""),
    ("code", """rng = np.random.default_rng(99)
test_X = rng.uniform(bounds[:, 0], bounds[:, 1], size=(2000, 2))
test_T, test_valid = iapws_T(test_X)
test_X, test_T = test_X[test_valid][:1500], test_T[test_valid][:1500]
print(f"test set: {test_X.shape[0]} points, T range "
      f"[{test_T.min():.1f}, {test_T.max():.1f}] K")
"""),
    ("md", """## Run 12 rounds of acquisition

For each round we ask the loop for 32 candidates, evaluate IAPWS, and
report back via `tell(batch_id, T_observed, indices=...)`. Indices
limit the response to candidates IAPWS could actually evaluate.
"""),
    ("code", """def mae(yh, yt):
    return float(np.mean(np.abs(np.asarray(yh) - yt)))


history = []
n_evals_history = []
test_mae_history = [mae(loop.model.predict(test_X), test_T)]
n_evals_history.append(loop.X_observed.shape[0])

for r in range(12):
    bid, X_batch = loop.ask()
    T_batch, mask_batch = iapws_T(X_batch)
    valid_idx = list(np.where(mask_batch)[0])
    loop.tell(bid, T_batch[mask_batch], indices=valid_idx)

    test_mae = mae(loop.model.predict(test_X), test_T)
    history.append((r, len(valid_idx), test_mae, loop.model.num_leaves))
    n_evals_history.append(loop.X_observed.shape[0])
    test_mae_history.append(test_mae)
    print(
        f"round {r:2d}  +{len(valid_idx):3d} valid points  "
        f"total {loop.X_observed.shape[0]:4d}  "
        f"leaves={loop.model.num_leaves:3d}  "
        f"test MAE={test_mae:6.2f} K"
    )

ht_al = loop.model
"""),
    ("md", """## Passive baseline

To gauge how much the active selection helps, we train an identically
configured HT on the same total number of *uniformly random* points.
"""),
    ("code", """rng_pass = np.random.default_rng(2027)
n_total = loop.X_observed.shape[0]
pass_X = rng_pass.uniform(bounds[:, 0], bounds[:, 1], size=(int(n_total * 1.4), 2))
pass_T, pass_valid = iapws_T(pass_X)
pass_X, pass_T = pass_X[pass_valid][:n_total], pass_T[pass_valid][:n_total]

ht_passive = make_ht().fit(pass_X, pass_T)

mae_al = mae(ht_al.predict(test_X), test_T)
mae_pass = mae(ht_passive.predict(test_X), test_T)
print(f"AL HT      n={n_total}  leaves={ht_al.num_leaves:3d}  test MAE={mae_al:.3f} K")
print(f"passive HT n={n_total}  leaves={ht_passive.num_leaves:3d}  test MAE={mae_pass:.3f} K")
"""),
    ("md", """## Convergence and acquired-point trajectory

Left: test MAE vs. evaluation budget — the AL curve typically beats
the passive baseline once the loop has homed in on the VLE band.
Right: the (P, h) phase diagram with seed points (×) and acquired
points coloured by round; you can see the loop concentrate samples
on the steep part of the surface.
"""),
    ("code", """# Phase-diagram backdrop: dense IAPWS truth on a coarse grid
g = 80
hh_grid, pp_grid = np.meshgrid(
    np.linspace(bounds[1, 0], bounds[1, 1], g),
    np.linspace(bounds[0, 0], bounds[0, 1], g),
    indexing="xy",
)
T_truth = np.full(pp_grid.shape, np.nan)
for i in range(pp_grid.shape[0]):
    for j in range(pp_grid.shape[1]):
        try:
            T_truth[i, j] = iapws.IAPWS97(P=float(pp_grid[i, j]), h=float(hh_grid[i, j])).T
        except Exception:
            pass
mask = np.isfinite(T_truth)

fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), constrained_layout=True)

axes[0].plot(n_evals_history, test_mae_history, "o-", label="AL")
axes[0].axhline(mae_pass, color="C1", linestyle="--",
                label=f"passive @ n={n_total}")
axes[0].set_xlabel("# IAPWS evaluations")
axes[0].set_ylabel("test MAE [K]")
axes[0].set_yscale("log")
axes[0].legend()
axes[0].set_title("Active learning convergence")

axes[1].pcolormesh(
    np.where(mask, hh_grid, np.nan),
    np.where(mask, pp_grid, np.nan),
    np.where(mask, T_truth, np.nan),
    cmap="viridis", shading="auto", alpha=0.6,
)
seed_n = seed_X.shape[0]
all_obs = loop.X_observed
acquired = all_obs[seed_n:]
round_index = np.repeat(
    np.arange(len(history)),
    [h[1] for h in history],
)
axes[1].scatter(seed_X[:, 1], seed_X[:, 0], marker="x", s=18,
                color="k", label="Sobol seed")
sc = axes[1].scatter(acquired[:, 1], acquired[:, 0], c=round_index,
                     cmap="plasma", s=18, edgecolor="white", linewidth=0.3,
                     label="acquired")
axes[1].set_xlabel("enthalpy h [kJ/kg]")
axes[1].set_ylabel("pressure P [MPa]")
axes[1].set_title("AL trajectory on IAPWS phase diagram")
fig.colorbar(sc, ax=axes[1], label="round")
axes[1].legend(loc="upper right")
plt.show()
"""),
    ("md", """## Phase diagram with the AL surrogate

Same figure as the paper (and as our notebook 06 baseline): truth on
the left, AL-trained HT prediction in the middle, leaf partition on
the right. The leaf partition shows the oblique cuts the AL run
discovered along the vapor-liquid envelope.
"""),
    ("code", """Xg = np.column_stack([pp_grid.ravel(), hh_grid.ravel()])
T_pred = np.asarray(ht_al.predict(Xg)).reshape(pp_grid.shape)
leaves = np.asarray(ht_al.apply(Xg)).reshape(pp_grid.shape)

fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), constrained_layout=True)
vmin = float(np.nanmin(T_truth))
vmax = float(np.nanmax(T_truth))
im0 = axes[0].pcolormesh(hh_grid, pp_grid, np.where(mask, T_truth, np.nan),
                         cmap="viridis", vmin=vmin, vmax=vmax, shading="auto")
axes[0].set_title("IAPWS-97 truth")
im1 = axes[1].pcolormesh(hh_grid, pp_grid, np.where(mask, T_pred, np.nan),
                         cmap="viridis", vmin=vmin, vmax=vmax, shading="auto")
axes[1].set_title(f"AL-trained HT ({ht_al.num_leaves} leaves, "
                  f"n={loop.X_observed.shape[0]})")
# overlay hyperplane cuts as straight line segments. Walk the tree and
# for each internal node clip the split hyperplane to the polytope of
# ancestor inequalities, giving exactly the segment that bounds two
# leaf regions in plot (h, P) coordinates.
from matplotlib.collections import LineCollection

tree = ht_al.tree_
A = np.asarray(tree.transform_matrix)            # (n_features_in=2, n_lifted)
is_leaf = np.asarray(tree.is_leaf)
feature = np.asarray(tree.feature)
threshold = np.asarray(tree.threshold)
left = np.asarray(tree.left)
right = np.asarray(tree.right)

def _clip_halfplane(poly, a, b, c):
    \"\"\"Return poly ∩ {a*x + b*y <= c} via Sutherland-Hodgman.\"\"\"
    if not poly:
        return []
    out = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        dp = a * p[0] + b * p[1] - c
        dq = a * q[0] + b * q[1] - c
        p_in, q_in = dp <= 1e-12, dq <= 1e-12
        if p_in and q_in:
            out.append(q)
        elif p_in and not q_in:
            t = dp / (dp - dq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
        elif not p_in and q_in:
            t = dp / (dp - dq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
            out.append(q)
    return out

def _line_x_polygon(poly, a, b, c):
    \"\"\"Intersection of the line a*x + b*y = c with convex polygon poly.\"\"\"
    pts = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        dp = a * p[0] + b * p[1] - c
        dq = a * q[0] + b * q[1] - c
        if dp == 0:
            pts.append(p)
        elif dp * dq < 0:
            t = dp / (dp - dq)
            pts.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return pts

# X column order is [P, h]; plot axes are (x=h, y=P).
# Split (X @ A)[:, f] <= t  →  A[0,f]*P + A[1,f]*h <= t
# In plot coords (h, P): coefs are (A[1,f], A[0,f]).
h_min, h_max = float(hh_grid.min()), float(hh_grid.max())
p_min, p_max = float(pp_grid.min()), float(pp_grid.max())
root_poly = [(h_min, p_min), (h_max, p_min), (h_max, p_max), (h_min, p_max)]

segs = []
stack = [(0, root_poly)]
while stack:
    node, poly = stack.pop()
    if is_leaf[node] or not poly:
        continue
    f = int(feature[node])
    t = float(threshold[node])
    a, b = float(A[1, f]), float(A[0, f])  # coefs of (h, P)
    pts = _line_x_polygon(poly, a, b, t)
    if len(pts) >= 2:
        segs.append([pts[0], pts[-1]])
    stack.append((int(left[node]), _clip_halfplane(poly, a, b, t)))
    stack.append((int(right[node]), _clip_halfplane(poly, -a, -b, -t)))
axes[1].add_collection(LineCollection(segs, colors="k", linewidths=0.6))
axes[2].pcolormesh(hh_grid, pp_grid, np.where(mask, leaves, -1),
                   cmap="tab20", shading="auto")
axes[2].set_title("HT leaf partition")
for ax in axes:
    ax.set_xlabel("enthalpy h [kJ/kg]")
axes[0].set_ylabel("pressure P [MPa]")
fig.colorbar(im0, ax=axes[:2], shrink=0.85, label="T [K]")
plt.show()
"""),
    ("md", """## Export

The AL-trained model is just a regular tree — it round-trips through
ONNX and JSON the same way as any other.
"""),
    ("code", """import tempfile, os
tmp = tempfile.mkdtemp()
onnx_path = os.path.join(tmp, "pht_ht_al.onnx")
to_onnx(ht_al, onnx_path)
print(f"wrote {onnx_path}: {os.path.getsize(onnx_path) / 1024:.1f} KB")

import onnxruntime as ort
sess = ort.InferenceSession(onnx_path)
yh_jax = np.asarray(ht_al.predict(test_X[:200]))
yh_onnx = sess.run(None, {"X": test_X[:200].astype(np.float64)})[0].reshape(-1)
print(f"max |jax - onnx| = {np.max(np.abs(yh_jax - yh_onnx)):.2e}")
"""),
    ("md", """## Reading the result

* The convergence panel shows that AL pulls test MAE down faster
  than the passive baseline once the surrogate has resolved the
  liquid and vapor regions and starts spending its budget on the
  vapor-liquid envelope.
* The trajectory panel shows acquired points clustering along the
  steep parts of the IAPWS surface — exactly where a passive uniform
  sample would waste evaluations on already-easy regions.
* The right figure shows the AL-trained HT producing the same
  qualitative phase diagram as the paper's dense-grid model but with
  a fraction of the IAPWS calls.

For the full heat-exchanger MINLP that consumes this surrogate, see
the paper's Section 4 and `docs/discopt_integration.md`. Once the
surrogate is exported via `to_onnx` or embedded with
`embed_in_discopt_model`, the optimisation step doesn't care whether
the training data came from a dense grid or an active-learning loop.
"""),
]


# -- 07_pyomo_embedding --------------------------------------------------
NB07 = [
    ("md", """# 07 · Optimise a tree surrogate in Pyomo

Train a HyperplaneTree, embed it in a Pyomo model with `embed_in_pyomo_model`, and solve the resulting MILP with HiGHS. The embedding is exact: the MILP's objective *is* the tree's piecewise-linear prediction, so the solver returns the surrogate's global optimum, with or without extra constraints.

Requires `pip install jax-ldt[pyomo] highspy`.
"""),
    ("code", """import os
os.environ["JAX_ENABLE_X64"] = "1"

import jax
jax.config.update("jax_enable_x64", True)

import matplotlib.pyplot as plt
import numpy as np
import pyomo
import pyomo.environ as pyo

from jax_ldt import HyperplaneTreeRegressor
from jax_ldt.export import embed_in_pyomo_model

solver = pyo.SolverFactory("appsi_highs")
print("pyomo", pyomo.__version__, "| HiGHS available:", solver.available())
"""),
    ("md", "## Train a surrogate"),
    ("code", """def f(X):
    return (X[:, 0] - 0.5) ** 2 + 2 * (X[:, 1] + 0.3) ** 2 + 0.5 * np.sin(3 * X[:, 0])

rng = np.random.default_rng(0)
X = rng.uniform(-2, 2, size=(600, 2))
y = f(X)
model = HyperplaneTreeRegressor(
    max_depth=5, max_bins=8, min_samples_leaf=15, max_weight=1, num_terms=2,
).fit(X, y)
print(f"train MAE: {np.mean(np.abs(model.predict(X) - y)):.3f}, leaves: {model.num_leaves}")
"""),
    ("md", """## Embed it in a Pyomo model

`embed_in_pyomo_model(model, m, x)` adds a sub-block `m.tree` holding the lifted hyperplane features, one binary per leaf, big-M routing constraints for every split, and big-M-linearised leaf regressions. It returns one Pyomo variable per output target. The big-M constants are computed per split and per leaf from the bounds on `m.x`, so always give the inputs finite bounds.
"""),
    ("code", """m = pyo.ConcreteModel()
m.x = pyo.Var(range(2), bounds=(-2, 2))
y_tree = embed_in_pyomo_model(model, m, m.x)
m.obj = pyo.Objective(expr=y_tree[0], sense=pyo.minimize)

n_bin = sum(v.is_binary() for v in m.component_data_objects(pyo.Var))
n_con = sum(1 for _ in m.component_data_objects(pyo.Constraint))
print(f"lifted features: {len(m.tree.xt)}, binaries: {n_bin}, constraints: {n_con}")
"""),
    ("md", "## Unconstrained minimum"),
    ("code", """res = solver.solve(m)
print(res.solver.termination_condition)
x_unc = np.array([pyo.value(m.x[i]) for i in range(2)])
print("argmin x :", x_unc.round(4))
print("MILP y   :", round(pyo.value(m.obj), 4))

# Sanity check against a dense grid of predictions.
g = np.linspace(-2, 2, 201)
G = np.stack(np.meshgrid(g, g), axis=-1).reshape(-1, 2)
yG = np.asarray(model.predict(G))
print("grid min :", round(float(yG.min()), 4))
"""),
    ("md", """The MILP finds a lower value than any grid point. Where is it? Trees are *discontinuous* at their splits, and the optimum of a piecewise-linear function often sits right on a split. Let's look at which split hyperplanes pass through `x*`, and what `predict` gives just either side.
"""),
    ("code", """t = model.tree_
xt = x_unc @ np.asarray(t.transform_matrix)        # lifted features at x*
internal = np.where(~np.asarray(t.is_leaf))[0]
gap = xt[np.asarray(t.feature)[internal]] - np.asarray(t.threshold)[internal]
print("splits through x* (node, x'_f - t):",
      [(int(n), f"{d:.1e}") for n, d in zip(internal, gap) if abs(d) < 1e-9])

active = [k for k in m.tree.z if pyo.value(m.tree.z[k]) > 0.5]
print("MILP active leaf index:", active)
for dx in (-1e-7, 0.0, 1e-7):
    p = x_unc + np.array([0.0, dx])
    print(f"predict(x* + [0, {dx:+.0e}]) = {float(model.predict(p[None])[0]):+.4f}")
print("true f(x*) =", round(float(f(x_unc[None])[0]), 4))
"""),
    ("md", """`x*` lies on the root split (x1 = t, up to ~1e-15), where the surrogate jumps from about -0.32 (left leaf) to +0.32 (right leaf). The MILP's value is attained by the left leaf, which owns the boundary (`predict` sends `x'_f <= t` left), and `predict` just below the split reproduces it. At `x*` itself the solver's answer is ~1e-15 on the wrong side of the threshold, within its feasibility tolerance, so `predict(x*)` lands in the right leaf.

Two take-aways: the MILP optimises the tree itself, not an approximation of it; and surrogate optima often sit on a discontinuity, where the tree's value is an artefact of the fit (the true `f` here is ~0.33). Always check the optimum against the true model, and consider a deeper tree or more data near the optimum.

## Adding constraints

Because the surrogate is just part of a Pyomo model, any other constraints compose naturally. Here we require `x0 + x1 >= 1`, which excludes the unconstrained optimum.
"""),
    ("code", """m.cut = pyo.Constraint(expr=m.x[0] + m.x[1] >= 1)
solver.solve(m)
x_con = np.array([pyo.value(m.x[i]) for i in range(2)])
print("argmin x :", x_con.round(3), " (x0 + x1 =", round(x_con.sum(), 3), ")")
print("MILP y   :", round(pyo.value(m.obj), 4))
print("grid min :", round(float(yG[G.sum(axis=1) >= 1].min()), 4))
"""),
    ("code", """fig, ax = plt.subplots(figsize=(5.5, 4.5))
cs = ax.contourf(g, g, yG.reshape(len(g), len(g)), levels=30, cmap="viridis")
fig.colorbar(cs, ax=ax, label="tree prediction")
ax.plot(g, 1 - g, "w--", lw=1, label="x0 + x1 = 1")
ax.plot(*x_unc, "r*", ms=14, label="unconstrained optimum")
ax.plot(*x_con, "o", mfc="orange", mec="k", ms=9, label="constrained optimum")
ax.set(xlim=(-2, 2), ylim=(-2, 2), xlabel="x0", ylabel="x1")
ax.legend(loc="lower left", fontsize=8)
plt.tight_layout()
"""),
    ("md", """The faceted contours are the hyperplane tree's oblique leaf regions; the optima sit on region boundaries or corners, as expected for a piecewise-linear objective.

## Checking the embedding pointwise

Fixing `x` turns the MILP into an evaluation of the tree. The embedded output should match `model.predict` everywhere.
"""),
    ("code", """m.cut.deactivate()
P = rng.uniform(-1.9, 1.9, size=(10, 2))
errs = []
for p in P:
    for i in range(2):
        m.x[i].fix(float(p[i]))
    solver.solve(m)
    errs.append(abs(pyo.value(m.obj) - float(model.predict(p[None])[0])))
m.x.unfix()
print(f"max |MILP - predict| over {len(P)} points: {max(errs):.1e}")
"""),
    ("md", """## Notes

* The sub-block name defaults to `tree`; pass `name=...` to embed several surrogates in one model.
* `x_vars` can be an indexed `Var` or any list of Pyomo variables or linear expressions, so the tree's inputs can be derived quantities of a larger model.
* The formulation is a pure MILP, so any Pyomo MILP solver (HiGHS, Gurobi, CPLEX, CBC, ...) works; it also composes with nonlinear constraints in an MINLP.
* At a split threshold, `predict` routes left; the MILP may route either way. Pass `boundary_eps > 0` if the tie-break matters.
"""),
]


# -- 08_custom_node_models -----------------------------------------------
NB08 = [
    ("md", """# 08 · Custom node models: robust and monotone trees

By default every node is fitted by ridge least squares. `grow_tree(..., node_model=...)` replaces both the node fit and the split score with your own. This notebook builds two node models on synthetic data:

1. **Robust leaves**: least absolute deviations, for data with outliers. We then optimize the tree with `discopt`.
2. **Monotone leaves**: nonnegative slopes, for a response known to increase with its inputs.

Node models work with `grow_tree`, not with the regressor classes. The optimization section requires `pip install jax-ldt[discopt,pyomo] highspy`.
"""),
    ("code", """import os
import warnings
os.environ["JAX_ENABLE_X64"] = "1"

import jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

import discopt
from jax_ldt import predict_tree
from jax_ldt.export import embed_in_discopt_model, embed_in_pyomo_model
from jax_ldt.tree_core import grow_tree
"""),
    ("md", """## A reusable base class

A node model has two methods: `fit` returns a node's coefficients and loss, and `score_splits` returns a loss for every candidate split. Both must use the same loss.

The base class below does the bookkeeping once for single-target problems. A candidate split is two weighted fits with 0/1 weights, so `vmap` can score all of them together. Note the shapes: `thresholds` is `(B, K)` but the scores are `(K, B)`. Subclasses only supply `solve` and `loss`.
"""),
    ("code", """class BatchedNodeModel:
    \"\"\"Single-target node model. Subclasses define solve(A, y, w) and loss(r, w).\"\"\"

    def __init__(self):
        self._fit = jax.jit(self._fit_node)
        self._score = jax.jit(self._score_candidates)

    def _fit_node(self, A, y, w):
        theta = self.solve(A, y, w)
        return theta, self.loss(y - A @ theta, w)

    def _score_candidates(self, A, y, w, X_split, thresholds):
        def one(x, t):
            below = x <= t
            left = self.solve(A, y, w * below)
            right = self.solve(A, y, w * ~below)
            return self.loss(y - jnp.where(below, A @ left, A @ right), w)

        per_feature = jax.vmap(one, in_axes=(None, 0))
        return jax.vmap(per_feature)(X_split.T, thresholds.T)  # (K, B)

    @staticmethod
    def _design(ctx):
        A = jnp.column_stack([jnp.ones(len(ctx.X_t)), ctx.X_t])
        return A * jnp.asarray(ctx.linear_columns, dtype=A.dtype)

    def fit(self, ctx):
        theta, loss = self._fit(self._design(ctx), ctx.y[:, 0], ctx.mask)
        return theta[:, None], loss

    def score_splits(self, ctx, thresholds, split_features, valid):
        X_split = ctx.X_t[:, jnp.array(split_features)]
        s = self._score(self._design(ctx), ctx.y[:, 0], ctx.mask, X_split, thresholds)
        return np.where(valid, np.asarray(s), np.inf)


def weighted_mean(v, w):
    return jnp.sum(v * w) / jnp.maximum(jnp.sum(w), 1.0)


def rmse(tree, X, truth):
    return float(np.sqrt(np.mean((np.asarray(predict_tree(tree, X)) - truth) ** 2)))
"""),
    ("md", """## 1. Robust leaves

`criterion="mae"` only changes how splits are *chosen*. The leaves are still least squares, so outliers pull them away from the data. This model minimises the absolute error in the leaves too, by iteratively reweighted least squares.
"""),
    ("code", """class LeastAbsoluteDeviations(BatchedNodeModel):
    def solve(self, A, y, w):
        ridge = 1e-5 * jnp.eye(A.shape[1])

        def weighted_ls(v):
            Av = A * v[:, None]
            return jnp.linalg.solve(Av.T @ A + ridge, Av.T @ y)

        def step(theta, _):
            return weighted_ls(w / jnp.maximum(jnp.abs(y - A @ theta), 1e-4)), None

        return jax.lax.scan(step, weighted_ls(w), None, length=40)[0]

    def loss(self, r, w):
        return weighted_mean(jnp.abs(r), w)


def f_robust(X):
    return np.sin(3 * X[:, 0]) + X[:, 1] ** 2


def robust_data(seed, n=800):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, 2))
    clean = f_robust(X) + 0.05 * rng.standard_normal(n)
    outlier = rng.random(n) < 0.1              # 10% of rows read too high
    return X, clean, clean + outlier * rng.exponential(5.0, n)


kw = dict(max_depth=3, max_bins=8, min_samples_leaf=25)
lad = LeastAbsoluteDeviations()
X_test = np.random.default_rng(100).uniform(-1, 1, (5000, 2))
truth = f_robust(X_test)

results = {k: [] for k in ("default", "default, outliers dropped, refit", "robust node model",
                           "default, outlier-free data")}
for seed in range(6):
    X, clean, y = robust_data(seed)
    default = grow_tree(X, y, **kw)
    res = np.abs(y - np.asarray(predict_tree(default, X)))
    keep = res < 3 * 1.4826 * np.median(res)   # the usual 3-MAD rule
    trees = (default, grow_tree(X[keep], y[keep], **kw), grow_tree(X, y, node_model=lad, **kw),
             grow_tree(X, clean, **kw))
    for name, t in zip(results, trees):
        results[name].append(rmse(t, X_test, truth))

print("RMSE to the true function, 6 random datasets")
for name, v in results.items():
    print(f"  {name:34s} {np.mean(v):.3f} +/- {np.std(v):.3f}")
"""),
    ("md", """The robust tree is close to a tree fitted without any outliers. Dropping outliers and refitting helps, but it relies on residuals from a fit the outliers have already distorted.
"""),
    ("code", """X, clean, y = robust_data(0)
default, robust = grow_tree(X, y, **kw), grow_tree(X, y, node_model=lad, **kw)
g = np.linspace(-1, 1, 400)
line = np.column_stack([g, np.zeros_like(g)])
near = np.abs(X[:, 1]) < 0.25

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(X[near, 0], y[near], ".", color="0.7", label="data with |x1| < 0.25")
ax.plot(g, f_robust(line), "k--", lw=1.5, label="truth")
ax.plot(g, predict_tree(default, line), color="C1", lw=2, label="default")
ax.plot(g, predict_tree(robust, line), color="C0", lw=2, label="robust node model")
ax.set(xlabel="x0  (x1 = 0)", ylabel="y", ylim=(-2, 5), title="Outliers pull the default leaves up")
ax.legend(fontsize=8)
plt.tight_layout()
"""),
    ("md", """## Optimize the robust tree with discopt

Outliers matter even more in optimization, because the solver seeks out the spikes they create. The result of `grow_tree` is an ordinary `Tree`, so `embed_in_discopt_model` works unchanged. We maximise each surrogate over the box and evaluate the *true* function at the point discopt returns. The best possible value is 2.
"""),
    ("code", """# The adapter's helper variables have no declared bounds, which discopt warns about.
warnings.filterwarnings("ignore", message="Variables with very large or infinite", category=UserWarning)


def maximize_tree(tree, fixed=None):
    m = discopt.Model("surrogate")
    x = m.continuous("x", shape=(2,), lb=-1.0, ub=1.0)
    y_hat = m.continuous("y_hat", lb=-50.0, ub=50.0)
    m.subject_to(y_hat == embed_in_discopt_model(tree, m, x)[0])
    if fixed is not None:
        for i in range(2):
            m.subject_to(x[i] == float(fixed[i]))
    m.maximize(y_hat)
    result = m.solve()
    assert result.status == "optimal", result.status
    return np.asarray(result.x["x"]), float(result.x["y_hat"])


optima = {"default": [], "default, outliers dropped, refit": [], "robust node model": []}
for seed in range(6):
    X, clean, y = robust_data(seed)
    default = grow_tree(X, y, **kw)
    res = np.abs(y - np.asarray(predict_tree(default, X)))
    keep = res < 3 * 1.4826 * np.median(res)
    trees = (default, grow_tree(X[keep], y[keep], **kw), grow_tree(X, y, node_model=lad, **kw))
    for name, t in zip(optima, trees):
        x_opt, y_hat = maximize_tree(t)
        optima[name].append((y_hat, f_robust(x_opt[None])[0]))

print("At the surrogate's maximum      predicted   true mean   true worst   (6 random datasets)")
for name, v in optima.items():
    v = np.array(v)
    print(f"{name:32s} {v[:, 0].mean():8.2f} {v[:, 1].mean():11.2f} {v[:, 1].min():12.2f}")

# Exactness check: pin x and compare discopt with predict_tree (t is the last robust tree).
pts = np.random.default_rng(1).uniform(-0.98, 0.98, (5, 2))
errs = [abs(maximize_tree(t, p)[1] - float(predict_tree(t, p[None])[0])) for p in pts]
print(f"max |discopt - predict_tree| over {len(pts)} points: {max(errs):.1e}")
"""),
    ("md", """The default tree promises values the true function cannot reach, and its optimum can be a poor operating point. The robust tree's optimum is close to the true one. It is still the *surrogate's* optimum, so check it against the real process.

### The same problem in Pyomo

`embed_in_pyomo_model` builds the same kind of big-M formulation, solved here with HiGHS. Both routes should find the same optimum.
"""),
    ("code", """def maximize_tree_pyomo(tree):
    m = pyo.ConcreteModel()
    m.x = pyo.Var(range(2), bounds=(-1, 1))
    y_hat = embed_in_pyomo_model(tree, m, m.x)[0]
    m.obj = pyo.Objective(expr=y_hat, sense=pyo.maximize)
    result = pyo.SolverFactory("appsi_highs").solve(m)
    assert result.solver.termination_condition == "optimal"
    return np.array([pyo.value(m.x[i]) for i in range(2)]), pyo.value(y_hat)


print("dataset   discopt     Pyomo   |difference|   discopt x            Pyomo x")
for seed in range(6):
    X, _, y = robust_data(seed)
    t = grow_tree(X, y, node_model=lad, **kw)
    (x_d, y_d), (x_p, y_p) = maximize_tree(t), maximize_tree_pyomo(t)
    print(f"{seed:7d} {y_d:9.5f} {y_p:9.5f} {abs(y_d - y_p):14.1e}   {str(x_d.round(4)):20s} {x_p.round(4)}")
"""),
    ("md", """## 2. Monotone leaves

Conversion in a plug-flow reactor with a first-order irreversible reaction rises with temperature and with residence time. With few, noisy measurements, a default tree can fit leaves that slope the wrong way. This model constrains every slope to be nonnegative, using coordinate descent on the normal equations.

Both inputs are scaled to [0, 1]: temperature spans 500 to 650 K and residence time 0.1 to 2.1 (in units of 1/k at 600 K).
"""),
    ("code", """class Monotone(BatchedNodeModel):
    def solve(self, A, y, w):
        X = A[:, 1:]                           # centring removes the intercept
        n = jnp.maximum(jnp.sum(w), 1.0)
        x_mean, y_mean = w @ X / n, w @ y / n
        Xc = X - x_mean
        G = (Xc * w[:, None]).T @ Xc + 1e-5 * jnp.eye(X.shape[1])
        v = Xc.T @ (w * (y - y_mean))

        def sweep(b, _):
            for j in range(X.shape[1]):
                b = b.at[j].set(jnp.maximum(0.0, b[j] + (v[j] - G[j] @ b) / G[j, j]))
            return b, None

        b = jax.lax.scan(sweep, jnp.zeros(X.shape[1]), None, length=60)[0]
        return jnp.concatenate([jnp.array([y_mean - x_mean @ b]), b])

    def loss(self, r, w):
        return weighted_mean(jnp.abs(r), w)


def conversion(X):
    T, tau = 500 + 150 * X[:, 0], 0.1 + 2 * X[:, 1]
    return 1 - np.exp(-tau * np.exp(-9000 * (1 / T - 1 / 600)))


def reactor_data(seed, n=150):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n, 2))
    return X, conversion(X) + 0.08 * rng.standard_normal(n)


kw_r = dict(max_depth=3, max_bins=8, min_samples_leaf=10)
mono = Monotone()
rng = np.random.default_rng(200)
P = rng.uniform(0, 1, (5000, 2))
P_up = P.copy()                                # the same points, one input raised by up to 0.1
rows, cols = np.arange(len(P)), rng.integers(0, 2, len(P))
P_up[rows, cols] = np.minimum(1.0, P_up[rows, cols] + 0.1)


def wrong_sign(tree):
    slopes = np.asarray(tree.leaf_params)[np.asarray(tree.is_leaf)][:, 1:, 0]
    return np.mean((slopes < 0).any(axis=1))


def wrong_step(tree):
    return np.mean(np.asarray(predict_tree(tree, P_up)) < np.asarray(predict_tree(tree, P)) - 1e-9)


print(f"{'6 random datasets':20s} {'RMSE':>14s} {'wrong-sign leaves':>18s} {'wrong-way steps':>16s}")
for name, model in (("default", None), ("monotone", mono)):
    trees = [grow_tree(*reactor_data(s), node_model=model, **kw_r) for s in range(6)]
    e = [rmse(t, P, conversion(P)) for t in trees]
    print(f"{name:20s} {np.mean(e):.3f} +/- {np.std(e):.3f} {np.mean([wrong_sign(t) for t in trees]):18.1%} "
          f"{np.mean([wrong_step(t) for t in trees]):16.1%}")
"""),
    ("md", """No monotone leaf has a wrong-sign slope, while accuracy is about the same. The gain is physical consistency rather than a better fit.

**The tree is not globally monotone.** Leaves are fitted independently, so the prediction can still step *down* where it crosses a split. Those are the remaining wrong-way steps. Slope constraints did not improve optima in our tests for this reason: the solver tends to sit on those jumps.

## Notes

* **When a node model is not worth it.** Try the simple fix first. For a 90% quantile, for example, shifting each leaf of a default tree by its own residual quantile did as well as a quantile node model when we tried it.
* **Uncertainty.** `QuadraticUQ` and `LinearPropagationUQ` are derived for least-squares leaves; do not assume they hold for other fits.
* `grow_tree` does not apply `criterion` and `ridge` when a node model is given. It passes them on as `ctx.criterion` and `ctx.ridge`; the models here ignore them.
"""),
]


def _write_and_register(stem: str, cells: list[tuple[str, str]]) -> Path:
    nb = make_nb(cells)
    path = HERE / f"{stem}.ipynb"
    with path.open("w") as f:
        nbformat.write(nb, f)
    return path


def main() -> list[Path]:
    out: list[Path] = []
    out.append(_write_and_register("01_quickstart", NB01))
    out.append(_write_and_register("02_uncertainty", NB02))
    out.append(_write_and_register("03_active_learning", NB03))
    out.append(_write_and_register("04_mip_optimization", NB04))
    out.append(_write_and_register("05_onnx_export", NB05))
    out.append(_write_and_register("06_steam_tables", NB06))
    out.append(_write_and_register("07_pyomo_embedding", NB07))
    out.append(_write_and_register("08_custom_node_models", NB08))
    return out


if __name__ == "__main__":
    paths = main()
    for p in paths:
        print(f"wrote {p.relative_to(HERE.parent)}")
