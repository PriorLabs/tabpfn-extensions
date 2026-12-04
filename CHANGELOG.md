# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.7.0] - 2026-12-04

### Added

- Add `MonotoneTabPFNRegressor` and `MonotoneTabPFNClassifier`, which make TabPFN predictions monotone in chosen features without retraining. ([#424](https://github.com/PriorLabs/tabpfn-extensions/pull/424))
- The monotone wrappers accept non-numeric free features, such as strings; only the constrained features must be numeric. ([#425](https://github.com/PriorLabs/tabpfn-extensions/pull/425))

### Changed

- `bayesian_optimization.propose_next_point` now maximises EI with a gradient-free sampled optimiser (2048 uniform candidates, then three rounds of shrinking Gaussian refinement around the top 16) and works with an ordinary `TabPFNRegressor`. Gradient ascent on EI is still available via `n_refine_steps > 0`, which needs `differentiable_input=True`, but is off by default. ([#411](https://github.com/PriorLabs/tabpfn-extensions/pull/411))
- Document `fit` and `predict` of the monotone wrappers, and name the classifier's classes by sorted order in its docstrings. ([#426](https://github.com/PriorLabs/tabpfn-extensions/pull/426))

### Fixed

- Development and release tooling no longer trusts the compromised eMudhra (emSign) CAs: pinned certifi, uv, pip and pypa/gh-action-pypi-publish are bumped to their fixed releases. ([#413](https://github.com/PriorLabs/tabpfn-extensions/pull/413))
- Fix `TabPFNUnsupervisedModel.impute` and `generate_synthetic_data` crashing on GPU with "Expected all tensors to be on the same device" by moving sampled values to the device of the table being filled. ([#421](https://github.com/PriorLabs/tabpfn-extensions/pull/421))


## [0.6.3] - 2026-09-21

### Added

- Add AutoHurdleRegressor for zero-inflated regression with configurable estimators and quantile grids, mean, median, and quantile predictions, and a Facebook Comment Volume example. ([#395](https://github.com/PriorLabs/tabpfn-extensions/pull/395))
- Add an example that fits the Amazon Bestseller task of MulTaBench with `TabPFNWithImages`, on the numeric fields, on the picture and on both. ([#398](https://github.com/PriorLabs/tabpfn-extensions/pull/398))
- Add the `image` extra: `pip install "tabpfn-extensions[image]"` installs transformers, torchvision and pillow, the dependencies of the image extension. ([#399](https://github.com/PriorLabs/tabpfn-extensions/pull/399))
- Add the `image` extension: `TabPFNWithImages` and `ImageTransformer` turn declared image columns, file paths, base64 strings, bytes or PIL images, into frozen DINOv3 features before TabPFN sees them. ([#400](https://github.com/PriorLabs/tabpfn-extensions/pull/400))
- Add the internals of the image extension: PIL decoding of image cells, given as base64, bytes, a file path or a PIL image, `image_to_bytes`, and the frozen DINOv3 encoder with its image processor. ([#401](https://github.com/PriorLabs/tabpfn-extensions/pull/401))


## [0.6.2] - 2026-09-03

### Fixed

- Support the KV cache advice for endpoint-backed models: a self-hosted, SageMaker or Foundry estimator is no longer told its backend cannot cache, and is instead pointed at `use_kv_cache=True` when the cache is off. ([#393](https://github.com/PriorLabs/tabpfn-extensions/pull/393))


## [0.6.1] - 2026-09-01

### Fixed

- `interpretability.class_vote` reproduces `predict_proba` exactly only in full precision; the docstring now says so, and the test covering that identity pins `inference_precision=torch.float32` instead of flaking on CPUs where TabPFN enables bf16 autocast. ([#382](https://github.com/PriorLabs/tabpfn-extensions/pull/382))
- Outlier detection no longer fails with `'numpy.ndarray' object has no attribute 'clone'` when the unsupervised model runs on the TabPFN client. ([#390](https://github.com/PriorLabs/tabpfn-extensions/pull/390))
- `get_tabpfn_inf_explainer` now works with the remote backends: a model built with `inference_config={"PASSTHROUGH_INF": True}` is accepted instead of being rejected as unsupported, so inf-masking SHAP is no longer limited to local models. ([#391](https://github.com/PriorLabs/tabpfn-extensions/pull/391))


## [0.6.0] - 2026-08-19

### Added

- Add `interpretability.get_decoder_readout`, which extracts TabPFN's classification-head (`ManyClassDecoder`) attention weights over the training rows for each test row (weights sum to 1), exposing the prediction as a label-vote over training points. A companion `class_vote` collapses the weights by training label to reproduce `predict_proba`, and `examples/interpretability/decoder_readout_example.py` visualizes the readout on a 2D projection of the model's embeddings. ([#363](https://github.com/PriorLabs/tabpfn-extensions/pull/363))

### Changed

- Bumped the `tabpfn` version to 8.3.0 ([#365](https://github.com/PriorLabs/tabpfn-extensions/pull/365))
- `interpretability.get_decoder_readout` now reads the per-training-row attention weights from the classification head's own `ManyClassDecoder.attention_weights` (added in `tabpfn` 8.3.0) instead of re-deriving them by replaying the head's query/key projection, softmax scaling and scaled-dot-product softmax. The returned weights are unchanged, and the readout no longer has to track upstream changes to the head's attention math. ([#376](https://github.com/PriorLabs/tabpfn-extensions/pull/376))
- Bumped the `tabpfn` version to 8.4.0 ([#380](https://github.com/PriorLabs/tabpfn-extensions/pull/380))


## [0.5.0] - 2026-07-28

### Breaking Changes

- The `dag` argument of `TabPFNUnsupervisedModel.generate_synthetic_data()` and `impute()` must now specify every feature as a key; parentless features are declared explicitly with an empty list (`{i: []}`). Partial DAGs previously gave unlisted features an empty parent list silently, sampling them marginally (independent of everything else) — rarely what a caller constraining a subset of features intends. An incomplete DAG now raises `ValueError` naming the missing features. ([#348](https://github.com/PriorLabs/tabpfn-extensions/pull/348))
- Removed the deprecated `AutoTabPFNClassifier`/`AutoTabPFNRegressor` (`post_hoc_ensembles`) and `TunedTabPFNClassifier`/`TunedTabPFNRegressor` (`hpo`) extensions, including their extras. Both had been deprecated since the v3 release. ([#361](https://github.com/PriorLabs/tabpfn-extensions/pull/361))

### Added

- Example scripts in `examples/` are now exercised in CI via a fast per-PR smoke test (path-filtered to example changes), guarding against examples that stop running. ([#327](https://github.com/PriorLabs/tabpfn-extensions/pull/327))
- Add a `bayesian_optimization` extension using TabPFN as the surrogate model, following the PFNs4BO approach (Mueller et al., ICML 2023): `expected_improvement` computes EI in closed form from TabPFN's predicted bar distribution (no Gaussian assumption), and `propose_next_point` screens random candidates and refines the best ones by gradient ascent on EI via `differentiable_input=True`. Ships with an end-to-end example on the Hartmann-6 benchmark and a new `bayesian_optimization` optional-dependency extra (`tabpfn>=8.1.0`; `botorch` for the example's benchmark objective). ([#343](https://github.com/PriorLabs/tabpfn-extensions/pull/343))
- Add a full run mode (`EXAMPLE_FULL=1`) to the example tests — every example runs at full size (`FAST_TEST_MODE` stripped) to completion, and a timeout is a failure — plus a scheduled GPU workflow (`test_examples_full.yml`) that runs it every two days. The slow `feature_selection`, `pdp_example`, and `pval_crt_demo` examples now shrink under `FAST_TEST_MODE=1` so the PR smoke gate verifies them to completion. ([#360](https://github.com/PriorLabs/tabpfn-extensions/pull/360))

### Changed

- Document the `bayesian_optimization` extension in the README: listed under Available Extensions, linked its runnable example, and noted it requires the local `tabpfn` package. ([#352](https://github.com/PriorLabs/tabpfn-extensions/pull/352))
- Cap the optional `lightgbm` dependency below 4.7.0, which reports no license on PyPI and fails the CI license check. ([#366](https://github.com/PriorLabs/tabpfn-extensions/pull/366))

### Fixed

- Repaired example scripts that had stopped running: raised the `interpretability` extra's `shapiq` floor to `>=1.2.0` (needed for `class_index` and `TabPFNExplainer`) so the SHAP/shapiq examples work again, and fixed the `unsupervised.experiments` import in the DAG example. ([#327](https://github.com/PriorLabs/tabpfn-extensions/pull/327))
- Fixed `ClientTabPFNRegressor.predict(..., output_type="full")` raising on `tabpfn>=8.1`: the wrapper imported the removed `tabpfn.model.bar_distribution` module before calling the client, discarding the compatible `criterion` tabpfn-client already returns. The wrapper's `predict` override is removed entirely — tabpfn-client (>= 0.2.7, the version that started attaching the criterion itself) now handles all output types, un-breaking e.g. `TabPFNUnsupervisedModel.outliers()` on the client backend and forwarding output types such as `output_type="quantiles"` instead of silently returning means. The version floor is enforced: constructing `ClientTabPFNRegressor` with an older tabpfn-client raises an `ImportError` asking to upgrade, instead of failing much later with a bare `KeyError: 'criterion'`. Note that `predict(X, output_type=None)` is no longer accepted on the client backend; omit the argument for the default (mean) prediction, matching the local `tabpfn` API. ([#354](https://github.com/PriorLabs/tabpfn-extensions/pull/354))
- Bayesian optimization now works on CUDA machines: `expected_improvement` moves the raw-space bar distribution to the logits' device (TabPFN builds it on cpu, crashing EI with a device mismatch), and the example moves its botorch benchmark objective to the evaluation device so the bounds buffer matches the candidate tensors. ([#360](https://github.com/PriorLabs/tabpfn-extensions/pull/360))
- The GPU CI job now actually exercises the Bayesian optimization and CRT extensions on cuda: their tests select the device via the shared `TEST_DEVICE` (cuda when available) instead of pinning `device="cpu"`. ([#364](https://github.com/PriorLabs/tabpfn-extensions/pull/364))


## [0.4.3] - 2026-07-17

### Breaking Changes

- Require `tabpfn>=8.0.0` (was `>=7.0.0`). The class-count limit is now read directly from the model's inference config, so the fallback that assumed a 10-class cap for older TabPFN builds has been removed. ([#312](https://github.com/PriorLabs/tabpfn-extensions/pull/312))

### Added

- Add `CPMDATabPFNRegressor` function to obtain better uncertainty estimates when there are missing values in the features. Conformal prediction is used conditional on missing masks. ([#231](https://github.com/PriorLabs/tabpfn-extensions/pull/231))
- `score_classification` now accepts `"auroc"` as an alias for `"roc"`, so callers can use either name interchangeably (e.g. scripts passing `"auroc"` no longer fall through to the wrong scoring path). ([#280](https://github.com/PriorLabs/tabpfn-extensions/pull/280))
- Support an optional `dag` argument in `TabPFNUnsupervisedModel.impute()` and `generate_synthetic_data()` to condition synthesis/imputation on a known causal structure (features processed in topological order, each conditioned on its DAG parents). ([#306](https://github.com/PriorLabs/tabpfn-extensions/pull/306))
- Added a GPU CI job (`test_gpu`) that runs the test suite on an `ubuntu-22.04-4core-gpu` runner with CUDA forced, mirroring TabPFN's `test_gpu` job, to give the package GPU code-path coverage. ([#322](https://github.com/PriorLabs/tabpfn-extensions/pull/322))
- The unsupervised `GenerateSyntheticDataExperiment` and `OutlierDetectionUnsupervisedExperiment` `run()` methods now accept a `categorical_features` argument to designate which columns are categorical, plus a `should_plot` flag to skip plotting. ([#326](https://github.com/PriorLabs/tabpfn-extensions/pull/326))
- Add `simple_impute`, a fast, lightweight column-by-column missing-value imputer in `unsupervised` — a single-pass alternative to `TabPFNUnsupervisedModel.impute()`. ([#335](https://github.com/PriorLabs/tabpfn-extensions/pull/335))
- Add `get_tabpfn_inf_explainer`, a shapiq explainer that masks absent features with `+inf` so TabPFN's native missing-value handling absorbs them (no sampling, one forward pass per coalition). Requires the model to be built with `inference_config={"PASSTHROUGH_INF": True}` (`tabpfn>=8.1.0`). ([#344](https://github.com/PriorLabs/tabpfn-extensions/pull/344))

### Changed

- `infer_categorical_features` now treats columns with up to 40 unique values as categorical (was 10), requires more than 10 samples per category on average (replacing the flat 100-row guard), and keeps caller-declared categoricals regardless of cardinality; whether the model can predict that many classes is now a separate check. ([#312](https://github.com/PriorLabs/tabpfn-extensions/pull/312))
- Removed the unused, always-empty `test_utils` module from the `tabpfn_extensions` package namespace. ([#318](https://github.com/PriorLabs/tabpfn-extensions/pull/318))
- The shapiq interpretability explainers now route to OddSHAP for first-order Shapley values (`index="SV"`) and ProxySHAP for interaction indices instead of shapiq's `auto` default (KernelSHAP/KernelSHAPIQ); each wrapper gained `approximator` (to override the routing) and `random_state` (for reproducible coalition sampling) arguments. This needs `shapiq>=1.6.0` (Python >= 3.12) plus the `xgboost` and `lightgbm` surrogate backends; on older setups the routing falls back to `auto` with a warning. ([#345](https://github.com/PriorLabs/tabpfn-extensions/pull/345))

### Fixed

- `score_classification` no longer slices `y_pred[:, 1]` based on the number of unique labels in `y_true`, which produced incorrect ROC AUC scores for multiclass predictions whose `y_true` subset happened to contain only two classes. Positive-class selection and missing-class handling are now delegated to `safe_roc_auc_score`. ([#280](https://github.com/PriorLabs/tabpfn-extensions/pull/280))
- `TabPFNUnsupervisedModel.density_` now models the requested feature for the unconditional term of the chain-rule decomposition instead of always using the first column. Previously every feature permutation in `outliers` (and `outliers_pdf`/`outliers_pmf`) opened with the first column's marginal — double-counting feature 0 and dropping the first permuted feature's marginal — and `generate_synthetic_data` sampled the first generated feature of each permutation from the first column's distribution. ([#307](https://github.com/PriorLabs/tabpfn-extensions/pull/307))
- Fix `TabPFNUnsupervisedModel.outliers` crashing on the MPS backend by casting the target to the logits dtype before moving it to the device. ([#311](https://github.com/PriorLabs/tabpfn-extensions/pull/311))
- Infer TabPFN's supported class count from the model (`utils.get_max_num_classes`) instead of hard-coding it to 10, so the unsupervised model and `ManyClassClassifier` work correctly with TabPFN-3's higher class limit. `TabPFNUnsupervisedModel` now raises a clear error naming the column that needs a missing classifier/regressor, instead of a cryptic `AttributeError` on `None`. ([#312](https://github.com/PriorLabs/tabpfn-extensions/pull/312))
- `TabPFNUnsupervisedModel` imputation/density now fits each column's conditional model only on rows whose target value is observed, instead of keeping rows with a missing target and replacing their label with 0. This removes a bias toward 0 and, when fitting on the same data being imputed, stops the query rows from leaking into their own training context. ([#313](https://github.com/PriorLabs/tabpfn-extensions/pull/313))
- Fix TabPFN backend selection in `get_tabpfn_models()`. Selecting the API/client backend (`USE_TABPFN_LOCAL=false`) with `tabpfn-client` installed previously raised a `NameError` at import time, because the client wrapper classes were not bound to the names the selector reads; they now are, so API inference resolves correctly. Backend selection is also now strict and symmetric: the requested backend is used and, when it is not installed, an `ImportError` naming that backend is raised instead of silently falling back to the other one (which could hide a broken local setup or trigger unexpected API calls). ([#315](https://github.com/PriorLabs/tabpfn-extensions/pull/315))
- `GenerateSyntheticDataExperiment` and `OutlierDetectionUnsupervisedExperiment` no longer treat every selected feature as categorical, which previously caused numerical columns to be generated as integers. ([#326](https://github.com/PriorLabs/tabpfn-extensions/pull/326))
- Clarify doc string for GenerateSyntheticDataExperiment in "unsupervised" extension. ([#338](https://github.com/PriorLabs/tabpfn-extensions/pull/338))


## [0.4.2] - 2026-06-02

### Added

- `TabPFNEmbedding` now provides a standard scikit-learn `fit` / `transform` / `fit_transform` interface, so it composes with sklearn workflows. `fit_transform` produces out-of-fold embeddings when `n_fold >= 2`; `transform` uses a final full-data model. The previous `get_embeddings(...)` method is retained for backward compatibility. ([#298](https://github.com/PriorLabs/tabpfn-extensions/pull/298))
- `interpretability.shapiq_to_shap_explanation(...)` bridge helper (new `interpretability/shap.py` module) that converts a `shapiq` explanation into a `shap.Explanation`, so you can compute Shapley values with `shapiq` but plot with the `shap` library without writing the loop/stack/baseline boilerplate. ([#292](https://github.com/PriorLabs/tabpfn-extensions/pull/292))
- New examples: bar-distribution / predictive-distribution plotting for regression uncertainty (`examples/predictive_distribution/`) ([#299](https://github.com/PriorLabs/tabpfn-extensions/pull/299)), and multi-output regression + multi-label classification via sklearn's `MultiOutputRegressor` / `MultiOutputClassifier` (`examples/multioutput/`) ([#297](https://github.com/PriorLabs/tabpfn-extensions/pull/297)).
- Add an automated release pipeline based on TabPFN's pattern: workflows for opening release PRs, auto-tagging on merge, and publishing to PyPI via trusted publishing with a manual approval gate. Per-PR changelog fragments via Towncrier (see `changelog/README.md`). ([#278](https://github.com/PriorLabs/tabpfn-extensions/pull/278))

### Changed

- `feature_selection` now returns a structured `FeatureSelectionResult` (carrying the selected features and the before/after cross-validation scores) instead of the raw sequential-feature-selector object, and logs progress when `verbose` is set. CV scores are now always computed and returned. ([#293](https://github.com/PriorLabs/tabpfn-extensions/pull/293))
- `TabPFNEmbedding.fit(...)` now returns `self` (was `None`) and takes `X, y` (was `X_train, y_train`), to follow the scikit-learn estimator protocol. ([#298](https://github.com/PriorLabs/tabpfn-extensions/pull/298))

### Fixed

- Numerical overflow in the unsupervised outlier-detection "diffuse density" combiner. `outliers()` now computes the arithmetic mean of densities in log space via the logsumexp identity, fixing overflow on diffuse-density inputs. ([#291](https://github.com/PriorLabs/tabpfn-extensions/pull/291), closes [#289](https://github.com/PriorLabs/tabpfn-extensions/issues/289))

### Removed

- The empty `classifier_as_regressor` install extra and its stale README reference. The underlying module was removed long ago; the extra was a no-op. ([#300](https://github.com/PriorLabs/tabpfn-extensions/pull/300))


<!-- Towncrier inserts release sections immediately below the Unreleased
heading at release time. PRs do not edit this file directly; they add a
fragment file under changelog/ — see changelog/README.md. -->

## [0.4.1] - 2026-05-11

### Fixed
- `misc/sklearn_compat.py` import failure on `scikit-learn` 1.8+. Upstream renamed `sklearn.utils.validation._is_pandas_df` to `is_pandas_df` (no underscore prefix), which made every `from tabpfn_extensions import ...` immediately `ImportError` on a fresh install resolving sklearn 1.8. Re-vendored `misc/sklearn_compat.py` from the upstream [sklearn-compat](https://github.com/sklearn-compat/sklearn-compat) 0.1.5 release (was 0.1.3, March 2025); the new version has a proper `# Upgrading for scikit-learn 1.8` block plus general cleanups. Only `validate_data` is consumed downstream and its signature hasn't changed. Caught by a TestPyPI smoke install of 0.4.0 before publishing to real PyPI — 0.4.0 was never published.

## [0.4.0] - 2026-05-11

### Added
- KV-cache support across extensions where it materially helps (improved with TabPFN-3 — earlier `tabpfn` versions degrade gracefully with a `UserWarning`):
  - New `tabpfn_extensions.utils.warn_if_no_kv_cache(model, *, context)` helper that warns when a TabPFN model isn't configured with `fit_mode="fit_with_cache"` or when `executor_.keep_cache_on_device` is `False` post-fit. Recognises the `tabpfn-client` backend and emits an alternative recommendation instead of misleading guidance (#284).
  - `pval_crt.tabpfn_crt`: new `use_kv_cache: bool = True` keyword argument. Enabling it sets `fit_mode="fit_with_cache"` on the internal predictive model and `keep_cache_on_device=True` after fit, with a graceful fallback when the installed `tabpfn` doesn't support the cache (#284).
  - `interpretability/pdp.partial_dependence_plots`: warns via `warn_if_no_kv_cache` when handed a TabPFN estimator (#284).
  - `interpretability/get_tabpfn_imputation_explainer`: same warn helper applied; defaults `imputer="baseline"` (one forward pass per coalition, ~50× faster than the previous `marginal` imputer with no faithfulness loss in practice) (#283).
- `examples/interpretability/{shap,shapiq}_example.py` rewritten around California housing (regression, d=8, exact budget 2^8 = 256) and both engage the KV cache (#283).

### Changed
- `ManyClassClassifier(estimator=TabPFNClassifier(), ...).fit(X, y)` no longer requires an explicit `alphabet_size`. The wrapper now reads `MAX_NUMBER_OF_CLASSES` via the base estimator's `get_inference_config()` when available (v3 → 160). For older `tabpfn` releases that don't have `get_inference_config()`, it falls back to the historical hardcoded default of 10 if the base estimator's class lives in a `tabpfn`-prefixed module; non-TabPFN estimators still get the explicit-alphabet `ValueError`. The previous `estimator.max_num_classes_` fallback has been dead since this repo's initial commit — removed (#282).
- `README.md` overhauled: dropped the workflow mermaid graph, removed RF-PFN / large-datasets references, retagged deprecated extensions, and reworded the many-class entry so it no longer hardcodes "10 classes" (#284).
- `examples/README.md` refreshed to match the on-disk tree; `hpo/` and `phe/` example directories explicitly tagged as deprecated (#284).
- `interpretability/README.md` updated to drop the SHAP section and document the KV-cache + baseline-imputer expectations (#283).

### Deprecated
- `AutoTabPFNClassifier` and `AutoTabPFNRegressor` (`post_hoc_ensembles/sklearn_interface.py`). Construction now emits a `DeprecationWarning`; a banner comment marks the module deprecated. Scheduled for removal in a future release (#284).
- `TunedTabPFNClassifier` and `TunedTabPFNRegressor` (`hpo/tuned_tabpfn.py`). Same treatment (#284).

### Removed
- The `rf_pfn` package (`RandomForestTabPFN*` / `DecisionTreeTabPFN*`), its tests (`tests/test_rf_pfn.py`, `tests/test_dt_pfn.py`), the `rf_pfn = []` optional-dependency extra, and the `examples/rf_pfn/` and `examples/large_datasets/` example directories (#284).
- The `sklearn_ensembles` package (`tabpfn_extensions.sklearn_ensembles`) and its module-level imports. No external callers in the repo (#284).
- The legacy `interpretability/shap.py` adapter and the `shap` runtime dependency. The `shapiq`-based path supersedes it, including for plotting (`shap.Explanation` wrappers still work with `shap.plots.*`) (#283).
- `interpretability/experiments.py` — dead code. No callers anywhere in the repo, and internally referenced a `tabpfn.scripts.estimator.interpretability` path that no longer exists in current `tabpfn` (#284).
- The `dt_pfn` `model_type` branch from `hpo/search_space.py` / `hpo/tuned_tabpfn.py` and the matching test arm; depended on the removed `rf_pfn` package (#284).

### Fixed
- KV-cache wiring degrades gracefully when the installed `tabpfn` doesn't support it:
  - The PDP example (`examples/interpretability/pdp_example.py`) wraps construct + fit in a `try/except (TypeError, ValueError, NotImplementedError)`, so it works on both older local `tabpfn` (which raises `ValueError` / `NotImplementedError` at fit time) and the `tabpfn-client` backend (which raises `TypeError` on the constructor kwarg). The fallback emits a `UserWarning` recommending an upgrade (#284).
  - `pval_crt.tabpfn_crt` is local-only by design (it raises `ImportError` at import time if `tabpfn` isn't installed). Its fallback catches `ValueError` / `NotImplementedError` from older local `tabpfn`; it doesn't need to catch `TypeError` because the client backend can't reach this code path (#284).

### Notes
- `tabpfn` dependency pin remains `>=7.0.0` for this release. KV-cache examples need TabPFN-3 to actually engage the cache; on earlier `tabpfn` they emit a `UserWarning` and run without the speedup.
- TabEBM remains broken against any released `tabpfn` ≥ 7.x because `tabpfn.config` was removed upstream. This is a pre-existing latent bug, tracked separately ([RES-1541](https://linear.app/priorlabs/issue/RES-1541)).

## [0.3.0] - 2026-04-24

### Added
- Conditional Randomization Test (CRT) based p-value / hypothesis testing extension using TabPFN (#237).
- AutoTabPFN diagnostics and per-checkpoint AutoGluon limits (#272, PRI-269).

### Changed
- Widened `tabpfn` dependency cap from `<7` to `<8` (#259). This allows `tabpfn-extensions` to resolve against `tabpfn >= 7.x` (TabPFN v2.6). Fixes the Colab issue where `tabpfn-extensions[all]` transitively pinned `tabpfn` to `6.4.1` (v2.5 model).
- Standardized random state handling across Random Forest extensions (#235).
- Added license checks to CI (#238).

### Removed
- **BREAKING**: `scikit-survival` is no longer installed by the `[all]` or `[survival]` extras (#269). It is excluded due to its GPL-3.0 license. If you use `SurvivalTabPFN`, install it manually:

  ```
  pip install scikit-survival
  ```

  A clear `ImportError` with install instructions is raised when `SurvivalTabPFN` is imported without `scikit-survival` present.

### Fixed
- Hotfix in the `unsupervised` module (#249).
- Removed flaky `test_crt_handles_irrelevant_feature` (#256).

## [0.2.1] - 2025-11-07

### Added

### Changed
- Updated tabpfn dependency to 6.0.5. This means **for most extensions, the new v2.5 model will be
  used** (excluding AutoTabPFN and tuned for now).
- The search space for tuning and AutoTabPFN has been updated to work again with tabpfn 6.0 in #196.

## [0.2.0] - 2025-11-06

### Added

### Change
- Made new tabpfn release (6.0.0 and up) optional
- Fixed type mistmatch in imputation #195
- Fixed SurvivalTabPFN documentation and clean ranking logic #194

## [0.1.6] - 2025-10-02

### Added
- Allow users to opt in for extended anonymous analytics and our newsletter

### Changed

## [0.1.5] - 2025-09-19

### Added
- `TabEBM` class for synthetic tabular data generation using SGLD
- `partial_dependence_plots` for visualizing feature influence (supports PDP and ICE via scikit-learn’s `PartialDependenceDisplay`)
- Usage analytics (anonymous, optional, enabled by default)

### Changed
