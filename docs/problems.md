# Problems & Benchmark Suites

All benchmark objectives in `cmenlab` are represented by the immutable `Problem` dataclass (`cmenlab.problems.base.Problem`).

## The `Problem` Dataclass

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `name` | `str` | required | Unique identifier shown in DataFrames, charts and reports. |
| `fn` | `Callable[[np.ndarray], Any]` | required | Objective function taking `(ndim,)` or `(n, ndim)` when `vectorized=True`. |
| `low` / `up` | 1-D sequence | required | Per-dimension lower and upper bounds (`low <= up`, stored as `float` arrays). |
| `sense` | `str` | `"min"` | Optimization direction (`"min"` or `"max"`). |
| `vectorized` | `bool` | `False` | When `True`, `fn` evaluates a whole `(n, ndim)` batch at once. |
| `category` | `str` | `"Custom"` | Suite or problem family label (used in per-category Friedman rankings). |
| `f_global` | `float \| None` | `None` | Known global optimum value; required for error, success rate, `ert` and `ecdf_auc`. |
| `x_global` | `np.ndarray \| None` | `None` | Known optimal decision vector; required for `x_err_mean`. |
| `violation` | `Callable[[np.ndarray], float] \| None` | `None` | Total constraint violation $V(x) \ge 0$; required for `feas_rate_pct` and `mean_cv`. |
| `space` | `Any` | `None` | Optional `cmenpy` decoder (`cm.tours`, `cm.permutations`, `cm.Space`) for non-box spaces; `low`/`up` default to `space.bounds`. |

Problems are classified into five `BenchmarkKind` domains (`"continuous"`, `"constrained"`, `"combinatorial"`, `"discrete"`, `"mixed"`) via `infer_problem_kind`.

## Bundled Benchmark Suites

Use `cml.search_problems(*groups, *, filter=None, ndim=None, names=None, exclude=None, strict_dims=True, path=None)` or `cmenlab.problems.registry.load_problem_suite(...)`. Omitting `ndim` returns a lazy `ProblemQuery` (slicable via `query[:k]`) that `@cml.benchmark(ndim=...)` resolves per dimension; passing `ndim` returns `list[Problem]`. Compatible groups may be combined (e.g. `cml.search_problems("math", "cec2019")`), while mixing incompatible domains (e.g. `"math"` with `"eng"` or `"tsp"`) raises `ValueError`. Incompatible `(problem, ndim)` pairs raise `DimensionError` (a `ValueError` subclass) when `strict_dims=True`, or are skipped when `strict_dims=False`.

- **Opfunu Standard (`"math"`, `"opfunu-all"`)**: 37 deterministic scalable functions (`OPFUNU_SCALABLE` in `cmenlab.problems.registry`).
  - **Dimension rules**: `opfunu` requires `ndim >= 2`; `LennardJones` only supports `6 <= ndim <= 60` (raises `DimensionError` at e.g. `ndim=2` or `5` under `strict_dims=True`, skipped under `strict_dims=False`).
  - Numba batch evaluation (`cmenlab.problems.opfunu_batch`): When `numba` is installed (e.g. `cmenlab[numba]`), batch kernels are selected automatically when verified to match `evaluate`.
  - **Stochastic exclusions**: `XinSheYang01` and `Quartic` call unseeded global `np.random` and are excluded from `OPFUNU_STANDARD_FUNCS` (available separately in `OPFUNU_STOCHASTIC_FUNCS`).
- **Opfunu Shifted & Multi-Shift (`"shifted"`, `get_shifted_opfunu_suite`)**:
  - Generates deterministic shifted variants around a random optimum vector (`ndim >= 2`).
  - Pass `n_shifts > 1` with `shift_seed` (default `42`) to generate multiple shift vectors per function (`_s00`, `_s01`, …) and avoid single-shift bias.
- **IEEE CEC (`"cec2005"`–`"cec2022"`, `"cec"`)**:
  - All 11 editions from `opfunu.cec_based` (`CEC2014` supports `{10, 20, 30, 50, 100}`).
  - **CEC2019 dimension rules**: With `ndim=None`, loads all 10 canonical problems (`F1=9D`, `F2=16D`, `F3=18D`, `F4–F10=10D`). With `ndim=10`, raises `DimensionError` under `strict_dims=True` and loads the 7 compatible 10-D functions under `strict_dims=False`.
- **Enoppy RWCO 2020 (`"eng"`, `"eng-chemical"`, `"eng-process"`, `"eng-mechanical"`)**:
  - 24 real-world constrained engineering design problems split into three discipline sub-groups: `eng-chemical` (7, `Enoppy-Chemical`), `eng-process` (7, `Enoppy-Process`), and `eng-mechanical` (10, `Enoppy-Mechanical`); `"eng"` is their 24-problem union.
  - Dimensions are fixed per physical problem (`2D–7D`); passing `ndim` raises `DimensionError` under `strict_dims=True`.
  - Known upstream `enoppy-core` defects are repaired automatically (such as `_PlanetaryGearTrainFixed`, which corrects `x[:6]` unpacking to `x[:7]` while preserving integer gear indices at `x[7]`/`x[8]`).
- **Combinatorial TSP / ATSP (`"tsp"`, `cmenlab.problems.tsp_suite`)**:
  - Powered by `tsp-core` and `cmenpy.tours` (`mode="keys"` by default so continuous optimizers work directly, or `mode="native"`).
  - Includes built-in instances (`circle12`, `grid16`, `gr17`) or loads `.tsp`/`.atsp` files via `path=`. Instance sizes are fixed; passing `ndim` raises `DimensionError` under `strict_dims=True`.

## Adapting Upstream Objects & Custom Problems

- **Direct `opfunu-core` / `enoppy-core` / `tsp-core` objects**: Pass instances straight into `problems = [...]` inside `@cml.benchmark` or convert them with `cml.problem(obj, name=...)`. Categories, `f_global`, `x_global`, `violation` (`get_cons`), and `cm.tours` spaces are extracted automatically.
- **Custom vectorized objectives**: Set `vectorized=True` on `cml.Problem` for `numba.guvectorize` or NumPy batch objectives (`examples/custom_problem.py`).
- **Maximisation problems**: Set `sense="max"`. Optimizers still minimise `-fn(x)` internally, while `best`, `worst`, `auc_norm`, Friedman ranks, Wilcoxon signs and Excel highlighting report values in the original maximisation sense.
