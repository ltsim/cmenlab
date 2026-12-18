# Problems & Benchmark Suites

Every objective in `cmenlab` is represented by the immutable `Problem` dataclass (`cmenlab.problems.base.Problem`) and classified into one of five `BenchmarkKind` domains (`"continuous"`, `"constrained"`, `"combinatorial"`, `"discrete"`, `"mixed"`) via `infer_problem_kind`.

## The `Problem` dataclass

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

## Bundled benchmark suites

Use `cml.search_problems(*groups, *, filter=None, ndim=None, names=None, exclude=None, strict_dims=True, path=None)` or `cmenlab.problems.registry.load_problem_suite(...)`. Omitting `ndim` returns a lazy `ProblemQuery` (slicable via `query[:k]`) that `cml.profile(..., ndim=...)` resolves per dimension; passing `ndim` returns `list[Problem]` immediately. You can combine compatible groups such as `cml.search_problems("math", "cec2019")`, whereas mixing incompatible domains (like `"math"` with `"eng"` or `"tsp"`) raises `ValueError`. Incompatible `(problem, ndim)` pairs raise `DimensionError` (a `ValueError` subclass) when `strict_dims=True`, or are skipped when `strict_dims=False`.

**Opfunu Standard (`"math"`, `"opfunu-all"`)** provides 37 deterministic scalable functions (`OPFUNU_SCALABLE` in `cmenlab.problems.registry`). All `opfunu` functions require `ndim >= 2`, and `LennardJones` only accepts `6 <= ndim <= 60` (raising `DimensionError` at e.g. `ndim=2` or `5` under `strict_dims=True`, or skipped under `strict_dims=False`). When `numba` is installed (`cmenlab[numba]`), `cmenlab.problems.opfunu_batch` automatically selects batch kernels whenever they match `evaluate`. Because `XinSheYang01` and `Quartic` call unseeded global `np.random`, they are excluded from `OPFUNU_STANDARD_FUNCS` and kept separately in `OPFUNU_STOCHASTIC_FUNCS`.

**Opfunu Shifted & Multi-Shift (`"shifted"`, `get_shifted_opfunu_suite`)** wraps deterministic `opfunu` functions around a random shift vector (`ndim >= 2`). Pass `n_shifts > 1` with `shift_seed` (default `42`) to generate multiple shift vectors per function (`_s00`, `_s01`, …) and avoid single-shift bias.

**IEEE CEC (`"cec2005"`–`"cec2022"`, `"cec"`)** exposes all 11 editions from `opfunu.cec_based` (for example, `CEC2014` supports `{10, 20, 30, 50, 100}`). For `cec2019`, calling `search_problems("cec2019")` with `ndim=None` loads all 10 canonical problems (`F1=9D`, `F2=16D`, `F3=18D`, `F4–F10=10D`). Passing `ndim=10` raises `DimensionError` under `strict_dims=True`, or loads the 7 compatible 10-D functions (`F4–F10`) under `strict_dims=False`.

**Enoppy RWCO 2020 (`"eng"`, `"eng-chemical"`, `"eng-process"`, `"eng-mechanical"`)** groups the 24 real-world constrained engineering design problems into three disciplines: `eng-chemical` (7, `Enoppy-Chemical`), `eng-process` (7, `Enoppy-Process`), and `eng-mechanical` (10, `Enoppy-Mechanical`), with `"eng"` as their 24-problem union. Because dimensions are fixed per physical problem (`2D–48D`), passing `ndim` raises `DimensionError` under `strict_dims=True`. Upstream `enoppy-core` defects are repaired automatically (for instance, `_PlanetaryGearTrainFixed` fixes `x[:6]` unpacking to `x[:7]` while keeping integer gear indices at `x[7]` and `x[8]`).

**Combinatorial TSP / ATSP (`"tsp"`, `cmenlab.problems.tsp_suite`)** uses `tsp-core` and `cmenpy.tours` (`mode="keys"` by default so continuous optimizers work out of the box, or `mode="native"`). It bundles `circle12`, `grid16`, and `gr17`, and can load `.tsp` / `.atsp` files via `path=`. Instance sizes are fixed; passing `ndim` raises `DimensionError` under `strict_dims=True`.

## Adapting upstream objects and custom problems

You can pass `opfunu-core`, `enoppy-core`, or `tsp-core` instances directly inside `problems=[...]` to `cml.profile(...)`, or convert them explicitly with `cml.problem(obj, name=...)`. Categories, `f_global`, `x_global`, `violation` (`get_cons`), and `cm.tours` spaces are extracted automatically.

For custom numba `guvectorize` or NumPy batch objectives, set `vectorized=True` on `cml.Problem` so `fn` evaluates `(n, ndim)` batches at once (`examples/custom_problem.py`). For maximisation objectives, set `sense="max"`: optimizers still minimise `-fn(x)` internally, while `best`, `worst`, `auc_norm`, Friedman ranks, Wilcoxon signs, and Excel highlighting report values in the original maximisation sense.
