# CEC experimental specifications

## 1. Fixed-budget rule (`Epochs × Population = 50,000 NFE`)
To test sensitivity to swarm size versus iterations under a fixed **50,000 NFE** budget and **30 independent trials** (CEC convention), pass `cml.CEC_EPOCHS` and `cml.CEC_POPULATION` (paired tuples of equal length) to `cml.config()`:

```python
cf = cml.config(
    problems=cml.search_problems("cec2014", ndim=30),
    epoch=cml.CEC_EPOCHS,          # (10, 50, 100, 250, 500, 1000, 2000, 5000)
    population=cml.CEC_POPULATION, # (5000, 1000, 500, 200, 100, 50, 25, 10)
    kind="continuous",
    trials=30,
    stop=cml.Stop(max_fe=50_000),
)
prof = cml.profile(algorithms={"GWO": GWO, "PSO": PSO}, config=cf, name="CEC", seed=42)
bench = cml.create(prof)
results = bench.execute(njobs=-1, path="results/cec.h5")
```

| Profile | Epochs ($T$) | Population ($P$) | NFE ($T \times P$) | Regime focus |
| :--- | :---: | :---: | :---: | :--- |
| `10-5000` *(proposed)* | 10 | 5000 | 50,000 | Massive population / extreme initial exploration |
| `50-1000` | 50 | 1000 | 50,000 | Broad exploration with low depth |
| `100-500` | 100 | 500 | 50,000 | Large swarm / high multimodal diversity |
| `250-200` | 250 | 200 | 50,000 | Intermediate population-iteration balance |
| `500-100` *(default)* | 500 | 100 | 50,000 | Standard metaheuristics baseline |
| `1000-50` | 1000 | 50 | 50,000 | Long-horizon iterative refinement |
| `2000-25` | 2000 | 25 | 50,000 | Deep exploitation / local neighborhood |
| `5000-10` | 5000 | 10 | 50,000 | Extreme asymptotic trajectory |

Each index of the paired `epoch` and `population` tuples defines one profile. Without an explicit `Stop(max_fe=50_000)`, `benchmark.execute()` caps trials at `(epoch + 1) × population` evaluations (initial population plus `epoch` epochs); pass `stop=cml.Stop(max_fe=50_000)` to enforce a strictly equal evaluation budget across profiles (see [Architecture & Execution Model](architecture.md)).

## 2. Dimensions

| Suite | Dimensions | Behavior |
| :--- | :--- | :--- |
| **Opfunu** (`"math"`, `opfunu-all`) | `ndim >= 2` (`LennardJones`: `6..60`) | Raises `DimensionError` on `ndim < 2` or out-of-range dimensions under `strict_dims=True`; `strict_dims=False` skips `LennardJones` outside `[6..60]`. |
| **CEC2014** (`"cec"` / `"cec2014"`) | `{10, 20, 30, 50, 100}` | Raises `DimensionError` on unsupported dimensions when `strict_dims=True`. |
| **CEC2019** (`"cec2019"`) | `F1`: 9D, `F2`: 16D, `F3`: 18D, `F4–F10`: `{2, 10}` | `ndim=None` loads all 10 canonical functions; explicit `ndim` raises `DimensionError` on mismatched functions unless `strict_dims=False`. |
| **CEC2005–2022** (`"cec2005"`..`"cec2022"`) | Edition-specific | Validated per function via `dim_changeable` and `dim_supported`. |
| **Enoppy** (`"eng"`, `"eng-chemical"`, `"eng-process"`, `"eng-mechanical"`) | Fixed per problem (`2D`–`48D`) | Passing `ndim` raises `DimensionError` (`strict_dims=True`) or is ignored (`strict_dims=False`). |
| **TSP** (`"tsp"`) | Fixed per instance ($N$ cities) | Passing `ndim` raises `DimensionError` (`strict_dims=True`) or is ignored (`strict_dims=False`). |

## 3. Multi-shift Opfunu and stochastic functions
- `get_shifted_opfunu_suite(..., n_shifts=1, shift_seed=42)` supports generating multiple random shift vectors per function (`n_shifts > 1` appends `_s00`, `_s01`, … to problem names) to reduce single-shift bias.
- `XinSheYang01` and `Quartic` (`opfunu-core`) call the global, unseeded `np.random` (not deterministic under `seed`), and `XinSheYang01` overflows `float64` for $D \ge 442$. They are excluded from `OPFUNU_STANDARD_FUNCS` and kept in `OPFUNU_STOCHASTIC_FUNCS` (`problems/opfunu_suite.py`) for dedicated studies of numerical stability and stochastic noise.

---

Audit findings on earlier versions of the code (retired GWO variants) are in `audit/AUDIT_REPORT_GWO_NZGWO_GWOLN.md` and do not describe the current API.
