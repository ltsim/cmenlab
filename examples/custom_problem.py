"""Your own objective as a numba-vectorized `cml.Problem`."""

import menzoo as mz
import numba as nb
import numpy as np

import cmenlab as cml

DIM = 5


@nb.guvectorize([(nb.float64[:], nb.float64[:])], "(n)->()", nopython=True)  # ty: ignore[dynamic-function-decorator-return]
def sphere_shifted(x: np.ndarray, out: np.ndarray) -> None:  # numba broadcasts it over the rows
    total = 0.0
    for value in x:
        total += (value - 3.0) ** 2
    out[0] = total  # optimum at x = 3, f = 0


problem = cml.Problem(
    name="MyShiftedSphere",  # names must be unique within a benchmark
    fn=sphere_shifted,
    vectorized=True,  # fn scores a whole (pop, ndim) block per call
    low=np.full(DIM, -10.0),
    up=np.full(DIM, 10.0),
    f_global=0.0,  # enables error-to-optimum, success rate and ERT metrics
    x_global=np.full(DIM, 3.0),
)

GWO = mz.get_optimizer("GreyWolfOptimizer")
PSO = mz.get_optimizer("PSO")

cf = cml.config(problems=(problem,), epoch=40, population=20, kind="continuous", trials=3)
prof = cml.profile(algorithms={"GWO": GWO, "PSO": PSO}, config=cf, name="MyProblem", seed=42)
bench = cml.create(prof)
results = bench.execute()
print(results.to_dataframe()[["best", "mean", "err_mean", "success_rate_pct", "ert"]])
