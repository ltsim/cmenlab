"""One trial: run a cmenpy template with ``solve``, its terminators and a ``Tracker``."""

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any, TypedDict, cast

import cmenpy as cm
import numpy as np
from cmenpy.history import State
from cmenpy.terminator import EpochRecord

from cmenlab.benchmarking.evaluator import Evaluator
from cmenlab.problems.base import Problem

EpochMetrics = Mapping[str, Callable[[np.ndarray, np.ndarray], float]]

_EARLY_STOP_EPSILON = 1e-10
_STAGNATION_EPSILON = 1e-8


class TrialResult(TypedDict):
    """Outcome of one independent trial."""

    best_fitness: float
    init_best: float  # best of the initial population, NaN when it was not recorded
    init_nfe: float  # evaluations spent by the initialization, NaN when it was not recorded
    runtime_s: float
    nfe: int
    convergence: list[float]
    diversity: list[float]
    exploration: list[float]
    exploitation: list[float]
    stagnation: int
    nfe_trajectory: list[float]
    std_fit_trajectory: list[float]
    best_solution: np.ndarray | None
    constraint_violation: float
    population_trace: dict[str, object] | None
    stop_reason: str  # one of "epoch", "fe", "time", "early_stop"
    epoch_series: dict[str, list[float]]  # custom per-epoch metrics (see epoch_metrics)


@dataclasses.dataclass(eq=False)
class _EarlyStop(cm.BaseTerminator):  # type: ignore[misc]  # cmenpy is untyped for mypy
    """``limit`` consecutive epochs whose global best moved by at most ``1e-10``.

    Unlike ``cm.EpochStagnation``, the boundary after initialization is not counted and tiny
    improvements do not reset the count.
    """

    limit: int
    _last: float | None = dataclasses.field(default=None, repr=False)
    _repeated: int = dataclasses.field(default=0, repr=False)

    def start(self) -> None:  # ty: ignore[missing-override-decorator]
        self._last, self._repeated = None, 0

    def check(self, rec: EpochRecord, sense: Any) -> str | None:  # noqa: ARG002, ANN401  # ty: ignore[missing-override-decorator]
        if rec.epoch < 0:
            return None
        same = self._last is not None and abs(rec.best - self._last) <= _EARLY_STOP_EPSILON
        self._repeated = self._repeated + 1 if same else 0
        self._last = rec.best
        return repr(self) if self._repeated >= self.limit else None


def _terminator(limits: Mapping[str, int | float]) -> tuple[cm.BaseTerminator | None, dict[str, str]]:
    """Terminators in tie-break order (the first that fires names the stop) and their reason names."""
    parts: list[tuple[str, cm.BaseTerminator]] = []
    if "max_early_stop" in limits:
        parts.append(("early_stop", _EarlyStop(int(limits["max_early_stop"]))))
    if "max_time" in limits:
        parts.append(("time", cm.MaxTime(float(limits["max_time"]))))
    if "max_fe" in limits:
        parts.append(("fe", cm.MaxEvaluation(int(limits["max_fe"]))))
    if "max_epoch" in limits:
        parts.append(("epoch", cm.MaxEpoch(int(limits["max_epoch"]))))
    if not parts:
        return None, {}
    combined = parts[0][1]
    for _, part in parts[1:]:
        combined = combined | part
    return combined, {repr(part): name for name, part in parts}


@cm.metrics
class _History:
    """Per-boundary series of one run, in the problem's own sense.

    One metric computes every series, so user metric names never clash with cmenpy's columns.
    """

    def setup(self, sign: float, epoch_metrics: EpochMetrics, dtype: str | None) -> None:
        self.sign = sign
        self.epoch_metrics = epoch_metrics
        self.dtype = dtype  # not None: keep the positions of every boundary
        self.epoch: list[int] = []
        self.best: list[float] = []
        self.nfe: list[float] = []
        self.std: list[float] = []
        self.diversity: list[float] = []
        self.series: dict[str, list[float]] = {name: [] for name in epoch_metrics}
        self.frames: list[np.ndarray] = []

    @cm.metric
    def lab_diversity(self, state: State) -> float:
        positions = np.array(state.X)
        fitness = self.sign * np.asarray(state.F, dtype=float)
        diversity = float(np.mean(np.abs(np.median(positions, axis=0) - positions)))
        self.epoch.append(state.epoch)
        self.best.append(self.sign * state.best)
        self.nfe.append(float(state.nfe))
        with np.errstate(invalid="ignore"):
            self.std.append(float(np.std(fitness)))
        self.diversity.append(diversity)
        for name, metric in self.epoch_metrics.items():
            self.series[name].append(float(metric(positions, fitness)))
        if self.dtype is not None:
            self.frames.append(positions.astype(self.dtype))
        return diversity

    def drop_initialization(self) -> None:
        """Keep the epoch boundaries only, or the initial one when no epoch ran."""
        if len(self.epoch) > 1 and self.epoch[0] < 0:
            series: tuple[list[Any], ...] = (
                self.epoch,
                self.best,
                self.nfe,
                self.std,
                self.diversity,
                self.frames,
                *self.series.values(),
            )
            for values in series:
                if values:
                    del values[0]

    def exploration(self) -> list[float]:
        """``100 * diversity / max(diversity)``, per epoch."""
        peak = max(self.diversity, default=0.0)
        return [100.0 * d / peak if peak > 0 else 0.0 for d in self.diversity]

    def stagnation(self) -> int:
        """Consecutive epochs at the end without a global-best improvement."""
        count = 0
        for previous, current in zip(self.best, self.best[1:], strict=False):
            count = count + 1 if abs(previous - current) <= _STAGNATION_EPSILON else 0
        return count

    def population_trace(self, stride: int) -> dict[str, object] | None:
        """Positions every ``stride`` epochs (plus the last), NaN-padded when the population shrinks."""
        if not self.frames:
            return None
        indices = list(range(0, len(self.frames), max(1, stride)))
        if indices[-1] != len(self.frames) - 1:
            indices.append(len(self.frames) - 1)
        frames = [self.frames[i] for i in indices]
        padded = np.full(
            (len(frames), max(len(f) for f in frames), frames[0].shape[1]), np.nan, dtype=self.dtype
        )
        pop_sizes = np.array([len(f) for f in frames], dtype=np.int32)
        for k, frame in enumerate(frames):
            padded[k, : len(frame), :] = frame
        return {
            "positions": padded,
            "pop_sizes": pop_sizes,
            "global_best_fit": [self.best[i] for i in indices],
            "nfe_trajectory": [int(self.nfe[i]) for i in indices],
        }


def run_trial(  # noqa: PLR0913  # trial configuration; options after pop_size are keyword-only
    algorithm: Any,  # noqa: ANN401  # a cmenpy @cm.template model
    problem: Problem,
    epoch: int,
    pop_size: int,
    *,
    seed: int | None = None,
    termination: Mapping[str, int | float] | None = None,
    save_populations: bool = False,
    population_dtype: str = "float32",
    population_stride: int = 1,
    epoch_metrics: EpochMetrics | None = None,
    parallel: bool | None = None,
) -> TrialResult:
    """Run ``algorithm`` once on ``problem``.

    ``termination`` has the keys of ``Stop.to_termination()``. On a tie, early stop wins over time,
    time over the FE budget and the budget over the epoch limit.
    """
    evaluator = Evaluator(problem)
    history = _History()
    history.setup(evaluator.sign, epoch_metrics or {}, population_dtype if save_populations else None)
    terminator, reasons = _terminator(dict(termination or {}))
    model = algorithm(seed=seed, parallel=parallel) if parallel is not None else algorithm(seed=seed)
    bounds = (
        None
        if problem.space is not None
        else list(zip(problem.low.tolist(), problem.up.tolist(), strict=True))
    )
    fitness, solution = model.solve(
        cm.vectorized_target(cast("Any", evaluator)),
        bounds,
        epoch,
        pop_size,
        space=problem.space,
        terminator=terminator,
        history=cm.Tracker(metrics=history),
    )
    report = model.report
    recorded = bool(history.epoch) and history.epoch[0] < 0
    init_best = history.best[0] if recorded else float("nan")
    init_nfe = history.nfe[0] if recorded else float("nan")
    history.drop_initialization()

    stop_reason = reasons.get(report.reason, "epoch")
    best_fitness = float(evaluator.sign * fitness)
    solution = np.asarray(solution, dtype=float)
    violation = float(problem.violation(solution)) if problem.violation is not None else float("nan")
    trace = history.population_trace(population_stride) if save_populations else None
    if trace is not None:
        trace["seed"] = -1 if seed is None else int(seed)
        trace["best_fitness"] = best_fitness
        trace["runtime_s"] = float(report.elapsed)
        trace["nfe"] = report.nfe
        trace["stop_reason"] = stop_reason

    exploration = history.exploration()
    return {
        "best_fitness": best_fitness,
        "init_best": float(init_best),
        "init_nfe": float(init_nfe),
        "runtime_s": float(report.elapsed),
        "nfe": report.nfe,
        "convergence": history.best,
        "diversity": history.diversity,
        "exploration": exploration,
        "exploitation": [100.0 - x for x in exploration],
        "stagnation": history.stagnation(),
        "nfe_trajectory": history.nfe,
        "std_fit_trajectory": history.std,
        "best_solution": solution,
        "constraint_violation": violation,
        "population_trace": trace,
        "stop_reason": stop_reason,
        "epoch_series": history.series,
    }
