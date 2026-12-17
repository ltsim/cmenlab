"""The objective seen by cmenpy: the problem as a minimisation, with NaN scored as the worst value."""

import numpy as np

from cmenlab.problems.base import Problem


class Evaluator:
    """Score blocks of solutions as a *minimisation*, whatever ``problem.sense`` is.

    The shipped optimizers compare fitness with ``<`` and ``argmin``, so maximisation is negated here
    rather than passed to cmenpy as ``sense="max"``. NaN becomes ``inf`` so it never wins a comparison.
    Evaluation counting, the exact budget and the best solution come from cmenpy.
    """

    def __init__(self, problem: Problem) -> None:
        self.problem = problem
        self.sign = -1.0 if problem.sense == "max" else 1.0

    def __call__(self, block: np.ndarray) -> np.ndarray:
        values = self.sign * self.problem.evaluate(np.atleast_2d(np.asarray(block, dtype=float)))
        return np.where(np.isnan(values), np.inf, values)
