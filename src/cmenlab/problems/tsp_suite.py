"""Combinatorial routing (TSP / ATSP) benchmark suite powered by ``tsp-core`` and ``cmenpy.tours``."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import cmenpy as cm
import numpy as np
import tsplib

from cmenlab.problems.base import Problem

if TYPE_CHECKING:
    from collections.abc import Sequence

TourMode = Literal["keys", "native"]


def _circle_coords(n: int, radius: float = 100.0) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])


def _grid_coords(rows: int, cols: int, step: float = 10.0) -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(cols) * step, np.arange(rows) * step)
    return np.column_stack([xs.ravel(), ys.ravel()])


def _euc_matrix(coords: np.ndarray) -> np.ndarray:
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))


# Classic TSPLIB95 gr17 (17-city explicit symmetric matrix, known optimum = 2085).
_GR17_TSP = """NAME: gr17
TYPE: TSP
COMMENT: 17-city problem (Groetschel)
DIMENSION: 17
EDGE_WEIGHT_TYPE: EXPLICIT
EDGE_WEIGHT_FORMAT: LOWER_DIAG_ROW
EDGE_WEIGHT_SECTION
0
633 0
257 390 0
91 661 228 0
412 227 169 383 0
150 488 112 120 267 0
80 572 196 77 351 63 0
134 530 154 105 309 34 29 0
259 555 372 175 338 264 232 249 0
505 289 262 476 196 360 444 402 495 0
353 282 110 324 61 208 292 250 352 154 0
324 638 437 240 421 329 297 314 95 578 435 0
70 567 191 27 346 83 47 68 189 439 287 254 0
211 466 74 182 243 105 150 108 326 336 184 391 145 0
268 420 53 239 199 123 207 165 383 240 140 448 202 57 0
246 745 472 237 528 364 332 349 202 685 542 157 289 426 483 0
121 518 142 84 297 35 29 36 236 390 238 301 55 96 153 336 0
EOF
"""


def _distance_matrix(tsplib_prob: Any) -> np.ndarray:  # noqa: ANN401  # tsplib StandardProblem
    nodes = list(tsplib_prob.get_nodes())
    n = len(nodes)
    dist = np.zeros((n, n), dtype=float)
    for i, u in enumerate(nodes):
        for j, v in enumerate(nodes):
            if i != j:
                dist[i, j] = float(tsplib_prob.get_weight(u, v))
    return dist


class _TourLengthObjective:
    """Vectorized tour-length evaluator for ``(pop, n)`` integer tours."""

    def __init__(self, dist: np.ndarray) -> None:
        self.dist = dist

    def __call__(self, tours: np.ndarray) -> np.ndarray:
        arr = np.asarray(tours, dtype=np.intp)
        if arr.ndim == 1:
            nxt = np.roll(arr, -1)
            return np.array([float(self.dist[arr, nxt].sum())], dtype=float)
        nxt = np.roll(arr, -1, axis=-1)
        return np.asarray(self.dist[arr, nxt].sum(axis=-1), dtype=float)


def tsp_problem(
    source: Any,  # noqa: ANN401  # tsplib problem, Path/str, or (n, n) distance matrix
    *,
    name: str | None = None,
    f_global: float | None = None,
    mode: TourMode = "keys",
) -> Problem:
    """Build a combinatorial TSP ``Problem`` backed by ``cmenpy.tours(dist, mode=mode)``.

    Args:
        source: A ``tsplib`` problem object, a path to a ``.tsp``/``.atsp`` file, or an ``(n, n)``
            distance matrix.
        name: Problem name; defaults to ``TSP_<name>_<N>D``.
        f_global: Known optimal tour length, if available.
        mode: ``"keys"`` (default, compatible with all continuous optimizers) or ``"native"``.
    """
    if isinstance(source, (str, Path)):
        tsplib_obj = tsplib.load(str(source))
        dist = _distance_matrix(tsplib_obj)
        label = name or f"TSP_{tsplib_obj.name or Path(source).stem}_{len(dist)}D"
    elif hasattr(source, "get_weight") and hasattr(source, "get_nodes"):
        dist = _distance_matrix(source)
        raw = getattr(source, "name", None) or "Custom"
        label = name or f"TSP_{raw}_{len(dist)}D"
    else:
        dist = np.asarray(source, dtype=float)
        if dist.ndim != 2 or dist.shape[0] != dist.shape[1] or dist.shape[0] < 2:
            raise ValueError(f"TSP distance matrix must be square with n >= 2, got shape {dist.shape}")
        label = name or f"TSP_Matrix_{len(dist)}D"

    space = cm.tours(dist, mode=mode)
    return Problem(
        name=label,
        fn=_TourLengthObjective(dist),
        vectorized=True,
        category="TSP",
        f_global=f_global,
        space=space,
    )


def _builtin_tsp_instances() -> dict[str, tuple[np.ndarray, float]]:
    circle12 = _euc_matrix(_circle_coords(12, radius=100.0))
    circle12_opt = float(12 * 2.0 * 100.0 * math.sin(math.pi / 12))
    grid16 = _euc_matrix(_grid_coords(4, 4, step=10.0))
    grid16_opt = 160.0
    gr17 = _distance_matrix(tsplib.parse(_GR17_TSP))
    gr17_opt = 2085.0
    return {
        "circle12": (circle12, circle12_opt),
        "grid16": (grid16, grid16_opt),
        "gr17": (gr17, gr17_opt),
    }


TSP_BUILTIN_NAMES: tuple[str, ...] = ("circle12", "grid16", "gr17")


def get_tsp_suite(
    selected_names: Sequence[str] | None = None,
    *,
    path: str | Path | None = None,
    mode: TourMode = "keys",
) -> list[Problem]:
    """Load curated built-in TSP instances or all ``.tsp``/``.atsp`` files from ``path``."""
    if path is not None:
        folder = Path(path)
        files = sorted([*folder.glob("*.tsp"), *folder.glob("*.atsp")])
        if selected_names is not None:
            wanted = {n.lower() for n in selected_names}
            files = [f for f in files if f.stem.lower() in wanted or f.name.lower() in wanted]
        if not files:
            raise ValueError(f"No matching .tsp/.atsp files found in {folder}")
        return [tsp_problem(f, mode=mode) for f in files]

    catalog = _builtin_tsp_instances()
    names = list(TSP_BUILTIN_NAMES) if selected_names is None else list(selected_names)
    problems: list[Problem] = []
    for raw_name in names:
        key = raw_name.lower().removeprefix("tsp_")
        if key.endswith("d") and "_" in key:
            key = key.rsplit("_", 1)[0]
        if key not in catalog:
            raise KeyError(f"TSP problem '{raw_name}' not found. Available: {list(TSP_BUILTIN_NAMES)}")
        dist, opt = catalog[key]
        problems.append(tsp_problem(dist, name=f"TSP_{key}_{len(dist)}D", f_global=opt, mode=mode))
    return problems
