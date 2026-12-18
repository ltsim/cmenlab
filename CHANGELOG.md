# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [2026a1] - 2026-12-18

### Changed
- Updated package description and `README.md` documentation.

## [2026a0] - 2026-12-17

### Added
- `cmenlab` (`import cmenlab as cml`) built on `cmenpy` (`>=2026b2`), `menzoo` (`>=2026a0`, supplying `PSO`, `GA`, and `GWO` in `ALGORITHM_REGISTRY`), and `tsp-core` (`>=0.8.3`).
- Typed `@cml.benchmark(kind=..., ndim=..., seed=..., strict_dims=True)` enforcing `BenchmarkKind` (`continuous`, `constrained`, `combinatorial`, `discrete`, `mixed`) and `DimensionError`, with multi-dimension/profile `cml.run()`, `Stop`, `@cml.metrics`, `ecdf_auc`, and `Problem.space` decoding (`cmenpy.tours`).
- Multi-group `search_problems(*groups, ...)` covering `opfunu` (`math`, `shifted` with `n_shifts`), all 11 IEEE CEC editions (`cec2005`–`cec2022`), `enoppy` RWCO 2020 discipline sub-groups (`eng-chemical`, `eng-process`, `eng-mechanical`, `eng`), and `tsp-core` (`tsp`), plus pandas views and single-document Excel, CSV, split-report, and HDF5 exporters.

### Fixed
- Audit (2026-12-11): Mann-Whitney U for per-problem tests, `auc_norm` non-improving score `1`, `trials_init_nfe` in `nfe_to_target`/ERT, `opfunu` optimum/dimension validation, `OPFUNU_SCALABLE` (37 functions), and exact `(epoch + 1) × pop_size` budget.

### Removed
- `cmenlab.collections`, CLI (`Rich`/`Typer`), and legacy in-house algorithm modules.
