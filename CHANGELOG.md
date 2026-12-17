# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased] — 2026a0

### Added
- `cmenlab` (`import cmenlab as cml`) built on `cmenpy` (`>=2026b2`) and `menzoo` (`>=2026a0`, supplying `PSO`, `GA`, and `GWO` in `ALGORITHM_REGISTRY`), with `@benchmark`, `run`, `Stop`, `@metrics`, `Problem` adapters (`opfunu-core`, CEC2014, `enoppy-core`), pandas views, Excel/CSV/HDF5 exporters, and safe `fork` parallelism.

### Fixed
- Audit (2026-12-11): Mann-Whitney U for per-problem tests, `auc_norm` non-improving score `1`, `trials_init_nfe` in `nfe_to_target`/ERT, `opfunu` optimum/dimension validation, `OPFUNU_SCALABLE` (37 functions), and exact `(epoch + 1) × pop_size` budget.

### Removed
- `cmenlab.collections`, CLI (`Rich`/`Typer`), and legacy in-house algorithm modules.
