import menzoo as mz
import pandas as pd
import pytest

import cmenlab as cml

GWO = mz.get_optimizer("GreyWolfOptimizer")
GA = mz.get_optimizer("GA")
_ALGOS = {"GWO": GWO, "GA": GA}
_PROBS = cml.search_problems("quick", ndim=5)[:2]


@cml.metrics
class _Metrics:
    @cml.metric()
    def double_best(self, trials: list[cml.TrialRecord], ctx: cml.measures.MetricContext) -> float:  # noqa: ARG002
        return 2 * min(t.fitness for t in trials)


def _run() -> cml.BenchmarkResults:
    cf = cml.config(problems=_PROBS, metrics=_Metrics, epoch=10, population=10, trials=3)
    prof = cml.profile(_ALGOS, cf, name="_Bench")
    res = cml.create(prof).execute(njobs=1)
    assert isinstance(res, cml.BenchmarkResults)
    return res


def test_stats_frame_shape_columns_and_custom_metric() -> None:
    res = _run()
    frame = res.to_dataframe()
    assert frame.index.names == ["problem", "algorithm"]
    assert len(frame) == 4
    assert {"mean", "std", "err_mean", "friedman_rank", "wilcoxon_p", "wilcoxon_sign", "double_best"} <= set(
        frame.columns
    )
    assert not any(col.startswith("trials_") for col in frame.columns)
    first = next(iter(res.stats))
    assert frame["mean"].to_numpy()[0] == pytest.approx(res.stats[first]["GWO"].mean)
    assert frame["double_best"].to_numpy()[0] == pytest.approx(2 * res.stats[first]["GWO"].best)
    assert frame["stop_reasons"].str.startswith("fe:").all()


def test_ranks_and_trials_frames() -> None:
    res = _run()
    ranks = res.ranks()
    assert isinstance(ranks, pd.Series)
    assert list(ranks) == sorted(ranks)
    assert dict(ranks) == res.friedman_ranks
    trials = res.trials_dataframe()
    assert list(trials.columns) == ["problem", "algorithm", "trial", "seed", "fitness", "time_s", "nfe"]
    assert len(trials) == 4 * 3
    assert set(trials["seed"]) == {42, 43, 44}


def test_to_dataframe_profiles_and_convergence() -> None:
    cf = cml.config(problems=_PROBS, epoch=(5, 8), population=(10, 10), trials=2)
    profiles = cml.create(cml.profile(_ALGOS, cf, name="_Bench")).execute(njobs=1)
    frame = cml.to_dataframe(profiles)
    assert frame.index.names == ["epoch", "pop_size", "problem", "algorithm"]
    assert sorted(set(frame.index.get_level_values("epoch"))) == [5, 8]
    conv = cml.convergence_frame(profiles[0])
    assert {"epoch", "nfe", "mean_best_fitness", "diversity"} <= set(conv.columns)
    first = next(iter(profiles[0].stats))
    n_epochs = len(profiles[0].stats[first]["GWO"].mean_convergence)
    gwo = conv[(conv["problem"] == first) & (conv["algorithm"] == "GWO")]
    assert list(gwo["epoch"]) == list(range(1, n_epochs + 1))


def test_empty_result_gives_empty_frames() -> None:
    res = cml.BenchmarkRunner(algorithms={"GWO": GWO}, epoch=5, pop_size=10, n_trials=1).run(
        [], verbose=False
    )
    assert res.to_dataframe().empty
    assert isinstance(res.trials_dataframe(), pd.DataFrame)
