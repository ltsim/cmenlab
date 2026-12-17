"""Discover problems by domain/group and optimizers by family with search_problems / search_optimizer."""

import cmenlab as cml

math_problems = cml.search_problems("math", ndim=10)  # 37 scalable Opfunu functions
cec19_problems = cml.search_problems("cec2019")  # 10 canonical CEC2019 functions (9D, 16D, 18D, 7x10D)
mech_problems = cml.search_problems("eng-mechanical")  # 10 RWCO 2020 mechanical design problems
chem_problems = cml.search_problems("eng-chemical")  # 7 RWCO 2020 chemical process problems
tsp_problems = cml.search_problems("tsp")  # combinatorial TSPLIB routing problems
print(
    f"math={len(math_problems)} cec2019={len(cec19_problems)} "
    f"eng-mechanical={len(mech_problems)} eng-chemical={len(chem_problems)} tsp={len(tsp_problems)}"
)
print("first math problems:", [p.name for p in math_problems[:3]])

for family in ("swarm", "evolutionary"):
    print(f"{family:13s}", cml.search_optimizer("all", filter=family))


# Lazy ProblemQuery plugs straight into a typed @cml.benchmark:
@cml.benchmark(kind="continuous", ndim=5, seed=42)
class Swarms:
    algorithms = tuple(cml.search_optimizer("all", filter="swarm")[:3])
    problems = cml.search_problems("quick")[:1]


result = cml.run(Swarms, epoch=20, pop_size=20, n_trials=2)
print("ran:", list(result.stats[next(iter(result.stats))]))
