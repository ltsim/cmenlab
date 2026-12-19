"""Discover problems with cml.search_problems and optimizers with menzoo.find_optimizers."""

import menzoo as mz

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

for taxonomy in ("swarm", "evolutionary"):
    found = mz.find_optimizers(taxonomy=taxonomy, primary_only=True)
    print(f"{taxonomy:13s}", list(found)[:5])

# Lazy ProblemQuery and menzoo optimizer dicts plug straight into cml.config() / cml.profile():
swarms = dict(list(mz.find_optimizers(taxonomy="swarm", primary_only=True).items())[:3])
cf = cml.config(
    problems=cml.search_problems("quick")[:1],
    epoch=20,
    population=20,
    ndim=5,
    kind="continuous",
    trials=2,
)
prof = cml.profile(algorithms=swarms, config=cf, name="Swarms", seed=42)
bench = cml.create(prof)
results = bench.execute()
print("ran:", list(results.stats[next(iter(results.stats))]))
