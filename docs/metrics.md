# Evaluation metrics

The per-cell metrics are defined in `cmenlab.measures`: `cmenlab.measures.quality` (quality and error), `cmenlab.measures.cost` (cost and convergence), `cmenlab.measures.dynamics` (population) and `cmenlab.measures.inference` (statistical tests). The per-problem statistics are aggregated in `cmenlab.benchmarking.metrics` from the runs of `cmenlab.benchmarking.runner` and exported with `cmenlab.reporting.excel_exporter` and `cmenlab.reporting.csv_exporter`.

The formulas below are written for minimisation. For maximisation problems (`sense="max"`), `best` is the maximum and `worst` the minimum, `auc_norm` is computed on the negated curve, and ranks and statistical tests treat higher fitness as better.

## 1. Solution quality, error to the optimum and dispersion

| Metric | Formula / Definition | Description |
| :--- | :--- | :--- |
| **Best** (`best`) | $\min_{k=1..N} f_{\text{best},k}$ | Best fitness value obtained among the $N$ independent trials (minimization). |
| **Worst** (`worst`) | $\max_{k=1..N} f_{\text{best},k}$ | Worst fitness value obtained among the $N$ independent trials. |
| **Mean** (`mean`) | $\bar{f} = \frac{1}{N}\sum_{k=1}^N f_{\text{best},k}$ | Arithmetic mean of the final fitness reached in the $N$ trials. |
| **Median** (`median`) | $\text{Median}(f_{\text{best},1..N})$ | Median of the final fitness; robust against outlier runs. |
| **Std** (`std`) | $\sqrt{\frac{1}{N-1}\sum_{k=1}^N (f_{\text{best},k} - \bar{f})^2}$ | Sample standard deviation (`ddof=1` if $N>1$, `0.0` otherwise). |
| **IQR** (`IQR`) | $Q_{0.75}(f) - Q_{0.25}(f)$ | Interquartile range of the final fitness; a robust measure of dispersion for skewed distributions. |
| **Err_Best** (`err_best`) | $\min_{k=1..N} \|f_{\text{best},k} - f^*\|$ | Minimum absolute error with respect to the known global optimum $f^*$ (`NaN` if $f^*$ is undefined, e.g. `Enoppy`). |
| **Err_Mean** (`err_mean`) | $\frac{1}{N}\sum_{k=1}^N \|f_{\text{best},k} - f^*\|$ | Mean absolute error to the global optimum $f^*$; normalizes functions with an *offset* such as CEC2014. |
| **Err_Median** (`err_median`) | $\text{Median}(\|f_{\text{best},1..N} - f^*\|)$ | Median absolute error with respect to $f^*$. |
| **Err_Std** (`err_std`) | $\text{std}_{\text{ddof}=1}(\|f_{\text{best},1..N} - f^*\|)$ | Sample standard deviation of the absolute error with respect to $f^*$. |
| **Success Rate** (`success_rate_pct`) | $\frac{100}{N}\sum_{k=1}^N \mathbb{I}(\|f_{\text{best},k} - f^*\| \le \varepsilon_{\text{tol}})$ | Percentage of trials reaching the tolerance $\varepsilon_{\text{tol}} = 10^{-8}$ with respect to $f^*$; measures reliability. |

## 2. Computational cost and convergence efficiency

| Metric | Formula / Definition | Description |
| :--- | :--- | :--- |
| **Runtime_s** (`mean_time_s`) | $\frac{1}{N}\sum_{k=1}^N t_k$ | Mean wall-clock time (in seconds, via `time.perf_counter()`) per trial. |
| **Mean_NFE** (`mean_nfe`) | $\frac{1}{N}\sum_{k=1}^N \text{NFE}_k$ | Mean actual number of objective function evaluations (`problem.n_evals`) executed per trial. |
| **AUC_Norm** (`auc_norm`) | $\frac{1}{N}\sum_{k=1}^N \int_0^1 \mathrm{clip}\left(\frac{f_k(t) - f_{\mathrm{ref}}}{f_k(0) - f_{\mathrm{ref}}}, 0, 1\right)dt$ | Mean trapezoidal area under the convergence curve normalized to $[0,1]$; lower values indicate faster *anytime* convergence. $f_{\mathrm{ref}}$ is $f^*$ when known (so cells are comparable), otherwise the run's own best. A run that never leaves its starting value scores 1, unless it started at $f^*$ (0). |
| **ECDF_AUC** (`ecdf_auc`) | $\frac{1}{B_{\max}}\int_0^{B_{\max}} \text{ECDF}(b)\,db$, $\text{ECDF}(b) = \frac{1}{N \cdot M}\sum_{k=1}^N\sum_{j=1}^M \mathbb{I}(\text{NFE}_{k,j}^{\text{hit}} \le b)$ | Normalized area under the Empirical Cumulative Distribution Function curve over log-spaced targets (`DEFAULT_ECDF_TARGETS`, $10^2$ to $10^{-8}$ relative to $f^*$); higher values (in $[0, 1]$) indicate faster target attainment (`NaN` if $f^*$ is undefined). |
| **NFE_to_Target** (`nfe_to_target`) | $\text{mean}\!\left(\min\{\text{NFE}_k(t) : \|f_k(t) - f^*\| \le 10^{-8}\}\right)$ | Mean evaluations needed to reach $\varepsilon_{\text{tol}} = 10^{-8}$ in the successful trials (`NaN` if no trial succeeds). |
| **ERT** (`ert`) | $\frac{\sum_{k=1}^N \text{NFE}_k^{\text{hit}}}{N_{\text{succ}}}$, where $\text{NFE}_k^{\text{hit}}$ is the NFE at the first hit if trial $k$ succeeded and its total NFE if it failed | *Expected Running Time*: per-trial sum of the evaluations up to the first hit (successes) or of the full budget (failures), divided by the number of successes (`inf` if $N_{\text{succ}}=0$ and $f^*$ exists). |
| **NFE Trajectory** (`mean_nfe_trajectory`) | $\frac{1}{N}\sum_{k=1}^N \text{NFE}_k(t)$ | Mean trajectory of cumulative evaluations per epoch (`Convergence Trajectories`), allowing convergence comparison at equal NFE budget. |

## 3. Population dynamics and decision space / constraints

| Metric | Formula / Definition | Description |
| :--- | :--- | :--- |
| **Mean_Diversity** (`mean_diversity`) | $\frac{1}{T}\sum_{t=1}^T \text{mean}\!\left(\|\text{median}(X_t) - X_t\|\right)$ | Mean spatial diversity over the epochs, measured as the mean absolute deviation from the per-dimension median (computed every epoch). |
| **Final_Diversity** (`final_diversity`) | $D(T)$ | Mean spatial diversity of the population in the last epoch; indicates the degree of collapse or remaining exploration. |
| **Mean_Exploration_pct** (`mean_exploration_pct`) | $\frac{1}{T}\sum_{t=1}^T \frac{D(t)}{D_{\max}} \times 100$ | Mean exploration percentage derived from the diversity trajectory. |
| **Mean_Exploitation_pct** (`mean_exploitation_pct`) | $\frac{1}{T}\sum_{t=1}^T \left(1 - \frac{D(t)}{D_{\max}}\right) \times 100$ | Mean exploitation percentage derived from the diversity trajectory. |
| **Stagnation_Epochs** (`stagnation_epochs`) | $\text{round}\!\left(\frac{1}{N}\sum_{k=1}^N S_k\right)$ | Mean number of consecutive epochs at the end of the run without improvement in `global_best_fit` within $\epsilon = 10^{-8}$. |
| **Pop_Std_Final** (`pop_std_final`) | $\frac{1}{N}\sum_{k=1}^N \text{std}_{\text{fit},k}(T)$ | Mean standard deviation of the population fitness in the last epoch (from the per-epoch fitness). |
| **X_Err_Mean** (`x_err_mean`) | $\frac{1}{N}\sum_{k=1}^N \frac{\|x_{\text{best},k} - x^*\|_2}{\sqrt{D}}$ | Dimension-normalized Euclidean distance between the best solution found and $x^*$ (`NaN` if $x^*$ is unavailable). |
| **Feas_Rate_pct** (`feas_rate_pct`) | $\frac{100}{N}\sum_{k=1}^N \mathbb{I}(V(x_{\text{best},k}) \le 10^{-6})$ | Feasibility rate on constrained problems (`Enoppy`), where $V(x)$ is the total constraint violation (`NaN` on unconstrained problems). |
| **Mean_CV** (`mean_cv`) | $\frac{1}{N}\sum_{k=1}^N \left(\sum_i \max(0, g_i(x_k)) + \sum_j \max(0, \|h_j(x_k)\| - 10^{-6})\right)$ | Mean violation of the inequality constraints $g_i(x) \le 0$ and equality constraints $h_j(x) = 0$ on `Enoppy` problems. |

## 4. Inferential statistics and multi-problem ranking

| Metric | Formula / Definition | Description |
| :--- | :--- | :--- |
| **Mean_Diff & Improvement_%** (`mean_diff`, `improvement_pct`) | $\Delta\mu = \mu_{\text{base}} - \mu_{\text{target}}$, $\frac{\Delta\mu}{\max(\|\mu_{\text{base}}\|, 10^{-12})} \times 100$ | Difference of means and percentage improvement of the reference algorithm over each competitor; positive means the reference is better. For maximisation, $\Delta\mu = \mu_{\text{target}} - \mu_{\text{base}}$. |
| **Wilcoxon U, Z, p, r, Outcome** | Two-sided rank-sum test (Mann-Whitney $U$, $\alpha=0.05$); $r_{rb} = 1 - \frac{2U}{n_1 n_2}$ | Non-parametric Wilcoxon rank-sum test per problem. The trials of two algorithms are independent samples, so the result does not depend on their order. $U$ counts the (target, baseline) pairs where the target is worse; $Z$ is tie-corrected and positive when the target is better; `±inf` are replaced by sentinels. With fewer than three runs per algorithm the outcome is always `=`; at least four are needed to reach significance, more after Holm. |
| **p_Value_Holm & Outcome_Holm** (`p_value_holm`, `sign_holm`) | $\tilde{p}_{(i)} = \min\!\left(1,\, \max_{j \le i}[(m - j + 1)p_{(j)}]\right)$ | Holm-Bonferroni *step-down* adjustment grouped by dimension when `stats` is provided (avoids mixing correlated dimensions). |
| **Friedman_Rank** (`friedman_ranks`) | $\bar{R}_j = \frac{1}{N_{\text{prob}}}\sum_{p=1}^{N_{\text{prob}}} r_{p,j}$ | Mean Friedman rank by `mean` fitness, rank 1 being the best (`rtol=0.0, atol=1e-12`, with `+inf == +inf` equality), global and per category. |
| **Friedman Omnibus ($\chi^2_F$, $F_F$, $p$)** (`FriedmanTestResult`) | $\chi^2_F$ / Iman-Davenport $F_F$ ($k \ge 3$) or paired Wilcoxon ($k=2$) | Global omnibus test over the $N$ problems for $k \ge 2$ algorithms. |
| **Friedman Post-Hoc (Holm)** (`compute_friedman_posthoc`) | $z_j = \frac{\bar{R}_j - \bar{R}_{\text{ref}}}{\sqrt{\frac{k(k+1)}{6N}}}$, $p_{\text{Holm}}$ | Post-hoc comparison of Derrac et al. (2011) over Friedman ranks against `ref_algo`, with two-sided $p$-value and Holm-Bonferroni adjustment. |

## 5. ECDF Curves & Sentinel Rules

- **ECDF evaluation (`ecdf_curve`, `ecdf_frame`, `BenchmarkResult.ecdf()`)**:
  - Uses `DEFAULT_ECDF_TARGETS` (log-spaced tolerances from $10^2$ down to $10^{-8}$) against $f^*$, or custom `targets` passed to `ecdf_curve(...)` / `ecdf_frame(..., targets=...)`.
  - Evaluates the fraction of `(trial, target)` pairs hit at or before each budget point in the NFE grid; non-finite or duplicate budget grid values are filtered automatically.
  - Exported automatically to `ecdf.csv` by `export_benchmark_to_csv` and plotted when `"ecdf"` is included in `export_benchmark_to_excel(..., charts=...)`.
- **Sentinel and `NaN` rules**:
  - When `f_global` is `None`: `err_*`, `success_rate_pct`, `nfe_to_target`, `ert`, and `ecdf_auc` return `NaN`.
  - When `x_global` is `None`: `x_err_mean` returns `NaN`.
  - When `violation` is `None` (unconstrained problems): `feas_rate_pct` and `mean_cv` return `NaN`.
  - When `f_global` is known and $N_{\text{succ}} = 0$: `nfe_to_target` is `NaN` and `ert` is `+inf`.
