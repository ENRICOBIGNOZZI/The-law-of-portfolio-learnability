PARAMETER SENSITIVITY — ISOLATED TEST

Purpose
Investigate why the original learning curve starts close to the optimal Sharpe,
why rho has little visible effect, and what happens when factor risk changes.
This folder is an alternative-DGP experiment, NOT a replacement of the original
paper results. Production simulation sources and existing figures are unchanged.
Only PNG images are produced. Maximum plotted training size: 10,000.

Design
18 pilot histories (six scenarios, three seeds) select the ridge multiplier by
minimum mean T^(2/3) times independent validation loss over the entire declared
training grid. No slope, initial Sharpe, or final confirmation observation is used
in that criterion. The exploratory loading comparison is retained in full.
168 independent confirmation histories: 24 per economy, seven economies.
Total for this experiment: 186 histories, below 200. Three pilot seeds are not
sufficient for a definitive tuning study; the confirmation intervals condition on
the selected parameters and do not include tuning uncertainty.
Training sizes: 20, 50, 100, 200, 450, 1000, 2200, 5000, 10000.
Confirmation: N=5 at rho=0, .5, .95, .995; N=2 at rho=.5;
N=5, rho=.5 at total-noise multipliers gamma=.5 and 2 (baseline gamma=1).
All rho share the same penalty at fixed N and gamma.
Lambda = c * 8^(-6) * T^(-2/3), with c selected on pilots.

Loading change — must be disclosed in any paper using these figures
The original additive loading 1 + delta sum h3 is retained as a pilot control,
with delta=.21 and N=2, and is contrasted with a positive exponential loading:
  beta(z) = exp(tau sum_d h3(z_d) / sqrt(3 Var(h3(U)))) / A(tau),
  A(tau) = [integral_0^1 exp(tau h3(u)/sqrt(3 Var(h3(U)))) du]^3.
The confirmation uses tau=1.3. The stronger tau=1.7 case remains exploratory.
The normalization makes E beta=1. It does not fix sample means or select returns.
The exponential loading is NOT the additive formula in the supplied paper.
It gives more economically relevant variation in the optimal policy.

Regularity and finite-feature limitations
The positive loading has deterministic finite lower/upper bounds. Composition
with exp preserves H^3 for this bounded H^3 function (H^3 on the 3-torus is an
algebra). In the implemented finite Fourier version the loading is smooth.
The idiosyncratic variance is strictly positive, so the population managed-return
second-moment operator is bounded below by sigma_eps^2/N times the kernel feature
covariance. Bounded loading and factor moments also give a constant multiple as
an upper bound. Thus its infinite-feature spectral order remains b=2s/D=2.
These arguments preserve the exponent, NOT the original numerical constants.
The theoretical T^(-2/3) statement is an upper rate, not an exact power law that
every finite-sample curve must follow. There are 999 features in this experiment;
an eventual approximation plateau is possible. feature_approximation.csv reports
a Fourier-truncated oracle's loss, an upper bound on best-in-span approximation
loss, not the exact projection floor. No plateau points are hidden.

Noise change and exact oracle
For S=sum_i beta_i^2, use the baseline conditional moments
  lambda_t = N/(2 S),
  v_eps = N/(8 beta_max^2),
  v_F,t = N^2/(4 S^2) - v_eps/S > 0.
The deterministic bound beta<=beta_max guarantees positivity for ALL states.
Actual independent innovations have variances gamma*v_F,t and gamma*v_eps.
Factor and idiosyncratic shocks remain independent Rademacher draws over time.
Gamma changes the factor variance as well as the idiosyncratic variance; it is
not an experiment changing only the factor while silently holding the oracle.
Means stay fixed. The exact population policy and benchmarks become
  Wstar(z) = 2 beta(z)/(1+gamma), actual asset weight Wstar/N,
  Qstar = gamma/(1+gamma), annual SRstar = sqrt(12/gamma).
The conditional normal equation is checked at every generated state.
Reducing both variances raises the oracle Sharpe; increasing them lowers it.
Consequently, comparing absolute Sharpe levels without their own oracle lines
would be misleading. Each noise curve includes its own population benchmark.

Why rho need not change the leading rate constant
Let g_t be the vector of managed returns and rstar_t=g_t' theta_star for an
exactly represented oracle (or use the corresponding full function-space score).
The conditional normal equation implies
  E[g_t (1-rstar_t) | Z_t] = 0.
Given independence of return innovations from the entire characteristic path,
this score is a martingale difference relative to past returns and states.
Its nonzero-lag covariances vanish even when Z is persistent. Its one-period
stationary distribution is independent of rho. This explains why the usual
fixed-dimensional correctly specified leading score covariance need not grow
with rho. It does NOT prove rho-independence of the full regularized,
infinite-dimensional risk constant. Persistence can affect Hessian concentration,
coverage of states, finite-feature approximation residuals, regularization bias,
and finite-sample learning. A mixing-based upper bound can also depend on rho
without that dependence being sharp in this DGP.
The cosine loading is even in the latent Gaussian variable: it does not inherit
its lag correlation one-for-one. The experiment measures loading and score ACFs
separately. At rho=.995, strong finite-sample effects can be visible even though
the score ACF remains approximately zero. Increasing rho toward one changes
finite-sample difficulty; it does not establish a different asymptotic exponent.

Evaluation and figures
All policies are evaluated out of sample under independent stationary states.
Rademacher return shocks are integrated analytically. No training Sharpe is used.
An initial 8,192-state evaluation showed material quadrature sensitivity. The
final evaluation pools FIRST and SECOND moments over two independent scrambled
Sobol integrations with 131,072 states each, then computes the Sharpe ratio.
See integration_checks.csv for residual numerical sensitivity; Monte Carlo bands
cover history sampling only and exclude quadrature and tuning uncertainty.
Whole histories are bootstrapped 2,000 times for pointwise 95% MC intervals.
The same history weights are used across training sizes. Slope windows are
20..200, 200..2200, 1000..10000 and 20..10000; all are saved, none selects the DGP.
Rate reference lines have exponent -2/3 and a descriptive vertical anchor at
T=200. That anchor is not a fitted rate or a theorem's known leading constant.
There are separate rho, N and noise comparisons and single-economy PNGs.
The dependence plot distinguishes loading persistence from oracle-score ACF.

Reproduce from repository root
python3 plot_simulations/test/check_parameter_regimes.py
python3 plot_simulations/test/confirm_parameter_regimes.py
python3 plot_simulations/test/check_parameter_evaluation.py
python3 plot_simulations/test/refine_parameter_evaluation.py
python3 plot_simulations/test/plot_parameter_regimes.py

Outputs and evidence
config.json: pilot design and all cases.
choices.csv: pilot-selected penalty multipliers.
pilot_trials.csv / pilot_summary.csv: all exploratory results, including controls.
confirmation_config.json: final design and protected production source hashes.
confirmation_trials.csv / summary.csv: final policy metrics and plotted intervals.
rates.csv: all declared window estimates and history-bootstrap intervals.
dependence_trials.csv / dependence_summary.csv: ACF diagnostics.
constant_policy_refinement.csv: constant-policy population Sharpe, two resolutions.
feature_approximation.csv: finite-feature diagnostic.
quadrature_checks.csv: initial coarse-vs-refined diagnostic, retained for audit.
integration_checks.csv: final two-scramble comparison.
policies/: saved coefficients, permitting reevaluation without rerunning training.
plot_verification.json: plotted means checked against raw confirmation histories.

CONFIRMED FINDINGS (pooled 262,144-state test integration)
At N=5, rho=.5, gamma=2, annual SR averages 1.754 at T=20 and
2.410 at T=10000; its oracle is 2.449. The three pilot histories had
underestimated the initial mean. The independent result is the one reported.
At gamma=1, N=5, T=200, loss is .0446 for rho=.5 and .3813 for
rho=.995; at T=10000 these are .00232 and .00307. Persistence changes
finite-sample error much more than the late-sample curves.
For N=2, gamma=1, rho=.5, SR rises from 2.297 to 3.393, oracle 3.464.
Over T=200..2200 its SR-gap slope is -.698 (95% MC CI -.741 to -.658);
its loss slope is -.746 (CI -.799 to -.694). These distinct slopes and all
other configurations/windows are retained; agreement is not imposed.
The maximum two-scramble difference of displayed mean curves is 2.74%
for Sharpe gaps and 3.00% for loss. It is at most .301 times the full
95% MC interval width. This is a numerical diagnostic, not a guaranteed
integration-error bound; see integration_curve_checks.csv.
