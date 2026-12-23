# The Law of Portfolio Learnability

Run `python reproduce.py` to recreate Figures 5–15 and Tables I–V from the Monte Carlo trials and monthly aggregates in `inputs/`. The calculations follow Sections VI–VII and Appendix E.

## First run

With Python 3.13 installed, run the following in a terminal on macOS or Linux.

```sh
git clone --depth 1 https://github.com/ENRICOBIGNOZZI/The-law-of-portfolio-learnability.git
cd The-law-of-portfolio-learnability
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

On Windows, create the environment with `py -3.13 -m venv .venv` and activate it in PowerShell with `.venv\Scripts\Activate.ps1`. After installation the calculation runs offline. Allow a few minutes on an Apple M1.

The repository includes all inputs needed to reproduce the results. The scripts also compare the results with the manuscript when a local copy of `paper/portfolio.zip` is available.

| Section | Output | Optional checks against the LaTeX source |
| --- | --- | --- |
| VI | Figures 5–10 and two CSV files in `results/simulations/` | The population Sharpe ratio, the two Sharpe ratios at $T=10{,}000$ and the four peak dimensions in `DGP.tex` |
| VII | Figures 11–15 and six CSV files in `results/` | All 197 entries in Tables I–V and the summary in Figure 15, at the three decimals printed in `empirics.tex` |

## Simulations

Run `python simulations/run.py` for Section VI alone. The two compressed CSV files in `inputs/simulations/` contain the 4,700 trial outcomes and 25,600 points on the Sharpe profiles. The script computes means, pointwise percentiles, Sharpe gaps and the peaks of the mean profiles. Missing plug-in estimates are excluded from the corresponding means. The column `available` in `results/simulations/sharpe.csv` gives the number used. Only the 25 horizons starting at 1,500 dates enter the loss and gap plots.

### Rebuild from the random seeds

First try one trial across all 47 horizons. The second command compares each rebuilt observation with the same trial in the archive and draws the six figures for that trial.

```sh
python simulations/rebuild.py --trials 1
python simulations/run.py --inputs scratch/simulations --results scratch/simulation_figures
```

For all 100 trials, omit `--trials 1` and run both commands again. The rebuild resumes from the completed trials in `scratch/simulations/trials/` and can take several hours. Use an empty scratch directory if you change the design. The comparison uses absolute and relative tolerances of $10^{-7}$.

[The data-generating process](simulations/dgp.py) uses 30 stocks and 5,000 common Matérn frequencies, each giving a sine and a cosine. Within a trial, the histories of length 1,500, 2,200, 3,300, 5,000, 7,500 and 10,000 have independent seeds. The other 41 horizons use prefixes of the 10,000-date history. Both rules see the same data. [Estimation](simulations/estimation.py) uses ranks 6 through the smaller of 60 and the available sample size. The plug-in is undefined when the corrected squared norm is nonpositive or the estimated exponent is at most one.

The rebuild uses a common orthogonal basis of 1,536 directions constructed independently of the trials. It checks fitted policies against the ridge equations in all 10,000 coordinates, with relative tolerance $10^{-8}$. This replaces the separate numerical solvers used to generate the archived trials. Population moments use 4,096 scrambled Sobol states independent of estimation. Figures 8 and 9 show the same portfolios against effective dimension divided by $T$ and effective dimension, respectively.

## Empirical results

Run `python empirics/run.py` for Section VII alone. With the local manuscript archive, run `python empirics/check.py` to verify the printed values.

Start with [run.py](empirics/run.py) for the order of the exhibits. [experiments.py](empirics/experiments.py) computes the statistics, [estimation.py](empirics/estimation.py) fits the portfolios, and [figures.py](empirics/figures.py) draws the figures. The public inputs contain aggregate observations. No stock identifiers or individual stock returns are needed for this run.

| Exhibit | Calculation from the files in `inputs/` |
| --- | --- |
| Table I and Figure 11 | Refit the five kernels under each window and selection rule. Use `gross.csv` for the exposure normalization of the cumulative returns. |
| Table II | From `transfer.npz`, compute each split's Sharpe ratio, average across 20 splits and calculate the gains. |
| Table III and Figures 12–13 | From `fourier.npz`, aggregate monthly squared kernel errors and compute Sharpe ratios from monthly payoffs for 24 feature counts. |
| Figures 14–15 | Evaluate the penalty grid at each expanding-window refit. Figure 14 shows one test year. Figure 15 averages the interpolated Sharpe profiles over 49 test years. |
| Table IV | Compare six rolling windows and an expanding window (360–696 months) over the same 29 test years from February 1993 through January 2022. Fix the Gaussian and Matérn length scales at 4.369 and locate the maximum of each mean Sharpe profile on common support. |
| Table V | Compare ranks only with augmented inputs using cross validation from February 1973 through December 2022. Refit the first four portfolios using ranks only. Use the first column of each array in `whitening.npz` for the monthly CV payoffs of the five augmented portfolios and the finite ReLU NTK with ranks only. |

The summary for Figure 15 retains the filename `figure_16.csv`. The script also produces `managed_spectrum.pdf` as a supplementary plot.

Rows follow payoff dates in `calendar.csv`. The first return, in February 1963, uses ranks observed at the end of January. The calendar gives the formation count $N_t$ and the monthly risk-free return in decimal units. The sample ends in December 2022. The Fourier and whitening series start in February 1973, gross exposures in February 1978 and split returns in February 1983.

Each kernel file stores the lower triangle of $G_{st}=\langle X_{N,s},X_{N,t}\rangle$ in NumPy row order, one row per length scale. The nonzero eigenvalues of $G/T$ give the sample spectrum. Gaussian and Matérn use 3,000 features at the eleven scales in Appendix E.1. Files ending in `_12000` use 12,000 features at half, one and twice the reference scale. The analytic ReLU NTK is used in Tables I and IV. Table V uses a finite feature map.

The empirical linear benchmark uses $x^\top y$ on the 135 ranks. Table VI in Appendix D lists $1+x^\top y$. Adding that constant would change the published benchmark.

### Rebuild from stock data

This optional calculation requires the underlying US stock panel of Jensen, Kelly and Pedersen (2023). It is considerably slower. Supply the two directories of yearly Parquet files for 1963–2022, with one row per stock and month-end in each.

* `characteristics/JKP_USA_1963.parquet`, etc. must contain `id`, `eom` and the [135 characteristics](empirics/characteristics.txt) in the original panel.
* `metadata/1963.parquet`, etc. must contain the same keys plus `size_grp`, `ret`, `ret_exc` and `ret_exc_lead1m`. Returns are decimals. The lead is the following month's excess return.

```sh
python -m pip install pyarrow==22.0.0
python empirics/rebuild.py /path/to/characteristics /path/to/metadata
python empirics/run.py --inputs scratch/inputs --results scratch/results
python empirics/check.py --results scratch/results
```

[panel.py](empirics/panel.py) constructs the monthly ranks and aligns returns. [features.py](empirics/features.py) constructs the managed returns and the 270-coordinate augmented panel. [transfer.py](empirics/transfer.py) implements the disjoint stock experiment. [rebuild.py](empirics/rebuild.py) writes the aggregates under `scratch/` and leaves the distributed files intact.

By default the rebuild reuses the analytic ReLU matrix and its gross exposures. Append `--recompute-ntk` to the rebuild command to evaluate every stock pair across months. This step alone involves trillions of pairs. Small differences in floating-point arithmetic can arise when rebuilding the stock projections.
