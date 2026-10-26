"""Due grafici: prima confronto dei rho, poi confronto degli N.

Legge paper_summary.csv: q(SR) viene calcolato per replica prima della media.
Non avvia simulazioni. Sharpe annualizzato: q(SR)=1/(1+SR**2/12).
Per usare altri dati passa la cartella come primo argomento.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Cartella dei CSV e valori da tenere fissi nei due confronti.
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]/"results_simulations/test_kernel_alignment"
N_reference = 30
rho_reference = 0.5
T_min = 200  # Tutti i dati; la finestra di stima del rate resta dichiarata a parte.

df = pd.read_csv(folder/"paper_summary.csv")
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif", "font.size": 10, "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9, "lines.markersize": 3, "lines.linewidth": 1.2, "savefig.dpi": 300})
df = df[df["T_train"] >= T_min]
plots = folder/"plots"
plots.mkdir(parents=True, exist_ok=True)

baseline = df[(df["N"] == N_reference) & (df["rho"] == rho_reference)]
baseline = baseline.sort_values("T_train")
if baseline.empty:
    raise ValueError("N_reference e rho_reference devono essere presenti nel CSV.")

# Gap positivo della loss profilata: q(SR_hat)-q(SR_star).
# Non coincide con Q(W_hat)-Q(W_star), che include anche l'errore di scala.
if (df[["T_train", "Q_direction_gap"]] <= 0).any().any():
    raise ValueError("T e gap direzionale devono essere positivi per i logaritmi.")
b = baseline["b"].iloc[0]
T = baseline.loc[baseline["T_train"] >= 1500, "T_train"].to_numpy()
# Pendenza fissata dalla teoria; costante stimata sui soli piloti indipendenti.
references = pd.read_csv(folder/"rate_reference.csv")
A = references.loc[references["N"] == N_reference, "A"].iloc[0]
reference = A*T**(-b/(b+1))


# 1. Varia rho; tieni N fisso.
data = df[df["N"] == N_reference]
plt.figure(figsize=(3.6, 3.6))
for rho, curve in data.groupby("rho"):
    curve = curve.sort_values("T_train")
    plt.plot(np.log(curve["T_train"]), np.log(curve["Q_direction_gap"]), "o-", label=f"rho = {rho:g}")
    plt.fill_between(np.log(curve["T_train"]), np.log(curve["Q_direction_lower"]), np.log(curve["Q_direction_upper"]), alpha=.15)

plt.plot(np.log(T), np.log(reference), "k--", label=r"Reference $T^{-2/3}$")
plt.xlabel('log T (training observations)')
plt.ylabel(r"$\log[q(\widehat{SR})-q(SR^\star)]$")
plt.title(f"N = {N_reference}" + f", T >= {T_min}")
plt.grid(alpha=0.25)
plt.legend(loc="upper center", bbox_to_anchor=(.5, -.30), ncol=2, frameon=False, columnspacing=.8, handlelength=1.5)
plt.tight_layout(rect=(0, 0, 1, 0.96))
plt.savefig(plots/"Q_rate_vs_T_rho.png")
plt.close()


# 2. Varia N; tieni rho fisso.
data = df[df["rho"] == rho_reference]
plt.figure(figsize=(3.6, 3.6))
for N, curve in data.groupby("N"):
    curve = curve.sort_values("T_train")
    plt.plot(np.log(curve["T_train"]), np.log(curve["Q_direction_gap"]), "o-", label=f"N = {N:g}")
    plt.fill_between(np.log(curve["T_train"]), np.log(curve["Q_direction_lower"]), np.log(curve["Q_direction_upper"]), alpha=.15)

plt.plot(np.log(T), np.log(reference), "k--", label=r"Reference $T^{-2/3}$")
plt.xlabel('log T (training observations)')
plt.ylabel(r"$\log[q(\widehat{SR})-q(SR^\star)]$")
plt.title(f"rho = {rho_reference}" + f", T >= {T_min}")
plt.grid(alpha=0.25)
plt.legend(loc="upper center", bbox_to_anchor=(.5, -.30), ncol=2, frameon=False, columnspacing=.8, handlelength=1.5)
plt.tight_layout(rect=(0, 0, 1, 0.96))
plt.savefig(plots/"Q_rate_vs_T_N.png")
plt.close()

print(f"Salvati Q_rate_vs_T_rho.png e Q_rate_vs_T_N.png in {plots}")
