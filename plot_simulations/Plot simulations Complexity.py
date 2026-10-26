"""Due grafici: prima confronto dei rho, poi confronto degli N.

Legge soltanto paper_summary.csv. Non avvia simulazioni.
Per usare altri dati passa la cartella come primo argomento.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


# Cartella dei CSV e valori da tenere fissi nei due confronti.
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]/"results_simulations/test_kernel_alignment"
N_reference = 30
rho_reference = 0.5
T_reference = 5000  # Soglia fissata prima dei seed finali; mostriamo tutti i T.

df = pd.read_csv(folder/"paper_summary.csv")
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif", "font.size": 10, "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9, "lines.markersize": 3, "lines.linewidth": 1.2, "savefig.dpi": 300})
plots = folder/"plots"
plots.mkdir(parents=True, exist_ok=True)

baseline = df[(df["N"] == N_reference) & (df["rho"] == rho_reference)]
baseline = baseline.sort_values("T_train")
if baseline.empty:
    raise ValueError("N_reference e rho_reference devono essere presenti nel CSV.")

# Complexity empirica e riferimento C(T) proporzionale a T^(1/(b+1)).
if (df[["T_train", "complexity_mean"]] <= 0).any().any():
    raise ValueError("T e complexity devono essere positivi.")
b = baseline["b"].iloc[0]
tail = baseline[baseline["T_train"] >= T_reference]
T = tail["T_train"].to_numpy()
# Il teorema specifica il tasso, non la costante: ancoraggio a N=30, T=5000, fissato prima dei run finali.
reference = tail["complexity_population"].iloc[0]*(T/T[0])**(1/(b+1))


# 1. Varia rho; tieni N fisso.
data = df[df["N"] == N_reference]
plt.figure(figsize=(3.6, 3.6))
for rho, curve in data.groupby("rho"):
    curve = curve.sort_values("T_train")
    plt.plot(curve["T_train"], curve["complexity_mean"], "o-", label=f"rho = {rho:g}")
    plt.fill_between(curve["T_train"], curve["complexity_lower"], curve["complexity_upper"], alpha=.15)

plt.plot(T, reference, color="gray", linestyle=":", label=r"$cT^{1/3}$ reference")
plt.plot(baseline["T_train"], baseline["complexity_population"], "k--",
         label=r"Population $C_K(\lambda_T)$")
plt.xlim(left=0)
plt.ylim(bottom=0)
plt.xlabel('Training observations, T')
plt.ylabel('Estimated effective complexity')
plt.title(f"N = {N_reference}")
plt.grid(alpha=0.25)
plt.legend(loc="upper center", bbox_to_anchor=(.5, -.30), ncol=2, frameon=False, columnspacing=.8, handlelength=1.5)
plt.tight_layout(rect=(0, 0, 1, 0.96))
plt.savefig(plots/"complexity_vs_T_rho.png")
plt.close()


# 2. Varia N; tieni rho fisso.
data = df[df["rho"] == rho_reference]
plt.figure(figsize=(3.6, 3.6))
for N, curve in data.groupby("N"):
    curve = curve.sort_values("T_train")
    plt.plot(curve["T_train"], curve["complexity_mean"], "o-", label=f"N = {N:g}")
    plt.fill_between(curve["T_train"], curve["complexity_lower"], curve["complexity_upper"], alpha=.15)

plt.plot(T, reference, color="gray", linestyle=":", label=r"$cT^{1/3}$ reference")
plt.plot(baseline["T_train"], baseline["complexity_population"], "k--",
         label=r"Population $C_K(\lambda_T)$")
plt.xlim(left=0)
plt.ylim(bottom=0)
plt.xlabel('Training observations, T')
plt.ylabel('Estimated effective complexity')
plt.title(f"rho = {rho_reference}")
plt.grid(alpha=0.25)
plt.legend(loc="upper center", bbox_to_anchor=(.5, -.30), ncol=2, frameon=False, columnspacing=.8, handlelength=1.5)
plt.tight_layout(rect=(0, 0, 1, 0.96))
plt.savefig(plots/"complexity_vs_T_N.png")
plt.close()

print(f"Salvati complexity_vs_T_rho.png e complexity_vs_T_N.png in {plots}")
