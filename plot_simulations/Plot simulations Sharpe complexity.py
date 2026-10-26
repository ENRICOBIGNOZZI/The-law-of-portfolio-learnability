"""Due grafici: prima confronto dei rho, poi confronto degli N.

Legge paper_profiles.csv prodotto dai test. Non avvia simulazioni.
Per usare altri dati passa la cartella come primo argomento.
Ogni curva tiene T fisso e varia lambda: e' il confronto della figura 2.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def add_zoom(data, key):
    # La vista completa resta visibile; l'inserto mostra la zona del massimo.
    zoom = plt.gca().inset_axes([.10, .13, .39, .37])
    for _, curve in data.groupby(key):
        curve = curve[curve["complexity_mean"] <= 100].sort_values("complexity_mean")
        zoom.plot(curve["complexity_mean"], curve["SR_mean"], ".-")
        zoom.fill_between(curve["complexity_mean"], curve["SR_lower"], curve["SR_upper"], alpha=.15)
    zoom.set_xlim(0, 100)
    zoom.set_title("C <= 100", fontsize=9)
    zoom.tick_params(labelsize=8)
    zoom.ticklabel_format(axis="y", useOffset=False)
    zoom.grid(alpha=.2)


# Cartella dei CSV e valori da tenere fissi nei due confronti.
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]/"results_simulations/test_kernel_alignment"
N_reference = 30
rho_reference = 0.5
T_reference = 11000

df = pd.read_csv(folder/"paper_profiles.csv")
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif", "font.size": 10, "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9, "lines.markersize": 3, "lines.linewidth": 1.2, "savefig.dpi": 300})
df = df[df["T_train"] == T_reference]
plots = folder/"plots"
plots.mkdir(parents=True, exist_ok=True)

baseline = df[(df["N"] == N_reference) & (df["rho"] == rho_reference)]
baseline = baseline.sort_values("complexity_mean")
if baseline.empty:
    raise ValueError("N_reference, rho_reference e T_reference devono essere presenti nel CSV.")

# Sharpe della policy stimata contro effective complexity empirica.
# Lo Sharpe integra gli shock ed usa la quadratura indipendente degli stati Z.


# 1. Varia rho; tieni N fisso.
data = df[df["N"] == N_reference]
plt.figure(figsize=(3.6, 3.6))
for rho, curve in data.groupby("rho"):
    curve = curve.sort_values("complexity_mean")
    plt.plot(curve["complexity_mean"], curve["SR_mean"], ".-", label=f"rho = {rho:g}")
    plt.fill_between(curve["complexity_mean"], curve["SR_lower"], curve["SR_upper"], alpha=.15)

plt.xlabel('Estimated effective complexity')
plt.ylabel('Annualized Sharpe ratio')
plt.ticklabel_format(axis="y", useOffset=False)
plt.title(f"N = {N_reference}, T = {T_reference} fixed")
plt.grid(alpha=0.25)
plt.legend(loc="upper center", bbox_to_anchor=(.5, -.30), ncol=2, frameon=False, columnspacing=.8, handlelength=1.5)
add_zoom(data, "rho")
plt.tight_layout(rect=(0, 0, 1, 0.96))
plt.savefig(plots/"sharpe_vs_complexity_rho.png")
plt.close()


# 2. Varia N; tieni rho fisso.
data = df[df["rho"] == rho_reference]
plt.figure(figsize=(3.6, 3.6))
for N, curve in data.groupby("N"):
    curve = curve.sort_values("complexity_mean")
    plt.plot(curve["complexity_mean"], curve["SR_mean"], ".-", label=f"N = {N:g}")
    plt.fill_between(curve["complexity_mean"], curve["SR_lower"], curve["SR_upper"], alpha=.15)

plt.xlabel('Estimated effective complexity')
plt.ylabel('Annualized Sharpe ratio')
plt.ticklabel_format(axis="y", useOffset=False)
plt.title(f"rho = {rho_reference}, T = {T_reference} fixed")
plt.grid(alpha=0.25)
plt.legend(loc="upper center", bbox_to_anchor=(.5, -.30), ncol=2, frameon=False, columnspacing=.8, handlelength=1.5)
add_zoom(data, "N")
plt.tight_layout(rect=(0, 0, 1, 0.96))
plt.savefig(plots/"sharpe_vs_complexity_N.png")
plt.close()

print(f"Salvati sharpe_vs_complexity_rho.png e sharpe_vs_complexity_N.png in {plots}")
