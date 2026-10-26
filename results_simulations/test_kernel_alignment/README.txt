Figure e dati per il paper. Estrarre mantenendo la struttura delle cartelle.
I quattro script in plot_simulations leggono i CSV e non avviano simulazioni.
Esempio: python3 "plot_simulations/Plot simulations Q rate.py"
I grafici sono disponibili solo in PNG a 300 dpi.
paper_results.tex contiene metodi, tabella e didascalie da includere nel paper.
diagnosis_and_methods.txt descrive calibrazione, controlli e riproduzione completa.
N=100 resta un controllo del regime finito; le figure principali usano N=10,15,30.
I punti del rate partono da T=200; il riferimento asintotico dai T dei piloti (1500).
La finestra principale delle pendenze e fissata a T=5000..54000.
