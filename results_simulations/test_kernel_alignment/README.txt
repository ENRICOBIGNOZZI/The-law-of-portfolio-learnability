Figure e dati per il paper. Estrarre mantenendo la struttura delle cartelle.
I quattro script in plot_simulations leggono i CSV e non avviano simulazioni.
Esempio: python3 "plot_simulations/Plot simulations Sharpe rate.py"
37 PNG a 300 dpi: 10 confronti, 25 figure singole e 2 diagnostici sul rumore. Figure singole nella sottocartella plots/singoli.
Nei grafici T arriva a 10.000; i profili Sharpe-complexity tengono T=10.000 fisso.
I rate mostrano SR(W*)-SR(W_hat) e Q(W_hat)-Q(W*) su assi logaritmici, in figure distinte.
paper_results.tex contiene metodi, tabella e didascalie da includere nel paper.
diagnosis_and_methods.txt descrive calibrazione, controlli e riproduzione completa.
N=100 resta un controllo del regime finito; le figure principali usano N=10,15,30.
I punti del rate partono da T=20; riferimento dai piloti esteso anche ai piccoli T.
La finestra principale delle pendenze e fissata a T=5000..54000.
