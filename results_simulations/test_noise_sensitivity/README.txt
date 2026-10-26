CONFERMA DEL RUMORE IDIOSINCRATICO RIDOTTO

N=30, rho=.5; 32 storie finali, seed 30042..30073, separati dai piloti 20042..20045.
Varianza idiosincratica .01, rispetto a 1; penalty .1 volte quella baseline.
Entrambe le scelte minimizzano la loss integrata nella griglia pilota dichiarata.
Si conserva beta(z), SR*=sqrt(12), Q*=.5. La varianza del fattore compensa la riduzione idiosincratica.
La varianza totale oracle non cambia. Non è una prova della riduzione di entrambe le varianze.

Finestra 200..2200: pendenza loss -.690 (95% MC [-.775,-.606]); Sharpe gap -.680 ([-.767,-.593]).
Finestra 200..10000: loss -.718; Sharpe gap -.713. Non si forza l'uguaglianza a -2/3.
I T=20,50,100 mostrano un transitorio e restano visibili.
La validazione numerica su due storie, quattro T e due scramble da 8192 stati modifica il gap SR al massimo del 2.97%.
Gli intervalli bootstrap sono puntuali e condizionati ai parametri pilota, non includono incertezza QMC/calibrazione.

Riproduzione:
python3 plot_simulations/test/check_early_regime.py
python3 plot_simulations/test/confirm_low_noise.py
python3 plot_simulations/test/plot_noise_comparison.py
