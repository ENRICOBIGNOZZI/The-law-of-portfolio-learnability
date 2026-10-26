"""Esporta parametri, risultati e didascalie LaTeX del solo esperimento finale."""

import json

import pandas as pd

from experiment_common import OUT, ROOT

OUT=ROOT/'results_simulations/test_kernel_alignment'


def main():
    rates=pd.read_csv(OUT/'paper_rates.csv')
    choices=pd.read_csv(OUT/'calibration_choices.csv').sort_values(["N","rho"])
    summary=pd.read_csv(OUT/'paper_summary.csv')
    quad=json.loads((OUT/'quadrature_verification.json').read_text())
    config=json.loads((OUT/"config.json").read_text())
    floor=pd.read_csv(OUT/'feature_approximation.csv')
    text=[
        'ESPERIMENTO IN TEST — RISULTATI PER IL PAPER',
        'DGP: sezione VI, p.32 del PDF PORTAFOGLIO.pdf. D=s=3, b=2, delta=0.107667675775347,',
        f"a=(1,1,1), sigma_eps=1, discriminante nullo. Kernel Sobolev periodico, ell={config['ell']:g},",
        '999 feature e 1000 armoniche nei loading. Nessuna modifica del DGP; cambia solo la norma Sobolev, b resta 2.',
        '',
        'DISEGNO: cinque economie, N=10/15/30 a rho=.5 e rho=0/.5/.95 a N=30.',
        '128 storie finali sono riusate a N=10/30; 32 nuove storie indipendenti sono valutate a N=15.',
        'Dodici piloti indipendenti selezionano ell e kappa_N a N=10,30,100; altri 4 calibrano N=15',
        'usando loss integrata su stati Sobol separati (1024 punti, seed 93091).',
        'Il disegno è stato affinato dopo i diagnostici baseline; i seed dei piloti e delle valutazioni sono disgiunti.',
        'N=100 resta documentato come controllo del regime finito, fuori dalle cinque economie principali.',
        'La regola è lambda_N,T=kappa_N*ell^(-6)*T^(-2/3). Nessuna pendenza o massimo SR',
        'finale entra nel criterio: mean T^(2/3)*(Q_validation-.5).',
        '',
        'VALUTAZIONE: shock integrati esattamente, caratteristiche stazionarie integrate',
        'con 2048 stati Sobol scrambled indipendenti. Sharpe annualizzato = sqrt(12)',
        'volte il rapporto dei momenti a un periodo; non Sharpe realizzato su un test finito.',
        'Intervalli Monte Carlo puntuali al 95%: 4000 bootstrap delle 32 storie intere,',
        'conservando tutti gli orizzonti. Non includono incertezza di calibrazione né',
        'garantiscono copertura simultanea. Controllo QMC su due storie per economia:',
        f"due scramble di 8192 stati; massima variazione relativa del gap SR nelle policy",
        f"dei rate controllate = {100*quad['max_rate_relative_gap_change']:.2f}%.",
        'La proiezione del target sulle 999 feature ha un gap SR inferiore a 9e-9:',
        floor.to_string(index=False),
        '',
        'CORREZIONI RISPETTO AI GRAFICI PRECEDENTI:',
        '1) Sharpe-complexity: T=11000 fisso, si varia lambda. Il vecchio percorso al',
        'crescere di T non descriveva la curva di overfitting della figura 2 del paper.',
        '2) q(SR_ann)=1/(1+SR_ann^2/12). Il gap positivo è q(SR_hat)-q(SR_star).',
        'Si calcola per replica prima della media. Q(W_hat)-Q(W_star) include inoltre',
        "l'errore di scala e non può sostituire questo gap. Proposizione 2, p.7.",
        '3) C(T) contro T su assi lineari: riferimento curvo c*T^(1/3), non retta.',
        'Si confronta anche C empirica con la curva della definizione di popolazione',
        'C_K(lambda_T), calcolata dallo spettro del DGP (quadratura). Questa distingue',
        'la geometria spettrale finita dal riferimento asintotico T^(1/3).',
        '4) N grandi rendevano anche una policy costante già quasi ottima: il nuovo',
        'disegno usa N piccoli per rendere economicamente visibile il guadagno direzionale.',
        '',
        'INTERPRETAZIONE: il teorema fornisce un rate stocastico superiore, non impone',
        'uguaglianza della pendenza per ogni DGP e ogni finestra finita. Le pendenze',
        'e gli intervalli qui sotto sono riportati senza cercare una finestra che',
        'produca -2/3. Il profilo Sharpe-complexity è empirico e non ha un picco universale.',
        '',
        'Il grafico mostra tutti i T da 200; il riferimento inizia a T=1500, il minimo',
        'T di calibrazione. La sua costante viene stimata dai piloti, non dai dati finali.',
        'rate_window_sensitivity.csv riporta anche le altre finestre di stima.',
        'PREFACTOR CALIBRATI (c = kappa * ell^(-6)):',choices.to_string(index=False),
        '', 'PENDENZE SULLA FINESTRA MANTENUTA DAL PROTOCOLLO BASELINE T=5000..54000:',rates.to_string(index=False),
        '', 'Sharpe al primo e all’ultimo orizzonte:',
        summary[summary.T_train.isin([200,54000])][['N','rho','T_train','SR_mean','SR_lower','SR_upper']].to_string(index=False),
        '', 'Riproduzione dalla root del progetto:',
        'NUMBA_CACHE_DIR=/tmp/portfolio_paper_numba_cache python3 -u plot_simulations/test/calibrate_kernel.py',
        'NUMBA_CACHE_DIR=/tmp/portfolio_paper_numba_cache python3 -u plot_simulations/test/extend_kernel_grid.py',
        'NUMBA_CACHE_DIR=/tmp/portfolio_paper_numba_cache python3 -u plot_simulations/test/calibrate_small_universe.py',
        'NUMBA_CACHE_DIR=/tmp/portfolio_paper_numba_cache python3 -u plot_simulations/test/aligned_experiment.py',
        'python3 plot_simulations/test/prepare_paper_results.py',
        'NUMBA_CACHE_DIR=/tmp/portfolio_paper_numba_cache python3 plot_simulations/test/check_paper_evaluation.py',
        'NUMBA_CACHE_DIR=/tmp/portfolio_paper_numba_cache python3 plot_simulations/test/check_feature_approximation.py',
        'python3 plot_simulations/test/verify_paper_plots.py',
        'python3 plot_simulations/test/write_paper_summary.py',
        '', 'Il codice principale resta invariato. Le versioni superate sono state rimosse su richiesta; i risultati correnti sono conservati.'
    ]
    (OUT/'diagnosis_and_methods.txt').write_text('\n'.join(text)+'\n')
    latex=[r'% Requires graphicx and booktabs. Paths relative to this folder.',
        r'\paragraph{Simulation design.} We use the DGP in Section VI with $D=s=3$ and $b=2$. '
        r'The five economies vary $N\in\{10,15,30\}$ at $\rho=0.5$ and '
        r'$\rho\in\{0,0.5,0.95\}$ at $N=30$. Twelve independent pilot histories at $N=10,30,100$ select '
        r'a common bandwidth $\ell\in\{1,2,4,8\}$ and multipliers $\kappa_N$ using integrated validation loss. '
        r'Four additional pilots calibrate $\kappa_{15}$ with the selected bandwidth held fixed. '
        r'The design was refined after baseline diagnostics; pilot and evaluation seed sets are disjoint. '
        r'The $N=100$ results are retained as finite-regime diagnostics outside the primary comparisons. '
        r'The rule is $\lambda_{N,T}=\kappa_N\ell^{-6}T^{-2/3}$. We evaluate it on 32 final histories per economy, reusing 128 baseline histories at N=10/30 and adding 32 at N=15. '
        r'The 15 training sizes range from 200 to 54,000. The periodic Sobolev map '
        r'uses 999 real Fourier features; the loading series retains 1,000 harmonics.',
        r'\paragraph{Evaluation and uncertainty.} We integrate the return shocks exactly '
        r'and integrate stationary characteristics over 2,048 independent scrambled Sobol states. '
        r'Annualized Sharpe is $\sqrt{12}$ times the one-period moment ratio. '
        r'Shaded regions are pointwise 95\% Monte Carlo percentile intervals from '
        r'4,000 bootstrap resamples of whole evaluation histories, conditional on pilot calibration. '
        r'They exclude calibration and numerical integration uncertainty. '
        r'The population optimum is $\sqrt{12}$.',
        r'\begin{table}[ht]\centering',r'\caption{Finite-window learning slopes. '
        r'The fitting window $5,000\leq T\leq54,000$ is retained from the baseline protocol; sensitivity to other starting sizes is reported separately. '
        r'Intervals resample whole histories. The theoretical exponents are upper-rate '
        r'references, not equality claims for every individual DGP.}',
        r'\begin{tabular}{rrrrr}\toprule $N$ & $\rho$ & $\kappa_N$ & Directional loss slope & Complexity slope \\ \midrule']
    for row in choices.itertuples():
        g=rates[(rates.N==row.N)&(rates.rho==row.rho)]
        q=g[g.metric=='Q_direction'].iloc[0]; c=g[g.metric=='complexity'].iloc[0]
        latex.append(f'{int(row.N)} & {row.rho:g} & {row.c_normalized:.3f} & '
                     f'{q.slope:.3f} [{q.lower:.3f}, {q.upper:.3f}] & '
                     f'{c.slope:.4f} [{c.lower:.4f}, {c.upper:.4f}] '+r'\\')
    latex.extend([r'\bottomrule\end{tabular}\end{table}'])
    captions=[('sharpe_vs_T',r'Population Sharpe of the estimated policy against training history. '
               r'The dashed line is the population optimum. The curves share calibrated '
               r'penalty multipliers across training sizes within each economy.'),
              ('Q_rate_vs_T',r'Directional learning loss on logarithmic coordinates. '
               r'We compute $q(\widehat{SR})-q(SR^\star)$ separately for each history '
               r'before averaging, where $q(s)=(1+s^2/12)^{-1}$. '
               r'The dashed reference has slope $-2/3$; its unknown comparison '
               r'constant is estimated on independent pilots at $N=30$. All final points from $T=200$ are shown; the reference begins at the smallest pilot size, $T=1,500$.'),
              ('complexity_vs_T',r'Estimated effective complexity against training history on linear axes. '
               r'Complexity is $\mathrm{Tr}[\widehat\Sigma(\widehat\Sigma+\lambda_T I)^{-1}]$ '
               r'with uncentered managed-return second moments. The reference '
               r'$c_0T^{1/3}$ is normalized to the population complexity of the central economy at $T=5,000$. '
               r'The additional dashed curve evaluates $C_K(\lambda_T)$ for the '
               r'central economy using the stationary population-moment quadrature. '
               r'It retains the finite-spectrum shape rather than imposing an exact power law.'),
              ('sharpe_vs_complexity',r'Sharpe--complexity profiles at fixed training size $T=11,000$. '
               r'Each curve varies regularization over the same declared grid. '
               r'The inset enlarges $C\leq100$ while the main panel retains the full path. '
               r'The plotted profiles describe the tradeoff ex post; no maximum '
               r'of an evaluation Sharpe curve is used to select regularization.')]
    for name,caption in captions:
        latex.extend([r'\begin{figure}[ht]\centering',
            rf'\includegraphics[width=.49\linewidth]{{plots/{name}_rho.png}}',
            rf'\includegraphics[width=.49\linewidth]{{plots/{name}_N.png}}',
            r'\caption{'+caption+r' Left: vary $\rho$ at $N=30$. Right: vary $N$ at $\rho=0.5$.}',
            r'\end{figure}'])
    (OUT/'paper_results.tex').write_text('\n\n'.join(latex)+'\n')
    print(f'Metodi, diagnosi e frammento LaTeX esportati in {OUT}')


if __name__=='__main__':
    main()
