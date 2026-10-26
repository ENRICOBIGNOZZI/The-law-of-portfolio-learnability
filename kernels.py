import numpy as np
import pandas as pd
from itertools import product

from performance import sharpe


def periodic_sobolev_features(D, *, M=1000, s=3, ell=1.0):
    """Troncamento Fourier isotropo di H^s(T^D), con s > D/2.

    Il kernel ha coefficienti (1 + ell**2 * ||m||**2)**(-s).
    Si includono la costante e coppie seno/coseno per le frequenze intere
    di norma minore. M e' un budget: si usano 1 + 2*((M-1)//2) feature.
    La norma scelta e' equivalente alla norma Sobolev periodica standard.
    """
    if not isinstance(D, (int, np.integer)) or D <= 0:
        raise ValueError("D deve essere un intero positivo.")
    if not isinstance(M, (int, np.integer)) or M <= 0:
        raise ValueError("M deve essere un intero positivo.")
    if s is None or not np.isfinite(s) or s <= D/2 or not np.isfinite(ell) or ell <= 0:
        raise ValueError("Servono s > D/2 ed ell > 0 finiti.")

    pairs = (M - 1)//2
    radius = 0
    modes = []
    while len(modes) < pairs:
        radius += 1
        # Un solo rappresentante di ogni coppia m, -m, in una sfera intera.
        modes = [
            mode for mode in product(range(-radius, radius + 1), repeat=D)
            if any(mode)
            and next(value for value in mode if value != 0) > 0
            and sum(value**2 for value in mode) <= radius**2
        ]
    modes.sort(key=lambda mode: (sum(value**2 for value in mode), *mode))
    frequencies = np.asarray(modes[:pairs], dtype=float).reshape(pairs, D)
    scales = np.sqrt(2)*(1 + ell**2*np.sum(frequencies**2, axis=1))**(-s/2)

    def features(Z):
        Z = np.asarray(Z, dtype=float)
        if Z.ndim != 2 or Z.shape[1] != D or not np.isfinite(Z).all():
            raise ValueError("Z deve essere una matrice finita di forma (N, D).")
        angles = 2*np.pi*(Z @ frequencies.T)
        return np.column_stack((
            np.ones(len(Z)), scales*np.cos(angles), scales*np.sin(angles),
        ))

    features.frequencies = frequencies.astype(np.int64)
    features.scales = scales
    return features

def make_features(D, kernel="gaussian", *, M=1000, s=None, ell=1.0, seed=42):
    """Crea la mappa delle feature, da riutilizzare su train/validation/test."""
    if D <= 0:
        raise ValueError("Serve D > 0.")

    if kernel == "sobolev_periodic":
        return periodic_sobolev_features(D, M=M, s=s, ell=ell)

    if kernel == "linear":
        return lambda Z: np.asarray(Z, dtype=float)

    if kernel == "polynomial2":
        # Mappa esatta di k(z, z') = (1 + z @ z')².
        i, j = np.triu_indices(D)
        factors = np.where(i == j, 1.0, np.sqrt(2))

        def features(Z):
            Z = np.asarray(Z, dtype=float)
            return np.column_stack((
                np.ones(len(Z)),
                np.sqrt(2) * Z,
                Z[:, i] * Z[:, j] * factors,
            ))

        return features

    if kernel not in ("gaussian", "matern"):
        raise ValueError("Usa linear, polynomial2, gaussian, matern oppure sobolev_periodic.")

    if M <= 0 or ell <= 0:
        raise ValueError("M ed ell devono essere positivi.")

    if kernel == "matern" and (s is None or s <= D / 2):
        raise ValueError("Per Matern serve s > D/2.")

    rng = np.random.default_rng(seed)
    omega = rng.normal(size=(D, M)) / ell

    if kernel == "matern":
        degrees = 2 * s - D
        omega /= np.sqrt(rng.chisquare(degrees, size=M) / degrees)

    phase = rng.uniform(0, 2 * np.pi, M)

    return lambda Z: np.sqrt(2 / M) * np.cos(
        np.asarray(Z, dtype=float) @ omega + phase
    )


def managed_returns(Z, R, feature_map, batch_size=256):
    """G[t] = sum_i R[t,i]*phi(Z[t,i])/N per un pannello simulato."""
    Z = np.asarray(Z, dtype=float)
    R = np.asarray(R, dtype=float)
    if Z.ndim != 3 or R.shape != Z.shape[:2] or min(Z.shape) == 0:
        raise ValueError("Servono Z di forma (T, N, D) e R di forma (T, N).")
    if not np.isfinite(Z).all() or not np.isfinite(R).all():
        raise ValueError("Z e R devono contenere solo valori finiti.")
    if not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
        raise ValueError("batch_size deve essere un intero positivo.")

    T, N, _ = Z.shape
    G = np.empty((T, feature_map(Z[0, :1]).shape[1]))
    for t in range(T):
        G[t] = 0
        for start in range(0, N, batch_size):
            stop = start + batch_size
            G[t] += R[t, start:stop] @ feature_map(Z[t, start:stop])
        G[t] /= N
    return G


def managed_returns_panel(df, characteristics, feature_map, batch_size=256):
    """df ha eom come indice. Restituisce G di dimensione (T, P)."""
    if batch_size <= 0:
        raise ValueError("batch_size deve essere positivo.")

    columns = list(characteristics) + ["ret_exc_lead1m"]
    G = []

    for date, month in df.groupby(level=0, sort=True):
        data = month[columns].to_numpy(dtype=float, na_value=np.nan)

        if not np.isfinite(data).all():
            raise ValueError(f"Valori mancanti/non finiti nel mese {date}.")

        Z, R = data[:, :-1], data[:, -1]
        N_t = len(month)

        # Elabora i titoli a blocchi e normalizza sul totale mensile.
        G_t = sum(
            R[start:start + batch_size]
            @ feature_map(Z[start:start + batch_size])
            for start in range(0, N_t, batch_size)
        )
        G.append(G_t / N_t)

    if not G:
        raise ValueError("Nessuna cross section disponibile.")

    return np.stack(G)


def fit_W(G, lam, *, return_complexity=False):
    """Minimizza mean((1 - G @ theta)²) + lam * ||theta||².

    Con return_complexity=True restituisce anche Tr[Sigma_hat/(Sigma_hat+lam I)],
    dove Sigma_hat=G.T@G/T e' il secondo momento NON centrato dei managed returns.
    """
    G = np.asarray(G, dtype=float)

    if G.ndim != 2 or min(G.shape) == 0 or not np.isfinite(G).all():
        raise ValueError("G deve essere una matrice non vuota con valori finiti.")

    if not np.isfinite(lam) or lam < 0:
        raise ValueError("lam deve essere finito e non negativo.")

    T, P = G.shape

    if return_complexity:
        U, singular_values, Vt = np.linalg.svd(G, full_matrices=False)
        if lam == 0:
            tolerance = np.finfo(float).eps*max(G.shape)*singular_values[0]
            active = singular_values > tolerance
            factors = np.divide(
                1.0, singular_values, out=np.zeros_like(singular_values), where=active,
            )
            complexity = float(np.sum(active))
        else:
            factors = singular_values/(singular_values**2 + T*lam)
            complexity = float(np.sum(singular_values**2/(singular_values**2 + T*lam)))
        theta = Vt.T @ (factors*(U.T @ np.ones(T)))
        return theta, complexity

    # Usa la matrice di dimensione minore.
    if T <= P:
        A = G @ G.T + T * lam * np.eye(T)
        return G.T @ (np.linalg.pinv(A) @ np.ones(T))

    A = G.T @ G + T * lam * np.eye(P)
    return np.linalg.pinv(A) @ (G.T @ np.ones(T))


def get_weights(Z, theta, feature_map, batch_size=256):
    """Z contiene UNA SOLA cross section, di dimensione (N_t, D)."""
    Z = np.asarray(Z, dtype=float)

    if Z.ndim != 2 or len(Z) == 0 or not np.isfinite(Z).all():
        raise ValueError("Serve una cross section (N_t, D) non vuota e finita.")

    if batch_size <= 0:
        raise ValueError("batch_size deve essere positivo.")

    weights = np.concatenate([
        feature_map(Z[start:start + batch_size]) @ theta
        for start in range(0, len(Z), batch_size)
    ])

    return weights / len(Z)


def train_model(
    df_train, characteristics, lam,
    kernel="gaussian", batch_size=256, **kwargs,
):
    feature_map = make_features(
        len(characteristics), kernel, **kwargs
    )
    G_train = managed_returns_panel(
        df_train, characteristics, feature_map, batch_size
    )

    return fit_W(G_train, lam), feature_map

def kernel_procedure(configurations, df_train, df_validation, df_test, characteristics, lambda_reg):
    D = len(characteristics)
    lambda_reg = np.asarray(tuple(lambda_reg), dtype=float)
    if not len(lambda_reg) or np.any(~np.isfinite(lambda_reg) | (lambda_reg < 0)):
        raise ValueError("Servono valori di lambda finiti e non negativi.")
    best_models = {}
    for kernel, options in configurations.items():
        feature_map = make_features(D, kernel=kernel, **options)
        G_train = managed_returns_panel(df_train, characteristics, feature_map)
        G_validation = managed_returns_panel(df_validation, characteristics, feature_map)
        G_test = managed_returns_panel(df_test, characteristics, feature_map)

        # Un solo spettro per l'intero percorso di regolarizzazione.
        T = len(G_train)
        U, singular_values, Vt = np.linalg.svd(G_train, full_matrices=False)
        tolerance = np.finfo(float).eps * max(G_train.shape) * singular_values[0]
        # Lo stesso rango numerico per lambda=0 e per lambda estremamente piccoli.
        singular_values = np.where(singular_values > tolerance, singular_values, 0.0)
        mu = singular_values ** 2 / T
        target = U.T @ np.ones(T)
        # Tutti i lambda insieme: le matrici del pannello e la SVD restano fisse.
        denominator = singular_values[:, None] ** 2 + T * lambda_reg
        factors = np.divide(
            singular_values[:, None], denominator,
            out=np.zeros_like(denominator), where=denominator > 0,
        )
        zero = lambda_reg == 0
        factors[:, zero] = np.divide(
            1.0, singular_values, out=np.zeros_like(singular_values),
            where=singular_values > tolerance,
        )[:, None]
        complexity = np.divide(
            mu[:, None], mu[:, None] + lambda_reg,
            out=np.zeros_like(denominator), where=(mu[:, None] + lambda_reg) > 0,
        ).sum(axis=0)
        complexity[zero] = np.sum(singular_values > tolerance)
        coefficients = factors * target[:, None]
        train_returns = (G_train @ Vt.T) @ coefficients
        validation_returns = (G_validation @ Vt.T) @ coefficients
        test_returns = (G_test @ Vt.T) @ coefficients
        path = pd.DataFrame({
            "lambda": lambda_reg,
            "complexity": complexity,
            "Q_train": np.mean((1 - train_returns) ** 2, axis=0),
            "Q_validation": np.mean((1 - validation_returns) ** 2, axis=0),
            "Q_test": np.mean((1 - test_returns) ** 2, axis=0),
            "sharpe_train": sharpe(train_returns),
            "sharpe_validation": sharpe(validation_returns),
            "sharpe_test": sharpe(test_returns),
        })
        valid = path.loc[np.isfinite(path["Q_validation"])]
        if valid.empty:
            raise ValueError(f"Nessun candidato valido per {kernel}.")
        best_index = valid["Q_validation"].idxmin()
        best = path.loc[best_index]
        best_theta = Vt.T @ coefficients[:, best_index]
        returns_test = pd.Series(
            test_returns[:, best_index],
            index=df_test.index.unique().sort_values(),
            name=kernel,
        )
        best_models[kernel] = {
            "theta": best_theta,
            "feature_map": feature_map,
            "lam": float(best["lambda"]),
            "Q_validation": float(best["Q_validation"]),
            "Q_test": float(best["Q_test"]),
            "sharpe_test": float(best["sharpe_test"]),
            "returns_test": returns_test,
            "path": path,
            "spectrum": mu,
        }

        print(
            f"{kernel}: lambda={best['lambda']:.3e}, "
            f"Q_validation={best['Q_validation']:.6f}, Q_test={best['Q_test']:.6f}, "
            f"Sharpe_test={best['sharpe_test']:.6f}", flush=True,
        )
    return best_models
