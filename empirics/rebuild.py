"""Optional stock-level reconstruction of the aggregate inputs. See README.md."""

import argparse
from shutil import copyfile
from pathlib import Path

import numpy as np
import pandas as pd

from estimation import PENALTIES, Ridge, choose, cv_path, cv_returns, paired_payoffs
from features import (calibrate, draws, feature_blocks, fourier_errors, managed,
                      polynomial_scores)
from panel import month, prepare
from transfer import transfer

ROOT = Path(__file__).resolve().parents[1]


def save_gram(dest, name, G):
    i, j = np.tril_indices(G.shape[1])
    np.savez_compressed(dest / f"{name}.npz", gram=G[:, i, j])


def gross_exposure(panel, name, X, G, scales):
    """Sum absolute stock weights at each date for the CV curves in Figure 11."""
    fourier = name in ("gaussian", "matern")
    if fourier:
        omega, phase = draws(name)
        omega, phase = omega[:, :3000].copy(), phase[:3000]
    gross = []
    for t, band, lam, model, cross in cv_path(G):
        if t < 180:
            continue
        beta = X[band, :t].T @ model.dual(lam)[:, 0]
        for s in range(t, t + len(cross)):
            Z, _, _ = month(panel, s)
            if name == "linear":
                scores = Z @ beta
            elif name == "quadratic":
                scores = polynomial_scores(Z, beta)
            else:
                scores = np.empty(len(Z))
                for block, _, phi in feature_blocks(Z, omega, phase, [scales[band]]):
                    scores[block] = phi @ beta * (2 / 3000)
            gross.append(np.abs(scores).mean())
    return gross


def fourier_study(panel, name, ell, dest):
    """Table III uses nested draws. Table IV fixes the middle length scale."""
    scales = ell * np.array([.5, 1., 2.])
    X = managed(panel, name, scales, 24000)
    product = np.zeros((3, 719, 719))
    paths = []
    for P in range(1000, 24001, 1000):
        block = X[:, :, P-1000:P]
        product += block @ block.transpose(0, 2, 1)
        G = product * (2 / P)
        paths.append(cv_returns(G))
        if P == 12000:
            save_gram(dest, name + "_12000", G)
    return np.column_stack(paths)


def relu_scores(Z, Y, returns):
    """For each current stock i, average K(Z_i, Y_j) R_j over a past month."""
    norm = np.outer(np.linalg.norm(Z, axis=1), np.linalg.norm(Y, axis=1))
    cosine = np.divide(Z @ Y.T, norm, out=np.zeros_like(norm), where=norm > 0)
    cosine = np.clip(cosine, -1, 1)
    angle = np.arccos(cosine)
    kernel = norm * (np.sin(angle) + 2 * cosine * (np.pi - angle)) / (2 * np.pi)
    return kernel @ (returns / len(Y))


def analytic_ntk(panel):
    """Compute each month pair once. This step dominates a full stock-level run."""
    G = np.zeros((719, 719))
    gross = []
    past = []
    for t in range(719):
        if t % 12 == 0:
            print("Analytic NTK", 1963 + t // 12, flush=True)
            if t >= 180:
                # The last five annual refits choose the penalty before month t.
                valid = [Ridge(G[:s, :s]).payoffs(G[s:s+12, :s], PENALTIES)
                         for s in range(t - 60, t, 12)]
                _, k = choose(np.vstack(valid)[:, None, :])
                alpha = Ridge(G[:t, :t]).dual(PENALTIES[k])[:, 0]

        Z, R, _ = month(panel, t)
        past.append((Z, R))
        scores = np.empty((len(Z), t + 1))
        for i in range(0, len(Z), 256):
            block = slice(i, i + 256)
            for s, (Y, returns) in enumerate(past):
                scores[block, s] = relu_scores(Z[block], Y, returns)
        G[t, :t+1] = G[:t+1, t] = (R / len(R)) @ scores
        if t >= 180:
            gross.append(np.abs(scores[:, :len(alpha)] @ alpha).mean())
    return G[None], gross


def rebuild(panel, dest, recompute_ntk):
    calendar = pd.read_csv(panel / "calendar.csv", index_col="date")
    calendar.to_csv(dest / "calendar.csv")
    ell, gamma, joint_ell = calibrate(panel)
    print(f"ell_0 = {ell:.6f}, gamma = {gamma:.6f}", flush=True)

    gross = pd.DataFrame(index=calendar.index[180:])
    for name in ["linear", "quadratic", "gaussian", "matern"]:
        print("Table I", name, flush=True)
        scales = ell * 2.**(np.arange(-5, 6) / 2)
        X = managed(panel, name, scales, 3000)
        G = X @ X.transpose(0, 2, 1)
        if name in ("gaussian", "matern"):
            G *= 2 / 3000
        save_gram(dest, name, G)
        gross[name] = gross_exposure(panel, name, X, G, scales)
        del X, G

    if recompute_ntk:
        gram, gross["ntk"] = analytic_ntk(panel)
        save_gram(dest, "ntk", gram)
    else:
        copyfile(ROOT / "inputs/ntk.npz", dest / "ntk.npz")
        gross["ntk"] = pd.read_csv(ROOT / "inputs/gross.csv", index_col="date").ntk
    gross.to_csv(dest / "gross.csv")

    print("Table II", flush=True)
    np.savez_compressed(dest / "transfer.npz", returns=transfer(panel, ell))
    fourier = {}
    for name in ("gaussian", "matern"):
        print("Tables III and IV", name, flush=True)
        fourier[name] = fourier_study(panel, name, ell, dest)
        fourier[name + "_mse"] = fourier_errors(panel, ell, name)
    np.savez_compressed(dest / "fourier.npz", **fourier)

    whitening = {}
    for name in ["linear", "quadratic", "gaussian", "matern", "ntk", "ntk_ranks"]:
        print("Table V", name, flush=True)
        scales = joint_ell * np.array([.5, 1., 2.]) if name in ("gaussian", "matern") else [1.]
        X = managed(panel, name.removesuffix("_ranks"), scales, 12000,
                    None if name == "ntk_ranks" else gamma)
        G = X @ X.transpose(0, 2, 1)
        if name not in ("linear", "quadratic"):
            G *= 2 / 12000
        whitening[name] = np.vstack([
            paired_payoffs(model, cross, lam, calendar.N.to_numpy())
            for _, _, lam, model, cross in cv_path(G)])
        del X, G
    np.savez_compressed(dest / "whitening.npz", **whitening)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("characteristics", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("--recompute-ntk", action="store_true",
                        help="Evaluate all stock pairs for the analytic ReLU kernel (very slow)")
    args = parser.parse_args()
    scratch = ROOT / "scratch"
    dest = scratch / "inputs"
    dest.mkdir(parents=True, exist_ok=True)
    prepare(args.characteristics, args.metadata, scratch / "panel")
    rebuild(scratch / "panel", dest, args.recompute_ntk)
