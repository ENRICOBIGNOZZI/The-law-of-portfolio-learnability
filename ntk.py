"""NTK empirico dei managed payoffs, valutato sui parametri addestrati.

J[t] = mean_i R[t,i] * grad_theta W_theta(X[t,i]).
K = J @ J.T / T, senza centrare i rendimenti.
C(lambda) = sum_j mu_j / (mu_j + lambda).

J e lambda sono nelle coordinate della direzione g_theta. Il portafoglio
W_theta=g_theta/k ha J_k=J/k e lambda_eff=lambda/k²: C resta identica.

È una complessità locale della NN, non il grado di libertà esatto del fit nonlineare.
Definizione NTK: https://arxiv.org/abs/1806.07572
"""

from math import isfinite

import torch


NTK_TYPE = "local_ntk_at_fit"


@torch.enable_grad()
def payoff_jacobian(model, X, R, months):
    model.eval()
    parameters = tuple(model.parameters())
    rows = []
    for positions in months:
        payoff = (model(X[positions]).squeeze(-1) * R[positions]).mean()
        gradients = torch.autograd.grad(payoff, parameters)
        rows.append(torch.cat([g.detach().reshape(-1) for g in gradients]).double())
    return torch.stack(rows)


def ntk_complexity(model, X, R, months, lam, reference=None):
    """reference riusa uno spettro solo sullo stesso pannello e architettura."""
    if not isfinite(lam) or lam < 0:
        raise ValueError("lambda deve essere finito e non negativo.")
    model.eval()
    parameters = tuple(model.parameters())
    if reference and all(torch.equal(p, before) for p, before in zip(parameters, reference[0][0])):
        eigenvalues = reference[0][1]
    else:
        J = payoff_jacobian(model, X, R, months)
        singular_values = torch.linalg.svdvals(J)
        tolerance = torch.finfo(J.dtype).eps * max(J.shape) * singular_values[0]
        singular_values = singular_values[singular_values > tolerance]
        eigenvalues = singular_values.square() / len(months)
        if reference is not None and not reference:
            reference.append((tuple(p.detach().clone() for p in parameters), eigenvalues))
    if lam == 0:
        return float(len(eigenvalues))
    return float((eigenvalues / (eigenvalues + lam)).sum())
