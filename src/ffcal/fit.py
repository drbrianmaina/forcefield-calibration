"""Weighted least-squares fitting on energies and forces, bootstrap uncertainty and held-out errors."""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .potentials import POTENTIALS, cluster_energy_forces

DEFAULT_START = {"morse": (0.2, 1.0, 3.0), "lj": (0.2, 2.6)}


def _residuals(params, data, name, sigma_e, sigma_f):
    res = []
    for cfg in data:
        e, f = cluster_energy_forces(cfg["positions"], name, params)
        n = len(cfg["positions"])
        res.append([(e - cfg["energy"]) / (sigma_e * n)])
        res.append(((f - cfg["forces"]) / sigma_f).ravel())
    return np.concatenate(res)


def fit_potential(data, name="morse", start=None, sigma_e=0.002, sigma_f=0.02):
    """Fit potential parameters. Returns dict with params, 1-sigma errors from the Jacobian, and reduced chi^2."""
    x0 = np.array(start or DEFAULT_START[name], float)
    sol = least_squares(_residuals, x0, args=(data, name, sigma_e, sigma_f), bounds=(1e-6, np.inf), x_scale="jac")
    dof = sol.fun.size - x0.size
    chi2 = float(sol.fun @ sol.fun) / dof
    cov = np.linalg.pinv(sol.jac.T @ sol.jac) * chi2
    return {"name": name, "labels": POTENTIALS[name][1], "params": sol.x,
            "errors": np.sqrt(np.diag(cov)), "reduced_chi2": chi2}


def bootstrap(data, name="morse", n_resamples=40, seed=0, **kwargs):
    """Refit on configurations resampled with replacement; returns the array of fitted parameters."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_resamples):
        idx = rng.integers(0, len(data), len(data))
        out.append(fit_potential([data[i] for i in idx], name, **kwargs)["params"])
    return np.array(out)


def holdout_errors(data, name, params):
    """Energy RMSE per atom (eV/atom) and force RMSE (eV/A) on configurations not used in the fit."""
    de, df = [], []
    for cfg in data:
        e, f = cluster_energy_forces(cfg["positions"], name, params)
        de.append((e - cfg["energy"]) / len(cfg["positions"]))
        df.append((f - cfg["forces"]).ravel())
    return float(np.sqrt(np.mean(np.square(de)))), float(np.sqrt(np.mean(np.concatenate(df) ** 2)))
