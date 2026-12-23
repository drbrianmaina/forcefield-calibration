"""Produce docs/calibration_demo.png: fitted pair curves and held-out force parity (synthetic reference)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ffcal import POTENTIALS, cluster_energy_forces, fit_potential, holdout_errors, synthetic_reference
from ffcal.reference import TRUE_MORSE

data = synthetic_reference(n_configs=80, seed=1)
train, test = data[:60], data[60:]
fits = {n: fit_potential(train, n) for n in ("morse", "lj")}
r = np.linspace(2.4, 6.0, 300)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
ax1.plot(r, POTENTIALS["morse"][0](r, *TRUE_MORSE)[0], "k-", lw=2.5, alpha=0.3, label="reference (true) pair curve")
for n, c in (("morse", "#2f5fb3"), ("lj", "#d1772e")):
    label = f"{n} fit, χ²ν = {fits[n]['reduced_chi2']:.1f}"
    ax1.plot(r, POTENTIALS[n][0](r, *fits[n]["params"])[0], color=c, label=label)
ax1.set(ylim=(-0.45, 0.4), xlabel="r (Å)", ylabel="pair energy (eV)", title="Calibrated pair potentials")
ax1.legend(fontsize=8)
for n, c in (("morse", "#2f5fb3"), ("lj", "#d1772e")):
    ref = np.concatenate([cfg["forces"].ravel() for cfg in test])
    pred = np.concatenate([cluster_energy_forces(cfg["positions"], n, fits[n]["params"])[1].ravel() for cfg in test])
    e_rmse, f_rmse = holdout_errors(test, n, fits[n]["params"])
    ax2.scatter(ref, pred, s=8, alpha=0.6, color=c, label=f"{n}: force RMSE {f_rmse:.3f} eV/Å")
lim = [-1.2, 1.2]
ax2.plot(lim, lim, "k-", lw=0.8)
ax2.set(xlim=lim, ylim=lim, xlabel="reference force (eV/Å)", ylabel="model force (eV/Å)")
ax2.set_title("Held-out configurations")
ax2.legend(fontsize=8)
fig.suptitle("Synthetic reference data", fontsize=9, color="#5b6474")
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "docs" / "calibration_demo.png"
fig.savefig(out, dpi=130)
print("saved", out)
