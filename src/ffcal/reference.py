"""Synthetic reference data standing in for first-principles energies and forces."""
from __future__ import annotations

import numpy as np

from .potentials import cluster_energy_forces

TRUE_MORSE = (0.35, 1.45, 2.95)  # D (eV), a (1/A), r0 (A)


def _random_cluster(n_atoms, rng, box=6.0, min_dist=2.3):
    pos = []
    while len(pos) < n_atoms:
        p = rng.uniform(0, box, 3)
        if all(np.linalg.norm(p - q) > min_dist for q in pos):
            pos.append(p)
    return np.array(pos)


def synthetic_reference(n_configs=60, sizes=(3, 4, 5, 6), energy_noise=0.002, force_noise=0.02, seed=0,
                        true_params=TRUE_MORSE):
    """Random clusters labelled by a known Morse potential plus Gaussian noise.

    The noise levels mimic the numerical precision of converged DFT (meV per atom, ~0.02 eV/A forces).
    Returns a list of dicts with positions, energy and forces.
    """
    rng = np.random.default_rng(seed)
    data = []
    for k in range(n_configs):
        pos = _random_cluster(sizes[k % len(sizes)], rng)
        e, f = cluster_energy_forces(pos, "morse", true_params)
        data.append({"positions": pos,
                     "energy": e + rng.normal(0, energy_noise * len(pos)),
                     "forces": f + rng.normal(0, force_noise, f.shape)})
    return data
