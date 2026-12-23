"""Pair potentials and cluster energies and forces."""
from __future__ import annotations

import numpy as np


def morse(r, d, a, r0):
    """Morse pair energy and its derivative dE/dr. Parameters: well depth d (eV), width a (1/A), r0 (A)."""
    x = np.exp(-a * (r - r0))
    return d * (x**2 - 2 * x), d * (-2 * a * x**2 + 2 * a * x)


def lennard_jones(r, eps, sigma):
    """Lennard-Jones 12-6 pair energy and dE/dr."""
    s6 = (sigma / r) ** 6
    return 4 * eps * (s6**2 - s6), 4 * eps * (-12 * s6**2 + 6 * s6) / r


POTENTIALS = {"morse": (morse, ("D", "a", "r0")), "lj": (lennard_jones, ("eps", "sigma"))}


def cluster_energy_forces(positions, name, params):
    """Total energy (eV) and forces (eV/A) of a cluster for a pair potential."""
    pos = np.asarray(positions, float)
    func = POTENTIALS[name][0]
    i, j = np.triu_indices(len(pos), 1)
    rij = pos[i] - pos[j]
    r = np.linalg.norm(rij, axis=1)
    e, de = func(r, *params)
    f_pair = -(de / r)[:, None] * rij  # force on atom i from j
    forces = np.zeros_like(pos)
    np.add.at(forces, i, f_pair)
    np.add.at(forces, j, -f_pair)
    return float(e.sum()), forces
