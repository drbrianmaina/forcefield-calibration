import numpy as np
import pytest

from ffcal import bootstrap, cluster_energy_forces, fit_potential, holdout_errors, synthetic_reference
from ffcal.reference import TRUE_MORSE


@pytest.fixture(scope="module")
def split():
    data = synthetic_reference(n_configs=80, seed=1)
    return data[:60], data[60:]


@pytest.mark.parametrize("name,params", [("morse", TRUE_MORSE), ("lj", (0.3, 2.7))])
def test_forces_are_minus_energy_gradient(name, params):
    pos = np.array([[0, 0, 0], [2.8, 0.3, 0], [1.2, 2.5, 0.4], [0.5, 1.0, 2.6]])
    _, f = cluster_energy_forces(pos, name, params)
    h = 1e-6
    for a in range(len(pos)):
        for k in range(3):
            p, m = pos.copy(), pos.copy()
            p[a, k] += h
            m[a, k] -= h
            num = -(cluster_energy_forces(p, name, params)[0] - cluster_energy_forces(m, name, params)[0]) / (2 * h)
            assert f[a, k] == pytest.approx(num, abs=1e-6)


def test_forces_sum_to_zero():
    _, f = cluster_energy_forces(np.random.default_rng(0).uniform(0, 5, (6, 3)), "morse", TRUE_MORSE)
    assert np.allclose(f.sum(axis=0), 0, atol=1e-10)


def test_morse_fit_recovers_true_parameters(split):
    train, _ = split
    fit = fit_potential(train, "morse")
    z = (fit["params"] - np.array(TRUE_MORSE)) / fit["errors"]
    assert np.all(np.abs(z) < 4), z
    assert fit["reduced_chi2"] == pytest.approx(1.0, abs=0.25)


def test_bootstrap_interval_covers_truth(split):
    train, _ = split
    samples = bootstrap(train, "morse", n_resamples=30, seed=2)
    lo, hi = np.percentile(samples, [2.5, 97.5], axis=0)
    assert np.all((lo <= TRUE_MORSE) & (np.array(TRUE_MORSE) <= hi))


def test_wrong_functional_form_is_exposed_on_holdout(split):
    train, test = split
    morse = fit_potential(train, "morse")
    lj = fit_potential(train, "lj")
    e_m, f_m = holdout_errors(test, "morse", morse["params"])
    e_l, f_l = holdout_errors(test, "lj", lj["params"])
    assert f_m < 0.03                    # close to the 0.02 eV/A reference noise
    assert f_l > 2 * f_m and e_l > e_m   # misspecified model is clearly worse
    assert lj["reduced_chi2"] > 5
