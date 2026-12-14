"""Numerical checks used by the slice-cap proposition (D117)."""
import numpy as np
from scipy.stats import binom

from src.privacy.patient_accounting import pld_epsilon, shift_distribution


def test_capped_shift_is_min_of_binomial():
    k, m, q = 13, 2, 0.1
    j, p = shift_distribution(k, m, q)
    rng = np.random.default_rng(0)
    s = np.minimum(rng.binomial(k, q, 400_000), m)
    emp = np.bincount(s, minlength=m + 1) / len(s)
    assert np.allclose(emp, p, atol=3e-3)
    assert np.isclose(p[-1], binom.sf(m - 1, k, q))


def test_cap_at_or_above_k_equals_uncapped_record_level():
    for k in (1, 5, 13):
        assert np.isclose(pld_epsilon(5.0, k, m=k, steps=200), pld_epsilon(5.0, k, m=None, steps=200))
        assert np.isclose(pld_epsilon(5.0, k, m=k + 3, steps=200), pld_epsilon(5.0, k, m=None, steps=200))


def test_epsilon_nondecreasing_in_k_and_m():
    sig, steps = 11.733, 1000
    e_k = [pld_epsilon(sig, k, m=2, steps=steps) for k in (1, 2, 4, 8, 16, 32)]
    assert all(b >= a - 1e-6 for a, b in zip(e_k, e_k[1:]))
    e_m = [pld_epsilon(sig, 32, m=m, steps=steps) for m in (1, 2, 4, 8)]
    assert all(b >= a - 1e-6 for a, b in zip(e_m, e_m[1:]))


def test_m1_equals_bernoulli_mixture():
    k, q = 13, 0.1
    j, p = shift_distribution(k, 1, q)
    assert np.isclose(p[1], 1 - (1 - q) ** k)
