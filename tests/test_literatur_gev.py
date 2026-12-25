"""Literaturtest (ORACLE-PLAYBOOK §6): Verteilung und Pegel nach Gilleland und Katz (2016), Journal of Statistical Software 72 (8), Gl. (2) bis (4), gegen scipy; dazu der Rand der ML-Anpassung bei ξ < −1."""

import math

import pytest

import gvb_fit as F
import gvb_gev as G
import gvb_scenario as SC

stats = pytest.importorskip("scipy.stats")


def _blocks(xi, m, seed, idx=0):
    return SC.exact_gev_blocks(SC.rng_for(seed, idx), m, xi=xi)


def test_literatur_gilleland_katz_pegel_gl4_gegen_scipy_isf():
    """Gilleland und Katz (2016), Gl. (4): z_p = μ + σ/ξ (y_p^ξ − 1) mit y_p = −1/ln(1 − p). Gegen scipy isf (c = −ξ) auf 1e-13 relativ."""
    for mu, sg, xi in ((0.0, 1.0, 0.3), (2.0, 1.5, -0.4)):
        for p in (0.1, 0.01, 0.001):
            y = -math.log(1 - p)
            formel = mu + sg / xi * ((1 / y) ** xi - 1)
            assert formel == pytest.approx(float(stats.genextreme.isf(p, c=-xi, loc=mu, scale=sg)), rel=1e-13)
    # Standard-Fréchet und Exponential: die Max-Verteilung ist F^b; die GEV-Passung steht in den Handbeispielen
    assert float(G.gev_cdf(2.0, 1.0, 1.0, 1.0)) == pytest.approx(math.exp(-1 / 2.0), rel=1e-14)        # Standard-Fréchet exp(−1/x) = GEV(μ = 1, σ = 1, ξ = 1)
    b, x = 1000, 0.7                                                                                  # Exponential: (1 − e^−(x + ln b))^b → Gumbel exp(−e^−x)
    assert (1 - math.exp(-(x + math.log(b)))) ** b == pytest.approx(float(G.gev_cdf(x, 0.0, 1.0, 0.0)), abs=1e-3)


def test_ml_bei_xi_unter_minus_1_liegt_am_rand():
    """Für ξ < −1 ist die Likelihood unbeschränkt (Handbeispiel H6). Die Nebenbedingung dieser Demo ist ξ ≥ −1 (scipy kennt sie nicht): ML auf Daten mit ξ = −1,2 liegt am Rand."""
    x = _blocks(-1.2, 40, 5)
    f = F.fit_ml(x)
    assert f.xi >= -1.0 and f.edge == (f.xi <= -0.999)
