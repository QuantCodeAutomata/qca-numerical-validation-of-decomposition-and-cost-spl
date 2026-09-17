"""
Tests for Riccati equation solvers.
"""

import pytest
import numpy as np
from src.riccati_solver import solve_deviation_riccati, solve_mean_riccati, solve_affine_bsde
from src.coefficients import (
    ScenarioConfig, generate_common_noise_factor, generate_coefficients,
    compute_derived_coefficients,
)

SMALL_CFG = ScenarioConfig(
    T=1.0, n=1, d=1, N=10, n_outer=20, n_inner=10, seed=3,
    delta_R=0.5, eps_Q=0.1, kappa=1.0, sigma0=0.3, H_scale=0.3, F_scale=0.2,
    D_scale=0.5, D0_scale=0.3,
)


@pytest.fixture
def small_cfg():
    return SMALL_CFG


@pytest.fixture
def coefficients(small_cfg):
    """Generate coefficients for the small config."""
    dt = small_cfg.T / small_cfg.N
    t_grid = np.linspace(0.0, small_cfg.T, small_cfg.N + 1)
    rng = np.random.default_rng(small_cfg.seed)
    dW0 = rng.standard_normal((small_cfg.n_outer, small_cfg.N)) * np.sqrt(dt)
    X0_path = generate_common_noise_factor(0.0, small_cfg.kappa, small_cfg.sigma0, dW0, dt)
    coeffs = generate_coefficients(small_cfg, X0_path, t_grid)
    derived = compute_derived_coefficients(coeffs, coeffs["H"])
    return coeffs, derived, dW0, dt


class TestDeviationRiccati:
    def test_riccati_terminal_condition(self, small_cfg, coefficients):
        """Pi[:, N] must equal Q_T (terminal boundary condition)."""
        coeffs, derived, _, dt = coefficients
        Pi = solve_deviation_riccati(
            coeffs["A"], coeffs["B"], coeffs["Q"], coeffs["S"], coeffs["R"], coeffs["Q_T"], dt
        )
        np.testing.assert_allclose(Pi[:, -1], coeffs["Q_T"], atol=1e-10,
                                   err_msg="Pi terminal != Q_T")

    def test_riccati_nonnegative(self, small_cfg, coefficients):
        """Pi_t >= 0 for all t."""
        coeffs, derived, _, dt = coefficients
        Pi = solve_deviation_riccati(
            coeffs["A"], coeffs["B"], coeffs["Q"], coeffs["S"], coeffs["R"], coeffs["Q_T"], dt
        )
        assert np.all(Pi >= -1e-10), f"Riccati has negative values: min={Pi.min():.4e}"

    def test_riccati_shape(self, small_cfg, coefficients):
        """Pi has shape (n_outer, N+1)."""
        coeffs, derived, _, dt = coefficients
        Pi = solve_deviation_riccati(
            coeffs["A"], coeffs["B"], coeffs["Q"], coeffs["S"], coeffs["R"], coeffs["Q_T"], dt
        )
        assert Pi.shape == (small_cfg.n_outer, small_cfg.N + 1)

    def test_riccati_decreasing_time(self, small_cfg, coefficients):
        """Pi_0 >= Pi_T (solution is higher at t=0 than terminal for typical params)."""
        coeffs, derived, _, dt = coefficients
        Pi = solve_deviation_riccati(
            coeffs["A"], coeffs["B"], coeffs["Q"], coeffs["S"], coeffs["R"], coeffs["Q_T"], dt
        )
        Pi_0_mean = float(Pi[:, 0].mean())
        Pi_T_mean = float(Pi[:, -1].mean())
        assert Pi_0_mean >= Pi_T_mean - 1e-8, (
            f"Expected Pi_0 >= Pi_T, got Pi_0={Pi_0_mean:.4f}, Pi_T={Pi_T_mean:.4f}"
        )

    def test_riccati_reproducible(self, small_cfg, coefficients):
        """Riccati solver is deterministic."""
        coeffs, derived, _, dt = coefficients
        Pi1 = solve_deviation_riccati(
            coeffs["A"], coeffs["B"], coeffs["Q"], coeffs["S"], coeffs["R"], coeffs["Q_T"], dt
        )
        Pi2 = solve_deviation_riccati(
            coeffs["A"], coeffs["B"], coeffs["Q"], coeffs["S"], coeffs["R"], coeffs["Q_T"], dt
        )
        np.testing.assert_array_equal(Pi1, Pi2)


class TestMeanRiccati:
    def test_mean_riccati_terminal(self, small_cfg, coefficients):
        """L[:, N] must equal bar_Q_T."""
        coeffs, derived, _, dt = coefficients
        L = solve_mean_riccati(
            coeffs["A"], coeffs["F"], coeffs["B"],
            derived["bar_Q"], derived["bar_S"], coeffs["R"], derived["bar_Q_T"], dt
        )
        np.testing.assert_allclose(L[:, -1], derived["bar_Q_T"], atol=1e-10,
                                   err_msg="L terminal != bar_Q_T")

    def test_mean_riccati_shape(self, small_cfg, coefficients):
        """L has shape (n_outer, N+1)."""
        coeffs, derived, _, dt = coefficients
        L = solve_mean_riccati(
            coeffs["A"], coeffs["F"], coeffs["B"],
            derived["bar_Q"], derived["bar_S"], coeffs["R"], derived["bar_Q_T"], dt
        )
        assert L.shape == (small_cfg.n_outer, small_cfg.N + 1)

    def test_mean_riccati_nonnegative(self, small_cfg, coefficients):
        """L_t >= 0 for all t."""
        coeffs, derived, _, dt = coefficients
        L = solve_mean_riccati(
            coeffs["A"], coeffs["F"], coeffs["B"],
            derived["bar_Q"], derived["bar_S"], coeffs["R"], derived["bar_Q_T"], dt
        )
        assert np.all(L >= -1e-10)


class TestAffineBSDE:
    def test_affine_bsde_terminal(self, small_cfg, coefficients):
        """ell[:, N] = 0 (terminal condition)."""
        coeffs, derived, dW0, dt = coefficients
        L = solve_mean_riccati(
            coeffs["A"], coeffs["F"], coeffs["B"],
            derived["bar_Q"], derived["bar_S"], coeffs["R"], derived["bar_Q_T"], dt
        )
        ell = solve_affine_bsde(
            coeffs["A"], coeffs["F"], coeffs["B"], L,
            derived["bar_S"], coeffs["varpi"], derived["bar_zeta"], coeffs["b"],
            coeffs["R"], dt
        )
        np.testing.assert_allclose(ell[:, -1], 0.0, atol=1e-10,
                                   err_msg="ell terminal != 0")

    def test_affine_bsde_shape(self, small_cfg, coefficients):
        """ell has shape (n_outer, N+1)."""
        coeffs, derived, dW0, dt = coefficients
        L = solve_mean_riccati(
            coeffs["A"], coeffs["F"], coeffs["B"],
            derived["bar_Q"], derived["bar_S"], coeffs["R"], derived["bar_Q_T"], dt
        )
        ell = solve_affine_bsde(
            coeffs["A"], coeffs["F"], coeffs["B"], L,
            derived["bar_S"], coeffs["varpi"], derived["bar_zeta"], coeffs["b"],
            coeffs["R"], dt
        )
        assert ell.shape == (small_cfg.n_outer, small_cfg.N + 1)

    def test_affine_bsde_reproducible(self, small_cfg, coefficients):
        """Affine BSDE is deterministic."""
        coeffs, derived, dW0, dt = coefficients
        L = solve_mean_riccati(
            coeffs["A"], coeffs["F"], coeffs["B"],
            derived["bar_Q"], derived["bar_S"], coeffs["R"], derived["bar_Q_T"], dt
        )
        ell1 = solve_affine_bsde(
            coeffs["A"], coeffs["F"], coeffs["B"], L,
            derived["bar_S"], coeffs["varpi"], derived["bar_zeta"], coeffs["b"],
            coeffs["R"], dt
        )
        ell2 = solve_affine_bsde(
            coeffs["A"], coeffs["F"], coeffs["B"], L,
            derived["bar_S"], coeffs["varpi"], derived["bar_zeta"], coeffs["b"],
            coeffs["R"], dt
        )
        np.testing.assert_array_equal(ell1, ell2)
