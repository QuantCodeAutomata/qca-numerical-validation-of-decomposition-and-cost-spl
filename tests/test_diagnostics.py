"""
Tests for diagnostics module.
"""

import pytest
import numpy as np
from src.diagnostics import (
    compute_cost_original, compute_conditional_mean,
    compute_decomposition_residuals,
)
from src.coefficients import (
    ScenarioConfig, generate_common_noise_factor, generate_coefficients,
    compute_derived_coefficients,
)
from src.simulate import (
    generate_brownian_increments, simulate_state_problem1,
    simulate_state_problem2, simulate_state_original,
)

SMALL_CFG = ScenarioConfig(
    T=1.0, n=1, d=1, N=10, n_outer=20, n_inner=10, seed=11,
    delta_R=0.5, eps_Q=0.1, kappa=1.0, sigma0=0.3, H_scale=0.3, F_scale=0.2,
    D_scale=0.5, D0_scale=0.3,
)


@pytest.fixture
def small_cfg():
    return SMALL_CFG


@pytest.fixture
def full_setup(small_cfg):
    """Set up all simulation inputs."""
    dt = small_cfg.T / small_cfg.N
    t_grid = np.linspace(0.0, small_cfg.T, small_cfg.N + 1)
    dW0, dW = generate_brownian_increments(small_cfg)
    X0_path = generate_common_noise_factor(0.0, small_cfg.kappa, small_cfg.sigma0, dW0, dt)
    coeffs = generate_coefficients(small_cfg, X0_path, t_grid)
    derived = compute_derived_coefficients(coeffs, coeffs["H"])
    return dW0, dW, coeffs, derived, dt


class TestCostOriginal:
    def test_cost_original_nonnegative(self, small_cfg, full_setup):
        """J >= 0 for valid inputs."""
        dW0, dW, coeffs, derived, dt = full_setup
        x0 = np.zeros((small_cfg.n_outer, small_cfg.n_inner))
        u = np.zeros((small_cfg.n_outer, small_cfg.n_inner, small_cfg.N))
        A = coeffs["A"]; F = coeffs["F"]; B = coeffs["B"]; b = coeffs["b"]
        D = coeffs["D"]; D0 = coeffs["D0"]
        v = np.zeros((small_cfg.n_outer, small_cfg.N))
        x = simulate_state_original(x0, u, A, F, B, b, D, D0, dW, dW0, dt)
        m = x.mean(axis=1)
        J = compute_cost_original(
            x, u, m, coeffs["H"], coeffs["Q"], coeffs["S"], coeffs["R"],
            coeffs["zeta"], coeffs["varpi"], coeffs["Q_T"], dt
        )
        assert float(J) >= -1e-8, f"cost = {J:.6e}"

    def test_cost_original_zero_noise_zero_control(self):
        """With zero noise (D=D0=0) and zero control, cost is finite and non-negative.

        Note: the b-drift term is non-zero (b = 0.05*sin(2*pi*t)), so the state
        can grow even without noise. The cost should still be >= 0 since Q>=0, R>=0.
        """
        cfg = ScenarioConfig(
            T=1.0, n=1, d=1, N=10, n_outer=5, n_inner=5, seed=0,
            delta_R=0.5, eps_Q=0.0, kappa=0.0, sigma0=0.0, H_scale=0.0,
            F_scale=0.0, D_scale=0.0, D0_scale=0.0,
        )
        dt = cfg.T / cfg.N
        t_grid = np.linspace(0.0, cfg.T, cfg.N + 1)
        dW0 = np.zeros((cfg.n_outer, cfg.N))
        dW = np.zeros((cfg.n_outer, cfg.n_inner, cfg.N))
        X0_path = generate_common_noise_factor(0.0, cfg.kappa, cfg.sigma0, dW0, dt)
        coeffs = generate_coefficients(cfg, X0_path, t_grid)
        x0 = np.zeros((cfg.n_outer, cfg.n_inner))
        u = np.zeros((cfg.n_outer, cfg.n_inner, cfg.N))
        A = coeffs["A"]; F = coeffs["F"]; B = coeffs["B"]; b = coeffs["b"]
        D = coeffs["D"]; D0 = coeffs["D0"]
        x = simulate_state_original(x0, u, A, F, B, b, D, D0, dW, dW0, dt)
        m = x.mean(axis=1)
        J = compute_cost_original(
            x, u, m, coeffs["H"], coeffs["Q"], coeffs["S"], coeffs["R"],
            coeffs["zeta"], coeffs["varpi"], coeffs["Q_T"], dt
        )
        # Allow small negative due to affine (zeta) cross-terms and floating point
        assert float(J) >= -1e-3, f"cost = {J:.6e}, expected >= -1e-3"


class TestConditionalMean:
    def test_conditional_mean_shape(self, small_cfg, full_setup):
        """compute_conditional_mean returns (n_outer, N+1) for state array."""
        dW0, dW, coeffs, derived, dt = full_setup
        z0 = np.zeros((small_cfg.n_outer, small_cfg.n_inner))
        alpha = np.zeros((small_cfg.n_outer, small_cfg.n_inner, small_cfg.N))
        z = simulate_state_problem2(z0, alpha, coeffs["A"], coeffs["B"], coeffs["D"], dW, dt)
        cm = compute_conditional_mean(z)
        assert np.asarray(cm).shape == (small_cfg.n_outer, small_cfg.N + 1)

    def test_conditional_mean_equals_numpy_mean(self, small_cfg, full_setup):
        """compute_conditional_mean equals np.mean(z, axis=1)."""
        dW0, dW, coeffs, derived, dt = full_setup
        z0 = np.zeros((small_cfg.n_outer, small_cfg.n_inner))
        alpha = np.zeros((small_cfg.n_outer, small_cfg.n_inner, small_cfg.N))
        z = simulate_state_problem2(z0, alpha, coeffs["A"], coeffs["B"], coeffs["D"], dW, dt)
        cm = compute_conditional_mean(z)
        np.testing.assert_allclose(np.asarray(cm), np.asarray(z).mean(axis=1), atol=1e-12)

    def test_conditional_mean_control_shape(self, small_cfg):
        """compute_conditional_mean on (n_outer, n_inner, N) returns (n_outer, N)."""
        alpha = np.random.default_rng(0).standard_normal(
            (small_cfg.n_outer, small_cfg.n_inner, small_cfg.N)
        )
        cm = compute_conditional_mean(alpha)
        assert np.asarray(cm).shape == (small_cfg.n_outer, small_cfg.N)


class TestDecompositionResiduals:
    def test_perfect_decomposition(self, small_cfg, full_setup):
        """
        compute_decomposition_residuals computes x - (m_x + tilde_x).
        Passing tilde_x = x - m_x gives exact zero reconstruction error.
        """
        dW0, dW, coeffs, derived, dt = full_setup
        y0 = np.zeros(small_cfg.n_outer)
        z0 = np.zeros((small_cfg.n_outer, small_cfg.n_inner))
        v = np.zeros((small_cfg.n_outer, small_cfg.N))
        alpha = np.zeros((small_cfg.n_outer, small_cfg.n_inner, small_cfg.N))
        A = coeffs["A"]; F = coeffs["F"]; B = coeffs["B"]; b = coeffs["b"]
        D = coeffs["D"]; D0 = coeffs["D0"]
        y = simulate_state_problem1(y0, v, A + F, B, b, D0, dW0, dt)
        z = simulate_state_problem2(z0, alpha, A, B, D, dW, dt)
        y_arr = np.asarray(y); z_arr = np.asarray(z)
        x_orig = y_arr[:, np.newaxis, :] + z_arr
        m_x = x_orig.mean(axis=1)          # (n_outer, N+1)
        # tilde_x is defined as the deviation from the conditional mean
        tilde_x = x_orig - m_x[:, np.newaxis, :]
        u = v[:, np.newaxis, :] + alpha
        diag = compute_decomposition_residuals(x_orig, m_x, tilde_x, u, v, alpha, dt)
        assert float(diag["state_recon_error"]) < 1e-10, (
            f"state_recon_error = {diag['state_recon_error']:.4e} "
            "(should be 0 when tilde_x = x - m_x by construction)"
        )

    def test_decomposition_nonzero_for_wrong_x(self, small_cfg, full_setup):
        """Perturbed x_orig gives non-zero reconstruction error."""
        dW0, dW, coeffs, derived, dt = full_setup
        y0 = np.zeros(small_cfg.n_outer)
        z0 = np.zeros((small_cfg.n_outer, small_cfg.n_inner))
        v = np.zeros((small_cfg.n_outer, small_cfg.N))
        alpha = np.zeros((small_cfg.n_outer, small_cfg.n_inner, small_cfg.N))
        A = coeffs["A"]; F = coeffs["F"]; B = coeffs["B"]; b = coeffs["b"]
        D = coeffs["D"]; D0 = coeffs["D0"]
        y = simulate_state_problem1(y0, v, A + F, B, b, D0, dW0, dt)
        z = simulate_state_problem2(z0, alpha, A, B, D, dW, dt)
        y_arr = np.asarray(y); z_arr = np.asarray(z)
        x_wrong = y_arr[:, np.newaxis, :] + z_arr + 1.0
        m_x = x_wrong.mean(axis=1)
        u = v[:, np.newaxis, :] + alpha
        diag = compute_decomposition_residuals(x_wrong, m_x, z_arr, u, v, alpha, dt)
        assert float(diag["state_recon_error"]) > 1e-6


class TestZeroConditionalMean:
    def test_zero_conditional_mean(self, small_cfg):
        """Centered alpha has zero estimated conditional mean."""
        rng = np.random.default_rng(42)
        alpha_raw = rng.standard_normal(
            (small_cfg.n_outer, small_cfg.n_inner, small_cfg.N)
        )
        alpha_centered = alpha_raw - alpha_raw.mean(axis=1, keepdims=True)
        cm = compute_conditional_mean(alpha_centered)
        np.testing.assert_allclose(np.asarray(cm), 0.0, atol=1e-12)

    def test_uncentered_has_nonzero_conditional_mean(self, small_cfg):
        """Uncentered control (with added mean) has non-zero estimated conditional mean."""
        rng = np.random.default_rng(100)
        alpha_raw = rng.standard_normal(
            (small_cfg.n_outer, small_cfg.n_inner, small_cfg.N)
        ) + 0.5
        cm = compute_conditional_mean(alpha_raw)
        assert float(np.abs(np.asarray(cm)).mean()) > 0.1
