"""
Tests for simulation module.
"""

import pytest
import numpy as np
from src.simulate import (
    generate_brownian_increments, simulate_state_problem1,
    simulate_state_problem2, estimate_conditional_mean,
)
from src.coefficients import (
    ScenarioConfig, generate_common_noise_factor, generate_coefficients,
    compute_derived_coefficients,
)

SMALL_CFG = ScenarioConfig(
    T=1.0, n=1, d=1, N=10, n_outer=20, n_inner=10, seed=7,
    delta_R=0.5, eps_Q=0.1, kappa=1.0, sigma0=0.3, H_scale=0.3, F_scale=0.2,
    D_scale=0.5, D0_scale=0.3,
)


@pytest.fixture
def small_cfg():
    return SMALL_CFG


@pytest.fixture
def brownian_increments(small_cfg):
    return generate_brownian_increments(small_cfg)


@pytest.fixture
def full_setup(small_cfg, brownian_increments):
    dW0, dW = brownian_increments
    dt = small_cfg.T / small_cfg.N
    t_grid = np.linspace(0.0, small_cfg.T, small_cfg.N + 1)
    X0_path = generate_common_noise_factor(0.0, small_cfg.kappa, small_cfg.sigma0, dW0, dt)
    coeffs = generate_coefficients(small_cfg, X0_path, t_grid)
    return dW0, dW, coeffs, dt


class TestBrownianIncrements:
    def test_dw0_shape(self, small_cfg, brownian_increments):
        """dW0 has shape (n_outer, N)."""
        dW0, _ = brownian_increments
        assert dW0.shape == (small_cfg.n_outer, small_cfg.N)

    def test_dw_shape(self, small_cfg, brownian_increments):
        """dW has shape (n_outer, n_inner, N)."""
        _, dW = brownian_increments
        assert dW.shape == (small_cfg.n_outer, small_cfg.n_inner, small_cfg.N)

    def test_brownian_statistics(self):
        """dW0 and dW have mean ~ 0 and variance ~ dt."""
        large_cfg = ScenarioConfig(
            T=1.0, n=1, d=1, N=10, n_outer=2000, n_inner=10, seed=99,
            delta_R=0.5, eps_Q=0.1, kappa=1.0, sigma0=0.3, H_scale=0.3,
            F_scale=0.2, D_scale=0.5, D0_scale=0.3,
        )
        dW0, dW = generate_brownian_increments(large_cfg)
        dt = large_cfg.T / large_cfg.N
        assert abs(float(np.mean(dW0))) < 0.05
        assert abs(float(np.mean(dW))) < 0.05
        assert abs(float(np.var(dW0)) - dt) < 0.03 * dt + 1e-4
        assert abs(float(np.var(dW)) - dt) < 0.03 * dt + 1e-4

    def test_brownian_reproducible(self, small_cfg):
        """Same cfg seed produces identical increments."""
        dW0_a, dW_a = generate_brownian_increments(small_cfg)
        dW0_b, dW_b = generate_brownian_increments(small_cfg)
        np.testing.assert_array_equal(dW0_a, dW0_b)
        np.testing.assert_array_equal(dW_a, dW_b)


class TestProblem1State:
    def test_problem1_state_shape(self, small_cfg, full_setup):
        """simulate_state_problem1 returns shape (n_outer, N+1)."""
        dW0, dW, coeffs, dt = full_setup
        y0 = np.zeros(small_cfg.n_outer)
        v = np.zeros((small_cfg.n_outer, small_cfg.N))
        A = coeffs["A"]; F = coeffs["F"]; B = coeffs["B"]
        b = coeffs["b"]; D0 = coeffs["D0"]
        y = simulate_state_problem1(y0, v, A + F, B, b, D0, dW0, dt)
        assert np.asarray(y).shape == (small_cfg.n_outer, small_cfg.N + 1)

    def test_problem1_initial_condition(self, small_cfg, full_setup):
        """Problem 1 state starts at y0."""
        dW0, dW, coeffs, dt = full_setup
        y0 = np.zeros(small_cfg.n_outer)
        v = np.zeros((small_cfg.n_outer, small_cfg.N))
        A = coeffs["A"]; F = coeffs["F"]; B = coeffs["B"]
        b = coeffs["b"]; D0 = coeffs["D0"]
        y = simulate_state_problem1(y0, v, A + F, B, b, D0, dW0, dt)
        np.testing.assert_allclose(np.asarray(y)[:, 0], y0, atol=1e-12)

    def test_problem1_zero_control_nonzero(self, small_cfg, full_setup):
        """With common noise (D0 > 0), state is non-trivial even with v=0."""
        dW0, dW, coeffs, dt = full_setup
        y0 = np.zeros(small_cfg.n_outer)
        v = np.zeros((small_cfg.n_outer, small_cfg.N))
        A = coeffs["A"]; F = coeffs["F"]; B = coeffs["B"]
        b = coeffs["b"]; D0 = coeffs["D0"]
        y = simulate_state_problem1(y0, v, A + F, B, b, D0, dW0, dt)
        assert np.any(np.abs(np.asarray(y)[:, 1:]) > 1e-12)


class TestProblem2State:
    def test_problem2_state_shape(self, small_cfg, full_setup):
        """simulate_state_problem2 returns shape (n_outer, n_inner, N+1)."""
        dW0, dW, coeffs, dt = full_setup
        z0 = np.zeros((small_cfg.n_outer, small_cfg.n_inner))
        alpha = np.zeros((small_cfg.n_outer, small_cfg.n_inner, small_cfg.N))
        A = coeffs["A"]; B = coeffs["B"]; D = coeffs["D"]
        z = simulate_state_problem2(z0, alpha, A, B, D, dW, dt)
        assert np.asarray(z).shape == (small_cfg.n_outer, small_cfg.n_inner, small_cfg.N + 1)

    def test_problem2_initial_condition(self, small_cfg, full_setup):
        """Problem 2 state starts at z0."""
        dW0, dW, coeffs, dt = full_setup
        z0 = np.zeros((small_cfg.n_outer, small_cfg.n_inner))
        alpha = np.zeros((small_cfg.n_outer, small_cfg.n_inner, small_cfg.N))
        A = coeffs["A"]; B = coeffs["B"]; D = coeffs["D"]
        z = simulate_state_problem2(z0, alpha, A, B, D, dW, dt)
        np.testing.assert_allclose(np.asarray(z)[:, :, 0], z0, atol=1e-12)

    def test_problem2_zero_control_nonzero(self, small_cfg, full_setup):
        """With idiosyncratic noise (D > 0), z is non-trivial even with alpha=0."""
        dW0, dW, coeffs, dt = full_setup
        z0 = np.zeros((small_cfg.n_outer, small_cfg.n_inner))
        alpha = np.zeros((small_cfg.n_outer, small_cfg.n_inner, small_cfg.N))
        A = coeffs["A"]; B = coeffs["B"]; D = coeffs["D"]
        z = simulate_state_problem2(z0, alpha, A, B, D, dW, dt)
        assert np.any(np.abs(np.asarray(z)[:, :, 1:]) > 1e-12)


class TestConditionalMean:
    def test_conditional_mean_reduces_axis(self, small_cfg, full_setup):
        """estimate_conditional_mean returns shape (n_outer, N+1) from (n_outer, n_inner, N+1)."""
        dW0, dW, coeffs, dt = full_setup
        z0 = np.zeros((small_cfg.n_outer, small_cfg.n_inner))
        alpha = np.zeros((small_cfg.n_outer, small_cfg.n_inner, small_cfg.N))
        A = coeffs["A"]; B = coeffs["B"]; D = coeffs["D"]
        z = simulate_state_problem2(z0, alpha, A, B, D, dW, dt)
        cm = estimate_conditional_mean(z)
        assert np.asarray(cm).shape == (small_cfg.n_outer, small_cfg.N + 1)

    def test_conditional_mean_agrees_with_numpy(self, small_cfg, full_setup):
        """estimate_conditional_mean matches np.mean(z, axis=1)."""
        dW0, dW, coeffs, dt = full_setup
        z0 = np.zeros((small_cfg.n_outer, small_cfg.n_inner))
        alpha = np.zeros((small_cfg.n_outer, small_cfg.n_inner, small_cfg.N))
        A = coeffs["A"]; B = coeffs["B"]; D = coeffs["D"]
        z = simulate_state_problem2(z0, alpha, A, B, D, dW, dt)
        cm = estimate_conditional_mean(z)
        np.testing.assert_allclose(np.asarray(cm), np.asarray(z).mean(axis=1), atol=1e-12)


class TestDeterministicStateNoNoise:
    def test_deterministic_state_no_noise(self):
        """
        With D=D0=0 (zero diffusion coefficients) and zero control:
        - Problem 2 state z stays at 0 (no noise, no control, z0=0).
        - Problem 1 state y is driven by the non-zero affine term b = 0.05*sin(2*pi*t),
          so it is NOT zero; the test only checks z.
        """
        cfg = ScenarioConfig(
            T=1.0, n=1, d=1, N=10, n_outer=5, n_inner=5, seed=0,
            delta_R=0.5, eps_Q=0.1, kappa=0.0, sigma0=0.0, H_scale=0.0,
            F_scale=0.0, D_scale=0.0, D0_scale=0.0,
        )
        dt = cfg.T / cfg.N
        t_grid = np.linspace(0.0, cfg.T, cfg.N + 1)
        dW0 = np.zeros((cfg.n_outer, cfg.N))
        dW = np.zeros((cfg.n_outer, cfg.n_inner, cfg.N))
        X0_path = generate_common_noise_factor(0.0, cfg.kappa, cfg.sigma0, dW0, dt)
        coeffs = generate_coefficients(cfg, X0_path, t_grid)
        z0 = np.zeros((cfg.n_outer, cfg.n_inner))
        alpha = np.zeros((cfg.n_outer, cfg.n_inner, cfg.N))
        A = coeffs["A"]; B = coeffs["B"]; D = coeffs["D"]
        # Problem 2: dz = (A*z + B*alpha)*dt + D*dW; with z0=0, alpha=0, D=0 => z=0
        z = simulate_state_problem2(z0, alpha, A, B, D, dW, dt)
        np.testing.assert_allclose(np.asarray(z), 0.0, atol=1e-10,
                                   err_msg="z should be 0 with D=0, alpha=0, z0=0")
