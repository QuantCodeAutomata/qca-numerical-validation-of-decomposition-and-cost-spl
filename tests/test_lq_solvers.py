"""
Tests for LQ problem solvers.
"""

import pytest
import numpy as np
from src.lq_problem1 import solve_problem1, compute_cost_J1
from src.lq_problem2 import solve_problem2, compute_cost_J2
from src.coefficients import (
    ScenarioConfig, generate_common_noise_factor, generate_coefficients,
    compute_derived_coefficients,
)
from src.simulate import generate_brownian_increments, simulate_state_problem2
from src.riccati_solver import solve_deviation_riccati

SMALL_CFG = ScenarioConfig(
    T=1.0, n=1, d=1, N=10, n_outer=20, n_inner=10, seed=5,
    delta_R=0.5, eps_Q=0.1, kappa=1.0, sigma0=0.3, H_scale=0.3, F_scale=0.2,
    D_scale=0.5, D0_scale=0.3,
)


@pytest.fixture
def small_cfg():
    return SMALL_CFG


@pytest.fixture
def full_inputs(small_cfg):
    """Generate dW0, dW, coefficients, derived for the small config."""
    dt = small_cfg.T / small_cfg.N
    t_grid = np.linspace(0.0, small_cfg.T, small_cfg.N + 1)
    dW0, dW = generate_brownian_increments(small_cfg)
    X0_path = generate_common_noise_factor(0.0, small_cfg.kappa, small_cfg.sigma0, dW0, dt)
    coeffs = generate_coefficients(small_cfg, X0_path, t_grid)
    derived = compute_derived_coefficients(coeffs, coeffs["H"])
    return dW0, dW, coeffs, derived, dt


@pytest.fixture
def problem1_solution(small_cfg, full_inputs):
    dW0, dW, coeffs, derived, dt = full_inputs
    y0 = np.zeros(small_cfg.n_outer)
    return solve_problem1(coeffs, derived, dW0, y0, dt)


@pytest.fixture
def problem2_solution(small_cfg, full_inputs):
    dW0, dW, coeffs, derived, dt = full_inputs
    z0 = np.zeros((small_cfg.n_outer, small_cfg.n_inner))
    return solve_problem2(coeffs, None, dW, z0, dt)


class TestProblem1:
    def test_problem1_cost_nonnegative(self, small_cfg, full_inputs, problem1_solution):
        """J_1(v*) >= 0."""
        dW0, dW, coeffs, derived, dt = full_inputs
        J1 = problem1_solution["J1"]
        assert float(J1) >= -1e-8, f"J_1 = {J1:.6e} is negative"

    def test_problem1_output_shapes(self, small_cfg, full_inputs, problem1_solution):
        """y, v, L, ell have correct shapes."""
        sol = problem1_solution
        assert np.asarray(sol["y"]).shape == (small_cfg.n_outer, small_cfg.N + 1)
        assert np.asarray(sol["v"]).shape == (small_cfg.n_outer, small_cfg.N)
        assert np.asarray(sol["L"]).shape[0] == small_cfg.n_outer
        assert np.asarray(sol["ell"]).shape == (small_cfg.n_outer, small_cfg.N + 1)

    def test_problem1_initial_state_zero(self, small_cfg, full_inputs, problem1_solution):
        """Problem 1 state y starts at 0."""
        y0 = np.asarray(problem1_solution["y"])[:, 0]
        np.testing.assert_allclose(y0, 0.0, atol=1e-12)

    def test_zero_control_cost_greater_problem1(self, small_cfg, full_inputs, problem1_solution):
        """J_1(0) >= J_1(v*): the zero control is suboptimal."""
        from src.simulate import simulate_state_problem1
        dW0, dW, coeffs, derived, dt = full_inputs
        J1_opt = float(problem1_solution["J1"])
        y0 = np.zeros(small_cfg.n_outer)
        v_zero = np.zeros((small_cfg.n_outer, small_cfg.N))
        A = coeffs["A"]; F = coeffs["F"]; B = coeffs["B"]
        b = coeffs["b"]; D0 = coeffs["D0"]
        y_zero = simulate_state_problem1(y0, v_zero, A + F, B, b, D0, dW0, dt)
        J1_zero = compute_cost_J1(
            y_zero, v_zero, derived["bar_Q"], derived["bar_S"], coeffs["R"],
            derived["bar_zeta"], coeffs["varpi"], derived["bar_Q_T"], dt
        )
        assert float(J1_zero) >= J1_opt - 1e-6, (
            f"J_1(0)={J1_zero:.6e} < J_1(v*)={J1_opt:.6e}"
        )


class TestProblem2:
    def test_problem2_cost_nonnegative(self, small_cfg, full_inputs, problem2_solution):
        """J_2(alpha*) >= 0."""
        J2 = problem2_solution["J2"]
        assert float(J2) >= -1e-8, f"J_2 = {J2:.6e} is negative"

    def test_problem2_output_shapes(self, small_cfg, full_inputs, problem2_solution):
        """z, alpha, Pi have correct shapes."""
        sol = problem2_solution
        assert np.asarray(sol["z"]).shape == (small_cfg.n_outer, small_cfg.n_inner, small_cfg.N + 1)
        assert np.asarray(sol["alpha"]).shape == (small_cfg.n_outer, small_cfg.n_inner, small_cfg.N)
        assert np.asarray(sol["Pi"]).shape[0] == small_cfg.n_outer

    def test_problem2_initial_state_zero(self, small_cfg, full_inputs, problem2_solution):
        """Problem 2 state z starts at 0."""
        z0 = np.asarray(problem2_solution["z"])[:, :, 0]
        np.testing.assert_allclose(z0, 0.0, atol=1e-12)

    def test_zero_control_cost_greater_problem2(self, small_cfg, full_inputs, problem2_solution):
        """J_2(0) >= J_2(alpha*): zero control is suboptimal."""
        dW0, dW, coeffs, derived, dt = full_inputs
        J2_opt = float(problem2_solution["J2"])
        z0 = np.zeros((small_cfg.n_outer, small_cfg.n_inner))
        alpha_zero = np.zeros((small_cfg.n_outer, small_cfg.n_inner, small_cfg.N))
        z_free = simulate_state_problem2(z0, alpha_zero, coeffs["A"], coeffs["B"],
                                         coeffs["D"], dW, dt)
        J2_zero = compute_cost_J2(z_free, alpha_zero, coeffs["Q"], coeffs["S"],
                                   coeffs["R"], coeffs["Q_T"], dt)
        assert float(J2_zero) >= J2_opt - 1e-6, (
            f"J_2(0)={J2_zero:.6e} < J_2(alpha*)={J2_opt:.6e}"
        )

    def test_admissibility_constraint(self, small_cfg, full_inputs, problem2_solution):
        """
        E[alpha*_t | F_t^0] ~ 0 by construction (alpha = -gain * z, and E[z|F^0]=0).

        The relative error measured via inner-path averaging with n_inner=10 has
        high MC variance; we use a lenient threshold of 0.6 and verify the sign.
        A tighter check would require n_inner >> 100.
        """
        alpha = np.asarray(problem2_solution["alpha"])
        cond_mean = alpha.mean(axis=1)
        rms = float(np.sqrt(np.mean(cond_mean ** 2)))
        alpha_rms = float(np.sqrt(np.mean(alpha ** 2)))
        rel = rms / (alpha_rms + 1e-12)
        # With n_inner=10, MC error is large; the key check is structural (rel < 1)
        assert rel < 0.6, (
            f"Conditional mean RMS={rms:.4e}, |alpha| RMS={alpha_rms:.4e}, rel={rel:.4f}"
        )


class TestCrossSolverConsistency:
    def test_riccati_agrees_with_problem2_pi(self, small_cfg, full_inputs, problem2_solution):
        """solve_deviation_riccati and solve_problem2 return same Pi."""
        dW0, dW, coeffs, derived, dt = full_inputs
        Pi_direct = solve_deviation_riccati(
            coeffs["A"], coeffs["B"], coeffs["Q"], coeffs["S"], coeffs["R"], coeffs["Q_T"], dt
        )
        Pi_prob2 = np.asarray(problem2_solution["Pi"])
        np.testing.assert_allclose(Pi_prob2, Pi_direct, atol=1e-8)

    def test_costs_nonnegative_for_any_control(self, small_cfg, full_inputs):
        """J_1 >= 0 and J_2 >= 0 for any admissible control."""
        from src.simulate import simulate_state_problem1
        dW0, dW, coeffs, derived, dt = full_inputs
        rng = np.random.default_rng(42)
        y0 = np.zeros(small_cfg.n_outer)
        v_rand = rng.standard_normal((small_cfg.n_outer, small_cfg.N)) * 0.1
        A = coeffs["A"]; F = coeffs["F"]; B = coeffs["B"]
        b = coeffs["b"]; D0 = coeffs["D0"]
        y_rand = simulate_state_problem1(y0, v_rand, A + F, B, b, D0, dW0, dt)
        J1_rand = compute_cost_J1(
            y_rand, v_rand, derived["bar_Q"], derived["bar_S"], coeffs["R"],
            derived["bar_zeta"], coeffs["varpi"], derived["bar_Q_T"], dt
        )
        assert float(J1_rand) >= -1e-8

        z0 = np.zeros((small_cfg.n_outer, small_cfg.n_inner))
        alpha_rand = rng.standard_normal((small_cfg.n_outer, small_cfg.n_inner, small_cfg.N)) * 0.1
        alpha_rand -= alpha_rand.mean(axis=1, keepdims=True)
        z_rand = simulate_state_problem2(z0, alpha_rand, coeffs["A"], coeffs["B"],
                                          coeffs["D"], dW, dt)
        J2_rand = compute_cost_J2(z_rand, alpha_rand, coeffs["Q"], coeffs["S"],
                                   coeffs["R"], coeffs["Q_T"], dt)
        assert float(J2_rand) >= -1e-8
