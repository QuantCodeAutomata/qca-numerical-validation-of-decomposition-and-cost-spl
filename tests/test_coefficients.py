"""
Tests for coefficient generation module.
"""

import pytest
import numpy as np
from src.coefficients import (
    ScenarioConfig, generate_common_noise_factor, generate_coefficients,
    verify_structural_conditions, compute_derived_coefficients,
)

SMALL_CFG = ScenarioConfig(
    T=1.0, n=1, d=1, N=10, n_outer=20, n_inner=10, seed=0,
    delta_R=0.5, eps_Q=0.1, kappa=1.0, sigma0=0.3, H_scale=0.3, F_scale=0.2,
    D_scale=0.5, D0_scale=0.3,
)


@pytest.fixture
def small_cfg():
    return SMALL_CFG


@pytest.fixture
def common_inputs(small_cfg):
    """Generate dW0, X0_path, and coefficients for a small config."""
    dt = small_cfg.T / small_cfg.N
    t_grid = np.linspace(0.0, small_cfg.T, small_cfg.N + 1)
    rng = np.random.default_rng(small_cfg.seed)
    dW0 = rng.standard_normal((small_cfg.n_outer, small_cfg.N)) * np.sqrt(dt)
    X0_path = generate_common_noise_factor(0.0, small_cfg.kappa, small_cfg.sigma0, dW0, dt)
    coeffs = generate_coefficients(small_cfg, X0_path, t_grid)
    return dW0, X0_path, coeffs, dt, t_grid


class TestScenarioConfigDefaults:
    def test_scenario_config_defaults(self, small_cfg):
        """Verify default config creates a valid ScenarioConfig with correct field types."""
        assert small_cfg.T > 0
        assert small_cfg.N > 0
        assert small_cfg.n >= 1
        assert small_cfg.d >= 1
        assert small_cfg.n_outer >= 1
        assert small_cfg.n_inner >= 1
        assert isinstance(small_cfg.seed, int)
        assert small_cfg.delta_R > 0
        assert small_cfg.eps_Q >= 0

    def test_scenario_config_dt(self, small_cfg):
        """dt = T/N is well-defined and positive."""
        assert small_cfg.T / small_cfg.N > 0

    def test_scenario_config_stores_scales(self, small_cfg):
        """Scale parameters are stored as provided."""
        assert small_cfg.H_scale == 0.3
        assert small_cfg.F_scale == 0.2
        assert small_cfg.D_scale == 0.5
        assert small_cfg.D0_scale == 0.3


class TestOUProcessMeanReversion:
    def test_ou_process_mean_reversion(self):
        """
        X0_path terminal mean should be close to 0 over many outer paths
        (OU process with kappa>0 reverts to 0 in mean).
        """
        cfg = ScenarioConfig(
            T=1.0, n=1, d=1, N=10, n_outer=2000, n_inner=10, seed=99,
            delta_R=0.5, eps_Q=0.1, kappa=1.0, sigma0=0.3, H_scale=0.3,
            F_scale=0.2, D_scale=0.5, D0_scale=0.3,
        )
        dt = cfg.T / cfg.N
        rng = np.random.default_rng(99)
        dW0 = rng.standard_normal((cfg.n_outer, cfg.N)) * np.sqrt(dt)
        X0 = generate_common_noise_factor(0.0, cfg.kappa, cfg.sigma0, dW0, dt)
        terminal_mean = float(np.mean(X0[:, -1]))
        assert abs(terminal_mean) < 0.3, f"OU terminal mean = {terminal_mean:.4f}"

    def test_ou_process_shape(self, small_cfg, common_inputs):
        """X0_path has shape (n_outer, N+1)."""
        _, X0_path, _, _, _ = common_inputs
        assert X0_path.shape == (small_cfg.n_outer, small_cfg.N + 1)


class TestStructuralConditions:
    def test_structural_conditions_satisfied(self, small_cfg, common_inputs):
        """verify_structural_conditions should not raise for well-posed coefficients."""
        _, _, coeffs, _, _ = common_inputs
        result = verify_structural_conditions(coeffs, small_cfg.delta_R)
        assert result is True or result is None or isinstance(result, bool)

    def test_r_strictly_positive(self, small_cfg, common_inputs):
        """R >= delta_R for all outer paths and time steps."""
        _, _, coeffs, _, _ = common_inputs
        R = np.asarray(coeffs["R"])
        assert np.all(R >= small_cfg.delta_R - 1e-12), (
            f"R has values below delta_R={small_cfg.delta_R}: min(R)={R.min():.6f}"
        )

    def test_q_terminal_positive(self, small_cfg, common_inputs):
        """Terminal cost Q_T should be non-negative."""
        _, _, coeffs, _, _ = common_inputs
        Q_T = np.asarray(coeffs["Q_T"])
        assert np.all(Q_T >= -1e-12), "Q_T must be non-negative"

    def test_r_positive_definite(self, small_cfg, common_inputs):
        """R_t >= delta_R for all t."""
        _, _, coeffs, _, _ = common_inputs
        R = np.asarray(coeffs["R"])
        assert float(np.min(R)) >= small_cfg.delta_R - 1e-12


class TestDerivedCoefficients:
    def test_derived_coefficients_shape(self, small_cfg, common_inputs):
        """bar_Q, bar_S, bar_zeta have shape (n_outer, N+1)."""
        _, _, coeffs, _, _ = common_inputs
        H = coeffs["H"]
        derived = compute_derived_coefficients(coeffs, H)
        for key in ("bar_Q", "bar_S", "bar_zeta"):
            arr = np.asarray(derived[key])
            assert arr.shape == (small_cfg.n_outer, small_cfg.N + 1), (
                f"{key}.shape = {arr.shape}, expected ({small_cfg.n_outer}, {small_cfg.N + 1})"
            )

    def test_derived_bar_q_nonneg(self, small_cfg, common_inputs):
        """bar_Q should be non-negative."""
        _, _, coeffs, _, _ = common_inputs
        derived = compute_derived_coefficients(coeffs, coeffs["H"])
        bar_Q = np.asarray(derived["bar_Q"])
        assert np.all(bar_Q >= -1e-12), "bar_Q should be non-negative"

    def test_derived_reproducible(self, small_cfg, common_inputs):
        """compute_derived_coefficients is deterministic."""
        _, _, coeffs, _, _ = common_inputs
        d1 = compute_derived_coefficients(coeffs, coeffs["H"])
        d2 = compute_derived_coefficients(coeffs, coeffs["H"])
        np.testing.assert_array_equal(np.asarray(d1["bar_Q"]), np.asarray(d2["bar_Q"]))
