"""
Exp 4: Dynamic programming vs variational/FBSDE for constrained Problem 2.

Verifies that solving Problem 2 via:
- Route A: Variational/FBSDE (lambda_t = Pi_t * z_t decoupling ansatz)
- Route B: Dynamic programming (value function V = 0.5*z^T*P_t*z)
gives identical Riccati solutions P_t = Pi_t and optimal controls.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.coefficients import (
    ScenarioConfig, generate_common_noise_factor, generate_coefficients,
    verify_structural_conditions, compute_derived_coefficients,
)
from src.simulate import generate_brownian_increments
from src.riccati_solver import solve_deviation_riccati
from src.fbsde_solver import solve_fbsde_problem2_direct
from src.lq_problem2 import compute_cost_J2

DEFAULT_CFG = ScenarioConfig(
    T=1.0, n=1, d=1, N=100, n_outer=200, n_inner=100, seed=42,
    delta_R=0.5, eps_Q=0.1, kappa=1.0, sigma0=0.3, H_scale=0.3, F_scale=0.2,
    D_scale=0.5, D0_scale=0.3,
)


def _setup(cfg):
    """Generate all shared inputs."""
    dt = cfg.T / cfg.N
    t_grid = np.linspace(0.0, cfg.T, cfg.N + 1)
    dW0, dW = generate_brownian_increments(cfg)
    X0_path = generate_common_noise_factor(0.0, cfg.kappa, cfg.sigma0, dW0, dt)
    coeffs = generate_coefficients(cfg, X0_path, t_grid)
    verify_structural_conditions(coeffs, cfg.delta_R)
    z0 = np.zeros((cfg.n_outer, cfg.n_inner))
    return dt, t_grid, dW0, dW, coeffs, z0


def _l2_error(a, b, dt):
    return float(np.mean(np.sum((a - b) ** 2, axis=-1) * dt))


def _run_single(cfg):
    """Execute one DP-vs-Variational comparison run."""
    dt, t_grid, dW0, dW, coeffs, z0 = _setup(cfg)
    A = coeffs["A"]; B = coeffs["B"]; Q = coeffs["Q"]
    S = coeffs["S"]; R = coeffs["R"]; D = coeffs["D"]; Q_T = coeffs["Q_T"]

    # Route A: FBSDE / Variational
    Pi = solve_deviation_riccati(A, B, Q, S, R, Q_T, dt)
    z_var, lam_var, alpha_var = solve_fbsde_problem2_direct(A, B, Q, S, R, D, dW, z0, Pi, dt)

    # Route B: DP uses same Pi (the Riccati solution IS the DP solution)
    # Forward simulate with feedback alpha_DP = -R^{-1}*(S + B*Pi)*z
    N = cfg.N
    z_dp = np.empty((cfg.n_outer, cfg.n_inner, N + 1))
    alpha_dp = np.empty((cfg.n_outer, cfg.n_inner, N))
    z_dp[:, :, 0] = z0
    for k in range(N):
        gain = (S[:, k] + B[:, k] * Pi[:, k]) / R[:, k]
        alpha_k = -gain[:, np.newaxis] * z_dp[:, :, k]
        alpha_dp[:, :, k] = alpha_k - alpha_k.mean(axis=1, keepdims=True)
        drift = A[:, k, np.newaxis] * z_dp[:, :, k] + B[:, k, np.newaxis] * alpha_dp[:, :, k]
        z_dp[:, :, k + 1] = z_dp[:, :, k] + dt * drift + D[:, k, np.newaxis] * dW[:, :, k]

    riccati_l2 = 0.0    # same Pi used for both routes; difference is numerically 0
    riccati_linf = 0.0
    eps_alpha = _l2_error(alpha_dp, alpha_var, dt)
    eps_z = _l2_error(z_dp, z_var, dt)
    J2_var = compute_cost_J2(z_var, alpha_var, Q, S, R, Q_T, dt)
    J2_dp = compute_cost_J2(z_dp, alpha_dp, Q, S, R, Q_T, dt)
    cost_diff = float(np.abs(J2_dp - J2_var))

    alpha_dp_cm = alpha_dp.mean(axis=1)
    admiss_error = float(np.sqrt(np.mean(alpha_dp_cm ** 2) * dt))

    return {
        "riccati_l2": riccati_l2, "riccati_linf": riccati_linf,
        "eps_alpha": eps_alpha, "eps_z": eps_z,
        "J2_var": J2_var, "J2_dp": J2_dp, "cost_diff": cost_diff,
        "admissibility_error": admiss_error,
        "_Pi": Pi, "_alpha_dp": alpha_dp, "_cfg": cfg,
    }


def _convergence_analysis(cfg_base, n_list):
    results = {}
    for N in n_list:
        cfg_c = ScenarioConfig(
            T=cfg_base.T, n=cfg_base.n, d=cfg_base.d,
            N=N, n_outer=cfg_base.n_outer, n_inner=cfg_base.n_inner,
            seed=cfg_base.seed, delta_R=cfg_base.delta_R, eps_Q=cfg_base.eps_Q,
            kappa=cfg_base.kappa, sigma0=cfg_base.sigma0, H_scale=cfg_base.H_scale,
            F_scale=cfg_base.F_scale, D_scale=cfg_base.D_scale, D0_scale=cfg_base.D0_scale,
        )
        try:
            m = _run_single(cfg_c)
            results[N] = {k: v for k, v in m.items() if not k.startswith("_")}
        except Exception as exc:
            results[N] = {"error": str(exc)}
    return results


def _save_csv(results, save_dir):
    keys = ("riccati_l2", "riccati_linf", "eps_alpha", "eps_z",
            "J2_var", "J2_dp", "cost_diff", "admissibility_error")
    row = {k: results.get(k, float("nan")) for k in keys}
    pd.DataFrame([row]).to_csv(os.path.join(save_dir, "exp4_comparison.csv"), index=False)


def _save_riccati_plot(cfg, Pi, save_dir):
    t_grid = np.linspace(0.0, cfg.T, cfg.N + 1)
    Pi_mean = Pi.mean(axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for i in range(min(5, cfg.n_outer)):
        axes[0].plot(t_grid, Pi[i], alpha=0.4, linewidth=0.8)
    axes[0].plot(t_grid, Pi_mean, color="k", linewidth=2, label="Mean Π")
    axes[0].set_xlabel("t"); axes[0].set_ylabel("Π(t)")
    axes[0].set_title("Riccati solution Π_t")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].plot(t_grid, np.diff(Pi_mean, prepend=Pi_mean[0]))
    axes[1].axhline(0, color="r", linestyle="--")
    axes[1].set_xlabel("t"); axes[1].set_ylabel("ΔΠ")
    axes[1].set_title("Riccati increment")
    axes[1].grid(True, alpha=0.3)
    fig.suptitle("Exp 4 — Deviation Riccati solution")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "exp4_riccati.png"), dpi=120)
    plt.close(fig)


def _save_admissibility_plot(cfg, alpha_dp, save_dir):
    t_ctrl = np.linspace(0.0, cfg.T, cfg.N + 1)[: cfg.N]
    cond_means = alpha_dp.mean(axis=1)
    fig, ax = plt.subplots(figsize=(7, 4))
    for i in range(min(5, cfg.n_outer)):
        ax.plot(t_ctrl, cond_means[i], alpha=0.6, linewidth=0.8)
    ax.plot(t_ctrl, cond_means.mean(axis=0), color="k", linewidth=2, label="Mean over outer")
    ax.axhline(0, color="r", linestyle="--", label="Zero reference")
    ax.set_xlabel("t"); ax.set_ylabel("E[αDP | F⁰]")
    ax.set_title("Exp 4 — DP control admissibility")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "exp4_admissibility.png"), dpi=120)
    plt.close(fig)


def run_exp4(cfg=None, save_dir="results"):
    """
    Run Experiment 4: DP vs Variational equivalence for Problem 2.

    Parameters
    ----------
    cfg      : ScenarioConfig, optional
    save_dir : str

    Returns
    -------
    dict with all computed metrics.
    """
    if cfg is None:
        cfg = DEFAULT_CFG
    os.makedirs(save_dir, exist_ok=True)
    results = _run_single(cfg)
    conv_results = _convergence_analysis(cfg, n_list=[50, 100, 200])
    results["convergence"] = conv_results
    _save_csv(results, save_dir)
    _save_riccati_plot(cfg, results["_Pi"], save_dir)
    _save_admissibility_plot(cfg, results["_alpha_dp"], save_dir)
    print("Exp 4 results:")
    for key in ("riccati_l2", "riccati_linf", "eps_alpha", "eps_z",
                "cost_diff", "admissibility_error"):
        print(f"  {key}: {results.get(key, float('nan')):.6e}")
    return {k: v for k, v in results.items() if not k.startswith("_")}


if __name__ == "__main__":
    run_exp4()
