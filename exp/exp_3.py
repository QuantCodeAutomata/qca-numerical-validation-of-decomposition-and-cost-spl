"""
Exp 3: Equivalence of FBSDE and feedback-Riccati representations.

Compares two independent solution methods:
- Representation A: Decoupled FBSDE approach
- Representation B: Feedback-Riccati approach

Verifies they give identical controls and state trajectories.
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
from src.fbsde_solver import solve_fbsde_problem1_direct, solve_fbsde_problem2_direct
from src.lq_problem1 import solve_problem1, compute_cost_J1
from src.lq_problem2 import solve_problem2, compute_cost_J2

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
    derived = compute_derived_coefficients(coeffs, coeffs["H"])
    y0 = np.zeros(cfg.n_outer)
    z0 = np.zeros((cfg.n_outer, cfg.n_inner))
    return dt, t_grid, dW0, dW, coeffs, derived, y0, z0


def _l2_error(a, b, dt):
    """Compute E[sum_t |a_t - b_t|^2 * dt]."""
    return float(np.mean(np.sum((a - b) ** 2, axis=-1) * dt))


def _run_single(cfg):
    """Execute one FBSDE-vs-Riccati comparison run."""
    dt, t_grid, dW0, dW, coeffs, derived, y0, z0 = _setup(cfg)
    A = coeffs["A"]; F = coeffs["F"]; B = coeffs["B"]; b = coeffs["b"]
    Q = coeffs["Q"]; S = coeffs["S"]; R = coeffs["R"]; D = coeffs["D"]; D0 = coeffs["D0"]
    zeta = coeffs["zeta"]; varpi = coeffs["varpi"]; Q_T = coeffs["Q_T"]
    bar_Q = derived["bar_Q"]; bar_S = derived["bar_S"]
    bar_zeta = derived["bar_zeta"]; bar_Q_T = derived["bar_Q_T"]

    # Representation A: FBSDE
    y_fb, p_fb, v_fb = solve_fbsde_problem1_direct(
        A, F, B, bar_Q, bar_S, bar_zeta, varpi, b, R, D0, dW0, y0, dt
    )
    Pi = solve_deviation_riccati(A, B, Q, S, R, Q_T, dt)
    z_fb, lam_fb, alpha_fb = solve_fbsde_problem2_direct(
        A, B, Q, S, R, D, dW, z0, Pi, dt
    )

    # Representation B: Riccati
    sol1 = solve_problem1(coeffs, derived, dW0, y0, dt)
    v_ric = sol1["v"]; y_ric = sol1["y"]; L = sol1["L"]; ell = sol1["ell"]
    sol2 = solve_problem2(coeffs, Pi, dW, z0, dt)
    alpha_ric = sol2["alpha"]; z_ric = sol2["z"]

    # Control and state differences
    eps_u1 = _l2_error(v_fb, v_ric, dt)
    eps_u2 = _l2_error(alpha_fb, alpha_ric, dt)
    eps_x1 = _l2_error(y_fb, y_ric, dt)
    eps_x2 = _l2_error(z_fb, z_ric, dt)

    # Decoupling residuals
    p_ric = L * y_fb + ell
    decoupling_r1 = _l2_error(p_fb, p_ric, dt)
    lam_ric = Pi[:, np.newaxis, :] * z_fb
    decoupling_r2 = _l2_error(lam_fb, lam_ric, dt)

    # Cost differences
    J1_fb = compute_cost_J1(y_fb, v_fb, bar_Q, bar_S, R, bar_zeta, varpi, bar_Q_T, dt)
    J1_ric = sol1["J1"]
    J2_fb = compute_cost_J2(z_fb, alpha_fb, Q, S, R, Q_T, dt)
    J2_ric = sol2["J2"]
    cost_diff = float(np.abs((J1_fb + J2_fb) - (J1_ric + J2_ric)))

    return {
        "eps_fb_u": eps_u1 + eps_u2, "eps_fb_u1": eps_u1, "eps_fb_u2": eps_u2,
        "eps_fb_x": eps_x1 + eps_x2, "eps_fb_x1": eps_x1, "eps_fb_x2": eps_x2,
        "decoupling_r1": decoupling_r1, "decoupling_r2": decoupling_r2,
        "cost_diff": cost_diff,
        "J_FBSDE": J1_fb + J2_fb, "J_Riccati": J1_ric + J2_ric,
        "_y_fb": y_fb, "_y_ric": y_ric, "_z_fb": z_fb, "_z_ric": z_ric,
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
    keys = ("eps_fb_u", "eps_fb_u1", "eps_fb_u2", "eps_fb_x", "eps_fb_x1", "eps_fb_x2",
            "decoupling_r1", "decoupling_r2", "cost_diff", "J_FBSDE", "J_Riccati")
    row = {k: results.get(k, float("nan")) for k in keys}
    pd.DataFrame([row]).to_csv(os.path.join(save_dir, "exp3_comparison.csv"), index=False)


def _save_comparison_plot(cfg, results, save_dir):
    t_grid = np.linspace(0.0, cfg.T, cfg.N + 1)
    y_fb = results["_y_fb"][0]; y_ric = results["_y_ric"][0]
    z_fb = results["_z_fb"][0, 0]; z_ric = results["_z_ric"][0, 0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(t_grid, y_fb, label="FBSDE y"); axes[0].plot(t_grid, y_ric, "--", label="Riccati y")
    axes[0].set_xlabel("t"); axes[0].set_title("Problem 1: FBSDE vs Riccati")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].plot(t_grid, z_fb, label="FBSDE z"); axes[1].plot(t_grid, z_ric, "--", label="Riccati z")
    axes[1].set_xlabel("t"); axes[1].set_title("Problem 2: FBSDE vs Riccati")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)
    fig.suptitle("Exp 3 — FBSDE vs Riccati representation")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "exp3_comparison.png"), dpi=120)
    plt.close(fig)


def _save_convergence_plot(conv_results, save_dir):
    n_vals = sorted(conv_results.keys())
    metrics = {
        "eps_fb_u": ("Control error ε_u", "o-"),
        "eps_fb_x": ("State error ε_x", "s-"),
        "decoupling_r1": ("Decoupling r₁", "^-"),
        "decoupling_r2": ("Decoupling r₂", "D-"),
    }
    fig, ax = plt.subplots(figsize=(7, 4))
    for key, (label, style) in metrics.items():
        vals = [conv_results[N].get(key, float("nan")) for N in n_vals]
        ax.plot(n_vals, vals, style, label=label)
    ax.set_xlabel("N"); ax.set_ylabel("L² error")
    ax.set_title("Exp 3 — FBSDE vs Riccati convergence")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "exp3_convergence.png"), dpi=120)
    plt.close(fig)


def run_exp3(cfg=None, save_dir="results"):
    """
    Run Experiment 3: FBSDE vs feedback-Riccati equivalence.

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
    _save_comparison_plot(cfg, results, save_dir)
    _save_convergence_plot(conv_results, save_dir)
    print("Exp 3 results:")
    for key in ("eps_fb_u", "eps_fb_x", "decoupling_r1", "decoupling_r2",
                "cost_diff", "J_FBSDE", "J_Riccati"):
        print(f"  {key}: {results.get(key, float('nan')):.6e}")
    return {k: v for k, v in results.items() if not k.startswith("_")}


if __name__ == "__main__":
    run_exp3()
