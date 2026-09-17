"""
Exp 5: Value of idiosyncratic adaptation (unrestricted vs F^0-restricted controls).

Compares:
- Unrestricted class: u = v + alpha with E[alpha|F^0] = 0 (full F-adapted control)
- Restricted benchmark: u forced to be F^0-adapted only (alpha = 0)

Quantifies the cost improvement Delta_J = J_restricted - J_unrestricted.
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
from src.simulate import generate_brownian_increments, simulate_state_problem2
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


def _compute_costs(cfg):
    """
    Compute unrestricted and restricted optimal costs for a given cfg.

    Unrestricted: J_unres = J_1(v*) + J_2(alpha*)
    Restricted  : J_res   = J_1(v*) + J_2(0)   (alpha forced to 0)

    Returns
    -------
    dict with J1_star, J2_star, J2_zero, J_unres, J_res, Delta_J.
    """
    dt, t_grid, dW0, dW, coeffs, derived, y0, z0 = _setup(cfg)
    A = coeffs["A"]; B = coeffs["B"]; Q = coeffs["Q"]
    S = coeffs["S"]; R = coeffs["R"]; D = coeffs["D"]; Q_T = coeffs["Q_T"]
    bar_Q = derived["bar_Q"]; bar_S = derived["bar_S"]
    bar_zeta = derived["bar_zeta"]; bar_Q_T = derived["bar_Q_T"]
    varpi = coeffs["varpi"]

    sol1 = solve_problem1(coeffs, derived, dW0, y0, dt)
    J1_star = sol1["J1"]

    sol2 = solve_problem2(coeffs, None, dW, z0, dt)
    J2_star = sol2["J2"]

    # Restricted: simulate z with zero control
    alpha_zero = np.zeros((cfg.n_outer, cfg.n_inner, cfg.N))
    z_free = simulate_state_problem2(z0, alpha_zero, A, B, D, dW, dt)
    J2_zero = compute_cost_J2(z_free, alpha_zero, Q, S, R, Q_T, dt)

    J_unres = J1_star + J2_star
    J_res = J1_star + J2_zero
    Delta_J = J_res - J_unres

    return {
        "J1_star": J1_star, "J2_star": J2_star, "J2_zero": J2_zero,
        "J_unres": J_unres, "J_res": J_res, "Delta_J": Delta_J,
    }


def _sensitivity_D(cfg_base, d_scale_vals):
    """Compute Delta_J as D_scale varies."""
    rows = []
    for d_scale in d_scale_vals:
        cfg_c = ScenarioConfig(
            T=cfg_base.T, n=cfg_base.n, d=cfg_base.d,
            N=cfg_base.N, n_outer=cfg_base.n_outer, n_inner=cfg_base.n_inner,
            seed=cfg_base.seed, delta_R=cfg_base.delta_R, eps_Q=cfg_base.eps_Q,
            kappa=cfg_base.kappa, sigma0=cfg_base.sigma0, H_scale=cfg_base.H_scale,
            F_scale=cfg_base.F_scale, D_scale=d_scale, D0_scale=cfg_base.D0_scale,
        )
        try:
            rows.append({"D_scale": d_scale, **_compute_costs(cfg_c)})
        except Exception as exc:
            rows.append({"D_scale": d_scale, "error": str(exc)})
    return rows


def _sensitivity_H(cfg_base, h_scale_vals):
    """Compute Delta_J as H_scale varies."""
    rows = []
    for h_scale in h_scale_vals:
        cfg_c = ScenarioConfig(
            T=cfg_base.T, n=cfg_base.n, d=cfg_base.d,
            N=cfg_base.N, n_outer=cfg_base.n_outer, n_inner=cfg_base.n_inner,
            seed=cfg_base.seed, delta_R=cfg_base.delta_R, eps_Q=cfg_base.eps_Q,
            kappa=cfg_base.kappa, sigma0=cfg_base.sigma0, H_scale=h_scale,
            F_scale=cfg_base.F_scale, D_scale=cfg_base.D_scale, D0_scale=cfg_base.D0_scale,
        )
        try:
            rows.append({"H_scale": h_scale, **_compute_costs(cfg_c)})
        except Exception as exc:
            rows.append({"H_scale": h_scale, "error": str(exc)})
    return rows


def _save_summary_csv(base_result, d_rows, h_rows, save_dir):
    pd.DataFrame([base_result]).to_csv(os.path.join(save_dir, "exp5_summary.csv"), index=False)
    pd.DataFrame(d_rows).to_csv(os.path.join(save_dir, "exp5_sensitivity_D.csv"), index=False)
    pd.DataFrame(h_rows).to_csv(os.path.join(save_dir, "exp5_sensitivity_H.csv"), index=False)


def _save_sensitivity_plot_D(d_rows, save_dir):
    valid = [r for r in d_rows if "Delta_J" in r]
    if not valid:
        return
    d_vals = [r["D_scale"] for r in valid]
    delta_j = [r["Delta_J"] for r in valid]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(d_vals, delta_j, "o-", color="tab:blue", label="ΔJ = J_res − J_unres")
    ax.axhline(0, color="k", linestyle="--", alpha=0.4)
    ax.set_xlabel("D_scale"); ax.set_ylabel("ΔJ")
    ax.set_title("Exp 5 — Value of idiosyncratic adaptation vs D_scale")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "exp5_sensitivity_D.png"), dpi=120)
    plt.close(fig)


def _save_sensitivity_plot_H(h_rows, save_dir):
    valid = [r for r in h_rows if "Delta_J" in r]
    if not valid:
        return
    h_vals = [r["H_scale"] for r in valid]
    delta_j = [r["Delta_J"] for r in valid]
    j_res = [r["J_res"] for r in valid]
    j_unres = [r["J_unres"] for r in valid]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(h_vals, delta_j, "o-", color="tab:orange", label="ΔJ")
    axes[0].axhline(0, color="k", linestyle="--", alpha=0.4)
    axes[0].set_xlabel("H_scale"); axes[0].set_ylabel("ΔJ")
    axes[0].set_title("Cost gain vs H_scale"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].plot(h_vals, j_res, "s--", label="J_restricted")
    axes[1].plot(h_vals, j_unres, "o-", label="J_unrestricted")
    axes[1].set_xlabel("H_scale"); axes[1].set_ylabel("Cost")
    axes[1].set_title("Absolute costs vs H_scale")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)
    fig.suptitle("Exp 5 — Sensitivity to H_scale")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "exp5_sensitivity_H.png"), dpi=120)
    plt.close(fig)


def run_exp5(cfg=None, save_dir="results"):
    """
    Run Experiment 5: unrestricted vs F^0-restricted control comparison.

    Parameters
    ----------
    cfg      : ScenarioConfig, optional
    save_dir : str

    Returns
    -------
    dict with base costs, Delta_J, and sensitivity results.
    """
    if cfg is None:
        cfg = DEFAULT_CFG
    os.makedirs(save_dir, exist_ok=True)
    base_result = _compute_costs(cfg)
    d_rows = _sensitivity_D(cfg, d_scale_vals=[0.1, 0.3, 0.5, 0.8, 1.0, 1.5])
    h_rows = _sensitivity_H(cfg, h_scale_vals=[0.0, 0.2, 0.4, 0.6])
    _save_summary_csv(base_result, d_rows, h_rows, save_dir)
    _save_sensitivity_plot_D(d_rows, save_dir)
    _save_sensitivity_plot_H(h_rows, save_dir)
    print("Exp 5 results (baseline):")
    for key in ("J_unres", "J_res", "Delta_J", "J1_star", "J2_star", "J2_zero"):
        print(f"  {key}: {base_result.get(key, float('nan')):.6e}")
    return {"base": base_result, "sensitivity_D": d_rows, "sensitivity_H": h_rows}


if __name__ == "__main__":
    run_exp5()
