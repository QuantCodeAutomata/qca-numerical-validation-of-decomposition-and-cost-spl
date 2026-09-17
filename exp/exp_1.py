"""
Exp 1: Decomposition and cost-splitting validation.

Verifies that for any admissible control u = nu + tilde_u:
1. nu_t = E[u_t|F_t^0] and tilde_u_t = u_t - nu_t (decomposition is admissible)
2. State decomposition x = m + tilde_x satisfies Problem 1 and Problem 2 dynamics
3. Cost decomposition: J(u) = J_1(nu) + J_2(tilde_u) holds numerically
4. Convergence under time refinement and Monte Carlo refinement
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
from src.simulate import (
    generate_brownian_increments, simulate_state_problem1,
    simulate_state_problem2, simulate_state_original, estimate_conditional_mean,
)
from src.lq_problem1 import compute_cost_J1
from src.lq_problem2 import compute_cost_J2
from src.diagnostics import (
    compute_cost_original, compute_decomposition_residuals,
)

DEFAULT_CFG = ScenarioConfig(
    T=1.0, n=1, d=1, N=100, n_outer=200, n_inner=100, seed=42,
    delta_R=0.5, eps_Q=0.1, kappa=1.0, sigma0=0.3, H_scale=0.3, F_scale=0.2,
    D_scale=0.5, D0_scale=0.3,
)


def _setup(cfg):
    """
    Generate all shared inputs for a given ScenarioConfig.

    Returns
    -------
    dt, t_grid, dW0, dW, coeffs, derived, y0, z0
    """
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


def _build_arbitrary_controls(cfg, dW0, dW, coeffs, dt):
    """
    Construct arbitrary admissible controls (v, alpha).

    v is F^0-adapted; alpha is F-adapted with E[alpha_t | F_t^0] = 0.

    Parameters
    ----------
    cfg    : ScenarioConfig
    dW0    : ndarray, shape (n_outer, N)
    dW     : ndarray, shape (n_outer, n_inner, N)
    coeffs : dict
    dt     : float

    Returns
    -------
    v     : ndarray, shape (n_outer, N)
    alpha : ndarray, shape (n_outer, n_inner, N)
    """
    t_vals = np.linspace(0.0, cfg.T, cfg.N + 1)[: cfg.N]   # (N,)
    # v_t = 0.5 * sin(pi*t) * D0_t  (F^0-adapted)
    D0 = coeffs["D0"]                                        # (n_outer, N+1)
    v = 0.5 * np.sin(np.pi * t_vals) * D0[:, : cfg.N]       # (n_outer, N)

    # alpha: center dW/sqrt(dt) increments over inner paths
    G = 0.1
    dW_norm = dW / np.sqrt(dt)                               # (n_outer, n_inner, N)
    alpha_raw = G * dW_norm
    alpha = alpha_raw - alpha_raw.mean(axis=1, keepdims=True)

    return v, alpha


def _run_single(cfg):
    """Execute one decomposition validation run. Returns dict of metrics."""
    dt, t_grid, dW0, dW, coeffs, derived, y0, z0 = _setup(cfg)
    v, alpha = _build_arbitrary_controls(cfg, dW0, dW, coeffs, dt)

    A = coeffs["A"]; F = coeffs["F"]; B = coeffs["B"]; b = coeffs["b"]
    D = coeffs["D"]; D0 = coeffs["D0"]
    Q = coeffs["Q"]; S = coeffs["S"]; R = coeffs["R"]; Q_T = coeffs["Q_T"]
    bar_Q = derived["bar_Q"]; bar_S = derived["bar_S"]
    bar_zeta = derived["bar_zeta"]; bar_Q_T = derived["bar_Q_T"]
    varpi = coeffs["varpi"]

    # Simulate Problem 1 state
    y = simulate_state_problem1(y0, v, A + F, B, b, D0, dW0, dt)      # (n_outer, N+1)

    # Simulate Problem 2 state
    z = simulate_state_problem2(z0, alpha, A, B, D, dW, dt)            # (n_outer, n_inner, N+1)

    # Simulate original McKean-Vlasov state under u = v + alpha
    u = v[:, np.newaxis, :] + alpha                                    # (n_outer, n_inner, N)
    x0 = np.zeros((cfg.n_outer, cfg.n_inner))
    x_orig = simulate_state_original(x0, u, A, F, B, b, D, D0, dW, dW0, dt)

    # Compute conditional mean of x_orig
    m_x = estimate_conditional_mean(x_orig)                            # (n_outer, N+1)

    # Decomposition: m_t + z_t should equal x_t
    # tilde_x = z, nu_u = v, tilde_u = alpha, reconstructed x = y + z
    diag = compute_decomposition_residuals(
        x_orig, m_x, z, u, v, alpha, dt
    )

    # Conditional mean constraint: E[alpha|F^0] approx 0
    alpha_cond_mean = alpha.mean(axis=1)                               # (n_outer, N)
    cond_mean_error = float(np.sqrt(np.mean(alpha_cond_mean ** 2) * dt))

    # Orthogonality: E[int v_t * alpha_t dt] approx 0
    orth = float(np.abs(np.mean(np.sum(v[:, np.newaxis, :] * alpha, axis=2) * dt)))

    # Cost decomposition: J(u) = J_1(v) + J_2(alpha)
    J1 = compute_cost_J1(y, v, bar_Q, bar_S, R, bar_zeta, varpi, bar_Q_T, dt)
    J2 = compute_cost_J2(z, alpha, Q, S, R, Q_T, dt)
    J_total = compute_cost_original(x_orig, u, m_x, coeffs["H"],
                                    Q, S, R, coeffs["zeta"], varpi, Q_T, dt)
    cost_decomp_error = float(np.abs(J_total - J1 - J2))

    return {
        "state_recon_error":   diag["state_recon_error"],
        "control_recon_error": diag["control_recon_error"],
        "cond_mean_error":     cond_mean_error,
        "orthogonality":       orth,
        "cost_decomp_error":   cost_decomp_error,
        "J_total":             J_total,
        "J1":                  J1,
        "J2":                  J2,
        # internal for plotting
        "_y": y, "_z": z, "_v": v, "_alpha": alpha, "_t_grid": t_grid,
    }


def _convergence_analysis(cfg_base, n_list, n_outer_list):
    """Convergence study over grids of N and n_outer values."""
    results = {}
    for N in n_list:
        for n_outer in n_outer_list:
            cfg_c = ScenarioConfig(
                T=cfg_base.T, n=cfg_base.n, d=cfg_base.d,
                N=N, n_outer=n_outer, n_inner=cfg_base.n_inner,
                seed=cfg_base.seed, delta_R=cfg_base.delta_R,
                eps_Q=cfg_base.eps_Q, kappa=cfg_base.kappa,
                sigma0=cfg_base.sigma0, H_scale=cfg_base.H_scale,
                F_scale=cfg_base.F_scale, D_scale=cfg_base.D_scale,
                D0_scale=cfg_base.D0_scale,
            )
            try:
                m = _run_single(cfg_c)
                results[(N, n_outer)] = {k: v for k, v in m.items()
                                         if not k.startswith("_")}
            except Exception as exc:
                results[(N, n_outer)] = {"error": str(exc)}
    return results


def _save_residuals_csv(results, save_dir):
    row = {k: v for k, v in results.items()
           if np.isscalar(v) and not k.startswith("_")}
    pd.DataFrame([row]).to_csv(os.path.join(save_dir, "exp1_residuals.csv"), index=False)


def _save_convergence_plot(conv_results, save_dir):
    fig, ax = plt.subplots(figsize=(7, 4))
    n_outer_vals = sorted({k[1] for k in conv_results})
    n_vals = sorted({k[0] for k in conv_results})
    markers = ["o", "s", "^", "D"]
    for idx, n_outer in enumerate(n_outer_vals):
        errs, valid_n = [], []
        for N in n_vals:
            key = (N, n_outer)
            if key in conv_results and "cost_decomp_error" in conv_results[key]:
                errs.append(conv_results[key]["cost_decomp_error"])
                valid_n.append(N)
        if valid_n:
            ax.plot(valid_n, errs, marker=markers[idx % len(markers)],
                    label=f"n_outer={n_outer}")
    ax.set_xlabel("N (time steps)")
    ax.set_ylabel("|J - J1 - J2|")
    ax.set_title("Exp 1 — Cost-splitting convergence")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "exp1_convergence.png"), dpi=120)
    plt.close(fig)


def _save_trajectory_plot(t_grid, y, z, v, alpha, save_dir):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    y0 = y[0]; z0 = z[0, 0]
    axes[0].plot(t_grid, y0, label="y (P1)")
    axes[0].plot(t_grid, z0, label="z (P2)")
    axes[0].plot(t_grid, y0 + z0, "--", label="x = y+z")
    axes[0].set_xlabel("t"); axes[0].set_title("State trajectories")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)

    t_c = t_grid[: len(t_grid) - 1]
    v0 = v[0]; a0 = alpha[0, 0]
    axes[1].plot(t_c, v0, label="v (F^0-adapted)")
    axes[1].plot(t_c, a0, label="alpha (idio.)")
    axes[1].plot(t_c, v0 + a0, "--", label="u = v+alpha")
    axes[1].set_xlabel("t"); axes[1].set_title("Control trajectories")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3)

    alpha_cm = alpha[0].mean(axis=0)
    axes[2].plot(t_c, alpha_cm, label="E[alpha|F^0] (sample)")
    axes[2].axhline(0, color="k", linestyle="--", alpha=0.5)
    axes[2].set_xlabel("t"); axes[2].set_title("Cond. mean constraint")
    axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.3)

    fig.suptitle("Exp 1 — Sample trajectories")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "exp1_trajectories.png"), dpi=120)
    plt.close(fig)


def run_exp1(cfg=None, save_dir="results"):
    """
    Run Experiment 1: decomposition and cost-splitting validation.

    Constructs arbitrary admissible (v, alpha), simulates decomposed and
    original states, and numerically checks the identity J(u) = J_1(v) + J_2(alpha).

    Parameters
    ----------
    cfg      : ScenarioConfig, optional
    save_dir : str

    Returns
    -------
    dict — all computed metrics and convergence results.
    """
    if cfg is None:
        cfg = DEFAULT_CFG
    os.makedirs(save_dir, exist_ok=True)

    results = _run_single(cfg)

    conv_results = _convergence_analysis(cfg, n_list=[50, 100, 200],
                                         n_outer_list=[100, 200])
    results["convergence"] = conv_results

    _save_residuals_csv(results, save_dir)
    _save_convergence_plot(conv_results, save_dir)
    _save_trajectory_plot(results["_t_grid"], results["_y"], results["_z"],
                          results["_v"], results["_alpha"], save_dir)

    print("Exp 1 results:")
    for key in ("state_recon_error", "control_recon_error", "cond_mean_error",
                "orthogonality", "cost_decomp_error", "J_total", "J1", "J2"):
        print(f"  {key}: {results.get(key, float('nan')):.6e}")

    return {k: v for k, v in results.items() if not k.startswith("_")}


if __name__ == "__main__":
    run_exp1()
