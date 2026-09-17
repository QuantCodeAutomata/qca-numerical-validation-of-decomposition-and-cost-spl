"""
Exp 2: Optimal control reconstruction and first-order verification.

Solves Problem 1 and Problem 2 independently to get optimal controls v*, alpha*.
Reconstitutes u* = v* + alpha* and verifies:
1. u* is admissible for original problem
2. First-order stationarity conditions vanish at u*
3. Cost gaps J(u) - J(u*) >= 0 for random admissible competitors
4. Second-order consistency: cost is convex along perturbation rays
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
from src.simulate import generate_brownian_increments, simulate_state_original
from src.lq_problem1 import solve_problem1, compute_cost_J1
from src.lq_problem2 import solve_problem2, compute_cost_J2
from src.diagnostics import (
    compute_cost_original, compute_stationarity_residuals,
    compute_perturbation_cost_ray,
)

DEFAULT_CFG = ScenarioConfig(
    T=1.0, n=1, d=1, N=100, n_outer=200, n_inner=100, seed=42,
    delta_R=0.5, eps_Q=0.1, kappa=1.0, sigma0=0.3, H_scale=0.3, F_scale=0.2,
    D_scale=0.5, D0_scale=0.3,
)


def _setup(cfg):
    """Generate all shared inputs for a given ScenarioConfig."""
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


def _build_competitor(cfg, dW, coeffs, dt, seed_offset):
    """Build a random admissible competitor control (v_c, alpha_c)."""
    rng = np.random.default_rng(cfg.seed + seed_offset)
    t_vals = np.linspace(0.0, cfg.T, cfg.N + 1)[: cfg.N]
    amp = rng.uniform(0.1, 0.8)
    phase = rng.uniform(0.0, np.pi)
    v_c = amp * np.cos(phase + np.pi * t_vals) * coeffs["D0"][:, : cfg.N]
    G = rng.uniform(0.05, 0.3)
    alpha_raw = G * dW / np.sqrt(dt)
    alpha_c = alpha_raw - alpha_raw.mean(axis=1, keepdims=True)
    return v_c, alpha_c


def _run_single(cfg):
    """Execute one optimality verification run. Returns dict of metrics."""
    dt, t_grid, dW0, dW, coeffs, derived, y0, z0 = _setup(cfg)
    A = coeffs["A"]; F = coeffs["F"]; B = coeffs["B"]; b = coeffs["b"]
    Q = coeffs["Q"]; S = coeffs["S"]; R = coeffs["R"]; D = coeffs["D"]
    D0 = coeffs["D0"]; zeta = coeffs["zeta"]; varpi = coeffs["varpi"]
    Q_T = coeffs["Q_T"]; H = coeffs["H"]
    bar_S = derived["bar_S"]

    sol1 = solve_problem1(coeffs, derived, dW0, y0, dt)
    v_star = sol1["v"]; y_star = sol1["y"]; L = sol1["L"]; ell = sol1["ell"]

    sol2 = solve_problem2(coeffs, None, dW, z0, dt)
    alpha_star = sol2["alpha"]; z_star = sol2["z"]; Pi = sol2["Pi"]

    u_star = v_star[:, np.newaxis, :] + alpha_star
    x0_sim = np.zeros((cfg.n_outer, cfg.n_inner))
    x_star = simulate_state_original(x0_sim, u_star, A, F, B, b, D, D0, dW, dW0, dt)
    m_star = x_star.mean(axis=1)

    J1_star = sol1["J1"]
    J2_star = sol2["J2"]
    J_star = compute_cost_original(x_star, u_star, m_star, H, Q, S, R, zeta, varpi, Q_T, dt)
    cost_split_error = float(np.abs(J_star - J1_star - J2_star))

    p_star = L * y_star + ell
    lam_star = Pi[:, np.newaxis, :] * z_star
    stat = compute_stationarity_residuals(R, bar_S, y_star, B, p_star, varpi, S, z_star, lam_star, dt)
    r1_norm = float(stat["r1_norm"])
    r2_norm = float(stat["r2_norm"])

    cost_gaps = []
    for k in range(5):
        v_c, alpha_c = _build_competitor(cfg, dW, coeffs, dt, seed_offset=k + 1)
        u_c = v_c[:, np.newaxis, :] + alpha_c
        x_c = simulate_state_original(x0_sim, u_c, A, F, B, b, D, D0, dW, dW0, dt)
        m_c = x_c.mean(axis=1)
        J_c = compute_cost_original(x_c, u_c, m_c, H, Q, S, R, zeta, varpi, Q_T, dt)
        cost_gaps.append(float(J_c - J_star))

    return {
        "J_star": J_star, "J1_star": J1_star, "J2_star": J2_star,
        "cost_split_error": cost_split_error,
        "r1_norm": r1_norm, "r2_norm": r2_norm,
        "min_cost_gap": float(np.min(cost_gaps)),
        "all_gaps_nonneg": bool(np.all(np.array(cost_gaps) >= -1e-6)),
        "cost_gaps": cost_gaps,
        "_cfg": cfg, "_coeffs": coeffs, "_derived": derived,
        "_v_star": v_star, "_alpha_star": alpha_star,
        "_dW0": dW0, "_dW": dW, "_dt": dt,
        "_A": A, "_F": F, "_B": B, "_b": b,
        "_D": D, "_D0": D0, "_Q": Q, "_S": S, "_R": R,
        "_zeta": zeta, "_varpi": varpi, "_Q_T": Q_T,
    }


def _convergence_analysis(cfg_base, n_list):
    """Convergence study over N values."""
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


def _save_summary_csv(results, save_dir):
    keys = ("J_star", "J1_star", "J2_star", "cost_split_error",
            "r1_norm", "r2_norm", "min_cost_gap", "all_gaps_nonneg")
    row = {k: results.get(k, float("nan")) for k in keys}
    for i, gap in enumerate(results.get("cost_gaps", [])):
        row[f"gap_competitor_{i+1}"] = gap
    pd.DataFrame([row]).to_csv(os.path.join(save_dir, "exp2_summary.csv"), index=False)


def _save_perturbation_plot(results, save_dir):
    """Plot J(u* + mu*eta) vs mu to verify convexity."""
    cfg = results["_cfg"]; dt = results["_dt"]
    v_star = results["_v_star"]; alpha_star = results["_alpha_star"]
    u_star = v_star[:, np.newaxis, :] + alpha_star
    dW = results["_dW"]; dW0 = results["_dW0"]
    A = results["_A"]; F = results["_F"]; B = results["_B"]; b = results["_b"]
    D = results["_D"]; D0_a = results["_D0"]
    Q = results["_Q"]; S = results["_S"]; R = results["_R"]
    zeta = results["_zeta"]; varpi = results["_varpi"]; Q_T = results["_Q_T"]
    H = results["_coeffs"]["H"]

    rng = np.random.default_rng(cfg.seed + 100)
    t_vals = np.linspace(0.0, cfg.T, cfg.N + 1)[: cfg.N]
    v_eta = rng.uniform(0.1, 0.5) * np.cos(np.pi * t_vals) * results["_coeffs"]["D0"][:, : cfg.N]
    alpha_eta_raw = 0.2 * dW / np.sqrt(dt)
    alpha_eta = alpha_eta_raw - alpha_eta_raw.mean(axis=1, keepdims=True)
    eta = v_eta[:, np.newaxis, :] + alpha_eta

    x0_sim = np.zeros((cfg.n_outer, cfg.n_inner))
    mu_vals = np.array([-0.5, -0.25, 0.0, 0.25, 0.5])

    def cost_fn(u):
        x = simulate_state_original(x0_sim, u, A, F, B, b, D, D0_a, dW, dW0, dt)
        m = x.mean(axis=1)
        return compute_cost_original(x, u, m, H, Q, S, R, zeta, varpi, Q_T, dt)

    costs = compute_perturbation_cost_ray(u_star, eta, mu_vals, cost_fn)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(mu_vals, costs, "o-", label="J(u* + μη)")
    ax.axvline(0, color="k", linestyle="--", alpha=0.4)
    ax.set_xlabel("μ"); ax.set_ylabel("Cost J")
    ax.set_title("Exp 2 — Cost along perturbation ray (convexity check)")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "exp2_perturbation.png"), dpi=120)
    plt.close(fig)


def _save_convergence_plot(conv_results, save_dir):
    n_vals = sorted(conv_results.keys())
    r1 = [conv_results[N].get("r1_norm", float("nan")) for N in n_vals]
    r2 = [conv_results[N].get("r2_norm", float("nan")) for N in n_vals]
    sp = [conv_results[N].get("cost_split_error", float("nan")) for N in n_vals]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(n_vals, r1, "o-", label="‖r₁‖")
    axes[0].plot(n_vals, r2, "s-", label="‖r₂‖")
    axes[0].set_xlabel("N"); axes[0].set_ylabel("Residual norm")
    axes[0].set_title("Stationarity residuals vs N")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].plot(n_vals, sp, "o-", color="tab:green", label="|J − J1 − J2|")
    axes[1].set_xlabel("N"); axes[1].set_ylabel("Error")
    axes[1].set_title("Cost split error vs N")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)
    fig.suptitle("Exp 2 — Convergence under time refinement")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "exp2_convergence.png"), dpi=120)
    plt.close(fig)


def run_exp2(cfg=None, save_dir="results"):
    """
    Run Experiment 2: optimal control reconstruction and first-order verification.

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
    _save_summary_csv(results, save_dir)
    _save_perturbation_plot(results, save_dir)
    _save_convergence_plot(conv_results, save_dir)
    print("Exp 2 results:")
    for key in ("J_star", "J1_star", "J2_star", "cost_split_error",
                "r1_norm", "r2_norm", "min_cost_gap", "all_gaps_nonneg"):
        print(f"  {key}: {results.get(key)}")
    return {k: v for k, v in results.items() if not k.startswith("_")}


if __name__ == "__main__":
    run_exp2()
