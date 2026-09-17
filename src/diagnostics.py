"""
Diagnostics for McKean-Vlasov LQ decomposition validation.

Computes:
- Original cost J(u) from the full McKean-Vlasov cost functional
- Decomposition residuals and errors
- Conditional mean constraint violations
- Orthogonality errors
- Cost decomposition identity check
"""

import numpy as np


# ---------------------------------------------------------------------------
# Cost computation
# ---------------------------------------------------------------------------

def compute_cost_original(x: np.ndarray,
                           u: np.ndarray,
                           m: np.ndarray,
                           H: float,
                           Q: np.ndarray,
                           S: np.ndarray,
                           R: np.ndarray,
                           zeta: np.ndarray,
                           varpi: np.ndarray,
                           Q_T: np.ndarray,
                           dt: float) -> float:
    """
    Compute the original McKean-Vlasov cost J(u).

    J = 0.5 * E[int_0^T {(x-H*m)^T*Q*(x-H*m) + 2*(x-H*m)^T*S*u
                          + u^T*R*u + 2*zeta^T*(x-H*m) + 2*varpi^T*u} dt
                + (x_T - H*m_T)^T * Q_T * (x_T - H*m_T)]

    Scalar n=d=1 case.  The expectation is the average over all
    (n_outer, n_inner) paths.

    Parameters
    ----------
    x      : ndarray, shape (n_outer, n_inner, N+1)
    u      : ndarray, shape (n_outer, n_inner, N)
    m      : ndarray, shape (n_outer, N+1)
        Conditional mean E[x_t | F^0_t], estimated by averaging over inner.
    H      : float  — mean-field weight.
    Q, S, R, zeta, varpi : ndarray, shape (n_outer, N+1)
    Q_T    : ndarray, shape (n_outer,)
    dt     : float

    Returns
    -------
    float — scalar cost estimate.
    """
    N = u.shape[2]

    # Tilted state: xi_t = x_t - H * m_t;  shape (n_outer, n_inner, N+1)
    xi = x - H * m[:, np.newaxis, :]

    xi_run = xi[:, :, :N]    # (n_outer, n_inner, N)
    u_run  = u               # (n_outer, n_inner, N)

    # Broadcast coefficient arrays: (n_outer, N+1) -> (n_outer, 1, N)
    Q_run   = Q[:, np.newaxis, :N]
    S_run   = S[:, np.newaxis, :N]
    R_run   = R[:, np.newaxis, :N]
    z_run   = zeta[:, np.newaxis, :N]
    vp_run  = varpi[:, np.newaxis, :N]

    integrand = (Q_run * xi_run ** 2
                 + 2.0 * S_run * xi_run * u_run
                 + R_run * u_run ** 2
                 + 2.0 * z_run * xi_run
                 + 2.0 * vp_run * u_run)

    running  = dt * np.sum(integrand, axis=2)           # (n_outer, n_inner)

    xi_T     = xi[:, :, -1]                             # (n_outer, n_inner)
    terminal = Q_T[:, np.newaxis] * xi_T ** 2          # (n_outer, n_inner)

    return 0.5 * float(np.mean(running + terminal))


# ---------------------------------------------------------------------------
# Conditional mean helper
# ---------------------------------------------------------------------------

def compute_conditional_mean(arr: np.ndarray, inner_axis: int = 1) -> np.ndarray:
    """
    Estimate the conditional expectation by averaging over the inner-path axis.

    Parameters
    ----------
    arr        : ndarray, shape (n_outer, n_inner, N+1)
    inner_axis : int  (default 1)

    Returns
    -------
    ndarray, shape (n_outer, N+1)
    """
    return arr.mean(axis=inner_axis)


# ---------------------------------------------------------------------------
# Decomposition residuals
# ---------------------------------------------------------------------------

def compute_decomposition_residuals(x: np.ndarray,
                                     m_x: np.ndarray,
                                     tilde_x: np.ndarray,
                                     u: np.ndarray,
                                     nu_u: np.ndarray,
                                     tilde_u: np.ndarray,
                                     dt: float) -> dict:
    """
    Compute decomposition quality diagnostics.

    Parameters
    ----------
    x       : ndarray, shape (n_outer, n_inner, N+1)  — original state
    m_x     : ndarray, shape (n_outer, N+1)           — conditional mean of x
    tilde_x : ndarray, shape (n_outer, n_inner, N+1)  — x - m_x (deviation)
    u       : ndarray, shape (n_outer, n_inner, N)    — original control
    nu_u    : ndarray, shape (n_outer, N)             — E[u|F^0] (mean control)
    tilde_u : ndarray, shape (n_outer, n_inner, N)    — u - nu_u (control dev.)
    dt      : float

    Returns
    -------
    dict with keys:
      'state_recon_error'    — E[sup_t |x_t - (m_t + tilde_x_t)|^2]^{1/2}
      'control_recon_error'  — E[int |u_t - (nu_t + tilde_u_t)|^2 dt]^{1/2}
      'cond_mean_constraint' — E[int |E[tilde_u_t|F^0]|^2 dt]^{1/2}
      'orthogonality_error'  — |E[int nu_t * tilde_u_t dt]|
      'cost_decomp_error'    — not computed here; placeholder NaN
    """
    # State reconstruction: x_t should equal m_x_t + tilde_x_t
    recon_state = x - (m_x[:, np.newaxis, :] + tilde_x)  # (n_outer, n_inner, N+1)
    sup_sq = np.max(recon_state ** 2, axis=2)              # (n_outer, n_inner)
    state_recon_error = float(np.sqrt(np.mean(sup_sq)))

    # Control reconstruction: u_t should equal nu_t + tilde_u_t
    recon_ctrl = u - (nu_u[:, np.newaxis, :] + tilde_u)   # (n_outer, n_inner, N)
    ctrl_sq = dt * np.sum(recon_ctrl ** 2, axis=2)         # (n_outer, n_inner)
    control_recon_error = float(np.sqrt(np.mean(ctrl_sq)))

    # Conditional mean constraint: E[tilde_u_t | F^0] should be 0
    cond_mean_tilde_u = tilde_u.mean(axis=1)               # (n_outer, N)
    cm_sq = dt * np.sum(cond_mean_tilde_u ** 2, axis=1)    # (n_outer,)
    cond_mean_constraint = float(np.sqrt(np.mean(cm_sq)))

    # Orthogonality: E[int nu_t * tilde_u_t dt] should be 0
    # nu_u: (n_outer, N);  tilde_u: (n_outer, n_inner, N)
    prod = nu_u[:, np.newaxis, :] * tilde_u                # (n_outer, n_inner, N)
    orth_val = dt * np.sum(prod, axis=2)                   # (n_outer, n_inner)
    orthogonality_error = float(np.abs(np.mean(orth_val)))

    return dict(
        state_recon_error=state_recon_error,
        control_recon_error=control_recon_error,
        cond_mean_constraint=cond_mean_constraint,
        orthogonality_error=orthogonality_error,
        cost_decomp_error=float('nan'),   # filled externally with J - J1 - J2
    )


# ---------------------------------------------------------------------------
# Stationarity residuals
# ---------------------------------------------------------------------------

def compute_stationarity_residuals(R: np.ndarray,
                                    bar_S: np.ndarray,
                                    y: np.ndarray,
                                    B: np.ndarray,
                                    p: np.ndarray,
                                    varpi: np.ndarray,
                                    S: np.ndarray,
                                    z: np.ndarray,
                                    lam: np.ndarray,
                                    dt: float) -> dict:
    """
    Compute L2 norms of first-order optimality residuals.

    Problem 1 stationarity (scalar):
      r1_t = R_t * v*_t + bar_S_t * y*_t + B_t * p_t + varpi_t  (= 0 at opt.)

    Problem 2 stationarity (scalar):
      r2_t = R_t * alpha*_t + S_t * z*_t + B_t * lambda_t        (= 0 at opt.)

    Optimal controls are reconstructed from the adjoint processes:
      v*_t     = -R^{-1}*(B*p + bar_S*y + varpi)
      alpha*_t = -R^{-1}*(B*lam + S*z)

    Parameters
    ----------
    R, bar_S, B, varpi : ndarray, shape (n_outer, N+1)
    y, p   : ndarray, shape (n_outer, N+1)
    S      : ndarray, shape (n_outer, N+1)
    z, lam : ndarray, shape (n_outer, n_inner, N+1)
    dt     : float

    Returns
    -------
    dict with keys:
      'r1_norm' — ||r1||_{L2} for Problem 1
      'r2_norm' — ||r2||_{L2} for Problem 2
    """
    N_run = y.shape[1] - 1  # number of time steps

    # --- Problem 1 residual ---
    v_star = -(B[:, :N_run] * p[:, :N_run]
               + bar_S[:, :N_run] * y[:, :N_run]
               + varpi[:, :N_run]) / R[:, :N_run]              # (n_outer, N)

    r1 = (R[:, :N_run] * v_star
          + bar_S[:, :N_run] * y[:, :N_run]
          + B[:, :N_run] * p[:, :N_run]
          + varpi[:, :N_run])                                   # (n_outer, N)

    r1_sq = dt * np.sum(r1 ** 2, axis=1)                       # (n_outer,)
    r1_norm = float(np.sqrt(np.mean(r1_sq)))

    # --- Problem 2 residual ---
    # z, lam: (n_outer, n_inner, N+1)
    z_run   = z[:, :, :N_run]    # (n_outer, n_inner, N)
    lam_run = lam[:, :, :N_run]

    # Broadcast R, S, B over inner paths
    R_bc  = R[:, np.newaxis, :N_run]
    S_bc  = S[:, np.newaxis, :N_run]
    B_bc  = B[:, np.newaxis, :N_run]

    alpha_star = -(B_bc * lam_run + S_bc * z_run) / R_bc      # (n_outer, n_inner, N)
    r2 = R_bc * alpha_star + S_bc * z_run + B_bc * lam_run    # (n_outer, n_inner, N)

    r2_sq = dt * np.sum(r2 ** 2, axis=2)                       # (n_outer, n_inner)
    r2_norm = float(np.sqrt(np.mean(r2_sq)))

    return dict(r1_norm=r1_norm, r2_norm=r2_norm)


# ---------------------------------------------------------------------------
# Perturbation cost ray
# ---------------------------------------------------------------------------

def compute_perturbation_cost_ray(u_star: np.ndarray,
                                   eta: np.ndarray,
                                   mu_grid: np.ndarray,
                                   cost_fn) -> np.ndarray:
    """
    Evaluate the cost along the perturbation ray u_star + mu * eta.

    Parameters
    ----------
    u_star   : ndarray — baseline optimal control.
    eta      : ndarray — perturbation direction (same shape as u_star).
    mu_grid  : 1-D ndarray — perturbation magnitudes.
    cost_fn  : callable(u) -> float — cost functional.

    Returns
    -------
    costs : ndarray, shape (len(mu_grid),)
        Cost value for each mu in mu_grid.
    """
    costs = np.empty(len(mu_grid), dtype=np.float64)
    for i, mu in enumerate(mu_grid):
        costs[i] = cost_fn(u_star + mu * eta)
    return costs
