"""
Solver for Problem 1: common-noise-adapted LQ control.

Problem 1:
  dy_t = [(A_t+F_t)*y_t + B_t*v_t + b_t] dt + D0_t * dW_t^0
  y_0  = E[xi]

  J_1(v) = 0.5 * E[int_0^T {y_t^T*bar_Q_t*y_t + 2*y_t^T*bar_S_t*v_t
               + 2*bar_zeta_t^T*y_t + 2*varpi_t^T*v_t + v_t^T*R_t*v_t} dt
             + y_T^T * bar_Q_T * y_T]

The optimal control is:
  v*_t = -R_t^{-1} * ((L_t*B_t + bar_S_t)*y_t + B_t*ell_t + varpi_t)

where L solves the mean Riccati ODE and ell solves the affine backward ODE.
"""

import numpy as np
from .riccati_solver import solve_mean_riccati, solve_affine_bsde


def solve_problem1(coeffs: dict,
                   derived: dict,
                   dW0: np.ndarray,
                   y0: np.ndarray,
                   dt: float) -> dict:
    """
    Solve Problem 1 via backward Riccati + affine BSDE + forward simulation.

    Parameters
    ----------
    coeffs : dict
        Output of generate_coefficients (keys: A, F, B, S, Q, R, D, D0, b,
        zeta, varpi, Q_T, H).
    derived : dict
        Output of compute_derived_coefficients (keys: bar_Q, bar_S, bar_zeta,
        bar_Q_T).
    dW0 : ndarray, shape (n_outer, N)
        Common Brownian increments.
    y0  : ndarray, shape (n_outer,)
        Initial condition (E[xi] for each outer path, typically constant).
    dt  : float
        Time step size.

    Returns
    -------
    dict with keys:
      'y'   — optimal state trajectory, shape (n_outer, N+1)
      'v'   — optimal control,          shape (n_outer, N)
      'L'   — mean Riccati solution,    shape (n_outer, N+1)
      'ell' — affine BSDE solution,     shape (n_outer, N+1)
      'J1'  — optimal cost (scalar)
    """
    A = coeffs['A']
    F = coeffs['F']
    B = coeffs['B']
    b = coeffs['b']
    R = coeffs['R']
    D0 = coeffs['D0']
    varpi = coeffs['varpi']

    bar_Q = derived['bar_Q']
    bar_S = derived['bar_S']
    bar_zeta = derived['bar_zeta']
    bar_Q_T = derived['bar_Q_T']

    n_outer, Np1 = A.shape
    N = Np1 - 1

    # --- Backward pass ---
    L = solve_mean_riccati(A, F, B, bar_Q, bar_S, R, bar_Q_T, dt)
    ell = solve_affine_bsde(A, F, B, L, bar_S, varpi, bar_zeta, b, R, dt)

    # --- Forward pass: state simulation with feedback control ---
    y = np.empty((n_outer, N + 1), dtype=np.float64)
    v = np.empty((n_outer, N), dtype=np.float64)
    y[:, 0] = y0

    for k in range(N):
        LB_bar_S = L[:, k] * B[:, k] + bar_S[:, k]
        v[:, k] = -(LB_bar_S * y[:, k] + B[:, k] * ell[:, k] + varpi[:, k]) / R[:, k]

        AF = A[:, k] + F[:, k]
        drift = AF * y[:, k] + B[:, k] * v[:, k] + b[:, k]
        y[:, k + 1] = y[:, k] + dt * drift + D0[:, k] * dW0[:, k]

    J1 = compute_cost_J1(y, v, bar_Q, bar_S, R, bar_zeta, varpi, bar_Q_T, dt)

    return dict(y=y, v=v, L=L, ell=ell, J1=J1)


def compute_cost_J1(y: np.ndarray,
                    v: np.ndarray,
                    bar_Q: np.ndarray,
                    bar_S: np.ndarray,
                    R: np.ndarray,
                    bar_zeta: np.ndarray,
                    varpi: np.ndarray,
                    bar_Q_T: np.ndarray,
                    dt: float) -> float:
    """
    Compute the Problem 1 cost functional J_1(v).

    J_1 = 0.5 * E[int_0^T {bar_Q*y^2 + 2*bar_S*y*v + 2*bar_zeta*y
                            + 2*varpi*v + R*v^2} dt  +  bar_Q_T*y_T^2]

    The integral is approximated by the left-endpoint rule over k=0,...,N-1.
    The expectation is the average over n_outer paths.

    Parameters
    ----------
    y       : ndarray, shape (n_outer, N+1)
    v       : ndarray, shape (n_outer, N)
    bar_Q, bar_S, R, bar_zeta, varpi : ndarray, shape (n_outer, N+1)
    bar_Q_T : ndarray, shape (n_outer,)
    dt      : float

    Returns
    -------
    float — scalar cost estimate.
    """
    # Running cost evaluated at k = 0, ..., N-1
    y_run = y[:, :v.shape[1]]    # (n_outer, N)
    Q_run = bar_Q[:, :v.shape[1]]
    S_run = bar_S[:, :v.shape[1]]
    R_run = R[:, :v.shape[1]]
    zeta_run = bar_zeta[:, :v.shape[1]]
    varpi_run = varpi[:, :v.shape[1]]

    integrand = (Q_run * y_run ** 2
                 + 2.0 * S_run * y_run * v
                 + 2.0 * zeta_run * y_run
                 + 2.0 * varpi_run * v
                 + R_run * v ** 2)

    running = dt * np.sum(integrand, axis=1)      # (n_outer,)
    terminal = bar_Q_T * y[:, -1] ** 2            # (n_outer,)

    return 0.5 * float(np.mean(running + terminal))
