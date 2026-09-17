"""
Solver for Problem 2: deviation control with E[alpha_t|F_t^0]=0.

Problem 2:
  dz_t = [A_t*z_t + B_t*alpha_t] dt + D_t * dW_t
  z_0  = xi - E[xi]

  J_2(alpha) = 0.5 * E[int_0^T {z_t^T*Q_t*z_t + 2*z_t^T*S_t*alpha_t
                    + alpha_t^T*R_t*alpha_t} dt  +  z_T^T*Q_T*z_T]
  subject to E[alpha_t | F_t^0] = 0

The optimal control is:
  alpha*_t = -R_t^{-1} * (S_t + B_t*Pi_t) * z_t

where Pi solves the deviation Riccati ODE.  By construction,
E[alpha*_t | F^0_t] = -R^{-1}*(S + B*Pi)*E[z_t|F^0_t] = 0 since z starts
with zero conditional mean and the SDE preserves this.
"""

import numpy as np
from .riccati_solver import solve_deviation_riccati


def solve_problem2(coeffs: dict,
                   Pi_t: np.ndarray | None,
                   dW: np.ndarray,
                   z0: np.ndarray,
                   dt: float) -> dict:
    """
    Solve Problem 2 via backward Riccati + forward simulation.

    Parameters
    ----------
    coeffs : dict
        Output of generate_coefficients (keys: A, B, Q, S, R, D, Q_T).
    Pi_t : ndarray, shape (n_outer, N+1) or None
        Pre-solved deviation Riccati.  If None, it is computed internally.
    dW : ndarray, shape (n_outer, n_inner, N)
        Idiosyncratic Brownian increments.
    z0 : ndarray, shape (n_outer, n_inner)
        Initial deviation  xi - E[xi].
    dt : float

    Returns
    -------
    dict with keys:
      'z'     — optimal deviation trajectory, shape (n_outer, n_inner, N+1)
      'alpha' — optimal control,              shape (n_outer, n_inner, N)
      'Pi'    — deviation Riccati solution,   shape (n_outer, N+1)
      'J2'    — optimal cost (scalar)
    """
    A = coeffs['A']
    B = coeffs['B']
    Q = coeffs['Q']
    S = coeffs['S']
    R = coeffs['R']
    D = coeffs['D']
    Q_T = coeffs['Q_T']

    n_outer, n_inner, N = dW.shape

    # --- Backward pass: deviation Riccati ---
    if Pi_t is None:
        Pi_t = solve_deviation_riccati(A, B, Q, S, R, Q_T, dt)

    # --- Forward pass: state simulation with feedback control ---
    z = np.empty((n_outer, n_inner, N + 1), dtype=np.float64)
    alpha = np.empty((n_outer, n_inner, N), dtype=np.float64)
    z[:, :, 0] = z0

    for k in range(N):
        # Feedback gain: (S + B*Pi)/R — shape (n_outer,)
        gain = (S[:, k] + B[:, k] * Pi_t[:, k]) / R[:, k]
        # Broadcast to (n_outer, n_inner)
        alpha[:, :, k] = -gain[:, np.newaxis] * z[:, :, k]

        drift = (A[:, k, np.newaxis] * z[:, :, k]
                 + B[:, k, np.newaxis] * alpha[:, :, k])
        diffusion = D[:, k, np.newaxis] * dW[:, :, k]
        z[:, :, k + 1] = z[:, :, k] + dt * drift + diffusion

    J2 = compute_cost_J2(z, alpha, Q, S, R, Q_T, dt)

    return dict(z=z, alpha=alpha, Pi=Pi_t, J2=J2)


def compute_cost_J2(z: np.ndarray,
                    alpha: np.ndarray,
                    Q: np.ndarray,
                    S: np.ndarray,
                    R: np.ndarray,
                    Q_T: np.ndarray,
                    dt: float) -> float:
    """
    Compute the Problem 2 cost functional J_2(alpha).

    J_2 = 0.5 * E[int_0^T {Q*z^2 + 2*S*z*alpha + R*alpha^2} dt  +  Q_T*z_T^2]

    The integral uses the left-endpoint rule over k=0,...,N-1.
    The expectation is the average over both outer and inner paths.

    Parameters
    ----------
    z     : ndarray, shape (n_outer, n_inner, N+1)
    alpha : ndarray, shape (n_outer, n_inner, N)
    Q, S, R : ndarray, shape (n_outer, N+1)
    Q_T   : ndarray, shape (n_outer,)
    dt    : float

    Returns
    -------
    float — scalar cost estimate.
    """
    N = alpha.shape[2]

    # Broadcast Q, S, R from (n_outer, N+1) to (n_outer, 1, N+1)
    Q_run = Q[:, np.newaxis, :N]    # (n_outer, 1, N)
    S_run = S[:, np.newaxis, :N]
    R_run = R[:, np.newaxis, :N]

    z_run = z[:, :, :N]             # (n_outer, n_inner, N)

    integrand = (Q_run * z_run ** 2
                 + 2.0 * S_run * z_run * alpha
                 + R_run * alpha ** 2)

    running = dt * np.sum(integrand, axis=2)          # (n_outer, n_inner)
    terminal = Q_T[:, np.newaxis] * z[:, :, -1] ** 2 # (n_outer, n_inner)

    return 0.5 * float(np.mean(running + terminal))
