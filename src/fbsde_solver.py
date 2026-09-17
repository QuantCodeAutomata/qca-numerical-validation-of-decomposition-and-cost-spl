"""
Direct forward-backward SDE solver via backward induction.

Provides an independent implementation path separate from the Riccati route.
For linear FBSDEs, uses the decoupling structure:
  p_t  = L_t  * y_t  + ell_t   (Problem 1)
  lambda_t = Pi_t * z_t         (Problem 2)
and solves the coupled system directly.
"""

import numpy as np
from .riccati_solver import solve_mean_riccati, solve_affine_bsde


def solve_fbsde_problem1_direct(A: np.ndarray,
                                 F: np.ndarray,
                                 B: np.ndarray,
                                 bar_Q: np.ndarray,
                                 bar_S: np.ndarray,
                                 bar_zeta: np.ndarray,
                                 varpi: np.ndarray,
                                 b: np.ndarray,
                                 R: np.ndarray,
                                 D0: np.ndarray,
                                 dW0: np.ndarray,
                                 y0: np.ndarray,
                                 dt: float) -> tuple:
    """
    Solve the closed linear FBSDE for Problem 1 via Riccati decoupling.

    Decoupling ansatz: p_t = L_t * y_t + ell_t.

    Forward SDE (after substituting optimal v*):
      dy_t = [(A+F - B*(L*B+bar_S)/R)*y_t
              - B*(B*ell + varpi)/R + b] dt + D0*dW0_t

    Optimal control:
      v*_t = -R^{-1} * ((L*B + bar_S)*y_t + B*ell_t + varpi_t)

    Adjoint recovered from decoupling:
      p_t = L_t * y_t + ell_t

    Parameters
    ----------
    A, F, B, bar_Q, bar_S, bar_zeta, varpi, b, R, D0 : ndarray, shape (n_outer, N+1)
    dW0 : ndarray, shape (n_outer, N)
    y0  : ndarray, shape (n_outer,)  — initial state of y.
    dt  : float

    Returns
    -------
    y       : ndarray, shape (n_outer, N+1)
    p       : ndarray, shape (n_outer, N+1)  — adjoint process
    v_star  : ndarray, shape (n_outer, N)    — optimal control
    """
    n_outer, Np1 = A.shape
    N = Np1 - 1

    # Step 1: solve backward Riccati and affine BSDE
    bar_Q_T = bar_Q[:, -1].copy()
    L = solve_mean_riccati(A, F, B, bar_Q, bar_S, R, bar_Q_T, dt)
    ell = solve_affine_bsde(A, F, B, L, bar_S, varpi, bar_zeta, b, R, dt)

    # Step 2: forward simulation of y with closed-loop feedback
    y = np.empty((n_outer, N + 1), dtype=np.float64)
    y[:, 0] = y0
    v_star = np.empty((n_outer, N), dtype=np.float64)

    for k in range(N):
        LB_bar_S = L[:, k] * B[:, k] + bar_S[:, k]
        v_star[:, k] = -(LB_bar_S * y[:, k] + B[:, k] * ell[:, k] + varpi[:, k]) / R[:, k]

        AF = A[:, k] + F[:, k]
        cl_drift = AF - B[:, k] * LB_bar_S / R[:, k]
        source = -(B[:, k] ** 2 * ell[:, k] + B[:, k] * varpi[:, k]) / R[:, k] + b[:, k]
        drift = cl_drift * y[:, k] + source
        y[:, k + 1] = y[:, k] + dt * drift + D0[:, k] * dW0[:, k]

    # Step 3: recover adjoint from decoupling
    p = L * y + ell   # shape (n_outer, N+1)

    return y, p, v_star


def solve_fbsde_problem2_direct(A: np.ndarray,
                                 B: np.ndarray,
                                 Q: np.ndarray,
                                 S: np.ndarray,
                                 R: np.ndarray,
                                 D: np.ndarray,
                                 dW: np.ndarray,
                                 z0: np.ndarray,
                                 Pi_t: np.ndarray,
                                 dt: float) -> tuple:
    """
    Solve the closed linear FBSDE for Problem 2 via Riccati decoupling.

    Decoupling ansatz: lambda_t = Pi_t * z_t.

    Forward SDE (after substituting optimal alpha*):
      dz_t = [(A - B*(S + B*Pi)/R)*z_t] dt + D*dW_t

    Optimal control:
      alpha*_t = -R^{-1} * (S + B*Pi_t) * z_t

    Adjoint recovered from decoupling:
      lambda_t = Pi_t * z_t

    Parameters
    ----------
    A, B, Q, S, R, D : ndarray, shape (n_outer, N+1)
    dW   : ndarray, shape (n_outer, n_inner, N)
    z0   : ndarray, shape (n_outer, n_inner)   — initial deviation.
    Pi_t : ndarray, shape (n_outer, N+1)       — pre-solved deviation Riccati.
    dt   : float

    Returns
    -------
    z          : ndarray, shape (n_outer, n_inner, N+1)
    lam        : ndarray, shape (n_outer, n_inner, N+1)  — adjoint process
    alpha_star : ndarray, shape (n_outer, n_inner, N)    — optimal control
    """
    n_outer, n_inner, N = dW.shape

    z = np.empty((n_outer, n_inner, N + 1), dtype=np.float64)
    z[:, :, 0] = z0
    alpha_star = np.empty((n_outer, n_inner, N), dtype=np.float64)

    for k in range(N):
        # Closed-loop gain: R^{-1}*(S + B*Pi)  — shape (n_outer,)
        gain = (S[:, k] + B[:, k] * Pi_t[:, k]) / R[:, k]
        # Broadcast gain over inner paths: (n_outer,) -> (n_outer, n_inner)
        alpha_star[:, :, k] = -gain[:, np.newaxis] * z[:, :, k]

        cl_drift = A[:, k] - B[:, k] * gain   # (n_outer,)
        drift = cl_drift[:, np.newaxis] * z[:, :, k]
        diffusion = D[:, k, np.newaxis] * dW[:, :, k]
        z[:, :, k + 1] = z[:, :, k] + dt * drift + diffusion

    # Recover adjoint via decoupling: lambda = Pi * z
    lam = Pi_t[:, :, np.newaxis].transpose(0, 2, 1)  # won't work directly
    # Pi_t shape: (n_outer, N+1); z shape: (n_outer, n_inner, N+1)
    # lambda[i, j, k] = Pi_t[i, k] * z[i, j, k]
    lam = Pi_t[:, np.newaxis, :] * z   # (n_outer, n_inner, N+1)

    return z, lam, alpha_star
