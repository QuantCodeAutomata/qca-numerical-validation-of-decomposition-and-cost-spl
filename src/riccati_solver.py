"""
Pathwise backward Riccati equation solvers for LQ control.

For a given W^0 realization, all F^0-adapted coefficients become deterministic
functions of time, so stochastic Riccati equations reduce to backward ODEs.

All solvers operate in the scalar n=d=1 case and return arrays of shape
(n_outer, N+1).  Time index k=N is the terminal time T; k=0 is time 0.
Backward Euler stepping: Pi[k] = Pi[k+1] + dt * f(Pi[k+1], coefficients at k+1).
"""

import numpy as np


def _riccati_rhs_scalar(P: np.ndarray,
                         A_cl: np.ndarray,
                         B_sq_over_R: np.ndarray,
                         Q_tilde: np.ndarray) -> np.ndarray:
    """
    Scalar Riccati right-hand side (the expression inside the minus sign).

    f(P) = 2*A_cl*P - P^2 * (B^2/R) + Q_tilde
    where A_cl = A - B*S/R  and  Q_tilde = Q - S^2/R.
    """
    return 2.0 * A_cl * P - P ** 2 * B_sq_over_R + Q_tilde


def solve_deviation_riccati(A: np.ndarray,
                             B: np.ndarray,
                             Q: np.ndarray,
                             S: np.ndarray,
                             R: np.ndarray,
                             Q_T: np.ndarray,
                             dt: float) -> np.ndarray:
    """
    Solve the backward Riccati ODE for Problem 2 (deviation control).

    ODE (scalar, n=d=1):
      dPi/dt = -[2*(A - B*S/R)*Pi - Pi^2*(B^2/R) + Q - S^2/R]
    Terminal condition: Pi[:, N] = Q_T

    Backward Euler: Pi[k] = Pi[k+1] + dt * f(Pi[k+1], t_{k+1})

    Parameters
    ----------
    A, B, Q, S, R : ndarray, shape (n_outer, N+1)
    Q_T : ndarray, shape (n_outer,)
        Terminal cost coefficient.
    dt : float

    Returns
    -------
    Pi : ndarray, shape (n_outer, N+1)
        Pi >= 0 enforced after each step.
    """
    n_outer, Np1 = A.shape
    N = Np1 - 1
    Pi = np.empty((n_outer, N + 1), dtype=np.float64)
    Pi[:, N] = Q_T

    for k in range(N - 1, -1, -1):
        A_cl = A[:, k + 1] - B[:, k + 1] * S[:, k + 1] / R[:, k + 1]
        B2R = B[:, k + 1] ** 2 / R[:, k + 1]
        Qtilde = Q[:, k + 1] - S[:, k + 1] ** 2 / R[:, k + 1]
        f_val = _riccati_rhs_scalar(Pi[:, k + 1], A_cl, B2R, Qtilde)
        Pi[:, k] = Pi[:, k + 1] + dt * f_val
        Pi[:, k] = np.clip(Pi[:, k], 0.0, None)   # enforce PSD

    return Pi


def solve_mean_riccati(A: np.ndarray,
                        F: np.ndarray,
                        B: np.ndarray,
                        bar_Q: np.ndarray,
                        bar_S: np.ndarray,
                        R: np.ndarray,
                        bar_Q_T: np.ndarray,
                        dt: float) -> np.ndarray:
    """
    Solve the backward Riccati ODE for Problem 1 (mean / common-noise control).

    Same structure as the deviation Riccati but replacing:
      A -> A + F
      Q -> bar_Q
      S -> bar_S

    ODE (scalar, n=d=1):
      dL/dt = -[2*(A+F - B*bar_S/R)*L - L^2*(B^2/R) + bar_Q - bar_S^2/R]
    Terminal condition: L[:, N] = bar_Q_T

    Parameters
    ----------
    A, F, B, bar_Q, bar_S, R : ndarray, shape (n_outer, N+1)
    bar_Q_T : ndarray, shape (n_outer,)
    dt : float

    Returns
    -------
    L : ndarray, shape (n_outer, N+1)
    """
    n_outer, Np1 = A.shape
    N = Np1 - 1
    L = np.empty((n_outer, N + 1), dtype=np.float64)
    L[:, N] = bar_Q_T

    for k in range(N - 1, -1, -1):
        AF = A[:, k + 1] + F[:, k + 1]
        A_cl = AF - B[:, k + 1] * bar_S[:, k + 1] / R[:, k + 1]
        B2R = B[:, k + 1] ** 2 / R[:, k + 1]
        Qtilde = bar_Q[:, k + 1] - bar_S[:, k + 1] ** 2 / R[:, k + 1]
        f_val = _riccati_rhs_scalar(L[:, k + 1], A_cl, B2R, Qtilde)
        L[:, k] = L[:, k + 1] + dt * f_val
        L[:, k] = np.clip(L[:, k], 0.0, None)

    return L


def solve_affine_bsde(A: np.ndarray,
                       F: np.ndarray,
                       B: np.ndarray,
                       L: np.ndarray,
                       bar_S: np.ndarray,
                       varpi: np.ndarray,
                       bar_zeta: np.ndarray,
                       b: np.ndarray,
                       R: np.ndarray,
                       dt: float) -> np.ndarray:
    """
    Solve the backward linear ODE for the affine term ell in Problem 1.

    ODE (scalar, n=d=1):
      d(ell)/dt = -[(A+F - B*(L*B + bar_S)/R)*ell
                    - (L*B + bar_S)*varpi/R
                    + bar_zeta + L*b]
    Terminal condition: ell[:, N] = 0

    Backward Euler: ell[k] = ell[k+1] + dt * f(ell[k+1], t_{k+1})

    Parameters
    ----------
    A, F, B, L, bar_S, varpi, bar_zeta, b, R : ndarray, shape (n_outer, N+1)
    dt : float

    Returns
    -------
    ell : ndarray, shape (n_outer, N+1)
    """
    n_outer, Np1 = A.shape
    N = Np1 - 1
    ell = np.empty((n_outer, N + 1), dtype=np.float64)
    ell[:, N] = 0.0

    for k in range(N - 1, -1, -1):
        AF = A[:, k + 1] + F[:, k + 1]
        LB_bar_S = L[:, k + 1] * B[:, k + 1] + bar_S[:, k + 1]
        # Closed-loop drift for ell
        drift_coeff = AF - B[:, k + 1] * LB_bar_S / R[:, k + 1]
        # Inhomogeneous source
        source = (- LB_bar_S * varpi[:, k + 1] / R[:, k + 1]
                  + bar_zeta[:, k + 1]
                  + L[:, k + 1] * b[:, k + 1])
        f_val = drift_coeff * ell[:, k + 1] + source
        ell[:, k] = ell[:, k + 1] + dt * f_val

    return ell
