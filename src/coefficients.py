"""
Coefficient generation for McKean-Vlasov LQ control problem.

Generates time-varying, common-noise-adapted coefficient processes
A_t, F_t, B_t, S_t, Q_t, R_t, D_t, D0_t, b_t, zeta_t, varpi_t
and static matrix H satisfying structural conditions:
  R_t >= delta * I_d
  Q_t - S_t @ R_t^{-1} @ S_t.T >= 0
  Q_T >= 0
"""

from dataclasses import dataclass, field
import numpy as np

# Internal constants for coefficient formulas
_A0, _A1, _A2 = 0.5, 0.2, 0.1
_MR, _MQ = 0.5, 0.5


@dataclass
class ScenarioConfig:
    T: float = 1.0
    n: int = 1          # state dimension
    d: int = 1          # control dimension
    N: int = 100        # number of time steps
    n_outer: int = 200  # number of W^0 (common noise) paths
    n_inner: int = 500  # number of W (idiosyncratic) paths per outer path
    seed: int = 42
    delta_R: float = 0.1    # lower bound for R (R >= delta_R)
    eps_Q: float = 0.05     # lower bound for Q
    kappa: float = 1.0      # OU mean-reversion speed
    sigma0: float = 0.5     # OU volatility (common noise diffusion)
    H_scale: float = 0.3    # scale for mean-field weight H
    F_scale: float = 0.4    # scale for mean-field coupling F
    D_scale: float = 0.5    # scale for idiosyncratic diffusion D
    D0_scale: float = 0.3   # scale for common noise diffusion D0


def generate_common_noise_factor(X0: float, kappa: float, sigma0: float,
                                 dW0: np.ndarray, dt: float) -> np.ndarray:
    """
    Simulate the OU process dX = -kappa*X dt + sigma0*dW0 via Euler-Maruyama.

    Parameters
    ----------
    X0 : float
        Initial value of the OU factor (scalar, same for all outer paths).
    kappa : float
        Mean-reversion speed.
    sigma0 : float
        Volatility of the common noise driving term.
    dW0 : ndarray, shape (n_outer, N)
        Pre-generated common Brownian increments.
    dt : float
        Time step size.

    Returns
    -------
    X0_path : ndarray, shape (n_outer, N+1)
        OU factor paths; X0_path[:, 0] = X0 for all outer paths.
    """
    n_outer, N = dW0.shape
    X0_path = np.empty((n_outer, N + 1), dtype=np.float64)
    X0_path[:, 0] = X0
    for k in range(N):
        X0_path[:, k + 1] = (X0_path[:, k]
                             - kappa * X0_path[:, k] * dt
                             + sigma0 * dW0[:, k])
    return X0_path


def generate_coefficients(cfg: ScenarioConfig,
                          X0_path: np.ndarray,
                          t_grid: np.ndarray) -> dict:
    """
    Generate all LQ coefficient arrays adapted to the common noise W^0.

    For the scalar case (n=d=1), every coefficient is an (n_outer, N+1)
    array of floats.  H is returned as a scalar float.

    Parameters
    ----------
    cfg : ScenarioConfig
    X0_path : ndarray, shape (n_outer, N+1)
        Common-noise OU factor computed by generate_common_noise_factor.
    t_grid : ndarray, shape (N+1,)
        Time grid t_k = k * dt, k = 0, ..., N.

    Returns
    -------
    dict with keys: A, F, B, S, Q, R, D, D0, b, zeta, varpi, Q_T, H.
    """
    n_outer = X0_path.shape[0]
    # Broadcast t_grid to (n_outer, N+1)
    t = np.broadcast_to(t_grid[np.newaxis, :], (n_outer, len(t_grid))).copy()
    X = X0_path  # (n_outer, N+1)

    A = _A0 + _A1 * np.sin(2.0 * np.pi * t) + _A2 * X
    F = cfg.F_scale * (0.1 + 0.05 * np.sin(np.pi * t))
    B = 0.8 + 0.1 * np.sin(np.pi * t)
    S = 0.3 * np.cos(np.pi * t)
    R = (_MR + 0.1 * np.abs(X)) ** 2 + cfg.delta_R
    Q = (_MQ + 0.1 * np.abs(X)) ** 2 + cfg.eps_Q
    D = cfg.D_scale * (1.0 + 0.2 * np.sin(np.pi * t))
    D0 = cfg.D0_scale * (1.0 + 0.2 * np.cos(np.pi * t))
    b = 0.05 * np.sin(2.0 * np.pi * t) + 0.02 * X
    zeta = 0.02 * np.cos(np.pi * t)
    varpi = 0.01 * np.sin(np.pi * t)

    Q_T = Q[:, -1].copy()   # shape (n_outer,)
    H = float(cfg.H_scale)  # scalar for n=1

    return dict(A=A, F=F, B=B, S=S, Q=Q, R=R, D=D, D0=D0,
                b=b, zeta=zeta, varpi=varpi, Q_T=Q_T, H=H)


def verify_structural_conditions(coeffs: dict, delta: float) -> bool:
    """
    Verify that R >= delta and Q - S * R^{-1} * S^T >= 0 hold pointwise.

    For n=d=1 (scalar) these reduce to:
      R[i,k] >= delta
      Q[i,k] - S[i,k]^2 / R[i,k] >= 0

    Parameters
    ----------
    coeffs : dict
        Output of generate_coefficients.
    delta : float
        Minimum required eigenvalue for R.

    Returns
    -------
    bool
        True if all conditions are satisfied, False otherwise.
    """
    R, Q, S = coeffs['R'], coeffs['Q'], coeffs['S']

    r_ok = bool(np.all(R >= delta))
    lq_ok = bool(np.all(Q - S ** 2 / R >= 0.0))

    if not r_ok:
        min_r = float(np.min(R))
        print(f"[verify] R condition FAILED: min(R) = {min_r:.6f} < {delta}")
    if not lq_ok:
        min_lq = float(np.min(Q - S ** 2 / R))
        print(f"[verify] Q - S*R^{{-1}}*S condition FAILED: min = {min_lq:.6f}")

    return r_ok and lq_ok


def compute_derived_coefficients(coeffs: dict, H: float) -> dict:
    """
    Compute bar quantities from the base coefficients and the H parameter.

    For scalar n=1:
      bar_Q_t   = (1-H)^2 * Q_t
      bar_S_t   = (1-H)   * S_t
      bar_zeta_t = (1-H)  * zeta_t
      bar_Q_T   = (1-H)^2 * Q_T

    Parameters
    ----------
    coeffs : dict
        Output of generate_coefficients.
    H : float
        Scalar mean-field weight.

    Returns
    -------
    dict with keys: bar_Q, bar_S, bar_zeta, bar_Q_T.
    """
    c = 1.0 - H
    bar_Q = c ** 2 * coeffs['Q']
    bar_S = c * coeffs['S']
    bar_zeta = c * coeffs['zeta']
    bar_Q_T = c ** 2 * coeffs['Q_T']
    return dict(bar_Q=bar_Q, bar_S=bar_S, bar_zeta=bar_zeta, bar_Q_T=bar_Q_T)
