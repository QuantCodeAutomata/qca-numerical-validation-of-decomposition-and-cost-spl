"""
Brownian motion generation and Euler-Maruyama SDE simulation.
"""

import numpy as np
from .coefficients import ScenarioConfig


def generate_brownian_increments(cfg: ScenarioConfig) -> tuple:
    """
    Generate Brownian increments for common and idiosyncratic noise.

    Parameters
    ----------
    cfg : ScenarioConfig

    Returns
    -------
    dW0 : ndarray, shape (n_outer, N)
        Common-noise increments ~ N(0, dt).
    dW  : ndarray, shape (n_outer, n_inner, N)
        Idiosyncratic noise increments ~ N(0, dt).
    """
    rng = np.random.default_rng(cfg.seed)
    dt = cfg.T / cfg.N
    scale = np.sqrt(dt)

    dW0 = rng.standard_normal((cfg.n_outer, cfg.N)) * scale
    dW = rng.standard_normal((cfg.n_outer, cfg.n_inner, cfg.N)) * scale

    return dW0, dW


def simulate_state_problem1(y0_outer: np.ndarray,
                             v: np.ndarray,
                             A_plus_F: np.ndarray,
                             B: np.ndarray,
                             b: np.ndarray,
                             D0: np.ndarray,
                             dW0: np.ndarray,
                             dt: float) -> np.ndarray:
    """
    Euler-Maruyama simulation for Problem 1 (mean / common-noise SDE).

    dy_t = [(A_t + F_t)*y_t + B_t*v_t + b_t] dt + D0_t * dW0_t

    Parameters
    ----------
    y0_outer : ndarray, shape (n_outer,)
        Initial condition for each outer path.
    v : ndarray, shape (n_outer, N)
        Control sequence.
    A_plus_F : ndarray, shape (n_outer, N+1)
        Sum A_t + F_t.
    B, b, D0 : ndarray, shape (n_outer, N+1)
    dW0 : ndarray, shape (n_outer, N)
    dt : float

    Returns
    -------
    y : ndarray, shape (n_outer, N+1)
    """
    n_outer, N = dW0.shape
    y = np.empty((n_outer, N + 1), dtype=np.float64)
    y[:, 0] = y0_outer
    for k in range(N):
        drift = A_plus_F[:, k] * y[:, k] + B[:, k] * v[:, k] + b[:, k]
        y[:, k + 1] = y[:, k] + dt * drift + D0[:, k] * dW0[:, k]
    return y


def simulate_state_problem2(z0: np.ndarray,
                             alpha: np.ndarray,
                             A: np.ndarray,
                             B: np.ndarray,
                             D: np.ndarray,
                             dW: np.ndarray,
                             dt: float) -> np.ndarray:
    """
    Euler-Maruyama simulation for Problem 2 (deviation / idiosyncratic SDE).

    dz_t = [A_t*z_t + B_t*alpha_t] dt + D_t * dW_t

    Parameters
    ----------
    z0 : ndarray, shape (n_outer, n_inner)
        Initial deviation for each (outer, inner) pair.
    alpha : ndarray, shape (n_outer, n_inner, N)
        Control sequence.
    A, B : ndarray, shape (n_outer, N+1)
        Common-noise-adapted coefficients (broadcast over inner paths).
    D : ndarray, shape (n_outer, N+1)
    dW : ndarray, shape (n_outer, n_inner, N)
    dt : float

    Returns
    -------
    z : ndarray, shape (n_outer, n_inner, N+1)
    """
    n_outer, n_inner, N = dW.shape
    z = np.empty((n_outer, n_inner, N + 1), dtype=np.float64)
    z[:, :, 0] = z0
    for k in range(N):
        # Broadcast (n_outer,) -> (n_outer, n_inner) via [:, np.newaxis]
        drift = A[:, k, np.newaxis] * z[:, :, k] + B[:, k, np.newaxis] * alpha[:, :, k]
        diffusion = D[:, k, np.newaxis] * dW[:, :, k]
        z[:, :, k + 1] = z[:, :, k] + dt * drift + diffusion
    return z


def simulate_state_original(x0: np.ndarray,
                             u: np.ndarray,
                             A: np.ndarray,
                             F: np.ndarray,
                             B: np.ndarray,
                             b: np.ndarray,
                             D: np.ndarray,
                             D0: np.ndarray,
                             dW: np.ndarray,
                             dW0: np.ndarray,
                             dt: float,
                             max_iter: int = 12,
                             tol: float = 1e-8) -> np.ndarray:
    """
    Simulate the McKean-Vlasov SDE via Picard fixed-point iteration.

    dx_t = [A_t*x_t + B_t*u_t + F_t*m_t + b_t] dt + D_t*dW_t + D0_t*dW0_t
    m_t  = E[x_t | F^0_t]  (estimated by averaging over inner paths)

    Parameters
    ----------
    x0 : ndarray, shape (n_outer, n_inner)
        Initial state.
    u : ndarray, shape (n_outer, n_inner, N)
        Control sequence.
    A, F, B, b, D, D0 : ndarray, shape (n_outer, N+1)
        Coefficient arrays (F^0-adapted).
    dW : ndarray, shape (n_outer, n_inner, N)
        Idiosyncratic Brownian increments.
    dW0 : ndarray, shape (n_outer, N)
        Common Brownian increments.
    dt : float
    max_iter : int
        Maximum Picard iterations.
    tol : float
        L-inf convergence tolerance on conditional mean.

    Returns
    -------
    x : ndarray, shape (n_outer, n_inner, N+1)
    """
    n_outer, n_inner, N = dW.shape

    # Initialise conditional mean estimate to zero
    m = np.zeros((n_outer, N + 1), dtype=np.float64)

    x = np.empty((n_outer, n_inner, N + 1), dtype=np.float64)

    for _it in range(max_iter):
        x[:, :, 0] = x0
        for k in range(N):
            # Broadcast common-noise terms over inner paths
            drift = (A[:, k, np.newaxis] * x[:, :, k]
                     + B[:, k, np.newaxis] * u[:, :, k]
                     + F[:, k, np.newaxis] * m[:, k, np.newaxis]
                     + b[:, k, np.newaxis])
            diffusion = (D[:, k, np.newaxis] * dW[:, :, k]
                         + D0[:, k, np.newaxis] * dW0[:, k, np.newaxis])
            x[:, :, k + 1] = x[:, :, k] + dt * drift + diffusion

        # Update conditional mean estimate
        m_new = x.mean(axis=1)          # (n_outer, N+1)
        err = np.max(np.abs(m_new - m))
        m = m_new
        if err < tol:
            break

    return x


def estimate_conditional_mean(arr: np.ndarray, axis: int = 1) -> np.ndarray:
    """
    Estimate E[arr_t | F^0_t] by averaging over the inner-path axis.

    Parameters
    ----------
    arr : ndarray, shape (n_outer, n_inner, N+1)
    axis : int
        Axis corresponding to n_inner (default 1).

    Returns
    -------
    ndarray, shape (n_outer, N+1)
    """
    return arr.mean(axis=axis)
