# McKean-Vlasov LQ Control — Project Knowledge

## Project Purpose
Numerical validation of a McKean-Vlasov linear-quadratic stochastic control
decomposition.  All computation modules live in `src/`.

## Module Map

| File | Exports | Role |
|------|---------|------|
| `src/__init__.py` | — | Package marker |
| `src/coefficients.py` | `ScenarioConfig`, `generate_common_noise_factor`, `generate_coefficients`, `verify_structural_conditions`, `compute_derived_coefficients` | Coefficient generation |
| `src/simulate.py` | `generate_brownian_increments`, `simulate_state_problem1/2/original`, `estimate_conditional_mean` | SDE simulation |
| `src/riccati_solver.py` | `solve_deviation_riccati`, `solve_mean_riccati`, `solve_affine_bsde` | Backward Riccati/BSDE ODEs |
| `src/fbsde_solver.py` | `solve_fbsde_problem1_direct`, `solve_fbsde_problem2_direct` | FBSDE via Riccati decoupling |
| `src/lq_problem1.py` | `solve_problem1`, `compute_cost_J1` | Mean / common-noise LQ |
| `src/lq_problem2.py` | `solve_problem2`, `compute_cost_J2` | Deviation / idiosyncratic LQ |
| `src/diagnostics.py` | `compute_cost_original`, `compute_conditional_mean`, `compute_decomposition_residuals`, `compute_stationarity_residuals`, `compute_perturbation_cost_ray` | Validation diagnostics |

## Key Design Decisions

### Decomposition u = v + alpha
- `v_t = E[u_t | F^0_t]` (mean control, F^0-adapted) → Problem 1
- `alpha_t = u_t - v_t` (deviation control, E[alpha|F^0]=0) → Problem 2
- Cost identity: J(u) ≈ J_1(v) + J_2(alpha) (exact in expectation; small
  Monte-Carlo error with finite n_inner)

### Derived (bar) coefficients
- `bar_Q = (1-H)^2 * Q`, `bar_S = (1-H)*S`, `bar_zeta = (1-H)*zeta`
- `bar_Q_T = (1-H)^2 * Q_T`

### Array shapes (scalar n=d=1 case)
- Time-varying coefficients: `(n_outer, N+1)`
- Common-noise increments dW0: `(n_outer, N)`
- Idiosyncratic increments dW: `(n_outer, n_inner, N)`
- Problem 1 state y, adjoint p, Riccati L, ell: `(n_outer, N+1)`
- Problem 1 control v: `(n_outer, N)`
- Problem 2 state z, adjoint lam: `(n_outer, n_inner, N+1)`
- Problem 2 control alpha: `(n_outer, n_inner, N)`
- Q_T terminal: `(n_outer,)`

### Backward Euler convention
All Riccati/affine ODEs step **backward** from terminal time T to 0:
```
Pi[:, k] = Pi[:, k+1] + dt * f(Pi[:, k+1], coeffs at k+1)
```
Index k=N is terminal, k=0 is initial.

### Typical workflow
```python
cfg = ScenarioConfig(...)
dt = cfg.T / cfg.N
t_grid = np.linspace(0, cfg.T, cfg.N + 1)

dW0, dW = generate_brownian_increments(cfg)
X0_path = generate_common_noise_factor(0.0, cfg.kappa, cfg.sigma0, dW0, dt)
coeffs  = generate_coefficients(cfg, X0_path, t_grid)
derived = compute_derived_coefficients(coeffs, coeffs['H'])

res1 = solve_problem1(coeffs, derived, dW0, y0, dt)   # J1, y, v, L, ell
res2 = solve_problem2(coeffs, None, dW, z0, dt)       # J2, z, alpha, Pi
```

## Verified Numerical Properties
- Stationarity residuals: machine-epsilon zero (~1e-17) — optimality exact
- FBSDE vs Riccati agreement: ~1e-16 — both routes are equivalent
- simulate_state_problem1/2: reproduce solve_problem1/2 trajectories exactly
- Perturbation cost ray: minimum at mu=0 — v* is indeed optimal
- Cost decomp error ~2.5e-3 at (N=50, n_outer=30, n_inner=80) — pure MC noise

## Dependencies
- Python ≥ 3.10 (uses `|` union types in annotations)
- numpy, scipy (scipy imported but not directly used in current modules)

## Internal Constants (coefficients.py)
- `_A0, _A1, _A2 = 0.5, 0.2, 0.1`  — drift A formula
- `_MR, _MQ = 0.5, 0.5`             — baseline for R and Q formulas
