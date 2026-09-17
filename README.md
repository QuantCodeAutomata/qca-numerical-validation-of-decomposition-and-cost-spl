# Numerical Validation of Decomposition and Cost-Splitting Identities  
## for the Conditional McKean-Vlasov LQ Control Problem

Simulation-based verification that any admissible control–state pair in the
original conditional McKean-Vlasov linear-quadratic (LQ) control problem
decomposes into a common-noise mean component and an idiosyncratic deviation
component, and that the total cost splits exactly into the sum of the two
auxiliary costs.

---

## Repository Structure

```
repo/
├── data/                   # Reserved for external data (currently empty)
├── src/                    # Core simulation and solver modules
│   ├── __init__.py
│   ├── coefficients.py     # ScenarioConfig + coefficient generation
│   ├── simulate.py         # Brownian paths + Euler-Maruyama SDE integration
│   ├── riccati_solver.py   # Backward Riccati / affine BSDE solvers
│   ├── fbsde_solver.py     # Decoupled FBSDE solver (Riccati-based)
│   ├── lq_problem1.py      # Common-noise-adapted LQ (Problem 1)
│   ├── lq_problem2.py      # Deviation LQ with E[α|F⁰]=0 (Problem 2)
│   └── diagnostics.py      # Cost computation + decomposition diagnostics
├── exp/                    # Experiment runners
│   ├── exp_1.py            # Decomposition and cost-splitting validation
│   ├── exp_2.py            # Optimality reconstruction, stationarity
│   ├── exp_3.py            # FBSDE vs. feedback-Riccati equivalence
│   ├── exp_4.py            # DP vs. variational equivalence (Problem 2)
│   └── exp_5.py            # Full-adaptation vs. common-noise-only
├── tests/                  # pytest unit + integration tests (56 tests)
│   ├── test_coefficients.py
│   ├── test_diagnostics.py
│   ├── test_lq_solvers.py
│   ├── test_riccati.py
│   └── test_simulate.py
├── results/                # Experiment artefacts (CSV tables, PNG plots)
│   └── RESULTS.md          # Aggregated summary of all findings
├── AGENTS.md               # Persistent knowledge for AI agent sessions
├── README.md               # This file
├── requirements.txt        # Python dependencies
└── .gitignore
```

---

## Problem Description

The original McKean-Vlasov LQ system is:

```
dx_t = [A_t x_t + B_t u_t + F_t m_t + b_t] dt + D_t dW_t + D_t⁰ dW_t⁰
m_t  = E[x_t | F_t⁰]
```

with quadratic cost `J(u)` penalising deviations of `x_t` from `H m_t`.

The paper's key result is an **exact decomposition**:

| Quantity | Definition | Drives |
|----------|-----------|--------|
| `v_t = E[u_t\|F_t⁰]` | common-noise mean control | Problem 1 (mean state y) |
| `α_t = u_t − v_t` | idiosyncratic deviation control | Problem 2 (dev. state z) |

and a **cost identity**:

```
J(u) = J₁(v) + J₂(α)
```

The decomposition is exact in expectation; residuals with finite Monte Carlo
are at most O(1/√n_inner).

---

## Experiments

| ID | Title | Key Result |
|----|-------|-----------|
| Exp 1 | Decomposition + cost splitting | Residuals ≤ 6 × 10⁻⁴; conditional-mean error ~10⁻¹⁹ |
| Exp 2 | Optimality reconstruction | Stationarity ~10⁻¹⁷; all 5 competitors strictly suboptimal |
| Exp 3 | FBSDE ↔ Riccati equivalence | Control discrepancy ~10⁻³⁴; costs identical |
| Exp 4 | DP ↔ variational (Problem 2) | Riccati objects identical; cost diff < 3 × 10⁻⁴ |
| Exp 5 | Full vs. restricted adaptation | ΔJ ≈ +23 % when D = 0.5; grows quadratically in D |

Full numerical tables and plots: [`results/RESULTS.md`](results/RESULTS.md).

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run tests

```bash
pytest tests/ -v
```

All 56 tests should pass.

### 3. Run individual experiments

```bash
python exp/exp_1.py   # decomposition + cost splitting
python exp/exp_2.py   # optimality reconstruction
python exp/exp_3.py   # FBSDE vs Riccati
python exp/exp_4.py   # DP vs variational
python exp/exp_5.py   # full vs restricted adaptation
```

Results (CSV tables and PNG plots) are written to `results/`.

---

## Dependencies

Core scientific stack only — no external market-data or optimisation packages
are required.

| Package | Version | Use |
|---------|---------|-----|
| numpy | ≥ 1.26 | Array arithmetic, linear algebra |
| scipy | ≥ 1.14 | `linalg.solve`, eigenvalue checks |
| pandas | ≥ 2.2 | Result tables (CSV I/O) |
| matplotlib | ≥ 3.8 | All plots |
| pytest | ≥ 9.0 | Test runner |

---

## Mathematical Notes

- All Riccati ODEs are solved **backward** by Euler-Maruyama on the
  pathwise common-noise realisation.
- Matrix symmetry is enforced after every step: `M ← (M + Mᵀ)/2`.
- `R_t` is never explicitly inverted; linear solves (`np.linalg.solve`) are
  used instead.
- Conditional expectations `E[·|F_t⁰]` are estimated by averaging over all
  inner paths that share the same outer common-noise path.
- Custom — Context7 found no library equivalent for the McKean-Vlasov
  decomposition solver.

---

## License

MIT
