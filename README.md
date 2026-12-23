# Nonlinear Newton Solvers

## Overview

Educational implementations of standard and modified Newton–Raphson methods for nonlinear algebraic systems using NumPy and FEniCSx/PETSc. The examples illustrate residual evaluation, Jacobian calculation, nonlinear convergence, and reuse of the tangent operator.

The dimensions in the filenames refer to the number of algebraic unknowns, not spatial dimensions. The FEniCSx scripts represent these algebraic systems using a vector-valued DG0 function space on a single interval cell.

## Numerical Methods

For the nonlinear residual

$$
\mathbf{r}(\mathbf{d})=\mathbf{F}_{\mathrm{int}}(\mathbf{d})-\mathbf{F}_{\mathrm{ext}},
$$

the Newton update is obtained from

$$
\mathbf{J}(\mathbf{d}_k)\Delta\mathbf{d}_k=-\mathbf{r}(\mathbf{d}_k),
\qquad \mathbf{d}_{k+1}=\mathbf{d}_k+\Delta\mathbf{d}_k.
$$

The standard method updates the Jacobian during iteration. The modified implementation configures PETSc to reuse the Jacobian and preconditioner.

## Included Examples

| File | Description |
| --- | --- |
| `newton_numpy_2d.py` | Two-variable system with an explicitly defined residual and Jacobian; direct NumPy linear solve |
| `newton_fenicsx_2d.py` | Same two-variable system with UFL automatic differentiation and PETSc SNES |
| `newton_fenicsx_4d.py` | Four-variable nonlinear system from Borja, Section 1.7, with initial and final Jacobian output |
| `newton_fenicsx_5d_standard.py` | Standard Newton method for Borja, Exercise 1.1 |
| `newton_fenicsx_5d_modified.py` | Modified Newton method for Exercise 1.1 with Jacobian reuse |

## Results and Verification

The NumPy two-variable example was executed successfully, reaching the solution approximately `[-1.30277568, 4.30277568]` after five iterations from the zero initial guess (relative residual tolerance: 1e-4).

For the four-variable example, the third residual component uses the quadratic term from the textbook. An independent NumPy implementation of the corrected equations yielded approximately `[-0.19438648, -0.07740561, -0.16836355, -0.07424605]`, consistent with the textbook solution.

The FEniCSx scripts have been syntax-checked but have not been re-executed in this packaging environment. The two-variable NumPy and FEniCSx scripts use different default relative tolerances. The five-variable scripts are single-case examples, with a default tolerance of 1e-5, a zero initial guess, and a 100-iteration limit. No unverified convergence-comparison plot is included.

## Dependencies

- Python
- NumPy
- FEniCSx (DOLFINx)
- UFL
- PETSc and petsc4py
- mpi4py
- MUMPS-enabled PETSc for the two-variable FEniCSx example

Use a configured FEniCSx environment with the PETSc SNES-based `NonlinearProblem` interface. The NumPy example requires only NumPy. Run the algebraic examples in serial (single process).

## Running the Examples

```bash
python newton_numpy_2d.py
python newton_fenicsx_2d.py
python newton_fenicsx_4d.py
python newton_fenicsx_5d_standard.py
python newton_fenicsx_5d_modified.py
```

The FEniCSx scripts print numerical results and write text output files. The standard and modified five-variable examples use the same output filename; preserve the first output before running the other if comparing them.

## Reference

Borja, R. I. (2013). *Plasticity: Modeling & Computation*. Springer. Chapter 1, Section 1.7 (p. 13) and Exercise 1.1 (p. 14).

https://doi.org/10.1007/978-3-642-38547-6

PETSc documentation: https://petsc.org/

## Author

Mohammad Rezanejadnafouti

Department of Civil Engineering  
Case Western Reserve University

Email: mxr861@case.edu
