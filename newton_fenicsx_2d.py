# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                          #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #
#
# Two-variable nonlinear algebraic system using FEniCSx and PETSc SNES.
# A one-cell DG0 vector space represents the algebraic unknowns.
# Automatic Jacobian differentiation and LU factorization.
#
from mpi4py import MPI
from petsc4py import PETSc
import ufl
from dolfinx import mesh, fem
from dolfinx.fem.petsc import NonlinearProblem, assemble_matrix
import numpy as np

# Mesh and R^2 function space
# DG0 cell with 2 components

domain = mesh.create_unit_interval(MPI.COMM_WORLD, 1)
V = fem.functionspace(domain, ("DG", 0, (2,)))

# Unknown variable d and test function w
d = fem.Function(V)
w = ufl.TestFunction(V)

# Initial value: d0 = [0, 0]
d.x.array[:] = 0.0

# Define the components of d
d1, d2 = ufl.split(d)

# Define F_INT(d) and F_EXT
F_int = ufl.as_vector([
    d1**2 + d2,
    d1 + d2
])

F_ext = ufl.as_vector([
    6.0,
    3.0
])

# Nonlinear residual: r(d) = F_INT(d) - F_EXT
R = F_int - F_ext

# Weak form
F_form = ufl.inner(w, R) * ufl.dx

# Jacobian: dF/dd
J_form = ufl.derivative(F_form, d)

# Jacobian at initial guess
A0 = assemble_matrix(fem.form(J_form))
A0.assemble()
A0_dense = A0.convert("dense")
A0_np = A0_dense.getDenseArray()

petsc_options = {
    "snes_type": "newtonls",
    "snes_linesearch_type": "none",
    "snes_rtol": 1e-5,
    "snes_max_it": 100,
    "snes_monitor": None,
    "ksp_error_if_not_converged": True,
    # "ksp_type": "gmres",
    # "pc_type": "jacobi",
    # "ksp_rtol": 1e-8,
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
    "ksp_monitor": None,
}

problem = NonlinearProblem(
    F_form,
    d,
    J=J_form,
    petsc_options=petsc_options,
    petsc_options_prefix="nonlinsys"
)

problem.solve()

converged = problem.solver.getConvergedReason()
num_iter = problem.solver.getIterationNumber()

assert converged > 0, f"Solver did not converge, got {converged}."

output_text = (
    f"Solver converged after {num_iter} iterations with converged reason {converged}.\n"
    f"Solution d = {d.x.array[:]}\n"
    f"Initial Jacobian at d0:\n{A0_np}\n"
)

print(output_text, end="")

output_file = "newton_2d_fenicsx_output.txt"
with open(output_file, "w") as f:
    f.write(output_text)

print(f"Results written to '{output_file}'.")
