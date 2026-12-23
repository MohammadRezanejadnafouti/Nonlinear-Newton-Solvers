# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                          #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #
#
# Four-variable nonlinear algebraic system using FEniCSx and PETSc.
# Inspired by the solved problem in Section 1.7, page 13.
# The third internal-force component uses d3**2, as in the textbook.
# The initial and final Jacobians are printed for inspection.
# The initial Jacobian is not explicitly supplied as a preconditioner.
#
# Problem reference:
# Ronaldo I. Borja, Plasticity: Modeling & Computation, Springer, 2013.
# https://doi.org/10.1007/978-3-642-38547-6
#
from mpi4py import MPI
from petsc4py import PETSc
import ufl
from dolfinx import mesh, fem
from dolfinx.fem.petsc import NonlinearProblem, assemble_matrix
import numpy as np

# Mesh and R^4 function space
# DG0 cell with 4 components

domain = mesh.create_unit_interval(MPI.COMM_WORLD, 1)
V = fem.functionspace(domain, ("DG", 0, (4,)))

# Unknown variable d and test function w
d = fem.Function(V)          # d
w = ufl.TestFunction(V)      # w for constructing the weak form

# Initial value: d0 = 0
d.x.array[:] = 0.0

# Define the components of d
d1, d2, d3, d4 = ufl.split(d)

# Define F_INT(d) and F_EXT
F_int = ufl.as_vector([
    2*d1 + d1**4 + d2 + 3*d1*d2**2 - 9*d4 + d4**4,

    d1 + 3*d1**2*d2 + 10*d2 + 4*d2**2
    + 2*d2*d3 - 8*d3 + 7*d4,

    -8*d2 + d2**2 + 3*d3 + d3**2 + 2*d4,

    -9*d1 + 4*d1*d4**3 + 7*d2 + 2*d3 + 5*d4
])

F_ext = ufl.as_vector([
    0.2,
    -0.1,
    0.0,
    0.5
])

# Nonlinear residual: r(d) = F_INT(d) - F_EXT
R = F_int - F_ext

# Weak form
F_form = ufl.inner(w, R) * ufl.dx

# Jacobian: dF/du
J_form = ufl.derivative(F_form, d)

# Jacobian at initial guess: B = A(d=0)
B0 = assemble_matrix(fem.form(J_form))
B0.assemble()
B0_dense = B0.convert("dense")
B0_np = B0_dense.getDenseArray()

petsc_options = {
    "snes_type": "newtonls",
    "snes_linesearch_type": "none",
    "snes_rtol": 1e-5,
    "snes_max_it": 1000,

    
    "snes_lag_jacobian": 1,
    "snes_lag_preconditioner": 1,

    "ksp_error_if_not_converged": True,
    "ksp_type": "gmres",
    "pc_type": "lu",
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

# Jacobian at the converged solution
A_sol = assemble_matrix(fem.form(J_form))
A_sol.assemble()
A_sol_dense = A_sol.convert("dense")
A_sol_np = A_sol_dense.getDenseArray()

output_text = (
    f"Solver converged after {num_iter} iterations with converged reason {converged}.\n"
    f"Solution d = {d.x.array[:]}\n\n"
    f"Preconditioner B = A(d=0):\n{B0_np}\n\n"
    f"Jacobian A at converged solution:\n{A_sol_np}\n"
)

print(output_text, end="")

output_file = "example4_output.txt"
with open(output_file, "w") as f:
    f.write(output_text)

print(f"Results written to '{output_file}'.")
