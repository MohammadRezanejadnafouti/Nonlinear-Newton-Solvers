# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                          #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #
#
# Modified Newton method for a five-variable nonlinear algebraic system.
# PETSc SNES configured to reuse the Jacobian and preconditioner.
# Based on Exercise 1.1, page 14, of the reference below.
# The saved run configuration limits SNES to 100 iterations.
#
# Problem reference:
# Ronaldo I. Borja, Plasticity: Modeling & Computation, Springer, 2013.
# https://doi.org/10.1007/978-3-642-38547-6
#
from mpi4py import MPI
from petsc4py import PETSc
import ufl
from dolfinx import mesh, fem
from dolfinx.fem.petsc import NonlinearProblem , assemble_matrix
import numpy as np

# Mesh and R^5 function space 
# DG0 cell with 5 components

domain = mesh.create_unit_interval(MPI.COMM_WORLD, 1)
V = fem.functionspace(domain, ("DG", 0, (5,))) 
 
# Unknown variable d and test function w 
d = fem.Function(V)          # d
w = ufl.TestFunction(V)      # w for constructing the weak form

# Initial value: d0 = 0  (part (b) of the problem)
d.x.array[:] = 0
# If d0 = {5, 5, 5, 5, 5} (part (c)):
#d.x.array[:] = np.array([5, 5, 5, 5, 5])

# Define the components of d 
d1, d2, d3, d4, d5 = ufl.split(d)

# Define F_INT(d) and F_EXT
F_int = ufl.as_vector([
    5*d1 + 3*d2**2 - 3*d3 - 8*d4,
    d1 + d2 + d3 + d4 + d5,
    2*d1 - d2 + 6*d3 + d4**2 - d5,
    d3 + 9*d4 + 10*d5,
    d1**2 + d2**3 + 2*d3 - d4 + d5
])

F_ext = ufl.as_vector([
    -24.0,
    15.0,
    29.0,
    89.0,
    16.0
])

# Nonlinear residual: r(d) = F_INT(d) - F_EXT
R = F_int - F_ext

# Weak form
F_form = ufl.inner(w, R) * ufl.dx

# Jacobian: dF/du 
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
    "snes_lag_jacobian": -2,
    "snes_lag_preconditioner": -2,
    "ksp_error_if_not_converged": True,
    "ksp_type": "gmres",
    "pc_type": "jacobi",
    "ksp_rtol": 1e-8,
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
    f"Initial Jacobian (at d0):\n{A0_np}\n"    
)


print(output_text, end="")

output_file = "newton3_output.txt"
with open(output_file, "w") as f:
    f.write(output_text)

print(f"Results written to '{output_file}'.")
