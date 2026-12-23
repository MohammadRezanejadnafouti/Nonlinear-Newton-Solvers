# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                          #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #
#
# Standard Newton-Raphson iteration for a two-variable algebraic system.
# Explicit residual and Jacobian, solved with NumPy linear algebra.
# The relative residual tolerance used in this script is 1e-4.
#
import numpy as np

def newton(F_int, F_ext, Jacobian, d0, tol=10e-05, iteration=100):
    d = d0.astype(float)
    r0 = F_int(d) - F_ext
    norm_r0 = np.linalg.norm(r0)
    
    print('The initial guess d0 = ', d)
    print('The initial resedual r0 =', r0) 
    print('The initial resedual norm =', norm_r0)   
    print('The Jacobian for at d0 \n', Jacobian(d))
    print()
    converged = False
    for k in range(iteration):
        r = F_int(d) - F_ext
        norm_r = np.linalg.norm(r)
        ratio = norm_r/norm_r0
        print(f"Iteration {k}")
        print(f'd = {d}')
        print(f'resedual norm = {norm_r}')
        print(f'||r(d)||/||r(d0)|| = {ratio}')
        print()
        if ratio <= tol:
            print(f'Converged at iteration {k}')
            converged = True
            break
        else:
            j = Jacobian(d)
            delta_d = np.linalg.solve(j,-r)
            d = d + delta_d
    if not converged:
        raise ValueError('Newton method did not converge')
    return d

# Eample
d0 = np.array([0,0])

def F_int(d):
    d1 , d2 = d
    return np.array([d1**2+d2 , d1 + d2])

def Jacobian(d):
    d1 , d2 = d
    return np.array([[2*d1 , 1],[1 , 1]])
F_ext = np.array([6,3])

soulotion = newton(F_int, F_ext, Jacobian, d0, tol=10e-05, iteration=100)
print('final d =',soulotion)