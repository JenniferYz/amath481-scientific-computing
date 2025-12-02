import numpy as np 
from scipy.integrate import solve_ivp, trapezoid 
from scipy.linalg import eig
import matplotlib.pyplot as plt


# Problem 1
L1 = 4.0
dx1 = 0.1
x1_pos  = np.arange(0.0, L1 + dx1/2, dx1)
x1_full = np.arange(-L1, L1 + dx1/2, dx1)
tol_eps = 1e-4

def ho_rhs_lin(x, y, eps):
    return [y[1], (x*x - eps)*y[0]]

def shoot_linear_state(n):
    parity = ('even' if (n % 2 == 0) else 'odd')
    y0 = [1.0, 0.0] if parity == 'even' else [0.0, 1.0]

    def phi_L(eps):
        sol = solve_ivp(lambda xx, yy: ho_rhs_lin(xx, yy, eps),
                        (0.0, L1), y0, rtol=1e-8, atol=1e-10)
        return sol.y[0, -1]

    lo, hi = (2*n + 1) - 2.0, (2*n + 1) + 2.0
    f_lo, f_hi = phi_L(lo), phi_L(hi)
    expand = 0
    while f_lo * f_hi > 0 and expand < 50:
        expand += 1
        lo -= 1.0; hi += 1.0
        f_lo, f_hi = phi_L(lo), phi_L(hi)

    while (hi - lo) > tol_eps:
        mid = 0.5*(lo + hi)
        f_mid = phi_L(mid)
        if f_lo * f_mid <= 0: hi = mid; f_hi = f_mid
        else:                 lo = mid; f_lo = f_mid
    eps = 0.5*(lo + hi)

    sol = solve_ivp(lambda xx, yy: ho_rhs_lin(xx, yy, eps),
                    (0.0, L1), y0, t_eval=x1_pos, rtol=1e-8, atol=1e-10)
    phi_pos = sol.y[0]
    if parity == 'even':
        phi_full = np.concatenate([phi_pos[::-1], phi_pos[1:]])
    else:
        phi_full = np.concatenate([-phi_pos[::-1], phi_pos[1:]])
    phi_full /= np.sqrt(trapezoid(phi_full**2, x1_full))
    return eps, np.abs(phi_full)

eigvals1 = []
eigvecs1 = []
for n in range(5):
    e, v = shoot_linear_state(n)
    eigvals1.append(e)
    eigvecs1.append(v)

# Problem 2
L2 = 4.0
dx2 = 0.1
x2 = np.arange(-L2, L2 + dx2/2, dx2)
N = len(x2)
M = N - 2
x_in = x2[1:-1]

main  = 2.0/dx2**2 + x_in**2
upper = -1.0/dx2**2 * np.ones(M-1)
lower = -1.0/dx2**2 * np.ones(M-1)
A = np.diag(main) + np.diag(upper, 1) + np.diag(lower, -1)

A[0, 0]  = (2.0/3.0)/dx2**2 + (x_in[0]**2)
A[0, 1]  = -(2.0/3.0)/dx2**2
A[-1,-1] = (2.0/3.0)/dx2**2 + (x_in[-1]**2)
A[-1,-2] = -(2.0/3.0)/dx2**2

vals, vecs = eig(A)
vals = vals.real
vecs = vecs.real
order = np.argsort(vals)
vals5 = vals[order[:5]]
vecs5 = vecs[:, order[:5]]

def recover_full(phi_in):
    phi0 = (4.0*phi_in[0] - phi_in[1]) / 3.0
    phiN = (4.0*phi_in[-1] - phi_in[-2]) / 3.0
    phi = np.empty(N)
    phi[0] = phi0
    phi[1:-1] = phi_in
    phi[-1] = phiN
    phi /= np.sqrt(trapezoid(phi**2, x2))
    return np.abs(phi)

phis2_full = [recover_full(vecs5[:, k]) for k in range(5)]

# Problem 3
def nonLinearFunc(x, y, eps, gamma):
    y1, y2 = y
    return [y2, (gamma * abs(y1)**2 + x**2 - eps) * y1]

tol = 1e-4
L = 2
dx = 0.1
xspan = [-L, L]
teval = np.linspace(-L, L, int(2*L/dx) + 1)
eigfunc_gamma = {}
eigvals_gamma = {}

gammas = [0.05, -0.05]

plt.figure()
for gamma in gammas:
    eps0 = 0.8
    A0 = 1.0
    A_cols = []
    eigs = []

    # Loop over first two modes
    for mode in range(2):
        eps = eps0
        deps = 0.5
        for j in range(100):
            A = A0
            dA = 0.5
            for k in range(100):
                # initial conditions
                y0 = [A, A*np.sqrt(L**2 - eps)]
                sol = solve_ivp(
                    lambda x, y: nonLinearFunc(x, y, eps, gamma),
                    t_span=xspan, y0=y0, t_eval=teval
                )
                t = sol.t
                y = sol.y.T
                phi = y[:, 0]
                norm = np.sqrt(trapezoid(np.abs(phi)**2, x=t))

                # adjust amplitude to normalize
                if abs(norm - 1.0) < tol:
                    break
                elif norm > 1.0:
                    A = A - dA
                else:
                    A = A + dA / 2.0
                    dA = dA / 2.0

            r = y[-1, 1] + np.sqrt(L**2 - eps) * y[-1, 0]
            if abs(r) < tol:
                break
            if ((-1)**(mode)) * r < 0:
                eps = eps - deps
            else:
                eps = eps + deps / 2.0
                deps = deps / 2.0

        phi_norm = np.abs(phi) / np.sqrt(trapezoid(np.abs(phi)**2, x=t))
        A_cols.append(phi_norm.reshape(-1, 1))
        eigs.append(eps)
        eps0 = eps + 2.0
        plt.plot(t, phi_norm, label=f"γ={gamma}, mode={mode}")

    eigfunc_gamma[gamma] = A_cols
    eigvals_gamma[gamma] = eigs


# Rememeber to assign the following variables
A1  = eigvecs1[0].reshape(-1, 1)
A2  = eigvecs1[1].reshape(-1, 1)
A3  = eigvecs1[2].reshape(-1, 1)
A4  = eigvecs1[3].reshape(-1, 1)
A5  = eigvecs1[4].reshape(-1, 1)
A6  = np.array(eigvals1, dtype=float).reshape(-1, 1)

A7  = phis2_full[0].reshape(-1, 1)
A8  = phis2_full[1].reshape(-1, 1)
A9  = phis2_full[2].reshape(-1, 1)
A10 = phis2_full[3].reshape(-1, 1)
A11 = phis2_full[4].reshape(-1, 1)
A12 = vals5.reshape(-1, 1)

A13 = eigfunc_gamma[0.05][0]
A14 = eigfunc_gamma[0.05][1]
A15 = np.array(eigvals_gamma[0.05], dtype=float).reshape(-1, 1)
A16 = eigfunc_gamma[-0.05][0]
A17 = eigfunc_gamma[-0.05][1]
A18 = np.array(eigvals_gamma[-0.05], dtype=float).reshape(-1, 1)
