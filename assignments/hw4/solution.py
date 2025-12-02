import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.linalg import gmres, bicgstab
from scipy.integrate import solve_ivp
import time

L = 20.0
n = 64
h = L / n
nu = 0.001

e = np.ones(n)

Dx1 = sp.diags([-0.5 * e, 0.5 * e], [-1, 1], shape=(n, n)).tolil()
Dx1[0, -1] = -0.5
Dx1[-1, 0] = 0.5
Dx1 = (Dx1 / h).tocsr()

Dxx1 = sp.diags([e, -2 * e, e], [-1, 0, 1], shape=(n, n)).tolil()
Dxx1[0, -1] = 1.0
Dxx1[-1, 0] = 1.0
Dxx1 = (Dxx1 / h**2).tocsr()

I1 = sp.eye(n, format="csr")

# A
Aop = sp.kron(I1, Dxx1, format="csr") + sp.kron(Dxx1, I1, format="csr")

# B, C
Bop = sp.kron(Dx1, I1, format="csr")
Cop = sp.kron(I1, Dx1, format="csr")

A_poisson = Aop.tolil()
A_poisson[0, 0] = 2.0 / h**2
A_poisson = A_poisson.tocsr()

A_lu = spla.splu(A_poisson.tocsc())

x = np.linspace(-L/2, L/2 - h, n)
y = np.linspace(-L/2, L/2 - h, n)
X, Y = np.meshgrid(x, y, indexing="xy")

omega0 = np.exp(-X**2 - (Y**2)/20.0)
y0 = omega0.reshape(-1, order="F")

t_eval = np.arange(0.0, 4.0 + 0.5, 0.5)

def rhs_with_stream_spsolve(t, wvec):
    b = wvec.copy()
    psi = spla.spsolve(A_poisson, b)

    psix = Bop @ psi
    psiy = Cop @ psi
    wx = Bop @ wvec
    wy = Cop @ wvec
    bracket = -psix * wy + psiy * wx
    return bracket + nu * (Aop @ wvec)

def rhs_with_stream_LU(t, wvec):
    b = wvec.copy()
    psi = A_lu.solve(b)

    psix = Bop @ psi
    psiy = Cop @ psi
    wx = Bop @ wvec
    wy = Cop @ wvec
    bracket = -psix * wy + psiy * wx
    return bracket + nu * (Aop @ wvec)

def rhs_with_stream_bicgstab(t, wvec):
    b = wvec.copy()
    psi, info = bicgstab(A_poisson, b)

    if psi is None or info != 0:
        psi = A_lu.solve(b)

    psix = Bop @ psi
    psiy = Cop @ psi
    wx = Bop @ wvec
    wy = Cop @ wvec
    bracket = -psix * wy + psiy * wx
    return bracket + nu * (Aop @ wvec)

def rhs_with_stream_gmres(t, wvec):
    b = wvec.copy()
    psi, info = gmres(A_poisson, b)

    if psi is None or info != 0:
        psi = A_lu.solve(b)

    psix = Bop @ psi
    psiy = Cop @ psi
    wx = Bop @ wvec
    wy = Cop @ wvec
    bracket = -psix * wy + psiy * wx
    return bracket + nu * (Aop @ wvec)

k_base = (2.0 * np.pi / L) * np.concatenate((np.arange(0, n//2), np.arange(-n//2, 0)))
kx = k_base.copy()
ky = k_base.copy()
# avoid dividing by zero
kx[0] = 1e-6
ky[0] = 1e-6
KX, KY = np.meshgrid(kx, ky, indexing="xy")
K2 = KX**2 + KY**2

def rhs_with_stream_fft(t, wvec):
    w = wvec.reshape(n, n, order="F")
    what = np.fft.fft2(w)
    psihat = -what / K2
    psi = np.real(np.fft.ifft2(psihat))
    psivec = psi.reshape(-1, order="F")

    psix = Bop @ psivec
    psiy = Cop @ psivec
    wx = Bop @ wvec
    wy = Cop @ wvec
    bracket = -psix * wy + psiy * wx
    return bracket + nu * (Aop @ wvec)

# (a) direct spsolve
sol1 = solve_ivp(rhs_with_stream_spsolve, (t_eval[0], t_eval[-1]),
                 y0, t_eval=t_eval, vectorized=False)
A1 = sol1.y.T

# (a) LU decomposition
sol2 = solve_ivp(rhs_with_stream_LU, (t_eval[0], t_eval[-1]),
                 y0, t_eval=t_eval, vectorized=False)
A2 = sol2.y.T

# (b) bicgstab
sol3 = solve_ivp(rhs_with_stream_bicgstab, (t_eval[0], t_eval[-1]),
                 y0, t_eval=t_eval, vectorized=False)
A3 = sol3.y.T

# (b) gmres
sol4 = solve_ivp(rhs_with_stream_gmres, (t_eval[0], t_eval[-1]),
                 y0, t_eval=t_eval, vectorized=False)
A4 = sol4.y.T

# (c) FFT Poisson solve
sol5 = solve_ivp(rhs_with_stream_fft, (t_eval[0], t_eval[-1]),
                 y0, t_eval=t_eval, vectorized=False)
A5 = sol5.y.T
