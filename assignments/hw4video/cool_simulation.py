import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp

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

Aop = sp.kron(I1, Dxx1, format="csr") + sp.kron(Dxx1, I1, format="csr")
Bop = sp.kron(Dx1, I1, format="csr")
Cop = sp.kron(I1, Dx1, format="csr")

# FFT Poisson solver setup
k_base = (2.0 * np.pi / L) * np.concatenate((np.arange(0, n//2), np.arange(-n//2, 0)))
kx = k_base.copy()
ky = k_base.copy()
kx[0] = 1e-6
ky[0] = 1e-6
KX, KY = np.meshgrid(kx, ky, indexing="xy")
K2 = KX**2 + KY**2

def rhs_fft(t, wvec):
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

def gaussian_vortex(x, y, x0, y0, amp=1.0, sigx=1.0, sigy=1.0, theta=0.0):
    X = x - x0
    Y = y - y0
    ct = np.cos(theta)
    st = np.sin(theta)
    Xp = ct * X + st * Y
    Yp = -st * X + ct * Y
    return amp * np.exp(-(Xp**2 / sigx**2 + Yp**2 / sigy**2))

x = np.linspace(-L/2, L/2 - h, n)
y = np.linspace(-L/2, L/2 - h, n)
X, Y = np.meshgrid(x, y, indexing="xy")

def ic_two_opposite():
    w = np.zeros_like(X)
    w += gaussian_vortex(X, Y, -3, 0, amp= 1)
    w += gaussian_vortex(X, Y,  3, 0, amp=-1)
    return w

def ic_two_same():
    w = np.zeros_like(X)
    w += gaussian_vortex(X, Y, -3, 0, amp=1)
    w += gaussian_vortex(X, Y,  3, 0, amp=1)
    return w

def ic_two_pairs():
    w = np.zeros_like(X)
    w += gaussian_vortex(X, Y, -4,  2, amp= 1)
    w += gaussian_vortex(X, Y, -2,  2, amp=-1)
    w += gaussian_vortex(X, Y,  2, -2, amp= 1)
    w += gaussian_vortex(X, Y,  4, -2, amp=-1)
    return w

def ic_random(num_vortices=12, seed=1):
    rng = np.random.default_rng(seed)
    w = np.zeros_like(X)
    for _ in range(num_vortices):
        x0 = rng.uniform(-8, 8)
        y0 = rng.uniform(-8, 8)
        amp = rng.uniform(0.6, 1.6) * (1 if rng.random() < 0.5 else -1)
        sigx = rng.uniform(0.5, 1.5)
        sigy = rng.uniform(0.5, 1.5)
        theta = rng.uniform(0, np.pi)
        w += gaussian_vortex(X, Y, x0, y0, amp, sigx, sigy, theta)
    return w

def run_simulation(w0, T=12.0, nframes=240):
    y0 = w0.reshape(-1, order="F")
    t_eval = np.linspace(0, T, nframes)
    sol = solve_ivp(rhs_fft, (0, T), y0, t_eval=t_eval)
    W = sol.y.T.reshape(nframes, n, n, order="F")
    return t_eval, W

if __name__ == "__main__":
    w0 = ic_random(12)
    t, W = run_simulation(w0, T=12, nframes=240)
    np.savez("cool_data.npz", t=t, W=W)
    print("Saved cool_data.npz")
