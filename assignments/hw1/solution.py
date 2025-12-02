import numpy as np
from scipy.integrate import solve_ivp

# ---------------- Problem 1 ----------------


def f(t, y):
    return -3.0 * y * np.sin(t)


def y_true(t):
    return (np.pi / np.sqrt(2.0)) * np.exp(3.0 * (np.cos(t) - 1.0))


def forward_euler(f, y0, t):
    y = np.empty_like(t, dtype=float)
    y[0] = y0
    for n in range(len(t) - 1):
        dt = t[n+1] - t[n]
        y[n+1] = y[n] + dt * f(t[n], y[n])
    return y


def heun(f, y0, t):
    y = np.empty_like(t, dtype=float)
    y[0] = y0
    for n in range(len(t) - 1):
        dt = t[n+1] - t[n]
        k1 = f(t[n], y[n])
        y_pred = y[n] + dt * k1
        k2 = f(t[n+1], y_pred)
        y[n+1] = y[n] + 0.5 * dt * (k1 + k2)
    return y


dts = [2.0**(-k) for k in range(2, 9)]
errors_fe, errors_heun = [], []
fe_last, heun_last = None, None


for dt in dts:
    t = np.arange(0.0, 5.0 + dt, dt)
    y0 = np.pi / np.sqrt(2.0)
    y_fe = forward_euler(f, y0, t)
    y_he = heun(f, y0, t)
    y_ex = y_true(t)
    errors_fe.append(np.mean(np.abs(y_ex - y_fe)))
    errors_heun.append(np.mean(np.abs(y_ex - y_he)))
    if abs(dt - 2.0**-8) < 1e-15:
        fe_last = y_fe.reshape(-1, 1)     # column vector
        heun_last = y_he.reshape(-1, 1)   # column vector

slope_fe = float(np.polyfit(np.log(dts), np.log(errors_fe), 1)[0])
slope_heun = float(np.polyfit(np.log(dts), np.log(errors_heun), 1)[0])

# ---------------- Problem 2 ----------------


def vdp_rhs(t, Y, eps):
    y, v = Y
    return [v, -eps*(y*y - 1.0)*v - y]


t_eval = np.arange(0.0, 32.5, 0.5)
y0, v0 = np.sqrt(3.0), 1.0
cols = []
for eps in [0.1, 1.0, 20.0]:
    sol = solve_ivp(lambda tt, YY: vdp_rhs(tt, YY, eps),
                    (t_eval[0], t_eval[-1]),
                    [y0, v0],
                    t_eval=t_eval)
    cols.append(sol.y[0])
vdp_matrix = np.vstack(cols).T


def slope_tol_vs_dt(method_name=None):
    tols = [10.0**(-k) for k in range(4, 11)]
    avgs = []
    for tol in tols:
        kwargs = dict(atol=tol, rtol=tol)
        if method_name is not None:
            kwargs["method"] = method_name
        sol = solve_ivp(lambda tt, YY: vdp_rhs(tt, YY, 1.0),
                        (0.0, 32.0),
                        [2.0, np.pi**2],
                        **kwargs)
        dt_avg = float(np.mean(np.diff(sol.t)))
        avgs.append(dt_avg)
    return float(np.polyfit(np.log(avgs), np.log(tols), 1)[0])


slope_rk45 = slope_tol_vs_dt(None)
slope_rk23 = slope_tol_vs_dt("RK23")
slope_lsoda = slope_tol_vs_dt("LSODA")

# ---------------- Problem 3 ----------------


def fhn_rhs(t, X, a1, a2, b, c, I_in, d12, d21):
    v1, w1, v2, w2 = X
    dv1 = -v1**3 + (1 + a1)*v1**2 - a1*v1 - w1 + I_in + d12*v2
    dw1 = b*v1 - c*w1
    dv2 = -v2**3 + (1 + a2)*v2**2 - a2*v2 - w2 + I_in + d21*v1
    dw2 = b*v2 - c*w2
    return [dv1, dw1, dv2, dw2]


a1, a2, b, c, I_in = 0.05, 0.25, 0.01, 0.01, 0.1
t3 = np.arange(0.0, 100.5, 0.5)
X0 = [0.1, 0.0, 0.1, 0.0]
pairs = [(0.0, 0.0), (0.0, 0.2), (-0.1, 0.2), (-0.3, 0.2), (-0.5, 0.2)]


def run_fhn(d12, d21):
    sol = solve_ivp(
        lambda tt, XX: fhn_rhs(tt, XX, a1, a2, b, c, I_in, d12, d21),
        (t3[0], t3[-1]),
        X0,
        t_eval=t3,
        method="BDF"
    )
    return np.column_stack([sol.y[0], sol.y[2], sol.y[1], sol.y[3]])


A11 = run_fhn( 0.0, 0.0)
A12 = run_fhn( 0.0, 0.2)
A13 = run_fhn(-0.1, 0.2)
A14 = run_fhn(-0.3, 0.2)
A15 = run_fhn(-0.5, 0.2)

A1 = fe_last
A2 = np.array(errors_fe)
A3 = slope_fe
A4 = heun_last
A5 = np.array(errors_heun)
A6 = slope_heun
A7 = vdp_matrix
A8 = slope_rk45
A9 = slope_rk23
A10 = slope_lsoda

print("A2 shape:", A2.shape, "A5 shape:", A5.shape)
print("A7 shape:", A7.shape)
print("Slopes A8,A9,A10:", A8, A9, A10)
print("A11..A15 shapes:", A11.shape, A12.shape, A13.shape, A14.shape, A15.shape)
print("All variables A1–A15 computed successfully.")
