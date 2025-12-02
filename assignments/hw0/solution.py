# Homework Python template file
import numpy as np

# Exercise 1
A_matrix = np.array([[34, 45],
              [17, 6]])

# Exercise 2
A = np.array([[1, 2],
              [-1, 1]])
B = np.array([[2, 0],
              [0, 2]])
C = np.array([[2, 0, -3],
              [0, 0, -1]])
D = np.array([[1, 2],
              [2, 3],
              [-1, 0]])
x = np.array([[1],
              [0]])
y = np.array([[0],
              [1]])
z = np.array([[1],
              [2],
              [-1]])

# Exercise 3
f = lambda x: -x - np.cos(x)
df = lambda x: -1 + np.sin(x)
tol = 1e-6

# Newton-Raphson Method
x_vals = [-3.0]
while True:
    x_new = x_vals[-1] - f(x_vals[-1]) / df(x_vals[-1])
    x_vals.append(x_new)
    if abs(f(x_new)) < tol:
        break

x_newton = np.array(x_vals).reshape(-1, 1)
newton_iters = len(x_vals) - 1

# Bisection Method
xa, xb = -3.0, 1.0
mid_vals = []
while True:
    xm = (xa + xb) / 2
    mid_vals.append(xm)
    if abs(f(xm)) < tol or abs(xb - xa) / 2 < tol:
        break
    if f(xa) * f(xm) < 0:
        xb = xm
    else:
        xa = xm

x_bisection = np.array(mid_vals).reshape(-1, 1)
bisection_iters = len(mid_vals)

# Assign the variables you are asked to save here
A1 = A_matrix
A2 = A+B
A3 = 3 * x - 4 * y
A4 = A @ x
A5 = B @ (x - y)
A6 = D @ x
A7 = D @ y + z
A8 = A @ B
A9 = B @ C
A10 = C @ D
A11 = x_newton
A12 = x_bisection
A13 = np.array([[newton_iters, bisection_iters]])

# Display results
for i in range(1, 14):
    print(f"A{i} =\n{eval(f'A{i}')}\n")