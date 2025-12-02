import numpy as np
from scipy.sparse import spdiags, eye, kron

with open("Fmat.npz", "r") as f:
    Fmat = np.load("Fmat.npz")["Fmat"]
with open("permvec.npz", "r") as f:
    permvec = np.load("permvec.npz")["permvec"]

# prob 1
n = 8
L = 20.0
h = L / n

e = np.ones(n)

Dx = spdiags([-0.5*e, 0.5*e], [-1, 1], n, n).toarray()
Dx[0, -1]  = -0.5
Dx[-1, 0]  =  0.5
Dx /= h

Dxx = spdiags([e, -2*e, e], [-1, 0, 1], n, n).toarray()
Dxx[0, -1] = 1.0
Dxx[-1, 0] = 1.0
Dxx /= h**2

I = np.eye(n)

A1 = np.matrix(np.kron(I, Dxx) + np.kron(Dxx, I))
A2 = np.matrix(np.kron(Dx, I))
A3 = np.matrix(np.kron(I, Dx))

# prob 2
n = 320
block = 20
num = 4
ct = n // 2
half = num * block // 2

sub = Fmat[ct-half:ct+half, ct-half:ct+half]
blocks = []
for i in range(num):
    for j in range(num):
        blocks.append(sub[i*block:(i+1)*block, j*block:(j+1)*block])

re_order = [None]*len(blocks)
for i, p in enumerate(permvec):
    re_order[p] = blocks[i]

re_sub = np.zeros_like(sub, dtype=complex)
idx = 0
for i in range(num):
    for j in range(num):
        re_sub[i*block:(i+1)*block, j*block:(j+1)*block] = re_order[idx]
        idx += 1

Fnew = np.copy(Fmat)
Fnew[ct-half:ct+half, ct-half:ct+half] = re_sub

Fshifted = np.fft.ifftshift(Fnew)
img = np.fft.ifft2(Fshifted)

A4 = np.abs(Fnew)
A5 = np.abs(img)
