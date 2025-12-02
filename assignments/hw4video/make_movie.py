import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

data = np.load("cool_data.npz")
t = data["t"]
W = data["W"]

fig, ax = plt.subplots()
cmap = "turbo"

ims = []

for i in range(len(t)):
    im = ax.imshow(W[i], origin="lower", animated=True,
                   cmap=cmap, extent=[-10, 10, -10, 10])
    if i == 0:
        ax.imshow(W[i], origin="lower",
                  cmap=cmap, extent=[-10, 10, -10, 10])
    ax.set_title(f"t = {t[i]:.2f}")
    ims.append([im])

ani = animation.ArtistAnimation(fig, ims,
                                interval=50,
                                blit=True,
                                repeat_delay=1000)

ani.save("AsCoolAsItGets.gif", writer="pillow")

plt.show()
