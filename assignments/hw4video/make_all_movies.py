import numpy as np
from cool_simulation import (
    ic_two_opposite, ic_two_same, ic_two_pairs, ic_random,
    run_simulation
)
import matplotlib.pyplot as plt
import matplotlib.animation as animation


def save_movie(npz_name, gif_name, cmap="turbo"):
    data = np.load(npz_name)
    t = data["t"]
    W = data["W"]

    fig, ax = plt.subplots()
    ims = []
    for i in range(len(t)):
        im = ax.imshow(W[i], origin="lower", animated=True, cmap=cmap,
                       extent=[-10, 10, -10, 10])
        if i == 0:
            ax.imshow(W[i], origin="lower", cmap=cmap,
                      extent=[-10, 10, -10, 10])
        ax.set_title(f"t = {t[i]:.2f}")
        ims.append([im])

    ani = animation.ArtistAnimation(fig, ims,
                                    interval=50, blit=True,
                                    repeat_delay=500)
    ani.save(gif_name, writer="pillow")
    plt.close(fig)
    print(f"Saved {gif_name}")


# ------------------ CASE 1 ------------------
w0 = ic_two_opposite()
t, W = run_simulation(w0)
np.savez("case1_opposite.npz", t=t, W=W)
save_movie("case1_opposite.npz", "case1_opposite.gif")

# ------------------ CASE 2 ------------------
w0 = ic_two_same()
t, W = run_simulation(w0)
np.savez("case2_same.npz", t=t, W=W)
save_movie("case2_same.npz", "case2_same.gif")

# ------------------ CASE 3 ------------------
w0 = ic_two_pairs()
t, W = run_simulation(w0)
np.savez("case3_pairs.npz", t=t, W=W)
save_movie("case3_pairs.npz", "case3_pairs.gif")

# ------------------ CASE 4 ------------------
w0 = ic_random(12)
t, W = run_simulation(w0)
np.savez("case4_random.npz", t=t, W=W)
save_movie("case4_random.npz", "case4_random.gif")

print("All four videos generated!")
