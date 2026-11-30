import numpy as np
import matplotlib.pyplot as plt

sequence = np.load("sequence.npy")
print(sequence.shape)


for frame in sequence:

    grid = frame.transpose(2,1,0).astype(bool)


    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.voxels(
        grid,
        facecolors="steelblue",
        edgecolor="black",
        linewidth=0.3
    )

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_box_aspect(grid.shape)

    plt.show()

