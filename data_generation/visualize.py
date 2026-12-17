from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    scenes = np.load(Path(__file__).with_name("scenes.npy"))[10:20]
    print(scenes.shape)
    output_dir = Path(__file__).with_name("plots")
    output_dir.mkdir(exist_ok=True)

    for scene_index, sequence in enumerate(scenes, start=1):
        for frame_index, frame in enumerate(sequence, start=1):
            grid = frame.transpose(2, 1, 0).astype(bool)

            fig = plt.figure(figsize=(8, 8))
            ax = fig.add_subplot(111, projection="3d")

            ax.voxels(
                grid,
                facecolors="steelblue",
                edgecolor="black",
                linewidth=0.3,
            )

            ax.set_title(
                f"Sequence {scene_index}/{len(scenes)} — "
                f"Frame {frame_index}/{len(sequence)}"
            )
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")
            nx, ny, nz = grid.shape
            ax.set_xlim(0, nx)
            ax.set_ylim(0, ny)
            ax.set_zlim(0, nz)
            ax.set_autoscale_on(False)
            ax.set_box_aspect((nx, ny, nz))
            ax.view_init(elev=30, azim=-60)
            ax.set_proj_type("ortho")

            fig.savefig(
                output_dir / f"sequence_{scene_index:05d}_frame_{frame_index:03d}.png",
            )
            plt.close(fig)


if __name__ == "__main__":
    main()
