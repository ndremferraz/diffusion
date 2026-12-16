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
            ax.set_box_aspect(grid.shape)

            fig.savefig(
                output_dir / f"sequence_{scene_index:05d}_frame_{frame_index:03d}.png",
                bbox_inches="tight",
            )
            plt.close(fig)


if __name__ == "__main__":
    main()
