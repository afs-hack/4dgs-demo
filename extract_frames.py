"""
extract_frames.py - pull still frames out of the N3DV multi-camera videos.

Input  (the dataset as downloaded):
    data/flame_steak/cam00.mp4 ... cam20.mp4

Output (one folder per moment in time, one image per camera):
    data/flame_steak/frames/0000/images/cam00.png ... cam20.png
    data/flame_steak/frames/0002/images/...
    ...

Each frame folder is laid out the way gsplat's simple_trainer.py expects a
scene: an images/ folder (and later a sparse/0/ COLMAP model next to it).

Examples:
    python extract_frames.py data/flame_steak                     # just frame 0
    python extract_frames.py data/flame_steak --end 300 --step 2  # every 2nd frame, whole clip

Disk space: at the default half resolution (1352x1014) each PNG is ~2 MB,
so 150 frames x 21 cameras is roughly 6 GB.
"""

import argparse
from pathlib import Path

import cv2
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", type=Path, help="folder containing cam00.mp4 ... cam20.mp4")
    parser.add_argument("--start", type=int, default=0, help="first frame to extract (default 0)")
    parser.add_argument("--end", type=int, default=1, help="stop before this frame (default 1)")
    parser.add_argument("--step", type=int, default=1, help="keep every Nth frame (default 1)")
    parser.add_argument("--downscale", type=int, default=2,
                        help="shrink images by this factor (default 2: 2704x2028 -> 1352x1014)")
    args = parser.parse_args()

    videos = sorted(args.scene.glob("cam*.mp4"))
    if not videos:
        raise SystemExit(f"No cam*.mp4 files found in {args.scene}")
    wanted = set(range(args.start, args.end, args.step))
    print(f"Found {len(videos)} cameras; extracting {len(wanted)} frames "
          f"({args.start} to {args.end - 1}, every {args.step})")

    out_root = args.scene / "frames"

    for video_path in tqdm(videos, desc="cameras"):
        cam_name = video_path.stem            # "cam00"
        video = cv2.VideoCapture(str(video_path))

        # Read frames in order from the beginning. Jumping straight to a frame
        # number in an .mp4 can land on the wrong frame, and since all 21
        # videos must stay in sync, reading sequentially is the safe choice.
        frame_idx = 0
        while frame_idx < args.end:
            ok, image = video.read()          # numpy array, shape (H, W, 3), BGR order
            if not ok:
                print(f"  {cam_name}: video ended at frame {frame_idx}")
                break

            if frame_idx in wanted:
                if args.downscale > 1:
                    h, w = image.shape[:2]
                    image = cv2.resize(image, (w // args.downscale, h // args.downscale),
                                       interpolation=cv2.INTER_AREA)  # best for shrinking

                image_dir = out_root / f"{frame_idx:04d}" / "images"
                image_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(image_dir / f"{cam_name}.png"), image)

            frame_idx += 1

        video.release()

    print(f"Done. Frames are in {out_root}")


if __name__ == "__main__":
    main()
