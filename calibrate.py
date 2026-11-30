"""
calibrate.py - solve the 21 camera poses once, from a single frame, with COLMAP.

Run in the *colmap* conda env (official pycolmap):
    python calibrate.py data/flame_steak/frames/0000

Output:
    data/flame_steak/colmap/database.db     features + matches (COLMAP's working file)
    data/flame_steak/colmap/sparse/0/       cameras.bin, images.bin, points3D.bin

The cameras never move, so this one solve is reused for every frame of the flipbook.
"""

import argparse
import shutil
from pathlib import Path

import pycolmap


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("frame_dir", type=Path, help="a frame folder containing images/, e.g. frames/0000")
    parser.add_argument("--out", type=Path, default=None,
                        help="output folder (default: <scene>/colmap)")
    args = parser.parse_args()

    image_dir = args.frame_dir / "images"
    n_images = len(list(image_dir.glob("*.png")))
    if n_images == 0:
        raise SystemExit(f"No .png images in {image_dir}")

    out = args.out or args.frame_dir.parent.parent / "colmap"
    if out.exists():
        shutil.rmtree(out)                    # always start fresh
    out.mkdir(parents=True)
    database = out / "database.db"

    print(f"1/3  Extracting features from {n_images} images...")
    # SINGLE: all cameras share one set of intrinsics (same GoPro model).
    # PINHOLE: GoPro linear mode is close enough to distortion-free.
    # (pycolmap 4.x: the camera model lives in ImageReaderOptions.)
    reader_options = pycolmap.ImageReaderOptions()
    reader_options.camera_model = "PINHOLE"
    pycolmap.extract_features(str(database), str(image_dir),
                              camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader_options)

    print("2/3  Matching every image against every other image...")
    pycolmap.match_exhaustive(str(database))

    print("3/3  Solving camera poses and 3D points (incremental mapping)...")
    raw = out / "sparse_raw"
    raw.mkdir()
    reconstructions = pycolmap.incremental_mapping(str(database), str(image_dir), str(raw))
    if not reconstructions:
        raise SystemExit("COLMAP could not build a reconstruction from these images.")

    # COLMAP can split into several partial models if some images don't connect.
    # Keep the one that registered the most images.
    best = max(reconstructions.values(), key=lambda r: r.num_reg_images())
    sparse = out / "sparse" / "0"
    sparse.mkdir(parents=True)
    best.write(str(sparse))
    shutil.rmtree(raw)

    print("\n--- Result ---")
    print(best.summary())
    print(f"\nRegistered {best.num_reg_images()} / {n_images} images "
          f"across {len(reconstructions)} model(s).")
    for camera in best.cameras.values():
        print(f"Camera: {camera}")
    if best.num_reg_images() < n_images:
        print("WARNING: not every camera was solved. Send this output to Claude before training.")
    else:
        print(f"All cameras solved. Model saved to {sparse}")


if __name__ == "__main__":
    main()
