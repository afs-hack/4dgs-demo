"""
train_flipbook.py - train one Gaussian splat per frame with gsplat's simple_trainer.py.

Run in the *gsplat* conda env, from Chrome Remote Desktop for long runs
(Windows stops processes started over SSH when the connection drops):

    python train_flipbook.py data/flame_steak --limit 1     # test on one frame first
    python train_flipbook.py data/flame_steak               # then all frames

For each frame folder (frames/XXXX/images/) it:
  1. copies the shared COLMAP model (colmap/sparse/0) in as frames/XXXX/sparse/0
     - the cameras never move, so every frame reuses the frame-0 poses and points
  2. runs simple_trainer.py (MCMC strategy, capped Gaussian count)
  3. copies the finished splat to flipbook/frame_0000.ply, frame_0001.ply, ...

Safe to stop and restart: frames that already have a flipbook .ply are skipped.
"""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", type=Path, help="scene folder, e.g. data/flame_steak")
    parser.add_argument("--trainer", type=Path,
                        default=Path.home() / "gsplat-repo" / "examples" / "simple_trainer.py",
                        help="path to gsplat's examples/simple_trainer.py")
    parser.add_argument("--steps", type=int, default=7000, help="training steps per frame (default 7000)")
    parser.add_argument("--cap", type=int, default=300_000,
                        help="max Gaussians per frame (default 300k: keeps VRAM and file size down)")
    parser.add_argument("--limit", type=int, default=None, help="only train the first N frames")
    args = parser.parse_args()

    scene = args.scene.resolve()
    trainer = args.trainer.resolve()
    if not trainer.exists():
        raise SystemExit(f"Can't find simple_trainer.py at {trainer} - pass --trainer")

    shared_sparse = scene / "colmap" / "sparse" / "0"
    if not shared_sparse.exists():
        raise SystemExit(f"No COLMAP model at {shared_sparse} - run calibrate.py first")

    frames = sorted(d for d in (scene / "frames").iterdir() if (d / "images").is_dir())
    if args.limit:
        frames = frames[:args.limit]
    flipbook = scene / "flipbook"
    flipbook.mkdir(exist_ok=True)
    print(f"{len(frames)} frames to process, {args.steps} steps each, cap {args.cap:,} Gaussians")

    for i, frame_dir in enumerate(frames):
        out_ply = flipbook / f"frame_{i:04d}.ply"   # consecutive numbering for the player
        if out_ply.exists():
            print(f"[{i + 1}/{len(frames)}] {frame_dir.name}: already done, skipping")
            continue

        sparse = frame_dir / "sparse" / "0"
        if not sparse.exists():
            shutil.copytree(shared_sparse, sparse)

        result_dir = scene / "results" / frame_dir.name
        cmd = [
            sys.executable, str(trainer), "mcmc",
            "--data_dir", str(frame_dir),
            "--data_factor", "1",               # images are already downscaled
            "--result_dir", str(result_dir),
            "--max_steps", str(args.steps),
            "--strategy.cap-max", str(args.cap),
            "--test_every", "1000",             # only image 0 (cam00) held out; train on the other 20
            "--eval_steps", "-1",               # skip evaluation to save time
            "--save_steps", "-1",               # skip .pt checkpoints to save disk
            "--save_ply",
            "--disable_viewer",
        ]
        print(f"[{i + 1}/{len(frames)}] {frame_dir.name}: training...")
        start = time.time()
        subprocess.run(cmd, cwd=trainer.parent, check=True)   # stops the loop if training fails

        ply = result_dir / "ply" / f"point_cloud_{args.steps - 1}.ply"
        shutil.copy(ply, out_ply)
        minutes = (time.time() - start) / 60
        print(f"[{i + 1}/{len(frames)}] {frame_dir.name}: done in {minutes:.1f} min -> {out_ply.name}")

    print(f"All done. Flipbook frames are in {flipbook}")


if __name__ == "__main__":
    main()
