"""
make_timelapse.py - record one frame's training as a timelapse for the player.

Run in the *gsplat* conda env (splat-transform must be installed too):

    python make_timelapse.py flame_steak --trainer "C:\\path\\to\\simple_trainer.py"

What it does:
  1. Trains frame 0 again with gsplat's simple_trainer.py (same settings as the
     flipbook), saving a .ply snapshot at 100 points during training. Snapshots are
     dense early, where training changes the most, and sparse later:
        35 snapshots from step 1 to 500, 35 from 500 to 2000, 30 from 2000 to 7000.
     Output: flame_steak/timelapse_run/ply/point_cloud_<step>.ply
     (Your flipbook files are not touched.)
  2. Converts each snapshot to SOG for the player:
        player/timelapse/frame_0000.sog ... frame_0099.sog
        player/timelapse/steps.json   (which training step each snapshot shows)

Safe to re-run: training is skipped if the snapshots already exist, and
snapshots already converted are skipped.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path


def snapshot_steps():
    """100 training steps to snapshot: dense at the start, sparse at the end."""
    def evenly(a, b, n):
        return [round(a + (b - a) * i / (n - 1)) for i in range(n)]
    steps = evenly(1, 500, 35) + evenly(500, 2000, 36)[1:] + evenly(2000, 7000, 31)[1:]
    return sorted(set(steps))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", type=Path, help="scene folder, e.g. flame_steak")
    parser.add_argument("--trainer", type=Path,
                        default=Path.home() / "gsplat-repo" / "examples" / "simple_trainer.py",
                        help="path to gsplat's examples/simple_trainer.py")
    parser.add_argument("--frame", default="0000", help="which frame folder to train (default 0000)")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "player" / "timelapse",
                        help="where the .sog snapshots go (default: player/timelapse)")
    args = parser.parse_args()

    scene = args.scene.resolve()
    trainer = args.trainer.resolve()
    frame_dir = scene / "frames" / args.frame
    run_dir = scene / "timelapse_run"
    ply_dir = run_dir / "ply"
    steps = snapshot_steps()
    max_steps = steps[-1]

    # ---------------------------------------------------------------- 1. train
    if ply_dir.exists() and len(list(ply_dir.glob("point_cloud_*.ply"))) >= len(steps):
        print(f"Snapshots already exist in {ply_dir} - skipping training")
    else:
        if not trainer.exists():
            raise SystemExit(f"Can't find simple_trainer.py at {trainer} - pass --trainer")
        sparse = frame_dir / "sparse" / "0"
        if not sparse.exists():
            shutil.copytree(scene / "colmap" / "sparse" / "0", sparse)
        cmd = [
            sys.executable, str(trainer), "mcmc",
            "--data_dir", str(frame_dir),
            "--data_factor", "1",
            "--result_dir", str(run_dir),
            "--max_steps", str(max_steps),
            "--strategy.cap-max", "300000",
            "--test_every", "1000",
            "--eval_steps", "-1",
            "--save_steps", "-1",
            "--save_ply",
            "--disable_viewer",
            "--ply_steps", *[str(s) for s in steps],
        ]
        print(f"Training frame {args.frame} for {max_steps} steps, saving {len(steps)} snapshots...")
        subprocess.run(cmd, cwd=trainer.parent, check=True)

    # ---------------------------------------------------------------- 2. convert
    tool = shutil.which("splat-transform")
    if tool is None:
        raise SystemExit("splat-transform not found - run: npm install -g @playcanvas/splat-transform")

    # The trainer names each snapshot after its 0-based step index (step 7000 -> point_cloud_6999.ply).
    # Sort by that number, not alphabetically (alphabetically, 1000 would come before 250).
    plys = sorted(ply_dir.glob("point_cloud_*.ply"),
                  key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
    if not plys:
        raise SystemExit(f"No snapshots found in {ply_dir}")

    args.out.mkdir(parents=True, exist_ok=True)
    shown_steps = []
    for i, ply in enumerate(plys):
        step = int(re.search(r"(\d+)", ply.stem).group(1)) + 1      # 6999 -> "step 7000"
        sog = args.out / f"frame_{i:04d}.sog"
        if not sog.exists():
            subprocess.run([tool, str(ply), str(sog)], check=True, capture_output=True)
        shown_steps.append(step)
        print(f"[{i + 1}/{len(plys)}] step {step:>5} -> {sog.name}  {sog.stat().st_size / 1e6:.2f} MB")

    (args.out / "steps.json").write_text(json.dumps(shown_steps))
    print(f"\nDone: {len(plys)} snapshots in {args.out}, steps listed in steps.json")


if __name__ == "__main__":
    main()
