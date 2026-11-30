"""
convert_flipbook.py - compress every flipbook frame from .ply to .sog for the web player.

Needs splat-transform on the PATH (npm install -g @playcanvas/splat-transform).
Runs in any conda env - it only calls the splat-transform command.

    python convert_flipbook.py flame_steak

Input : flame_steak/flipbook/frame_0000.ply ... frame_0149.ply
Output: player/frames/frame_0000.sog ...      (next to this script)

No rotation is applied here: the player page sets the orientation (-150, 0, 180),
exactly like SuperSplat. Safe to stop and restart: existing .sog files are skipped.
"""

import argparse
import shutil
import subprocess
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", type=Path, help="scene folder, e.g. flame_steak")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "player" / "frames",
                        help="where the .sog files go (default: player/frames next to this script)")
    args = parser.parse_args()

    tool = shutil.which("splat-transform")       # finds splat-transform.cmd on Windows
    if tool is None:
        raise SystemExit("splat-transform not found - run: npm install -g @playcanvas/splat-transform")

    plys = sorted((args.scene / "flipbook").glob("frame_*.ply"))
    if not plys:
        raise SystemExit(f"No frame_*.ply files in {args.scene / 'flipbook'}")
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Converting {len(plys)} frames to {args.out}")

    total_in = total_out = 0
    start = time.time()
    for i, ply in enumerate(plys):
        sog = args.out / (ply.stem + ".sog")
        if not sog.exists():
            subprocess.run([tool, str(ply), str(sog)], check=True, capture_output=True)
        total_in += ply.stat().st_size
        total_out += sog.stat().st_size
        print(f"[{i + 1}/{len(plys)}] {sog.name}  {sog.stat().st_size / 1e6:.1f} MB")

    print(f"\nDone in {(time.time() - start) / 60:.1f} min. "
          f"{total_in / 1e9:.2f} GB of .ply -> {total_out / 1e9:.2f} GB of .sog "
          f"({total_in / max(total_out, 1):.0f}x smaller)")


if __name__ == "__main__":
    main()
