# Flipbook 4D Gaussian Splatting: flame_steak

A moving 3D scene built as a **flipbook**: one Gaussian splat per video frame, played back in order in the browser.
150 frames (10 seconds at 15 fps) of the *flame_steak* scene from the Neural 3D Video dataset, captured by 21 synchronized cameras.

**Live demo:** https://YOUR-USERNAME.github.io/YOUR-REPO/player/
**Training timelapse** (frame 0 going from the initial points to the finished splat, 100 snapshots): https://YOUR-USERNAME.github.io/YOUR-REPO/player/?set=timelapse

## How it was made

| Step | Tool | Result |
|---|---|---|
| Extract every 2nd frame from 21 videos, downscaled 2x to 1352x1014 | OpenCV | 150 frames x 21 views |
| Solve the camera poses once on frame 0 | COLMAP (pycolmap 4.2.1), PINHOLE, shared intrinsics | 21/21 cameras, 3,634 points, 0.66 px reprojection error |
| Train one splat per frame, all reusing frame 0's poses and points | gsplat 1.5.3 `simple_trainer.py`, MCMC, 7,000 steps | ~77k Gaussians per frame, ~6 min each on an RTX 4060 |
| Compress each frame | PlayCanvas splat-transform 3.12 | `.ply` to `.sog` (SOG v3) |
| Play back | PlayCanvas engine 2.24.3 | `player/index.html` |

The cameras never move, so every frame shares one COLMAP solve (`flame_steak/colmap/sparse/0/`, included here). That keeps every frame in the same coordinate system and orientation.

## View it locally

Open `player/`, double-click `start_demo.bat` (Windows), or run `python -m http.server 8000` in that folder and open http://localhost:8000.
The page has to be served over http rather than opened as a file.

Controls: drag to orbit, right-drag to pan, scroll to zoom, WASD/arrows to move, Q/E to move down/up, Space to play/pause, `,` and `.` to step, H to hide the controls.

## Reproduce it

**Data.** Download `flame_steak` from the [Neural 3D Video dataset](https://github.com/facebookresearch/Neural_3D_Video) and put the 21 `cam*.mp4` files in `flame_steak/`.

**Environments (Windows, NVIDIA GPU):**

- `gsplat` conda env: Python 3.10, PyTorch 2.4.1+cu124, gsplat 1.5.3 (prebuilt wheel from docs.gsplat.studio/whl/pt24cu124), opencv-python, tqdm.
  - Clone gsplat's examples at v1.5.3: `git clone --branch v1.5.3 https://github.com/nerfstudio-project/gsplat.git gsplat-repo`
  - Install `gsplat-repo/examples/requirements.txt` without `fused-ssim` and `fused-bilagrid` (those need compiling on Windows), and add a pure-PyTorch `fused_ssim.py` stand-in to the examples folder.
  - `simple_trainer.py` needs the old pycolmap reader (`pip show pycolmap` should say 0.0.1). Don't install the official pycolmap in this env, because the two share a name.
- `colmap` conda env: Python 3.10, official `pycolmap` (4.2.1), opencv-python, tqdm.
- Node.js LTS + `npm install -g @playcanvas/splat-transform --allow-scripts=webgpu`

**Steps (run from this folder):**

```
conda activate colmap
python extract_frames.py flame_steak --end 300 --step 2
python calibrate.py flame_steak/frames/0000        # optional: a solve is already included

conda activate gsplat
python train_flipbook.py flame_steak --trainer path/to/gsplat-repo/examples/simple_trainer.py
python convert_flipbook.py flame_steak
python make_timelapse.py flame_steak --trainer path/to/gsplat-repo/examples/simple_trainer.py   # optional
```

Then copy the PlayCanvas 2.24.3 files into `player/lib/` (from `npm install playcanvas@2.24.3`: `build/playcanvas.mjs` and `scripts/esm/camera-controls.mjs`).

Notes:
- If you re-run `calibrate.py`, COLMAP picks a new coordinate frame, so the orientation in `player/index.html` (`rotation: [-150, 0, 180]`) may need adjusting.
- The splat-transform and PlayCanvas versions have to match: splat-transform 3.x writes SOG v3, which needs PlayCanvas 2.24 or newer.
- Training isn't bit-for-bit deterministic, so re-runs look the same but aren't identical.

## Credits and licenses

**Data.** The *flame_steak* scene is from the [Neural 3D Video dataset](https://github.com/facebookresearch/Neural_3D_Video) by Meta Platforms, Inc.: T. Li et al., "Neural 3D Video Synthesis from Multi-view Video", CVPR 2022. It is licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

**Changes made:** frames were extracted from the original videos and downscaled, and a 3D Gaussian splat was trained for each frame and compressed to SOG. The trained frames in `player/frames/` and the COLMAP solve in `flame_steak/colmap/` are derived from the dataset and are shared under the same CC BY-NC 4.0 license: **non-commercial use only**, with attribution. The original videos are not included; download them from the dataset page.

**Software.**
- [PlayCanvas engine](https://github.com/playcanvas/engine) (MIT). `player/lib/playcanvas.mjs` and `player/lib/camera-controls.mjs` are redistributed unchanged, with their license in `player/lib/LICENSE-playcanvas.txt`.
- Used but not included: [gsplat](https://github.com/nerfstudio-project/gsplat) (Apache-2.0), [COLMAP / pycolmap](https://colmap.github.io) (BSD), [splat-transform](https://github.com/playcanvas/splat-transform) (MIT).

The scripts in this folder are my own.
