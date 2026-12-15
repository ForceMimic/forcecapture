---
venue: ICRA
year: 2025
repo: ForceMimic__forcecapture
url: https://github.com/ForceMimic/forcecapture
commit: acafb08
paper: "ForceMimic: Force-Centric Imitation Learning with Force-Motion Capture System for Contact-Rich Manipulation"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.py, docker/synthetic.py, docker/fc_shim.py
base_image: python:3.10-slim-bookworm
gpu_required: "no"
data: "synthetic recording generated in the container; released zucchini_shave.hdf5 (9.65 GB, Google Drive) read by HTTP range requests (low-dim data of all 139 demos + 2 full demos, ~110 MB transferred); authors' cvt_robomimic.py (Drive, sha256-pinned)"
demo: "Synthetic recording with known ground truth through tare_pyft.py (offline branch), create_hdf5.py, merge_hdf5.py and visualize_merge.py playback, checked against the truth; released dataset checked for obs/action-window and delta-filter consistency over all 139 demos, 2 demos replayed with visualize_merge.py and converted with cvt_robomimic.py"
run_command: docker build -t osrr/forcemimic__forcecapture:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/forcemimic__forcecapture:demo
result: partial
result_detail: "[demo] RESULT: PASS, 23/23 checks. The capture itself (collect_data.py, live tare, 2x T265 + L515 + F/T sensor + encoder) needs the hardware and was not run. Post-collection on synthetic ground truth: tare m 0.3505 kg (true 0.35), f0 error 0.007 N; create_hdf5 poses within 0.21 mm / 0.06 deg, gravity-compensated contact force within 0.16 N, width within 0.17 mm, 99.2% of points in OBJECT_SPACE; merge windows/filter identical to an independent re-implementation. Released zucchini_shave.hdf5: 139 demos / 40,192 frames / 38,802 samples, windows identical in 139/139 demos, 0 delta-filter violations, |F| p95 13.7 N; 2 demos replayed and converted to robomimic (pointcloud 262x10000x6, action_with_wrench 262x13). Torque gravity compensation is inconsistent upstream (residual up to 0.31 Nm at 90 deg tilt)."
fixes: "r3kit submodule has a git@ URL, cloned over https at the pinned commit 4ad621a; pynput needs evdev compiled (gcc in a build step) and an X server at import (Xvfb started by the demo); tare_pyft.py ends with a blocking open3d viewer, stubbed by docker/fc_shim.py (scripts otherwise run unmodified via runpy); tqdm and configargparse missing from requirements.txt; opencv-python-headless instead of opencv-python; Drive HEAD sometimes lacks Content-Length, so the size comes from a Range request"
image_size: 2.4 GB
build_minutes: 12
work_minutes: 85
date: "2026-12-15"
---

## Summary

Partial. ForceCapture is the software of the hand-held force-motion capture tool in ForceMimic.
The tool has two RealSense T265 tracking cameras (one on the peeler/force sensor, one on the
gripper part), an ATI-protocol 6-axis F/T sensor, an angle encoder for the gripper width and a
RealSense L515 observing the scene. The repository records these streams (`collect_data.py`),
calibrates the F/T payload (`tare_pyft.py`), annotates stages (`visualize_data.py`), turns a
recording into per-stage HDF5 files (`create_hdf5.py`) and merges them into the HybridIL
training file (`merge_hdf5.py`). Recording and the live tare need the device (the T265 and L515
are also discontinued), so they were not run.

Everything after the recording runs on CPU in Docker, on two inputs:

1. **Synthetic recording.** The recording is written in the driver file layouts with the rig
   calibration of `configs/pose.py`, so the ground truth is known. It is pushed through the
   unmodified `tare_pyft.py` (offline branch), `create_hdf5.py`, `merge_hdf5.py` and
   `visualize_merge.py`. The pipeline recovers the payload mass and force bias, the tool and
   gripper poses (0.2 mm), the gravity-compensated contact force (0.16 N) and the unwrapped
   gripper width.
2. **The authors' released dataset** (`zucchini_shave.hdf5`, 9.65 GB). It is read with HTTP
   range requests. All 139 demos have obs/action windows identical to the `merge_hdf5.py` rule
   and satisfy its delta filter. Two demos are replayed with `visualize_merge.py` and converted
   with the authors' `cvt_robomimic.py`.

The paper's quantitative results (HybridIL success rates on a robot) are not in this
repository. One upstream bug was found: the torque gravity compensation is inconsistent (see
Limitations).

## Repository

- Python scripts at the root plus `configs/` (configargparse files and `pose.py` extrinsics),
  `utils/`, `objs/` (tool meshes). The `r3kit` submodule (ForceMimic/r3kit @ 4ad621a) holds the
  device drivers (pyrealsense2, UDP F/T, serial encoder) and the least-squares tare solvers.
- There is no Dockerfile and no tests. The README installs with conda Python 3.10. The
  submodule URL is `git@github.com:...`, so it does not clone anonymously.
- Data: the README links a Google Drive folder with `zucchini_shave.hdf5` (merged output of
  `merge_hdf5.py` with `stage = shave`), `cvt_robomimic.py` and a readme. No raw recordings
  are released, so `create_hdf5.py` cannot run on real data.

## Steps

1. Read the README, all scripts and r3kit. The live scripts block on `input()`, pynput keys and
   devices. `tare_pyft.py` has an offline branch: if `--save_path` exists it reloads the logged
   T265 poses and F/T samples and solves the tare. `create_hdf5.py` and `merge_hdf5.py` are pure
   file processing. Without `--sample`, `visualize_merge.py` prints the attributes and index
   windows, then plays every demo back in an open3d window and quits at the end.
2. Listed the Drive folder with gdown. `zucchini_shave.hdf5` is 9.65 GB, more than the < 2 GB
   sample guideline, and Drive gives 3.4 MB/s here. Drive honours HTTP Range (206), so the file
   is opened with `fsspec` + `h5py` without a full download. Listing the metadata of 139 demos
   takes 50 s. Each demo is about 63 MB, almost all of it two contiguous point-cloud arrays of
   (T, 10000, 3) float32.
3. Dockerfile on `python:3.10-slim-bookworm`: numpy<2, open3d 0.18.0,
   opencv-python-headless 4.10, pyrealsense2 2.53.1.4623 (pinned by r3kit), and r3kit cloned
   over https at the submodule commit and installed with `--no-deps`.
   - The first build failed: `Building wheel for evdev ... error`. pynput 1.8.1 needs evdev,
     which has no wheel. Fixed by installing gcc/libc6-dev in a separate step and purging it
     afterwards.
   - `tqdm` and `configargparse` are used but missing from `requirements.txt`; added to the
     image.
4. `docker/fc_shim.py` runs any upstream script unmodified with `runpy`. It puts the repo on
   `sys.path` and replaces `open3d.visualization.draw_geometries` with a no-op, because
   `tare_pyft.py` ends in a blocking viewer. pynput's xorg backend needs an X display at
   import, so `run_demo.py` starts Xvfb. The `visualize_merge.py` playback then renders in
   Xvfb without errors.
5. `docker/synthetic.py` uses the physical F/T model f = f0 + Rᵀmg, t = t0 + c×(Rᵀmg):
   - Tare session: 400 random orientations (±0.6 rad around tool-down), 0.05 N noise.
   - 13 s recording: T265 resting at identity in the calibration window, then a peeling stroke
     with ±8° wobble. The gripper rigidly offset from the peeler.
   - Contact wrench of 6±2 N only in the annotated `shave` stage.
   - Encoder at 100 Hz starting at 350° and wrapping past 360°. The gripper opens 60° during
     `grasp`.
   - L515 160×120 depth/colour of the table plane in the calibrated camera pose, 30 Hz.
   - `annotation.json` with unrelated/grasp/shave/turn/unrelated stages.
6. First offline run (`-e DEMO_REAL=0`) took 19 s, 18/18 checks passed. Torque results:
   - `tare_pyft.py` returns c with the opposite sign (`c=[-0.002, 0.001, -0.0449]`, true
     `[0.002, -0.001, 0.045]`).
   - After `create_hdf5.py` the torque error is 0.041 Nm.
   - A sweep over orientations using r3kit's `PyATI.raw2tare` shows the residual grows with
     tilt from tool-down: 0.015 / 0.041 / 0.067 / 0.119 / 0.228 / 0.309 Nm at
     0 / 5 / 10 / 20 / 45 / 90°. The gravity torque itself is at most 0.155 Nm.
   - Cause: `LinearCTTarer` fits R·t = −(R c)×g + R t0, but `raw2tare` subtracts
     Rᵀ((Rᵀc)×g). These agree only for special rotations.
   - Torque is reported as information, not as a pass/fail check.
7. Full run with the released data: 23/23 checks in 9 min (51 s metadata, 325 s low-dim scan
   of all demos, 167 s copying 2 demos, then playback and conversion). Added `# nosec`
   annotations; pyflakes and bandit are clean. Rebuilt and ran the final image.
8. The first run of the rebuilt image failed in Part 2 with
   `ValueError: Cannot seek streaming HTTP file`. That time the Drive HEAD response had no
   Content-Length, so fsspec treated the file as a stream. Fixed by getting the size from a
   one-byte Range request (`Content-Range`, 5 retries) and passing `size=` to fsspec. The final
   run passed 23/23 checks in 9 min 7 s.

## Result

Final run (`docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/forcemimic__forcecapture:demo`):

```
[demo] tare estimate m=0.3505 (true 0.35), f0=[ 1.199 -0.799  2.993] (true [ 1.2 -0.8  3. ]), c=[-0.002   0.001  -0.0449] (true [ 0.002 -0.001  0.045]), t0=[ 0.0499 -0.03    0.02  ] (true [ 0.05 -0.03  0.02])
[demo] PASS tare mass / force bias: |dm|=0.48 g, |df0|=0.0073 N
[demo] PASS grasp_00 frame count: 60 frames (expected 60)
[demo] PASS shave_00 frame count: 120 frames (expected 120)
[demo] PASS turn_00 frame count: 45 frames (expected 45)
[demo] max errors vs ground truth: pyft xyz 0.201 mm / rot 0.049 deg, gripper xyz 0.208 mm / rot 0.059 deg, force 0.164 N, torque 0.0411 Nm, width 0.1667 mm
[demo] PASS gravity-compensated contact force (sensor frame): max |F - F_true| = 0.164 N over 225 frames
[demo] PASS point cloud clipped to object/tool workspace: 99.2% of points inside OBJECT_SPACE
[demo] PASS merged demo_01_shave_00: windows + delta filter: 36 kept frames, 26 samples, filter_ratio 0.300, violations 0
[demo] ===== Part 2: released zucchini_shave.hdf5 (Google Drive)
[demo] 139 demos, num_samples=38802, num_o/a/aa=1/20/10, thresholds xyz=0.003 m F=3.0 N (44 s)
[demo] scanned low-dim data of all demos in 309 s: 40192 frames, demo length 149-509 (median 274); |F| median 0.56 N, p95 13.66 N, max 19.50 N; gripper width median 15.4 mm
[demo] PASS released: o/a windows match merge_hdf5 rule (all demos): 139/139 demos identical
[demo] PASS released: delta filter property (all demos): 0 consecutive-frame violations
[demo] copied ['demo_03_shave_00', 'demo_03_shave_01'] -> zucchini_shave_first2.hdf5 (108 MB, 180 s)
[demo] PASS visualize_merge.py playback (open3d window in Xvfb) on released demos: exit 0
[demo] PASS authors' cvt_robomimic.py -> robomimic format: 2 demos, total 448 steps, pointcloud (262, 10000, 6), action_with_wrench (262, 13)
[demo] 23/23 checks passed; outputs in /tmp/forcecapture_demo_...
[demo] RESULT: PASS
```

The pose errors of 0.2 mm and the width error of 0.17 mm come from the nearest-later-sample
synchronisation (`np.searchsorted`) between 30 Hz L515 frames and 200/100 Hz streams. They are
not processing errors.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/ForceMimic__forcecapture.git
cd ForceMimic__forcecapture
docker build -t osrr/forcemimic__forcecapture:demo .
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/forcemimic__forcecapture:demo
# offline only (synthetic part, ~20 s):   add -e DEMO_REAL=0
# with a local copy of the released file: add -v <data>:/data -e DEMO_REAL_HDF5=/data/zucchini_shave.hdf5
# keep outputs:                           add -v <out>:/out -e DEMO_OUT=/out
```

The r3kit submodule does not need to be initialised. The Dockerfile clones it over https at
the pinned commit.

## Limitations / notes

- **Needs the device:** `collect_data.py` (2x T265, L515, F/T sensor over UDP, PDCD encoder over
  serial), the live branch of `tare_pyft.py`, `test_tare_pyft.py`, and annotation with
  `visualize_data.py` (interactive keys). No raw recordings are released. The T265 and L515
  are discontinued.
- `create_hdf5.py` was validated on synthetic data only, because the released data are already
  merged. The synthetic recording follows the file layouts of the r3kit `save_streaming`
  functions as read by `create_hdf5.py`.
- **Upstream bug (torque):** the payload tare for torque (`r3kit.algos.tare.linear.LinearCTTarer`)
  and the compensation in `PyATI.raw2tare` use incompatible models. c comes out with the
  opposite sign, and the compensated torque keeps a gravity residual that grows with tool tilt,
  up to about 2× the gravity torque. Forces are compensated correctly. The torque enters
  `action_with_wrench` in the robomimic conversion.
- `tare_pyft.json` stores `m` as a one-element list. `raw2tare` handles it through numpy
  broadcasting, so the pipeline works.
- `visualize_merge.py` without `--sample` plays all demos back in an open3d window. In the demo
  it runs in Xvfb and nothing is checked visually. The `--sample` and keyboard paths were not
  exercised.
- The training part of ForceMimic (HybridIL) is in a different repository. It was not run here,
  and training is out of scope.
- Docker runs with `--cpus=3`. Nothing is compiled except the evdev wheel. `MAKEFLAGS=-j3` is
  set in the image.

## Reviewer note (main session, 2026-12-15)
Partial confirmed. Recording itself needs the hardware (two T265s, an L515, an F/T sensor and an encoder) and was not run, and no raw recordings are released. The post-collection scripts ran unmodified: on a synthetic recording with known ground truth, and on all 139 demos of the authors' released zucchini_shave.hdf5. The paper's quantitative results are HybridIL success rates on a robot, and they are not part of this repository. The torque-compensation inconsistency is in the r3kit submodule (LinearCTTarer vs PyATI.raw2tare), shown with synthetic data. Re-checked against r3kit at the pinned commit 4ad621a (unchanged on r3kit HEAD): for the same c, the model fitted by `LinearCTTarer.add_data` and the one subtracted in `PyATI.raw2tare` differ already at R = I (opposite sign), so they disagree whatever the physical convention for c; a re-run of both functions on synthetic data gave the same residuals (0.015 / 0.041 / 0.067 / 0.119 / 0.228 / 0.309 Nm at 0 / 5 / 10 / 20 / 45 / 90°).
