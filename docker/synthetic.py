"""Synthetic ForceCapture recordings with known ground truth.

Files are written in the layouts produced by the r3kit device drivers / collect_data.py /
tare_pyft.py / visualize_data.py (annotation), using the rig calibration of configs/pose.py,
so that the unmodified post-collection scripts can process them:

* tare session (tare_pyft.py offline branch): t265_timestamp.npy, t265_xyz.npy,
  t265_quat.npy, t265_stage_timestamps.txt, t265_poses.npy, pyft_fts.npy
* recording (create_hdf5.py): stage_timestamp_ms.json, annotation.json,
  l515/{intrinsics.txt,depth_scale.txt,timestamps.npy,color/*.png,depth/*.png},
  t265{l,r}/pose/{timestamps,xyz,quat}.npy, pyft/{timestamps,ft}.npy + tare_pyft.json,
  angler/{timestamps,angle}.npy

Ground truth: payload mass/offsets of the F/T sensor (gravity + bias), the peeler (F/T
sensor) and gripper trajectories, the contact wrench in the sensor frame and the gripper
width. Raw F/T samples follow the physical model f = f0 + R^T m g, t = t0 + c x (R^T m g).
"""
import json
import os

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from configs.pose import (L515_2_BASE, L515_2_T265l, L515_2_T265r, T265l_2_GRIPPER,
                          T265r_2_BASE, T265r_2_PYFT, ANGLE_2_WIDTH)

G = 9.8
GT_TARE = {
    "m": 0.35,
    "f0": np.array([1.2, -0.8, 3.0]),
    "c": np.array([0.002, -0.001, 0.045]),
    "t0": np.array([0.05, -0.03, 0.02]),
}
TABLE_Z = 0.05           # table plane height in the base frame (inside OBJECT_SPACE)
STAGES = [(0.0, "unrelated"), (4000.0, "grasp"), (6000.0, "shave"),
          (10000.0, "turn"), (11500.0, "unrelated")]
T265_WINDOW = (1000.0, 2000.0)   # T265 resting at its calibration pose (identity)
L515_RANGE = (3000.0, 12000.0)
TIP = np.array([0.0, 0.0, 0.12])  # contact point in the F/T sensor frame


def _pose(rot, xyz):
    pose = np.eye(4)
    pose[:3, :3] = rot.as_matrix() if isinstance(rot, Rot) else rot
    pose[:3, 3] = xyz
    return pose


def raw_wrench(rot_f2b, contact_f, contact_t, rng=None, noise=0.0):
    """Raw F/T reading (sensor frame) for sensor orientation rot_f2b (3x3, sensor->base)."""
    g_s = rot_f2b.T @ np.array([0.0, 0.0, -G * GT_TARE["m"]])
    f = GT_TARE["f0"] + g_s + contact_f
    t = GT_TARE["t0"] + np.cross(GT_TARE["c"], g_s) + contact_t
    ft = np.concatenate([f, t])
    if rng is not None and noise > 0:
        ft = ft + rng.normal(0.0, noise, 6) * np.array([1, 1, 1, 0.02, 0.02, 0.02])
    return ft


def make_tare_session(path, rng, n=400):
    """Hand-held F/T sensor waved through n orientations, no contact."""
    os.makedirs(path, exist_ok=True)
    ts = np.arange(0.0, 3000.0, 5.0)
    xyz = np.zeros((len(ts), 3))
    quat = np.tile([0.0, 0.0, 0.0, 1.0], (len(ts), 1))
    poses, fts = [], []
    for _ in range(n):
        rot_f2b = (Rot.from_euler("x", 180, degrees=True)
                   * Rot.from_rotvec(rng.normal(0.0, 0.6, 3))).as_matrix()
        pyft_base = _pose(rot_f2b, [0.0, 0.3, 0.3])
        t265_raw = np.linalg.inv(T265r_2_BASE) @ pyft_base @ T265r_2_PYFT   # c2w, w = c0
        poses.append(t265_raw)
        fts.append(raw_wrench(rot_f2b, np.zeros(3), np.zeros(3), rng, noise=0.05))
    np.save(os.path.join(path, "t265_timestamp.npy"), ts)
    np.savetxt(os.path.join(path, "t265_stage_timestamps.txt"), np.array(T265_WINDOW))
    np.save(os.path.join(path, "t265_xyz.npy"), xyz)
    np.save(os.path.join(path, "t265_quat.npy"), quat)
    np.save(os.path.join(path, "t265_poses.npy"), np.array(poses))
    np.save(os.path.join(path, "pyft_fts.npy"), np.array(fts))


def stage_at(t):
    name = STAGES[0][1]
    for t0, s in STAGES:
        if t >= t0:
            name = s
    return name


def pyft_pose_base(t):
    """Peeler (F/T sensor) pose in the base frame: tool pointing down, stroke along x."""
    s = np.clip((t - 3000.0) / 9000.0, 0.0, 1.0)
    xyz = np.array([-0.10 + 0.15 * s, 0.26 + 0.02 * np.sin(0.002 * t), TABLE_Z + 0.06])
    rot = (Rot.from_euler("x", 180, degrees=True)
           * Rot.from_euler("xyz", [8 * np.sin(0.001 * t), 5 * np.cos(0.0013 * t),
                                    20 * s], degrees=True))
    return _pose(rot, xyz)


def gripper_pose_base(t):
    """Gripper holding the object: rigid offset from the peeler plus a slow wobble."""
    off = _pose(Rot.from_euler("z", 10 * np.sin(0.0007 * t), degrees=True),
                [0.0, 0.07, 0.01])
    return pyft_pose_base(t) @ off


def contact_wrench(t):
    if stage_at(t) != "shave":
        return np.zeros(3), np.zeros(3)
    ph = (t - 6000.0) / 4000.0
    f = np.array([2.0 * np.sin(2 * np.pi * ph), 0.5, 6.0 + 2.0 * np.sin(4 * np.pi * ph)])
    return f, np.cross(TIP, f)


def gripper_angle(t):
    """Encoder reading in degrees (relative opening; wraps at 360 like the device)."""
    if t < 4000.0:
        opening = 0.0
    elif t < 5000.0:
        opening = 60.0 * (t - 4000.0) / 1000.0
    else:
        opening = 60.0
    return opening


def make_recording(path, tare_json, rng, size=(160, 120), fps=30.0):
    os.makedirs(path, exist_ok=True)
    w, h = size
    intr = np.array([w / 2.0, h / 2.0, 0.9 * w, 0.9 * w])   # ppx, ppy, fx, fy
    depth_scale = 0.00025
    with open(os.path.join(path, "stage_timestamp_ms.json"), "w") as f:
        json.dump({"t265_pose_start_timestamp_ms": T265_WINDOW[0],
                   "t265_pose_end_timestamp_ms": T265_WINDOW[1],
                   "start_timestamp_ms": L515_RANGE[0] - 500.0}, f)
    with open(os.path.join(path, "annotation.json"), "w") as f:
        json.dump([{"timestamp_ms": t0, "t265r_xyz_t265rw_bias": [0.0, 0.0, 0.0],
                    "t265l_xyz_t265lw_bias": [0.0, 0.0, 0.0], "stage": s}
                   for t0, s in STAGES], f)

    # T265 poses at 200 Hz (slightly offset clock); identity during the resting window
    ts = np.arange(0.0, 13000.0, 5.0) + 1.3
    for name, fn, l2c, c2tool in (("t265r", pyft_pose_base, L515_2_T265r, T265r_2_PYFT),
                                  ("t265l", gripper_pose_base, L515_2_T265l, T265l_2_GRIPPER)):
        xyzs, quats = [], []
        for t in ts:
            if t < 2500.0:
                raw = np.eye(4)
            else:
                tool_l515 = np.linalg.inv(L515_2_BASE) @ fn(t)
                raw = l2c @ tool_l515 @ c2tool
            xyzs.append(raw[:3, 3])
            quats.append(Rot.from_matrix(raw[:3, :3]).as_quat())
        os.makedirs(os.path.join(path, name, "pose"), exist_ok=True)
        np.save(os.path.join(path, name, "pose", "timestamps.npy"), ts)
        np.save(os.path.join(path, name, "pose", "xyz.npy"), np.array(xyzs))
        np.save(os.path.join(path, name, "pose", "quat.npy"), np.array(quats))

    # F/T at 200 Hz
    fts = []
    for t in ts:
        cf, ct = contact_wrench(t)
        fts.append(raw_wrench(pyft_pose_base(t)[:3, :3], cf, ct, rng, noise=0.05))
    os.makedirs(os.path.join(path, "pyft"), exist_ok=True)
    np.save(os.path.join(path, "pyft", "timestamps.npy"), ts)
    np.save(os.path.join(path, "pyft", "ft.npy"), np.array(fts))
    with open(tare_json) as fi, open(os.path.join(path, "pyft", "tare_pyft.json"), "w") as fo:
        fo.write(fi.read())

    # angle encoder at 100 Hz, raw device angle wraps at 360 deg
    ta = np.arange(0.0, 13000.0, 10.0) + 2.7
    angle = np.array([(350.0 + gripper_angle(t)) % 360.0 for t in ta])
    os.makedirs(os.path.join(path, "angler"), exist_ok=True)
    np.save(os.path.join(path, "angler", "timestamps.npy"), ta)
    np.save(os.path.join(path, "angler", "angle.npy"), angle)

    # L515: table plane seen from the calibrated camera pose, zucchini-coloured stripe
    l515 = os.path.join(path, "l515")
    os.makedirs(os.path.join(l515, "color"), exist_ok=True)
    os.makedirs(os.path.join(l515, "depth"), exist_ok=True)
    np.savetxt(os.path.join(l515, "intrinsics.txt"), intr)
    np.savetxt(os.path.join(l515, "depth_scale.txt"), np.array([depth_scale]))
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack([(u - intr[0]) / intr[2], (v - intr[1]) / intr[3], np.ones_like(u, float)], -1)
    rz = rays @ L515_2_BASE[2, :3]
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (TABLE_Z - L515_2_BASE[2, 3]) / rz
    z[~np.isfinite(z) | (z <= 0) | (z > 3.0)] = 0.0
    pts_b = (rays * z[..., None]) @ L515_2_BASE[:3, :3].T + L515_2_BASE[:3, 3]
    color = np.zeros((h, w, 3), np.uint8)
    color[...] = (60, 90, 140)                                    # BGR wood
    color[np.abs(pts_b[..., 1] - 0.26) < 0.025] = (40, 140, 40)   # BGR green
    depth = np.round(z / depth_scale).astype(np.uint16)
    l515_ts = np.arange(L515_RANGE[0], L515_RANGE[1], 1000.0 / fps)
    for i in range(len(l515_ts)):
        cv2.imwrite(os.path.join(l515, "color", f"{str(i).zfill(16)}.png"), color)
        cv2.imwrite(os.path.join(l515, "depth", f"{str(i).zfill(16)}.png"), depth)
    np.save(os.path.join(l515, "timestamps.npy"), l515_ts)
    return {"l515_timestamps": l515_ts, "intrinsics": intr, "angle_2_width": ANGLE_2_WIDTH}
