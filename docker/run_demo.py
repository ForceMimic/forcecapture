"""Headless ForceCapture demo (ForceMimic, ICRA 2025): post-collection pipeline on CPU.

Part 1 (offline, synthetic recording with ground truth, see docker/synthetic.py):
  tare_pyft.py (offline branch) -> tare_pyft.json, compared with the true payload/bias;
  create_hdf5.py -> per-stage HDF5 (grasp/shave/turn), poses/wrench/width/point cloud
  compared with the ground truth; merge_hdf5.py -> merged file, obs/action windows and delta
  filter re-checked independently; visualize_merge.py (default playback path, open3d window in Xvfb) on the merged file.
Part 2 (released data, DEMO_REAL=1): the authors' zucchini_shave.hdf5 (9.65 GB) is read with
  HTTP range requests (or from DEMO_REAL_HDF5): all demos' low-dimensional data are checked
  (window/filter consistency, force statistics) and DEMO_REAL_DEMOS demos are copied to a small
  local file on which visualize_merge.py and the authors' cvt_robomimic.py are run.

Prints "[demo] RESULT: PASS|FAIL" and exits 0|1.
"""
import hashlib
import json
import os
import shutil
import subprocess  # nosec B404 - runs the repository scripts and Xvfb
import sys
import tempfile
import time

import h5py
import numpy as np
from scipy.spatial.transform import Rotation as Rot

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "docker"))

import synthetic as syn  # noqa: E402
from configs.pose import L515_2_BASE, OBJECT_SPACE, ANGLE_2_WIDTH  # noqa: E402

DRIVE = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
ZUCCHINI_ID = "1ySl5_4NcM3CdTwUkEZ2o6nnFiy6zs3_S"
CVT_ID = "1hQxqCkJYcDr4ZAzU5SpJx-cZ-4P689p1"
CVT_SHA256 = "ceec221e16c07c647c6db03c40d2439810616332413514f05cc9c4f6ba89fce0"

checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok)))
    print(f"[demo] {'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)
    return ok


def run(script, *args, timeout=1800):
    cmd = [sys.executable, os.path.join(REPO, "docker", "fc_shim.py"), script, *map(str, args)]
    print("[demo] $", " ".join(os.path.relpath(c, REPO) if c.startswith(REPO) else c
                                for c in cmd[1:]), flush=True)
    res = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True,  # nosec B603
                         timeout=timeout)
    lines = [ln for ln in (res.stdout + res.stderr).splitlines()
             if "it/s" not in ln and "s/it" not in ln and ln.strip()]
    for ln in lines[-25:]:
        print("    " + ln[:300])
    return res.returncode, res.stdout


def rot_err_deg(q1, q2):
    return np.degrees((Rot.from_quat(q1).inv() * Rot.from_quat(q2)).magnitude())


def window_indices(n, num_o, num_a, num_aa):
    """Independent re-implementation of the obs/action index windows (pad_o/pad_a/pad_aa)."""
    o_all, a_all = [], []
    for i in range(n - 1):
        o = list(range(max(0, i - num_o + 1), i + 1))
        o = [0] * (num_o - len(o)) + o
        a = list(range(i + 1, min(n, i + 1 + num_a)))
        if num_a - len(a) > num_a - num_aa:
            continue
        a = a + [n - 1] * (num_a - len(a))
        o_all.append(o)
        a_all.append(a)
    return np.array(o_all), np.array(a_all)


def filter_violations(attrs, g_xyz, p_xyz, p_f):
    """Every kept frame must exceed a non-zero delta threshold w.r.t. the previous one."""
    thr_g, thr_p, thr_f = (float(attrs["gripper_xyz_threshold"]),
                           float(attrs["pyft_xyz_threshold"]), float(attrs["pyft_f_threshold"]))
    dg = np.linalg.norm(np.diff(g_xyz, axis=0), axis=1)
    dp = np.linalg.norm(np.diff(p_xyz, axis=0), axis=1)
    df = np.linalg.norm(np.diff(p_f, axis=0), axis=1)
    ok = np.zeros(len(dg), bool)
    for d, thr in ((dg, thr_g), (dp, thr_p), (df, thr_f)):
        if thr != 0:
            ok |= d > thr
    return int((~ok).sum())


def check_merged_demo(attrs_root, g):
    n = g["pyft_xyzs_l515"].shape[0]
    o_ref, a_ref = window_indices(n, int(attrs_root["num_o"]), int(attrs_root["num_a"]),
                                  int(attrs_root["num_aa"]))
    same = (np.array_equal(g["o"][:], o_ref) and np.array_equal(g["a"][:], a_ref)
            and int(g.attrs["num_samples"]) == len(o_ref))
    viol = filter_violations(attrs_root, g["gripper_xyzs_l515"][:], g["pyft_xyzs_l515"][:],
                             g["pyft_fs"][:])
    return n, same, viol


# --------------------------------------------------------------------------- part 1
def check_stage_files(post, ts):
    errs = {k: [] for k in ("pyft_xyz", "pyft_rot", "grip_xyz", "grip_rot", "f", "t", "w")}
    in_obj, n_pts = 0, 0
    for stage in ("grasp", "shave", "turn"):
        st_ts = [t for t in ts if syn.stage_at(t) == stage]
        path = os.path.join(post, "01", f"{stage}_00.hdf5")
        if not check(f"stage file {stage}_00.hdf5", os.path.exists(path)):
            return None
        with h5py.File(path, "r") as h:
            o = h["data/o"]
            n = int(h["data"].attrs["num_samples"])
            check(f"{stage}_00 frame count", n == len(st_ts), f"{n} frames (expected {len(st_ts)})")
            for i, t in enumerate(st_ts[:n]):
                p_l = np.linalg.inv(L515_2_BASE) @ syn.pyft_pose_base(t)
                g_l = np.linalg.inv(L515_2_BASE) @ syn.gripper_pose_base(t)
                errs["pyft_xyz"].append(np.linalg.norm(o["pyft_xyzs_l515"][i] - p_l[:3, 3]))
                errs["pyft_rot"].append(rot_err_deg(o["pyft_quats_l515"][i],
                                                    Rot.from_matrix(p_l[:3, :3]).as_quat()))
                errs["grip_xyz"].append(np.linalg.norm(o["gripper_xyzs_l515"][i] - g_l[:3, 3]))
                errs["grip_rot"].append(rot_err_deg(o["gripper_quats_l515"][i],
                                                    Rot.from_matrix(g_l[:3, :3]).as_quat()))
                cf, ct = syn.contact_wrench(t)
                errs["f"].append(np.linalg.norm(o["pyft_fs_pyft"][i] - cf))
                errs["t"].append(np.linalg.norm(o["pyft_ts_pyft"][i] - ct))
                errs["w"].append(abs(o["angler_widths"][i] - syn.gripper_angle(t) * ANGLE_2_WIDTH))
            pc = o["l515_pc_xyzs_l515"][:]
            pc_b = pc.reshape(-1, 3) @ L515_2_BASE[:3, :3].T + L515_2_BASE[:3, 3]
            inside = np.ones(len(pc_b), bool)
            for k in range(3):
                inside &= (pc_b[:, k] > OBJECT_SPACE[k][0]) & (pc_b[:, k] < OBJECT_SPACE[k][1])
            in_obj += int(inside.sum())
            n_pts += len(pc_b)
            print(f"[demo] {stage}_00: pc {pc.shape}, |F| mean "
                  f"{np.linalg.norm(o['pyft_fs_pyft'][:], axis=1).mean():.2f} N, width max "
                  f"{o['angler_widths'][:].max() * 1000:.1f} mm")
    return {k: float(np.max(v)) for k, v in errs.items()}, len(errs["f"]), in_obj, n_pts


def part_synthetic(out):
    print("[demo] ===== Part 1: synthetic recording through the post-collection pipeline")
    rng = np.random.default_rng(0)
    tare_dir = os.path.join(out, "pre_data", "tare")
    syn.make_tare_session(tare_dir, rng)
    rc, _ = run("tare_pyft.py", "--save_path", tare_dir)
    if not check("tare_pyft.py offline branch", rc == 0, f"exit {rc}"):
        return
    with open(os.path.join(tare_dir, "tare_pyft.json")) as f:
        tare = json.load(f)
    gt = syn.GT_TARE
    m_est = float(np.ravel(tare["m"])[0])
    m_err = abs(m_est - gt["m"])
    f0_err = np.linalg.norm(np.ravel(tare["f0"]) - gt["f0"])
    c_err = np.linalg.norm(np.ravel(tare["c"]) - gt["c"])
    t0_err = np.linalg.norm(np.ravel(tare["t0"]) - gt["t0"])
    print(f"[demo] tare estimate m={m_est:.4f} (true {gt['m']}), "
          f"f0={np.round(np.ravel(tare['f0']), 3)} (true {gt['f0']}), "
          f"c={np.round(np.ravel(tare['c']), 4)} (true {gt['c']}), "
          f"t0={np.round(np.ravel(tare['t0']), 4)} (true {gt['t0']})")
    check("tare mass / force bias", m_err < 0.01 and f0_err < 0.05,
          f"|dm|={m_err * 1000:.2f} g, |df0|={f0_err:.4f} N")
    print(f"[demo] info: tare torque terms |dc|={c_err * 1000:.2f} mm, |dt0|={t0_err:.4f} Nm")

    rec = os.path.join(out, "peel_data", "01")
    meta = syn.make_recording(rec, os.path.join(tare_dir, "tare_pyft.json"), rng)
    post = os.path.join(out, "post_peel_data")
    rc, _ = run("create_hdf5.py", "--data_path", rec, "--save_path", os.path.join(post, "01"),
                "--clip_object", "--clip_gripper", "--clip_pyft", "--clip_base",
                "--render_gripper_num", 0, "--render_pyft_num", 0,
                "--voxel_size", 0.001, "--pc_num", 2000)
    if not check("create_hdf5.py", rc == 0, f"exit {rc}"):
        return
    res = check_stage_files(post, meta["l515_timestamps"])
    if res is None:
        return
    mx, n_frames, in_obj, n_pts = res
    print("[demo] max errors vs ground truth: "
          f"pyft xyz {mx['pyft_xyz'] * 1000:.3f} mm / rot {mx['pyft_rot']:.3f} deg, "
          f"gripper xyz {mx['grip_xyz'] * 1000:.3f} mm / rot {mx['grip_rot']:.3f} deg, "
          f"force {mx['f']:.3f} N, torque {mx['t']:.4f} Nm, width {mx['w'] * 1000:.4f} mm")
    check("tool/gripper poses in L515 frame", mx["pyft_xyz"] < 1e-3 and mx["grip_xyz"] < 1e-3
          and mx["pyft_rot"] < 0.5 and mx["grip_rot"] < 0.5,
          f"<= {max(mx['pyft_xyz'], mx['grip_xyz']) * 1000:.3f} mm, "
          f"{max(mx['pyft_rot'], mx['grip_rot']):.3f} deg")
    check("gravity-compensated contact force (sensor frame)", mx["f"] < 0.3,
          f"max |F - F_true| = {mx['f']:.3f} N over {n_frames} frames")
    check("gripper width from wrapped encoder angle", mx["w"] < 2e-4,
          f"max {mx['w'] * 1000:.4f} mm")
    check("point cloud clipped to object/tool workspace", n_pts > 0 and in_obj / n_pts > 0.9,
          f"{in_obj / max(n_pts, 1) * 100:.1f}% of points inside OBJECT_SPACE")
    print(f"[demo] info: torque after tare, max |T - T_true| = {mx['t']:.4f} Nm")

    merged = os.path.join(out, "post_peel_data", "v1.0.all.hdf5")
    rc, _ = run("merge_hdf5.py", "--data_path", post, "--save_path", merged, "--stage", "all",
                "--num_o", 1, "--num_a", 20, "--num_aa", 10, "--pad_o", "--pad_a", "--pad_aa",
                "--gripper_xyz_threshold", 0.003, "--gripper_quat_threshold", 0,
                "--pyft_xyz_threshold", 0.003, "--pyft_quat_threshold", 0,
                "--pyft_f_threshold", 3, "--pyft_t_threshold", 0)
    if not check("merge_hdf5.py", rc == 0 and os.path.exists(merged), f"exit {rc}"):
        return
    with h5py.File(merged, "r") as h:
        d = h["data"]
        for k in sorted(d.keys()):
            n, same, viol = check_merged_demo(d.attrs, d[k])
            check(f"merged {k}: windows + delta filter", same and viol == 0,
                  f"{n} kept frames, {d[k].attrs['num_samples']} samples, "
                  f"filter_ratio {d[k].attrs['filter_ratio']:.3f}, violations {viol}")
    rc, _ = run("visualize_merge.py", "--hdf5_path", merged)
    check("visualize_merge.py playback (open3d window in Xvfb) on synthetic merge", rc == 0, f"exit {rc}")


# --------------------------------------------------------------------------- part 2
def fetch_cvt(out):
    import requests
    dst = os.path.join(out, "drive", "cvt_robomimic.py")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    data = requests.get(DRIVE.format(CVT_ID), timeout=120).content
    if hashlib.sha256(data).hexdigest() != CVT_SHA256:
        print("[demo] cvt_robomimic.py checksum mismatch, not running it")
        return None
    with open(dst, "wb") as f:
        f.write(data)
    return dst


def open_released(cache_type):
    local = os.environ.get("DEMO_REAL_HDF5")
    if local:
        return h5py.File(local, "r"), None
    import fsspec
    url = DRIVE.format(ZUCCHINI_ID)
    fobj = fsspec.filesystem("http").open(url, block_size=256 * 1024, cache_type=cache_type,
                                          size=remote_size(url))
    return h5py.File(fobj, "r"), fobj


def remote_size(url, tries=5):
    """File size from a one-byte range request (HEAD sometimes lacks Content-Length)."""
    import requests
    for i in range(tries):
        r = requests.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
        total = r.headers.get("Content-Range", "").rpartition("/")[2]
        if r.status_code == 206 and total.isdigit():
            return int(total)
        time.sleep(5 * (i + 1))
    raise OSError(f"no range support / size for {url} (HTTP {r.status_code})")


def scan_released():
    t0 = time.time()
    src, fobj = open_released("blockcache")
    try:
        d = src["data"]
        attrs = dict(d.attrs)
        names = sorted(d.keys())
        print(f"[demo] {len(names)} demos, num_samples={attrs['num_samples']}, num_o/a/aa="
              f"{attrs['num_o']}/{attrs['num_a']}/{attrs['num_aa']}, thresholds xyz="
              f"{attrs['pyft_xyz_threshold']} m F={attrs['pyft_f_threshold']} N "
              f"({time.time() - t0:.0f} s)", flush=True)
        tot_samples, bad_win, bad_filter, fmags, widths, lens = 0, 0, 0, [], [], []
        for k in names:
            n, same, viol = check_merged_demo(attrs, d[k])
            tot_samples += int(d[k].attrs["num_samples"])
            bad_win += int(not same)
            bad_filter += viol
            fmags.append(np.linalg.norm(d[k]["pyft_fs"][:], axis=1))
            widths.append(d[k]["angler_widths"][:])
            lens.append(n)
    finally:
        src.close()
        if fobj is not None:
            fobj.close()
    f_all = np.concatenate(fmags)
    print(f"[demo] scanned low-dim data of all demos in {time.time() - t0:.0f} s: "
          f"{sum(lens)} frames, demo length {min(lens)}-{max(lens)} (median "
          f"{int(np.median(lens))}); |F| median {np.median(f_all):.2f} N, p95 "
          f"{np.percentile(f_all, 95):.2f} N, max {f_all.max():.2f} N; gripper width "
          f"median {np.median(np.concatenate(widths)) * 1000:.1f} mm")
    check("released: sum of per-demo samples == data.num_samples",
          tot_samples == int(attrs["num_samples"]), f"{tot_samples} vs {attrs['num_samples']}")
    check("released: o/a windows match merge_hdf5 rule (all demos)", bad_win == 0,
          f"{len(names) - bad_win}/{len(names)} demos identical")
    check("released: delta filter property (all demos)", bad_filter == 0,
          f"{bad_filter} consecutive-frame violations")
    return attrs, names


def copy_released(subset, attrs, names):
    t0 = time.time()
    src, fobj = open_released("readahead")
    try:
        with h5py.File(subset, "w") as dst:
            data = dst.create_group("data")
            for k, v in attrs.items():
                data.attrs[k] = v
            n_sub = 0
            for k in names:
                g_src, g_dst = src["data"][k], data.create_group(k)
                for a, v in g_src.attrs.items():
                    g_dst.attrs[a] = v
                for ds in g_src:
                    g_dst.create_dataset(ds, data=g_src[ds][()])
                n_sub += int(g_src.attrs["num_samples"])
            data.attrs["num_samples"] = n_sub
    finally:
        src.close()
        if fobj is not None:
            fobj.close()
    print(f"[demo] copied {names} -> {os.path.basename(subset)} "
          f"({os.path.getsize(subset) / 1e6:.0f} MB, {time.time() - t0:.0f} s)", flush=True)


def part_released(out, cvt):
    print("[demo] ===== Part 2: released zucchini_shave.hdf5 (Google Drive)")
    n_copy = int(os.environ.get("DEMO_REAL_DEMOS", "2"))
    attrs, names = scan_released()
    subset = os.path.join(out, "released", f"zucchini_shave_first{n_copy}.hdf5")
    os.makedirs(os.path.dirname(subset), exist_ok=True)
    copy_released(subset, attrs, names[:n_copy])
    rc, _ = run("visualize_merge.py", "--hdf5_path", subset)
    check("visualize_merge.py playback (open3d window in Xvfb) on released demos", rc == 0, f"exit {rc}")
    if cvt:
        robo = os.path.join(out, "released", "robomimic.hdf5")
        rc, _ = run(cvt, "--hdf5_path", subset, "--save_path", robo)
        ok = rc == 0 and os.path.exists(robo)
        detail = f"exit {rc}"
        if ok:
            with h5py.File(robo, "r") as h:
                demo = h["data/demo_0"]
                pc = demo["obs/pointcloud"].shape
                act = demo["action_with_wrench"].shape
                ok = pc[-1] == 6 and act[-1] == 13 and len(h["data"]) == n_copy
                detail = (f"{len(h['data'])} demos, total {h['data'].attrs['total']} steps, "
                          f"pointcloud {pc}, action_with_wrench {act}")
        check("authors' cvt_robomimic.py -> robomimic format", ok, detail)


def main():
    out = os.environ.get("DEMO_OUT") or tempfile.mkdtemp(prefix="forcecapture_demo_")
    os.makedirs(out, exist_ok=True)
    xvfb = None
    xvfb_bin = shutil.which("Xvfb")
    if not os.environ.get("DISPLAY") and xvfb_bin:
        xvfb = subprocess.Popen([xvfb_bin, ":77", "-nolisten", "tcp", "-screen", "0", "640x480x24"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # nosec B603
        os.environ["DISPLAY"] = ":77"
        time.sleep(1.0)
    try:
        part_synthetic(out)
        if os.environ.get("DEMO_REAL", "1") == "1":
            cvt = None
            try:
                cvt = fetch_cvt(out)
            except OSError as exc:
                print(f"[demo] could not download cvt_robomimic.py: {exc}")
            try:
                part_released(out, cvt)
            except (OSError, ValueError) as exc:
                check("released data reachable", False, str(exc))
    finally:
        if xvfb is not None:
            xvfb.terminate()
            xvfb.wait()
    n_ok = sum(ok for _, ok in checks)
    print(f"[demo] {n_ok}/{len(checks)} checks passed; outputs in {out}")
    passed = bool(checks) and n_ok == len(checks)
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
