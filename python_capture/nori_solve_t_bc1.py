#!/usr/bin/env python3
"""
Empirically solve for IMU.T_b_c1's rotation (R_b_c1: maps a vector expressed
in cam1's frame into the body/IMU frame) directly from real motion data,
instead of trusting a hand-derived guess from "wave the camera around each
axis and eyeball the sign" (which is what nori_make_orbslam3_config.py's
R_BC1 currently is -- explicitly flagged there as unverified).

Method: record a clip of the camera looking at the ChArUco board while being
rotated by hand (any motion is fine -- doesn't need to isolate single axes,
more/varied rotation gives a better-conditioned fit). Then:
  1. For every cam1 (left) frame, detect the board and solve for the
     camera's orientation relative to the board (a fisheye PnP: undistort
     the detected corners to normalized pinhole coords, then solvePnP).
  2. Differentiate consecutive orientations to get the camera's own angular
     velocity omega_cam(t), expressed in the camera's own body frame (this
     is the same convention a gyro measures in).
  3. Take the mean IMU gyro reading over the same time interval, omega_imu(t).
  4. Every (omega_cam_i, omega_imu_i) pair is one vector correspondence.
     Across many frames spanning varied rotation directions, solve the
     orthogonal Procrustes / Wahba problem for the single best-fit rotation
     R such that omega_imu ~= R @ omega_cam for all i. That R *is* R_b_c1.

This sidesteps needing the user to physically execute an "unambiguous"
rotation and describe it in words -- the ground truth comes from the board,
not from human execution accuracy.

Usage:
    # 1. record: point the camera at the ChArUco board and rotate it by hand
    #    for ~15-20s, varied directions, moderate speed (not too fast --
    #    motion blur breaks corner detection; not too slow -- need signal
    #    above gyro noise floor).
    python3 nori_capture.py --out t_bc1_raw --seconds 20
    python3 nori_make_euroc_dataset.py --raw-dir t_bc1_raw --out t_bc1_euroc

    # 2. solve
    python3 nori_solve_t_bc1.py --dataset t_bc1_euroc --calib stereo_calib_fisheye.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os

import cv2
import numpy as np

MIN_CORNERS = 8            # minimum ChArUco corners to trust a frame's pose
MAX_REL_ANGLE_RAD = 0.6    # skip frame pairs with implausibly large rotation (mismatch/dropped frame)
MIN_REL_ANGLE_RAD = 0.01   # skip near-zero rotation (dominated by pose-estimation noise)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, help="EuRoC dataset dir (from nori_make_euroc_dataset.py)")
    p.add_argument("--calib", default="stereo_calib_fisheye.json")
    p.add_argument("--squares-x", type=int, default=8)
    p.add_argument("--squares-y", type=int, default=5)
    p.add_argument("--square-size", type=float, default=0.020)
    p.add_argument("--marker-size", type=float, default=0.015)
    p.add_argument("--dict", default="DICT_5X5_50")
    return p.parse_args()


def load_imu(path):
    ts, gyro = [], []
    with open(path) as f:
        r = csv.reader(f)
        next(r)  # header
        for row in r:
            t_ns = int(row[0])
            gyro.append((float(row[1]), float(row[2]), float(row[3])))
            ts.append(t_ns)
    return np.array(ts, dtype=np.int64), np.array(gyro, dtype=np.float64)


def mean_gyro_over(ts_ns, gyro, t0_ns, t1_ns):
    mask = (ts_ns >= t0_ns) & (ts_ns <= t1_ns)
    if not np.any(mask):
        return None
    return gyro[mask].mean(axis=0)


def solve_rotation(W_cam, W_imu):
    """Best-fit R minimizing sum ||w_imu_i - R @ w_cam_i||^2 (Wahba/orthogonal Procrustes)."""
    M = W_imu.T @ W_cam  # 3x3
    U, S, Vt = np.linalg.svd(M)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1.0, 1.0, d])
    R = U @ D @ Vt
    return R


def main():
    args = parse_args()

    with open(args.calib) as f:
        calib = json.load(f)
    c1 = calib["cam1"]
    K = np.array([[c1["fx"], 0, c1["cx"]], [0, c1["fy"], c1["cy"]], [0, 0, 1]], dtype=np.float64)
    D = np.array([c1["k1"], c1["k2"], c1["k3"], c1["k4"]], dtype=np.float64).reshape(4, 1)

    aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dict))
    board = cv2.aruco.CharucoBoard((args.squares_x, args.squares_y), args.square_size, args.marker_size, aruco_dict)
    detector = cv2.aruco.CharucoDetector(board, cv2.aruco.CharucoParameters())

    cam0_dir = os.path.join(args.dataset, "mav0", "cam0", "data")
    times_path = os.path.join(args.dataset, "times.txt")
    imu_path = os.path.join(args.dataset, "mav0", "imu0", "data.csv")

    with open(times_path) as f:
        frame_ts = [int(l.strip()) for l in f if l.strip()]

    imu_ts, imu_gyro = load_imu(imu_path)

    print(f"[solve] {len(frame_ts)} frames, {len(imu_ts)} imu samples")
    print("[solve] detecting ChArUco board pose in every frame (this takes a bit)...")

    poses = {}  # t_ns -> R_wc (3x3), camera orientation in board/world frame
    for i, t_ns in enumerate(frame_ts):
        path = os.path.join(cam0_dir, f"{t_ns}.jpg")
        if not os.path.exists(path):
            continue
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        corners, ids, _, _ = detector.detectBoard(img)
        if ids is None or len(ids) < MIN_CORNERS:
            continue
        obj, imgpts = board.matchImagePoints(corners, ids)
        if obj is None or len(obj) < MIN_CORNERS:
            continue
        und = cv2.fisheye.undistortPoints(imgpts.reshape(-1, 1, 2).astype(np.float64), K, D)
        ok, rvec, tvec = cv2.solvePnP(obj.astype(np.float64), und, np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        R_cw, _ = cv2.Rodrigues(rvec)  # board(world) -> camera
        R_wc = R_cw.T                  # camera -> board(world): camera's own orientation
        poses[t_ns] = R_wc
        if (i + 1) % 50 == 0:
            print(f"[solve]   {i+1}/{len(frame_ts)} frames, {len(poses)} usable so far")

    print(f"[solve] {len(poses)}/{len(frame_ts)} frames gave a usable board pose")
    if len(poses) < 20:
        raise SystemExit("[solve] too few usable poses -- board wasn't visible/detected enough. "
                          "Redo the recording keeping the board in frame and well lit.")

    valid_ts = sorted(poses.keys())

    W_cam, W_imu = [], []
    for a, b in zip(valid_ts[:-1], valid_ts[1:]):
        dt = (b - a) / 1e9
        if dt <= 0 or dt > 0.2:  # skip big gaps (board briefly lost)
            continue
        R_rel = poses[a].T @ poses[b]
        rvec_rel, _ = cv2.Rodrigues(R_rel)
        angle = np.linalg.norm(rvec_rel)
        if angle < MIN_REL_ANGLE_RAD or angle > MAX_REL_ANGLE_RAD:
            continue
        omega_cam = (rvec_rel.flatten()) / dt

        g = mean_gyro_over(imu_ts, imu_gyro, a, b)
        if g is None:
            continue
        omega_imu = g

        W_cam.append(omega_cam)
        W_imu.append(omega_imu)

    W_cam = np.array(W_cam)
    W_imu = np.array(W_imu)
    print(f"[solve] {len(W_cam)} usable (omega_cam, omega_imu) correspondence pairs")
    if len(W_cam) < 15:
        raise SystemExit("[solve] too few valid motion samples after filtering -- record more/faster motion "
                          "(but not so fast the board detection breaks up).")

    R_bc1 = solve_rotation(W_cam, W_imu)

    # residual quality
    pred = (R_bc1 @ W_cam.T).T
    resid = np.linalg.norm(pred - W_imu, axis=1)
    cam_mag = np.linalg.norm(W_cam, axis=1)
    print(f"[solve] fit residual: mean {resid.mean():.4f} rad/s, median {np.median(resid):.4f} rad/s "
          f"(typical |omega_cam| was {cam_mag.mean():.3f} rad/s -- residual should be well below this)")

    rvec_fit, _ = cv2.Rodrigues(R_bc1)
    angle_deg = np.degrees(np.linalg.norm(rvec_fit))
    axis = rvec_fit.flatten() / (np.linalg.norm(rvec_fit) + 1e-12)
    print("\n[solve] fitted R_b_c1 (rotation only):")
    for row in R_bc1:
        print("   [" + ", ".join(f"{v:+.4f}" for v in row) + "]")
    print(f"[solve] equivalent axis-angle: {angle_deg:.2f} deg about axis ({axis[0]:+.3f}, {axis[1]:+.3f}, {axis[2]:+.3f})")

    R_current = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
    R_diff = R_current.T @ R_bc1
    rvec_diff, _ = cv2.Rodrigues(R_diff)
    diff_deg = np.degrees(np.linalg.norm(rvec_diff))
    print(f"\n[solve] current hardcoded R_BC1 (in nori_make_orbslam3_config.py) differs from fitted result "
          f"by {diff_deg:.2f} deg")
    if diff_deg < 5:
        print("[solve] -> essentially confirms the current guess. No change needed.")
    else:
        print("[solve] -> meaningfully different. Recommend replacing R_BC1 with the fitted matrix above.")


if __name__ == "__main__":
    main()
