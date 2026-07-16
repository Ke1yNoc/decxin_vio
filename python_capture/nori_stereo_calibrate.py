#!/usr/bin/env python3
"""
Interactive stereo ChArUco calibration for the Nori/DECXIN camera.

Confirmed physical layout (see conversation -- this was empirically
determined by covering each lens, not assumed):
  - encoding strip = frame columns [0:160)
  - true LEFT eye  = frame columns [2080:4000)  -> cam1 (ORB_SLAM3's reference/imLeft)
  - true RIGHT eye = frame columns [160:2080)   -> cam2 (imRight)

Board: ChArUco, 8x5 squares, 20mm squares (confirmed), ArUco dictionary
DICT_5X5_50 (confirmed via nori_charuco_sniff.py), marker size defaults to
15mm (75% of square) -- override with --marker-size if that's wrong, it
only affects the board's internal geometry consistency, not detection.

Camera model: fisheye/equidistant (cv2.fisheye.*), not plain pinhole. The
module spec sheet says this lens is 132 degrees diagonal FOV -- a 2-term
radial pinhole model (what cv2.calibrateCamera fits) is known to diverge
badly that wide; we found this out the hard way when a first pinhole
calibration produced a huge black undefined region after ORB-SLAM3's
rectification (RMS reprojection error looked fine at ~0.2-0.3px because it
was only evaluated where the calibration board actually was, not out at the
edges where the extrapolation falls apart). ORB-SLAM3 calls this camera
type "KannalaBrandt8" and its own calibration tutorial recommends it
specifically for wide-angle/fisheye lenses.

Usage:
    python3 nori_stereo_calibrate.py --out stereo_calib_fisheye.json
Move the board around in front of the camera: different distances, angles,
and positions so it covers all corners of the frame at some point, not just
the center. Keep it flat (don't bend it) and well lit.

Controls (in the preview window):
    c        capture a sample (only works when both eyes see enough of the board)
    u        undo the last captured sample
    q / Esc  stop capturing and run calibration on what you've got

Output: a JSON file with per-camera intrinsics/distortion and the stereo
T_c1_c2 (cam1->cam2) transform, plus a ready-to-paste ORB-SLAM3
Stereo-Inertial YAML snippet printed to stdout.
"""

from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

LEFT_COLS = (2080, 4000)   # true left eye  = cam1 = ORB_SLAM3 reference camera
RIGHT_COLS = (160, 2080)   # true right eye = cam2
MIN_COMMON_CORNERS = 6     # minimum shared ChArUco corners between both eyes to allow a capture


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="/dev/video0")
    p.add_argument("--width", type=int, default=4000)
    p.add_argument("--height", type=int, default=1200)
    p.add_argument("--fourcc", default="YUYV")
    p.add_argument("--squares-x", type=int, default=8)
    p.add_argument("--squares-y", type=int, default=5)
    p.add_argument("--square-size", type=float, default=0.020, help="meters (confirmed 20mm)")
    p.add_argument("--marker-size", type=float, default=0.015, help="meters, ArUco marker edge length")
    p.add_argument("--dict", default="DICT_5X5_50", help="ArUco dictionary name (confirmed DICT_5X5_50)")
    p.add_argument("--display-width", type=int, default=960, help="per-eye preview width")
    p.add_argument("--out", default="stereo_calib_fisheye.json")
    p.add_argument("--min-samples", type=int, default=25, help="warn if you quit with fewer than this many samples")
    return p.parse_args()


def open_capture(args) -> cv2.VideoCapture:
    device = args.device
    try:
        device = int(device)
    except ValueError:
        pass
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise SystemExit(f"failed to open {args.device!r}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    return cap


def detect(detector, gray):
    corners, ids, marker_corners, marker_ids = detector.detectBoard(gray)
    return corners, ids


def draw_overlay(bgr, corners, ids, resize_w):
    disp = bgr.copy()
    if ids is not None and len(ids) > 0:
        cv2.aruco.drawDetectedCornersCharuco(disp, corners, ids, (0, 255, 0))
    h, w = disp.shape[:2]
    disp = cv2.resize(disp, (resize_w, int(h * resize_w / w)))
    return disp


def main():
    args = parse_args()

    aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dict))
    board = cv2.aruco.CharucoBoard((args.squares_x, args.squares_y), args.square_size, args.marker_size, aruco_dict)
    charuco_params = cv2.aruco.CharucoParameters()
    detector = cv2.aruco.CharucoDetector(board, charuco_params)

    cap = open_capture(args)

    cv2.namedWindow("Calibration", cv2.WINDOW_NORMAL)

    # per-sample storage
    all_objpoints_L, all_imgpoints_L, all_ids_L = [], [], []
    all_objpoints_R, all_imgpoints_R, all_ids_R = [], [], []
    common_objpoints, common_imgpoints_L, common_imgpoints_R = [], [], []
    img_size = None

    print("[calib] move the ChArUco board around in front of the camera.")
    print("[calib] press 'c' to capture, 'u' to undo, 'q'/Esc to finish and calibrate.")

    n_samples = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            left = frame[:, LEFT_COLS[0]:LEFT_COLS[1]]
            right = frame[:, RIGHT_COLS[0]:RIGHT_COLS[1]]
            if img_size is None:
                img_size = (left.shape[1], left.shape[0])  # (w, h), same for both eyes

            gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
            gray_r = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

            corners_l, ids_l = detect(detector, gray_l)
            corners_r, ids_r = detect(detector, gray_r)

            n_l = 0 if ids_l is None else len(ids_l)
            n_r = 0 if ids_r is None else len(ids_r)
            common = 0
            if ids_l is not None and ids_r is not None:
                common = len(np.intersect1d(ids_l.flatten(), ids_r.flatten()))

            disp_l = draw_overlay(left, corners_l, ids_l, args.display_width)
            disp_r = draw_overlay(right, corners_r, ids_r, args.display_width)
            combo = np.hstack([disp_l, np.full((disp_l.shape[0], 4, 3), 128, dtype=np.uint8), disp_r])

            ready = common >= MIN_COMMON_CORNERS
            color = (80, 220, 80) if ready else (60, 60, 230)
            cv2.putText(combo, f"L corners:{n_l}  R corners:{n_r}  common:{common}  samples:{n_samples}  "
                                f"[{'READY (c to capture)' if ready else 'need >=' + str(MIN_COMMON_CORNERS) + ' common corners'}]",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
            cv2.imshow("Calibration", combo)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            elif key == ord('u'):
                if n_samples > 0:
                    all_objpoints_L.pop(); all_imgpoints_L.pop(); all_ids_L.pop()
                    all_objpoints_R.pop(); all_imgpoints_R.pop(); all_ids_R.pop()
                    common_objpoints.pop(); common_imgpoints_L.pop(); common_imgpoints_R.pop()
                    n_samples -= 1
                    print(f"[calib] undid last sample, {n_samples} remaining")
            elif key == ord('c') and ready:
                obj_l, img_l = board.matchImagePoints(corners_l, ids_l)
                obj_r, img_r = board.matchImagePoints(corners_r, ids_r)
                all_objpoints_L.append(obj_l); all_imgpoints_L.append(img_l); all_ids_L.append(ids_l)
                all_objpoints_R.append(obj_r); all_imgpoints_R.append(img_r); all_ids_R.append(ids_r)

                common_ids = np.intersect1d(ids_l.flatten(), ids_r.flatten())
                board_corners = board.getChessboardCorners()
                c_obj, c_l, c_r = [], [], []
                ids_l_flat = ids_l.flatten().tolist()
                ids_r_flat = ids_r.flatten().tolist()
                for cid in common_ids:
                    c_obj.append(board_corners[cid])
                    c_l.append(corners_l[ids_l_flat.index(cid)][0])
                    c_r.append(corners_r[ids_r_flat.index(cid)][0])
                common_objpoints.append(np.array(c_obj, dtype=np.float32))
                common_imgpoints_L.append(np.array(c_l, dtype=np.float32))
                common_imgpoints_R.append(np.array(c_r, dtype=np.float32))

                n_samples += 1
                print(f"[calib] captured sample {n_samples} (L:{n_l} R:{n_r} common:{common})")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if n_samples < 4:
        raise SystemExit(f"[calib] only {n_samples} samples captured, need at least ~4 (ideally {args.min_samples}+). Aborting.")
    if n_samples < args.min_samples:
        print(f"[calib] WARNING: only {n_samples} samples, recommend {args.min_samples}+ for a reliable result")

    def to_fisheye_obj(pts):
        return np.asarray(pts, dtype=np.float64).reshape(1, -1, 3)

    def to_fisheye_img(pts):
        return np.asarray(pts, dtype=np.float64).reshape(1, -1, 2)

    fe_objpoints_L = [to_fisheye_obj(p) for p in all_objpoints_L]
    fe_imgpoints_L = [to_fisheye_img(p) for p in all_imgpoints_L]
    fe_objpoints_R = [to_fisheye_obj(p) for p in all_objpoints_R]
    fe_imgpoints_R = [to_fisheye_img(p) for p in all_imgpoints_R]

    calib_flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)

    print("[calib] calibrating left camera intrinsics (fisheye/equidistant)...")
    K_l = np.eye(3); D_l = np.zeros((4, 1))
    rms_l, K_l, D_l, _, _ = cv2.fisheye.calibrate(
        fe_objpoints_L, fe_imgpoints_L, img_size, K_l, D_l,
        flags=calib_flags, criteria=criteria,
    )
    print(f"[calib] left RMS reprojection error: {rms_l:.4f} px")

    print("[calib] calibrating right camera intrinsics (fisheye/equidistant)...")
    K_r = np.eye(3); D_r = np.zeros((4, 1))
    rms_r, K_r, D_r, _, _ = cv2.fisheye.calibrate(
        fe_objpoints_R, fe_imgpoints_R, img_size, K_r, D_r,
        flags=calib_flags, criteria=criteria,
    )
    print(f"[calib] right RMS reprojection error: {rms_r:.4f} px")

    print("[calib] running stereo calibration (fixed intrinsics)...")
    # cv2.fisheye.stereoCalibrate's Python binding requires every view to
    # have the *same* number of points (unlike the plain-pinhole
    # stereoCalibrate, which accepts a different count per view) -- passing
    # ragged per-view counts throws an opaque matrix_wrap.cpp assertion.
    # Truncate every sample down to the smallest common-corner count seen
    # across all samples (still real, correctly-corresponded points, just
    # not necessarily all of them).
    min_common = min(len(p) for p in common_objpoints)
    print(f"[calib] truncating common corners to {min_common}/frame (smallest sample) for stereoCalibrate")
    fe_common_obj = [to_fisheye_obj(p[:min_common]) for p in common_objpoints]
    fe_common_L = [to_fisheye_img(p[:min_common]) for p in common_imgpoints_L]
    fe_common_R = [to_fisheye_img(p[:min_common]) for p in common_imgpoints_R]
    stereo_flags = cv2.fisheye.CALIB_FIX_INTRINSIC
    rms_s, K_l2, D_l2, K_r2, D_r2, R, T, _, _ = cv2.fisheye.stereoCalibrate(
        fe_common_obj, fe_common_L, fe_common_R,
        K_l, D_l, K_r, D_r, img_size,
        flags=stereo_flags, criteria=criteria,
    )
    print(f"[calib] stereo RMS reprojection error: {rms_s:.4f} px")
    baseline_m = float(np.linalg.norm(T))
    print(f"[calib] recovered baseline: {baseline_m*1000:.1f} mm (mechanical drawing says ~60mm -- sanity check this)")

    # cv2.(fisheye.)stereoCalibrate's R,T transform C1-frame points INTO C2's
    # frame: X_C2 = R @ X_C1 + T. ORB-SLAM3's Stereo.T_c1_c2 is the opposite
    # direction -- per its calibration tutorial (T_WC2 = T_WC1 @ T_C1C2) and
    # TUM-VI.yaml's own comment ("transformation matrix from right camera to
    # left camera"), it transforms C2-frame points INTO C1's frame. Invert
    # before writing it out. (Confirmed this was backwards: with R,T used
    # directly/uninverted, real-data stereo triangulation had ~80% of
    # candidate matches landing behind camera 1 -- the classic signature of
    # a flipped extrinsic, not a calibration-quality problem.)
    R_c1_c2 = R.T
    t_c1_c2 = -R.T @ T.flatten()
    T_c1_c2 = np.eye(4, dtype=np.float64)
    T_c1_c2[:3, :3] = R_c1_c2
    T_c1_c2[:3, 3] = t_c1_c2

    # (4,1) -> (4,): plain scalars for JSON/printing below, doesn't touch the
    # (4,1)-shaped D_l/D_r the fisheye.* calls above needed
    d_l = D_l.flatten()
    d_r = D_r.flatten()

    result = {
        "camera_model": "KannalaBrandt8",
        "cam1": {  # true left eye
            "fx": float(K_l[0, 0]), "fy": float(K_l[1, 1]), "cx": float(K_l[0, 2]), "cy": float(K_l[1, 2]),
            "k1": float(d_l[0]), "k2": float(d_l[1]), "k3": float(d_l[2]), "k4": float(d_l[3]),
            "width": img_size[0], "height": img_size[1], "rms_px": rms_l,
        },
        "cam2": {  # true right eye
            "fx": float(K_r[0, 0]), "fy": float(K_r[1, 1]), "cx": float(K_r[0, 2]), "cy": float(K_r[1, 2]),
            "k1": float(d_r[0]), "k2": float(d_r[1]), "k3": float(d_r[2]), "k4": float(d_r[3]),
            "width": img_size[0], "height": img_size[1], "rms_px": rms_r,
        },
        "T_c1_c2": T_c1_c2.tolist(),
        "baseline_m": baseline_m,
        "stereo_rms_px": rms_s,
        "n_samples": n_samples,
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[calib] saved to {args.out}")

    def fmt_row(row):
        return ",".join(f"{v:.9f}" for v in row)

    print("\n----- paste into your ORB-SLAM3 Stereo-Inertial YAML -----")
    print('Camera.type: "KannalaBrandt8"')
    print(f"Camera1.fx: {K_l[0,0]:.6f}\nCamera1.fy: {K_l[1,1]:.6f}\nCamera1.cx: {K_l[0,2]:.6f}\nCamera1.cy: {K_l[1,2]:.6f}")
    print(f"Camera1.k1: {float(d_l[0]):.8f}\nCamera1.k2: {float(d_l[1]):.8f}\nCamera1.k3: {float(d_l[2]):.8f}\nCamera1.k4: {float(d_l[3]):.8f}")
    print(f"Camera2.fx: {K_r[0,0]:.6f}\nCamera2.fy: {K_r[1,1]:.6f}\nCamera2.cx: {K_r[0,2]:.6f}\nCamera2.cy: {K_r[1,2]:.6f}")
    print(f"Camera2.k1: {float(d_r[0]):.8f}\nCamera2.k2: {float(d_r[1]):.8f}\nCamera2.k3: {float(d_r[2]):.8f}\nCamera2.k4: {float(d_r[3]):.8f}")
    print(f"Camera.width: {img_size[0]}\nCamera.height: {img_size[1]}")
    print("Stereo.T_c1_c2: !!opencv-matrix")
    print("  rows: 4\n  cols: 4\n  dt: f")
    print("  data: [" + ",\n         ".join(fmt_row(T_c1_c2[i]) for i in range(4)) + "]")


if __name__ == "__main__":
    main()
