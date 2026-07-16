#!/usr/bin/env python3
"""
Assemble an ORB-SLAM3 Stereo-Inertial YAML config from:
  - stereo_calib_fisheye.json (from nori_stereo_calibrate.py): per-eye intrinsics/
    distortion + T_c1_c2 (measured, RMS < 0.33px on 40 samples, baseline
    60.0mm matches the mechanical drawing)
  - T_b_c1 (IMU -> cam1): rotation solved empirically by nori_solve_t_bc1.py
      * that script fits R_b_c1 by aligning measured camera angular velocity
        (from ChArUco-board PnP pose differentiation across ~1000 frames of
        varied hand rotation) against measured gyro angular velocity via a
        Wahba/orthogonal-Procrustes SVD solve -- ground truth comes from the
        board, not from a human executing/describing a rotation by hand.
      * result: R_b_c1 is identity to within ~1 deg (fit residual analysis
        showed that 1 deg is within the noise floor of the frame-differencing
        approach) -- i.e. the IMU chip shares the same axis convention as
        cam1, no rotation needed. This *replaces* an earlier hand-derived
        guess (a 180-deg flip about X, from eyeballing signs during three
        "wave the camera" single-axis tests) which turned out to be ~180 deg
        off from this measured result -- i.e. that guess had it backwards.
      * translation: IMU sits ~on the baseline, at the horizontal midpoint
        between the two lenses per the mechanical drawing (60mm apart) ->
        ~30mm from cam1 along the baseline axis, ~0 on the other two axes
  - IMU noise: no Allan-variance characterization done for this specific
    unit (vendor confirmed no factory calibration at all). Using
    order-of-magnitude placeholder values typical for this class of
    consumer MEMS IMU (same ballpark as ICM42688 datasheet figures) --
    ORB-SLAM3's own calibration tutorial treats these as a starting point
    to refine online, and explicitly recommends padding the random-walk
    terms, which is what's done here. Redo with real Allan variance if
    trajectory drift is worse than acceptable.
  - IMU.Frequency: the embedded IMU sample rate is locked to exactly 10x
    whatever video frame rate the camera is streaming at (measured: 3333us
    spacing / 300Hz at 30fps YUYV, 1664us spacing / ~600Hz at 60fps MJPG --
    300/30 = 600/60 = 10, consistently). This must match whatever --fps you
    actually recorded with, or ORB-SLAM3's IMU noise-covariance scaling
    (sigma/sqrt(f)) will be wrong. Pass --video-fps to match your capture.

If you re-run nori_stereo_calibrate.py, just re-run this script -- it always
reads the latest stereo_calib_fisheye.json.

Usage:
    python3 nori_make_orbslam3_config.py --calib stereo_calib_fisheye.json --out Nori.yaml --video-fps 60
"""

from __future__ import annotations

import argparse
import json

import numpy as np

# ---- empirically-solved T_b_c1 rotation (see module docstring / nori_solve_t_bc1.py) ----
R_BC1 = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
], dtype=np.float64)

IMU_TO_VIDEO_FPS_RATIO = 10.0  # measured: IMU rate is always exactly 10x the video fps, see docstring

# placeholder IMU noise -- see module docstring, needs real Allan-variance
# calibration if you need better-than-rough-VIO accuracy
IMU_NOISE_GYRO = 1.7e-04     # rad/s/sqrt(Hz)
IMU_NOISE_ACC = 2.0e-03      # m/s^1.5
IMU_GYRO_WALK = 1.9e-04      # rad/s^1.5 (10x padded per ORB-SLAM3 tutorial recommendation)
IMU_ACC_WALK = 3.0e-02       # m/s^2.5  (10x padded)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--calib", default="stereo_calib_fisheye.json")
    p.add_argument("--out", default="Nori.yaml")
    p.add_argument("--baseline-half-mm", type=float, default=None,
                    help="override the IMU-to-cam1 baseline offset in mm (default: half the measured stereo baseline)")
    p.add_argument("--video-fps", type=float, default=60.0,
                    help="the --fps you actually recorded nori_capture.py with -- IMU.Frequency is derived from this (measured: always exactly 10x video fps)")
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.calib) as f:
        calib = json.load(f)

    if calib.get("camera_model") != "KannalaBrandt8":
        raise SystemExit(
            f"{args.calib} is not a fisheye/KannalaBrandt8 calibration (this lens is wide-angle "
            "(~100deg+ FOV, exact spec unconfirmed) and needs that model, see docstring). "
            "Re-run nori_stereo_calibrate.py to regenerate it."
        )

    c1, c2 = calib["cam1"], calib["cam2"]
    T_c1_c2 = np.array(calib["T_c1_c2"], dtype=np.float64)
    baseline_m = calib["baseline_m"]
    imu_frequency_hz = args.video_fps * IMU_TO_VIDEO_FPS_RATIO

    half_m = (args.baseline_half_mm / 1000.0) if args.baseline_half_mm is not None else baseline_m / 2.0
    # position of cam1's origin in C1 frame is (0,0,0); IMU sits ~half_m
    # toward cam2 along C1's own baseline axis (mostly X, see T_c1_c2)
    baseline_dir_c1 = T_c1_c2[:3, 3] / np.linalg.norm(T_c1_c2[:3, 3])
    body_pos_in_c1 = half_m * baseline_dir_c1  # IMU position, expressed in C1 frame
    t_bc1 = R_BC1 @ (-body_pos_in_c1)          # cam1 position, expressed in body frame

    T_bc1 = np.eye(4, dtype=np.float64)
    T_bc1[:3, :3] = R_BC1
    T_bc1[:3, 3] = t_bc1

    def mat_block(name, M):
        rows = ",\n         ".join(",".join(f"{v:.9f}" for v in M[i]) for i in range(4))
        return f"{name}: !!opencv-matrix\n  rows: 4\n  cols: 4\n  dt: f\n  data: [{rows}]"

    yaml = f"""%YAML:1.0
# Generated by nori_make_orbslam3_config.py from {args.calib}
# See that script's docstring for exactly where every number below came from
# and which ones are measured vs. best-effort estimates.

File.version: "1.0"

Camera.type: "KannalaBrandt8"
# Fisheye/equidistant model -- this is a wide-angle lens (a spec sheet found
# for a related module variant said 132deg diagonal FOV, but that document's
# model field was blank and the user says their actual unit is closer to
# ~100deg -- exact figure unconfirmed either way). Even ~100deg is well past
# where a 2-term pinhole radial model (what ORB-SLAM3 calls "PinHole") stays
# accurate. A first pinhole calibration produced a huge undefined/black
# region after ORB-SLAM3's internal rectification even though its RMS
# reprojection error looked fine -- the fit was only evaluated near the
# image center where the calibration board actually was, not out at the
# edges where a wide-angle lens needs it most. KannalaBrandt8 skips
# rectification entirely (per ORB-SLAM3's own
# calibration tutorial, wide/fisheye lenses aren't rectified, to avoid
# losing resolution/FOV), which sidesteps that failure mode altogether.

Camera1.fx: {c1['fx']:.6f}
Camera1.fy: {c1['fy']:.6f}
Camera1.cx: {c1['cx']:.6f}
Camera1.cy: {c1['cy']:.6f}
Camera1.k1: {c1['k1']:.8f}
Camera1.k2: {c1['k2']:.8f}
Camera1.k3: {c1['k3']:.8f}
Camera1.k4: {c1['k4']:.8f}

Camera2.fx: {c2['fx']:.6f}
Camera2.fy: {c2['fy']:.6f}
Camera2.cx: {c2['cx']:.6f}
Camera2.cy: {c2['cy']:.6f}
Camera2.k1: {c2['k1']:.8f}
Camera2.k2: {c2['k2']:.8f}
Camera2.k3: {c2['k3']:.8f}
Camera2.k4: {c2['k4']:.8f}

Camera.width: {c1['width']}
Camera.height: {c1['height']}
Camera.fps: {args.video_fps:.0f}
Camera.RGB: 1

Stereo.ThDepth: 60.0
{mat_block("Stereo.T_c1_c2", T_c1_c2)}

# Lapping area between images -- full width as a starting point (matches
# the TUM-VI example convention); narrow this if stereo matching quality
# suffers from searching outside the actual overlapping FOV
Camera1.overlappingBegin: 0
Camera1.overlappingEnd: {c1['width'] - 1}
Camera2.overlappingBegin: 0
Camera2.overlappingEnd: {c2['width'] - 1}

# T_b_c1: rotation solved empirically (ChArUco-board ground truth + Wahba/SVD
# fit against gyro readings, see nori_solve_t_bc1.py and module docstring --
# result is identity to within ~1deg) + translation from the mechanical
# drawing (60mm lens spacing, IMU on the midpoint)
{mat_block("IMU.T_b_c1", T_bc1)}

# Placeholder noise params -- no Allan-variance calibration done for this
# unit, vendor confirmed no factory IMU calibration. Refine if needed.
IMU.NoiseGyro: {IMU_NOISE_GYRO:.4e}
IMU.NoiseAcc: {IMU_NOISE_ACC:.4e}
IMU.GyroWalk: {IMU_GYRO_WALK:.4e}
IMU.AccWalk: {IMU_ACC_WALK:.4e}
IMU.Frequency: {imu_frequency_hz:.1f}

#--------------------------------------------------------------------------------------------
# ORB Parameters
#--------------------------------------------------------------------------------------------
ORBextractor.nFeatures: 1200
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 7

#--------------------------------------------------------------------------------------------
# Viewer Parameters
#--------------------------------------------------------------------------------------------
Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500.0
Viewer.imageViewScale: 1.0
"""

    with open(args.out, "w") as f:
        f.write(yaml)
    print(f"wrote {args.out}")
    print(f"IMU.T_b_c1 translation (cam1 pos in body frame): {t_bc1*1000} mm")


if __name__ == "__main__":
    main()
