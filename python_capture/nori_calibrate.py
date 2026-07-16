#!/usr/bin/env python3
"""
Static IMU calibration for the Nori/DECXIN camera.

The vendor confirmed this sensor ships with no factory calibration, so the
gyro in particular can read several dps while sitting still, and that bias
drifts as the die self-heats after power-on (see the conversation this was
built in -- the "gz keeps climbing" investigation). This script does a
simple one-orientation stationary calibration:

  - gyro bias  = mean(gx, gy, gz) while stationary (true value should be 0)
  - accel bias = the offset that rescales the measured gravity vector to
                 exactly 1000mg while preserving its measured direction
                 (i.e. corrects magnitude, not tilt/misalignment)

This is NOT a full multi-orientation/scale/cross-axis calibration. It's
enough to zero out a stationary gyro and get a believable 1g accelerometer
reading, which covers most "why are my numbers offset" complaints.

Usage:
    python3 nori_calibrate.py --seconds 8 --out imu_calib.json
    # then, in the other scripts:
    python3 nori_live_view.py --calib imu_calib.json
    python3 nori_capture.py --calib imu_calib.json

IMPORTANT: keep the camera completely still and let it run for the whole
capture window (power-on self-heating means the bias itself is still
drifting for the first tens of seconds to minutes -- a calibration taken
immediately after power-on will already be somewhat stale; if you can,
power on, wait a bit, then calibrate).
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from nori_decode import (
    AFS_2G, AFS_4G, AFS_8G, AFS_16G,
    GFS_2000DPS, GFS_1000DPS, GFS_500DPS, GFS_250DPS,
    GFS_125DPS, GFS_62_5DPS, GFS_31_25DPS, GFS_15_125DPS,
    ImuCalibration, decode_frame, save_calibration,
)

AFS_MAP = {"2g": AFS_2G, "4g": AFS_4G, "8g": AFS_8G, "16g": AFS_16G}
GFS_MAP = {
    "2000": GFS_2000DPS, "1000": GFS_1000DPS, "500": GFS_500DPS, "250": GFS_250DPS,
    "125": GFS_125DPS, "62.5": GFS_62_5DPS, "31.25": GFS_31_25DPS, "15.125": GFS_15_125DPS,
}
GRAVITY_MG = 1000.0


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="/dev/video0")
    p.add_argument("--width", type=int, default=4000)
    p.add_argument("--height", type=int, default=1200)
    p.add_argument("--fourcc", default="YUYV")
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--afs", choices=list(AFS_MAP), default="4g")
    p.add_argument("--gfs", choices=list(GFS_MAP), default="1000")
    p.add_argument("--seconds", type=float, default=8.0, help="stationary capture duration")
    p.add_argument("--out", default="imu_calib.json")
    return p.parse_args()


def open_capture(args) -> cv2.VideoCapture:
    device = args.device
    try:
        device = int(device)
    except ValueError:
        pass
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise SystemExit(f"failed to open camera device {args.device!r}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    return cap


def main():
    args = parse_args()
    ascale = AFS_MAP[args.afs]
    gscale = GFS_MAP[args.gfs]

    cap = open_capture(args)
    for _ in range(5):  # let auto-exposure/format settle before timing starts
        cap.read()

    print(f"[calib] keep the camera completely still. Capturing for {args.seconds:.1f}s...")
    samples = []
    t0 = time.monotonic()
    n_frames = 0
    while time.monotonic() - t0 < args.seconds:
        ret, frame = cap.read()
        if not ret:
            continue
        n_frames += 1
        r = decode_frame(frame, ascale=ascale, gscale=gscale)
        if not r.ok:
            continue
        for s in r.imu_samples:
            if s.valid:
                samples.append((s.ax_mg, s.ay_mg, s.az_mg, s.gx_dps, s.gy_dps, s.gz_dps))
    cap.release()

    print(f"[calib] {n_frames} frames, {len(samples)} valid IMU samples")
    if len(samples) < 20:
        raise SystemExit("[calib] not enough IMU samples captured, aborting (check the camera is connected/decoding OK)")

    arr = np.array(samples, dtype=np.float64)
    acc = arr[:, 0:3]
    gyro = arr[:, 3:6]

    acc_mean = acc.mean(axis=0)
    gyro_mean = gyro.mean(axis=0)

    # sanity check: was the camera actually held still? look at how much the
    # accelerometer magnitude wobbles -- a moving/vibrating camera will have
    # much higher variance than sensor noise alone would produce.
    acc_norm = np.linalg.norm(acc, axis=1)
    norm_std = float(acc_norm.std())
    if norm_std > 30.0:  # mg
        print(f"[calib] WARNING: accelerometer magnitude std={norm_std:.1f}mg during capture -- "
              f"looks like the camera moved or is vibrating. Calibration may be inaccurate; "
              f"recommend re-running while completely still.")

    acc_mag = float(np.linalg.norm(acc_mean))
    if acc_mag < 1e-6:
        raise SystemExit("[calib] accelerometer mean is ~zero, can't determine gravity direction, aborting")
    acc_unit = acc_mean / acc_mag
    acc_target = acc_unit * GRAVITY_MG
    acc_bias = acc_mean - acc_target

    calib = ImuCalibration(
        ax_bias_mg=float(acc_bias[0]), ay_bias_mg=float(acc_bias[1]), az_bias_mg=float(acc_bias[2]),
        gx_bias_dps=float(gyro_mean[0]), gy_bias_dps=float(gyro_mean[1]), gz_bias_dps=float(gyro_mean[2]),
    )

    save_calibration(args.out, calib, extra_meta={
        "n_samples": len(samples), "seconds": args.seconds,
        "afs": args.afs, "gfs": args.gfs,
        "acc_magnitude_before_mg": acc_mag,
        "acc_magnitude_std_mg": norm_std,
    })

    print(f"[calib] saved to {args.out}")
    print(f"[calib] accel bias (mg): ax={calib.ax_bias_mg:+.2f} ay={calib.ay_bias_mg:+.2f} az={calib.az_bias_mg:+.2f}")
    print(f"[calib] gyro bias (dps): gx={calib.gx_bias_dps:+.3f} gy={calib.gy_bias_dps:+.3f} gz={calib.gz_bias_dps:+.3f}")
    print(f"[calib] accel magnitude before correction: {acc_mag:.1f}mg (target {GRAVITY_MG:.0f}mg)")
    print("[calib] note: gyro bias drifts with self-heating -- recalibrate if you power-cycle "
          "or if the camera has been running noticeably longer/shorter than when you calibrated.")


if __name__ == "__main__":
    main()
