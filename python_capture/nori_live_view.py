#!/usr/bin/env python3
"""
Real-time viewer for the Nori/DECXIN camera: shows the live video feed and a
scrolling IMU (accel/gyro) strip chart side by side, decoded straight off the
frames coming from the camera (see nori_decode.py for how the timestamp/IMU
data is embedded in the pixels).

Needs a display (X11/Wayland) -- this opens two OpenCV windows.

Usage:
    python3 nori_live_view.py
    python3 nori_live_view.py --fourcc MJPG --fps 60      # higher framerate mode
    python3 nori_live_view.py --history 600                # longer IMU scrollback
    python3 nori_live_view.py --log-dir ./capture           # also log CSV/images (see nori_capture.py)

Press 'q' or Esc in either window to quit, or Ctrl+C in the terminal.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import threading
import time
from collections import deque

import cv2
import numpy as np

from nori_decode import (
    AFS_2G, AFS_4G, AFS_8G, AFS_16G,
    GFS_2000DPS, GFS_1000DPS, GFS_500DPS, GFS_250DPS,
    GFS_125DPS, GFS_62_5DPS, GFS_31_25DPS, GFS_15_125DPS,
    TimestampUnwrapper, apply_calibration, decode_frame, load_calibration,
)

AFS_MAP = {"2g": AFS_2G, "4g": AFS_4G, "8g": AFS_8G, "16g": AFS_16G}
GFS_MAP = {
    "2000": GFS_2000DPS, "1000": GFS_1000DPS, "500": GFS_500DPS, "250": GFS_250DPS,
    "125": GFS_125DPS, "62.5": GFS_62_5DPS, "31.25": GFS_31_25DPS, "15.125": GFS_15_125DPS,
}

AXIS_COLORS = [(60, 60, 230), (60, 200, 60), (230, 140, 60)]  # BGR: red, green, blue-ish
ACC_LABELS = ["ax", "ay", "az"]
GYRO_LABELS = ["gx", "gy", "gz"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="/dev/video0")
    p.add_argument("--width", type=int, default=4000)
    p.add_argument("--height", type=int, default=1200)
    p.add_argument("--fourcc", default="YUYV")
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--afs", choices=list(AFS_MAP), default="4g")
    p.add_argument("--gfs", choices=list(GFS_MAP), default="1000")
    p.add_argument("--calib", default="imu_calib.json", help="path to a calibration JSON from nori_calibrate.py; subtracts per-axis bias before display/logging (default: imu_calib.json in cwd, if present)")
    p.add_argument("--display-width", type=int, default=1280, help="camera window width (image is downscaled to fit)")
    p.add_argument("--panel-height", type=int, default=460, help="IMU chart window height")
    p.add_argument("--history", type=int, default=400, help="number of IMU samples kept in the scrolling chart")
    p.add_argument("--log-dir", default=None, help="if set, also write images.csv/imu.csv/images/ like nori_capture.py")
    p.add_argument("--frames", type=int, default=0, help="stop after N frames (0 = unlimited, for interactive use)")
    p.add_argument("--seconds", type=float, default=0.0, help="stop after N seconds (0 = unlimited)")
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

    got_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    got_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[camera] requested {args.width}x{args.height} {args.fourcc}@{args.fps} -> got {got_w}x{got_h}")
    return cap


class ThreadedCapture:
    """Runs cap.read() continuously on a background thread and hands the
    main thread whatever the newest frame is.

    Why: cap.read() for a 4000x1200 stream (MJPG or YUYV) is ~14-33ms on its
    own; doing IMU decode + resize + chart draw + imshow *after* it in the
    same thread stacks all of that on top and blows the 60fps/16.7ms budget.
    Decoupling means the grabber keeps pulling frames at the driver's own
    pace while the render loop processes whatever's newest, instead of the
    two waiting on each other.
    """

    def __init__(self, cap: cv2.VideoCapture):
        self._cap = cap
        self._lock = threading.Lock()
        self._frame = None
        self._frame_id = 0
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop:
            ret, frame = self._cap.read()
            if not ret:
                continue
            with self._lock:
                self._frame = frame
                self._frame_id += 1

    def read_latest(self, last_seen_id: int):
        """Returns (frame, frame_id) if a newer frame than last_seen_id is
        available, else (None, last_seen_id)."""
        with self._lock:
            if self._frame_id == last_seen_id or self._frame is None:
                return None, last_seen_id
            return self._frame, self._frame_id

    def stop(self):
        self._stop = True
        self._thread.join(timeout=2.0)


def draw_axis_chart(values: np.ndarray, width: int, height: int, color, label: str, unit: str) -> np.ndarray:
    """values: 1-D float array, oldest first. One axis, own autoscaled y-range
    -- so a big constant offset on one axis (e.g. an uncalibrated gyro bias)
    doesn't flatten out the others."""
    panel = np.full((height, width, 3), 24, dtype=np.uint8)
    if values.shape[0] < 2:
        cv2.putText(panel, label, (8, height - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        return panel

    lo = float(np.min(values))
    hi = float(np.max(values))
    if hi - lo < 1e-6:
        lo, hi = lo - 1.0, hi + 1.0
    pad = (hi - lo) * 0.15
    lo -= pad
    hi += pad

    top, bottom_margin = 4, 18
    plot_h = height - top - bottom_margin

    def y_of(v):
        return int(top + plot_h - (v - lo) / (hi - lo) * plot_h)

    if lo < 0 < hi:
        zy = y_of(0.0)
        cv2.line(panel, (0, zy), (width, zy), (65, 65, 65), 1, cv2.LINE_AA)

    n = values.shape[0]
    xs = np.linspace(0, width - 1, n).astype(np.int32)
    pts = np.stack([xs, [y_of(v) for v in values]], axis=1)
    cv2.polylines(panel, [pts], False, color, 1, cv2.LINE_AA)

    cv2.putText(panel, f"{hi:.1f}", (width - 65, top + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 140, 140), 1, cv2.LINE_AA)
    cv2.putText(panel, f"{lo:.1f}", (width - 65, height - bottom_margin + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 140, 140), 1, cv2.LINE_AA)
    cv2.putText(panel, f"{label}={values[-1]:.2f}{unit}", (8, height - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    return panel


def draw_imu_grid(acc_arr: np.ndarray, gyro_arr: np.ndarray, width: int, height: int) -> np.ndarray:
    """2-column x 3-row grid: accel axes on the left, gyro axes on the right,
    each with its own independently autoscaled y-range."""
    col_w = width // 2
    row_h = height // 3
    cols = []
    for arr, labels, unit in ((acc_arr, ACC_LABELS, "mg"), (gyro_arr, GYRO_LABELS, "dps")):
        rows = []
        for axis in range(3):
            vals = arr[:, axis] if arr.size else np.zeros(0, dtype=np.float32)
            rows.append(draw_axis_chart(vals, col_w, row_h, AXIS_COLORS[axis], labels[axis], unit))
        cols.append(np.vstack(rows))
    grid = np.hstack(cols)
    if grid.shape[1] != width:  # rounding leftover from //2
        pad = np.full((grid.shape[0], width - grid.shape[1], 3), 24, dtype=np.uint8)
        grid = np.hstack([grid, pad])
    if grid.shape[0] != height:
        pad = np.full((height - grid.shape[0], grid.shape[1], 3), 24, dtype=np.uint8)
        grid = np.vstack([grid, pad])
    cv2.putText(grid, "Accelerometer", (8, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(grid, "Gyroscope", (col_w + 8, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    return grid


def open_log_files(log_dir):
    img_dir = os.path.join(log_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    images_csv = open(os.path.join(log_dir, "images.csv"), "w", newline="")
    imu_csv = open(os.path.join(log_dir, "imu.csv"), "w", newline="")
    iw = csv.writer(images_csv)
    uw = csv.writer(imu_csv)
    iw.writerow(["frame_idx", "filename", "wall_time_iso", "exp_start_us", "exp_end_us",
                 "exp_start_us_ext", "exp_end_us_ext", "groups_decoded", "groups_expected", "decode_ok"])
    uw.writerow(["frame_idx", "sample_idx", "t_us", "t_us_ext", "valid",
                 "ax_mg", "ay_mg", "az_mg", "gx_dps", "gy_dps", "gz_dps"])
    return img_dir, images_csv, imu_csv, iw, uw


def main():
    args = parse_args()
    ascale = AFS_MAP[args.afs]
    gscale = GFS_MAP[args.gfs]
    calib = None
    if args.calib and os.path.exists(args.calib):
        calib = load_calibration(args.calib)
        print(f"[calib] loaded {args.calib}")
    elif args.calib:
        print(f"[calib] no calibration file at {args.calib!r}, showing raw uncalibrated IMU values")

    cap = open_capture(args)
    grabber = ThreadedCapture(cap)
    last_frame_id = 0

    logging = args.log_dir is not None
    if logging:
        img_dir, images_csv, imu_csv, images_writer, imu_writer = open_log_files(args.log_dir)
        exp_unwrap = TimestampUnwrapper()
        imu_unwrap = TimestampUnwrapper()

    acc_buf = deque(maxlen=args.history)
    gyro_buf = deque(maxlen=args.history)

    cv2.namedWindow("Camera", cv2.WINDOW_NORMAL)
    cv2.namedWindow("IMU", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("IMU", args.display_width, args.panel_height)

    frame_idx = 0
    t_start = time.monotonic()
    fps_ema = 0.0
    last_t = t_start

    print("[view] running, press 'q' or Esc in a window to quit")
    last_gui_pump = 0.0
    try:
        while True:
            frame, last_frame_id = grabber.read_latest(last_frame_id)
            if frame is None:
                # No new frame since last loop iteration. cv2.waitKey() is
                # the only way to pump Qt/GTK GUI events, but on this box it
                # actually costs ~2ms per call (not the nominal 1ms) -- calling
                # it on every busy-poll spin can alone exceed a 60fps frame
                # budget while the camera is still comfortably within it. So:
                # cheap sleep for the common case, waitKey only every ~30ms
                # (still responsive for a human pressing q/Esc).
                now = time.monotonic()
                if now - last_gui_pump >= 0.03:
                    last_gui_pump = now
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord('q'), 27):
                        break
                    if cv2.getWindowProperty("Camera", cv2.WND_PROP_VISIBLE) < 1:
                        break
                else:
                    time.sleep(0.001)
                continue

            result = decode_frame(frame, ascale=ascale, gscale=gscale)
            if result.ok and calib:
                result.imu_samples = [apply_calibration(s, calib) for s in result.imu_samples]

            gyro_mag_now = None
            if result.ok:
                for s in result.imu_samples:
                    acc_buf.append((s.ax_mg, s.ay_mg, s.az_mg))
                    gyro_buf.append((s.gx_dps, s.gy_dps, s.gz_dps))
                    gyro_mag_now = (s.gx_dps ** 2 + s.gy_dps ** 2 + s.gz_dps ** 2) ** 0.5

            if logging:
                wall_iso = dt.datetime.now().isoformat(timespec="microseconds")
                if result.ok:
                    exp_start_ext = exp_unwrap.update(result.exp_start_us)
                    exp_end_ext = exp_unwrap.update(result.exp_end_us)
                else:
                    exp_start_ext = exp_end_ext = -1
                filename = f"{frame_idx:06d}_{result.exp_start_us if result.ok else 0}.jpg"
                cv2.imwrite(os.path.join(img_dir, filename), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                images_writer.writerow([frame_idx, filename, wall_iso,
                                         result.exp_start_us if result.ok else "",
                                         result.exp_end_us if result.ok else "",
                                         exp_start_ext, exp_end_ext,
                                         result.groups_decoded, result.groups_expected, result.ok])
                for sample_idx, s in enumerate(result.imu_samples):
                    t_ext = imu_unwrap.update(s.t_us_raw)
                    imu_writer.writerow([frame_idx, sample_idx, f"{s.t_us:.1f}", f"{t_ext:.1f}", s.valid,
                                          f"{s.ax_mg:.4f}", f"{s.ay_mg:.4f}", f"{s.az_mg:.4f}",
                                          f"{s.gx_dps:.4f}", f"{s.gy_dps:.4f}", f"{s.gz_dps:.4f}"])

            # ---- camera panel ----
            h, w = frame.shape[:2]
            disp_w = args.display_width
            disp_h = int(h * disp_w / w)
            disp = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

            now = time.monotonic()
            inst_fps = 1.0 / max(now - last_t, 1e-6)
            fps_ema = inst_fps if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst_fps
            last_t = now

            status = "OK" if result.ok else "DECODE FAIL"
            color = (80, 220, 80) if result.ok else (60, 60, 230)
            calib_tag = "  [CALIBRATED]" if calib else ""
            cv2.putText(disp, f"frame {frame_idx}  fps {fps_ema:4.1f}  [{status}]{calib_tag}", (10, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
            if result.ok:
                dur = result.exp_end_us - result.exp_start_us
                cv2.putText(disp, f"exposure {dur}us  imu_groups {result.groups_decoded}/{result.groups_expected}",
                            (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)

            # ---- live rotation-rate readout: how fast you're actually
            # rotating right now, in deg/s, plus the worst moment still in
            # the visible history window -- this is what ORB-SLAM3's
            # tracking/IMU-init cares about, not "does it feel fast" ----
            if gyro_buf:
                gyro_arr_now = np.array(gyro_buf, dtype=np.float32)
                gyro_mag_hist = np.linalg.norm(gyro_arr_now, axis=1)
                mag_max = float(gyro_mag_hist.max())
                mag_cur = gyro_mag_now if gyro_mag_now is not None else float(gyro_mag_hist[-1])
                # rough thresholds from what's actually worked/failed in ORB-SLAM3
                # testing on this camera: median ~25-40dps tracked ok, recordings
                # with median ~85dps/max ~670dps consistently broke tracking.
                if mag_cur < 60:
                    rate_color = (80, 220, 80)
                elif mag_cur < 120:
                    rate_color = (60, 200, 230)
                else:
                    rate_color = (60, 60, 230)
                cv2.putText(disp, f"gyro |w| = {mag_cur:6.1f} dps   (window max {mag_max:6.1f} dps)",
                            (10, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.8, rate_color, 2, cv2.LINE_AA)
            cv2.imshow("Camera", disp)

            # ---- IMU panel ----
            if acc_buf:
                acc_arr = np.array(acc_buf, dtype=np.float32)
                gyro_arr = np.array(gyro_buf, dtype=np.float32)
                imu_panel = draw_imu_grid(acc_arr, gyro_arr, args.display_width, args.panel_height)
            else:
                imu_panel = np.full((args.panel_height, args.display_width, 3), 24, dtype=np.uint8)
                cv2.putText(imu_panel, "waiting for IMU data...", (10, args.panel_height // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1, cv2.LINE_AA)
            cv2.imshow("IMU", imu_panel)

            last_gui_pump = time.monotonic()
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            if cv2.getWindowProperty("Camera", cv2.WND_PROP_VISIBLE) < 1:
                break

            frame_idx += 1
            if args.frames and frame_idx >= args.frames:
                break
            if args.seconds and (time.monotonic() - t_start) >= args.seconds:
                break
    except KeyboardInterrupt:
        pass
    finally:
        elapsed = time.monotonic() - t_start
        avg_fps = frame_idx / elapsed if elapsed > 0 else 0.0
        print(f"\n[view] stopped after {frame_idx} frames, avg {avg_fps:.1f} fps")
        grabber.stop()
        cap.release()
        cv2.destroyAllWindows()
        if logging:
            images_csv.close()
            imu_csv.close()


if __name__ == "__main__":
    main()
