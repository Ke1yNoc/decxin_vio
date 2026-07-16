#!/usr/bin/env python3
"""
Live/online stereo-inertial VIO on the Nori/DECXIN camera: captures frames,
decodes the embedded IMU data, and feeds both straight into ORB_SLAM3 in
real time via the orbslam3_python pybind11 binding (see
../ORB_SLAM3/python_bindings/). ORB_SLAM3's own Viewer opens two windows
automatically (use_viewer=True): a Pangolin 3D map/trajectory view, and a
2D "Current Frame" window with tracked keypoints drawn on it -- that *is*
the visualization, nothing extra to build there.

Must be run with the conda-provided libssl/libcrypto ahead of the system
ones on LD_LIBRARY_PATH, or importing orbslam3_python segfaults/fails with
an OPENSSL_3.3.0 symbol-version error (two different libcrypto.so.3 on this
box; the dynamic linker needs to pick the one matching libssl.so.3, and
that has to be decided before the process starts -- setting os.environ
after the interpreter is already running does NOT work, confirmed). Use the
wrapper:

    ./run_live_vio.sh [args...]

or manually:
    LD_LIBRARY_PATH=/home/ubuntu/miniconda3/lib:$LD_LIBRARY_PATH \\
        python3 nori_live_vio.py

Usage:
    ./run_live_vio.sh --settings Nori.yaml
    ./run_live_vio.sh --settings Nori.yaml --no-imu   # pure-vision Stereo mode instead

Press Ctrl+C to stop -- saves CameraTrajectory.txt / KeyFrameTrajectory.txt
in the current directory on the way out, same as the offline examples.
"""

from __future__ import annotations

import argparse
import os
import queue
import signal
import sys
import threading
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.expanduser("~/ORB_SLAM3/python_bindings"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from nori_decode import TimestampUnwrapper, apply_calibration, decode_frame, load_calibration  # noqa: E402

LEFT_COLS = (2080, 4000)
RIGHT_COLS = (160, 2080)

DPS_TO_RADS = np.pi / 180.0
MG_TO_MS2 = 9.80665 / 1000.0

TRACKING_STATE_NAMES = {
    -1: "SYSTEM_NOT_READY", 0: "NO_IMAGES_YET", 1: "NOT_INITIALIZED",
    2: "OK", 3: "RECENTLY_LOST", 4: "LOST", 5: "OK_KLT",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="/dev/video0")
    p.add_argument("--width", type=int, default=4000)
    p.add_argument("--height", type=int, default=1200)
    p.add_argument("--fourcc", default="MJPG")
    p.add_argument("--fps", type=float, default=60.0)
    p.add_argument("--vocab", default=os.path.expanduser("~/ORB_SLAM3/Vocabulary/ORBvoc.txt"))
    p.add_argument("--settings", default="Nori.yaml")
    p.add_argument("--no-imu", action="store_true", help="run pure-vision Stereo mode instead of IMU_STEREO")
    p.add_argument("--no-viewer", action="store_true", help="disable ORB_SLAM3's Pangolin viewer (headless)")
    p.add_argument("--calib", default="imu_calib.json", help="IMU bias calibration JSON (default: imu_calib.json in cwd, if present)")
    p.add_argument("--warmup-seconds", type=float, default=3.0)
    p.add_argument("--out-prefix", default="live", help="trajectory files saved as <prefix>_CameraTrajectory.txt etc")
    return p.parse_args()


def open_capture(args):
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


class FrameProducer(threading.Thread):
    """Runs cap.read() + our pixel-encoded IMU decode on a background
    thread, fully preparing everything TrackStereo needs (cropped stereo
    images, timestamp, deduped/calibrated IMU batch) before handing it to
    the main thread over a small BLOCKING queue.

    Blocking (not drop-oldest) is required for correctness here, unlike
    nori_live_view.py's ThreadedCapture: each produced item's imu_meas is
    "every IMU sample since the last produced item" (via the same
    session-wide dedup/unwrap state the offline converter uses). Dropping a
    queued item would silently drop its IMU samples too, breaking the
    gap-free IMU stream ORB_SLAM3's preintegration assumes. A small
    maxsize (2) just gives the producer room to run ahead of a momentarily
    slower consumer without unbounded memory growth; it still blocks
    (backpressures) rather than drops once full.
    """

    def __init__(self, cap, calib, no_imu, queue_size=2):
        super().__init__(daemon=True)
        self.cap = cap
        self.calib = calib
        self.no_imu = no_imu
        self.q: queue.Queue = queue.Queue(maxsize=queue_size)
        self._stop_flag = False
        self.exp_unwrap = TimestampUnwrapper()
        self.imu_unwrap = TimestampUnwrapper()
        self.last_written_t_ext = None

    def stop(self):
        self._stop_flag = True

    def run(self):
        while not self._stop_flag:
            t0 = time.monotonic()
            ret, frame = self.cap.read()
            t1 = time.monotonic()
            if not ret or frame is None:
                continue

            result = decode_frame(frame)
            t2 = time.monotonic()
            if not result.ok:
                continue

            exp_start_ext = self.exp_unwrap.update(result.exp_start_us)
            self.exp_unwrap.update(result.exp_end_us)
            timestamp_sec = exp_start_ext / 1e6

            imu_meas = []
            gyro_mag_now = None
            if not self.no_imu:
                for s in result.imu_samples:
                    if not s.valid:
                        continue
                    if self.calib is not None:
                        s = apply_calibration(s, self.calib)
                    t_ext = self.imu_unwrap.update(s.t_us_raw)
                    if self.last_written_t_ext is not None and t_ext <= self.last_written_t_ext:
                        continue
                    self.last_written_t_ext = t_ext
                    imu_meas.append((
                        t_ext / 1e6,
                        s.ax_mg * MG_TO_MS2, s.ay_mg * MG_TO_MS2, s.az_mg * MG_TO_MS2,
                        s.gx_dps * DPS_TO_RADS, s.gy_dps * DPS_TO_RADS, s.gz_dps * DPS_TO_RADS,
                    ))
                    gyro_mag_now = (s.gx_dps ** 2 + s.gy_dps ** 2 + s.gz_dps ** 2) ** 0.5

            left = frame[:, LEFT_COLS[0]:LEFT_COLS[1]]
            right = frame[:, RIGHT_COLS[0]:RIGHT_COLS[1]]

            item = (timestamp_sec, left, right, imu_meas, gyro_mag_now, t1 - t0, t2 - t1)
            while not self._stop_flag:
                try:
                    self.q.put(item, timeout=0.5)
                    break
                except queue.Full:
                    continue


def main():
    args = parse_args()

    import orbslam3_python as slam_module

    calib = None
    if args.calib and os.path.exists(args.calib):
        calib = load_calibration(args.calib)
        print(f"[calib] loaded {args.calib}")
    else:
        print(f"[calib] no calibration at {args.calib!r}, using raw uncalibrated IMU values")

    cap = open_capture(args)

    if args.warmup_seconds > 0:
        print(f"[camera] warming up {args.warmup_seconds:.1f}s...")
        t0 = time.monotonic()
        while time.monotonic() - t0 < args.warmup_seconds:
            cap.read()

    sensor_type = "STEREO" if args.no_imu else "IMU_STEREO"
    print(f"[slam] initializing ORB_SLAM3 ({sensor_type}, viewer={not args.no_viewer})...")
    slam = slam_module.System(args.vocab, args.settings, sensor_type, not args.no_viewer)

    producer = FrameProducer(cap, calib, args.no_imu)
    producer.start()

    stop = {"flag": False}

    def handle_sigint(signum, frame):
        stop["flag"] = True

    signal.signal(signal.SIGINT, handle_sigint)

    n_frames = 0
    n_tracked = 0
    t_start = time.monotonic()
    last_print = 0.0

    # rolling per-stage timing (ms) -- exponential moving average. read/
    # imu_decode happen concurrently with track now (producer thread vs.
    # this consumer thread), so wall-clock fps can exceed 1000/(read+track)
    # -- that's the pipelining working, not a bug.
    ema_read_ms = ema_decode_ms = ema_track_ms = ema_total_ms = 0.0
    EMA_ALPHA = 0.1

    print("[vio] running, Ctrl+C to stop")
    try:
        while not stop["flag"]:
            try:
                timestamp_sec, left, right, imu_meas, gyro_mag_now, dt_read, dt_decode = producer.q.get(timeout=0.5)
            except queue.Empty:
                continue

            t3 = time.monotonic()
            pose = slam.track_stereo(left, right, timestamp_sec, imu_meas)
            t4 = time.monotonic()
            state = slam.get_tracking_state()
            n_frames += 1
            if pose is not None:
                n_tracked += 1

            ema_read_ms = (1 - EMA_ALPHA) * ema_read_ms + EMA_ALPHA * dt_read * 1000
            ema_decode_ms = (1 - EMA_ALPHA) * ema_decode_ms + EMA_ALPHA * dt_decode * 1000
            ema_track_ms = (1 - EMA_ALPHA) * ema_track_ms + EMA_ALPHA * (t4 - t3) * 1000
            ema_total_ms = (1 - EMA_ALPHA) * ema_total_ms + EMA_ALPHA * (t4 - t3 + dt_read + dt_decode) * 1000

            now = time.monotonic()
            if now - last_print > 0.5:
                last_print = now
                elapsed = now - t_start
                fps = n_frames / elapsed if elapsed > 0 else 0.0
                state_name = TRACKING_STATE_NAMES.get(state, str(state))
                pos_str = ""
                if pose is not None:
                    x, y, z = pose[0, 3], pose[1, 3], pose[2, 3]
                    pos_str = f"  pos=({x:+.2f},{y:+.2f},{z:+.2f})"
                gyro_str = f"  |w|={gyro_mag_now:5.1f}dps" if gyro_mag_now is not None else ""
                timing_str = (f"  [read={ema_read_ms:.0f}ms imu_decode={ema_decode_ms:.0f}ms "
                               f"track={ema_track_ms:.0f}ms serial_sum={ema_total_ms:.0f}ms qsize={producer.q.qsize()}]")
                sys.stdout.write(
                    f"\r[vio] frame {n_frames:6d}  fps~{fps:4.1f}  state={state_name:16s}  "
                    f"tracked {n_tracked}/{n_frames}{pos_str}{gyro_str}{timing_str}   "
                )
                sys.stdout.flush()
    finally:
        print()
        print("[vio] shutting down...")
        producer.stop()
        producer.join(timeout=2.0)
        cap.release()
        slam.shutdown()
        cam_path = f"{args.out_prefix}_CameraTrajectory.txt"
        kf_path = f"{args.out_prefix}_KeyFrameTrajectory.txt"
        slam.save_trajectory(cam_path)
        slam.save_kf_trajectory(kf_path)
        print(f"[vio] saved {cam_path}, {kf_path}")
        print(f"[vio] {n_frames} frames processed, {n_tracked} tracked ({100*n_tracked/max(n_frames,1):.1f}%)")


if __name__ == "__main__":
    main()
