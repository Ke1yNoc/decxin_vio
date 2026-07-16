#!/usr/bin/env python3
"""
One-step, parallel conversion: nori_capture.py's raw output -> EuRoC-format
dataset ready for ORB_SLAM3's stereo_inertial_euroc example. Replaces what
used to be two passes (nori_extract_imu.py, then nori_make_euroc_dataset.py)
-- that design decoded every frame's JPEG twice (once per script) and wrote
lossless PNG for both stereo halves of every frame (~80ms each, 160ms/frame
just for image writing), which is why it was "太慢了". This version:

  - decodes each raw frame exactly once (for both the IMU bit-decode and the
    stereo crop -- no second read-back, no intermediate symlinked directory)
  - defaults to JPEG output instead of PNG (~40ms vs ~80ms per image; pass
    --png if you specifically want lossless -- ORB-SLAM3 doesn't care about
    the file extension, cv::imread handles either)
  - parallelizes the per-frame decode+crop+encode+write work across a
    thread pool (cv2's JPEG/PNG codec calls release the GIL, so this gets
    real multi-core speedup) -- IMU dedup/unwrap still happens in a second,
    fast, strictly-sequential pass afterward, since that part needs
    chronological order and is cheap (no image I/O)

Usage:
    python3 nori_capture.py --out ./raw_session --seconds 30
    python3 nori_make_euroc_dataset.py --raw-dir ./raw_session --out ./euroc_session

Produces:
    <out>/mav0/cam0/data/<timestamp_ns>.jpg   (true left eye, cols [2080:4000))
    <out>/mav0/cam1/data/<timestamp_ns>.jpg   (true right eye, cols [160:2080))
    <out>/mav0/imu0/data.csv                  (EuRoC format: ts_ns,wx,wy,wz,ax,ay,az in rad/s, m/s^2)
    <out>/times.txt                           (one timestamp per line, matches cam0/cam1 filenames)

Then run:
    ./Examples/Stereo-Inertial/stereo_inertial_euroc \\
        Vocabulary/ORBvoc.txt \\
        Nori.yaml \\
        <out> <out>/times.txt

IMU calibration: bias from imu_calib.json (nori_calibrate.py) is subtracted
from every sample by default before it's written -- pass --no-calib to get
raw values instead.

Timestamps: exposure and IMU timestamps come off the same underlying 32-bit
hardware counter (confirmed: IMU sample timestamps cluster right around each
frame's exposure window), so no extra time-alignment between the two
streams is needed -- both just get unwrapped to a monotonic 64-bit
microsecond value and multiplied by 1000 for nanoseconds.
"""

from __future__ import annotations

import argparse
import csv
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from nori_decode import TimestampUnwrapper, apply_calibration, decode_frame, load_calibration

LEFT_COLS = (2080, 4000)   # true left eye  -> EuRoC cam0
RIGHT_COLS = (160, 2080)   # true right eye -> EuRoC cam1

DPS_TO_RADS = np.pi / 180.0
MG_TO_MS2 = 9.80665 / 1000.0


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", required=True, help="output directory from nori_capture.py")
    p.add_argument("--out", required=True, help="output EuRoC-format dataset directory")
    p.add_argument("--png", action="store_true", help="write lossless PNG instead of the default JPEG (~2x slower)")
    p.add_argument("--jpg-quality", type=int, default=95)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 8, help="thread pool size for per-frame decode/encode")
    p.add_argument("--calib", default="imu_calib.json",
                    help="IMU bias calibration JSON from nori_calibrate.py, subtracted from every sample before "
                         "writing data.csv (default: imu_calib.json in the cwd, if present -- pass --no-calib to "
                         "skip, e.g. if you're recording specifically to redo the calibration itself)")
    p.add_argument("--no-calib", action="store_true", help="write raw, uncalibrated IMU values (overrides --calib)")
    return p.parse_args()


def process_one_frame(args_tuple):
    """Runs in a worker thread: decode the raw frame once, extract IMU +
    exposure timestamps from it, crop stereo halves, encode to bytes (not
    written to disk yet -- that stays in the caller so file naming, which
    needs the decoded exp_start_us, is decided in one place)."""
    frame_idx, src_path, ext_hint, image_format, jpg_quality = args_tuple

    if ext_hint == "jpg":
        frame = cv2.imread(src_path, cv2.IMREAD_COLOR)
    else:
        raise ValueError(f"unsupported raw format {ext_hint!r} (YUYV raw capture isn't wired up here yet)")

    if frame is None:
        return (frame_idx, None, None, None)

    result = decode_frame(frame)
    if not result.ok:
        return (frame_idx, result, None, None)

    left = frame[:, LEFT_COLS[0]:LEFT_COLS[1]]
    right = frame[:, RIGHT_COLS[0]:RIGHT_COLS[1]]
    if image_format == "png":
        ok_l, buf_l = cv2.imencode(".png", left)
        ok_r, buf_r = cv2.imencode(".png", right)
    else:
        params = [cv2.IMWRITE_JPEG_QUALITY, jpg_quality]
        ok_l, buf_l = cv2.imencode(".jpg", left, params)
        ok_r, buf_r = cv2.imencode(".jpg", right, params)
    if not (ok_l and ok_r):
        return (frame_idx, result, None, None)

    return (frame_idx, result, buf_l.tobytes(), buf_r.tobytes())


def main():
    args = parse_args()
    img_ext = "png" if args.png else "jpg"
    image_format = "png" if args.png else "jpg"

    calib = None
    if not args.no_calib and args.calib and os.path.exists(args.calib):
        calib = load_calibration(args.calib)
        print(f"[dataset] applying IMU bias calibration from {args.calib}")
    elif not args.no_calib:
        print(f"[dataset] WARNING: no calibration file at {args.calib!r} -- writing raw, uncalibrated IMU values "
              f"(run nori_calibrate.py first, or pass --no-calib to silence this)")

    src_img_dir = os.path.join(args.raw_dir, "images")
    with open(os.path.join(args.raw_dir, "frames.csv"), newline="") as f:
        rows = list(csv.DictReader(f))

    cam0_dir = os.path.join(args.out, "mav0", "cam0", "data")
    cam1_dir = os.path.join(args.out, "mav0", "cam1", "data")
    imu_dir = os.path.join(args.out, "mav0", "imu0")
    os.makedirs(cam0_dir, exist_ok=True)
    os.makedirs(cam1_dir, exist_ok=True)
    os.makedirs(imu_dir, exist_ok=True)

    tasks = []
    for row in rows:
        filename = row["filename"]
        if not filename:
            continue
        src_path = os.path.join(src_img_dir, filename)
        raw_ext = filename.rsplit(".", 1)[-1]
        tasks.append((int(row["frame_idx"]), src_path, raw_ext, image_format, args.jpg_quality))

    print(f"[dataset] processing {len(tasks)} frames with {args.workers} worker threads "
          f"(decode once, crop, encode {image_format})...")

    exp_unwrap = TimestampUnwrapper()
    imu_unwrap = TimestampUnwrapper()
    last_written_t_ext = None

    timestamps_ns = []
    imu_rows = []
    n_ok = n_skipped = n_imu = n_imu_dupes = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (frame_idx, result, buf_l, buf_r) in enumerate(pool.map(process_one_frame, tasks)):
            if result is None or not result.ok or buf_l is None:
                n_skipped += 1
                continue

            exp_start_ext = exp_unwrap.update(result.exp_start_us)
            exp_unwrap.update(result.exp_end_us)  # keep the unwrapper's clock advancing correctly
            ts_ns = int(round(exp_start_ext * 1000))

            with open(os.path.join(cam0_dir, f"{ts_ns}.{img_ext}"), "wb") as f:
                f.write(buf_l)
            with open(os.path.join(cam1_dir, f"{ts_ns}.{img_ext}"), "wb") as f:
                f.write(buf_r)
            timestamps_ns.append(ts_ns)
            n_ok += 1

            for s in result.imu_samples:
                if not s.valid:
                    continue
                if calib is not None:
                    s = apply_calibration(s, calib)
                t_ext = imu_unwrap.update(s.t_us_raw)
                if last_written_t_ext is not None and t_ext <= last_written_t_ext:
                    n_imu_dupes += 1
                    continue
                last_written_t_ext = t_ext
                ts_ns_imu = int(round(t_ext * 1000))
                imu_rows.append((
                    ts_ns_imu,
                    s.gx_dps * DPS_TO_RADS, s.gy_dps * DPS_TO_RADS, s.gz_dps * DPS_TO_RADS,
                    s.ax_mg * MG_TO_MS2, s.ay_mg * MG_TO_MS2, s.az_mg * MG_TO_MS2,
                ))
                n_imu += 1

            if (i + 1) % 100 == 0:
                print(f"\r[dataset] {i+1}/{len(tasks)} frames  images_ok={n_ok}  imu={n_imu}   ", end="")

    print()
    with open(os.path.join(args.out, "times.txt"), "w") as f:
        for ts in timestamps_ns:  # already chronological, frames processed in submission order via pool.map
            f.write(f"{ts}\n")

    with open(os.path.join(imu_dir, "data.csv"), "w", newline="") as f:
        f.write("#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
                "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n")
        w = csv.writer(f)
        for r in imu_rows:
            w.writerow([r[0], f"{r[1]:.9f}", f"{r[2]:.9f}", f"{r[3]:.9f}",
                        f"{r[4]:.9f}", f"{r[5]:.9f}", f"{r[6]:.9f}"])

    print(f"[dataset] images: {n_ok} written, {n_skipped} skipped (decode failed)")
    print(f"[dataset] IMU samples: {n_imu} ({n_imu_dupes} cross-frame duplicates skipped)")
    if timestamps_ns and imu_rows:
        img_span = (timestamps_ns[0], timestamps_ns[-1])
        imu_span = (imu_rows[0][0], imu_rows[-1][0])
        print(f"[dataset] image ts range:  {img_span[0]} .. {img_span[1]}")
        print(f"[dataset] imu   ts range:  {imu_span[0]} .. {imu_span[1]}")
        if imu_span[0] > img_span[0] or imu_span[1] < img_span[1]:
            print("[dataset] WARNING: IMU timestamps don't fully cover the image timestamp range -- "
                  "ORB-SLAM3 needs IMU data bracketing every frame, trim the ends of your sequence if this causes issues")
    print(f"[dataset] wrote {args.out}")


if __name__ == "__main__":
    main()
