#!/usr/bin/env python3
"""
Record raw frames from a Nori/DECXIN USB3.0 UVC camera on Ubuntu (v4l2, via
OpenCV) as fast as the camera can deliver them. Does NOT decode anything
(no IMU extraction, no image decoding) -- for the "record now, process
later" workflow, that decoding doesn't need to happen in real time at all,
since the IMU/timestamp data is embedded in the pixels and stays there
regardless of when you read it out. See nori_make_euroc_dataset.py for that step (decodes + directly produces an EuRoC dataset in one pass).

Deferring all decoding is what makes this fast: with --fourcc MJPG (the
default), the camera already hands us JPEG-*compressed* bytes over USB.
cap.set(CAP_PROP_CONVERT_RGB, 0) makes cap.read() return those bytes
undecoded, so the entire per-frame capture loop is just "read bytes, write
bytes" -- no JPEG decode (~16ms), no IMU bit-decode (~3ms), no re-encode
(~30-80ms for a naive save). That earlier "decode+save every frame in real
time" design measurably dropped frames and IMU data under load; this one
doesn't have anything slow enough left in the loop to drop.

Usage:
    python3 nori_capture.py --out ./raw_session --seconds 30
    python3 nori_make_euroc_dataset.py --raw-dir ./raw_session --out ./euroc_session

Output layout:
    <out>/images/<frame_idx:06d>.jpg   (raw bytes straight off the camera, unless --no-images)
    <out>/frames.csv                    frame_idx,filename,wall_time_iso
      (wall_time_iso is host arrival time, NOT the camera's own exposure
      timestamp -- we haven't decoded the frame, so we don't know that yet.
      Frame order/frame_idx is what nori_make_euroc_dataset.py uses to reconstruct
      everything else offline.)

Notes:
  - Only --fourcc MJPG gets the zero-decode fast path (needs compressed
    bytes to pass through undecoded). YUYV frames arrive already raw/
    uncompressed, so there's nothing to defer -- they're written as .raw
    (width x height x 2 bytes, YUYV422) instead of .jpg.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import queue
import signal
import sys
import threading
import time

import cv2


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="/dev/video0", help="v4l2 device path or integer index (default: /dev/video0)")
    p.add_argument("--width", type=int, default=4000)
    p.add_argument("--height", type=int, default=1200)
    p.add_argument("--fourcc", default="MJPG", help="capture FOURCC requested from the driver (default MJPG -- "
                                                      "gets the zero-decode fast path, see docstring)")
    p.add_argument("--fps", type=float, default=60.0)
    p.add_argument("--out", default="./raw_capture", help="output directory")
    p.add_argument("--frames", type=int, default=0, help="stop after N frames (0 = unlimited)")
    p.add_argument("--seconds", type=float, default=0.0, help="stop after N seconds (0 = unlimited)")
    p.add_argument("--no-images", action="store_true", help="don't save frame bytes, just count/log frames.csv (mainly for benchmarking)")
    p.add_argument("--warmup-seconds", type=float, default=3.0,
                    help="read and discard frames for this long right after opening the camera, before "
                         "recording starts (default 3s) -- lets auto-exposure/white-balance and the sensor "
                         "settle instead of baking that transient into the start of your recording")
    p.add_argument("--quiet", action="store_true", help="don't print a live status line per frame")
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

    is_mjpg = args.fourcc.upper() == "MJPG"
    if is_mjpg:
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)  # hand back undecoded JPEG bytes

    got_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    got_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    got_fourcc_i = int(cap.get(cv2.CAP_PROP_FOURCC))
    got_fourcc = "".join(chr((got_fourcc_i >> (8 * i)) & 0xFF) for i in range(4))
    got_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"[camera] requested {args.width}x{args.height} {args.fourcc}@{args.fps} "
          f"-> got {got_w}x{got_h} {got_fourcc}@{got_fps}")
    if (got_w, got_h) != (args.width, args.height):
        print("[camera] WARNING: driver did not accept the requested resolution")
    return cap, is_mjpg


class RawGrabber:
    """Background thread: read() as fast as possible, queue raw bytes for
    the main thread to write to disk. At this point there's no slow step
    left (write is <1ms for already-compressed MJPG bytes), so the queue is
    mostly a formality/safety margin against transient disk hiccups, not
    load-bearing the way it was when saving meant re-encoding."""

    def __init__(self, cap, is_mjpg, queue_size=300):
        self.cap = cap
        self.is_mjpg = is_mjpg
        self.q: queue.Queue = queue.Queue(maxsize=queue_size)
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.n_frames = 0
        self.n_dropped = 0

    def start(self):
        self._thread.start()

    def _run(self):
        frame_idx = 0
        while not self._stop:
            ret, raw = self.cap.read()
            if not ret or raw is None:
                continue
            wall_iso = dt.datetime.now().isoformat(timespec="microseconds")
            data = raw.tobytes()
            item = (frame_idx, data, wall_iso)
            try:
                self.q.put_nowait(item)
            except queue.Full:
                try:
                    self.q.get_nowait()
                    self.n_dropped += 1
                except queue.Empty:
                    pass
                try:
                    self.q.put_nowait(item)
                except queue.Full:
                    self.n_dropped += 1
            frame_idx += 1
            self.n_frames = frame_idx

    def stop(self):
        self._stop = True
        self._thread.join(timeout=2.0)


def main():
    args = parse_args()

    out_dir = args.out
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(out_dir, exist_ok=True)
    if not args.no_images:
        os.makedirs(img_dir, exist_ok=True)

    cap, is_mjpg = open_capture(args)
    ext = "jpg" if is_mjpg else "raw"

    if args.warmup_seconds > 0:
        print(f"[camera] warming up for {args.warmup_seconds:.1f}s...")
        t_warmup = time.monotonic()
        n_warmup = 0
        while time.monotonic() - t_warmup < args.warmup_seconds:
            ret, _ = cap.read()
            if ret:
                n_warmup += 1
        print(f"[camera] warmup done ({n_warmup} frames discarded)")

    frames_csv = open(os.path.join(out_dir, "frames.csv"), "w", newline="")
    frames_writer = csv.writer(frames_csv)
    frames_writer.writerow(["frame_idx", "filename", "wall_time_iso"])

    with open(os.path.join(out_dir, "capture_meta.txt"), "w") as f:
        f.write(f"fourcc={args.fourcc}\nwidth={args.width}\nheight={args.height}\nfps={args.fps}\nis_mjpg={is_mjpg}\n")

    grabber = RawGrabber(cap, is_mjpg)
    grabber.start()

    stop = {"flag": False}

    def handle_sigint(signum, frame):
        stop["flag"] = True

    signal.signal(signal.SIGINT, handle_sigint)

    n_written = 0
    t_start = time.monotonic()

    print("[capture] running, press Ctrl+C to stop")
    try:
        while not stop["flag"]:
            try:
                frame_idx, data, wall_iso = grabber.q.get(timeout=0.5)
            except queue.Empty:
                pass
            else:
                filename = ""
                if not args.no_images:
                    filename = f"{frame_idx:06d}.{ext}"
                    with open(os.path.join(img_dir, filename), "wb") as f:
                        f.write(data)
                frames_writer.writerow([frame_idx, filename, wall_iso])
                n_written += 1

            if not args.quiet:
                elapsed = time.monotonic() - t_start
                fps_now = grabber.n_frames / elapsed if elapsed > 0 else 0.0
                sys.stdout.write(
                    f"\r[capture] captured {grabber.n_frames:6d} (fps~{fps_now:5.1f})  "
                    f"written {n_written:6d}  dropped {grabber.n_dropped:5d}   "
                )
                sys.stdout.flush()

            if args.frames and grabber.n_frames >= args.frames:
                break
            if args.seconds and (time.monotonic() - t_start) >= args.seconds:
                break
    finally:
        print()
        grabber.stop()
        print(f"[capture] stopped after {grabber.n_frames} frames captured, {n_written} written "
              f"({grabber.n_dropped} dropped)")
        cap.release()
        frames_csv.close()
        print(f"[capture] now run: python3 nori_make_euroc_dataset.py --raw-dir {out_dir} --out <euroc_dir>")


if __name__ == "__main__":
    main()
