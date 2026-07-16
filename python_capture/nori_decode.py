"""
Nori 3D Camera - embedded timestamp/IMU decoder.

Python port of the vendor's C++ demo:
  时间戳IMU解码/TimeStamp_Data_Decode_DemoCode_V010002/TST_3D_Cam_Image_Decode/icm_decode.cpp
  .../inc/icm42688_decode.h

Every captured frame is [valid image] + [encoding area]. The encoding area is
a strip of the frame where each bit is drawn as an 8x8 pixel block (gray <=50
-> bit 0, gray in (60,220) -> bit 1, gray > 210 -> blank/padding used for row
alignment). The strip carries 12 groups x 16 bytes:

  group 0            : 8B header (protocol type + up to 5 device slots with
                        their type/size) + 4B exposure-start us + 4B exposure-end us
  group 1..N          : one slot per device, e.g. ICM42688 IMU sample =
                        4B timestamp(us) + 6x int16 (AccX,Y,Z, GyroX,Y,Z)

All on-wire multi-byte integers are big-endian. Both the exposure-start/end
timestamps and the per-IMU-sample "uTime" are plain 32-bit microsecond
counters, wrapping every 2**32 us (~71.58 minutes) -- confirmed by compiling
and running the vendor's own icm_decode.cpp natively and diffing its output
against this module, field by field, on the same captured frame.

This module only does pixel -> struct decoding. It does not touch the camera;
see nori_capture.py for that.

History: an earlier version of decode_frame had an off-by-one in the
line-stepping loop (incrementing before checking the break condition, where
the reference C++ `for(;;lineIndex++){...break;}` only increments when the
iteration does NOT break) that shifted every group after group 0 by one
image line (8 rows = 2 bytes). That silently fed the wrong two bytes into
every field from group 1 onward -- in particular, ICM42688 gz ended up
reading the upper 16 bits of the next group's timestamp instead of the real
gyro Z register, which is why it drifted in a suspiciously regular,
staircase-shaped way (ticking by exactly 1 count every time that timestamp's
lower half wrapped, i.e. every 65536us) instead of looking like ordinary
gyro noise. That's also why an earlier version of this docstring claimed
uTime was Q16.16 fixed-point -- that was curve-fitting a real pattern in
corrupted data, not a real hardware format. Caught by compiling the vendor's
actual icm_decode.cpp locally and diffing its output against this module's,
byte for byte, on the same frame -- worth doing again if anything here still
looks physically implausible.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

# ---- accel/gyro full-scale selectors (same values as icm42688_decode.h) ----
AFS_2G, AFS_4G, AFS_8G, AFS_16G = 0x03, 0x02, 0x01, 0x00
GFS_2000DPS, GFS_1000DPS, GFS_500DPS, GFS_250DPS = 0x00, 0x01, 0x02, 0x03
GFS_125DPS, GFS_62_5DPS, GFS_31_25DPS, GFS_15_125DPS = 0x04, 0x05, 0x06, 0x07

_ACC_SCALE_MG = {AFS_2G: 2000.0, AFS_4G: 4000.0, AFS_8G: 8000.0, AFS_16G: 16000.0}
_GYRO_SCALE_DPS = {
    GFS_2000DPS: 2000.0, GFS_1000DPS: 1000.0, GFS_500DPS: 500.0, GFS_250DPS: 250.0,
    GFS_125DPS: 125.0, GFS_62_5DPS: 62.5, GFS_31_25DPS: 31.25, GFS_15_125DPS: 15.125,
}

DEV_ICM42688 = 1

D_GROUP_DT_SIZE = 16  # bytes per group
CODE_H = 8            # pixels per bit, horizontally
CODE_V = 8             # image rows per encoded row-sample
VAL_BLACK = 50         # gray <= this -> bit 0 (thresholded as sum of two pixels below)
VAL_WHITE = 220        # gray >= this -> bit 1 threshold / blank marker
START_ROW_OFFSET = 3   # demo: first coding row is height-3 (vendor says calibrated to a [3-5] range per unit)


def accel_sensitivity_mg(ascale: int) -> float:
    return _ACC_SCALE_MG.get(ascale, 4000.0) / 32768.0


def gyro_sensitivity_dps(gscale: int) -> float:
    return _GYRO_SCALE_DPS.get(gscale, 1000.0) / 32768.0


@dataclass
class ImuSample:
    t_us_raw: int       # raw 32-bit register, plain microseconds, wraps every 2**32 us
    t_us: float         # same value as t_us_raw, as a float (kept for API symmetry)
    ax_mg: float
    ay_mg: float
    az_mg: float
    gx_dps: float
    gy_dps: float
    gz_dps: float
    valid: bool = True  # False if sensor reported its error pattern


@dataclass
class ImuCalibration:
    """Static (one-orientation, stationary) bias offsets -- see nori_calibrate.py.

    The vendor confirmed this specific sensor ships with no factory
    calibration, so gyro bias in particular can be several dps and drifts
    with self-heating after power-up. This is a plain per-axis additive
    offset, not a full scale/cross-axis calibration -- good enough to zero
    out a stationary gyro and correct accelerometer magnitude to 1g, not a
    substitute for a proper multi-orientation calibration if you need that.
    """

    ax_bias_mg: float = 0.0
    ay_bias_mg: float = 0.0
    az_bias_mg: float = 0.0
    gx_bias_dps: float = 0.0
    gy_bias_dps: float = 0.0
    gz_bias_dps: float = 0.0


def load_calibration(path: str) -> ImuCalibration:
    import json
    with open(path) as f:
        d = json.load(f)
    return ImuCalibration(**{k: d[k] for k in ImuCalibration.__dataclass_fields__ if k in d})


def save_calibration(path: str, calib: ImuCalibration, extra_meta: dict | None = None) -> None:
    import json
    d = {**calib.__dict__, **(extra_meta or {})}
    with open(path, "w") as f:
        json.dump(d, f, indent=2)


def apply_calibration(sample: ImuSample, calib: ImuCalibration) -> ImuSample:
    if not sample.valid:
        return sample
    return ImuSample(
        t_us_raw=sample.t_us_raw,
        t_us=sample.t_us,
        ax_mg=sample.ax_mg - calib.ax_bias_mg,
        ay_mg=sample.ay_mg - calib.ay_bias_mg,
        az_mg=sample.az_mg - calib.az_bias_mg,
        gx_dps=sample.gx_dps - calib.gx_bias_dps,
        gy_dps=sample.gy_dps - calib.gy_bias_dps,
        gz_dps=sample.gz_dps - calib.gz_bias_dps,
        valid=True,
    )


@dataclass
class FrameDecodeResult:
    ok: bool                       # False if even the header failed to decode
    proto_type: int = 0
    device_type: list = field(default_factory=list)   # up to 5 slots
    device_size: list = field(default_factory=list)   # groups used by each slot
    exp_start_us: int = 0           # raw 32-bit exposure-start timestamp
    exp_end_us: int = 0             # raw 32-bit exposure-end timestamp
    imu_samples: list = field(default_factory=list)    # list[ImuSample], IMU slot only
    groups_decoded: int = 0
    groups_expected: int = 0


def _line_decode(px_row: np.ndarray, code_h: int = CODE_H) -> bytes:
    """Decode one encoded pixel row into bytes.

    px_row: 1-D array of the "center" channel (green) values for one image
    row, already in the vendor's bottom-up row convention (see decode_frame).
    Mirrors F_LineDecode() in icm_decode.cpp.
    """
    width = px_row.shape[0]
    if width < 4:
        return b""

    # Row must start with 4 bright/white alignment pixels or it's not a valid
    # encoded row (e.g. it's genuine picture content).
    if not (px_row[0] > VAL_WHITE and px_row[1] > VAL_WHITE and
            px_row[2] > VAL_WHITE and px_row[3] > VAL_WHITE):
        return b""

    # find where the encoding pattern starts (first non-white pixel), then
    # step half a bit-cell in, same as the C code.
    dark = np.nonzero(px_row < VAL_WHITE)[0]
    if dark.size == 0:
        return b""
    ind = int(dark[0]) + (code_h >> 1)

    bits = []
    while ind < width - 1:
        v = int(px_row[ind]) + int(px_row[ind + 1])
        if v < (VAL_BLACK << 1):
            bits.append(0)
        elif v < (VAL_WHITE << 1):
            bits.append(1)
        else:
            break
        ind += code_h

    nbytes = len(bits) // 8
    if nbytes == 0:
        return b""
    out = bytearray(nbytes)
    for i in range(nbytes):
        b = 0
        for k in range(8):
            b |= bits[i * 8 + k] << k
        out[i] = b
    return bytes(out)


def _parse_group0(g0: bytes):
    proto = g0[0] >> 4
    dtype = [0] * 5
    dsize = [0] * 5
    dtype[0] = ((g0[0] & 0x0F) << 4) | ((g0[1] & 0xF0) >> 4)
    dsize[0] = g0[1] & 0x0F
    dtype[1] = g0[2]
    dsize[1] = g0[3] >> 4
    dtype[2] = ((g0[3] & 0x0F) << 4) | ((g0[4] & 0xF0) >> 4)
    dsize[2] = g0[4] & 0x0F
    dtype[3] = g0[5]
    dsize[3] = g0[6] >> 4
    dtype[4] = ((g0[6] & 0x0F) << 4) | ((g0[7] & 0xF0) >> 4)
    dsize[4] = g0[7] & 0x0F
    exp_start = struct.unpack(">I", g0[8:12])[0]
    exp_end = struct.unpack(">I", g0[12:16])[0]
    return proto, dtype, dsize, exp_start, exp_end


def _parse_icm42688(chunk: bytes, ascale: int, gscale: int) -> ImuSample:
    t_us_raw = struct.unpack(">I", chunk[0:4])[0]
    t_us = float(t_us_raw)  # plain microseconds, confirmed against the vendor's own demo
    ax, ay, az, gx, gy, gz = struct.unpack(">6h", chunk[4:16])

    # vendor error pattern: clear everything except the timestamp
    if (ax == -1 and ay == -1 and az == -1) or gx == -32768:
        return ImuSample(t_us_raw, t_us, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, valid=False)

    a_s = accel_sensitivity_mg(ascale)
    g_s = gyro_sensitivity_dps(gscale)
    return ImuSample(t_us_raw, t_us, ax * a_s, ay * a_s, az * a_s, gx * g_s, gy * g_s, gz * g_s, valid=True)


def decode_frame(
    frame_bgr: np.ndarray,
    ascale: int = AFS_4G,
    gscale: int = GFS_1000DPS,
    start_row_offset: int = START_ROW_OFFSET,
    max_groups: int = 12,
) -> FrameDecodeResult:
    """Decode header + IMU samples out of one captured frame.

    frame_bgr: HxWx3 uint8 array as returned by cv2.VideoCapture.read() /
    cv2.imread() -- standard top-down (row 0 = top of scene), BGR channel
    order. The vendor's algorithm was written against bottom-up BMP pixel
    data, so we flip vertically once up front and otherwise decode exactly
    like the reference C++ code.
    """
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
        return FrameDecodeResult(ok=False)

    bmp_order = frame_bgr[::-1]  # row 0 becomes bottom-of-scene, like a BMP
    height, width, _ = bmp_order.shape
    green = bmp_order[:, :, 1].astype(np.int32)  # "center" channel, matches ucind=colorSize>>1

    start_row = height - start_row_offset

    def decode_at(row_index: int) -> bytes:
        if row_index < 0 or row_index > height - 1:
            return b""
        return _line_decode(green[row_index])

    # pass 1: gather group 0 (16 bytes: header + exposure timestamps)
    #
    # NOTE on the loop shape: the reference C++ is `for (; lineIndex < target;
    # lineIndex++) { ...; if (done) break; }` -- a plain C for-loop's
    # increment only runs when the iteration falls through to the next lap,
    # NOT when it breaks. Mirror that exactly (increment as the *last* thing,
    # skipped on break) -- incrementing before the break check, like an
    # earlier version of this function did, leaves line_index one too high
    # after breaking, which shifts every subsequent group's row alignment by
    # one line (8 image rows = 2 bytes) and silently corrupts every field
    # after group 0. Confirmed against the vendor's own compiled C++ demo.
    buf = bytearray()
    line_index = 0
    target = D_GROUP_DT_SIZE
    while line_index < target:
        row_index = start_row - line_index * CODE_V
        if row_index < 0 or row_index > height:
            break
        buf += decode_at(row_index)
        if len(buf) >= target:
            break
        line_index += 1

    if len(buf) < D_GROUP_DT_SIZE:
        return FrameDecodeResult(ok=False, groups_decoded=0, groups_expected=1)

    proto, dtype, dsize, exp_start, exp_end = _parse_group0(bytes(buf[:16]))
    groups_expected = 1 + sum(dsize)
    target = D_GROUP_DT_SIZE * groups_expected

    # pass 2: gather the remaining groups (C: `for (lineIndex++; lineIndex < target; lineIndex++)`)
    line_index += 1
    while line_index < target:
        row_index = start_row - line_index * CODE_V
        if row_index < 0 or row_index > height:
            break
        buf += decode_at(row_index)
        if len(buf) >= target:
            break
        line_index += 1

    groups_decoded = len(buf) // D_GROUP_DT_SIZE

    result = FrameDecodeResult(
        ok=True,
        proto_type=proto,
        device_type=dtype,
        device_size=dsize,
        exp_start_us=exp_start,
        exp_end_us=exp_end,
        groups_decoded=groups_decoded,
        groups_expected=groups_expected,
    )

    # walk the device slots exactly like F_Group_Dev_Analysis in the demo
    group_index = 1
    for slot in range(5):
        dev = dtype[slot]
        count = dsize[slot]
        for i in range(count):
            g = group_index + i
            if g >= groups_decoded:
                break
            chunk = bytes(buf[g * D_GROUP_DT_SIZE:(g + 1) * D_GROUP_DT_SIZE])
            if len(chunk) < D_GROUP_DT_SIZE:
                break
            if dev == DEV_ICM42688:
                result.imu_samples.append(_parse_icm42688(chunk, ascale, gscale))
            # unknown device types are skipped (add more `elif dev == ...` as needed)
        group_index += count

    return result


class TimestampUnwrapper:
    """Extends a wrapping 32-bit microsecond counter to a monotonic 64-bit one.

    Feed raw values *in chronological order*. Uses the standard half-range
    trick: a backward jump bigger than 2**31 us (~35.8 min) is treated as a
    wrap-around, not real time travel. Consecutive calls need to be closer
    together than that for this to work, which holds for both the per-frame
    exposure clock and the IMU sample clock (both plain us, wrap every 2**32
    us / ~71.58 min) in normal operation.
    """

    def __init__(self):
        self._last_raw = None
        self._epoch = 0

    def update(self, raw_us: int) -> int:
        raw_us &= 0xFFFFFFFF
        if self._last_raw is not None:
            if raw_us < self._last_raw - (1 << 31):
                self._epoch += 1
            elif raw_us > self._last_raw + (1 << 31):
                self._epoch -= 1
        self._last_raw = raw_us
        return self._epoch * (1 << 32) + raw_us


if __name__ == "__main__":
    # Quick self-test against the vendor's own sample BMP, so you can diff
    # this against the Windows demo's console output:
    #   python3 nori_decode.py "/path/to/4000x1200_0_0_10.bmp"
    import sys
    import cv2

    path = sys.argv[1] if len(sys.argv) > 1 else (
        "/home/ubuntu/dexcin/时间戳IMU解码/TimeStamp_Data_Decode_DemoCode_V010002/"
        "TST_3D_Cam_Image_Decode/4000x1200_0_0_10.bmp"
    )
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        print(f"failed to read {path}")
        sys.exit(1)

    r = decode_frame(img)
    print(f"ok={r.ok} proto={r.proto_type} device_type={r.device_type} device_size={r.device_size}")
    print(f"groups_decoded={r.groups_decoded}/{r.groups_expected}")
    print(f"exposure start={r.exp_start_us}us end={r.exp_end_us}us dur={r.exp_end_us - r.exp_start_us}us")
    for i, s in enumerate(r.imu_samples):
        print(f"  imu[{i}] t={s.t_us:.1f}us (raw={s.t_us_raw}) valid={s.valid} "
              f"acc(mg)=({s.ax_mg:.2f},{s.ay_mg:.2f},{s.az_mg:.2f}) "
              f"gyro(dps)=({s.gx_dps:.2f},{s.gy_dps:.2f},{s.gz_dps:.2f})")
    if len(r.imu_samples) >= 2:
        dt_us = r.imu_samples[1].t_us - r.imu_samples[0].t_us
        print(f"(imu[1].t_us - imu[0].t_us = {dt_us:.1f}us)")
    print("\nCross-check this against the vendor's own C++ demo, e.g. by compiling "
          "icm_decode.cpp natively (fopen_s->fopen, drop system(\"pause\")) and running "
          "it on the same file -- field values and 'sampling time' should match exactly.")
