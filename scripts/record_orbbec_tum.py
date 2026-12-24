#!/usr/bin/env python3
# Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
"""Record an Orbbec RGB-D camera (OrbbecSDK v1) to TUM RGB-D format + rig_orbbec.yaml.

Works out-of-the-box on Windows (OrbbecSDK.dll) and Linux (libOrbbecSDK.so) using ctypes + OpenCV.

Usage:
  python myvo/scripts/record_orbbec_tum.py -o recordings/room_loop
  # Keys in preview window: R start/stop recording, Q / ESC quit.
  # Add --auto to start recording immediately; --headless --max-frames 300 for scripted capture.
"""
import argparse
import ctypes
from ctypes import c_bool, c_char_p, c_float, c_int, c_int16, c_uint32, c_uint64, c_void_p, POINTER, Structure, byref
import datetime
import os
from pathlib import Path
import queue
import sys
import threading
import time

import cv2
import numpy as np

OB_SENSOR_COLOR = 2
OB_SENSOR_DEPTH = 3

OB_FORMAT_YUYV = 0
OB_FORMAT_UYVY = 2
OB_FORMAT_MJPG = 5
OB_FORMAT_Y16 = 8
OB_FORMAT_RGB = 22
OB_FORMAT_BGR = 23

ALIGN_DISABLE = 0
ALIGN_D2C_HW_MODE = 1
ALIGN_D2C_SW_MODE = 2


class OBCameraIntrinsic(Structure):
    _fields_ = [
        ("fx", c_float),
        ("fy", c_float),
        ("cx", c_float),
        ("cy", c_float),
        ("width", c_int16),
        ("height", c_int16),
    ]


class OBCameraDistortion(Structure):
    _fields_ = [
        ("k1", c_float),
        ("k2", c_float),
        ("k3", c_float),
        ("k4", c_float),
        ("k5", c_float),
        ("k6", c_float),
        ("p1", c_float),
        ("p2", c_float),
    ]


class OBD2CTransform(Structure):
    _fields_ = [("rot", c_float * 9), ("trans", c_float * 3)]


class OBCameraParam(Structure):
    _fields_ = [
        ("depthIntrinsic", OBCameraIntrinsic),
        ("rgbIntrinsic", OBCameraIntrinsic),
        ("depthDistortion", OBCameraDistortion),
        ("rgbDistortion", OBCameraDistortion),
        ("transform", OBD2CTransform),
        ("isMirrored", c_bool),
    ]


def find_sdk_lib(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
        raise FileNotFoundError(f"OrbbecSDK library not found: {p}")
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "third_party/orbbec/sdk/OrbbecSDK_v1.10.37/SDK/lib/OrbbecSDK.dll",
        repo_root / "third_party/orbbec/sdk/OrbbecSDK_v1.10.37/Example/bin/OrbbecSDK.dll",
        Path.home() / "orbbec_sdk/OrbbecSDK_v1.10.37/SDK/lib/libOrbbecSDK.so",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError("Could not locate OrbbecSDK.dll / libOrbbecSDK.so; pass --sdk-lib PATH")


def load_orbbec(lib_path: Path):
    if sys.platform == "win32":
        os.add_dll_directory(str(lib_path.parent))
    lib = ctypes.CDLL(str(lib_path))

    lib.ob_error_message.argtypes = [c_void_p]
    lib.ob_error_message.restype = c_char_p
    lib.ob_delete_error.argtypes = [c_void_p]

    lib.ob_create_pipeline.argtypes = [POINTER(c_void_p)]
    lib.ob_create_pipeline.restype = c_void_p
    lib.ob_delete_pipeline.argtypes = [c_void_p, POINTER(c_void_p)]
    lib.ob_pipeline_start_with_config.argtypes = [c_void_p, c_void_p, POINTER(c_void_p)]
    lib.ob_pipeline_stop.argtypes = [c_void_p, POINTER(c_void_p)]
    lib.ob_pipeline_wait_for_frameset.argtypes = [c_void_p, c_uint32, POINTER(c_void_p)]
    lib.ob_pipeline_wait_for_frameset.restype = c_void_p
    lib.ob_pipeline_get_stream_profile_list.argtypes = [c_void_p, c_int, POINTER(c_void_p)]
    lib.ob_pipeline_get_stream_profile_list.restype = c_void_p
    lib.ob_pipeline_enable_frame_sync.argtypes = [c_void_p, POINTER(c_void_p)]
    lib.ob_pipeline_get_camera_param.argtypes = [c_void_p, POINTER(c_void_p)]
    lib.ob_pipeline_get_camera_param.restype = OBCameraParam

    lib.ob_create_config.argtypes = [POINTER(c_void_p)]
    lib.ob_create_config.restype = c_void_p
    lib.ob_delete_config.argtypes = [c_void_p, POINTER(c_void_p)]
    lib.ob_config_enable_stream.argtypes = [c_void_p, c_void_p, POINTER(c_void_p)]
    lib.ob_config_set_align_mode.argtypes = [c_void_p, c_int, POINTER(c_void_p)]

    lib.ob_stream_profile_list_get_video_stream_profile.argtypes = [
        c_void_p, c_int, c_int, c_int, c_int, POINTER(c_void_p)
    ]
    lib.ob_stream_profile_list_get_video_stream_profile.restype = c_void_p
    lib.ob_stream_profile_list_get_profile.argtypes = [c_void_p, c_int, POINTER(c_void_p)]
    lib.ob_stream_profile_list_get_profile.restype = c_void_p
    lib.ob_delete_stream_profile_list.argtypes = [c_void_p, POINTER(c_void_p)]
    lib.ob_delete_stream_profile.argtypes = [c_void_p, POINTER(c_void_p)]

    lib.ob_frameset_color_frame.argtypes = [c_void_p, POINTER(c_void_p)]
    lib.ob_frameset_color_frame.restype = c_void_p
    lib.ob_frameset_depth_frame.argtypes = [c_void_p, POINTER(c_void_p)]
    lib.ob_frameset_depth_frame.restype = c_void_p
    lib.ob_frame_format.argtypes = [c_void_p, POINTER(c_void_p)]
    lib.ob_frame_format.restype = c_int
    lib.ob_frame_time_stamp_us.argtypes = [c_void_p, POINTER(c_void_p)]
    lib.ob_frame_time_stamp_us.restype = c_uint64
    lib.ob_frame_data.argtypes = [c_void_p, POINTER(c_void_p)]
    lib.ob_frame_data.restype = c_void_p
    lib.ob_frame_data_size.argtypes = [c_void_p, POINTER(c_void_p)]
    lib.ob_frame_data_size.restype = c_uint32
    lib.ob_video_frame_width.argtypes = [c_void_p, POINTER(c_void_p)]
    lib.ob_video_frame_width.restype = c_uint32
    lib.ob_video_frame_height.argtypes = [c_void_p, POINTER(c_void_p)]
    lib.ob_video_frame_height.restype = c_uint32
    lib.ob_depth_frame_get_value_scale.argtypes = [c_void_p, POINTER(c_void_p)]
    lib.ob_depth_frame_get_value_scale.restype = c_float
    lib.ob_delete_frame.argtypes = [c_void_p, POINTER(c_void_p)]
    return lib


def check_err(lib, err, context=""):
    if err.value:
        msg = lib.ob_error_message(err).decode("utf-8", errors="replace")
        lib.ob_delete_error(err)
        raise RuntimeError(f"OrbbecSDK error ({context}): {msg}")


def clear_err(lib, err):
    if err.value:
        lib.ob_delete_error(err)
        err.value = None


def pick_profile(lib, profile_list, w, h, fps, formats):
    err = c_void_p()
    for fmt in formats:
        p = lib.ob_stream_profile_list_get_video_stream_profile(profile_list, w, h, fmt, fps, byref(err))
        if not err.value and p:
            return p
        clear_err(lib, err)
    for fmt in formats:
        p = lib.ob_stream_profile_list_get_video_stream_profile(profile_list, w, h, fmt, 0, byref(err))
        if not err.value and p:
            return p
        clear_err(lib, err)
    p = lib.ob_stream_profile_list_get_profile(profile_list, 0, byref(err))
    check_err(lib, err, "get_default_profile")
    return p


def decode_color(fmt, ptr, size, w, h):
    buf = (ctypes.c_uint8 * size).from_address(ptr)
    arr = np.ctypeslib.as_array(buf)
    if fmt == OB_FORMAT_BGR:
        return arr.reshape((h, w, 3)).copy()
    if fmt == OB_FORMAT_RGB:
        return cv2.cvtColor(arr.reshape((h, w, 3)), cv2.COLOR_RGB2BGR)
    if fmt == OB_FORMAT_MJPG:
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if fmt == OB_FORMAT_YUYV:
        return cv2.cvtColor(arr.reshape((h, w, 2)), cv2.COLOR_YUV2BGR_YUYV)
    if fmt == OB_FORMAT_UYVY:
        return cv2.cvtColor(arr.reshape((h, w, 2)), cv2.COLOR_YUV2BGR_UYVY)
    raise RuntimeError(f"Unsupported color format id: {fmt}")


def write_rig_yaml(path: Path, param: OBCameraParam, w: int, h: int, depth_scale_m: float):
    ci = param.rgbIntrinsic
    cd = param.rgbDistortion
    width = int(ci.width) if ci.width > 0 else w
    height = int(ci.height) if ci.height > 0 else h
    text = f"""version: 1
rig_name: orbbec_gemini_pro
cameras:
  color:
    model: pinhole_radtan
    resolution: [{width}, {height}]
    K: [{ci.fx:.6f}, {ci.fy:.6f}, {ci.cx:.6f}, {ci.cy:.6f}]
    D: [{cd.k1:.6f}, {cd.k2:.6f}, {cd.p1:.6f}, {cd.p2:.6f}, {cd.k3:.6f}]
    rolling_shutter: true
    readout_s: 0.0
    source: OrbbecSDK factory intrinsics
depth:
  registered_to: color
  scale: {depth_scale_m:.6f}
  range: [0.15, 6.0]
  noise: {{ a: 0.0015, b: 0.0020 }}
  source: OrbbecSDK factory depth scale
"""
    path.write_text(text, encoding="utf-8")


class AsyncTumWriter:
    def __init__(self, out_dir: Path, num_workers: int = 3):
        self.out_dir = out_dir
        self.rgb_dir = out_dir / "rgb"
        self.depth_dir = out_dir / "depth"
        self.rgb_dir.mkdir(parents=True, exist_ok=True)
        self.depth_dir.mkdir(parents=True, exist_ok=True)
        self.rgb_txt = (out_dir / "rgb.txt").open("w", encoding="utf-8", newline="\n")
        self.depth_txt = (out_dir / "depth.txt").open("w", encoding="utf-8", newline="\n")
        self.rgb_txt.write("# color images\n# timestamp filename\n")
        self.depth_txt.write("# depth maps\n# timestamp filename\n")
        self.q: queue.Queue = queue.Queue(maxsize=240)
        self._lock = threading.Lock()
        self.written = 0
        self.dropped = 0
        self._threads = []
        for _ in range(max(num_workers, 1)):
            t = threading.Thread(target=self._run, daemon=True)
            t.start()
            self._threads.append(t)

    def push(self, ts_ns: int, bgr: np.ndarray, depth: np.ndarray):
        stamp = f"{ts_ns // 1_000_000_000}.{ts_ns % 1_000_000_000:09d}"
        try:
            self.q.put_nowait((stamp, bgr, depth))
        except queue.Full:
            self.dropped += 1
            return
        # Write index lines in strict arrival order.
        self.rgb_txt.write(f"{stamp} rgb/{stamp}.jpg\n")
        self.depth_txt.write(f"{stamp} depth/{stamp}.png\n")

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                break
            stamp, bgr, depth = item
            cv2.imwrite(str(self.rgb_dir / f"{stamp}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(self.depth_dir / f"{stamp}.png"), depth, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            with self._lock:
                self.written += 1

    def close(self):
        for _ in self._threads:
            self.q.put(None)
        for t in self._threads:
            t.join()
        self.rgb_txt.close()
        self.depth_txt.close()


def main():
    parser = argparse.ArgumentParser(description="Record Orbbec RGB-D camera to TUM format.")
    default_out = f"recordings/orbbec_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    parser.add_argument("-o", "--out", default=default_out, help="Output directory (TUM layout)")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--sdk-lib", default=None, help="Explicit path to OrbbecSDK.dll / libOrbbecSDK.so")
    parser.add_argument("--auto", action="store_true", help="Start recording immediately")
    parser.add_argument("--headless", action="store_true", help="No preview window (implies --auto)")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N recorded frames (0 = unlimited)")
    args = parser.parse_args()
    if args.headless:
        args.auto = True

    lib_path = find_sdk_lib(args.sdk_lib)
    lib = load_orbbec(lib_path)
    err = c_void_p()

    pipe = lib.ob_create_pipeline(byref(err))
    check_err(lib, err, "create_pipeline")
    cfg = lib.ob_create_config(byref(err))
    check_err(lib, err, "create_config")

    color_list = lib.ob_pipeline_get_stream_profile_list(pipe, OB_SENSOR_COLOR, byref(err))
    check_err(lib, err, "color_profiles")
    color_prof = pick_profile(lib, color_list, args.width, args.height, args.fps,
                              [OB_FORMAT_RGB, OB_FORMAT_BGR, OB_FORMAT_MJPG, OB_FORMAT_YUYV])
    lib.ob_config_enable_stream(cfg, color_prof, byref(err))
    check_err(lib, err, "enable_color")

    depth_list = lib.ob_pipeline_get_stream_profile_list(pipe, OB_SENSOR_DEPTH, byref(err))
    check_err(lib, err, "depth_profiles")
    depth_prof = pick_profile(lib, depth_list, args.width, args.height, args.fps, [OB_FORMAT_Y16])
    lib.ob_config_enable_stream(cfg, depth_prof, byref(err))
    check_err(lib, err, "enable_depth")

    # Prefer SW D2C (supported across OpenNI/Gemini Pro devices), fallback to HW or disable.
    aligned = False
    for mode in (ALIGN_D2C_SW_MODE, ALIGN_D2C_HW_MODE):
        lib.ob_config_set_align_mode(cfg, mode, byref(err))
        if not err.value:
            aligned = True
            break
        clear_err(lib, err)
    lib.ob_pipeline_enable_frame_sync(pipe, byref(err))
    clear_err(lib, err)

    lib.ob_pipeline_start_with_config(pipe, cfg, byref(err))
    check_err(lib, err, "pipeline_start")

    cam_param = lib.ob_pipeline_get_camera_param(pipe, byref(err))
    has_param = not err.value and cam_param.rgbIntrinsic.fx > 0
    clear_err(lib, err)

    out_dir = Path(args.out)
    writer = AsyncTumWriter(out_dir) if args.auto else None
    rig_written = False
    depth_scale_m = 0.001
    recorded = 0
    t_rec_start = time.monotonic() if args.auto else 0.0
    print(f"Orbbec stream started (aligned={aligned}, factory_param={has_param}).")
    if not args.headless:
        print("Preview keys: [R] start/stop recording, [Q/ESC] quit.")

    try:
        while True:
            fs = lib.ob_pipeline_wait_for_frameset(pipe, 2000, byref(err))
            if err.value or not fs:
                clear_err(lib, err)
                continue
            cf = lib.ob_frameset_color_frame(fs, byref(err))
            clear_err(lib, err)
            df = lib.ob_frameset_depth_frame(fs, byref(err))
            clear_err(lib, err)
            if not cf or not df:
                if cf:
                    lib.ob_delete_frame(cf, byref(err))
                if df:
                    lib.ob_delete_frame(df, byref(err))
                lib.ob_delete_frame(fs, byref(err))
                continue

            cw = lib.ob_video_frame_width(cf, byref(err))
            ch = lib.ob_video_frame_height(cf, byref(err))
            cfmt = lib.ob_frame_format(cf, byref(err))
            cptr = lib.ob_frame_data(cf, byref(err))
            csize = lib.ob_frame_data_size(cf, byref(err))
            ts_us = lib.ob_frame_time_stamp_us(cf, byref(err))

            dw = lib.ob_video_frame_width(df, byref(err))
            dh = lib.ob_video_frame_height(df, byref(err))
            dptr = lib.ob_frame_data(df, byref(err))
            unit_mm = lib.ob_depth_frame_get_value_scale(df, byref(err))
            if unit_mm > 0:
                depth_scale_m = float(unit_mm) * 1e-3

            bgr = decode_color(cfmt, cptr, csize, cw, ch)
            dbuf = (ctypes.c_uint16 * (dw * dh)).from_address(dptr)
            depth = np.ctypeslib.as_array(dbuf).reshape((dh, dw)).copy()

            lib.ob_delete_frame(cf, byref(err))
            lib.ob_delete_frame(df, byref(err))
            lib.ob_delete_frame(fs, byref(err))

            # Use host monotonic clock (some OpenNI/UVC cameras report raw 15 MHz ticks in timeStampUs).
            ts_ns = time.monotonic_ns()
            if writer is not None:
                if not rig_written and has_param:
                    write_rig_yaml(out_dir / "rig_orbbec.yaml", cam_param, cw, ch, depth_scale_m)
                    rig_written = True
                writer.push(ts_ns, bgr, depth)
                recorded += 1
                if args.headless and recorded % 30 == 0:
                    elapsed = time.monotonic() - t_rec_start
                    print(f"REC {recorded} frames ({elapsed:.1f}s), written={writer.written}, "
                          f"queue={writer.q.qsize()}, dropped={writer.dropped}", flush=True)
                if args.max_frames > 0 and recorded >= args.max_frames:
                    break

            if not args.headless:
                depth_vis = cv2.applyColorMap(
                    cv2.convertScaleAbs(depth, alpha=255.0 / 4000.0), cv2.COLORMAP_JET
                )
                if depth_vis.shape[:2] != bgr.shape[:2]:
                    depth_vis = cv2.resize(depth_vis, (bgr.shape[1], bgr.shape[0]))
                canvas = np.hstack([bgr, depth_vis])
                if writer is not None:
                    elapsed = time.monotonic() - t_rec_start
                    cv2.circle(canvas, (canvas.shape[1] - 24, 24), 10, (0, 0, 255), -1)
                    cv2.putText(canvas, f"REC {recorded} frames ({elapsed:.1f}s) | R stop, Q quit",
                                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                else:
                    cv2.putText(canvas, "PREVIEW | R start recording, Q quit",
                                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("Orbbec RGB-D TUM Recorder", canvas)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    if writer is None:
                        writer = AsyncTumWriter(out_dir)
                        t_rec_start = time.monotonic()
                        print(f"Recording started -> {out_dir}")
                    else:
                        print("Recording stopped.")
                        break
    except KeyboardInterrupt:
        print("\nStopping recording (Ctrl+C)...")
    finally:
        if writer is not None:
            writer.close()
            print(f"Saved {writer.written} frames (dropped {writer.dropped}) to {out_dir}")
            if rig_written:
                print(f"Factory rig saved to {out_dir / 'rig_orbbec.yaml'}")
        if not args.headless:
            cv2.destroyAllWindows()
        lib.ob_pipeline_stop(pipe, byref(err))
        lib.ob_delete_stream_profile(color_prof, byref(err))
        lib.ob_delete_stream_profile(depth_prof, byref(err))
        lib.ob_delete_stream_profile_list(color_list, byref(err))
        lib.ob_delete_stream_profile_list(depth_list, byref(err))
        lib.ob_delete_config(cfg, byref(err))
        lib.ob_delete_pipeline(pipe, byref(err))


if __name__ == "__main__":
    main()
