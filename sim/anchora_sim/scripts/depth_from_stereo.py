#!/usr/bin/env python3
# Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
"""depth_from_stereo.py RECORDING OUT [--jobs N]

Depth images from the left and right images of a recording made with stereo:=, by OpenCV's semi-global matching.
OUT is a recording like RECORDING whose depth comes from the stereo cameras: it shares the left images.
Offline and slow; it only shows what the odometry does with depth from stereo cameras.
Prints the error against the depth of the simulation, which is not used otherwise.
"""
import argparse
import concurrent.futures
import pathlib
import re
import shutil

import cv2
import numpy as np
import yaml

SIGMA_PX = 0.3  # assumed error of a disparity; gives the noise in rig.yaml
Z_MIN, Z_MAX, UNIT = 0.3, 40.0, 0.002  # m


def matcher(disparities):
    block = 5
    return cv2.StereoSGBM_create(0, disparities, block, 8 * block**2, 32 * block**2, disp12MaxDiff=1, preFilterCap=31,
                                 uniquenessRatio=10, speckleWindowSize=100, speckleRange=2)


def one(job):
    left, right, depth, out, fb = job
    cv2.setNumThreads(1)
    n = int(np.ceil(fb / Z_MIN / 16)) * 16
    # The matcher leaves out the first n columns: widen the images by as much.
    a, b = (cv2.copyMakeBorder(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE), 0, 0, n, 0, cv2.BORDER_CONSTANT) for f in (left, right))
    d = matcher(n).compute(a, b)[:, n:].astype(np.float32) / 16
    z = np.where(d > 0, fb / np.maximum(d, 1e-3), 0)
    z[(z < Z_MIN) | (z > Z_MAX)] = 0
    if not cv2.imwrite(str(out), np.round(z / UNIT).astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise RuntimeError(f"cannot write {out}")
    if depth is None:
        return None
    t = cv2.imread(str(depth), cv2.IMREAD_UNCHANGED) * UNIT
    both = (t > 0.3) & (z > 0)
    e = (fb / z[both] - fb / t[both])[::37]
    return (t > 0.3).sum(), both.sum(), e, t[both][::37]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=pathlib.Path)
    parser.add_argument("out", type=pathlib.Path)
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    src, out = args.recording.resolve(), args.out
    rig = yaml.safe_load((src / "rig.yaml").read_text())
    baseline = yaml.safe_load((src / "stereo.yaml").read_text())["baseline"]
    out.mkdir(parents=True)
    for f in src.glob("*.txt"):
        shutil.copy(f, out)
    shutil.copy(src / "stereo.yaml", out)
    fb = rig["cameras"][rig["rgbd_cameras"][0]]["K"][0] * baseline
    text = (src / "rig.yaml").read_text()
    text, count = re.subn(r"noise: \{[^}]*\}", f"noise: {{a: 0.002, b: {SIGMA_PX / fb:.5g}}}", text)
    assert count == 1 and rig["depth"]["scale"] == UNIT
    (out / "rig.yaml").write_text(text)
    for name in rig["rgbd_cameras"]:
        a, b = src / name, out / name
        (b / "depth").mkdir(parents=True)
        (b / "rgb").symlink_to(a / "rgb")
        for f in ("rgb.txt", "depth.txt"):
            shutil.copy(a / f, b)
        rows = [[l.split()[1] for l in open(a / f"{k}.txt")] for k in ("rgb", "right", "depth")]
        jobs = [(a / l, a / r, a / d if i % 10 == 0 else None, b / d, fb) for i, (l, r, d) in enumerate(zip(*rows))]
        with concurrent.futures.ProcessPoolExecutor(args.jobs) as pool:
            r = [v for v in pool.map(one, jobs, chunksize=16) if v is not None]
        e, z = (np.concatenate([v[k] for v in r]) for k in (2, 3))
        print(f"{name}: {len(jobs)} images, depth in {100 * sum(v[1] for v in r) / sum(v[0] for v in r):.0f} % of the pixels that have a true one below 6.5 m; "
              f"disparity off by {np.median(e):+.2f} px, typically {1.48 * np.median(abs(e - np.median(e))):.2f}, over 1 px: {100 * np.mean(abs(e) > 1):.1f} %")
        for lo, hi in ((0.3, 2), (2, 4), (4, 6.5)):
            k = (z >= lo) & (z < hi)
            if k.sum() > 100:
                ez = fb / (e[k] + fb / z[k]) - z[k]
                print(f"   {lo}-{hi} m: depth error median {100 * np.median(abs(ez)):.1f} cm, 90 % below {100 * np.percentile(abs(ez), 90):.1f} cm")


if __name__ == "__main__":
    main()
