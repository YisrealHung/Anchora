#!/usr/bin/env python3
# Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
"""Checks a recording before it is used: check.py DIR [--pairs 40]

Same number of images at the same times in all cameras, none missing, none black (but for the lights that go
off), points move between images as depth, intrinsics, mounts and true poses say, the center of the image is
where the intrinsics have it, the IMU agrees with the true motion. Exits with 1 if anything is wrong.
"""
import argparse
import pathlib
import sys

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp


def poses(file):
    rows = np.loadtxt(file)
    T = np.tile(np.eye(4), (len(rows), 1, 1))
    T[:, :3, :3], T[:, :3, 3] = Rotation.from_quat(rows[:, 4:8]).as_matrix(), rows[:, 1:4]
    return rows[:, 0], T


def center(image, depth, truth, mount, K, pairs, gap=15):
    """Center of the image as the motion shows it, and how far estimates from halves of the pairs disagree.

    Points move away from the true center when the camera goes ahead. Half a pixel there moves them by a few
    hundredths of a pixel over 3 images, which no median of errors shows, so the images are farther apart here.
    """
    groups = []
    for i in np.linspace(0, len(truth) - gap - 1, pairs).astype(int):
        M = np.linalg.inv(truth[i + gap] @ mount) @ truth[i] @ mount
        if abs(M[2, 3]) < 0.3:  # sideways, or standing: says nothing about the center
            continue
        a, b = image(i), image(i + gap)
        corners = cv2.goodFeaturesToTrack(a, 150, 0.02, 12) if min(a.mean(), b.mean()) >= 10 else None
        if corners is None:
            continue
        p = corners[:, 0]
        d = cv2.medianBlur(depth(i).astype(np.float32), 5)[p[:, 1].astype(int), p[:, 0].astype(int)]
        p, d = p[(d > 0.3) & (d < 5)], d[(d > 0.3) & (d < 5)]

        def moved(cx, cy):
            X = np.column_stack([(p[:, 0] - cx) / K[0] * d, (p[:, 1] - cy) / K[1] * d, d, np.ones(len(d))]) @ M.T
            return np.column_stack([X[:, 0] / X[:, 2] * K[0] + cx, X[:, 1] / X[:, 2] * K[1] + cy])

        if len(p) < 10:
            continue
        q = moved(K[2], K[3])
        first = p.reshape(-1, 1, 2)
        found, status, _ = cv2.calcOpticalFlowPyrLK(a, b, first, q.astype(np.float32).reshape(-1, 1, 2), winSize=(15, 15), maxLevel=1,
                                                    flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        back, _, _ = cv2.calcOpticalFlowPyrLK(b, a, found, first.copy(), winSize=(15, 15), maxLevel=1, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        delta = found[:, 0] - q
        good = (status[:, 0] == 1) & (np.linalg.norm(back[:, 0] - p, axis=1) < 0.5) & (np.linalg.norm(delta, axis=1) < 3)
        J = np.stack([moved(K[2] + 1, K[3]) - q, moved(K[2], K[3] + 1) - q], 2)
        groups.append((J[good], delta[good]))

    def solve(chosen):
        J, delta = np.concatenate([g[0] for g in chosen]), np.concatenate([g[1] for g in chosen])
        x = np.zeros(2)
        for _ in range(20):  # least absolute error: points at depth edges do not count much
            w = 1 / np.maximum(np.linalg.norm(delta - J @ x, axis=1), 0.1)
            x = np.linalg.solve(np.einsum("nij,n,nik->jk", J, w, J), np.einsum("nij,n,ni->j", J, w, delta))
        return x + K[2:4]

    if len(groups) < 10:
        return None, np.inf, len(groups)
    return solve(groups), np.linalg.norm(solve(groups[::2]) - solve(groups[1::2])) / 2, len(groups)


def check_stereo(root, name, lists, n, K, pairs, scale, expect):
    """Points of the left image are in the same row of the right one, as far to the left as their depth says."""
    baseline = yaml.safe_load((root / "stereo.yaml").read_text())["baseline"]
    right = [l.split() for l in open(root / name / "right.txt")]
    expect([a for a, _ in right] == [a for a, _ in lists["rgb"]], f"{name}: {len(right)} right images at the times of the left ones")
    off = []
    for i in np.linspace(0, n - 1, pairs).astype(int):
        a, b = (cv2.imread(str(root / name / l[i][1]), cv2.IMREAD_GRAYSCALE) for l in (lists["rgb"], right))
        z = cv2.medianBlur((cv2.imread(str(root / name / lists["depth"][i][1]), cv2.IMREAD_UNCHANGED) * scale).astype(np.float32), 5)
        corners = cv2.goodFeaturesToTrack(a, 200, 0.02, 12)
        if a.mean() < 10 or corners is None:
            continue
        p = corners[:, 0]
        d = z[p[:, 1].astype(int), p[:, 0].astype(int)]
        p, d = p[(d > 0.5) & (d < 6)], d[(d > 0.5) & (d < 6)]
        if len(p) == 0:
            continue
        q = (p - np.column_stack([K[0] * baseline / d, 0 * d])).astype(np.float32)
        found, status, _ = cv2.calcOpticalFlowPyrLK(a, b, p.reshape(-1, 1, 2), q.reshape(-1, 1, 2).copy(), winSize=(15, 15), maxLevel=1,
                                                    flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        off += list((found[:, 0] - q)[(status[:, 0] == 1) & (q[:, 0] > 15)])
    m, s = np.median(off, axis=0), np.median(np.abs(off), axis=0)
    expect(len(off) >= 200 and np.all(abs(m) < 0.15) and np.all(s < 0.4),
           f"{name}: right image off by {m[0]:+.2f} {m[1]:+.2f} px from what the depth says (typically {s[0]:.2f} {s[1]:.2f}), {len(off)} points")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dir", type=pathlib.Path)
    parser.add_argument("--pairs", type=int, default=40, help="image pairs per camera")
    args = parser.parse_args()
    root, wrong = args.dir, []

    def expect(ok, text):
        print(("ok     " if ok else "WRONG  ") + text)
        if not ok:
            wrong.append(text)

    rig = yaml.safe_load((root / "rig.yaml").read_text())
    t, truth = poses(root / "groundtruth.txt")
    step = np.diff(t)
    expect(np.all(abs(step - 1 / 30) < 1e-3), f"{len(t)} true poses, {step.min() * 1000:.2f} to {step.max() * 1000:.2f} ms apart")
    first = np.array(rig["cameras"][rig["rgbd_cameras"][0]]["T_rig_cam"]).reshape(4, 4)
    grey = cv2.IMREAD_GRAYSCALE
    for name in rig["rgbd_cameras"]:
        camera = rig["cameras"][name]
        K, mount = np.array(camera["K"], float), np.linalg.inv(first) @ np.array(camera["T_rig_cam"]).reshape(4, 4)
        lists = {k: [l.split() for l in open(root / name / f"{k}.txt")] for k in ("rgb", "depth")}
        same = all(len(l) == len(t) and np.array_equal([float(a) for a, _ in l], t) for l in lists.values())
        files = all((root / name / f).stat().st_size > 1000 for l in lists.values() for _, f in l)
        expect(same and files, f"{name}: {len(lists['rgb'])} images and {len(lists['depth'])} depths at the times of the poses")
        image = lambda i: cv2.imread(str(root / name / lists["rgb"][i][1]), grey)
        black, errors, offsets, filled = 0, [], [], []
        for i in np.linspace(0, len(t) - 4, args.pairs).astype(int):
            a, b = image(i), image(i + 3)
            if a.mean() < 10 or b.mean() < 10:
                black += 1
                continue
            z = cv2.imread(str(root / name / lists["depth"][i][1]), cv2.IMREAD_UNCHANGED) * rig["depth"]["scale"]
            filled.append((z > 0).mean())
            corners = cv2.goodFeaturesToTrack(a, 150, 0.02, 12)
            if corners is None:
                continue
            strength = cv2.cornerMinEigenVal(cv2.GaussianBlur(a, (0, 0), 1.0), 5)  # not the grain of a plain wall
            corners = corners[strength[corners[:, 0, 1].astype(int), corners[:, 0, 0].astype(int)] > 5e-4]
            p = corners[:, 0]
            d = cv2.medianBlur(z.astype(np.float32), 5)[p[:, 1].astype(int), p[:, 0].astype(int)]
            use = (d > 0.3) & (d < 5)
            p, d = p[use], d[use]
            if len(p) == 0:
                continue
            X = np.column_stack([(p[:, 0] - K[2]) / K[0] * d, (p[:, 1] - K[3]) / K[1] * d, d, np.ones(len(d))])
            Y = (np.linalg.inv(truth[i + 3] @ mount) @ truth[i] @ mount @ X.T).T
            q = np.column_stack([Y[:, 0] / Y[:, 2] * K[0] + K[2], Y[:, 1] / Y[:, 2] * K[1] + K[3]]).astype(np.float32)
            found, status, _ = cv2.calcOpticalFlowPyrLK(a, b, p.reshape(-1, 1, 2), q.reshape(-1, 1, 2).copy(), winSize=(15, 15), maxLevel=1,
                                                        flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
            back, _, _ = cv2.calcOpticalFlowPyrLK(b, a, found, p.reshape(-1, 1, 2).copy(), winSize=(15, 15), maxLevel=1,
                                                  flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
            good = (status[:, 0] == 1) & (np.linalg.norm(back[:, 0] - p, axis=1) < 0.5) & np.all((q > 15) & (q < (624, 464)), axis=1)
            delta = (found[:, 0] - q)[good]
            errors += list(np.linalg.norm(delta, axis=1))
            offsets += list(delta)
        off = np.median(offsets, axis=0) if offsets else (np.nan, np.nan)
        # Some points slide along straight edges, such as the foot of a wall: no fault of the recording.
        expect(len(errors) >= 50 and np.median(errors) < 0.5 and np.percentile(errors, 75) < 1.0,
               f"{name}: points {np.median(errors):.2f} px from where they should be 3 images later (75 %: {np.percentile(errors, 75):.2f}, "
               f"offset {off[0]:+.2f} {off[1]:+.2f}), {len(errors)} points; {black} dark, depth in {100 * np.mean(filled):.0f} %")
        if (root / "stereo.yaml").exists():
            check_stereo(root, name, lists, len(t), K, args.pairs, rig["depth"]["scale"], expect)
        depth = lambda i: cv2.imread(str(root / name / lists["depth"][i][1]), cv2.IMREAD_UNCHANGED) * rig["depth"]["scale"]
        c, uncertain, used = center(image, depth, truth, mount, K, 5 * args.pairs)
        if uncertain > 0.15:
            print(f"-      {name}: too little motion ahead to see the center of the image ({used} pairs)")
        else:
            expect(np.linalg.norm(c - K[2:4]) < 0.3, f"{name}: center of the image at {c[0]:.2f} {c[1]:.2f} +- {uncertain:.2f}, "
                   f"intrinsics have {K[2]:.2f} {K[3]:.2f} ({used} pairs)")
    if "imu" in rig:
        imu = np.loadtxt(root / "imu.txt")
        gap = np.diff(imu[:, 0])
        expect(np.all(abs(gap - 0.005) < 5e-4), f"{len(imu)} IMU samples, {gap.min() * 1000:.2f} to {gap.max() * 1000:.2f} ms apart")
        T = np.array(rig["imu"]["T_cam_imu"]).reshape(4, 4)
        world = truth @ T
        R = Slerp(t, Rotation.from_matrix(world[:, :3, :3]))
        inside = (imu[:, 0] > t[0]) & (imu[:, 0] < t[-1])
        s, gyro, acc = imu[inside, 0], imu[inside, 1:4], imu[inside, 4:7]
        frames = [int(np.argmin(abs(t - x))) for x in np.arange(t[0] + 0.1, t[-1] - 2.1, max((t[-1] - t[0]) / 200, 0.2))]
        # Over 1 s: the turn, and the change of position against that expected from the velocity (from the poses).
        turned, moved = [], []
        for i in frames:
            j = i + 30
            k = (s >= t[i]) & (s < t[j])
            total, v, p, dt = Rotation.identity(), np.zeros(3), np.zeros(3), (t[j] - t[i]) / k.sum()
            start = R(t[i])
            for g, a in zip(gyro[k], acc[k]):
                f = (start * total).apply(a) + (0, 0, -9.81)
                p, v = p + v * dt + 0.5 * f * dt * dt, v + f * dt
                total = total * Rotation.from_rotvec(g * dt)
            turned.append((total.inv() * start.inv() * R(t[j])).as_rotvec())
            if i > 1:
                velocity = (world[i + 1, :3, 3] - world[i - 1, :3, 3]) / (t[i + 1] - t[i - 1])
                moved.append(np.linalg.norm(world[j, :3, 3] - world[i, :3, 3] - velocity * (t[j] - t[i]) - p))
        turned = np.array(turned)
        spread = np.degrees(np.median(np.linalg.norm(turned - np.median(turned, axis=0), axis=1)))
        expect(spread < 0.2 and np.degrees(np.linalg.norm(np.median(turned, axis=0))) < 1.5,
               f"IMU turn over 1 s: {spread:.3f} deg off, and a constant {np.degrees(np.linalg.norm(np.median(turned, axis=0))):.2f} deg/s (bias)")
        expect(np.median(moved) < 0.15, f"IMU motion over 1 s: {np.median(moved) * 100:.1f} cm off (90 %: {np.percentile(moved, 90) * 100:.1f}), bias included")
    print("ALL OK" if not wrong else f"{len(wrong)} WRONG")
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
