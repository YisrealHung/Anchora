#!/usr/bin/env python3
# Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
"""Accuracy of the runs of run_accuracy.sh: evaluate.py RECORDING RUNS [--csv FILE]

RUNS holds CAMERAS.MODE.RUN.{on,odom,ref,log}; without .odom, .ref and .log, as from the ROS 2 node, there are fewer numbers. For every setup, median [least - most] over the runs:
  lost      times the tracking was lost
  poses     images with a pose, %
  ATE       RMS position error after one rigid alignment of the whole path, cm: of the refined path and of the
            poses as they were given at the time ("online")
  d10, d50  drift, %: error of the motion over 10 and 50 m of the way, by the length
  end       error of the last pose, seen from the first one, % of the way
  start     largest error seen from the first pose, cm, online
  jump      largest error of the motion between two consecutive images, cm, online
  continuous path (never corrected by the map, for a controller): d10, d50 and jump
  loops     closed (wrong ones: the error at that image grew by more than 10 cm)
The odometry of the wheels is evaluated the same way.
"""
import argparse
import collections
import csv
import pathlib
import re

import numpy as np
from scipy.spatial.transform import Rotation


def read(file):
    rows = np.array([[float(v) for v in l.split()[:8]] for l in open(file) if l.strip() and l[0] != "#"]).reshape(-1, 8)
    T = np.tile(np.eye(4), (len(rows), 1, 1))
    if len(rows):
        T[:, :3, :3], T[:, :3, 3] = Rotation.from_quat(rows[:, 4:8]).as_matrix(), rows[:, 1:4]
    return rows[:, 0], T


class Truth:
    def __init__(self, folder):
        self.t, self.T = read(folder / "groundtruth.txt")
        self.way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(self.T[:, :3, 3], axis=0), axis=1))])

    def match(self, t):
        i = np.clip(np.searchsorted(self.t, t - 1e-3), 0, len(self.t) - 1)
        assert len(t) == 0 or np.max(abs(self.t[i] - t)) < 2e-3, "poses at times without an image"
        return i

    def ate(self, t, T):
        a, b = T[:, :3, 3], self.T[self.match(t), :3, 3]
        A, B = a - a.mean(0), b - b.mean(0)
        U, _, V = np.linalg.svd(B.T @ A)
        R = U @ np.diag([1, 1, np.linalg.det(U @ V)]) @ V
        return 100 * np.sqrt(np.mean(np.sum((A @ R.T - B) ** 2, axis=1)))

    def moved(self, t, T, i, j):
        """Position error (m) of pose j seen from pose i."""
        g = self.match(t[[i, j]])
        return np.linalg.norm((np.linalg.inv(T[i]) @ T[j])[:3, 3] - (np.linalg.inv(self.T[g[0]]) @ self.T[g[1]])[:3, 3])

    def drift(self, t, T, length):
        way, errors = self.way[self.match(t)], []
        for start in np.arange(way[0], way[-1] - length, 1.0):
            i, j = np.searchsorted(way, start), np.searchsorted(way, start + length)
            if j < len(t) and way[j] - way[i] < length + 1:  # no gap in between
                errors.append(100 * self.moved(t, T, i, j) / length)
        return np.mean(errors) if errors else np.nan

    def fromStart(self, t, T):
        G = self.T[self.match(t)]
        return 100 * np.max(np.linalg.norm((G[0] @ np.linalg.inv(T[0]) @ T)[:, :3, 3] - G[:, :3, 3], axis=1))

    def jump(self, t, T):
        G, near = self.T[self.match(t)], np.diff(t) < 0.1
        step = lambda P: (np.linalg.inv(P[:-1]) @ P[1:])[:, :3, 3]
        return 100 * np.max(np.linalg.norm(step(T) - step(G), axis=1)[near])

    def end(self, t, T):
        return 100 * self.moved(t, T, 0, len(t) - 1) / self.way[-1]


def loops(truth, log, t, T):
    """(closed, wrong)"""
    wrong, frames = 0, [int(f) for f in re.findall(r"\[vo\] frame (\d+): loop closed", log)]
    for f in frames:
        i, before, after = 0, np.searchsorted(t, truth.t[max(f - 1, 0)] - 1e-3), np.searchsorted(t, truth.t[f] + 0.1)
        if after < len(t):
            wrong += truth.moved(t, T, i, after) > truth.moved(t, T, i, before) + 0.1
    return len(frames), wrong


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=pathlib.Path)
    parser.add_argument("runs", type=pathlib.Path)
    parser.add_argument("--csv", type=pathlib.Path)
    args = parser.parse_args()
    truth, setups, rows = Truth(args.recording), collections.defaultdict(list), []
    print(f"{args.recording.name}: {len(truth.t)} images, {truth.t[-1] - truth.t[0]:.0f} s, {truth.way[-1]:.1f} m")
    for file in sorted(args.runs.glob("*.on")):
        cameras, mode, run = file.stem.rsplit(".", 2)
        ref, text = file.with_suffix(".ref"), file.with_suffix(".log")
        if ref.exists() != text.exists():
            print(f"  {file.stem}: not finished, left out")
            continue
        on, refined, log = read(file), read(ref) if ref.exists() else None, text.read_text() if text.exists() else ""
        closed, wrong = loops(truth, log, *on)
        r = {"lost": log.count(": tracking lost ("), "poses": 100 * len(on[0]) / len(truth.t), "ate_refined": truth.ate(*refined) if refined else np.nan,
             "ate_online": truth.ate(*on), "d10": truth.drift(*on, 10), "d50": truth.drift(*on, 50), "end": truth.end(*on),
             "start": truth.fromStart(*on), "jump": truth.jump(*on), "loops": closed, "wrong": wrong, "relocalized": log.count(": relocalized"),
             "p95": float(re.search(r"mean / p95\s+\S+ / (\S+)", log).group(1)) if log else np.nan}
        odom = read(file.with_suffix(".odom")) if file.with_suffix(".odom").exists() else None
        r.update({f"odom_{k}": v for k, v in zip(("d10", "d50", "jump"), (truth.drift(*odom, 10), truth.drift(*odom, 50), truth.jump(*odom)) if odom else [np.nan] * 3)})
        setups[cameras.count(",") + 1, mode].append(r)
        rows.append({"cameras": cameras.count(",") + 1, "mode": mode, "run": run, **r})
    f = lambda v, d: f"{np.median(v):.{d}f} [{np.min(v):.{d}f} - {np.max(v):.{d}f}]"
    for (n, mode), runs in sorted(setups.items(), key=lambda s: (s[0][0], len(s[0][1]))):
        g = lambda key: [r[key] for r in runs]
        print(f"{n} {'+IMU' if 'imu' in mode else '    '}{' +wheels' if 'wheels' in mode else ''} n={len(runs)} lost {','.join(map(str, g('lost')))} poses {min(g('poses')):.1f}+ | ATE refined "
              f"{f(g('ate_refined'), 1)} online {f(g('ate_online'), 1)} cm | d10 {f(g('d10'), 2)} d50 {f(g('d50'), 2)} end {f(g('end'), 2)} % | "
              f"start {f(g('start'), 0)} jump {f(g('jump'), 1)} cm | continuous d10 {f(g('odom_d10'), 2)} d50 {f(g('odom_d50'), 2)} % jump {f(g('odom_jump'), 1)} cm | "
              f"loops {','.join(map(str, g('loops')))} wrong {sum(g('wrong'))} | p95 {np.median(g('p95')):.0f} ms")
    wheels = read(args.recording / "wheel_odometry.txt")
    print(f"wheels: ATE {truth.ate(*wheels):.1f} cm | d10 {truth.drift(*wheels, 10):.2f} d50 {truth.drift(*wheels, 50):.2f} end {truth.end(*wheels):.2f} %")
    if args.csv:
        with open(args.csv, "w", newline="") as file:
            writer = csv.DictWriter(file, rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
