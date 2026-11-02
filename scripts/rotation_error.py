#!/usr/bin/env python3
"""Orientation accuracy of an Anchora trajectory against TUM ground truth, split by how each pose
was obtained (docs/design/14_rotation_only.md).

The error is the angle between the relative rotation of two frames `--span` seconds apart (same
segment) and the ground truth's, so no alignment is needed. Frames from rotation-only tracking
are those with rotation_only = 1 in the --csv written by anchora_run.

  python scripts/rotation_error.py --estimate traj.txt --csv run.csv --groundtruth groundtruth.txt
"""
import argparse

import numpy as np
from scipy.spatial.transform import Rotation


def read_trajectory(path):
    """Returns [(segment, t, R_world_from_cam)] in file order."""
    poses, segment = [], 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("# segment"):
                segment = int(line.split()[-1])
                continue
            if not line or line.startswith("#"):
                continue
            v = [float(x) for x in line.split()]
            poses.append((segment, v[0], Rotation.from_quat(v[4:8]).as_matrix()))
    return poses


def read_groundtruth(path):
    t, R = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            v = [float(x) for x in line.split()]
            t.append(v[0])
            R.append(Rotation.from_quat(v[4:8]).as_matrix())
    return np.array(t), np.array(R)


def read_rotation_flags(path):
    flags = {}
    with open(path) as f:
        header = f.readline().strip().split(",")
        ts, col = header.index("timestamp_ns"), header.index("rotation_only")
        for line in f:
            v = line.strip().split(",")
            flags[round(int(v[ts]) * 1e-9, 3)] = v[col] == "1"
    return flags


def angle_deg(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--groundtruth", required=True)
    ap.add_argument("--span", type=float, default=0.5, help="seconds between the two frames of a pair")
    args = ap.parse_args()

    est = read_trajectory(args.estimate)
    gt_t, gt_R = read_groundtruth(args.groundtruth)
    flags = read_rotation_flags(args.csv)

    def truth(t):
        i = int(np.argmin(np.abs(gt_t - t)))
        return gt_R[i] if abs(gt_t[i] - t) < 0.02 else None

    by_time = {(s, round(t, 3)): (R, flags.get(round(t, 3), False)) for s, t, R in est}
    groups = {"rotation only": [], "mapped": []}
    for s, t, R in est:
        other = by_time.get((s, round(t + args.span, 3)))
        if other is None:
            # frames are not exactly on the grid: take the nearest one within a frame
            near = [(abs(t2 - (t + args.span)), R2, t2) for s2, t2, R2 in est if s2 == s and abs(t2 - (t + args.span)) < 0.02]
            if not near:
                continue
            _, R2, t2 = min(near, key=lambda x: x[0])
            other = (R2, flags.get(round(t2, 3), False))
            tj = t2
        else:
            tj = t + args.span
        g0, g1 = truth(t), truth(tj)
        if g0 is None or g1 is None:
            continue
        rel_est = R.T @ other[0]
        rel_gt = g0.T @ g1
        err = angle_deg(rel_est.T @ rel_gt)
        mine = flags.get(round(t, 3), False) or other[1]
        groups["rotation only" if mine else "mapped"].append(err)

    for name, errs in groups.items():
        if not errs:
            print(f"{name:14s} no pairs")
            continue
        e = np.array(errs)
        print(f"{name:14s} {len(e):4d} pairs  mean {e.mean():.2f} deg  median {np.median(e):.2f}  p95 {np.percentile(e, 95):.2f}  max {e.max():.2f}")


if __name__ == "__main__":
    main()
