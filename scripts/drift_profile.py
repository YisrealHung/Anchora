#!/usr/bin/env python3
"""Where does a monocular trajectory's error come from: scale drift, or something else?

Aligns the estimate to the ground truth (Sim(3), Umeyama) over the whole run, then reports the error
over time, and the scale / residual of the same alignment redone on consecutive windows. A scale that
wanders between windows is scale drift; windows that align well each with their own scale but not
together are what a loop closure (a Sim(3) correction) can remove.

  python scripts/drift_profile.py --estimate traj.txt --groundtruth groundtruth.txt [--window 5]
"""
import argparse

import numpy as np


def read(path):
    rows, segment, segments = [], 0, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("# segment"):
                segment = int(line.split()[-1])
            if not line or line.startswith("#"):
                continue
            v = [float(x) for x in line.split()]
            rows.append(v[:4])
            segments.append(segment)
    return np.array(rows), np.array(segments)


def umeyama(src, dst, with_scale=True):
    """dst ~ s * R @ src + t (least squares)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var = (xs ** 2).sum() / len(src)
    s = (D * np.diag(S)).sum() / var if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate", required=True)
    ap.add_argument("--groundtruth", required=True)
    ap.add_argument("--window", type=float, default=5.0, help="seconds")
    ap.add_argument("--max-dt", type=float, default=0.02)
    args = ap.parse_args()

    est, seg = read(args.estimate)
    gt = np.array([[float(x) for x in l.split()[:4]] for l in open(args.groundtruth) if l.strip() and not l.startswith("#")])
    idx = np.searchsorted(gt[:, 0], est[:, 0])
    idx = np.clip(idx, 1, len(gt) - 1)
    idx = np.where(np.abs(gt[idx - 1, 0] - est[:, 0]) < np.abs(gt[idx, 0] - est[:, 0]), idx - 1, idx)
    ok = np.abs(gt[idx, 0] - est[:, 0]) < args.max_dt
    t, p, q = est[ok, 0], est[ok, 1:4], gt[idx[ok], 1:4]
    seg = seg[ok]
    print(f"{ok.sum()} matched poses, {len(set(seg))} segment(s), {t[-1] - t[0]:.1f} s, ground-truth path {np.linalg.norm(np.diff(q, axis=0), axis=1).sum():.2f} m")

    s, R, tr = umeyama(p, q)
    err = np.linalg.norm(s * (R @ p.T).T + tr - q, axis=1)
    print(f"whole run: scale {s:.4f}, ATE rmse {100 * np.sqrt((err ** 2).mean()):.2f} cm, max {100 * err.max():.2f} cm")

    print(f"\n{'window (s)':>12s} {'poses':>6s} {'scale':>8s} {'ATE (cm)':>9s} {'err in whole-run alignment (cm)':>32s}")
    start = t[0]
    scales = []
    while start < t[-1] - 0.5 * args.window:
        m = (t >= start) & (t < start + args.window)
        if m.sum() >= 20:
            ws, wR, wt = umeyama(p[m], q[m])
            w_err = np.linalg.norm(ws * (wR @ p[m].T).T + wt - q[m], axis=1)
            scales.append(ws)
            print(f"{start - t[0]:5.1f}-{start - t[0] + args.window:5.1f} {m.sum():6d} {ws:8.4f} {100 * np.sqrt((w_err ** 2).mean()):9.2f} {100 * np.sqrt((err[m] ** 2).mean()):32.2f}")
        start += args.window
    if scales:
        sc = np.array(scales)
        print(f"\nwindow scales relative to their mean: {sc.min() / sc.mean():.3f} .. {sc.max() / sc.mean():.3f}")


if __name__ == "__main__":
    main()
