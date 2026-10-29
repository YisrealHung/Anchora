#!/usr/bin/env python3
"""Compare monocular initializations against TUM RGB-D ground truth.

Input: the CSV written by `anchora_track --init-log` and the sequence's groundtruth.txt.
For every initialization the relative motion between its reference and current frame
is taken from the ground truth and compared with the estimate:

  rotation error      angle of R_est * R_gt^T (degrees)
  translation error   angle between t_est and t_gt (degrees); the monocular scale is
                      unknown, so only the direction can be checked

Pure Python (no numpy) so it runs on a bare interpreter.
"""
import argparse
import bisect
import csv
import math
import statistics
import sys


def quat_to_matrix(qx, qy, qz, qw):
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def transpose(m):
    return [list(r) for r in zip(*m)]


def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def matvec(m, v):
    return [sum(m[i][k] * v[k] for k in range(3)) for i in range(3)]


def rotation_angle_deg(m):
    c = max(-1.0, min(1.0, (m[0][0] + m[1][1] + m[2][2] - 1.0) / 2.0))
    return math.degrees(math.acos(c))


def vector_angle_deg(a, b):
    cross = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    return math.degrees(math.atan2(math.sqrt(sum(c * c for c in cross)), sum(x * y for x, y in zip(a, b))))


def load_groundtruth(path):
    stamps, poses = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            t, tx, ty, tz, qx, qy, qz, qw = (float(v) for v in line.split())
            stamps.append(t)
            poses.append((quat_to_matrix(qx, qy, qz, qw), [tx, ty, tz]))
    return stamps, poses


def nearest(stamps, poses, t, max_dt):
    i = bisect.bisect_left(stamps, t)
    best = min((j for j in (i - 1, i) if 0 <= j < len(stamps)), key=lambda j: abs(stamps[j] - t))
    return poses[best] if abs(stamps[best] - t) <= max_dt else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("init_log")
    parser.add_argument("groundtruth")
    parser.add_argument("--max-dt", type=float, default=0.02, help="max time to the nearest ground-truth pose [s]")
    parser.add_argument("--max-rotation-deg", type=float, default=1.0, help="pass threshold on the median")
    parser.add_argument("--max-translation-deg", type=float, default=10.0, help="pass threshold on the median")
    args = parser.parse_args()

    stamps, poses = load_groundtruth(args.groundtruth)
    rows = []
    with open(args.init_log, newline="") as f:
        for row in csv.DictReader(f):
            ref = nearest(stamps, poses, int(row["ref_ns"]) * 1e-9, args.max_dt)
            cur = nearest(stamps, poses, int(row["cur_ns"]) * 1e-9, args.max_dt)
            if ref is None or cur is None:
                continue
            (R_wr, p_r), (R_wc, p_c) = ref, cur
            # X_cur = R_gt X_ref + t_gt with T_cur_ref = T_w_cur^-1 T_w_ref.
            R_gt = matmul(transpose(R_wc), R_wr)
            t_gt = matvec(transpose(R_wc), [a - b for a, b in zip(p_r, p_c)])
            R_est = [[float(row[f"r{i}{j}"]) for j in range(3)] for i in range(3)]
            t_est = [float(row[f"t{i}"]) for i in range(3)]
            rows.append({
                "frames": f"{row['ref_ns']}->{row['cur_ns']}",
                "model": row["model"],
                "points": int(row["points"]),
                "parallax_deg": float(row["median_parallax_deg"]),
                "baseline_m": math.sqrt(sum(v * v for v in t_gt)),
                "gt_rotation_deg": rotation_angle_deg(R_gt),
                "rotation_error_deg": rotation_angle_deg(matmul(R_est, transpose(R_gt))),
                "translation_error_deg": vector_angle_deg(t_est, t_gt),
            })

    if not rows:
        print("no initializations matched the ground truth", file=sys.stderr)
        return 2

    print(f"{'model':<11}{'points':>7}{'parallax':>9}{'baseline':>10}{'gt rot':>8}{'rot err':>9}{'t err':>8}")
    for r in rows:
        print(f"{r['model']:<11}{r['points']:>7}{r['parallax_deg']:>8.2f}d{r['baseline_m']:>9.3f}m"
              f"{r['gt_rotation_deg']:>7.2f}d{r['rotation_error_deg']:>8.3f}d{r['translation_error_deg']:>7.2f}d")

    rot = [r["rotation_error_deg"] for r in rows]
    trans = [r["translation_error_deg"] for r in rows]
    print(f"\n{len(rows)} initializations")
    print(f"rotation error     median {statistics.median(rot):.3f} deg, max {max(rot):.3f} deg")
    print(f"translation error  median {statistics.median(trans):.2f} deg, max {max(trans):.2f} deg")
    bad = sum(1 for t in trans if t > 15.0)
    print(f"gross failures     {bad} of {len(rows)} with translation error > 15 deg")
    ok = statistics.median(rot) <= args.max_rotation_deg and statistics.median(trans) <= args.max_translation_deg
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
