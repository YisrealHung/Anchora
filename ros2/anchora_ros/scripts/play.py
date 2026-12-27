#!/usr/bin/env python3
# Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
"""Plays a recording of anchora_sim as the topics of its sensors, at the speed of the camera, and writes down the
odometry that comes back: play.py RECORDING OUT.on [--cameras front,back] [--no-imu] [--wheels]

OUT.on and OUT.odom hold the poses of the first camera, as `anchora_run --trajectory` and `--continuous-trajectory`
write them: the corrected ones (map_pose) and the continuous ones (odometry).
"""
import argparse
import array
import concurrent.futures
import os
import pathlib
import sys
import threading
import time

import cv2
import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image, Imu


def stamp(ns):
    return Time(sec=ns // 10**9, nanosec=ns % 10**9)


def image(ns, frame, pixels, encoding):
    m = Image(height=pixels.shape[0], width=pixels.shape[1], encoding=encoding, step=pixels.strides[0])
    m.header.stamp, m.header.frame_id = stamp(ns), frame
    m.data = array.array("B", pixels.tobytes())
    return m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("recording", type=pathlib.Path)
    parser.add_argument("out", type=pathlib.Path)
    parser.add_argument("--cameras", default="front,back,left,right")
    parser.add_argument("--no-imu", action="store_true")
    parser.add_argument("--wheels", action="store_true", help="also plays the odometry of the wheels")
    args = parser.parse_args()
    names, folder = args.cameras.split(","), args.recording
    nanoseconds = lambda text: round(float(text) * 1e6) * 1000
    lists = {(n, k): [l.split() for l in open(folder / n / f"{k}.txt")] for n in names for k in ("rgb", "depth")}
    times = [nanoseconds(r[0]) for r in lists[names[0], "rgb"]]
    imu = [] if args.no_imu else [(nanoseconds(r[0]), [float(v) for v in r[1:]]) for r in map(str.split, open(folder / "imu.txt")) if r[0] != "#"]

    # Room for images in the shared memory: see the file.
    os.environ.setdefault("FASTRTPS_DEFAULT_PROFILES_FILE", get_package_share_directory("anchora_ros") + "/config/shared_memory.xml")
    rclpy.init()
    node = Node("anchora_play")
    publishers = {(n, k): node.create_publisher(Image, f"/{n}/{'image' if k == 'rgb' else 'depth_image'}", 10) for n in names for k in ("rgb", "depth")}
    imu_publisher = node.create_publisher(Imu, "/imu", 1000)
    rig = yaml.safe_load(open(folder / "rig.yaml"))
    mount = np.array(rig["cameras"][names[0]]["T_rig_cam"]).reshape(4, 4)
    wheels = {}
    wheel_publisher = node.create_publisher(Odometry, "/wheel_odometry", 100)
    for r in map(str.split, open(folder / "wheel_odometry.txt")) if args.wheels else []:
        if r[0] == "#":
            continue
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = Rotation.from_quat([float(v) for v in r[4:8]]).as_matrix(), [float(v) for v in r[1:4]]
        base, m = T @ np.linalg.inv(mount), Odometry()  # of the base, as a robot has it
        p, q = m.pose.pose.position, m.pose.pose.orientation
        m.header.stamp, m.header.frame_id, m.child_frame_id = stamp(nanoseconds(r[0])), "wheel_odom", "base_link"
        p.x, p.y, p.z = map(float, base[:3, 3])
        q.x, q.y, q.z, q.w = map(float, Rotation.from_matrix(base[:3, :3]).as_quat())
        wheels[nanoseconds(r[0])] = m
    poses, continuous = [], []
    node.create_subscription(PoseStamped, "/map_pose", lambda m: poses.append((m.header.stamp, m.pose)), 1000)
    node.create_subscription(Odometry, "/odometry", lambda m: continuous.append((m.header.stamp, m.pose.pose)), 1000)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    waiting = time.monotonic() + 30
    while any(p.get_subscription_count() == 0 for p in publishers.values()) or (imu and imu_publisher.get_subscription_count() == 0):
        if time.monotonic() > waiting:
            sys.exit("no node takes the images")
        time.sleep(0.05)

    def load(i):
        read = lambda n, k: cv2.imread(str(folder / n / lists[n, k][i][1]), cv2.IMREAD_UNCHANGED)
        return [(publishers[key], image(times[i], key[0], read(*key), "bgr8" if key[1] == "rgb" else "16UC1")) for key in publishers]

    late, begin, pool, ready, at = 0.0, None, concurrent.futures.ThreadPoolExecutor(3), [], 0
    ready = [pool.submit(load, i) for i in range(min(30, len(times)))]  # a second ahead
    concurrent.futures.wait(ready)
    for i, t in enumerate(times):
        messages = ready[i].result()
        ready[i] = None
        if len(ready) < len(times):
            ready.append(pool.submit(load, len(ready)))
        begin = begin or time.monotonic() - 1e-9 * (t - times[0])
        while at < len(imu) and imu[at][0] <= t + 5000000:  # with the images: those of the time in between and the next one
            m = Imu()
            m.header.stamp, m.header.frame_id = stamp(imu[at][0]), "imu"
            w, a = m.angular_velocity, m.linear_acceleration
            w.x, w.y, w.z, a.x, a.y, a.z = imu[at][1]
            imu_publisher.publish(m)
            at += 1
        delay = begin + 1e-9 * (t - times[0]) - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        late = max(late, -delay)
        if t in wheels:
            wheel_publisher.publish(wheels[t])
        for publisher, message in messages:
            publisher.publish(message)
    time.sleep(2.0)
    write(args.out, poses, mount)
    write(args.out.with_suffix(".odom"), continuous, mount)
    print(f"played {len(times)} frames of {len(names)} cameras, {len(poses)} poses came back, at most {1000 * late:.0f} ms late", flush=True)
    rclpy.shutdown()


def write(path, poses, mount):
    with open(path, "w") as file:
        for at, pose in poses:
            p, q = pose.position, pose.orientation
            base = np.eye(4)
            base[:3, :3], base[:3, 3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(), (p.x, p.y, p.z)
            T = base @ mount
            t = at.sec + 1e-9 * at.nanosec
            file.write(f"{t:.6f} " + " ".join(f"{v:.9f}" for v in (*T[:3, 3], *Rotation.from_matrix(T[:3, :3]).as_quat())) + "\n")


if __name__ == "__main__":
    main()
