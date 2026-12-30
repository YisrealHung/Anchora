#!/usr/bin/env python3
# Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
"""Drives the robot along a route in Gazebo and records what its sensors see for `anchora_run --rig-dir`.

The simulation advances one image at a time and waits until all images have arrived: nothing is dropped,
however slow the computer is. See docs/design/19_simulation.md. Started by sim.launch.py.
"""
import collections
import concurrent.futures
import math
import pathlib
import sys
import time
import xml.etree.ElementTree as ElementTree

import cv2
import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile
from ros_gz_interfaces.srv import ControlWorld
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image, Imu

NAMES = ("front", "back", "left", "right")
CX, CY = 319.5, 239.5  # pixel centers are at whole numbers, as in OpenCV: the middle of 640 is 319.5
STEPS = 20  # per image
DEPTH_A, DEPTH_B, DEPTH_MAX = 0.0015, 0.0019, 6.5  # m: noise a + b z^2; farther is not kept
DEPTH_UNIT = 0.002  # m; finer would only store more noise
OPTICAL = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)  # camera axes (z ahead) in the link's (x ahead)


def matrix(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def nanoseconds(stamp):
    return stamp.sec * 10**9 + stamp.nanosec


def pose_of(message):
    p, q = message.pose.pose.position, message.pose.pose.orientation
    return matrix(Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(), [p.x, p.y, p.z])


def mounts(urdf):
    """base_link <- link, for the fixed joints of the robot."""
    out = {}
    for joint in ElementTree.fromstring(urdf).findall("joint"):
        if joint.get("type") == "fixed":
            origin = joint.find("origin")
            rpy, xyz = ([float(v) for v in origin.get(k).split()] for k in ("rpy", "xyz"))
            out[joint.find("child").get("link")] = matrix(Rotation.from_euler("xyz", rpy).as_matrix(), xyz)
    return out


class Follower:
    """Pure pursuit of a polyline; turns on the spot at sharp corners."""

    def __init__(self, points, speed):
        self.path, self.speed, self.at, self.ahead = [np.array(points[0], float)], speed, 0, 0.6
        for a, b in zip(points, points[1:]):
            a, b = np.array(a, float), np.array(b, float)
            n = max(1, math.ceil(np.linalg.norm(b - a) / 0.05))
            self.path += [a + (b - a) * k / n for k in range(1, n + 1)]

    def length(self):
        return sum(np.linalg.norm(b - a) for a, b in zip(self.path, self.path[1:]))

    def command(self, base):
        """(speed, turn rate), or None at the end."""
        position = base[:2, 3]
        while self.at < len(self.path) - 1 and np.linalg.norm(self.path[self.at] - position) < self.ahead:
            self.at += 1
        to = self.path[self.at] - position
        distance = np.linalg.norm(to)
        if self.at == len(self.path) - 1 and distance < 0.12:
            return None
        error = math.remainder(math.atan2(to[1], to[0]) - math.atan2(base[1, 0], base[0, 0]), 2 * math.pi)
        if abs(error) > 0.8:
            return 0.0, math.copysign(0.9, error)
        speed = self.speed * max(0.3, math.cos(error) ** 4) * min(1.0, max(distance / self.ahead, 0.25))
        return speed, float(np.clip(2 * speed * math.sin(error) / max(distance, 0.2), -0.9, 0.9))


class Recorder(Node):
    def __init__(self):
        super().__init__("anchora_recorder")
        text = lambda name, default="": self.declare_parameter(name, default).value
        self.out = pathlib.Path(text("out")).expanduser()
        self.seed = self.declare_parameter("seed", 1).value
        self.limit = self.declare_parameter("max_seconds", 0.0).value
        self.focal = self.declare_parameter("focal", 525.0).value
        route = yaml.safe_load(open(text("route")))
        self.dark = route.get("dark", [])
        self.follower = Follower(route["points"], route.get("speed", 1.0))
        x, y, yaw = route["start"]
        self.start = matrix(Rotation.from_euler("z", yaw).as_matrix(), [x, y, 0])
        links = mounts(text("robot_description"))
        self.cameras = [n for n in NAMES if n in links]
        self.base_from_camera = {n: links[n] @ matrix(OPTICAL, [0, 0, 0]) for n in self.cameras}
        self.base_from_imu = links.get("imu")
        # Meters to the second camera on the right of each, 0: none. It hangs on the first one.
        self.baseline = -links[self.cameras[0] + "_right"][1, 3] if self.cameras[0] + "_right" in links else 0.0
        self.kinds = {"rgb": "image", "depth": "depth_image", **({"right": "right_image"} if self.baseline else {})}
        self.images = {(n, k): {} for n in self.cameras for k in self.kinds.values()}
        self.truth, self.wheels, self.imu = {}, {}, collections.deque()
        self.offset = None
        qos = QoSProfile(depth=100)
        for name, kind in self.images:
            self.create_subscription(Image, f"/{name}/{kind}", lambda m, key=(name, kind): self.images[key].__setitem__(nanoseconds(m.header.stamp), m), qos)
        self.create_subscription(Odometry, "/true_odometry", lambda m: self.truth.__setitem__(nanoseconds(m.header.stamp), pose_of(m)), 1000)
        self.create_subscription(Odometry, "/wheel_odometry", lambda m: self.wheels.__setitem__(nanoseconds(m.header.stamp), pose_of(m)), 1000)
        self.create_subscription(Imu, "/imu", lambda m: self.imu.append(m), 2000)
        self.drive = self.create_publisher(Twist, "/cmd_vel", 1)
        self.world = self.create_client(ControlWorld, f"/world/{text('world')}/control")

    def wait(self, ready, seconds, what):
        end = time.monotonic() + seconds
        while not ready():
            rclpy.spin_once(self, timeout_sec=0.05)
            if time.monotonic() > end:
                raise RuntimeError(f"no {what} after {seconds:.0f} s")

    def step(self, n):
        request = ControlWorld.Request()
        request.world_control.pause = True
        request.world_control.multi_step = n
        future = self.world.call_async(request)
        self.wait(future.done, 20, "answer from Gazebo")

    def next_images(self, settling=False):
        """Advances to the next image; returns its time and the messages. The poses start after the first image."""
        self.step(STEPS)
        self.wait(lambda: all(self.images.values()), 120 if settling else 30, "images of " + ", ".join(sorted("/".join(k) for k, v in self.images.items() if not v)))
        stamps = {min(v) for v in self.images.values()}
        if len(stamps) != 1:
            raise RuntimeError(f"the cameras are not synchronous: {sorted(stamps)}")
        stamp = stamps.pop()
        if not settling:
            self.wait(lambda: stamp in self.truth and stamp in self.wheels, 10, "poses at the time of the images")
        return stamp, {k: v.pop(stamp) for k, v in self.images.items()}

    def color(self, seconds, rng, image):
        rgb = np.frombuffer(image.data, np.uint8).reshape(image.height, image.step)[:, :image.width * 3].reshape(image.height, image.width, 3)
        if any(a <= seconds < a + n for a, n in self.dark):  # the lights are off; the depth camera has its own
            rgb = np.clip(rng.normal(2.0, 2.0, rgb.shape), 0, 255).astype(np.uint8)
        return rgb[..., ::-1]

    def save(self, index, seconds, name, image, depth, right=None):
        rng = np.random.default_rng([self.seed, NAMES.index(name), index])
        bgr = self.color(seconds, rng, image)
        z = np.frombuffer(depth.data, np.float32).reshape(depth.height, depth.width)
        valid = np.isfinite(z) & (z > 0) & (z < DEPTH_MAX)
        z = np.where(valid, z, 0.0)
        noisy = z + (DEPTH_A + DEPTH_B * z * z) * rng.standard_normal(z.shape, np.float32)
        folder = self.out / name
        ok = cv2.imwrite(str(folder / f"rgb/{index:05d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if right is not None:
            ok &= cv2.imwrite(str(folder / f"right/{index:05d}.jpg"), self.color(seconds, rng, right), [cv2.IMWRITE_JPEG_QUALITY, 95])
        ok &= cv2.imwrite(str(folder / f"depth/{index:05d}.png"), np.where(valid, np.round(noisy / DEPTH_UNIT), 0).astype(np.uint16),
                          [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise RuntimeError(f"cannot write the images to {folder}")

    def write_rig(self):
        numbers = lambda T: "[" + ", ".join(f"{v:.12g}" for v in T.ravel()) + "]"
        lines = ["version: 1", "rig_name: gazebo_robot", "cameras:"]
        for n in self.cameras:
            lines.append(f"  {n}: {{model: pinhole_radtan, resolution: [640, 480], K: [{self.focal}, {self.focal}, {CX}, {CY}], D: [0, 0, 0, 0, 0], "
                         f"rolling_shutter: false, T_rig_cam: {numbers(self.base_from_camera[n])}}}")
        lines.append(f"rgbd_cameras: [{', '.join(self.cameras)}]")
        lines.append(f"depth: {{registered_to: {self.cameras[0]}, scale: {DEPTH_UNIT}, range: [0.3, 6.0], noise: {{a: {DEPTH_A}, b: {DEPTH_B}}}}}")
        if self.base_from_imu is not None:
            T = np.linalg.inv(self.base_from_camera[self.cameras[0]]) @ self.base_from_imu
            lines.append("imu: {rate_hz: 200, gyro_noise: 0.0002, gyro_walk: 0.00002, acc_noise: 0.003, acc_walk: 0.0003, "
                         f"T_cam_imu: {numbers(T)}}}")
        (self.out / "rig.yaml").write_text("\n".join(lines) + "\n")
        if self.baseline:
            (self.out / "stereo.yaml").write_text(f"baseline: {self.baseline:.6g}  # m, from every camera to the one on its right\n")

    def take_imu(self, file):
        """Averages three samples of 600 Hz to one of 200 Hz, at the time of the middle one."""
        while len(self.imu) >= 3:
            three = [self.imu.popleft() for _ in range(3)]
            values = np.mean([[getattr(getattr(m, k), a) for k in ("angular_velocity", "linear_acceleration") for a in "xyz"] for m in three], axis=0)
            file.write(f"{nanoseconds(three[1].header.stamp) * 1e-9:.6f} " + " ".join(f"{v:.8f}" for v in values) + "\n")

    def run(self):
        for n in self.cameras:
            for k in self.kinds:
                (self.out / n / k).mkdir(parents=True)
        self.write_rig()
        if not self.world.wait_for_service(60):
            raise RuntimeError("Gazebo does not answer")
        self.wait(lambda: all(self.count_publishers(f"/{n}/{k}") for n, k in self.images), 30, "camera topics")
        lists = {(n, k): open(self.out / n / f"{k}.txt", "w") for n in self.cameras for k in self.kinds}
        truth, wheels = open(self.out / "groundtruth.txt", "w"), open(self.out / "wheel_odometry.txt", "w")
        imu = open(self.out / "imu.txt", "w") if self.base_from_imu is not None else None
        if imu:
            imu.write("# timestamp gx gy gz ax ay az\n")
        print(f"route of {self.follower.length():.0f} m, cameras {', '.join(self.cameras)}, IMU {'yes' if imu else 'no'}", flush=True)

        def line(file, stamp, base):
            T = base @ self.base_from_camera[self.cameras[0]]
            q = Rotation.from_matrix(T[:3, :3]).as_quat()
            file.write(f"{stamp * 1e-9:.6f} " + " ".join(f"{v:.9f}" for v in (*T[:3, 3], *q)) + "\n")

        pool, pending = concurrent.futures.ThreadPoolExecutor(8), collections.deque()
        for _ in range(15):  # half a second to settle on the wheels
            self.next_images(settling=True)
        self.imu.clear()
        index, rest, first, began, traveled, last = 0, 0, None, time.monotonic(), 0.0, None
        while rest < 30:
            stamp, images = self.next_images()
            first = first or stamp
            if self.offset is None:  # the plugin may count from where the robot was put
                from_start = np.linalg.norm(self.truth[stamp][:2, 3]) < 0.3
                self.offset = self.start if from_start else np.eye(4)
            base = self.offset @ self.truth[stamp]
            traveled += 0.0 if last is None else np.linalg.norm(base[:3, 3] - last)
            last = base[:3, 3]
            for t in [t for t in self.truth if t <= stamp]:
                del self.truth[t]
            line(truth, stamp, base)
            line(wheels, stamp, self.wheels[stamp])
            for t in [t for t in self.wheels if t <= stamp]:
                del self.wheels[t]
            if imu:
                self.take_imu(imu)
            seconds = (stamp - first) * 1e-9
            for n in self.cameras:
                pending.append(pool.submit(self.save, index, seconds, n, *(images[n, k] for k in self.kinds.values())))
                for k in self.kinds:
                    lists[n, k].write(f"{stamp * 1e-9:.6f} {k}/{index:05d}.{'png' if k == 'depth' else 'jpg'}\n")
            while len(pending) > 64 or (pending and pending[0].done()):
                pending.popleft().result()
            command = None if self.limit and seconds >= self.limit else self.follower.command(base) if seconds >= 1.0 else (0.0, 0.0)
            twist = Twist()
            if command is None:
                rest += 1
            else:
                twist.linear.x, twist.angular.z = command
            self.drive.publish(twist)
            index += 1
            if index % 150 == 0:
                wall = time.monotonic() - began
                print(f"{index} frames, {seconds:.0f} s, {traveled:.0f} m, {index / wall:.1f} frames/s, at {base[0, 3]:.1f} {base[1, 3]:.1f}", flush=True)
        for p in pending:
            p.result()
        for f in [truth, wheels, *lists.values(), *([imu] if imu else [])]:
            f.close()
        print(f"RECORDED {index} frames, {traveled:.1f} m, {(time.monotonic() - began):.0f} s, in {self.out}", flush=True)


def main():
    rclpy.init()
    node = Recorder()
    try:
        node.run()
    except RuntimeError as e:
        sys.exit(f"FAILED: {e}")


if __name__ == "__main__":
    main()
