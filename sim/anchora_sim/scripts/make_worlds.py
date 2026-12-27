#!/usr/bin/env python3
# Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
"""Writes the test worlds: make_worlds.py OUT_DIR [--seed 1]

building.sdf: about 56 x 40 m of corridors, a hall and two rooms that look the same, with a corner of white
walls and thresholds on the floor. All textures are drawn here.
depot.sdf: the warehouse of Open Robotics (CC BY 4.0), downloaded by Gazebo when it is used.
"""
import argparse
import math
import pathlib

import cv2
import numpy as np

PX = 200  # texture pixels per meter
HEIGHT = 3.0
PANEL = 4.0


class Textures:
    def __init__(self, folder, seed):
        self.folder, self.rng, self.count = folder, np.random.default_rng(seed), 0
        folder.mkdir(parents=True, exist_ok=True)

    def save(self, image, name=None):
        name = name or f"t{self.count:03d}"
        self.count += 1
        cv2.imwrite(str(self.folder / f"{name}.png"), np.clip(image, 0, 255).astype(np.uint8))
        return f"textures/{name}.png"

    def paint(self, w, h, color, grain=2.5, patches=5.0):
        """A painted surface: unevenness over some decimeters and grain."""
        rng = self.rng
        soft = cv2.resize(rng.normal(0, patches, (max(h // 60, 2), max(w // 60, 2))).astype(np.float32), (w, h),
                          interpolation=cv2.INTER_CUBIC)
        return np.array(color, np.float32) + (soft + rng.normal(0, grain, (h, w)).astype(np.float32))[..., None]

    def poster(self, w, h):
        rng = self.rng
        image = np.full((h, w, 3), rng.uniform(120, 250, 3), np.float32)
        color = lambda: tuple(float(c) for c in rng.uniform(10, 245, 3))
        for _ in range(rng.integers(4, 10)):
            a = tuple(int(v) for v in rng.integers(0, (w, h)))
            b = tuple(int(v) for v in rng.integers(0, (w, h)))
            kind = rng.integers(3)
            if kind == 0:
                cv2.rectangle(image, a, b, color(), -1)
            elif kind == 1:
                cv2.circle(image, a, int(rng.integers(8, max(w // 4, 9))), color(), -1, cv2.LINE_AA)
            else:
                cv2.line(image, a, b, color(), int(rng.integers(2, 9)), cv2.LINE_AA)
        y = int(rng.integers(20, max(h // 2, 21)))
        ink = color()
        while y < h - 6:
            text = "".join(chr(c) for c in rng.integers(65, 91, rng.integers(5, 16)))
            cv2.putText(image, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, float(rng.uniform(0.4, 0.9)), ink, 1 + int(rng.integers(2)),
                        cv2.LINE_AA)
            y += int(rng.integers(18, 45))
        cv2.rectangle(image, (0, 0), (w - 1, h - 1), (30, 30, 30), 3)
        return image

    def wall(self, width, style):
        rng = self.rng
        w, h = int(width * PX), int(HEIGHT * PX)
        if style == "white":
            return self.save(self.paint(w, h, (235, 236, 238), 0.6, 0.8))
        if style == "brick":
            image = self.paint(w, h, (170, 178, 182), 6)
            for row in range(0, h, 16):
                for x in range(-50 + 25 * (row // 16 % 2), w, 50):
                    shade = rng.uniform(0.7, 1.15)
                    cv2.rectangle(image, (x + 1, row + 1), (x + 47, row + 13), (62 * shade, 82 * shade, 150 * shade), -1)
            image += rng.normal(0, 5, (h, w, 1))
        else:
            base = [(196, 214, 222), (214, 208, 190), (190, 212, 196), (205, 205, 212)][int(rng.integers(4))]
            image = self.paint(w, h, base)
        x = int(rng.uniform(0.1, 0.6) * PX)
        while x < w - int(0.5 * PX):
            if rng.random() < 0.2 and x + int(1.0 * PX) < w:  # a door
                dw, dh = int(0.95 * PX), int(2.1 * PX)
                door = self.paint(dw, dh, (70, 105, 150) if rng.random() < 0.5 else (150, 140, 120), 4, 9)
                cv2.rectangle(door, (0, 0), (dw - 1, dh - 1), (40, 45, 50), 10)
                cv2.circle(door, (dw - 28, dh // 2), 9, (190, 200, 205), -1, cv2.LINE_AA)
                sign = self.poster(int(0.3 * PX), int(0.2 * PX))
                door[60:60 + sign.shape[0], dw // 2 - 30:dw // 2 - 30 + sign.shape[1]] = sign
                image[h - dh:h, x:x + dw] = door
                x += dw
            else:
                pw, ph = int(rng.uniform(0.4, 1.1) * PX), int(rng.uniform(0.5, 1.2) * PX)
                pw = min(pw, w - x - 4)
                y = int(rng.uniform(0.6, 1.2) * PX)
                image[y:y + ph, x:x + pw] = self.poster(pw, ph)
                x += pw
            x += int(rng.uniform(0.3, 1.0) * PX)
        image[h - int(0.1 * PX):] = image[h - int(0.1 * PX):] * 0.45  # baseboard
        return self.save(image)

    def floor(self, k):
        n = int(PANEL * PX)
        image = self.paint(n, n, (150, 156, 160), 3, 7)
        rng = self.rng
        for _ in range(2600):  # terrazzo
            c = tuple(int(v) for v in rng.integers(0, n, 2))
            cv2.circle(image, c, int(rng.integers(1, 6)), tuple(float(v) for v in rng.uniform(70, 230, 3)), -1, cv2.LINE_AA)
        for v in range(0, n, n // 8):
            cv2.line(image, (v, 0), (v, n), (105, 108, 110), 2)
            cv2.line(image, (0, v), (n, v), (105, 108, 110), 2)
        return self.save(image, f"floor{k}")

    def ceiling(self):
        n = int(PANEL * PX) // 2
        image = self.paint(n, n, (222, 224, 226), 1.5, 2)
        for v in range(0, n, n // 6):
            cv2.line(image, (v, 0), (v, n), (190, 192, 194), 2)
            cv2.line(image, (0, v), (n, v), (190, 192, 194), 2)
        cv2.rectangle(image, (n // 3, n // 6), (2 * n // 3, n // 3), (255, 255, 255), -1)
        return self.save(image, "ceiling")

    def crate(self):
        rng = self.rng
        n = int(0.9 * PX)
        image = self.paint(n, n, rng.uniform(70, 200, 3), 6, 14)
        for v in range(0, n, n // 5):
            cv2.line(image, (0, v), (n, v), (50, 55, 60), 2)
        label = self.poster(int(0.4 * PX), int(0.35 * PX))
        y, x = rng.integers(8, n - 90, 2)
        image[y:y + label.shape[0], x:x + label.shape[1]] = label
        return self.save(image)


HEAD = """<?xml version="1.0"?>
<!-- Made by make_worlds.py. -->
<sdf version="1.9">
<world name="{name}">
  <!-- 20 steps per image (30 Hz) and 3 per IMU sample (200 Hz). -->
  <physics name="steps" type="ode"><max_step_size>0.001666666667</max_step_size><real_time_factor>0</real_time_factor></physics>
  <gravity>0 0 -9.81</gravity>
  <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
  <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
  <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
  <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
  <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
  <scene><ambient>{ambient}</ambient><background>0.6 0.65 0.7 1</background><grid>false</grid><shadows>{shadows}</shadows></scene>
"""

GROUND = """  <model name="ground"><static>true</static><link name="link"><collision name="c"><geometry><plane><normal>0 0 1</normal>
    <size>300 300</size></plane></geometry><surface><friction><ode><mu>1</mu><mu2>1</mu2></ode></friction></surface></collision></link></model>
"""


def light(name, direction, level):
    return (f'  <light type="directional" name="{name}"><pose>0 0 20 0 0 0</pose><cast_shadows>false</cast_shadows>'
            f'<intensity>1</intensity><diffuse>{level} {level} {level} 1</diffuse><specular>0 0 0 1</specular>'
            f'<direction>{direction}</direction></light>\n')


class Building:
    def __init__(self, textures):
        self.t, self.parts, self.bumps = textures, [], []

    def box(self, x, y, z, sx, sy, sz, texture, yaw=0.0):
        self.parts.append(
            f'<visual name="v{len(self.parts)}"><pose>{x:.4f} {y:.4f} {z:.4f} 0 0 {yaw:.5f}</pose><geometry><box><size>'
            f'{sx:.4f} {sy:.4f} {sz:.4f}</size></box></geometry><material><diffuse>1 1 1 1</diffuse><ambient>1 1 1 1</ambient>'
            f'<specular>0 0 0 1</specular><pbr><metal><albedo_map>{texture}</albedo_map><roughness>1</roughness>'
            f'<metalness>0</metalness></metal></pbr></material></visual>')

    def wall(self, x1, y1, x2, y2, side, style="paint", textures=None):
        """Panels from (x1, y1) to (x2, y2). side: the unit direction away from the room that sees them.
        textures: those of an earlier call, to look the same. Returns the textures used."""
        length, yaw, used = math.hypot(x2 - x1, y2 - y1), math.atan2(y2 - y1, x2 - x1), []
        n = max(1, math.ceil(length / PANEL - 1e-6))
        for k in range(n):
            f = (k + 0.5) / n
            texture = textures[k] if textures else self.t.wall(length / n, style)
            used.append(texture)
            self.box(x1 + f * (x2 - x1) + 0.015 * side[0], y1 + f * (y2 - y1) + 0.015 * side[1], HEIGHT / 2, length / n, 0.03,
                     HEIGHT, texture, yaw)
        return used

    def area(self, x1, y1, x2, y2, floors, ceiling):
        """Floor and ceiling of a rectangle, in tiles of about PANEL."""
        nx, ny = max(1, round((x2 - x1) / PANEL)), max(1, round((y2 - y1) / PANEL))
        sx, sy = (x2 - x1) / nx, (y2 - y1) / ny
        for i in range(nx):
            for j in range(ny):
                x, y = x1 + (i + 0.5) * sx, y1 + (j + 0.5) * sy
                self.box(x, y, -0.01, sx, sy, 0.02, floors[int(self.t.rng.integers(len(floors)))])
                self.box(x, y, HEIGHT + 0.01, sx, sy, 0.02, ceiling)

    def bump(self, x, y, sx, sy, height):
        k = len(self.bumps)
        shape = f"<geometry><box><size>{sx} {sy} {2 * height}</size></box></geometry>"
        self.bumps.append(f'<collision name="b{k}"><pose>{x} {y} 0 0 0 0</pose>{shape}</collision><visual name="b{k}"><pose>{x} {y} '
                          f'0 0 0 0</pose>{shape}<material><diffuse>.35 .35 .37 1</diffuse><ambient>.35 .35 .37 1</ambient></material></visual>')

    def make(self):
        t, wall = self.t, self.wall
        n, s, e, w = (0, 1), (0, -1), (1, 0), (-1, 0)
        floors, ceiling = [t.floor(k) for k in range(8)], t.ceiling()
        for a in [(0, 0, 56, 3), (0, 3, 3, 37), (0, 37, 33, 40), (28.5, 3, 31.5, 12), (28.5, 28, 31.5, 37), (22, 12, 38, 28)]:
            self.area(*a, floors, ceiling)
        # South corridor, with the doors of the two rooms.
        wall(0, 0, 56, 0, s)
        for x1, x2 in [(3, 10.2), (11.8, 28.5), (31.5, 46.2), (47.8, 56)]:
            wall(x1, 3, x2, 3, n)
        wall(56, 0, 56, 3, e)
        # West and north corridors: their common corner is white.
        wall(0, 0, 0, 34, w)
        wall(0, 34, 0, 40, w, "white")
        wall(3, 3, 3, 34, e)
        wall(3, 34, 3, 37, e, "white")
        wall(0, 40, 6, 40, n, "white")
        wall(3, 37, 6, 37, s, "white")
        wall(6, 40, 33, 40, n)
        wall(6, 37, 28.5, 37, s)
        wall(31.5, 37, 33, 37, s)
        wall(33, 37, 33, 40, e)
        # The passages to the hall, and the hall.
        for y1, y2 in [(3, 12), (28, 37)]:
            wall(28.5, y1, 28.5, y2, w)
            wall(31.5, y1, 31.5, y2, e)
        for x1, x2 in [(22, 28.5), (31.5, 38)]:
            wall(x1, 12, x2, 12, s, "brick")
            wall(x1, 28, x2, 28, n)
        wall(22, 12, 22, 28, w)
        wall(38, 12, 38, 28, e, "brick")
        pillar = t.wall(1.0, "brick")
        for x, y in [(28, 18), (28, 22.5), (33.2, 18), (33.2, 22)]:
            self.box(x, y, HEIGHT / 2, 0.6, 0.6, HEIGHT, pillar)
        crates = [t.crate() for _ in range(12)]
        for k, (x, y) in enumerate([(22.6, 13), (22.7, 19.5), (23, 27.2), (37.3, 13.2), (37.4, 20), (37, 27.3), (30.5, 20), (30.6, 21.1)]):
            size = 0.7 + 0.1 * (k % 4)
            self.box(x, y, size / 2, size, size, size, crates[k], 0.35 * k)
            self.box(x + 0.05, y, size + 0.25, 0.5, 0.5, 0.5, crates[(k + 5) % 12], 0.8 * k)
        # Along the walls of the corridors.
        for k, (x, y) in enumerate([(7, 0.35), (19, 2.65), (25.5, 0.35), (37, 2.65), (41, 0.35), (52.5, 0.4), (0.35, 9), (2.65, 16),
                                    (0.35, 23.5), (2.65, 29), (11, 39.6), (17, 37.4), (23.5, 39.6)]):
            self.box(x, y, 0.45, 0.6, 0.6, 0.9, crates[k % 12], 0.1 * k)
        # Two rooms with the same textures and the same furniture.
        seen = {}
        for x0 in (8.0, 44.0):
            self.area(x0, 3.06, x0 + 6, 9, floors[:1], ceiling)
            for name, a in {"back": (x0, 9, x0 + 6, 9, n), "west": (x0, 3.06, x0, 9, w), "east": (x0 + 6, 3.06, x0 + 6, 9, e),
                            "door1": (x0, 3.06, x0 + 2.2, 3.06, s), "door2": (x0 + 3.8, 3.06, x0 + 6, 3.06, s)}.items():
                seen[name] = wall(*a, textures=seen.get(name))
            for k, (dx, dy) in enumerate([(0.6, 8.4), (5.3, 8.3), (5.4, 5.6), (0.5, 5.0)]):
                self.box(x0 + dx, dy, 0.5, 0.8, 0.8, 1.0, crates[8 + k], 0.2 * k)
        # Thresholds across the way, and plates that lift one wheel.
        for x, y, sx, sy, h in [(11, 3.03, 1.6, 0.1, 0.006), (47, 3.03, 1.6, 0.1, 0.006), (30, 3.0, 3, 0.08, 0.005),
                                (30, 12, 3, 0.08, 0.005), (30, 28, 3, 0.08, 0.005), (30, 37, 3, 0.08, 0.005), (20, 1.5, 0.05, 3, 0.004),
                                (38, 1.5, 0.05, 3, 0.004), (15, 38.5, 0.05, 3, 0.005), (1.5, 20, 3, 0.05, 0.004), (24, 1.7, 0.3, 0.3, 0.004),
                                (1.3, 11, 0.3, 0.3, 0.004), (24, 38.3, 0.3, 0.3, 0.004), (26.2, 20, 0.3, 0.3, 0.003)]:
            self.bump(x, y, sx, sy, h)
        return (HEAD.format(name="building", ambient="0.55 0.55 0.55 1", shadows="false") + light("one", "-0.5 0.35 -0.6", 0.7) +
                light("two", "0.6 -0.3 0.5", 0.5) + GROUND + '  <model name="building"><static>true</static><link name="link">\n    ' +
                "\n    ".join(self.parts + self.bumps) + "\n  </link></model>\n</world></sdf>\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=pathlib.Path)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    building = Building(Textures(args.out / "textures", args.seed)).make()
    (args.out / "building.sdf").write_text(building.replace(">textures/", f">{args.out.resolve()}/textures/"))
    depot = (HEAD.format(name="depot", ambient="0.7 0.7 0.7 1", shadows="false") + light("one", "-0.5 0.35 -0.9", 0.6) + GROUND +
             "  <include><uri>https://fuel.gazebosim.org/1.0/OpenRobotics/models/Depot</uri></include>\n</world></sdf>\n")
    (args.out / "depot.sdf").write_text(depot)
    print(f"{building.count('<visual')} parts, {len(list((args.out / 'textures').glob('*.png')))} textures in {args.out}")


if __name__ == "__main__":
    main()
