#!/usr/bin/env python3
"""Move the closed gripper's fingertip through a list of poses, and at each one
save an external-camera frame plus the fingertip's robot coordinates (from the
read-back servo angles), for camera-to-robot calibration.

Robot frame (cm): origin on the table under the base axis, X forward (servo1=90),
Y left (servo1 > 90 turns left), Z up.

Usage: python calib_collect.py OUT_DIR
Writes OUT_DIR/pNN.jpg and OUT_DIR/points.json
"""
import json
import math
import os
import re
import subprocess
import sys

import cv2

import armctl
from snap import grab

CONTAINER = "frosty_kapitsa"
ARMCTL = "~/dofbot_tools/armctl.py"

# (servo1, r, z) -- low points stay at r <= 24 in the can/pack directions
POSES = [
    (95, 24, 16), (85, 26, 15), (80, 24, 10), (80, 18, 4),
    (95, 16, 4), (95, 22, 8), (110, 18, 4), (110, 24, 7),
    (110, 26, 16), (125, 22, 14), (125, 18, 6), (140, 20, 4), (140, 26, 10),
]


def pick_pitch(r, z):
    ok = []
    for p in range(-10, 81, 2):
        try:
            armctl.ik(r, z, p)
            ok.append(p)
        except ValueError:
            pass
    if not ok:
        raise ValueError(f"no pitch reaches r={r} z={z}")
    return ok[len(ok) // 2]


def run(args):
    cmd = f"docker exec -i {CONTAINER} python3 - {args} < {ARMCTL}"
    out = subprocess.run(["ssh", "-o", "BatchMode=yes", "yahboom", cmd],
                         capture_output=True, text=True, timeout=60)
    text = out.stdout + out.stderr
    if out.returncode != 0 or "STALL" in text:
        raise SystemExit(f"arm command failed: {args}\n{text}")
    return text


# far points near the can/pack region; entries with capture=False are only via-points
POSES_FAR = [
    (75, 31, 6, True), (80, 33, 9, True), (80, 30, 16, False), (98, 30, 16, True),
    (116, 31, 10, True), (125, 33, 7, True), (140, 30, 8, True),
]


def main():
    out_dir = sys.argv[1]
    far = "--far" in sys.argv
    os.makedirs(out_dir, exist_ok=True)
    points = []
    plan = POSES_FAR if far else [(s1, r, z, True) for s1, r, z in POSES]
    prefix = "q" if far else "p"
    i = 0
    for s1, r, z, capture in plan:
        p = pick_pitch(r, z)
        run(f"joints {s1} - - - - - 900")
        text = run(f"pose {r} {z} {p} 1300")
        if not capture:
            continue
        servos =[int(v) for v in re.search(r"servos=\[([^\]]+)\]", text.splitlines()[-1]).group(1).split(",")]
        f = armctl.fk(*servos[1:4])
        rr, zz = f["tip"]
        yaw = math.radians(servos[0] - 90)
        xyz = [rr * math.cos(yaw), rr * math.sin(yaw), zz]
        img = grab("external")
        name = f"{prefix}{i:02d}.jpg"
        i += 1
        cv2.imwrite(os.path.join(out_dir, name), img)
        points.append({"img": name, "servos": servos, "xyz": [round(v, 2) for v in xyz], "pitch": round(f["pitch"], 1)})
        print(name, servos, [round(v, 1) for v in xyz])
    json.dump(points, open(os.path.join(out_dir, f"points_{prefix}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
