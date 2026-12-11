#!/usr/bin/env python3
"""Pick a soft / crumpled object (vinyl bag), LIFT it and carry it to a colour paper, checking with
the external camera that it really left the plate (it is not dragged). Calibration only.

Each attempt: gripper fully open -> down to the grip height -> squeeze -> lift high -> carry above the
paper. There the original spot is free of the arm, so the camera can see whether the object is still
lying there. If it is, go back and try again with another grip height / point (up to 3 attempts).
Only when it is gone (= in the gripper) is it lowered onto the paper and released.

Usage: python soft_pick.py [--target blue] [--height 3]
"""
import argparse
import json
import math
import os
import time
import urllib.request

import cv2
import numpy as np

import pick_place_calib as M

HERE = os.path.dirname(os.path.abspath(__file__))


def photo():
    d = urllib.request.urlopen("http://172.20.10.2:8090/external_full.jpg", timeout=10).read()
    return cv2.imdecode(np.frombuffer(d, np.uint8), cv2.IMREAD_COLOR)


def object_mask(img):
    """same object definition as the detector: bright or colourful on the dark plate"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return (cv2.inRange(hsv, (0, 0, 110), (180, 255, 255)) | cv2.inRange(hsv, (0, 90, 60), (180, 255, 255))) > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="blue")
    ap.add_argument("--height", type=float, default=3.0)
    a = ap.parse_args()
    M.arm_up()
    print("0. arm up")
    (wx, wy), _, H, width, depth, face, paper = M.perceive(a.target, a.height, [a.target])
    cur = json.load(open(os.path.join(HERE, "camera_current.json")))
    before = cv2.imread(os.path.join(HERE, cur["image"]))
    # where the object lies in the image (its pixels before picking)
    det = cv2.imread(os.path.join(HERE, "cam_ref", "pick_detect.jpg"))
    obj_before = object_mask(before)
    # restrict to the blob around the object's image position
    E = json.load(open(os.path.join(HERE, "extcam_extrinsics.json")))
    dflt, K, D = M.C.load_default()
    q, _ = cv2.fisheye.projectPoints(np.array([[[wx, wy, 0.0]]]), np.array(E["robot_to_camera"]["rvec"]),
                                     np.array(E["robot_to_camera"]["tvec_cm"]), K, D)
    px = q.ravel().astype(int)
    n, lab, st, cen = cv2.connectedComponentsWithStats(obj_before.astype(np.uint8))
    k = lab[px[1], px[0]]
    if k == 0:                                          # nearest blob
        d2 = [np.hypot(*(cen[j] - px)) if st[j, 4] > 2000 else 1e9 for j in range(1, n)]
        k = 1 + int(np.argmin(d2))
    region = lab == k
    print(f"object region: {region.sum()} px around pixel {tuple(px)}")

    # paper drop point (centre if reachable)
    pc, u, inner, outer = paper
    dx, dy = (pc if np.linalg.norm(pc) <= M.MAX_DROP_R else u * M.MAX_DROP_R)
    rad = np.array([wx, wy]) / math.hypot(wx, wy)
    long_dir = np.array([-face[1], face[0]]) if width < depth else face
    tries = [(0.8, 0.0), (0.3, 1.5), (1.5, -1.5)]           # (grip height above the plate, shift along the long axis)
    OPEN, CLOSE = 6, 180
    for t, (grip, shift) in enumerate(tries, 1):
        gx, gy = np.array([wx, wy]) + long_dir * shift
        zh, zg = M.Z0 + H + 3, M.Z0 + grip
        pp = M.pitch_for(gx, gy, [zh, zg])
        M.slow_to(M.pose(gx, gy, zh, pp, OPEN))
        z = zh
        while z > zg + 1e-6:
            z = max(zg, z - 0.4)
            r = M.rq("/servos", {"servos": [round(v, 2) for v in M.pose(gx, gy, z, pp, OPEN)], "ms": 150})
            if not r["ok"]:
                M.rq("/stop")
                break
            time.sleep(0.12)
        time.sleep(0.5)
        M.send(M.pose(gx, gy, z, pp, CLOSE), 1500)
        # lift high (object clearly off the plate), then carry above the paper
        zc = M.Z0 + 9.0
        p = pp
        for zz in np.linspace(z, zc, 5)[1:]:
            p = M.pitch_for(gx, gy, [zz], near=p)
            M.send(M.pose(gx, gy, zz, p, CLOSE), 500)
        a0, a1 = math.atan2(gy, gx), math.atan2(dy, dx)
        r0, r1 = math.hypot(gx, gy), math.hypot(dx, dy)
        for kk in range(1, 7):
            tt = kk / 6
            ang, rr = a0 + (a1 - a0) * tt, r0 + (r1 - r0) * tt
            x, y = rr * math.cos(ang), rr * math.sin(ang)
            p = M.pitch_for(x, y, [zc], near=p)
            M.send(M.pose(x, y, zc, p, CLOSE), 700)
        time.sleep(0.4)
        after = object_mask(photo())
        still = (after & region).sum() / max(1, region.sum())
        print(f"attempt {t}: grip {grip} cm, shift {shift:+.1f} cm -> {100 * still:.0f}% of the object still on the plate")
        if still < 0.35:
            print("   lifted - carrying it")
            break
        print("   not in the gripper - open and try again")
        M.send(M.pose(dx, dy, zc, p, OPEN), 800)
    else:
        M.arm_up()
        raise SystemExit("could not lift it in 3 attempts")
    # set down on the paper: bottom of the bag at the paper
    zt = M.Z0 + 1.0
    for zz in np.linspace(zc, zt, 6)[1:]:
        p = M.pitch_for(dx, dy, [zz], near=p)
        M.send(M.pose(dx, dy, zz, p, CLOSE), 450)
    time.sleep(0.4)
    M.send(M.pose(dx, dy, zt, p, OPEN), 900)
    print("set down on the paper and released")
    for z2 in (zt + 3, zt + 6):
        p = M.pitch_for(dx, dy, [z2], near=p)
        M.send(M.pose(dx, dy, z2, p, OPEN), 600)
    M.arm_up()
    print("arm up")


if __name__ == "__main__":
    main()
