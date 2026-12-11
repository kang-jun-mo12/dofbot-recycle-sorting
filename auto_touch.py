#!/usr/bin/env python3
"""Fingertip touch helper driven by the external camera.

  hover NAME X Y [Z]   move the closed fingertip to robot (X, Y, Z=3) cm (steepest pitch), photo,
                       zoomed crop around the target tile corner NAME with a pixel grid -> OUT/
  lower K              lower straight down from the current hover until contact / model z 0,
                       record the touch as OUT/ptK.json (+ photo), then lift back to the hover height
  up                   lift to z 8 above the current spot
Robot positions are the arm model (armctl FK/IK).  Guess plate->robot: --guess AX AY HEADING
"""
import argparse
import json
import math
import os
import sys
import time
import urllib.request

import cv2
import numpy as np

import armctl
import camera_pose_check as C

HERE = os.path.dirname(os.path.abspath(__file__))
API = "http://172.20.10.2:8091/api"
OUT = os.path.join(HERE, "calib_touch")
STATE = os.path.join(OUT, "state.json")


def get():
    return json.load(urllib.request.urlopen(API + "/servos", timeout=5))


def post(s, ms):
    req = urllib.request.Request(API + "/servos", data=json.dumps({"servos": [round(v, 2) for v in s], "ms": ms}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    return json.load(urllib.request.urlopen(req, timeout=5))


def pose(x, y, z, grip=178):
    r = math.hypot(x, y)
    s1 = 90 + math.degrees(math.atan2(y, x))
    for p in range(90, -61, -1):
        try:
            return [s1] + armctl.ik(r, z, p) + [90, grip], p
        except ValueError:
            pass
    raise SystemExit(f"unreachable x={x} y={y} z={z}")


def photo():
    data = urllib.request.urlopen("http://172.20.10.2:8090/external_full.jpg", timeout=10).read()
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def corner_px(name):
    dflt, K, D = C.load_default()
    cor = json.load(open(os.path.join(HERE, "plate_link_corners.json")))["corners_plate_cm"][name]
    p = dflt["camera_pose"]
    q, _ = cv2.fisheye.projectPoints(np.array([[[cor[0], cor[1], 0.0]]]), np.array(p["rvec_plate_to_camera"]),
                                     np.array(p["tvec_cm"]), K, D)
    return q.ravel()


def crop(img, cx, cy, path, half=(220, 160), step=20):
    x0, y0 = int(cx - half[0]), int(cy - half[1])
    c = img[max(0, y0):y0 + 2 * half[1], max(0, x0):x0 + 2 * half[0]].copy()
    c = cv2.resize(c, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    for k in range(0, 2 * half[0] + 1, step):
        cv2.line(c, (2 * k, 0), (2 * k, c.shape[0]), (0, 200, 255) if k % 100 == 0 else (0, 120, 160), 1)
        if k % 40 == 0:
            cv2.putText(c, str(x0 + k), (2 * k + 2, 14), 0, 0.42, (0, 0, 255), 1)
    for k in range(0, 2 * half[1] + 1, step):
        cv2.line(c, (0, 2 * k), (c.shape[1], 2 * k), (0, 200, 255) if k % 100 == 0 else (0, 120, 160), 1)
        if k % 40 == 0:
            cv2.putText(c, str(y0 + k), (2, 2 * k + 14), 0, 0.42, (0, 0, 255), 1)
    tx, ty = 2 * (cx - x0), 2 * (cy - y0)
    cv2.circle(c, (int(tx), int(ty)), 10, (255, 0, 255), 2)               # magenta = target corner
    cv2.imwrite(path, c)


def main():
    os.makedirs(OUT, exist_ok=True)
    cmd = sys.argv[1]
    st = json.load(open(STATE)) if os.path.exists(STATE) else {}
    if cmd == "hover":
        name, x, y = sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
        z = float(sys.argv[5]) if len(sys.argv) > 5 else 3.0
        s, p = pose(x, y, z)
        cur = get()["servos"]
        jump = max(abs(a - b) for a, b in zip(s[:4], cur[:4]))
        r = post(s, int(max(600, jump * 25)))
        if not r["ok"]:
            raise SystemExit(r)
        time.sleep(max(0.6, jump * 0.025) + 0.9)
        img = photo()
        cx, cy = corner_px(name)
        path = os.path.join(OUT, f"hover_{name}.jpg")
        crop(img, cx, cy, path)
        st.update({"name": name, "x": x, "y": y, "z": z, "pitch": p})
        json.dump(st, open(STATE, "w"))
        print(f"hover {name}: robot ({x:.2f}, {y:.2f}, {z}) pitch {p}; target corner pixel ({cx:.0f}, {cy:.0f}) -> {path}")
    elif cmd == "lower":
        k = sys.argv[2]
        x, y, z0 = st["x"], st["y"], st["z"]
        z, hit = z0, None
        while z > -0.6:
            z -= 0.15
            s, _ = pose(x, y, max(z, -0.6))
            r = post(s, 120)
            if not r["ok"]:
                hit = ("contact", round(z, 2))
                break
            time.sleep(0.07)
        time.sleep(0.8)
        g = get()
        reads = [get()["servos"] for _ in range(3)]
        sv = [float(np.mean([rr[i] for rr in reads])) for i in range(6)]
        f = armctl.fk(*sv[1:4])
        yaw = math.radians(sv[0] - 90)
        rec = {"servos": sv, "fk_r": f["tip"][0], "fk_z": f["tip"][1], "fk_x": f["tip"][0] * math.cos(yaw),
               "fk_y": f["tip"][0] * math.sin(yaw), "pitch": f["pitch"], "corner": st["name"],
               "commanded_xy": [x, y], "stopped": hit or ("model z", round(z, 2)), "blocked": g["blocked"]}
        json.dump(rec, open(os.path.join(OUT, f"pt{k}.json"), "w"), indent=1)
        img = photo()
        cx, cy = corner_px(st["name"])
        crop(img, cx, cy, os.path.join(OUT, f"touch_{k}_{st['name']}.jpg"))
        print(f"pt{k} ({st['name']}): stopped by {rec['stopped']}, FK x {rec['fk_x']:.2f} y {rec['fk_y']:.2f} z {rec['fk_z']:.2f}")
        s, _ = pose(x, y, z0)
        post(s, 700)
        time.sleep(1.2)
    elif cmd == "up":
        s, _ = pose(st["x"], st["y"], 8.0)
        post(s, 800)
        time.sleep(1.2)
        print("up")


if __name__ == "__main__":
    main()
