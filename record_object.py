#!/usr/bin/env python3
"""Record where the external camera sees an object (robot frame) and its height, before a manual demo.

(camera calibration frame: plate surface = z 0)
Height: for an object seen from the side, the outline method (pick_place_calib.object_geometry).
For an object almost under the camera (only its top face visible) that fails, so the top face's
apparent diameter is matched to a known real diameter (--diameter): the top is at the height where
the back-projected outline is that wide.

Usage: python record_object.py --name yakult [--diameter 3.8] [--note "..."]
Writes manual_demo/<name>_<time>.json and the annotated image next to it.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np

import bag_pick as B
import pick_place_calib as M

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="object")
    ap.add_argument("--diameter", type=float, default=None, help="real top diameter in cm (round objects)")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    out = subprocess.run([sys.executable, os.path.join(HERE, "pick_place_calib.py"), "--dry", "--target", "blue",
                          "--grasp", "top"], capture_output=True, text=True, cwd=HERE).stdout
    cur = json.load(open(os.path.join(HERE, "camera_current.json")))
    img = cv2.imread(os.path.join(HERE, cur["image"]))
    det = cv2.imread(os.path.join(HERE, "cam_ref", "pick_detect.jpg"))
    hsv = cv2.cvtColor(det, cv2.COLOR_BGR2HSV)                    # the red outline drawn by the detector
    red = cv2.inRange(hsv, (0, 150, 120), (8, 255, 255)) | cv2.inRange(hsv, (172, 150, 120), (180, 255, 255))
    cnts = [c for c in cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0] if cv2.contourArea(c) > 500]
    if not cnts:
        raise SystemExit("object outline not found:\n" + out)
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float) * (img.shape[1] / det.shape[1])
    cen = c.mean(0)
    p2r = B.calib()
    E = json.load(open(os.path.join(HERE, "extcam_extrinsics.json")))
    cam = np.array(E["camera_position_robot_cm"])
    rec = {"name": a.name, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "note": a.note,
           "camera_robot_cm": cam.round(2).tolist(), "detector_output": out.strip().splitlines()}

    def width_at(z):
        G = p2r(c, z)
        return float(max(np.ptp(G @ np.array([math.cos(t), math.sin(t)])) for t in np.linspace(0, math.pi, 36)))

    rec["outline_width_on_plate_cm"] = round(width_at(0.0), 2)
    if a.diameter:
        lo, hi = 0.0, cam[2] - 3
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if width_at(mid) > a.diameter else (lo, mid)
        ztop = (lo + hi) / 2
        rec["diameter_assumed_cm"] = a.diameter
        rec["height_cm"] = round(ztop, 2)
        rec["top_centre_robot_cm"] = p2r(cen, ztop)[0].round(2).tolist()
        rec["axis_centre_on_plate_cm"] = rec["top_centre_robot_cm"]   # upright: the axis is under the top centre
    ctr = p2r(cen, 0.0)[0]
    rec["outline_centre_at_plate_cm"] = ctr.round(2).tolist()
    xy = np.array(rec.get("axis_centre_on_plate_cm", ctr))
    rec["r_from_base_axis_cm"] = round(float(np.hypot(*xy)), 2)
    rec["bearing_deg"] = round(math.degrees(math.atan2(xy[1], xy[0])), 1)
    rec["horizontal_dist_camera_to_object_cm"] = round(float(np.hypot(*(xy - cam[:2]))), 2)
    d = os.path.join(HERE, "manual_demo")
    os.makedirs(d, exist_ok=True)
    stem = f"{a.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    shutil.copy(os.path.join(HERE, "cam_ref", "pick_detect.jpg"), os.path.join(d, stem + "_detect.jpg"))
    shutil.copy(os.path.join(HERE, cur["image"]), os.path.join(d, stem + "_raw.jpg"))
    rec["images"] = [stem + "_detect.jpg", stem + "_raw.jpg"]
    json.dump(rec, open(os.path.join(d, stem + ".json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(rec, indent=1, ensure_ascii=False))
    print("saved", os.path.join("manual_demo", stem + ".json"))


if __name__ == "__main__":
    main()
