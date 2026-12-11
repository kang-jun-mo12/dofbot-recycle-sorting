#!/usr/bin/env python3
"""Record a standing Yoplait cup (square rim on top) as the external camera sees it, before a manual
demo: rim-square centre / orientation / side normals in robot coordinates, plus the photos.
Does NOT move the arm (make sure it does not hide the cup).

Usage: python record_cup.py [--note "..."]
"""
import argparse
import json
import math
import os
import shutil
import time

import cv2
import numpy as np

import pick_place_calib as M

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--note", default="upright, square rim on top, open; recorded before the user's manual demo")
    a = ap.parse_args()
    st = M.get()["servos"]
    H = 5.5
    obj, drop, H, width, depth, face, paper = M.perceive("blue", H, ["blue"], upright="cup")
    c, e1, side = M.rim_square(H)
    E = json.load(open(os.path.join(HERE, "extcam_extrinsics.json")))
    cam = np.array(E["camera_position_robot_cm"])
    cur = json.load(open(os.path.join(HERE, "camera_current.json")))
    ang = math.degrees(math.atan2(e1[1], e1[0])) % 90
    rec = {
        "name": "yoplait", "time": time.strftime("%Y-%m-%d %H:%M:%S"), "note": a.note,
        "arm_servos_at_photo": st,
        "camera_turn_vs_default_deg": round(cur["turn_deg_vs_default"], 2),
        "cylinder_fit_axis_robot_cm": [round(float(v), 2) for v in obj],
        "rim_square_centre_robot_cm": [round(float(v), 2) for v in c],
        "rim_square_side_cm": round(float(side), 2),
        "rim_edge_angle_deg_mod90": round(ang, 1),
        "rim_side_normals_deg": sorted(round((ang + k * 90 + 180) % 360 - 180, 1) for k in range(4)),
        "height_cm": H, "body_width_cm": round(float(width), 2),
        "r_from_base_axis_cm": round(float(np.hypot(*c)), 2),
        "bearing_deg": round(math.degrees(math.atan2(c[1], c[0])), 1),
        "camera_horizontal_offset_cm": round(float(np.hypot(*(c - cam[:2]))), 2),
        "blue_paper_drop_robot_cm": [round(float(v), 2) for v in drop],
    }
    d = os.path.join(HERE, "manual_demo")
    os.makedirs(d, exist_ok=True)
    stem = "yoplait_" + time.strftime("%Y%m%d_%H%M%S")
    img = cv2.imread(os.path.join(HERE, cur["image"]))
    cv2.imwrite(os.path.join(d, stem + "_raw.jpg"), img)
    shutil.copy(os.path.join(HERE, "cam_ref", "pick_detect.jpg"), os.path.join(d, stem + "_detect.jpg"))
    # rim square drawn on the photo, for checking
    rv = np.array(E["robot_to_camera"]["rvec"], float).reshape(3, 1)
    tv = np.array(E["robot_to_camera"]["tvec_cm"], float).reshape(3, 1)
    _, K, D = M.C.load_default()

    def P(pts):
        return cv2.fisheye.projectPoints(np.array(pts, float).reshape(-1, 1, 3), rv, tv, K, D)[0].reshape(-1, 2).astype(int)
    e2 = np.array([-e1[1], e1[0]])
    s = side / 2
    q = P([[*(c + e1 * i * s + e2 * j * s), H] for i, j in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
    cv2.polylines(img, [q], True, (0, 255, 255), 3)
    o = P([[*c, H]])[0]
    cv2.drawMarker(img, tuple(int(v) for v in o), (0, 0, 255), cv2.MARKER_CROSS, 30, 3)
    y0, x0 = max(0, o[1] - 200), max(0, o[0] - 250)
    cv2.imwrite(os.path.join(d, stem + "_rim.jpg"), img[y0:o[1] + 200, x0:o[0] + 250])
    rec["images"] = [stem + "_raw.jpg", stem + "_detect.jpg", stem + "_rim.jpg"]
    json.dump(rec, open(os.path.join(d, stem + ".json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(rec, indent=1, ensure_ascii=False))
    print("saved", os.path.join("manual_demo", stem + ".json"))


if __name__ == "__main__":
    main()
