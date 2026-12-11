#!/usr/bin/env python3
"""Record a LYING object (Picnic carton, bag, bundle...) as the external camera sees it, before a manual
demo: footprint centre, long / short axis directions and sizes (robot coordinates), plus photos with the
outline and axes drawn. Runs the camera calibration first. Does NOT move the arm.

Usage: python record_box.py --name picnic --height 3.8 [--note "..."]
"""
import argparse
import json
import math
import os
import time

import cv2
import numpy as np

import bag_pick as B
import pick_place_calib as M

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="picnic")
    ap.add_argument("--height", type=float, default=3.8, help="height of the object as it lies, cm")
    ap.add_argument("--note", default="lying; recorded before the user's manual demo")
    a = ap.parse_args()
    try:
        st = M.get()["servos"]                          # teleop server (8091)
    except Exception:                                   # hand-teach server (8092) runs instead
        import urllib.request
        st = json.load(urllib.request.urlopen("http://172.20.10.2:8092/api/state", timeout=5))["servos"]
    H = a.height
    M.perceive("blue", H, ["blue"])                    # runs camera_pose_check (refuses with < 3 markers)
    region = M.LAST["mask"]
    p2r = B.calib()
    c, short, Ls, Ll = B.shape_from_region(region, p2r, H)
    longd = np.array([-short[1], short[0]])
    cur = json.load(open(os.path.join(HERE, "camera_current.json")))
    rec = {
        "name": a.name, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "note": a.note,
        "arm_servos_at_photo": st, "height_cm": H,
        "camera_turn_vs_default_deg": round(cur["turn_deg_vs_default"], 2),
        "centre_robot_cm": [round(float(v), 2) for v in c],
        "r_from_base_axis_cm": round(float(np.hypot(*c)), 2),
        "bearing_deg": round(math.degrees(math.atan2(c[1], c[0])), 1),
        "footprint_cm_at_half_height": [round(float(Ls), 2), round(float(Ll), 2)],
        "short_axis_deg": round(math.degrees(math.atan2(short[1], short[0])), 1),
        "long_axis_deg": round(math.degrees(math.atan2(longd[1], longd[0])), 1),
    }
    img = cv2.imread(os.path.join(HERE, cur["image"]))
    E = json.load(open(os.path.join(HERE, "extcam_extrinsics.json")))
    _, K, D = M.C.load_default()
    rv = np.array(E["robot_to_camera"]["rvec"], float).reshape(3, 1)
    tv = np.array(E["robot_to_camera"]["tvec_cm"], float).reshape(3, 1)

    def P(pts):
        return cv2.fisheye.projectPoints(np.array(pts, float).reshape(-1, 1, 3), rv, tv, K, D)[0].reshape(-1, 2).astype(int)
    vis = img.copy()
    cv2.drawContours(vis, cv2.findContours(region.astype(np.uint8), 0, 2)[0], -1, (0, 255, 255), 3)
    q = P([[*c, H / 2], [*(c + longd * Ll / 2), H / 2], [*(c + short * Ls / 2), H / 2]])
    cv2.drawMarker(vis, tuple(int(v) for v in q[0]), (0, 0, 255), cv2.MARKER_CROSS, 30, 3)
    cv2.arrowedLine(vis, tuple(int(v) for v in q[0]), tuple(int(v) for v in q[1]), (255, 0, 255), 3)
    cv2.arrowedLine(vis, tuple(int(v) for v in q[0]), tuple(int(v) for v in q[2]), (0, 255, 0), 3)
    d = os.path.join(HERE, "manual_demo")
    os.makedirs(d, exist_ok=True)
    stem = f"{a.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    cv2.imwrite(os.path.join(d, stem + "_raw.jpg"), img)
    o = q[0]
    y0, x0 = max(0, o[1] - 250), max(0, o[0] - 320)
    cv2.imwrite(os.path.join(d, stem + "_marked.jpg"), vis[y0:o[1] + 250, x0:o[0] + 320])
    rec["images"] = [stem + "_raw.jpg", stem + "_marked.jpg"]
    json.dump(rec, open(os.path.join(d, stem + ".json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in rec.items() if k != "images"}, ensure_ascii=False))
    print("saved", os.path.join("manual_demo", stem + ".json"))


if __name__ == "__main__":
    main()
