#!/usr/bin/env python3
"""External camera <-> robot frame calibration and pixel-to-robot conversion.

Robot frame (cm): origin on the table under the base axis, X forward, Y left, Z up.

  python extcam.py solve POINTS.json CAMERA.json   fit camera from fingertip pairs
  python extcam.py px U V Z CAMERA.json            pixel -> robot (x, y) on plane z=Z
  python extcam.py proj X Y Z CAMERA.json          robot point -> pixel

POINTS.json: list of {"xyz": [x, y, z], "uv": [u, v]} (entries without "uv" are skipped).
"""
import json
import sys

import cv2
import numpy as np

SIZE = (640, 480)


def solve(points_path, out_path):
    pts = [p for p in json.load(open(points_path)) if p.get("uv")]
    obj = np.array([p["xyz"] for p in pts], np.float32)
    img = np.array([p["uv"] for p in pts], np.float32)
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO
             | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    best = None
    for f0 in (300, 400, 500, 600, 750):
        K0 = np.array([[f0, 0, SIZE[0] / 2], [0, f0, SIZE[1] / 2], [0, 0, 1]], np.float64)
        try:
            err, K, dist, rv, tv = cv2.calibrateCamera([obj], [img], SIZE, K0, np.zeros(5), flags=flags)
        except cv2.error:
            continue
        if best is None or err < best[0]:
            best = (err, K, dist, rv[0], tv[0])
    err, K, dist, rvec, tvec = best
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    res = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)
    R, _ = cv2.Rodrigues(rvec)
    cam_pos = (-R.T @ tvec).ravel()
    print(f"rms reprojection {err:.2f}px  f={K[0, 0]:.0f}  k1={dist.ravel()[0]:.3f}")
    print("camera position in robot frame (cm):", np.round(cam_pos, 1))
    # table-plane error: back-project each image point onto its known z, compare x,y
    cam = {"K": K.tolist(), "dist": dist.ravel().tolist(), "rvec": rvec.ravel().tolist(), "tvec": tvec.ravel().tolist()}
    for p, r in zip(pts, res):
        x, y = px_to_robot(cam, *p["uv"], p["xyz"][2])
        print(f"  {p.get('img', '?')}: reproj {r:4.1f}px  xy err {np.hypot(x - p['xyz'][0], y - p['xyz'][1]):.2f}cm")
    json.dump(cam, open(out_path, "w"), indent=1)


def load(path):
    return json.load(open(path))


def px_to_robot(cam, u, v, z):
    K, dist = np.array(cam["K"]), np.array(cam["dist"])
    R, _ = cv2.Rodrigues(np.array(cam["rvec"]))
    t = np.array(cam["tvec"]).reshape(3)
    n = cv2.undistortPoints(np.array([[[u, v]]], np.float64), K, dist).reshape(2)
    ray = R.T @ np.array([n[0], n[1], 1.0])
    c = -R.T @ t
    s = (z - c[2]) / ray[2]
    p = c + s * ray
    return float(p[0]), float(p[1])


def robot_to_px(cam, x, y, z):
    p, _ = cv2.projectPoints(np.array([[x, y, z]], np.float64), np.array(cam["rvec"]),
                             np.array(cam["tvec"]), np.array(cam["K"]), np.array(cam["dist"]))
    return p.ravel().tolist()


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "solve":
        solve(sys.argv[2], sys.argv[3])
    elif cmd == "px":
        u, v, z = map(float, sys.argv[2:5])
        print([round(c, 2) for c in px_to_robot(load(sys.argv[5]), u, v, z)])
    elif cmd == "proj":
        x, y, z = map(float, sys.argv[2:5])
        print([round(c, 1) for c in robot_to_px(load(sys.argv[5]), x, y, z)])
