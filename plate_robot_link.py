#!/usr/bin/env python3
"""Link the plate frame (camera_default.json) to the robot frame with fingertip touches.

  photo : (arm raised) photo -> camera pose from the plate-corner markers -> every visible ChArUco
          corner of the tile in plate coordinates -> plate_link_corners.json
  fit   : touches (record_point.py ptK.json, closed fingertip on named tile corners) -> 2D rigid
          plate -> robot fit -> camera_default.json "plate_to_robot" (+ extcam_extrinsics.json)

Usage: python plate_robot_link.py photo [--image IMG]
       python plate_robot_link.py fit TOUCH_DIR --touch 1:A7 2:G7 3:G5 4:A5
"""
import argparse
import json
import os
import time
import urllib.request

import cv2
import numpy as np

import camera_pose_check as C

HERE = os.path.dirname(os.path.abspath(__file__))
CORNERS = os.path.join(HERE, "plate_link_corners.json")
BOARD = cv2.aruco.CharucoBoard((16, 8), 0.030, 0.022, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))


def corner_name(cid):
    r, c = divmod(int(cid), 15)                     # chessboard corners row-major from the top-left
    return f"{'ABCDEFGHIJKLMNO'[c]}{7 - r}"


def photo(a):
    dflt, K, D = C.load_default()
    if a.image:
        img = cv2.imread(a.image)
    else:
        img = cv2.imdecode(np.frombuffer(urllib.request.urlopen(C.URL, timeout=10).read(), np.uint8), cv2.IMREAD_COLOR)
    os.makedirs(os.path.join(HERE, "cam_ref"), exist_ok=True)
    path = os.path.join(HERE, "cam_ref", time.strftime("link_%Y%m%d_%H%M%S.jpg"))
    cv2.imwrite(path, img)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found = C.detect(g)
    res = C.pose_from_markers(found, dflt["markers"]["corners_plate_cm"], K, D)
    if res is None:
        raise SystemExit("plate markers not visible")
    rv, tv, err, used = res
    R, _ = cv2.Rodrigues(rv)
    cam = -R.T @ tv
    cc, ci, _, _ = cv2.aruco.CharucoDetector(BOARD).detectBoard(g)
    if ci is None or len(ci) < 4:
        raise SystemExit("ChArUco tile not found (arm in the way?)")
    n = cv2.fisheye.undistortPoints(cc.reshape(-1, 1, 2).astype(np.float64), K, D).reshape(-1, 2)
    rays = (R.T @ np.c_[n, np.ones(len(n))].T).T
    P = cam[None, :2] + rays[:, :2] * (-cam[2] / rays[:, 2])[:, None]
    out = {corner_name(i): p.round(3).tolist() for i, p in zip(ci.ravel(), P)}
    # sanity: neighbouring corners should be 3.0 cm apart
    d = [np.linalg.norm(P[k] - P[m]) for k in range(len(P)) for m in range(k + 1, len(P))
         if abs(np.linalg.norm(BOARD.getChessboardCorners()[ci[k, 0]] - BOARD.getChessboardCorners()[ci[m, 0]]) - 0.03) < 1e-6]
    json.dump({"image": os.path.relpath(path, HERE), "markers_used": used, "marker_fit_px": err,
               "corners_plate_cm": out}, open(CORNERS, "w"), indent=1)
    print(f"markers {used} (fit {err:.2f}px); tile corners found: {len(out)}; neighbour spacing "
          f"{np.mean(d):.2f} +- {np.std(d):.2f} cm (printed 3.00)")
    print("corners:", " ".join(sorted(out)))


def fit(a):
    dflt, K, D = C.load_default()
    cor = json.load(open(CORNERS))["corners_plate_cm"]
    P, Rr, names, fkz = [], [], [], []
    for spec in a.touch:
        k, name = spec.split(":", 1)
        if name not in cor:
            raise SystemExit(f"corner {name} was not seen in the photo")
        t = json.load(open(os.path.join(a.touch_dir, f"pt{k}.json")))
        P.append(cor[name]); Rr.append([t["fk_x"], t["fk_y"]]); names.append(f"pt{k}={name}"); fkz.append(t["fk_z"])
    P, Rr = np.array(P), np.array(Rr)
    mp, mr = P.mean(0), Rr.mean(0)
    U, _, Vt = np.linalg.svd((P - mp).T @ (Rr - mr))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    rot = Vt.T @ np.diag([1, d]) @ U.T
    t2 = mr - rot @ mp
    res = np.linalg.norm(P @ rot.T + t2 - Rr, axis=1)
    z0 = float(np.mean(fkz))
    print("touch residuals:", ", ".join(f"{n} {e:.2f}cm" for n, e in zip(names, res)), f"| rms {np.sqrt((res ** 2).mean()):.2f} cm")
    print("fingertip height by the arm model at the touches:", ", ".join(f"{z:.1f}" for z in fkz), f"cm (mean {z0:.1f})")
    if d < 0:
        print("WARNING: the fit needed a mirror flip - check the corner names")
    Rm = np.eye(3)
    Rm[:2, :2] = rot
    O = rot @ (-np.array([0, 0])) + t2
    print(f"plate centre is at robot x {O[0]:.1f} y {O[1]:.1f} cm; plate forward axis points to "
          f"{np.degrees(np.arctan2(rot[1, 0], rot[0, 0])):.1f} deg (robot forward = 0)")
    dflt["plate_to_robot"] = {"R": Rm.tolist(), "t_cm": [float(t2[0]), float(t2[1]), 0.0],
                              "touches": dict(zip(names, np.round(res, 3).tolist())),
                              "touch_rms_cm": float(np.sqrt((res ** 2).mean())), "fk_z_at_touches_cm": fkz,
                              "measured": time.strftime("%Y-%m-%d %H:%M:%S")}
    dflt["plate_to_robot_note"] = "robot = R @ plate + t (cm); plate surface = robot z 0 (arm-model z at touches listed)"
    json.dump(dflt, open(os.path.join(HERE, "camera_default.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("saved plate_to_robot into camera_default.json -> now run camera_pose_check.py")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("photo")
    s1.add_argument("--image")
    s2 = sub.add_parser("fit")
    s2.add_argument("touch_dir")
    s2.add_argument("--touch", nargs="+", required=True)
    a = ap.parse_args()
    photo(a) if a.cmd == "photo" else fit(a)


if __name__ == "__main__":
    main()
