#!/usr/bin/env python3
"""External camera -> robot calibration from a ChArUco board (any part of the 16x8 / 30 mm board,
e.g. one tile) + a few fingertip touches on its inner corners.

  - camera <-> table plane: from all ChArUco corners in PHOTO (accurate, sub-mm)
  - table plane <-> robot:  2D rigid fit of the touched corners to the arm model (FK) positions
Corner names as printed on the tiles: column letter A..O, row number 1..7 (row 1 nearest the robot
when the board sits in its designed place; for a single tile just read the labels on its margins).

Usage: python charuco_touch_calib.py PHOTO.jpg TOUCH_DIR --touch 1:A7 2:G7 3:G5 4:A5 [--out extcam_extrinsics.json]
"""
import argparse
import json
import math
import os
import shutil
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SQ = 3.0                                   # cm
BOARD = cv2.aruco.CharucoBoard((16, 8), SQ / 100, 2.2 / 100, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))


def corner_xy(name):
    """printed corner name -> board frame (x right, y down from the top-left of the full board), cm"""
    j = "ABCDEFGHIJKLMNO".index(name[0].upper()) + 1
    i = int(name[1:])
    return np.array([j * SQ, (8 - i) * SQ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo")
    ap.add_argument("touch_dir")
    ap.add_argument("--touch", nargs="+", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "extcam_extrinsics.json"))
    a = ap.parse_args()
    I = json.load(open(os.path.join(HERE, "extcam_intrinsics.json")))
    K, D = np.array(I["K"]), np.array(I["D"]).reshape(4, 1)

    img = cv2.imread(a.photo)
    cc, ci, _, _ = cv2.aruco.CharucoDetector(BOARD).detectBoard(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if ci is None or len(ci) < 6:
        raise SystemExit("too few ChArUco corners in the photo")
    obj = np.asarray(BOARD.getChessboardCorners(), np.float64)[ci.ravel()] * 100      # cm, z = 0
    n = cv2.fisheye.undistortPoints(cc.reshape(-1, 1, 2).astype(np.float64), K, D)
    _, rv, tv = cv2.solvePnP(obj, n, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
    _, rv, tv = cv2.solvePnP(obj, n, np.eye(3), None, rv, tv, True)
    proj, _ = cv2.fisheye.projectPoints(obj.reshape(-1, 1, 3), rv, tv, K, D)
    rms_px = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - cc.reshape(-1, 2)) ** 2, 1))))
    Rb, _ = cv2.Rodrigues(rv)
    print(f"ChArUco: {len(ci)} corners, reprojection {rms_px:.2f}px, camera {abs((-Rb.T @ tv)[2, 0]):.1f} cm above the table")

    # touches: board (x, -y) (right-handed, z up) -> robot (x, y) by rotation + shift
    B, Rr, names, fkz = [], [], [], []
    for spec in a.touch:
        k, name = spec.split(":", 1)
        p = json.load(open(os.path.join(a.touch_dir, f"pt{k}.json")))
        xy = corner_xy(name)
        B.append([xy[0], -xy[1]]); Rr.append([p["fk_x"], p["fk_y"]]); names.append(f"pt{k}={name}")
        fkz.append(p.get("fk_z", float("nan")))
    B, Rr = np.array(B), np.array(Rr)
    mb, mr = B.mean(0), Rr.mean(0)
    U, _, Vt = np.linalg.svd((B - mb).T @ (Rr - mr))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    rot = Vt.T @ np.diag([1, d]) @ U.T
    t2 = mr - rot @ mb
    res = np.linalg.norm(B @ rot.T + t2 - Rr, axis=1)
    print("touch residuals:", ", ".join(f"{n} {e:.2f}cm" for n, e in zip(names, res)),
          f"| rms {np.sqrt((res ** 2).mean()):.2f} cm")
    print("arm-model fingertip height at the touches (table = 0):", ", ".join(f"{z:.1f}" for z in fkz), "cm")
    # 3D board -> robot: (x, y, 0) -> rot @ (x, -y) + t2, z -> -z (board z points into the table)
    Mb = np.zeros((3, 3))
    Mb[:2, :2] = rot @ np.diag([1, -1])
    Mb[2, 2] = -1
    T = np.array([t2[0], t2[1], 0.0])
    R_r2c = Rb @ Mb.T
    t_r2c = tv.ravel() - R_r2c @ T
    rvec_r2c, _ = cv2.Rodrigues(R_r2c)
    cam = -R_r2c.T @ t_r2c
    ax = R_r2c.T @ np.array([0, 0, 1.0])
    print(f"camera in robot frame: x {cam[0]:.1f} y {cam[1]:.1f} z {cam[2]:.1f} cm, "
          f"tilt {math.degrees(math.acos(-ax[2])):.0f} deg from straight down")
    if os.path.exists(a.out):
        shutil.copy(a.out, a.out[:-5] + time.strftime("_%Y%m%d_%H%M%S.json"))
    json.dump({"camera": "external OV5647 2592x1944 (fisheye model in extcam_intrinsics.json)",
               "source": f"charuco {os.path.basename(a.photo)} + touches {names}",
               "time": time.strftime("%Y-%m-%d %H:%M:%S"),
               "robot_to_camera": {"rvec": rvec_r2c.ravel().tolist(), "tvec_cm": t_r2c.tolist()},
               "camera_position_robot_cm": cam.tolist(), "reprojection_rms_px": rms_px,
               "touch_residuals_cm": dict(zip(names, np.round(res, 3).tolist())),
               "how_to_use": "pixel -> fisheye.undistortPoints(K,D) -> ray R^T [u,v,1] from camera_position; "
                             "intersect with z = object height (table z = 0) -> robot x, y (cm)"},
              open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
