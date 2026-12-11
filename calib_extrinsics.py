#!/usr/bin/env python3
"""External camera -> robot calibration (extrinsics) from fingertip touches on the checkerboard.

Inputs
  - lens model (extcam_intrinsics.json, fisheye)
  - a full-resolution photo of the checkerboard with the arm out of the way
  - touch points ptK.json (servo angles -> fingertip x,y by the arm model) with the board corner
    (col, row) each one touched: col 0..8 along the long side, row 0..5 away from the robot,
    (0, 0) = the corner given by --origin-px (pixel of the touched corner nearest that pixel)

Steps
  1. find the 9x6 inner corners in the photo, order them as (col, row)
  2. fit board -> robot as a 2D rigid transform (rotation + shift) to the touch points
  3. solvePnP (fisheye-undistorted corners) with every corner's robot (x, y, 0) -> camera pose
  4. save the camera pose so any pixel can be turned into a robot (x, y) on the table (z = 0)

If the paper moved between touches, give each touch the board photo taken closest to it
(arm out of the way): K:col,row@photo.jpg. The camera is fixed, so the touched corner's pixel in
that photo is still right; it is turned into a table position through the main photo's camera pose.

Usage: python calib_extrinsics.py PHOTO.jpg TOUCH_DIR OUT.json --origin-px 1272 1387
          --touch 1:8,0@early.jpg 2:0,0@early.jpg 3:0,5 4:8,5 [--compare OTHER_PHOTO.jpg]
"""
import argparse
import json
import os

import cv2
import numpy as np

PATTERN = (9, 6)
SQUARE_CM = 2.5


def corners(path):
    img = cv2.imread(path)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(g, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
    ok, c = cv2.findChessboardCorners(small, PATTERN, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        raise SystemExit(f"checkerboard not found in {path}")
    c = cv2.cornerSubPix(g, (c / 0.4).astype(np.float32), (11, 11), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01))
    return img, c.reshape(PATTERN[1], PATTERN[0], 2)        # [row i][col j]


def orient(grid, origin_px):
    """reorder so grid[r][c] has (0,0) at the corner nearest origin_px; cols stay the 9-long side,
    rows grow away from that corner"""
    best = None
    for fi in (False, True):
        for fj in (False, True):
            g = grid[::-1] if fi else grid
            g = g[:, ::-1] if fj else g
            d = np.linalg.norm(g[0, 0] - origin_px)
            if best is None or d < best[0]:
                best = (d, g)
    if best[0] > 80:
        raise SystemExit(f"no board corner near the origin pixel (closest {best[0]:.0f}px)")
    return best[1]


def rigid2d(B, R):
    mb, mr = B.mean(0), R.mean(0)
    U, _, Vt = np.linalg.svd((B - mb).T @ (R - mr))
    D = np.diag([1, np.sign(np.linalg.det(Vt.T @ U.T))])
    rot = Vt.T @ D @ U.T
    t = mr - rot @ mb
    return rot, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo")
    ap.add_argument("touch_dir")
    ap.add_argument("out")
    ap.add_argument("--intrinsics", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "extcam_intrinsics.json"))
    ap.add_argument("--origin-px", type=float, nargs=2, required=True)
    ap.add_argument("--touch", nargs="+", required=True, help="K:col,row ...")
    ap.add_argument("--compare", help="earlier photo: report how far the paper moved")
    a = ap.parse_args()

    intr = json.load(open(a.intrinsics))
    K, D = np.array(intr["K"]), np.array(intr["D"]).reshape(4, 1)
    img, grid = corners(a.photo)
    grid = orient(grid, np.array(a.origin_px))

    if a.compare:
        _, g2 = corners(a.compare)
        g2 = orient(g2, np.array(a.origin_px))
        mv = np.linalg.norm(g2 - grid, axis=2)
        print(f"paper movement vs {os.path.basename(a.compare)}: mean {mv.mean():.1f}px, max {mv.max():.1f}px")

    # camera pose in the main photo's board frame: any pixel -> table position in that frame
    cols0, rows0 = np.meshgrid(np.arange(PATTERN[0]), np.arange(PATTERN[1]))
    board0 = np.stack([cols0 * SQUARE_CM, rows0 * SQUARE_CM], -1).reshape(-1, 2)
    obj0 = np.hstack([board0, np.zeros((len(board0), 1))])
    n0 = cv2.fisheye.undistortPoints(grid.reshape(-1, 1, 2).astype(np.float64), K, D)
    _, rv0, tv0 = cv2.solvePnP(obj0, n0, np.eye(3), None)
    Rb, _ = cv2.Rodrigues(rv0)
    cam_b = (-Rb.T @ tv0).ravel()

    def pix_to_board(p):
        n = cv2.fisheye.undistortPoints(np.array(p, np.float64).reshape(1, 1, 2), K, D).reshape(2)
        ray = Rb.T @ np.array([n[0], n[1], 1.0])
        return cam_b[:2] + ray[:2] * (-cam_b[2] / ray[2])

    # 2) board -> robot from the touches
    B, R, names, grids = [], [], [], {}
    for spec in a.touch:
        k, cr = spec.split(":", 1)
        photo = None
        if "@" in cr:
            cr, photo = cr.split("@")
        c, r = map(int, cr.split(","))
        p = json.load(open(os.path.join(a.touch_dir, f"pt{k}.json")))
        if photo:
            if photo not in grids:
                grids[photo] = orient(corners(photo)[1], np.array(a.origin_px))
            B.append(pix_to_board(grids[photo][r, c]))          # where that corner was at the time
        else:
            B.append([c * SQUARE_CM, r * SQUARE_CM])
        R.append([p["fk_x"], p["fk_y"]]); names.append(f"pt{k}" + (f"@{os.path.basename(photo)}" if photo else ""))
    B, R = np.array(B), np.array(R)
    rot, t = rigid2d(B, R)
    res = np.linalg.norm(B @ rot.T + t - R, axis=1)
    print("touch fit residuals (arm model vs board):",
          ", ".join(f"{n} {e:.2f}cm" for n, e in zip(names, res)), f"| rms {np.sqrt((res ** 2).mean()):.2f}cm")

    # 3) camera pose from every corner
    cols, rows = np.meshgrid(np.arange(PATTERN[0]), np.arange(PATTERN[1]))
    board = np.stack([cols * SQUARE_CM, rows * SQUARE_CM], -1).reshape(-1, 2)
    robot_xy = board @ rot.T + t
    obj = np.hstack([robot_xy, np.zeros((len(robot_xy), 1))]).astype(np.float64)
    px = grid.reshape(-1, 1, 2).astype(np.float64)
    norm = cv2.fisheye.undistortPoints(px, K, D)                       # normalized image coords
    ok, rvec, tvec = cv2.solvePnP(obj, norm, np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
    proj, _ = cv2.fisheye.projectPoints(obj.reshape(-1, 1, 3), rvec, tvec, K, D)
    err = np.linalg.norm(proj.reshape(-1, 2) - px.reshape(-1, 2), axis=1)
    Rc, _ = cv2.Rodrigues(rvec)
    cam_pos = (-Rc.T @ tvec).ravel()
    print(f"camera pose: reprojection rms {np.sqrt((err ** 2).mean()):.2f}px (max {err.max():.2f}px); "
          f"camera at robot x {cam_pos[0]:.1f} y {cam_pos[1]:.1f} z {cam_pos[2]:.1f} cm")

    # pixel -> table check: corners back to robot xy through the camera model
    def pix_to_robot(p, z=0.0):
        n = cv2.fisheye.undistortPoints(np.array(p, np.float64).reshape(-1, 1, 2), K, D).reshape(-1, 2)
        rays = (Rc.T @ np.hstack([n, np.ones((len(n), 1))]).T).T
        s = (z - cam_pos[2]) / rays[:, 2]
        return cam_pos[None, :2] + rays[:, :2] * s[:, None]
    back = pix_to_robot(px.reshape(-1, 2))
    be = np.linalg.norm(back - robot_xy, axis=1)
    print(f"pixel -> table (robot frame) on the corners: rms {np.sqrt((be ** 2).mean()) * 10:.1f} mm")

    json.dump({"camera": "external OV5647 2592x1944 (fisheye model in extcam_intrinsics.json)",
               "robot_to_camera": {"rvec": rvec.ravel().tolist(), "tvec_cm": tvec.ravel().tolist()},
               "camera_position_robot_cm": cam_pos.tolist(),
               "board_to_robot_2d": {"rot": rot.tolist(), "t_cm": t.tolist(), "square_cm": SQUARE_CM},
               "touch_residuals_cm": dict(zip(names, np.round(res, 3).tolist())),
               "reprojection_rms_px": float(np.sqrt((err ** 2).mean())),
               "photo": os.path.basename(a.photo),
               "how_to_use": "pixel -> fisheye.undistortPoints(K,D) -> ray R^T [u,v,1] from camera_position; "
                             "intersect with z = object height (table z = 0) -> robot x, y (cm)"},
              open(a.out, "w"), indent=1)
    # overlay: robot-frame grid (5 cm) projected into the photo, to look at
    vis = img.copy()
    for x in range(10, 41, 5):
        for y0 in range(-25, 26, 5):
            p1 = np.array([[x, y0, 0], [x, y0 + 5, 0]], np.float64).reshape(-1, 1, 3)
            q, _ = cv2.fisheye.projectPoints(p1, rvec, tvec, K, D)
            cv2.line(vis, tuple(q[0, 0].astype(int)), tuple(q[1, 0].astype(int)), (0, 200, 255), 2)
    for y in range(-25, 31, 5):
        for x0 in range(10, 40, 5):
            p1 = np.array([[x0, y, 0], [x0 + 5, y, 0]], np.float64).reshape(-1, 1, 3)
            q, _ = cv2.fisheye.projectPoints(p1, rvec, tvec, K, D)
            cv2.line(vis, tuple(q[0, 0].astype(int)), tuple(q[1, 0].astype(int)), (0, 200, 255), 2)
    q, _ = cv2.fisheye.projectPoints(np.array([[[0, 0, 0]], [[10, 0, 0]], [[0, 10, 0]]], np.float64), rvec, tvec, K, D)
    q = q.reshape(-1, 2).astype(int)
    cv2.arrowedLine(vis, tuple(q[0]), tuple(q[1]), (0, 0, 255), 5)        # robot +x (red)
    cv2.arrowedLine(vis, tuple(q[0]), tuple(q[2]), (0, 255, 0), 5)        # robot +y (green)
    cv2.imwrite(os.path.splitext(a.out)[0] + "_overlay.jpg", cv2.resize(vis, (1296, 972)))
    print("saved", a.out)


if __name__ == "__main__":
    main()
