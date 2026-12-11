#!/usr/bin/env python3
"""External camera -> robot calibration from the ArUco sheet (DICT_4X4_50, IDs 0-5, 50 mm,
2 columns x 3 rows, printed by make_aruco_sheet.py).

The sheet is put at the SAME place next to the robot at the start of every session (mark its
outline on the table). Its position in the robot frame is measured once ("setup"); after that,
every session only needs a photo ("session"): the 24 marker corners give the camera pose, so a
camera that was bumped or re-mounted is corrected automatically.

setup   (once, for the default set-up): the closed fingertip touched one corner of a few markers
        (record_point.py OUT_DIR K for each touch). Which corner of the marker does not matter:
        the fit tries all four. Use 3-4 markers far apart.
          python aruco_calib.py setup REF.jpg TOUCH_DIR --touch 1:0 2:4 3:5 4:1      (K:marker_id)
session (every start): python aruco_calib.py session [--image IMG.jpg]
        writes extcam_extrinsics.json (old one kept as .bak) and reports how far the camera moved
        since the default set-up; warns when the sheet or the robot itself seems to have moved.
"""
import argparse
import itertools
import json
import os
import shutil
import time
import urllib.request

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "aruco_default.json")
EXTRINSICS = os.path.join(HERE, "extcam_extrinsics.json")
URL = "http://172.20.10.2:8090/external_full.jpg"

# sheet layout (make_aruco_sheet.py): marker k at column k % 2, row k // 2; cells 74 x 82 mm
SIZE, PITCH_X, PITCH_Y = 50.0, 74.0, 82.0
DICT = cv2.aruco.DICT_4X4_50


def sheet_corners(mid):
    """corners of marker `mid` in the sheet frame (cm), in ArUco's order TL, TR, BR, BL.
    Sheet frame: u = right on the printed page, v = UP on the page (right-handed with z up)."""
    x0, y0 = (mid % 2) * PITCH_X, (mid // 2) * PITCH_Y           # printed page: y grows downwards
    pts = [(x0, y0), (x0 + SIZE, y0), (x0 + SIZE, y0 + SIZE), (x0, y0 + SIZE)]
    return np.array([(x / 10, -y / 10) for x, y in pts])


def load_intrinsics():
    I = json.load(open(os.path.join(HERE, "extcam_intrinsics.json")))
    return np.array(I["K"]), np.array(I["D"]).reshape(4, 1)


def detect(img):
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT), p)
    corners, ids, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for c, i in zip(corners, ids.ravel()) if 0 <= i <= 5}


def rigid2d(A, B):
    """rot, t with B ~ A @ rot.T + t"""
    ma, mb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ma).T @ (B - mb))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    rot = Vt.T @ np.diag([1, d]) @ U.T
    return rot, mb - rot @ ma


def camera_pose(markers, robot_corners, K, D):
    """solvePnP from detected marker pixels and their robot-frame corners (on the table, z = 0)"""
    obj, px = [], []
    for mid, pix in markers.items():
        if mid in robot_corners:
            obj += [list(p) + [0.0] for p in robot_corners[mid]]
            px += list(pix)
    obj, px = np.array(obj, np.float64), np.array(px, np.float64).reshape(-1, 1, 2)
    n = cv2.fisheye.undistortPoints(px, K, D)
    ok, rvec, tvec = cv2.solvePnP(obj, n, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE if len(obj) == 4 else 0)
    proj, _ = cv2.fisheye.projectPoints(obj.reshape(-1, 1, 3), rvec, tvec, K, D)
    err = np.linalg.norm(proj.reshape(-1, 2) - px.reshape(-1, 2), axis=1)
    R, _ = cv2.Rodrigues(rvec)
    return rvec.ravel(), tvec.ravel(), (-R.T @ tvec).ravel(), float(np.sqrt((err ** 2).mean())), len(obj)


def save_extrinsics(rvec, tvec, cam, rms, note):
    if os.path.exists(EXTRINSICS):
        shutil.copy(EXTRINSICS, EXTRINSICS + ".bak")
    json.dump({"camera": "external OV5647 2592x1944 (fisheye model in extcam_intrinsics.json)",
               "source": note, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
               "robot_to_camera": {"rvec": list(map(float, rvec)), "tvec_cm": list(map(float, tvec))},
               "camera_position_robot_cm": list(map(float, cam)), "reprojection_rms_px": rms,
               "how_to_use": "pixel -> fisheye.undistortPoints(K,D) -> ray R^T [u,v,1] from camera_position; "
                             "intersect with z = object height (table z = 0) -> robot x, y (cm)"},
              open(EXTRINSICS, "w"), indent=1)


def setup(a):
    K, D = load_intrinsics()
    img = cv2.imread(a.ref)
    markers = detect(img)
    print("markers in the reference photo:", sorted(markers))
    touches = []
    for spec in a.touch:
        k, mid = spec.split(":")
        p = json.load(open(os.path.join(a.touch_dir, f"pt{k}.json")))
        touches.append((f"pt{k}", int(mid), np.array([p["fk_x"], p["fk_y"]])))
    if len(touches) < 2:
        raise SystemExit("need at least 2 touches")
    R = np.array([t[2] for t in touches])
    best = None
    for combo in itertools.product(range(4), repeat=len(touches)):     # which corner of each marker
        S = np.array([sheet_corners(t[1])[c] for t, c in zip(touches, combo)])
        if len({tuple(s) for s in S}) < len(S):
            continue
        rot, t = rigid2d(S, R)
        res = np.linalg.norm(S @ rot.T + t - R, axis=1)
        e = float(np.sqrt((res ** 2).mean()))
        if best is None or e < best[0]:
            best = (e, combo, rot, t, res)
    e, combo, rot, t, res = best
    names = ["TL", "TR", "BR", "BL"]
    for (n, mid, _), c, r in zip(touches, combo, res):
        print(f"  {n}: marker {mid} corner {names[c]} (printed page)  residual {r:.2f} cm")
    print(f"sheet -> robot fit rms {e:.2f} cm")
    robot_corners = {mid: sheet_corners(mid) @ rot.T + t for mid in range(6)}
    rvec, tvec, cam, rms, n = camera_pose(markers, robot_corners, K, D)
    print(f"camera pose from {n} corners: reprojection {rms:.2f}px, camera at robot "
          f"x {cam[0]:.1f} y {cam[1]:.1f} z {cam[2]:.1f} cm")
    json.dump({"reference_image": os.path.relpath(a.ref, HERE), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
               "sheet_to_robot": {"rot": rot.tolist(), "t_cm": t.tolist()},
               "marker_corners_robot_cm": {str(k): v.round(3).tolist() for k, v in robot_corners.items()},
               "reference_marker_px": {str(k): v.round(2).tolist() for k, v in markers.items()},
               "touches": {n: {"marker": mid, "corner": names[c], "residual_cm": round(float(r), 3)}
                           for (n, mid, _), c, r in zip(touches, combo, res)},
               "camera": {"rvec": rvec.tolist(), "tvec_cm": tvec.tolist(), "position_cm": cam.tolist(),
                          "reprojection_rms_px": rms},
               "robot_base_px": a.base_px},
              open(DEFAULT, "w"), indent=1)
    save_extrinsics(rvec, tvec, cam, rms, "aruco default set-up")
    print("saved", DEFAULT, "and", EXTRINSICS)


def rot_angle_deg(r1, r2):
    R1, _ = cv2.Rodrigues(np.array(r1)); R2, _ = cv2.Rodrigues(np.array(r2))
    return float(np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1))))


def base_check(ref_img, img, base_px, cam_ref, cam_new, K, D):
    """The robot's base plate does not move with the sheet. Predict where it should appear with the
    new camera pose and look for it there: a mismatch means the sheet (or the robot) is not where
    it was at set-up, so the new camera pose cannot be trusted."""
    x, y = map(int, base_px)
    h = 90
    tpl = cv2.cvtColor(ref_img[y - h:y + h, x - h:x + h], cv2.COLOR_BGR2GRAY)
    # base plate top ~3 cm above the table
    R0, _ = cv2.Rodrigues(np.array(cam_ref["rvec"])); c0 = -R0.T @ np.array(cam_ref["tvec_cm"])
    nrm = cv2.fisheye.undistortPoints(np.array([[[x, y]]], np.float64), K, D).reshape(2)
    ray = R0.T @ np.array([nrm[0], nrm[1], 1.0])
    P = c0 + ray * ((3.0 - c0[2]) / ray[2])
    q, _ = cv2.fisheye.projectPoints(P.reshape(1, 1, 3), np.array(cam_new[0]), np.array(cam_new[1]), K, D)
    px_pred = q.ravel()
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    s = 220
    x0, y0 = int(px_pred[0]) - h - s, int(px_pred[1]) - h - s
    x0c, y0c = max(0, x0), max(0, y0)
    win = g[y0c:int(px_pred[1]) + h + s, x0c:int(px_pred[0]) + h + s]
    if win.shape[0] <= tpl.shape[0] or win.shape[1] <= tpl.shape[1]:
        return None, None
    r = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(r)
    found = np.array([x0c + loc[0] + h, y0c + loc[1] + h])
    return float(np.linalg.norm(found - px_pred)), score


def session(a):
    if not os.path.exists(DEFAULT):
        raise SystemExit("no aruco_default.json yet: run setup first")
    dflt = json.load(open(DEFAULT))
    K, D = load_intrinsics()
    if a.image:
        img = cv2.imread(a.image); path = a.image
    else:
        data = urllib.request.urlopen(a.url, timeout=10).read()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        os.makedirs(os.path.join(HERE, "cam_ref"), exist_ok=True)
        path = os.path.join(HERE, "cam_ref", time.strftime("session_%Y%m%d_%H%M%S.jpg"))
        cv2.imwrite(path, img)
    markers = detect(img)
    print(f"markers found: {sorted(markers)} (of 0-5)")
    if len(markers) < 2:
        raise SystemExit("too few markers visible: is the sheet in place and the arm out of the way?")
    robot_corners = {int(k): np.array(v) for k, v in dflt["marker_corners_robot_cm"].items()}
    rvec, tvec, cam, rms, n = camera_pose(markers, robot_corners, K, D)
    ref_px = {int(k): np.array(v) for k, v in dflt["reference_marker_px"].items()}
    shift = np.mean([np.linalg.norm(markers[k] - ref_px[k], axis=1).mean() for k in markers if k in ref_px])
    dang = rot_angle_deg(dflt["camera"]["rvec"], rvec)
    dpos = float(np.linalg.norm(np.array(dflt["camera"]["position_cm"]) - cam))
    print(f"camera vs default set-up: markers moved {shift:.1f}px in the image, camera turned {dang:.2f} deg, "
          f"moved {dpos:.1f} cm; reprojection {rms:.2f}px ({n} corners)")
    warn = []
    if rms > 2.0:
        warn.append(f"markers do not fit one flat sheet well ({rms:.1f}px): sheet bent or a marker misdetected")
    if dflt.get("robot_base_px"):
        d, score = base_check(cv2.imread(os.path.join(HERE, dflt["reference_image"])), img, dflt["robot_base_px"],
                              dflt["camera"], (rvec, tvec), K, D)
        if d is not None:
            print(f"robot base check: found {d:.0f}px from where the new camera pose puts it (match {score:.2f})")
            if score > 0.5 and d > 25:
                warn.append("the robot base is not where the sheet says it should be: the sheet (or the robot) "
                            "was placed differently from the default set-up -> line the sheet up with its marks")
    for w in warn:
        print("WARNING:", w)
    if warn and not a.force:
        raise SystemExit("extrinsics NOT updated (use --force to save anyway)")
    save_extrinsics(rvec, tvec, cam, rms, f"aruco session {os.path.basename(path)}")
    print("updated", EXTRINSICS)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup")
    s.add_argument("ref")
    s.add_argument("touch_dir")
    s.add_argument("--touch", nargs="+", required=True, help="K:marker_id (ptK.json touched that marker)")
    s.add_argument("--base-px", type=float, nargs=2, default=None, help="pixel on the robot's base plate")
    s2 = sub.add_parser("session")
    s2.add_argument("--image")
    s2.add_argument("--url", default=URL)
    s2.add_argument("--force", action="store_true")
    a = ap.parse_args()
    setup(a) if a.cmd == "setup" else session(a)


if __name__ == "__main__":
    main()
