#!/usr/bin/env python3
"""Check the external camera against the DEFAULT set-up (camera_default.json) and correct for any
change, using the 4 ArUco markers taped to the corners of the black plate (IDs 12, 13, 19, 21).

What it does (run it at the start of every session, arm raised so it does not hide the markers):
  1. grabs a full-resolution photo (or --image) and finds the markers
  2. computes the camera pose in the plate frame from the markers' stored positions
  3. reports how much the camera turned / moved compared with the default set-up
  4. writes camera_current.json (current pose; + extcam_extrinsics.json in robot coordinates when the
     plate -> robot link has been measured) so pixel -> plate/robot coordinates stay correct
  5. writes a "view back to default" check image: the current photo re-projected to the default
     camera view (exact for the plate surface). The same mapping (make_warp_maps) can be applied to
     every frame fed to a learned policy so it always sees the default view.

Usage: python camera_pose_check.py [--image IMG.jpg] [--url URL] [--out-dir cam_ref]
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

HERE = os.path.dirname(os.path.abspath(__file__))
from pihost import PI
URL = f"http://{PI}:8090/external_full.jpg"
TURN_WARN_DEG, MOVE_WARN_CM = 0.3, 0.5       # below this the camera is "unchanged"


def load_default():
    dflt = json.load(open(os.path.join(HERE, "camera_default.json"), encoding="utf-8"))
    I = json.load(open(os.path.join(HERE, dflt["intrinsics"])))
    return dflt, np.array(I["K"]), np.array(I["D"]).reshape(4, 1)


def detect(gray):
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), p)
    c, ids, _ = det.detectMarkers(gray)
    return {} if ids is None else {int(i): q.reshape(4, 2).astype(np.float64) for q, i in zip(c, ids.ravel())}


def pose_from_markers(found, corners_plate, K, D):
    ids = [i for i in sorted(found) if str(i) in corners_plate]
    if not ids:
        return None
    obj = np.vstack([np.c_[np.array(corners_plate[str(i)]), np.zeros(4)] for i in ids])
    px = np.vstack([found[i] for i in ids])
    n = cv2.fisheye.undistortPoints(px.reshape(-1, 1, 2), K, D)
    _, rv, tv = cv2.solvePnP(obj, n, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
    _, rv, tv = cv2.solvePnP(obj, n, np.eye(3), None, rv, tv, True)
    pr, _ = cv2.fisheye.projectPoints(obj.reshape(-1, 1, 3), rv, tv, K, D)
    err = float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - px) ** 2, 1))))
    return rv.ravel(), tv.ravel(), err, ids


# user 2026-12-12: "시험 때는 마커 2개만 보일 수도 있어서 되게끔". A free 6-DOF fit to two markers is loose (tested on
# 91 photos of 12-10/12-12 against the 3-4 marker pose: 0.2-1.1 cm mean, up to 4.2 cm off on the plate). The camera
# sits on a fixed mount: between good poses its CENTRE moved 0.02 cm (median), at most 0.87 - a knock mostly TURNS it.
# So with 2 markers only the turn is fitted and the centre is kept from the last good pose: 0.03-0.06 cm mean, worst
# 1.0 cm; after the 12-12 ~22:00 knock (34 px, centre 0.6-0.8 cm) 0.2 cm mean, 0.5 worst.
TWO_MARKER_MAX_FIT_PX = 3.0


def last_camera_centre():
    """(centre in plate cm, rvec) of the last good pose (camera_current.json), or None"""
    try:
        cur = json.load(open(os.path.join(HERE, "camera_current.json")))
        return np.array(cur["position_plate_cm"], float), np.array(cur["rvec_plate_to_camera"], float).ravel()
    except Exception:                                   # noqa: BLE001
        return None


def pose_turn_only(found, corners_plate, K, D, centre, rv0):
    """camera turn fitted to the visible markers with the camera CENTRE fixed -> (rv, tv, fit px, ids)"""
    from scipy.optimize import least_squares
    ids = [i for i in sorted(found) if str(i) in corners_plate]
    obj = np.vstack([np.c_[np.array(corners_plate[str(i)]), np.zeros(4)] for i in ids])
    px = np.vstack([found[i] for i in ids])

    def res(r):
        R, _ = cv2.Rodrigues(r)
        q = cv2.fisheye.projectPoints(obj.reshape(-1, 1, 3), r, -R @ centre, K, D)[0].reshape(-1, 2)
        return (q - px).ravel()
    s = least_squares(res, np.asarray(rv0, float).ravel())
    R, _ = cv2.Rodrigues(s.x)
    err = float(np.sqrt(np.mean(np.sum(s.fun.reshape(-1, 2) ** 2, 1))))
    return s.x, (-R @ centre).ravel(), err, ids


def pose_robust(found, corners_plate, K, D):
    """3+ markers: full fit. 2 markers: turn-only fit around the last good camera centre (when it fits within
    TWO_MARKER_MAX_FIT_PX), else the full fit. Returns (rv, tv, err, ids, method) or None."""
    ids = [i for i in sorted(found) if str(i) in corners_plate]
    if not ids:
        return None
    if len(ids) == 2:
        last = last_camera_centre()
        if last is not None:
            rv, tv, err, used = pose_turn_only(found, corners_plate, K, D, *last)
            if err <= TWO_MARKER_MAX_FIT_PX:
                return rv, tv, err, used, "2 markers: turn fitted, camera centre kept"
    rv, tv, err, used = pose_from_markers(found, corners_plate, K, D)
    return rv, tv, err, used, f"{len(used)} markers"


def make_warp_maps(rv_from, tv_from, rv_to, tv_to, K, D, size=(2592, 1944), out_size=None):
    """cv2.remap maps that turn an image taken with pose `from` into the view of pose `to`
    (exact for points on the plate, z = 0; above the horizon the pure rotation is used)"""
    W, H = size
    ow, oh = out_size or size
    sx, sy = W / ow, H / oh
    u, v = np.meshgrid((np.arange(ow) + 0.5) * sx - 0.5, (np.arange(oh) + 0.5) * sy - 0.5)
    pts = np.stack([u.ravel(), v.ravel()], -1).reshape(-1, 1, 2).astype(np.float64)
    n = cv2.fisheye.undistortPoints(pts, K, D).reshape(-1, 2)
    Rt, _ = cv2.Rodrigues(np.asarray(rv_to, np.float64))
    Ct = -Rt.T @ np.asarray(tv_to, np.float64)
    rays = (Rt.T @ np.c_[n, np.ones(len(n))].T).T                     # plate-frame directions
    s = -Ct[2] / rays[:, 2]
    hit = s > 0
    P = Ct[None, :] + rays * np.where(hit, s, 1e4)[:, None]            # far away along the ray if no hit
    q, _ = cv2.fisheye.projectPoints(P.reshape(-1, 1, 3), np.asarray(rv_from, np.float64),
                                     np.asarray(tv_from, np.float64), K, D)
    q = q.reshape(oh, ow, 2)
    return q[..., 0].astype(np.float32), q[..., 1].astype(np.float32)      # source (full-res) pixel coords


def calibrate(min_markers=3):
    """same as running this script (used IN-PROCESS by the pick scripts: no new python start, ~0.4 s
    faster). Raises SystemExit when too few plate markers are visible - the pick must stop."""
    import contextlib
    import io
    saved = sys.argv
    sys.argv = [os.path.join(HERE, "camera_pose_check.py"), "--min-markers", str(min_markers)]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            main()
    finally:
        sys.argv = saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--url", default=URL)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "cam_ref"))
    ap.add_argument("--min-markers", type=int, default=3,
                    help="refuse (exit) with fewer plate markers than this - every pick starts with this check")
    a = ap.parse_args()
    dflt, K, D = load_default()
    os.makedirs(a.out_dir, exist_ok=True)
    if a.image:
        img = cv2.imread(a.image)
        src = a.image
    else:
        data = urllib.request.urlopen(a.url, timeout=10).read()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        src = os.path.join(a.out_dir, time.strftime("session_%Y%m%d_%H%M%S.jpg"))
        cv2.imwrite(src, img)
    found = detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    want = sorted(int(i) for i in dflt["markers"]["corners_plate_cm"])
    seen = sorted(i for i in found if i in want)
    print(f"markers found: {seen} of {want}")
    res = pose_robust(found, dflt["markers"]["corners_plate_cm"], K, D)
    two_ok = res is not None and res[4].startswith("2 markers: turn")
    if len(seen) < a.min_markers and not two_ok:
        missing = [i for i in want if i not in seen]
        raise SystemExit(f"CAMERA CALIBRATION NOT RELIABLE: only {len(seen)} of {len(want)} plate markers visible "
                         f"(hidden: {missing}). Uncover the plate corners (papers / objects / hands) and run again.")
    if res is None:
        raise SystemExit("no plate markers visible: raise the arm / clear the corners and try again")
    rv, tv, err, used, method = res
    print(f"pose: {method} (fit {err:.2f} px)")
    if len(used) < 2:
        print("WARNING: only one marker visible - the pose is rough")
    d = dflt["camera_pose"]
    R0, _ = cv2.Rodrigues(np.array(d["rvec_plate_to_camera"]))
    R1, _ = cv2.Rodrigues(rv)
    turn = math.degrees(math.acos(np.clip((np.trace(R0 @ R1.T) - 1) / 2, -1, 1)))
    C0, C1 = np.array(d["position_plate_cm"]), -R1.T @ tv
    move = float(np.linalg.norm(C1 - C0))
    ref_px = dflt["markers"]["corners_px_reference"]
    shift = np.mean([np.linalg.norm(found[i] - np.array(ref_px[str(i)]), axis=1).mean() for i in used if str(i) in ref_px])
    changed = turn > TURN_WARN_DEG or move > MOVE_WARN_CM
    print(f"vs default: camera turned {turn:.2f} deg, moved {move:.1f} cm, markers shifted {shift:.1f} px "
          f"(fit {err:.2f} px) -> {'CHANGED: corrected' if changed else 'unchanged'}")
    print(f"camera now: height {C1[2]:.1f} cm (default {C0[2]:.1f})")
    cur = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "image": os.path.relpath(src, HERE),
           "rvec_plate_to_camera": rv.tolist(), "tvec_cm": tv.tolist(), "position_plate_cm": C1.tolist(),
           "turn_deg_vs_default": turn, "move_cm_vs_default": move, "marker_shift_px": float(shift),
           "markers_used": used, "fit_px": err, "method": method}
    json.dump(cur, open(os.path.join(HERE, "camera_current.json"), "w"), indent=1)
    # robot coordinates, once the plate -> robot link is known
    link = dflt.get("plate_to_robot")
    if link:
        Mpr = np.array(link["R"])                       # plate -> robot rotation (3x3), t in cm
        tpr = np.array(link["t_cm"])
        R_r2c = R1 @ Mpr.T
        t_r2c = tv - R_r2c @ tpr
        json.dump({"camera": "external OV5647 2592x1944 (fisheye model in extcam_intrinsics.json)",
                   "source": f"camera_pose_check {cur['time']} (default set-up + plate markers)",
                   "robot_to_camera": {"rvec": cv2.Rodrigues(R_r2c)[0].ravel().tolist(), "tvec_cm": t_r2c.tolist()},
                   "camera_position_robot_cm": (-R_r2c.T @ t_r2c).tolist(), "reprojection_rms_px": err},
                  open(os.path.join(HERE, "extcam_extrinsics.json"), "w"), indent=1)
        print("updated extcam_extrinsics.json (robot coordinates)")
    # check image: current photo warped back to the default view, blended with the default photo
    mx, my = make_warp_maps(rv, tv, d["rvec_plate_to_camera"], d["tvec_cm"], K, D, out_size=(1296, 972))
    back = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    ref = cv2.resize(cv2.imread(os.path.join(HERE, dflt["reference_image"])), (1296, 972))
    vis = cv2.addWeighted(back, 0.5, ref, 0.5, 0)
    for i in want:
        for (x, y) in np.array(ref_px[str(i)]) / 2:
            cv2.circle(vis, (int(x), int(y)), 6, (0, 0, 255), 2)
    out = os.path.join(a.out_dir, "check_back_to_default.jpg")
    cv2.imwrite(out, vis)
    # residual after warping: where the markers land in the default view
    bg = cv2.cvtColor(back, cv2.COLOR_BGR2GRAY)
    f2 = detect(cv2.resize(bg, (2592, 1944), interpolation=cv2.INTER_LINEAR))
    rem = [np.linalg.norm(f2[i] - np.array(ref_px[str(i)]), axis=1).mean() for i in f2 if str(i) in ref_px]
    if rem:
        print(f"after warping back to the default view the markers are off by {np.mean(rem):.1f} px "
              f"(was {shift:.1f} px)  -> {out}")


if __name__ == "__main__":
    main()
