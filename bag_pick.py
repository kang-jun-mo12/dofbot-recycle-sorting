#!/usr/bin/env python3
"""Pick a vinyl snack bag (chocopie) by the END WITH THE BIG WHITE CHARACTER '情', across the bag's
SHORT side (wrist roll turned), lift it, check with the external camera that it left the plate, then
set it down on a colour paper. Calibration only.

Roll convention (measured 2026-11-26): increasing servo 5 turns the finger line clockwise seen from
behind the gripper = right-hand rotation about the gripper axis (wrist -> tip).
The bag's height is not measurable from one view (crumpled), so --height is used for clearances and
the grip height is chosen so the LOWER finger just clears the plate after the wrist turn.

User requests (2026-11-26): grab the '情' end; start and end folded, turned left (PHOTO_BASE);
move quickly and smoothly (no long stop-and-go steps).

Usage: python bag_pick.py [--target blue] [--height 3] [--dry] [--centre]
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
import urllib.request

import cv2
import numpy as np

import box_measure

import pick_place_calib as M

HERE = os.path.dirname(os.path.abspath(__file__))

def _box_given():
    """speed 2026-12-10: the carton box the collector already measured on its photo (env DOFBOT_BOX =
    "cx,cy,ux,uy,a,b,h,iou"), taken in the same folded-aside pose with the same outline -> not fitted again here
    (the fits took 5-10 s per carton)"""
    v = os.environ.get("DOFBOT_BOX")
    if not v:
        return None
    try:
        cx, cy, ux, uy, a_, b_, h_, iou_ = (float(t) for t in v.split(","))
    except ValueError:
        return None
    return {"c": np.array([cx, cy]), "u": np.array([ux, uy]), "a": a_, "b": b_, "h": h_, "iou": iou_,
            "standing": bool(h_ > max(a_, b_))}


BOX_GIVEN = _box_given()

OPEN, SPAN = 6, 6.0                     # gripper fully open / finger spread when open (cm)
SQUEEZE = 10.0     # degrees past first contact (user 2026-12-10: "세게 잡아줘" -> 10 for every object; the
                   # 2026-12-07 rule: never more than ~10 past the reading while holding, or the servo clicks). NEVER command a full 180 close on an object: the servo stalls
                   # and its gears grind (2026-11-26, vinyl knot) -> M.gentle_close stops at contact + SQUEEZE
# lying Picnic, taught by hand 2026-11-27 (hand_poses session_20261127_165153 #1, record picnic_20261127_175652):
# fingers across the SHORT side (wrist turned to match however the carton lies), fingertip 1.7 cm beyond the
# carton centre along the approach (radial) direction, pitch ~61, gripper fully open, and DEEP - the lower
# finger right down on the plate. Demo: tip model z 1.05 (-1.35 above the plate) with the closing line
# tilted (vertical component 0.47).
PICNIC = {"past": 1.7, "pitch": 61.0, "tip_z": -1.35, "cz": 0.47}
# lying Yoplait cup, taught by hand 2026-11-27 (hand_poses session_20261127_172343 #1 vs record
# yoplait_lying_20261127_182159): fingers close ACROSS the cylinder (perpendicular to its axis) at its middle,
# deep so the cup is well inside the fingers. Fingertip 2.2 cm beyond the footprint centre along the radial
# direction, pitch ~56, held with the stop-when-held grip. Demo joints [66.3, 58.1, 14.1, 52.0, 20.4, 40.3];
# tip model z 1.78 (-0.62 above the plate), closing line vertical component 0.53.
CUP_LYING = {"past": 2.2, "pitch": 56.0, "tip_z": -0.62, "cz": 0.53}
# lying Yakult bottle (3.5 dia x 7.5), taught by hand 2026-12-07 (hand_poses session_20261207_135332 #1, servos
# [38.8, 67.7, 4.6, 45.0, 113.1, 34.1]; bottle footprint centre from the camera (10.69, -13.85), its axis at 99 deg):
# fingers close ACROSS the bottle (closing line 18 deg seen from above = 9 deg off the perpendicular to its axis,
# wrist turned to match), fingertip 2.0 cm beyond the footprint centre along the radial direction (the gripper is
# slanted 63 deg, so the fingers hold the body about 1 cm past its middle), fingertips down at the plate (model
# -1.1 cm), gripper open ~34. Before this the lying bottle used an untaught top grasp: 1 success in 3 tries.
BOTTLE_LYING = {"past": 2.0, "pitch": 62.7, "tip_z": -1.1, "cz": 0.18}
# (VINYL_LEFT / VINYL_OUT removed 2026-12-12: the "too close to the robot" of 12-10 is the slanted-finger offset,
#  now the same geometric rule for every bag at every place - see "finger middle on the body centre")
KNOT_Z = 0.5       # knot point back-projected at this fraction of the height (was 0.8, see knot_centre)
# lying Yoplait cup with its OPENING FACING THE ROBOT (user 2026-12-10, corrected the same day: "그리퍼를 수직으로 90도
# 돌려서 구멍에 하나 넣고 요플레 위쪽으로 집게 하나가 밖으로 빠져있어서 잡도록"): the wrist is turned so the fingers
# open/close UP-DOWN (in the arm's vertical plane). The gripper slides in along its own axis from in front of the
# opening: the LOWER finger goes into the hole, the UPPER finger passes over the cup, and they pinch the cup's TOP
# wall. The fingertip midpoint sits on the top wall ("top" cm up), "depth" cm in from the rim, on the cup axis.
# (First version the same day pinched a SIDE wall with the fingers level - the user did not want that.)
# user 2026-12-10 (after the first try, 3.5 in at pitch 42 closed on nothing): "손가락이 컵 구멍 안쪽으로 깊숙하게 더
# 들어가도록" -> midpoint 4.8 cm in (near the cup's bottom end, where the top wall is ~4.4 up), flatter pitch ~35 so
# the lower finger still enters low through the opening (lower fingertip ~3.1 cm inside)
# user 2026-12-10 14:02: "집게를 지금처럼 아래로 하는 게 아니라 요플레 컵 쪽으로 집게가 더 가야" -> the gripper no longer
# slides in along its own (down-slanted) axis: it stands in front of the opening at the grasp height and moves
# STRAIGHT TOWARD THE CUP (level, "back" cm along the line from the base, ending "lift" lower), as flat as the arm
# allows at each step (the arm cannot go flatter than ~35-48 deg at r 20-24, see hole_slide)
# 14:11: "집게가 완전히 구멍 안으로 거의 다 들어가게 한 뒤 오므리기, 요플레 쪽으로 더 많이" (4.8 in: the lower finger was
# only ~3 cm inside and closed on nothing) -> midpoint 6.3 cm in, the lower finger ~4.5 cm deep (cup 5.5 long)
# top 3.9: the fingertips meet past the cup end, so the closing line (finger axis, tilted up ~30 deg toward the
# gripper) runs through the top wall (4.4-4.8 up) 4-5 cm in
# 14:20 TAUGHT in the air (user: "1 cm 더 높게" twice + "아래 그리퍼가 요플레 쪽으로 3 cm 더 접근해서 닫아야", then "적용해"):
# fingertip midpoint 5.9 cm up, 9.3 cm in from the rim, slide 10 cm level toward the cup. The finger model below
# called this "hits the opening / the bottom" though the user watched it pass -> pass_z / max_in are set from
# that taught path (+0.5) and only refuse cups where the arm would have to come in steeper than taught.
HOLE = {"depth": 9.3, "max_in": 8.3, "top": 5.9, "pitch": 30.0, "lift": 0.8, "up_clear": 6.5, "back": 10.0,
        "max_off": 35.0, "min_ratio": 1.2,
        "pass_z": 8.3, "min_in": 0.8, "floor": 0.8}
END_IN = 3.0                            # grip this far in from the '情' end of the bag (cm)
BOTTLE_SQUEEZE = 10.0                   # degrees past first contact for the lying bottle (8 with the slow close)
PICNIC_SQUEEZE = 10.0                    # degrees past first contact for the lying carton (10 -> 6 2026-12-07: the
                                         # vertical grip holds the stiff lower edges; 10 deg more gave a "뚝" click)
PICNIC_DIMS = (4.8, 3.8, 11.9)          # width, thickness, length (cm)
BOX_MIN_IOU = 0.85                      # measured carton size trusted above this overlap (box_measure)
BOX_SPARE = 0.1                         # refuse only cartons wider than 5.9 cm (15:44: the pink BR measured 5.0-5.8 over
                                        # several photos and had been carried fine at 14:59 - 5.4 refused it)
# user 2026-12-07: the open fingers (6 cm) have only 0.6 cm to spare on each side of the 4.8 cm carton, and with the
# gripper slanted at the taught pitch 61-65 the closing line was tilted 25 deg -> 5.4 cm seen from above, 0.3 cm to
# spare: a few mm of position error put one finger ON the carton's top edge ("한 쪽으로 치우쳐져서", it then stopped
# at ~100-112 deg = "held" on the edge and the carton fell out). Now the gripper comes down as STEEP as the arm
# reaches (vertical out to r ~15, 75 at r 20): the closing line is (nearly) level, the whole 0.6 cm is free and the
# descent does not push the carton sideways. The fingers' grip point hangs behind the fingertip by
# PICNIC_DEPTH * cos(pitch) (= the taught 1.7 cm at pitch 61, 0 when vertical).
PICNIC_DEPTH = 1.7 / math.cos(math.radians(61.0))
                                        # (112 was too tight: the centred vertical grips of 18:02 held at 110-111,
                                        # command 113-115, and were let go - "잡았다 바로 놓는데"; the lift check
                                        # after lifting is the main guard against edge-only grips)


def picnic_past(p):
    return PICNIC_DEPTH * max(0.0, math.cos(math.radians(p)))


def probe_empty(pose_at, close, more=6.0):
    """after lifting: close `more` degrees past the READING for a moment. Free fingers follow (the object slipped
    out / was never between them: 2026-12-07 the carton was "held" on its edge, lifted 0 cm, carried and 'placed'
    while it lay where it was); fingers on an object barely move. Back to `close` either way. Returns degrees moved.
    (First version went `close` + 10 = ~20 deg past the reading on a held carton -> the gripper gears clicked.)"""
    r0 = M.get()["servos"][5]
    M.rq("/servos", {"servos": [round(v, 2) for v in pose_at(r0 + more)], "ms": 120})
    time.sleep(0.35)
    r1 = M.get()["servos"][5]
    M.rq("/servos", {"servos": [round(v, 2) for v in pose_at(close)], "ms": 100})
    time.sleep(0.1)
    return r1 - r0


def photo():
    d = urllib.request.urlopen(f"http://{__import__('pihost').PI}:8090/external_full.jpg", timeout=10).read()
    return cv2.imdecode(np.frombuffer(d, np.uint8), cv2.IMREAD_COLOR)


def calib():
    I = json.load(open(os.path.join(HERE, "extcam_intrinsics.json")))
    K, D = np.array(I["K"]), np.array(I["D"]).reshape(4, 1)
    E = json.load(open(os.path.join(HERE, "extcam_extrinsics.json")))
    R, _ = cv2.Rodrigues(np.array(E["robot_to_camera"]["rvec"]))
    C = np.array(E["camera_position_robot_cm"])

    def p2r(px, z):
        n = cv2.fisheye.undistortPoints(np.array(px, float).reshape(-1, 1, 2), K, D).reshape(-1, 2)
        rays = (R.T @ np.c_[n, np.ones(len(n))].T).T
        return C[None, :2] + rays[:, :2] * ((z - C[2]) / rays[:, 2])[:, None]
    return p2r


def red_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 80, 60), (12, 255, 255)) | cv2.inRange(hsv, (165, 80, 60), (180, 255, 255))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))


def find_bag(img, p2r, H, at=None, mask=None):
    if mask is not None:      # the exact object outline from scene.py (auto collection)
        c, short, Ls, Ll = shape_from_region(mask > 0, p2r, H)
        return c, short, Ls, Ll, mask > 0
    m = red_mask(img)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    cands = [(st[k, 4], k) for k in range(1, n)
             if st[k, 4] > 3000 and 10 < math.hypot(*p2r(cen[k], 1.0)[0]) < 33]
    if not cands:
        raise SystemExit("bag not found on the plate")
    if at is not None:        # several red things (e.g. the red paper): the one nearest to the given point
        cands = [(-math.hypot(*(p2r(cen[k], 1.0)[0] - np.asarray(at, float))), k) for _, k in cands]
    k = max(cands)[1]
    cnt = max(cv2.findContours((lab == k).astype(np.uint8), 0, 1)[0], key=len).reshape(-1, 2).astype(float)
    G = p2r(cnt, H / 2)
    (cx, cy), (w, h), ang = cv2.minAreaRect(G.astype(np.float32))
    a = math.radians(ang)
    d1 = np.array([math.cos(a), math.sin(a)])
    d2 = np.array([-d1[1], d1[0]])
    short = d1 if w < h else d2
    return np.array([cx, cy]), short, min(w, h), max(w, h), lab == k


def any_mask(img):
    """anything bright or colourful on the dark plate (same rule as the general detector)"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 0, 110), (180, 255, 255)) | cv2.inRange(hsv, (0, 90, 60), (180, 255, 255))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))


def own_colour_mask(before, region):
    """mask function for the bag's own colours: hue bins (saturated pixels) that are much more common inside its
    outline than on the plate in a ring around it, in the "before" photo. None if it has no such colour."""
    hsv = cv2.cvtColor(before, cv2.COLOR_BGR2HSV)
    sat = (hsv[..., 1] >= 80) & (hsv[..., 2] >= 60)
    rpx = int(max(40, 0.5 * np.sqrt(region.sum())))
    ring = (cv2.dilate(region.astype(np.uint8), np.ones((2 * rpx + 1, 2 * rpx + 1), np.uint8)) > 0) & ~region
    def hist(sel):
        h = np.bincount(hsv[..., 0][sel & sat], minlength=180).astype(float) / max(1, sel.sum())
        return np.convolve(np.r_[h[-2:], h, h[:2]], np.ones(5), "valid")      # +-2 bins, hue wraps around
    hr, hg = hist(region), hist(ring)
    bins = (hr > 3 * hg + 0.002) & (hr > 0.005)
    if not bins.any():
        return None
    lut = bins.astype(np.uint8) * 255
    def mfn(img):
        h_ = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        m = cv2.LUT(h_[..., 0], np.r_[lut, np.zeros(76, np.uint8)])
        m[(h_[..., 1] < 80) | (h_[..., 2] < 60)] = 0
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    if ((mfn(before) > 0) & region).sum() < 0.1 * region.sum():
        return None
    return mfn


def white_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 0, 140), (180, 70, 255))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))


def shape_from_region(region, p2r, H):
    cnt = max(cv2.findContours(region.astype(np.uint8), 0, 1)[0], key=len).reshape(-1, 2).astype(float)
    G = p2r(cnt, H / 2)
    (cx, cy), (w, h), ang = cv2.minAreaRect(G.astype(np.float32))
    d1 = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
    d2 = np.array([-d1[1], d1[0]])
    short = d1 if w < h else d2
    return np.array([cx, cy]), short, min(w, h), max(w, h)


def r2p_fn():
    """robot (x, y, z) cm -> external camera pixel (inverse of calib()'s p2r)"""
    I = json.load(open(os.path.join(HERE, "extcam_intrinsics.json")))
    K, D = np.array(I["K"]), np.array(I["D"]).reshape(4, 1)
    E = json.load(open(os.path.join(HERE, "extcam_extrinsics.json")))["robot_to_camera"]
    rv, tv = np.array(E["rvec"], float).reshape(3, 1), np.array(E["tvec_cm"], float).reshape(3, 1)
    return lambda P: cv2.fisheye.projectPoints(np.asarray(P, float).reshape(-1, 1, 3), rv, tv, K, D)[0].reshape(-1, 2)


def box_fit(region, c0, short0, dims, r2p):
    """user 2026-12-07: the lying Picnic was gripped at its END and pushed - the YOLO outline includes the side
    face (and an open flap), so the H/2 rectangle came out 8.4 x 16.5 cm (real 4.8 x 11.9) and its centre 1.5 cm
    off. Here a box of the REAL size (lying on either side) is projected into the photo and moved / turned until its
    silhouette matches the outline best (IoU). dims = (width, thickness, length). Returns (centre, short axis,
    width across, height, IoU)."""
    L = dims[2]
    ys, xs = np.nonzero(region)
    X0, Y0 = xs.min() - 60, ys.min() - 60
    sub = region[max(0, Y0):ys.max() + 60, max(0, X0):xs.max() + 60].astype(np.uint8)
    X0, Y0 = max(0, X0), max(0, Y0)
    a0 = math.atan2(short0[1], short0[0])
    small = cv2.resize(sub, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST)   # coarse search: 1/4 size

    def score(ctr, ang, W, H, coarse=False):
        u = np.array([math.cos(ang), math.sin(ang)]); v = np.array([-u[1], u[0]])
        P = r2p([[*(ctr + su * W / 2 * u + sv * L / 2 * v), z] for su in (-1, 1) for sv in (-1, 1) for z in (0.0, H)])
        ref, k = (small, 0.25) if coarse else (sub, 1.0)
        m = np.zeros(ref.shape, np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(((P - [X0, Y0]) * k).astype(np.int32)), 1)
        return (m & ref).sum() / max(1, (m | ref).sum())

    best = None
    for W, H in ((dims[0], dims[1]), (dims[1], dims[0])):      # wide face up / lying on its narrow side
        for dx in np.arange(-3.0, 3.01, 0.5):
            for dy in np.arange(-3.0, 3.01, 0.5):
                for da in range(-24, 25, 4):
                    ctr, ang = np.asarray(c0, float) + [dx, dy], a0 + math.radians(da)
                    s = score(ctr, ang, W, H, coarse=True)
                    if best is None or s > best[0]:
                        best = (s, ctr, ang, W, H)
    s0, c1, a1, W, H = best
    best = (score(c1, a1, W, H), c1, a1, W, H)
    for dx in np.arange(-0.5, 0.51, 0.125):                    # fine
        for dy in np.arange(-0.5, 0.51, 0.125):
            for da in range(-4, 5):
                ctr, ang = c1 + [dx, dy], a1 + math.radians(da)
                s = score(ctr, ang, W, H)
                if s > best[0]:
                    best = (s, ctr, ang, W, H)
    s, c, a, W, H = best
    return c, np.array([math.cos(a), math.sin(a)]), W, H, s


def fat_middle(region, p2r, H):
    """tied vinyl bundle: the user wants the CHUBBY MIDDLE gripped (2026-11-26) - the bulky body between
    the knot / tails. Its footprint holds most of the bundle's area, so the area centroid of the outline
    (back-projected at mid-height) sits on it (the min-area-rect centre and the narrow neck do not)."""
    ys, xs = np.nonzero(region)
    k = max(1, len(xs) // 8000)
    return p2r(np.c_[xs[::k], ys[::k]], H / 2).mean(0)


def body_centre(region, p2r, H):
    """a bag whose 情 glyph is not visible (2026-12-14: an unknown twisted orange wrapper was gripped "3 cm in
    from the whiter end", beside the bag - the fingers closed on nothing). Grip the MIDDLE OF THE BODY: the area
    centroid of the outline, moved to the nearest spot that lies well inside the outline (a bent or twisted bag's
    centroid can fall outside it), back-projected at mid-height."""
    m = region.astype(np.uint8)
    ys, xs = np.nonzero(m)
    cx, cy = xs.mean(), ys.mean()
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    deep = dt[ys, xs] >= 0.6 * dt[ys, xs].max()
    k = int(np.argmin(np.where(deep, (xs - cx) ** 2 + (ys - cy) ** 2, np.inf)))
    return p2r(np.array([[float(xs[k]), float(ys[k])]]), H / 2)[0]


def knot_centre(region, p2r, H):
    """tied vinyl: user 2026-12-10 "가운데에 동그란 영역을 잡아야해" - the ROUND KNOT in the middle, not the area
    centroid. = the centre of the largest circle that fits inside the outline (the thickest, roundest spot), looked
    for in the middle 60 % along the bundle's length (the tails are thin anyway). Back-projected near the top of
    the knot (0.8 H), where the camera sees that point."""
    m = region.astype(np.uint8)
    ys, xs = np.nonzero(m)
    P = np.c_[xs, ys].astype(float)
    mu = P.mean(0)
    w, v = np.linalg.eigh(np.cov((P - mu).T))
    t = (P - mu) @ v[:, -1]
    lo, hi = np.percentile(t, 40), np.percentile(t, 60)   # 20-80 and 33-67 % both picked the round END blob (14:05-14:06 misses)
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    T = ((np.c_[np.arange(m.shape[1])[None, :].repeat(m.shape[0], 0).ravel(),
                np.arange(m.shape[0])[:, None].repeat(m.shape[1], 1).ravel()] - mu) @ v[:, -1]).reshape(m.shape)
    dt[(T < lo) | (T > hi)] = 0
    y, x = np.unravel_index(int(np.argmax(dt)), dt.shape)
    # 2026-12-10 18:5x (user: "긴 방향이 로봇을 향했을 때 오른쪽으로 갔어"): back-projected at HALF the height, not 0.8 H.
    # The widest-circle centre of the SILHOUETTE is the middle of footprint + top as the camera sees them (~H/2);
    # 0.8 H pulled the point toward the camera, which sits to the robot's RIGHT (10, -9, 37) - on the left half of
    # the plate that is a sideways error (0.4 cm right at (17.4, 8.0)). With the 3 deg base_extra it is now 1.4 cm
    # left of the old point, like the 1.5 cm that worked there at 14:07 (bundle pointing at the robot).
    return p2r(np.array([[x, y]], float), KNOT_Z * H)[0], (int(x), int(y)), float(dt[y, x])


def back_grip(img, region, c, short, p2r, H):
    """chocopie bag lying FACE DOWN (user 2026-11-27): the back is half beige, half red, with the red text
    '오리온 초코파이 情'. Grip where the red/beige BOUNDARY passes the 情 (the biggest red glyph on the beige
    half), at the same depth as the front-side 情 grip. Returns the grip point or None."""
    longd = np.array([-short[1], short[0]])
    cs = max(cv2.findContours(region.astype(np.uint8), 0, 1)[0], key=len)
    hull = np.zeros(region.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(cs), 255)
    hull = cv2.dilate(hull, np.ones((61, 61), np.uint8))       # the red region is only the red half: widen
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    beige = (hsv[:, :, 2] > 150) & (hsv[:, :, 1] < 70) & (hull > 0)
    redm = ((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 165)) & (hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 60)
    beige_area = cv2.morphologyEx(beige.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8)) > 0
    if beige_area.sum() < 3000:
        return None
    text = cv2.dilate((redm & beige_area).astype(np.uint8), np.ones((7, 7), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(text)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, 4]))                          # 情 = the biggest red glyph
    t_h = float((p2r(cen[k][None], H / 2)[0] - c) @ longd)
    ys, xs = np.nonzero(hull > 0)
    ys, xs = ys[::2], xs[::2]
    P = p2r(np.c_[xs, ys], H / 2)
    t, u = (P - c) @ longd, (P - c) @ short
    sel = np.abs(t - t_h) < 1.0
    ub = u[sel & beige[ys, xs]]
    ur = u[sel & redm[ys, xs] & ~beige_area[ys, xs]]
    if len(ub) < 20 or len(ur) < 20:
        return None
    if ub.mean() < ur.mean():
        bd = (np.percentile(ub, 95) + np.percentile(ur, 5)) / 2
    else:
        bd = (np.percentile(ub, 5) + np.percentile(ur, 95)) / 2
    return c + longd * t_h + short * bd


def find_hanja(img, region, p2r, H):
    """the big white hanja 情 on the FRONT of the chocopie bag = the biggest white glyph ENCLOSED BY RED
    inside the bag outline (the silver crimped ends and folds are white too, but not surrounded by red).
    Checked 2026-11-27 on 17 photos of flat and crumpled bags: 16 right (the miss had 情 folded away).
    Returns its robot (x, y) or None."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    reg = region.astype(np.uint8)
    red = (((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 165)) & (hsv[:, :, 1] > 110) & (hsv[:, :, 2] > 70)).astype(np.uint8)
    white = ((hsv[:, :, 1] < 60) & (hsv[:, :, 2] > 185) & (reg > 0)).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
    best = None
    for k in range(1, n):
        if st[k, 4] < 800:
            continue
        comp = (lab == k).astype(np.uint8)
        ring = (cv2.dilate(comp, np.ones((25, 25), np.uint8)) > 0) & (comp == 0)
        redfrac = float(red[ring].mean()) if ring.any() else 0.0
        score = st[k, 4] * redfrac ** 2                       # big AND enclosed by red
        if best is None or score > best[0]:
            best = (score, k, redfrac)
    if best is None or best[2] < 0.35:
        return None
    ys, xs = np.nonzero(lab == best[1])
    return p2r(np.c_[xs.mean(), ys.mean()], H / 2)[0]


def hanja_end(img, region, c, longd, p2r, H):
    """+1 / -1: which end of the long axis carries the big white '情' (white strokes on the red print).
    White = bright and unsaturated inside the bag's convex hull (shrunk so the side seams count less)."""
    cs = max(cv2.findContours(region.astype(np.uint8), 0, 1)[0], key=len)
    hull = np.zeros(region.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(cs), 255)
    hull = cv2.erode(hull, np.ones((21, 21), np.uint8))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    ys, xs = np.nonzero((hsv[:, :, 2] > 170) & (hsv[:, :, 1] < 70) & (hull > 0))
    if len(xs) < 500:
        return 0, 0.0
    t = (p2r(np.c_[xs, ys], H / 2) - c) @ longd
    return (1 if t.mean() > 0 else -1), float(abs((t > 0).mean() - 0.5) * 2)


def cup_axis(region, p2r, H):
    """axis of a LYING cup = the mirror-symmetry line of its outline (back-projected at mid-height).
    (The min-area rect is unreliable: the 6.2 rim makes the footprint almost square.)"""
    from scipy.spatial import cKDTree
    ys, xs = np.nonzero(region)
    k = max(1, len(xs) // 6000)
    P = p2r(np.c_[xs[::k], ys[::k]], H / 2)
    c = P.mean(0)
    tree = cKDTree(P)
    best = None
    for deg in np.arange(0, 180, 1.0):
        a = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
        n = np.array([-a[1], a[0]])
        d = float(np.mean(tree.query(P - 2 * np.outer((P - c) @ n, n))[0]))
        if best is None or d < best[0]:
            best = (d, a)
    return c, best[1]


def cup_rim_end(region, p2r, H, c, ax):
    """which end of a lying cup is the wide square rim (= the opening): the outline is ~6.2 cm wide at the rim end
    and ~4.4 at the bottom end (8 of 8 earlier photos, 2026-12-10). Returns (rim point, unit vector centre->rim,
    rim width, bottom width)."""
    ys, xs = np.nonzero(region)
    k = max(1, len(xs) // 6000)
    P = p2r(np.c_[xs[::k], ys[::k]], H / 2)
    t = (P - c) @ ax
    n = (P - c) @ np.array([-ax[1], ax[0]])
    lo, hi = np.percentile(t, 3), np.percentile(t, 97)
    L = hi - lo

    def wid(a, b):
        s_ = n[(t >= lo + a * L) & (t <= lo + b * L)]
        return float(np.percentile(s_, 97) - np.percentile(s_, 3)) if len(s_) > 10 else 0.0
    w_lo, w_hi = wid(0.0, 0.25), wid(0.75, 1.0)
    if w_hi >= w_lo:
        return c + ax * hi, ax.copy(), w_hi, w_lo
    return c + ax * lo, -ax, w_lo, w_hi


def hole_slide(g, rim_pt, u_rim):
    """the level slide toward a lying cup's opening (see HOLE): [(x, y, z, pitch)] from HOLE["back"] cm in front
    of the grasp point (and HOLE["lift"] higher) to it, plus whether the fingers stay clear: the lower fingertip
    must cross the rim plane below HOLE["pass_z"] and end HOLE["min_in"] inside, the upper one must pass over the
    cup above HOLE["up_clear"] (the 6.2 rim flange). Fingers open up-down, SPAN apart."""
    f = g / np.linalg.norm(g)
    PL = M.plate_at(g[0], g[1])
    g2 = SPAN / 2
    n = max(2, int(HOLE["back"] / 0.5))
    pts, why = [], ""
    lo_in = lo_z = None
    for k in range(n + 1):
        s_ = k / n
        q = g - f * HOLE["back"] * (1 - s_)
        z = HOLE["top"] + HOLE["lift"] * (1 - s_)
        qp = M.reach_pitch(float(np.linalg.norm(q)), PL + z, HOLE["pitch"])
        if qp is None:
            return pts, False, f"not reachable at r {np.linalg.norm(q):.1f}"
        pr = math.radians(qp)
        dep = float((q - rim_pt) @ (-u_rim))                  # midpoint depth inside the rim plane
        lo_in, lo_z = dep - g2 * math.sin(pr), z - g2 * math.cos(pr)
        up_in, up_z = dep + g2 * math.sin(pr), z + g2 * math.cos(pr)
        if lo_in > 0 and lo_z + lo_in * math.tan(pr) > HOLE["pass_z"] and not why:
            why = f"the lower finger would hit the top of the opening ({lo_z + lo_in * math.tan(pr):.1f} cm up)"
        if lo_z < HOLE["floor"] and not why:
            why = f"the lower finger would be too low ({lo_z:.1f} cm)"
        if -0.5 < up_in < 6.0 and up_z < HOLE["up_clear"] and not why:
            why = f"the upper finger would hit the cup ({up_z:.1f} cm up over it)"
        pts.append((float(q[0]), float(q[1]), PL + z, qp))
    if lo_in > HOLE["max_in"] and not why:
        why = f"the lower finger would hit the cup's bottom ({lo_in:.1f} cm inside)"
    if lo_in < HOLE["min_in"] and not why:
        why = f"the lower finger would be only {lo_in:.1f} cm inside"
    return pts, not why, why or f"lower finger {lo_in:.1f} cm inside at {lo_z:.1f} cm, pitch {pts[-1][3]:.0f}"


def plan_roll(c, short, pitch, tilt_w=0.6):
    pr = math.radians(pitch)
    f = np.array([c[0], c[1], 0.0]) / math.hypot(*c)
    a = np.array([math.cos(pr) * f[0], math.cos(pr) * f[1], -math.sin(pr)])
    r0 = np.array([-f[1], f[0], 0.0])
    s_ang = math.degrees(math.atan2(short[1], short[0]))
    best = None
    for th in range(-90, 91):
        t = math.radians(th)
        cd = math.cos(t) * r0 + math.sin(t) * np.cross(a, r0)
        diff = abs((math.degrees(math.atan2(cd[1], cd[0])) - s_ang + 90) % 180 - 90)
        tilt = math.degrees(math.asin(min(1.0, abs(cd[2]))))
        score = diff + tilt_w * tilt
        if best is None or score < best[0]:
            best = (score, th, diff, tilt, abs(cd[2]))
    return best[1:]


# user 2026-12-10 18:0x: a vinyl bundle right next to the robot (r 9.8) - the open fingers closed along the line to the
# base, the inner fingertip came down 6.8 cm from the base axis, caught on the robot's black base plate and stopped
# there (held at 107.8, carried nothing). At 7.1 cm (next try) it did not; at 7.6 (18:06) it did again - the user:
# the FINGERTIP comes down on the black base plate, whose edge is ~8 cm from the base axis -> 8 + 1 cm for the finger
BASE_CLEAR = 9.0
BASE_SHIFT_COST = 15.0      # deg of closing-line error worth 1 cm of moving the grip point out (prefer moving out)
# a white vinyl bundle stops the fingers at 126-160 (all runs so far; gentle_close returns that + the squeeze, 10);
# 107.8 (command 117.8) and 120.1 (18:06, command 130.1) were the base plate -> a command below this: the fingers
# are on something else - open, back up and start again from a new photo instead of carrying nothing
# 2026-12-12: the hold command is now the settled reading + 5 (teleop_server HOLD_ERR), not reading + 10 -> same
# cut-off on the reading (124) = command 129
VINYL_MIN_CLOSE = 129.0


def clear_of_base(g, short, pitch, tilt_w=0.6):
    """plan_roll, but the open fingers must not reach the robot's base plate: every wrist turn is scored by how far
    off the short side it closes plus how far the grip point would have to move OUT along the line from the base
    to keep the inner fingertip BASE_CLEAR cm out. Returns (g, th, diff, tilt, cz, shift)."""
    th, diff, tilt, cz = plan_roll(g, short, pitch, tilt_w)
    r = math.hypot(*g)
    f2 = np.asarray(g, float) / r
    pr = math.radians(pitch)
    f = np.array([f2[0], f2[1], 0.0])
    a = np.array([math.cos(pr) * f[0], math.cos(pr) * f[1], -math.sin(pr)])
    r0 = np.array([-f[1], f[0], 0.0])
    s_ang = math.degrees(math.atan2(short[1], short[0]))

    def line(t_deg):
        t = math.radians(t_deg)
        cd = math.cos(t) * r0 + math.sin(t) * np.cross(a, r0)
        return cd, max(0.0, BASE_CLEAR - (r - SPAN / 2 * abs(float(cd @ f))))

    if line(th)[1] <= 0:
        return np.asarray(g, float), th, diff, tilt, cz, 0.0
    best = None
    for t_ in range(-90, 91):
        cd, need = line(t_)
        d_ = abs((math.degrees(math.atan2(cd[1], cd[0])) - s_ang + 90) % 180 - 90)
        tl = math.degrees(math.asin(min(1.0, abs(cd[2]))))
        sc = d_ + tilt_w * tl + BASE_SHIFT_COST * need
        if best is None or sc < best[0]:
            best = (sc, t_, d_, tl, abs(cd[2]), need)
    _, th, diff, tilt, cz, need = best
    return np.asarray(g, float) + f2 * need, th, diff, tilt, cz, need


def pose_r(x, y, z, p, grip, roll):
    s = M.pose(x, y, z, p, grip)
    s[4] = roll
    return s


def carry_plan(g, z, pz, dx, dy, zt, show=False):
    """(up, a0, a1, down): lift profile from the grasp point, the two bearings, and the profile down to the
    set-down point (dx, dy, zt). Profiles are [(r, z, pitch)] in the arm's vertical plane (M.carry_profile):
    as high as the arm reaches with the gripper flattened to M.CARRY_PMIN, every joint below M.CARRY_TOP."""
    a0, a1 = math.atan2(g[1], g[0]), math.atan2(dy, dx)
    r0, r1 = math.hypot(g[0], g[1]), math.hypot(dx, dy)
    rc = min(21.0, max(15.0, (r0 + r1) / 2))
    up = M.carry_profile(r0, z, pz, rc, M.zmax_at(rc, M.CARRY_PMIN), M.CARRY_PMIN, straight=6.0)   # up first
    rc, zc, _ = up[-1]
    pd = M.pitch_for(dx, dy, [zt], near=pz)
    down = M.carry_profile(r1, zt, pd, rc, zc, M.CARRY_PMIN, straight=M.DOWN_STRAIGHT)[::-1][1:] + [(r1, zt, pd)]
    if show:
        fmt = lambda pts: "  ".join(f"({r:.1f}, {zz - M.Z0:.1f}, {q:.0f})" for r, zz, q in pts)
        print("   lift   (r, height above the plate, pitch): " + fmt(up))
        print(f"   turn the base {math.degrees(a1 - a0):+.0f} deg at r {rc:.1f}, fingertip {zc - M.Z0:.1f} cm above the plate")
        print("   lower  (r, height above the plate, pitch): " + fmt(down))
    return up, a0, a1, down


def glide(points, total_ms):
    """smooth multi-point move: each segment is sent just before the previous one ends (no full stop)"""
    seg = total_ms / len(points)
    for k, s in enumerate(points):
        r = M.rq("/servos", {"servos": [round(v, 2) for v in s], "ms": int(seg)})
        if not r["ok"]:
            M.rq("/stop")
            raise SystemExit(f"move refused: {r['error']}")
        time.sleep(seg / 1000 * (0.85 if k < len(points) - 1 else 1.0))
    time.sleep(0.1)
    g = M.get()
    if g["blocked"]:
        M.rq("/stop")
        print("   contact reported - cleared")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="blue")
    ap.add_argument("--at", type=float, nargs=2, default=None, metavar=("X", "Y"),
                    help="robot (x, y) of the object to pick when several lie on the plate")
    ap.add_argument("--mask", default=None, help="PNG with the exact outline of the object to pick (from scene.py)")
    ap.add_argument("--height", type=float, default=None, help="default 3.0 (snack bag) / 3.5 (white vinyl knot)")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--centre", action="store_true", help="grip the middle of the bag instead of the '情' end")
    ap.add_argument("--white", action="store_true",
                    help="white tied vinyl bundle: grip its thick middle (the knot), not a red snack bag")
    ap.add_argument("--back", action="store_true",
                    help="chocopie bag FACE DOWN: grip the red/beige boundary next to the 情 on the back")
    ap.add_argument("--cup-lying", action="store_true",
                    help="Yoplait cup LYING on its side: grip the middle of the cylinder from both sides, deep")
    ap.add_argument("--picnic", action="store_true",
                    help="Picnic carton LYING down: grip the middle (where the '피크닉' logo is) across its width")
    ap.add_argument("--bottle-lying", action="store_true",
                    help="small bottle (Yakult) LYING on its side: fingers across the bottle, taught 2026-12-07")
    ap.add_argument("--paper-at", type=float, nargs=2, default=None, metavar=("X", "Y"),
                    help="robot (x, y) of the target paper, used when the paper itself is hidden under an object")
    a = ap.parse_args()
    H = a.height if a.height is not None else (3.5 if a.white or a.bottle_lying else 3.8 if a.picnic
                                               else 4.2 if a.cup_lying else 3.0)
    TAUGHT = (PICNIC if a.picnic else CUP_LYING if a.cup_lying else BOTTLE_LYING if a.bottle_lying
              else None)                                 # hand-taught lying grasps
    global OPEN, SPAN
    # (was: white / lying bottle opened only to 30 = 5.4 cm. user 2026-12-07: every grasp comes in WIDE open. Their
    # grip height is set by the closed fingertips (closed_lift term), not by the open spread, so it stays the same)
    M.TEMPO = 0.5                                        # fold / unfold / turn twice as fast
    MASK = None if a.mask is None else cv2.imread(a.mask, 0)
    if not a.dry:
        M.arm_up()                                       # folded rest pose (never upright: camera)
        M.look_aside()                                   # folded arm turned aside so it hides nothing
    M.calibrate_retry()                                  # camera re-fit from the plate markers, in-process
    cur = json.load(open(os.path.join(HERE, "camera_current.json")))
    before = cv2.imread(os.path.join(HERE, cur["image"]))
    p2r = calib()
    if a.white or TAUGHT:                                # the general detector (papers / markers / hands excluded)
        M.perceive(a.target, H, [a.target], calibrate=False, at=a.at, mask=MASK,   # calibrated just above
                   paper_at=a.paper_at)
        region = M.LAST["mask"]
        c, short, Ls, Ll = shape_from_region(region, p2r, H)
        if a.picnic:                                     # real-size box fitted to the photo (see box_fit)
            c0, Ls0, Ll0 = c, Ls, Ll
            # user 2026-12-10 (task 2 = generalisation): the carton's size is MEASURED (box_measure: footprint,
            # thickness, place, turn) instead of assuming the taught Picnic 4.8 x 3.8 x 11.9. Today's photos:
            # lying Picnic 4.7-4.9 x 11.5-11.8 x 4.1-5.2, pink BR 5.0-5.8 x 10.3-10.9 x 3.6-4.2, coconut
            # water 5.2 x 12.6 x 3.9. Not trusted (outline mixed with other things): the Picnic-size fit as before.
            if BOX_GIVEN is not None and not BOX_GIVEN["standing"]:
                fb = BOX_GIVEN                           # measured by the collector on its photo: not refitted
                print(f"   box from the scene measurement: {box_measure.describe(fb)} (not fitted again)")
            else:
                fb = box_measure.fit_box(region, r2p_fn(), c, standing=False)
            if fb["iou"] >= BOX_MIN_IOU:
                short, Ls, Ll = box_measure.narrow_dir(fb)
                c, H, iou = fb["c"], fb["h"], fb["iou"]
                print(f"lying carton MEASURED: {Ls:.1f} wide x {Ll:.1f} long x {H:.1f} high, centre "
                      f"({c[0]:.1f}, {c[1]:.1f}), short axis {math.degrees(math.atan2(short[1], short[0])):.0f} deg, "
                      f"IoU {iou:.2f} (outline rectangle: ({c0[0]:.1f}, {c0[1]:.1f}), {Ls0:.1f} x {Ll0:.1f} cm, "
                      f"{np.linalg.norm(c - c0):.1f} cm off)")
                if fb["standing"]:
                    print(f"   NOTE: the measured box is taller ({H:.1f}) than wide - it may be STANDING")
                if Ls > SPAN - BOX_SPARE:
                    raise SystemExit(f"NOT picking: this carton is {Ls:.1f} cm across its narrow side - the open "
                                     f"gripper ({SPAN:.1f} cm) cannot go around it")
            else:
                c, short, Ls, H, iou = box_fit(region, c, short, PICNIC_DIMS, r2p_fn())
                Ll = PICNIC_DIMS[2]
                print(f"lying carton: size NOT measurable (overlap {fb['iou']:.2f}) -> Picnic-size box fit centre "
                      f"({c[0]:.1f}, {c[1]:.1f}), "
                      f"{'wide face up' if H < 4.3 else 'on its narrow side'} ({Ls:.1f} wide, {H:.1f} high), "
                      f"short axis {math.degrees(math.atan2(short[1], short[0])):.0f} deg, IoU {iou:.2f} "
                      f"(outline rectangle: ({c0[0]:.1f}, {c0[1]:.1f}), {Ls0:.1f} x {Ll0:.1f} cm, "
                      f"{np.linalg.norm(c - c0):.1f} cm off)")
    else:
        c, short, Ls, Ll, region = find_bag(before, p2r, H, at=a.at, mask=MASK)
    obj_mask = white_mask if a.white else any_mask if TAUGHT else red_mask
    if a.cup_lying:                                      # close ACROSS the cylinder: "short" = perpendicular to its axis
        c, axis = cup_axis(region, p2r, H)
        short = np.array([-axis[1], axis[0]])
        print(f"lying cup: centre ({c[0]:.1f}, {c[1]:.1f}), cylinder axis {math.degrees(math.atan2(axis[1], axis[0])):.0f} deg")
        rim_pt, u_rim, w_rim, w_bot = cup_rim_end(region, p2r, H, c, axis)
        toward = math.degrees(math.acos(max(-1.0, min(1.0, float(u_rim @ (-c / np.linalg.norm(c)))))))
        hole = (w_rim / max(w_bot, 1e-6) >= HOLE["min_ratio"] and toward <= HOLE["max_off"])
        print(f"   rim end ({rim_pt[0]:.1f}, {rim_pt[1]:.1f}): {w_rim:.1f} cm wide vs bottom {w_bot:.1f}; the opening "
              f"looks {toward:.0f} deg off the robot -> "
              + ("HOLE grasp (one finger into the opening, one outside)" if hole else "middle grasp"))
    else:
        hole = False
    # target paper (large region of the target colour)
    hsv = cv2.cvtColor(before, cv2.COLOR_BGR2HSV)
    pm = cv2.morphologyEx(M.paper_mask(hsv, a.target), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(pm)
    j = M.paper_component(st, cen, p2r)              # the paper near the task half disc, not any coloured thing
    if j is None and a.paper_at is None:
        raise SystemExit(f"no {a.target} paper found")
    if a.paper_at is not None:                       # the papers are fixed: use the known place (user 2026-11-30)
        pc = np.asarray(a.paper_at, float)
        print(f"   {a.target} paper: fixed place ({pc[0]:.1f}, {pc[1]:.1f})")
    else:
        ys, xs = np.where(lab == j)
        pc = p2r(np.c_[xs[::40], ys[::40]], 0.0).mean(0)
    dx, dy = pc if np.linalg.norm(pc) <= M.MAX_DROP_R else pc / np.linalg.norm(pc) * M.MAX_DROP_R
    pc_obj = np.array([dx, dy])                      # where the OBJECT centre should land
    longd = np.array([-short[1], short[0]])
    if TAUGHT:       # the object centre hangs TAUGHT["past"] behind the fingertip: put the OBJECT on the paper centre
        ud = np.array([dx, dy]) / math.hypot(dx, dy)
        past_d = TAUGHT["past"]
        if a.picnic:                                 # steepest pitch there decides how far behind the tip it hangs
            pd0 = M.reach_pitch(math.hypot(dx, dy) + 1.0, M.plate_at(dx, dy) + 1.5, 90)
            past_d = picnic_past(pd0 if pd0 is not None else TAUGHT["pitch"])
        rr = min(M.MAX_DROP_R, math.hypot(dx, dy) + past_d)
        dx, dy = ud * rr
        print(f"   drop: fingertip at r {rr:.1f} so the object centre lands at r {rr - past_d:.1f}")
    side, conf = (0, 0.0) if (a.white or TAUGHT or a.back) else hanja_end(before, region, c, longd, p2r, H)
    base = c
    if a.white:
        base, kpx, krad = knot_centre(region, p2r, H)
        cen = fat_middle(region, p2r, H)
        print(f"round knot (largest circle inside, r {krad:.0f} px at {kpx}): ({base[0]:.1f}, {base[1]:.1f}); "
              f"area centroid was ({cen[0]:.1f}, {cen[1]:.1f})")
        try:
            dbg = before.copy()
            cv2.drawContours(dbg, cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL,
                                                   cv2.CHAIN_APPROX_NONE)[0], -1, (0, 255, 255), 3)
            cv2.circle(dbg, kpx, int(krad), (0, 0, 255), 3)
            cv2.drawMarker(dbg, kpx, (0, 0, 255), cv2.MARKER_CROSS, 40, 3)
            x0, y0 = max(0, kpx[0] - 300), max(0, kpx[1] - 300)
            cv2.imwrite(os.path.join(HERE, "cam_ref", "vinyl_knot.jpg"), dbg[y0:kpx[1] + 300, x0:kpx[0] + 300])
        except Exception:
            pass
    elif a.bottle_lying:
        print(f"lying bottle: footprint centre ({base[0]:.1f}, {base[1]:.1f}), {Ls:.1f} x {Ll:.1f} cm, fingers across it")
    elif a.picnic:
        # lying Picnic (4.8 x 3.8 x 11.9): the user wants the MIDDLE, where the big '피크닉' logo is (stable)
        print(f"lying carton: gripping the middle ({base[0]:.1f}, {base[1]:.1f}) across its {Ls:.1f} cm width")
    elif a.back:
        # user 2026-12-10 14:40: back side up -> grip the MIDDLE ("가운데 잡기"). The 2026-11-27 red/beige boundary
        # at the 情 end (back_grip) missed twice at 14:33-14:34 (r ~13.6, near-vertical); the middle held at once.
        print(f"back side: gripping the middle ({base[0]:.1f}, {base[1]:.1f})")
    elif not a.centre and not a.white and not TAUGHT:
        # FRONT: grip AT the 情 glyph (user: "한자 정쪽을 집으면 돼"), on the bag's centre line so the open
        # fingers straddle the bag; fall back to "3 cm in from the whiter end" if the glyph is not visible
        hz = find_hanja(before, region, p2r, H)
        if hz is not None:
            base = c + longd * float((hz - c) @ longd)
            print(f"front side: 情 glyph found -> grip at it ({base[0]:.1f}, {base[1]:.1f})")
        else:
            base = body_centre(region, p2r, H)
            side = 0
            print(f"front side: 情 glyph not visible - gripping the middle of the body ({base[0]:.1f}, {base[1]:.1f})")
    print(f"bag centre ({c[0]:.1f}, {c[1]:.1f}) r {np.linalg.norm(c):.1f}, {Ls:.1f} x {Ll:.1f} cm, short axis "
          f"{math.degrees(math.atan2(short[1], short[0])):.0f} deg; {a.target} paper at ({dx:.1f}, {dy:.1f})")
    print(f"'情' end: {'not found - gripping the middle' if not side else f'side {side:+d} (confidence {conf:.2f})'}"
          f" -> grip point ({base[0]:.1f}, {base[1]:.1f}), {END_IN:.0f} cm in from that end")
    tries = [(0.0, 0.0), (-1.0, -0.3), (1.0, 0.3)]      # (shift toward the bag centre, extra grip height)
    if a.white:
        tries = [(0.0, 0.0), (0.0, 0.4), (0.0, 0.8)]    # same point, a little higher if it fails
    if TAUGHT:
        tries = [(0.0, 0.0), (0.0, 0.3), (0.0, 0.6)]
    to_c = (c - base) / (np.linalg.norm(c - base) + 1e-9)
    # user 2026-11-30: "실패했다고 판단하면 다시 처음부터 진행" - no second try from where the arm is (the object may
    # have been pushed, and the old photo no longer fits): ONE attempt, then back to the rest pose; the collector
    # takes a new photo and starts the whole pick again.
    tries = tries[:1]
    for t, (shift, dz) in enumerate(tries, 1):
        g = base + to_c * shift
        zh = M.Z0 + H + 3
        if TAUGHT:                                           # taught geometry (see PICNIC / CUP_LYING)
            g = c + c / np.linalg.norm(c) * TAUGHT["past"]
        if hole:
            depth = HOLE["depth"]
            g = rim_pt - u_rim * depth                          # midpoint of the fingertips, on the cup axis
            hole_pts, ok_, why_ = hole_slide(g, rim_pt, u_rim)
            if not ok_:
                print(f"   hole grasp: {why_} -> body (middle) grasp instead")
                hole = False
                g = c + c / np.linalg.norm(c) * TAUGHT["past"]
            else:
                p = hole_pts[-1][3]
                roll, th, diff, tilt, cz = 180, 90, 0.0, 90.0, 1.0   # fingers open / close up-down
        if a.picnic:                                         # as steep as reachable (see PICNIC_DEPTH)
            g = c
            for _ in range(3):
                p = M.pitch_for(g[0], g[1], [M.plate_at(g[0], g[1]) + 1.0], near=90)
                g = c + c / np.linalg.norm(c) * picnic_past(p)
            p = M.pitch_for(g[0], g[1], [M.plate_at(g[0], g[1]) + 1.0], near=90)
        elif not hole:
            p = M.pitch_for(g[0], g[1], [M.Z0 + 1.0], near=TAUGHT["pitch"] if TAUGHT else 90)
        if not hole:
            # close across the short side (not onto the tails), the inner finger clear of the robot's base plate
            g0 = g
            g, th, diff, tilt, cz, shift = clear_of_base(g, short, p)
            if shift > 0:
                print(f"   near the robot: inner fingertip would come down {math.hypot(*g0) - SPAN / 2:.1f}-"
                      f"{math.hypot(*g0):.1f} cm from the base (< {BASE_CLEAR}) -> grip point {shift:.1f} cm further "
                      f"out ({g[0]:.1f}, {g[1]:.1f}), closing line {diff:.0f} deg off the short side")
                p = M.pitch_for(g[0], g[1], [M.Z0 + 1.0], near=p)
            roll = 90 + th
        # width the fingers will close on (cm): sets how far the fingertips come out while closing (M.closed_lift)
        wobj = (Ls if a.picnic else 3.5 if a.bottle_lying else 4.2 if a.cup_lying else 2.0 if a.white else 1.0)
        if TAUGHT:
            # same LOWER-finger depth as the demo, whatever the wrist turn: level fingers can go lower than
            # tilted ones. Aim 0.6 deeper still and stop where the finger touches the plate.
            # 2026-11-30: no longer 0.6 cm DEEPER than the demo - pressing the fingertip into the plate until the
            # contact detection (10 deg of joint lag) trips made the arm servos grind
            # 2026-12-07 with the plate map: the demos had the LOWER finger right at the real plate -> lower finger
            # 0.3 cm above the measured plate here (no pressing into it)
            # 2026-12-07 closed-gripper touches: closing on the object brings the fingertips ~2 cm further out
            # (lower) -> also keep the CLOSED lower finger 0.3 above the plate (it then scoops down to there)
            sq = (max(PICNIC_SQUEEZE, 11.0) if a.picnic else BOTTLE_SQUEEZE if a.bottle_lying else SQUEEZE)
            grip = max(SPAN / 2 * cz + 0.3, M.closed_lift(wobj, p, sq) + wobj / 2 * cz + 0.3) + dz
        elif False:
            # lying carton is only 3.8 high (4.8 wide face up): go DEEP - fingertips ~0.6 above the plate so
            # ~3 cm of the carton is between the fingers (1.7 = 0.45 H was "too shallow", user 2026-11-27)
            # user 2026-11-27: "피크닉은 항상 너가 잡으려고 생각하는 것보다 조금 더 깊게" -> the LOWER finger goes
            # right down to the plate (0.2 below = a light touch; contact stops the arm), level fingers 0.3 above
            grip = max(0.3, SPAN / 2 * cz - 0.2) + dz
        elif a.white:
            # user 2026-12-07: "너무 얕게 잡아서 좀 더 내려서" -> lower finger 0.4 cm above the MEASURED plate
            grip = max(SPAN / 2 * cz + 0.4, M.closed_lift(wobj, p) + wobj / 2 * cz + 0.4) + dz
        else:
            # snack bag: user 2026-12-07 "충분히 깊게 못 잡음" -> like the vinyl: lower finger 0.4 cm above the
            # MEASURED plate (open AND closed - the closing fingers come down ~3 cm on a thin bag)
            grip = max(SPAN / 2 * cz + 0.4, M.closed_lift(wobj, p) + wobj / 2 * cz + 0.4) + dz
        if hole:
            grip = HOLE["top"] + dz
        if not TAUGHT and not hole:
            # 2026-12-12 (user: "집게 중앙이 몸통 중앙으로", the same rule everywhere): the slanted fingers hold the
            # bag between the fingertip height and its top, and that part of the finger lies (height / tan pitch)
            # back toward the robot from the tip. So the tip goes that far OUT from the body centre - more where the
            # pitch is flat (far out), ~0 straight down (near the base). Was: tip on the centre at every pitch.
            hm = (grip + H) / 2                              # middle of the part of the bag between the fingers
            out = max(0.0, hm - grip) / math.tan(math.radians(max(p, 1.0)))
            g = g + g / np.linalg.norm(g) * out
            p = M.pitch_for(g[0], g[1], [M.Z0 + 1.0], near=p)
            print(f"   finger middle on the body centre: fingertip {out:.1f} cm further out (pitch {p}, bag {H:.1f} cm "
                  f"high, grip {grip:.1f})")
        PL = M.plate_at(g[0], g[1])                          # the real plate there (plate_map.json)
        zg = PL + grip
        p = M.pitch_for(g[0], g[1], [zg], near=p)
        # hover: straight above; close to the base the arm cannot get above the object (r 11: fingertip at most
        # 2.6 cm above the plate) -> further OUT on the radial line, then down at a slant (user 2026-11-30)
        hx, hy, zh, ph = M.hover_for(g[0], g[1], zh, p, zh_min=M.Z0 + H + 1.5)
        print(f"attempt {t}: at ({g[0]:.1f}, {g[1]:.1f}), pitch {p} (hover {ph} at r {math.hypot(hx, hy):.1f}), "
              f"servo5 {roll} (closing line {diff:.0f} deg "
              f"off the short side, tilted {tilt:.0f} deg), grip centre {grip:.1f} cm above the plate")
        if a.dry and not hole:
            path = M.descent_path(g[0], g[1], hx, hy, zh, ph, zg, p, 0.5, 0.8)
            print("   descent (r, height above the plate, pitch): "
                  + "  ".join(f"({math.hypot(q[0], q[1]):.1f}, {q[2] - M.Z0:.1f}, {q[3]:.0f})" for q in path))
            carry_plan(g, path[-1][2], path[-1][3], dx, dy, M.plate_at(dx, dy) + (grip + 0.3 if TAUGHT else 1.5), show=True)
            return
        if hole:
            # level, straight toward the cup from in front of the opening (see hole_slide)
            fg = g / np.linalg.norm(g)
            pts = hole_pts
            st = np.array(pts[0][:3])
            off = g - c                                      # cup centre -> fingertip, kept in the gripper frame
            o_r, o_t = float(off @ fg), float(off @ np.array([-fg[1], fg[0]]))
            ud = pc_obj / np.linalg.norm(pc_obj)
            dd = pc_obj + ud * o_r + np.array([-ud[1], ud[0]]) * o_t
            if np.linalg.norm(dd) > M.MAX_DROP_R:
                dd = dd / np.linalg.norm(dd) * M.MAX_DROP_R
            dx, dy = dd
            print(f"   hole grasp (fingers up-down): midpoint ({g[0]:.1f}, {g[1]:.1f}) on the top wall {grip:.1f} cm "
                  f"up, {depth:.1f} cm in from the rim; {why_}; pitch {pts[0][3]:.0f} -> {p:.0f} during the "
                  f"level slide, wrist {roll}; slide toward the cup from "
                  f"({st[0]:.1f}, {st[1]:.1f}, {st[2] - PL:.1f} up); drop tip at ({dx:.1f}, {dy:.1f})")
            if a.dry:
                carry_plan(g, zg, p, dx, dy, M.plate_at(dx, dy) + grip + 0.3, show=True)
                return
            t0 = time.time()
            M.ROLL = roll
            sx, sy, sz, sp = pts[0]
            M.slow_to(pose_r(sx, sy, sz + 4.0, sp, OPEN, roll), per_deg=14, minms=900)   # above, in front
            M.send(pose_r(sx, sy, sz, sp, OPEN, roll), 500, extra=0.1)                  # down in front of it
            n_ = M.glide([pose_r(x_, y_, z_, q_, OPEN, roll) for x_, y_, z_, q_ in pts[1:]], 200 * (len(pts) - 1))
            x_, y_, z, pz = pts[max(0, n_)] if n_ < len(pts) - 1 else pts[-1]
            g = np.array([x_, y_])
            print(f"   slid in: fingertip {z - PL:.1f} cm above the plate"
                  + ("" if n_ >= len(pts) - 1 else f" (stopped early on contact, step {n_})"))
            CLOSE = M.gentle_close(lambda gv: pose_r(g[0], g[1], z, pz, gv, roll), OPEN, 170, SQUEEZE)
            print(f"   closed on the cup's top wall: gripper {CLOSE:.1f}")
        if not hole:
            t0 = time.time()
            M.slow_to(pose_r(hx, hy, zh, ph, OPEN, roll), per_deg=14, minms=900)
        if not hole:                                         # down until the lower finger touches the plate (all)
            M.ROLL = roll
            z, pz = M.descend(g[0], g[1], zh, ph, zg, p, OPEN, blend=0.5, step=0.6, ms_per_step=200, frm=(hx, hy))
            g = np.array(M.DESC_XY)
            if z > zg + 0.05:                                # stopped early on something: clear it, ease off 0.3
                M.rq("/stop")
                M.send(pose_r(g[0], g[1], z + 0.3, pz, OPEN, roll), 200, extra=0.1)
                z += 0.3
            print(f"   reached fingertip {z - PL:.1f} cm above the measured plate")
        elif False:
            path = M.descent_path(g[0], g[1], hx, hy, zh, ph, zg, p, 0.5, 0.8)       # one smooth descent
            glide([pose_r(q[0], q[1], q[2], q[3], OPEN, roll) for q in path], 220 * len(path))
            z, pz = path[-1][2], path[-1][3]
        if hole:
            pass                                             # closed above (hole grasp)
        elif a.picnic:
            # 2026-11-27 the user asked for a FULL close on the Picnic; 2026-11-30: "모터 갈리는 소리가 엄청 나서
            # 좀 살살 잡도록" - commanding 172 against a carton that stops the fingers at ~70-100 stalls the servo
            # for the whole carry. Now: stop when held, then PICNIC_SQUEEZE degrees more (firm, not stalled).
            CLOSE = M.gentle_close(lambda gv: pose_r(g[0], g[1], z, pz, gv, roll), OPEN, 172, PICNIC_SQUEEZE,
                                   hold=M.CARTON_HOLD)          # firmer for cartons (22:16 nearly slipped out)
            # 2026-12-12 (user: "그냥 그걸 없애는 건"): no judging by the closing angle any more (21:38 a good hold was
            # dropped by it). Whether the carton is really held is checked after the straight lift (lift check:
            # free fingers follow the probe squeeze) and by the plate photo after the set-down.
            # (2026-12-07: +4 deg more hold for the carry was tried and removed - with the lift probe on top the
            # gripper got commanded ~20 deg into the carton and clicked again ("모터 문제 다시 발생"); the slipping
            # was the too-shallow grip, fixed with CLOSE_EXT_SCALE)
        else:
            # lying bottle: +2 deg past contact let it slip out when lifted (2026-12-07: "held at 126", bottle
            # stayed on the plate) -> a firmer hold for the rigid bottle
            CLOSE = M.gentle_close(lambda gv: pose_r(g[0], g[1], z, pz, gv, roll), OPEN, 172,
                                   BOTTLE_SQUEEZE if a.bottle_lying else SQUEEZE)
            # 2026-12-12: only where a finger can reach the robot's base plate (inner fingertip within BASE_CLEAR + 1
            # of the base axis). Far out a thick bundle squeezed to 113-116 was a real grip (21:03, rejected twice).
            near_base = math.hypot(g[0], g[1]) - SPAN / 2 < BASE_CLEAR + 1.0
            if a.white and near_base and CLOSE < VINYL_MIN_CLOSE:
                # the fingers stopped far too early for a soft bundle -> caught on something hard (the base plate)
                M.send(pose_r(g[0], g[1], z, pz, OPEN, roll), 300, extra=0.1)
                qz = M.reach_pitch(math.hypot(g[0], g[1]), z + 3.0, pz)          # up (flatter if it must be)
                if qz is not None:                    # 21:04: z + 3 at the same pitch was out of reach -> crash
                    M.send(pose_r(g[0], g[1], z + 3.0, qz, OPEN, roll), 400, extra=0.05)
                M.arm_up()
                raise SystemExit(f"fingers stopped at {CLOSE - 5:.0f} deg - too early for a vinyl bundle "
                                 f"(command {CLOSE:.0f} < {VINYL_MIN_CLOSE:.0f}): caught on something hard, not carried - start again from "
                                 f"a new photo")
        # CARRY HIGH (user 2026-11-30: at 9 cm the held object hit the others): up as high as the arm reaches
        # with the gripper flattened (15-19 cm above the plate), turn the base there, come down over the paper
        zt = M.plate_at(dx, dy) + (grip + 0.3 if TAUGHT else 1.5)   # set-down height on the real plate
        if a.picnic:
            # gripped steep, set down flatter (r 26: 56 at most) -> the carton hangs tilted by the difference; its
            # lower end would touch the paper first and be pushed -> release that much higher
            pd = M.pitch_for(dx, dy, [zt], near=pz)
            u_ = g / np.linalg.norm(g)
            ext = abs(Ll / 2 * float(longd @ u_)) + abs(Ls / 2 * float(short @ u_))
            lift_extra = ext * math.sin(math.radians(max(0.0, pz - pd)))
            if lift_extra > 0.2:
                print(f"   set-down pitch {pd} vs grasp {pz}: carton tilted {pz - pd:.0f} deg -> released "
                      f"{lift_extra:.1f} cm higher")
                zt += lift_extra
        up, a0, a1, down = carry_plan(g, z, pz, dx, dy, zt)
        time.sleep(0.05)                                 # the Pi already confirmed the hold; straight up first
        nst = sum(1 for rr, zz, q in up if abs(rr - math.hypot(g[0], g[1])) < 0.05)   # the straight-up part
        if (a.picnic or a.bottle_lying) and nst:
            # rigid objects: lift straight up a few cm, then check that something is really between the fingers
            # (soft bags give way to the probe -> not for them)
            glide([pose_r(rr * math.cos(a0), rr * math.sin(a0), zz, q, CLOSE, roll) for rr, zz, q in up[:nst]],
                  220 * nst)
            r_, z_, q_ = up[nst - 1]
            mv = probe_empty(lambda gv: pose_r(r_ * math.cos(a0), r_ * math.sin(a0), z_, q_, gv, roll), CLOSE)
            if mv > 4.5:                                  # free fingers follow the +6 almost fully
                M.arm_up()
                raise SystemExit(f"nothing in the gripper after lifting (fingers closed {mv:.0f} deg more freely) "
                                 f"- back at rest, start again from a new photo")
            print(f"   lift check: fingers moved {mv:.1f} deg when squeezed -> holding it")
            up = up[nst:]
        if up:
            glide([pose_r(rr * math.cos(a0), rr * math.sin(a0), zz, q, CLOSE, roll) for rr, zz, q in up],
                  220 * len(up))
        rc, zc, pp = up[-1] if up else (r_, z_, q_)
        M.send(pose_r(rc * math.cos(a1), rc * math.sin(a1), zc, pp, CLOSE, roll),
               max(700, 16 * abs(math.degrees(a1 - a0))), extra=0.1, tries=4)
        print(f"   carried at fingertip {zc - M.Z0:.1f} cm above the plate (pitch {pz} -> {pp}, r {rc:.1f})")
        # Was it lifted? 2026-12-07: a lying bottle was HELD (fingers stopped at 120) and carried, but the photo
        # said "39% still lying" - the arm, now pointing at the paper, covered the spot where the bottle had been -
        # and the gripper was opened 19 cm up ("잡고 그냥 물건을 아래로 내려버리는데"). So:
        #  - fingers stopped by something rigid -> it is in the gripper, carry on (the collector checks the plate
        #    again afterwards and throws the episode away if the object is still there);
        #  - the arm is over / beside the old spot -> the photo cannot tell, carry on;
        #  - else (soft thing, spot in clear view) -> the photo decides, as before.
        held = CLOSE < 172 - 5
        beside = abs(math.degrees(a1 - a0)) < 30
        if held or beside:
            print("   lifted - carrying it (" + ("the fingers stopped on it" if held else "its old spot is behind the arm now") + ")")
            break
        # 2026-12-14: an unknown ORANGE wrapper was missed (fingers closed on nothing) and pushed aside, yet this
        # said "0% still lying": the red mask hardly saw the orange bag even BEFORE the pick. The share is now
        # measured against what the same mask saw in the "before" photo. If the colour mask sees too little of the
        # bag, a mask of the bag's OWN hues is used (hues common in its outline but rare on the plate around it).
        # (12:06 the first fix used "anything bright or colourful": the plate itself is bluish and half of it is
        # lit brightly now -> "67% still lying" with the bag in the gripper -> it was let go in the air.)
        mfn = obj_mask
        ref = (mfn(before) > 0) & region
        if ref.sum() < 0.3 * region.sum():
            own = own_colour_mask(before, region)
            if own is not None:
                mfn = own
                ref = (mfn(before) > 0) & region
        now = mfn(photo()) > 0
        still = (now & region).sum() / max(1, ref.sum())
        print(f"   {100 * still:.0f}% of the bag still lying on the plate ({time.time() - t0:.1f} s so far)")
        if still < 0.35:
            if not held:          # no contact: was it pushed aside instead of lifted?
                rpx = int(max(40, 0.5 * math.sqrt(region.sum())))          # ~ half the bag's size around it
                near = cv2.dilate(region.astype(np.uint8), np.ones((2 * rpx + 1, 2 * rpx + 1), np.uint8)) > 0
                bef = (mfn(before) > 0) & near & ~region          # other things already there before
                moved = (now & near & ~region & ~bef).sum() / max(1, ref.sum())
                if moved >= 0.5:
                    print(f"   fingers felt nothing and {100 * moved:.0f}% of the bag now lies right beside its old "
                          f"spot -> it was pushed, not lifted")
                    M.send(pose_r(rc * math.cos(a1), rc * math.sin(a1), zc, pp, OPEN, roll), 900, extra=0.1)
                    continue
            print("   lifted - carrying it")
            break
        M.send(pose_r(rc * math.cos(a1), rc * math.sin(a1), zc, pp, OPEN, roll), 900, extra=0.1)
    else:
        M.arm_up()
        raise SystemExit("could not lift it - back at rest, start again from a new photo")
    glide([pose_r(rr * math.cos(a1), rr * math.sin(a1), zz, q, CLOSE, roll) for rr, zz, q in down], 200 * len(down))
    pp = down[-1][2]
    # open FULLY (user 2026-12-07: opening only 40 deg left the lying Picnic stuck in the fingers -> carried off the
    # paper / swung into the others), short pause so it is free before the straight rise
    rel = OPEN
    M.send(pose_r(dx, dy, zt, pp, rel, roll), 500, extra=0.2)
    print(f"set down on the paper and released ({time.time() - t0:.1f} s from start of the pick)")
    M.rise_after_release(dx, dy, zt, pp, lambda x_, y_, z_, q_: pose_r(x_, y_, z_, q_, rel, roll))
    M.arm_up()
    print("arm folded and turned aside")


if __name__ == "__main__":
    M.run_safely(main)
