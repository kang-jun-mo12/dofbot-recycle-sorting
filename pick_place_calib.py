#!/usr/bin/env python3
"""Pick one object on the plate and put it on a colour paper, using ONLY the external-camera
calibration (no visual correction while moving).

  1. arm up slowly (out of the camera view)
  2. camera_pose_check.py -> fresh extcam_extrinsics.json (robot coordinates)
  3. find the object (bright blob on the black plate, markers ignored) and the target paper (colour)
  4. pixel -> robot (x, y); plate surface = arm-model z Z0
  5. hover, straight descent, close, lift, carry with the base turning in steps, lower, open, arm up

Usage: python pick_place_calib.py [--target blue|green|red] [--height 4.0] [--dry]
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

import armctl
import camera_pose_check as C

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

from pihost import PI
API = f"http://{PI}:8091/api"
Z0 = 2.4                       # plate surface in arm-model z (from the touch calibration)
HSV = {"blue": ((100, 120, 60), (135, 255, 255)), "green": ((60, 80, 60), (95, 255, 255)),
       "red": ((0, 120, 70), (10, 255, 255))}
MAX_DROP_R = 28.0


def paper_mask(hsv, colour):
    """pixels of a colour paper; the red paper is a magenta-red (H ~173), so red = 0..10 OR 165..180"""
    lo, hi = HSV[colour]
    m = cv2.inRange(hsv, lo, hi)
    if colour == "red":
        m |= cv2.inRange(hsv, (165, 120, 70), (180, 255, 255))
    return m


def get():
    return json.load(urllib.request.urlopen(API + "/servos", timeout=5))


def rq(path, body=None):
    r = urllib.request.Request(API + path, data=json.dumps(body or {}).encode(),
                               headers={"Content-Type": "application/json"}, method="POST")
    return json.load(urllib.request.urlopen(r, timeout=5))


PLATE_MAP = os.path.join(HERE, "plate_map.json")
_PLATE = None


def plate_at(x, y):
    """REAL plate height (arm-model z) under the fingertip at (x, y), from plate_map.json (plate_map.py, user
    2026-12-07: the arm pressed into the plate / gripped too high because its model height is wrong by a
    different amount at every reach). Inverse-distance mean of the 4 nearest measured points; Z0 without a map."""
    global _PLATE
    if _PLATE is None:
        try:
            _PLATE = [p for p in json.load(open(PLATE_MAP))["points"] if p.get("z_plate") is not None]
        except (OSError, ValueError, KeyError):
            _PLATE = []
    if len(_PLATE) < 3:
        return Z0
    d = sorted((math.hypot(x - p["x"], y - p["y"]), p["z_plate"]) for p in _PLATE)[:4]
    if d[0][0] < 0.3:
        return d[0][1]
    w = [1.0 / (dd * dd) for dd, _ in d]
    return sum(wi * z for wi, (_, z) in zip(w, d)) / sum(w)


# The fingertips come further out along the gripper axis the more the gripper is closed (4-bar fingers). user
# 2026-12-07: "열린 상태로 바닥을 재서 ... 닫았을 때 땅에 닿아 버리잖아". Hand touches on the plate at the same spot
# with the gripper at 176 / 99.5 / 9 (hand_poses plate_closed_20261207 #4, #6, #7) and at 176 in three more places
# (#1-#3), against plate_map.json (touched with the gripper at 28): cm the lowest fingertip point lies BEYOND the
# open-28 fingertip along the gripper axis. (The arm drops further when the fingers open with the torque off only
# because the fingertips retract - the joint readings are the real angles, sag does not change them.)
TIP_EXT = ((5.0, -1.3), (9.0, -1.05), (28.0, 0.0), (99.5, 1.73), (176.0, 3.6))


def tip_ext(grip):
    return float(np.interp(grip, [g for g, _ in TIP_EXT], [e for _, e in TIP_EXT]))


def hold_angle(width):
    """gripper reading where the fingers stop on an object `width` cm across (logs 2026-12-07: Picnic 4.8 -> 96-101,
    Yakult 3.5 -> 119, paper ball ~4 -> 105-125), +10 deg in case it is thinner / softer than thought"""
    return min(176.0, max(30.0, 180.0 - 17.0 * width) + 10.0)


def closed_lift(width, pitch, squeeze=10.0):
    """how much LOWER (cm) the fingertips are once closed on an object `width` across (+ the squeeze after contact)
    than with the gripper at 28 (where plate_map.json was touched) -> command the fingertip that much higher so the
    closed fingers end above the plate instead of pushing into it while they close. 2026-12-07 first test: the
    vertical Picnic grip stopped at 110-111 (+10 squeeze) with the tips planned only 0.2 above the plate -> the
    squeeze pushed them onto it ("꽉 닫을 때 뚝 소리") -> the squeeze is counted too.
    CLOSE_EXT_SCALE: the hand touches over-state it. Then with the full value the Picnic was gripped on its upper
    part and slipped out ("그립 위치가 계속 박스 위로 가", "들고 옮길 때 힘이 풀려서"). Closing the empty gripper 2.0 cm
    above the mapped plate (pitch 73) touched the plate only lightly (arm pushed up 0.4 cm) -> ~2.4 cm at 176
    instead of 3.6, and less at the hold angles -> about half of the hand-touch numbers."""
    return CLOSE_EXT_SCALE * max(0.0, tip_ext(hold_angle(width) + squeeze)) * math.sin(math.radians(max(0.0, pitch)))


CLOSE_EXT_SCALE = 0.5


def tryik(r, z, p):
    try:
        return armctl.ik(r, z, p)
    except ValueError:
        return None


def pitch_for(x, y, zs, near=90):
    """reachable pitch for all heights zs, closest to `near` (steep first)"""
    r = math.hypot(x, y)
    for dp in range(0, 121):
        for p in (near - dp, near + dp):
            if -30 <= p <= 90 and all(tryik(r, z, p) is not None for z in zs):
                return p
    raise SystemExit(f"no reachable pitch at x={x:.1f} y={y:.1f} z={zs}")


ROLL = 90      # wrist roll used by pose(); 180 = fingers open/close in the arm's vertical plane (rim grasp)


# 2026-12-10: the open fingers came down ~1.5 cm to the robot's LEFT of the target at BOTH the blue paper
# (bearing +54) and the green paper (bearing -57), r ~26 (user's photos) -> the base sits ~3.3 deg too far left
# everywhere (servo read-back agrees with the command, so it is the mechanical zero). Every base command is shifted.
BASE_OFFSET_DEG = -3.3


# user 2026-12-10 16:45 "위치로 통합해": the per-object left shifts (vinyl 1.5 cm at -20..+29 deg, cartons 1.0 cm at
# -26..+20 deg, but 0 at +61 deg) are one POSITION-dependent base error -> one extra base turn (counter-clockwise =
# robot's left) by bearing: BASE_EXTRA_DEG between -40 and +25 deg, falling to 0 at -60 / +60 (the papers at +-55
# were already right with BASE_OFFSET_DEG alone). 3 deg = ~1 cm at r 20.
BASE_EXTRA_DEG = 3.0


def base_extra(x, y):
    b = math.degrees(math.atan2(y, x))
    w = 1.0 if -40.0 <= b <= 25.0 else max(0.0, (60.0 - b) / 35.0) if b > 25.0 else max(0.0, (b + 60.0) / 20.0)
    return BASE_EXTRA_DEG * w


def pose(x, y, z, p, grip):
    return ([90 + math.degrees(math.atan2(y, x)) + BASE_OFFSET_DEG + base_extra(x, y)]
            + armctl.ik(math.hypot(x, y), z, p) + [ROLL, grip])


def send(s, ms, extra=0.3, tries=2):
    for _ in range(tries):
        r = rq("/servos", {"servos": [round(v, 2) for v in s], "ms": int(ms)})
        if r["ok"]:
            time.sleep(ms / 1000 + extra)
            g = get()
            if not g["blocked"]:
                return g
            print("   contact reported on servo", g["blocked"]["servo"], "-> clear and retry")
        else:
            print("   refused:", r["error"], "-> clear and retry")
        rq("/stop")
        time.sleep(0.5)
    raise SystemExit(f"move failed {tries} times - stopped")


def glide(points, total_ms, stop_on_refuse=True):
    """smooth multi-point move: each segment is sent just before the previous one ends (no full stop
    between points). Returns the number of points reached (stops at a refusal / contact)."""
    if not points:
        return 0
    seg = total_ms / len(points)
    for k, s in enumerate(points):
        r = rq("/servos", {"servos": [round(v, 2) for v in s], "ms": int(seg)})
        if not r["ok"]:
            rq("/stop")
            if not stop_on_refuse:
                raise SystemExit(f"move refused: {r['error']}")
            print("   stopped:", r["error"])
            return k
        time.sleep(seg / 1000 * (0.85 if k < len(points) - 1 else 1.0))
    time.sleep(0.08)
    g = get()
    if g["blocked"]:
        rq("/stop")
        print("   contact reported - cleared")
    return len(points)


# ---- reach near the base + high carry (user 2026-11-30: "가까운 곳도 잡을 수 있게", "잡은 뒤 더 높게 들어서 옮겨") ----
# The wrist bends at most 90 deg and the gripper is 18.4 cm long, so near the base the fingertip cannot get above
# an object (all joint configurations scanned 2026-11-30, fingertip height above the plate): r < 10 cm: nothing,
# r 10: 1.1 cm, r 11: 2.6, r 12: 4.6, r 13: 7.6. Such objects are approached from further OUT, coming down along
# the highest reachable heights (hover_for + descent_path). Carrying: flattening the gripper pitch lifts the
# fingertip to 15 cm (pitch 30) / 19.6 cm (pitch 15) above the plate at r 14-24 with every joint below 27 cm.
CARRY_TOP = 27.0       # no arm joint above this model z while carrying (the external camera is at ~39.7)
CARRY_PMIN = 15.0      # flattest gripper pitch used for carrying
CARRY_CLEAR = 13.0     # wanted height of the held object's bottom above the plate (standing carton = 11.9 cm)
DESC_XY = None         # (x, y) where the last descend() really ended (an early contact stops further out)


def _joint_top(s):
    p1 = math.radians(90 - s[0])
    p2 = p1 + math.radians(90 - s[1])
    ez = armctl.H + armctl.L1 * math.cos(p1)
    return max(ez, ez + armctl.L2 * math.cos(p2))


def reach_pitch(r, z, near, pmin=-30.0, pmax=90.0, cap=None):
    """reachable gripper pitch at (r, z) closest to `near` within [pmin, pmax] (joints below cap); None if none"""
    for dp in range(0, 121):
        for p in (near - dp, near + dp):
            if pmin <= p <= pmax:
                s = tryik(r, z, p)
                if s is not None and (cap is None or _joint_top(s) <= cap):
                    return p
    return None


def zmax_at(r, pmin, cap=CARRY_TOP):
    """highest fingertip model z reachable at radius r with pitch >= pmin and the joints below cap"""
    z = 30.0
    while z > Z0:
        if reach_pitch(r, z, pmin, pmin=pmin, cap=cap) is not None:
            return z
        z -= 0.25
    raise SystemExit(f"no carry height reachable at r={r:.1f}")


def hover_for(x, y, zh, near, zh_min=None):
    """(hx, hy, zh, pitch): where to hover before coming down onto (x, y). Straight above when the arm reaches
    there (at zh, else down to zh_min); close to the base it does not, then further OUT on the same radial line"""
    r = math.hypot(x, y)
    u = np.array([x, y]) / r
    z = zh
    while z >= (zh if zh_min is None else zh_min) - 1e-6:
        q = reach_pitch(r, z, near)
        if q is not None:
            return x, y, z, q
        z -= 0.5
    for dr in np.arange(0.5, 10.01, 0.5):
        q = reach_pitch(r + dr, zh, near)
        if q is not None:
            print(f"   close to the base (r {r:.1f}): hovering {dr:.1f} cm further out, coming down at a slant")
            return float(u[0] * (r + dr)), float(u[1] * (r + dr)), zh, q
    raise SystemExit(f"no reachable pitch at x={x:.1f} y={y:.1f} z={[zh]} (hover)")


def descent_path(x, y, hx, hy, zh, ph, zg, pg, blend=0.4, step=0.8):
    """[(x, y, z, pitch)] from the hover point down to the grasp point (x, y, zg). When the hover point is further
    out, every step takes the smallest reachable radius (never inside the target): the tip stays above the object
    as long as the arm allows and reaches the grasp point from the far side."""
    rg, rh = math.hypot(x, y), math.hypot(hx, hy)
    u = np.array([x, y]) / rg
    out, z, pp, rprev = [], zh, ph, rh
    while z > zg + 1e-6:
        z = max(zg, z - step)
        want = pp + (pg - pp) * blend
        rr, q = rg, None
        while rr <= max(rg, rprev) + 1e-6:
            q = reach_pitch(rr, z, want)
            if q is not None:
                break
            rr += 0.25
        if q is None:
            raise SystemExit(f"no reachable pitch at x={x:.1f} y={y:.1f} z={[round(z, 2)]}")
        out.append((float(u[0] * rr), float(u[1] * rr), z, q))
        pp, rprev = q, rr
    if out and math.hypot(out[-1][0], out[-1][1]) > rg + 0.3:
        raise SystemExit(f"grasp point not reachable: r {rg:.1f} is too close to the base at this height")
    return out


def descend(x, y, zh, ph, zg, pg, grip, blend=0.4, step=0.8, ms_per_step=170, frm=None):
    """one smooth descent from the hover point (frm, default straight above; zh, pitch ph) to (x, y, zg, pitch pg);
    stops early on contact. Returns the (z, pitch) reached; DESC_XY = the (x, y) reached."""
    global DESC_XY
    hx, hy = (x, y) if frm is None else frm
    path = descent_path(x, y, hx, hy, zh, ph, zg, pg, blend, step)
    n = glide([pose(px, py, zz, q, grip) for px, py, zz, q in path], ms_per_step * len(path))
    if n < len(path):
        print("   contact at model z", round(path[max(0, n - 1)][2], 2))
    DESC_XY = (path[n - 1][0], path[n - 1][1]) if n else (hx, hy)
    return (path[n - 1][2], path[n - 1][3]) if n else (zh, ph)


def rise_after_release(x, y, z, p, pose_fn, top=17.0):
    """user 2026-12-07: placing knocked other objects over - after opening the gripper the arm went up only 3-6 cm
    and then FOLDED, its fingers sweeping low toward the base. Now: straight up at the paper (same pitch) to about
    `top` cm above the plate first; go_rest() then folds from up there."""
    r, ang = math.hypot(x, y), math.atan2(y, x)
    try:
        prof = carry_profile(r, z, p, r, min(Z0 + top, zmax_at(r, CARRY_PMIN)), CARRY_PMIN, n=4, straight=top)
    except SystemExit:
        return
    glide([pose_fn(rr * math.cos(ang), rr * math.sin(ang), zz, q) for rr, zz, q in prof], 160 * len(prof))


DOWN_STRAIGHT = 10.0   # user 2026-12-07: come down onto the paper straight (same pitch) for the last ~10 cm


def carry_profile(r0, z0, p0, rc, z_want, pmin, n=6, straight=0.0):
    """[(r, z, pitch)] in the arm's vertical plane from the grasp / set-down point (r0, z0, pitch p0) up to the
    carry point (rc, as high as reachable up to z_want). Height first: the radius only moves toward rc as fast as
    the eased schedule says, or sooner where the arm cannot rise at the current radius (near the base). The pitch
    flattens only as much as the height needs, never below pmin; no joint above CARRY_TOP."""
    out, p, zprev, rprev = [], p0, z0, r0
    # user 2026-11-30 ("집고 난 다음에 위로 들어서 옮기게"): FIRST straight up at the grasp point with the grasp
    # pitch (+-3 deg) for `straight` cm - tilting the gripper while it was still at the object pried the Yoplait
    # cup off the fingers. Only then the eased part (higher, flatter, toward the carry radius).
    dz = 1.5
    while straight > 0 and dz <= straight + 1e-6 and z0 + dz <= z_want + 1e-6:
        q = reach_pitch(r0, z0 + dz, p0, pmin=p0 - 3, pmax=p0 + 3, cap=CARRY_TOP)
        if q is None:
            break                                        # near the base the arm cannot rise in place
        out.append((r0, z0 + dz, q))
        p, zprev = q, z0 + dz
        dz += 1.5
    zs = zprev
    sgn = 1.0 if rc >= r0 else -1.0
    for k in range(1, n + 1):
        t = k / n
        zt = max(zprev, zs + (z_want - zs) * min(1.0, 1.7 * t))
        r_sched = r0 + (rc - r0) * t * t
        if sgn * (r_sched - rprev) < 0:
            r_sched = rprev                              # never back away from rc
        radii = [r_sched + sgn * 0.5 * j for j in range(int(abs(rc - r_sched) / 0.5) + 1)] + [rc, rprev]
        best, z = None, zt
        while z >= zprev - 1e-6 and best is None:
            for rr in radii:
                q = reach_pitch(rr, z, p, pmin=min(pmin, p), cap=CARRY_TOP)
                if q is not None:
                    best = (rr, z, q)
                    break
            z -= 0.5
        if best is None:
            raise SystemExit(f"no reachable carry path from r={r0:.1f} z={z0:.1f} (at step {k})")
        out.append(best)
        p, zprev, rprev = best[2], best[1], best[0]
    return out


REST = [90, 150, 0, 1, 89, 30]   # folded power-on pose = the start / end pose of every run (user, 2026-11-26)
# NEVER stand the arm upright: the tip reaches ~47 cm and hits the external camera beside the robot
# (camera ~37 cm above the plate). Unfolding / folding is done in the arm's vertical plane at the
# target bearing, which keeps every joint below ~27 cm; the base only turns while folded or low.


TEMPO = 0.5    # duration scale for fold / unfold / turn / approach (user 2026-11-26: always quick and smooth)


def at_rest(cur):
    return abs(cur[1] - REST[1]) < 8 and abs(cur[2] - REST[2]) < 8 and abs(cur[3] - REST[3]) < 10


# user 2026-12-07 ("시간 중요"): the folded base turned at ~57 deg/s (35 ms/deg x TEMPO 0.5) -> ~90 deg/s
# tried faster: the base servo itself tops out at ~60 deg/s (measured 53 deg/s at 35 ms/deg, 60 at 22, 62 at 16).
# A faster command only finishes early while the base is still turning, so the next move (unfolding) would overlap
# the turn -> keep the command at the servo's real speed.
BASE_MS_PER_DEG = 35   # 32 + shorter waits gave false 'contact on servo 1/2' near the base (2026-12-07 16:11)


def slow_to(s, per_deg=30, minms=1500):
    cur = get()["servos"]
    if at_rest(cur) and not at_rest(s):              # turn the base while still folded, then unfold
        if abs(s[0] - cur[0]) > 2:
            send([s[0]] + list(cur[1:]), TEMPO * max(1500, BASE_MS_PER_DEG * abs(s[0] - cur[0])), extra=0.1)
            cur = get()["servos"]
        return send(s, TEMPO * max(3000, 40 * max(abs(a - b) for a, b in zip(s[1:4], cur[1:4]))), extra=0.15)
    jump = max(abs(a - b) for a, b in zip(s[:4], cur[:4]))
    return send(s, TEMPO * max(minms, jump * per_deg), extra=0.15)


def lift_clear():
    """near the plate: raise the tip straight up a few cm first (does not drag over objects)"""
    cur = get()["servos"]
    f = armctl.fk(*cur[1:4])
    r, z = f["tip"]
    if r > 8 and z < 12:
        for dz in (2, 4, 6):
            j = None
            for dp in range(0, 90):
                j = next((tryik(r, z + dz, p) for p in (f["pitch"] - dp, f["pitch"] + dp)
                          if tryik(r, z + dz, p) is not None), None)
                if j is not None:
                    break
            if j is None:
                break
            send([cur[0]] + j + [cur[4], cur[5]], TEMPO * 700, extra=0.05)


def go_rest():
    """from anywhere: lift clear, fold at the current bearing (no upright pose), then turn the folded arm
    aside to PHOTO_BASE (left) - the pose the user wants the arm left in, camera view clear"""
    cur = get()["servos"]
    if not at_rest(cur):
        lift_clear()
        cur = get()["servos"]
        grip = cur[5] if cur[5] < 60 else 30
        send([cur[0]] + REST[1:4] + [REST[4], grip], TEMPO * max(3000, 40 * max(abs(a - b) for a, b in zip(REST[1:4], cur[1:4]))), extra=0.1)
        cur = get()["servos"]
    if abs(cur[0] - PHOTO_BASE) > 2 or abs(cur[5] - REST[5]) > 5:
        send([PHOTO_BASE] + REST[1:], TEMPO * max(1500, BASE_MS_PER_DEG * abs(cur[0] - PHOTO_BASE)), extra=0.1)


PHOTO_BASE = 175        # folded arm turned to the left: its gripper no longer hides objects near the base


def safe_abort(why):
    """an error with the arm OUT (2026-11-27 the run ended holding the paper ball in the air): if something is
    held, lower it gently (stop on contact, never below the plate) and open, then fold back to rest"""
    try:
        rq("/stop")
        cur = get()["servos"]
        if at_rest(cur):
            return
        print(f"SAFE ABORT ({why}): putting the object down and folding back", flush=True)
        if cur[5] > 60:                                  # holding something
            f = armctl.fk(*cur[1:4])
            r, z = f["tip"]
            p = f["pitch"]
            pts, zz = [], z
            # ALL THE WAY DOWN to just above the plate before opening (2026-11-30: it went down only 3 cm, so an
            # abort during the high carry opened the gripper 16 cm up - "들고가다가 집게를 확 열어버림")
            while zz - 0.5 >= Z0 + 1.0:
                zz -= 0.5
                q = reach_pitch(r, zz, p)
                if q is None:
                    break
                p = q
                pts.append([cur[0]] + armctl.ik(r, zz, q) + [cur[4], cur[5]])
            glide(pts, 110 * max(1, len(pts)))
            send(get()["servos"][:5] + [30], 400, extra=0.1)
        go_rest()
        print("SAFE ABORT: arm folded at rest", flush=True)
    except BaseException as e:                       # never mask the original error
        print(f"SAFE ABORT failed: {e}", flush=True)


def run_safely(main_fn):
    try:
        main_fn()
    except KeyboardInterrupt:
        safe_abort("interrupted")
        raise
    except SystemExit as e:
        if e.code not in (None, 0):
            safe_abort(str(e.code))
        raise
    except Exception as e:
        safe_abort(f"{e.__class__.__name__}: {e}")
        raise


def look_aside():
    """folded arm: turn the base aside so the camera sees the area in front of the robot"""
    cur = get()["servos"]
    if at_rest(cur) and abs(cur[0] - PHOTO_BASE) > 2:
        send([PHOTO_BASE] + list(cur[1:]), TEMPO * max(1500, BASE_MS_PER_DEG * abs(cur[0] - PHOTO_BASE)), extra=0.1)


def arm_up():
    """start / end of a run: fold into the rest pose (out of the camera's view of the plate)"""
    go_rest()


LAST = {}     # perceive() leaves the object mask and the pixel->robot function here
BIG_CUP_R = 4.3   # standing cup wider than this (fitted radius, cm) = a big round yogurt tub (our Yoplait: up to 3.6
                  # in 18 logged runs; a rice-bowl tub ~5-6)
BIG_CUP_DEPTH = 3.7   # rim grasp: fingers' middle this far below the rim (taught on the Yoplait: 5.5 - 1.8)
BIG_CUP_IN = 1.7      # rim grasp: inner finger this far inside the wall (taught: 2.1 - 0.4)

# colour papers lie at the edge of the task half disc (centre = middle of the base's front edge = robot (5.5, 0),
# radius 23 cm). 2026-11-30: the papers were swapped for SMALL squares and "the largest blue region in the photo"
# became somebody's clothes behind the robot at (-8.1, 12.8) -> only regions near the half disc count.
PAPER_ZONE = {"centre": (5.5, 0.0), "radius": 31.0, "min_px": 5000}


def paper_component(stats, centroids, p2r):
    """index of the target-colour component that is the paper: the largest one whose centre lies in front of the
    robot within PAPER_ZONE; None if there is none"""
    best = None
    for k in range(1, len(stats)):
        if stats[k, 4] < PAPER_ZONE["min_px"]:
            continue
        g = p2r(np.asarray(centroids[k], float)[None], 0.0)[0]
        cx, cy = PAPER_ZONE["centre"]
        if g[0] < 2.0 or math.hypot(g[0] - cx, g[1] - cy) > PAPER_ZONE["radius"]:
            continue
        if best is None or stats[k, 4] > stats[best, 4]:
            best = k
    return best


# user 2026-12-07: "모든 물체 잡을 때는 다 벌린 상태에서 가서 집게 위치 맞춰서 잡는 게 나을 거 같은데" - every grasp
# approaches with the gripper WIDE open (6 = widest free opening; 0 hits the stop). The finger spread hardly grows
# past ~20 (6: 6.0, 12: 5.9, 20: 5.6, 30: 5.4 cm) - the tips mostly pull back along the axis (TIP_EXT) - so the
# closed fingers end where they did before (the grip point is set from the CLOSED tips); the approach just has
# the most room. (First standing-Picnic try at 18:27 opened only to 20 = 0.4 cm spare per side and pushed it away.)
OPEN_WIDE = 6
# user 2026-12-10: "물체 잡을때는 그냥 세게 잡아줘" -> every grasp squeezes 10 deg past contact (was 2-8). Not more:
# 2026-12-07 commanding ~20 past the reading on a held carton made the servo click ("뚝").
SQUEEZE_FIRM = 10.0
OPEN_SPAN = ((6, 6.0), (12, 5.9), (20, 5.6), (30, 5.4))


def open_span(v):
    """finger spread (cm) with the gripper open at servo value v"""
    xs, ys = zip(*OPEN_SPAN)
    return float(np.interp(v, xs, ys))


def fit_standing_box(objmask, xy0, dims=(4.8, 3.8), H=11.9):
    """STANDING BOX (Picnic carton) of the REAL size: its 8 corners are projected into the photo and the box is
    moved / turned until its silhouette matches the object outline best (IoU) - like bag_pick.box_fit for the lying
    carton. The cylinder fit and the base-edge search were 1 cm / 10 deg off where the camera looks at the carton
    from 31 cm to the side (18:27 failure). Returns (centre, unit direction of the 4.8 side, IoU)."""
    I = json.load(open(os.path.join(HERE, "extcam_intrinsics.json")))
    K, D = np.array(I["K"]), np.array(I["D"]).reshape(4, 1)
    E = json.load(open(os.path.join(HERE, "extcam_extrinsics.json")))["robot_to_camera"]
    rv, tv = np.array(E["rvec"], float).reshape(3, 1), np.array(E["tvec_cm"], float).reshape(3, 1)
    ys, xs = np.nonzero(objmask)
    X0, Y0 = max(0, xs.min() - 80), max(0, ys.min() - 80)
    sub = objmask[Y0:ys.max() + 80, X0:xs.max() + 80].astype(np.uint8)
    small = cv2.resize(sub, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST)
    W, Dp = dims

    def score(c, ang, coarse=False):
        u = np.array([math.cos(ang), math.sin(ang)])
        v = np.array([-u[1], u[0]])
        P = np.array([[*(c + su * W / 2 * u + sv * Dp / 2 * v), z] for su in (-1, 1) for sv in (-1, 1)
                      for z in (0.0, H)])
        q = cv2.fisheye.projectPoints(P.reshape(-1, 1, 3), rv, tv, K, D)[0].reshape(-1, 2)
        ref, k = (small, 0.25) if coarse else (sub, 1.0)
        m = np.zeros(ref.shape, np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(((q - [X0, Y0]) * k).astype(np.int32)), 1)
        return (m & ref).sum() / max(1, (m | ref).sum())

    c0 = np.asarray(xy0, float)
    best = None
    for dx in np.arange(-2.0, 2.01, 0.5):
        for dy in np.arange(-2.0, 2.01, 0.5):
            for da in range(0, 180, 6):                      # 4.8 x 3.8 box: 180-deg symmetric
                s = score(c0 + [dx, dy], math.radians(da), coarse=True)
                if best is None or s > best[0]:
                    best = (s, c0 + [dx, dy], math.radians(da))
    _, c1, a1 = best
    best = (score(c1, a1), c1, a1)
    for dx in np.arange(-0.5, 0.51, 0.125):
        for dy in np.arange(-0.5, 0.51, 0.125):
            for da in range(-5, 6):
                c, ang = c1 + [dx, dy], a1 + math.radians(da)
                s = score(c, ang)
                if s > best[0]:
                    best = (s, c, ang)
    s, c, ang = best
    return c, np.array([math.cos(ang), math.sin(ang)]), float(s)


BOX_MIN_IOU = 0.85       # measured box size trusted above this overlap (edge-of-plate / mixed outlines: 0.75-0.89)
BOX_TAUGHT_H = 11.9      # the standing-carton grasp was taught on the 11.9 cm Picnic (fingertip 8.8 up = 0.74 H)
BOX_SPARE = 0.1          # refuse only narrow sides over 5.9 cm (measurements vary +-0.4; the pink BR, measured
                         # 5.0-5.8, was carried fine at 14:59)


def box_base_edge(sides=(4.8, 3.8)):
    """STANDING BOX (Picnic carton): the base edge nearest the camera, from the object outline projected onto the
    plate. On the plate (z = 0) the base edges keep their true place and length, while the box's vertical edges
    turn into lines pointing straight away from the point under the camera - so the near base edge is the outline
    edge closest to the camera that is NOT such a ray and is about one base side long.
    Returns (unit direction of that edge, its length, base centre) or None.
    2026-11-30 check: edge (9.9, 13.6)-(14.5, 14.9), 4.7 cm (true side 4.8), centre (11.7, 16.1) vs cylinder fit (11.3, 15.9)."""
    m, p2r, cam = LAST["mask"], LAST["p2r"], LAST["cam"][:2]
    cnt = max(cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
    G = p2r(cnt.reshape(-1, 2).astype(float), 0.0).astype(np.float32)
    poly = cv2.approxPolyDP(G.reshape(-1, 1, 2), 0.7, True).reshape(-1, 2)
    best = None
    for i in range(len(poly)):
        a_, b_ = poly[i], poly[(i + 1) % len(poly)]
        e = b_ - a_
        L = float(np.linalg.norm(e))
        mid = (a_ + b_) / 2
        d = (mid - cam) / (np.linalg.norm(mid - cam) + 1e-9)
        if not min(sides) - 1.2 <= L <= max(sides) + 1.2 or abs(float(e @ d)) / L > 0.6:
            continue                                     # wrong length, or a vertical edge seen as a ray
        dist = float(np.linalg.norm(mid - cam))
        if best is None or dist < best[0]:
            best = (dist, e / L, L, mid, d)
    if best is None:
        return None
    _, e, L, mid, d = best
    other = min(sides) if abs(L - max(sides)) <= abs(L - min(sides)) else max(sides)
    n = np.array([-e[1], e[0]])
    if n @ d < 0:
        n = -n                                           # the base extends AWAY from the camera behind this edge
    return e, L, mid + n * other / 2


def roll_for(x, y, pitch, line):
    """wrist-roll offset th (deg; servo 5 = 90 + th) that turns the fingers' closing line, seen from above,
    parallel to the unit vector `line`. Returns (th, remaining angle between them)."""
    f = np.array([x, y, 0.0]) / math.hypot(x, y)
    pr = math.radians(pitch)
    ax3 = np.array([math.cos(pr) * f[0], math.cos(pr) * f[1], -math.sin(pr)])
    r0 = np.array([-f[1], f[0], 0.0])                    # closing line at servo 5 = 90
    best = None
    for th in range(-90, 91):
        t = math.radians(th)
        cd = math.cos(t) * r0 + math.sin(t) * np.cross(ax3, r0)
        hz = cd[:2] / (np.linalg.norm(cd[:2]) + 1e-9)
        diff = math.degrees(math.acos(min(1.0, abs(float(hz @ line)))))
        if best is None or diff < best[1] - 1e-9:
            best = (th, diff)
    return best


def roll_3d(x, y, pitch, line):
    """like roll_for, but the angle counted in 3D between the closing line and the horizontal face normal `line`:
    slanted, a closing line turned toward the radial direction also TILTS (at pitch 35 a radial one is 55 deg off
    horizontal) - roll_for looked only from above and called that square (2026-12-12). Returns (th, angle)."""
    f = np.array([x, y, 0.0]) / math.hypot(x, y)
    pr = math.radians(pitch)
    ax3 = np.array([math.cos(pr) * f[0], math.cos(pr) * f[1], -math.sin(pr)])
    r0 = np.array([-f[1], f[0], 0.0])
    n3 = np.array([line[0], line[1], 0.0]) / (np.linalg.norm(line) + 1e-9)
    best = None
    for th in range(-90, 91):
        t = math.radians(th)
        cd = math.cos(t) * r0 + math.sin(t) * np.cross(ax3, r0)
        ang = math.degrees(math.acos(min(1.0, abs(float(cd @ n3)))))
        if best is None or ang < best[1] - 1e-9:
            best = (th, ang)
    return best


def rim_square(H):
    """square top rim of a cup (Yoplait): centre, edge direction (unit) and side length, from the
    object outline back-projected to the rim height H (the rim dominates the outline from above)"""
    m, p2r = LAST["mask"], LAST["p2r"]
    cnt = max(cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
    G = p2r(cnt.reshape(-1, 2).astype(float), H).astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(G)
    e = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
    return np.array([cx, cy]), e, (w + h) / 2


def calibrate_retry(tries=3):
    """C.calibrate(), photographing again when too few plate markers are found. 2026-11-30: marker 13 was not
    detected at all (the small blue paper touches its white margin) and marker 12 came and went from photo to
    photo, so about every second run stopped with "CAMERA CALIBRATION NOT RELIABLE".
    2026-12-10 17:47: cartons standing on marker 13 / an arm over 19 left only 2 markers, 3 runs failed in a row
    although the scene server (which works with any marker) had just located everything. The camera is fixed,
    so with 1-2 markers the LAST GOOD pose is reused when the markers still visible sit where it puts them."""
    for k in range(tries):
        try:
            return C.calibrate()
        except SystemExit as e:
            if "NOT RELIABLE" not in str(e):
                raise
            if k < tries - 1:
                print(f"   too few plate markers in this photo - taking another ({k + 2}/{tries})")
                time.sleep(0.5)
            else:
                last_err = e
    if not reuse_last_pose():
        raise last_err


REUSE_MAX_PX = 6.0          # visible markers must lie this close to where the last good pose projects them


def reuse_last_pose():
    import glob
    cur_p = os.path.join(HERE, "camera_current.json")
    try:
        cur = json.load(open(cur_p))
    except Exception:                                   # noqa: BLE001
        return False
    photos = sorted(glob.glob(os.path.join(HERE, "cam_ref", "session_*.jpg")))
    if not photos:
        return False
    img = cv2.imread(photos[-1])                        # the photo C.calibrate() just took and refused
    dflt, K, D = C.load_default()
    found = C.detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    corners = dflt["markers"]["corners_plate_cm"]
    seen = [i for i in sorted(found) if str(i) in corners]
    if not seen:
        print("   no plate marker visible at all - cannot check the last camera pose")
        return False
    rv = np.array(cur["rvec_plate_to_camera"], float).reshape(3, 1)
    tv = np.array(cur["tvec_cm"], float).reshape(3, 1)
    off = []
    for i in seen:
        pc = np.c_[np.array(corners[str(i)], float).reshape(-1, 2), np.zeros(4)]
        q = cv2.fisheye.projectPoints(pc.reshape(-1, 1, 3), rv, tv, K, D)[0].reshape(-1, 2)
        off.append(float(np.linalg.norm(q - found[i], axis=1).mean()))
    worst = max(off)
    if worst > REUSE_MAX_PX:
        print(f"   only markers {seen} visible and they are {worst:.1f} px away from the last camera pose "
              f"(> {REUSE_MAX_PX}) - the camera may have moved")
        return False
    cur["image"] = os.path.relpath(photos[-1], HERE)    # new photo, last good pose (extcam_extrinsics unchanged)
    cur["reused_pose_from"] = cur.get("reused_pose_from", cur["time"])
    cur["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(cur, open(cur_p, "w"), indent=1)
    print(f"   only markers {seen} visible - camera unmoved (markers within {worst:.1f} px of the last good pose "
          f"from {cur['reused_pose_from']}) -> using that pose")
    return True


def perceive(target, H, paper_colours=None, upright=False, calibrate=True, at=None, mask=None, sphere=False,
             paper_at=None, box=None):
    paper_colours = None      # ALL colour papers are papers (the task lays out red, green and blue)
    if calibrate:
        calibrate_retry()                           # camera re-fit from the plate markers, in-process
    cur = json.load(open(os.path.join(HERE, "camera_current.json")))
    img = cv2.imread(os.path.join(HERE, cur["image"]))
    dflt, K, D = C.load_default()
    E = json.load(open(os.path.join(HERE, "extcam_extrinsics.json")))
    R, _ = cv2.Rodrigues(np.array(E["robot_to_camera"]["rvec"]))
    cam = np.array(E["camera_position_robot_cm"])

    def p2r(px, z):
        n = cv2.fisheye.undistortPoints(np.array(px, float).reshape(-1, 1, 2), K, D).reshape(-1, 2)
        rays = (R.T @ np.c_[n, np.ones(len(n))].T).T
        return cam[None, :2] + rays[:, :2] * ((z - cam[2]) / rays[:, 2])[:, None]

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    found = C.detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    # plate polygon from the 4 corner markers (shrunk a little), markers themselves masked out
    ctr = {i: found[i].mean(0) for i in found if i in (12, 13, 19, 21)}
    plate = np.zeros(img.shape[:2], np.uint8)
    if len(ctr) == 4:
        poly = np.array([ctr[13], ctr[19], ctr[21], ctr[12]], np.float32)
        m = poly.mean(0)
        cv2.fillPoly(plate, [((poly - m) * 1.06 + m).astype(np.int32)], 255)
        plate[:] = 255                                  # work area reaches the robot base: select by distance below
    else:
        plate[:] = 255
    for q in found.values():
        cv2.fillPoly(plate, [cv2.convexHull(q.astype(np.int32)) * 1], 0)
        c = q.mean(0)
        cv2.circle(plate, (int(c[0]), int(c[1])), int(1.2 * np.linalg.norm(q[0] - q[2])), 0, -1)
    # object = anything clearly brighter / more colourful than the black plate, not a colour paper
    papers = np.zeros(img.shape[:2], np.uint8)
    for name_, (lo_, hi_) in HSV.items():         # colour papers = LARGE flat regions of a paper colour
        if paper_colours and name_ not in paper_colours:
            continue
        m_ = cv2.morphologyEx(paper_mask(hsv, name_), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        n_, l_, s_, _ = cv2.connectedComponentsWithStats(m_)
        for k_ in range(1, n_):
            if s_[k_, 4] > 60000:
                papers[l_ == k_] = 255
    papers_big = cv2.dilate(papers, np.ones((41, 41), np.uint8))
    objm = (cv2.inRange(hsv, (0, 0, 110), (180, 255, 255)) | cv2.inRange(hsv, (0, 90, 60), (180, 255, 255))) & plate
    objm &= ~papers
    objm = cv2.morphologyEx(objm, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    objm = cv2.morphologyEx(objm, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(objm)
    vch = hsv[:, :, 2]
    Hh, Ww = img.shape[:2]

    def on_plate(k):
        """a real object lies ON the black plate: it does not touch the image border and the ring
        around it is mostly dark plate. (2026-11-26: the white table strip at the bottom image edge was
        taken for an object -> the arm swung toward the camera and hit it.)"""
        x, y, w, h = st[k, :4]
        if x <= 3 or y <= 3 or x + w >= Ww - 3 or y + h >= Hh - 3:
            return False
        blob = (lab == k).astype(np.uint8)
        ring = (cv2.dilate(blob, np.ones((41, 41), np.uint8)) > 0) & (blob == 0) & (papers_big == 0)
        return ring.sum() > 0 and float(np.mean(vch[ring] < 90)) > 0.6

    if mask is not None:      # the exact object outline from scene.py (auto collection): use it as is
        lab = (mask > 0).astype(np.int32)
        ys_, xs_ = np.nonzero(lab)
        cen = np.array([[0.0, 0.0], [xs_.mean(), ys_.mean()]])
        cands = [1]
    else:
        cands = [k for k in range(1, n) if st[k, 4] > 2500 and papers_big[int(cen[k][1]), int(cen[k][0])] == 0
                 and 9.0 < float(np.hypot(*p2r(cen[k], 0.0)[0])) < 32.0 and on_plate(k)]
    if not cands:
        raise SystemExit("no object found on the plate (outside the colour papers)")
    if mask is not None:
        i = 1
    elif at is not None:        # several objects: the one at / nearest to the given robot (x, y)
        i = min(cands, key=lambda k: float(np.hypot(*(p2r(cen[k], 0.0)[0] - np.asarray(at, float)))))
    else:
        i = max(cands, key=lambda k: st[k, 4])
    cnt = max(cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
    obj, Hest, width, depth, face = object_geometry(cnt.reshape(-1, 2).astype(float), p2r, cam)
    LAST.update(mask=(lab == i), p2r=p2r, cam=np.asarray(cam, float))
    # seen (almost) from above, the outline method breaks: the "bottom edge" it uses is really the top rim
    nadir = float(np.hypot(*(p2r(cen[i], 0.0)[0] - cam[:2])))   # horizontal camera -> object distance
    if sphere:      # paper ball (dia 4): the silhouette centre IS the ball centre at half its height; the
        obj = p2r(cen[i], H / 2)[0]    # outline method breaks on a round blob (said 22 cm high, 1 cm wide)
        width = depth = Hest = H
        face = obj / np.linalg.norm(obj)
        print(f"ball: centre ({obj[0]:.1f}, {obj[1]:.1f}), diameter {H:.1f} cm")
    standing = not sphere and ((H is not None and H > Hest + 2.0) or upright)
    if standing:                                     # standing round object: fit a cylinder to the silhouette
        if box is not None and BOX_GIVEN is not None and BOX_GIVEN["standing"]:
            x_, y_ = BOX_GIVEN["c"]                      # carton measured by the collector: no cylinder fit
            R_, H_, iou = max(BOX_GIVEN["a"], BOX_GIVEN["b"]) / 2, BOX_GIVEN["h"], BOX_GIVEN["iou"]
        else:
            x_, y_, R_, H_, iou = fit_upright(lab == i, K, D, E["robot_to_camera"]["rvec"],
                                              E["robot_to_camera"]["tvec_cm"],
                                              p2r(cen[i], (H or 4.0) / 2)[0], H, cup=upright == "cup")
        LAST["big_cup"] = None
        if upright == "cup" and box is None and max(R_, LAST.get("fit_Rt", R_)) > BIG_CUP_R:
            # user 2026-12-14 (task 2): another team brings a big yogurt tub (about rice-bowl size). Our Yoplait
            # body is 2.1 cm in radius; a much wider cup is that tub -> its height is MEASURED (the Yoplait preset
            # 5.5 cm would put the fingers at the wrong depth) and the rim grasp is scaled to it (main)
            # a single silhouette trades height for width: fit at several fixed heights and keep the best; where
            # the overlap hardly changes with the height (camera nearly above the tub) the height cannot be seen
            # -> a rice-bowl proportion is assumed (height = 1.2 x rim radius, 5..9 cm)
            r0_ = 0.8 * max(R_, LAST.get("fit_Rt", R_))
            fits = []
            for hh in (4.0, 5.5, 7.0, 8.5, 10.0):
                f_ = fit_upright(lab == i, K, D, E["robot_to_camera"]["rvec"], E["robot_to_camera"]["tvec_cm"],
                                 (x_, y_), hh, R0=r0_, cup=True, taper=True)
                fits.append((f_, LAST.get("fit_Rt", f_[2])))
            ious = [f_[4] for f_, _ in fits]
            (x2, y2, R2, H2, iou2), Rt2 = max(fits, key=lambda q: q[0][4])
            if max(ious) - min(ious) < 0.004:
                H2 = float(np.clip(1.2 * Rt2, 5.0, 9.0))
                x2, y2, R2, H2, iou2 = fit_upright(lab == i, K, D, E["robot_to_camera"]["rvec"],
                                                   E["robot_to_camera"]["tvec_cm"], (x2, y2), H2, R0=R2, cup=True,
                                                   taper=True)
                Rt2 = LAST.get("fit_Rt", R2)
                R2 = max(R2, Rt2 - 0.15 * H2)        # bottom radius not seen either: walls narrowing gently (tub)
                print(f"   big cup: height not visible from the camera here (overlap {min(ious):.3f}..{max(ious):.3f} "
                      f"for 4-10 cm) -> assumed {H2:.1f} cm (1.2 x rim radius)")
            else:
                print("   big cup: overlap at height 4 / 5.5 / 7 / 8.5 / 10 cm = "
                      + " / ".join(f"{v:.3f}" for v in ious) + f" -> {H2:.1f} cm")
            x_, y_, R_, H_, iou, Rt_ = x2, y2, R2, H2, iou2, Rt2
            H = H_
            LAST["big_cup"] = {"c": (x_, y_), "R": R_, "Rt": Rt_, "H": H_}
            print(f"   BIG CUP (radius {max(R_, Rt_):.1f} > {BIG_CUP_R} cm): bottom radius {R_:.1f}, rim radius {Rt_:.1f}, height {H_:.1f} cm "
                  f"measured from the photo")
        print(f"standing object fit: axis ({x_:.1f}, {y_:.1f}), radius {R_:.1f} cm, height {H_:.1f} cm"
              f"{' (given)' if H is not None else ' (fitted - pass --height if the side is not visible)'}, "
              f"overlap {iou:.2f}; camera {nadir:.1f} cm off to the side; outline method said "
              f"({obj[0]:.1f}, {obj[1]:.1f})")
        obj, width, depth = np.array([x_, y_]), 2 * R_, 2 * R_
        face = obj / np.linalg.norm(obj)               # round: the width across the fingers is just 2R
        Hest = H_
        LAST["box"] = None
        if box is not None:                            # standing carton: real-size box instead of the cylinder
            # user 2026-12-10 (task 2 = generalisation): every carton was taken to be the taught Picnic
            # (4.8 x 3.8 x 11.9). Its size is now MEASURED from the photo (box_measure: footprint, height, place,
            # turn) and the taught grasp is scaled to it. Checked on today's photos: standing Picnic 3.7 x 4.9 x
            # 11.1-11.3 (real 3.8 x 4.8 x 11.9), the opened blue milk carton 4.9-5.1 x 4.9-5.2 x 11.2-13.0.
            if BOX_GIVEN is not None and BOX_GIVEN["standing"]:
                fb = BOX_GIVEN
                print(f"   box from the scene measurement: {box_measure.describe(fb)} (not fitted again)")
            else:
                r2p_ = box_measure.make_r2p(K, D, E["robot_to_camera"]["rvec"], E["robot_to_camera"]["tvec_cm"])
                fb = box_measure.fit_box(lab == i, r2p_, obj, standing=True)
                # 16:30: a standing milk carton at the plate edge (SAM outline): the standing-start fit stopped at
                # 3.2 x 5.1 x 12.3 (0.89) while the spill-tolerant trimmed fit found 4.9 x 5.4 x 10.7 (0.93), which
                # matched its faces -> keep the better standing one
                ft, _ = box_measure.fit_box_trim(lab == i, r2p_, obj)
                print(f"   box fits: standing-start {box_measure.describe(fb)} | trimmed {box_measure.describe(ft)}")
                if ft["standing"] and ft["iou"] > fb["iou"]:
                    fb = ft
            nd, nlen, wlen = box_measure.narrow_dir(fb)
            LAST["box"] = (fb["c"], nd, fb["iou"])
            LAST["box_dims"] = (nlen, wlen, fb["h"])
            print(f"standing BOX measured: {nlen:.1f} x {wlen:.1f} cm footprint, {fb['h']:.1f} cm high, centre "
                  f"({fb['c'][0]:.1f}, {fb['c'][1]:.1f}), narrow side along "
                  f"{math.degrees(math.atan2(nd[1], nd[0])) % 180:.0f} deg, overlap {fb['iou']:.2f} "
                  f"(cylinder fit said ({obj[0]:.1f}, {obj[1]:.1f}))")
            obj = np.asarray(fb["c"], float)
            face = obj / np.linalg.norm(obj)
            if fb["iou"] >= BOX_MIN_IOU:
                H = H_ = fb["h"]                       # the measured height, not the preset 11.9
                width, depth = nlen, wlen
        if H is None:
            H = H_
    if H is None:
        H = Hest
    tm = paper_mask(hsv, target)
    n, lab2, st2, cen2 = cv2.connectedComponentsWithStats(tm)
    j = paper_component(st2, cen2, p2r)
    if j is None and paper_at is None:
        raise SystemExit(f"no {target} paper found")
    if paper_at is not None:
        # user 2026-11-30: "색종이 위치는 항상 고정이니까 그 색의 고정된 색종이 위치에 두도록 해" - the cup was set on
        # the red CHOCOPIE BAG because "the largest red region" was taken for the red paper. The papers are small
        # (~7 cm) and fixed: the place the collector remembers (--paper-at) is used, nothing is searched.
        pc = np.asarray(paper_at, float)
        u = pc / np.linalg.norm(pc)
        pts = np.array([pc + u * d_ for d_ in (-3.0, 0.0, 3.0)])
        lab2, j = np.zeros(lab2.shape, np.int32), 1
        print(f"   {target} paper: fixed place ({pc[0]:.1f}, {pc[1]:.1f})")
    else:
        ys, xs = np.where(lab2 == j)
        sel = np.random.default_rng(0).choice(len(xs), min(4000, len(xs)), replace=False)
        pts = p2r(np.c_[xs[sel], ys[sel]], 0.0)
        pc = p2r(cen2[j], 0.0)[0]
        u = pc / np.linalg.norm(pc)
    inner = np.percentile(pts @ u, 2)
    # paper centre if the arm reaches it comfortably, else the reachable part nearest to it (>= 4 cm inside the edge)
    rd = float(np.linalg.norm(pc)) if np.linalg.norm(pc) <= MAX_DROP_R else max(inner + 4.0, MAX_DROP_R)
    rd = min(rd, MAX_DROP_R)
    drop = pc if rd == float(np.linalg.norm(pc)) else u * rd
    vis = img.copy()
    cv2.drawContours(vis, cv2.findContours((lab == i).astype(np.uint8), 0, 2)[0], -1, (0, 0, 255), 4)
    cv2.drawContours(vis, cv2.findContours((lab2 == j).astype(np.uint8), 0, 2)[0], -1, (255, 0, 255), 4)
    cv2.imwrite(os.path.join(HERE, "cam_ref", "pick_detect.jpg"), cv2.resize(vis, (1296, 972)))
    print(f"camera vs default: {cur['turn_deg_vs_default']:.2f} deg; object at robot ({obj[0]:.1f}, {obj[1]:.1f}) "
          f"r {np.hypot(*obj):.1f}; {target} paper centre ({pc[0]:.1f}, {pc[1]:.1f}) r {np.linalg.norm(pc):.1f} "
          f"-> drop at ({drop[0]:.1f}, {drop[1]:.1f}) r {rd:.1f}")
    print(f"object: estimated height {Hest:.1f} cm, front width {width:.1f} cm, depth {depth:.1f} cm (using height {H:.1f})")
    return obj, drop, H, width, depth, face, (pc, u, inner, float(np.percentile(pts @ u, 98)))


def fit_upright(objmask, K, D, rvec, tvec, xy0, H=None, R0=2.0, cup=False, taper=False):
    """Centre of a STANDING round object (bottle, cup) from its silhouette, valid from any view angle,
    including straight under the camera where the outline is only the top face.
    Model: cylinder of radius R from z=0 (plate) to z=H; its silhouette = convex hull of the projected
    bottom and top circles (and circles between). (x, y, R [, H]) are fitted to maximise the overlap
    (IoU) with the detected object mask. H is fitted too when not given (only well defined when the
    side of the object is visible). Returns x, y, R, H, IoU."""
    from scipy.optimize import minimize
    ys, xs = np.nonzero(objmask)
    pad = 120
    x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    x1, y1 = min(objmask.shape[1], xs.max() + pad), min(objmask.shape[0], ys.max() + pad)
    s = 0.5                                            # work at half resolution
    tgt = cv2.resize(objmask[y0:y1, x0:x1].astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST) > 0
    ang = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    rv, tv = np.asarray(rvec, float).reshape(3, 1), np.asarray(tvec, float).reshape(3, 1)

    def render(x, y, R, Rt, h):
        # bottle profile: body radius R up to ~60 % of the height, top/neck radius Rt (Rt = R: cylinder/cup)
        rings = ([(0.0, R), (0.4 * h, R), (0.85 * h, R), (0.95 * h, Rt), (h, Rt)] if cup    # cup: thin wide rim on top
                 else [(0.0, R), (0.3 * h, R), (0.6 * h, R), (0.8 * h, Rt), (h, Rt)])        # bottle: narrower neck
        if taper:                                      # big tub: walls widening evenly from the bottom to the rim
            rings = [(z, R + (Rt - R) * z / h) for z in np.linspace(0.0, h, 6)]
        P = np.array([[x + rr * math.cos(t), y + rr * math.sin(t), z] for z, rr in rings for t in ang])
        q, _ = cv2.fisheye.projectPoints(P.reshape(-1, 1, 3), rv, tv, K, D)
        q = (q.reshape(-1, 2) - [x0, y0]) * s
        m = np.zeros(tgt.shape, np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(q.astype(np.int32)), 1)
        return m > 0

    def cost(v):
        x, y, R, Rt = v[:4]
        h = H if H is not None else v[4]
        if not (0.5 < R < 8.0 and 0.4 < Rt < 8.0 and 0.3 < h < 30.0) or (Rt < R - 0.05 if cup else Rt > R + 0.05):
            return 1.0
        m = render(x, y, R, Rt, h)
        return 1.0 - (m & tgt).sum() / max(1, (m | tgt).sum())

    v0 = [xy0[0], xy0[1], R0, R0 * (1.4 if cup else 0.8)] + ([] if H is not None else [6.0 if taper else 4.0])
    best = None
    for st in ([1.0, 1.0, 0.5, 0.4] + ([] if H is not None else [2.0]),
               [2.5, 2.5, 1.0, 0.8] + ([] if H is not None else [4.0]),
               [1.0, 1.0, 0.3, 0.3] + ([] if H is not None else [1.0])):
        simplex = np.array([v0] + [np.array(v0) + np.eye(len(v0))[k] * st[k] for k in range(len(v0))])
        r = minimize(cost, v0, method="Nelder-Mead",
                     options={"initial_simplex": simplex, "xatol": 0.02, "fatol": 1e-4, "maxiter": 900})
        if best is None or r.fun < best.fun:
            best = r
        v0 = list(best.x)
    x, y, R, Rt = best.x[:4]
    h = H if H is not None else best.x[4]
    print(f"   bottle-shape fit: body radius {R:.1f}, top radius {Rt:.1f} cm")
    LAST["fit_Rt"] = float(Rt)
    return float(x), float(y), float(R), float(h), 1.0 - float(best.fun)


def object_geometry(pts, p2r, cam):
    """footprint centre, height and width of an upright object from its outline in the external image.
    - bottom edge (lowest outline points) lies on the plate: z = 0 -> its width W along the view's
      perpendicular
    - top edge (highest outline points) lies at height h: h is where its back-projected width equals W
      (top and bottom of an upright box / cup are the same size)
    - the far top point then gives the depth along the view direction"""
    ys = pts[:, 1]
    span = ys.max() - ys.min()
    bot = pts[ys >= ys.max() - 0.15 * span]          # lowest band of the outline (bottom edge + lower corners)
    top = pts[ys <= ys.min() + 0.15 * span]          # highest band (top edge + upper corners)
    B = p2r(bot, 0.0)
    Bc = B.mean(0)
    v = Bc - cam[:2]
    dist = float(np.linalg.norm(v))
    v /= dist
    perp = np.array([-v[1], v[0]])
    Wb = float(np.ptp(B @ perp))

    def top_width(z):
        return float(np.ptp(p2r(top, z) @ perp))
    lo, hi = 0.0, cam[2] - 2.0                      # width shrinks as z rises toward the camera
    for _ in range(40):
        mid = (lo + hi) / 2
        if top_width(mid) > Wb:
            lo = mid
        else:
            hi = mid
    h = (lo + hi) / 2
    far = p2r(top[np.argmin(top[:, 1])], h)[0]
    depth = float(np.clip((far - cam[:2]) @ v - dist, 1.0, 10.0))
    ev, evec = np.linalg.eigh(np.cov((B - Bc).T))
    face = evec[:, np.argmax(ev)]                     # direction of the bottom edge = front face
    return Bc + v * depth / 2, h, Wb, depth, face


# measured 2026-12-07: one loop (state read + command over the phone hotspot) takes ~0.2 s, so 5 deg / lead 9 needed
# 7-9 s for a full close; 8 deg / lead 13 gives ~3 s and still never commands far inside an object
GRIP_STEP, GRIP_DT, GRIP_LEAD = 8.0, 0.02, 13.0
# close on the Pi: 45 deg/s (a full empty close ~3 s); free fingers trail the command by ~2-3 deg at this speed,
# so trailing by > 5 deg on 3 reads in a row = something is between them
GRIP_RATE, GRIP_LAG = 100.0, 9.0    # 2026-12-07 user: 45 deg/s too slow, grinding solved -> 100 deg/s (full close ~1.4 s; free lag ~6 deg), stop at > 9


# user 2026-12-12 22:16: the Picnic "너무 약하게 잡아서 빠질려고 해" with the common hold (real reading + 5). A carton
# gives a little under the fingers, so cartons are held this many degrees past the reading (everything else stays at
# teleop_server.HOLD_ERR 5; a sustained +10 made the servo grind, 12-12 20:3x)
CARTON_HOLD = 8.0
GRIP_FULL = 180.0         # 2026-12-14: the empty gripper really closes to ~178 at 180; the old limit 170 left a gap
                          # and the thin Yoplait wall slipped through ("no contact - closed to 166", 3 misses)
CARRY_HOLD = CARTON_HOLD
TOPUP_MAX = 15.0          # top-ups after the lift: the fingers at most this far past their first contact reading  # 2026-12-14: hold while carrying, every rigid grasp (+8 quiet; sustained +10 ground on 12-12)


def gentle_close(pose_of, start, limit=170, squeeze=2.0, close_ms=900, hold=None):
    """SLOW, SMOOTH close that stops when the fingers stop following (user 2026-12-07: the gripper motor was
    "엄청 세고 빠르게" and kept grinding; another team closes a few degrees at a time and takes "the output did not
    follow the input" as held).
    Every GRIP_DT the command goes GRIP_STEP further but NEVER more than GRIP_LEAD degrees ahead of the measured
    angle - so the servo is never told to be far inside an object (that is what made it push and grind), and the
    closing speed limits itself (~35 deg/s). When the reading stops advancing for 0.45 s the command leads a
    little more for 0.35 s: a sticky spot of the gripper gives way (2026-12-07 it hesitates at ~72 deg every time
    and that was once taken for an object), a real object does not -> held. The command is then set to the
    reading + `squeeze` (the holding force). Nothing in the way -> it ends at `limit` the same way.
    The recorded command is a ramp that ends at the hold value (what ACT should learn), not "170, then 132".
    Returns the commanded grip value. close_ms is kept for old callers and ignored."""
    # 2026-12-07 ROOT CAUSE of the grinding: this laptop loop needs ~0.2 s per step over the phone hotspot, so after
    # the fingers met the object the command ran 13-31 deg into it for 1.6-2.6 s before "held" was seen (recorded
    # episodes bottle_lying 4 / bottle_standing 3), the servo pushing at stall all that time. The close now runs
    # ON THE PI (teleop_server /api/grip): ~80 reads a second, stop within ~40 ms of contact, hold at reading +
    # squeeze. The loop below stays only as a fallback for an old server.
    try:
        req = {"target": float(limit), "rate": GRIP_RATE, "squeeze": float(squeeze), "lag": GRIP_LAG,
               "pose": [round(v, 2) for v in pose_of(start)]}
        if hold is not None:
            req["hold"] = float(hold)                    # degrees past the real finger reading while carrying
        g = rq("/grip", req)
    except Exception as e:                               # noqa: BLE001 - old server without /api/grip
        g = {"ok": False, "error": f"{e.__class__.__name__}"}
    if g.get("ok"):
        if g["result"] == "nomove":
            raise SystemExit("gripper did not move when told to close - stopped")
        if g["result"] == "held" and g["at"] < g.get("start", start) + 20:
            # stopped almost at once: maybe a finger on the plate / the object's edge (2026-12-07). User 2026-12-14:
            # no judging whether it was gripped and letting go because of it - always carry on and try; a miss is
            # picked again from the next photo. So only a note here (it used to open and stop).
            print(f"   fingers stopped right away at {g['at']:.0f} deg (plate or edge?) - carrying on anyway")
        if g["result"] == "held":
            print(f"   held at {g['at']:.1f} deg after {g['elapsed']:.1f} s -> stopped there (command {g['final']:.1f})")
        else:
            print(f"   no contact - closed to {g['at']:.0f} in {g['elapsed']:.1f} s (empty?)")
        _log_close(g.get("start", start), limit, [t[2] for t in g.get("trace", [])], g["final"])
        final = float(g["final"])
        # 2026-12-12: the laptop "top-up" (command = reading + 10 for the whole carry, added 12-10) is REMOVED - it
        # kept the servo straining and grinding ("모터 갈리는 소리"). The Pi squeezes `squeeze` once to seat the
        # object, then settles the hold at the real reading + HOLD_PAST (5) and leaves it there.
        if g["result"] == "held":
            print(f"   holding: fingers at {g['at']:.1f}, command {final:.1f} ({final - g['at']:.1f} past, no more squeezing)")
        return final
    print(f"   (gripper close on the Pi not available: {g.get('error')} - closing from here)")
    r0 = get()["servos"][5]
    cmd, t0, lead, t_push, restarts = float(r0), time.time(), GRIP_LEAD, None, 0
    hist = [(t0, r0)]
    final = why = None
    while final is None:
        now = time.time()
        rd = get()["servos"][5]
        hist.append((now, rd))
        moved = max(v for _, v in hist) - r0
        if rd >= limit - 3:
            final, why = min(float(limit), rd + min(squeeze, 3.0)), "end"
            break
        tgt = min(float(limit), cmd + GRIP_STEP, rd + lead)
        cmd = max(cmd, tgt)
        r = rq("/servos", {"servos": [round(v, 2) for v in pose_of(cmd)], "ms": int(GRIP_DT * 1000)})
        if not r.get("ok", True):                      # a reported contact blocks commands until it is cleared
            rq("/stop")
            time.sleep(0.15)
        time.sleep(GRIP_DT)
        if moved < 3.0:
            # not moving yet: start-up delay, a lost command or a stale read-back - NOT an object (2026-11-30:
            # "held at 29.9" with the gripper still open -> the arm carried nothing to the paper)
            if now - t0 > 1.5:
                restarts += 1
                if restarts >= 3:
                    raise SystemExit("gripper did not move when told to close - stopped")
                rq("/stop")
                time.sleep(0.3)
                t0, hist = time.time(), [(time.time(), rd)]
            continue
        old = [v for t, v in hist if t <= now - 0.45]
        if old and rd - old[-1] < 1.0:                   # no progress for 0.45 s
            if t_push is None:
                lead, t_push = GRIP_LEAD + 6.0, now      # lean on it a little: sticky spot or object?
            elif now - t_push > 0.35:
                final, why = min(float(limit), rd + squeeze), "held"
        elif old and rd - old[-1] >= 1.0:
            lead, t_push = GRIP_LEAD, None               # moving again
        if now - t0 > 12:
            final, why = min(float(limit), rd + squeeze), "held"
    rq("/servos", {"servos": [round(v, 2) for v in pose_of(final)], "ms": 150})
    time.sleep(0.25)
    if get()["blocked"]:
        rq("/stop")
    reads = [v for _, v in hist]
    if why == "held":
        print(f"   held at {reads[-1]:.1f} deg after {time.time() - t0:.1f} s -> stopped there (command {final:.1f})")
    else:
        print(f"   no contact - closed to {reads[-1]:.0f} in {time.time() - t0:.1f} s (empty?)")
    _log_close(r0, limit, reads, final)
    return final


def _log_close(r0, limit, hist, final):
    """keep every close's read-back trace (cam_ref/grip_log.jsonl) to tune the hold detection"""
    try:
        with open(os.path.join(HERE, "cam_ref", "grip_log.jsonl"), "a") as f:
            f.write(json.dumps({"t": time.strftime("%H:%M:%S"), "start": r0, "limit": limit,
                                "final": final, "reads": [round(v, 1) for v in hist]}) + chr(10))
    except OSError:
        pass


# task objects (sizes from the user, 2026-11-26) and how each one is gripped
OBJECTS = {
    # standing Yakult, 3.5 dia: taught slanted grasp. Re-taught by hand 2026-11-30 (hand_poses session_20261130_153003
    # "요구르트 오른쪽 세워진 상태", bottle axis from the camera (14.9, -11.1), fingertip (16.46, -12.77)): the user
    # said to keep the gripper's position RELATIVE TO THE BOTTLE, not the joint angles ->
    #   fingertip 2.25 cm beyond the bottle axis (radial), 4.9 cm above the plate, pitch 47, gripper wide open (15);
    #   sideways offset -0.4 cm = calibration noise, ignored. Gripper axis crosses the bottle axis at 7.3 cm (its top).
    # user 2026-12-12: "요구르트 병 잡을 때 0.5cm 안쪽으로 하고 아래로 1cm 해서 잡도록" -> fingertip 4.9 -> 3.9 cm above
    # the plate, and the whole grip 0.5 cm further OUT (pull -0.5) so the bottle sits deeper between the fingers
    # 2026-12-12 (user: no position-specific rules) every upright grasp is ONE geometry: the gripper's reference point
    # (GRIP_IN back from the open fingertip along its axis) on the object's axis at grip_h above the plate. grip_h is
    # read off the grasps the user approved: Yakult tip 2.75 past / 3.9 up at pitch 47 -> 3.9 + 4.0 sin 47 = 6.8 above
    # Z0, i.e. 9.3 above the REAL plate there (plate_map: Z0 is ~2.5 above the real plate at r 19-22, where all three
    # upright grasps were taught). grip_h is measured from the real plate (plate_at), the same at every place.
    # user 2026-12-14: "요구르트병 잡을 때 전체적으로 안쪽으로 0.5cm 당겨서 잡도록 해 모든 위치에서", then "1cm로", then
    # (after trying 1 cm) "0.5cm로 수정해줘" -> 0.5
    "yakult": {"height": 7.5, "grasp": "upright", "grip_h": 9.3, "pitch": 47.0, "open": 6, "inward": 0.5},
    # user 2026-12-07: the finger that goes INTO the cup caught the rim edge -> open wider (12 instead of 30, spread
    # ~5.9 cm): the inner finger then goes in ~0.4 cm from the cup axis (1.7 cm clear of the wall) and the outer
    # one stays ~3 cm outside the rim, instead of 1.45 / 2.9 cm with the old opening
    "yoplait": {"height": 5.5, "grasp": "rim", "open": 6, "rim_gap": 6.0},   # 6.2 square rim on a 4.2 cylinder: one
                                                                       # finger INSIDE the cup (user's choice); pinching only the
                                                                       # thin wall needs a FULL close (a gentle grip let it slip)
    # 4.8 x 3.8 carton STANDING. Taught by hand 2026-11-30 (hand_poses session_20261130_160518 #1, elbow pushed to
    # -22.9 deg; carton axis from the camera (10.5, 15.7), fingertip (11.3, 15.55)) -> relative to the carton:
    #   fingers straddle it from the robot side, fingertip 0.3 cm beyond the carton axis, 4.7 cm above the plate,
    #   pitch 43, gripper 30; sideways offset -0.75 cm = noise, ignored.
    # The arm cannot be COMMANDED to that elbow angle: the same fingertip point needs pitch >= ~52 within the servo
    # range, so the nearest reachable pitch to 43 is used.
    # RE-TAUGHT the same day with every joint inside its range (session_20261130_162237 #1, servos
    # [145.9, 79.9, 38.8, 14.2, 116.5, 28.7]; the first pose, replayed with another joint set, closed on nothing):
    #   like the Yakult - fingertip 1.75 cm beyond the carton axis, 8.8 cm above the plate, pitch 47 (the gripper
    #   axis crosses the carton axis at 10.6 cm, just under its 11.9 cm top), coming straight down around the top;
    #   the wrist was turned (servo 5 = 116.5) toward the carton's faces -> box: the wrist is turned so the fingers
    #   close across the carton's NARROW side, parallel to its faces (base edge from the outline, box_base_edge).
    # 2026-12-12: tip 8.8 up at pitch 47 -> grip_h 11.7 above Z0 = 14.2 above the real plate on the 11.9 cm Picnic (scaled with the
    # measured height); the fingertips still go past the box's far face (BOX_TIP_BEYOND)
    "picnic": {"height": 11.9, "grasp": "upright", "grip_h": 14.2, "pitch": 47.0, "open": 6, "box": True},
    "paper": {"height": 4.0, "grasp": "top", "sphere": True},                          # 4 cm paper ball
    # user 2026-12-10: Yoplait cup turned UPSIDE DOWN (opening on the plate, 6.2 square rim at the bottom, 4.3 round
    # bottom on top, 5.5 tall) -> "몸통 옆으로 잡기": the Yakult's upright side grasp scaled to the cup - fingers
    # straddle the body across the radial line, tips 3.5 cm up (body ~5 cm wide there) and 2.8 cm past the axis
    # (radius ~2.5), pitch 47 -> the gripper axis crosses the cup axis at ~6.5 cm, just over its 5.5 cm top
    # 2026-12-12: tip 2.8 past / 3.5 up at pitch 47 (held at r 18, 12-10 14:23) -> grip_h 6.4 above Z0 = 8.9 above the real plate.
    # The "closer than r 15: 1.5 cm toward the robot, 3.5 cm lower" rule tuned at r 10 straight ahead is GONE (at
    # -25 deg / r 12-15 it put the gripper on the robot side of the cup and pushed it away 3 times)
    "yoplait_upside": {"height": 5.5, "grasp": "upright", "grip_h": 8.9, "pitch": 47.0, "open": 6},
}
# upright grasp taught 2026-11-26 close to the base (episode 'dd'); the fallback where the newer pose is out of reach
BALL_OUT = 0.75    # paper ball: grip this much further from the robot than the silhouette centre (see top grasp)
                   # 14:31 with 0: held by the robot-side end; 17:06 with 1.5 (ball at r 20.7, +38 deg): held by the
                   # FAR side (user: "뒤쪽으로 해서 잡았어 로봇 기준 먼 곳으로") -> halfway
# gripper reference point for upright grasps: this far back from the OPEN fingertip along the gripper axis (cm). The
# three upright grasps that work all have it on the object axis: Yakult 2.75 / cos 47 = 4.0, Yoplait upside-down
# 2.8 / cos 47 = 4.1, standing Picnic with the far-face rule 2.8-3.2 / cos 47 = 4.1-4.7 (2026-12-12)
GRIP_IN = 4.0
BOX_TIP_BEYOND = -0.3     # standing carton: fingertips this far past its FAR face on the line through the axis
                          # (12-10 18:4x: +0.2 past the far corner; 12-12 23:xx "너무 깊이" -> just inside the face)
# body grip of a standing carton (2026-12-12): where the fingers start (palm), measured back from the OPEN fingertip
# along the gripper (user: "거의 6~7" -> 6, the safe end: a shorter finger keeps the palm higher), the palm's room over
# the carton top / in front of its near face, and the lowest the CLOSED fingertips may come above the plate
FINGER_IN = 6.0
PALM_CLEAR = 0.7
TIP_MIN_UP = 1.0
BOX_MAX_ROLL_OFF = 15.0
BODY_MAX_FRAC = 0.75     # was 0.65 (7.7 on the Picnic) - raised with BODY_UP so the higher body grip is allowed
# user 2026-12-14: "피크닉 몸통 잡을 때 너무 아래를 잡아서 위로 1.5cm만 높게", then "아직도 아래로 잡아 위로 1cm 더" -
# the middle of the fingers aims this far ABOVE the carton's middle (was the middle itself: tip 4.0 / fingers'
# middle 6.0 cm up on the 11.9 cm Picnic; +1.5 gave tip 5.5 / 7.5, still too low)
BODY_UP = 2.5
# user 2026-12-14 (same time): "로봇팔 기준 바깥쪽으로 0.5cm만 더 보내서 ... 너무 지금 얕게 잡고있어" - after the body grip
# is chosen (palm checks with the old depth), the fingertips go this much further out along the line from the robot
BODY_DEEPER = 0.5
# standing carton, TOP grip (used when no body grip fits): fingertips this much lower than the taught grip_h gives
TOP_DOWN = 1.8
# user 2026-12-12 23:1x: "집게가 오른쪽으로 치우쳐져서 몸통이 집게 안으로 다 안 들어왔어 ... 어느 위치든 집게 안에 들어와야".
# The Picnic's wide side (4.8) in the 6.0 open gap left 0.6 cm a side: a ~1 cm arm error put a finger on the carton.
# Log: wide squeezes came up empty 3 of 5 times at bearing ~-70, narrow ones (1.1 cm a side) held even with the
# fingers tilted ~40 deg. The open fingers must clear the squeezed side by this much on EACH side, everywhere.

# user 2026-12-12 23:2x-23:3x: "로봇팔 바로 앞에 있는 거 굳이 집게 옆으로 안 돌려도 되는데" + "대략적인 거리로 하면 안되고
# 정확한 계산으로 해야지 그거 돌리는 기준을". No distance bands: for each side the exact wrist turn and the 3D angle
# between the (slanted) closing line and that side's face normal are computed; the fingers must open across
# width / cos(angle). A side fits when that leaves FINGER_SIDE_CLEAR on each side of the 6.0 gap; of the sides that
# fit, the smaller wrist turn wins (narrow on a tie within 10 deg); none fits -> the most room.
# Log 12-10..12-12: wide squeezes with the closing line 0-8 deg off held every time; 19-24 deg off (5.1+ cm across,
# < 0.45 cm a side) came up empty 3 of 5.
FINGER_SIDE_CLEAR = 0.5


def box_side(x, y, pitch, nd, nlen, wlen, gap, roll=None):
    """which side of a standing box to squeeze from (x, y) at this pitch: (th, angle, name, width across the
    fingers). Exact geometry, see FINGER_SIDE_CLEAR."""
    wd = np.array([-nd[1], nd[0]])
    opts, alln = [], []
    for nm, w, ln in (("narrow", nlen, nd), ("wide", wlen, wd)):
        th, ang = roll_3d(x, y, pitch, ln)
        across = w / max(0.2, math.cos(math.radians(ang)))
        room = (gap - across) / 2
        alln.append((-room, th, ang, nm, across))
        if room >= FINGER_SIDE_CLEAR:
            opts.append((abs(th) + (10.0 if nm == "wide" else 0.0), th, ang, nm, across))
    return (min(opts) if opts else min(alln))[1:]      # "body grip" = the middle of the fingers at most this share of the carton height up   # closing line at most this far off the squeezed faces (seen from above)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="blue", choices=list(HSV))
    ap.add_argument("--at", type=float, nargs=2, default=None, metavar=("X", "Y"),
                    help="robot (x, y) of the object to pick when several lie on the plate")
    ap.add_argument("--mask", default=None, help="PNG with the exact outline of the object to pick (from scene.py)")
    ap.add_argument("--height", type=float, default=None, help="object height in cm (default: estimated from the image)")
    ap.add_argument("--dry", action="store_true", help="only detect, do not move")
    ap.add_argument("--paper-at", type=float, nargs=2, default=None, metavar=("X", "Y"),
                    help="robot (x, y) of the target paper, used when the paper itself is hidden under an object")
    ap.add_argument("--gap", type=float, default=5.6, help="usable opening of the fully open gripper, cm")
    ap.add_argument("--papers", nargs="+", default=None, help="colours of the papers actually on the plate (default: the target)")
    ap.add_argument("--rim-past", type=float, default=2.4,
                    help="rim: gripper tip this far beyond the cup axis (the far wall), cm")
    ap.add_argument("--rim-side", choices=["side", "right", "left", "far", "near"], default="side",
                    help="rim: which flat wall of the square cup to pinch. side (taught, default) = the wall facing "
                         "sideways (normal closest to the tangential direction, so the wrist stays ~90; tie -> the "
                         "wall toward the paper); right = robot's right / -y")
    ap.add_argument("--rim-mid", type=float, default=3.4,
                    help="rim: gripper centre this far from the rim-square centre along the wall normal (taught 3.4)")
    ap.add_argument("--rim-along", type=float, default=1.8,
                    help="rim: ... and this far along the wall, toward the side facing away from the robot (taught 1.8)")
    ap.add_argument("--rim-z", type=float, default=1.8, help="rim: gripper centre height above the plate (taught 1.8)")
    ap.add_argument("--rim-pitch", type=float, default=48.0, help="rim: preferred pitch (taught 48)")
    ap.add_argument("--rim-wall", type=float, default=2.1, help="rim: cup wall distance from the axis below the rim, cm")
    ap.add_argument("--rim-gap", type=float, default=None, help="rim: finger spread with the gripper open, cm (5.5)")
    ap.add_argument("--grasp", choices=["auto", "top", "side", "upright", "rim"], default="auto",
                    help="force top / side grasp; upright = standing bottle near the base, taught by hand (episode 'dd')")
    ap.add_argument("--grip-h", type=float, default=None,
                    help="upright: height above the plate where the gripper reference point (GRIP_IN back from the "
                         "fingertip) meets the object axis, cm (default 0.9 x height; yakult 6.8)")
    ap.add_argument("--inward", type=float, default=None,
                    help="upright: the whole grasp this many cm closer to the robot (along the radial line)")
    ap.add_argument("--pitch", type=float, default=None,
                    help="upright: preferred gripper pitch, deg (default 47)")
    ap.add_argument("--open", type=float, default=None, help="gripper value when open for a top grasp (default 30; 6 = widest)")
    ap.add_argument("--inset", type=float, default=2.0, help="top grasp: object centre this far inside the fingers from the tip, cm")
    ap.add_argument("--squeeze", type=float, default=None,
                    help="gentle grip: close slowly, stop this many degrees past first contact (e.g. 8 for a yogurt bottle)")
    ap.add_argument("--grip-z", type=float, default=None,
                    help="height above the plate where the fingers should hold the object (overrides the default)")
    ap.add_argument("--side-past", type=float, default=None,
                    help="side grasp: fingertip this far beyond the object axis along the radial line, cm "
                         "(default max(1.5, inset); picnic preset 0.3)")
    ap.add_argument("--side-pitch", type=float, default=None,
                    help="side grasp: preferred gripper pitch (default: the steepest that covers the approach)")
    ap.add_argument("--soft", action="store_true", help="soft / flat object (vinyl bag): pinch it at the plate, no width check")
    ap.add_argument("--snap", action="store_true",
                    help="save an external-camera photo just before the fingers close (cam_ref/pre_close.jpg)")
    ap.add_argument("--object", choices=sorted(OBJECTS), default=None,
                    help="known task object: sets height / grasp / grip strength (explicit options still win)")
    a = ap.parse_args()
    if a.object:
        for k, v in OBJECTS[a.object].items():
            if getattr(a, k, None) in (None, "auto"):
                setattr(a, k, v)
        print(f"object preset '{a.object}': {OBJECTS[a.object]}")
    if a.rim_gap is None:
        a.rim_gap = 5.5
    if a.pitch is None:
        a.pitch = 47.0
    a.tip_past = a.tip_z = 0.0                       # set by the upright geometry below
    sphere_obj = bool(a.object and OBJECTS[a.object].get("sphere"))
    H = a.height
    if not a.dry:
        arm_up()
        look_aside()
        print("0. arm folded and turned aside for the photo")
    (wx, wy), (dx, dy), H, width, depth, face, paper = perceive(a.target, H, a.papers or [a.target], upright={"upright": "bottle", "rim": "cup"}.get(a.grasp, False), at=a.at,
                                                                  mask=None if a.mask is None else cv2.imread(a.mask, 0),
                                                                  sphere=bool(a.object and OBJECTS[a.object].get("sphere")),
                                                                  paper_at=a.paper_at,
                                                                  box=(4.8, 3.8) if getattr(a, "box", False) else None)
    if a.open is None:
        a.open = OPEN_WIDE                           # every grasp comes in wide open (user 2026-12-07)
    GAP = open_span(a.open)                          # finger spread at that opening
    if getattr(a, "box", False) and LAST.get("box_dims") is not None:
        nlen, wlen, bh = LAST["box_dims"]
        if LAST["box"][2] < BOX_MIN_IOU:
            print(f"   box size NOT trusted (overlap {LAST['box'][2]:.2f} < {BOX_MIN_IOU}) - taught Picnic size kept")
            LAST["box_dims"] = None
        else:
            if nlen > GAP - BOX_SPARE:
                raise SystemExit(f"NOT picking: this carton is {nlen:.1f} cm across even on its narrow side - the open "
                                 f"gripper ({GAP:.1f} cm) cannot go around it")
            # taught on the 11.9 cm Picnic: fingertip 8.8 up, gripper axis crossing the carton axis at 10.7 (0.9 H)
            # -> the same fractions of the measured height (at least 3 cm up: the fingers must not hit the plate)
            a.grip_h = a.grip_h * bh / BOX_TAUGHT_H
            print(f"   measured carton {nlen:.1f} x {wlen:.1f} x {bh:.1f} cm -> grip height {a.grip_h:.1f} cm "
                  f"(14.2 on the 11.9 cm Picnic)")
    rad = np.array([wx, wy]) / math.hypot(wx, wy)
    cdir = np.array([-rad[1], rad[0]])               # fingers close across the radial direction
    across = width * abs(face @ cdir) + depth * abs(np.array([-face[1], face[0]]) @ cdir)
    global ROLL
    rim = a.grasp == "rim"
    upright = a.grasp in ("upright", "rim")
    tall = (H > 6.0 and not a.soft and a.grasp not in ("top", "upright", "rim")) or a.grasp == "side"
    grip = 0.8 if a.soft else (min(H - 3.5, 0.6 * H) if tall else (0.55 * H if H > 6 else max(1.2, 0.45 * H)))
    if a.grip_z is not None:
        grip = a.grip_z
    kind = "SIDE grasp (tall object)" if tall else "top grasp"
    if upright and not rim:
        if a.grip_h is None:
            a.grip_h = 0.9 * H
        grip = a.grip_h - GRIP_IN * math.sin(math.radians(a.pitch))
        kind = (f"UPRIGHT grasp: gripper point ({GRIP_IN:.0f} cm in from the tip) on the object axis {a.grip_h:.1f} cm "
                f"up, pitch ~{a.pitch:.0f}")
    if rim:
        grip = H - 2.0                               # refined below (pinch height)
        kind = (f"RIM grasp (open cup): wrist turned 90 deg, inner finger in the cup, outer finger under the rim "
                f"on the far wall, tip {a.rim_past:.1f} cm past the axis")
    print(f"plan: {kind}, fingertip {grip:.1f} cm above the plate; "
          f"object {across:.1f} cm across the fingers (open gap ~{GAP} cm)")
    if across > GAP and not a.soft and not upright:
        raise SystemExit(f"NOT picking: the object is {across:.1f} cm across the closing direction - turn it so its "
                         f"narrow side faces the robot, or move it closer")
    if a.dry and not rim and not upright and not tall:
        return
    # the REAL plate under the object (plate_map.json, hand-touched 2026-12-07: model z -0.9 near the base .. +1.4
    # far out, NOT the old Z0 2.4). The paper ball and (2026-12-12) the upright grasps use it; the side / rim grasps
    # still keep Z0.
    PL_REAL = plate_at(wx, wy)
    PL = PL_REAL if sphere_obj else Z0
    print(f"   real plate here at model z {PL_REAL:.2f} (old Z0 {Z0})")
    zg = PL + grip
    r_obj = math.hypot(wx, wy)
    if rim:
        # open cup with a wide square rim (Yoplait: 6.2 cm rim on a 4.2 cm body, too wide to straddle).
        # User (2026-11-26): the GRIPPER CENTRE goes on the middle of one flat wall, one finger inside the
        # cup and one outside, and they close onto the wall. The wrist is turned so the fingers close
        # perpendicular to that wall; the outer finger stays well below the rim (else it catches the rim edge).
        sq_c, e1, side_len = rim_square(H)
        big = LAST.get("big_cup")
        if big is not None:
            # round tub: no flat walls. The taught Yoplait rule kept the same: the wall facing SIDEWAYS, one finger
            # BIG_CUP_IN inside it and the other outside, rim_along further from the robot, BIG_CUP_DEPTH below
            # the rim. Only the sizes come from the photo: wall radius = the fitted body radius.
            sq_c = np.asarray(big["c"], float)
            e1 = np.array([-rad[1], rad[0]])               # "walls" facing tangentially / radially
            side_len = 2 * big["Rt"]
            a.rim_z = max(a.rim_z, H - BIG_CUP_DEPTH)
            wall_r = big["R"] + (big["Rt"] - big["R"]) * a.rim_z / max(H, 0.1)   # tapered: wall at the pinch height
            a.rim_mid = wall_r - BIG_CUP_IN + a.rim_gap / 2
            print(f"   big cup: centre ({sq_c[0]:.1f}, {sq_c[1]:.1f}), wall radius {wall_r:.1f} at the pinch, rim radius "
                  f"{big['Rt']:.1f}, {H:.1f} cm high -> gripper centre {a.rim_mid:.1f} cm from the axis, "
                  f"{a.rim_z:.1f} cm above the plate ({H - a.rim_z:.1f} below the rim)")
        e2 = np.array([-e1[1], e1[0]])
        normals = [e1, -e1, e2, -e2]
        tang = np.array([-rad[1], rad[0]])
        to_paper = paper[0] - sq_c
        if a.rim_side == "side":
            # taught 2026-11-26 (episode 'dd' #2): the wall facing SIDEWAYS, wrist left at ~90, gripper centre
            # 3.4 cm from the rim centre, 1.8 cm above the plate, pitch ~48; one finger in the cup, one outside
            def off(v):
                return math.degrees(math.acos(min(1.0, abs(float(v @ tang)))))
            sides = sorted(normals, key=off)[:2]                 # the two sideways walls (opposite normals)
            sides.sort(key=off)
            if off(sides[1]) - off(sides[0]) < 15:               # about as good: the one toward the paper
                sides.sort(key=lambda v: -float(v @ to_paper))
            nrm = sides[0]
        else:
            want = {"right": np.array([0.0, -1.0]), "left": np.array([0.0, 1.0]), "far": rad, "near": -rad}[a.rim_side]
            nrm = max(normals, key=lambda v: float(v @ want))
        print(f"   rim square: centre ({sq_c[0]:.1f}, {sq_c[1]:.1f}) side {side_len:.1f} cm (cylinder fit said "
              f"({wx:.1f}, {wy:.1f})); pinching the {a.rim_side} wall, outward normal "
              f"{math.degrees(math.atan2(nrm[1], nrm[0])):.0f} deg (radial {math.degrees(math.atan2(rad[1], rad[0])):.0f})")
        along = np.array([-nrm[1], nrm[0]])
        if along @ rad < 0:
            along = -along                                  # along the wall, away from the robot
        Pxy = sq_c + nrm * a.rim_mid + along * a.rim_along  # gripper centre (taught offset from the rim centre)
        g2 = a.rim_gap / 2
        hp = a.rim_z
        pg_ = pitch_for(Pxy[0], Pxy[1], [PL + hp], near=a.rim_pitch)
        pr = math.radians(pg_)
        f = np.array([Pxy[0], Pxy[1], 0.0]) / math.hypot(*Pxy)
        ax3 = np.array([math.cos(pr) * f[0], math.cos(pr) * f[1], -math.sin(pr)])
        r0 = np.array([-f[1], f[0], 0.0])                   # closing line at roll 90 (horizontal, tangential)
        cands = []
        for th in range(-90, 181):                          # roll = 90 + th, servo range 0..270
            t = math.radians(th)
            cd = math.cos(t) * r0 + math.sin(t) * np.cross(ax3, r0)
            if cd[:2] @ nrm < 0:
                cd = -cd                                    # cd: towards the OUTER finger
            hz = cd[:2] / (np.linalg.norm(cd[:2]) + 1e-9)
            diff = math.degrees(math.acos(max(-1.0, min(1.0, float(hz @ nrm)))))
            cands.append((diff, th, cd))
        diff, th, cd = min(cands, key=lambda c_: c_[0])
        keep = next(c_ for c_ in cands if c_[1] == 0)
        if keep[0] < 15:                                   # taught: the wrist stays at 90 when the wall is ~sideways
            diff, th, cd = keep
        outer_z, inner_z = hp + cd[2] * g2, hp - cd[2] * g2
        # 2026-12-14 15:51: a square Yoplait turned ~45 deg -> the wrist rolls to close square on the wall, the finger
        # line tilts and the inner finger came to 0.1 cm (refused 3 times, the arm never moved). The same rule
        # everywhere: slide the pinch height up / down until both fingers fit between the bottom and the rim
        lo_, hi_ = 0.6 - min(outer_z, inner_z), (H - 1.1) - max(outer_z, inner_z)     # 0.1 cm spare each side
        if lo_ > 0 and lo_ <= hi_:
            hp += lo_
            print(f"   finger line tilted: pinch {lo_:.1f} cm higher so the lower finger clears the bottom")
        elif hi_ < 0 and lo_ <= hi_:
            hp += hi_
            print(f"   finger line tilted: pinch {-hi_:.1f} cm lower so the upper finger stays under the rim")
        if lo_ > 0 or hi_ < 0:
            pg_ = pitch_for(Pxy[0], Pxy[1], [PL + hp], near=a.rim_pitch)
            outer_z, inner_z = hp + cd[2] * g2, hp - cd[2] * g2
        if outer_z > H - 1.0 or inner_z < 0.5:
            raise SystemExit(f"rim grasp: fingers at {outer_z:.1f} / {inner_z:.1f} cm - would hit the rim or the bottom")
        best = (hp, pg_, th, cd, diff, outer_z, inner_z)
        hp, pg, th, cd, diff, outer_z, inner_z = best
        ROLL = 90 + th
        a.tip_past = float((Pxy - sq_c) @ rad)              # radial offset tip -> cup axis (for the drop)
        a.tip_side = float((Pxy - sq_c) @ tang) if big is not None else 0.0   # big tub: axis ~5 cm to the side
        wx, wy = Pxy
        zg = PL + hp
        zh = PL + H + 4.0
        hx, hy, zh, ph = hover_for(wx, wy, zh, pg, zh_min=Z0 + H + 1.5)
        OPEN = a.open if a.open is not None else 30
        print(f"   gripper centre on the wall middle ({wx:.1f}, {wy:.1f}) {hp:.1f} cm above the plate, pitch {pg} "
              f"(hover {ph}), wrist roll {ROLL} (closing {diff:.0f} deg off the wall normal); outer finger at "
              f"{outer_z:.1f} cm (rim at {H:.1f}), inner finger at {inner_z:.1f} cm inside")
        if a.dry:
            return
        slow_to(pose(hx, hy, zh, ph, OPEN))
        print("1. above the wall")
        z, pp = descend(wx, wy, zh, ph, zg, pg, OPEN, blend=0.4, frm=(hx, hy))
        wx, wy = DESC_XY
    elif upright:
        # taught pose (episode 'dd'): fingers slanted down at ~60 deg straddle the standing bottle, tip 3.7 cm
        # beyond its axis and 2.6 cm above the plate -> the gripper axis crosses the bottle near its top.
        # Approach: straight down above that tip point at the same pitch (tips stay outside the bottle footprint).
        # keep the TAUGHT GEOMETRY, not the taught numbers: in the demo the gripper axis crossed the bottle
        # axis at 2.6 + 3.7 * tan(59.5) = 9.0 cm (= the bottle's top). Close to the base the pitch must be
        # steeper, so the tip goes less far past the axis (fixed 3.7 cm at 67.5 deg only caught the rim).
        # 2026-12-12 (user: "어느 위치든 항상 같은 방식"): the near-base demo fallback, the per-object "closer than r 15"
        # offsets and --pull are gone. ONE geometry: the gripper point GRIP_IN back from the open fingertip sits on
        # the object axis at grip_h; only the pitch depends on the place (the reachable pitch nearest the preferred
        # one) and the fingertip follows from it (steeper near the base -> tip less far past the axis and lower).
        box_roll = None
        pg = a.pitch
        inw = float(a.inward or 0.0)                 # same shift at every place (radial, toward the robot)
        for _ in range(6):
            past = GRIP_IN * math.cos(math.radians(pg)) - inw
            tz = a.grip_h - GRIP_IN * math.sin(math.radians(pg))
            tx, ty = rad * (r_obj + past)
            pg = pitch_for(tx, ty, [PL_REAL + tz], near=pg)
        past = GRIP_IN * math.cos(math.radians(pg)) - inw
        if inw:
            print(f"   whole grasp {inw:.1f} cm closer to the robot (tip {past:.1f} cm past the axis)")
        a.tip_z = grip = a.grip_h - GRIP_IN * math.sin(math.radians(pg))
        zg = PL_REAL + a.tip_z                       # heights from the REAL plate (plate_map), not the old flat Z0
        a.tip_past = past                            # also used for the drop offset (axis = tip - past)
        tx, ty = rad * (r_obj + past)
        if getattr(a, "box", False) and LAST.get("box_dims") is not None:
            # user 2026-12-12: "몸통을 잡을 수 있는 위치는 그렇게 잡아야 해 ... 사선으로 해서 몸통을 잡아도 되는데" - the top
            # 1-2 cm grip was shaky. ONE rule at every place: the fingertips go BOX_TIP_BEYOND past the far face (user
            # 2026-12-10), the gripper slanted at a reachable pitch, and as DEEP as the gripper allows: the palm
            # (FINGER_IN back from the open tip, where the fingers start) must stay above the carton's top while it is
            # over the carton; the closed tips stay above the plate. Aimed at the middle of the fingers on the middle
            # of the carton; where the palm would hit the top, the deepest grip that clears it.
            nd0 = LAST["box"][1]
            nl0, wl0, bh0 = LAST["box_dims"]
            ext = nl0 / 2 * abs(float(nd0 @ rad)) + wl0 / 2 * abs(float(np.array([-nd0[1], nd0[0]]) @ rad))
            # user 2026-12-12 23:xx: "너무 깊이 가서 잡는 경향 ... 살짝 로봇 쪽으로 오게". The log agrees: with the tips
            # past the far CORNER (ext + 0.2, up to 3-5 cm past the axis) 7 of 29 standing cartons came up empty at the
            # plate's side edges; with the taught ~1.7 cm (12-10) 16 of 17 held. Now: the tips just inside the far face
            # on the line through the axis (cen), and never so far that the gripper point passes the axis.
            wd_ = np.array([-nd0[1], nd0[0]])
            cen = min(nl0 / 2 / max(abs(float(nd0 @ rad)), 1e-6), wl0 / 2 / max(abs(float(wd_ @ rad)), 1e-6))
            xt = max(0.5, min(GRIP_IN * math.cos(math.radians(pg)), cen + BOX_TIP_BEYOND))
            rt = r_obj + xt
            # user 2026-12-12: "좁은 쪽을 잡는 게 유리할 때하고 넓은 쪽을 잡는 게 유리할 때를 나눠야 ... 로봇팔 각도 상 잡을
            # 수 있는 방향으로". Slanted, the wrist turn cannot put the closing line along every direction: for each
            # pitch both squeezes are tried (narrow side: line along nd, wide side: along wd, only if the open
            # fingers have 0.3 cm room on each side) and the one whose closing line meets the faces squarest wins.
            wd0 = np.array([-nd0[1], nd0[0]])
            sides = [("narrow", nl0, nd0), ("wide", wl0, wd0)]
            txy = rad * rt
            roll_c = {}

            def side_for(q):
                if q not in roll_c:
                    opts = []
                    for nm, wdt, ln in sides:
                        th_, df_ = roll_3d(txy[0], txy[1], q, ln)
                        opts.append((df_ + (3.0 if nm == "wide" else 0.0), th_, df_, nm, wdt))   # tie -> narrow
                    roll_c[q] = min(opts)
                return roll_c[q]
            best = None
            for zz in np.arange(0.0, bh0 + 1.01, 0.25):         # tip height above the real plate, deepest first
                for q in range(25, 81):
                    if reach_pitch(rt, PL_REAL + zz, q, pmin=q, pmax=q) is None:
                        continue
                    cq, sq_ = math.cos(math.radians(q)), math.sin(math.radians(q))
                    _k, th_, df_, nm, wdt = side_for(q)
                    if df_ > BOX_MAX_ROLL_OFF:                  # the fingers would close askew on the faces
                        continue
                    if (GAP - wdt / max(0.2, math.cos(math.radians(df_)))) / 2 < FINGER_SIDE_CLEAR:
                        continue                                # does not fit between the open fingers
                    if zz - closed_lift(wdt, q) < TIP_MIN_UP:    # closed tips would reach the plate
                        continue
                    xp, zp = xt - FINGER_IN * cq, zz + FINGER_IN * sq_   # palm, relative to the carton axis
                    if xp > -ext - PALM_CLEAR and zp < bh0 + PALM_CLEAR:
                        continue                                # palm over the carton and not above its top
                    mid = zz + FINGER_IN / 2 * sq_               # height of the middle of the fingers
                    if mid > BODY_MAX_FRAC * bh0:                # not the body: then the taught top grip instead
                        continue
                    sc = abs(mid - (bh0 / 2 + BODY_UP)) + 0.02 * abs(q - a.pitch) + 0.05 * df_
                    if best is None or sc < best[0]:
                        best = (sc, zz, q, mid, xp, zp, th_, df_, nm, wdt)
            if best is None:
                # user 2026-12-12: "그것도 안되면 우리가 원래 잡던 위쪽으로 해서 잡는 게 되어야지"
                print(f"   box: the body cannot be gripped here (palm would hit the top / out of reach) -> the taught "
                      f"TOP grip: tip {xt:.1f} cm past the axis (far face on the axis line {cen:.1f}, corner {ext:.1f}), "
                      f"{a.tip_z:.1f} cm up")
                past = xt
                a.tip_past = past
                # user 2026-12-14: the top grip closed on nothing twice (r 22.3, pitch 47, tip 11.3 on the 11.9 cm
                # Picnic - only 0.6 cm below its top) -> the fingertips go TOP_DOWN lower (Picnic: ~9.5 cm up)
                a.tip_z -= TOP_DOWN
                grip = a.tip_z
                zg = PL_REAL + a.tip_z
                print(f"   top grip {TOP_DOWN} cm lower: tip {a.tip_z:.1f} cm up (top {bh0:.1f})")
                tx, ty = rad * (r_obj + past)
                pg = pitch_for(tx, ty, [zg], near=pg)
            else:
                _sc, zz, q, mid, xp, zp, th_, df_, nm, wdt = best
                box_roll = (th_, df_, f"{nm} ({wdt:.1f} cm)")
                past, pg = xt + BODY_DEEPER, float(q)
                a.tip_past, a.tip_z, grip = past, float(zz), float(zz)
                zg = PL_REAL + a.tip_z
                tx, ty = rad * (r_obj + past)
                pg = float(pitch_for(tx, ty, [zg], near=pg))      # 0.5 cm further out: nearest reachable pitch
                print(f"   box {nl0:.1f} x {wl0:.1f} x {bh0:.1f}: squeeze the {nm} side ({wdt:.1f} cm, closing line "
                      f"{df_:.0f} deg off its faces, wrist {90 + th_}); BODY grip - tip {past:.1f} cm past the axis (+{BODY_DEEPER} "
                      f"deeper; far face {cen:.1f}), {zz:.1f} cm above the plate, pitch {pg:.0f}; middle of the fingers {mid:.1f} cm up "
                      f"(aim {bh0 / 2 + BODY_UP:.1f} = carton middle {bh0 / 2:.1f} + {BODY_UP}); palm {xp:+.1f} cm from the axis, {zp:.1f} cm up (top {bh0:.1f})")
        if box_roll is not None:                       # chosen with the body grip above (side + wrist turn)
            ROLL = 90 + box_roll[0]
            print(f"   box: wrist roll {ROLL} -> fingers close across the {box_roll[2]} side ({box_roll[1]:.0f} deg off its faces)")
        elif getattr(a, "box", False) and LAST.get("box_dims") is not None:   # measured box: squeeze its narrow side
            nd, _iou = LAST["box"][1], LAST["box"][2]
            nlen, wlen, _h = LAST["box_dims"]
            wd = np.array([-nd[1], nd[0]])
            # TOP grip exactly as taught and used so far (user: "원래 잡던 위쪽으로")
            # side: the smaller wrist turn among the sides that fit between the open fingers, exact width (15:51: a 5.8 side
            # of a 4.8 x 5.8 carton had no room; 23:06: a 4.8 side at r 22 too little)
            th, diff, nm_, w_ = box_side(tx, ty, pg, nd, nlen, wlen, GAP)
            side = f"{nm_} side ({w_:.1f} cm across the slanted fingers, {(GAP - w_) / 2:.1f} cm room a side)"
            ROLL = 90 + th
            print(f"   box: wrist roll {ROLL} -> fingers close across the {side} side ({diff:.0f} deg off its faces)")
        elif getattr(a, "box", False):                 # standing box: turn the wrist to its faces
            be = box_base_edge() if LAST.get("box") is None else (LAST["box"][1], 4.8, LAST["box"][0])
            if be is None:
                print("   box: base edge not found in the outline - wrist left at 90")
            else:
                e_, L_, bc_ = be
                n_ = np.array([-e_[1], e_[0]])
                long_edge = abs(L_ - 4.8) <= abs(L_ - 3.8)
                narrow, wide = (n_, e_) if long_edge else (e_, n_)     # closing line that squeezes the 3.8 side
                th, diff = roll_for(tx, ty, pg, narrow)
                side = "narrow (3.8 cm)"
                if abs(th) > 70:                         # too much wrist turn: squeeze the 4.8 side instead
                    th, diff = roll_for(tx, ty, pg, wide)
                    side = "wide (4.8 cm)"
                ROLL = 90 + th
                print(f"   box: near base edge {L_:.1f} cm along {math.degrees(math.atan2(e_[1], e_[0])) % 180:.0f} deg, "
                      f"base centre ({bc_[0]:.1f}, {bc_[1]:.1f}); wrist roll {ROLL} -> fingers close across the "
                      f"{side} side ({diff:.0f} deg off its faces)")
        zh = Z0 + max(H + 3.0, 10.6)                 # 10.6 = the 2026-11-26 demo's hover (tip 2.6 + 8)
        hx, hy, zh, ph = hover_for(tx, ty, zh, pg, zh_min=Z0 + H + 1.0)
        print(f"   tip {a.tip_past:.1f} cm past the axis: r {r_obj + a.tip_past:.1f}, {a.tip_z:.1f} cm above the plate, pitch {pg} (hover {ph}); "
              f"gripper point {a.tip_past - GRIP_IN * math.cos(math.radians(pg)):+.1f} cm from the axis, {a.grip_h:.1f} cm up")
        OPEN = a.open if a.open is not None else 30
        if a.dry:
            print(f"   gripper tip at ({tx:.1f}, {ty:.1f}); object axis ({rad[0] * r_obj:.1f}, {rad[1] * r_obj:.1f})")
            return
        wx, wy = tx, ty
        slow_to(pose(hx, hy, zh, ph, OPEN))
        print(f"1. above the bottle, gripper open ({OPEN})")
        z, pp = descend(wx, wy, zh, ph, zg, pg, OPEN, blend=0.3, frm=(hx, hy))
        wx, wy = DESC_XY
    elif tall:
        # approach horizontally along the radial line at grip height: from 9 cm short to 1.5 cm past the centre
        # object sits inside the fingers, not at the tips (side_past: taught tip position beyond the object axis)
        re = r_obj + (a.side_past if a.side_past is not None else max(1.5, a.inset))
        pp = rs = None
        way = None                                    # [(r, pitch)] of a taught side approach (pitch varies)
        if a.side_pitch is not None:
            # TAUGHT end pose (side_past / grip_z / side_pitch). At this low height one fixed pitch does not cover
            # the way in (2026-11-30: constant-pitch approach only existed for r >= 22), so walk BACK from the end
            # point toward the robot, each step with the reachable pitch nearest the previous one: the gripper
            # comes in steeper and levels out to the taught pose as it reaches the object.
            way, q, rr_ = [], a.side_pitch, re
            while rr_ >= r_obj - 9.0 - 1e-6:
                qq = reach_pitch(rr_, zg, q)
                if qq is None or (way and abs(qq - q) > 10):
                    break
                way.append((float(rr_), qq))
                q, rr_ = qq, rr_ - 0.8
            way.reverse()
            # the open fingertips must start clear of the object's near face (>= 4.4 cm before its axis)
            if not way or way[0][0] > r_obj - 4.4:
                raise SystemExit("side approach not reachable at this distance (too close to the base for the "
                                 "taught side grasp)")
            rs, pp = way[0]
            print(f"   approach from r {rs:.1f} (pitch {pp:.0f}) to r {re:.1f} (pitch {way[-1][1]:.0f}; taught "
                  f"{a.side_pitch:.0f}), fingertip {zg - Z0:.1f} cm above the plate")
        else:
            for rs_ in np.arange(r_obj - 9.0, r_obj - 2.4, 0.5):        # longest straight approach that one pitch covers
                for pc_ in range(60, -16, -1):
                    if all(tryik(rr, zg, pc_) is not None for rr in np.linspace(rs_, re, 8)) and \
                            tryik(rs_, zg + 3, pc_) is not None:
                        pp, rs = pc_, float(rs_)
                        break
                if pp is not None:
                    break
            if pp is None:
                raise SystemExit("side approach not reachable at this distance")
            print(f"   approach from r {rs:.1f} to {re:.1f} at pitch {pp}")
        sx, sy = rad * rs
        if a.dry:
            ex, ey = rad * re
            print(f"   gripper tip ends at ({ex:.1f}, {ey:.1f}); object axis ({rad[0] * r_obj:.1f}, {rad[1] * r_obj:.1f})")
            return
        OPEN = a.open if a.open is not None else 20
        lead = next((dz for dz in (3.0, 2.0, 1.0, 0.0) if tryik(rs, zg + dz, pp) is not None), 0.0)
        slow_to(pose(sx, sy, zg + lead, pp, OPEN))
        if lead:
            send(pose(sx, sy, zg, pp, OPEN), 450, extra=0.1)
        print(f"1. in front of the object at grip height (pitch {pp}), gripper wide open")
        if way is not None:
            k = glide([pose(*(rad * r_), zg, q_, OPEN) for r_, q_ in way[1:]], 170 * len(way[1:]))
            rr, pp = way[k]
            rrs = way[1:]
        else:
            rrs = list(np.arange(rs + 0.8, re, 0.8)) + [re]
            k = glide([pose(*(rad * rr_), zg, pp, OPEN) for rr_ in rrs], 160 * len(rrs))
            rr = rrs[k - 1] if k else rs
        if k < len(rrs):
            print("   contact while approaching at r", round(rr, 1))
        wx, wy = rad * rr
        z = zg
    else:
        zh = Z0 + H + 3
        pg = pitch_for(wx, wy, [zg])                   # grasp pitch (steepest reachable at the grip height)
        # hold the object INSIDE the fingers, not at their tips: push the fingertip `inset` cm further along
        # the gripper axis (further out and lower) so the object sits between the finger pads
        for _ in range(3):
            ca, sa = math.cos(math.radians(pg)), math.sin(math.radians(pg))
            # user 2026-12-10 14:31: the ball was held by its ROBOT-SIDE end ("로봇 쪽 끝", wobbly) -> the whole grip
            # moves BALL_OUT cm away from the robot so the fingers close on the middle of the ball
            tip_r = r_obj + a.inset * ca + (BALL_OUT if sphere_obj else 0.0)
            # user 2026-12-07: the paper ball was also gripped too high - for the ball aim 1 cm BELOW the plate
            # and let the plate contact stop the descent (then ease off 0.3 cm)
            # (with the plate map: the ball's fingertips 0.4 cm above the REAL plate, no pressing)
            # 2026-12-07 closed-gripper touches: the fingertips come ~2 cm further out (lower) while closing on the
            # ball -> start that much higher so the CLOSED fingers end 0.4 above the plate (they scoop down)
            tip_z = (PL + 0.4 + closed_lift(H, pg)) if sphere_obj else max(PL + 0.5, zg - a.inset * sa)
            tx, ty = rad * tip_r
            pg = pitch_for(tx, ty, [tip_z], near=pg)
        print(f"   fingertip {a.inset:.1f} cm past the object centre{f' (+{BALL_OUT:.1f} away from the robot)' if sphere_obj else ''}: tip at r {tip_r:.1f}, "
              f"{tip_z - (PL_REAL if sphere_obj else Z0):.1f} cm above the plate (open; closed "
              f"{tip_z - (PL_REAL if sphere_obj else Z0) - (closed_lift(H, pg) if sphere_obj else 0):.1f})")
        wx, wy, zg = tx, ty, tip_z
        # hover pitch can differ close to the base; very close (r < ~13) the arm cannot get above the object at
        # all -> hover further out and come down at a slant (hover_for / descent_path)
        hx, hy, zh, ph = hover_for(wx, wy, zh, pg, zh_min=Z0 + H + 1.5)
        OPEN = 6 if a.soft else (a.open if a.open is not None else 30)
        slow_to(pose(hx, hy, zh, ph, OPEN))
        print(f"1. above the object (pitch {ph} -> {pg} at the grip), gripper open ({OPEN})")
        z, pp = descend(wx, wy, zh, ph, zg, pg, OPEN, blend=0.3, frm=(hx, hy))
        wx, wy = DESC_XY
        if z > zg + 0.05:                            # stopped early on the plate / object: clear it, ease off 0.3
            rq("/stop")
            z += 0.3
            pp = pitch_for(wx, wy, [z], near=pp)
            send(pose(wx, wy, z, pp, OPEN), 200, extra=0.05)
            print(f"   reached fingertip {z - Z0:.1f} cm (model) above the plate")
    time.sleep(0.2)
    if a.snap or rim:   # 2026-12-14: rim misses were not understood -> always a photo just before closing
        d_ = urllib.request.urlopen(f"http://{PI}:8090/external_full.jpg", timeout=10).read()
        open(os.path.join(HERE, "cam_ref", "pre_close.jpg"), "wb").write(d_)
        print(f"   photo before closing saved; servos {[round(v, 1) for v in get()['servos']]}")
    if rim:             # Yoplait standing: pinching ONE thin wall needs a FULL close (a light grip slipped,
        GRIP = 170      # 2026-11-26); the fingers almost meet, so the servo is not stalled hard
        # user 2026-12-14 15:53: "집고 힘을 그 상태 그대로 움직여서 제대로 못 옮기는데 ... 힘 준 상태로 움직여야" - the
        # wall was held at the Pi's default reading + 5 for the carry. Now seated and held at CARRY_HOLD (+8, the
        # carton value that stayed quiet on 12-14) and topped up once after the lift (below)
        # user 2026-12-14 15:58: "그리퍼를 끝까지 닫고 그 힘을 유지하도록 해 근데 모터 갈리는 소리는 안나게" -> close to
        # GRIP_FULL (fingers really meet); blocked earlier by the wall -> held at reading + CARRY_HOLD (quiet)
        GRIP = gentle_close(lambda gv: pose(wx, wy, z, pp, gv), OPEN, GRIP_FULL, CARRY_HOLD, hold=CARRY_HOLD)
        print(f"   closed on the cup wall; gripper reads {get()['servos'][5]:.1f}")
    elif not a.soft:    # ALWAYS stop at contact + squeeze: a blind full close stalls the servo, gears grind
        # user 2026-12-14 "피크닉 집을 때 모터 갈리는 소리": a carton was seated with +10 (SQUEEZE_FIRM) for 0.3 s and then
        # held at +8 (CARTON_HOLD) - seat it straight at the hold value (no brief +10 overshoot)
        box_ = getattr(a, "box", False)
        GRIP = gentle_close(lambda gv: pose(wx, wy, z, pp, gv), OPEN, GRIP_FULL,
                            a.squeeze if a.squeeze is not None else CARRY_HOLD,
                            hold=CARRY_HOLD)   # every rigid object carried at +8 (was +5 except cartons)
    else:
        GRIP = gentle_close(lambda gv: pose(wx, wy, z, pp, gv), OPEN, 172, SQUEEZE_FIRM)
        send(pose(wx, wy, z, pp, GRIP), 650, extra=0.15)
    g = get()["servos"][5]
    print(f"2. closed: gripper reads {g:.1f} (empty would be ~170)")
    if g < 60 and GRIP > 100:   # the gripper did not close at all (lost command): re-send once, read again
        send(pose(wx, wy, z, pp, GRIP), 500, extra=0.3)
        g = get()["servos"][5]
        print(f"   gripper was still open - closed again: reads {g:.1f}")
    if (not rim and g > 165) or g < 60:     # closed on nothing? (2026-11-27: a Yakult was missed)
        # user 2026-12-14: no aborting on a "was it gripped" judgement - carry it to the paper and set it down
        # anyway; if it was a miss the object is still on the plate and the next round picks it again
        print("   gripper reads like empty - carrying on to the paper anyway (no mid-way judging)")
    held = z - PL_REAL                               # fingertip height above the object's bottom (real plate)
    zt = Z0 + max(held, 0.8)                         # set-down: object bottom on the paper (never below it)
    # drop point on the paper where the set-down pitch stays close to the grasp pitch (keeps the object upright)
    pc, u, inner, outer = paper
    best = None
    # 2026-11-27: the blue paper slid 1.7 cm outward -> "inner + 4 .. r 29" was EMPTY and the run ended holding the
    # ball. Release point only has to be over the paper: try from 2 cm inside its inner edge, plus r = MAX_DROP_R.
    cands = list(np.linspace(inner + 2, max(inner + 2, outer - 4), 25)) + [MAX_DROP_R]
    for rr in cands:
        q = u * rr
        if math.hypot(*q) > MAX_DROP_R + 1 or rr < inner + 1.5:
            continue
        try:
            pq = pitch_for(q[0], q[1], [zt + 0.6, zt - 0.6], near=pp)
        except SystemExit:
            continue
        score = abs(pq - pp) + 0.3 * float(np.linalg.norm(q - pc))
        if best is None or score < best[0]:
            best = (score, q, pq)
    if best is None:
        raise SystemExit("no reachable spot on the paper")
    dx, dy = best[1]
    if upright:                                      # the bottle axis is tip_past behind the tip
        ud = np.array([dx, dy]) / math.hypot(dx, dy)
        dx, dy = np.array([dx, dy]) + ud * a.tip_past + np.array([-ud[1], ud[0]]) * getattr(a, "tip_side", 0.0)
    elif not tall and not a.soft and a.inset > 0:      # the object hangs `inset` behind the tip: move the tip out
        ud = np.array([dx, dy]) / math.hypot(dx, dy)
        dx, dy = np.array([dx, dy]) + ud * a.inset * math.cos(math.radians(best[2]))
    zt = plate_at(dx, dy) + max(held, 0.8)           # set-down on the real plate under the drop point
    pd = pitch_for(dx, dy, [zt + 0.6], near=best[2])
    print(f"   drop at ({dx:.1f}, {dy:.1f}) on the paper, pitch {pd} (grasp pitch {pp})")
    # CARRY HIGH (user 2026-11-30: a low carry knocks the other objects over). In the arm's vertical plane: up
    # (and toward the carry radius) -> turn the base at the carry point -> out / down over the paper. Objects that
    # must stay upright (bottle, cup, tall side grasp) are tilted at most 30 deg, the others down to CARRY_PMIN.
    a0, a1 = math.atan2(wy, wx), math.atan2(dy, dx)
    r0, r1 = math.hypot(wx, wy), math.hypot(dx, dy)
    pmin = max(CARRY_PMIN, pp - 30.0) if (upright or rim or tall) else CARRY_PMIN
    rc = min(21.0, max(15.0, (r0 + r1) / 2))
    # 2026-12-07: the paper ball was carried with its bottom ~13 cm up across 114 deg of the plate and a standing
    # Picnic (11.9) was knocked over ("순서 이상하게 해서 막 치던데") -> as high as the arm reaches (like bag_pick)
    z_want = zmax_at(rc, pmin)
    time.sleep(0.05)                                 # the Pi already confirmed the hold (/api/grip)
    up = carry_profile(r0, z, pp, rc, z_want, pmin, straight=6.0)
    glide([pose(rr * math.cos(a0), rr * math.sin(a0), zz, q, GRIP) for rr, zz, q in up], 220 * len(up))
    rc, zc, pcar = up[-1]
    # user 2026-12-14 "힘 준 상태로 움직여야 ... 소리 안 나게": once lifted the object hangs in the fingers and a thin
    # wall / soft carton gives way a little, so the command - reading gap (= the grip force) shrinks below the hold.
    # ONE top-up back to reading + CARRY_HOLD (never more than that: a larger lasting gap is what ground)
    # 16:50 Yakult: held at 121.4 / command 129.4, the soft bottle then gave way to 128.4 (gap 1.0 = almost no
    # grip); one top-up to 136.4 and it gave way again to 132.8 (gap 3.6). User: "집게 힘을 강하게 ... 모터 갈리는 소리
    # 안나게" -> up to 3 top-ups, each only back to reading + CARRY_HOLD (the quiet gap), and the fingers never more
    # than TOPUP_MAX past where they first touched (a soft bottle must not be crushed)
    if not a.soft and GRIP < GRIP_FULL:
        try:
            for k_ in range(3):
                g_ = float(get()["servos"][5])
                if not (60 < g_ < GRIP_FULL - 3 and GRIP - g_ < CARRY_HOLD - 1.5 and g_ < g + TOPUP_MAX):
                    break
                GRIP = min(GRIP_FULL, g_ + CARRY_HOLD, g + TOPUP_MAX + CARRY_HOLD)
                send(pose(rc * math.cos(a0), rc * math.sin(a0), zc, pcar, GRIP), 250, extra=0.05)
                print(f"   grip topped up ({k_ + 1}): fingers at {g_:.1f} -> command {GRIP:.1f} (+{GRIP - g_:.1f})")
                time.sleep(0.25)
        except Exception as e:                       # noqa: BLE001 - a missed top-up must not stop the carry
            print(f"   grip top-up skipped ({e.__class__.__name__})")
    print(f"3. lifted: fingertip {zc - Z0:.1f} cm above the plate (object bottom ~{zc - Z0 - held:.1f}), "
          f"pitch {pp} -> {pcar}, r {r0:.1f} -> {rc:.1f}")
    send(pose(rc * math.cos(a1), rc * math.sin(a1), zc, pcar, GRIP),
         max(700, 16 * abs(math.degrees(a1 - a0))), extra=0.1, tries=4)
    print("4. turned toward the target paper")
    down = carry_profile(r1, zt + 0.6, pd, rc, zc, pmin, straight=DOWN_STRAIGHT)[::-1][1:] + [(r1, zt + 0.6, pd)]
    dpts = [pose(rr * math.cos(a1), rr * math.sin(a1), zz, q, GRIP) for rr, zz, q in down]
    # a glide cut short (the server refused a point / reported a contact in the air) must NOT run on into the
    # release: the gripper then opened half way to the paper. Clear it and go on from where it stopped; if the
    # arm still is not over the paper, stop (safe_abort lowers the object where it is and folds back).
    k_ = glide(dpts, 200 * len(dpts))
    for _ in range(2):
        if k_ >= len(dpts):
            break
        rq("/stop")
        time.sleep(0.3)
        dpts = dpts[k_:]
        k_ = glide(dpts, 260 * len(dpts))
    if k_ < len(dpts):
        raise SystemExit("could not reach the paper with the object - stopped")
    p = pd
    zz, pts, zs = zt + 0.6, [], []
    while zz > zt - 0.6 + 1e-6:                      # last 1.2 cm slowly: stops when the object touches
        zz -= 0.3
        p = pitch_for(dx, dy, [zz], near=p)
        pts.append(pose(dx, dy, zz, p, GRIP))
        zs.append(zz)
    k = glide(pts, 200 * len(pts))
    zz = zs[k - 1] if k else zt + 0.6
    time.sleep(0.05)
    # open FULLY again (user 2026-12-07: opening only 40 deg left the object stuck between the fingers - it came up
    # with the arm and was dropped / swung into the others), then a short pause so it is free before rising
    rel = OPEN if not tall else 20
    send(pose(dx, dy, zz, p, rel), 500, extra=0.2)
    print(f"5. set down on the paper (fingertip at model z {zz:.1f}) and released")
    if tall:                                         # side grasp: back off 2 cm (fingers off the object), then up
        rd_ = math.hypot(dx, dy)
        q = np.array([dx, dy]) / rd_ * (rd_ - 2)
        try:
            p = pitch_for(q[0], q[1], [zz], near=p)
            send(pose(q[0], q[1], zz, p, rel), 300, extra=0.05)
            dx, dy = q
        except SystemExit:
            pass
    rise_after_release(dx, dy, zz, p, lambda x_, y_, z_, q_: pose(x_, y_, z_, q_, rel))
    ROLL = 90
    arm_up()
    print("6. arm up")


if __name__ == "__main__":
    run_safely(main)
