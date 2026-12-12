#!/usr/bin/env python3
"""Scene analysis for the recycling task: find EVERY object on the plate in one external-camera photo,
measure it in robot centimetres and classify it (object type + pose), so the data-collection loop can
pick the nearest object and choose the matching taught grasp without a person.

The classes match the grasp presets (task ids of collect_server.TASKS):
  paper (ball), picnic_standing, picnic_lying, chocopie_front, chocopie_back, vinyl,
  yakult_standing, yakult_lying, yoplait_standing, yoplait_lying
Recycling colour: paper / picnic -> blue, chocopie / vinyl -> green, yakult / yoplait -> red.

v1 = hand-made rules on size / shape / colour features, tuned on the photos of 2026-11-26/27
(cam_ref/session_*.jpg). The saved labels later train a YOLO-seg model.
"""
import json
import math
import os

import cv2
import numpy as np

import camera_pose_check as C
import classes as K

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_HSV = {"blue": ((100, 120, 60), (135, 255, 255)), "green": ((60, 80, 60), (95, 255, 255)),
             "red": ((0, 120, 70), (10, 255, 255)), "red2": ((165, 120, 70), (180, 255, 255))}   # red paper ~ H 173
COLOUR_OF = {"paper": "blue", "picnic_standing": "blue", "picnic_lying": "blue",
             "chocopie_front": "green", "chocopie_back": "green", "vinyl": "green",
             "yakult_standing": "red", "yakult_lying": "red", "yoplait_standing": "red", "yoplait_lying": "red"}


def calib_from_image(img):
    """camera pose from the plate markers in THIS photo -> pixel->robot function (like camera_pose_check)"""
    dflt, K, D = C.load_default()
    found = C.detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    res = C.pose_robust(found, dflt["markers"]["corners_plate_cm"], K, D)   # 2 markers: turn-only (12-12)
    if res is None:
        return None
    rv, tv, err, used, _method = res
    R1, _ = cv2.Rodrigues(rv)
    link = dflt["plate_to_robot"]
    Mpr, tpr = np.array(link["R"]), np.array(link["t_cm"])
    R = R1 @ Mpr.T                                   # robot -> camera
    t = tv - R @ tpr
    cam = -R.T @ t

    def p2r(px, z):
        n = cv2.fisheye.undistortPoints(np.asarray(px, float).reshape(-1, 1, 2), K, D).reshape(-1, 2)
        rays = (R.T @ np.c_[n, np.ones(len(n))].T).T
        return cam[None, :2] + rays[:, :2] * ((z - cam[2]) / rays[:, 2])[:, None]
    # every plate marker's pixel corners, also the ones HIDDEN in this photo (2026-11-27: a Picnic lying on
    # marker 13 hid it -> no board quad -> the Picnic merged with the white table and was dropped as a "hand")
    proj = {}
    for mid, pc in dflt["markers"]["corners_plate_cm"].items():
        pc = np.asarray(pc, float).reshape(-1, 2 if np.asarray(pc).size == 8 else 3)
        pc3 = np.c_[pc, np.zeros(len(pc))] if pc.shape[1] == 2 else pc
        q = cv2.fisheye.projectPoints(pc3.reshape(-1, 1, 3), np.asarray(rv, float).reshape(3, 1),
                                      np.asarray(tv, float).reshape(3, 1), K, D)[0].reshape(-1, 2)
        proj[int(mid)] = q
    return {"p2r": p2r, "cam": cam, "K": K, "D": D, "rvec": cv2.Rodrigues(R)[0].ravel(), "tvec": t,
            "markers": [i for i in used], "found": found, "marker_px": proj}


def plate_region(hsv, roi=None):
    """the black plate: dark area as its CONVEX HULL (objects lying on it, even on its edge, are inside; the
    table around it is outside). With roi (the board around the 4 corner markers) only dark parts INSIDE it
    count, all big ones together: since the 2026-11-27 reboot the camera sees the whole room and the dark
    floor / chair was bigger than the plate -> 'biggest dark area' picked the room and lost half the plate."""
    dark = ((hsv[:, :, 2] < 85) & (hsv[:, :, 1] < 150)).astype(np.uint8) * 255
    if roi is not None:
        dark &= roi
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark)
    if n < 2:
        return np.zeros(dark.shape, np.uint8)
    if roi is None:
        keep = [1 + int(np.argmax(st[1:, 4]))]
    else:
        keep = [k for k in range(1, n) if st[k, 4] >= 20000]
    pts = np.vstack([max(cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
                         key=len).reshape(-1, 2) for k in keep])
    hull = np.zeros(dark.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(pts), 255)
    return hull


def split_touching(blob, min_frac=0.12, part_ok=None):
    """two objects that touch make one blob: split it where it is narrow (distance-transform peaks +
    watershed). A single object (also the vinyl bundle with its thin tails) stays one piece."""
    m = blob.astype(np.uint8)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    peaks = (dist > 0.55 * dist.max()).astype(np.uint8)
    n, lab = cv2.connectedComponents(peaks)
    sizes = [(lab == i).sum() for i in range(1, n)]
    if n - 1 < 2:
        return [blob]
    # watershed from the peak cores
    markers = np.zeros(m.shape, np.int32)
    for i in range(1, n):
        markers[lab == i] = i + 1
    markers[m == 0] = 1
    ws = cv2.watershed(cv2.cvtColor(m * 255, cv2.COLOR_GRAY2BGR), markers)
    parts = [(ws == i + 1) & blob for i in range(1, n)]
    parts = [q for q in parts if q.sum() > min_frac * blob.sum()]
    if len(parts) < 2 or (part_ok and not all(part_ok(q) for q in parts)):
        return [blob]                                # e.g. the vinyl's thin tails are not objects
    return parts


DEBUG = False


def colour_split(blob, hsv, part_ok, min_area=1500):
    """a red bag touching a white object (e.g. chocopie + vinyl) is one blob that the shape split misses
    (big bag, small neighbour). Cut off white parts that lie OUTSIDE the filled red body and have NO red
    print in them. (The beige half of the chocopie BACK carries red text, so it stays with the bag.)"""
    red = (((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 165)) & (hsv[:, :, 1] > 110) & (hsv[:, :, 2] > 70)) & blob
    n, lab, st, _ = cv2.connectedComponentsWithStats(red.astype(np.uint8))
    body = np.zeros(blob.shape, np.uint8)
    for k in range(1, n):
        if st[k, 4] >= 3000:
            cnt = max(cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
            cv2.drawContours(body, [cnt], -1, 1, -1)                 # filled red body (holes = white print)
    if body.sum() == 0:
        return [blob]
    rest = blob & ~(cv2.dilate(body, np.ones((9, 9), np.uint8)) > 0)
    rest = cv2.morphologyEx(rest.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)) > 0
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(rest.astype(np.uint8))
    cut = []
    for k in range(1, n2):
        comp = lab2 == k
        if st2[k, 4] < min_area:
            continue
        # the cut part must be COLOURLESS (white/grey vinyl): the Picnic's logo end is white too but has
        # sky-blue / yellow / green print, and it must stay with the carton (2026-11-27 it was cut off)
        colourful = float(((hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 60))[comp].mean())
        print(f"   colour_split part: area {st2[k, 4]}, red {red[comp].mean():.3f}, colourful {colourful:.3f}") if DEBUG else None
        if red[comp].mean() < 0.01 and colourful < 0.05 and part_ok(comp):
            cut.append(comp)
    if not cut:
        return [blob]
    keep = blob.copy()
    for comp in cut:
        keep &= ~(cv2.dilate(comp.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    return [keep] + cut


def fill_holes(m):
    m8 = m.astype(np.uint8)
    cnts = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    out = np.zeros_like(m8)
    cv2.drawContours(out, cnts, -1, 1, -1)
    return out > 0


def sky_components(hsv, papers_big, plate):
    """light-blue carton print (not the deep-blue paper), labelled ONCE per photo; only red-printed blobs
    (the Picnic) are grown with it (see grow_carton)"""
    h, s_, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    sky = ((h >= 85) & (h <= 112) & (s_ >= 35) & (s_ <= 200) & (v >= 120) & (papers_big == 0)).astype(np.uint8)
    sky = cv2.morphologyEx(sky, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(sky)
    return lab, [(k, st[k]) for k in range(1, n) if st[k, 4] >= 1500]


def grow_carton(blob, sky_cc, hsv):
    """a carton at the plate EDGE (2026-11-27: Picnic lying on marker 13) lost its sky-blue top - it was over
    the white table, outside the plate region - and its white ingredient panel became a hole. Add sky-blue
    print touching the blob (the light-blue carton colour, not the deep-blue paper), then fill holes."""
    lab, comps = sky_cc
    if not comps:
        return blob
    ys, xs = np.nonzero(blob)
    hh, ss, vv = hsv[ys, xs, 0], hsv[ys, xs, 1], hsv[ys, xs, 2]
    if np.mean(((hh < 12) | (hh > 165)) & (ss > 110) & (vv > 70)) < 0.15:
        return blob                                  # only the red-printed Picnic carton
    x0, y0, x1, y1 = xs.min() - 12, ys.min() - 12, xs.max() + 12, ys.max() + 12
    area = len(xs)
    cand = [(k, st) for k, st in comps if st[0] <= x1 and st[0] + st[2] >= x0 and st[1] <= y1 and st[1] + st[3] >= y0
            and st[4] < 4 * area]                    # bounding boxes overlap first (cheap)
    if not cand:
        return blob
    near = cv2.dilate(blob.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
    grown = blob.copy()
    for k, st in cand:
        comp = lab == k
        if (comp & near).any():
            grown |= comp
    if grown.sum() == area:
        return blob
    grown = cv2.morphologyEx(grown.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) > 0
    return fill_holes(grown)


def work_region(hsv, cal):
    """(plate, papers, papers_big): the plate area objects may lie on (dark plate hull within the 4 corner
    markers' board, markers blanked) and the 3 colour papers (big = dilated)"""
    H, W = hsv.shape[:2]
    allm = cal.get("marker_px", {})
    quad = [(cal["found"][i] if i in cal["found"] else allm[i]).mean(0) for i in (12, 13, 21, 19)
            if i in cal["found"] or i in allm]
    board = None
    if len(quad) == 4:                               # the board around the 4 corner markers (a bit larger)
        qd = np.array(quad)
        m = qd.mean(0)
        board = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(board, cv2.convexHull(((qd - m) * 1.25 + m).astype(np.int32)), 255)
    plate = plate_region(hsv, board)                 # dark plate searched INSIDE the board only
    if board is not None:
        plate &= board
    for q in cal["found"].values():
        c = q.mean(0)
        cv2.fillConvexPoly(plate, ((q - c) * 1.7 + c).astype(np.int32), 0)     # marker + white margin
    papers = np.zeros((H, W), np.uint8)
    for lo, hi in PAPER_HSV.values():
        m = cv2.morphologyEx(cv2.inRange(hsv, lo, hi), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        for k in range(1, n):
            if st[k, 4] > 60000:
                papers[lab == k] = 255
    papers = cv2.morphologyEx(papers, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    papers_big = cv2.dilate(papers, np.ones((15, 15), np.uint8))
    return plate, papers, papers_big


def find_objects(img, cal, min_area=1500):
    """every object blob on the plate (papers, markers, the table and hands excluded)"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, W = img.shape[:2]
    plate, papers, papers_big = work_region(hsv, cal)
    objm = (cv2.inRange(hsv, (0, 0, 110), (180, 255, 255)) | cv2.inRange(hsv, (0, 90, 60), (180, 255, 255))) & plate
    objm &= ~papers
    objm = cv2.morphologyEx(objm, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    objm = cv2.morphologyEx(objm, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(objm)
    sky_cc = sky_components(hsv, papers_big, plate)
    out = []
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if a < min_area or x <= 3 or y <= 3 or x + w >= W - 3 or y + h >= H - 3:
            continue
        def part_ok(q):                              # each piece must be object-sized (>= 14 cm2)
            cnt = max(cv2.findContours(q.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=len)
            G = cal["p2r"](cnt.reshape(-1, 2).astype(float), 1.5).astype(np.float32)
            return cv2.contourArea(G) >= 14.0
        pieces = [q for b in split_touching(lab == k, part_ok=part_ok) for q in colour_split(b, hsv, part_ok)]
        for blob in pieces:
            if blob.sum() < min_area:
                continue
            blob = grow_carton(blob, sky_cc, hsv)
            ys, xs = np.nonzero(blob)
            cpx = np.array([xs.mean(), ys.mean()])
            if np.mean(papers_big[blob] > 0) > 0.3:
                continue                                 # mostly on a colour paper = already sorted
            ring = ((cv2.dilate(blob.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0) & ~blob
                    & (papers_big == 0) & (plate > 0) & ~(objm > 0))
            if ring.sum() == 0 or np.mean(hsv[:, :, 2][ring] < 90) < 0.6:
                continue                                 # not lying on the dark plate (hand, arm)
            g = cal["p2r"](cpx[None], 0.0)[0]
            r = float(np.hypot(*g))
            if not 7.0 < r < 33.0:
                continue
            out.append({"mask": blob, "px": cpx, "xy0": g, "r": r})
    return out


def texture(img, blob):
    """surface roughness (mean |Laplacian| inside the outline): crumpled paper ~11.5-14, smooth
    translucent bottle 7.6-11.5, cup 5.6-9.5"""
    v = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(v, (3, 3), 0), cv2.CV_32F, ksize=3))
    inner = cv2.erode(blob.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    return float(np.mean(lap[inner])) if inner.sum() > 100 else 0.0


def features(img, obj, cal):
    blob = obj["mask"]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[:, :, 0][blob], hsv[:, :, 1][blob], hsv[:, :, 2][blob]
    cnt = max(cv2.findContours(blob.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
    G = cal["p2r"](cnt.reshape(-1, 2).astype(float), 1.5).astype(np.float32)
    area = float(cv2.contourArea(G))
    hull = float(cv2.contourArea(cv2.convexHull(G)))
    (cx, cy), (w, h), ang = cv2.minAreaRect(G)
    nadir = float(np.hypot(*(obj["xy0"] - cal["cam"][:2])))
    # a STANDING object leans away from the point under the camera in the image, so its outline is long
    # along that direction; lean = |cos| between the outline's long axis and that direction
    box = cv2.boxPoints(((cx, cy), (w, h), ang))
    e1, e2 = box[1] - box[0], box[2] - box[1]
    la = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
    la = la / (np.linalg.norm(la) + 1e-9)
    rv = obj["xy0"] - cal["cam"][:2]
    lean = float(abs(la @ (rv / (np.linalg.norm(rv) + 1e-9))))
    f = {
        "area": area, "short": min(w, h), "long": max(w, h), "elong": max(w, h) / max(0.1, min(w, h)),
        "solidity": area / max(1e-6, hull),
        "red": float(np.mean(((hh < 10) | (hh > 165)) & (ss > 100) & (vv > 70))),
        "sky": float(np.mean((hh > 85) & (hh < 110) & (ss > 70) & (vv > 120))),
        "white": float(np.mean((ss < 45) & (vv > 170))),
        "pale": float(np.mean((ss < 70) & (vv > 120) & (vv <= 210))),
        "sat": float(np.mean(ss)) / 255, "val": float(np.mean(vv)) / 255,
        "r": obj["r"], "nadir": nadir, "lean": lean, "texture": texture(img, blob),
    }
    f.update(boxiness(G))
    return f


def boxiness(G):
    """a RIGID BOX (Picnic carton) has an outline of a few STRAIGHT edges: approximate the convex hull (robot
    cm on the plate) by a polygon and measure how much of the real outline lies on its edges. A crumpled bag
    (chocopie, vinyl) has wavy / dented edges far from any straight line."""
    hull = cv2.convexHull(G)
    poly = cv2.approxPolyDP(hull, 0.6, True)
    nv = len(poly)
    d = np.array([abs(cv2.pointPolygonTest(poly, (float(x), float(y)), True)) for x, y in G[::3].reshape(-1, 2)])
    (_, _), (w, h), _ = cv2.minAreaRect(hull)
    rect = float(cv2.contourArea(hull)) / max(1e-6, w * h)      # box seen from above ~ 1, crumpled bag lower
    return {"nv": float(nv), "straight": float(np.mean(d < 0.45)), "rect": rect}


def classify(f):
    """v1 rules (see module doc). Returns (class, why)."""
    # measured medians (cm, fractions) on the 2026-11-26/27 photos:
    #   chocopie  red .50 sky .02 white .26(front) / beige half (back) | 9 x 12.4
    #   picnic    red .3-.5 sky .13 (lying, 7 x 13.5) / .39 (standing: the sky-blue top face)
    #   yakult    translucent: pale .4-.6, white .2-.5 | 4.5 x 4.6-6.2, area 16-21
    #   paper     white .84 pale .10 | 5.6 x 6.1, area 27, round
    #   yoplait   white .5-.9 | standing 7.6 x 7.7 area 55 / lying 6.4 x 7.4 area 33, solidity .87
    #   vinyl     white .85 | 4.8 x 12.4, solidity .79
    # the carton's sky-blue top comes with its red sides (red .26-.29); since the 2026-11-27 reboot the camera
    # colours shifted and a translucent Yakult looks light blue (sky .45, red 0) -> it is NOT a carton
    if f["sky"] > 0.25 and f["red"] > 0.1:
        return "picnic_standing", "big sky-blue top face"
    # Picnic = a RIGID BOX (user 2026-11-27: "직육면체니까 모양을 보고 인식해"): its convex outline fills its
    # min-area rectangle (rect .86-.99) and the short side is the 4.8 / 3.8 cm box (< 7.2 with perspective).
    # A flat chocopie bag is a rectangle too, but 7.4-9.7 wide; a crumpled one fills its rectangle poorly.
    # A face with little red (barcode / ingredient side, red .12-.2) is still the Picnic if box-shaped.
    box = f.get("rect", 0) > 0.85 and (f["short"] < 7.2 or f["red"] < 0.2)
    if f["red"] > 0.2 or (f["red"] > 0.12 and box):
        side = f["elong"] > 2.0 and f["solidity"] > 0.88 and f["white"] < 0.15     # narrow red side face up
        if f["sky"] > 0.06 or box or side:
            # STANDING far from the camera nadir: the 11.9 cm box is stretched ALONG the view (lean ~1) to
            # footprint + height * nadir / (camera 37.3 - 11.9) (2026-11-27: 17.9 predicted vs 17.0 seen);
            # lying ones differ by >= 2.2 cm or are not aligned with the view (lean .56-.91)
            stand_len = 4.8 + 11.9 * f["nadir"] / 25.4
            if f["sky"] > 0.05 and f["lean"] > 0.93 and abs(f["long"] - stand_len) < 1.5:
                return "picnic_standing", "box, stretched along the view like a standing 11.9 cm carton"
            return "picnic_lying", ("box-shaped red carton" if box else "red print + sky-blue, long carton")
        return ("chocopie_back" if f["white"] > 0.38 else "chocopie_front"), "red bag (beige half = back)"
    if f["long"] > 9.0 and f["elong"] > 1.8:
        return "vinyl", "white, long, irregular"
    if f["area"] < 40 and (f["texture"] > 12.0 or (f["white"] > 0.75 and f["pale"] < 0.3 and f["long"] < 6.6)):
        return "paper", "white, crumpled (rough surface)"
    # translucent bottle: area 16-21 (a lying Yoplait is 33-39 and opaque white .9 - 2026-11-27 it was taken
    # for a Yakult at area 38.7, white .91, pale .33)
    # a LYING Yakult is 4.5 wide but up to ~31 cm2 (2026-11-27: area 30.6, short 4.6, elong 1.8, pale .71);
    # a lying Yoplait is 6.4+ wide and squarish (elong ~1.1-1.25)
    trans = f["pale"] + (f["sky"] if f["red"] < 0.05 else 0.0)    # translucent, greyish or (new colours) bluish
    if trans > 0.3 and f["white"] < 0.85 and (f["area"] < 30 or (f["short"] < 5.5 and f["elong"] > 1.5)):
        if f["long"] > 6.8 and f["elong"] > 1.5 and not (f["lean"] > 0.85 and f["nadir"] > 8):
            return "yakult_lying", "translucent, elongated across the view"
        return "yakult_standing", "translucent; round, or long only along the view (leaning = standing)"
    if f["area"] > 45:
        return "yoplait_standing", "white, big square rim"
    if f["long"] > 6.6:
        return "yoplait_lying", "white, cup-sized"
    return "paper", "white, small round"


def analyse(img, cal=None):
    """all objects with features + class, nearest (to the robot) first"""
    cal = cal or calib_from_image(img)
    if cal is None:
        return None, []
    objs = find_objects(img, cal)
    for o in objs:
        o["feat"] = features(img, o, cal)
        o["rule_cls"], o["why"] = classify(o["feat"])            # our-product rule name
        o["cls"], o["variant"] = K.FROM_RULE[o["rule_cls"]]          # generic type + pose (classes.py)
        o["colour"] = K.COLOUR[o["cls"]]
    # smaller = arm parts / glare (paper ball ~27 cm2); much bigger = a hand or the arm (chocopie ~105 cm2)
    objs = [o for o in objs if 12.0 <= o["feat"]["area"] <= 130.0]
    objs.sort(key=lambda o: o["r"])
    return cal, objs
