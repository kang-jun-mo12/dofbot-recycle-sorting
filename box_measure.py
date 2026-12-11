"""종이팩(상자)의 크기를 판 사진 한 장에서 잰다 (task 2 일반화, user 2026-12-10).

예전 규칙은 모든 종이팩을 우리가 가르친 Picnic 크기(4.8 x 3.8 x 11.9 cm)로 가정했다. 15:18 세운 파란 우유팩
(폭 ~6.5 cm)은 그 가정으로 바닥 위치가 r 21.3 으로 계산돼(판 인식은 r 27.4) 집게가 빈손으로 두 번 닫혔다.

모델: 판(z=0) 위에 놓인 직육면체 - 바닥 면 a x b (a 는 방향 u 를 따라), 높이 h. 8 꼭짓점을 카메라 사진에 투영한
볼록 껍질(실루엣)이 물체 윤곽과 가장 많이 겹치도록(IoU) 위치 (x, y), 방향, a, b, h 를 함께 맞춘다.
카메라가 비스듬히(옆 ~30 cm, 높이 ~37 cm) 보기 때문에 윗면은 바닥보다 카메라 반대쪽으로 밀려 보이고, 그 밀린
길이가 높이를 정한다 - 한 장으로 세 치수가 다 나온다 (윤곽이 그림자/옆 물체를 품으면 커진다: IoU 로 확인).
"""
import math

import cv2
import numpy as np


def make_r2p(K, D, rvec, tvec):
    """robot (x, y, z) cm -> photo pixel (fisheye)"""
    K, D = np.asarray(K, float), np.asarray(D, float).reshape(4, 1)
    rv, tv = np.asarray(rvec, float).reshape(3, 1), np.asarray(tvec, float).reshape(3, 1)

    def r2p(P):
        P = np.asarray(P, float).reshape(-1, 1, 3)
        return cv2.fisheye.projectPoints(P, rv, tv, K, D)[0].reshape(-1, 2)
    return r2p


class _Sil:
    """IoU of a box silhouette with the object outline, on a crop of the photo at a given scale"""

    def __init__(self, region, r2p, scale, pad=100, leak=1.0):
        self.leak = leak             # weight of outline pixels OUTSIDE the box (1 = IoU; < 1 = spill tolerated)
        ys, xs = np.nonzero(region)
        self.X0, self.Y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
        sub = region[self.Y0:ys.max() + pad, self.X0:xs.max() + pad].astype(np.uint8)
        self.ref = (cv2.resize(sub, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
        self.n_ref = int(self.ref.sum())
        self.k, self.r2p = scale, r2p

    def corners(self, cx, cy, ang, a, b, h):
        u = np.array([math.cos(ang), math.sin(ang)])
        v = np.array([-u[1], u[0]])
        c = np.array([cx, cy])
        return np.array([[*(c + su * a / 2 * u + sv * b / 2 * v), z]
                         for su in (-1, 1) for sv in (-1, 1) for z in (0.0, h)])

    def iou(self, p):
        cx, cy, ang, a, b, h = p
        if min(a, b, h) < 1.0:
            return 0.0
        q = (self.r2p(self.corners(cx, cy, ang, a, b, h)) - [self.X0, self.Y0]) * self.k
        m = np.zeros(self.ref.shape, np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(q.astype(np.int32)), 1)
        inter = cv2.countNonZero(cv2.bitwise_and(m, self.ref))      # countNonZero: ~10x faster than .sum()
        return inter / max(1, cv2.countNonZero(m) + self.leak * (self.n_ref - inter))

    def best_of_grid(self, ps):
        """the best of many (cx, cy, ang, a, b, h) at once - same IoU as iou() one by one, but all corners are
        projected in ONE call (2026-12-10: the coarse grid did ~24 000 single projections per fit, ~3 s)"""
        ps = np.asarray(ps, float)
        cx, cy, ang, a, b, h = ps.T
        u = np.stack([np.cos(ang), np.sin(ang)], 1)
        v = np.stack([-u[:, 1], u[:, 0]], 1)
        pts = []
        for su in (-1, 1):
            for sv in (-1, 1):
                xy = np.stack([cx, cy], 1) + su * (a / 2)[:, None] * u + sv * (b / 2)[:, None] * v
                for z in (np.zeros(len(ps)), h):
                    pts.append(np.c_[xy, z])
        P = np.stack(pts, 1)                                     # n x 8 x 3, same corner order as corners()
        q = ((self.r2p(P.reshape(-1, 3)) - [self.X0, self.Y0]) * self.k).reshape(len(ps), 8, 2).astype(np.int32)
        m = np.zeros(self.ref.shape, np.uint8)
        best, bi = -1.0, 0
        for i in range(len(ps)):
            m[:] = 0
            cv2.fillConvexPoly(m, cv2.convexHull(q[i]), 1)
            inter = cv2.countNonZero(cv2.bitwise_and(m, self.ref))
            sc = inter / max(1, cv2.countNonZero(m) + self.leak * (self.n_ref - inter))
            if sc > best:
                best, bi = sc, i
        return best, tuple(ps[bi])


STANDING_STARTS = [(4.8, 3.8, 11.9), (6.5, 6.5, 10.0), (7.0, 7.0, 15.0), (5.5, 5.5, 8.0), (9.0, 6.0, 20.0)]
LYING_STARTS = [(4.8, 11.9, 3.8), (3.8, 11.9, 4.8), (7.0, 12.0, 5.0), (6.0, 16.0, 4.0), (9.0, 13.0, 7.0)]


def fit_box(region, r2p, c0, standing=None, ang0=None, starts=None, lim=(2.0, 25.0), leak=1.0):
    """region: bool mask of the object in the photo; c0: rough robot (x, y) of its footprint centre.
    standing=True / False: start from standing / lying size guesses; None: both (the pose is then MEASURED -
    15:16-15:19 a standing opened milk carton was classified "lying" and a lying one at the plate edge "standing").
    Returns dict(c=(x, y), u=unit dir of side a, a, b, h, iou) - a <= b is NOT enforced (a goes with u)."""
    from scipy.optimize import minimize
    coarse, fine = _Sil(region, r2p, 0.25, leak=leak), _Sil(region, r2p, 0.5, leak=leak)
    if starts is None:
        starts = (STANDING_STARTS if standing is True else LYING_STARTS if standing is False
                  else STANDING_STARTS + LYING_STARTS)
    c0 = np.asarray(c0, float)
    angs = [math.radians(d) for d in range(0, 180, 6)] if ang0 is None else \
        [ang0 + math.radians(d) for d in range(-30, 31, 5)]
    cand = []
    for a, b, h in starts:                                   # coarse: position / turn for each size guess
        grid = [(c0[0] + dx, c0[1] + dy, t, a, b, h) for dx in np.arange(-3.0, 3.01, 0.75)
                for dy in np.arange(-3.0, 3.01, 0.75) for t in angs]
        cand.append(coarse.best_of_grid(grid))
    cand.sort(key=lambda x: -x[0])
    lo, hi = lim

    def cost(p):
        pen = sum(max(0.0, lo - x) + max(0.0, x - hi) for x in p[3:])
        return -fine.iou(p) + 0.2 * pen

    best = None
    for s, p in cand[:3]:                                    # fine: all six together (Nelder-Mead, two rounds)
        x = np.array(p, float)
        for step in ((1.0, 1.0, 0.15, 1.5, 1.5, 2.5), (0.3, 0.3, 0.05, 0.5, 0.5, 0.8)):
            sim = np.vstack([x] + [x + np.eye(6)[i] * step[i] for i in range(6)])
            r = minimize(cost, x, method="Nelder-Mead",
                         options={"initial_simplex": sim, "xatol": 0.02, "fatol": 1e-4, "maxfev": 900})
            x = r.x
        sc = fine.iou(x)
        if best is None or sc > best[0]:
            best = (sc, x)
    sc, (cx, cy, ang, a, b, h) = best
    return {"c": np.array([cx, cy]), "u": np.array([math.cos(ang), math.sin(ang)]),
            "a": float(a), "b": float(b), "h": float(h), "iou": float(sc),
            "standing": bool(h > max(a, b))}       # tallest side up = standing


def describe(f):
    s, l = sorted((f["a"], f["b"]))
    return (f"{s:.1f} x {l:.1f} footprint, {f['h']:.1f} high ({'standing' if f['standing'] else 'lying'}), "
            f"IoU {f['iou']:.2f}")


def narrow_dir(f):
    """(unit direction of the NARROW footprint side, narrow length, wide length)"""
    u = f["u"]
    v = np.array([-u[1], u[0]])
    return (u, f["a"], f["b"]) if f["a"] <= f["b"] else (v, f["b"], f["a"])



def hull_mask(mask):
    """convex hull of the outline. A box's silhouette is convex, so notches / holes in the outline are not the box:
    15:44 YOLO left the opened, foil-lined top of the blue milk carton out of its outline (a deep notch) -> IoU 0.67
    on the raw outline, 0.97 on its hull (4.8 x 5.3 x 12.0, same as the clean outlines of 15:16-15:19)."""
    m = mask.astype(np.uint8)
    pts = np.vstack(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0])
    h = np.zeros_like(m)
    cv2.fillConvexPoly(h, cv2.convexHull(pts), 1)
    return h > 0


def off_plate(img, mask, ring_px=30):
    """share of the ring just outside the outline that is WHITE TABLE (bright, unsaturated). 15:51: a milk carton
    lying half off the plate edge measured as a standing box (hull IoU 0.92) and the gripper closed on air.
    Today's photos: objects on the plate 0.00-0.15 (papers / markers nearby included), off the edge 0.53-0.66."""
    m = mask.astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    ring = (cv2.dilate(m, np.ones((2 * ring_px + 1, 2 * ring_px + 1), np.uint8)) > 0) & (m == 0)
    white = (hsv[:, :, 2] > 140) & (hsv[:, :, 1] < 60)
    return float(np.mean(white[ring])) if ring.any() else 0.0


def box_mask(f, r2p, shape):
    """the fitted box's silhouette in the photo (bool, full size)"""
    ang = math.atan2(f["u"][1], f["u"][0])
    q = r2p(_Sil.corners(None, f["c"][0], f["c"][1], ang, f["a"], f["b"], f["h"]))
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(q.astype(np.int32)), 1)
    return m > 0


def fit_box_trim(region, r2p, c0, leak=0.3, keep_px=25):
    """user 2026-12-10 16:20: "if it is roughly a box, cut off the oddly spread part and make it a box".
    An outline that leaks into the white table (a white carton at the plate edge) made the plain IoU fit grow the
    box over the spill. 1) fit with the spill weighted only `leak` (a box mostly FILLED by the outline wins),
    2) cut the outline to that box + keep_px, 3) plain IoU fit on the cut outline. Returns (fit, cut outline)."""
    f1 = fit_box(region, r2p, c0, leak=leak)
    cut = region.astype(bool) & (cv2.dilate(box_mask(f1, r2p, region.shape).astype(np.uint8),
                                            np.ones((2 * keep_px + 1, 2 * keep_px + 1), np.uint8)) > 0)
    f2 = fit_box(cut, r2p, f1["c"])
    f2["cut"] = 1.0 - cut.sum() / max(1, int(region.astype(bool).sum()))
    return f2, cut


# ---- known sizes (user 2026-12-10: "우리 규격을 주면 되는데" - task 1 objects come with their sizes) ----------------
# A carton whose MEASURED box is close to one of these is re-fitted with the size FIXED: only its place and turn are
# fitted. 18:2x-18:34: a standing Picnic at the plate's left edge was measured 4.1 x 4.7 x 10.5 (IoU 0.91; it is
# 3.8 x 4.8 x 11.9) and its centre came out toward the robot -> the fingers went in on the near face and slipped.
KNOWN_BOXES = {
    "picnic": (3.8, 4.8, 11.9),          # footprint narrow x wide, height when standing
}
KNOWN_TOL = (1.0, 1.0, 2.0)              # cm per side (sorted small -> large) to count as "that object"


def known_match(f):
    """name of the known box whose sides all lie within KNOWN_TOL of the measured box f, or None"""
    m = sorted((f["a"], f["b"], f["h"]))
    for name, dims in KNOWN_BOXES.items():
        if all(abs(x - y) <= t for x, y, t in zip(m, sorted(dims), KNOWN_TOL)):
            return name
    return None


def fit_known(region, r2p, c0, dims, ang0=None):
    """fit_box with the box SIZE fixed (dims = narrow, wide, long): standing (long side up) and lying (long side
    flat, either short side up) are both tried; only x, y and the turn are fitted. Same dict as fit_box."""
    from scipy.optimize import minimize
    n, w, l = sorted(dims)
    sizes = [(n, w, l), (n, l, w), (w, l, n)]          # (a along u, b, h): standing, lying on wide, lying on narrow
    coarse, fine = _Sil(region, r2p, 0.25), _Sil(region, r2p, 0.5)
    c0 = np.asarray(c0, float)
    angs = [math.radians(d) for d in range(0, 180, 6)] if ang0 is None else \
        [ang0 + math.radians(d) for d in range(-30, 31, 5)]
    best = None
    for a, b, h in sizes:
        grid = [(c0[0] + dx, c0[1] + dy, t, a, b, h) for dx in np.arange(-3.0, 3.01, 0.75)
                for dy in np.arange(-3.0, 3.01, 0.75) for t in angs]
        s0, p0 = coarse.best_of_grid(grid)
        x = np.array(p0[:3], float)
        for step in ((1.0, 1.0, 0.15), (0.3, 0.3, 0.05)):
            sim = np.vstack([x] + [x + np.eye(3)[i] * step[i] for i in range(3)])
            r = minimize(lambda q: -fine.iou((q[0], q[1], q[2], a, b, h)), x, method="Nelder-Mead",
                         options={"initial_simplex": sim, "xatol": 0.02, "fatol": 1e-4, "maxfev": 400})
            x = r.x
        sc = fine.iou((x[0], x[1], x[2], a, b, h))
        if best is None or sc > best[0]:
            best = (sc, x, (a, b, h))
    sc, (cx, cy, ang), (a, b, h) = best
    return {"c": np.array([cx, cy]), "u": np.array([math.cos(ang), math.sin(ang)]),
            "a": float(a), "b": float(b), "h": float(h), "iou": float(sc), "standing": bool(h > max(a, b))}
