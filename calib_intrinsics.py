#!/usr/bin/env python3
"""Lens (intrinsic) calibration of the external camera from the auto-captured views.

Fits three models and compares them: standard (k1,k2,p1,p2,k3), rational (+k4..k6) and
OpenCV fisheye. Views whose own reprojection error is far above the rest are dropped and
the fit is repeated. Saves the best model to OUT.json.

Usage: python calib_intrinsics.py VIEWS_DIR OUT.json [--square 25.0]
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

PATTERN = (9, 6)
SIZE = (2592, 1944)


def board(square):
    obj = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float64)
    obj[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * square
    return obj


def per_view_err(obj, imgs, rvecs, tvecs, K, D, fisheye=False):
    errs = []
    for o, im, r, t in zip(obj, imgs, rvecs, tvecs):
        if fisheye:
            p, _ = cv2.fisheye.projectPoints(o.reshape(-1, 1, 3), r, t, K, D)
        else:
            p, _ = cv2.projectPoints(o, r, t, K, D)
        errs.append(float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - im.reshape(-1, 2)) ** 2, 1)))))
    return np.array(errs)


def fit(kind, obj, imgs):
    if kind == "fisheye":
        K, D = np.zeros((3, 3)), np.zeros((4, 1))
        flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
        rms, K, D, rv, tv = cv2.fisheye.calibrate([o.reshape(-1, 1, 3) for o in obj],
                                                  [i.reshape(-1, 1, 2) for i in imgs], SIZE, K, D, flags=flags,
                                                  criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-9))
    else:
        flags = cv2.CALIB_RATIONAL_MODEL if kind == "rational" else 0
        rms, K, D, rv, tv = cv2.calibrateCamera([o.astype(np.float32) for o in obj],
                                                [i.astype(np.float32) for i in imgs], SIZE, None, None, flags=flags)
    return rms, K, D, rv, tv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("views")
    ap.add_argument("out")
    ap.add_argument("--square", type=float, default=25.0)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.views, "view_*_corners.npy")))
    imgs = [np.load(f).reshape(-1, 1, 2) for f in files]
    names = [os.path.basename(f)[:7] for f in files]
    obj = [board(a.square)] * len(imgs)
    print(f"{len(imgs)} views")

    results = {}
    for kind in ("standard", "rational", "fisheye"):
        idx = list(range(len(imgs)))
        try:
            for _ in range(3):                                  # drop clear outlier views, refit
                rms, K, D, rv, tv = fit(kind, [obj[i] for i in idx], [imgs[i] for i in idx])
                e = per_view_err([obj[i] for i in idx], [imgs[i] for i in idx], rv, tv, K, D, kind == "fisheye")
                bad = [idx[j] for j in np.where(e > max(3 * np.median(e), 1.0))[0]]
                if not bad:
                    break
                idx = [i for i in idx if i not in bad]
                print(f"  {kind}: dropping {[names[b] for b in bad]}")
            results[kind] = dict(rms=rms, K=K, D=D, used=[names[i] for i in idx], worst=float(e.max()))
            hfov = 2 * np.degrees(np.arctan(SIZE[0] / 2 / K[0, 0]))
            print(f"{kind:9s} rms {rms:.3f}px  worst view {e.max():.2f}px  views {len(idx)}  "
                  f"fx {K[0,0]:.0f} fy {K[1,1]:.0f} cx {K[0,2]:.0f} cy {K[1,2]:.0f}  "
                  f"D {np.round(D.ravel(), 4).tolist()}  (pinhole hfov {hfov:.0f}°)")
        except cv2.error as err:
            print(f"{kind}: failed ({str(err).splitlines()[-1][:80]})")

    best = min(results, key=lambda k: results[k]["rms"])
    r = results[best]
    json.dump({"model": best, "image_size": list(SIZE), "K": r["K"].tolist(), "D": r["D"].ravel().tolist(),
               "rms_px": r["rms"], "views_used": r["used"], "square_mm": a.square,
               "pattern_inner_corners": list(PATTERN)}, open(a.out, "w"), indent=1)
    print(f"best: {best} (rms {r['rms']:.3f}px) -> {a.out}")


if __name__ == "__main__":
    main()
