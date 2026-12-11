#!/usr/bin/env python3
"""Auto-capture checkerboard views from the fixed external camera for lens calibration.

Pulls full-resolution stills (http://<pi>:8090/external_full.jpg) in a loop. A view is
kept when the whole board (9x6 inner corners) is found, the image is sharp, and the
board is in a clearly new place / size / tilt compared with every kept view.
Progress (views, 3x3 coverage of the image) goes to OUT/status.json and stdout.

Usage: python calib_capture.py OUT_DIR [--target 20] [--minutes 10]
"""
import argparse
import json
import os
import time
import urllib.request

import cv2
import numpy as np

URL = "http://172.20.10.2:8090/external_full.jpg"
PATTERN = (9, 6)
DETECT_SCALE = 0.4


def grab():
    data = urllib.request.urlopen(URL, timeout=8).read()
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def detect(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(g, None, fx=DETECT_SCALE, fy=DETECT_SCALE, interpolation=cv2.INTER_AREA)
    ok, c = cv2.findChessboardCorners(small, PATTERN, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None, None
    c = cv2.cornerSubPix(g, (c / DETECT_SCALE).astype(np.float32), (11, 11), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01))
    x0, y0 = c.reshape(-1, 2).min(0).astype(int)
    x1, y1 = c.reshape(-1, 2).max(0).astype(int)
    sharp = cv2.Laplacian(g[y0:y1, x0:x1], cv2.CV_64F).var()
    return c.reshape(-1, 2), sharp


def describe(c):
    """center, size and tilt of the board in the image (for 'is this view new?')"""
    center = c.mean(0)
    area = cv2.contourArea(cv2.convexHull(c.astype(np.float32)))
    row = c[PATTERN[0] - 1] - c[0]                 # along the first row
    col = c[-PATTERN[0]] - c[0]                    # along the first column
    ratio = np.linalg.norm(row) / max(np.linalg.norm(col), 1)   # changes when the board is tilted
    angle = np.degrees(np.arctan2(row[1], row[0]))
    return center, area, ratio, angle


def is_new(desc, kept):
    c, a, r, ang = desc
    for c2, a2, r2, ang2 in kept:
        if (np.linalg.norm(c - c2) < 150 and abs(a / a2 - 1) < 0.25 and abs(r / r2 - 1) < 0.12
                and abs((ang - ang2 + 180) % 360 - 180) < 12):
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--target", type=int, default=20)
    ap.add_argument("--minutes", type=float, default=10)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    kept, cover = [], np.zeros((3, 3), int)
    # resume: keep the views already saved in OUT
    for name in sorted(f for f in os.listdir(a.out) if f.endswith("_corners.npy")):
        c = np.load(os.path.join(a.out, name))
        kept.append((int(name[5:7]), describe(c)))
        for x, y in c:
            cover[min(2, int(3 * y / 1944)), min(2, int(3 * x / 2592))] = 1
    if kept:
        print(f"resuming with {len(kept)} saved views, coverage {cover.sum()}/9", flush=True)
    end = time.time() + a.minutes * 60
    tries = 0
    while time.time() < end and len(kept) < a.target:
        tries += 1
        try:
            img = grab()
        except Exception as e:
            print("grab failed:", e, flush=True)
            time.sleep(1)
            continue
        c, sharp = detect(img)
        if c is None:
            continue
        if sharp < 40:
            print(f"board found but blurry ({sharp:.0f}) - hold still", flush=True)
            continue
        d = describe(c)
        if not is_new(d, [k[1] for k in kept]):
            continue
        i = len(kept)
        cv2.imwrite(os.path.join(a.out, f"view_{i:02d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        np.save(os.path.join(a.out, f"view_{i:02d}_corners.npy"), c)
        kept.append((i, d))
        h, w = img.shape[:2]
        for x, y in c:
            cover[min(2, int(3 * y / h)), min(2, int(3 * x / w))] = 1
        status = {"views": len(kept), "target": a.target, "coverage_3x3": cover.tolist(),
                  "last": {"center": [round(float(v)) for v in d[0]], "area": round(float(d[1])),
                           "tilt_ratio": round(float(d[2]), 2), "angle": round(float(d[3]), 1)}}
        json.dump(status, open(os.path.join(a.out, "status.json"), "w"))
        print(f"kept view {i}: center {status['last']['center']}, area {status['last']['area']}, "
              f"tilt {status['last']['tilt_ratio']}, coverage {cover.sum()}/9", flush=True)
    print(f"done: {len(kept)} views after {tries} frames", flush=True)


if __name__ == "__main__":
    main()
