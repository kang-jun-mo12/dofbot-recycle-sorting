#!/usr/bin/env python3
"""2026-12-07 edge-Picnic photos: label CANDIDATES (step 1 of the clean relabel, 2026-12-10).

Per photo (292 = 313 minus the 21 hand/blur photos listed in the repo README):
  1. plate-marker camera pose of THIS photo (scene.calib_from_image) - the camera may have moved a little
  2. YOLO (yolo26m server on :8099) -> the carton outline; the fixed colour papers are cut out of it
     (scene_yolo.strip_papers: the old auto-labels and so the model included the blue paper)
  3. real-size Picnic box (4.8 x 3.8 x 11.9 cm) fitted to that outline in 3 poses: standing, lying wide face up,
     lying narrow face up -> the best pose and its projected silhouette (hull). The real carton silhouette lies
     inside this hull, so the hull bounds the label and also checks the class.
Writes <out>/<stem>.json (outline polygon, per-pose fits) - step 2 (label_20261207_finalize.py) makes the labels.
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scene          # noqa: E402
import scene_yolo as SY  # noqa: E402

POSES = {"standing": (4.8, 3.8, 11.9), "lying_wide_up": (4.8, 11.9, 3.8), "lying_narrow_up": (3.8, 11.9, 4.8)}


def hull_px(cal, c, ang, dims):
    a, b, h = dims
    u = np.array([math.cos(ang), math.sin(ang)])
    v = np.array([-u[1], u[0]])
    P = np.array([[*(c + su * a / 2 * u + sv * b / 2 * v), z] for su in (-1, 1) for sv in (-1, 1) for z in (0.0, h)])
    q = cv2.fisheye.projectPoints(P.reshape(-1, 1, 3), np.asarray(cal["rvec"], float).reshape(3, 1),
                                  np.asarray(cal["tvec"], float).reshape(3, 1), cal["K"], cal["D"])[0].reshape(-1, 2)
    return cv2.convexHull(q.astype(np.float32)).reshape(-1, 2)


def fit_box(mask, cal, dims, c0):
    ys, xs = np.nonzero(mask)
    X0, Y0 = max(0, xs.min() - 120), max(0, ys.min() - 120)
    sub = mask[Y0:ys.max() + 120, X0:xs.max() + 120].astype(np.uint8)
    small = cv2.resize(sub, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST)

    def score(c, ang, coarse=False):
        q = hull_px(cal, c, ang, dims)
        ref, k = (small, 0.25) if coarse else (sub, 1.0)
        m = np.zeros(ref.shape, np.uint8)
        cv2.fillConvexPoly(m, ((q - [X0, Y0]) * k).astype(np.int32), 1)
        return (m & ref).sum() / max(1, (m | ref).sum())

    best = None
    for dx in np.arange(-3.0, 3.01, 0.5):
        for dy in np.arange(-3.0, 3.01, 0.5):
            for da in range(0, 180, 6):
                s = score(c0 + [dx, dy], math.radians(da), True)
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
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="C:/Users/kangjunmo/seg_push/data/images_20261207")
    ap.add_argument("--out", default="C:/Users/kangjunmo/dofbot_data/labels_20261207/candidates")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    readme = open(os.path.join(a.images, "README.md"), encoding="utf-8").read().splitlines()
    excl = {s.strip()[2:].strip() for s in readme if s.strip().startswith("- 20261207_")}
    fs = sorted(f for f in os.listdir(a.images) if f.endswith(".jpg") and f not in excl)
    print(f"{len(fs)} photos ({len(excl)} excluded)", flush=True)
    t0 = time.time()
    for k, f in enumerate(fs):
        outp = os.path.join(a.out, f[:-4] + ".json")
        if os.path.exists(outp):
            continue
        img = cv2.imread(os.path.join(a.images, f))
        H, W = img.shape[:2]
        rec = {"image": f, "w": W, "h": H}
        cal = scene.calib_from_image(img)
        if cal is None:
            rec["error"] = "no plate markers"
            json.dump(rec, open(outp, "w"))
            continue
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        for tries in range(30):
            try:
                det = SY.detect(img)
                break
            except Exception as e:                  # the CPU server sometimes drops a connection
                print("  retry", f, type(e).__name__, flush=True)
                time.sleep(10)
        else:
            raise SystemExit("YOLO server not answering")
        rec["detections"] = [{"cls": d["cls"], "conf": d["conf"]} for d in det["objects"]]
        cart = [d for d in det["objects"] if d["cls"].startswith("carton")]
        if not cart:
            rec["error"] = "no carton detected"
            json.dump(rec, open(outp, "w"))
            continue
        d = max(cart, key=lambda d: d["conf"])
        m0 = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m0, [np.asarray(d["poly"], np.float32).round().astype(np.int32)], 1)
        m0 = m0 > 0
        m = SY.strip_papers(m0, hsv, cal)
        rec.update(yolo_cls=d["cls"], yolo_conf=d["conf"], yolo_poly=d["poly"],
                   paper_cut=round(1 - m.sum() / m0.sum(), 3))
        cnt = max(cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
        rec["clean_poly"] = cnt.reshape(-1, 2).tolist()
        ys, xs = np.nonzero(m)
        fits = {}
        for name, dims in POSES.items():
            c0 = cal["p2r"](np.array([[xs.mean(), ys.mean()]], float), dims[2] / 2)[0]
            s, c, ang = fit_box(m, cal, dims, c0)
            fits[name] = {"iou": round(float(s), 4), "centre": [round(float(c[0]), 2), round(float(c[1]), 2)],
                          "angle_deg": round(math.degrees(ang) % 180, 1),
                          "hull": hull_px(cal, c, ang, dims).round(1).tolist()}
        rec["fits"] = fits
        rec["best_pose"] = max(fits, key=lambda n: fits[n]["iou"])
        json.dump(rec, open(outp, "w"))
        if k % 10 == 0:
            print(f"{k}/{len(fs)} {f} {d['cls']} {d['conf']:.2f} paper_cut {rec['paper_cut']:.2f} best "
                  f"{rec['best_pose']} {fits[rec['best_pose']]['iou']:.2f}  ({time.time() - t0:.0f} s)", flush=True)
    print("done", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
