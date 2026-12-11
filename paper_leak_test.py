"""Acceptance test (2026-12-10): how much UNCOVERED colour paper is inside each predicted carton outline.

Usage: python paper_leak_test.py pred_old.json pred_new.json ...   (outputs of 05b_predict_side.py)
Paper = fixed-paper pixels that look like the paper does without the carton (paper_bg.PaperBG), plus the paper's
own strong blue/green edge grown from them (same rule as the label fix). Prints per model: photos, carton found,
mean / 95th pct / max paper share, photos with > 2 % paper, and the class agreement with the photo sequence.
"""
import json
import os
import sys

import cv2
import numpy as np

import scene
import scene_yolo as SY
from paper_bg import PaperBG

C = "C:/Users/kangjunmo/dofbot_data/labels_20261207/candidates/"
I = "C:/Users/kangjunmo/seg_push/data/images_20261207/"
STRONG = {"blue": ((105, 140, 50), (130, 255, 255)), "green": ((60, 90, 50), (85, 255, 255))}
STANDING_LAST = "20261207_190405.jpg"

pb = PaperBG(C, I, SY.PAPERS)
preds = {os.path.basename(f): json.load(open(f)) for f in sys.argv[1:]}
names = sorted(next(iter(preds.values())))
cache = {}
res = {k: [] for k in preds}
for n in names:
    img = cv2.imread(I + n)
    cal = scene.calib_from_image(img)
    if cal is None:
        continue
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    near = np.zeros((H, W), np.uint8)
    for objs in (p[n] for p in preds.values()):
        for o in objs:
            if o["cls"].startswith("carton"):
                cv2.fillPoly(near, [np.asarray(o["poly"], np.float32).round().astype(np.int32)], 1)
    if not near.any():
        for k in preds:
            res[k].append((n, None, None))
        continue
    fb = pb.visible_paper(img, cal, cv2.dilate(near, np.ones((301, 301), np.uint8)) > 0)
    grow = fb.copy()
    for lo, hi in STRONG.values():
        strong = cv2.inRange(hsv, lo, hi) > 0
        g = fb & strong
        for _ in range(12):
            nxt = (cv2.dilate(g.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & strong
            if (nxt == g).all():
                break
            g = nxt
        grow |= g
    want = "carton_standing" if n <= STANDING_LAST else "carton_lying"
    for k, p in preds.items():
        cs = [o for o in p[n] if o["cls"].startswith("carton")]
        if not cs:
            res[k].append((n, None, None))
            continue
        o = max(cs, key=lambda o: o["conf"])
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.asarray(o["poly"], np.float32).round().astype(np.int32)], 1)
        res[k].append((n, float((grow & (m > 0)).sum() / max(1, m.sum())), o["cls"] == want))
for k, r in res.items():
    got = [x for x in r if x[1] is not None]
    f = np.array([x[1] for x in got])
    bad = sorted([(x[0][9:15], round(x[1], 3)) for x in got if x[1] > 0.02], key=lambda b: -b[1])
    print(f"{k}: {len(r)} photos, carton found {len(got)}, class right {sum(x[2] for x in got)}, paper share mean "
          f"{f.mean():.4f} p95 {np.percentile(f, 95):.4f} max {f.max():.3f}; > 2 %: {len(bad)} {bad[:12]}")
