#!/usr/bin/env python3
"""2026-12-07 relabel, step 2 (local): SAM prompts + allowed / forbidden regions per photo, from the candidates.

For each candidate (label_20261207_candidates.py):
  forbid  = UNCOVERED fixed colour paper: the same plate spot compared with ~25 other photos (paper_bg.py)
            -> never part of the carton (the old labels included the blue paper next to it)
  allowed = the real-size box silhouette of the best pose, grown 18 px, united with the paper-free YOLO
            outline grown 8 px -> stops SAM spilling over the floor / table (old 185434-type labels)
  box     = bounding box of (paper-free YOLO outline U box silhouette) + 12 px
  points  = 5 positive points well inside the paper-free outline (and inside the silhouette),
            negatives on the forbidden paper and just outside the allowed region
Writes <out>/<stem>.json + <stem>_forbid.png + <stem>_allowed.png and the class to use:
  sequence boundary (<= 190405 standing, >= 190444 lying), cross-checked with the best box pose.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scene          # noqa: E402
import scene_yolo as SY  # noqa: E402
from label_20261207_candidates import POSES, fit_box, hull_px  # noqa: E402
from paper_bg import PaperBG  # noqa: E402

STANDING_LAST, LYING_FIRST = "20261207_190405.jpg", "20261207_190444.jpg"


def spread_points(m, n=5):
    """n points well inside mask m: the deepest point + the deepest points of 4 quadrants around it"""
    dist = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    y0, x0 = np.unravel_index(np.argmax(dist), dist.shape)
    pts = [(int(x0), int(y0))]
    ys, xs = np.nonzero(dist > 0.45 * dist.max())
    for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        sel = ((xs - x0) * sx >= 0) & ((ys - y0) * sy >= 0)
        if sel.sum() == 0:
            continue
        d = np.hypot(xs[sel] - x0, ys[sel] - y0)
        k = int(np.argmax(d))
        pts.append((int(xs[sel][k]), int(ys[sel][k])))
    return pts[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="C:/Users/kangjunmo/seg_push/data/images_20261207")
    ap.add_argument("--cand", default="C:/Users/kangjunmo/dofbot_data/labels_20261207/candidates")
    ap.add_argument("--out", default="C:/Users/kangjunmo/dofbot_data/labels_20261207/prompts")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    summary = []
    global PB
    PB = PaperBG(a.cand, a.images, SY.PAPERS)
    for f in sorted(os.listdir(a.cand)):
        rec = json.load(open(os.path.join(a.cand, f)))
        stem = f[:-5]
        seq_cls = "carton_standing" if rec["image"] <= STANDING_LAST else "carton_lying"
        if "error" in rec:
            summary.append({"image": rec["image"], "error": rec["error"], "cls": seq_cls})
            continue
        img = cv2.imread(os.path.join(a.images, rec["image"]))
        H, W = img.shape[:2]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        cal = scene.calib_from_image(img)
        yolo = np.zeros((H, W), np.uint8)
        cv2.fillPoly(yolo, [np.asarray(rec["yolo_poly"], np.float32).round().astype(np.int32)], 1)
        # forbidden = UNCOVERED fixed paper (same plate spot compared with other photos, paper_bg.py) - 2026-12-10:
        # colour alone cut the Picnic's red face lying over the red paper
        forbid = PB.visible_paper(img, cal, cv2.dilate(yolo, np.ones((301, 301), np.uint8)) > 0)
        clean = cv2.morphologyEx((yolo.astype(bool) & ~forbid).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats(clean)
        clean = (lab_ == 1 + int(np.argmax(st_[1:, 4]))).astype(np.uint8) if n_ > 1 else yolo
        old = np.zeros((H, W), np.uint8)
        cv2.fillPoly(old, [np.asarray(rec["clean_poly"], np.int32)], 1)
        if (clean ^ old).sum() > 0.02 * clean.sum():          # outline changed -> fit the box poses again
            ys_, xs_ = np.nonzero(clean)
            for name, dims in POSES.items():
                c0 = cal["p2r"](np.array([[xs_.mean(), ys_.mean()]], float), dims[2] / 2)[0]
                sc, c, ang = fit_box(clean > 0, cal, dims, c0)
                rec["fits"][name] = {"iou": round(float(sc), 4), "centre": [round(float(c[0]), 2), round(float(c[1]), 2)],
                                     "angle_deg": round(np.degrees(ang) % 180, 1), "hull": hull_px(cal, c, ang, dims).round(1).tolist()}
            rec["best_pose"] = max(rec["fits"], key=lambda n: rec["fits"][n]["iou"])
            rec["refit"] = True
        rec["paper_cut"] = round(1 - clean.sum() / yolo.sum(), 3)
        rec["clean_poly"] = max(cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len).reshape(-1, 2).tolist()
        pose = rec["best_pose"]
        if seq_cls == "carton_standing" and pose != "standing" and rec["fits"]["standing"]["iou"] > 0.75:
            pose = "standing"                       # trust the sequence when the standing fit is good too
        if seq_cls == "carton_lying" and pose == "standing":
            lying = max(("lying_wide_up", "lying_narrow_up"), key=lambda n: rec["fits"][n]["iou"])
            if rec["fits"][lying]["iou"] > 0.75:
                pose = lying
        hull = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(hull, np.asarray(rec["fits"][pose]["hull"], np.float32).round().astype(np.int32), 1)
        allowed = (cv2.dilate(hull, np.ones((37, 37), np.uint8)) | cv2.dilate(clean, np.ones((17, 17), np.uint8))) > 0
        allowed &= ~forbid

        core = (clean > 0) & (hull > 0) & ~cv2.dilate(forbid.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
        if core.sum() < 2000:
            core = (clean > 0) & ~forbid
        pos = spread_points(core)
        neg = []
        if forbid.sum() > 500:
            neg += spread_points(forbid & ~cv2.dilate(clean, np.ones((9, 9), np.uint8)).astype(bool), 2) \
                if (forbid & ~clean.astype(bool)).sum() > 500 else spread_points(forbid, 2)
        ring = cv2.dilate(allowed.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool) & ~cv2.dilate(
            allowed.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
        ry, rx = np.nonzero(ring)
        if len(rx):
            cy, cx = np.mean(np.nonzero(core), axis=1)
            ang = np.arctan2(ry - cy, rx - cx)
            for t in np.linspace(-np.pi, np.pi, 4, endpoint=False):
                k = int(np.argmin(np.abs(np.angle(np.exp(1j * (ang - t))))))
                neg.append((int(rx[k]), int(ry[k])))
        uy, ux = np.nonzero((clean > 0) | (hull > 0))
        box = [max(0, int(ux.min()) - 12), max(0, int(uy.min()) - 12), min(W - 1, int(ux.max()) + 12),
               min(H - 1, int(uy.max()) + 12)]
        out = {"image": rec["image"], "cls": seq_cls, "pose": pose, "best_pose": rec["best_pose"],
               "fits_iou": {k: v["iou"] for k, v in rec["fits"].items()}, "yolo_cls": rec["yolo_cls"],
               "paper_cut": rec["paper_cut"], "refit": rec.get("refit", False), "box": box, "pos": pos, "neg": neg, "clean_poly": rec["clean_poly"],
               "hull": rec["fits"][pose]["hull"], "forbid_px": int(forbid.sum())}
        json.dump(out, open(os.path.join(a.out, stem + ".json"), "w"))
        cv2.imwrite(os.path.join(a.out, stem + "_forbid.png"), forbid.astype(np.uint8) * 255)
        cv2.imwrite(os.path.join(a.out, stem + "_allowed.png"), allowed.astype(np.uint8) * 255)
        summary.append({k: out[k] for k in ("image", "cls", "pose", "best_pose", "fits_iou", "yolo_cls", "paper_cut")})
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    bad = [s for s in summary if "error" in s or s["cls"].split("_")[1] != ("standing" if s["pose"] == "standing" else "lying")
           or s["yolo_cls"] != s["cls"]]
    print(len(summary), "photos;", len(bad), "to look at:")
    for s in bad:
        print(" ", s)


if __name__ == "__main__":
    main()
