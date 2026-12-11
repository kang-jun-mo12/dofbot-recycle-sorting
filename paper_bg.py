"""Visible-paper mask by looking at the same plate spot in OTHER photos (2026-12-10 relabel).

The colour papers are fixed on the plate (z = 0). For a photo, every pixel near a paper place is mapped to the
plate with this photo's marker pose, then into ~25 reference photos with THEIR marker poses; where no carton is
there in a reference photo, its colour is the empty paper. Median over references = what the spot looks like
without the carton. A pixel is VISIBLE PAPER when it is paper-coloured in that background and the photo still
shows the same colour there. A Picnic red face lying over the red paper differs from it (texture, shading,
white print) and is kept; colour alone cannot tell (Picnic red hue -7, red paper -8).
"""
import json
import os

import cv2
import numpy as np

import scene

ZONE_CM = 6.0


def _proj(cal, P):
    R, _ = cv2.Rodrigues(np.asarray(cal["rvec"], float))
    return cv2.fisheye.projectPoints(np.c_[P, np.zeros(len(P))].reshape(-1, 1, 3), np.asarray(cal["rvec"], float).reshape(3, 1),
                                     np.asarray(cal["tvec"], float).reshape(3, 1), cal["K"], cal["D"])[0].reshape(-1, 2)


def _paperish(hsv, name):
    lo, hi = scene.PAPER_HSV[name]
    m = np.all((hsv >= lo) & (hsv <= hi), axis=1)
    if name == "red":
        lo, hi = scene.PAPER_HSV["red2"]
        m |= np.all((hsv >= lo) & (hsv <= hi), axis=1)
    return m


class PaperBG:
    def __init__(self, cand_dir, img_dir, papers, n_ref=25):
        fs = sorted(f for f in os.listdir(cand_dir) if f.endswith(".json"))
        self.papers = {k: np.asarray(v, float) for k, v in papers.items()}
        self.refs = []
        for f in fs[::max(1, len(fs) // n_ref)][:n_ref]:
            r = json.load(open(os.path.join(cand_dir, f)))
            if "yolo_poly" not in r:
                continue
            img = cv2.imread(os.path.join(img_dir, r["image"]))
            cal = scene.calib_from_image(img)
            if cal is None:
                continue
            occ = np.zeros(img.shape[:2], np.uint8)
            cv2.fillPoly(occ, [np.asarray(r["yolo_poly"], np.float32).round().astype(np.int32)], 1)
            for p in r["fits"].values():
                cv2.fillConvexPoly(occ, np.asarray(p["hull"], np.float32).round().astype(np.int32), 1)
            occ = cv2.dilate(occ, np.ones((41, 41), np.uint8)) > 0
            self.refs.append((img, cal, occ))
        # paper FOOTPRINT on the plate: 1 mm grid around each place, paper-coloured in most free reference views
        self.foot = {}
        for name, c in self.papers.items():
            gx, gy = np.meshgrid(np.arange(-ZONE_CM, ZONE_CM, 0.1), np.arange(-ZONE_CM, ZONE_CM, 0.1))
            G = np.c_[gx.ravel(), gy.ravel()] + c
            votes, seen = np.zeros(len(G)), np.zeros(len(G))
            for rimg, rcal, occ in self.refs:
                H, W = rimg.shape[:2]
                q = np.round(_proj(rcal, G)).astype(int)
                ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
                ok[ok] &= ~occ[q[ok, 1], q[ok, 0]]
                hsv = cv2.cvtColor(rimg[q[ok, 1], q[ok, 0]].reshape(-1, 1, 3), cv2.COLOR_BGR2HSV)[:, 0]
                seen[ok] += 1
                votes[np.nonzero(ok)[0][_paperish(hsv, name)]] += 1
            f = (seen >= 3) & (votes >= 0.6 * np.maximum(seen, 1))
            img = f.reshape(gx.shape).astype(np.uint8)
            img = cv2.morphologyEx(img, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            n, lab, st, _ = cv2.connectedComponentsWithStats(img)
            if n > 1:
                img = (lab == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8)
            self.foot[name] = (c, img > 0)

    def visible_paper(self, img, cal, near_mask=None, thr=45):
        """bool mask of pixels showing an UNCOVERED fixed paper (near_mask: only look there)"""
        H, W = img.shape[:2]
        if near_mask is None:
            near_mask = np.ones((H, W), bool)
        ys, xs = np.nonzero(near_mask)
        g = cal["p2r"](np.c_[xs, ys].astype(float), 0.0)
        sel = np.zeros(len(xs), bool)
        for name, (c, foot) in self.foot.items():
            ij = np.floor((g - c + ZONE_CM) / 0.1).astype(int)
            ok = (ij[:, 0] >= 0) & (ij[:, 0] < foot.shape[1]) & (ij[:, 1] >= 0) & (ij[:, 1] < foot.shape[0])
            sel[np.nonzero(ok)[0][foot[ij[ok, 1], ij[ok, 0]]]] = True
        out = np.zeros((H, W), bool)
        if not sel.any():
            return out
        xs, ys, g = xs[sel], ys[sel], g[sel]
        samples = np.full((len(self.refs), len(xs), 3), np.nan, np.float32)
        for k, (rimg, rcal, occ) in enumerate(self.refs):
            q = np.round(_proj(rcal, g)).astype(int)
            ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
            qq = q[ok]
            free = ~occ[qq[:, 1], qq[:, 0]]
            idx = np.nonzero(ok)[0][free]
            samples[k, idx] = rimg[qq[free][:, 1], qq[free][:, 0]]
        with np.errstate(all="ignore"):
            bg = np.nanmedian(samples, axis=0)
        have = ~np.isnan(bg[:, 0])
        bgc = np.zeros((len(xs), 1, 3), np.uint8)
        bgc[have, 0] = bg[have].astype(np.uint8)
        hsv_bg = cv2.cvtColor(bgc, cv2.COLOR_BGR2HSV)[:, 0]
        hsv_now = cv2.cvtColor(img[ys, xs].reshape(-1, 1, 3), cv2.COLOR_BGR2HSV)[:, 0]
        paperish = np.zeros(len(xs), bool)
        for name in self.papers:
            paperish |= _paperish(hsv_bg, name) & _paperish(hsv_now, name)
        diff = np.abs(img[ys, xs].astype(np.float32) - np.nan_to_num(bg)).sum(1)
        vis = have & paperish & (diff < thr)
        out[ys[vis], xs[vis]] = True
        out = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0
