#!/usr/bin/env python3
"""SAM service for the label server (runs in the separate venv C:/Users/kangjunmo/dofbot_ml, CPU).

POST /fastsam  {"image": <path>}                          -> every FastSAM mask (segment-everything)
POST /refine   {"image": <path>, "boxes": [[x1,y1,x2,y2]], "points": [[x,y]]}
                                                          -> one SAM2.1 mask per box (+ its positive point)
POST /classify {"image": <path>, "polys": [[[x,y],...]]}  -> CLIP ViT-B/32 zero-shot kind per object crop
                                                             (background dimmed), {kind: probability}
Masks come back as polygons in the image's pixel coordinates (largest outer contour, approx 1 px).
The image is read from disk (the label server writes it), so nothing big goes over HTTP.

Run:  C:/Users/kangjunmo/dofbot_ml/Scripts/python sam_server.py --port 8097
"""
import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import clip
import torch
from PIL import Image
from ultralytics import SAM, FastSAM

WEIGHTS = "C:/Users/kangjunmo/dofbot_ml/weights"
LOCK = threading.Lock()                       # one model call at a time (CPU)
# generic kinds described by LOOKS, not products (Test 2 = unseen instances); probabilities summed per kind.
# 2026-11-27 on our 6 objects: 6/6 right, 0.12 s/object
CLIP_PROMPTS = {"a crumpled ball of white paper": "paper_ball", "a paper milk carton": "carton",
                "a juice box carton": "carton", "a crinkly snack bag": "snack_bag", "a chip bag": "snack_bag",
                "a tied white plastic bag": "vinyl_bundle", "a crumpled plastic bag": "vinyl_bundle",
                "a small plastic bottle": "bottle", "a yogurt drink bottle": "bottle",
                "a plastic yogurt cup": "cup", "an empty plastic cup": "cup"}


def polys(masks, W, H):
    out = []
    for m in masks:
        m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        cnts = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        if not cnts:
            out.append([])
            continue
        c = max(cnts, key=cv2.contourArea)
        out.append(cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2).astype(int).tolist())
    return out


class Models:
    def __init__(self):
        t0 = time.time()
        self.fast = FastSAM(os.path.join(WEIGHTS, "FastSAM-s.pt"))
        self.sam = SAM(os.path.join(WEIGHTS, "sam2.1_s.pt"))
        dummy = np.zeros((480, 640, 3), np.uint8)
        self.fast(dummy, verbose=False)
        self.sam(dummy, bboxes=[[10, 10, 100, 100]], verbose=False)
        self.clip, self.pre = clip.load("ViT-B/32", device="cpu")
        with torch.no_grad():
            tf = self.clip.encode_text(clip.tokenize([f"a photo of {p}, seen from above" for p in CLIP_PROMPTS]))
        self.text = tf / tf.norm(dim=-1, keepdim=True)
        print(f"models ready in {time.time() - t0:.1f} s", flush=True)

    def fastsam(self, img):
        res = self.fast(img, retina_masks=True, conf=0.25, iou=0.9, imgsz=1024, verbose=False)
        if res[0].masks is None:
            return []
        return polys(res[0].masks.data.cpu().numpy() > 0.5, img.shape[1], img.shape[0])

    def classify(self, img, polys):
        H, W = img.shape[:2]
        out = []
        for poly in polys:
            p = np.asarray(poly, np.int32).reshape(-1, 2)
            if len(p) < 3:
                out.append({})
                continue
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [p], 1)
            x, y, w, h = cv2.boundingRect(p)
            pad = int(0.15 * max(w, h))
            x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
            crop = img[y0:y1, x0:x1].copy()
            bg = m[y0:y1, x0:x1] == 0
            crop[bg] = (crop[bg] * 0.35).astype(np.uint8)          # dim everything that is not the object
            im = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            with torch.no_grad():
                f = self.clip.encode_image(self.pre(im).unsqueeze(0))
                f = f / f.norm(dim=-1, keepdim=True)
                pr = (100 * f @ self.text.T).softmax(-1)[0].tolist()
            kinds = {}
            for kind, v in zip(CLIP_PROMPTS.values(), pr):
                kinds[kind] = round(kinds.get(kind, 0.0) + v, 3)
            out.append(kinds)
        return out

    def refine(self, img, boxes, points):
        if not boxes:
            return []
        # ONE call: the image is encoded once (2.3 s on this CPU), each object = its box + its own positive point
        if all(points):
            res = self.sam(img, bboxes=boxes, points=[[p] for p in points], labels=[[1]] * len(points), verbose=False)
        else:
            res = self.sam(img, bboxes=boxes, verbose=False)
        if res[0].masks is None:
            return [[] for _ in boxes]
        return polys(res[0].masks.data.cpu().numpy() > 0.5, img.shape[1], img.shape[0])


def make_handler(M):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self._json({"ok": True})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0) or 0)
            q = json.loads(self.rfile.read(n) or b"{}")
            try:
                img = cv2.imread(q["image"])
                if img is None:
                    raise ValueError("cannot read " + q["image"])
                t0 = time.time()
                with LOCK:
                    if self.path == "/fastsam":
                        r = {"ok": True, "polys": M.fastsam(img)}
                    elif self.path == "/classify":
                        r = {"ok": True, "kinds": M.classify(img, q["polys"])}
                    elif self.path == "/refine":
                        r = {"ok": True, "polys": M.refine(img, q["boxes"], q.get("points") or [None] * len(q["boxes"]))}
                    else:
                        return self._json({"ok": False, "error": "unknown"}, 404)
                r["t"] = round(time.time() - t0, 2)
                self._json(r)
            except Exception as e:
                self._json({"ok": False, "error": f"{e.__class__.__name__}: {e}"}, 500)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8097)
    a = ap.parse_args()
    M = Models()
    print(f"sam server on http://localhost:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(M)).serve_forever()


if __name__ == "__main__":
    main()
