#!/usr/bin/env python3
"""YOLO-seg dataset capture for the recycling objects (laptop side, separate from the collect server).

P (or the button) -> take the external (overhead) camera's full-resolution photo -> scene.analyse() finds every
object on the plate and classifies it -> the photo + a YOLO-seg label file (class id + normalised outline
polygon per object) are saved. The page shows the auto labels; wrong classes can be changed, wrong objects or
whole photos removed (moved to _trash, nothing is hard-deleted).

Dataset:  C:/Users/kangjunmo/dofbot_data/yolo_seg/
            images/<name>.jpg   1296x972 (half of the 2592x1944 sensor; polygons are normalised)
            labels/<name>.txt   "<class id> x1 y1 x2 y2 ..." per object (Ultralytics YOLO-seg format)
            meta/<name>.json    classes, polygons, auto class + reason, robot r, edits
            data.yaml           class names (split train/val when training)

Run:  python label_server.py --port 8096   ->  http://localhost:8096
"""
import argparse
import json
import os
import shutil
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

import classes as K
import scene

HERE = os.path.dirname(os.path.abspath(__file__))
PI = "172.20.10.2"
CAM = f"http://{PI}:8090"
CLASSES = K.CLASSES          # generic type + pose (classes.py), same ids as collect_server
KO = K.KO
SAVE_W, SAVE_H = 1296, 972
PALETTE = [(80, 80, 255), (255, 160, 0), (0, 200, 255), (60, 60, 200), (255, 255, 255),
           (0, 230, 120), (120, 255, 200), (255, 80, 200), (200, 200, 80)]


SAM_URL = "http://127.0.0.1:8097"
PHOTO_ONLY = False     # --photo-only: just save full-res photos (labels are made later on a GPU machine)
REFINE = True          # SAM2.1 refinement (OFF in the launch config since 2026-11-27: it cut only a PART, e.g. a carton top)


def sam_call(path, body):
    r = urllib.request.Request(SAM_URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    j = json.load(urllib.request.urlopen(r, timeout=120))
    if not j.get("ok"):
        raise RuntimeError(j.get("error"))
    return j["polys"]


def rule_items(objs, W, H):
    items = []
    for o in objs:
        cnt = max(cv2.findContours(o["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
                  key=cv2.contourArea)
        poly = cv2.approxPolyDP(cnt, 2.0, True).reshape(-1, 2).astype(float) / [W, H]
        if len(poly) >= 3:
            items.append({"cls": o["cls"], "auto": o["cls"], "why": o["why"], "r": round(o["r"], 1), "src": "rule",
                          "poly": [round(float(v), 5) for v in poly.ravel()]})
    return items


def poly_mask(poly, w, h):
    m = np.zeros((h, w), np.uint8)
    if len(poly) >= 3:
        cv2.fillPoly(m, [np.asarray(poly, np.int32).reshape(-1, 2)], 1)
    return m > 0


def inner_point(m):
    """a point well INSIDE the mask (the centroid can fall outside a bent bag)"""
    d = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(np.argmax(d), d.shape)
    return [int(x), int(y)]


def sam_label(img, small, path, cal, objs):
    """FastSAM proposes every object (also touching ones), the rule detector adds what it missed, SAM2.1 cuts
    each one precisely (box + an inner point), then the rules name it from that mask (generic class)"""
    H, W = img.shape[:2]
    h, w = small.shape[:2]
    sx = W / w
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    plate, papers, papers_big = scene.work_region(hsv, cal)
    plate_s = cv2.resize(plate, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    paper_s = cv2.resize(papers_big, (w, h), interpolation=cv2.INTER_NEAREST) > 0

    def area_cm(m):
        cnt = max(cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
        return float(cv2.contourArea(cal["p2r"](cnt.reshape(-1, 2).astype(float) * sx, 1.5).astype(np.float32)))

    # 1. FastSAM proposals: on the plate, object-sized, not a paper / marker / the plate itself
    cands = []
    for poly in sam_call("/fastsam", {"image": path}):
        m = poly_mask(poly, w, h)
        if m.sum() < 150 or plate_s[m].mean() < 0.25 or paper_s[m].mean() > 0.3:   # .25: objects over the plate EDGE
            continue
        a = area_cm(m)
        if 8.0 <= a <= 150.0:
            cands.append({"m": m, "a": a, "src": "fastsam"})
    rules = [cv2.resize(o["mask"].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0 for o in objs]
    # 2. a bigger proposal wins over its own pieces (cup inside, logo) - unless it holds >= 2 rule objects
    cands.sort(key=lambda c: -c["a"])
    kept = []
    for c in cands:
        if any((c["m"] & k["m"]).sum() > 0.85 * c["m"].sum() for k in kept):
            continue
        inside = [r for r in rules if (r & c["m"]).sum() > 0.6 * max(1, r.sum())]
        if len(inside) >= 2:                          # merged proposal: use the separate rule objects instead
            kept += [{"m": r, "a": area_cm(r), "src": "rule-split"} for r in inside]
            continue
        kept.append(c)
    # 3. rule objects FastSAM missed (e.g. a carton over the plate edge)
    for r, o in zip(rules, objs):
        if not any((r & k["m"]).sum() > 0.4 * max(1, r.sum()) for k in kept):
            kept.append({"m": r, "a": o["feat"]["area"], "src": "rule"})
    if not kept:
        return []
    # 4. SAM2.1: one precise mask per object from its box + an inner point (one image encoding)
    fine = [None] * len(kept)
    if REFINE:
        boxes, points = [], []
        for k in kept:
            ys, xs = np.nonzero(k["m"])
            boxes.append([int(xs.min()) - 5, int(ys.min()) - 5, int(xs.max()) + 5, int(ys.max()) + 5])
            points.append(inner_point(k["m"]))
        fine = sam_call("/refine", {"image": path, "boxes": boxes, "points": points})
    items = []
    for k, poly in zip(kept, fine):
        m, src = k["m"], k["src"]
        if poly:
            mf = poly_mask(poly, w, h)
            if 0.6 <= mf.sum() / max(1, m.sum()) <= 1.6 and paper_s[mf].mean() <= 0.3:
                m, src = mf, src + "+sam2"           # else SAM wandered (grabbed a paper / the plate)
        # 5. class from this mask with the usual rules -> generic class
        full = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        ys, xs = np.nonzero(full)
        xy0 = cal["p2r"](np.array([[xs.mean(), ys.mean()]]), 0.0)[0]
        ob = {"mask": full, "xy0": xy0, "r": float(np.hypot(*xy0)), "px": np.array([xs.mean(), ys.mean()])}
        f = scene.features(img, ob, cal)
        if not (7.0 <= ob["r"] <= 33.0 and 12.0 <= f["area"] <= 130.0 and f["val"] >= 0.4):
            continue                                 # off the work area, too small / big, or dark (clear tape)
        rule_cls, why = scene.classify(f)
        cls = K.FROM_RULE[rule_cls][0]
        cnt = max(cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
        poly_n = cv2.approxPolyDP(cnt, 1.0, True).reshape(-1, 2).astype(float) / [w, h]
        if len(poly_n) < 3:
            continue
        items.append({"cls": cls, "auto": cls, "why": why, "rule_cls": rule_cls, "r": round(ob["r"], 1), "src": src,
                      "poly": [round(float(v), 5) for v in poly_n.ravel()]})
    items.sort(key=lambda it: it["r"])
    return items


class Dataset:
    def __init__(self, root):
        self.root = root
        for d in ("images", "labels", "meta", "_trash", "raw"):
            os.makedirs(os.path.join(root, d), exist_ok=True)
        self.lock = threading.Lock()
        if PHOTO_ONLY:
            return                                   # a photo folder, not a YOLO dataset (no data.yaml)
        with open(os.path.join(root, "data.yaml"), "w", encoding="utf-8") as f:
            f.write(f"path: {root}\ntrain: images\nval: images\n"
                    f"names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
        self.lock = threading.Lock()

    def p(self, kind, name, ext):
        return os.path.join(self.root, kind, name + ext)

    def capture(self):
        t0 = time.time()
        raw = urllib.request.urlopen(f"{CAM}/external_full.jpg", timeout=10).read()
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        t1 = time.time()
        if PHOTO_ONLY:                               # full-res original for later labeling on a GPU machine
            name = time.strftime("%Y%m%d_%H%M%S")
            ok_markers = scene.calib_from_image(img) is not None
            with self.lock:
                with open(self.p("raw", name, ".jpg"), "wb") as f:
                    f.write(raw)                     # exactly the camera JPEG (2592x1944), no re-encoding
                cv2.imwrite(self.p("images", name, ".jpg"), cv2.resize(img, (SAVE_W, SAVE_H), interpolation=cv2.INTER_AREA),
                            [cv2.IMWRITE_JPEG_QUALITY, 85])               # preview for the page
                with open(self.p("meta", name, ".json"), "w", encoding="utf-8") as f:
                    json.dump({"name": name, "objects": [], "photo_only": True, "markers_ok": ok_markers,
                               "src_size": [img.shape[1], img.shape[0]]}, f, indent=1)
            return {"ok": True, "name": name, "objects": [], "t_fetch": round(t1 - t0, 2),
                    "t_analyse": round(time.time() - t1, 2),
                    "method": "사진만 저장" + ("" if ok_markers else " - 마커가 다 안 보임!")}
        cal, objs = scene.analyse(img)
        if cal is None:
            return {"ok": False, "error": "plate markers not visible (uncover the 4 corner markers)"}
        H, W = img.shape[:2]
        name = time.strftime("%Y%m%d_%H%M%S")
        small = cv2.resize(img, (SAVE_W, SAVE_H), interpolation=cv2.INTER_AREA)
        with self.lock:
            cv2.imwrite(self.p("images", name, ".jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 92])
        t2 = time.time()
        try:
            items = sam_label(img, small, self.p("images", name, ".jpg"), cal, objs)
            how = "FastSAM + SAM2.1" if REFINE else "FastSAM"
        except Exception as e:                       # SAM server down -> the rule outlines as before
            print("SAM failed:", e, flush=True)
            items, how = rule_items(objs, W, H), f"rules (SAM unavailable: {e.__class__.__name__})"
        with self.lock:
            self._write(name, {"name": name, "objects": items, "src_size": [W, H], "edited": False, "method": how,
                               "t_fetch": round(t1 - t0, 2), "t_rules": round(t2 - t1, 2),
                               "t_sam": round(time.time() - t2, 2)})
        return {"ok": True, "name": name, "objects": items, "t_fetch": round(t1 - t0, 2),
                "t_analyse": round(time.time() - t1, 2), "method": how}

    def _write(self, name, meta):
        with open(self.p("meta", name, ".json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        with open(self.p("labels", name, ".txt"), "w") as f:
            for o in meta["objects"]:
                f.write(f"{CLASSES.index(o['cls'])} " + " ".join(f"{v:.5f}" for v in o["poly"]) + "\n")

    def meta(self, name):
        with open(self.p("meta", name, ".json"), encoding="utf-8") as f:
            return json.load(f)

    def update(self, name, objects):
        """objects: list aligned with the saved ones; each {"cls": <class>} or null (= remove that object)"""
        with self.lock:
            m = self.meta(name)
            new = []
            for o, u in zip(m["objects"], objects):
                if u is None:
                    continue
                if u.get("cls") in CLASSES:
                    o["cls"] = u["cls"]
                new.append(o)
            m["objects"], m["edited"] = new, True
            self._write(name, m)
        return {"ok": True, "objects": new}

    def trash(self, name):
        with self.lock:
            for kind, ext in (("images", ".jpg"), ("labels", ".txt"), ("meta", ".json"), ("raw", ".jpg")):
                src = self.p(kind, name, ext)
                if os.path.exists(src):
                    shutil.move(src, os.path.join(self.root, "_trash", f"{kind}__{name}{ext}"))
        return {"ok": True}

    def list(self):
        names = sorted((f[:-5] for f in os.listdir(os.path.join(self.root, "meta")) if f.endswith(".json")), reverse=True)
        counts = {c: 0 for c in CLASSES}
        rows = []
        for n in names:
            try:
                m = self.meta(n)
            except Exception:
                continue
            for o in m["objects"]:
                counts[o["cls"]] += 1
            rows.append({"name": n, "n": len(m["objects"]), "edited": m.get("edited", False),
                         "fixed": sum(o["cls"] != o["auto"] for o in m["objects"])})
        return {"images": len(rows), "counts": counts, "rows": rows[:60]}

    def overlay(self, name, sel=-1):
        img = cv2.imread(self.p("images", name, ".jpg"))
        m = self.meta(name)
        H, W = img.shape[:2]
        over = img.copy()
        for k, o in enumerate(m["objects"]):
            pts = (np.array(o["poly"]).reshape(-1, 2) * [W, H]).astype(np.int32)
            col = PALETTE[CLASSES.index(o["cls"])]
            cv2.fillPoly(over, [pts], col)
        img = cv2.addWeighted(over, 0.35, img, 0.65, 0)
        for k, o in enumerate(m["objects"]):
            pts = (np.array(o["poly"]).reshape(-1, 2) * [W, H]).astype(np.int32)
            col = PALETTE[CLASSES.index(o["cls"])]
            cv2.polylines(img, [pts], True, (255, 255, 255) if k == sel else col, 5 if k == sel else 3)
            x, y = pts.mean(0).astype(int)
            cv2.putText(img, str(k + 1), (x - 12, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6)
            cv2.putText(img, str(k + 1), (x - 12, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def make_handler(ds):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def do_GET(self):
            path, _, q = self.path.partition("?")
            if path == "/":
                html = open(os.path.join(HERE, "label.html"), encoding="utf-8").read()
                html = html.replace("__CAM__", CAM).replace("__CLASSES__", json.dumps(CLASSES)) \
                           .replace("__KO__", json.dumps(KO, ensure_ascii=False)) \
                           .replace("__PALETTE__", json.dumps(["#%02x%02x%02x" % (c[2], c[1], c[0]) for c in PALETTE]))
                self._send(200, html.encode(), "text/html; charset=utf-8")
            elif path == "/api/list":
                self._json(ds.list())
            elif path.startswith("/api/meta/"):
                self._json(ds.meta(path[10:]))
            elif path.startswith("/overlay/"):
                sel = int(dict(kv.split("=") for kv in q.split("&") if "=" in kv).get("sel", -1))
                self._send(200, ds.overlay(path[9:].removesuffix(".jpg"), sel), "image/jpeg")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0) or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            try:
                if self.path == "/api/capture":
                    self._json(ds.capture())
                elif self.path == "/api/update":
                    self._json(ds.update(body["name"], body["objects"]))
                elif self.path == "/api/trash":
                    self._json(ds.trash(body["name"]))
                else:
                    self._json({"ok": False, "error": "unknown"}, 404)
            except Exception as e:
                self._json({"ok": False, "error": f"{e.__class__.__name__}: {e}"}, 500)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8096)
    ap.add_argument("--data-dir", default=os.path.expanduser("~/dofbot_data/yolo_seg"))
    ap.add_argument("--no-refine", action="store_true", help="FastSAM outlines only (skip SAM2.1, ~2.3 s faster)")
    ap.add_argument("--photo-only", action="store_true", help="only save full-res photos (no labels) for GPU labeling")
    a = ap.parse_args()
    global REFINE, PHOTO_ONLY
    REFINE = not a.no_refine
    PHOTO_ONLY = a.photo_only
    ds = Dataset(a.data_dir)
    print(f"label server on http://localhost:{a.port}  (dataset -> {a.data_dir})", flush=True)
    ThreadingHTTPServer(("", a.port), make_handler(ds)).serve_forever()


if __name__ == "__main__":
    main()
