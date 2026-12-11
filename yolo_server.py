#!/usr/bin/env python3
"""YOLO-seg 인식 서버 (노트북, ML 가상환경 dofbot_ml 에서 실행).

수집 서버(collect_server.py, Python310)는 ultralytics가 없어서, 항공캠 사진을 이 서버에 보내 물체를 받습니다.
모델은 GitHub 저장소 kang-jun-mo12/dofbot-recycle-seg 에서 학습한 것 (기본: 가장 최근 models/dofbot_seg_labelfix.pt).
학습 때와 똑같이 판 밖을 회색으로 가리고(dofbot_seg.board.mask_outside) 입력 1536으로 예측합니다.

  POST /detect   body = JPEG (원본 2592x1944)  ->  {"objects": [{"cls", "id", "conf", "poly": [[x, y], ...]}],
                 "proposals": [poly, ...] (FastSAM, 종류 무관 물체 후보), "token", "ms"}
  POST /classify {"token": <detect 가 준 값>, "polys": [poly, ...]}  ->  {"results": [CLIP 종류/통 확률 (clip_cls.py)]}
  GET  /info     모델 경로, 클래스 목록

2026-12-10 일반화: YOLO 는 우리 6개 물체로만 학습해서 처음 보는 다른 조 물체를 못 찾거나 종류를 틀린다.
 - FastSAM(segment-everything)이 판 위의 물체 후보를 종류와 상관없이 모두 잘라 준다 (--no-proposals 로 끔).
 - CLIP(clip_cls.ClipKind, ViT-B/16, 8뷰 TTA, 우리 물체 갤러리)이 후보마다 종류를 판단한다 (--no-clip 로 끔).
 후보 거르기(판/색종이/반원/크기)와 YOLO+CLIP 합치기는 scene_yolo.analyse 가 한다 (보정이 거기 있음).

실행:  C:/Users/kangjunmo/dofbot_ml/Scripts/python.exe yolo_server.py [--port 8099] [--model ...]
"""
import argparse
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

REPO = Path("C:/Users/kangjunmo/dofbot_seg_latest")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--model", default=None, help="기본: <repo>/models/dofbot_seg_labelfix.pt")
    ap.add_argument("--imgsz", type=int, default=1536)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--no-proposals", action="store_true", help="FastSAM 물체 후보 끄기")
    ap.add_argument("--no-clip", action="store_true", help="CLIP 종류 분류 끄기")
    ap.add_argument("--clip-models", default="ViT-B/16")
    ap.add_argument("--clip-tta", type=int, default=8, choices=(1, 8))
    a = ap.parse_args()

    repo = Path(a.repo)
    sys.path.insert(0, str(repo))
    from dofbot_seg.board import load_board, board_mask, FILL  # noqa: E402
    _bm = {}

    def mask_outside(img, board):
        """same as dofbot_seg.board.mask_outside, but the widened plate mask (a 241 px dilation, 2.3 s on the CPU) is
        made once per image size - the plate never moves (speed 2026-12-10)"""
        H_, W_ = img.shape[:2]
        if (H_, W_) not in _bm:
            _bm[(H_, W_)] = ~board_mask(board, H_, W_)
        out = img.copy()
        out[_bm[(H_, W_)]] = FILL
        return out
    from ultralytics import YOLO                               # noqa: E402
    import torch                                               # noqa: E402
    # 2026-12-10: torch used 4 of the 8 CPU threads; 8 made YOLO ~10 % faster (2.9 -> 2.55 s per photo)
    torch.set_num_threads(os.cpu_count() or 4)

    model_path = Path(a.model) if a.model else repo / "models" / "dofbot_seg_labelfix.pt"
    model = YOLO(str(model_path))
    board = load_board()
    names = model.names
    # 첫 예측은 느리므로 미리 한 번
    model.predict(np.full((1944, 2592, 3), 114, np.uint8), imgsz=a.imgsz, conf=a.conf, verbose=False)
    print(f"model {model_path.name}, classes {list(names.values())}", flush=True)
    import threading
    lock = threading.Lock()                          # CPU 하나: 모델 호출은 한 번에 하나
    fast = None
    if not a.no_proposals:
        from ultralytics import FastSAM              # noqa: E402
        fast = FastSAM("C:/Users/kangjunmo/dofbot_ml/weights/FastSAM-s.pt")
        fast(np.zeros((480, 640, 3), np.uint8), verbose=False)
    clipk = None
    if not a.no_clip:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from clip_cls import ClipKind                # noqa: E402
        clipk = ClipKind(models=tuple(a.clip_models.split(",")), tta=a.clip_tta)
        print(f"CLIP {a.clip_models} tta {a.clip_tta}", flush=True)
    cache = {}                                       # token -> 원본 사진 (최근 4장)
    sam_ = {}

    def sam_box(q):
        """2026-12-10: SAM2.1 mask inside a box (a carton on the plate whose top sticks out over the white table:
        YOLO / GrabCut leak into the table, SAM keeps the carton). q = {"image": path, "box": [x0,y0,x1,y1],
        "out": png path} -> writes the mask PNG"""
        t0 = time.time()
        with lock:
            if "m" not in sam_:
                from ultralytics import SAM          # noqa: E402
                sam_["m"] = SAM("C:/Users/kangjunmo/dofbot_ml/weights/sam2.1_s.pt")
            img = cv2.imread(q["image"])
            r = sam_["m"](img, bboxes=[[float(v) for v in q["box"]]], verbose=False)[0]
        m = (r.masks.data[0].cpu().numpy() > 0.5).astype(np.uint8) * 255
        if m.shape != img.shape[:2]:
            m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(q["out"], m)
        return {"out": q["out"], "px": int((m > 0).sum()), "ms": int((time.time() - t0) * 1000)}

    def proposals(img, masked=None):
        """FastSAM segment-everything (판 밖은 회색으로 가린 사진). 너무 작거나(< 1500 px) 큰(> 25 만 px) 것은 뺌"""
        # speed 2026-12-10: the ~100-130 masks are kept at the model's size (768 x 1024) and only their outlines are
        # scaled to the photo - blowing every mask up to 2592 x 1944 took 3.2 s, this 0.8 s (same proposals, median
        # overlap 0.96 on the 17:03 photo)
        from ultralytics.utils import ops
        res = fast(masked if masked is not None else mask_outside(img, board), retina_masks=False, conf=0.25, iou=0.9, imgsz=1024, verbose=False)[0]
        out = []
        if res.masks is None:
            return out
        data = (res.masks.data.cpu().numpy() > 0.5).astype(np.uint8)
        sh = data.shape[1:]
        for m in data:
            cnts = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
            if not cnts:
                continue
            c = ops.scale_coords(sh, max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float32),
                                 img.shape[:2]).reshape(-1, 1, 2)
            if not 1500 <= cv2.contourArea(c) <= 250000:
                continue
            out.append(cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2).round().astype(int).tolist())
        return out

    def detect(img):
        t0 = time.time()
        with lock:
            return _detect(img, t0)

    def _detect(img, t0):
        mo = mask_outside(img, board)
        t_mask = time.time()
        r = model.predict(mo, imgsz=a.imgsz, conf=a.conf, retina_masks=True,
                          verbose=False)[0]
        objs = []
        if r.masks is not None:
            for poly, c, p in zip(r.masks.xy, r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                if len(poly) < 3:
                    continue
                objs.append({"cls": names[int(c)], "id": int(c), "conf": round(float(p), 3),
                             "poly": np.round(poly, 1).tolist()})
        t_yolo = time.time()
        props = proposals(img, mo) if fast is not None else []
        t_props = time.time()
        token = f"{time.time():.6f}"
        cache[token] = img
        for k in sorted(cache)[:-4]:
            cache.pop(k, None)
        return {"objects": objs, "proposals": props, "token": token, "ms": int((time.time() - t0) * 1000),
                "ms_parts": {"mask": int((t_mask - t0) * 1000), "yolo": int((t_yolo - t_mask) * 1000),
                             "fastsam": int((t_props - t_yolo) * 1000)}}

    def classify(q):
        if clipk is None:
            raise RuntimeError("CLIP off (--no-clip)")
        img = cache.get(q.get("token"))
        if img is None:
            raise RuntimeError("unknown token (사진을 먼저 /detect 로 보내야 함)")
        H, W = img.shape[:2]
        masks = []
        for poly in q["polys"]:
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [np.asarray(poly, np.float32).round().astype(np.int32)], 1)
            masks.append(m.astype(bool))
        t0 = time.time()
        with lock:
            res = clipk.classify(img, masks) if masks else []
        return {"results": res, "ms": int((time.time() - t0) * 1000)}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path.startswith("/info"):
                return self._send({"model": str(model_path), "classes": [names[i] for i in sorted(names)],
                                   "imgsz": a.imgsz, "conf": a.conf, "proposals": fast is not None,
                                   "clip": None if clipk is None else {"models": a.clip_models, "tta": a.clip_tta}})
            self._send({"error": "not found"}, 404)

        def do_POST(self):
            if self.path.startswith("/classify"):
                n = int(self.headers.get("Content-Length", 0))
                try:
                    return self._send(classify(json.loads(self.rfile.read(n) or b"{}")))
                except Exception as e:                   # noqa: BLE001
                    return self._send({"error": f"{e.__class__.__name__}: {e}"}, 500)
            if self.path.startswith("/sam_box"):
                n = int(self.headers.get("Content-Length", 0))
                try:
                    return self._send(sam_box(json.loads(self.rfile.read(n) or b"{}")))
                except Exception as e:                   # noqa: BLE001
                    return self._send({"error": f"{e.__class__.__name__}: {e}"}, 500)
            if not self.path.startswith("/detect"):
                return self._send({"error": "not found"}, 404)
            n = int(self.headers.get("Content-Length", 0))
            img = cv2.imdecode(np.frombuffer(self.rfile.read(n), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return self._send({"error": "bad image"}, 400)
            try:
                self._send(detect(img))
            except Exception as e:                       # noqa: BLE001
                self._send({"error": f"{e.__class__.__name__}: {e}"}, 500)

    print(f"YOLO server on http://localhost:{a.port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
