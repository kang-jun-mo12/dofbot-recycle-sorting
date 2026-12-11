#!/usr/bin/env python3
"""SAM speed / quality check on the laptop CPU (run with the dofbot_ml venv).

Input:  sam_test/prompts.json  (made by sam_prompts.py with the normal Python: image + per-object box/class/rule mask)
Output: sam_test/compare_<model>.jpg  (rule outline yellow, SAM mask filled) and a timing table.

usage:  C:/Users/kangjunmo/dofbot_ml/Scripts/python sam_bench.py mobile_sam.pt sam2.1_s.pt
"""
import json
import os
import sys
import time

import cv2
import numpy as np
from ultralytics import SAM, FastSAM

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "sam_test")


def main():
    P = json.load(open(os.path.join(D, "prompts.json"), encoding="utf-8"))
    img = cv2.imread(os.path.join(D, P["image"]))
    H, W = img.shape[:2]
    boxes = [o["box"] for o in P["objects"]]
    rule = [cv2.imread(os.path.join(D, o["rule_mask"]), 0) > 0 for o in P["objects"]]
    for name in sys.argv[1:]:
        model = FastSAM(name) if name.lower().startswith("fastsam") else SAM(name)
        t0 = time.time()
        model(img, bboxes=boxes[:1], verbose=False)            # warm-up (first call loads / compiles)
        t_warm = time.time() - t0
        times = []
        for _ in range(2):
            t0 = time.time()
            res = model(img, bboxes=boxes, verbose=False)
            times.append(time.time() - t0)
        masks = res[0].masks.data.cpu().numpy() > 0.5 if res[0].masks is not None else []
        vis = img.copy()
        over = img.copy()
        ious = []
        for k, o in enumerate(P["objects"]):
            m = cv2.resize(masks[k].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 if k < len(masks) else None
            col = (0, 140, 255) if k % 2 else (255, 80, 200)
            if m is not None:
                over[m] = col
                inter, uni = (m & rule[k]).sum(), (m | rule[k]).sum()
                ious.append(inter / max(1, uni))
            cnt = cv2.findContours(rule[k].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
            cv2.drawContours(vis, cnt, -1, (0, 255, 255), 2)
            x1, y1, x2, y2 = map(int, o["box"])
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 255, 255), 1)
            cv2.putText(vis, f"{k + 1}:{o['cls']}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        out = cv2.addWeighted(over, 0.45, vis, 0.55, 0)
        cv2.putText(out, f"{name}: {np.mean(times):.2f} s / photo ({len(boxes)} objects), CPU", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
        cv2.imwrite(os.path.join(D, f"compare_{os.path.splitext(name)[0]}.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if name.lower().startswith("fastsam"):
            t0 = time.time()
            ev = model(img, retina_masks=True, conf=0.4, iou=0.9, verbose=False)
            t_ev = time.time() - t0
            allm = ev[0].masks.data.cpu().numpy() > 0.5 if ev[0].masks is not None else []
            o2 = img.copy()
            rng = np.random.default_rng(1)
            for m in allm:
                m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                if m.mean() > 0.05:
                    continue                                   # skip table / plate size regions
                o2[m] = rng.integers(60, 255, 3)
            ev_img = cv2.addWeighted(o2, 0.5, img, 0.5, 0)
            cv2.putText(ev_img, f"{name} everything mode: {t_ev:.2f} s, {len(allm)} masks", (15, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
            cv2.imwrite(os.path.join(D, f"everything_{os.path.splitext(name)[0]}.jpg"), ev_img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            print(f"{name:16s} everything mode {t_ev:5.2f} s, {len(allm)} masks", flush=True)
        print(f"{name:16s} first call {t_warm:5.2f} s | per photo {np.mean(times):5.2f} s | "
              f"IoU vs rule masks: " + " ".join(f"{v:.2f}" for v in ious), flush=True)


if __name__ == "__main__":
    main()
