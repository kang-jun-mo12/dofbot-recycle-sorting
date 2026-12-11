#!/usr/bin/env python3
"""YOLO-World (open-vocabulary) test on the laptop CPU - run with the dofbot_ml venv.
Text prompts describe the GENERIC kinds (not our products), so unseen instances (Test 2) can still be found.
usage: C:/Users/kangjunmo/dofbot_ml/Scripts/python world_test.py sam_test/dbg5.jpg"""
import os
import sys
import time

import cv2
from ultralytics import YOLOWorld

W = "C:/Users/kangjunmo/dofbot_ml/weights"
# prompt -> generic kind (pose is decided later from the mask geometry)
PROMPTS = {"crumpled paper ball": "paper_ball", "milk carton": "carton", "juice box": "carton",
           "snack bag": "snack_bag", "chip bag": "snack_bag", "plastic bag": "vinyl_bundle",
           "plastic bottle": "bottle", "small yogurt drink bottle": "bottle", "plastic cup": "cup",
           "yogurt cup": "cup"}


def main():
    img = cv2.imread(sys.argv[1])
    os.chdir(W)                                       # weights land here
    m = YOLOWorld("yolov8s-worldv2.pt")
    t0 = time.time()
    m.set_classes(list(PROMPTS))
    print(f"set_classes (CLIP text encoding) {time.time() - t0:.1f} s")
    m.save(os.path.join(W, "yolo_world_recycle.pt"))  # classes baked in -> no CLIP needed at run time
    m(img, conf=0.05, verbose=False)
    t0 = time.time()
    r = m(img, conf=0.05, iou=0.5, verbose=False)[0]
    dt = time.time() - t0
    vis = img.copy()
    names = list(PROMPTS)
    for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(vis, f"{names[int(c)]} {s:.2f}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        print(f"  {names[int(c)]:26s} -> {PROMPTS[names[int(c)]]:12s} conf {s:.2f}  box {x1},{y1},{x2},{y2}")
    cv2.putText(vis, f"YOLO-World v2 s: {dt:.2f} s CPU", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
    out = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "world_result.jpg")
    cv2.imwrite(out, vis)
    print(f"detect {dt:.2f} s -> {out}")


if __name__ == "__main__":
    main()
