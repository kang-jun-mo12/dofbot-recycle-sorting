#!/usr/bin/env python3
"""Take the current external photo, find objects with scene.py, write SAM box prompts (normal Python).
Output: sam_test/test.jpg (1296x972), sam_test/rule_<k>.png, sam_test/prompts.json"""
import json
import os
import urllib.request

import cv2
import numpy as np

import scene

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "sam_test")
W2, H2 = 1296, 972


def main():
    os.makedirs(D, exist_ok=True)
    img = cv2.imdecode(np.frombuffer(urllib.request.urlopen("http://172.20.10.2:8090/external_full.jpg", timeout=10).read(),
                                     np.uint8), cv2.IMREAD_COLOR)
    cal, objs = scene.analyse(img)
    if cal is None:
        raise SystemExit("markers not visible")
    sx, sy = W2 / img.shape[1], H2 / img.shape[0]
    cv2.imwrite(os.path.join(D, "test.jpg"), cv2.resize(img, (W2, H2), interpolation=cv2.INTER_AREA))
    out = []
    for k, o in enumerate(objs):
        m = cv2.resize(o["mask"].astype(np.uint8), (W2, H2), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(os.path.join(D, f"rule_{k}.png"), m * 255)
        ys, xs = np.nonzero(m)
        pad = 6
        out.append({"cls": o["cls"], "box": [float(xs.min() - pad), float(ys.min() - pad), float(xs.max() + pad), float(ys.max() + pad)],
                    "rule_mask": f"rule_{k}.png"})
    json.dump({"image": "test.jpg", "objects": out}, open(os.path.join(D, "prompts.json"), "w", encoding="utf-8"), indent=1)
    print(len(out), "objects:", [o["cls"] for o in out])


if __name__ == "__main__":
    main()
