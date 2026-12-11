#!/usr/bin/env python3
"""Grab one fresh frame from each DOFBOT camera stream and save them side by
side with a labelled pixel grid (left = external, right = wrist).

Usage: python snap.py out.jpg [--no-grid]
"""
import sys
import urllib.request

import cv2
import numpy as np

BASE = "http://172.20.10.2:8090"


def grab(name, skip=2):
    r = urllib.request.urlopen(f"{BASE}/{name}.mjpg", timeout=6)
    buf, n, jpg = b"", 0, None
    try:
        while n < skip:
            buf += r.read(8192)
            a = buf.find(b"\xff\xd8")
            b = buf.find(b"\xff\xd9", a + 2)
            if a != -1 and b != -1:
                jpg, buf, n = buf[a:b + 2], buf[b + 2:], n + 1
    finally:
        r.close()
    return cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)


def grid(img, step=80):
    out = img.copy()
    h, w = out.shape[:2]
    for x in range(step, w, step):
        cv2.line(out, (x, 0), (x, h), (0, 255, 255), 1)
        cv2.putText(out, str(x), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    for y in range(step, h, step):
        cv2.line(out, (0, y), (w, y), (0, 255, 255), 1)
        cv2.putText(out, str(y), (2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    cv2.drawMarker(out, (w // 2, h // 2), (0, 0, 255), cv2.MARKER_CROSS, 16, 1)
    return out


def main():
    out = sys.argv[1]
    use_grid = "--no-grid" not in sys.argv
    ext, wrist = grab("external"), grab("wrist")
    cv2.imwrite(out.replace(".jpg", "_ext_raw.jpg"), ext)
    cv2.imwrite(out.replace(".jpg", "_wrist_raw.jpg"), wrist)
    if use_grid:
        ext, wrist = grid(ext), grid(wrist)
    cv2.imwrite(out, np.hstack([ext, wrist]))
    print("saved", out, ext.shape, wrist.shape)


if __name__ == "__main__":
    main()
