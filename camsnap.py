#!/usr/bin/env python3
"""Save one frame from both DOFBOT cameras side by side (external full-res scaled + wrist).
Usage: python camsnap.py OUT.jpg"""
import sys
import urllib.request

import cv2
import numpy as np

BASE = "http://172.20.10.2:8090"


def jpeg(url):
    return cv2.imdecode(np.frombuffer(urllib.request.urlopen(url, timeout=8).read(), np.uint8), 1)


def mjpeg_frame(url):
    r, buf = urllib.request.urlopen(url, timeout=8), b""
    while True:
        buf += r.read(8192)
        a = buf.find(b"\xff\xd8")
        z = buf.find(b"\xff\xd9", a)
        if a != -1 and z != -1:
            return cv2.imdecode(np.frombuffer(buf[a:z + 2], np.uint8), 1)


ext = cv2.resize(jpeg(BASE + "/external_full.jpg"), (800, 600))
wr = cv2.resize(mjpeg_frame(BASE + "/wrist.mjpg"), (800, 600))
cv2.imwrite(sys.argv[1], np.hstack([ext, wr]))
print("saved", sys.argv[1])
