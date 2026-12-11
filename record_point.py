#!/usr/bin/env python3
"""Record one calibration touch point: averaged servo read-back + a full-res external frame.
Usage: python record_point.py OUT_DIR K"""
import json, math, sys, urllib.request
import numpy as np, cv2
import armctl
out, k = sys.argv[1], int(sys.argv[2])
reads = [json.load(urllib.request.urlopen("http://172.20.10.2:8091/api/servos", timeout=5))["servos"] for _ in range(3)]
s = [round(sum(r[i] for r in reads) / 3, 1) for i in range(6)]
img = cv2.imdecode(np.frombuffer(urllib.request.urlopen("http://172.20.10.2:8090/external_full.jpg", timeout=8).read(), np.uint8), 1)
cv2.imwrite(f"{out}/pt{k}.jpg", img)
f = armctl.fk(*s[1:4]); yaw = math.radians(s[0] - 90)
rec = {"servos": s, "fk_r": f["tip"][0], "fk_z": f["tip"][1], "fk_x": f["tip"][0] * math.cos(yaw),
       "fk_y": f["tip"][0] * math.sin(yaw), "pitch": f["pitch"]}
json.dump(rec, open(f"{out}/pt{k}.json", "w"))
print("servos", s, "| FK x %.1f y %.1f z %.1f pitch %.0f" % (rec["fk_x"], rec["fk_y"], rec["fk_z"], rec["pitch"]))
cv2.imwrite(f"{out}/pt{k}_small.jpg", cv2.resize(img, (1037, 778)))
