"""2026-12-07 relabel, step 4 (local, after reviewing all 292 sheets on 2026-12-10):
- the forbidden paper is grown along strongly paper-coloured pixels (blue / green only; red would eat the Picnic)
  touching it: the footprint misses the paper's outer 3-5 mm and SAM kept that strip next to standing cartons
- labels are cut by it (largest piece, holes filled)
- 190252/190255: SAM bit into the white top against the white table -> the paper-free YOLO outline instead
- 190336-190405 (9 photos, blurred carton right in front of the robot base): no trustworthy boundary -> left out
"""
import json, os, shutil, sys
import cv2, numpy as np
B = "C:/Users/kangjunmo/dofbot_data/labels_20261207/"
I = "C:/Users/kangjunmo/seg_push/data/images_20261207/"
USE_YOLO = {"190252", "190255"}
DROP = {"190336", "190338", "190341", "190344", "190349", "190352", "190357", "190400", "190405"}
# Picnic sky blue is hue 90-100 (measured 2026-12-10) -> blue paper grown only over hue 105-130, green over 60-85,
# and each only from the forbidden pixels of ITS colour
STRONG = {"blue": ((105, 140, 50), (130, 255, 255)), "green": ((60, 90, 50), (85, 255, 255))}
os.makedirs(B + "final_json", exist_ok=True)
log = []
for f in sorted(os.listdir(B + "sam_json")):
    st = f[:-5]; s = st[9:]
    if s in DROP:
        log.append((s, "dropped")); continue
    img = cv2.imread(I + st + ".jpg"); H, W = img.shape[:2]; hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    J = json.load(open(B + "sam_json/" + f)); P = json.load(open(B + f"prompts/{st}.json"))
    fb = cv2.imread(B + f"prompts/{st}_forbid.png", 0) > 0
    grow = fb.copy()
    for lo, hi in STRONG.values():
        strong = cv2.inRange(hsv, lo, hi) > 0
        g = fb & strong
        for _ in range(12):                   # up to ~60 px along this paper's strong colour
            nxt = (cv2.dilate(g.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & strong
            if (nxt == g).all(): break
            g = nxt
        grow |= g
    m = np.zeros((H, W), np.uint8)
    pts = P["clean_poly"] if s in USE_YOLO else J["shapes"][0]["points"]
    cv2.fillPoly(m, [np.asarray(pts, np.float32).round().astype(np.int32)], 1)
    before = int(m.sum())
    m = cv2.morphologyEx((m.astype(bool) & ~grow).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, sts, _ = cv2.connectedComponentsWithStats(m)
    m = (lab == 1 + int(np.argmax(sts[1:, 4]))).astype(np.uint8)
    cnt = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    eps = 0.0015 * cv2.arcLength(cnt, True)
    poly = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2).astype(float).tolist()
    J["shapes"][0]["points"] = poly
    J["shapes"][0]["source"] = ("yolo26m paper-free outline" if s in USE_YOLO else "sam2.1_l relabel") + " + paper edge cut"
    J["reviewed"] = True
    json.dump(J, open(B + "final_json/" + f, "w"), ensure_ascii=False)
    cut = before - int(m.sum())
    log.append((s, cut))
cuts = [(s, c) for s, c in log if c != "dropped" and c > 150]
print(len([1 for _, c in log if c != "dropped"]), "labels kept,", sum(c == "dropped" for _, c in log), "dropped;",
      len(cuts), "labels lost >150 px of paper edge:", cuts)
