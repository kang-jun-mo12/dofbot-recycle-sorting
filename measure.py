#!/usr/bin/env python3
"""Measure the colourful object nearest to a seed point in a wrist-camera frame.

The carton (saturated red / light blue) stands out against the white table and
grey floor, so a saturation threshold isolates it. Claude picks the seed point
by looking at the image; this script returns exact pixel numbers.

Usage: python measure.py frame.jpg [seed_x seed_y] [--sat 80]
Prints: bbox, centroid, median row width, and widths at a few rows.
Writes frame_meas.jpg with the mask outline for a visual check.
"""
import sys

import cv2
import numpy as np


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sat = int(sys.argv[sys.argv.index("--sat") + 1]) if "--sat" in sys.argv else 80
    path = args[0]
    img = cv2.imread(path)
    h, w = img.shape[:2]
    seed = (int(args[1]), int(args[2])) if len(args) >= 3 else (w // 2, h // 2)

    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    mask = ((hsv[..., 1] > sat) & (hsv[..., 2] > 60)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        print("no object found")
        return
    # component containing the seed, else the big component whose centroid is nearest
    lab = labels[min(max(seed[1], 0), h - 1), min(max(seed[0], 0), w - 1)]
    if lab == 0:
        cands = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 1500]
        if not cands:
            print("no object found near seed")
            return
        lab = min(cands, key=lambda i: np.hypot(cents[i][0] - seed[0], cents[i][1] - seed[1]))
    obj = labels == lab
    x, y, bw, bh, area = stats[lab]
    rows = [(r, np.flatnonzero(obj[r])) for r in range(y, y + bh)]
    widths = np.array([c[-1] - c[0] + 1 for _, c in rows if len(c)])
    mids = np.array([(c[-1] + c[0]) / 2 for _, c in rows if len(c)])
    print(f"bbox x={x}..{x + bw - 1} y={y}..{y + bh - 1} area={area} "
          f"touches: left={x == 0} right={x + bw >= w} top={y == 0} bottom={y + bh >= h}")
    print(f"centroid=({cents[lab][0]:.0f},{cents[lab][1]:.0f}) "
          f"median_width={np.median(widths):.0f} max_width={widths.max()} median_mid_x={np.median(mids):.0f}")
    for r in np.linspace(y, y + bh - 1, 7).astype(int):
        c = np.flatnonzero(obj[r])
        if len(c):
            print(f"  row {r}: x {c[0]}..{c[-1]} width {c[-1] - c[0] + 1}")
    out = img.copy()
    cnts, _ = cv2.findContours(obj.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (0, 255, 0), 2)
    cv2.line(out, (w // 2, 0), (w // 2, h), (0, 255, 255), 1)
    cv2.imwrite(path.replace(".jpg", "_meas.jpg"), out)


if __name__ == "__main__":
    main()
