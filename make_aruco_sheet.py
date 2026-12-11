#!/usr/bin/env python3
"""Make a printable A4 sheet of ArUco markers for camera-to-robot (extrinsic) calibration.

Default: DICT_4X4_50, IDs 0-5, 50 mm markers (black square edge to edge), 2 x 3 grid.
Each marker has a dashed cut line with a white quiet zone, and tick marks on the
cut line that line up with the marker's centre lines, so after taping a marker
down you can measure its centre from the robot base with a ruler.

Usage: python make_aruco_sheet.py OUT.pdf [--ids 0-5 --size 50]
"""
import argparse

import cv2
from PIL import Image, ImageDraw, ImageFont

DPI = 300
PAGE_MM = (210.0, 297.0)  # A4 portrait
QUIET = 12.0              # white margin around each marker, mm


def px(mm):
    return int(round(mm * DPI / 25.4))


def marker_bits(dictionary, marker_id):
    n = dictionary.markerSize + 2                      # data bits + 1-bit black border each side
    return cv2.aruco.generateImageMarker(dictionary, marker_id, n) > 127, n


def draw_marker(d, dictionary, marker_id, x0, y0, size):
    bits, n = marker_bits(dictionary, marker_id)
    cell = size / n
    for r in range(n):
        for c in range(n):
            if not bits[r, c]:                         # black cell; edges rounded from exact mm
                d.rectangle([px(x0 + c * cell), px(y0 + r * cell),
                             px(x0 + (c + 1) * cell) - 1, px(y0 + (r + 1) * cell) - 1], fill=0)


def dashed_rect(d, x0, y0, x1, y1, dash=2.0):
    for a, b, horiz, fixed in ((x0, x1, True, y0), (x0, x1, True, y1), (y0, y1, False, x0), (y0, y1, False, x1)):
        t = a
        while t < b:
            e = min(t + dash, b)
            if horiz:
                d.line([px(t), px(fixed), px(e), px(fixed)], fill=150, width=px(0.25))
            else:
                d.line([px(fixed), px(t), px(fixed), px(e)], fill=150, width=px(0.25))
            t += 2 * dash


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--ids", default="0-5")
    ap.add_argument("--size", type=float, default=50.0, help="marker size in mm (outer black square)")
    a = ap.parse_args()
    lo, hi = (int(v) for v in a.ids.split("-"))
    ids = list(range(lo, hi + 1))
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    W, H = px(PAGE_MM[0]), px(PAGE_MM[1])
    img = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", px(3.2))
        big = ImageFont.truetype("arialbd.ttf", px(4.5))
    except OSError:
        font = big = ImageFont.load_default()

    cols, cell_w, cell_h = 2, a.size + 2 * QUIET, a.size + 2 * QUIET + 8
    rows = (len(ids) + cols - 1) // cols
    gx0 = (PAGE_MM[0] - cols * cell_w) / 2
    gy0 = (PAGE_MM[1] - rows * cell_h) / 2 + 4

    for k, mid in enumerate(ids):
        cx0 = gx0 + (k % cols) * cell_w
        cy0 = gy0 + (k // cols) * cell_h
        mx, my = cx0 + QUIET, cy0 + QUIET
        draw_marker(d, dictionary, mid, mx, my, a.size)
        bx0, by0, bx1, by1 = cx0 + 1, cy0 + 1, cx0 + cell_w - 1, cy0 + a.size + 2 * QUIET - 1
        dashed_rect(d, bx0, by0, bx1, by1)
        mcx, mcy = mx + a.size / 2, my + a.size / 2
        for (x, y, dx, dy) in ((mcx, by0, 0, 1), (mcx, by1, 0, -1), (bx0, mcy, 1, 0), (bx1, mcy, -1, 0)):
            d.line([px(x), px(y), px(x + 5 * dx), px(y + 5 * dy)], fill=0, width=px(0.35))
        d.text((px(mx), px(by1 + 1.5)), f"ID {mid}", fill=0, font=big)
        d.text((px(mx + 16), px(by1 + 2.3)), f"4x4_50  {a.size:.0f} mm", fill=90, font=font)

    sy = px(gy0 / 2)
    d.line([px(gx0), sy, px(gx0 + 100), sy], fill=0, width=px(0.4))
    for t in range(0, 101, 10):
        h = 2.5 if t % 50 == 0 else 1.5
        d.line([px(gx0 + t), sy - px(h), px(gx0 + t), sy + px(h)], fill=0, width=px(0.3))
    d.text((px(gx0 + 103), sy - px(1.8)), "100 mm (check print scale)", fill=0, font=font)
    notes = ["ArUco DICT_4X4_50. Print at 100% / Actual size (no 'fit to page').",
             "Cut on the dashed lines and keep the white margin. Ticks mark the marker centre lines."]
    for i, line in enumerate(notes):
        d.text((px(gx0), px(PAGE_MM[1] - gy0 / 2 - 2.5 + i * 5)), line, fill=0, font=font)

    img.save(a.out, "PDF", resolution=DPI)
    if a.out.endswith(".pdf"):
        img.save(a.out[:-4] + "_preview.png")
    print(f"saved {a.out}: IDs {ids}, {a.size} mm markers on A4")


if __name__ == "__main__":
    main()
