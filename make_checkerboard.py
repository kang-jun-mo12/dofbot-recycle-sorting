#!/usr/bin/env python3
"""Make a printable A4-landscape checkerboard PDF for camera (intrinsic) calibration.

Default: 10 x 7 squares of 25 mm  ->  9 x 6 inner corners, 250 x 175 mm board,
plus a 100 mm scale bar to check that the printer used 100 % (actual size).

Usage: python make_checkerboard.py OUT.pdf [--cols 10 --rows 7 --square 25]
"""
import argparse

from PIL import Image, ImageDraw, ImageFont

DPI = 300
PAGE_MM = (297.0, 210.0)  # A4 landscape


def px(mm):
    return int(round(mm * DPI / 25.4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--cols", type=int, default=10)
    ap.add_argument("--rows", type=int, default=7)
    ap.add_argument("--square", type=float, default=25.0, help="square size in mm")
    a = ap.parse_args()

    W, H = px(PAGE_MM[0]), px(PAGE_MM[1])
    img = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(img)

    bw, bh = a.cols * a.square, a.rows * a.square
    x0, y0 = (PAGE_MM[0] - bw) / 2, (PAGE_MM[1] - bh) / 2
    # each edge is rounded from its exact mm position, so the total size stays exact
    for r in range(a.rows):
        for c in range(a.cols):
            if (r + c) % 2 == 0:
                d.rectangle([px(x0 + c * a.square), px(y0 + r * a.square),
                             px(x0 + (c + 1) * a.square) - 1, px(y0 + (r + 1) * a.square) - 1], fill=0)

    try:
        font = ImageFont.truetype("arial.ttf", px(3.2))
    except OSError:
        font = ImageFont.load_default()

    # 100 mm scale bar in the top margin
    sy = px(y0 / 2)
    d.line([px(x0), sy, px(x0 + 100), sy], fill=0, width=px(0.4))
    for t in range(0, 101, 10):
        h = 2.5 if t % 50 == 0 else 1.5
        d.line([px(x0 + t), sy - px(h), px(x0 + t), sy + px(h)], fill=0, width=px(0.3))
    d.text((px(x0 + 103), sy - px(1.8)), "100 mm  (measure: must be exactly 100 mm)", fill=0, font=font)

    note = (f"Checkerboard {a.cols} x {a.rows} squares, square = {a.square:.1f} mm, "
            f"inner corners = {a.cols - 1} x {a.rows - 1}.  Print at 100% / Actual size (no 'fit to page'). "
            f"Glue flat on a rigid board.")
    d.text((px(x0), px(y0 + bh + (PAGE_MM[1] - y0 - bh) / 2) - px(1.8)), note, fill=0, font=font)

    img.save(a.out, "PDF", resolution=DPI)
    print(f"saved {a.out}: page {PAGE_MM[0]}x{PAGE_MM[1]} mm, board {bw}x{bh} mm, "
          f"{a.cols - 1}x{a.rows - 1} inner corners")


if __name__ == "__main__":
    main()
