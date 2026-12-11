#!/usr/bin/env python3
"""4-marker layout for the half-disc task (no checkerboard): marker sheet PDF + layout pictures.

Markers DICT_4X4_50, 50 mm: IDs 10-13 around the half disc (outside it), 14-15 spares.
Calibration idea: touch the robot-side corner of each marker once with the closed fingertip
(robot coordinates), then every session the camera finds the markers and computes its pose.

Usage: python make_4marker_layout.py OUT_DIR
"""
import json
import math
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

import make_assembly_guide as G
import make_semicircle_targets as M

SIZE = 50.0                       # marker (black square) mm
QUIET = 10.0                      # white margin mm
MARKERS = {10: (40.0, 270.0), 11: (195.0, 195.0), 12: (195.0, -195.0), 13: (40.0, -270.0)}
SPARES = [14, 15]
BINS = {"종이 (파랑)": (115.0, 255.0), "비닐 (초록)": (115.0, -255.0), "플라스틱 (빨강)": (265.0, 0.0)}
BIN = 70.0


def touch_corner(X, Y):
    """black-square corner of the marker nearest to O (the one to touch)"""
    h = SIZE / 2
    return min([(X - h, Y - h), (X + h, Y - h), (X + h, Y + h), (X - h, Y + h)], key=lambda p: math.hypot(*p))


def side_text(X, Y):
    return f"앞 {X / 10:.1f} cm · {'왼쪽' if Y > 0 else '오른쪽'} {abs(Y) / 10:.1f} cm"


# ------------------------------------------------------------------ PDF
def marker_sheet():
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    px = M.px
    W, H = px(M.A4[0]), px(M.A4[1])
    page = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(page)
    f, fb, fs = M.font(3.4), M.font(4.6, True), M.font(2.9)
    d.text((px(12), px(8)), "반원 과제용 ArUco 마커 4개 (+예비 2) · DICT_4X4_50 · 50 mm", fill=0, font=fb)
    d.text((px(12), px(15)), "점선대로 오려 흰 여백을 남기고, 배치 안내대로 반원 바깥 아크릴판에 붙입니다. '↑ 로봇 앞쪽'이 로봇 앞을 향하게.",
           fill=0, font=f)
    cw, ch = SIZE + 2 * QUIET + 14, SIZE + 2 * QUIET + 16
    gx0, gy0 = (M.A4[0] - 2 * cw) / 2, 26.0
    for k, mid in enumerate(list(MARKERS) + SPARES):
        cx0, cy0 = gx0 + (k % 2) * cw + 7, gy0 + (k // 2) * ch
        mx, my = cx0 + QUIET, cy0 + QUIET
        M.draw_marker(d, dic, mid, mx, my, SIZE)
        bw = SIZE + 2 * QUIET
        for (a, b, e, g) in ((cx0, cy0, cx0 + bw, cy0), (cx0, cy0 + bw, cx0 + bw, cy0 + bw),
                             (cx0, cy0, cx0, cy0 + bw), (cx0 + bw, cy0, cx0 + bw, cy0 + bw)):
            L = math.hypot(e - a, g - b)
            t = 0.0
            while t < L:
                u0, u1 = t / L, min(t + 2, L) / L
                d.line([px(a + (e - a) * u0), px(b + (g - b) * u0), px(a + (e - a) * u1), px(b + (g - b) * u1)],
                       fill=150, width=px(0.25))
                t += 4
        tag = "  (예비)" if mid in SPARES else ""
        d.text((px(cx0 + 1.5), px(cy0 + 1.3)), f"ID {mid}{tag}", fill=0, font=fs)
        d.text((px(cx0 + 1.5), px(cy0 + 5.2)), "↑ 로봇 앞쪽", fill=120, font=fs)
        if mid in MARKERS:
            X, Y = MARKERS[mid]
            d.text((px(cx0), px(cy0 + bw + 1.5)), f"위치: O에서 {side_text(X, Y)}", fill=0, font=fs)
    M.scale_bar(d, 12, M.A4[1] - 8, f)
    return page


def guide_page():
    """A4 landscape, 1:3 top view"""
    px = M.px
    W, H = px(M.A4[1]), px(M.A4[0])
    g = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(g)
    f, fb, fs = M.font(3.2), M.font(4.6, True), M.font(2.7)
    k = 1 / 3.0
    ox, oy = 112.0, 140.0
    P = lambda X, Y: (px(ox - Y * k), px(oy - X * k))
    d.text((px(10), px(7)), "반원 과제 마커 4개 배치 (위에서 본 그림, 1:3 축소 · 로봇 뒤에서 앞을 본 방향)", fill="black", font=fb)
    d.rectangle([P(0, 100), P(-70, -100)], outline="black", width=px(0.4))
    d.text(P(-22, 95), "로봇 베이스", fill="black", font=fs)
    ax = P(M.AXIS_X, 0)
    d.ellipse([ax[0] - px(1.2), ax[1] - px(1.2), ax[0] + px(1.2), ax[1] + px(1.2)], fill="black")
    r = M.R_ARC * k
    d.arc([px(ox - r), px(oy - r), px(ox + r), px(oy + r)], 180, 360, fill=(200, 0, 0), width=px(0.6))
    d.line([P(0, 240), P(0, -240)], fill="black", width=px(0.3))
    d.text(P(110, 40), "물체 반원 r = 23 cm", fill=(200, 0, 0), font=f)
    o = P(0, 0)
    d.ellipse([o[0] - px(1.3), o[1] - px(1.3), o[0] + px(1.3), o[1] + px(1.3)], fill=(200, 0, 0))
    d.text((o[0] + px(2), o[1] + px(1)), "O (베이스 앞 가운데)", fill=(200, 0, 0), font=fs)
    cols = {"종이 (파랑)": (60, 110, 220), "플라스틱 (빨강)": (220, 40, 40), "비닐 (초록)": (60, 170, 60)}
    for name, (X, Y) in BINS.items():
        d.rectangle([P(X + BIN / 2, Y + BIN / 2), P(X - BIN / 2, Y - BIN / 2)], outline=cols[name], width=px(0.6))
        d.text((P(X, Y)[0] - px(5), P(X, Y)[1] - px(1.5)), name.split()[0], fill=cols[name], font=fs)
    for mid, (X, Y) in MARKERS.items():
        d.rectangle([P(X + SIZE / 2, Y + SIZE / 2), P(X - SIZE / 2, Y - SIZE / 2)], fill="black")
        d.text((P(X, Y)[0] - px(2.6), P(X, Y)[1] - px(1.6)), str(mid), fill="white", font=fs)
        tx, ty = P(*touch_corner(X, Y))
        d.ellipse([tx - px(1.3), ty - px(1.3), tx + px(1.3), ty + px(1.3)], fill=(230, 0, 0))
        d.line([o, P(X, Y)], fill=(160, 160, 160), width=px(0.2))
    tx0, ty0 = 200.0, 24.0
    d.text((px(tx0), px(ty0)), "O 기준 위치 (마커 중심)", fill="black", font=f)
    for i, (mid, (X, Y)) in enumerate(MARKERS.items()):
        d.text((px(tx0), px(ty0 + 6 + i * 5.2)), f"ID {mid}:  {side_text(X, Y)}", fill="black", font=fs)
    d.text((px(tx0), px(ty0 + 30)), "색종이 (70 mm, 예시 · 조별 자유)", fill="black", font=f)
    for i, (n, (X, Y)) in enumerate(BINS.items()):
        d.text((px(tx0), px(ty0 + 36 + i * 5.2)), f"{n.split()[0]}:  {side_text(X, Y) if Y else f'앞 {X / 10:.1f} cm · 가운데'}",
               fill="black", font=fs)
    notes = ["● 빨간 점 = 처음 한 번 손끝으로 터치할 모서리 (마커 검은 사각형에서 로봇 쪽 모서리)",
             "· 위치는 ±1~2 cm 틀려도 괜찮습니다 (터치로 실제 위치를 잽니다). 붙인 뒤에는 움직이지 않게 고정.",
             "· 색종이·팔이 마커를 가리지 않게. 하나가 가려져도 3개가 보이면 계산은 됩니다.",
             "· 첫 보정: 마커 4개 모서리 터치 → 사진.  이후 매 세션: 사진 한 장으로 자동 보정."]
    for i, s in enumerate(notes):
        d.text((px(10), px(172 + i * 5.6)), s, fill=(200, 0, 0) if i == 0 else "black", font=fs)
    return g


# ------------------------------------------------------------------ pictures (scene)
def scene_pictures(out):
    M.RING_LAYOUT = dict(MARKERS)
    M.BINS = {k: v for k, v in BINS.items()}
    tiles = {mid: G.marker_tile(mid, SIZE, QUIET) for mid in MARKERS}
    paths = []

    def base():
        img = Image.new("RGBA", (G.W, G.H), (236, 233, 226, 255))
        d = ImageDraw.Draw(img)
        G.draw_acrylic(d)
        G.draw_half_disc(d)
        return img, d

    def put_markers(img, labels=True, touch=True):
        d = ImageDraw.Draw(img)
        for mid, (X, Y) in MARKERS.items():
            t = tiles[mid]
            cx, cy = G.P(X, Y)
            img.alpha_composite(t, (int(cx - t.width / 2), int(cy - t.height / 2)))
            if labels:
                d.text((cx - 22, cy + t.height / 2 + 2), f"ID {mid}", fill=(20, 20, 20), font=G.F(15, True))
                d.text((cx - 62, cy + t.height / 2 + 20), side_text(X, Y), fill=(60, 60, 70), font=G.F(13))
            if touch:
                tx, ty = G.P(*touch_corner(X, Y))
                d.ellipse([tx - 7, ty - 7, tx + 7, ty + 7], fill=(230, 0, 0), outline=(255, 255, 255), width=2)

    def bins(d):
        cols = {"종이 (파랑)": (60, 110, 220), "플라스틱 (빨강)": (225, 45, 45), "비닐 (초록)": (60, 170, 70)}
        for name, (X, Y) in BINS.items():
            d.rectangle([G.P(X + BIN / 2, Y + BIN / 2), G.P(X - BIN / 2, Y - BIN / 2)], fill=cols[name] + (225,))
            x, y = G.P(X + BIN / 2, Y + BIN / 2)
            d.text((x, y - 20), name, fill=cols[name], font=G.F(14, True))

    # A: layout
    img, d = base()
    put_markers(img)
    d = ImageDraw.Draw(img)
    G.draw_robot(d)
    G.draw_O(d)
    for mid, (X, Y) in MARKERS.items():
        d.line([G.P(0, 0), G.P(X, Y)], fill=(150, 150, 150), width=1)
    G.header(img, "A", "마커 4개 붙이는 위치", ["마커 4장을 오려 반원 바깥 아크릴판에 붙입니다 (그림·숫자는 O = 베이스 앞 가운데 기준).",
                                                "'↑ 로봇 앞쪽'이 로봇 앞을 향하게. 위치는 대략이면 되고, 붙인 뒤에는 움직이지 않게 고정."])
    G.write_text_box(img, ["빨간 점 = 처음 한 번 터치할 모서리", "(검은 사각형에서 로봇 쪽 모서리)"], 640, G.HDR + 690, 330)
    p = os.path.join(out, "A_마커4개_배치.png"); img.convert("RGB").save(p); paths.append(p)

    # B: touch calibration
    img, d = base()
    put_markers(img, labels=False)
    d = ImageDraw.Draw(img)
    G.draw_robot(d, arm_to=touch_corner(*MARKERS[11]))
    G.draw_O(d, label=False)
    G.callout(d, *touch_corner(*MARKERS[11]), "그리퍼를 닫고 손끝을 이 모서리에", dx=110, dy=-120)
    G.header(img, "B", "처음 한 번: 마커 모서리 터치", ["조작 페이지로 닫은 손끝을 각 마커의 빨간 점(로봇 쪽 모서리)에 대고 '기록' → 4개 반복.",
                                                     "그 다음 팔을 세우고 외부 카메라로 사진 한 장 → 카메라-로봇 보정 완료."])
    G.camera_flash(img, 2)
    p = os.path.join(out, "B_처음_터치보정.png"); img.convert("RGB").save(p); paths.append(p)

    # C: task
    img, d = base()
    put_markers(img, labels=False, touch=False)
    d = ImageDraw.Draw(img)
    bins(d)
    G.draw_objects(d)
    G.draw_robot(d)
    G.draw_O(d, label=False)
    G.header(img, "C", "과제 상태 (매 세션)", ["마커 4개는 그대로 두고 색종이 3장을 마커 사이에(가리지 않게), 물체 6개는 반원 안에.",
                                             "시작할 때 외부 카메라 사진 한 장으로 마커를 찾아 카메라 위치를 자동 보정합니다."])
    G.write_text_box(img, ["색종이 위치는 예시 (조별 자유)", "로봇 축에서 30 cm 안쪽이 안정적"], 640, G.HDR + 690, 330)
    p = os.path.join(out, "C_과제상태.png"); img.convert("RGB").save(p); paths.append(p)
    return paths


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    sheet, guide = marker_sheet(), guide_page()
    pdf = os.path.join(out, "반원_마커4개_ID10-13.pdf")
    sheet.save(pdf, "PDF", resolution=M.DPI, save_all=True, append_images=[guide])
    guide.resize((guide.width // 3, guide.height // 3)).save(os.path.join(out, "반원_마커4개_배치안내_미리보기.png"))
    pics = scene_pictures(out)
    json.dump({"frame": "O = middle of the robot base front edge; X forward, Y robot's left; mm",
               "dictionary": "DICT_4X4_50", "size_mm": SIZE,
               "markers_centre_mm": {str(k): v for k, v in MARKERS.items()},
               "touch_corner_mm": {str(k): touch_corner(*v) for k, v in MARKERS.items()},
               "spares": SPARES, "bins_example_mm": BINS, "bin_size_mm": BIN},
              open(os.path.join(out, "반원_마커4개_배치.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("saved", pdf, *pics)


if __name__ == "__main__":
    main()
