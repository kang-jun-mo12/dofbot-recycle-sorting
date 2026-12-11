#!/usr/bin/env python3
"""Calibration targets for the DofBot sorting task (work area = half disc of radius 23 cm in front
of the robot, centred on the middle of the robot base's front edge).

Writes into OUT_DIR:
  semicircle_charuco_48x24cm_A4x4.pdf  ChArUco board 16 x 8 squares of 30 mm (480 x 240 mm) in
                                       4 A4 tiles; covers the whole half disc. Cut the edges marked
                                       "자르기" and butt the tiles; the middle of the bottom edge is
                                       the half-disc centre (front middle of the robot base).
  semicircle_aruco_ring_ID10-21.pdf    12 ArUco markers (DICT_4X4_50, IDs 10-21, 40 mm) to stick
                                       outside the half disc for good (camera check every session)
                                       + a layout guide page (marker / colour-paper spots).
  semicircle_targets.json              geometry for the calibration software
  *_preview.png                        previews

Frames: half-disc frame O = middle of the base front edge, X forward, Y to the robot's left, mm.
Pages are meant to be read standing behind the robot: page up = forward, page left = robot's left.

Usage: python make_semicircle_targets.py OUT_DIR
"""
import json
import math
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DPI = 300
A4 = (210.0, 297.0)
FONT = "C:/Windows/Fonts/malgun.ttf"
FONT_B = "C:/Windows/Fonts/malgunbd.ttf"

# ChArUco board
SQ, MK = 30.0, 22.0                  # square / marker size, mm
COLS, ROWS = 16, 8                   # squares -> 480 x 240 mm, 15 x 7 inner corners
CH_DICT = cv2.aruco.DICT_5X5_100
# ring markers
RING_DICT, RING_SIZE, RING_IDS = cv2.aruco.DICT_4X4_50, 40.0, list(range(10, 22))
R_ARC = 230.0
AXIS_X = -55.0                       # servo-1 axis behind the base front edge (estimated, measure!)


def px(mm):
    return int(round(mm * DPI / 25.4))


def font(size_mm, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, px(size_mm))


def scale_bar(d, x, y, f):
    d.line([px(x), px(y), px(x + 100), px(y)], fill=0, width=px(0.35))
    for t in range(0, 101, 10):
        h = 2.5 if t % 50 == 0 else 1.5
        d.line([px(x + t), px(y - h), px(x + t), px(y + h)], fill=0, width=px(0.3))
    d.text((px(x + 103), px(y - 2.2)), "100 mm (인쇄 배율 확인)", fill=0, font=f)


# ---------------------------------------------------------------- ChArUco board
def board_image(px_per_sq=600):
    dic = cv2.aruco.getPredefinedDictionary(CH_DICT)
    board = cv2.aruco.CharucoBoard((COLS, ROWS), SQ / 1000, MK / 1000, dic)
    img = board.generateImage((COLS * px_per_sq, ROWS * px_per_sq), marginSize=0, borderBits=1)
    return board, img


def corner_name(j, i):
    """inner corner between square columns j-1|j (j=1..15, page left->right) and rows (i=1..7 counted
    from the base edge): column letters A..O from the robot's left, row numbers from the robot"""
    return f"{'ABCDEFGHIJKLMNO'[j - 1]}{i}"


def make_board_pdf(out_dir):
    board, big = board_image()
    s = big.shape[1] / (COLS * SQ)                       # big-image px per mm
    pages, previews = [], []
    tiles = [("뒤-왼쪽", 0, 0), ("뒤-오른쪽", 0, 1), ("앞-왼쪽", 1, 0), ("앞-오른쪽", 1, 1)]
    tw, th = COLS * SQ / 2, ROWS * SQ / 2                # 240 x 120 mm per tile
    W, H = px(A4[1]), px(A4[0])                         # landscape page
    f, fb, fs = font(3.6), font(5.0, True), font(3.0)
    for n, (name, r, c) in enumerate(tiles, 1):
        page = Image.new("L", (W, H), 255)
        d = ImageDraw.Draw(page)
        x0 = (A4[1] - tw) / 2                            # tile position on the page (mm)
        y0 = 42.0
        crop = big[int(r * th * s):int((r + 1) * th * s), int(c * tw * s):int((c + 1) * tw * s)]
        tile = cv2.resize(crop, (px(x0 + tw) - px(x0), px(y0 + th) - px(y0)), interpolation=cv2.INTER_AREA)
        tile = np.where(tile > 127, 255, 0).astype(np.uint8)
        page.paste(Image.fromarray(tile), (px(x0), px(y0)))
        # edges: which ones are cut (joined to another tile, or the base edge)
        cut = {"top": r == 1, "bottom": True, "left": c == 1, "right": c == 0}
        edges = {"top": (x0, y0, x0 + tw, y0), "bottom": (x0, y0 + th, x0 + tw, y0 + th),
                 "left": (x0, y0, x0, y0 + th), "right": (x0 + tw, y0, x0 + tw, y0 + th)}
        for k, (a, b, e, g) in edges.items():
            d.line([px(a), px(b), px(e), px(g)], fill=0 if cut[k] else 170, width=px(0.15))
            # crop marks beyond the corners
        for (cx, cy) in ((x0, y0), (x0 + tw, y0), (x0, y0 + th), (x0 + tw, y0 + th)):
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                if (dx and (cx + 2 * dx < x0 or cx + 2 * dx > x0 + tw)) or (dy and (cy + 2 * dy < y0 or cy + 2 * dy > y0 + th)):
                    d.line([px(cx + 2 * dx), px(cy + 2 * dy), px(cx + 9 * dx), px(cy + 9 * dy)], fill=0, width=px(0.2))
        for k, (a, b, e, g) in edges.items():
            if cut[k]:
                mx, my = (a + e) / 2, (b + g) / 2
                off = {"top": (0, -6), "bottom": (0, 3.5), "left": (-13, 0), "right": (3, 0)}[k]
                label = "[자르기]" if k != "bottom" or r == 0 else "[자르기] = 로봇 베이스 앞면"
                d.text((px(mx + off[0] - (len(label) * 1.6 if k in ("top", "bottom") else 0)), px(my + off[1] - 1.8)),
                       label, fill=0, font=fs)
        # corner labels on the outer margins (top tiles: column letters; outer side: row numbers)
        for jj in range(1, 8 + (1 if c == 0 else 0)):
            j = c * 8 + jj
            if j > 15 or jj == 8 and c == 1:
                continue
            xm = x0 + jj * SQ if c == 0 else x0 + (j - 8) * SQ
            if r == 0:
                d.text((px(xm - 1.5), px(y0 - 6.5)), "ABCDEFGHIJKLMNO"[j - 1], fill=0, font=f)
        for ii in range(1, 5):
            i_from_base = 8 - (r * 4 + ii)                 # inner corner row counted from the base
            if i_from_base < 1 or i_from_base > 7:
                continue
            ym = y0 + ii * SQ if ii < 4 or r == 0 else None
            if ym is None or ym > y0 + th + 0.01:
                continue
            xm = x0 - 6 if c == 0 else x0 + tw + 2.5
            d.text((px(xm), px(ym - 2)), str(i_from_base), fill=0, font=f)
        # page header
        d.text((px(12), px(8)), f"반원 캘리브레이션 ChArUco 보드  {n}/4  ·  {name} 타일", fill=0, font=fb)
        d.text((px(12), px(16)), "16×8칸 · 칸 30 mm · 마커 22 mm · DICT_5X5_100 · 100% 실제 크기로 인쇄 (페이지 맞춤 끄기)",
               fill=0, font=f)
        d.text((px(12), px(22)), "로봇 뒤에서 앞을 보는 방향: 종이 위쪽 = 로봇 앞쪽.  [자르기] 표시된 검은 선만 잘라서 타일끼리 맞대고, "
                                 "아래 가장자리를 로봇 베이스 앞면에 붙입니다.", fill=0, font=f)
        if r == 1 and c == 0:
            d.text((px(x0 + tw - 75), px(y0 + th + 9)), "오른쪽 타일과의 이음매 아래 끝 = 반원 중심 (로봇 앞 가운데) →", fill=0, font=fs)
        if r == 1 and c == 1:
            d.text((px(x0 + 1), px(y0 + th + 9)), "← 이 모서리(왼쪽 아래) = 반원 중심 (로봇 앞 가운데)", fill=0, font=fs)
        scale_bar(d, 12, A4[0] - 12, f)
        pages.append(page)
        previews.append((r, c, tile))
    pdf = os.path.join(out_dir, "semicircle_charuco_48x24cm_A4x4.pdf")
    pages[0].save(pdf, "PDF", resolution=DPI, save_all=True, append_images=pages[1:])
    # assembled preview (whole board) with the half disc drawn on it
    prev = cv2.cvtColor(cv2.resize(big, (1440, 720), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    k = 1440 / (COLS * SQ)
    cv2.ellipse(prev, (int(240 * k), 720), (int(R_ARC * k), int(R_ARC * k)), 0, 180, 360, (0, 0, 255), 3)
    for j in range(1, 16):
        cv2.putText(prev, "ABCDEFGHIJKLMNO"[j - 1], (int(j * SQ * k) - 6, 18), 0, 0.55, (255, 0, 0), 2)
    cv2.circle(prev, (int(240 * k), 717), 8, (0, 0, 255), -1)
    cv2.imwrite(os.path.join(out_dir, "semicircle_charuco_preview.png"), prev)
    return pdf, board


# ---------------------------------------------------------------- ring markers + guide
RING_LAYOUT = {          # id: (X, Y) mm in the half-disc frame (marker centre): outside the half disc AND outside
    10: (330.0, 0.0),    # the ChArUco board + the paper margins kept after cutting (X <= 282, |Y| <= 268.5)
    11: (200.0, 310.0),
    12: (200.0, -310.0),
    13: (125.0, -340.0),
    14: (40.0, 340.0),
    15: (40.0, -340.0),
    16: (330.0, 170.0),
    17: (330.0, -170.0),
}
BINS = {                 # suggested colour-paper spots (centre, 80 mm squares) — team's choice
    "종이 (파랑)": (275 * math.cos(math.radians(75)), 275 * math.sin(math.radians(75))),
    "플라스틱 (빨강)": (275 * math.cos(math.radians(35)), 275 * math.sin(math.radians(35))),
    "비닐 (초록)": (275 * math.cos(math.radians(-75)), 275 * math.sin(math.radians(-75))),
}


def draw_marker(d, dic, mid, x0, y0, size):
    n = dic.markerSize + 2
    bits = cv2.aruco.generateImageMarker(dic, mid, n) > 127
    cell = size / n
    for rr in range(n):
        for cc in range(n):
            if not bits[rr, cc]:
                d.rectangle([px(x0 + cc * cell), px(y0 + rr * cell), px(x0 + (cc + 1) * cell) - 1,
                             px(y0 + (rr + 1) * cell) - 1], fill=0)


def make_ring_pdf(out_dir):
    dic = cv2.aruco.getPredefinedDictionary(RING_DICT)
    W, H = px(A4[0]), px(A4[1])
    page = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(page)
    f, fb, fs = font(3.4), font(4.6, True), font(2.8)
    d.text((px(12), px(8)), "반원 둘레 ArUco 마커 (DICT_4X4_50 · ID 10~21 · 40 mm)", fill=0, font=fb)
    d.text((px(12), px(15)), "점선대로 오려 흰 여백을 남기고, 반원 바깥 아크릴판에 붙여 둡니다 (안내 페이지 참고).", fill=0, font=f)
    cell_w, cell_h, quiet = 62.0, 64.0, 11.0
    gx0 = (A4[0] - 3 * cell_w) / 2
    gy0 = 21.0
    for k, mid in enumerate(RING_IDS):
        cx0, cy0 = gx0 + (k % 3) * cell_w, gy0 + (k // 3) * cell_h
        mx, my = cx0 + quiet, cy0 + quiet
        draw_marker(d, dic, mid, mx, my, RING_SIZE)
        bx1, by1 = cx0 + cell_w, cy0 + RING_SIZE + 2 * quiet
        for (a, b, e, g) in ((cx0, cy0, bx1, cy0), (cx0, by1, bx1, by1), (cx0, cy0, cx0, by1), (bx1, cy0, bx1, by1)):
            t = 0.0
            L = math.hypot(e - a, g - b)
            while t < L:
                u0, u1 = t / L, min(t + 2, L) / L
                d.line([px(a + (e - a) * u0), px(b + (g - b) * u0), px(a + (e - a) * u1), px(b + (g - b) * u1)],
                       fill=150, width=px(0.25))
                t += 4
        mcx, mcy = mx + RING_SIZE / 2, my + RING_SIZE / 2
        for (x, y, dx, dy) in ((mcx, cy0, 0, 1), (mcx, by1, 0, -1), (cx0, mcy, 1, 0), (bx1, mcy, -1, 0)):
            d.line([px(x), px(y), px(x + 4 * dx), px(y + 4 * dy)], fill=0, width=px(0.3))
        tag = "" if mid in RING_LAYOUT else "  (예비)"
        d.text((px(mx - 8), px(cy0 + 1.5)), f"ID {mid}{tag}", fill=0, font=fs)
        d.text((px(mx - 8), px(cy0 + 5.2)), "↑ 로봇 앞쪽", fill=120, font=fs)
    scale_bar(d, 12, A4[1] - 7, f)
    guide = make_guide()
    pdf = os.path.join(out_dir, "semicircle_aruco_ring_ID10-21.pdf")
    page.save(pdf, "PDF", resolution=DPI, save_all=True, append_images=[guide])
    guide.convert("RGB").resize((guide.width // 3, guide.height // 3)).save(os.path.join(out_dir, "semicircle_layout_guide_preview.png"))
    page.resize((W // 3, H // 3)).save(os.path.join(out_dir, "semicircle_aruco_ring_preview.png"))
    return pdf


def make_guide():
    """A4 landscape top view, 1:3, standing behind the robot (page up = forward)"""
    W, H = px(A4[1]), px(A4[0])
    g = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(g)
    f, fb, fs = font(3.2), font(4.6, True), font(2.6)
    k = 1 / 3.0
    ox, oy = 118.0, 148.0                                     # page position of O (mm)
    P = lambda X, Y: (px(ox - Y * k), px(oy - X * k))         # half-disc frame -> page px
    d.text((px(10), px(7)), "반원 캘리브레이션 배치 안내 (위에서 본 그림, 1:3 축소)", fill="black", font=fb)
    # robot base (behind the base line) and axis
    d.rectangle([P(0, 110), P(-70, -110)], outline="black", width=px(0.4))
    d.text(P(-22, 100), "로봇 베이스", fill="black", font=fs)
    ax = P(AXIS_X, 0)
    d.ellipse([ax[0] - px(1.2), ax[1] - px(1.2), ax[0] + px(1.2), ax[1] + px(1.2)], fill="black")
    d.text((ax[0] + px(2), ax[1] - px(1.5)), "1번 서보 축 (약 5.5 cm 뒤, 실측)", fill="black", font=fs)
    # ChArUco board outline + half disc
    d.rectangle([P(240, 240), P(0, -240)], outline=(80, 80, 200), width=px(0.5))
    d.text(P(250, 238), "ChArUco 보드 48×24 cm (보정할 때만 깔기)", fill=(80, 80, 200), font=fs)
    r = R_ARC * k
    d.arc([px(ox - r), px(oy - r), px(ox + r), px(oy + r)], 180, 360, fill=(200, 0, 0), width=px(0.6))
    d.line([P(0, 240), P(0, -240)], fill="black", width=px(0.3))
    d.text(P(120, 30), "물체 놓이는 반원 r = 23 cm", fill=(200, 0, 0), font=f)
    o = P(0, 0)
    d.ellipse([o[0] - px(1.2), o[1] - px(1.2), o[0] + px(1.2), o[1] + px(1.2)], fill=(200, 0, 0))
    d.text((o[0] + px(2), o[1] + px(1)), "O (베이스 앞 가운데)", fill=(200, 0, 0), font=fs)
    # bins
    colors = {"종이 (파랑)": (60, 110, 220), "플라스틱 (빨강)": (220, 40, 40), "비닐 (초록)": (60, 170, 60)}
    for name, (X, Y) in BINS.items():
        d.rectangle([P(X + 40, Y + 40), P(X - 40, Y - 40)], outline=colors[name], width=px(0.6))
        d.text((P(X, Y)[0] - px(6), P(X, Y)[1] - px(1.5)), name.split()[0], fill=colors[name], font=fs)
    # ring markers
    for mid, (X, Y) in RING_LAYOUT.items():
        d.rectangle([P(X + 20, Y + 20), P(X - 20, Y - 20)], fill="black")
        d.text((P(X, Y)[0] - px(2.6), P(X, Y)[1] - px(1.6)), str(mid), fill="white", font=fs)
    # table
    tx, ty = 214.0, 22.0
    d.text((px(tx), px(ty)), "좌표 (O 기준, mm)  X = 앞, Y = 왼쪽", fill="black", font=f)
    rows = [("마커 ID", "X", "Y")] + [(str(m), f"{X:.0f}", f"{Y:.0f}") for m, (X, Y) in RING_LAYOUT.items()]
    rows += [("색종이(80mm)", "", "")] + [(n.split()[0], f"{X:.0f}", f"{Y:.0f}") for n, (X, Y) in BINS.items()]
    for i, (a, b, c) in enumerate(rows):
        yy = ty + 6 + i * 4.6
        d.text((px(tx), px(yy)), a, fill="black", font=fs)
        d.text((px(tx + 34), px(yy)), b, fill="black", font=fs)
        d.text((px(tx + 50), px(yy)), c, fill="black", font=fs)
    notes = ["· 마커는 반원 바깥, 색종이와 겹치지 않는 곳이면 어디든 됩니다 (위치는 카메라가 직접 측정).",
             "· 붙인 뒤에는 움직이지 않게 고정. 팔이 가리지 않게 보정할 때는 팔을 세워 둡니다.",
             "· 보정 순서: ① 보드를 깔고 아래 가장자리 가운데를 O에 맞춤 → 사진 → 손끝 터치 몇 점",
             "   ② 보드를 걷고 사진 → 둘레 마커 위치 저장  ③ 이후 매 세션은 둘레 마커만으로 자동 보정",
             "· 색종이 위치는 예시(조별 자유). 로봇 축에서 30 cm 안쪽에 놓아야 내려놓기가 안정적입니다."]
    for i, s in enumerate(notes):
        d.text((px(10), px(178 + i * 5.0)), s, fill="black", font=fs)
    return g


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out, exist_ok=True)
    pdf1, board = make_board_pdf(out)
    pdf2 = make_ring_pdf(out)
    corners = (np.asarray(board.getChessboardCorners(), np.float64) * 1000).round(3)   # mm, board frame (x right, y down)
    layout = {
        "frame": "half-disc frame O = middle of the robot base front edge; X forward, Y robot's left; mm",
        "charuco": {"squares": [COLS, ROWS], "square_mm": SQ, "marker_mm": MK, "dictionary": "DICT_5X5_100",
                    "legacy_pattern": False, "opencv": cv2.__version__,
                    "board_to_halfdisc": "X = 240 - y_board, Y = 240 - x_board (board frame: x right, y down "
                                         "on the printed page, origin top-left)",
                    "corner_names": {str(i): corner_name(int(round(c[0] / SQ)), 8 - int(round(c[1] / SQ)))
                                     for i, c in enumerate(corners)},
                    "corners_halfdisc_mm": {str(i): [float(240 - c[1]), float(240 - c[0])] for i, c in enumerate(corners)}},
        "ring_markers": {"dictionary": "DICT_4X4_50", "size_mm": RING_SIZE, "ids": RING_IDS,
                         "suggested_centres_mm": {str(k): [round(v[0], 1), round(v[1], 1)] for k, v in RING_LAYOUT.items()}},
        "bins_suggested_centres_mm": {k: [round(v[0], 1), round(v[1], 1)] for k, v in BINS.items()},
        "half_disc_radius_mm": R_ARC, "axis_x_estimate_mm": AXIS_X,
    }
    json.dump(layout, open(os.path.join(out, "semicircle_targets.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("saved", pdf1, pdf2)


if __name__ == "__main__":
    main()
