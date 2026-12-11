#!/usr/bin/env python3
"""Step-by-step assembly guide (video + still images) for the half-disc calibration targets.

Everything is drawn to scale from the real PDF pages (top view, standing behind the DofBot:
picture up = robot forward, picture left = robot's left).

Usage: python make_assembly_guide.py BOARD_PDF OUT_DIR
"""
import math
import os
import sys

import cv2
import fitz
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import make_semicircle_targets as M

S = 1.25                                  # px per mm
XMAX, XMIN, YMAX = 400.0, -250.0, 400.0
HDR = 128
W = int(2 * YMAX * S)                     # 1000
H = int((XMAX - XMIN) * S) + HDR          # 940
FPS = 15
PX0, PY0 = (297 - 240) / 2, 42.0          # tile position on its printed page (mm)
TILES = [(0, 0, "1/4 뒤-왼쪽"), (0, 1, "2/4 뒤-오른쪽"), (1, 0, "3/4 앞-왼쪽"), (1, 1, "4/4 앞-오른쪽")]


def P(X, Y):
    return ((YMAX - Y) * S, (XMAX - X) * S + HDR)


def F(size, bold=False):
    return ImageFont.truetype(M.FONT_B if bold else M.FONT, size)


def ease(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ assets
def load_pages(pdf):
    pages = []
    for pg in fitz.open(pdf):
        pix = pg.get_pixmap(dpi=200)
        im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        pages.append(im.resize((round(297 * S), round(210 * S)), Image.LANCZOS).convert("RGBA"))
    return pages


def kept_box(r, c):
    """part of the printed page that stays after cutting the [자르기] edges (page mm)"""
    kx0 = 0.0 if c == 0 else PX0
    kx1 = PX0 + 240 if c == 0 else 297.0
    ky0 = 0.0 if r == 0 else PY0
    return kx0, ky0, kx1, PY0 + 120


def tile_image(page, r, c, cut, blink=True):
    """page with the parts that get cut off fading out (cut 0 -> 1) and red cut lines"""
    im = page.copy()
    a = np.array(im)
    kx0, ky0, kx1, ky1 = [v * S for v in kept_box(r, c)]
    mask = np.zeros(a.shape[:2], bool)
    mask[int(ky0):int(ky1) + 1, int(kx0):int(kx1) + 1] = True
    off = ~mask
    a[off, 0] = np.clip(a[off, 0] * 0.85 + 255 * 0.15, 0, 255)          # cut-off strips tinted red
    a[off, 3] = int(round(255 * (1 - cut)))
    im = Image.fromarray(a)
    if cut < 1 and blink:
        d = ImageDraw.Draw(im)
        x0, y0, x1, y1 = PX0 * S, PY0 * S, (PX0 + 240) * S, (PY0 + 120) * S
        edges = {"top": r == 1, "bottom": True, "left": c == 1, "right": c == 0}
        segs = {"top": (x0, y0, x1, y0), "bottom": (x0, y1, x1, y1), "left": (x0, y0, x0, y1), "right": (x1, y0, x1, y1)}
        for k, on in edges.items():
            if on:
                d.line(segs[k], fill=(230, 0, 0, 255), width=4)
    return im


def page_anchor(r, c, dX=0.0, dY=0.0):
    """scene px of the printed page's top-left when the tile sits at its board place (+ offset mm)"""
    x, y = P(240 - r * 120 + dX, 240 - c * 240 + dY)
    return x - PX0 * S, y - PY0 * S


def marker_tile(mid, size_mm=40.0, quiet_mm=10.0):
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    n = int(round(size_mm * S))
    m = cv2.aruco.generateImageMarker(dic, mid, n)
    q = int(round(quiet_mm * S))
    t = np.full((n + 2 * q, n + 2 * q), 255, np.uint8)
    t[q:q + n, q:q + n] = m
    im = Image.fromarray(t).convert("RGBA")
    ImageDraw.Draw(im).rectangle([0, 0, im.width - 1, im.height - 1], outline=(150, 150, 150, 255))
    return im


# ------------------------------------------------------------------ scene pieces
def draw_acrylic(d, alpha=1.0):
    a = int(255 * alpha)
    d.rectangle([P(390, 390), P(-240, -390)], fill=(222, 232, 240, a), outline=(150, 170, 190, a), width=2)
    x, y = P(-235, 385)
    d.text((x + 4, y - 22), "아크릴판", fill=(110, 130, 150, a), font=F(15))


def draw_robot(d, alpha=1.0, arm_to=None):
    a = int(255 * alpha)
    d.rounded_rectangle([P(0, 100), P(-200, -100)], radius=10, fill=(45, 45, 50, a), outline=(20, 20, 20, a), width=2)
    d.rectangle([P(-110, -25), P(-185, -90)], fill=(30, 120, 70, a))                    # Raspberry Pi board
    for (X, Y) in ((-10, 90), (-10, -90), (-190, 90), (-190, -90)):
        cx, cy = P(X, Y)
        d.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=(180, 180, 180, a))
    cx, cy = P(M.AXIS_X, 0)
    rr = 48 * S
    d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(40, 170, 95, a), outline=(20, 90, 50, a), width=2)
    if arm_to is None:                                                                  # arm standing up
        d.rectangle([P(M.AXIS_X + 22, 20), P(M.AXIS_X - 22, -20)], fill=(25, 25, 25, a))
        d.rectangle([P(M.AXIS_X + 40, 9), P(M.AXIS_X + 22, -9)], fill=(60, 60, 60, a))
    else:
        tx, ty = P(*arm_to)
        d.line([(cx, cy), (tx, ty)], fill=(40, 150, 85, a), width=int(32 * S))
        d.line([(cx, cy), (tx, ty)], fill=(25, 25, 25, a), width=int(10 * S))
        d.ellipse([tx - 7, ty - 7, tx + 7, ty + 7], fill=(230, 0, 0, a))
    x, y = P(-120, 60)
    d.text((x, y), "DofBot", fill=(240, 240, 240, a), font=F(18, True))


def draw_half_disc(d, alpha=1.0, width=3):
    a = int(255 * alpha)
    x0, y0 = P(M.R_ARC, M.R_ARC)
    x1, y1 = P(-M.R_ARC, -M.R_ARC)
    d.arc([x0, y0, x1, y1], 180, 360, fill=(220, 0, 0, a), width=width)
    d.line([P(0, M.R_ARC), P(0, -M.R_ARC)], fill=(220, 0, 0, a), width=max(1, width - 1))


def draw_O(d, alpha=1.0, pulse=0.0, label=True):
    a = int(255 * alpha)
    cx, cy = P(0, 0)
    rr = 6 + 6 * pulse
    d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(230, 0, 0, a))
    if label:
        d.text((cx + 12, cy - 26), "O = 베이스 앞 가운데 = 반원 중심", fill=(200, 0, 0, a), font=F(15, True))


def draw_bins(d, alpha=1.0):
    cols = {"종이 (파랑)": (60, 110, 220), "플라스틱 (빨강)": (225, 45, 45), "비닐 (초록)": (60, 170, 70)}
    for name, (X, Y) in M.BINS.items():
        r, g, b = cols[name]
        d.rectangle([P(X + 40, Y + 40), P(X - 40, Y - 40)], fill=(r, g, b, int(220 * alpha)))
        x, y = P(X - 40, Y + 40)
        d.text((x, y + 2), name, fill=(r, g, b, int(255 * alpha)), font=F(14, True))


def draw_objects(d, alpha=1.0):
    a = int(255 * alpha)
    objs = [("rect", 120, 90, 55, 40, (230, 200, 120)), ("circle", 160, -60, 22, 0, (250, 240, 220)),
            ("circle", 70, -150, 32, 0, (255, 235, 240)), ("blob", 60, 40, 30, 0, (200, 200, 210)),
            ("circle", 190, 20, 18, 0, (255, 255, 255)), ("rect", 100, -40, 45, 35, (240, 120, 120))]
    for kind, X, Y, w, h, col in objs:
        cx, cy = P(X, Y)
        if kind == "rect":
            d.rectangle([cx - w * S / 2, cy - h * S / 2, cx + w * S / 2, cy + h * S / 2], fill=col + (a,), outline=(80, 80, 80, a))
        elif kind == "circle":
            d.ellipse([cx - w * S, cy - w * S, cx + w * S, cy + w * S], fill=col + (a,), outline=(90, 90, 90, a), width=2)
        else:
            pts = [(cx + w * S * math.cos(t) * (1 + 0.25 * math.sin(3 * t)), cy + w * S * math.sin(t) * 0.8)
                   for t in np.linspace(0, 2 * math.pi, 20)]
            d.polygon(pts, fill=col + (a,), outline=(90, 90, 90, a))


def header(img, step, title, lines):
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, HDR], fill=(250, 250, 252))
    d.line([0, HDR, W, HDR], fill=(200, 200, 205), width=2)
    d.text((22, 12), f"{step}", fill=(220, 60, 40), font=F(28, True))
    d.text((22 + 34 * len(step) / 2 + 30, 12), title, fill=(25, 25, 30), font=F(28, True))
    for i, s in enumerate(lines):
        d.text((24, 56 + i * 24), s, fill=(60, 60, 70), font=F(18))


def camera_flash(img, t):
    if 0 < t < 1:
        over = Image.new("RGBA", img.size, (255, 255, 255, int(170 * (1 - t))))
        img.alpha_composite(over)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([W - 120, HDR + 16, W - 40, HDR + 66], 8, fill=(40, 40, 45))
    d.ellipse([W - 95, HDR + 24, W - 65, HDR + 58], fill=(120, 170, 230), outline=(250, 250, 250), width=3)
    d.text((W - 150, HDR + 72), "외부 카메라 촬영", fill=(40, 40, 45), font=F(15, True))


def callout(d, X, Y, text, dx=60, dy=-40, col=(200, 30, 30)):
    x, y = P(X, Y)
    tx, ty = x + dx, y + dy
    d.line([(x, y), (tx, ty)], fill=col, width=3)
    d.ellipse([x - 6, y - 6, x + 6, y + 6], outline=col, width=3)
    tw = ImageDraw.Draw(Image.new("RGB", (1, 1))).textlength(text, font=F(16, True))
    bx = tx if dx >= 0 else tx - tw - 12
    d.rounded_rectangle([bx, ty - 14, bx + tw + 12, ty + 14], 6, fill=(255, 255, 255), outline=col, width=2)
    d.text((bx + 6, ty - 11), text, fill=col, font=F(16, True))


# ------------------------------------------------------------------ frames
class Scene:
    def __init__(self, pages):
        self.pages = pages
        self.markers = {mid: marker_tile(mid) for mid in M.RING_LAYOUT}

    def base(self):
        return Image.new("RGBA", (W, H), (236, 233, 226, 255))        # table

    def board(self, img, spread=0.0, cut=1.0, alpha=1.0, dX=0.0, blink=True, labels=False):
        for (r, c, name) in TILES:
            sx = (60 if r == 0 else -60) * spread
            sy = (50 if c == 0 else -50) * spread
            tim = tile_image(self.pages[r * 2 + c], r, c, cut, blink)
            if alpha < 1:
                arr = np.array(tim)
                arr[..., 3] = (arr[..., 3] * alpha).astype(np.uint8)
                tim = Image.fromarray(arr)
            ax, ay = page_anchor(r, c, sx + dX, sy)
            img.alpha_composite(tim, (int(round(ax)), int(round(ay))))
            if labels:
                d = ImageDraw.Draw(img)
                cx, cy = P(240 - r * 120 - 60 + sx + dX, 240 - c * 240 - 120 + sy)
                tw = d.textlength(name, font=F(20, True))
                d.rounded_rectangle([cx - tw / 2 - 8, cy - 16, cx + tw / 2 + 8, cy + 16], 8, fill=(255, 250, 200, 235),
                                    outline=(120, 100, 0), width=2)
                d.text((cx - tw / 2, cy - 13), name, fill=(70, 50, 0), font=F(20, True))

    def ring(self, img, upto=99, alpha=1.0, labels=True):
        d = ImageDraw.Draw(img)
        for k, (mid, (X, Y)) in enumerate(M.RING_LAYOUT.items()):
            if k >= upto:
                break
            t = self.markers[mid]
            if alpha < 1:
                arr = np.array(t)
                arr[..., 3] = (arr[..., 3] * alpha).astype(np.uint8)
                t = Image.fromarray(arr)
            cx, cy = P(X, Y)
            img.alpha_composite(t, (int(cx - t.width / 2), int(cy - t.height / 2)))
            if labels:
                d.text((cx - 16, cy + t.height / 2 + 2), f"ID {mid}", fill=(30, 30, 30, int(255 * alpha)), font=F(14, True))


def write_text_box(img, lines, x, y, w):
    d = ImageDraw.Draw(img)
    h = 14 + 26 * len(lines)
    d.rounded_rectangle([x, y, x + w, y + h], 10, fill=(255, 255, 255, 235), outline=(170, 170, 180), width=2)
    for i, s in enumerate(lines):
        d.text((x + 12, y + 8 + i * 26), s, fill=(30, 30, 40), font=F(17))


def main():
    pdf, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    sc = Scene(load_pages(pdf))
    vid = cv2.VideoWriter(os.path.join(out, "조립_안내_영상.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    stills = []

    def emit(img, hold=1):
        frame = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
        for _ in range(hold):
            vid.write(frame)
        return img

    def section(n, seconds, render, still_name, still_t=None):
        frames = int(seconds * FPS)
        last = None
        for i in range(frames):
            last = render(i / max(1, frames - 1))
            emit(last)
        emit(last, FPS)                                        # 1 s pause on the last frame
        p = os.path.join(out, still_name)
        (render(still_t) if still_t is not None else last).convert("RGB").save(p)
        stills.append(p)

    # 1 print -----------------------------------------------------------------
    def s1(t):
        img = sc.base()
        sc.board(img, spread=1.0, cut=0.0, blink=False, labels=True)
        header(img, "1", "인쇄하기", ["체커보드 PDF 4장 + 마커 PDF 1장(+안내 1장)을 A4에 '실제 크기(100%)'로 인쇄합니다.",
                                       "인쇄 후 각 장 아래 100 mm 눈금자를 자로 재서 정확히 10 cm인지 확인합니다."])
        write_text_box(img, ["각 장 제목의 1/4 ~ 4/4 이름대로", "그림처럼 배치해 두세요."], 640, HDR + 680, 330)
        return img
    section(1, 3, s1, "1_인쇄.png")

    # 2 cut -------------------------------------------------------------------
    def s2(t):
        img = sc.base()
        blink = (int(t * 12) % 2 == 0) if t < 0.5 else True
        sc.board(img, spread=1.0, cut=ease((t - 0.45) / 0.45), blink=blink, labels=True)
        header(img, "2", "자르기", ["빨간 선 = 종이의 [자르기] 표시 변. 이 변만 검은 테두리 선을 따라 정확히 자릅니다.",
                                     "나머지 바깥 여백(A~O 글자, 1~7 숫자 있는 쪽)은 그대로 둡니다."])
        write_text_box(img, ["뒤 2장: 아래 변 + 안쪽 변", "앞 2장: 위 변 + 아래 변 + 안쪽 변",
                             "(앞 2장의 아래 변 = 로봇 베이스에 닿는 변)"], 600, HDR + 640, 380)
        return img
    section(2, 5, s2, "2_자르기.png", still_t=0.4)

    # 3 join ------------------------------------------------------------------
    def s3(t):
        img = sc.base()
        sp = 1 - ease(t / 0.8)
        sc.board(img, spread=sp, cut=1.0, labels=t < 0.6)
        d = ImageDraw.Draw(img)
        header(img, "3", "이어붙이기 (2×2)", ["잘린 변끼리 맞대서 48×24 cm 보드 한 장을 만듭니다. 이음매에서 검은 칸 모서리가 정확히 이어져야 합니다.",
                                             "뒷면을 테이프로 고정하고, 가능하면 얇은 판(아크릴·포맥스·폼보드)에 붙여 평평하게 만듭니다."])
        if t > 0.85:
            callout(d, 120, 0, "네 장이 만나는 점: 검은 칸 모서리가 딱 맞게", dx=70, dy=-150)
            callout(d, 0, 0, "아래 변 가운데(이음매 끝) = 반원 중심 O", dx=90, dy=60)
        return img
    section(3, 5, s3, "3_이어붙이기.png")

    # 4 stick ring markers on the acrylic -------------------------------------------
    n_mk = len(M.RING_LAYOUT)

    def s4(t):
        img = sc.base()
        d = ImageDraw.Draw(img)
        draw_acrylic(d)
        draw_robot(d)
        draw_half_disc(d, alpha=0.9)
        draw_O(d)
        sc.ring(img, upto=int(ease(t / 0.85) * n_mk + 0.999))
        header(img, "4", "둘레 마커를 아크릴판에 붙이기", ["마커(ID 10~17)를 점선대로 오려 반원·보드 자리 바깥에 붙입니다. 칸 위의 '↑ 로봇 앞쪽'이 로봇 앞을 향하게.",
                                                       "위치는 대략이면 됩니다(카메라가 나중에 직접 측정). 붙인 뒤에는 절대 움직이지 않게 고정."])
        if t > 0.9:
            write_text_box(img, ["빨간 반원 = 물체 범위 (반지름 23 cm)", "보드 자리(앞 28 cm, 좌우 27 cm)", "안에는 마커를 붙이지 않기"],
                           640, HDR + 640, 330)
        return img
    section(4, 5, s4, "4_둘레마커_붙이기.png")

    # 5 place the board + calibration 1 -----------------------------------------------
    def s5(t):
        img = sc.base()
        d = ImageDraw.Draw(img)
        draw_acrylic(d)
        sc.ring(img)
        slide = 80 * (1 - ease(t / 0.45))
        sc.board(img, dX=slide, cut=1.0)
        draw_robot(ImageDraw.Draw(img), arm_to=(150, 60) if 0.65 < t < 0.95 else None)
        d = ImageDraw.Draw(img)
        draw_O(d, pulse=abs(math.sin(t * 9)) if t > 0.45 else 0, label=False)
        if t > 0.5:
            draw_half_disc(d, alpha=0.6, width=2)
            callout(d, 0, 0, "아래 변 가운데 = 베이스 앞 가운데(O)", dx=-125, dy=150)
            callout(d, 0, -150, "아래 변 = 베이스 앞면에 맞대기", dx=-40, dy=110)
        header(img, "5", "보정 ①  보드 깔고 촬영 + 손끝 터치", ["보정할 때만 보드를 로봇 앞에 깝니다. 아래 변 = 베이스 앞면, 아래 변 가운데 = 베이스 가운데.",
                                                       "팔을 세운 채 사진 → 손끝으로 코너 몇 곳 터치(프로그램이 터치할 코너를 화면에 표시)."])
        camera_flash(img, (t - 0.5) / 0.12 if t > 0.5 else 2)
        return img
    section(5, 6, s5, "5_보정1_보드깔기.png")

    # 6 remove the board + calibration 2 ----------------------------------------------
    def s6(t):
        img = sc.base()
        d = ImageDraw.Draw(img)
        draw_acrylic(d)
        draw_half_disc(d, alpha=0.9)
        sc.ring(img)
        sc.board(img, dX=40 * ease(t / 0.4), alpha=1 - ease(t / 0.4))
        d = ImageDraw.Draw(img)
        draw_robot(d)
        draw_O(d, label=False)
        header(img, "6", "보정 ②  보드 치우고 촬영", ["보드를 걷어낸 뒤 사진 한 장 → 둘레 마커들의 정확한 위치가 저장됩니다.",
                                                "이후 매 세션은 이 마커만 보고 카메라를 자동 보정합니다 (보드는 다시 깔 필요 없음)."])
        camera_flash(img, (t - 0.55) / 0.12 if t > 0.55 else 2)
        return img
    section(6, 4, s6, "6_보정2_보드치우기.png")

    # 7 task layout ----------------------------------------------------------------
    def s7(t):
        img = sc.base()
        d = ImageDraw.Draw(img)
        draw_acrylic(d)
        draw_half_disc(d, alpha=0.9)
        sc.ring(img)
        draw_bins(d, alpha=ease(t / 0.4))
        draw_objects(d, alpha=ease((t - 0.4) / 0.3))
        draw_robot(d)
        draw_O(d, label=False)
        header(img, "7", "과제 상태", ["색종이 3장을 반원 가장자리에 놓고(위치는 조별 자유, 마커는 가리지 않기), 물체 6개는 반원 안에.",
                                      "체커보드는 치운 상태 그대로. 둘레 마커만 남아 있으면 됩니다."])
        if t > 0.8:
            write_text_box(img, ["색종이는 로봇 축에서 30 cm 안쪽이 안정적", "(그림의 위치는 예시)"], 600, HDR + 680, 380)
        return img
    section(7, 4, s7, "7_과제상태.png")
    vid.release()

    # one-page overview of all steps
    thumbs = [Image.open(p).resize((W // 2, H // 2), Image.LANCZOS) for p in stills]
    cols, rows = 2, (len(thumbs) + 1) // 2
    sheet = Image.new("RGB", (cols * W // 2, rows * H // 2 + 70), "white")
    ImageDraw.Draw(sheet).text((20, 18), "DofBot 반원 캘리브레이션 타깃 조립 안내 (한 장 요약)", fill="black", font=F(30, True))
    for i, t in enumerate(thumbs):
        sheet.paste(t, ((i % cols) * W // 2, 70 + (i // cols) * H // 2))
    sheet.save(os.path.join(out, "조립_안내_한장요약.png"))
    print("saved to", out)


if __name__ == "__main__":
    main()
