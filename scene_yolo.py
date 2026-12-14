#!/usr/bin/env python3
"""YOLO-seg 로 장면 분석 (scene.analyse 와 같은 모양의 결과).

물체 영역과 클래스는 yolo_server.py(학습한 YOLO11-seg)가 정하고, 위치(로봇 cm)·특징·색종이는
기존 scene.py 의 보정(마커)과 계산을 그대로 씁니다. 잡는 규칙(grasp_command)은 클래스에 따라 정해집니다.

YOLO 클래스(11개, 저장소 configs/classes.yaml) -> 수집기 작업(TASKS 키) + variant
  snack_bag_front / snack_bag_back -> snack_bag (front / back: 뒷면은 --back 규칙)
  cup_upside_down                  -> 잡는 규칙 없음 (건너뜀)

2026-12-10 일반화 (Test 2 = 다른 조 물체): YOLO 는 처음 보는 상품의 종류를 대부분 틀린다 (실제 판 사진에 다른 조
물체를 붙인 합성 장면 113개: 위치는 93 % 찾았지만 분리수거통은 40 %만 맞음). 그래서
 1. 물체 후보 = YOLO 검출(신뢰도 > 0.25) + FastSAM 후보(종류 무관, YOLO 와 겹치지 않는 것) - yolo_server 가 줌
 2. 후보를 판/색종이/반원/크기로 거르고
 3. 남은 후보마다 CLIP(yolo_server /classify)이 종류 확률을 주고, 'none'(집게/팔/빈 판/테이프)이면 버림
 4. 종류 (fuse_kind): 우리 물체 사진과 아주 비슷하고(CLIP 특징 유사도 >= KNOWN_SIM) 그 물체 종류가 YOLO 와 같으면
    YOLO 클래스 그대로. 아니면 CLIP 종류 (+ W_YOLO x YOLO 신뢰도). YOLO 는 처음 보는 물체에도 0.9 넘게 확신하며
    틀려서 (합성 장면 틀린 62개 중 27개가 >= 0.9) 신뢰도로는 우리 물체를 가를 수 없음 -> 유사도로 가름.
    2026-12-10 시험: 우리 물체 통 328/330, 다른 조 물체 205/210 (W_YOLO 0, KNOWN_SIM 0.95).
 5. 자세(세움/누움): YOLO 종류와 같으면 YOLO 자세, 아니면 YOLO 의 자세 단어를 옮기거나 모양으로 추정 (guess_pose)
CLIP 서버가 없으면(--no-clip) 예전처럼 YOLO 만 쓴다.
"""
import json
import os
import urllib.request

import cv2
import numpy as np

import scene

YOLO_URL = os.environ.get("DOFBOT_YOLO", "http://127.0.0.1:8099")
YOLO_CLASSES = ["paper_ball", "carton_standing", "carton_lying", "snack_bag_front", "snack_bag_back",
                "vinyl_bundle", "bottle_standing", "bottle_lying", "cup_standing", "cup_lying", "cup_upside_down"]
# YOLO 클래스 -> (수집기 작업, variant, 놓을 색종이)
TO_TASK = {"paper_ball": ("paper_ball", None, "blue"),
           "carton_standing": ("carton_standing", None, "blue"),
           "carton_lying": ("carton_lying", None, "blue"),
           "snack_bag_front": ("snack_bag", "front", "green"),
           "snack_bag_back": ("snack_bag", "back", "green"),
           "vinyl_bundle": ("vinyl_bundle", None, "green"),
           "bottle_standing": ("bottle_standing", None, "red"),
           "bottle_lying": ("bottle_lying", None, "red"),
           "cup_standing": ("cup_standing", None, "red"),
           "cup_lying": ("cup_lying", None, "red"),
           "cup_upside_down": ("cup_upside_down", None, "red")}      # TASKS 에 없음 -> 자동 수집에서 건너뜀


USE_CLIP = True        # False = 예전처럼 YOLO 클래스만
LOW_CONF = 0.25        # 이 위의 YOLO 검출은 후보 (MIN_CONF 이하는 CLIP 이 물체라고 할 때만 남김)
W_YOLO = 0.0           # 우리 물체가 아닐 때 YOLO 신뢰도 가중치. 합성 장면(처음 보는 물체 113개)에서 0 이 가장 좋음
                       # (통 110 / 0.5: 108 / 1.0: 91)
KNOWN_SIM = 0.95       # 우리 물체 갤러리와 이 이상 비슷하면 '우리 물체' (우리 0.93~0.99, 다른 조 최대 0.949)
# speed 2026-12-10 (user: "yolo로 이미 정확하면 할 필요가 없는 거 아니야?"): CLIP (8-view TTA on the CPU) costs ~1.6 s
# per object. In all logged runs YOLO >= 0.90 was overruled by CLIP once in 76 decisions (and that time CLIP was
# unsure, 0.49); below 0.90 CLIP fixed 7 of 19 -> CLIP only for YOLO < 0.90 and for FastSAM / edge proposals
CLIP_SKIP_CONF = 0.90
CLIP_CACHE = []           # [(outline at 1/8 size, yolo class, CLIP result)] - an unmoved object is not asked again
NONE_DROP = 0.5        # CLIP 'none' 확률이 이보다 크면 (YOLO 가 MIN_CONF 넘게 확신하지 않는 한) 버림
KIND_OF = {"paper_ball": "paper_ball", "carton_standing": "carton", "carton_lying": "carton",
           "snack_bag_front": "snack_bag", "snack_bag_back": "snack_bag", "vinyl_bundle": "vinyl_bundle",
           "bottle_standing": "bottle", "bottle_lying": "bottle", "cup_standing": "cup", "cup_lying": "cup",
           "cup_upside_down": "cup"}
KIND_COLOUR = {"paper_ball": "blue", "carton": "blue", "snack_bag": "green", "vinyl_bundle": "green",
               "bottle": "red", "cup": "red"}
# 세움 자세일 때 (바닥 지름/폭 cm, 높이 cm) - 처음 보는 상품도 비슷한 크기라고 봄 (classes.POSED)
POSED = {"carton": (4.8, 11.9), "bottle": (3.5, 7.5), "cup": (6.2, 5.5)}


MIN_CONF = 0.4     # 사용자 2026-11-30: 신뢰도 0.4 이하는 버림. 학습한 물체는 0.74~0.98, 판 위로 접힌 팔 집게를
                   # 과자봉지 0.39로 잡은 적 있음 (그것도 걸러짐)


# 과제 반원 (DofBot 분리수거 Task): 로봇 받침대 앞변 가운데가 중심, 반지름 23 cm, 받침대 앞쪽 절반.
# 로봇 좌표(서보1 축이 원점, x = 앞, y = 왼쪽)에서 받침대 앞변은 x = 5.5 cm.
HALF_DISC_ONLY = True
HALF_DISC = {"centre": (5.5, 0.0), "radius": 23.0, "margin": 1.5}


def in_half_disc(pt, margin=None):
    m = HALF_DISC["margin"] if margin is None else margin
    cx, cy = HALF_DISC["centre"]
    return pt[0] >= cx - m and float(np.hypot(pt[0] - cx, pt[1] - cy)) <= HALF_DISC["radius"] + m


def paper_mask(hsv, obj_masks):
    """색종이 3장 (넓힌 마스크). scene.work_region 과 같은 색 범위지만 YOLO가 찾은 물체 영역은 뺀다:
    2026-11-30 누운 피크닉의 큰 빨간 면이 '빨간 색종이'로 잡혀서 피크닉이 '색종이 위 물체'로 빠졌음"""
    objs = np.zeros(hsv.shape[:2], bool)
    for m in obj_masks:
        objs |= m
    keep = (~cv2.dilate(objs.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)).astype(np.uint8)
    papers = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in scene.PAPER_HSV.values():
        m = cv2.morphologyEx(cv2.inRange(hsv, lo, hi) * keep, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        for k in range(1, n):
            if st[k, 4] > 60000:
                papers[lab == k] = 255
    papers = cv2.morphologyEx(papers, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    return cv2.dilate(papers, np.ones((15, 15), np.uint8))


# SMALL colour papers (2026-11-30: the user swapped the big papers for ~7 cm squares at the edge of the half disc).
# An object set on such a paper hides it, so "mostly on a paper = already sorted" no longer works. Instead the
# paper CENTRES are remembered while they are visible, and an object lying over a remembered centre is sorted.
PAPER_MIN_PX, PAPER_MAX_R = 4000, 31.0
PAPERS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_places.json")
# colour -> robot (x, y) of the paper centre, last time the WHOLE paper was seen; kept on disk because at start-up
# an object may already be sitting on a paper. PAPER_PX = its size in pixels when whole.
PAPERS, PAPER_PX = {}, {}
try:
    _saved = json.load(open(PAPERS_FILE))
    PAPERS.update(_saved.get("places", {}))
    PAPER_PX.update(_saved.get("px", {}))
except (OSError, ValueError):
    pass
LAST = {"all": []}             # every detection of the last analyse() (before the "already sorted" filter)


def update_papers(hsv, cal, obj_masks):
    objs = np.zeros(hsv.shape[:2], bool)
    for m in obj_masks:
        objs |= m
    keep = (~cv2.dilate(objs.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)).astype(np.uint8)
    cx, cy = HALF_DISC["centre"]
    for name in ("blue", "green", "red"):
        m = cv2.inRange(hsv, *scene.PAPER_HSV[name])
        if name == "red":
            m |= cv2.inRange(hsv, *scene.PAPER_HSV["red2"])
        m = cv2.morphologyEx(m * keep, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        best = None
        for k in range(1, n):
            if st[k, 4] < PAPER_MIN_PX:
                continue
            g = cal["p2r"](np.asarray(cen[k], float)[None], 0.0)[0]
            if g[0] < 2.0 or float(np.hypot(g[0] - cx, g[1] - cy)) > PAPER_MAX_R:
                continue                                 # not on the plate near the half disc (clothes, chairs)
            if best is None or st[k, 4] > best[0]:
                best = (st[k, 4], g)
        # a paper half hidden by an object has its centre shifted (2026-11-30: red moved 0.4 cm under a carton
        # end): only a paper seen about as large as its largest view updates the remembered place
        # user 2026-11-30: the papers are FIXED on the plate -> once a place is known it is kept (delete
        # paper_places.json to measure them again after moving the papers)
        if best is not None and name not in PAPERS:
            PAPERS[name] = [round(float(best[1][0]), 2), round(float(best[1][1]), 2)]
            PAPER_PX[name] = int(max(best[0], PAPER_PX.get(name, 0)))
    try:
        json.dump({"places": PAPERS, "px": PAPER_PX}, open(PAPERS_FILE, "w"))
    except OSError:
        pass
    return PAPERS


# 2026-12-10: OFF. The paper-free retrained model (yolo26m_clean_20261210/ft_best) has <= 1.4 % paper in its carton
# outlines, and this colour cut would remove 12-29 % of the real red face of a lying Picnic next to the red paper.
STRIP_PAPERS = False


def strip_papers(blob, hsv, cal, near_cm=5.0):
    """2026-12-10 (yolo26m model): a carton standing next to a small colour paper came out with 10-23 % of the
    paper inside its outline, which turned the real-size box fit 4-11 deg (IoU 0.72-0.89 -> 0.92-0.95 without it).
    Remove the outline pixels that are paper-coloured AND lie (on the plate) inside a FIXED paper (~7 cm square:
    within near_cm of a remembered paper centre). Pixel by pixel - not whole colour regions: a red snack bag
    touching the red paper is one red region with it and was cut to half. Returns the cleaned blob (largest piece),
    or the blob unchanged if too little would be left."""
    if not PAPERS:
        return blob
    cut = np.zeros(blob.shape, bool)
    for name, pc in PAPERS.items():
        m = cv2.inRange(hsv, *scene.PAPER_HSV[name]) > 0
        if name == "red":
            m |= cv2.inRange(hsv, *scene.PAPER_HSV["red2"]) > 0
        ys, xs = np.nonzero(blob & m)
        if len(xs) == 0:
            continue
        g = cal["p2r"](np.c_[xs, ys].astype(float), 0.0)
        near = np.hypot(*(g - np.asarray(pc, float)).T) <= near_cm
        cut[ys[near], xs[near]] = True
    if cut.sum() < 300:
        return blob
    cut = cv2.dilate(cut.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    b = cv2.morphologyEx((blob & ~cut).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(b)
    if n < 2:
        return blob
    b = lab == 1 + int(np.argmax(st[1:, 4]))
    return b if b.sum() >= 0.5 * blob.sum() else blob


def covers(G, pt, slack=0.0):
    """the outline G (robot cm on the plate) contains the point, or comes within `slack` cm of it"""
    return cv2.pointPolygonTest(np.asarray(G, np.float32).reshape(-1, 1, 2), (float(pt[0]), float(pt[1])), True) > -slack


SKIP_ON_PAPER = False     # 2026-12-14: objects on a colour paper are NOT skipped any more (see analyse)


def is_paper_itself(blob, hsv, cal):
    """user 2026-12-14 (with SKIP_ON_PAPER off): the red colour PAPER itself was detected as a snack bag. A detection
    is the paper itself when most of its pixels have that paper's colour, its centre is within 4 cm of where the
    paper is remembered, and it is no bigger than the paper (a red chocopie bag ON the red paper is ~4x bigger)."""
    ys, xs = np.nonzero(blob)
    if len(xs) == 0 or not PAPERS:
        return None
    g = cal["p2r"](np.array([[xs.mean(), ys.mean()]], float), 0.0)[0]
    for name, pc in PAPERS.items():
        if float(np.hypot(*(g - np.asarray(pc, float)))) > 4.0:
            continue
        if len(xs) > 1.6 * PAPER_PX.get(name, 25000):
            continue
        m = cv2.inRange(hsv, *scene.PAPER_HSV[name])
        if name == "red":
            m |= cv2.inRange(hsv, *scene.PAPER_HSV["red2"])
        if float(np.mean(m[ys, xs] > 0)) >= 0.6:
            return name
    return None


def on_small_paper(G, cam):
    """True if the object (outline G projected on the plate) lies over a remembered paper centre: the centre is
    inside the outline (2 cm slack) and close to the outline's camera-side end, where the object really stands
    (a tall object's outline stretches away from the camera, possibly over a paper it does not touch)"""
    if not PAPERS:
        return None
    near = G[np.argmin(np.hypot(*(G - cam).T))]
    for name, pc in PAPERS.items():
        p = np.asarray(pc, float)
        inside = cv2.pointPolygonTest(G.astype(np.float32).reshape(-1, 1, 2), (float(p[0]), float(p[1])), True)
        # the centre must be clearly INSIDE the outline: a carton lying beside the red paper with one end over the
        # paper's corner (2026-11-30) is not sorted
        if inside > 0.5 and float(np.hypot(*(p - near))) < 9.0:
            return name
    return None


def detect(img, url=YOLO_URL, timeout=60):
    body = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
    req = urllib.request.Request(f"{url}/detect", data=body, headers={"Content-Type": "image/jpeg"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.load(r)
    if "error" in out:
        raise RuntimeError("YOLO: " + out["error"])
    return out


def classify(token, polys, url=YOLO_URL, timeout=120):
    body = json.dumps({"token": token, "polys": polys}).encode()
    req = urllib.request.Request(f"{url}/classify", data=body, headers={"Content-Type": "application/json"},
                                 method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.load(r)
    if "error" in out:
        raise RuntimeError("CLIP: " + out["error"])
    return out["results"]


def fuse_kind(yolo_cls, conf, clip):
    """(kind, 점수 dict, 근거). 우리 물체(갤러리 유사도 >= KNOWN_SIM, 그 종류 = YOLO 종류)면 YOLO, 아니면 CLIP."""
    ykind = KIND_OF.get(yolo_cls) if yolo_cls else None
    ks = clip.get("known_sim")
    if ykind and ks is not None and ks >= KNOWN_SIM and clip.get("known_kind") == ykind:
        return ykind, dict(clip["kind_p"]), "known"
    # 2026-12-10 14:44: our lying Picnic (YOLO carton_lying 0.98, gallery carton 0.946-0.947) fell just under
    # KNOWN_SIM and CLIP then said snack_bag 0.49 / carton 0.34 -> wrong rule. Nearly-known + YOLO very sure + same
    # kind -> YOLO.
    if ykind and ks is not None and ks >= KNOWN_SIM - 0.01 and conf >= 0.95 and clip.get("known_kind") == ykind:
        return ykind, dict(clip["kind_p"]), "near-known"
    sc = dict(clip["kind_p"])
    if yolo_cls:
        k = KIND_OF.get(yolo_cls)
        if k in sc:
            sc[k] += W_YOLO * conf
    return max(sc, key=sc.get), sc, "clip"


def guess_pose(kind, f, cal):
    """YOLO 가 자세를 못 줄 때(다른 종류라고 했거나 FastSAM 후보): 서 있는 물체는 카메라 바로 아래 지점에서 먼 쪽으로
    길게 누워 보인다 (lean 큼, 긴 변 ~ 바닥폭 + 높이 x 거리 / 카메라높이). 누운 물체는 긴 변 ~ 높이, 방향 아무렇게나."""
    fp, h = POSED[kind]
    if kind == "cup" and f["short"] > fp:
        # 2026-12-14 (task 2): a big yogurt tub (rice-bowl size) has the Yoplait's proportions, not its size
        fp, h = f["short"], h * f["short"] / fp
    cam_h = float(cal["cam"][2])
    stand_long = fp + h * f["nadir"] / max(cam_h, 1.0)
    d_stand = abs(f["long"] - stand_long) + abs(f["short"] - fp)
    d_lie = abs(f["long"] - max(fp, h)) + abs(f["short"] - min(fp, h))
    return "standing" if f["lean"] > 0.9 and d_stand < d_lie else "lying"


def to_class(kind, pose, variant):
    """(종류, 자세, 앞뒤) -> (수집기 작업 = TASKS 키, YOLO 11클래스 이름)"""
    if kind == "snack_bag":
        return "snack_bag", "snack_bag_" + (variant or "front")
    if kind in ("paper_ball", "vinyl_bundle"):
        return kind, kind
    name = f"{kind}_{pose}"
    return name, name


def analyse(img, cal=None, url=YOLO_URL):
    """(cal, objs) - objs 는 가까운 것부터. 각 물체: mask, px, xy0, r, feat, cls(작업), variant, colour,
    yolo_cls, conf, why"""
    cal = cal or scene.calib_from_image(img)
    if cal is None:
        return None, []
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    det = detect(img, url)
    LAST["det"] = det                    # 2026-12-10: proposals + CLIP token for the edge sweep (collect_server)
    use_clip = USE_CLIP and "token" in det
    blobs = []
    for d in det["objects"]:
        if d["conf"] <= (LOW_CONF if use_clip else MIN_CONF):
            continue
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.asarray(d["poly"], np.float32).round().astype(np.int32)], 1)
        if m.sum() >= 500:
            d = dict(d, src="yolo")
            blobs.append((d, m.astype(bool)))
    # one object = one detection: 2026-11-30 a Picnic at the plate edge came out as carton_standing 0.91 AND
    # carton_lying at the same spot -> keep the more confident of two masks that mostly overlap
    blobs.sort(key=lambda b: -b[0]["conf"])
    kept = []
    for d, m in blobs:
        if all((m & k).sum() < 0.5 * min(m.sum(), k.sum()) for _, k in kept):
            kept.append((d, m))
    blobs = kept
    if use_clip and det.get("proposals"):
        # FastSAM 후보: YOLO 가 못 찾은 물체. 판 위(>= 25 %), YOLO 물체와 겹치지 않음, 큰 후보가 자기 조각을 이김
        # (단, YOLO 물체 2개 이상을 품은 큰 후보 = 붙은 물체 덩어리 -> 버림)
        plate, _p, pbig = scene.work_region(hsv, cal)
        props = []
        ksum = [k.sum() for _, k in blobs]
        for poly in det["proposals"]:
            # speed 2026-12-10: every test on the proposal's bounding box only (was ~1.5 s for 54 full-size masks)
            pts = np.asarray(poly, np.int32).reshape(-1, 2)
            x0, y0 = np.maximum(pts.min(0), 0)
            x1, y1 = np.minimum(pts.max(0) + 1, (W, H))
            if x1 <= x0 or y1 <= y0:
                continue
            mc = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillPoly(mc, [pts - (x0, y0)], 1)
            mc = mc.astype(bool)
            n = mc.sum()
            if n < 1500 or np.mean(plate[y0:y1, x0:x1][mc] > 0) < 0.25 or np.mean(pbig[y0:y1, x0:x1][mc] > 0) > 0.3:
                continue
            if any((mc & k[y0:y1, x0:x1]).sum() > 0.3 * min(n, ks) for (_, k), ks in zip(blobs, ksum)):
                continue
            m = np.zeros((H, W), bool)
            m[y0:y1, x0:x1] = mc
            props.append((n, m))
        props.sort(key=lambda x: -x[0])
        taken = []
        for n, m in props:
            if any((m & k).sum() > 0.6 * n for k in taken):
                continue                                 # 이미 남긴 큰 후보의 조각
            taken.append(m)
            blobs.append(({"cls": None, "id": -1, "conf": 0.0, "src": "fastsam"}, m))
    papers_big = paper_mask(hsv, [b for _, b in blobs])
    update_papers(hsv, cal, [b for _, b in blobs])
    if STRIP_PAPERS:
        blobs = [(d, strip_papers(b, hsv, cal)) for d, b in blobs]     # paper caught inside an outline
    objs = []
    LAST["all"] = []
    for d, blob in blobs:
        cnt_ = max(cv2.findContours(blob.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
        G_ = cal["p2r"](cnt_.reshape(-1, 2)[::4].astype(float), 0.0)
        LAST["all"].append({"yolo_cls": d["cls"], "conf": d["conf"], "G": G_})
        # user 2026-12-14: "판 안에서 인식된거는 색종이랑 겹쳐있다고 알아서 제외하지 말고 다 옮기도록 해 사람이 물건
        # 옮긴것은 알아서 다 빼주니까" - a standing Picnic put down on the blue paper was skipped as "already sorted".
        # The people take every placed object off the paper, so whatever is on the plate is moved, papers or not.
        pp_ = is_paper_itself(blob, hsv, cal)
        if pp_:
            print(f"   {d.get('cls')} {float(d.get('conf') or 0):.2f} is the {pp_} colour paper itself -> not an object", flush=True)
            continue
        if SKIP_ON_PAPER and on_small_paper(G_, np.asarray(cal["cam"][:2], float)):
            continue                                     # set on a (small) colour paper = already sorted
        if SKIP_ON_PAPER and np.mean(papers_big[blob] > 0) > 0.3:
            continue                                     # 이미 색종이 위 = 분류 끝난 물체
        ys, xs = np.nonzero(blob)
        cpx = np.array([xs.mean(), ys.mean()])
        g = cal["p2r"](cpx[None], 0.0)[0]
        r = float(np.hypot(*g))
        if not 7.0 < r < 31.0:
            continue                                     # 팔이 닿지 않는 곳 (2026-11-30: r 33의 테이프 반사가 비닐 0.86)
        if HALF_DISC_ONLY:
            # 사용자 2026-11-30: 물체는 항상 과제 반원 안에만 있음 -> 반원 밖에서 잡힌 것은 버림.
            # 기준점 = 윤곽을 판(z=0)에 내린 점 중 카메라 바로 아래 지점에 가장 가까운 점. 서 있는 물체는 사진에서
            # 카메라 반대쪽으로 길게 누워 보여서 윤곽 중심은 6 cm까지 밖으로 밀리지만, 이 점은 실제 바닥 위치임.
            cnt = max(cv2.findContours(blob.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
            G = cal["p2r"](cnt.reshape(-1, 2)[::4].astype(float), 0.0)
            near = G[np.argmin(np.hypot(*(G - cal["cam"][:2]).T))]
            if not in_half_disc(near):
                continue
        if d["cls"] is not None:
            task, variant, colour = TO_TASK.get(d["cls"], (d["cls"], None, "red"))
        else:
            task, variant, colour = None, None, None
        o = {"mask": blob, "px": cpx, "xy0": g, "r": r, "cls": task, "variant": variant, "colour": colour,
             "yolo_cls": d["cls"], "yolo_raw": d["cls"], "conf": d["conf"], "rule_cls": None, "src": d["src"],
             "why": f"YOLO {d['cls']} {d['conf']:.2f}" if d["cls"] else "FastSAM"}
        o["feat"] = scene.features(img, o, cal)
        if d["src"] == "fastsam" and not (12.0 <= o["feat"]["area"] <= 130.0 and o["feat"]["val"] >= 0.4):
            continue                                     # 물체 크기가 아님 / 어두움 (투명 테이프, 판 그림자)
        objs.append(o)
    if use_clip and objs:
        sure = [o for o in objs if o["src"] == "yolo" and o["conf"] >= CLIP_SKIP_CONF]
        for o in sure:
            o["how"] = "yolo"
            o["why"] = f"yolo {o['yolo_raw']} {o['conf']:.2f} | CLIP skipped (YOLO sure)"
        ask = [o for o in objs if not any(o is q for q in sure)]
        res, new = [None] * len(ask), []
        for k, o in enumerate(ask):
            sm = cv2.resize(o["mask"].astype(np.uint8), (W // 8, H // 8), interpolation=cv2.INTER_NEAREST) > 0
            o["_sm"] = sm
            for sm2, ycls, c in CLIP_CACHE:
                inter = (sm & sm2).sum()
                if ycls == o["yolo_raw"] and inter and inter / float((sm | sm2).sum()) >= 0.9:
                    res[k] = c
                    break
            else:
                new.append(k)
        if new:
            polys = []
            for k in new:
                cnt = max(cv2.findContours(ask[k]["mask"].astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_NONE)[0], key=len)
                polys.append(cv2.approxPolyDP(cnt, 1.5, True).reshape(-1, 2).tolist())
            try:
                got = classify(det["token"], polys, url)
                del CLIP_CACHE[:-60]
                for k, c in zip(new, got):
                    res[k] = c
                    CLIP_CACHE.append((ask[k]["_sm"], ask[k]["yolo_raw"], c))
            except Exception as e:                       # noqa: BLE001  CLIP 실패 -> YOLO 만 (예전 방식)
                print("CLIP failed, YOLO only:", e, flush=True)
                res = None
        for o in ask:
            o.pop("_sm", None)
        if res is not None:
            keep = list(sure)
            for o, c in zip(ask, res):
                o["clip"] = c
                if c["none_p"] > NONE_DROP and o["conf"] <= MIN_CONF:
                    continue                             # 물체가 아님 (집게, 판, 테이프 ...)
                if o["src"] == "yolo" and o["conf"] <= MIN_CONF and max(c["kind_p"].values()) < 0.5:
                    continue                             # 약한 YOLO 검출 + CLIP 도 확신 없음
                kind, sc, how = fuse_kind(o["yolo_raw"], o["conf"], c)
                ykind = KIND_OF.get(o["yolo_raw"])
                if kind in POSED:
                    yc = o["yolo_raw"] or ""
                    if ykind == kind:
                        pose = yc.split("_", 1)[1]                       # YOLO 자세 그대로 (upside_down 포함)
                    elif yc.endswith("_standing") or yc.endswith("_lying"):
                        pose = yc.rsplit("_", 1)[1]                      # 다른 종류라도 자세는 YOLO 를 믿음
                    else:
                        pose = guess_pose(kind, o["feat"], cal)
                else:
                    pose = None
                variant = o["variant"] if (kind == "snack_bag" and ykind == "snack_bag") else (
                    "front" if kind == "snack_bag" else None)
                task, ycls = to_class(kind, pose, variant)
                o.update(cls=task, variant=variant, colour=KIND_COLOUR[kind], yolo_cls=ycls, kind=kind)
                top = sorted(c["kind_p"].items(), key=lambda x: -x[1])[:2]
                o["why"] = (f"{o['src']} {o['yolo_raw'] or '-'} {o['conf']:.2f} | CLIP "
                            + " ".join(f"{k} {v:.2f}" for k, v in top) + f" none {c['none_p']:.2f}"
                            + (f" known {c['known_sim']:.3f}" if c.get("known_sim") is not None else "")
                            + f" -> {ycls} ({how})")
                o["how"] = how
                keep.append(o)
            objs = keep
        else:
            objs = list(sure) + [o for o in ask if o["src"] == "yolo"]
    objs = [o for o in objs if o["cls"] is not None and (o["src"] == "yolo" or "clip" in o)]
    if not use_clip:
        objs = [o for o in objs if o["conf"] > MIN_CONF]
    objs.sort(key=lambda o: o["r"])
    return cal, objs
