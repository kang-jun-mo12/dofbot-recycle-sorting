#!/usr/bin/env python3
"""CLIP 제로샷 종류 분류 (처음 보는 다른 조 물체용 일반화).

2026-12-10: Test 2 는 다른 조의 물체(같은 종류, 다른 상품)를 쓴다. YOLO 는 우리 6개 물체로만 학습해서 처음 보는
상품의 종류를 틀릴 수 있으므로, 물체 윤곽(YOLO 마스크)마다 CLIP 이 종류를 글(프롬프트)과 비교해 판단한다.
- 입력: 항공캠 원본 사진 + 물체 마스크. 마스크 바깥을 검게 한 bbox(+15 %) 크롭을 쓴다
  (흰 배경이 섞이면 종이팩을 병으로 보는 등 크게 틀렸음 - 과수원 복숭아 사례).
- 모델: ViT-B/16 (여러 개를 주면 확률 평균), 크롭을 90도씩 4회전 x 좌우반전 = 8뷰 평균(TTA).
  2026-12-10 비교 (다른 조 물체 15개 x 카메라 조건 12변형 = 180장): B/16 단독 통 97~98 %, B/32+B/16 평균 94~97 %,
  B/32 단독 90 % -> B/16 단독. 프롬프트 = v2 (재질/자세 표현을 더한 것).
- 우리 물체 알아보기 (known): 우리 물체 크롭 330장의 B/16 특징(갤러리)과 가장 비슷한 정도. 우리 물체는 다른 사진의
  같은 물체와 0.93~0.99, 다른 조 물체는 최대 0.949 -> 0.95 이상이면 '우리 물체' (YOLO 를 믿음, scene_yolo).
- 'none' 클래스: 로봇 집게/팔, 빈 판, 테이프, 손 등 물체가 아닌 것을 거르는 글. 종류 확률은 none 을 뺀 6개로 다시 정규화.
결과: kind 6개 확률, bin(paper/vinyl/plastic) 확률, none 확률.
"""
import os
import time

import cv2
import numpy as np

KINDS = ["paper_ball", "carton", "snack_bag", "vinyl_bundle", "bottle", "cup"]
BIN = {"paper_ball": "paper", "carton": "paper", "snack_bag": "vinyl", "vinyl_bundle": "vinyl",
       "bottle": "plastic", "cup": "plastic"}

PROMPTS = {
    'paper_ball': [
        'a crumpled ball of white paper',
        'a wad of crumpled A4 paper',
        'a scrunched up paper ball',
        'a crumpled sheet of paper with matte texture',
        'a ball of crumpled printer paper',
    ],
    'carton': [
        'a small paper juice box',
        'a paper milk carton',
        'a rectangular drink carton box',
        'a tetra pak drink box',
        'a paper drink carton lying on its side',
        'a small cardboard beverage carton with a printed label',
        'a juice box with a straw hole',
    ],
    'snack_bag': [
        'a shiny plastic snack bag',
        'a sealed chip bag with printed graphics',
        'a crinkly candy wrapper bag',
        'a pillow-shaped snack package',
        'a metallic foil snack wrapper',
        'a sealed plastic bag of chips with crimped ends',
    ],
    'vinyl_bundle': [
        'a tied plastic bag',
        'a crumpled translucent plastic bag',
        'a knotted vinyl bag',
        'a scrunched plastic wrapper',
        'a thin white plastic grocery bag tied in a knot',
        'a glossy crumpled plastic shopping bag',
        'a twisted plastic bag with wrinkles',
    ],
    'bottle': [
        'a small plastic yogurt drink bottle',
        'a tiny plastic bottle like yakult',
        'a small white plastic bottle with a narrow neck',
        'a small plastic bottle seen from directly above showing its round cap',
        'a small plastic bottle lying on its side',
    ],
    'cup': [
        'an empty plastic yogurt cup',
        'a small square plastic yogurt container',
        'a white plastic cup',
        'an upside-down plastic yogurt cup',
        'a plastic yogurt cup lying on its side',
        'a plastic cup with a rim',
    ],
}
# 2026-12-14 (task 2): another team brings a big yogurt tub (about rice-bowl size). Its own text prototype, merged
# into "cup" after the softmax: putting these captions into PROMPTS['cup'] moved the cup mean and our own Yoplait
# crops were missed 6 times (Ak 317/330); as a separate prototype the old result is unchanged (318/330, 26/30, 171/180)
SUB_PROMPTS = {"cup": ['a large round plastic yogurt tub',
                       'a big empty plastic yogurt container the size of a rice bowl',
                       'a wide round plastic food tub without a lid']}
TEMPLATES = ['a photo of {}.', 'a photo of {}, seen from above.', 'a top-down photo of {} on a black table.', 'a close-up photo of {}.']
NONE_PROMPTS = ["a black robot gripper", "a black metal robot arm", "an empty black table surface",
                "a strip of tape on a black table", "a reflection of light on a black surface", "a human hand",
                "a printed black and white square marker"]


def crop(img, mask, pad=0.15):
    """마스크 바깥 = 검정, bbox + pad"""
    ys, xs = np.nonzero(mask)
    x, y, w, h = xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    p = int(pad * max(w, h))
    H, W = mask.shape
    x0, y0, x1, y1 = max(0, x - p), max(0, y - p), min(W, x + w + p), min(H, y + h + p)
    c = img[y0:y1, x0:x1].copy()
    c[~mask[y0:y1, x0:x1].astype(bool)] = 0
    return c


class ClipKind:
    def __init__(self, models=("ViT-B/16",), tta=8, prompts=None, templates=None, device="cpu",
                 known="C:/Users/kangjunmo/dofbot_models/clip_known_B16.npz"):
        import clip
        import torch
        self.torch, self.tta = torch, tta
        torch.set_num_threads(os.cpu_count() or 4)
        prompts, templates = prompts or PROMPTS, templates or TEMPLATES
        self.models = []
        with torch.no_grad():
            for name in models:
                m, pre = clip.load(name, device=device)
                m.eval()
                T = []
                for k in KINDS + ["none"]:
                    ps = NONE_PROMPTS if k == "none" else prompts[k]
                    tpl = ["a photo of {}."] if k == "none" else templates
                    t = m.encode_text(clip.tokenize([tp.format(p) for p in ps for tp in tpl])).float()
                    t = t / t.norm(dim=-1, keepdim=True)
                    e = t.mean(0)
                    T.append(e / e.norm())
                self.sub = []                                # extra prototypes -> merged into their kind
                for k, ps in SUB_PROMPTS.items():
                    t = m.encode_text(clip.tokenize([tp.format(p) for p in ps for tp in templates])).float()
                    t = t / t.norm(dim=-1, keepdim=True)
                    e = t.mean(0)
                    T.append(e / e.norm())
                    self.sub.append(KINDS.index(k))
                self.models.append((name, m, pre, torch.stack(T)))
        # 우리 물체 갤러리 (B/16, 8뷰 특징) - 갤러리를 만든 모델과 같은 모델이 있을 때만
        self.known = None
        if known and os.path.exists(known) and "ViT-B/16" in models and tta == 8:
            g = np.load(known)
            self.known = (g["F"].astype(np.float32), [str(k) for k in g["kind"]], models.index("ViT-B/16"))

    def _views(self, pil):
        from PIL import Image
        out = []
        for fl in ((False, True) if self.tta == 8 else (False,)):
            b = pil.transpose(Image.FLIP_LEFT_RIGHT) if fl else pil
            for r in ((0, 90, 180, 270) if self.tta == 8 else (0,)):
                out.append(b.rotate(r, expand=True))
        return out

    def classify_crops(self, crops_bgr):
        """crops (BGR, 배경 검정) -> list of {kind_p, bin_p, none_p, kind, bin}"""
        from PIL import Image
        if not crops_bgr:
            return []
        torch = self.torch
        P, feats = 0, {}
        with torch.no_grad():
            for mi, (name, m, pre, T) in enumerate(self.models):
                views = []
                for c in crops_bgr:
                    views += [pre(v) for v in self._views(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)))]
                f = m.encode_image(torch.stack(views)).float()
                f = f / f.norm(dim=-1, keepdim=True)
                f = f.view(len(crops_bgr), -1, f.shape[-1]).mean(1)
                f = f / f.norm(dim=-1, keepdim=True)
                feats[mi] = f.numpy()
                pm = torch.softmax(100.0 * f @ T.T, dim=-1).numpy()
                n0 = len(KINDS) + 1
                for j, kk in enumerate(self.sub):
                    pm[:, kk] += pm[:, n0 + j]
                P = P + pm[:, :n0]
        P = P / len(self.models)
        ksim = kkind = None
        if self.known is not None:
            G, gk, mi = self.known
            S = feats[mi] @ G.T
            ksim, kkind = S.max(1), [gk[j] for j in S.argmax(1)]
        out = []
        for i, p in enumerate(P):
            none_p = float(p[-1])
            kp = p[:-1] / max(p[:-1].sum(), 1e-9)
            bp = {b: float(sum(kp[i] for i, k in enumerate(KINDS) if BIN[k] == b)) for b in ("paper", "vinyl", "plastic")}
            out.append({"kind_p": {k: round(float(kp[i]), 4) for i, k in enumerate(KINDS)},
                        "bin_p": {b: round(v, 4) for b, v in bp.items()}, "none_p": round(none_p, 4),
                        "kind": KINDS[int(np.argmax(kp))], "bin": max(bp, key=bp.get),
                        "known_sim": None if ksim is None else round(float(ksim[i]), 4),
                        "known_kind": None if kkind is None else kkind[i]})
        return out

    def classify(self, img, masks):
        t0 = time.time()
        r = self.classify_crops([crop(img, m) for m in masks])
        for x in r:
            x["ms"] = int((time.time() - t0) * 1000 / max(1, len(r)))
        return r
