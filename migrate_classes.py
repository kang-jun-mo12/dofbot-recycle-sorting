#!/usr/bin/env python3
"""One-off (2026-11-27): move the collected data from product classes to generic type + pose classes.
A full copy is made first (collect_backup_20261127, yolo_seg_backup_20261127).

collect/<old>/episode_N  ->  collect/<generic>/episode_M   (meta task text / ids, scene_start labels remapped)
collect/<old>/episode_N listed in REVIEW -> collect/_review/<old>__episode_N  (known bad: not deleted)
yolo_seg/labels/*.txt, meta/*.json  -> class ids / names remapped
"""
import glob
import json
import os
import shutil

import classes as K

ROOT = os.path.expanduser("~/dofbot_data")
COL = os.path.join(ROOT, "collect")
YS = os.path.join(ROOT, "yolo_seg")
OLD = K.OLD_CLASSES
REMAP = {i: K.CLASSES.index(K.FROM_RULE[c][0]) for i, c in enumerate(OLD)}
# known bad episodes (found 2026-11-27): a Picnic taken for a chocopie -> put on the GREEN paper; a missed vinyl
REVIEW = {("chocopie_front", "episode_000003"): "Picnic misread as chocopie, placed on the green (wrong) paper",
          ("vinyl", "episode_000002"): "vinyl+yakult merged blob, gripper missed (bag only dragged)"}


def remap_txt(path):
    lines = []
    for ln in open(path):
        v = ln.split()
        if v:
            lines.append(" ".join([str(REMAP[int(v[0])])] + v[1:]))
    open(path, "w").write("\n".join(lines) + ("\n" if lines else ""))


def main():
    for src, dst in ((COL, COL + "_backup_20261127"), (YS, YS + "_backup_20261127")):
        if os.path.isdir(src) and not os.path.exists(dst):
            shutil.copytree(src, dst)
            print("backup ->", dst)
    eps = []
    for old in OLD:
        for ep in sorted(glob.glob(os.path.join(COL, old, "episode_*"))):
            m = json.load(open(os.path.join(ep, "meta.json"), encoding="utf-8"))
            eps.append((m.get("recorded", ""), old, ep))
    eps.sort()
    for _, old, ep in eps:
        name = os.path.basename(ep)
        new, variant = K.FROM_RULE[old]
        mp = os.path.join(ep, "meta.json")
        m = json.load(open(mp, encoding="utf-8"))
        colour = m.get("target_paper", K.COLOUR[new])
        m.update({"task_id": new, "label": K.KO[new], "rule_cls": old, "variant": variant,
                  "task": f"pick up the {K.NOUN[new]} and place it on the {colour} paper",
                  "classes_migrated": "2026-11-27 product -> generic type + pose"})
        json.dump(m, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        if os.path.exists(os.path.join(ep, "scene_start.txt")):
            remap_txt(os.path.join(ep, "scene_start.txt"))
        sj = os.path.join(ep, "scene_start.json")
        if os.path.exists(sj):
            d = json.load(open(sj, encoding="utf-8"))
            d["classes"] = K.CLASSES
            for o in d["objects"]:
                if o.get("cls") in K.FROM_RULE:
                    o["rule_cls"] = o["cls"]
                    o["cls"], o["variant"] = K.FROM_RULE[o["cls"]]
            json.dump(d, open(sj, "w", encoding="utf-8"), indent=1)
        if (old, name) in REVIEW:
            dst = os.path.join(COL, "_review", f"{old}__{name}")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            m["review_reason"] = REVIEW[(old, name)]
            json.dump(m, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        else:
            d = os.path.join(COL, new)
            os.makedirs(d, exist_ok=True)
            n = len([x for x in os.listdir(d) if x.startswith("episode_")]) + 1
            dst = os.path.join(d, f"episode_{n:06d}")
        shutil.move(ep, dst)
        print(f"{old}/{name} -> {os.path.relpath(dst, COL)}")
    for old in OLD:                                 # remove the now-empty product folders
        d = os.path.join(COL, old)
        if os.path.isdir(d) and not os.listdir(d):
            os.rmdir(d)
    # YOLO-seg capture set
    for mp in glob.glob(os.path.join(YS, "meta", "*.json")):
        m = json.load(open(mp, encoding="utf-8"))
        for o in m["objects"]:
            for k in ("cls", "auto"):
                if o.get(k) in K.FROM_RULE:
                    o[k] = K.FROM_RULE[o[k]][0]
        json.dump(m, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        name = os.path.splitext(os.path.basename(mp))[0]
        with open(os.path.join(YS, "labels", name + ".txt"), "w") as f:
            for o in m["objects"]:
                f.write(f"{K.CLASSES.index(o['cls'])} " + " ".join(f"{v:.5f}" for v in o["poly"]) + "\n")
        print("yolo_seg", name, [o["cls"] for o in m["objects"]])


if __name__ == "__main__":
    main()
