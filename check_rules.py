#!/usr/bin/env python3
"""Dry-run every object on the plate with ITS grasp rule (no arm motion) and draw where each rule would
grip, to check that the right rule is applied to the right outline.

Usage: python check_rules.py   -> cam_ref/rules_check.jpg + a text summary
"""
import os
import re
import subprocess
import sys
import urllib.request

import cv2
import numpy as np

import collect_server as CS
import scene

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    img = cv2.imdecode(np.frombuffer(urllib.request.urlopen(f"{CS.CAM}/external_full.jpg", timeout=10).read(),
                                     np.uint8), cv2.IMREAD_COLOR)
    cal, objs = scene.analyse(img)
    if cal is None:
        raise SystemExit("plate markers not visible")
    vis = img.copy()
    rv, tv, K, D = cal["rvec"], cal["tvec"], cal["K"], cal["D"]

    def proj(x, y, z=1.5):
        q = cv2.fisheye.projectPoints(np.array([[[x, y, z]]], float), np.asarray(rv, float), np.asarray(tv, float), K, D)[0]
        return tuple(int(v) for v in q.ravel())
    os.makedirs(os.path.join(HERE, "cam_ref"), exist_ok=True)
    for k, o in enumerate(objs, 1):
        mpath = os.path.join(HERE, "cam_ref", f"_mask_{k}.png")
        cv2.imwrite(mpath, o["mask"].astype(np.uint8) * 255)
        if o["cls"] not in CS.TASKS:
            print(k, o["cls"], "no rule")
            continue
        label, _, _, verified = CS.TASKS[o["cls"]]
        cmd = CS.grasp_command(o["cls"], o.get("variant"))
        full = cmd + ["--target", o["colour"], "--at", f"{o['xy0'][0]:.2f}", f"{o['xy0'][1]:.2f}", "--mask", mpath, "--dry"]
        r = subprocess.run([sys.executable, "-u"] + full, cwd=HERE, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        out = r.stdout + r.stderr
        keep = [ln for ln in out.splitlines() if re.search(r"attempt 1|gripper centre|tip |standing object fit|"
                                                            r"chubby|lying |back side|front side|knot|plan:|rim square|"
                                                            r"Error|error|refused|not found|SystemExit", ln)]
        print(f"{k}. {label} (r {o['r']:.1f}, {o['why']}) -> {o['colour']} paper   {' '.join(cmd)}")
        for ln in keep[:6]:
            print("     " + ln.strip()[:170])
        cnt = max(cv2.findContours(o["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
        cv2.drawContours(vis, [cnt], -1, (0, 255, 255), 6)
        x, y = o["px"].astype(int)
        cv2.putText(vis, f"{k}", (x - 20, y - 60), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (0, 255, 255), 6)
        # the grip point the rule chose
        g = None
        for ln in out.splitlines():
            m = re.search(r"attempt 1: at \(([-\d.]+), ([-\d.]+)\)", ln) or \
                re.search(r"gripper centre on the wall middle \(([-\d.]+), ([-\d.]+)\)", ln) or \
                re.search(r"standing object fit: axis \(([-\d.]+), ([-\d.]+)\)", ln)
            if m:
                g = (float(m.group(1)), float(m.group(2)))
        if g:
            cv2.drawMarker(vis, proj(*g), (255, 0, 255), cv2.MARKER_CROSS, 70, 8)
    out_path = os.path.join(HERE, "cam_ref", "rules_check.jpg")
    cv2.imwrite(out_path, cv2.resize(vis, (1296, 972)))
    print("->", out_path)


if __name__ == "__main__":
    main()
