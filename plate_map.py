#!/usr/bin/env python3
"""Measure the REAL plate height under the fingertip all over the work area (user 2026-12-07: "땅을 밀면서 잡는다 -
계산해서 땅에 안 닿게, 모든 물체에 대해").

The arm model's fingertip height is wrong by a different amount at every reach (sag, servo scale): Z0 = 2.4 was
measured at r 21-28 only, so near the base the fingers stopped high (shallow grips) and far out they pressed into
the plate. Here the gripper (open 30, fingers level) is lowered very slowly at a grid of points; at each point the
fingertip height computed from the MEASURED joint angles stops following the commanded one when the fingertips touch
the plate. That model z is the plate there. Result: plate_map.json, used by pick_place_calib.plate_at(x, y).

Run with an EMPTY plate:  python plate_map.py            (--dry: only print the plan)
"""
import argparse
import json
import math
import os
import time

import pick_place_calib as M

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "plate_map.json")
RADII = (11, 13, 16, 19, 23, 27)
BEARINGS = (-50, -25, 0, 25, 50)          # deg, + = left
STEP, START_ABOVE, MAX_BELOW = 0.35, 1.5, 4.0
GRIP = 30


def tip_from(servos):
    f = M.armctl.fk(*servos[1:4])
    return f["tip"]


def measure(x, y, z_hint, pitch):
    """lower in STEP cm steps from z_hint + START_ABOVE; the fingertip computed from the MEASURED joints follows
    the command ~1:1 in free air. When the fingers are on the plate it stops going down: over the last 3 steps
    (3 x STEP commanded) it dropped < 0.3 cm -> contact. (First version looked for the measured tip falling BEHIND
    the command - the wrong sign: the plate pushes the fingers UP. Its map was useless.)
    Returns (plate in COMMAND z = what to command to put the fingertips on the plate, plate in measured z, info)."""
    z = z_hint + START_ABOVE
    M.send(M.pose(x, y, z, pitch, GRIP), 500, extra=0.4)
    hist = [(z, tip_from(M.get()["servos"])[1])]
    while z > z_hint - MAX_BELOW:
        z -= STEP
        try:
            M.send(M.pose(x, y, z, pitch, GRIP), 180, extra=0.3)
        except SystemExit:                       # the server refused / reported a contact
            M.rq("/stop")
            return None, tip_from(M.get()["servos"])[1], "server refused / contact at command z %.2f" % z
        hist.append((z, tip_from(M.get()["servos"])[1]))
        if len(hist) >= 4 and hist[-4][1] - hist[-1][1] < 0.3:
            # it stopped following 3 steps ago: the command at that moment put the fingers on the plate
            zc, zm = hist[-4]
            M.send(M.pose(x, y, zc + 1.5, pitch, GRIP), 300, extra=0.15)          # back off right away
            return round(zc, 2), round(zm, 2), "drops " + " ".join(f"{hist[k][1] - hist[k + 1][1]:.2f}"
                                                                for k in range(len(hist) - 5, len(hist) - 1))
    return None, tip_from(M.get()["servos"])[1], "no contact"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--only", type=int, default=None, help="measure only the first N points (a check)")
    a = ap.parse_args()
    M.TEMPO = 0.5
    plan = []
    for b in BEARINGS:
        for r in RADII:
            x, y = r * math.cos(math.radians(b)), r * math.sin(math.radians(b))
            zs = [M.Z0 - MAX_BELOW, M.Z0 + START_ABOVE]
            p = None
            for near in (70, 60, 80, 50, 85, 40):
                try:
                    p = M.pitch_for(x, y, zs, near=near)
                    break
                except SystemExit:
                    continue
            hover = None
            if p is not None:                                 # as high as this pitch allows, up to 5 cm
                for hz in (5.0, 4.0, 3.0, 2.5, 2.0, 1.5):
                    if M.tryik(r, M.Z0 + hz, p) is not None:
                        hover = M.Z0 + hz
                        break
            plan.append((b, r, x, y, p, hover))
            print(f"bearing {b:+3d} r {r:2d}: ({x:5.1f}, {y:5.1f}) pitch {p} hover {hover}")
    if a.dry:
        return
    if a.only:
        plan = [q for q in plan if q[0] == 0][:a.only]
    pts = []
    M.arm_up()
    for k, (b, r, x, y, p, hover) in enumerate(plan):
        if p is None or hover is None:
            print(f"   skip bearing {b} r {r}: not reachable")
            continue
        if k == 0 or plan[k - 1][0] != b:                     # new bearing: up, fold-turn via the safe path
            M.slow_to(M.pose(x, y, hover, p, GRIP))
        else:
            M.send(M.pose(x, y, hover, p, GRIP), 600, extra=0.1)
        zc, zm, info = measure(x, y, M.Z0, p)
        print(f"bearing {b:+3d} r {r:2d}: plate at COMMAND z {zc} (measured {zm}; Z0 {M.Z0}) {info}", flush=True)
        pts.append({"bearing": b, "r": r, "x": round(x, 2), "y": round(y, 2), "pitch": p,
                    "z_plate": zc, "z_plate_measured": zm})
        M.send(M.pose(x, y, hover, p, GRIP), 400, extra=0.05)
    json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "gripper": GRIP, "points": pts},
              open(OUT, "w"), indent=1)
    print("saved", OUT)
    M.go_rest()


if __name__ == "__main__":
    M.run_safely(main)
