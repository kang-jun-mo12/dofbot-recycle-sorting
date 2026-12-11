#!/usr/bin/env python3
"""Measure the real range of each DOFBOT joint by moving it slowly on the real arm.

Each joint is swept in small steps in a pose chosen so the rest of the arm stays clear of the
table. After every step the servo is read back; if it ends up more than STALL_DEG short of the
command (it is blocked by something), the sweep stops, backs off and records that angle as the
limit. Poses whose fingertip / joints would go below the table (model) are never sent.

Usage: python limit_test.py OUT.json [joint ...]     joints: 1 2 3 4   (default: all)
"""
import json
import math
import sys
import time
import urllib.request

import armctl

API = "http://172.20.10.2:8091/api"
STEP, STALL_DEG, BACKOFF = 3, 4.0, 5
TABLE_Z = 2.0                      # keep every joint / the fingertip at least this high (model, cm)


def get():
    return json.load(urllib.request.urlopen(API + "/servos", timeout=5))["servos"]


def post(s, ms):
    req = urllib.request.Request(API + "/servos", data=json.dumps({"servos": [round(v, 1) for v in s], "ms": ms}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    return json.load(urllib.request.urlopen(req, timeout=5))


def heights(s):
    p1 = math.radians(90 - s[1]); p2 = p1 + math.radians(90 - s[2]); p3 = p2 + math.radians(90 - s[3])
    ze = armctl.H + armctl.L1 * math.cos(p1)
    zw = ze + armctl.L2 * math.cos(p2)
    return ze, zw, zw + armctl.L3 * math.cos(p3)


def move_to(s, ms):
    """slow joint move to a pose (server also slows big jumps)"""
    r = post(s, ms)
    if not r["ok"]:
        raise SystemExit(f"pose rejected: {r['error']}")
    time.sleep(ms / 1000 + 0.6)
    return get()


def sweep(base, j, stop):
    """sweep servo j (1-based) from base[j-1] toward `stop`; return the furthest angle reached"""
    s = list(base)
    cur = s[j - 1]
    direction = 1 if stop > cur else -1
    reached = cur
    for a in range(int(round(cur)) + direction * STEP, int(stop) + direction, direction * STEP):
        s[j - 1] = a
        if min(heights(s)) < TABLE_Z:
            print(f"    servo{j}={a}: would go below the table (model) -> stop here")
            return reached, "table"
        r = post(s, 250)
        if not r["ok"]:
            print(f"    servo{j}={a}: server refused ({r['error']})")
            return reached, "server"
        time.sleep(0.45)
        got = get()[j - 1]
        if got is None or abs(got - a) > STALL_DEG:
            print(f"    servo{j}={a}: actual {got} -> BLOCKED, backing off")
            s[j - 1] = a - direction * BACKOFF
            post(s, 300); time.sleep(0.6)
            return a - direction * BACKOFF, "blocked"
        reached = got
    return reached, "end of range"


# pose for each test: (start pose, low target, high target)
UP = [90, 90, 90, 90, 90, 178]
TESTS = {
    1: ("base (arm pointing straight up)", UP, 0, 180),
    4: ("wrist pitch (upper arm and forearm straight up)", UP, 0, 180),
    3: ("elbow (upper arm straight up, wrist straight)", UP, 0, 180),
    2: ("shoulder forward (arm straight) / backward (folded like the rest pose)", None, 0, 180),
}


def main():
    out = sys.argv[1]
    joints = [int(j) for j in sys.argv[2:]] or [1, 4, 3, 2]
    result = {}
    start = get()
    print("start", start)
    # lift the arm first: straight up, slowly
    move_to(UP, 3000)
    for j in joints:
        name, pose, lo, hi = TESTS[j]
        print(f"servo {j}: {name}")
        if j == 2:
            fwd_pose = [90, 90, 90, 90, 90, 178]                  # straight arm, swing forward
            move_to(fwd_pose, 1500)
            lo_got, lo_why = sweep(fwd_pose, 2, lo)
            move_to(UP, 2500)
            back_pose = [90, 90, 0, 90, 90, 178]                  # forearm forward, compact while the shoulder tips back
            move_to(back_pose, 2500)
            hi_got, hi_why = sweep(back_pose, 2, hi)
            move_to(back_pose, 1500); move_to(UP, 2500)
        else:
            move_to(pose, 1500)
            lo_got, lo_why = sweep(pose, j, lo)
            move_to(pose, 2000)
            hi_got, hi_why = sweep(pose, j, hi)
            move_to(pose, 2000)
        result[j] = {"low": lo_got, "low_stop": lo_why, "high": hi_got, "high_stop": hi_why}
        print(f"  -> servo {j}: {lo_got} ({lo_why}) .. {hi_got} ({hi_why})")
        json.dump(result, open(out, "w"), indent=1)
    move_to(UP, 1500)
    print("done:", json.dumps(result))


if __name__ == "__main__":
    main()
