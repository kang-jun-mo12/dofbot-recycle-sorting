#!/usr/bin/env python3
"""Small, cautious DOFBOT arm control helper (runs where Arm_Lib is importable).

Servo convention (checked against Yahboom preset poses):
  servo1: base yaw, 90 = straight ahead
  servo2/3/4: 90 = link continues straight; (90 - servo) = forward bend in degrees
  servo5: wrist roll, 90 = neutral        servo6: gripper, 30 = open ... 180 = closed

Planar model (cm). Angles phi are measured from vertical, positive = forward.
  H  = shoulder axis height above table
  L1 = shoulder->elbow, L2 = elbow->wrist axis, L3 = wrist axis->open fingertip

Commands:
  read
  fk
  joints s1 s2 s3 s4 s5 s6 [ms]     use '-' to keep a joint where it is
  pose R Z PITCH [ms] [yaw=S1] [roll=S5]
        fingertip at radius R cm, height Z cm above table,
        PITCH = degrees below horizontal (0 = level, 90 = straight down)
  grip ANGLE [ms]
"""
import math
import sys
import time

H, L1, L2, L3 = 12.5, 8.285, 8.285, 18.4
Z_MIN = 1.5          # refuse poses whose fingertip would be lower than this (cm)
# 2026-11-30: elbow down to -23 and wrist down to -12 (reached by hand while teaching; the user wants them used)
LIMITS = {1: (0, 180), 2: (0, 180), 3: (-23, 180), 4: (-12, 180), 5: (0, 270), 6: (20, 180)}


def fk(s2, s3, s4):
    p1 = math.radians(90 - s2)
    p2 = p1 + math.radians(90 - s3)
    p3 = p2 + math.radians(90 - s4)
    rw = L1 * math.sin(p1) + L2 * math.sin(p2)
    zw = H + L1 * math.cos(p1) + L2 * math.cos(p2)
    return {"wrist": (rw, zw),
            "tip": (rw + L3 * math.sin(p3), zw + L3 * math.cos(p3)),
            "pitch": math.degrees(p3) - 90}


def ik(r, z, pitch):
    p3 = math.radians(90 + pitch)
    rw = r - L3 * math.sin(p3)
    zw = z - H - L3 * math.cos(p3)
    c = (rw * rw + zw * zw - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    if abs(c) > 1:
        raise ValueError(f"out of reach (wrist target r={rw:.1f} z={zw + H:.1f})")
    q3 = math.acos(c)                                   # elbow-up solution
    p1 = math.atan2(rw, zw) - math.atan2(L2 * math.sin(q3), L1 + L2 * math.cos(q3))
    q4 = p3 - p1 - q3
    s = [90 - math.degrees(p1), 90 - math.degrees(q3), 90 - math.degrees(q4)]
    for i, v in zip((2, 3, 4), s):
        lo, hi = LIMITS[i]
        if not lo <= v <= hi:
            raise ValueError(f"servo{i}={v:.0f} outside {lo}..{hi} for r={r} z={z} pitch={pitch}")
    return s


def main():
    args = sys.argv[1:]
    cmd = args[0] if args else "read"
    if cmd == "ik":                                    # math only, no hardware
        print([round(v, 1) for v in ik(*map(float, args[1:4]))])
        return

    from Arm_Lib import Arm_Device
    arm = Arm_Device()
    time.sleep(0.1)

    def read_one(i):
        # like Arm_serial_servo_read without its 0..180 check (servo 3 rests at ~-1.3 deg at power-on)
        arm.bus.write_byte_data(arm.addr, i + 0x30, 0x0)
        time.sleep(0.003)
        p = arm.bus.read_word_data(arm.addr, i + 0x30)
        if p == 0:
            return None
        p = (p >> 8 & 0xff) | (p << 8 & 0xff00)
        a = 270 * (p - 380) / (3700 - 380) if i == 5 else 180 * (p - 900) / (3100 - 900)
        if i in (2, 3, 4):
            a = 180 - a
        lo, hi = LIMITS[i]
        return None if not lo - 10 <= a <= hi + 10 else int(round(min(hi, max(lo, a))))

    def read():
        out = []
        for i in range(1, 7):
            v = None
            for _ in range(5):
                try:
                    v = read_one(i)
                except OSError:
                    v = None
                if v is not None:
                    break
                time.sleep(0.02)
            out.append(v)
            time.sleep(0.01)
        return out

    def report(tag):
        cur = read()
        line = f"{tag} servos={cur}"
        if None not in cur[1:4]:
            f = fk(*cur[1:4])
            line += " tip=(r %.1f, z %.1f) pitch=%.0f" % (f["tip"][0], f["tip"][1], f["pitch"])
        print(line)
        return cur

    def move(target, ms=None):
        cur = read()
        if None in cur:
            raise SystemExit(f"servo read failed: {cur}")
        tgt = [cur[i] if t is None else float(t) for i, t in enumerate(target)]
        for i, v in enumerate(tgt, 1):
            lo, hi = LIMITS[i]
            if not lo <= v <= hi:
                raise SystemExit(f"servo{i}={v:.0f} outside {lo}..{hi}; not moving")
        f = fk(*tgt[1:4])
        if f["tip"][1] < Z_MIN:
            raise SystemExit("fingertip would be at z=%.1f cm (< %.1f); not moving" % (f["tip"][1], Z_MIN))
        delta = max(abs(a - b) for a, b in zip(tgt[:5], cur[:5]))
        if ms is None:
            ms = int(max(800, delta * 35))             # ~30 deg/s at most
        # Only write the joints that were asked for: re-sending read-back angles
        # to the others would make a loaded joint creep toward its sagged reading.
        for i, t in enumerate(target, 1):
            if t is not None:
                arm.Arm_serial_servo_write(i, int(round(tgt[i - 1])), int(ms))
                time.sleep(0.003)
        time.sleep(ms / 1000.0 + 0.4)
        # the first I2C write after start-up is sometimes dropped: if a joint
        # that should have moved a lot did not move at all, send it once more
        moved_again = False
        after = read()
        for i, t in enumerate(target, 1):
            if t is not None and after[i - 1] is not None and abs(tgt[i - 1] - cur[i - 1]) > 10 \
                    and abs(after[i - 1] - cur[i - 1]) <= 2:
                arm.Arm_serial_servo_write(i, int(round(tgt[i - 1])), int(ms))
                moved_again = True
        if moved_again:
            print("(re-sent a dropped command)")
            time.sleep(ms / 1000.0 + 0.4)
        now = report("moved ->")
        # contact check: an arm joint that stopped short means it hit something
        for i in (2, 3, 4):
            if target[i - 1] is not None and now[i - 1] is not None and abs(now[i - 1] - tgt[i - 1]) > 5:
                raise SystemExit(f"STALL servo{i}: target {tgt[i - 1]:.0f}, actual {now[i - 1]} -> stopping")

    if cmd in ("read", "fk"):
        report("now")
    elif cmd == "joints":
        vals = [None if a == "-" else float(a) for a in args[1:7]]
        move(vals, int(args[7]) if len(args) > 7 else None)
    elif cmd == "pose":
        r, z, pitch = map(float, args[1:4])
        ms, yaw, roll = None, None, None
        for a in args[4:]:
            if a.startswith("yaw="):
                yaw = float(a[4:])
            elif a.startswith("roll="):
                roll = float(a[5:])
            else:
                ms = int(a)
        s2, s3, s4 = ik(r, z, pitch)
        move([yaw, s2, s3, s4, roll, None], ms)
    elif cmd == "grip":
        ms = int(args[2]) if len(args) > 2 else 800
        move([None, None, None, None, None, float(args[1])], ms)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
