#!/usr/bin/env python3
"""DOFBOT teleoperation server.

Serves dofbot_teleop.html (3D simulator + Cartesian keyboard control) and, when the
page's "실제 로봇에 보내기" switch is on, writes the page's servo targets to the arm.

The page does the IK; this server only checks and applies servo angles:
  - joint limits, fingertip / joints above the table (same arm model as armctl.py)
  - large jumps are slowed down (move time grows with the angle change)
  - writes are coalesced and sent at most WRITE_HZ times per second
  - contact detection: when a joint stays STALL_DEG or more short of its command and stops
    moving (the arm pressed on the table or an object), the arm is held where it is and
    further targets that push that joint the same way are refused (the page snaps back)

Endpoints
  GET  /              control page
  GET  /api/servos    {"servos": [s1..s6], "dry_run": bool}   current angles (read from the arm)
  GET  /api/state     {"t", "measured": [..6], "commanded": [..6] or null, "commanded_age"}  for the recorder
  POST /api/servos    {"servos": [s1..s6], "ms": 120}          set target
  POST /api/stop      hold the arm where it is now

Run where Arm_Lib can reach the servo board (on this Yahboom image: inside the
dofbot_ai Docker container, which uses I2C bus 7 and host networking):
  python3 teleop_server.py                 # real arm, http://<pi>:8091
  python3 teleop_server.py --dry-run       # no arm: simulated servos, for testing anywhere
"""
import argparse
import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
from http import server
from socketserver import ThreadingMixIn

H, L1, L2, L3 = 12.5, 8.285, 8.285, 18.4
# servo ranges measured on the real arm (2026-11-16): joints 1-4 sweep the whole 0..180 freely
# 2026-11-30 (user: "음수값도 그냥 보내서 진행해"): the elbow and the wrist go BELOW 0 - by hand the user reached
# elbow -22.9 and wrist -8.9 while teaching the Picnic grasps, and Arm_Lib sends such angles unchanged
# (raw > 3100). Limits = what was reached by hand, no further.
LIMITS = [(0, 180), (0, 180), (-23, 180), (-12, 180), (0, 270), (5, 180)]   # gripper: widest free opening ~6 (0 hits the mechanical stop)
# model heights only keep clearly impossible poses out; the real table is found by contact detection
# (at long reach the real fingertip is lower than the model, so it touches before model z = 0)
MIN_TIP_Z, MIN_JOINT_Z = -2.5, 1.5   # 2026-12-07: hand-touched plate is at model z ~ -1 (measured) near the base
WRITE_HZ = 25
RESEND_AFTER = 0.3       # s: re-send the last target once if nothing newer arrives
MS_PER_DEG = 15          # a jump of N degrees takes at least N*15 ms
MONITOR_HZ = 15          # servo read-back rate (one reader; /api/state and /api/servos use it)
STALL_DEG = 10.0         # joint this far short of where it should be ... (4 deg tripped on plain gravity sag of an extended arm)
STALL_STILL = 0.8        # ... and moved less than this ...
STALL_TIME = 0.4         # ... during this long  -> blocked by contact
MOVE_LATENCY = 0.25      # s before a servo starts following a new command
HOLD_ERR = 5.0           # deg: while holding, the gripper command stays this far past its reading (3.5 -> 5.0
                         # 2026-12-12 "조금 더 조인 상태로": 9 ground loudly on 12-07, 1.8 was quiet)
# "short of its command" is measured against where the joint should be by now if it followed the
# move at the commanded speed (a slow 2.5 s move is not a contact just because it has not arrived)


def fk_heights(s2, s3, s4):
    p1 = math.radians(90 - s2)
    p2 = p1 + math.radians(90 - s3)
    p3 = p2 + math.radians(90 - s4)
    ze = H + L1 * math.cos(p1)
    zw = ze + L2 * math.cos(p2)
    zt = zw + L3 * math.cos(p3)
    return ze, zw, zt


def fk_tip(s2, s3, s4):
    p1 = math.radians(90 - s2)
    p2 = p1 + math.radians(90 - s3)
    p3 = p2 + math.radians(90 - s4)
    r = L1 * math.sin(p1) + L2 * math.sin(p2) + L3 * math.sin(p3)
    return r, fk_heights(s2, s3, s4)[2]


def check(servos):
    if not isinstance(servos, list) or len(servos) != 6:
        return "servos must be a list of 6 numbers"
    for i, (v, (lo, hi)) in enumerate(zip(servos, LIMITS), 1):
        if not isinstance(v, (int, float)) or not lo <= v <= hi:
            return f"servo{i}={v} outside {lo}..{hi}"
    ze, zw, zt = fk_heights(*servos[1:4])
    if min(ze, zw) < MIN_JOINT_Z or zt < MIN_TIP_Z:
        return f"pose goes below the table (tip z={zt:.1f} cm)"
    return None


class Arm:
    """Real arm through Arm_Lib, or a simulated one with --dry-run."""

    def __init__(self, dry_run, i2c_bus):
        self.dry = dry_run
        self.lock = threading.Lock()
        self.sim = [90, 150, 0, 1, 89, 30]
        self.sim_move = (0.0, list(self.sim), list(self.sim), 0.001)    # (t0, from, to, duration s)
        if not dry_run:
            from Arm_Lib import Arm_Device
            # the Arm_Lib installed in the container has its own default bus; only override if asked
            self.dev = Arm_Device() if i2c_bus is None else Arm_Device(i2c_bus)
            time.sleep(0.1)

    def _read_one(self, i):
        """Read servo i like Arm_serial_servo_read, but without its 0..180 range check:
        at power-on servo 3 rests at about -1.3 deg, which Arm_Lib reports as None.
        The angle is clamped into the joint limits instead."""
        bus, addr = self.dev.bus, self.dev.addr
        bus.write_byte_data(addr, i + 0x30, 0x0)
        time.sleep(0.003)
        p = bus.read_word_data(addr, i + 0x30)
        if p == 0:
            return None
        p = (p >> 8 & 0xff) | (p << 8 & 0xff00)
        a = 270 * (p - 380) / (3700 - 380) if i == 5 else 180 * (p - 900) / (3100 - 900)
        if i in (2, 3, 4):
            a = 180 - a
        lo, hi = LIMITS[i - 1]
        if not lo - 10 <= a <= hi + 10:      # far outside: treat as a bad read
            return None
        return round(min(hi, max(lo, a)), 1)

    def _sim_now(self):
        """dry-run servos: follow each command linearly over its move time, and stop where the
        sagging "real" fingertip would go below the table (a simulated contact)"""
        t0, a, b, d = self.sim_move
        u = min(1.0, max(0.0, (time.time() - t0) / d))
        s = [x + (y - x) * u for x, y in zip(a, b)]
        r, z = fk_tip(*s[1:4])
        if z - 2.0 * max(0.0, (r - 20) / 8) >= -0.2:
            self.sim = s
        else:
            self.sim = self.sim[:4] + s[4:]
        return self.sim

    def read(self):
        if self.dry:
            return [round(float(v), 1) for v in self._sim_now()]
        out = []
        with self.lock:
            for i in range(1, 7):
                v = None
                for _ in range(5):
                    try:
                        v = self._read_one(i)
                    except OSError:
                        v = None
                    if v is not None:
                        break
                    time.sleep(0.02)
                out.append(v)
                time.sleep(0.001)
        return out

    def write(self, servos, ms):
        s = [int(round(v)) for v in servos]
        if self.dry:
            # pretend to be the real arm: it sags (beyond ~20 cm the fingertip is lower than the
            # model) and stops on the table, so contact detection can be tried without hardware
            self.sim_move = (time.time(), list(self._sim_now()), [float(v) for v in s], max(int(ms), 1) / 1000)
            return
        with self.lock:
            self.dev.Arm_serial_servo_write6(*s, int(ms))


class Controller:
    def __init__(self, arm):
        self.arm = arm
        self.pending = None      # (servos, ms) waiting to be written
        self.last = None         # last written servos
        self.last_t = None       # time.time() of that write
        self.resends = 0
        self.cv = threading.Condition()
        self.measured, self.measured_t = None, 0.0
        self.hist = []           # (t, measured) of the last ~STALL_TIME s
        self.blocked = None      # {"servo": i (1-based), "dir": +1/-1, "at": angle, "t": time}
        self.contacts = 0
        self.segs = []           # recent moves (t0, from, to, duration s): the commanded motion profile
        threading.Thread(target=self._writer, daemon=True).start()
        threading.Thread(target=self._monitor, daemon=True).start()

    def read(self):
        """latest read-back (from the monitor if fresh, else read now)"""
        if self.measured is not None and time.time() - self.measured_t < 0.25:
            return list(self.measured)
        return self.arm.read()

    def set_target(self, servos, ms):
        err = check(servos)
        if err:
            return err
        b = self.blocked
        if b:
            # b["push"]: unit vector (joints 1-4) of how the joints were pushed back by the contact;
            # a move along it presses again, a move against it backs off
            along = sum((servos[i] - b["at"][i]) * b["push"][i] for i in range(4))
            if along > 1.0:
                return f"contact: servo{b['servo']} is pressing on something - move the other way"
            if along < -1.0:
                self.blocked = None                     # moving away from the contact
        with self.cv:
            self.pending = (servos, ms)
            self.cv.notify()
        return None

    def _new_seg(self, to, ms):
        now = time.time()
        frm = self.profile(now) if self.segs else (self.measured or to)
        self.segs.append((now, list(frm), [float(v) for v in to], max(int(ms), 1) / 1000))
        # keep the moves still needed to evaluate the profile MOVE_LATENCY (+ margin) ago
        while len(self.segs) > 1 and self.segs[1][0] < now - MOVE_LATENCY - 1.0:
            self.segs.pop(0)

    def profile(self, t):
        """commanded joint angles at time t: each move goes linearly from where the previous one
        was to its target in its duration"""
        seg = None
        for sg in self.segs:
            if sg[0] <= t:
                seg = sg
        if seg is None:
            return list(self.segs[0][1])
        t0, a, b, d = seg
        u = min(1.0, max(0.0, (t - t0) / d))
        return [x + (y - x) * u for x, y in zip(a, b)]

    def expected(self, t):
        """where the joints should be now: the commanded profile, MOVE_LATENCY late"""
        return self.profile(t - MOVE_LATENCY)

    def _monitor(self):
        """Read the servos continuously; hold the arm when a joint is blocked by contact."""
        period = 1.0 / MONITOR_HZ
        while True:
            t0 = time.time()
            if getattr(self, "gripping", False):          # grip() reads the gripper itself, much faster
                time.sleep(period)
                continue
            try:
                m = self.arm.read()
            except Exception as e:                       # never let the monitor die
                print("monitor read failed:", e, flush=True)
                m = [None]
            if None not in m:
                self.measured, self.measured_t = m, t0
                self.hist = [h for h in self.hist if t0 - h[0] <= STALL_TIME + 0.05] + [(t0, m)]
                self._check_contact(t0, m)
            time.sleep(max(0.0, period - (time.time() - t0)))

    def _check_contact(self, now, m):
        if not self.segs or self.blocked or now - self.hist[0][0] < STALL_TIME - 0.05:
            return
        exp, cmd = self.expected(now), self.segs[-1][2]
        old = self.hist[0][1]
        for i in range(4):                               # joints 1-4 (gripper squeezing an object is normal)
            lag, togo = exp[i] - m[i], cmd[i] - m[i]
            # behind where it should be, on the way to its target (not ahead / already there), and stuck
            if (abs(lag) >= STALL_DEG and abs(togo) >= STALL_DEG and lag * togo > 0
                    and abs(m[i] - old[i]) < STALL_STILL):
                hold = list(m[:4]) + list(cmd[4:])
                dev = [exp[k] - m[k] for k in range(4)]
                norm = math.sqrt(sum(d * d for d in dev))
                self.blocked = {"servo": i + 1, "at": [round(v, 1) for v in m[:4]], "t": now,
                                "push": [round(d / norm, 3) for d in dev],
                                "cmd": [round(v, 1) for v in cmd[:4]], "expected": [round(v, 1) for v in exp[:4]]}
                self.contacts += 1
                print(f"contact: servo{i + 1} measured {m[:4]} expected {self.blocked['expected']} -> holding", flush=True)
                with self.cv:
                    self.pending = None
                self.arm.write(hold, 200)
                self._new_seg(hold, 200)
                self.last, self.last_t = [float(v) for v in hold], time.time()
                return

    def grip(self, target, rate=40.0, squeeze=3.0, lag_thr=5.0, pose=None, hold=None):
        hold = HOLD_ERR if hold is None else max(2.0, min(12.0, float(hold)))   # per object (cartons firmer)
        """Close (or open) the gripper HERE on the Pi in a fast local loop and stop the moment it is blocked.
        2026-12-07, the gripper ground loudly at every grasp: the laptop's close loop needs ~0.2 s per step over the
        phone hotspot, so after the fingers met the object the command kept running 13-31 deg into it for 1.6-2.6 s
        before "held" was seen - the servo pushed at stall the whole time. Here: every few ms the command moves on
        at `rate` deg/s and the read-back is compared with it; free fingers trail by ~1.3 deg (measured at 25
        deg/s), so a lag > `lag_thr` on 3 reads in a row (~40 ms) = blocked by an object. The command is then set
        to the reading + `squeeze` (the holding force) at once. Nothing in the way -> it ends at `target`.
        `pose` (6 servos) is written first if given, so the arm joints are part of the commanded state."""
        if self.arm.dry:
            s = list(self.last or [90, 150, 0, 1, 89, 30])
            s[5] = target
            self.arm.write(s, 600)
            self._new_seg(s, 600)
            self.last, self.last_t = [float(v) for v in s], time.time()
            return {"ok": True, "result": "end", "at": target, "final": target, "elapsed": 0.6}
        with self.cv:
            self.pending = None
        base = [float(v) for v in (pose or self.last or self.read())]
        start = None
        for _ in range(5):
            with self.arm.lock:
                try:
                    start = self.arm._read_one(6)
                except OSError:
                    start = None
            if start is not None:
                break
            time.sleep(0.01)
        if start is None:
            return {"ok": False, "error": "gripper read failed"}
        sgn = 1.0 if target >= start else -1.0
        self.gripping = True
        t0 = time.time()
        cmd, m, over, moved, trace, result = start, start, 0, 0.0, [], None
        try:
            while True:
                t = time.time() - t0
                cmd = start + sgn * min(abs(target - start), rate * t)
                with self.arm.lock:
                    self.arm.dev.Arm_serial_servo_write(6, cmd, 30)
                    time.sleep(0.004)
                    try:
                        r = self.arm._read_one(6)
                    except OSError:
                        r = None
                if r is not None:
                    m = r
                    moved = max(moved, sgn * (m - start))
                    if self.measured is not None:
                        self.measured = list(self.measured[:5]) + [m]
                        self.measured_t = time.time()
                    s = base[:5] + [cmd]
                    self.last, self.last_t = s, time.time()        # the recorder sees the ramp
                    trace.append((round(t, 3), round(cmd, 1), round(m, 1)))
                    lag = sgn * (cmd - m)
                    over = over + 1 if (moved > 3.0 and lag > lag_thr) else 0
                    if over >= 3:
                        result = "held"
                        break
                    if abs(target - cmd) < 1e-6 and sgn * (target - m) < 3.0:
                        result = "end"
                        break
                if t > 0.8 and moved < 1.5:
                    result = "nomove"                              # never started: lost write / dead servo
                    break
                if t > abs(target - start) / rate + 1.0:
                    result = "held" if sgn * (target - m) > lag_thr else "end"
                    break
                time.sleep(0.004)
            final = m + sgn * squeeze if result == "held" else (m if result == "nomove" else target)
            final = min(180.0, max(5.0, final))
            with self.arm.lock:
                for _ in range(2):                                 # the board sometimes drops a write
                    self.arm.dev.Arm_serial_servo_write(6, final, 120)
                    time.sleep(0.005)
            if result == "held":
                # squeeze to seat the object, then HOLD with a small error only. 2026-12-07: a rigid Yakult bottle
                # held with the command 9 deg past the reading for the whole carry (episode bottle_lying 6: 143 vs
                # 128-135, hunting) ground loudly; at 1.8 deg (episode 5) it was quiet and still held.
                time.sleep(0.3)
                m2 = None
                for _ in range(4):                                 # a failed read must not leave the squeeze on
                    with self.arm.lock:
                        try:
                            m2 = self.arm._read_one(6)
                        except OSError:
                            m2 = None
                    if m2 is not None:
                        break
                    time.sleep(0.01)
                if m2 is None:
                    m2 = m                                         # last good reading (at contact)
                # 2026-12-12 user: "추가로 10도 더 조이는 걸 계속 시도하지 말고 조금 더 조인 상태로 계속 잡도록 (모터
                # 갈리는 소리 안 나게)" -> ONE settle: the hold is set to where the fingers really are now + HOLD_ERR,
                # both ways (rigid: back off from the squeeze; soft carton that gave way: follow it in once), and then
                # left alone for the whole carry. No further squeezing from the laptop.
                if m2 is not None and abs(sgn * (final - m2) - hold) > 0.5:
                    final = min(180.0, max(5.0, m2 + sgn * hold))
                    with self.arm.lock:
                        for _ in range(2):
                            self.arm.dev.Arm_serial_servo_write(6, final, 150)
                            time.sleep(0.005)
                m = m2                                             # report where the fingers really are
            s = base[:5] + [final]
            self._new_seg(s, 120)
            self.last, self.last_t = s, time.time()
        finally:
            self.gripping = False
        return {"ok": True, "result": result, "at": round(m, 1), "final": round(final, 1), "start": round(start, 1),
                "elapsed": round(time.time() - t0, 2), "trace": trace[-12:]}

    def hold(self):
        cur = self.read()
        if None in cur:
            return "servo read failed"
        with self.cv:
            self.pending = None
        self.arm.write(cur, 300)
        self._new_seg(cur, 300)
        self.last, self.last_t = cur, time.time()
        return None

    def state(self):
        """Measured angles (read now) + the latest commanded target, for the data recorder."""
        with self.cv:
            pend = self.pending
        commanded = list(pend[0]) if pend else self.last
        t = time.time()
        return {"t": t, "measured": self.read(), "commanded": commanded,
                "commanded_age": None if self.last_t is None or pend else round(t - self.last_t, 3)}

    def _writer(self):
        period = 1.0 / WRITE_HZ
        while True:
            with self.cv:
                while self.pending is None:
                    self.cv.wait()
                servos, ms = self.pending
                self.pending = None
            ref = self.last or self.read()
            if None not in ref:
                jump = max(abs(a - b) for a, b in zip(servos[:5], ref[:5]))
                ms = max(int(ms), int(jump * MS_PER_DEG))
            self.arm.write(servos, ms)
            self._new_seg(servos, ms)
            self.last, self.last_t = [float(v) for v in servos], time.time()
            time.sleep(period)
            # The board sometimes drops an I2C write (seen on this DOFBOT right after start-up).
            # Writes are absolute targets, so if no newer target arrives soon, send this one again.
            with self.cv:
                self.cv.wait_for(lambda: self.pending is not None, timeout=RESEND_AFTER)
                resend = self.pending is None
            # (not if the contact monitor or /api/stop has written a hold pose since)
            if resend and self.last == [float(v) for v in servos]:
                self.arm.write(servos, ms)
                self.resends += 1


REC_URL = "http://127.0.0.1:8090"     # recorder lives in dual_cam_view.py (needs the cameras)


def make_handler(ctrl, html_path, dry_run):
    class Handler(server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _proxy_rec(self, body=None):
            """Forward /rec/* to the camera server so the page only talks to one origin."""
            req = urllib.request.Request(REC_URL + self.path, data=body, method="POST" if body is not None else "GET",
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=5) as r:
                    data, code = r.read(), r.status
            except urllib.error.HTTPError as e:
                data, code = e.read(), e.code
            except Exception as e:
                data, code = json.dumps({"ok": False, "error": f"camera/recorder server unreachable: {e}"}).encode(), 502
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = open(html_path, "rb").read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/servos":
                self._json({"servos": ctrl.read(), "dry_run": dry_run, "resends": ctrl.resends,
                            "blocked": ctrl.blocked, "contacts": ctrl.contacts})
            elif self.path == "/api/state":
                self._json({**ctrl.state(), "dry_run": dry_run})
            elif self.path.startswith("/rec/"):
                self._proxy_rec()
            else:
                self.send_error(404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            if self.path.startswith("/rec/"):
                return self._proxy_rec(self.rfile.read(n) or b"{}")
            try:
                data = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._json({"ok": False, "error": "bad json"}, 400)
            if self.path == "/api/servos":
                err = ctrl.set_target(data.get("servos"), data.get("ms", 120))
                self._json({"ok": err is None, "error": err, "blocked": ctrl.blocked,
                            "measured": ctrl.read() if ctrl.blocked else None})
            elif self.path == "/api/stop":
                ctrl.blocked = None
                err = ctrl.hold()
                self._json({"ok": err is None, "error": err})
            elif self.path == "/api/grip":
                self._json(ctrl.grip(float(data.get("target", 170)), float(data.get("rate", 40)),
                                     float(data.get("squeeze", 3)), float(data.get("lag", 5)),
                                     data.get("pose"), data.get("hold")))
            else:
                self.send_error(404)

    return Handler


class Server(ThreadingMixIn, server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--i2c-bus", type=int, default=None, help="default: Arm_Lib's own default")
    ap.add_argument("--dry-run", action="store_true", help="no arm: simulate servos")
    ap.add_argument("--html", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "dofbot_teleop.html"))
    args = ap.parse_args()
    ctrl = Controller(Arm(args.dry_run, args.i2c_bus))
    print(f"teleop server on http://0.0.0.0:{args.port}  ({'DRY RUN' if args.dry_run else 'REAL ARM'})")
    Server(("", args.port), make_handler(ctrl, args.html, args.dry_run)).serve_forever()


if __name__ == "__main__":
    main()
