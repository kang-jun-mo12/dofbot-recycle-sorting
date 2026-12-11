#!/usr/bin/env python3
"""Hand-teaching server for the DOFBOT (separate from teleop_server.py).

Turn the servo torque OFF, move the arm by hand, press S (or the button) to save the six servo angles
(plus the two camera images). Torque back ON holds the arm where it is (the current angles are sent
as the target first, so it does not jump).

It talks to the servo board directly (Arm_Lib, I2C), so teleop_server.py must NOT run at the same time
(both would drive the same servos). The server refuses to start while it is running (--force to skip).

Saved to ~/dofbot_data/hand_poses/<session>/ : poses.jsonl (one line per saved pose) and
pose_NNN_external.jpg / pose_NNN_wrist.jpg.

Run on the Pi:
  cd ~/dofbot_tools && PYTHONPATH=$HOME/colcon_ws/src/Arm_Lib python3 -u hand_teach_server.py --port 8092 --i2c-bus 1
Page: http://<pi>:8092/
"""
import argparse
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LIMITS = [(0, 180), (0, 180), (0, 180), (0, 180), (0, 270), (0, 180)]
H, L1, L2, L3, Z0 = 12.5, 8.285, 8.285, 18.4, 2.4          # arm model (cm); plate surface at model z 2.4
HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "hand_teach.html")
CAM = "http://127.0.0.1:8090"


def fk(s):
    """tip (x, y, z above the plate) and pitch from servo angles (same model as armctl / the pick code)"""
    p1 = math.radians(90 - s[1])
    p2 = p1 + math.radians(90 - s[2])
    p3 = p2 + math.radians(90 - s[3])
    rw = L1 * math.sin(p1) + L2 * math.sin(p2)
    zw = H + L1 * math.cos(p1) + L2 * math.cos(p2)
    r, z = rw + L3 * math.sin(p3), zw + L3 * math.cos(p3)
    b = math.radians(s[0] - 90)
    return {"x": round(r * math.cos(b), 2), "y": round(r * math.sin(b), 2), "r": round(r, 2),
            "z_model": round(z, 2), "z_above_plate": round(z - Z0, 2), "pitch": round(math.degrees(p3) - 90, 1),
            "bearing": round(s[0] - 90, 1)}


class Arm:
    def __init__(self, i2c_bus):
        from Arm_Lib import Arm_Device
        self.dev = Arm_Device() if i2c_bus is None else Arm_Device(i2c_bus)
        self.lock = threading.Lock()
        self.torque = True
        time.sleep(0.1)

    def _read_one(self, i):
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
        if not lo - 60 <= a <= hi + 60:                  # a raw-read glitch, not a pose
            return None
        # NOT clamped (user 2026-11-30: "-값도 다 저장되도록"): by hand a joint can be pushed past the range the
        # servo can be commanded to (elbow at -21 deg while teaching the standing carton). The true angle is
        # shown and saved; set_torque() clamps only what it sends.
        return round(a, 1)

    def read(self, tries=4):
        out = []
        with self.lock:
            for i in range(1, 7):
                v = None
                for _ in range(tries):
                    try:
                        v = self._read_one(i)
                    except OSError:
                        v = None
                    if v is not None:
                        break
                    time.sleep(0.005)
                out.append(v)
        return out

    def read_steady(self):
        """median of 3 reads per servo (the gripper read-back glitches now and then)"""
        rs = [self.read() for _ in range(3)]
        out = []
        for k in range(6):
            vals = sorted(r[k] for r in rs if r[k] is not None)
            out.append(vals[len(vals) // 2] if vals else None)
        return out

    def set_torque(self, on):
        """Returns the list of servos (1-6) that will MOVE to their limit because they are outside the
        commandable range, or None when torque-on was refused."""
        moved = []
        if on:
            # hold where the arm is NOW: send the measured angles as the target first, then torque on
            s = self.read_steady()
            if any(v is None for v in s):
                # never switch on blind: the servos would jump to the LAST COMMANDED pose (2026-11-30: with the
                # elbow unreadable, stopping the server would have snapped the arm back to the folded pose)
                return None
            tgt = [int(round(min(hi, max(lo, v)))) for v, (lo, hi) in zip(s, LIMITS)]
            moved = [k + 1 for k, (v, t) in enumerate(zip(s, tgt)) if abs(v - t) > 1.5]
            with self.lock:
                self.dev.Arm_serial_servo_write6(*tgt, 600)
            time.sleep(0.05)
        with self.lock:
            self.dev.Arm_serial_set_torque(1 if on else 0)
        self.torque = bool(on)
        return moved


class Store:
    def __init__(self, root, session=None):
        self.dir = os.path.join(os.path.expanduser(root), session or time.strftime("session_%Y%m%d_%H%M%S"))
        os.makedirs(self.dir, exist_ok=True)
        self.poses = []
        pj = os.path.join(self.dir, "poses.jsonl")
        if os.path.exists(pj):                           # continuing a session after a server restart
            self.poses = [json.loads(ln) for ln in open(pj, encoding="utf-8") if ln.strip()]

    def save(self, servos, label):
        n = len(self.poses) + 1
        imgs = {}
        for cam in ("external", "wrist"):
            try:
                data = urllib.request.urlopen(f"{CAM}/{cam}_full.jpg", timeout=4).read()
                fn = f"pose_{n:03d}_{cam}.jpg"
                open(os.path.join(self.dir, fn), "wb").write(data)
                imgs[cam] = fn
            except Exception as e:                      # camera server down: keep the angles anyway
                imgs[cam] = f"unavailable ({e.__class__.__name__})"
        rec = {"n": n, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "label": label, "servos": servos,
               "tip": fk(servos) if all(v is not None for v in servos) else None, "images": imgs}
        with open(os.path.join(self.dir, "poses.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.poses.append(rec)
        return rec

    def drop_last(self):
        if not self.poses:
            return None
        rec = self.poses.pop()
        with open(os.path.join(self.dir, "poses.jsonl"), "w", encoding="utf-8") as f:
            for r in self.poses:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return rec


def make_handler(arm, store):
    class Hd(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                return json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return {}

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                b = open(PAGE, "rb").read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(b)
            elif self.path == "/api/state":
                s = arm.read()
                self._json({"servos": s, "torque": arm.torque,
                            "out_of_range": [k + 1 for k, (v, (lo, hi)) in enumerate(zip(s, LIMITS))
                                             if v is not None and not lo <= v <= hi],
                            "tip": fk(s) if all(v is not None for v in s) else None,
                            "saved": len(store.poses), "dir": store.dir})
            elif self.path == "/api/poses":
                self._json({"poses": store.poses, "dir": store.dir})
            elif self.path == "/poses.jsonl":
                b = open(os.path.join(store.dir, "poses.jsonl"), "rb").read() if store.poses else b""
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Disposition", "attachment; filename=poses.jsonl")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            body = self._body()
            if self.path == "/api/torque":
                moved = arm.set_torque(bool(body.get("on")))
                if moved is None:
                    self._json({"ok": False, "torque": arm.torque,
                                "error": "could not read every servo - torque NOT switched on (the arm would jump)"})
                else:
                    self._json({"ok": True, "torque": arm.torque, "moved_to_limit": moved})
            elif self.path == "/api/save":
                s = arm.read_steady()
                if any(v is None for v in s):
                    self._json({"ok": False, "error": f"could not read every servo: {s}"})
                    return
                self._json({"ok": True, "pose": store.save(s, str(body.get("label", ""))[:80])})
            elif self.path == "/api/delete_last":
                self._json({"ok": True, "removed": store.drop_last()})
            else:
                self._json({"error": "not found"}, 404)
    return Hd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8092)
    ap.add_argument("--i2c-bus", type=int, default=None)
    ap.add_argument("--data-dir", default="~/dofbot_data/hand_poses")
    ap.add_argument("--force", action="store_true", help="start even if teleop_server.py is running")
    ap.add_argument("--limp", action="store_true",
                    help="the torque is OFF right now (server restarted in the middle of teaching)")
    ap.add_argument("--session", default=None, help="continue saving into this existing session folder name")
    a = ap.parse_args()
    if not a.force:
        r = subprocess.run(["pgrep", "-f", "teleop_server.py"], capture_output=True, text=True)
        others = [p for p in r.stdout.split() if p.strip() and int(p) != os.getpid()]
        if others:
            sys.exit(f"teleop_server.py is running (pid {' '.join(others)}): stop it first - both would drive "
                     f"the same servos")
    arm = Arm(a.i2c_bus)
    if a.limp:
        arm.torque = False
    store = Store(a.data_dir, a.session)
    srv = ThreadingHTTPServer(("0.0.0.0", a.port), make_handler(arm, store))

    def bye(*_):
        # leave the arm held (torque on, at its current angles) - never limp after the server stops
        try:
            arm.set_torque(True)
        finally:
            os._exit(0)
    signal.signal(signal.SIGTERM, bye)
    signal.signal(signal.SIGINT, bye)
    print(f"hand-teach server on http://0.0.0.0:{a.port}  (saving to {store.dir})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
