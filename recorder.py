#!/usr/bin/env python3
"""Demonstration recorder for the DOFBOT (runs inside dual_cam_view.py on the Pi).

While recording it saves, at a fixed rate (default 15 Hz):
  - the external camera frame and the wrist camera frame (JPEG, 640x480)
  - the measured servo angles (read back from the arm)  -> "state"
  - the commanded servo angles (what the control page sent) -> "action"
from teleop_server.py's /api/state.

Layout (one folder per episode):
  <root>/episodes/ep_YYYYmmdd_HHMMSS/
      meta.json            task, fps, result (success / fail / unlabeled), frame count, ...
      frames.jsonl         one line per frame: i, t, measured[6], commanded[6], ...
      external/000000.jpg
      wrist/000000.jpg
This maps directly onto a LeRobot dataset: observation.images.{external,wrist},
observation.state = measured, action = commanded, task = meta["task"].
"""
import json
import os
import shutil
import threading
import time
import urllib.request
from datetime import datetime

import cv2
import numpy as np

SERVO_ORDER = ["base", "shoulder", "elbow", "wrist_pitch", "wrist_roll", "gripper"]


def _frame(src):
    """Latest frame of a camera source as a BGR array (raw frame, or decoded relay JPEG)."""
    raw = getattr(src, "raw", None)
    if raw is not None:
        return raw
    jpg = getattr(src, "jpeg", None)
    return None if jpg is None else cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)


class Recorder:
    def __init__(self, sources, state_url, root, fps=15, size=(640, 480)):
        self.sources, self.state_url, self.root = sources, state_url, root
        self.fps, self.size = fps, size
        self.lock = threading.Lock()
        self.thread = None
        self.running = False
        self.ep = None            # dict describing the current / last episode

    # ---------- control ----------
    def start(self, task, fps=None):
        with self.lock:
            if self.running:
                return {"ok": False, "error": "already recording"}
            fps = int(fps or self.fps)
            name = datetime.now().strftime("ep_%Y%m%d_%H%M%S")
            path = os.path.join(self.root, "episodes", name)
            for sub in ("external", "wrist"):
                os.makedirs(os.path.join(path, sub), exist_ok=True)
            self.ep = {"name": name, "path": path, "task": (task or "").strip() or "unnamed task",
                       "fps": fps, "frames": 0, "dropped": 0, "missing_state": 0,
                       "start": time.time(), "end": None, "result": "recording"}
            self._write_meta()
            self.running = True
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
            return {"ok": True, "episode": name}

    def stop(self):
        with self.lock:
            if not self.running:
                return {"ok": False, "error": "not recording"}
            self.running = False
        self.thread.join(timeout=3)
        self.ep["end"] = time.time()
        self.ep["result"] = "unlabeled"
        self._write_meta()
        return {"ok": True, "episode": self.ep["name"], "frames": self.ep["frames"],
                "seconds": round(self.ep["end"] - self.ep["start"], 1)}

    def label(self, name, result):
        if self.running:
            return {"ok": False, "error": "still recording"}
        if result not in ("success", "fail", "discard"):
            return {"ok": False, "error": "result must be success / fail / discard"}
        path = os.path.join(self.root, "episodes", os.path.basename(name or ""))
        meta_path = os.path.join(path, "meta.json")
        if not name or not os.path.isfile(meta_path):
            return {"ok": False, "error": "no such episode"}
        if result == "discard":
            shutil.rmtree(path)
            return {"ok": True, "deleted": name}
        meta = json.load(open(meta_path))
        meta["result"] = result
        json.dump(meta, open(meta_path, "w"), ensure_ascii=False, indent=1)
        if self.ep and self.ep["name"] == name:
            self.ep["result"] = result
        return {"ok": True, "episode": name, "result": result}

    def status(self):
        ep_dir = os.path.join(self.root, "episodes")
        names = sorted(os.listdir(ep_dir)) if os.path.isdir(ep_dir) else []
        counts = {"success": 0, "fail": 0, "unlabeled": 0}
        for n in names:
            try:
                r = json.load(open(os.path.join(ep_dir, n, "meta.json"))).get("result")
                counts[r if r in counts else "unlabeled"] += 1
            except (OSError, ValueError):
                pass
        os.makedirs(self.root, exist_ok=True)
        ep = self.ep or {}
        return {"recording": self.running, "episode": ep.get("name"), "task": ep.get("task"),
                "frames": ep.get("frames", 0), "dropped": ep.get("dropped", 0),
                "missing_state": ep.get("missing_state", 0), "result": ep.get("result"),
                "seconds": round((time.time() if self.running else (ep.get("end") or time.time()))
                                 - ep.get("start", time.time()), 1) if ep else 0,
                "episodes": len(names), "counts": counts,
                "disk_free_gb": round(shutil.disk_usage(self.root).free / 1e9, 1)}

    # ---------- recording loop ----------
    def _get_state(self):
        try:
            with urllib.request.urlopen(self.state_url, timeout=0.3) as r:
                return json.load(r)
        except Exception:
            return None

    def _write_meta(self):
        ep = self.ep
        meta = {"task": ep["task"], "fps": ep["fps"], "image_size": list(self.size),
                "start": ep["start"], "end": ep["end"], "frames": ep["frames"],
                "dropped_ticks": ep["dropped"], "frames_without_state": ep["missing_state"],
                "result": ep["result"], "servo_order": SERVO_ORDER,
                "state": "measured servo angles (deg)", "action": "commanded servo angles (deg)",
                "cameras": {"external": "OV5647 CSI, fixed, oblique top view",
                            "wrist": "USB camera on the gripper (image rotated 180 deg)"}}
        json.dump(meta, open(os.path.join(ep["path"], "meta.json"), "w"), ensure_ascii=False, indent=1)

    def _loop(self):
        ep, period = self.ep, 1.0 / self.ep["fps"]
        log = open(os.path.join(ep["path"], "frames.jsonl"), "a")
        next_t = time.monotonic()
        try:
            while self.running:
                t = time.time()
                imgs = {}
                for cam in ("external", "wrist"):
                    f = _frame(self.sources[cam])
                    if f is not None and (f.shape[1], f.shape[0]) != self.size:
                        f = cv2.resize(f, self.size, interpolation=cv2.INTER_AREA)
                    imgs[cam] = f
                st = self._get_state()
                i = ep["frames"]
                for cam, f in imgs.items():
                    if f is not None:
                        cv2.imwrite(os.path.join(ep["path"], cam, f"{i:06d}.jpg"), f,
                                    [cv2.IMWRITE_JPEG_QUALITY, 90])
                if st is None or st.get("measured") is None or None in st.get("measured", [None]):
                    ep["missing_state"] += 1
                age = {cam: round(t - getattr(self.sources[cam], "last_frame", 0), 3) for cam in imgs}
                log.write(json.dumps({
                    "i": i, "t": round(t, 4),
                    "measured": st and st.get("measured"), "commanded": st and st.get("commanded"),
                    "commanded_age": st and st.get("commanded_age"),
                    "state_latency": st and round(st["t"] - t, 4),
                    "images": {cam: imgs[cam] is not None for cam in imgs}, "image_age": age,
                }) + "\n")
                ep["frames"] = i + 1
                if ep["frames"] % 15 == 0:
                    log.flush()
                    self._write_meta()
                next_t += period
                delay = next_t - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                else:                                   # fell behind: skip missed ticks, count them
                    missed = int(-delay / period)
                    ep["dropped"] += missed
                    next_t += missed * period
        finally:
            log.close()
