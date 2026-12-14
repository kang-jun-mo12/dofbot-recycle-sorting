#!/usr/bin/env python3
"""ACT data-collection server - runs on the LAPTOP (all recording is saved here; the Pi only keeps
serving its camera streams and the teleop API, nothing extra runs there).

One episode = press "수집 시작": the chosen scripted pick (pick_place_calib.py / bag_pick.py) runs while
this server records, at a fixed rate (15 fps by default):
  - external + wrist camera frames (from the Pi's MJPEG streams, resized to 640x480 JPEG)
  - measured servo angles (state) and commanded servo angles (action) from the teleop server
The recording is trimmed to [the arm starts moving .. the arm is back in the folded rest pose and still].
Then the page asks: save or discard. "중단" kills the script and brings the arm back to the rest pose
(the recording continues until it is there), then asks the same question.

Saved layout (LeRobot-friendly, same as the old Pi recorder):
  <data_dir>/<task_id>/episode_NNNNNN/
      meta.json  frames.jsonl  external/000000.jpg ...  wrist/000000.jpg ...

Usage (laptop):  python collect_server.py [--port 8095] [--data-dir C:/Users/<me>/dofbot_data/collect]
Page: http://localhost:8095/
"""
import argparse
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

import classes as K
EDGE_PAD = 0.05         # edge sweep: SAM box = FastSAM pieces + this share of their size on each side
EDGE_PICK = True         # 2026-12-10 16:50: cartons at the plate edge: SAM2.1 outline + trimmed box fit (worked 16:40/16:47)
EDGE_CLIP_MIN = 0.6      # an edge piece YOLO did not see must be a carton by CLIP at least this sure
# user 2026-12-12: "사이드에 있는 피크닉도 다른 외부 종이팩 잡는 것처럼 clip이랑 sam 규칙 이용해서" - most failures were
# cartons at the SIDES of the plate (20:40-20:43: (8.4, 20.0) measured 4.7 x 5.9 x 11.5 / 5.2 x 8.0 x 8.7 from the YOLO
# outline, empty grips), while the edge cartons (SAM2.1 outline + CLIP + trimmed box fit) were picked well ->
# 2026-12-12 (user: "어느 위치든 항상 같은 방식"): EVERY standing carton goes that way now (was: only 45 deg or more
# off the robot's forward line, SIDE_SAM_DEG)
EDGE_MAX_PX = 560        # edge group box limit (real edge cartons 380-450 px, table clutter 680-710; was 700)
CARTON_MAX = 15.0        # a measured carton side longer than this is not a carton we can take (17:20: white table)
CARTON_MIN_R = 9.0       # base nearer than this to the robot: not reachable (the pick script also needs r > 9)
import scene
import scene_yolo

# user 2026-12-10: "데이터 수집할거 아니라서 에피소드 저장 아예 안해도 되고 그냥 분리수거만" -> SORT-ONLY by default:
# no frame recording, no episode saving, no after-check photo (the next scene photo shows what is left).
# Start the server with --record to collect episodes again.
RECORD = False
RECOGNIZER = "yolo"      # "yolo" = 학습한 YOLO11-seg (yolo_server.py, 2026-11-30~) / "rules" = 예전 손 규칙 (scene.py)

HERE = os.path.dirname(os.path.abspath(__file__))
from pihost import PI
CAM = f"http://{PI}:8090"
STATE_URL = f"http://{PI}:8091/api/state"
API = f"http://{PI}:8091/api"
PY = sys.executable
REST = [175, 150, 0, 1, 89, 30]           # folded + turned left = the start / end pose of every pick
SERVO_ORDER = ["base", "shoulder", "elbow", "wrist_pitch", "wrist_roll", "gripper"]

# GENERIC class (classes.py: type + pose, user 2026-11-27) -> (label shown, grasp command, task noun, verified?)
# The grasp commands are the rules taught on OUR objects; the snack bag's front/back variant adds --back.
TASKS = {
    "bottle_standing": ("플라스틱병 세움", ["pick_place_calib.py", "--object", "yakult"], K.NOUN["bottle_standing"], True),
    "cup_standing":    ("플라스틱컵 세움", ["pick_place_calib.py", "--object", "yoplait"], K.NOUN["cup_standing"], True),
    "cup_lying":       ("플라스틱컵 누움", ["bag_pick.py", "--cup-lying"], K.NOUN["cup_lying"], True),
    "carton_lying":    ("종이팩 누움", ["bag_pick.py", "--picnic"], K.NOUN["carton_lying"], True),
    "snack_bag":       ("과자봉지", ["bag_pick.py"], K.NOUN["snack_bag"], True),
    "vinyl_bundle":    ("묶은 비닐", ["bag_pick.py", "--white"], K.NOUN["vinyl_bundle"], True),
    "paper_ball":      ("종이공", ["pick_place_calib.py", "--object", "paper"], K.NOUN["paper_ball"], True),
    "carton_standing": ("종이팩 세움", ["pick_place_calib.py", "--object", "picnic"], K.NOUN["carton_standing"], True),
    # taught by hand 2026-12-07 (bag_pick BOTTLE_LYING); before: an untaught top grasp (pick_place_calib --height 4
    # --grasp top --gap 7 --open 6 --inset 2) that held 1 time in 3
    "bottle_lying":    ("플라스틱병 누움", ["bag_pick.py", "--bottle-lying"], K.NOUN["bottle_lying"], True),
    # user 2026-12-10: upside-down cup -> body side grasp (pick_place_calib OBJECTS yoplait_upside)
    "cup_upside_down": ("플라스틱컵 뒤집힘", ["pick_place_calib.py", "--object", "yoplait_upside"],
                        K.NOUN.get("cup_upside_down", K.NOUN["cup_standing"]), True),
}
COLOURS = {"blue": "파랑", "green": "초록", "red": "빨강"}
CLASSES = K.CLASSES                                                    # YOLO class ids


def grasp_command(task_id, variant=None):
    cmd = list(TASKS[task_id][1])
    if task_id == "snack_bag" and variant == "back":
        cmd.append("--back")                     # back side up: grip the red/beige boundary at the glyph end
    return cmd


def http_json(url, body=None, timeout=1.0):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"},
                                 method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)



def _separate_object(q):
    """an object YOLO itself is sure of (>= CLIP_SKIP_CONF) and that is not a carton: never a piece of a carton
    (2026-12-12 23:29: a cup_upside_down / cup_lying next to a standing Picnic was swallowed by its SAM outline)"""
    return (q.get("src") == "yolo" and float(q.get("conf") or 0.0) >= scene_yolo.CLIP_SKIP_CONF
            and "carton" not in str(q.get("yolo_raw") or q.get("yolo_cls") or q.get("cls")))

class MjpegReader:
    """keeps the latest JPEG of a Pi MJPEG stream (one long-lived connection, reconnects on errors)"""

    def __init__(self, name, url):
        self.name, self.url = name, url
        self.jpeg, self.t, self.count, self.err = None, 0.0, 0, "connecting"
        self.changed = 0.0      # when the PICTURE last changed (a frozen camera keeps sending the same JPEG)
        threading.Thread(target=self._loop, daemon=True).start()

    @property
    def status(self):
        now = time.time()
        if now - self.t >= 1.0:
            return self.err
        if now - self.changed > 1.0:
            return f"frozen (same picture for {now - self.changed:.0f} s)"
        return "ok"

    def _loop(self):
        while True:
            try:
                with urllib.request.urlopen(self.url, timeout=5) as r:
                    buf = b""
                    while True:
                        chunk = r.read(16384)
                        if not chunk:
                            raise IOError("stream ended")
                        buf += chunk
                        while True:
                            a = buf.find(b"\xff\xd8")
                            b = buf.find(b"\xff\xd9", a + 2) if a >= 0 else -1
                            if a < 0 or b < 0:
                                if len(buf) > 4_000_000:
                                    buf = b""
                                break
                            jpg = buf[a:b + 2]
                            now = time.time()
                            if jpg != self.jpeg:
                                self.changed = now
                            self.jpeg, self.t = jpg, now
                            self.count += 1
                            buf = buf[b + 2:]
            except Exception as e:
                self.err = f"reconnecting ({e.__class__.__name__})"
                time.sleep(1.0)


class StatePoller:
    """polls the teleop server ~30 Hz; the recorder takes the latest sample"""

    def __init__(self):
        self.state, self.t, self.err = None, 0.0, "connecting"
        threading.Thread(target=self._loop, daemon=True).start()

    @property
    def status(self):
        """ok while a sample arrived in the last second (single Wi-Fi hiccups are normal)"""
        return "ok" if time.time() - self.t < 1.0 else self.err

    def _loop(self):
        while True:
            t0 = time.time()
            try:
                self.state, self.t = http_json(STATE_URL, timeout=0.5), time.time()
            except Exception as e:
                self.err = f"error ({e.__class__.__name__})"
                time.sleep(0.1)
            time.sleep(max(0.0, 1 / 30 - (time.time() - t0)))


class Recorder:
    """records into a temporary folder; finish() trims it and returns the summary"""

    def __init__(self, cams, poller, tmp_root, fps=15, size=(640, 480)):
        self.cams, self.poller, self.tmp_root, self.fps, self.size = cams, poller, tmp_root, fps, size
        self.running = False
        self.frames = []          # in-memory rows (written at the end; images written as they come)
        self.path = None

    def start(self):
        self.path = os.path.join(self.tmp_root, time.strftime("rec_%Y%m%d_%H%M%S"))
        for cam in self.cams:
            os.makedirs(os.path.join(self.path, cam), exist_ok=True)
        self.frames, self.dropped, self.running = [], 0, True
        self.q = queue.Queue(maxsize=600)
        threading.Thread(target=self._writer, daemon=True).start()
        threading.Thread(target=self._loop, daemon=True).start()

    def _writer(self):
        """decode / resize / save off the timing loop"""
        while True:
            item = self.q.get()
            if item is None:
                break
            i, imgs = item
            for cam, jpg in imgs.items():
                if jpg is None:
                    continue
                f = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                if f is None:
                    continue
                if (f.shape[1], f.shape[0]) != self.size:
                    f = cv2.resize(f, self.size, interpolation=cv2.INTER_AREA)
                cv2.imwrite(os.path.join(self.path, cam, f"{i:06d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.writer_done = True

    def _loop(self):
        self.writer_done = False
        period, next_t = 1.0 / self.fps, time.monotonic()
        while self.running:
            t = time.time()
            st = self.poller.state
            imgs = {cam: r.jpeg for cam, r in self.cams.items()}
            i = len(self.frames)
            self.frames.append({
                "i": i, "t": round(t, 4),
                "measured": st and st.get("measured"), "commanded": st and st.get("commanded"),
                "state_age": round(t - self.poller.t, 3),
                "image_age": {cam: round(t - r.t, 3) for cam, r in self.cams.items()},
                "image_stale": {cam: round(t - r.changed, 3) for cam, r in self.cams.items()},
            })
            try:
                self.q.put_nowait((i, imgs))
            except queue.Full:
                self.dropped += 1
            next_t += period
            d = next_t - time.monotonic()
            if d > 0:
                time.sleep(d)
            else:
                missed = int(-d / period)
                self.dropped += missed
                next_t += missed * period

    def stop(self):
        self.running = False
        time.sleep(1.0 / self.fps + 0.05)
        self.q.put(None)
        t0 = time.time()
        while not getattr(self, "writer_done", False) and time.time() - t0 < 30:
            time.sleep(0.05)

    @staticmethod
    def _moving_span(frames):
        """[first frame the arm moves .. last frame it moves] (+ small margins)"""
        ms = [f["measured"] for f in frames]
        ok = [m for m in ms if m and None not in m]
        if len(ok) < 3:
            return None
        first = next((m for m in ms if m and None not in m), None)
        last = next((m for m in reversed(ms) if m and None not in m), None)

        def differs(m, ref, tol):
            return m and None not in m and max(abs(a - b) for a, b in zip(m[:5], ref[:5])) > tol
        s = next((i for i, m in enumerate(ms) if differs(m, first, 1.0)), None)
        e = next((i for i in range(len(ms) - 1, -1, -1) if differs(ms[i], last, 0.6)), None)
        if s is None or e is None or e <= s:
            return None
        return max(0, s - 3), min(len(ms) - 1, e + 4)

    def finalize_tmp(self):
        """trim + renumber in the temp folder; returns a summary dict"""
        span = self._moving_span(self.frames)
        if span is None:
            return {"frames": 0, "seconds": 0, "moved": False, "dropped": self.dropped}
        s, e = span
        keep = self.frames[s:e + 1]
        for new, f in enumerate(keep):
            for cam in self.cams:
                src = os.path.join(self.path, cam, f"{f['i']:06d}.jpg")
                dst = os.path.join(self.path, cam, f"n{new:06d}.jpg")
                if os.path.exists(src):
                    os.replace(src, dst)
            f["i_raw"], f["i"] = f["i"], new
        for cam in self.cams:                            # drop untrimmed leftovers, then final names
            d = os.path.join(self.path, cam)
            for fn in os.listdir(d):
                if not fn.startswith("n"):
                    os.remove(os.path.join(d, fn))
            for fn in os.listdir(d):
                os.replace(os.path.join(d, fn), os.path.join(d, fn[1:]))
        missing = sum(1 for f in keep if not f["measured"] or None in f["measured"])
        with open(os.path.join(self.path, "frames.jsonl"), "w") as fh:
            for f in keep:
                fh.write(json.dumps(f) + "\n")
        self.kept = keep
        # 2026-11-27: 5 episodes were saved with the wrist picture frozen on one image (USB reset on the Pi)
        stale = {cam: max(f.get("image_stale", {}).get(cam, 0.0) for f in keep) for cam in self.cams}
        frozen = [cam for cam, v in stale.items() if v > 1.0]
        return {"frames": len(keep), "seconds": round(keep[-1]["t"] - keep[0]["t"], 1), "moved": True,
                "dropped": self.dropped, "missing_state": missing, "frozen": frozen,
                "max_stale": {k: round(v, 2) for k, v in stale.items()},
                "start_t": keep[0]["t"], "end_t": keep[-1]["t"]}


class Collector:
    def __init__(self, data_dir, fps):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        self.tmp = os.path.join(data_dir, "_tmp")
        shutil.rmtree(self.tmp, ignore_errors=True)
        os.makedirs(self.tmp, exist_ok=True)
        # user 2026-12-07: the wrist camera is NOT used any more (its USB link stalled for ~2 s again and again and
        # every such episode had to be thrown away) - only the external camera is read, checked and recorded
        self.cams = {"external": MjpegReader("external", f"{CAM}/external.mjpg")}
        self.poller = StatePoller()
        self.rec = Recorder(self.cams, self.poller, self.tmp, fps=fps)
        self.fps = fps
        self.phase = "idle"          # idle | running | aborting | finishing | decide
        self.proc = None
        self.log = []
        self.task = None
        self.summary = None
        self.lock = threading.Lock()

    # ---------- helpers ----------
    def _log(self, line):
        self.log.append(time.strftime("%H:%M:%S ") + line.rstrip())
        self.log = self.log[-200:]
        try:                                             # every line also on disk: the page shows only the last 14
            with open(os.path.join(self.data_dir, time.strftime("_log_%Y%m%d.txt")), "a", encoding="utf-8") as fh:
                fh.write(self.log[-1] + chr(10))
        except OSError:
            pass

    def _at_rest_and_still(self, hold=0.6, timeout=25):
        t_end, still_since, last = time.time() + timeout, None, None
        while time.time() < t_end:
            st = self.poller.state
            m = st and st.get("measured")
            if m and None not in m:
                rest = abs(m[1] - REST[1]) < 8 and abs(m[2] - REST[2]) < 8 and abs(m[3] - REST[3]) < 10
                moving = last is not None and max(abs(a - b) for a, b in zip(m, last)) > 0.4
                last = m
                if rest and not moving:
                    still_since = still_since or time.time()
                    if time.time() - still_since >= hold:
                        return True
                else:
                    still_since = None
            time.sleep(0.05)
        return False

    def counts(self):
        out = {}
        for tid in TASKS:
            d = os.path.join(self.data_dir, tid)
            out[tid] = len([n for n in os.listdir(d) if n.startswith("episode_")]) if os.path.isdir(d) else 0
        return out

    # ---------- actions ----------
    def start(self, task_id, colour, note, at=None, labels=None, mask=None, variant=None, box=None):
        with self.lock:
            if self.phase != "idle":
                return {"ok": False, "error": f"busy ({self.phase})"}
            if task_id not in TASKS or colour not in COLOURS:
                return {"ok": False, "error": "unknown task / colour"}
            if self.poller.status != "ok" or any(c.status != "ok" for c in self.cams.values()):
                return {"ok": False, "error": "Pi not ready: " + ", ".join(
                    [f"state {self.poller.status}"] + [f"{n} {c.status}" for n, c in self.cams.items()])}
            label, cmd, obj, verified = TASKS[task_id]
            self.task = {"id": task_id, "label": label, "colour": colour, "note": note,
                         "text": f"pick up the {obj} and place it on the {colour} paper",
                         "command": grasp_command(task_id, variant) + ["--target", colour] + ([] if at is None else
                                                                   ["--at", f"{at[0]:.2f}", f"{at[1]:.2f}"])
                                    + ([] if mask is None else ["--mask", mask])
                                    # small papers get hidden by the object set on them: tell the script where
                                    # the paper was last seen (used only when it cannot find the paper itself)
                                    + (["--paper-at"] + [f"{v:.2f}" for v in scene_yolo.PAPERS[colour]]
                                       if colour in scene_yolo.PAPERS else []),
                         "verified": verified, "auto": labels is not None, "variant": variant,
                         "started": time.strftime("%Y-%m-%d %H:%M:%S")}
            self.summary, self.result, self.labels = None, None, labels
            if labels is None:
                self.log = []
            if RECORD:
                self.rec.start()
            self.proc = subprocess.Popen([PY, "-u"] + self.task["command"], cwd=HERE,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                         encoding="utf-8", errors="replace",
                                         env=dict(os.environ, PYTHONIOENCODING="utf-8",
                                                  # speed 2026-12-10: the carton box the scene already measured
                                                  # (same photo pose, same outline) -> the script does not refit
                                                  # it (8-10 s per carton)
                                                  **({"DOFBOT_BOX": box} if box else {})),
                                         creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
            self.phase = "running"
            self._log("start: " + " ".join(self.task["command"]))
            threading.Thread(target=self._watch, args=(self.proc,), daemon=True).start()
            return {"ok": True}

    def _watch(self, proc):
        for line in proc.stdout:
            self._log(line)
            low = line.lower()
            if "set down on the paper" in low:
                self.result = "placed"
            if "not reachable" in low or "not picking" in low or "no reachable" in low:
                self.result = "unreachable"          # geometry, not luck: retrying is pointless
            if "could not lift" in low or "no object found" in low or "not found" in low and "bag" in low:
                self.result = self.result or "failed"
        proc.wait()
        if self.phase == "aborting":
            return                                       # abort() takes over
        self._log(f"script finished (exit {proc.returncode})")
        if proc.returncode != 0 and self.result is None:
            self.result = "failed"
        self.phase = "finishing"
        self._at_rest_and_still()
        self._finish()

    def abort(self):
        with self.lock:
            if self.phase != "running":
                return {"ok": False, "error": f"nothing to stop ({self.phase})"}
            self.phase = "aborting"
        self._log("ABORT: stopping the script, returning to the rest pose")
        try:
            self.proc.terminate()
            self.proc.wait(timeout=3)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        try:
            http_json(f"{API}/stop", {})
        except Exception:
            pass
        self.result = "aborted"
        threading.Thread(target=self._go_home, daemon=True).start()
        return {"ok": True}

    def _go_home(self):
        code = ("import pick_place_calib as M; M.TEMPO=0.5; M.rq('/stop'); "
                "c=M.get()['servos']; M.lift_clear(); M.go_rest()")
        r = subprocess.run([PY, "-c", code], cwd=HERE, capture_output=True, text=True, timeout=60)
        self._log("returned to the rest pose" if r.returncode == 0 else "go home failed: " + r.stderr[-300:])
        self._at_rest_and_still()
        self._finish()

    def _finish(self):
        if not RECORD:                                   # sorting only: nothing recorded, nothing to save
            self.summary = {"result": self.result or "unknown", "moved": True, "frames": 0, "seconds": 0}
            self.phase = "decide"
            return
        self.rec.stop()
        self.summary = self.rec.finalize_tmp()
        self.summary["result"] = self.result or "unknown"
        self._log(f"recorded {self.summary['frames']} frames ({self.summary['seconds']} s), "
                  f"dropped {self.summary['dropped']}")
        self.phase = "decide"

    def decide(self, save):
        with self.lock:
            if self.phase != "decide":
                return {"ok": False, "error": f"nothing to decide ({self.phase})"}
            if not RECORD:
                self.phase = "idle"
                return {"ok": True, "saved": False}
            path = self.rec.path
            if not save or not self.summary or not self.summary.get("moved"):
                shutil.rmtree(path, ignore_errors=True)
                self._log("discarded")
                self.phase = "idle"
                return {"ok": True, "saved": False}
            tdir = os.path.join(self.data_dir, self.task["id"])
            os.makedirs(tdir, exist_ok=True)
            n = 1 + max([int(x.split("_")[1]) for x in os.listdir(tdir) if x.startswith("episode_")] or [0])
            dst = os.path.join(tdir, f"episode_{n:06d}")
            meta = {"task": self.task["text"], "task_id": self.task["id"], "label": self.task["label"],
                    "target_paper": self.task["colour"], "note": self.task["note"],
                    "script": self.task["command"], "script_result": self.summary["result"],
                    "fps": self.fps, "image_size": [640, 480], "frames": self.summary["frames"],
                    "seconds": self.summary["seconds"], "dropped_ticks": self.summary["dropped"],
                    "frames_without_state": self.summary["missing_state"],
                    "recorded": self.task["started"], "trimmed": "first arm motion .. back at the rest pose",
                    "servo_order": SERVO_ORDER, "state": "measured servo angles (deg)",
                    "action": "commanded servo angles (deg)",
                    "cameras": {"external": "OV5647 CSI, fixed, oblique top view (Pi MJPEG stream, 640x480)"}}
            json.dump(meta, open(os.path.join(path, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            if self.labels:                              # auto mode: the scene at the start = YOLO-seg labels
                lb = self.labels
                cv2.imwrite(os.path.join(path, "scene_start.jpg"), lb["image"], [cv2.IMWRITE_JPEG_QUALITY, 92])
                yolo = all(o.get("yolo_cls") for o in lb["objects"])   # YOLO 인식이면 YOLO 11클래스 번호로 저장
                names = scene_yolo.YOLO_CLASSES if yolo else CLASSES
                with open(os.path.join(path, "scene_start.txt"), "w") as fh:
                    for o in lb["objects"]:
                        cid = names.index(o["yolo_cls"] if yolo else o["cls"])
                        fh.write(" ".join([str(cid)] + [f"{v:.5f}" for v in o["poly"]]) + chr(10))
                json.dump({"classes": names, "recognizer": "yolo" if yolo else "rules", "picked": lb["picked"],
                           "objects": [{k: o.get(k) for k in ("cls", "yolo_cls", "conf", "rule_cls", "variant", "why",
                                                              "xy", "r", "feat")}
                                       for o in lb["objects"]]},
                          open(os.path.join(path, "scene_start.json"), "w"), indent=1)
            shutil.move(path, dst)
            self._log(f"saved -> {dst}")
            self.phase = "idle"
            return {"ok": True, "saved": True, "episode": dst}

    # ---------- automatic collection ----------
    def auto_start(self):
        with self.lock:
            # 2026-12-12 23:03: "멈춤" then "시작" during the slow first photo started a SECOND loop next to the first;
            # it found the arm busy and stopped everything after one carton. A loop still alive is re-armed instead.
            th_ = getattr(self, "_auto_thread", None)
            if th_ is not None and th_.is_alive():
                if not getattr(self, "auto_on", False):
                    self.auto_on = True
                    self._log("auto: stop cancelled - carrying on")
                return {"ok": True}
            if self.phase != "idle" or getattr(self, "auto_on", False):
                return {"ok": False, "error": f"이미 돌고 있어요 ({self.phase})"}
            # one-button sorting (user 2026-12-10): the recognition server must be up, or the run dies at the 1st photo
            try:
                urllib.request.urlopen(scene_yolo.YOLO_URL + "/info", timeout=5).read()
            except Exception:
                return {"ok": False, "error": "인식 서버(YOLO, 8099)가 꺼져 있어요 - 먼저 켜 주세요"}
            self.auto_on, self.failed = True, []
            # the caches are NOT cleared here (17:46: the first photo re-measured 2 cartons, 19 s, that the
            # "판 인식만 해보기" photo just before had measured) - an entry only matches an unmoved outline (IoU >= 0.9)
            self.log = []
            self.tally = {"placed": {}, "failed": 0, "started": time.time(), "finished": None}
            self._auto_thread = threading.Thread(target=self._auto_loop, daemon=True)
            self._auto_thread.start()
        return {"ok": True}

    def auto_stop(self):
        self.auto_on = False
        self._log("auto: will stop after this episode")
        return {"ok": True}

    @staticmethod
    def _small(m):
        """outline at 1/8 size, for "is this the same object as in the last photo" """
        return cv2.resize(m.astype(np.uint8), (m.shape[1] // 8, m.shape[0] // 8), interpolation=cv2.INTER_NEAREST) > 0

    def _cached(self, kind, m, thr=0.9):
        """speed 2026-12-10 (user: "비효율적인 거 빼서 시간 단축"): an object that has not moved since the last photo
        (outline overlap >= thr) keeps what was worked out for it then - the SAM outline, CLIP, the box fit"""
        if not hasattr(self, "cache"):
            self.cache = {"edge": [], "carton": []}
        k = self._small(m)
        del self.cache[kind][:-60]                               # the newest 60 are plenty for one plate
        for k2, val in self.cache[kind]:
            inter = (k & k2).sum()
            if inter and inter / float((k | k2).sum()) >= thr:
                return k, val
        return k, None

    def _sam_outline(self, o, objs, img, box=None):
        """SAM2.1 (yolo_server /sam_box) outline of a carton whose YOLO outline leaks into the white table. The
        prompt box covers the detection plus anything touching it (16:04: the carton's lower corner was found as a
        separate "vinyl_bundle"); a colour paper caught next to it is cut away. None when it fails."""
        try:
            u = o["mask"].astype(bool).copy()
            # user 2026-12-12 23:3x: "겹친 거 따로 처리하게 해서 따로 보게 해야 ... 저런 식으로 생긴 게 없잖아" - a
            # standing Picnic and the white cup touching it became ONE SAM outline (4.8 x 11.4 "lying", the cup then
            # dropped as "part of" it). A touching detection is only taken in when it may be a piece of this carton;
            # one YOLO is sure is a separate non-carton object stays out, and its outline is cut from SAM's answer.
            others = []
            for q in objs:
                if q is o or not (cv2.dilate(q["mask"].astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)[u].any():
                    continue
                if _separate_object(q):
                    others.append(q["mask"].astype(bool))
                else:
                    u |= q["mask"].astype(bool)
            x, y, w, h = cv2.boundingRect(u.astype(np.uint8))
            if box is not None:
                x, y, w, h = box[0] + 20, box[1] + 20, box[2] - box[0] - 40, box[3] - box[1] - 40
            here = os.path.dirname(os.path.abspath(__file__))
            pin, pout = os.path.join(here, "cam_ref", "_sam_in.jpg"), os.path.join(here, "cam_ref", "_sam_out.png")
            cv2.imwrite(pin, img)
            req = urllib.request.Request(scene_yolo.YOLO_URL + "/sam_box", data=json.dumps(
                {"image": pin, "box": [x - 20, y - 20, x + w + 20, y + h + 20], "out": pout}).encode(),
                headers={"Content-Type": "application/json"})
            r = json.loads(urllib.request.urlopen(req, timeout=120).read())
            if "error" in r:
                raise RuntimeError(r["error"])
            m = cv2.imread(pout, 0) > 0
            for om in others:                                     # a separate object next to it is not the carton
                m &= ~(cv2.dilate(om.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            for lo, hi in scene.PAPER_HSV.values():               # colour paper caught in the mask: cut it away
                pm = cv2.morphologyEx(cv2.inRange(hsv, lo, hi), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
                n, lab, st, _ = cv2.connectedComponentsWithStats(pm)
                for k in range(1, n):
                    comp = lab == k
                    if st[k, 4] > 4000 and (comp & m).any() and (comp & ~u).sum() > 0.5 * st[k, 4]:
                        m &= ~(cv2.dilate(comp.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0)
            n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
            if n < 2:
                return None
            m = lab == 1 + int(np.argmax(st[1:, 4]))
            return m if m.sum() > 0.3 * o["mask"].sum() else None
        except Exception as e:                                     # noqa: BLE001
            self._log(f"   SAM outline failed: {e.__class__.__name__}: {e}")
            return None

    def _edge_sweep(self, objs, cal, img):
        """user 2026-12-10 16:50: objects at the plate edge that YOLO and CLIP both miss (YOLO found nothing; the
        FastSAM pieces were dropped before CLIP: < 25 % on the plate / too small / base outside the half disc).
        Seed = a bright, non-paper blob INSIDE the plate that touches the plate edge and is not a known object ->
        box over it and the FastSAM pieces touching it -> SAM2.1 outline -> CLIP kind -> carton: measured later in
        _measure_cartons (spill-tolerant fit, base must be on the plate)."""
        det = scene_yolo.LAST.get("det") or {}
        if "token" not in det:
            return
        # 2026-12-10 18:1x: the seed / group search runs at 1/4 size (Q) - at full size it took 1.3-1.8 s on every
        # photo even when nothing new was there (dozens of 2592 x 1944 masks); pixel limits below are full-size / Q
        H, W = img.shape[:2]
        Q = 4
        h, w = H // Q, W // Q

        def q_(m):
            return cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

        def full(m):
            return cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        plate, _p, _pb = scene.work_region(hsv, cal)
        plate = q_(plate > 0) > 0
        occ = np.zeros((h, w), np.uint8)
        for o in objs:
            occ |= q_(o["mask"])
        occ = cv2.dilate(occ, np.ones((11, 11), np.uint8)) > 0
        hsv_q = cv2.resize(hsv, (w, h), interpolation=cv2.INTER_NEAREST)
        paper = np.zeros((h, w), np.uint8)
        for lo, hi in scene.PAPER_HSV.values():
            paper |= cv2.inRange(hsv_q, lo, hi)
        paper = cv2.dilate(paper, np.ones((5, 5), np.uint8)) > 0
        # 16:55: a carton lying ON the plate at its edge can show up entirely OUTSIDE the plate in the oblique
        # photo (4 cm thick, camera on the other side), and bright plate glare made false "in-plate" seeds ->
        # seeds = FastSAM pieces mostly off the dark plate, not part of a known object, whose BASE point (outline
        # dropped to the plate, nearest the camera nadir - as in scene_yolo) lies in the task half disc
        props, polys = [], []
        for poly in det.get("proposals", []):
            pa = np.asarray(poly, np.int32).reshape(-1, 2)
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [(pa / Q).round().astype(np.int32)], 1)
            if 1500 / Q ** 2 < m.sum() < 120000 / Q ** 2:
                props.append(m > 0)
                polys.append(pa)
        cam = np.asarray(cal["cam"][:2], float)
        seeds = []
        for m, pa in zip(props, polys):
            n_ = m.sum()
            if (m & occ).sum() > 0.3 * n_ or (m & paper).sum() > 0.5 * n_ or np.mean(plate[m]) >= 0.25:
                continue
            # base point from the FULL-size outline, as before (the 1/4 outline moved it ~1 cm -> the 16:34 edge
            # carton's box fit started elsewhere and came out 15.7 long instead of 12.7); only for the few seeds
            x0, y0, bw0, bh0 = cv2.boundingRect(pa)
            mf = np.zeros((bh0 + 2, bw0 + 2), np.uint8)
            cv2.fillPoly(mf, [pa - [x0 - 1, y0 - 1]], 1)
            cnt = max(cv2.findContours(mf, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
            G = cal["p2r"]((cnt.reshape(-1, 2) + [x0 - 1, y0 - 1])[::4].astype(float), 0.0)
            near = G[np.argmin(np.hypot(*(G - cam).T))]
            # 18:06: the white table left of the plate (r 7.8, next to the robot) was sent to SAM + CLIP + measuring
            # (8 s) and only then dropped as "too close to the robot" -> the same limit here, before SAM (real edge
            # cartons so far: r 11-19)
            if CARTON_MIN_R < float(np.hypot(*near)) < 31.0 and scene_yolo.in_half_disc(near, 1.0):
                seeds.append((m, near))
        groups = []                                                # [union mask, base point nearest the robot]
        for m, near in seeds:
            u = m.copy()
            for _ in range(2):                                     # pieces touching it (the rest of the object)
                ring = cv2.dilate(u.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                for q in props:
                    if (q & ring).any() and not (q & occ).sum() > 0.3 * q.sum() and q.sum() < 60000 / Q ** 2:
                        u |= q
            groups.append([u, near])
        # 17:00: one lying edge carton came out as TWO seeds (its two ends) -> two short outlines and a phantom
        # "small carton". Groups closer than ~2 cm in the photo are one object
        merged = True
        while merged:
            merged = False
            for i in range(len(groups)):
                gi = cv2.dilate(groups[i][0].astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
                for j in range(i + 1, len(groups)):
                    # touching in the photo, or base points closer than one carton (17:02: the two ends of one
                    # lying carton were 6.3 cm apart and did not touch)
                    if (gi & groups[j][0]).any() or np.hypot(*(np.asarray(groups[i][1]) - groups[j][1])) < 8.0:
                        groups[i][0] |= groups[j][0]
                        if np.hypot(*groups[j][1]) < np.hypot(*groups[i][1]):
                            groups[i][1] = groups[j][1]
                        del groups[j]
                        merged = True
                        break
                if merged:
                    break
        for u, near in groups:
            g = near
            x, y, bw, bh = (v * Q for v in cv2.boundingRect(u.astype(np.uint8)))
            if bw > EDGE_MAX_PX or bh > EDGE_MAX_PX:
                continue                                           # merged into the table clutter
            u = full(u)
            px_ = int(EDGE_PAD * max(bw, bh)) + 20
            box = [x - px_, y - px_, x + bw + px_, y + bh + px_]
            key, hit = self._cached("edge", u, thr=0.8)
            at = self.cache.setdefault("edge_at", [])
            if hit is None:
                # 17:59-18:00: the same thing beside the plate (4.9, -16.5) came out with a slightly different outline
                # (IoU < 0.8) and went through SAM + CLIP + measuring again (5-7 s) -> same base point (< 2 cm) and a
                # similar size: same piece, same verdict
                for p0, a0, v0 in at:
                    if np.hypot(*(np.asarray(near) - p0)) < 2.0 and 0.6 < bw * bh / a0 < 1.6:   # 18:18: 1.1 cm apart
                        hit = v0
                        break
            if hit is not None:
                if isinstance(hit, str):
                    continue                                       # same piece as last photo: left then, left now
                o = dict(hit)
                o["mask"] = hit["mask"].copy()
                self._log(f"   edge object at ({near[0]:.1f}, {near[1]:.1f}): same as in the last photo -> carton")
                objs.append(o)
                occ |= cv2.dilate(q_(o["mask"]), np.ones((11, 11), np.uint8)) > 0
                continue
            self.cache["edge"].append((key, "left"))              # replaced below when it is a carton
            slot = [np.asarray(near, float).copy(), float(bw * bh), "left"]
            at.append(slot)
            del at[:-60]
            self._log(f"   edge piece at ({near[0]:.1f}, {near[1]:.1f}): SAM box {box}")
            comp = u
            seed = {"mask": comp, "r": float(np.hypot(*g))}
            m2 = self._sam_outline(seed, [], img, box=box)
            if m2 is None:
                continue
            cnt = max(cv2.findContours(m2.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
            try:
                c = scene_yolo.classify(det["token"], [cv2.approxPolyDP(cnt, 1.5, True).reshape(-1, 2).tolist()])[0]
            except Exception as e:                                 # noqa: BLE001
                self._log(f"   edge object at ({g[0]:.1f}, {g[1]:.1f}): CLIP failed ({e})")
                continue
            top = sorted(c["kind_p"].items(), key=lambda t: -t[1])
            why = (f"edge-SAM | CLIP " + " ".join(f"{a} {b:.2f}" for a, b in top[:2]) + f" none {c['none_p']:.2f}")
            # 17:20: the bare white table left of the plate (the cartons lying there had been taken away) came out
            # as a FastSAM piece, CLIP "carton 0.50", measured 4.0 x 11.3 x 20.6 standing at r 7.6. Real edge cartons
            # today: CLIP carton 0.79-0.91 -> an edge piece (no YOLO behind it) needs CLIP carton >= EDGE_CLIP_MIN
            if c["none_p"] > scene_yolo.NONE_DROP or top[0][0] != "carton" or top[0][1] < EDGE_CLIP_MIN:
                self._log(f"   edge object at ({g[0]:.1f}, {g[1]:.1f}) ({why}) - only cartons are picked at the edge "
                          f"for now -> left")
                continue
            ys, xs = np.nonzero(m2)
            cpx = np.array([xs.mean(), ys.mean()])
            o = {"mask": m2, "px": cpx, "xy0": g, "r": float(np.hypot(*g)), "cls": "carton_lying", "variant": None,
                 "colour": scene_yolo.KIND_COLOUR["carton"], "yolo_cls": None, "yolo_raw": None, "conf": 0.0,
                 "rule_cls": None, "src": "edge-sam", "edge_sam": True, "kind": "carton", "clip": c, "how": "clip",
                 "why": why}
            try:
                o["feat"] = scene.features(img, o, cal)
            except Exception:                                      # noqa: BLE001
                pass
            self._log(f"   edge object at ({g[0]:.1f}, {g[1]:.1f}): YOLO missed it, SAM2.1 outline, {why} -> carton")
            self.cache["edge"][-1] = (key, dict(o, mask=o["mask"].copy()))
            slot[2] = self.cache["edge"][-1][1]
            objs.append(o)
            occ |= cv2.dilate(q_(m2), np.ones((11, 11), np.uint8)) > 0

    def _measure_one(self, o, objs, cal, img, r2p, box_measure):
        """one carton: box fit (+ SAM / hull when the outline is bad), pose, base on the plate"""
        edge = bool(o.get("edge_sam"))
        mask0 = o["mask"].copy()                           # YOLO's own outline (for the second opinion below)
        try:
            pass
            if edge:
                # 16:30-16:47: an edge carton's outline spills into the white table -> spill-tolerant fit, the
                # outline cut to the box (the pick script gets the cut outline). Standing and lying edge
                # cartons were measured right this way and picked first try.
                f, cut = box_measure.fit_box_trim(o["mask"], r2p, o["xy0"])
                o["mask"] = cut
            else:
                f = box_measure.fit_box(o["mask"], r2p, o["xy0"])
                bear = abs(float(np.degrees(np.arctan2(o["xy0"][1], o["xy0"][0]))))
                if img is not None:
                    # user 2026-12-12: every carton -> the edge rule (SAM2.1 outline, CLIP on it, trimmed box fit)
                    m2 = self._sam_outline(o, objs, img)
                    f2 = c = None
                    if m2 is not None:
                        try:
                            cnt = max(cv2.findContours(m2.astype(np.uint8), cv2.RETR_EXTERNAL,
                                                       cv2.CHAIN_APPROX_NONE)[0], key=len)
                            tok = (scene_yolo.LAST.get("det") or {}).get("token")
                            if tok:
                                c = scene_yolo.classify(tok, [cv2.approxPolyDP(cnt, 1.5, True).reshape(-1, 2).tolist()])[0]
                        except Exception as e:                 # noqa: BLE001
                            self._log(f"   carton at r {o['r']:.1f}: CLIP failed ({e.__class__.__name__}: {e})")
                        top = sorted(c["kind_p"].items(), key=lambda t: -t[1]) if c else []
                        cw = (f"CLIP " + " ".join(f"{a} {b:.2f}" for a, b in top[:2]) + f" none {c['none_p']:.2f}") \
                            if c else "CLIP -"
                        # the KIND is YOLO's (sure: >= 0.9 carton); CLIP on the SAM outline only vetoes "not an
                        # object" - 20:49 the side Picnic's SAM outline was "bottle 0.53 / carton 0.44" by CLIP
                        if c and c["none_p"] > scene_yolo.NONE_DROP:
                            self._log(f"   carton at r {o['r']:.1f} ({bear:.0f} deg): SAM2.1 outline is not an "
                                      f"object by CLIP ({cw}) -> YOLO outline kept")
                        else:
                            f2, cut = box_measure.fit_box_trim(m2, r2p, o["xy0"])
                            self._log(f"   carton at r {o['r']:.1f} ({bear:.0f} deg): YOLO outline "
                                      f"{box_measure.describe(f)} | SAM2.1 outline {box_measure.describe(f2)} | {cw}")
                    # 23:29: SAM's outline (cup swallowed) fitted a box 0.86, YOLO's own 0.97 - and SAM's was taken
                    # because it passed 0.85. SAM replaces YOLO only when it fits a box about as well or better.
                    if f2 is not None and f2["iou"] >= f["iou"] - 0.03 and (f2["iou"] >= 0.85 or f2["iou"] > f["iou"]):
                        f, o["mask"] = f2, cut
                        edge = True
                        o["why"] = o.get("why", "") + " | SAM2.1 + CLIP"
                    if f["iou"] >= 0.85:
                        edge = True                             # base-on-the-plate check below
        except Exception as e:                                 # noqa: BLE001  measuring is an extra
            self._log(f"   carton at r {o['r']:.1f}: size not measured ({e.__class__.__name__}: {e})")
            return
        raw_iou = f["iou"]                                 # how box-like the outline itself is
        if f["iou"] < 0.85:
            # 15:44: YOLO left the opened top of the blue milk carton out of its outline (IoU 0.67) -> measure
            # the outline's convex hull (a box's silhouette is convex) and keep it if it fits better
            m2 = box_measure.hull_mask(o["mask"])
            f2 = box_measure.fit_box(m2, r2p, o["xy0"])
            self._log(f"   carton at r {o['r']:.1f}: outline hull ({m2.sum() / o['mask'].sum():.2f}x) -> "
                      f"{box_measure.describe(f2)} (raw outline IoU {f['iou']:.2f})")
            if f2["iou"] > f["iou"]:
                f = f2
                o["mask"] = m2                             # the pick script gets this outline too
        o["box"] = f
        if f["iou"] < 0.85:
            # today every carton under 0.85 was lying half OFF the plate edge (on the table) or had a hand in its
            # outline (0.75-0.84); real ones on the plate measured 0.89-0.99 -> leave it, do not guess
            self._log(f"   carton at r {o['r']:.1f}: {box_measure.describe(f)} - outline does not fit a box "
                      f"(off the plate edge / mixed with something?) -> skipped")
            o["skip_why"] = f"carton outline does not fit a box (IoU {f['iou']:.2f}) - off the plate edge?"
            o["cls"] = "carton_unmeasured"
            return
        # user 2026-12-10 18:4x "규격 맞춤": a carton measured close to a KNOWN size (box_measure.KNOWN_BOXES, e.g. the
        # Picnic) is fitted again with that size fixed - only its place and turn are measured. Kept only if the
        # fixed box still matches the outline about as well (otherwise it is some other carton: measured size stays)
        # 2026-12-12 21:44: a standing Picnic at the plate's left edge (r 23, 67 deg, camera 35 cm off to the side) was
        # measured 5.3 x 7.4 x 8.8 (IoU 0.92) - seen that obliquely a short fat box and the tall thin Picnic make
        # nearly the same outline - so it was not "close to" the Picnic and the fingertips went 4.7 cm past its axis
        # (r 28) into nothing. Now EVERY carton is also fitted with each known size; the outline decides (same
        # IoU rule as before), not how close the free measurement came.
        close_ = box_measure.known_match(f)
        kn = close_ or next(iter(box_measure.KNOWN_BOXES), None)
        if kn:
            try:
                fk = box_measure.fit_known(o["mask"], r2p, f["c"], box_measure.KNOWN_BOXES[kn])
            except Exception as e:                             # noqa: BLE001
                fk = None
                self._log(f"   carton at r {o['r']:.1f}: {kn} size fit failed ({e.__class__.__name__}: {e})")
            # user 2026-12-12 23:2x: "방금 피크닉이었어" - right in front of the base (bottom edge of the fisheye frame)
            # a standing Picnic was measured 3.6 x 5.6 x 10.7 (IoU 0.97); its real size fitted 0.89 < 0.97 - 0.06, so
            # the wrong 5.6 front made the wrist turn 90 deg. A measurement already within KNOWN_TOL of a known box
            # IS that box whenever its real size still fits the outline decently (>= 0.85); others as before.
            if fk is not None and (fk["iou"] >= f["iou"] - 0.06 or (close_ and fk["iou"] >= 0.85)):
                self._log(f"   carton at r {o['r']:.1f}: measured {box_measure.describe(f)} ~ {kn} -> its real size: "
                          f"{box_measure.describe(fk)}, centre ({f['c'][0]:.1f}, {f['c'][1]:.1f}) -> "
                          f"({fk['c'][0]:.1f}, {fk['c'][1]:.1f})")
                f = fk
                f["known"] = kn
                o["box"] = f
            elif fk is not None:
                self._log(f"   carton at r {o['r']:.1f}: {kn} size fits worse (IoU {fk['iou']:.2f} vs {f['iou']:.2f}) "
                          f"- keeping the measured size")
        # user 2026-12-12: "모든 걸 무조건 yolo로 판단하는 게 아니고" + "항상 다 판단하기엔 오래 걸리고 기준이 애매" ->
        # YOLO is asked again ONLY when the measured shape contradicts it: its outline is not box-like by itself
        # (needed the convex hull) AND the known carton size does not explain it either. Then CLIP on YOLO's own
        # outline decides the kind (21:44-21:47: a vinyl bundle was "carton_lying", outline IoU 0.75, Picnic size
        # 0.64, CLIP vinyl / snack bag twice). A box-like outline or a known-size match keeps YOLO's word.
        if raw_iou < 0.85 and not f.get("known") and self._second_opinion(o, mask0, cal, raw_iou):
            return
        if max(f["a"], f["b"], f["h"]) > CARTON_MAX or float(np.hypot(*f["c"])) < CARTON_MIN_R:
            self._log(f"   carton at r {o['r']:.1f}: {box_measure.describe(f)}, base ({f['c'][0]:.1f}, "
                      f"{f['c'][1]:.1f}) - too big for a carton (> {CARTON_MAX:.0f} cm) or too close to the "
                      f"robot (< {CARTON_MIN_R:.0f} cm) -> skipped")
            o["skip_why"] = "not a carton we can take (size / place)"
            o["cls"] = "carton_off_plate"
            return
        if edge and not scene_yolo.in_half_disc(f["c"]):
            self._log(f"   carton at r {o['r']:.1f}: {box_measure.describe(f)} - its base ({f['c'][0]:.1f}, "
                      f"{f['c'][1]:.1f}) is off the plate -> skipped")
            o["skip_why"] = "carton base is off the plate"
            o["cls"] = "carton_off_plate"
            return
        if edge and not EDGE_PICK:
            # 16:12: the SAM outline still leaks into the white table on some photos (6.0 x 14.5 x 8.3 measured)
            # -> measured and logged only, not picked, until the edge outline is reliable
            self._log(f"   carton at r {o['r']:.1f}: at the plate edge, measured {box_measure.describe(f)} "
                      f"base ({f['c'][0]:.1f}, {f['c'][1]:.1f}) - edge picking is off for now -> skipped")
            o["skip_why"] = "carton at the plate edge (outline not reliable yet)"
            o["cls"] = "carton_off_plate"
            return
        new = "carton_standing" if f["standing"] else "carton_lying"
        self._log(f"   carton at r {o['r']:.1f}: measured {box_measure.describe(f)} -> {new}"
                  + (f" (was {o['cls']})" if new != o["cls"] else ""))
        o["cls"] = new
        o["xy0"] = np.asarray(f["c"], float)
        o["r"] = float(np.hypot(*f["c"]))
        o["why"] = o.get("why", "") + f" | box {box_measure.describe(f)}"

    def _second_opinion(self, o, mask0, cal, raw_iou):
        """CLIP on YOLO's outline for a "carton" whose shape is not a box. True (o re-labelled, outline restored)
        when CLIP's top kind is not carton; False keeps it a carton."""
        try:
            tok = (scene_yolo.LAST.get("det") or {}).get("token")
            cnt = max(cv2.findContours(mask0.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
            c = scene_yolo.classify(tok, [cv2.approxPolyDP(cnt, 1.5, True).reshape(-1, 2).tolist()])[0]
        except Exception as e:                                 # noqa: BLE001
            self._log(f"   carton at r {o['r']:.1f}: second opinion failed ({e.__class__.__name__}: {e}) - kept")
            return False
        top = sorted(c["kind_p"].items(), key=lambda t: -t[1])
        cw = " ".join(f"{a} {b:.2f}" for a, b in top[:2]) + f" none {c['none_p']:.2f}"
        kind = top[0][0]
        if kind == "carton" or kind not in scene_yolo.KIND_COLOUR:
            self._log(f"   carton at r {o['r']:.1f}: outline not box-like (IoU {raw_iou:.2f}), CLIP {cw} -> stays a carton")
            return False
        pose = scene_yolo.guess_pose(kind, o["feat"], cal) if kind in scene_yolo.POSED else None
        task, ycls = scene_yolo.to_class(kind, pose, "front" if kind == "snack_bag" else None)
        self._log(f"   carton at r {o['r']:.1f}: outline not box-like (IoU {raw_iou:.2f}) and not the Picnic size -> "
                  f"asked CLIP: {cw} -> {ycls} (was {o['cls']})")
        o.update(cls=task, yolo_cls=ycls, colour=scene_yolo.KIND_COLOUR[kind], kind=kind,
                 variant="front" if kind == "snack_bag" else None, mask=mask0, box=None, reclass=True)
        o["why"] = o.get("why", "") + f" | not box-like -> CLIP {cw} -> {ycls}"
        return True

    def _measure_cartons(self, objs, cal, img=None):
        """user 2026-12-10 (task 2 = generalisation): a carton's STANDING / LYING pose and its footprint centre come
        from its MEASURED box (box_measure) instead of the YOLO class: 15:16-15:19 an opened blue milk carton
        standing (measured 5.0 x 5.0 x 11.5) was called "lying" (YOLO snack_bag / CLIP carton) and a milk carton
        lying half off the plate edge "standing" (picked twice at the wrong place). The centre of a tall carton's
        outline projected onto the plate lies 3-5 cm too far from the camera -> the measured base centre."""
        import box_measure
        r2p = None
        for o in objs:
            if not str(o["cls"]).startswith("carton"):
                continue
            key, hit = self._cached("carton", o["mask"])
            if hit is not None:
                o.pop("skip_why", None)
                o.update({k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in hit.items()})
                self._log(f"   carton at r {o['r']:.1f}: same as in the last photo -> {o['cls']}"
                          + (f" ({o['skip_why']})" if o.get("skip_why") else ""))
                continue
            r2p = r2p or box_measure.make_r2p(cal["K"], cal["D"], cal["rvec"], cal["tvec"])
            self._measure_one(o, objs, cal, img, r2p, box_measure)
            if o.get("box") is None and not o.get("skip_why") and not o.get("reclass"):
                continue                                   # measuring failed: try again on the next photo
            self.cache["carton"].append((key, {k: (o[k].copy() if isinstance(o[k], np.ndarray) else o[k])
                                               for k in ("cls", "xy0", "r", "why", "box", "mask", "skip_why",
                                                         "yolo_cls", "colour", "kind", "variant", "reclass")
                                               if k in o}))
        # 15:56: the opened foil top of the blue milk carton was ALSO detected on its own (YOLO paper_ball -> CLIP
        # "bottle_lying") inside the carton's outline hull -> an object mostly inside a measured carton is that carton
        cartons = [o for o in objs if o.get("box") is not None and str(o["cls"]) in ("carton_standing", "carton_lying")]
        drop = []
        for q in objs:
            if any(q is c for c in cartons) or _separate_object(q):   # 23:29: a sure cup next to a carton is a cup
                continue
            for c in cartons:
                inside = float((q["mask"] & c["mask"]).sum()) / max(1, int(q["mask"].sum()))
                if inside > 0.5:
                    self._log(f"   {q['cls']} at r {q['r']:.1f} is {inside:.0%} inside the carton at r {c['r']:.1f} "
                              f"- part of it, dropped")
                    drop.append(q)
                    break
        objs[:] = [q for q in objs if not any(q is d for d in drop)]

    _scene_lock = threading.Lock()

    def _scene(self):
        """photo (arm folded aside) -> calibration -> all objects, nearest first. One at a time (17:40: the
        "판 인식만 해보기" button, clicked again and again with no feedback, ran ~10 scenes at once -> 170 s each)"""
        with self._scene_lock:
            return self._scene_body()

    def _scene_body(self):
        t0 = time.time()
        img = cv2.imdecode(np.frombuffer(urllib.request.urlopen(f"{CAM}/external_full.jpg", timeout=10).read(),
                                         np.uint8), cv2.IMREAD_COLOR)
        t1 = time.time()
        cal, objs = scene_yolo.analyse(img) if RECOGNIZER == "yolo" else scene.analyse(img)
        t2 = time.time()
        if cal is None:
            return img, None, []
        if EDGE_PICK:
            try:
                self._edge_sweep(objs, cal, img)
            except Exception as e:                                 # noqa: BLE001  an extra, never fatal
                self._log(f"   edge sweep failed: {e.__class__.__name__}: {e}")
        t3 = time.time()
        self._measure_cartons(objs, cal, img)
        t4 = time.time()
        self._log(f"   timing: photo {t1 - t0:.1f} s, YOLO+CLIP {t2 - t1:.1f} s, edge sweep {t3 - t2:.1f} s, "
                  f"carton measuring {t4 - t3:.1f} s")
        objs.sort(key=lambda o: o["r"])
        H, W = img.shape[:2]
        vis = img.copy()
        for k, o in enumerate(objs):
            cnt = max(cv2.findContours(o["mask"].astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)[0], key=len)
            ap = cv2.approxPolyDP(cnt, 2.0, True).reshape(-1, 2).astype(float)
            o["poly"] = list((ap / [W, H]).ravel())
            o["xy"] = [round(float(v), 2) for v in o["xy0"]]
            cv2.drawContours(vis, [cnt], -1, (0, 255, 255) if k else (255, 0, 255), 8)
            x, y = o["px"].astype(int)
            cv2.putText(vis, f"{k + 1}:{o.get('yolo_cls') or o['cls']}", (x - 120, y - 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 255), 5)
        self.scene_jpg = cv2.imencode(".jpg", cv2.resize(vis, (1296, 972)), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        self.scene_list = [{"cls": o.get("yolo_cls") or o["cls"],
                            "label": (TASKS[o["cls"]][0] if o["cls"] in TASKS else o["cls"] + " - 규칙 없음")
                            + (f" ({o['variant']})" if o.get("variant") else ""),
                            "r": round(o["r"], 1), "colour": o["colour"]} for o in objs]
        return img, cal, objs

    # object heights (cm) by task, for the "is it in the way of the gripper at the paper" test
    HEIGHT = {"carton_standing": 11.9, "bottle_standing": 7.5, "cup_standing": 5.5, "cup_lying": 4.2,
              "carton_lying": 3.8, "bottle_lying": 3.5, "paper_ball": 4.0, "vinyl_bundle": 3.7, "snack_bag": 4.0}

    def _blockers(self, o, objs, cal):
        """objects standing where the gripper body will be when `o` is set down on its paper (user 2026-12-07:
        "a Picnic standing in front of the paper is always hit"). The papers are far (r 22-28): the gripper can
        only be tilted ~45-50 deg there, so at the release its body runs from ~4 cm above the plate at the drop
        point up toward the robot, rising ~1 cm per cm. An object within 12 cm in front of the paper (5 cm to
        either side of the line to the robot) that is taller than the gripper body at that spot is in the way."""
        pc = scene_yolo.PAPERS.get(o["colour"])
        if pc is None:
            return []
        pc = np.asarray(pc, float)
        u = pc / np.linalg.norm(pc)
        nrm = np.array([-u[1], u[0]])
        out = []
        for q in objs:
            if q is o:
                continue
            cnt = max(cv2.findContours(q["mask"].astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)[0], key=len)
            G = cal["p2r"](cnt.reshape(-1, 2)[::4].astype(float), 0.0)
            d = (pc - G) @ u                                 # cm in front of the paper centre (toward the robot)
            lat = np.abs((G - pc) @ nrm)
            h = self.HEIGHT.get(q["cls"], 4.0)
            if ((d > -2.0) & (d < 12.0) & (lat < 5.0) & (h > 3.5 + np.clip(d, 0.0, None))).any():
                out.append(q)
        return out

    def _choose(self, todo, objs, cal):
        """the nearest object first - unless something stands in the way at its paper: then that one first.
        TALL standing objects (>= 9 cm: the standing Picnic) go before the others (user 2026-12-07: "순서 이상하게
        해서 막 치던데" - a paper ball carried across the plate knocked the standing Picnic over)"""
        # user 2026-12-14: "물건 옮기는거 높이순으로 진행하게 해줘 ... 높은것부터 옮기게" - the TALLEST object first
        # (measured carton height when known, else the class height), the nearer one on equal height. A low object
        # is then never carried past a taller one that is still standing.
        def hgt(q):
            b_ = q.get("box")
            if isinstance(b_, dict) and b_.get("h") and q["cls"] in ("carton_standing", "carton_lying"):
                return float(b_["h"])
            return self.HEIGHT.get(q["cls"], 0.0)
        # 16:55: a skipped object (carton whose base is off the plate, on the table) was the nearest, so the
        # object "in the way at its paper" was picked first for it -> start from objects that have a rule
        ruled = [q for q in todo if q["cls"] in TASKS]
        pick, chain = (min(ruled, key=lambda q: (-round(hgt(q), 1), q["r"])) if ruled else todo[0]), []
        tall = [pick] if hgt(pick) >= 9.0 else []
        self._log(f"auto: tallest first - {pick.get('yolo_cls') or pick['cls']} ({hgt(pick):.1f} cm high)"
                  + (" | heights: " + ", ".join(f"{q.get('yolo_cls') or q['cls']} {hgt(q):.1f}" for q in ruled)
                     if len(ruled) > 1 else ""))
        # 2026-12-14: a standing cup "in the way" of the paper ball failed twice (rim grasp refused), then an
        # unknown wrapper "in the way" of the cup was tried, and the paper ball never got its turn (user: "왜
        # 종이공 잡기로 했는데 안잡고 이상한곳 잡은거야?") -> an object that has already failed once is no longer
        # cleared first as a blocker; the object it blocks is picked instead
        def tried(q):
            return any(np.hypot(*(np.asarray(q["xy0"], float) - np.array(f[0]))) < 2.5 for f in self.failed)
        for _ in range(len(todo)):
            b = [q for q in self._blockers(pick, objs, cal)
                 if any(q is t for t in todo) and not any(q is c for c in chain) and q["cls"] in TASKS]
            stuck = [q for q in b if tried(q)]
            if stuck:
                self._log("auto: " + ", ".join(q.get("yolo_cls") or q["cls"] for q in stuck)
                          + f" stands in the way at the {pick['colour']} paper but failed before"
                          f" -> not clearing it first, going for {pick.get('yolo_cls') or pick['cls']}")
                b = [q for q in b if not tried(q)]
            # user 2026-12-14 15:40: "원래 종이팩 먼저 잡아서 옮기고 해서 다른 물체들 걸리지 않게 하는거 아니었나?" - a
            # snack bag "in the way" at the blue paper was cleared before the standing Picnic, was carried to the
            # green paper right next to the Picnic and knocked it. A TALL object goes first, full stop: only another
            # tall object in its way may be cleared before it (flat ones lie low under the carried carton)
            # tallest first (above): only an object at least as tall as the one to pick may be cleared before it
            low = [q for q in b if hgt(q) < hgt(pick)]
            if low:
                self._log("auto: " + ", ".join(q.get("yolo_cls") or q["cls"] for q in low)
                          + f" lies near the {pick['colour']} paper, but the taller "
                          f"{pick.get('yolo_cls') or pick['cls']} goes first (not clearing lower objects before it)")
            b = [q for q in b if hgt(q) >= hgt(pick)]
            if not b:
                break
            chain.append(pick)
            pick = min(b, key=lambda q: q["r"])
        if chain:
            self._log(f"auto: {pick.get('yolo_cls') or pick['cls']} stands in the way at the {chain[-1]['colour']} "
                      f"paper ({chain[-1].get('yolo_cls') or chain[-1]['cls']} goes there) -> picking it first")
        return pick

    def _auto_loop(self):
        try:
            self._auto_loop_body()
        except Exception as e:                       # never die silently with auto_on still True
            self._log(f"auto: CRASHED ({e.__class__.__name__}: {e}) - stopped")
            self.auto_on = False
            raise

    def _auto_loop_body(self):
        self._log("auto: started - the nearest object first, until the plate is empty")
        while self.auto_on:
            if not self._at_rest_and_still(timeout=30):
                self._log("auto: arm is not in the rest pose - stopped")
                break
            try:
                img, cal, objs = self._scene()
            except Exception as e:
                self._log(f"auto: scene failed ({e.__class__.__name__}: {e})")
                break
            if cal is None:
                self._log("auto: plate markers not found - uncover the corners")
                break
            skip = [f for f in self.failed if f[1] >= 3]     # 3 fresh starts per object, then leave it
            todo = [o for o in objs if not any(np.hypot(*(o["xy0"] - np.array(f[0]))) < 2.5 for f in skip)]
            # user 2026-12-10: a lying cup set down over the edge of the small red paper was picked again and again.
            # An object whose outline reaches onto its OWN 7 cm paper (within 3 cm of its centre) is already sorted.
            done = []
            for q in (todo if scene_yolo.SKIP_ON_PAPER else []):     # 2026-12-14: no "already sorted" skip
                pc_ = scene_yolo.PAPERS.get(q["colour"])
                if pc_ is None:
                    continue
                # 14:08: "outline within 3 cm" (outline projected at z 0 is stretched away from the camera) also
                # skipped a cup lying NEXT to the paper -> its footprint centre must be within 4.5 cm of the paper
                # centre (paper half-width 3.5 + 1)
                # 14:57: a pink carton put down 4.0 cm off the blue paper by the user was skipped -> 3.0
                if np.hypot(*(np.asarray(q["xy0"], float) - np.asarray(pc_, float))) < 3.0:
                    done.append(q)
            if done:
                self._log("auto: already on its paper: " + ", ".join(q.get("yolo_cls") or q["cls"] for q in done))
                todo = [q for q in todo if not any(q is d for d in done)]
            if not todo:
                self._log("auto: no object left on the plate - round finished, lay out the next round"
                          + (f" ({len(objs)} skipped after 2 failures)" if objs else ""))
                break
            o = self._choose(todo, objs, cal)
            if o["cls"] not in TASKS:
                self._log(f"auto: {o.get('yolo_cls') or o['cls']} at r {o['r']:.1f} "
                          + (o["skip_why"] if o.get("skip_why") else "has no grasp rule") + " -> skipped")
                self.failed.append([list(o["xy0"]), 3])   # never retried (2 let it be chosen again)
                continue
            self._log(f"auto: {len(objs)} objects; nearest = {o['cls']} at r {o['r']:.1f} ({o['why']}) "
                      f"-> {o['colour']} paper")
            # by identity: objs.index() compares dicts holding numpy masks and crashed the loop (2026-11-27)
            labels = {"image": img, "objects": objs, "picked": next(k for k, q in enumerate(objs) if q is o)}
            mpath = os.path.join(self.tmp, "target_mask.png")       # the EXACT outline the rules must use
            cv2.imwrite(mpath, o["mask"].astype(np.uint8) * 255)
            if not self.auto_on:     # 14:41: "멈춰" arrived during the ~15 s photo -> a new pick still started
                self._log("auto: stop requested - not starting the next pick")
                break
            bx = o.get("box")
            box_s = (",".join(f"{v:.4f}" for v in (*bx["c"], *bx["u"], bx["a"], bx["b"], bx["h"], bx["iou"]))
                     if bx is not None and o["cls"] in ("carton_standing", "carton_lying") else None)
            r = self.start(o["cls"], o["colour"], "auto", at=list(o["xy0"]), labels=labels, mask=mpath,
                           variant=o.get("variant"), box=box_s)
            for _ in range(20):          # a camera stream reconnecting for a moment is not a reason to stop
                if r["ok"] or "not ready" not in r.get("error", ""):
                    break
                time.sleep(0.5)
                r = self.start(o["cls"], o["colour"], "auto", at=list(o["xy0"]), labels=labels, mask=mpath,
                               variant=o.get("variant"), box=box_s)
            if not r["ok"]:
                self._log("auto: could not start: " + r.get("error", ""))
                break
            while self.phase != "decide":
                time.sleep(0.2)
            if not RECORD:                               # sorting only: no after-check photo, nothing saved
                hit = next((f for f in self.failed if np.hypot(*(o["xy0"] - np.array(f[0]))) < 2.5), None)
                if hit:
                    hit[1] += 1                          # every attempt at this spot counts (not only failures)
                else:
                    self.failed.append([list(o["xy0"]), 1])
                res = self.result or "unknown"
                if res == "unreachable":
                    self.failed[-1 if not hit else self.failed.index(hit)][1] = 3
                self._log(f"auto: {o['cls']} -> {res}")
                t_ = getattr(self, "tally", None)
                if t_ is not None:
                    if res == "placed":
                        t_["placed"][o["cls"]] = t_["placed"].get(o["cls"], 0) + 1
                    else:
                        t_["failed"] += 1
                self.decide(False)
                if self.result == "aborted":
                    self.auto_on = False
                continue
            ok = bool(self.summary and self.summary.get("moved") and self.summary.get("result") == "placed")
            frozen = (self.summary or {}).get("frozen")
            if frozen:
                ok = False
                self._log(f"auto: {', '.join(frozen)} camera FROZEN during the episode "
                          f"(same picture {self.summary['max_stale']}) - discarded")
                t_end = time.time() + 8                  # a short stall recovers by itself: only a camera that
                while time.time() < t_end and any(c.status != "ok" for c in self.cams.values()):   # stays dead stops
                    time.sleep(0.3)
                if any(c.status != "ok" for c in self.cams.values()):
                    self.auto_on = False
                    self._log("auto: the camera is still not delivering pictures - auto stopped; fix the camera")
            aborted = self.result == "aborted"
            if ok:   # check with the camera: the object must be GONE from where it was (2026-11-27 a missed Yakult
                try:  # was saved as "placed" twice - it was only pushed toward the robot)
                    _, cal2, objs2 = self._scene()
                    fam = o["cls"].split("_")[0]
                    left = [q for q in objs2 if q["cls"].split("_")[0] == fam
                            and np.hypot(*(np.asarray(q["xy0"]) - np.asarray(o["xy0"]))) < 4.0]
                    if cal2 is not None and left:
                        ok = False
                        self._log(f"auto: {o['cls']} is still on the plate near where it was "
                                  f"(r {left[0]['r']:.1f}) - not picked")
                    # 2026-11-30: a lying cup was dragged / dropped 15 cm away and the episode was saved as
                    # "placed". After a real placement this kind of object is one FEWER on the plate: it is on
                    # its paper (not counted, also when it sits up to 2.5 cm off the paper centre) or the person
                    # has already taken it away (they do that within seconds - "something must lie on the paper"
                    # threw away every good episode of a round).
                    pc = scene_yolo.PAPERS.get(o["colour"]) if RECOGNIZER == "yolo" else None

                    def free(lst, cal_, skip=None):
                        out = []
                        for q in lst:
                            if q is skip or q["cls"].split("_")[0] != fam:
                                continue
                            G_ = cal_["p2r"](max(cv2.findContours(q["mask"].astype(np.uint8), cv2.RETR_EXTERNAL,
                                                                  cv2.CHAIN_APPROX_NONE)[0], key=len)
                                             .reshape(-1, 2)[::4].astype(float), 0.0)
                            if pc is not None and scene_yolo.covers(G_, pc, 6.0):
                                continue                 # at / beside the target paper: placed (or rolled off it)
                            out.append(q)
                        return out
                    # the OTHER objects of this kind before the pick vs every one of this kind now, both without
                    # those at the target paper (2026-12-07 a placed paper ball was thrown away as "moved, not
                    # placed": it had rolled a little off the 7 cm paper)
                    n0, n1 = len(free(objs, cal, skip=o)), len(free(objs2, cal2))
                    if ok and cal2 is not None and n1 > n0:
                        ok = False
                        self._log(f"auto: {n1} {fam} object(s) lie on the plate away from the {o['colour']} paper "
                                  f"(the others before: {n0}) - it was moved, not placed")
                except Exception as e:
                    self._log(f"auto: after-check skipped ({e.__class__.__name__})")
            self.decide(ok)
            if not ok and self.result == "unreachable":
                self.failed.append([list(o["xy0"]), 2])
                self._log(f"auto: {o['cls']} at r {o['r']:.1f} cannot be reached with its grasp rule -> skipped "
                          f"(move it and run again)")
            elif not ok:
                hit = next((f for f in self.failed if np.hypot(*(o["xy0"] - np.array(f[0]))) < 2.5), None)
                if hit:
                    hit[1] += 1
                else:
                    self.failed.append([list(o["xy0"]), 1])
                self._log("auto: failed -> discarded" + (" (will skip this object)" if hit and hit[1] >= 3
                                                          else " (starting again from a new photo)"))
            if aborted:
                self.auto_on = False
        self.auto_on = False
        if getattr(self, "tally", None) is not None:
            self.tally["finished"] = time.time()
        self._log("auto: stopped")

    def status(self):
        rec = self.rec
        return {"phase": self.phase, "task": self.task, "summary": self.summary, "result": getattr(self, "result", None),
                "recording": rec.running, "frames": len(rec.frames) if rec.running else None,
                "log": self.log[-14:], "counts": self.counts(), "data_dir": self.data_dir,
                "pi": {"state": self.poller.status,
                       **{n: c.status for n, c in self.cams.items()}},
                "tasks": {k: v[0] for k, v in TASKS.items()}, "colours": COLOURS,
                "auto": getattr(self, "auto_on", False), "scene": getattr(self, "scene_list", []),
                "record": RECORD, "tally": getattr(self, "tally", None), "now": time.time()}


def make_handler(col):
    page = os.path.join(HERE, "collect.html")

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

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                b = open(page, "rb").read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(b)
            elif self.path == "/api/status":
                self._json(col.status())
            elif self.path.split("?")[0] == "/scene.jpg":
                jpg = getattr(col, "scene_jpg", b"")
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(jpg)
            elif self.path.split("?")[0].startswith("/live/") and self.path.split("?")[0][6:-4] in col.cams:
                jpg = col.cams[self.path.split("?")[0][6:-4]].jpeg or b""
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(jpg)
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                body = {}
            if self.path == "/api/start":
                self._json(col.start(body.get("task"), body.get("colour", "blue"), str(body.get("note", ""))[:200]))
            elif self.path == "/api/abort":
                col.auto_on = False
                self._json(col.abort())
            elif self.path == "/api/scene":
                if col.phase != "idle" or getattr(col, "auto_on", False):
                    self._json({"ok": False, "error": "분리수거가 돌고 있어요 - 끝난 뒤에 해 주세요"})
                elif col._scene_lock.locked():
                    self._json({"ok": False, "error": "이미 판을 살펴보는 중이에요 - 잠시만 기다려 주세요"})
                else:
                    try:
                        _, cal, objs = col._scene()
                        self._json({"ok": cal is not None, "objects": col.scene_list if cal is not None else []})
                    except Exception as e:
                        self._json({"ok": False, "error": str(e)})
            elif self.path == "/api/auto_start":
                self._json(col.auto_start())
            elif self.path == "/api/auto_stop":
                self._json(col.auto_stop())
            elif self.path == "/api/decide":
                self._json(col.decide(bool(body.get("save"))))
            else:
                self._json({"error": "not found"}, 404)
    return Hd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--data-dir", default=os.path.join(os.path.expanduser("~"), "dofbot_data", "collect"))
    a = ap.parse_args()
    col = Collector(a.data_dir, a.fps)
    # scipy (box fits) takes ~1 s to import - load it now, not during the first carton of the first scene
    threading.Thread(target=lambda: __import__("scipy.optimize"), daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(col))
    print(f"collect server on http://localhost:{a.port}  (saving to {a.data_dir})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
