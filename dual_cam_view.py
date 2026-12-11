#!/usr/bin/env python3
"""Dual camera viewer for DOFBOT (Pi 5).

- External camera (CSI, picamera2)  -> served here at /external.mjpg
- Wrist camera (USB)                 -> opened directly via its stable
                                        /dev/v4l/by-id path, served at /wrist.mjpg.
                                        Use --wrist-url to relay another MJPEG
                                        stream (e.g. the Yahboom app on :6500)
                                        if that app holds the camera.

External camera is captured at --ext-size (default: OV5647 maximum 2592x1944);
the live stream is downscaled to --stream-width, and the latest full-resolution
frame is at /external_full.jpg (use that for calibration and measurements).

Run on the Pi:   python3 dual_cam_view.py
Open in browser: http://<pi-ip>:8090
"""
import argparse
import json
import os
import threading
import time
from http import server
from socketserver import ThreadingMixIn

import cv2
import numpy as np


class FrameSource:
    """Grabs frames in a background thread. Keeps the latest full-resolution
    frame (for /<name>_full.jpg) and a JPEG downscaled to stream_width for the
    live MJPEG stream, so a 5MP camera stays smooth over Wi-Fi."""

    def __init__(self, name, opener, size=(640, 480), fps=15, stream_width=None):
        self.name, self.opener, self.size, self.period = name, opener, size, 1.0 / fps
        self.stream_width = stream_width
        self.raw = None
        self.raw_lock = threading.Lock()
        self.jpeg = self._placeholder("starting...")
        self.status = "starting"
        self.cond = threading.Condition()
        threading.Thread(target=self._loop, daemon=True).start()

    def _placeholder(self, msg):
        w = min(self.size[0], self.stream_width or self.size[0])
        h = int(w * self.size[1] / self.size[0])
        img = np.zeros((h, w, 3), np.uint8)
        cv2.putText(img, f"{self.name}: {msg}", (20, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        return cv2.imencode(".jpg", img)[1].tobytes()

    def full_jpeg(self, quality=95):
        with self.raw_lock:
            frame = self.raw
        if frame is None:
            return None
        return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()

    def _publish(self, jpeg, live=False):
        with self.cond:
            self.jpeg = jpeg
            if live:
                self.last_frame = time.time()
            self.cond.notify_all()

    def health(self):
        age = time.time() - getattr(self, "last_frame", 0)
        if self.status == "ok" and age > 3:
            return f"stalled (no frame for {age:.0f}s)"
        return self.status

    def _loop(self):
        while True:
            try:
                read, close = self.opener(self.size)
            except Exception as e:  # camera missing / busy -> show reason, retry
                self.status = f"unavailable ({e})"
                self._publish(self._placeholder("not available - retrying"))
                time.sleep(10)   # each failed CSI open logs a kernel warning; don't spam
                continue
            self.status = "ok"
            try:
                while True:
                    t0 = time.time()
                    frame = read()
                    if frame is None:
                        raise RuntimeError("no frame")
                    with self.raw_lock:
                        self.raw = frame
                    small = frame
                    if self.stream_width and frame.shape[1] > self.stream_width:
                        h = int(frame.shape[0] * self.stream_width / frame.shape[1])
                        small = cv2.resize(frame, (self.stream_width, h), interpolation=cv2.INTER_AREA)
                    self._publish(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(), live=True)
                    time.sleep(max(0.0, self.period - (time.time() - t0)))
            except Exception as e:
                self.status = f"lost ({e})"
                self._publish(self._placeholder("lost - retrying"))
                try:
                    close()
                except Exception:
                    pass
                time.sleep(1)

    def frames(self):
        last = None
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.jpeg is not last, timeout=2)
                last = self.jpeg
            yield last


class MjpegRelaySource(FrameSource):
    """Relays an existing MJPEG HTTP stream (e.g. the Yahboom app on :6500)."""

    def __init__(self, name, url, size=(640, 480)):
        self.url = url
        super().__init__(name, None, size)

    def full_jpeg(self, quality=95):
        return self.jpeg   # relayed frames are already JPEG at the source's resolution

    def _loop(self):
        import urllib.request
        while True:
            try:
                with urllib.request.urlopen(self.url, timeout=5) as resp:
                    self.status = "ok (relay)"
                    buf = b""
                    while True:
                        chunk = resp.read(16384)
                        if not chunk:
                            raise RuntimeError("stream ended")
                        buf += chunk
                        start = buf.find(b"\xff\xd8")
                        end = buf.find(b"\xff\xd9", start + 2)
                        while start != -1 and end != -1:
                            self._publish(buf[start:end + 2], live=True)
                            buf = buf[end + 2:]
                            start = buf.find(b"\xff\xd8")
                            end = buf.find(b"\xff\xd9", start + 2)
                        if len(buf) > 2_000_000:
                            buf = b""
            except Exception as e:
                self.status = f"unavailable ({e})"
                self._publish(self._placeholder("stream not available - retrying"))
                time.sleep(2)


def open_csi(size):
    from picamera2 import Picamera2
    # libcamera also lists USB (UVC) cameras; pick only a CSI sensor (its Id has "i2c")
    csi = [c for c in Picamera2.global_camera_info() if "i2c" in c.get("Id", "")]
    if not csi:
        raise RuntimeError("no CSI camera detected")
    cam = Picamera2(csi[0]["Num"])
    # RGB888 in picamera2 is BGR byte order in memory -> matches OpenCV directly
    cam.configure(cam.create_video_configuration(main={"size": size, "format": "RGB888"}, buffer_count=3))
    cam.start()

    def read():
        # Bounded wait: if the sensor drops out (loose ribbon), raise instead of
        # blocking forever, so the source loop closes and reopens the camera.
        job = cam.capture_array(wait=False)
        return cam.wait(job, timeout=2.0)

    return read, lambda: (cam.stop(), cam.close())


# /dev/videoN numbers shift when the CSI camera is attached; this path does not.
WRIST_BY_ID = "/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._USB_2.0_Camera-video-index0"


def make_usb_opener(device):
    def open_usb(size):
        cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened() or not cap.read()[0]:
            cap.release()
            raise RuntimeError(f"{device} busy or missing")
        return (lambda: cap.read()[1]), cap.release
    return open_usb


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DOFBOT cameras</title>
<style>
 body{margin:0;background:#111;color:#ddd;font-family:sans-serif}
 .wrap{display:flex;flex-wrap:wrap;gap:12px;padding:12px;justify-content:center}
 figure{margin:0;flex:1 1 480px;max-width:800px}
 img{width:100%;background:#000;border-radius:6px;display:block}
 figcaption{padding:6px 2px;font-size:14px}
</style></head><body><div class="wrap">
 <figure><img src="/external.mjpg"><figcaption>External camera (CSI)</figcaption></figure>
 <figure><img src="/wrist.mjpg"><figcaption>Wrist camera (USB)</figcaption></figure>
</div></body></html>"""


def make_handler(sources, recorder=None):
    page = PAGE.encode()

    class Handler(server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def end_headers(self):
            # the control page (served on another port) calls /rec/* directly
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            super().end_headers()

        def do_OPTIONS(self):
            self.send_response(204)
            self.end_headers()

        def _json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if recorder is None:
                return self._json({"ok": False, "error": "recorder disabled"}, 404)
            n = int(self.headers.get("Content-Length") or 0)
            try:
                data = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._json({"ok": False, "error": "bad json"}, 400)
            if self.path == "/rec/start":
                self._json(recorder.start(data.get("task"), data.get("fps")))
            elif self.path == "/rec/stop":
                self._json(recorder.stop())
            elif self.path == "/rec/label":
                self._json(recorder.label(data.get("episode"), data.get("result")))
            else:
                self.send_error(404)

        def do_GET(self):
            if self.path == "/rec/status" and recorder is not None:
                return self._json(recorder.status())
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)
            elif self.path == "/status":
                body = "\n".join(f"{k}: {s.health()}" for k, s in sources.items()).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(body)
            elif self.path.endswith("_full.jpg") and self.path[1:-9] in sources:
                jpg = sources[self.path[1:-9]].full_jpeg()
                if jpg is None:
                    self.send_error(503, "no frame yet")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(jpg)
            elif self.path.endswith(".mjpg") and self.path[1:-5] in sources:
                src = sources[self.path[1:-5]]
                self.send_response(200)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                self.end_headers()
                try:
                    for jpg in src.frames():
                        self.wfile.write(b"--FRAME\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode())
                        self.wfile.write(jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)

    return Handler


class Server(ThreadingMixIn, server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--wrist-device", default=WRIST_BY_ID,
                    help="wrist camera device path (stable /dev/v4l/by-id path by default)")
    ap.add_argument("--wrist-url", default=None,
                    help="relay this MJPEG URL instead (e.g. http://127.0.0.1:6500/video_feed)")
    ap.add_argument("--ext-size", default="2592x1944",
                    help="external camera capture size (OV5647 max 2592x1944)")
    ap.add_argument("--stream-width", type=int, default=960,
                    help="width of the live external stream; full res is at /external_full.jpg")
    ap.add_argument("--data-dir", default="~/dofbot_data", help="where /rec/* saves episodes")
    ap.add_argument("--state-url", default="http://127.0.0.1:8091/api/state",
                    help="teleop_server state endpoint (servo angles)")
    ap.add_argument("--rec-fps", type=int, default=15)
    args = ap.parse_args()

    ext_size = tuple(int(v) for v in args.ext_size.lower().split("x"))
    sources = {"external": FrameSource("external", open_csi, size=ext_size, stream_width=args.stream_width)}
    if args.wrist_url:
        sources["wrist"] = MjpegRelaySource("wrist", args.wrist_url)
    else:
        sources["wrist"] = FrameSource("wrist", make_usb_opener(args.wrist_device))

    from recorder import Recorder
    recorder = Recorder(sources, args.state_url, os.path.expanduser(args.data_dir), fps=args.rec_fps)

    print(f"serving on http://0.0.0.0:{args.port}  (recordings -> {args.data_dir})")
    Server(("", args.port), make_handler(sources, recorder)).serve_forever()


if __name__ == "__main__":
    main()
