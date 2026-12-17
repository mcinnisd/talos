"""Live scene-camera view with a test layout's bowl and blocks drawn where they belong, for setting up a trial.

Runs on the Pi; open the printed address in a browser on the Mac (http://talos.local:8090). The view is the
undistorted scene image (run2 intrinsics), with the policy's centre 480x480 crop marked. Outlines are footprints
on the desk (z = 0) projected through the run2 desk-frame scene camera, so line a block up by its bottom edges.
Target block in thick outline. robot/run_policy.py shows the same view between trials.

    ~/lerobot-venv/bin/python ~/talos/robot/layout_overlay.py --layout 3

Keys: n / p = next / previous layout, q = quit.
"""

from __future__ import annotations

import argparse
import http.server
import json
import socketserver
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robot.record_real import BOWL_OUTER_CM, CAMS, HALF_CM, PAN_AXIS_FWD_CM, Keys  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CALIB = REPO / "docs" / "calibration" / "cameras_run2_2026-10-13.json"
LAYOUTS = REPO / "docs" / "test_set" / "real_test_layouts.json"
PORT = 8090
BGR = {"red": (40, 40, 230), "blue": (230, 120, 30), "green": (40, 190, 40), "yellow": (0, 220, 240)}


def load_layouts(path: Path = LAYOUTS) -> dict[int, dict]:
    return {L["id"]: L for L in json.loads(Path(path).read_text())["layouts"]}


def card_lines(L: dict) -> list[str]:
    """The test-set sheet's text for one layout (cm from the turning base's centre, as in real_test_layouts.md)."""
    f0 = PAN_AXIS_FWD_CM
    out = [f'layout {L["id"]}: "{L["prompt"]}"  ({L["lighting"]})',
           f'  bowl centre: {L["bowl"]["forward_cm"] - f0:.1f} fwd, {L["bowl"]["left_cm"]:.1f} left']
    for b in L["blocks"]:
        out.append(f'  {b["block"]:16s} {b["forward_cm"] - f0:5.1f} fwd {b["left_cm"]:5.1f} left  yaw {b["yaw_deg"]:3d}'
                   + ("   <- target" if b["target"] else ""))
    return out


class SceneCamera:
    """Pinhole model of the undistorted scene image: desk-frame points (m) -> pixels."""

    def __init__(self, calib: Path = CALIB):
        cal = json.loads(Path(calib).read_text())
        self.K = np.asarray(cal["scene"]["K"], float)
        self.dist = np.asarray(cal["scene"]["dist"], float)
        T = np.asarray(cal["desk_frame"]["scene_T_base_cam"], float)  # OpenCV camera (z forward) in the desk frame
        self.R, self.t = T[:3, :3], T[:3, 3]
        self._maps = None

    def project(self, X) -> np.ndarray:
        """(N, 3) desk-frame points in m -> (N, 2) pixels in the undistorted 640x480 image."""
        p = (np.atleast_2d(X) - self.t) @ self.R  # rows: R^T (X - t)
        uv = p @ self.K.T
        return uv[:, :2] / uv[:, 2:3]

    def undistort(self, img: np.ndarray) -> np.ndarray:
        import cv2

        if self._maps is None:
            self._maps = cv2.initUndistortRectifyMap(self.K, self.dist, None, self.K, (640, 480), cv2.CV_16SC2)
        return cv2.remap(img, *self._maps, cv2.INTER_LINEAR)


def footprints(L: dict) -> list[tuple[str, str, bool, np.ndarray]]:
    """(label, colour, is_target, (N, 3) outline in m) for the bowl rim and each block's footprint."""
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    c = np.array([L["bowl"]["forward_cm"], L["bowl"]["left_cm"]]) / 100
    ring = c + BOWL_OUTER_CM / 100 * np.stack([np.cos(a), np.sin(a)], 1)
    out = [("bowl", "bowl", False, np.c_[ring, np.zeros(len(a))])]
    for b in L["blocks"]:
        color, shape = b["block"].split()[0], b["block"].split()[-1]
        hx, hy, _ = HALF_CM[shape]
        yaw = np.radians(b["yaw_deg"])
        rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        corners = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]]) / 100 @ rot.T
        xy = np.array([b["forward_cm"], b["left_cm"]]) / 100 + corners
        out.append((b["block"], color, b["target"], np.c_[xy, np.zeros(4)]))
    return out


def draw_layout(img_bgr: np.ndarray, cam: SceneCamera, L: dict | None, status: str = "") -> np.ndarray:
    """Draw the crop box, the layout's outlines and a status line onto an undistorted BGR frame (in place)."""
    import cv2

    cv2.rectangle(img_bgr, (80, 0), (559, 479), (200, 200, 200), 1)  # what the policy sees (before the 224 resize)
    if L is not None:
        for label, color, target, pts in footprints(L):
            uv = np.round(cam.project(pts)).astype(np.int32)
            bgr = BGR.get(color, (255, 255, 255))
            cv2.polylines(img_bgr, [uv], True, bgr, 3 if target else 1, cv2.LINE_AA)
            x, y = uv.mean(0).astype(int)
            text = label + (" *" if target else "")
            cv2.putText(img_bgr, text, (x - 30, y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img_bgr, text, (x - 30, y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, bgr, 1, cv2.LINE_AA)
        status = f'{L["id"]}: {L["prompt"]}' + (f"   {status}" if status else "")
    if status:
        cv2.putText(img_bgr, status, (8, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img_bgr, status, (8, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img_bgr


class MjpegServer:
    """Serves the latest JPEG as an MJPEG stream on http://<host>:port/ (any browser)."""

    def __init__(self, port: int = PORT):
        self.jpeg, self.cond = b"", threading.Condition()
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path != "/stream":
                    body = (b'<html><body style="margin:0;background:#111">'
                            b'<img src="/stream" style="width:100%"></body></html>')
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        with server.cond:
                            server.cond.wait(timeout=2)
                            jpeg = server.jpeg
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass

        class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads, allow_reuse_address = True, True

        self.httpd = Server(("", port), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def publish(self, img_bgr: np.ndarray, quality: int = 75) -> None:
        import cv2

        ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            with self.cond:
                self.jpeg = buf.tobytes()
                self.cond.notify_all()

    def close(self) -> None:
        self.httpd.shutdown()


def main() -> None:
    import cv2

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", type=int, default=1)
    ap.add_argument("--camera", default=CAMS["front"], help="scene camera device (default: the Pi's front cam)")
    ap.add_argument("--calib", type=Path, default=CALIB)
    ap.add_argument("--port", type=int, default=PORT)
    args = ap.parse_args()
    layouts, cam = load_layouts(), SceneCamera(args.calib)
    if args.camera.startswith("/dev/"):
        cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    else:  # a camera index, e.g. on the Mac
        cap = cv2.VideoCapture(int(args.camera))
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    server = MjpegServer(args.port)
    lid = args.layout
    print(f"view: http://talos.local:{args.port}/  (n / p = next / previous layout, q = quit)")
    print("\n".join(card_lines(layouts[lid])), flush=True)
    try:
        with Keys() as keys:
            while True:
                k = keys.get()
                if k == "q":
                    break
                if k in ("n", "p"):
                    lid = (lid - 1 + (1 if k == "n" else -1)) % len(layouts) + 1
                    print("\n" + "\n".join(card_lines(layouts[lid])), flush=True)
                ok, frame = cap.read()
                if not ok or frame.shape[:2] != (480, 640):
                    time.sleep(0.1)
                    continue
                server.publish(draw_layout(cam.undistort(frame), cam, layouts[lid]))
    finally:
        cap.release()
        server.close()


if __name__ == "__main__":
    main()
