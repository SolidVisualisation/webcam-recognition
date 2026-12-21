#!/usr/bin/env python3
"""Experimental lip reading helper for the webcam recognition app.

Watches a camera on this Mac, notices when someone's mouth is moving, and runs
each stretch of mouth movement through Auto-AVSR (visual speech recognition,
English, trained on TV/TED footage). The words go to the web app through a
small local server at http://localhost:8787. It reads the video only, no sound.

Expect many wrong words: about 1 in 5 on clear, front-facing TV footage and
worse in a normal room. Face the camera, keep your mouth well lit, and speak
in short sentences.

Usage:
  python lipread.py --list               # show cameras
  python lipread.py --camera 0           # run with camera 0
  python lipread.py --file clip.mp4      # lip-read a video file once
"""
import argparse
import importlib.util
import json
import os
import queue
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AVSR = os.path.join(HERE, 'auto_avsr')
FPS = 25  # the model was trained on 25 frames per second

# MediaPipe face mesh points used for the 4 alignment points Auto-AVSR expects
# (right eye, left eye, nose tip, mouth centre) and for the lip gap.
R_EYE, L_EYE, NOSE, MOUTH = [33, 133, 159, 145], [362, 263, 386, 374], [1], [13, 14, 78, 308]
LIP_TOP, LIP_BOTTOM, FACE_TOP, FACE_BOTTOM = 13, 14, 10, 152


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ---------------------------------------------------------------- face points
class Faces:
    """MediaPipe Face Landmarker: alignment points and mouth opening per frame."""

    def __init__(self, model_path):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE, num_faces=1,
            min_face_detection_confidence=0.5)
        self.lm = vision.FaceLandmarker.create_from_options(opts)
        import atexit
        atexit.register(self.lm.close)

    def __call__(self, rgb):
        h, w = rgb.shape[:2]
        res = self.lm.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not res.face_landmarks:
            return None, None
        p = np.array([[q.x * w, q.y * h] for q in res.face_landmarks[0]], np.float32)
        pts = np.stack([p[R_EYE].mean(0), p[L_EYE].mean(0), p[NOSE].mean(0), p[MOUTH].mean(0)])
        face_h = max(np.linalg.norm(p[FACE_TOP] - p[FACE_BOTTOM]), 1)
        opening = float(np.linalg.norm(p[LIP_TOP] - p[LIP_BOTTOM]) / face_h)
        return pts, opening


# ---------------------------------------------------------------- the model
class LipReader:
    def __init__(self, ckpt, device):
        sys.path.insert(0, AVSR)
        import torch
        from argparse import Namespace
        from lightning import ModelModule
        from datamodule.transforms import VideoTransform
        spec = importlib.util.spec_from_file_location(
            'avsr_video_process', os.path.join(AVSR, 'preparation/detectors/mediapipe/video_process.py'))
        vp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(vp)
        self.torch = torch
        self.crop = vp.VideoProcess(convert_gray=False)
        self.transform = VideoTransform(subset='test')
        self.model = ModelModule(Namespace(modality='video', ctc_weight=0.1))
        if ckpt:
            try:
                self.model.model.load_state_dict(torch.load(ckpt, map_location='cpu'))
            except Exception as e:
                sys.exit(f'Could not load {ckpt}: {e}\nDelete that file and run ./run.sh again to download it fresh.')
        else:
            log('WARNING: no model weights given, output will be random (test mode)')
        self.device = device
        self.model.to(device).eval()

    def __call__(self, frames, points):
        """frames: list of RGB arrays at 25 fps; points: list of (4,2) arrays or None."""
        if sum(p is not None for p in points) < len(points) // 2:
            return ''
        crops = self.crop(np.stack(frames), list(points))
        if crops is None:
            return ''
        video = self.torch.tensor(crops).permute(0, 3, 1, 2)
        video = self.transform(video).to(self.device)
        with self.torch.no_grad():
            return self.model(video).strip().lower()


# ---------------------------------------------------------------- local server
class Hub:
    """Fans out events to every connected page (Server-Sent Events)."""

    def __init__(self):
        self.clients, self.lock = [], threading.Lock()
        self.state = {'speaking': False, 'face': False, 'busy': False, 'last': ''}

    def send(self, kind, data):
        msg = f'event: {kind}\ndata: {json.dumps(data)}\n\n'.encode()
        with self.lock:
            for q in list(self.clients):
                q.put(msg)

    def handler(hub):
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def cors(self):
                self.send_header('Access-Control-Allow-Origin', '*')
                self.send_header('Access-Control-Allow-Private-Network', 'true')
                self.send_header('Access-Control-Allow-Headers', '*')

            def do_OPTIONS(self):
                self.send_response(204); self.cors(); self.end_headers()

            def do_GET(self):
                if self.path.startswith('/status'):
                    body = json.dumps({'ok': True, **hub.state}).encode()
                    self.send_response(200); self.cors()
                    self.send_header('Content-Type', 'application/json'); self.end_headers()
                    self.wfile.write(body)
                elif self.path.startswith('/events'):
                    self.send_response(200); self.cors()
                    self.send_header('Content-Type', 'text/event-stream')
                    self.send_header('Cache-Control', 'no-cache'); self.end_headers()
                    q = queue.Queue()
                    with hub.lock:
                        hub.clients.append(q)
                    try:
                        self.wfile.write(f'event: state\ndata: {json.dumps(hub.state)}\n\n'.encode()); self.wfile.flush()
                        while True:
                            try:
                                self.wfile.write(q.get(timeout=15))
                            except queue.Empty:
                                self.wfile.write(b': keep-alive\n\n')
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    finally:
                        with hub.lock:
                            hub.clients.remove(q)
                else:
                    self.send_response(200); self.cors()
                    self.send_header('Content-Type', 'text/plain; charset=utf-8'); self.end_headers()
                    self.wfile.write(b'Lip reading helper is running. Open the webcam app and tick "Lip reading".\n')
        return H


# ---------------------------------------------------------------- live loop
def run_camera(args, faces, reader, hub):
    cap = cv2.VideoCapture(args.camera, cv2.CAP_AVFOUNDATION if sys.platform == 'darwin' else cv2.CAP_ANY)
    if not cap.isOpened():
        sys.exit(f'Could not open camera {args.camera}. Run with --list to see cameras, and allow camera access for Terminal in System Settings > Privacy & Security > Camera.')
    log(f'Camera {args.camera} open. Watching for mouth movement… (Ctrl+C to stop)')
    jobs = queue.Queue(maxsize=2)

    def worker():
        while True:
            frames, points = jobs.get()
            hub.state['busy'] = True; hub.send('state', hub.state)
            t = time.time()
            try:
                text = reader(frames, points)
            except Exception as e:  # keep running whatever one clip does
                log('Could not read that clip:', e); text = ''
            hub.state['busy'] = False
            log(f'({len(frames) / FPS:.1f}s clip, {time.time() - t:.1f}s to read): {text or "(nothing)"}')
            if text:
                hub.state['last'] = text
                hub.send('text', {'text': text, 'seconds': round(len(frames) / FPS, 1)})
            hub.send('state', hub.state)

    threading.Thread(target=worker, daemon=True).start()

    pre = deque(maxlen=int(0.5 * FPS))         # half a second before speech starts
    clip_f, clip_p, openings = [], [], deque(maxlen=8)
    speaking, quiet = False, 0
    next_t = time.time()
    while True:
        ok, bgr = cap.read()
        if not ok:
            time.sleep(0.05); continue
        now = time.time()
        if now < next_t:                         # keep to 25 frames per second
            continue
        next_t = max(next_t + 1 / FPS, now - 0.2)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        scale = 640 / max(rgb.shape[:2])
        if scale < 1:
            rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        pts, opening = faces(rgb)
        hub.state['face'] = pts is not None
        if opening is not None:
            openings.append(opening)
        moving = len(openings) >= 4 and float(np.std(openings)) > args.sensitivity
        if not speaking:
            pre.append((rgb, pts))
            if moving:
                speaking, quiet = True, 0
                clip_f, clip_p = [f for f, _ in pre], [p for _, p in pre]
                hub.state['speaking'] = True; hub.send('state', hub.state)
            continue
        clip_f.append(rgb); clip_p.append(pts)
        quiet = 0 if moving else quiet + 1
        if quiet > 0.8 * FPS or len(clip_f) > args.max_seconds * FPS:
            speaking = False
            hub.state['speaking'] = False; hub.send('state', hub.state)
            if len(clip_f) >= 0.8 * FPS:
                try:
                    jobs.put_nowait((clip_f, clip_p))
                except queue.Full:
                    log('Still reading the last clip, skipped one.')
            pre.clear(); openings.clear()


def run_file(path, faces, reader):
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    frames, points, i = [], [], 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if int(i * FPS / src_fps) >= len(frames):  # resample to 25 fps
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(rgb); points.append(faces(rgb)[0])
        i += 1
    log(f'{len(frames)} frames, face found in {sum(p is not None for p in points)}')
    t = time.time()
    print(reader(frames, points) or '(nothing)')
    log(f'read in {time.time() - t:.1f}s')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--camera', type=int, default=0)
    ap.add_argument('--list', action='store_true', help='list cameras and exit')
    ap.add_argument('--file', help='lip-read a video file once and exit')
    ap.add_argument('--port', type=int, default=8787)
    ap.add_argument('--model', default=os.path.join(HERE, 'models', 'vsr.pth'))
    ap.add_argument('--face-model', default=os.path.join(HERE, 'models', 'face_landmarker.task'))
    ap.add_argument('--device', default='cpu', help='cpu (default) or mps')
    ap.add_argument('--sensitivity', type=float, default=0.006, help='mouth movement needed to count as talking')
    ap.add_argument('--max-seconds', type=float, default=6)
    args = ap.parse_args()

    if args.list:
        for i in range(6):
            c = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION if sys.platform == 'darwin' else cv2.CAP_ANY)
            if c.isOpened():
                ok, f = c.read()
                print(f'camera {i}: {"%dx%d" % (f.shape[1], f.shape[0]) if ok else "opens, no picture"}')
            c.release()
        return

    faces = Faces(args.face_model)
    log('Loading the lip reading model (first time takes a while)…')
    reader = LipReader(args.model if os.path.exists(args.model) else None, args.device)
    if args.file:
        return run_file(args.file, faces, reader)
    hub = Hub()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), hub.handler())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log(f'Helper ready on http://localhost:{args.port}')
    try:
        run_camera(args, faces, reader, hub)
    except KeyboardInterrupt:
        log('Stopped.')


if __name__ == '__main__':
    main()
