"""Real-time multi-object tracking using YOLOv8 + SORT.

Usage examples:
  python scripts/realtime_track.py           # open camera 0
  python scripts/realtime_track.py --camera 1 --conf 0.25
  python scripts.realtime_track.py --camera 0 --output live_out.mp4 --conf 0.2
  python scripts/realtime_track.py --camera 0 --skip-detect 2  # detect every 2 frames

This script draws bounding boxes + IDs on the camera feed and optionally
saves a visualization video. Press 'q' to quit.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# ensure project root is on sys.path when running from `scripts/`
proj_root = Path(__file__).resolve().parent.parent
if str(proj_root) not in sys.path:
    sys.path.insert(0, str(proj_root))

from ultralytics import YOLO
from tracker_sort import Sort


def draw_tracks(frame, tracks, show_id=True):
    for tr in tracks:
        x1, y1, x2, y2, tid = tr
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        if show_id:
            cv2.putText(frame, f'ID:{int(tid)}', (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return frame


def realtime_track(camera=0, weights='yolov8n.pt', conf=0.4, output=None, skip_detect=1, show=True):
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise SystemExit(f'Cannot open camera/video: {camera}')

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    writer = None
    if output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(output), fourcc, fps, (width, height))

    model = YOLO(weights)
    tracker = Sort()

    frame_idx = 0
    last_time = time.time()
    avg_fps = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            do_detect = (skip_detect <= 1) or (frame_idx % skip_detect == 0)

            dets = np.empty((0, 5))
            if do_detect:
                # ultralytics accepts numpy BGR frames directly
                results = model.predict(source=frame, conf=conf, verbose=False)
                dets_list = []
                for r in results:
                    boxes = r.boxes
                    if boxes is None:
                        continue
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        score = float(box.conf[0].cpu().numpy())
                        # clip to frame
                        x1 = max(0.0, min(float(x1), width - 1.0))
                        y1 = max(0.0, min(float(y1), height - 1.0))
                        x2 = max(0.0, min(float(x2), width - 1.0))
                        y2 = max(0.0, min(float(y2), height - 1.0))
                        if x2 <= x1 or y2 <= y1:
                            continue
                        dets_list.append([x1, y1, x2, y2, score])
                    break
                if len(dets_list) > 0:
                    dets = np.array(dets_list)

            tracks = tracker.update(dets)

            # draw tracks
            vis = frame.copy()
            if tracks is not None and len(tracks) > 0:
                vis = draw_tracks(vis, tracks)

            # compute/display fps
            now = time.time()
            dt = now - last_time if last_time else 0.0
            last_time = now
            curr_fps = 1.0 / dt if dt > 0 else 0.0
            avg_fps = curr_fps if avg_fps is None else (0.95 * avg_fps + 0.05 * curr_fps)
            cv2.putText(vis, f'FPS: {avg_fps:.1f}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

            if show:
                cv2.imshow('Realtime Tracking', vis)

            if writer is not None:
                writer.write(vis)

            # handle keypress
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(description='Realtime YOLOv8 + SORT tracking')
    parser.add_argument('--camera', default=0, help='Camera index or video file path (default: 0)')
    parser.add_argument('--weights', default='yolov8n.pt', help='YOLOv8 weights')
    parser.add_argument('--conf', type=float, default=0.4, help='Detection confidence threshold')
    parser.add_argument('--output', default=None, help='Optional output video file')
    parser.add_argument('--skip-detect', type=int, default=1, help='Detect every N frames (1 = every frame)')
    parser.add_argument('--no-display', action='store_true', help='Do not display GUI window')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    cam = int(args.camera) if str(args.camera).isdigit() else args.camera
    realtime_track(camera=cam, weights=args.weights, conf=args.conf, output=args.output, skip_detect=max(1, args.skip_detect), show=not args.no_display)
