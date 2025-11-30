"""Runner script that uses YOLOv8 (Ultralytics) for detection and SORT for tracking.

Usage examples:
  python run_tracking.py --video path\to\video.mp4 --output out.mp4
  python run_tracking.py --download-sample --output out.mp4

This script follows the proposal: use YOLOv8 detector + SORT tracker.
"""
import argparse
import os
import cv2
import numpy as np
from ultralytics import YOLO
from tracker_sort import Sort
from PIL import Image


def draw_tracks(frame, tracks):
    for trk in tracks:
        x1, y1, x2, y2, tid = trk
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"ID:{int(tid)}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return frame


# Note: sample video download logic was removed. If you want to run on an
# example video, pass `--video path\to\example.mp4`. If `--video` is omitted
# the script will use the webcam (device 0).


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', type=str, help='Path to input video. If omitted, webcam (device 0) is used')
    parser.add_argument('--output', type=str, default='out.mp4', help='Path to save output video')
    parser.add_argument('--conf', type=float, default=0.4, help='Detection confidence threshold')
    args = parser.parse_args()
    # If a video path isn't provided, use the webcam (device 0)
    video_path = args.video if args.video else 0

    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    model = YOLO('yolov8n.pt')  # small model; will be downloaded automatically
    tracker = Sort(max_age=30, min_hits=1, iou_threshold=0.3)

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        # Ultralytics expects either file or numpy array in BGR
        results = model.predict(source=frame, conf=args.conf, verbose=False)
        # results is a list (batch); take first
        dets = []
        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                score = float(box.conf[0].cpu().numpy())
                dets.append([x1, y1, x2, y2, score])
            break

        if len(dets) > 0:
            dets = np.array(dets)
        else:
            dets = np.empty((0, 5))

        tracks = tracker.update(dets)
        if tracks.shape[0] > 0:
            frame = draw_tracks(frame, tracks)

        out.write(frame)

    cap.release()
    out.release()
    print('Saved tracked output to', args.output)


if __name__ == '__main__':
    main()
