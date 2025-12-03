"""Run YOLOv8 detection + SORT tracking on a single video file.

Outputs:
 - `results/<video_name>-out.mp4` : visualization video with boxes+IDs
 - `results/<video_name>-hyp.txt` : MOTChallenge-format hypothesis file
 - Prints simple tracking stats (num tracks, avg track length, total detections)

Usage:
  python scripts/track_video_and_stats.py --video MyVid.mp4 --out results --conf 0.25 --weights yolov8n.pt
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
import sys
from pathlib import Path as _Path
# ensure project root on sys.path when running from `scripts/`
proj_root = _Path(__file__).resolve().parent.parent
if str(proj_root) not in sys.path:
    sys.path.insert(0, str(proj_root))
from ultralytics import YOLO
from tracker_sort import Sort


def run_video(video_path: Path, out_dir: Path, conf=0.4, weights='yolov8n.pt', max_frames=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f'Cannot open video: {video_path}')
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_vid = cv2.VideoWriter(str(out_dir / (video_path.stem + '-out.mp4')), fourcc, fps, (width, height))

    model = YOLO(weights)
    tracker = Sort()

    frame_idx = 0
    hyp_lines = []
    tracks_by_id = {}

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if max_frames is not None and frame_idx > max_frames:
            break

        results = model.predict(source=frame, conf=conf, verbose=False)
        dets = []
        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                score = float(box.conf[0].cpu().numpy())
                # clip to frame bounds
                x1 = max(0.0, min(x1, width - 1.0))
                y1 = max(0.0, min(y1, height - 1.0))
                x2 = max(0.0, min(x2, width - 1.0))
                y2 = max(0.0, min(y2, height - 1.0))
                if x2 <= x1 or y2 <= y1:
                    continue
                dets.append([x1, y1, x2, y2, score])
            break

        dets = np.array(dets) if len(dets) > 0 else np.empty((0, 5))
        tracks = tracker.update(dets)

        # write tracks for this frame
        for tr in tracks:
            x1, y1, x2, y2, tid = tr
            left = float(x1)
            top = float(y1)
            wdt = float(x2 - x1)
            hgt = float(y2 - y1)
            conf_score = 1.0
            hyp_lines.append(f"{frame_idx},{int(tid)},{left:.2f},{top:.2f},{wdt:.2f},{hgt:.2f},{conf_score:.2f},-1,-1,-1\n")
            # accumulate per-id stats
            tracks_by_id.setdefault(int(tid), []).append(frame_idx)
            # draw
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(frame, f'ID:{int(tid)}', (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        out_vid.write(frame)

    cap.release()
    out_vid.release()

    hyp_file = out_dir / (video_path.stem + '-hyp.txt')
    with open(hyp_file, 'w') as f:
        f.writelines(hyp_lines)

    # compute simple stats
    total_frames = frame_idx
    total_detections = len(hyp_lines)
    unique_tracks = len(tracks_by_id)
    avg_track_length = float(np.mean([len(v) for v in tracks_by_id.values()])) if tracks_by_id else 0.0

    stats = {
        'video': str(video_path),
        'frames_processed': total_frames,
        'total_detections': total_detections,
        'unique_track_ids': unique_tracks,
        'avg_track_length_frames': avg_track_length,
        'hypothesis_file': str(hyp_file),
        'visualization': str(out_dir / (video_path.stem + '-out.mp4'))
    }

    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', required=True, help='Path to input video file')
    parser.add_argument('--out', default='results', help='Output folder for results')
    parser.add_argument('--conf', type=float, default=0.4, help='Detection confidence threshold')
    parser.add_argument('--weights', type=str, default='yolov8n.pt', help='YOLO weights')
    parser.add_argument('--max-frames', type=int, default=None, help='Optional max frames to process (for quick tests)')
    args = parser.parse_args()

    video_path = Path(args.video)
    out_dir = Path(args.out)

    stats = run_video(video_path, out_dir, conf=args.conf, weights=args.weights, max_frames=args.max_frames)

    print('Tracking complete. Summary:')
    for k, v in stats.items():
        print(f'  {k}: {v}')


if __name__ == '__main__':
    main()
