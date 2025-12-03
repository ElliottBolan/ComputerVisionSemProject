"""Run detection and SORT tracking on a MOT sequence and write MOT-format hypothesis file.

Usage:
  python scripts/infer_and_track.py --seq MOT17/MOT17/MOT17-03-FRCNN --out results

Outputs:
  - results/MOT17-03-FRCNN-hyp.txt  (MOTChallenge format)
  - results/MOT17-03-FRCNN-out.mp4  (visualization)
"""
import argparse
import os
from pathlib import Path
import cv2
import numpy as np
import sys
from pathlib import Path
# ensure project root is on sys.path when running from `scripts/`
proj_root = Path(__file__).resolve().parent.parent
if str(proj_root) not in sys.path:
    sys.path.insert(0, str(proj_root))
from ultralytics import YOLO
from tracker_sort import Sort


def run_on_sequence(seq_path: Path, out_dir: Path, conf=0.4, weights='yolov8n.pt', max_frames=None):
    img_dir = seq_path / 'img1'
    gt_dir = seq_path / 'gt'
    if not img_dir.exists():
        raise SystemExit('img1 not found in ' + str(seq_path))
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(weights)
    tracker = Sort()

    # prepare video writer
    sample_img = next(img_dir.iterdir())
    im = cv2.imread(str(sample_img))
    h, w = im.shape[:2]
    fps = 25.0
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_vid = cv2.VideoWriter(str(out_dir / (seq_path.name + '-out.mp4')), fourcc, fps, (w, h))

    hyp_lines = []
    img_files = sorted(img_dir.iterdir())
    for idx, img_path in enumerate(img_files, start=1):
        if max_frames is not None and idx > max_frames:
            break
        frame = cv2.imread(str(img_path))
        frame_num = int(img_path.stem)
        results = model.predict(source=frame, conf=conf, verbose=False)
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
        dets = np.array(dets) if len(dets) > 0 else np.empty((0,5))
        tracks = tracker.update(dets)
        # tracks: N x 5 -> x1,y1,x2,y2,id
        for tr in tracks:
            x1, y1, x2, y2, tid = tr
            left = x1
            top = y1
            wdt = x2 - x1
            hgt = y2 - y1
            conf_score = 1.0
            hyp_lines.append(f"{frame_num},{int(tid)},{left:.2f},{top:.2f},{wdt:.2f},{hgt:.2f},{conf_score:.2f},-1,-1,-1\n")
            # draw
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
            cv2.putText(frame, f'ID:{int(tid)}', (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0),2)
        out_vid.write(frame)

    out_vid.release()
    hyp_file = out_dir / (seq_path.name + '-hyp.txt')
    with open(hyp_file, 'w') as f:
        f.writelines(hyp_lines)
    print('Wrote hypothesis to', hyp_file)
    return hyp_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seq', required=True, help='Path to sequence folder (e.g., MOT17/MOT17/MOT17-03-FRCNN)')
    parser.add_argument('--out', default='results', help='Output results folder')
    parser.add_argument('--conf', type=float, default=0.4, help='Detection confidence')
    parser.add_argument('--weights', type=str, default='yolov8n.pt', help='Path to YOLO weights to use for inference')
    parser.add_argument('--max-frames', type=int, default=None, help='Optional max frames to process (for quick tests)')
    args = parser.parse_args()

    seq_path = Path(args.seq)
    out_dir = Path(args.out)
    hyp = run_on_sequence(seq_path, out_dir, conf=args.conf, weights=args.weights, max_frames=args.max_frames)


if __name__ == '__main__':
    main()
