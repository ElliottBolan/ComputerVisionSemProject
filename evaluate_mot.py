"""Evaluate MOT-style tracking results against ground truth using MOT metrics.

Usage:
  python evaluate_mot.py --gt path/to/gt.txt --hyp path/to/results.txt

Both `gt` and `hyp` are expected in MOTChallenge text format:
  frame, id, left, top, width, height, conf, x, y, z

The script computes MOTA and MOTP via `motmetrics` and attempts to compute
HOTA if the `hota` package is available.
"""
import argparse
import csv
import os
from collections import defaultdict

import numpy as np
import motmetrics as mm


def iou_matrix(boxes1, boxes2):
    """Compute IoU matrix between lists of boxes (x1,y1,x2,y2)."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)))
    b1 = np.array(boxes1, dtype=float)
    b2 = np.array(boxes2, dtype=float)
    iou = np.zeros((b1.shape[0], b2.shape[0]), dtype=float)
    for i in range(b1.shape[0]):
        x1, y1, x2, y2 = b1[i]
        area1 = max(0, x2 - x1) * max(0, y2 - y1)
        for j in range(b2.shape[0]):
            xx1 = max(x1, b2[j, 0])
            yy1 = max(y1, b2[j, 1])
            xx2 = min(x2, b2[j, 2])
            yy2 = min(y2, b2[j, 3])
            w = max(0.0, xx2 - xx1)
            h = max(0.0, yy2 - yy1)
            inter = w * h
            area2 = max(0, b2[j, 2] - b2[j, 0]) * max(0, b2[j, 3] - b2[j, 1])
            union = area1 + area2 - inter
            iou[i, j] = inter / union if union > 0 else 0.0
    return iou


def read_mot_txt(path):
    # returns dict: frame -> list of (id, [x1,y1,x2,y2])
    frames = defaultdict(list)
    with open(path, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            frame = int(row[0])
            obj_id = int(row[1])
            left = float(row[2])
            top = float(row[3])
            w = float(row[4])
            h = float(row[5])
            x1 = left
            y1 = top
            x2 = left + w
            y2 = top + h
            frames[frame].append((obj_id, np.array([x1, y1, x2, y2])))
    return frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt', required=True, help='Ground-truth MOT txt file')
    parser.add_argument('--hyp', required=True, help='Hypothesis (results) MOT txt file')
    args = parser.parse_args()

    if not os.path.exists(args.gt):
        print('GT file not found:', args.gt)
        return
    if not os.path.exists(args.hyp):
        print('Hypothesis file not found:', args.hyp)
        return

    gt = read_mot_txt(args.gt)
    hyp = read_mot_txt(args.hyp)

    frames = sorted(set(list(gt.keys()) + list(hyp.keys())))

    acc = mm.MOTAccumulator(auto_id=True)

    for f in frames:
        g = gt.get(f, [])
        h = hyp.get(f, [])
        gt_ids = [int(i) for i, _ in g]
        hyp_ids = [int(i) for i, _ in h]
        gt_boxes = [b for _, b in g]
        hyp_boxes = [b for _, b in h]
        if len(gt_boxes) == 0 and len(hyp_boxes) == 0:
            acc.update([], [], np.empty((0, 0)))
            continue
        if len(gt_boxes) == 0:
            # no ground truth: distance matrix of shape (0, n)
            acc.update([], hyp_ids, np.empty((0, len(hyp_boxes))))
            continue
        if len(hyp_boxes) == 0:
            acc.update(gt_ids, [], np.empty((len(gt_boxes), 0)))
            continue

        # compute IoU distance matrix (use local iou function to avoid numpy 2.0 incompat)
        dists = iou_matrix(gt_boxes, hyp_boxes)
        # motmetrics expects a distance matrix where lower is better; IoU is similarity,
        # so convert by 1 - IoU
        dmat = 1.0 - dists
        acc.update(gt_ids, hyp_ids, dmat)

    mh = mm.metrics.create()
    summary = mh.compute(acc, metrics=['mota', 'motp', 'idf1', 'recall', 'precision'], name='overall')
    strsummary = mm.io.render_summary(summary, formatters=mh.formatters, namemap={'overall': 'RESULTS'})
    print(strsummary)

    # Try to compute HOTA if hota is available
    try:
        import hota

        print('\nHOTA computation via `hota` package (may be slower)...')
        # Convert frames into required HOTA format
        # hota expects lists of detections per frame: (id, x, y, w, h)
        gt_hota = []
        hyp_hota = []
        for f in frames:
            g = gt.get(f, [])
            h = hyp.get(f, [])
            gt_hota.append([(int(i), float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])) for i, b in g])
            hyp_hota.append([(int(i), float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])) for i, b in h])

        evaluator = hota.HOTA()
        results = evaluator.evaluate(gt_hota, hyp_hota)
        print('HOTA summary:')
        print(results)
    except Exception:
        print('\n`hota` not installed or failed to run — skipping HOTA calculation.\nTo enable HOTA, install the `hota` package and re-run.')


if __name__ == '__main__':
    main()
