"""Convert MOTChallenge sequence folders to a consolidated YOLOv8 dataset.

Usage:
  python scripts/convert_mot_to_yolo.py --sequences seq1 seq2 ... --out data/mot3

This will create `out/images/train`, `out/labels/train` and copy images and
write per-image YOLO-format label files (class 0 = person).
"""
import argparse
import csv
import os
import shutil
from pathlib import Path

import tqdm


def convert_sequence(seq_path: Path, images_out: Path, labels_out: Path):
    # seq_path: directory like MOT17-02-FRCNN with subfolder img1/ and gt/gt.txt
    img_dir = seq_path / 'img1'
    gt_path = seq_path / 'gt' / 'gt.txt'
    if not img_dir.exists() or not gt_path.exists():
        print('Missing img1 or gt for', seq_path)
        return 0

    # Read GT lines grouped by frame
    frames = {}
    with open(gt_path, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            # frame, id, left, top, width, height, rest...
            frame = int(float(row[0]))
            left = float(row[2])
            top = float(row[3])
            w = float(row[4])
            h = float(row[5])
            if w <= 0 or h <= 0:
                continue
            frames.setdefault(frame, []).append((left, top, w, h))

    copied = 0
    # iterate images in img1 (files are typically 000001.jpg ...)
    img_files = sorted(img_dir.iterdir())
    for img_path in tqdm.tqdm(img_files, desc=f'Converting {seq_path.name}'):
        # frame number from filename (strip extension)
        stem = img_path.stem
        try:
            frame_num = int(stem)
        except ValueError:
            # some sequences use other filenames; skip
            continue
        img_out = images_out / img_path.name
        shutil.copy2(img_path, img_out)
        # write label file
        label_file = labels_out / (img_path.stem + '.txt')
        with open(label_file, 'w') as lf:
            for bbox in frames.get(frame_num, []):
                left, top, bw, bh = bbox
                # YOLO format: class x_center y_center width height (normalized)
                img_h, img_w = 0, 0
                # We will read image to get size (lazy import)
                import cv2

                im = cv2.imread(str(img_path))
                if im is None:
                    continue
                img_h, img_w = im.shape[:2]
                x_center = (left + bw / 2.0) / img_w
                y_center = (top + bh / 2.0) / img_h
                nw = bw / img_w
                nh = bh / img_h
                lf.write(f"0 {x_center:.6f} {y_center:.6f} {nw:.6f} {nh:.6f}\n")
        copied += 1
    return copied


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sequences', nargs='+', required=True, help='Paths to sequence folders (e.g., MOT17-02-FRCNN)')
    parser.add_argument('--root', type=str, default='MOT17/MOT17', help='Root containing sequence folders (default: MOT17/MOT17)')
    parser.add_argument('--out', type=str, default='data/mot3', help='Output dataset root')
    args = parser.parse_args()

    out = Path(args.out)
    images_train = out / 'images' / 'train'
    labels_train = out / 'labels' / 'train'
    images_train.mkdir(parents=True, exist_ok=True)
    labels_train.mkdir(parents=True, exist_ok=True)

    root = Path(args.root)
    total = 0
    for seq in args.sequences:
        seq_path = root / seq
        if not seq_path.exists():
            print('Sequence not found:', seq_path)
            continue
        n = convert_sequence(seq_path, images_train, labels_train)
        total += n
    print('Copied and converted', total, 'images into', images_train)


if __name__ == '__main__':
    main()
