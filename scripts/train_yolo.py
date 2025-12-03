"""Train YOLOv8 on the prepared dataset `data/mot3`.

Usage:
  python scripts/train_yolo.py --data data/mot3 --epochs 50 --batch 16

This script uses Ultralytics `YOLO` API and expects `yolov8n.pt` to be present
or will download it automatically.
"""
import argparse
from pathlib import Path
from ultralytics import YOLO


def make_data_yaml(dataset_root: Path, out_yaml: Path):
    # create a minimal YAML file using absolute paths so Ultralytics resolves correctly
    dr = dataset_root.resolve()
    train_path = dr / 'images' / 'train'
    val_path = dr / 'images' / 'train'
    content = f"train: {train_path.as_posix()}\nval: {val_path.as_posix()}\n\nnc: 1\nnames: ['person']\n"
    out_yaml.write_text(content)
    return out_yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='data/mot3', help='Dataset root')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--imgsz', type=int, default=640)
    args = parser.parse_args()

    data_root = Path(args.data)
    if not data_root.exists():
        raise SystemExit('Dataset not found: ' + str(data_root))

    yaml = data_root / 'data.yaml'
    make_data_yaml(data_root, yaml)
    print('Wrote', yaml)

    model = YOLO('yolov8n.pt')
    print('Starting training...')
    model.train(data=str(yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch)
    print('Training finished')


if __name__ == '__main__':
    main()
