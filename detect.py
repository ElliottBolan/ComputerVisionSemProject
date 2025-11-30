"""Minimal object detection runner using torchvision's pretrained Faster R-CNN.

Usage:
  python detect.py --image path/to/image.jpg --output out.jpg
  python detect.py --download-sample --output out.jpg

This script is intentionally minimal and works with CPU or GPU (if torch is installed with CUDA).
"""

import argparse
import os
import sys
import io
from PIL import Image, ImageDraw, ImageFont
import requests
import torch
import torchvision
from torchvision import transforms as T
import cv2
import numpy as np


COCO_INSTANCE_CATEGORY_NAMES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'N/A', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse',
    'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack', 'umbrella', 'N/A', 'N/A', 'handbag',
    'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard',
    'surfboard', 'tennis racket', 'bottle', 'N/A', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed',
    'N/A', 'dining table', 'N/A', 'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
    'oven', 'toaster', 'sink', 'refrigerator', 'N/A', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]


def load_image(path_or_bytes):
    if isinstance(path_or_bytes, bytes):
        return Image.open(io.BytesIO(path_or_bytes)).convert("RGB")
    return Image.open(path_or_bytes).convert("RGB")


def download_sample_image():
    # A small public-domain image with objects
    url = "https://upload.wikimedia.org/wikipedia/commons/2/26/YellowLabradorLooking_new.jpg"
    print("Downloading sample image...", url)
    r = requests.get(url)
    r.raise_for_status()
    return r.content


def get_model(device):
    try:
        # newer torchvision versions use `weights` argument
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
    except Exception:
        # fallback for older versions
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
    model.to(device)
    model.eval()
    return model


def predict(image: Image.Image, model, device, score_threshold=0.5):
    transform = T.Compose([T.ToTensor()])
    img_tensor = transform(image).to(device)
    with torch.no_grad():
        preds = model([img_tensor])[0]

    boxes = preds.get('boxes').cpu().numpy()
    scores = preds.get('scores').cpu().numpy()
    labels = preds.get('labels').cpu().numpy()

    keep = scores >= score_threshold
    boxes = boxes[keep]
    scores = scores[keep]
    labels = labels[keep]

    return boxes, scores, labels


def draw_boxes_pil(image: Image.Image, boxes, scores, labels):
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for box, score, label in zip(boxes, scores, labels):
        x1, y1, x2, y2 = box
        draw.rectangle([x1, y1, x2, y2], outline='red', width=3)
        name = COCO_INSTANCE_CATEGORY_NAMES[label] if label < len(COCO_INSTANCE_CATEGORY_NAMES) else str(label)
        text = f"{name}: {score:.2f}"
        text_size = draw.textsize(text, font=font)
        draw.rectangle([x1, y1 - text_size[1], x1 + text_size[0], y1], fill='red')
        draw.text((x1, y1 - text_size[1]), text, fill='white', font=font)
    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, help='Path to input image')
    parser.add_argument('--output', type=str, default='out.jpg', help='Path to save the output visualization')
    parser.add_argument('--score', type=float, default=0.5, help='Confidence threshold (0-1)')
    parser.add_argument('--download-sample', action='store_true', help='Download a small sample image and run')
    args = parser.parse_args()

    if not args.image and not args.download_sample:
        print("No image provided. Use --image or --download-sample. See README.md for details.")
        sys.exit(1)

    if args.download_sample:
        img_bytes = download_sample_image()
        image = load_image(img_bytes)
    else:
        if not os.path.exists(args.image):
            print(f"Image not found: {args.image}")
            sys.exit(1)
        image = load_image(args.image)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device:', device)
    model = get_model(device)
    boxes, scores, labels = predict(image, model, device, score_threshold=args.score)

    print(f"Found {len(boxes)} objects (score >= {args.score})")
    vis = image.copy()
    vis = draw_boxes_pil(vis, boxes, scores, labels)
    vis.save(args.output)
    print('Saved visualization to', args.output)


if __name__ == '__main__':
    main()
