# ObjDetection (minimal scaffold)


Project scaffold implementing the proposal: Object Tracking using YOLOv8 + SORT

This project provides a minimal, runnable implementation that follows the attached
proposal: use a pretrained YOLOv8 detector (Ultralytics) together with a SORT
tracker to produce real-time tracks (IDs + bounding boxes). It also includes
placeholders for evaluation with MOT metrics.

**Setup (Windows PowerShell)**

1. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -U pip
```

2. Install `torch` (follow https://pytorch.org/get-started/locally/ for correct wheel), then install other dependencies:

```powershell
# Example: CPU-only torch (change for CUDA if you have a GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# install the rest
pip install -r requirements.txt
```

3. Run tracking on a video or webcam:

```powershell
Simple YOLOv8 + SORT tracker

Quick start (Windows PowerShell):

1) Create and activate a virtual environment and install dependencies:

```powershell
python -m venv .venv
& .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Note: install the appropriate `torch`/`torchvision` wheel for your system (CPU or CUDA) before or after installing `requirements.txt` if needed.

Run realtime camera tracking (press `q` to quit):

```powershell
python scripts/realtime_track.py
```

Run detector + SORT on a MOT sequence (quick test):

```powershell
python scripts/infer_and_track.py --seq MOT17/MOT17/train/MOT17-09-FRCNN --out results --weights yolov8n.pt --conf 0.25 --max-frames 300
```

Evaluate tracking metrics (MOTA/MOTP/IDF1):

```powershell
python evaluate_mot.py --gt MOT17/MOT17/train/MOT17-09-FRCNN/gt/gt.txt --hyp results/MOT17-09-FRCNN-hyp.txt
```

Files of interest:
- `scripts/realtime_track.py` — realtime camera tracker (YOLOv8 + SORT)
- `scripts/infer_and_track.py` — run detector + SORT on MOT sequences
- `scripts/track_video_and_stats.py` — track a video and write MOT-format hypothesis
- `evaluate_mot.py` — compute MOT metrics

If you have an implementation of HOTA, place it at `hota.py` in the repo root so `evaluate_mot.py` can import and compute HOTA.

That's it — run the realtime script to see live boxes and IDs.
