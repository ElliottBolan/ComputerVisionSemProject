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
# Run on your local video
python run_tracking.py --video "C:\path\to\video.mp4" --output out.mp4

# Or run on your webcam (no --video argument)
python run_tracking.py --output out_from_webcam.mp4
```

Notes:
- The script `run_tracking.py` uses the `ultralytics` package and will auto-download
	a small YOLOv8 model (`yolov8n.pt`) the first time it runs.
- The tracker implementation is in `tracker_sort.py` (a minimal SORT-style tracker).
- For formal evaluation on MOT17, consider converting outputs to MOTChallenge
	format and using `motmetrics` (included in `requirements.txt`) to compute
	MOTA/MOTP/HOTA as described in the proposal.

Files created:
- `run_tracking.py` — runner script that runs YOLOv8 detections and SORT tracking.
- `tracker_sort.py` — minimal SORT tracker implementation.
- `requirements.txt` — packages required for the scaffold (install `torch` separately).
- `CV_proposal.pdf` — project proposal (keeps requirements and evaluation targets).

Next steps (optional):
- Add automatic MOT17 loader, converter and an evaluation script using `motmetrics`.
- Replace the simple SORT with a more advanced tracker (ByteTrack / DeepSORT) if you
	need higher robustness to occlusion and re-identification.
- Add training scripts or fine-tune detector on your campus videos if detection
	performance needs improvement.

Next steps (optional):
- Add dataset loader and training script.
- Add a small web UI or simple GUI.
- Add unit tests and CI workflow.
