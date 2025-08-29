# posecheckpd

Semi-automatic posture annotation tools for Parkinson’s disease assessment. The pipeline:
- Detects people and blurs faces for privacy.
- Runs SpinePose to extract 2D keypoints.
- Optionally applies a lightweight Keras correction model to improve selected keypoints using ground-truth JSONs.
- Exports JSONs for a web-based annotation tool.

## Repository layout
- [spine_pose.py](spine_pose.py) — main pipeline; image I/O, SpinePose inference, optional correction, JSON export.
- [retrain.py](retrain.py) — trains the Keras correction model on paired image/JSON data in `input/`.
- [facial_blur.py](facial_blur.py) — privacy pass using YOLO face detection and human segmentation.
- [image_tools.py](image_tools.py) — image ops (segmentation, morphology, blur), e.g. [`image_tools.blur_faces`](image_tools.py).
- [pose_tools.py](pose_tools.py) — SpinePose helpers and pose logic, e.g. [`pose_tools.get_spine_points`](pose_tools.py).
- [keypoints.py](keypoints.py) — data classes and utilities, e.g. [`keypoints.Keypoint`](keypoints.py), [`keypoints.Keypoints`](keypoints.py).
- [utils.py](utils.py) — CLI and I/O helpers, e.g. [`utils.load_args`](utils.py), [`utils.read_file_name_last_char`](utils.py).
- [constants.py](constants.py) — configuration and paths, e.g. [`constants.SUPPORTED_IMAGE_FORMATS`](constants.py), model paths.
- Models/assets: `spinepose.onnx`, `yolov11l-face.pt`, `yolo11x-seg.pt`, optional `corrector.keras`.
- Data dirs: `input/` (images + GT), `output/` (results), `tb_logs/` (training logs).

## Installation
- Python 3.11+
- Dependencies are defined in [pyproject.toml](pyproject.toml)

Install:
```sh
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

pip install -U pip
pip install .
```

## Data assumptions
- Images and their GT JSONs live under `input/` (any nested structure is preserved to `output/`).
- Each image has a matching JSON with the same stem (e.g., `PD_109_M1F.png` + `PD_109_M1F.json`).
- The last character of the filename encodes pose: F, B, L, R (parsed by [`utils.read_file_name_last_char`](utils.py)).
- JSONs follow the app schema; keypoints are read by [`utils.load_pose_json`](utils.py).

## Models and paths
- YOLO face and human-seg weights are configured in [constants.py](constants.py).
- The SpinePose backbone is loaded via the installed `spinepose` package; its metadata is used in [keypoints.py](keypoints.py).
- If `corrector.keras` exists in the repo root, [`spine_pose.py`](spine_pose.py) will auto-load and apply it.

## Usage

Run the full pipeline (SpinePose + optional correction + JSON export):
```sh
python spine_pose.py -i ./input -o ./output
```

Compare predictions to existing GT JSONs:
```sh
python spine_pose.py -i ./input -o ./output --ground-truth-mode
```

Face blurring only:
```sh
python facial_blur.py -i ./input -o ./output
```

Notes:
- Supported image types are defined in [`constants.SUPPORTED_IMAGE_FORMATS`](constants.py).
- Output structure mirrors the input tree.

## Correction model (training)
Goal: learn residuals (deltas) that correct selected SpinePose keypoints toward clinical GT. Inputs are normalized SpinePose keypoints + one‑hot pose code; targets are per‑label residuals with masking (only labels present in the image’s JSON contribute to loss).

Train:
```sh
python retrain.py
```

What it does:
- Scans `input/` for images (`suffix in` [`constants.SUPPORTED_IMAGE_FORMATS`](constants.py)) and matching JSONs.
- Runs [`pose_tools.get_spine_points`](pose_tools.py) to obtain initial keypoints.
- Builds a feature vector from a stable subset of SpinePose points plus one‑hot pose type.
- Discovers GT labels from JSONs; predicts residuals for all discovered labels and uses a per-sample mask so loss applies only to present labels (front images can include multiple measurements such as TotalCC and UpperCC without conflict).
- Uses Keras 3 (Adam + Huber + MAE), early stopping, and checkpointing; saves `corrector.keras` and logs to `tb_logs/`.

Inference:
- [`spine_pose.py`](spine_pose.py) builds the same feature vector, gets residuals from `corrector.keras`, and adjusts the corresponding SpinePose points before angle calculations and JSON export.

## Troubleshooting
- Model load failures: ensure paths in [constants.py](constants.py) point to existing files (`yolov11l-face.pt`, `yolo11x-seg.pt`).
- No images found: verify extensions against [`constants.SUPPORTED_IMAGE_FORMATS`](constants.py).
- Mismatched stems: ensure each image has a JSON with the same base filename.
- Reproducibility: set seeds as in `retrain.py` (NumPy, Python, and `keras.utils.set_random_seed`).

## Acknowledgements
- SpinePose: https://github.com/saifkhichi96/spinepose
- Ultralytics YOLO: https://github.com/ultralytics/yolo