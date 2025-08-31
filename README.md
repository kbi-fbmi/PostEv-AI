# Facial Blur for Privacy

This repository contains a Python tool designed to anonymize faces in images by applying a smoothly feathered Gaussian blur and other methods. A key feature is its ability to retain the human contour (using a separate segmentation model) for potential further analysis or applications that require knowledge of human presence without revealing identity.

## Features

* **YOLO-based Face Detection:** Utilizes a pre-trained YOLOv11 model to accurately detect faces within images.
* **Smooth Feathered Blur:** Applies a Gaussian blur with a sophisticated feathering effect, creating a seamless blend between the blurred face and the surrounding unblurred areas.
* **Human Segmentation:** Employs a YOLOv11 segmentation model to identify the precise human outline within the detected face bounding box, allowing for highly targeted anonymization.
* **Privacy-Focused:** Designed to protect individual privacy by blurring identifiable facial features.
* **Batch Processing:** Processes all images within a specified input directory and saves the results to an output directory.

## Requirements

Before running the script, ensure you have the following installed:

* **Python 3.11+**
* **Libraries:**
    * `numpy`
    * `opencv-python`
    * `ultralytics`
    * `pathlib`

* **Pre-trained YOLO Models:**
    * `yolov11l-face.pt` (for face detection)
    * `yolo11x-seg.pt` (for human segmentation)

## Installation

1.  **Clone the repository (or save the script):**
    If this is part of a larger project, clone it. Otherwise, simply save the provided Python code as `facial_blur.py`.

    ```bash
    # When cloning
    git clone https://gitlab.ciirc.cvut.cz/rop-main/projects/posecheckpd.git
    cd posecheckpd
    ```

2.  **Install Python dependencies:**

    ```bash
    pip install numpy opencv-python ultralytics pathlib
    ```

3.  **Download Pre-trained YOLO Models:**
    The script relies on specific pre-trained YOLOv11 models. Download them and place them in the **same directory** as the `facial_blur.py` script.

    * `yolov11l-face.pt`: [Download Link (YOLO-Face GitHub - `dev` branch for YOLOv11l)](https://github.com/akanametov/yolo-face/releases/download/v0.0.0/yolov11l-face.pt)
    * `yolo11x-seg.pt`: [Download Link (Ultralytics GitHub - `yolo11x-seg.pt`)](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x-seg.pt)

    **Important:** Ensure the downloaded `.pt` files are named exactly `yolov11l-face.pt` and `yolo11x-seg.pt` and are placed in the same directory as `facial_blur.py`.


## Modules
These modules are meant as support libraries containing support functions and constants.

They consist of:
- `constants.py`: Contains constant values and configuration settings used throughout the project.
- `utils.py`: Provides utility functions for image processing, file handling, and other common tasks.
- `image_tools.py`: Contains functions specifically for image manipulation and analysis.
- `pose_tools.py`: Includes functions for pose estimation and analysis.

## Scripts
These scripts are the main entry points for using the tools provided in this repository.

They consist of:
- `facial_blur.py`: The script for anonymizing faces in images.
- `spine_pose.py`: The script for estimating human spine pose from images.

## Usage

Run the script from your terminal, providing the input and output directories.

```bash
python facial_blur.py -i <input_directory_path> -o <output_directory_path>
```
## Example
```bash
# Using relative paths
python facial_blur.py -i ./my_input_folder -o ./my_output_folder

# Using absolute paths
python facial_blur.py -i /home/user/project/my_input_folder -o /home/user/project/my_output_folder
```

# Spine Pose Estimator

This repository also includes a Python tool for estimating human spine pose from images using deep learning models. The tool extracts key anatomical landmarks and pose angles, enabling quantitative analysis of human posture for research, clinical, or sports applications.

## Features

* **SpinePose-based Keypoint Detection:** Uses a pre-trained SpinePose model to detect anatomical keypoints (e.g., C7, L5, ankles, hips, clavicles) on the human body.
* **YOLO-based Human Segmentation:** Employs a YOLOv11 segmentation model to accurately segment the human figure, improving keypoint localization and pose analysis.
* **Automatic Pose Classification:** Determines pose type (front, back, left, right) from image file names and validates side poses using anatomical ratios.
* **Angle Calculation:** Computes clinically relevant angles (e.g., TotalCC, UpperCC, Pisa, Back) using detected keypoints and ground truth data from paired JSON files.
* **Batch Processing:** Recursively processes all images in the input directory, mirroring the directory structure in the output.
* **Statistics Export:** Automatically generates a JSON file with pose statistics for all processed images.

## Requirements

Before running the script, ensure you have the following installed:

* **Python 3.11+**
* **Libraries:**
    * `numpy`
    * `opencv-python`
    * `ultralytics`
    * `spinepose`
    * `pathlib`

* **Pre-trained Models:**
    * `yolov11l-face.pt` (for face detection, optional)
    * `yolo11x-seg.pt` (for human segmentation)
    * SpinePose model (included via `spinepose` Python package)

## Installation

1. **Clone the repository (or save the script):**
    ```bash
    git clone https://gitlab.ciirc.cvut.cz/rop-main/projects/posecheckpd.git
    cd posecheckpd
    ```

2. **Install Python dependencies:**
    ```bash
    pip install numpy opencv-python ultralytics spinepose pathlib
    ```

3. **Download Pre-trained YOLO Models:**
    Place `yolov11l-face.pt` and `yolo11x-seg.pt` in the repository root (or update paths in `constants.py`).

## Usage

Run the script from your terminal, providing the input and output directories:

```bash
# When running on just images use:
python spine_pose.py -i <input_directory_path> -o <output_directory_path>

# When running on annotated data use:
python spine_pose.py -i <input_directory_path> -o <output_directory_path> --ground-truth-mode true

# Or use:
python spine_pose.py -i <input_directory_path> -o <output_directory_path> -gt true
```

## Example

```bash
# Using relative paths
python spine_pose.py -i ./my_input_folder -o ./my_output_folder

# Using absolute paths
python spine_pose.py -i /home/user/project/my_input_folder -o /home/user/project/my_output_folder

# Using ground truth mode with annotated data
python spine_pose.py -i /home/user/project/my_input_folder -o /home/user/project/my_output_folder --ground-truth-mode true 
```

## Output

* **Processed Images:** Saved in the output directory, mirroring the input structure, with pose angles visualized.
* **Statistics:** If running on annotated data with flag `--ground-truth-mode` or `-gt` a `statistics.json` file is generated in the working directory, containing pose metrics for all images.

## Notes

* When using `--ground-truth-mode` each image should have a corresponding `.json` file with ground truth keypoints and angles for full statistics.
* Pose type is inferred from the last character of the image file name (e.g., `F` for front, `B` for back, `L` for left, `R` for right).
* For side poses, the tool validates orientation using anatomical ratios and feet


# Zipping folders

A script `zip_folders.py` was included to help zip output folders in bulk.

## Usage
```bash
python zip_folders.py -d <input_directory_path>
# Use this flag to remove original unzipped folders
python zip_folders.py -d <input_directory_path> --remove