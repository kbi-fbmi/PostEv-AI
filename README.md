# Facial Blur for Privacy

This repository contains a simple Python tool designed to anonymize faces in images by applying a smoothly feathered Gaussian blur. A key feature is its ability to retain the human contour (using a separate segmentation model) for potential further analysis or applications that require knowledge of human presence without revealing identity.

## Features

* **YOLO-based Face Detection:** Utilizes a pre-trained YOLOv11 model to accurately detect faces within images.
* **Smooth Feathered Blur:** Applies a Gaussian blur with a sophisticated feathering effect, creating a seamless blend between the blurred face and the surrounding unblurred areas.
* **Human Segmentation:** Employs a YOLOv11 segmentation model to identify the precise human outline within the detected face bounding box, allowing for highly targeted anonymization.
* **Privacy-Focused:** Designed to protect individual privacy by blurring identifiable facial features.
* **Batch Processing:** Processes all images within a specified input directory and saves the results to an output directory.

## Requirements

Before running the script, ensure you have the following installed:

* **Python 3.8+**
* **Libraries:**
    * `numpy`
    * `opencv-python`
    * `ultralytics`

* **Pre-trained YOLO Models:**
    * `yolov11l-face.pt` (for face detection)
    * `yolo11x-seg.pt` (for human segmentation)

## Installation

1.  **Clone the repository (or save the script):**
    If this is part of a larger project, clone it. Otherwise, simply save the provided Python code as `facial_blur.py`.

    ```bash
    # If this were a Git repo
    git clone [https://github.com/your-username/facial-blur.git](https://github.com/your-username/facial-blur.git)
    cd facial-blur
    ```

2.  **Install Python dependencies:**

    ```bash
    pip install numpy opencv-python ultralytics
    ```

3.  **Download Pre-trained YOLO Models:**
    The script relies on specific pre-trained YOLOv11 models. Download them and place them in the **same directory** as the `facial_blur.py` script.

    * `yolov11l-face.pt`: [Download Link (YOLO-Face GitHub - `dev` branch for YOLOv11l)](https://github.com/akanametov/yolo-face/releases/download/v0.0.0/yolov11l-face.pt)
    * `yolo11x-seg.pt`: [Download Link (Ultralytics GitHub - `yolo11x-seg.pt`)](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x-seg.pt)

    **Important:** Ensure the downloaded `.pt` files are named exactly `yolov11l-face.pt` and `yolo11x-seg.pt` and are placed in the same directory as `facial_blur.py`.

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
python facial_blur.py -i /home/username/project/my_input_folder -o /home/username/project/my_output_folder
```