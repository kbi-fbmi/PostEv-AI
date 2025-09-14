# POSECHECKPD

# 1. Introduction
This project was developed as part of the research activities at CIIRC, CTU in Prague.

The primary focus of this repository is to provide tools for facial anonymization and human spine pose estimation using deep learning.

The two main features include a facial blur tool for privacy and a spine pose estimator for posture analysis.

Further the repository includes support modules and scripts.

# 2. Managing
This repository is managed using Git and is hosted on GitLab [here](https://gitlab.ciirc.cvut.cz/rop-main/projects/posecheckpd).

It is recommended to clone the repository, using the following commands:

```bash
# Using SSH
git clone git@gitlab.ciirc.cvut.cz:rop/projects/posecheckpd.git
# Using HTTPS
git clone https://gitlab.ciirc.cvut.cz/rop-main/projects/posecheckpd.git
```

# 3. Requirements
For the best experience, it is recommended to use [uv](https://docs.astral.sh/uv/getting-started/) Python package manager with a virtual environment.

After correct installation, you should be able to synchronize the repository's dependencies from the `uv.lock` file using:

```bash
uv sync
```
**Note:** requires python 3.11+

# 4. Structure
It is recommended to keep the original structure of the repository.

The repository contains two pretrained YOLOv11 models that are required for the facial blur and spine pose estimation scripts.

The pretrained models must be in the same directory as the scripts.

**To download the pretrained models separately:**

* `yolov11l-face.pt`: [Download Link](https://github.com/akanametov/yolo-face/releases/download/v0.0.0/yolov11l-face.pt)
* `yolo11x-seg.pt`: [Download Link](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x-seg.pt)

Do not change the names of the downloaded files.

# 5. Modules
These modules are meant as support libraries containing support functions and constants. Each module is well documented using docstrings and type hints.

They consist of:
- `constants.py`: Contains constant values and configuration settings used throughout the project.
- `utils.py`: Provides utility functions for image processing, file handling, and other common tasks.
- `image_tools.py`: Contains functions specifically for image manipulation and analysis.
- `pose_tools.py`: Includes functions for pose estimation and analysis.

# 6. Scripts
These scripts are the main entry points for using the tools provided in this repository.

They consist of:
- `facial_blur.py`: The script for anonymizing faces in images.
- `spine_pose.py`: The script for estimating human spine pose from images.
- `zip_folders.py`: A utility script for zipping folders in bulk.

# 7. Facial Blur
This tool is designed to anonymize faces in images by applying a blur effect. It uses a pre-trained YOLOv11 model for face detection.
![BlurredFaces](media/BlurredFaces.jpg)
## 7.1 Features
* Blurs faces in images to protect privacy.
* Advanced blurring methods for better anonymization.
* Batch processing of images in a directory.
* Maintains input structure in the output directory.

## 7.2 Arguments
* `-i` or `--input`: Path to the input directory containing images.
* `-o` or `--output`: Path to the output directory where processed images will be saved.

## 7.3 Usage
Run the script from your terminal, providing the input and output directories:
```bash
uv run python facial_blur.py -i <input_directory_path> -o <output_directory_path>
```
## 7.4 Example
```bash
# Using relative paths
uv run python facial_blur.py -i ./my_input_folder -o ./my_output_folder

# Using absolute paths
uv run python facial_blur.py -i /home/user/project/my_input_folder -o /home/user/project/my_output_folder
```
## 7.5 Output

Processed images are saved in the output directory, mirroring the input structure, with faces blurred.
## 7.6 Notes
* The script processes all images in the input directory and its subdirectories.

# 8. Spine Pose Estimator
This tool estimates human spine keypoints and pose angles from images using a pre-trained SpinePose model and a YOLOv11 human segmentation model. It exports JSONs containing the imortant metrics.
![SpinePose](media/SpinePose.JPG)

## 8.1 Features
* SpinePose-based keypoint detection (e.g., C7, L5, hips, ankles).
* YOLO-based human segmentation for improved localization.
* Supports standardized poses: Front (F), Back (B), Left (L), Right (R).
* Computes clinically relevant angles (e.g., TotalCC, UpperCC, Pisa).
* Batch processing of images in a directory.
* Maintains input structure in the output directory.

## 8.2 Arguments
* `-i` or `--input`: Path to the input directory containing images.
* `-o` or `--output`: Path to the output directory where results will be saved.
* `--ground-truth-mode`: Enable comparison against ground-truth JSONs and export statistics.

## 8.3 Usage
Run the script from your terminal, providing the input and output directories:
```bash
uv run python spine_pose.py -i <input_directory_path> -o <output_directory_path>
```

## 8.4 Example
```bash
# Using relative paths
uv run python spine_pose.py -i ./my_input_folder -o ./my_output_folder

# Using absolute paths
uv run python spine_pose.py -i /home/user/project/my_input_folder -o /home/user/project/my_output_folder

# With ground-truth comparison and statistics
uv run python spine_pose.py -i ./my_input_folder -o ./my_output_folder --ground-truth-mode
```

## 8.5 Output

* **Processed Images:** Saved in the output directory, mirroring the input structure, with pose angles visualized.
* **Statistics:** If running on annotated data with flag `--ground-truth-mode` or `-gt` a `statistics.json` file is generated in the working directory, containing pose metrics for all images.

## 8.6 Notes

* When using `--ground-truth-mode` each image should have a corresponding `.json` file with ground truth keypoints and angles for full statistics.
* Pose type is inferred from the last character of the image file name (e.g., `F` for front, `B` for back, `L` for left, `R` for right).
* For side poses, the tool validates orientation using anatomical ratios and feet placement.
* If a `corrector.keras` model is present, it is auto‑loaded and applied before angle calculations.

# 9. Zipping folders
This utility zips each immediate subfolder inside a given directory into its own ZIP archive. It recursively includes all files within each subfolder and can optionally remove the original folders after successful zipping.

## 9.1 Features
* Creates one ZIP per subfolder (e.g., MyFolder -> MyFolder.zip).
* Recursively includes all nested files and directories.
* Optional removal of original folders after successful zipping.
* Skips deletion on error; prints clear progress and error messages.
* Produces ZIPs compatible with Windows, macOS, and Linux.

## 9.2 Arguments
* `-d` or `--directory`: Path to the directory containing subfolders to zip.
* `--remove`: Delete each original folder after a successful zip.

## 9.3 Usage
Run the script from your terminal, providing the directory containing the folders to zip:
```bash
python zip_folders.py -d <directory_with_subfolders>
# Use this flag to remove original unzipped folders
python zip_folders.py -d <directory_with_subfolders> --remove
```

## 9.4 Example
```bash
# Using relative paths
python zip_folders.py -d ./output/name_fix_out
python zip_folders.py -d ./output/name_fix_out --remove

# Using absolute paths
python zip_folders.py -d /home/user/project/output/name_fix_out
python zip_folders.py -d /home/user/project/output/name_fix_out --remove
```

## 9.5 Output
Outputs the folders as ZIP files in the same parent directory.

## 9.6 Notes
* Only the immediate subfolders of the provided directory are zipped; files directly inside the directory are ignored.
* ZIP files are saved alongside their source folders (same parent directory).
* Path entries inside ZIPs use forward slashes per the ZIP spec, ensuring cross‑platform compatibility.

# 10. PostEv App Integration
This repository can export outputs compatible with the [PostEv App](https://kbi-db.fbmi.cvut.cz:8001/).

## 10.1 Image JSON
* For each input image, a JSON with keypoints and derived angles can be produced by using the `spine_pose.py` script.
* The JSON structure follows the PostEv App specification.
* Filenames: the JSON filename matches the image stem (e.g., `PD_XXX_M1F.jpg` → `PD_XXX_M1F.json`).
* Pose code: inferred from the last character of the image filename (`F/B/L/R`).

## 10.2 Folder ZIP
* Further the generated JSONs with the respective images can be zipped using the `zip_folders.py`.

## 10.3 App Import
* These zipped folders can then be imported into the app using the `Import` button
* **Note:** To import a new folder, the PostEv app tab must be refreshed
![PostEv](media/PostEv.png)

# 11. Roadmap and Future Work
* **Correction model** (Started work in dev branch)
  - Expand target label coverage; unify mappings between GT labels and SpinePose keys.
  - Add data augmentation and simple image features (crop embeddings) to improve robustness.
* **Add image preproccessing**
  - Cropping
  - Correction
* **Improve side‑pose validation**
* **Embed into PostEv App**
