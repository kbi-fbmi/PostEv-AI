'''
Tool to estimate human spine pose from image directories using:
    1. A pretrained spine pose estimator                    (https://github.com/saifkhichi96/spinepose).
    2. A pretrained YOLOv11 human segmentation model        (https://docs.ultralytics.com/models/yolo11/#__tabbed_1_2)

Args:
    -i/--input: Specify the input directory path (relative or absolute)
    -o/--output: Specify the output directory path (relative or absolute)
    Note: Any subdirectory structure will be mirrored from the input directory to the output directory.
    
Example usage:
    1: python spine_pose.py -i ./input_folder -o ./output_folder
    2: python spine_pose.py -i /home/user/project/input_folder -o /home/user/project/output_folder
'''

# --- IMPORTS ---
import cv2
import numpy as np
from ultralytics import YOLO
from spinepose import SpinePoseEstimator
from argparse import ArgumentParser
from pathlib import Path
import sys
import warnings
import json
import keras  # added

# --- LOCAL IMPORTS ---
from utils import (
    load_args,
    rename_file,
    rename_file_path,
    read_file_name_last_char,
    load_pose_json,
    generate_app_json
)
from constants import (
    MODEL_FACE_PATH,
    MODEL_HUMAN_PATH,
    CONFIDENCE_FACE,
    CONFIDENCE_HUMAN,
    SUPPORTED_IMAGE_FORMATS
)
from image_tools import (
    segment_human_pixels,
    enlarge_box,
    polygon_opening,
    blur_faces
)
from pose_tools import (
    get_spine_img,
    get_spine_points,
    calculate_pose_angle,
    get_pose_angle_img,
    get_segmented_human_img,
    get_human_points,
    confirm_side_pose,
    find_pose_orientation,
    find_closest_point,
    find_furthest_point,
    update_statistics,
    find_green_points,
)
from keypoints import Keypoint, Keypoints


# --- WARNINGS ---
# Suppress the specific ONNXRuntime UserWarning (caused by absence of CUDA)
warnings.filterwarnings("ignore", category=UserWarning, message="Specified provider 'CUDAExecutionProvider' is not in available provider names.*")


# --- CORRECTOR MODEL SETUP ---
CORRECTOR_PATH = Path("./corrector.keras")

# Same spec as retrain.py
POSE_TARGETS = {
    "F": ["Midpoint feet", "Symphysis", "Jugulum"],
    "B": ["C1", "L5", "MA"],
    "L": ["LM", "L5", "C7"],
    "R": ["LM", "L5", "C7"],
}
GT_TO_SPINE = {
    "Midpoint feet": "middle_toes",
    "Symphysis": "symphysis",
    "Jugulum": "jugulum",
    "C1": "c7",
    "L5": "l5",
    "MA": "middle_ankles",
    "C7": "c7",
}
INPUT_KEYS = [
    "c7", "l5",
    "lankle", "rankle",
    "lshoulder", "rshoulder",
    "lhip", "rhip",
    "ltoe", "rtoe",
    "middle_ankles", "middle_toes",
    "symphysis", "jugulum",
]
POSE_ONEHOT = {"F": [1, 0, 0, 0], "B": [0, 1, 0, 0], "L": [0, 0, 1, 0], "R": [0, 0, 0, 1]}

def _build_correction_input(spine_points: dict, w: int, h: int, pose_code: str) -> np.ndarray | None:
    if pose_code not in POSE_ONEHOT:
        return None
    xs = []
    for k in INPUT_KEYS:
        if k not in spine_points:
            return None
        xy = spine_points[k].coords().astype(np.float32)
        xy[0] /= float(w)
        xy[1] /= float(h)
        xs.append(xy)
    xs = np.stack(xs, axis=0).reshape(-1)
    pose_ohe = np.asarray(POSE_ONEHOT[pose_code], dtype=np.float32)
    return np.concatenate([xs, pose_ohe], axis=0).astype(np.float32)

def _apply_corrections(spine_points: dict, residuals: np.ndarray, w: int, h: int, pose_code: str) -> None:
    if pose_code not in POSE_TARGETS:
        return
    res = residuals.reshape(3, 2)
    for i, lbl in enumerate(POSE_TARGETS[pose_code]):
        if lbl == "LM":
            base_key = "lankle" if pose_code == "L" else "rankle"
        else:
            base_key = GT_TO_SPINE.get(lbl)
        if base_key not in spine_points:
            continue
        dx = float(res[i, 0] * w)
        dy = float(res[i, 1] * h)
        spine_points[base_key].x += dx
        spine_points[base_key].y += dy

# --- MAIN FUNCTION ---
if __name__ == "__main__":
    args = load_args()

    # Load pretrained models
    try:
        model_face = YOLO(MODEL_FACE_PATH)
        model_human = YOLO(MODEL_HUMAN_PATH)
    except Exception as e:
        print(f"Error: Failed to load YOLO models. Ensure '{MODEL_FACE_PATH}' and '{MODEL_HUMAN_PATH}' exist. Details: {e}")
        sys.exit(1)

    # Load optional correction model
    corrector_model = None
    if CORRECTOR_PATH.exists():
        try:
            corrector_model = keras.models.load_model(str(CORRECTOR_PATH))
            print(f"Info: Loaded correction model from {CORRECTOR_PATH}")
        except Exception as e:
            print(f"Warning: Failed to load correction model: {e}. Continuing without it.")
    else:
        print("Info: No correction model found. Continuing without corrections.")

    # Validate input and output directories
    input_dir = args.input
    output_dir = args.output

    if not input_dir.is_dir():
        print(f"Error: Input path '{input_dir}' is not a valid directory.")
        sys.exit(1)

    # Create the output directory
    output_dir.mkdir(exist_ok=True)
    print(f'Input directory : {input_dir.resolve()}')
    print(f'Output directory: {output_dir.resolve()}')  

    # Process images
    # Use rglob to find all files in the directory tree
    image_paths = [p for p in input_dir.rglob('*') if p.suffix.lower() in SUPPORTED_IMAGE_FORMATS]

    if not image_paths:
        print('Info: No images found in the input directory. Exiting.')
        sys.exit(0)

    print(f'\nFound {len(image_paths)} images to process...')

    # Load ground truth mode
    ground_truth_mode = args.ground_truth
    if ground_truth_mode:
        print('''Info: Ground truth mode enabled.
              Will compare estimated spine points with GT data.
              Ensure each GT JSON file is present in the same directory as the corresponding image and has the same file name.''')
        # Initialize statistics
        statistics = {}


    for i, img_path in enumerate(image_paths, 1):
        print(f'\n[{i}/{len(image_paths)}] Processing: {img_path.name}')
        
        # Reset spine points and angles
        spine_points = {}
        calculated_angles = {}

        if ground_truth_mode:
            # Reset gt points and angles
            gt_points = {}
            gt_angles = {}

        # Determine the output path by replicating the source structure
        relative_path = img_path.relative_to(input_dir)
        output_path = output_dir / relative_path
        
        # Create the output directory if it doesn't exist
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # JSON output path
        output_json_path = output_path.with_suffix('.json')
        if output_json_path.exists():
            # Skip if JSON already exists
            print(f'Info: JSON already exists for {img_path.name}. Skipping image processing.')
            continue
        
        # Read the image
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Warning: Could not read image {img_path}. Skipping.")
            continue
        
        # Get the human pose from file name
        pose_type = read_file_name_last_char(img_path.name)

        if ground_truth_mode:
            # Read the pose data from json
            json_path = img_path.with_suffix('.json')
            if json_path.exists():
                print(f'Debug: Loading ground truth from: {json_path}')
                gt_points, gt_angles = load_pose_json(json_path)

        # Get the new spine points        
        spine_points = get_spine_points(img)

        # Set the pose type
        # Front
        if pose_type == 'F':
            print('Info: Expecting front pose')
            is_side = False
            is_front = True
        # Back
        elif pose_type == 'B':
            print('Info: Expecting back pose')
            is_side = False
            is_front = False
        # Left side
        elif pose_type == 'L':
            print('Info: Expecting left side pose')
            is_side = confirm_side_pose(spine_points)
            pose_orientation = find_pose_orientation(spine_points)
            if is_side and (pose_orientation > 0):
                print('Info: Confirmed left side pose')
            else: 
                print("Warning: Did not confirm left side pose. Skipping this image.")
                continue
        # Right side
        elif pose_type == 'R':
            print('Info: Expecting right side pose')
            is_side = confirm_side_pose(spine_points)
            pose_orientation = find_pose_orientation(spine_points)
            if is_side and (pose_orientation < 0):
                print('Info: Confirmed right side pose')
            else:
                print("Warning: Did not confirm right side pose. Skipping this image.")
                continue
        else:
            print(f'Warning: Unrecognized pose type "{pose_type}" in file name. Skipping this image.')
            continue

        # Apply correction before angle calculations
        if corrector_model is not None:
            h, w = img.shape[:2]
            feats = _build_correction_input(spine_points, w, h, pose_type)
            if feats is not None:
                residuals = corrector_model.predict(feats[None, ...], verbose=0)[0]
                _apply_corrections(spine_points, residuals, w, h, pose_type)
                print("Info: Applied correction model deltas.")
            else:
                print("Warning: Missing inputs for correction model; skipped.")

        if is_side:
            segmented_human = get_segmented_human_img(img, model_human, CONFIDENCE_HUMAN)
            # Find the closest contour points
            closest_point_c7 = find_closest_point(segmented_human, spine_points['c7'].coords(), pose_orientation)
            closest_point_l5 = find_closest_point(segmented_human, spine_points['l5'].coords(), pose_orientation)

            # When moving both L5 equivalently as C7
            closest_point_c7_vec = spine_points['c7'].coords() - closest_point_c7
            equiv_point_l5 = spine_points['l5'].coords() - closest_point_c7_vec

            # Update the new side pose points
            spine_points['newc7'] = Keypoint('new_c7', closest_point_c7[0], closest_point_c7[1])
            spine_points['newl5'] = Keypoint('new_l5', closest_point_l5[0], closest_point_l5[1])
            spine_points['equivl5'] = Keypoint('equiv_l5', equiv_point_l5[0], equiv_point_l5[1])

            # Save pose angle images based on the side pose orientation
            # Left side
            if pose_orientation > 0:
                # Total CC
                img1, img1_ang = get_pose_angle_img(img, spine_points, 'newc7', 'equivl5', 'lankle')
                # Upper CC
                furthest_point = find_furthest_point(segmented_human, spine_points['c7'].coords(), spine_points['equivl5'].coords(), pose_orientation)
                spine_points['furthest'] = Keypoint('furthest', furthest_point[0], furthest_point[1])
                img2, img2_ang = get_pose_angle_img(img, spine_points, 'newc7', 'furthest', 'equivl5')

            # Right side
            elif pose_orientation < 0:
                # Total CC
                img1, img1_ang = get_pose_angle_img(img, spine_points, 'newc7', 'equivl5', 'rankle')
                # Upper CC
                furthest_point = find_furthest_point(segmented_human, spine_points['newc7'].coords(), spine_points['equivl5'].coords(), pose_orientation)
                spine_points['furthest'] = Keypoint('furthest', furthest_point[0], furthest_point[1])
                img2, img2_ang = get_pose_angle_img(img, spine_points, 'newc7', 'furthest', 'equivl5')
            
            if ground_truth_mode:
                print(f'Debug: totalCC: {img1_ang} upperCC: {img2_ang} gt: {gt_angles}')

        # Front
        elif is_front:
            # Save pose angle images for front pose
            img1, img1_ang = get_pose_angle_img(img, spine_points, 'jugulum', 'symphysis', 'middle_toes')
            # Pisa
            if ground_truth_mode:
                print(f'Debug: pisa: {img1_ang} gt: {gt_angles}')

        # Back
        elif not is_front:
            # Save pose angle images for back pose
            img1, img1_ang = get_pose_angle_img(img, spine_points, 'c7', 'l5', 'middle_ankles')
            # Back
            if ground_truth_mode:
                print(f'Debug: back: {img1_ang} gt: {gt_angles}')
        
        if ground_truth_mode:
            # Update statistics
            update_statistics(statistics, img_path.name, pose_type, spine_points,gt_points, gt_angles)

        # Generate JSON

        calculated_angles = {
            'pisa': img1_ang if (not is_side and is_front) else None,
            'totalCC': img1_ang if is_side else None,
            'upperCC': img2_ang if is_side else None,
            'back': img1_ang if (not is_side and not is_front) else None
        }
        cv2.imwrite(str(output_path.with_suffix('.jpg')), img)
        if generate_app_json(img_path, pose_type,spine_points, calculated_angles, output_json_path):
            print(f'Info: Generated JSON at: {output_json_path}')
        else:
            print(f'Warning: Failed to generate JSON for {img_path.name}. Skipping JSON generation.')


    if ground_truth_mode:
        # Save statistics
        # Save the statistics to a JSON file
        statistics_path = Path.cwd() / 'statistics.json'
        with open(statistics_path, 'w') as f:
            json.dump(statistics, f, indent=4)
        print(f'Debug: Saved statistics to: {statistics_path}')

    print(f'\nInfo: Done\nInfo: Proccessed images saved to: {output_dir.resolve()}')