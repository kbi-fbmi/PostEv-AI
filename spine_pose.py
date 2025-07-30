'''
Tool to anonymize faces, detect human contour and spine pose from image directories using:
    1. A pretrained YOLOv11 face model                      (https://github.com/akanametov/yolo-face/tree/dev).
    2. A pretrained spine pose estimator                    (https://github.com/saifkhichi96/spinepose).
    3. A pretrained YOLOv11 human segmentation model        (https://docs.ultralytics.com/models/yolo11/#__tabbed_1_2)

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

# --- LOCAL IMPORTS ---
from utils import load_args, rename_file
from constants import (
    MODEL_FACE_PATH,
    MODEL_HUMAN_PATH,
    CONFIDENCE_FACE,
    CONFIDENCE_HUMAN,
    SUPPORTED_IMAGE_FORMATS
)
from image_tools import (
    segment_human_pixels,
    enlrage_box,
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
    find_green_points,
)
from keypoints import Keypoint, Keypoints


# --- WARNINGS ---
# Suppress the specific ONNXRuntime UserWarning (caused by absence of CUDA)
warnings.filterwarnings("ignore", category=UserWarning, message="Specified provider 'CUDAExecutionProvider' is not in available provider names.*")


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

    for i, img_path in enumerate(image_paths, 1):
        print(f'\n[{i}/{len(image_paths)}] Processing: {img_path.name}')
        
        # Determine the output path by replicating the source structure
        relative_path = img_path.relative_to(input_dir)
        output_path = output_dir / relative_path
        
        # Create the output directory if it doesn't exist
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Read the image
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Warning: Could not read image {img_path}. Skipping.")
            continue
        
        # Get the spine points
        spine_points = get_spine_points(img)
        
        # Calculate l5 floor projection
        floor_proj = np.array([spine_points['l5'].x, spine_points['middle_ankles'].y])
        
        # Update dict
        spine_points['floor'] = Keypoint('floor', floor_proj[0], floor_proj[1])

        # Confirm image is a side pose
        is_side = confirm_side_pose(spine_points)

        if is_side:
            print('Info: Side Pose Detected')
            # Segment the human
            segmented_human = get_segmented_human_img(img, model_human, CONFIDENCE_HUMAN)
            # Find the closest point direction
            pose_orientation = find_pose_orientation(spine_points)
            # Find the closest contour points
            closest_point_c7 = find_closest_point(segmented_human, spine_points['c7'].coords(), pose_orientation)
            closest_point_l5 = find_closest_point(segmented_human, spine_points['l5'].coords(), pose_orientation)
            new_floor = np.array([closest_point_l5[0], spine_points['middle_ankles'].y])
            
            # When moving both L5 equivalently as C7
            closest_point_c7_vec = spine_points['c7'].coords() - closest_point_c7
            equiv_point_l5 = spine_points['l5'].coords() -  closest_point_c7_vec
            equiv_floor = np.array([equiv_point_l5[0], spine_points['middle_ankles'].y])

            # Update the new side pose points
            spine_points['newc7'] = Keypoint('new_c7', closest_point_c7[0], closest_point_c7[1])
            spine_points['newl5'] = Keypoint('new_l5', closest_point_l5[0], closest_point_l5[1])
            spine_points['new_floor'] = Keypoint('new_floor', new_floor[0], new_floor[1])
            spine_points['equivl5'] = Keypoint('equiv_l5', equiv_point_l5[0], equiv_point_l5[1])
            spine_points['equiv_floor'] = Keypoint('equiv_floor', equiv_floor[0], equiv_floor[1])
 

            # Save pose angle images
            side_img1, _ = get_pose_angle_img(img, spine_points, 'newc7', 'newl5', 'middle_ankles')
            side_img2, _ = get_pose_angle_img(img, spine_points, 'newc7', 'newl5', 'new_floor')
            side_img3, _ = get_pose_angle_img(img, spine_points, 'newc7', 'equivl5', 'middle_ankles')
            side_img4, _ = get_pose_angle_img(img, spine_points, 'newc7', 'equivl5', 'equiv_floor')

        else:
            print(f'Info: Front/Back Pose Detected')
            # Draw image
            out_img1, _ = get_pose_angle_img(img, spine_points, 'c7', 'l5', 'middle_ankles')
            out_img2, _ = get_pose_angle_img(img, spine_points, 'c7', 'l5', 'floor')
            # Front/Back Pose Save
            cv2.imwrite(rename_file(output_path, 'front_ankles'), out_img1)
            cv2.imwrite(rename_file(output_path, 'front_floor'), out_img2)

        if is_side:
            # Side Pose Save
            cv2.imwrite(rename_file(output_path, 'indep_ankles'), side_img1)
            cv2.imwrite(rename_file(output_path, 'indep_floor'), side_img2)
            cv2.imwrite(rename_file(output_path, 'equiv_ankles'), side_img3)
            cv2.imwrite(rename_file(output_path, 'equiv_floor'), side_img4)

    print(f'\nInfo: Done\nInfo: Saved to: {output_dir.resolve()}')