'''
Tool to smoothly blur faces for privacy reasons using:
    1. A pretrained YOLOv11 human face detection model          (https://github.com/akanametov/yolo-face/tree/dev).
    2. A pretrained YOLOv11 human segmentation model            (https://docs.ultralytics.com/tasks/segment/#models)

Args:
    -i/--input: Specify the input directory path (relative or absolute)
    -o/--output: Specify the output directory path (relative or absolute)
    Note: Any subdirectory structure will be mirrored from the input directory to the output directory.
    
Example usage:
    1: python facial_blur.py -i ./input_folder -o ./output_folder
    2: python facial_blur.py -i /home/user/project/input_folder -o /home/user/project/output_folder
'''

# --- IMPORTS ---
import cv2
import numpy as np
from ultralytics import YOLO
from argparse import ArgumentParser
from pathlib import Path
import sys

# --- LOCAL IMPORTS ---
from constants import (
    MODEL_FACE_PATH,
    MODEL_HUMAN_PATH,
    SUPPORTED_IMAGE_FORMATS
)
from utils import load_args
from image_tools import blur_faces

# --- MAIN FUNCTION ---
if __name__ == "__main__":
    args = load_args()

    # Load Pretrained Models
    try:
        model_face = YOLO(MODEL_FACE_PATH)
        model_human = YOLO(MODEL_HUMAN_PATH)
    except Exception as e:
        print(f"Error: Failed to load YOLO models. Ensure '{MODEL_FACE_PATH}' and '{MODEL_HUMAN_PATH}' exist. Details: {e}")
        sys.exit(1)

    # Validate Input and Output Directories
    input_dir = args.input
    output_dir = args.output

    if not input_dir.is_dir():
        print(f"Error: Input path '{input_dir}' is not a valid directory.")
        sys.exit(1)
        
    # Create the output directory
    output_dir.mkdir(exist_ok=True)
    print(f'Input directory : {input_dir.resolve()}')
    print(f'Output directory: {output_dir.resolve()}')

    # Process Images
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

        # Create the necessary subdirectories in the output folder
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Read the image
        img = cv2.imread(str(img_path))
        if img is None:
            print(f'Warning: Could not read image file, skipping: {img_path}')
            continue

        # Get the blurred image and a found faces count
        blurred_img, faces_found = blur_faces(img, model_face, model_human)
        
        # Write to output while mirroring source structure
        cv2.imwrite(str(output_path), blurred_img)
        print(f'Info: Detected and blurred {faces_found} face(s)')

    print(f'\nInfo: Done\nInfo: Saved to: {output_dir.resolve()}')