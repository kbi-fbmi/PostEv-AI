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

import cv2
import numpy as np
from ultralytics import YOLO
from argparse import ArgumentParser
from pathlib import Path
import sys

# --- CONSTANTS ---
# Define paths for the models
MODEL_FACE_PATH = Path('./yolov11l-face.pt')
MODEL_HUMAN_PATH = Path('./yolo11x-seg.pt')

# Confidence thresholds for the models
CONFIDENCE_FACE = 0.2
CONFIDENCE_HUMAN = 0.2

# Supported image file extensions
SUPPORTED_IMAGE_FORMATS = ['.jpg', '.jpeg', '.png']


def load_args() -> ArgumentParser.parse_args:
    '''Loads and parses command-line arguments for input and output directories.

    Args:
        None

    Returns:
        argparse.Namespace: An object containing the parsed command-line arguments.
    '''
    parser = ArgumentParser(description="Recursively find and blur faces in images.")
    parser.add_argument(
        '-i',
        '--input',
        type=Path,
        help='Specify the input directory containing images.',
        required=True
    )
    parser.add_argument(
        '-o',
        '--output',
        type=Path,
        help='Specify the output directory to save blurred images.',
        required=True
    )
    return parser.parse_args()


def segment_human_pixels(img: np.ndarray, model: YOLO, confidence: float) -> np.ndarray | None:
    '''Segments the human pixels in the image.

    Args:
        img (np.ndarray): The input image for human segmentation.
        model (YOLO): The YOLO model for human segmentation.
        confidence (float): The confidence threshold for human detection.

    Returns:
        np.ndarray | None: A numpy array of polygon points for the segmented human, or None if not found.
    '''
    results = model(img, conf=confidence, verbose=False)
    for r in results:
        if r.masks and r.masks.xy:
            # Return the first found mask's polygon
            return np.int32([r.masks.xy[0]])
    return None
    

def blur_face(img: np.ndarray, model_face: YOLO, model_human: YOLO) -> tuple[np.ndarray, int]:
    '''Detects faces in an image and applies a smoothly feathered Gaussian blur.

    Args:
        img (np.ndarray): The input image to detect and blur faces in.
        model_face (YOLO): The YOLO face detection model.
        model_human (YOLO): The YOLO human segmentation model.

    Returns:
        tuple[np.ndarray, int]: A tuple containing the (potentially) blurred image
                                 and an int indicating how many faces were blurred.
    '''
    img_out = img.copy()
    results = model_face(img, conf=CONFIDENCE_FACE, verbose=False)
    faces_blurred = 0

    # Constants for blurring effect
    FEATHERING = 0.1
    BLUR = 1
    
    for r in results:
        if not r.boxes.xyxy.nelement():
            continue

        for bb in r.boxes.xyxy:
            x1, y1, x2, y2 = map(int, bb[:4])
            
            # Isolate the face region
            face_roi = img_out[y1:y2, x1:x2]
            if face_roi.size == 0:
                continue

            # Segment the person within the face's bounding box for a more precise blur
            face_h, face_w = face_roi.shape[:2]
            face_polygon = segment_human_pixels(face_roi, model_human, CONFIDENCE_HUMAN)

            # If no person is segmented within the face ROI, skip to the next detected face
            if face_polygon is None:
                continue

            # Dynamically determine kernel size for the Gaussian blur based on face size
            kernel_width = int(face_w * BLUR)
            kernel_height = int(face_h * BLUR)
            kernel_width += 1 if kernel_width % 2 == 0 else 0
            kernel_height += 1 if kernel_height % 2 == 0 else 0
            
            blurred_face = cv2.GaussianBlur(face_roi, (kernel_width, kernel_height), 0)
            
            # Create a feathered mask for smooth blending
            mask = np.zeros((face_h, face_w), dtype=np.float32)
            
            cx, cy = face_w // 2, face_h // 2
            radius_x = int(cx * (1 + FEATHERING))
            radius_y = int(cy * (1 + FEATHERING))
            cv2.ellipse(mask, (cx, cy), (radius_x, radius_y), 0, 0, 360, (1.0), -1)

            # Feather the mask itself
            mask_kernel_w = int(face_w * FEATHERING)
            mask_kernel_h = int(face_h * FEATHERING)
            mask_kernel_w += 1 if mask_kernel_w % 2 == 0 else 0
            mask_kernel_h += 1 if mask_kernel_h % 2 == 0 else 0
            
            feathered_mask = cv2.GaussianBlur(mask, (mask_kernel_w, mask_kernel_h), 0)[:, :, np.newaxis]

            # Blend the original and blurred faces using the feathered mask
            blended_face = (
                blurred_face.astype(np.float32) * feathered_mask +
                face_roi.astype(np.float32) * (1 - feathered_mask)
            ).astype(np.uint8)
                
            # Apply the blended result only on the segmented part of the person
            for y in range(face_h):
                for x in range(face_w):
                    # Check if the pixel is inside the segmented polygon
                    if cv2.pointPolygonTest(face_polygon, (x, y), False) >= 0:
                        img_out[y1 + y, x1 + x] = blended_face[y, x]
            
            faces_blurred += 1

    return img_out, faces_blurred


if __name__ == "__main__":
    args = load_args()

    # --- Load Pretrained Models ---
    try:
        model_face = YOLO(MODEL_FACE_PATH)
        model_human = YOLO(MODEL_HUMAN_PATH)
    except Exception as e:
        print(f"Error: Failed to load YOLO models. Ensure '{MODEL_FACE_PATH}' and '{MODEL_HUMAN_PATH}' exist. Details: {e}")
        sys.exit(1)

    # --- Validate Input and Output Directories ---
    input_dir = args.input
    output_dir = args.output

    if not input_dir.is_dir():
        print(f"Error: Input path '{input_dir}' is not a valid directory.")
        sys.exit(1)
        
    # Create the output directory; exist_ok=True prevents an error if it already exists.
    output_dir.mkdir(exist_ok=True)
    print(f'Input directory : {input_dir.resolve()}')
    print(f'Output directory: {output_dir.resolve()}')

    # --- Process Images ---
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
        
        img = cv2.imread(str(img_path))
        if img is None:
            print(f'Warning: Could not read image file, skipping: {img_path}')
            continue

        # Get the blurred image and a found faces count
        blurred_img, faces_found = blur_face(img, model_face, model_human)
        

        cv2.imwrite(str(output_path), blurred_img)
        print(f'Info: Detected and blurred {faces_found} face(s)')


    print(f'\nAll finished successfully.')