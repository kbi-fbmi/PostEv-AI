'''
Simple tool to smoothly blur faces for privacy reasons while retaining the human contour for possible further analysis:
    1. A pretrained YOLOv11 face model          (https://github.com/akanametov/yolo-face/tree/dev).

Example usage:
    python facial_blur -i ./PD91_2025_02_11 -o ./faces_blurred
'''


import os
import cv2
from argparse import ArgumentParser
import numpy as np
from ultralytics import YOLO


# CONSTANTS
model_face_path = './yolov11l-face.pt'
confidence_face = 0.2

model_human_path = './yolo11x-seg.pt'
confidence_human = 0.2


def make_folder(path: str) -> None:
    '''Creates a folder at the specified path if it does not exist.

    Args:
        path (str): The path where the folder should be created.

    Returns:
        None
    '''
    try:
        os.makedirs(path, exist_ok=False)
        print(f'Creating new {path} directory.')
    except OSError:
        print(f'Using existing {path} directory.')


def load_args() -> ArgumentParser.parse_args:
    '''Loads and parses command-line arguments for input and output directories.

    Args:
        None

    Returns:
        argparse.Namespace: An object containing the parsed command-line arguments.
    '''
    parser = ArgumentParser()
    parser.add_argument(
        '-i',
        '--input',
        type = str,
        help = 'Specify input directory.',
        default = './spine_pose_input'
    )
    parser.add_argument(
        '-o',
        '--output',
        type = str,
        help = 'Specify output directory.',
        default = './spine_pose_output'
    )
    return parser.parse_args()


def segment_human_pixels(img: np.ndarray, model: YOLO, confidence: float) -> np.ndarray:
    '''Segments the human pixels in the image.

    Args:
        img (np.ndarray): The input image for human segmentation.
        model (YOLO): The YOLO model for human segmentation.
        confidence (float): The confidence threshold for human detection.

    Returns:
        np.ndarray: The polygon aproximation containing the segmented human.
    '''
    img_out = img.copy()
    results = model(img_out, conf=confidence, verbose=False)
    for r in results:
        for mask in r.masks.xy:
            points = np.int32([mask])

    return points
    

def blur_face(img: np.ndarray, model: YOLO, confidence: float) -> np.ndarray:
    '''Detects faces in an image and applies a smoothly feathered Gaussian blur.

    Args:
        img (np.ndarray): The input image to detect and blur faces in.
        model (YOLO): The YOLO face detection model.
        confidence (float): The confidence threshold for face detection.
        feathering (float): The proportion of the face to use for the feathering effect.
                             A larger value creates a softer blend.

    Returns:
        np.ndarray: The image with the detected faces blurred.
    '''
    img_out = img.copy()
    results = model(img, conf=confidence, verbose=False)

    # Constants
    feathering = 0.1
    blur = 1

    for r in results:     
        for bb in r.boxes.xyxy:
            x1, y1, x2, y2 = map(int, bb[:4])
            
            # Isolate face
            face = img_out[y1:y2, x1:x2]
            if face.size == 0:
                continue

            # Segment human
            face_h, face_w = face.shape[:2]
            face_polygon = segment_human_pixels(face, model_human, confidence_human)
            # Dynamically determine kernel for the face blur
            kernel_width = int((x2 - x1) * blur)
            kernel_height = int((y2 - y1) * blur)
            if kernel_width % 2 == 0:
                kernel_width += 1
            if kernel_height % 2 == 0:
                kernel_height += 1
            
            # Gaussian blur on the face
            blurred_face = cv2.GaussianBlur(face, (kernel_width, kernel_height), 0)
            
            # Create a float-based mask for smooth gradients
            mask = np.zeros((face_h, face_w), dtype=np.float32)
            
            # Define the solid inner ellipse based on the feathering amount
            cx, cy = face_w // 2, face_h // 2
            radius_x = int(cx * (1 + feathering))
            radius_y = int(cy * (1 + feathering))
            cv2.ellipse(mask, (cx, cy), (radius_x, radius_y), 0, 0, 360, (1.0), -1)

            # Calculate the blur kernel for the mask itself to create the feathering
            mask_kernel_width = int(face_w * feathering)
            mask_kernel_height = int(face_h * feathering)
            if mask_kernel_width % 2 == 0:
                mask_kernel_width += 1
            if mask_kernel_height % 2 == 0:
                mask_kernel_height += 1

            feathered_mask = cv2.GaussianBlur(mask, (mask_kernel_width, mask_kernel_height), 0)
            normalized_mask = feathered_mask[:, :, np.newaxis]

            # Blend using float precision for better results
            blended_face = (
                blurred_face.astype(np.float32) * normalized_mask +
                face.astype(np.float32) * (1 - normalized_mask)
            ).astype(np.uint8)
                
            # Blur only the segmented pixels
            for y in range(face_h):
                for x in range(face_w):
                    dis = cv2.pointPolygonTest(face_polygon, (x, y), measureDist=True)
                    if dis > 0:
                        img_out[y + y1, x + x1] = blended_face[y, x]

    return img_out


if __name__ == "__main__":
    # Load optional program argument changes or default values
    args = load_args()

    # Load pretrained models
    try:
        model_face = YOLO(model_face_path)
    except:
        print(f'Error: Failed to load model from: {model_face_path}!')
        exit()
    try:
        model_human = YOLO(model_human_path)
    except:
        print(f'Error: Failed to load model from: {model_human_path}!')
        exit()
    
    # Input directory
    if os.path.isdir(args.input):
        input_dir = args.input
    else:
        print(f'Error: Input path: {args.input} does not exist or is not a directory!')
        exit()
    
    # Output directory
    output_dir = args.output
    make_folder(output_dir)

    # Info print
    print(f'Input directory  : {args.input}\nOutput directory : {args.output}')
    
    for i, filename in enumerate(os.listdir(input_dir), 1):
        print(f"Started proccessing image: {i}.{filename}")
        # Get current image path and read it
        img_path = os.path.join(input_dir, filename)
        img = cv2.imread(img_path)
        # Segmentation
        human_polygon = segment_human_pixels(img, model_human, confidence_human)
        # Get blurred face version
        blurred_img = blur_face(img, model_face, confidence_face)
        cv2.imwrite(os.path.join(output_dir, filename), blurred_img)
        print('Done')

    print(f'All finished successfully.')