'''
Image processing utility functions for the posecheckpd project.

This module is intended for reusable image-related operations such as:
    - Face detection and blurring
    - Human segmentation
    - Image transformations and helpers
'''
# --- IMPORTS ---
import cv2
import numpy as np
from ultralytics import YOLO

# --- LOCAL IMPORTS ---
from constants import (
    CONFIDENCE_FACE,
    CONFIDENCE_HUMAN,
    ENLARGE_WIDTH,
    ENLARGE_HEIGHT,
    BLUR_STD_DEV,
    FEATHERING,
    FEATHER_STD_DEV,
    FACE_DISTORT,
    ERODE_ITER,
    DILATE_ITER
)

# --- FUNCTIONS ---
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


def enlarge_box(box: tuple[int, int, int, int], amount_x: float, amount_y: float) -> tuple[int, int, int, int]:
    """Enlarges a bounding box by a given percentage from its center.

    Args:
        box (tuple[int, int, int, int]): The input box as (x1, y1, x2, y2).
        amount_x (float): The amount to enlarge the box by (e.g., 1 for 100%) in the x direction.
        amount_y (float): The amount to enlarge the box by (e.g., 1 for 100%) in the y direction.

    Returns:
        tuple[int, int, int, int]: The coordinates of the new, enlarged box.
    """
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1

    # Calculate enlarged box
    new_x1 = int(x1 - width * amount_x / 2)
    new_y1 = int(y1 - height * amount_y / 2)
    new_x2 = int(x2 + width * amount_x / 2)
    new_y2 = int(y2 + height * amount_y / 2)

    return new_x1, new_y1, new_x2, new_y2


def polygon_opening(
        polygon: np.ndarray,
        width: int,
        height: int,
        structuring_element_size: int = FACE_DISTORT,
        erosion_iter: int = ERODE_ITER,
        dilation_iter: int = DILATE_ITER
        ) -> np.ndarray:
    '''Applies morphological opening to a polygon to create a smooth contour.
    Args:
        polygon (np.ndarray): The input polygon as a numpy array of points.
        width (int): The width of the image.
        height (int): The height of the image.
        structuring_element_size (int): The size of the structuring element for morphological operations.
        erosion_iter (int): The number of iterations for erosion.
        dilation_iter (int): The number of iterations for dilation.
    Returns:
        np.ndarray: The processed polygon after applying morphological operations.
    '''
    # Create a blank image
    blank_image = np.zeros((height, width), dtype=np.uint8) # Black background

    # Draw the face polygon onto the image
    cv2.fillPoly(blank_image, polygon, 255) # White polygon

    # Define elliptical structuring element
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (structuring_element_size, structuring_element_size))

    # Perform Erosion
    eroded_polygon_image = cv2.erode(blank_image, kernel, erosion_iter)

    # Perform Dilation
    dilated_polygon_image = cv2.dilate(eroded_polygon_image, kernel, dilation_iter)
    
    # Find Contours on the opened image
    contours, _ = cv2.findContours(dilated_polygon_image,
                                        cv2.RETR_EXTERNAL,  # Outermost contours
                                        cv2.CHAIN_APPROX_SIMPLE) # Compress segments

    if contours:
        # Get largest area
        polygon_contour = max(contours, key=cv2.contourArea)
    
    return polygon_contour


def blur_faces(img: np.ndarray,
                model_face: YOLO,
                model_human: YOLO,
                confidence_face: float = CONFIDENCE_FACE,
                confidence_human: float = CONFIDENCE_HUMAN,
                enlarge_x: float = ENLARGE_WIDTH,
                enlarge_y: float = ENLARGE_HEIGHT,
                blur_std_dev: int = BLUR_STD_DEV,
                feathering: float = FEATHERING,
                feather_std_dev: int = FEATHER_STD_DEV
                ) -> tuple[np.ndarray, int]:
    '''Detects faces in an image and applies a smoothly feathered Gaussian blur.

    Args:
        img (np.ndarray): The input image to detect and blur faces in.
        model_face (YOLO): The YOLO face detection model.
        model_human (YOLO): The YOLO human segmentation model.
        confidence_face (float): Confidence threshold for face detection.
        confidence_human (float): Confidence threshold for human segmentation.
        enlarge_x (float): Horizontal enlargement factor for the face bounding box.
        enlarge_y (float): Vertical enlargement factor for the face bounding box.
        blur_std_dev (int): Standard deviation for the Gaussian blur.
        feathering (float): Elliptical mask scale factor relative to the enlarged face box.
        feather_std_dev (int): Standard deviation for feathering the mask edges.
    
    Returns:
        tuple[np.ndarray, int]: (blurred image, number of faces blurred)
    '''
    img_out = img.copy()
    results = model_face(img, confidence_face, verbose=False)
    faces_blurred = 0

    for r in results:
        if not r.boxes.xyxy.nelement():
            continue

        for bb in r.boxes.xyxy:
            x1, y1, x2, y2 = enlarge_box(map(int, bb[:4]), enlarge_x, enlarge_y)

            # Isolate the face region
            face_roi = img_out[y1:y2, x1:x2]
            if face_roi.size == 0:
                continue

            # Segment the person within the face's bounding box for a more precise blur
            face_h, face_w = face_roi.shape[:2]
            face_polygon = segment_human_pixels(face_roi, model_human, confidence_human)

            # If no person is segmented within the face ROI, skip to the next detected face
            if face_polygon is None:
                continue
            
            # Process the polygon to smooth it out
            polygon_contour = polygon_opening(face_polygon, face_w, face_h)

            # Gaussian kernal is calculated based on standard deviation
            blurred_face = cv2.GaussianBlur(face_roi, (0, 0), blur_std_dev)
            
            # Create a feathered mask for smooth blending
            mask = np.zeros((face_h, face_w), dtype=np.float32)

            # Create a feathering elipse and fill with 1
            cx, cy = face_w // 2, face_h // 2
            radius_x = int(cx * (1 - feathering))
            radius_y = int(cy * (1 - feathering))
            cv2.ellipse(mask, (cx, cy), (radius_x, radius_y), 0, 0, 360, (1.0), -1)
            
            # Gaussian kernal is calculated based on standard deviation
            feathered_mask = cv2.GaussianBlur(mask, (0, 0), feather_std_dev)[:, :, np.newaxis]

            # Blend the original and blurred fmodel_faceaces using the feathered mask
            blended_face = (
                blurred_face.astype(np.float32) * feathered_mask +
                face_roi.astype(np.float32) * (1 - feathered_mask)
            ).astype(np.uint8)
                 
            # Apply the blended result only on the segmented part of the person
            for y in range(face_h):
                for x in range(face_w):
                    # Check if the pixel is inside the segmented polygon
                    if cv2.pointPolygonTest(polygon_contour, (x, y), False) >= 0:
                        img_out[y1 + y, x1 + x] = blended_face[y, x]
            
            faces_blurred += 1

    return img_out, faces_blurred