'''
Global constants and configuration values for the posecheckpd project.

This module centralizes paths, thresholds, and other settings used across scripts,
making it easy to update and maintain shared configuration.
'''

from pathlib import Path

# --- 1. MODEL PATHS ---
# Path to the YOLOv11 face detection model weights file.
# This model is used to detect human faces in images.
MODEL_FACE_PATH = Path('./yolov11l-face.pt')

# Path to the YOLOv11 human segmentation model weights file.
# This model is used to segment human figures in images for more precise face blurring.
MODEL_HUMAN_PATH = Path('./yolo11x-seg.pt')

# --- 2. CONFIDENCE THRESHOLDS ---
# Minimum confidence score required for the face detection model to consider a detection valid.
# Lower values may result in more false positives; higher values may miss some faces.
CONFIDENCE_FACE = 0.2

# Minimum confidence score required for the human segmentation model to consider a detection valid.
# Adjust this to control the strictness of human segmentation.
CONFIDENCE_HUMAN = 0.2

# --- 3. SUPPORTED IMAGE FORMATS ---
# List of file extensions (in lowercase) that are recognized as valid image files for processing.
# Used to filter files when scanning directories for images.
SUPPORTED_IMAGE_FORMATS = ['.jpg', '.jpeg', '.png']

# --- 4. BLUR PARAMETERS ---
# Standard deviation for the Gaussian blur applied to detected face regions.
# Higher values result in stronger blurring.
BLUR_STD_DEV = 150

# Ratio (0-1) controlling the size of the feathered (smooth) mask around the face.
# Lower values create a larger feathered area for smoother blending.
FEATHERING = 0.1

# Standard deviation for the Gaussian blur applied to the feathering mask.
# Higher values make the mask edges softer.
FEATHER_STD_DEV = 7.5

# Ratio controlling how much to enlarge the detected face bounding box before blurring.
# Useful to ensure the blur covers the entire face and some surrounding area.
ENLARGE_WIDTH = 0.7
ENLARGE_HEIGHT = 0.35

# Size of the elliptical structuring element used for morphological operations (erosion/dilation).
# Affects the shape and area of the blurred region.
FACE_DISTORT = 15

# Number of times to erode the face mask (shrinks the mask).
# Helps refine the mask edges before dilation.
ERODE_ITER = 2

# Number of times to dilate the face mask (expands the mask).
# Helps ensure the blurred region fully covers the face.
DILATE_ITER = 6