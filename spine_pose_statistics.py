'''
Simple tool to anonymize faces, detect human contour and spine pose from image directories using:
    1. A pretrained YOLOv11 face model                      (https://github.com/akanametov/yolo-face/tree/dev).
    2. A pretrained spine pose estimator                    (https://github.com/saifkhichi96/spinepose).
    3. A pretrained YOLOv11 human segmentation model        (https://docs.ultralytics.com/models/yolo11/#__tabbed_1_2)

Example usage:
    python spine_pose.py -i ./PD91_2025_02_11 -o ./spine_poses
'''


import os
import cv2
from argparse import ArgumentParser
import numpy as np
from ultralytics import YOLO
from spinepose import SpinePoseEstimator
import warnings
import csv

# CONSTANTS
model_face_path = './yolov11l-face.pt'
CONFIDENCE_FACE = 0.2

model_human_path = './yolo11x-seg.pt'
CONFIDENCE_HUMAN = 0.2


# Suppress the specific ONNXRuntime UserWarning (caused by absence of CUDA)
warnings.filterwarnings("ignore", category=UserWarning, message="Specified provider 'CUDAExecutionProvider' is not in available provider names.*")


# FUNCTION DEFINITIONS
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


def rename_file(file_name: str, file_addition: str) -> str:
    f_root, f_ext = os.path.splitext(file_name)
    f_out = f_root + file_addition + f_ext
    
    return f_out


def write_statistics_report(results: list[dict], output_dir: str) -> None:
    '''Calculates statistics and writes a detailed report to a CSV file.

    Args:
        results (list[dict]): A list of dictionaries, where each dict holds the 
                              data for one processed image.
        output_dir (str): The directory to save the report in.

    Returns:
        None
    '''
    if not results:
        print("No results to generate a report.")
        return

    report_path = os.path.join(output_dir, 'statistics_report.csv')
    
    # --- Part 1: Per-Image Results ---
    # Dynamically generate headers from all possible keys in the results
    headers = sorted(list(set(key for res in results for key in res.keys())))
    
    with open(report_path, 'w', newline='') as f:
        writer = csv.writer(f)
        
        # Section title
        writer.writerow(['Per-Image Results'])
        # Header row
        writer.writerow(headers)
        # Data rows
        for res in results:
            writer.writerow([res.get(h, '') for h in headers])
            
        # --- Part 2: Summary Statistics ---
        writer.writerow([]) # Spacer
        writer.writerow(['Summary Statistics'])
        writer.writerow(['Method', 'Mean Absolute Error (MAE)', 'Root Mean Squared Error (RMSE)', 'Mean Bias Error (MBE)'])
        
        # Identify methods by finding '_error' columns
        error_cols = [h for h in headers if h.endswith('_error')]
        
        for error_col in error_cols:
            method_name = error_col.replace('_error', '')
            # Get all non-empty error values for this method
            errors = [res[error_col] for res in results if error_col in res and res[error_col] != '']
            
            if not errors:
                continue
            
            # Calculate stats
            mae = np.mean(np.abs(errors))
            rmse = np.sqrt(np.mean(np.square(errors)))
            mbe = np.mean(errors)
            
            writer.writerow([method_name, f'{mae:.4f}', f'{rmse:.4f}', f'{mbe:.4f}'])

    print(f"Statistics report saved to {report_path}")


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


def blur_face_old(img: np.ndarray, model: YOLO, confidence: float) -> np.ndarray:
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
            face_polygon = segment_human_pixels(face, model_human, confidence=CONFIDENCE_HUMAN)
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


def enlrage_box(box: tuple[int, int, int, int], amount: float) -> tuple[int, int, int, int]:
    """Enlarges a bounding box by a given percentage from its center.

    Args:
        box (tuple[int, int, int, int]): The input box as (x1, y1, x2, y2).
        amount (float): The amount to enlarge the box by (e.g., 1 for 100%).

    Returns:
        tuple[int, int, int, int]: The coordinates of the new, enlarged box.
    """
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1

    # Calculate enlarged box
    new_x1 = int(x1 - width * amount / 2)
    new_y1 = int(y1 - height * amount / 2)
    new_x2 = int(x2 + width * amount / 2)
    new_y2 = int(y2 + height * amount / 2)

    return new_x1, new_y1, new_x2, new_y2


def blur_faces(img: np.ndarray, model_face: YOLO, model_human: YOLO) -> tuple[np.ndarray, int]:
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

    # --- CONSTANTS --- 
    BLUR_STD_DEV = 150      # controls amount of face blur  [Pixels]
    FEATHERING = 0.1        # controls smoothing mask size  [Pixel ratio]
    FEATHER_STD_DEV = 7.5   # controls smoothing mask blur  [Pixels]
    ENLARGE = 0.75          # controls size of bounding box [Pixel ratio]
    FACE_DISTORT = 15       # controls the shape distortion [Pixels]
    ERODE_ITER = 2          # controls the erode iterations
    DILATE_ITER = 6         # controls the dilate iterations


    for r in results:
        if not r.boxes.xyxy.nelement():
            continue

        for bb in r.boxes.xyxy:
            x1, y1, x2, y2 = enlrage_box(map(int, bb[:4]), ENLARGE)
            
            # Isolate the face region
            face_roi = img_out[y1:y2, x1:x2]
            if face_roi.size == 0:
                continue

            # Segment the person within the face's bounding box for a more precise blur
            face_h, face_w = face_roi.shape[:2]
            face_polygon = segment_human_pixels(face_roi, model_human, confidence=CONFIDENCE_HUMAN)

            # If no person is segmented within the face ROI, skip to the next detected face
            if face_polygon is None:
                continue

            # Create a blank image
            blank_image = np.zeros((face_h, face_w), dtype=np.uint8) # Black background

            # Draw the face polygon onto the image
            cv2.fillPoly(blank_image, face_polygon, 255) # White face

            # Define elliptical structuring element
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (FACE_DISTORT, FACE_DISTORT))

            # Perform Erosion
            eroded_polygon_image = cv2.erode(blank_image, kernel, iterations=ERODE_ITER)

            # Perform Dilation
            dilated_polygon_image = cv2.dilate(eroded_polygon_image, kernel, iterations=DILATE_ITER)
            
            # Find Contours on the opened image
            contours, _ = cv2.findContours(dilated_polygon_image,
                                                cv2.RETR_EXTERNAL,  # Outermost contours
                                                cv2.CHAIN_APPROX_SIMPLE) # Compress segments

            if contours:
                # Get largest area
                polygon_contour = max(contours, key=cv2.contourArea)
            
            # Gaussian kernal is calculated based on standard deviation
            blurred_face = cv2.GaussianBlur(face_roi, (0, 0), BLUR_STD_DEV)
            
            # Create a feathered mask for smooth blending
            mask = np.zeros((face_h, face_w), dtype=np.float32)

            # Create a feathering elipse and fill with 1
            cx, cy = face_w // 2, face_h // 2
            radius_x = int(cx * (1 - FEATHERING))
            radius_y = int(cy * (1 - FEATHERING))
            cv2.ellipse(mask, (cx, cy), (radius_x, radius_y), 0, 0, 360, (1.0), -1)
            
            # Gaussian kernal is calculated based on standard deviation
            feathered_mask = cv2.GaussianBlur(mask, (0, 0), FEATHER_STD_DEV)[:, :, np.newaxis]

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


def detect_spine_pose(img: np.ndarray) -> np.ndarray:
    '''Detects the spine pose and returns the POI image.

    Args:
        img (np.ndarray): The input image for spine pose estimation.

    Returns:
        np.ndarray: The image with the visualized spine pose keypoints.
    '''
    img_out = img.copy()
    # Estimator
    estimator = SpinePoseEstimator(device='cuda')
    bboxes = estimator.detect(img_out)
    keypoints, scores = estimator.estimate(img_out, bboxes)
    visualized = estimator.visualize(img_out, keypoints, scores)

    return visualized


def get_spine_points(img: np.ndarray) -> dict:
    '''Detects the chosen spine points of interest in the provided image.

    Args:
        img (np.ndarray): The input image for spine points estimation.

    Returns:
        dict: 
            Keys: "c7", "l5", "ankles", "ltoe", "rtoe", "lshoulder", "rshoulder"
            Values: np.ndarray [x, y] coordinates.
    '''
    spine_points = {}
    # Constants
    score_minimum = 0.5
    # Estimator
    estimator = SpinePoseEstimator(device='cuda')
    bboxes = estimator.detect(img)
    keypoints, scores = estimator.estimate(img, bboxes)
    
    # Points of interest:
    poi_idxs = [5, 6, 15, 16, 18, 20, 21, 26]
    # Check scores
    for id in poi_idxs:
        if scores[0, id] < score_minimum:
            print(f'Warning: using keypoint with score {scores[0, id]:.2f}')
    
    # Vertebrates
    c7_vertebrate = keypoints[0, 18, :]
    l5_vertebrate = keypoints[0, 26, :]
    # Legs
    left_ankle = keypoints[0, 15, :]
    right_ankle = keypoints[0, 16, :]
    middle_ankles = (left_ankle + right_ankle) / 2
    # Toes
    left_toe =  keypoints[0, 20, :]
    right_toe =  keypoints[0, 21, :]
    # Shoulders
    left_shoulder = keypoints[0, 5, :]
    right_shoulder = keypoints[0, 6, :]

    spine_points = {'c7' : c7_vertebrate, 
                    'l5' : l5_vertebrate,
                    'lankle' : left_ankle,
                    'rankle' : right_ankle,
                    'ankles' : middle_ankles,
                    'ltoe' : left_toe,
                    'rtoe' : right_toe,
                    'lshoulder' : left_shoulder,
                    'rshoulder' : right_shoulder}

    return spine_points


def calculate_pose_angle(top_point: np.ndarray, middle_point: np.ndarray, bottom_point: np.ndarray) -> float:
    '''Finds the angle between the three points of interest

    Args:
        top_point (np.ndarray): The starting point of the first line.
        middle_point (np.ndarray): The end point of the first line and starting point of second line.
        bottom_point (np.ndarray): The end point of the second line.

    Returns:
        float: The acute angle between the two lines in degrees.       
    '''
    vec1 = top_point - middle_point
    vec2 = bottom_point - middle_point
    cos_theta = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
    cos_theta = np.clip(cos_theta, -1.0, 1.0)

    angle_deg = np.degrees(np.arccos(cos_theta))
    angle_deg = 180 - angle_deg if angle_deg > 90 else angle_deg

    return angle_deg


def draw_angle_pose(img: np.ndarray, points: dict, key1: str, key2: str, key3: str) -> tuple[np.ndarray, float]:
    '''Draw the POI and connecting lines on given image.

    Args:
        img (np.ndarray): The input image
        points (dict): Three points on the spine holding an angle.

    Returns:
        np.ndarray: The image with the points, lines ang angle drawn.
    '''
    img_out = img.copy()

    # Convert to int for pixels
    p1 = np.int32(points[key1])
    p2 = np.int32(points[key2])
    p3 = np.int32(points[key3])
    
    # Calculate angle
    angle = calculate_pose_angle(points[key1], points[key2], points[key3])

    # Graphic constants
    red = [0, 0, 255]
    purple = [255, 0, 255]
    line_thickness = 5
    circle_radius = 10

    # Draw connecting lines 
    cv2.line(img_out, p1, p2, purple, line_thickness)
    cv2.line(img_out, p2, p3, purple, line_thickness)
    
    # Draw points
    cv2.circle(img_out, p1, circle_radius, red, -1)
    cv2.circle(img_out, p2, circle_radius, red, -1)
    cv2.circle(img_out, p3, circle_radius, red, -1)

    # Draw text (angle)
    cv2.putText(img_out, f'{angle:.2f}', (p2[0] + 100, p2[1]), cv2.FONT_HERSHEY_SIMPLEX, 5, red, 5)

    return img_out, angle


def segment_human(img: np.ndarray, model: YOLO, confidence: float) -> np.ndarray:
    '''Finds the human countour and segments it out of the image.

    Args:
        img (np.ndarray): The input image for human segmentation.
        model (YOLO): The YOLO model for human segmentation.
        confidence (float): The confidence threshold for human detection.

    Returns:
        np.ndarray: The image with the segmented human contour filled in blue.
    '''
    img_out = img.copy()
    results = model(img_out, conf=confidence, verbose=False)
    for r in results:
        for mask in r.masks.xy:
            points = np.int32([mask])
            cv2.fillPoly(img_out, points, [0, 255, 0])

    return img_out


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


def confirm_side_pose(spine_points: dict) -> bool:
    '''Recieve a confirmation that given image contains a human posing sideways.

    Args:
        spine_points (dict)
    
    Returns:
        bool: True if a side pose detected, False otherwise.
    '''
    # Confirmation
    side_pose = False

    # Constants
    pose_ratio = 0.5 # shoulder width / torso height

    # Unpack
    c7 = spine_points['c7']
    l5 = spine_points['l5']
    left_shoulder = spine_points['lshoulder']
    right_shoulder = spine_points['rshoulder']
    
    # Calculate
    torso_height = np.linalg.norm(abs(c7 - l5))
    shoulder_width = np.linalg.norm(abs(left_shoulder - right_shoulder))
    current_pose_ratio = shoulder_width / torso_height

    # Side pose according to shoulder torso ratio
    if current_pose_ratio < pose_ratio:
        side_pose = True
    else:
        side_pose = False

    return side_pose


def find_pose_orientation(spine_points: dict) -> float:
    '''Get the side pose orientation based on feet direction.

    Args:
        spine_points (dict): The predetected spine points of interest.

    Returns:
        float: Positive if resulting direction is right, negative if left. 
    '''
    # Unpack args
    left_toe = spine_points['ltoe']
    right_toe = spine_points['rtoe']
    ankles = spine_points['ankles']

    toes_x = ((left_toe + right_toe) / 2)[0]
    ankles_x = ankles[0]

    orientation = ankles_x - toes_x
    
    return orientation


def find_closest_point(seg_img: np.ndarray, point: np.ndarray, direction: float) -> np.ndarray:
    '''
    Finds the closest contour point on a segmented image in a given horizontal direction.

    Args:
        seg_img (np.ndarray): The image with a person segmented in green.
        point (np.ndarray): The starting point (e.g., C7 vertebra) as [x, y].
        direction (float): A value indicating the direction to search. 
                           > 0 for right, < 0 for left.

    Returns:
        np.ndarray: The [x, y] coordinates of the closest contour point, or the original
                    point if no suitable contour point is found.
    '''
    # Create a binary mask from the green segmentation
    lower_green = np.array([0, 254, 0])
    upper_green = np.array([0, 255, 0])
    mask = cv2.inRange(seg_img, lower_green, upper_green)

    # Find contours in the mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return point

    # Combine all contour points into a single array
    all_contour_points = np.vstack(contours).squeeze()

    # Filter points based on the specified direction
    px = point[0]
    if direction > 0: # Search to the right
        directional_points = all_contour_points[all_contour_points[:, 0] > px]
    else: # Search to the left
        directional_points = all_contour_points[all_contour_points[:, 0] < px]
    
    if directional_points.size == 0:
        return point # Return original point if no points exist in the given direction

    # Calculate the Euclidean distances from the start point to all directional points
    distances = np.linalg.norm(directional_points - point, axis=1)
    
    # Find the index of the point with the minimum distance
    closest_index = np.argmin(distances)
    
    # Get the closest point
    closest_pt = directional_points[closest_index]

    return closest_pt


def find_green_points(img: np.ndarray) -> np.ndarray:
    
    results = []
    # Constants
    lower_green = np.array([35, 100, 100])
    upper_green = np.array([85, 255, 255])

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_green, upper_green)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    
    for contour in contours:
        m = cv2.moments(contour)
        if m['m00'] == 0: continue # Skip contours with no area
        cx = int(m['m10'] / m['m00'])
        cy = int(m['m01'] / m['m00'])

        results.append([cx, cy])
    
    # MODIFIED: Ensure points are sorted top-to-bottom based on y-coordinate
    if results:
        results.sort(key=lambda p: p[1])

    return np.array(results)


# MAIN
if __name__ == "__main__":
    # Load optional program argument changes or default values
    args = load_args()

    # Load pretrained models
    try:
        model_face = YOLO(model_face_path)
    except Exception:
        print(f'Error: Failed to load model from: {model_face_path}!')
        exit()
    try:
        model_human = YOLO(model_human_path)
    except Exception:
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
    
    # Initialize a list to store results for all images
    all_results_data = []

    for i, filename in enumerate(os.listdir(input_dir), 1):
        print(f"Started proccessing image: {i}.{filename}")
        
        # Initialize a dictionary for the current image's stats
        current_image_data = {'filename': filename}
        # MODIFIED: ground_truth_angle is initialized to None. It will be set later if green points are found.
        ground_truth_angle = None

        # Get current image path and read it
        img_path = os.path.join(input_dir, filename)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Warning: Could not read image {filename}. Skipping.")
            continue
        
        # Get blurred face version
        blurred_img, _ = blur_faces(img, model_face, model_human)
        
        # Get the spine points
        spine_points = get_spine_points(blurred_img)
        # Calculate l5 floor projection
        floor_proj = np.array([spine_points['l5'][0], spine_points['ankles'][1]])
        # Update dict
        spine_points.update({'floor': floor_proj})

        # --- MODIFIED: Ground Truth Detection moved up ---
        # First, try to find green points to establish the ground truth angle for this image.
        green_points_detected = find_green_points(blurred_img)
        green_img1, green_img2 = None, None # Initialize image variables
        if len(green_points_detected) >= 2:
            print("Green ground truth markers detected.")
            # Assume first point is L5 (lower) and second is C7 (higher) after sorting in find_green_points
            green_l5, green_c7 = green_points_detected[0], green_points_detected[1]
            green_floor = np.array([green_l5[0], spine_points['ankles'][1]])
            green_points = {'c7': green_c7, 'l5' : green_l5, 'ankles' : spine_points['ankles'], 'floor' : green_floor}
            
            green_img1, green_ankles_angle = draw_angle_pose(blurred_img, green_points, 'c7', 'l5', 'ankles')
            current_image_data['green_ankles_angle'] = green_ankles_angle
            
            green_img2, green_floor_angle = draw_angle_pose(blurred_img, green_points, 'c7', 'l5', 'floor')
            current_image_data['green_floor_angle'] = green_floor_angle
            
            # This is the new ground truth
            ground_truth_angle = green_floor_angle
            current_image_data['ground_truth_angle'] = ground_truth_angle

        # Confirm image is a side pose
        is_side = confirm_side_pose(spine_points)
        current_image_data['pose_type'] = 'side' if is_side else 'front'

        if is_side:
            print('Side Pose Detected.')
            segmented_human = segment_human(blurred_img, model_human, CONFIDENCE_HUMAN)
            pose_orientation = find_pose_orientation(spine_points)
            closest_point_c7 = find_closest_point(segmented_human, spine_points['c7'], pose_orientation)
            closest_point_l5 = find_closest_point(segmented_human, spine_points['l5'], pose_orientation)
            new_floor = np.array([closest_point_l5[0], spine_points['ankles'][1]])
            closest_point_c7_vec = spine_points['c7'] - closest_point_c7
            equiv_point_l5 = spine_points['l5'] -  closest_point_c7_vec
            equiv_floor = np.array([equiv_point_l5[0], spine_points['ankles'][1]])
            spine_points.update({'newc7': closest_point_c7, 'newl5' : closest_point_l5, 'new_floor' : new_floor, 'equivl5' : equiv_point_l5, 'equiv_floor' : equiv_floor})

            # Calculate angles and errors using the (potentially available) ground_truth_angle
            side_img1, angle = draw_angle_pose(blurred_img, spine_points, 'newc7', 'newl5', 'ankles')
            current_image_data['indep_ankles_angle'] = angle
            if ground_truth_angle is not None: current_image_data['indep_ankles_error'] = angle - ground_truth_angle

            side_img2, angle = draw_angle_pose(blurred_img, spine_points, 'newc7', 'newl5', 'new_floor')
            current_image_data['indep_floor_angle'] = angle
            if ground_truth_angle is not None: current_image_data['indep_floor_error'] = angle - ground_truth_angle

            side_img3, angle = draw_angle_pose(blurred_img, spine_points, 'newc7', 'equivl5', 'ankles')
            current_image_data['equiv_ankles_angle'] = angle
            if ground_truth_angle is not None: current_image_data['equiv_ankles_error'] = angle - ground_truth_angle

            side_img4, angle = draw_angle_pose(blurred_img, spine_points, 'newc7', 'equivl5', 'equiv_floor')
            current_image_data['equiv_floor_angle'] = angle
            if ground_truth_angle is not None: current_image_data['equiv_floor_error'] = angle - ground_truth_angle
            
            # Save Side Pose images
            cv2.imwrite(os.path.join(output_dir, rename_file(filename, 'indep_ankles')), side_img1)
            cv2.imwrite(os.path.join(output_dir, rename_file(filename, 'indep_floor')), side_img2)
            cv2.imwrite(os.path.join(output_dir, rename_file(filename, 'equiv_ankles')), side_img3)
            cv2.imwrite(os.path.join(output_dir, rename_file(filename, 'equiv_floor')), side_img4)

        else: # Front/Back Pose
            print(f'Front/Back Pose Detected')
            out_img1, angle = draw_angle_pose(blurred_img, spine_points, 'c7', 'l5', 'ankles')
            current_image_data['front_ankles_angle'] = angle
            if ground_truth_angle is not None: current_image_data['front_ankles_error'] = angle - ground_truth_angle

            out_img2, angle = draw_angle_pose(blurred_img, spine_points, 'c7', 'l5', 'floor')
            current_image_data['front_floor_angle'] = angle
            if ground_truth_angle is not None: current_image_data['front_floor_error'] = angle - ground_truth_angle
            
            # Save Front/Back Pose images
            cv2.imwrite(os.path.join(output_dir, rename_file(filename, 'front_ankles')), out_img1)
            cv2.imwrite(os.path.join(output_dir, rename_file(filename, 'front_floor')), out_img2)

        # Save the green ground truth images if they were generated
        if green_img1 is not None and green_img2 is not None:
            cv2.imwrite(os.path.join(output_dir, rename_file(filename, 'green_ankles')), green_img1)
            cv2.imwrite(os.path.join(output_dir, rename_file(filename, 'green_floor')), green_img2)
        
        # Append the results from this image to the main list
        all_results_data.append(current_image_data)
        print('Done')

    # Call the function to write the final statistics report
    write_statistics_report(all_results_data, output_dir)
    print(f'All finished and saved successfully to {output_dir}.')