'''
Helper functions and utilities for pose estimation tasks in the posecheckpd project.

This module is intended for reusable code related to:
    - Spine pose detection and analysis
    - Keypoint extraction and processing
    - Pose-related calculations
'''

# --- IMPORTS ---
import cv2
import numpy as np
from ultralytics import YOLO
from spinepose import SpinePoseEstimator

# --- LOCAL IMPORTS ---
from keypoints import Keypoint, Keypoints

# --- FUNCTIONS ---
def get_spine_img(img: np.ndarray) -> np.ndarray:
    '''Detects the spine pose and returns the POI image.

    Args:
        img (np.ndarray): The input image for spine pose estimation.

    Returns:
        np.ndarray: The image with all the spine pose keypoints visualized .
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
        dict: A dictionary containing the detected spine points of interest.
               Each key is a point name, and the value is a Keypoint object.
    '''
    # Constants
    score_minimum = 0.7
    # Estimator
    estimator = SpinePoseEstimator(device='cuda')
    bboxes = estimator.detect(img)
    keypoints, scores = estimator.estimate(img, bboxes)
    
    spine_points = Keypoints(keypoints[0], scores[0]).init_keypoint_dict()
    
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


def get_pose_angle_img(img: np.ndarray, points: dict, key1: str, key2: str, key3: str) -> tuple[np.ndarray, float]:
    '''Draws the angle between three points of interest in the image.
    Args:
        img (np.ndarray): The input image for angle visualization.
        points (dict): A dictionary containing the points of interest.
        key1 (str): The first point key in the points dictionary.
        key2 (str): The second point key in the points dictionary.
        key3 (str): The third point key in the points dictionary.
    Returns:
        tuple: A tuple containing the image with the angle drawn and the calculated angle in degrees.
    '''
    img_out = img.copy()

    # Convert to int for pixels
    p1 = np.int32(points[key1].coords())
    p2 = np.int32(points[key2].coords())
    p3 = np.int32(points[key3].coords())
    
    # Calculate angle
    angle = calculate_pose_angle(points[key1].coords(), points[key2].coords(), points[key3].coords())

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


def get_segmented_human_img(img: np.ndarray, model: YOLO, confidence: float) -> np.ndarray:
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


def get_human_points(img: np.ndarray, model: YOLO, confidence: float) -> np.ndarray | None:
    '''Segments the human pixels in the image and returns a polygon approximation.
 
     Args:
         img (np.ndarray): The input image for human segmentation.
         model (YOLO): The YOLO model for human segmentation.
         confidence (float): The confidence threshold for human detection.
 
     Returns:
-        np.ndarray: The polygon aproximation containing the segmented human.
+        np.ndarray | None: Polygon approximation (Nx2) of the segmented human, or None if not found.
     '''
    img_out = img.copy()
    results = model(img_out, conf=confidence, verbose=False)
    points = None
    for r in results:
        if getattr(r, "masks", None) is None or getattr(r.masks, "xy", None) is None:
            continue
        for mask in r.masks.xy:
            points = np.int32([mask])
            break
    return points


def confirm_side_pose(spine_points: dict[str, 'Keypoint']) -> bool:
    '''Receive a confirmation that the image contains a human posing sideways.
 
     Args:
-        spine_points (dict)
+        spine_points (dict[str, Keypoint]): Detected/derived keypoints.
     
     Returns:
         bool: True if a side pose detected, False otherwise.
     '''
    # Confirmation
    side_pose = False

    # Constants
    pose_ratio = 0.5 # shoulder width / torso height

    # Unpack
    c7 = spine_points['c7'].coords()
    l5 = spine_points['l5'].coords()
    left_shoulder = spine_points['lshoulder'].coords()
    right_shoulder = spine_points['rshoulder'].coords()
    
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
        float: A value indicating the facing direction < 0 for right, > 0 for left.
    '''
    # Unpack args
    left_toe = spine_points['ltoe'].coords()
    right_toe = spine_points['rtoe'].coords()
    ankles = spine_points['middle_ankles'].coords()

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


def find_furthest_point(seg_img: np.ndarray, p1: np.ndarray, p2: np.ndarray, direction: float) -> np.ndarray:
    """
    Finds the contour point on a segmented image that is furthest from a line segment,
    constrained to one side of the line and between the line's endpoints.

    This is designed to find the point of maximum curvature on a person's back.

    Args:
        seg_img (np.ndarray): The image with a person segmented in green.
        p1 (np.ndarray): The first point defining the line (e.g., L5 vertebra) as [x, y].
        p2 (np.ndarray): The second point defining the line (e.g., C7 vertebra) as [x, y].
        direction (float): A value indicating which side of the line to search.
                           The sign determines the side relative to the vector p1->p2.
                           e.g., < 0 for right/above, > 0 for left/below.

    Returns:
        np.ndarray: The [x, y] coordinates of the furthest contour point
                           that meets the criteria. Returns the midpoint of p1 and p2
                           if no suitable point is found.
    """
    # Create a binary mask from the green segmentation
    lower_green = np.array([0, 254, 0])
    upper_green = np.array([0, 255, 0])
    mask = cv2.inRange(seg_img, lower_green, upper_green)

    # Find contours in the mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        # Return None if no contours were detected in the image
        return None

    # Combine all contour points into a single array
    all_contour_points = np.vstack(contours).squeeze()
    
    # Filter points to be between the perpendiculars of p1 and p2
    line_vec = p2 - p1
    point_vecs = all_contour_points - p1
    
    # Project contour points onto the line vector
    line_len_sq = np.dot(line_vec, line_vec)
    
    # t represents the projection's position along the line segment (0=p1, 1=p2)
    t = np.dot(point_vecs, line_vec) / line_len_sq
    
    # Create a mask for points that lie between p1 and p2
    between_mask = (t >= 0) & (t <= 1)

    # Filter points by the specified direction (which side of the line)
    # The sign of the cross product determines which side of the line a point is on.
    cross_products = np.cross(line_vec, point_vecs)
    
    if direction < 0:
        direction_mask = cross_products > 0
    else:
        direction_mask = cross_products < 0

    # Combine masks to get the final set of candidate points
    final_mask = between_mask & direction_mask
    
    candidate_points = all_contour_points[final_mask]
    
    if candidate_points.size == 0:
        # Return None if no points satisfy both conditions
        return (p1 + p2) / 2  # Return the midpoint of p1 and p2 as a fallback

    # Calculate the perpendicular distance for the candidate points only
    candidate_cross_products = cross_products[final_mask]
    distances = np.abs(candidate_cross_products) / np.linalg.norm(line_vec)

    # Find the index of the point with the maximum distance among the candidates
    furthest_candidate_index = np.argmax(distances)

    # Get the coordinates of the furthest point
    furthest_pt = candidate_points[furthest_candidate_index]

    return furthest_pt


# --- STATISTICS ---
def update_statistics(statistics: dict, img_name: str, pose_type : str, spine_points : dict, gt_points : dict, gt_angles : dict) -> None:
    '''Updates the statistics dictionary with the given image data.

    Args:
        statistics (dict): The statistics dictionary to update.
        img_name (str): The name of the image being processed.
        gt_points (dict): The ground truth points from the JSON file.
        gt_angles (dict): The ground truth angles from the JSON file.
        spine_points (dict): The detected spine points of interest.
    '''
    if pose_type == 'F':
        statistics[img_name] = {
            # Pisa
            'Pose' : 'Front',
            'Midpoint feet difference x': float(spine_points['middle_toes'].x - gt_points['Midpoint feet'].x),
            'Midpoint feet difference y': float(spine_points['middle_toes'].y - gt_points['Midpoint feet'].y),
            'Jugulum difference x': float(spine_points['jugulum'].x - gt_points['Jugulum'].x),
            'Jugulum difference y': float(spine_points['jugulum'].y - gt_points['Jugulum'].y),
            'Symphysis difference x': float(spine_points['symphysis'].x - gt_points['Symphysis'].x),
            'Symphysis difference y': float(spine_points['symphysis'].y - gt_points['Symphysis'].y),
            'Pisa angle difference': float(gt_angles['pisa'] - calculate_pose_angle(spine_points['jugulum'].coords(),
                                                                                    spine_points['symphysis'].coords(),
                                                                                    spine_points['middle_toes'].coords()))
            }
    elif pose_type == 'B':
        statistics[img_name] = {
            # Back
            'Pose' : 'Back',
            'Midpoint ankles difference x': float(spine_points['middle_ankles'].x - gt_points['MA'].x),
            'Midpoint ankles difference y': float(spine_points['middle_ankles'].y - gt_points['MA'].y),
            'L5 difference x': float(spine_points['l5'].x - gt_points['L5'].x),
            'L5 difference y': float(spine_points['l5'].y - gt_points['L5'].y),
            'C7 difference x': float(spine_points['c7'].x - gt_points['C1'].x),
            'C7 difference y': float(spine_points['c7'].y - gt_points['C1'].y),
            'Back angle difference': float(gt_angles['back'] - calculate_pose_angle(spine_points['c7'].coords(),
                                                                                    spine_points['l5'].coords(),
                                                                                    spine_points['middle_ankles'].coords()))
            }
    elif pose_type == 'L':
        statistics[img_name] = {
            'Pose' : 'Left',
            # Total CC
            'LM difference x': float(spine_points['lankle'].x - gt_points['LM'].x),
            'LM difference y': float(spine_points['lankle'].y - gt_points['LM'].y),
            'L5 difference x': float(spine_points['l5'].x - gt_points['L5'].x),
            'L5 difference y': float(spine_points['l5'].y - gt_points['L5'].y),
            'C7 difference x': float(spine_points['c7'].x - gt_points['C7'].x),
            'C7 difference y': float(spine_points['c7'].y - gt_points['C7'].y),
            'Total CC angle difference': float(gt_angles.get('TotalCC', 0) - calculate_pose_angle(spine_points['c7'].coords(),
                                                                                    spine_points['l5'].coords(),
                                                                                    spine_points['lankle'].coords())),
            # Upper CC
            'L5 difference x': float(spine_points['l5'].x - gt_points['L5'].x),
            'L5 difference y': float(spine_points['l5'].y - gt_points['L5'].y),
            'Furthest difference x': float(spine_points['furthest'].x - gt_points.get('FC', Keypoint('FC', 0, 0)).x),
            'Furthest difference y': float(spine_points['furthest'].y - gt_points.get('FC', Keypoint('FC', 0, 0)).y),
            'C7 difference x': float(spine_points['c7'].x - gt_points['C7'].x),
            'C7 difference y': float(spine_points['c7'].y - gt_points['C7'].y),
            'Upper CC angle difference': float(gt_angles.get('UpperCC', 0) - calculate_pose_angle(spine_points['c7'].coords(),
                                                                                    spine_points['furthest'].coords(),
                                                                                    spine_points['l5'].coords()))
        }
    if pose_type == 'R':
        statistics[img_name] = {
            'Pose' : 'Right',
            # Total CC
            'LM difference x': float(spine_points['rankle'].x - gt_points['LM'].x),
            'LM difference y': float(spine_points['rankle'].y - gt_points['LM'].y),
            'L5 difference x': float(spine_points['l5'].x - gt_points['L5'].x),
            'L5 difference y': float(spine_points['l5'].y - gt_points['L5'].y),
            'C7 difference x': float(spine_points['c7'].x - gt_points['C7'].x),
            'C7 difference y': float(spine_points['c7'].y - gt_points['C7'].y),
            'Total CC angle difference': float(gt_angles.get('TotalCC', 0) - calculate_pose_angle(spine_points['c7'].coords(),
                                                                                    spine_points['l5'].coords(),
                                                                                    spine_points['rankle'].coords())),
            # Upper CC
            'L5 difference x': float(spine_points['l5'].x - gt_points['L5'].x),
            'L5 difference y': float(spine_points['l5'].y - gt_points['L5'].y),
            'Furthest difference x': float(spine_points['furthest'].x - gt_points.get('FC', Keypoint('FC', 0, 0)).x),
            'Furthest difference y': float(spine_points['furthest'].y - gt_points.get('FC', Keypoint('FC', 0, 0)).y),
            'C7 difference x': float(spine_points['c7'].x - gt_points['C7'].x),
            'C7 difference y': float(spine_points['c7'].y - gt_points['C7'].y),
            'Upper CC angle difference': float(gt_angles.get('UpperCC', 0) - calculate_pose_angle(spine_points['c7'].coords(),
                                                                                    spine_points['furthest'].coords(),
                                                                                    spine_points['l5'].coords()))
        }


def find_green_points(img: np.ndarray) -> np.ndarray:
    '''
    Finds all green points in the image. Was used on images of blender rendered humans
    with green ground truth markers.
    '''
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
    
    # Ensure points are sorted top-to-bottom based on y-coordinate
    if results:
        results.sort(key=lambda p: p[1])

    return np.array(results)

