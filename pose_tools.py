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
from argparse import ArgumentParser

# --- LOCAL IMPORTS ---



def get_spine_img(img: np.ndarray) -> np.ndarray:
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
            print(f'Warning: using keypoint id{id} with score {scores[0, id]:.2f}')
    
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


def get_human_points(img: np.ndarray, model: YOLO, confidence: float) -> np.ndarray:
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
    
    # Ensure points are sorted top-to-bottom based on y-coordinate
    if results:
        results.sort(key=lambda p: p[1])

    return np.array(results)