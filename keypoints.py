'''
Classes and utilities for representing and managing keypoints in the posecheckpd project.

This module provides:
    - The Keypoint class for individual keypoint representation
    - The Keypoints class for handling collections of keypoints and extracting valuable pose information
'''

# --- IMPORTS ---
import numpy as np
# --- LOCAL IMPORTS ---
from spinepose.metainfo import metainfo

# --- CLASSES ---
class Keypoint:
    """A class representing a single keypoint."""
    
    def __init__(self, name : str, x : float= 0, y : float = 0, score : float = 0.0):
        # Initialize keypoint name
        self.name : str = name
        # Initialize default keypoint coordinates and score
        self.x : float = x
        self.y : float = y
        self.score : float = score

    def coords(self) -> np.ndarray:
        """Returns the coordinates of the keypoint."""
        return np.array([self.x, self.y])
    
    def __repr__(self):
        return f"""Keypoint(
        name: {self.name}
        coords: {self.coords()}
        score: {self.score})"""

        
class Keypoints(Keypoint):  
    '''Container for valuable keypoints produced by the SpinePose model and derived points.'''
 
    def __init__(self, keypoints: np.ndarray, scores: np.ndarray):
         self.keypoints : np.ndarray = keypoints
         self.scores : np.ndarray = scores
         self.keypoints_dict = {}
        
    def init_keypoint_dict(self) -> dict[str, Keypoint]:
        '''Returns a dictionary representation of the default keypoints.'''
        # Initialize a dictionary to hold most valuable keypoints (from spinepose.metainfo metainfo)
        self.keypoints_dict = {
            # C7 vertebra from spine pose model ()
            'c7' : Keypoint('neck', self.keypoints[18, 0], self.keypoints[18, 1], self.scores[18]),
            # L5 vertebra from spine pose model
            'l5' : Keypoint('spine_01', self.keypoints[26, 0], self.keypoints[26, 1], self.scores[26]),
            # Left ankle from spine pose model
            'lankle' : Keypoint('left_ankle', self.keypoints[15, 0], self.keypoints[15, 1], self.scores[15]),
            # Right ankle from spine pose model
            'rankle' : Keypoint('right_ankle', self.keypoints[16, 0], self.keypoints[16, 1], self.scores[16]),
            # Middle ankle point (average of left and right ankles)
            'middle_ankles' : Keypoint('middle_ankles', (self.keypoints[15, 0] + self.keypoints[16, 0]) / 2,
                                       (self.keypoints[15, 1] + self.keypoints[16, 1]) / 2,
                                       (self.scores[15] + self.scores[16]) / 2),
            # Left shoulder from spine pose model
            'lshoulder' : Keypoint('left_shoulder', self.keypoints[5, 0], self.keypoints[5, 1], self.scores[5]),
            # Right shoulder from spine pose model
            'rshoulder' : Keypoint('right_shoulder', self.keypoints[6, 0], self.keypoints[6, 1], self.scores[6]),
            # Middle shoulder point (average of left and right shoulders)
            'middle_shoulders' : Keypoint('middle_shoulders', (self.keypoints[5, 0] + self.keypoints[6, 0]) / 2,
                                          (self.keypoints[5, 1] + self.keypoints[6, 1]) / 2,
                                          (self.scores[5] + self.scores[6]) / 2),
            # Left toe from spine pose model
            'ltoe' : Keypoint('left_big_toe', self.keypoints[20, 0], self.keypoints[20, 1], self.scores[20]),
            # Right toe from spine pose model
            'rtoe' : Keypoint('right_big_toe', self.keypoints[21, 0], self.keypoints[21, 1], self.scores[21]),
            # Middle toe point (average of left and right toes)
            'middle_toes' : Keypoint('middle_toes', (self.keypoints[20, 0] + self.keypoints[21, 0]) / 2,
                                          (self.keypoints[20, 1] + self.keypoints[21, 1]) / 2,
                                          (self.scores[20] + self.scores[21]) / 2),
            # Left hip from spine pose model
            'lhip' : Keypoint('left_hip', self.keypoints[11, 0], self.keypoints[11, 1], self.scores[11]),
            # Right hip from spine pose model
            'rhip' : Keypoint('right_hip', self.keypoints[12, 0], self.keypoints[12, 1], self.scores[12]),
            # Symphysis point (average of left and right hips)
            'symphysis' : Keypoint('symphysis', (self.keypoints[11, 0] + self.keypoints[12, 0]) / 2,
                                          (self.keypoints[11, 1] + self.keypoints[12, 1]) / 2,
                                          (self.scores[11] + self.scores[12]) / 2),
            # Left clavicle from spine pose model
            'lclavicle' : Keypoint('left_clavicle', self.keypoints[33, 0], self.keypoints[33, 1], self.scores[33]),
            # Right clavicle from spine pose model
            'rclavicle' : Keypoint('right_clavicle', self.keypoints[34, 0], self.keypoints[34, 1], self.scores[34]),
            # Jugulum point (average of left and right clavicles)
            'jugulum' : Keypoint('jugulum', (self.keypoints[33, 0] + self.keypoints[34, 0]) / 2,
                                          (self.keypoints[33, 1] + self.keypoints[34, 1]) / 2,
                                          (self.scores[33] + self.scores[34]) / 2),
        }
        return self.keypoints_dict





