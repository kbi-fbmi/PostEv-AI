'''
Shared utility functions and helpers for the posecheckpd project.

This module is intended for reusable code such as:
    - File and directory operations
    - Common argument parsing
    - General-purpose helpers
'''
# --- IMPORTS ---
from argparse import ArgumentParser
from pathlib import Path
import json
# --- LOCAL IMPORTS ---
from keypoints import Keypoint, Keypoints


# --- FUNCTIONS ---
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
    parser.add_argument(
        '-gt',
        '--ground-truth',
        type=bool,
        help='Enable ground truth mode to compare with GT data.',
        required=False,
        default=False
    )

    return parser.parse_args()


def rename_file(file_name: str, file_addition: str) -> str:
    '''Takes a file name, adds characters before the file suffix.

    Args:
        file_name (str): The original file name.
        file_addition (str): The characters to be added.

    Returns:
        str: The file name with the added text
    '''
    p = Path(file_name)
    new_file_name = p.stem + file_addition + p.suffix
    
    return new_file_name


def rename_file_path(file_path: str | Path, file_addition: str) -> str:
    '''Takes a file path, adds characters before the file suffix, and returns the full new path.

    Args:
        file_path (str | Path): The original file path.
        file_addition (str): The characters to be added.

    Returns:
        str: The full file path with the added text in the file name.
    '''
    p = Path(file_path)
    new_name = p.stem + file_addition + p.suffix
    new_path = p.parent / new_name
    
    return str(new_path)


def read_file_name_last_char(file_name: str) -> str:
    '''Returns the last letter of the file name (before the suffix).

    Args:
        file_name (str): The name of the file.

    Returns:
        str: The file type (extension) of the file.
    '''
    p = Path(file_name)
    return p.stem[-1]

def load_pose_json(json_path: str | Path) -> tuple[dict, dict]:
    '''Loads pose data from a JSON file and extracts points and angles.
    Args:
        json_path (str | Path): The path to the JSON file containing pose data.
    Returns:
        tuple: A tuple containing:
            - points (dict): A dictionary of keypoints with their coordinates and scores.
            - angles (dict): A dictionary of angles with their values.
    '''
    with open(json_path, 'r') as f:
        data = json.load(f)

    # Extract points
    points = {}
    if "angle" in data and "points" in data["angle"]:
        for point in data['angle']["points"]:
            if point["x"] == None and point["y"] == None:
                continue
            else:
                points[point["info"]] = Keypoint(
                    name = point["info"],
                    x = point["x"],
                    y = point["y"],
                    score = 10
                )

    # Extract angles
    angles = {}
    if "angleValues" in data:
        for angle_entry in data["angleValues"]:
            angle_type = angle_entry.get("type")
            angle_value = angle_entry.get("value", {}).get("angle")
            if angle_type and angle_value is not None:
                angles[angle_type] = angle_value

    return points, angles

