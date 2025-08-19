'''
Shared utility functions and helpers for the posecheckpd project.

This module is intended for reusable code such as:
    - File and directory operations
    - Common argument parsing
    - General-purpose helpers
'''
# --- IMPORTS ---
import numpy as np
from argparse import ArgumentParser, Namespace
from pathlib import Path
import json
# --- LOCAL IMPORTS ---
from keypoints import Keypoint, Keypoints


# --- FUNCTIONS ---
def load_args() -> Namespace:
    '''Loads and parses command-line arguments for input and output directories.

    Args:
        None

    Returns:
        argparse.Namespace: An object containing the parsed command-line arguments.
    '''
    parser = ArgumentParser(description="posecheckpd tools: facial blurring and spine pose processing.")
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
        '--ground-truth-mode',
        action='store_true',
        dest='ground_truth',
        help='Enable ground truth mode to compare with ground truth JSON annotations',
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
    '''Returns the last letter of the file name (before the suffix), used as the pose code (F, B, L, R).

    Args:
        file_name (str): The name of the file.

    Returns:
        str: The file type (extension) of the file.
    '''
    p = Path(file_name)
    return p.stem[-1]


def load_pose_json(json_path: str | Path) -> tuple[dict[str, Keypoint], dict[str, float]]:
    '''Loads pose data from a JSON file and extracts points and angles.
    Args:
        json_path (str | Path): The path to the JSON file containing pose data.
    Returns:
        tuple:
            - points (dict[str, Keypoint]): Keypoints by name with approximate score placeholder.
            - angles (dict[str, float]): Angle values by angle type.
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

def generate_app_json(
     image_path: Path,
     pose_type: str,
    spine_points: dict[str, Keypoint],
    calculated_angles: dict[str, float],
     output_json_path: Path
 ) -> bool:
    """
    Generates a JSON file compatible with the web app from pose estimation results.
    Args:
        image_path (Path): Path to the original image.
        pose_type (str): One of {'F','B','L','R'} indicating standardized pose.
        spine_points (dict[str, Keypoint]): Detected or derived keypoints used by the app.
        calculated_angles (dict[str, float]): Calculated angles keyed by angle type name.
        output_json_path (Path): Path to save the generated JSON file.
    Returns:
        bool: True if the JSON file was generated successfully, False otherwise.
    """
    retVal = False
    # Complete template based on a example.json
    # This contains the full static definitions the app needs.
    template = {
      "angle": {
        "points": [
          {"x": None, "y": None, "info": "LM"},
          {"x": None, "y": None, "info": "L5"},
          {"x": None, "y": None, "info": "C7"},
          {"x": None, "y": None, "info": "FC"},
          {"x": None, "y": None, "info": "Midpoint feet"},
          {"x": None, "y": None, "info": "Symphysis"},
          {"x": None, "y": None, "info": "Jugulum"},
          {"x": None, "y": None, "info": "C1"},
          {"x": None, "y": None, "info": "L5"},
          {"x": None, "y": None, "info": "MA"},
          {"x": None, "y": None, "info": "C7"}
        ],
        "totalCC": {
          "type": "totalCC",
          "Connections": [{"startIndex":0,"endIndex":1,"startOverlap":0,"endOverlap":20},{"startIndex":1,"endIndex":2,"startOverlap":0,"endOverlap":0}],
          "ShownedAngles": [{"connectionA":{"index":0,"where":"end"},"connectionB":{"index":1,"where":"start"}}]
        },
        "upperCC": {
          "type": "upperCC",
          "Connections": [{"startIndex":1,"endIndex":3,"startOverlap":0,"endOverlap":20},{"startIndex":3,"endIndex":2,"startOverlap":0,"endOverlap":0},{"startIndex":1,"endIndex":2,"startOverlap":0,"endOverlap":0}],
          "ShownedAngles": [{"connectionA":{"index":0,"where":"end"},"connectionB":{"index":1,"where":"start"}}],
          "ParalelLines": [{"point":3,"connection":2}]
        },
        "pisa": {
          "type": "pisa",
          "Connections": [{"startIndex":4,"endIndex":5,"startOverlap":0,"endOverlap":20},{"startIndex":5,"endIndex":6,"startOverlap":0,"endOverlap":0}],
          "ShownedAngles": [{"connectionA":{"index":0,"where":"end"},"connectionB":{"index":1,"where":"start"}}]
        },
        "back": {
          "type": "back",
          "Connections": [{"startIndex":7,"endIndex":8,"startOverlap":0,"endOverlap":0},{"startIndex":8,"endIndex":9,"startOverlap":0,"endOverlap":0}],
          "ShownedAngles": [{"connectionA":{"index":0,"where":"end"},"connectionB":{"index":1,"where":"start"}}]
        },
        "filename": ""
      },
      "filename": "",
      "isFlipped": False,
      "usedAngle": {},
      "lastSelectedAngleTool": "",
      "originalPath": "",
      "angleValues": []
    }


    # Populate the JSON data
    # 1. Update file paths
    template["filename"] = image_path.name
    template["angle"]["filename"] = image_path.name
    #template["originalPath"] = image_path.name

    # 2. Update points based on pose type
    # Left
    if pose_type == 'L':
        # LM
        template["angle"]["points"][0]["x"] = spine_points['lankle'].x
        template["angle"]["points"][0]["y"] = spine_points['lankle'].y
        # L5
        template["angle"]["points"][1]["x"] = spine_points['equivl5'].x
        template["angle"]["points"][1]["y"] = spine_points['equivl5'].y
        # C7
        template["angle"]["points"][2]["x"] = spine_points['newc7'].x
        template["angle"]["points"][2]["y"] = spine_points['newc7'].y
        # FC
        template["angle"]["points"][3]["x"] = spine_points['furthest'].x
        template["angle"]["points"][3]["y"] = spine_points['furthest'].y
    # Right
    elif pose_type == 'R':
        # LM
        template["angle"]["points"][0]["x"] = spine_points['rankle'].x
        template["angle"]["points"][0]["y"] = spine_points['rankle'].y
        # L5
        template["angle"]["points"][1]["x"] = spine_points['equivl5'].x
        template["angle"]["points"][1]["y"] = spine_points['equivl5'].y
        # C7
        template["angle"]["points"][2]["x"] = spine_points['newc7'].x
        template["angle"]["points"][2]["y"] = spine_points['newc7'].y
        # FC
        template["angle"]["points"][3]["x"] = spine_points['furthest'].x
        template["angle"]["points"][3]["y"] = spine_points['furthest'].y
    # Front
    elif pose_type == 'F':
        # Midpoint feet
        template["angle"]["points"][4]["x"] = spine_points['middle_toes'].x
        template["angle"]["points"][4]["y"] = spine_points['middle_toes'].y
        # Symphysis
        template["angle"]["points"][5]["x"] = spine_points['symphysis'].x
        template["angle"]["points"][5]["y"] = spine_points['symphysis'].y
        # Jugulum
        template["angle"]["points"][6]["x"] = spine_points['jugulum'].x
        template["angle"]["points"][6]["y"] = spine_points['jugulum'].y
    # Back
    elif pose_type == 'B':
        # C1
        template["angle"]["points"][7]["x"] = spine_points['c7'].x
        template["angle"]["points"][7]["y"] = spine_points['c7'].y
        # L5
        template["angle"]["points"][8]["x"] = spine_points['l5'].x
        template["angle"]["points"][8]["y"] = spine_points['l5'].y
        # MA
        template["angle"]["points"][9]["x"] = spine_points['middle_ankles'].x
        template["angle"]["points"][9]["y"] = spine_points['middle_ankles'].y

    # 3. Update calculated angles and used angles
    angle_vertex_map = {
        "pisa": "symphysis",
        "totalCC": "l5",
        "upperCC": "furthest",
        "back": "l5"
    }
    for angle_name, angle_value in calculated_angles.items():
        template["usedAngle"][angle_name] = True
        vertex_key = angle_vertex_map.get(angle_name)
        
        if vertex_key and vertex_key in spine_points:
            vertex_point = spine_points[vertex_key]
            template["angleValues"].append({
                "type": angle_name,
                "value": {
                    "x": vertex_point.x,
                    "y": vertex_point.y,
                    "angle": angle_value
                }
            })
    
    if calculated_angles:
        template["lastSelectedAngleTool"] = "upperCC" if pose_type in ['L', 'R'] else "pisa" if pose_type == 'F' else "back"

    # --- Save the final JSON file ---
    with open(output_json_path, 'w') as f:
        json.dump(template, f, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else o)

    # Return True to indicate success
    retVal = True
    return retVal
