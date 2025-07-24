'''
Shared utility functions and helpers for the posecheckpd project.

This module is intended for reusable code such as:
    - File and directory operations
    - Common argument parsing
    - General-purpose helpers
'''

from argparse import ArgumentParser
from pathlib import Path
import os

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

def rename_file(file_name: str, file_addition: str) -> str:
    '''Takes a file name, adds characters before the file suffix.

    Args:
        file_name (str): The original file name.
        file_addition (str): The characters to be added.

    Returns:
        str: The file name with the added text
    '''
    f_root, f_ext = os.path.splitext(file_name)
    f_out = f_root + file_addition + f_ext
    
    return f_out