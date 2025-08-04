'''A utility to find all folders starting with 'PD' in a directory and zip each one individually.'''

import zipfile
from pathlib import Path
from argparse import ArgumentParser
import sys

def zip_pd_folders(directory: Path):
    """
    Finds all folders starting with 'PD' in a given directory and zips each one individually.

    Args:
        directory (Path): The target directory to search for 'PD' folders.
    """
    # Use glob to find all directories matching the pattern 'PD*'
    pd_folders = [p for p in directory.glob('PD*') if p.is_dir()]

    if not pd_folders:
        print(f"Info: No folders starting with 'PD' found in '{directory}'.")
        return

    print(f"Found {len(pd_folders)} 'PD' folders to zip.")

    for i, folder in enumerate(pd_folders, start=1):
        # The zip file will be named after the folder (e.g., PD01.zip) and saved in the same directory.
        zip_path = directory / f"{folder.name}.zip"
        print(f'\n[{i}/{len(pd_folders)}] Processing: {folder.name}')
        print(f"Info: Zipping '{folder.name}' to '{zip_path.name}'")

        try:
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
                # Use rglob to recursively find all files within the folder
                for file_path in folder.rglob('*'):
                    if file_path.is_file():
                        arcname = file_path.relative_to(directory)
                        zf.write(file_path, arcname=arcname)
        except Exception as e:
            print(f"Error: Zipping {folder.name}: {e}")
        print('Info: Done')
    print(f"\nInfo: All zipping complete and saved to {directory}.")

if __name__ == "__main__":
    parser = ArgumentParser(
        description="A utility to find all folders starting with 'PD' in a directory and zip each one individually."
    )
    parser.add_argument(
        "-d", "--directory",
        type=Path,
        required=True,
        help="The directory containing the 'PD*' folders to be zipped (e.g., your output folder)."
    )
    args = parser.parse_args()

    if not args.directory.is_dir():
        print(f"Error: The specified path '{args.directory}' is not a valid directory.")
        sys.exit(1)

    zip_pd_folders(args.directory)