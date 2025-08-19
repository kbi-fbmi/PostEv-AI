'''A utility to find all folders in a directory, zip each one individually, and then delete the original.'''

import zipfile
from pathlib import Path
from argparse import ArgumentParser
import sys
import shutil

def zip_and_delete_folders(directory: Path, remove: bool = False) -> None:
    """
    Finds all folders in a given directory, zips each one individually.
    Optionally deletes the original folder after a successful zip.

    Args:
        directory (Path): The target directory to search for folders.
        remove (bool): If True, delete each original folder after zipping.
    """
    # Use glob to find all directories in the target directory
    all_folders = [p for p in directory.glob('*') if p.is_dir()]

    if not all_folders:
        print(f"Info: No folders found in '{directory}'.")
        return

    print(f"Found {len(all_folders)} folders to process.")

    for i, folder in enumerate(all_folders, start=1):
        # The zip file will be named after the folder (e.g., my_folder.zip)
        zip_path = directory / f"{folder.name}.zip"
        print(f'\n[{i}/{len(all_folders)}] Processing: {folder.name}')
        print(f"Info: Zipping '{folder.name}' to '{zip_path.name}'")

        try:
            # Create the zip archive
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
                # Use rglob to recursively find all files within the folder
                for file_path in folder.rglob('*'):
                    if file_path.is_file():
                        # arcname determines the path inside the zip.
                        # relative_to(folder) ensures paths are relative to the folder being zipped.
                        # e.g., 'image.png' instead of 'my_folder/image.png'
                        arcname = file_path.relative_to(folder)
                        zf.write(file_path, arcname=arcname)

            if remove:
                # If zipping was successful and --remove is set, delete the original folder
                print(f"Info: Successfully created zip. Deleting original folder '{folder.name}'...")
                shutil.rmtree(folder)
                print('Info: Done')
            else:
                print("Info: Successfully created zip. Original folder kept.")

        except Exception as e:
            print(f"Error: Processing {folder.name} failed: {e}")
            print("Info: The original folder was not deleted due to the error.")

    print(f"\nInfo: All processing complete. ZIP files are saved in {directory}.")

if __name__ == "__main__":
    parser = ArgumentParser(
        description="A utility to find all folders in a directory, zip each one individually, and optionally delete the original."
    )
    parser.add_argument(
        "-d", "--directory",
        type=Path,
        required=True,
        help="The directory containing the folders to be zipped (e.g., your output folder)."
    )
    parser.add_argument(
        "--remove",
        action="store_true",
        help="Delete each original folder after a successful zip."
    )
    args = parser.parse_args()

    if not args.directory.is_dir():
        print(f"Error: The specified path '{args.directory}' is not a valid directory.")
        sys.exit(1)

    zip_and_delete_folders(args.directory, remove=args.remove)