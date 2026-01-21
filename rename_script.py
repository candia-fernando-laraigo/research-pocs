import os
from pathlib import Path

OUT_DIR = Path("./out")


def rename_files_in_directory(source_dir: Path):
    if not source_dir.exists() or not source_dir.is_dir():
        print(f"The directory {source_dir} does not exist or is not a directory.")
        return

    for idx, file_path in enumerate(sorted(source_dir.iterdir())):
        if file_path.is_file():
            new_name = f"{(idx + 1):03d}{file_path.suffix}"
            new_file_path = source_dir / new_name
            os.rename(file_path, new_file_path)
            print(f"Renamed: {file_path.name} -> {new_name}")


if __name__ == "__main__":
    source_directory = OUT_DIR
    rename_files_in_directory(source_directory)
