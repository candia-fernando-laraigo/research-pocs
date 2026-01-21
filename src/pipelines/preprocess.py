from pathlib import Path
from typing import Union

from PIL import Image, ImageOps


def load_image(image_source: Union[str, Path, Image.Image]) -> Image.Image:
    """
    Loads an image, handles EXIF orientation, and converts it to RGB.

    Args:
        image_source: File path (str or Path) or an existing PIL Image.

    Returns:
        A PIL Image in RGB mode with correct orientation.
    """
    if isinstance(image_source, (str, Path)):
        img = Image.open(image_source)
    elif isinstance(image_source, Image.Image):
        img = image_source
    else:
        raise TypeError(
            f"Expected image_source to be str, Path, or PIL.Image, got {type(image_source)}"
        )

    # Handle EXIF orientation tag (e.g. from phone cameras)
    img = ImageOps.exif_transpose(img)

    # Ensure 3-channel RGB
    if img.mode != "RGB":
        img = img.convert("RGB")

    return img
