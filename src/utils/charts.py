from typing import Any
from collections.abc import Iterable
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import numpy as np
import torch
from PIL import Image


def _to_numpy(data: Any) -> np.ndarray:
    if isinstance(data, torch.Tensor):
        return data.detach().cpu().numpy()
    if isinstance(data, (list, tuple)):
        return np.asarray(data)
    return data


def _ensure_pil(image: np.ndarray | Image.Image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image
    if isinstance(image, np.ndarray):
        return Image.fromarray(image)
    raise TypeError(f"Expected PIL.Image or numpy.ndarray, got {type(image)}")


def draw_boxes(
    image: Image.Image,
    boxes: Any,
    labels: list[str] | None = None,
    scores: Iterable[float] | None = None,
    score_threshold: float = 0.0,
    normalized: bool = False,
    figsize: tuple[int, int] = (12, 8),
) -> tuple[Figure, Axes]:
    pil_img = _ensure_pil(image).convert("RGB")
    width, height = pil_img.size

    # Handle composite result objects (YOLO, Transformers)
    if isinstance(boxes, list) and len(boxes) > 0:
        first_item = boxes[0]
        # Detect Ultralytics Results object (has .boxes attribute)
        if hasattr(first_item, "boxes") and hasattr(first_item.boxes, "xyxy"):
            if len(boxes) > 1:
                print(
                    "Warning: draw_boxes received multiple results but can only draw on one image. Using the first result."
                )

            res = first_item
            boxes = res.boxes.xyxy
            if scores is None and hasattr(res.boxes, "conf"):
                scores = res.boxes.conf

            # Optional: Extract labels if not provided
            if labels is None and hasattr(res.boxes, "cls") and hasattr(res, "names"):
                cls_ids = res.boxes.cls.cpu().numpy().astype(int)
                labels = [res.names[i] for i in cls_ids]

        # Detect Transformers results (list of dicts with 'boxes')
        elif isinstance(first_item, dict) and "boxes" in first_item:
            if len(boxes) > 1:
                print(
                    "Warning: draw_boxes received multiple results but can only draw on one image. Using the first result."
                )

            res = first_item
            boxes = res["boxes"]
            if scores is None and "scores" in res:
                scores = res["scores"]

            # Optional: Extract labels from dict if available and not provided
            if labels is None and "labels" in res:
                labels = res["labels"]

    # Uniform input processing
    boxes_np = _to_numpy(boxes)
    if boxes_np.ndim == 1:
        boxes_np = boxes_np[None, :]

    scores_np = _to_numpy(scores) if scores is not None else None

    # Filter based on score threshold
    if scores_np is not None:
        keep = scores_np >= score_threshold
        boxes_np = boxes_np[keep]
        scores_np = scores_np[keep]
        if labels is not None:
            labels_list = list(labels)
            labels = [
                labels_list[i] for i, k in enumerate(keep) if k and i < len(labels_list)
            ]

    # If no boxes remain (or were empty to start), return clean image
    if len(boxes_np) == 0:
        fig, ax = plt.subplots(figsize=figsize)
        ax.imshow(pil_img)
        ax.axis("off")
        return fig, ax

    # Prepare coordinates (De-normalize and Clamp)
    if normalized:
        boxes_np = boxes_np.copy()
        boxes_np[:, [0, 2]] *= width
        boxes_np[:, [1, 3]] *= height

    # Clamp coordinates to image bounds
    np.clip(boxes_np[:, 0], 0, width, out=boxes_np[:, 0])
    np.clip(boxes_np[:, 2], 0, width, out=boxes_np[:, 2])
    np.clip(boxes_np[:, 1], 0, height, out=boxes_np[:, 1])
    np.clip(boxes_np[:, 3], 0, height, out=boxes_np[:, 3])

    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(pil_img)

    for i, box in enumerate(boxes_np):
        xmin, ymin, xmax, ymax = box
        rect_w = xmax - xmin
        rect_h = ymax - ymin

        # Draw box
        rect = patches.Rectangle(
            (xmin, ymin), rect_w, rect_h, linewidth=2, edgecolor="red", facecolor="none"
        )
        ax.add_patch(rect)

        # Draw label and score
        label_text = ""
        if labels and i < len(labels) and labels[i]:
            label_text += str(labels[i])
        if scores_np is not None:
            sep = ": " if label_text else ""
            label_text += f"{sep}{scores_np[i]:.2f}"

        if label_text:
            ax.text(
                xmin,
                max(ymin - 5, 0),
                label_text,
                color="white",
                fontsize=10,
                bbox=dict(facecolor="red", alpha=0.5, edgecolor="none", pad=1),
            )

    ax.axis("off")
    return fig, ax
