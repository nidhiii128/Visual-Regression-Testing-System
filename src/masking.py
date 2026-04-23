"""
masking.py — Smart masking system for excluding dynamic or known-volatile regions.

Supports two modes:
  1. Manual masks — defined in a YAML config file (per URL, per resolution).
  2. Auto-masks — inferred by running multiple captures and detecting unstable pixels.
"""

import yaml
import numpy as np
import cv2
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

from src.utils import setup_logger, load_image, url_to_slug

logger = setup_logger("masking")


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

class MaskRegion:
    """A rectangular region to mask out during comparison."""

    def __init__(self, x: int, y: int, width: int, height: int, label: str = ""):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.label = label

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        """Return (x1, y1, x2, y2) bounding box."""
        return self.x, self.y, self.x + self.width, self.y + self.height

    def __repr__(self) -> str:
        return f"MaskRegion({self.label!r}: x={self.x}, y={self.y}, w={self.width}, h={self.height})"


# ---------------------------------------------------------------------------
# Manual Masking
# ---------------------------------------------------------------------------

def load_manual_masks(
    masks_file: str,
    url: str,
    resolution: Optional[Tuple[int, int]] = None,
) -> List[MaskRegion]:
    """
    Load per-URL manual mask regions from a YAML file.

    Expected masks.yaml format:
        "https://example.com":
          masks:
            - {x: 100, y: 200, width: 300, height: 50, label: "ad-banner"}
          "1920x1080":
            - {x: 0, y: 0, width: 1920, height: 60, label: "nav-dynamic"}

    Args:
        masks_file: Path to masks YAML file.
        url: The URL to look up.
        resolution: Optional resolution for resolution-specific masks.

    Returns:
        List of MaskRegion objects (may be empty).
    """
    path = Path(masks_file)
    if not path.exists():
        return []

    with open(path) as fh:
        data = yaml.safe_load(fh) or {}

    entry = data.get(url, {})
    regions = []

    # URL-level masks (apply to all resolutions)
    for m in entry.get("masks", []):
        regions.append(MaskRegion(
            x=m["x"], y=m["y"],
            width=m["width"], height=m["height"],
            label=m.get("label", ""),
        ))

    # Resolution-specific masks
    if resolution:
        res_key = f"{resolution[0]}x{resolution[1]}"
        for m in entry.get(res_key, []):
            regions.append(MaskRegion(
                x=m["x"], y=m["y"],
                width=m["width"], height=m["height"],
                label=m.get("label", ""),
            ))

    logger.debug(f"Loaded {len(regions)} manual mask(s) for {url}")
    return regions


# ---------------------------------------------------------------------------
# Auto-Masking
# ---------------------------------------------------------------------------

class AutoMaskDetector:
    """
    Infers unstable / dynamic regions by comparing multiple baseline captures.

    How it works:
        - Load N images captured in separate runs for the same URL+resolution.
        - Compute pixel-level standard deviation across all images.
        - Pixels with high variance are marked as "unstable".
        - Unstable pixel clusters are returned as MaskRegions.
    """

    def __init__(self, config: Dict[str, Any]):
        cfg = config.get("masking", {}).get("auto_mask", {})
        self.enabled: bool = cfg.get("enabled", True)
        self.threshold: float = cfg.get("instability_threshold", 0.05)
        self.runs_required: int = cfg.get("runs_required", 3)

    def detect(self, images: List[np.ndarray]) -> List[MaskRegion]:
        """
        Detect dynamic regions from a list of grayscale/BGR images.

        Args:
            images: List of same-size images captured at different times.

        Returns:
            List of MaskRegion covering high-variance areas.
        """
        if not self.enabled or len(images) < 2:
            return []

        # Normalize to float [0,1] grayscale
        grays = []
        for img in images:
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
            grays.append(g.astype(np.float32) / 255.0)

        # Stack → compute std deviation per pixel
        stack = np.stack(grays, axis=0)
        std_map = np.std(stack, axis=0)

        # Threshold: pixels whose std exceeds threshold are "unstable"
        unstable_mask = (std_map > self.threshold).astype(np.uint8) * 255

        # Morphological dilation to group nearby unstable pixels
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        dilated = cv2.dilate(unstable_mask, kernel, iterations=2)

        # Find contours of unstable regions
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        regions = []
        for i, cnt in enumerate(contours):
            x, y, w, h = cv2.boundingRect(cnt)
            regions.append(MaskRegion(x=x, y=y, width=w, height=h, label=f"auto_{i}"))

        logger.info(f"Auto-masking: detected {len(regions)} dynamic region(s)")
        return regions


# ---------------------------------------------------------------------------
# Mask Application
# ---------------------------------------------------------------------------

def apply_masks(
    image: np.ndarray,
    masks: List[MaskRegion],
    fill_value: int = 127,
) -> np.ndarray:
    """
    Apply masks to an image by filling regions with a neutral gray value.

    Args:
        image: Input image (BGR or grayscale).
        masks: List of MaskRegion objects.
        fill_value: Pixel fill value (default 127 = neutral gray).

    Returns:
        Copy of image with mask regions filled.
    """
    result = image.copy()
    for region in masks:
        x1, y1, x2, y2 = region.bbox
        # Clamp to image bounds
        h, w = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        result[y1:y2, x1:x2] = fill_value
    return result


def visualize_masks(
    image: np.ndarray,
    masks: List[MaskRegion],
    color: Tuple[int, int, int] = (0, 165, 255),
    alpha: float = 0.4,
) -> np.ndarray:
    """
    Draw semi-transparent mask overlays on an image for reporting.

    Args:
        image: Source image.
        masks: Mask regions to visualize.
        color: BGR color for overlay.
        alpha: Transparency (0=transparent, 1=opaque).

    Returns:
        Image with mask overlays.
    """
    vis = image.copy()
    overlay = image.copy()

    for region in masks:
        x1, y1, x2, y2 = region.bbox
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        if region.label:
            cv2.putText(
                overlay, region.label, (x1 + 4, y1 + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
            )

    cv2.addWeighted(overlay, alpha, vis, 1 - alpha, 0, vis)

    # Draw bounding box borders
    for region in masks:
        x1, y1, x2, y2 = region.bbox
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

    return vis


def get_all_masks(
    config: Dict[str, Any],
    url: str,
    resolution: Optional[Tuple[int, int]] = None,
    extra_images: Optional[List[np.ndarray]] = None,
) -> List[MaskRegion]:
    """
    Collect both manual and auto-detected masks for a URL.

    Args:
        config: Parsed config dict.
        url: Target URL.
        resolution: Current screenshot resolution.
        extra_images: Additional images for auto-mask detection.

    Returns:
        Combined list of MaskRegion objects.
    """
    mask_cfg = config.get("masking", {})
    masks_file = mask_cfg.get("masks_file", "masks.yaml")

    # Manual masks
    manual = load_manual_masks(masks_file, url, resolution)

    # Auto masks
    auto_detector = AutoMaskDetector(config)
    auto = auto_detector.detect(extra_images or [])

    all_masks = manual + auto
    logger.info(f"Total masks: {len(manual)} manual + {len(auto)} auto = {len(all_masks)}")
    return all_masks
