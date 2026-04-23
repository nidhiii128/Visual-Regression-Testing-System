"""
utils.py — Shared utilities for the Hybrid Machine Vision System.

Provides path management, image I/O, logging setup, URL slugification,
config loading, and common helper functions used across all modules.
"""

import os
import re
import yaml
import logging
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Optional, Tuple, Dict, Any

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logger(name: str = "vision", level: int = logging.INFO) -> logging.Logger:
    """Create and return a named logger with a clean, timestamped format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "[%(asctime)s] %(levelname)s %(name)s — %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


logger = setup_logger()


# ---------------------------------------------------------------------------
# Config Loading
# ---------------------------------------------------------------------------

def load_config(path: str = "config.yaml") -> Dict[str, Any]:
    """
    Load the YAML configuration file.

    Args:
        path: Path to config.yaml (relative or absolute).

    Returns:
        Parsed config dictionary.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path.resolve()}")
    with open(config_path, "r") as fh:
        config = yaml.safe_load(fh)
    logger.debug(f"Config loaded from {config_path.resolve()}")
    return config


# ---------------------------------------------------------------------------
# Directory Management
# ---------------------------------------------------------------------------

def ensure_dirs(config: Dict[str, Any]) -> None:
    """
    Create all required project directories if they don't exist.

    Args:
        config: Parsed config dict containing 'directories' key.
    """
    dirs = config.get("directories", {})
    for key, path in dirs.items():
        Path(path).mkdir(parents=True, exist_ok=True)
    logger.debug("Project directories ensured.")


def get_dir(config: Dict[str, Any], key: str) -> Path:
    """Return the Path for a named directory from config."""
    return Path(config["directories"][key])


# ---------------------------------------------------------------------------
# URL / Filename Helpers
# ---------------------------------------------------------------------------

def url_to_slug(url: str) -> str:
    """
    Convert a URL into a safe filesystem slug.

    Example:
        "https://example.com/page?q=1" → "example_com_page_q_1"
    """
    slug = re.sub(r"https?://", "", url)
    slug = re.sub(r"[^\w]", "_", slug)
    slug = re.sub(r"_+", "_", slug).strip("_")
    return slug[:80]  # cap length


def url_hash(url: str) -> str:
    """Return an 8-char hash of a URL (for disambiguation)."""
    return hashlib.md5(url.encode()).hexdigest()[:8]


def timestamped_filename(prefix: str, ext: str = "png") -> str:
    """
    Build a filename with a timestamp suffix.

    Example: timestamped_filename("diff") → "diff_20240315_143022.png"
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{ts}.{ext}"


def image_path(directory: Path, slug: str, resolution: Optional[Tuple[int, int]] = None, suffix: str = "") -> Path:
    """
    Compute a structured image path.

    Args:
        directory: Target directory Path.
        slug: URL slug.
        resolution: Optional (width, height) tuple.
        suffix: Optional extra suffix (e.g. timestamp).

    Returns:
        Full Path for the image file.
    """
    name = slug
    if resolution:
        name += f"_{resolution[0]}x{resolution[1]}"
    if suffix:
        name += f"_{suffix}"
    return directory / f"{name}.png"


# ---------------------------------------------------------------------------
# Image I/O
# ---------------------------------------------------------------------------

def load_image(path: str | Path, color: bool = True) -> np.ndarray:
    """
    Load an image from disk via OpenCV.

    Args:
        path: Path to image file.
        color: If True, load as BGR; else grayscale.

    Returns:
        numpy array.

    Raises:
        FileNotFoundError: If image doesn't exist.
        ValueError: If OpenCV cannot decode the file.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    flag = cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE
    img = cv2.imread(str(path), flag)
    if img is None:
        raise ValueError(f"OpenCV could not decode image: {path}")
    return img


def save_image(img: np.ndarray, path: str | Path) -> None:
    """
    Save an OpenCV image to disk, creating parent directories as needed.

    Args:
        img: numpy array (BGR or grayscale).
        path: Destination path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    success = cv2.imwrite(str(path), img)
    if not success:
        raise IOError(f"Failed to write image: {path}")
    logger.debug(f"Image saved → {path}")


def resize_to_match(img_a: np.ndarray, img_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Resize img_b to match img_a's dimensions (height, width).

    Returns both images at the same resolution.
    """
    h, w = img_a.shape[:2]
    if img_b.shape[:2] != (h, w):
        img_b = cv2.resize(img_b, (w, h), interpolation=cv2.INTER_LANCZOS4)
    return img_a, img_b


# ---------------------------------------------------------------------------
# Color / Channel Helpers
# ---------------------------------------------------------------------------

def to_gray(img: np.ndarray) -> np.ndarray:
    """Convert BGR image to grayscale. If already grayscale, return as-is."""
    if len(img.shape) == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def to_bgr(img: np.ndarray) -> np.ndarray:
    """Convert grayscale to BGR. If already BGR, return as-is."""
    if len(img.shape) == 3:
        return img
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


# ---------------------------------------------------------------------------
# Miscellaneous
# ---------------------------------------------------------------------------

def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Clamp a float between lo and hi."""
    return max(lo, min(hi, value))


def score_label(score: float, threshold: float) -> str:
    """Return 'PASS' or 'FAIL' based on score vs threshold."""
    return "PASS" if score >= threshold else "FAIL"


def format_resolution(res: list | tuple) -> str:
    """Format a resolution tuple as '1920x1080'."""
    return f"{res[0]}x{res[1]}"


def elapsed_ms(start: datetime) -> float:
    """Return milliseconds elapsed since start."""
    return (datetime.now() - start).total_seconds() * 1000
