"""
classifier.py — Change Classification Engine.

Analyses detected difference regions and classifies each into one of:
  - layout_shift    : Large structural displacement of elements
  - missing_element : Content in baseline absent from test
  - new_element     : Content in test absent from baseline
  - color_change    : Hue/brightness shift with retained structure
  - text_change     : Difference in a text-like (high aspect ratio) region
  - unknown         : Does not fit any heuristic cleanly
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any, Optional

from src.utils import setup_logger, to_gray

logger = setup_logger("classifier")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class DiffRegion:
    """Represents a single detected difference region."""
    bbox: Tuple[int, int, int, int]   # (x1, y1, x2, y2)
    area: int
    classification: str = "unknown"
    confidence: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height if self.height > 0 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bbox": list(self.bbox),
            "area": self.area,
            "width": self.width,
            "height": self.height,
            "aspect_ratio": round(self.aspect_ratio, 2),
            "classification": self.classification,
            "confidence": round(self.confidence, 3),
            "metadata": self.metadata,
        }


# ---------------------------------------------------------------------------
# Region Detection
# ---------------------------------------------------------------------------

def detect_diff_regions(
    diff_map: np.ndarray,
    min_area: int = 200,
) -> List[DiffRegion]:
    """
    Find contiguous difference regions in a binary difference image.

    Args:
        diff_map: Grayscale difference image (values 0–255).
        min_area: Ignore regions smaller than this (pixels²).

    Returns:
        List of DiffRegion objects sorted by area descending.
    """
    # Threshold
    _, binary = cv2.threshold(diff_map, 25, 255, cv2.THRESH_BINARY)

    # Morphological closing to merge nearby differences
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Find contours
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    regions = []
    for cnt in contours:
        area = int(cv2.contourArea(cnt))
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        regions.append(DiffRegion(
            bbox=(x, y, x + w, y + h),
            area=area,
        ))

    regions.sort(key=lambda r: r.area, reverse=True)
    logger.debug(f"Detected {len(regions)} difference region(s) (min_area={min_area})")
    return regions


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

class ChangeClassifier:
    """
    Classifies each difference region into a semantic category using
    heuristics derived from pixel intensities, spatial features, and
    region geometry.

    Usage:
        clf = ChangeClassifier(config)
        regions = clf.classify(baseline, test, diff_map)
    """

    def __init__(self, config: Dict[str, Any]):
        cfg = config.get("classification", {})
        self.layout_area_ratio: float = cfg.get("layout_shift_area_ratio", 0.15)
        self.color_ssim_thresh: float = cfg.get("color_change_ssim_threshold", 0.90)
        self.text_min_aspect: float = cfg.get("text_region_min_aspect", 3.0)

    def classify(
        self,
        baseline: np.ndarray,
        test: np.ndarray,
        diff_map: np.ndarray,
    ) -> List[DiffRegion]:
        """
        Detect and classify all difference regions.

        Args:
            baseline: Reference (BGR) image.
            test: Test (BGR) image (same size as baseline).
            diff_map: Grayscale absolute difference image.

        Returns:
            List of classified DiffRegion objects.
        """
        total_pixels = baseline.shape[0] * baseline.shape[1]
        regions = detect_diff_regions(diff_map)

        for region in regions:
            region.classification, region.confidence = self._classify_region(
                region, baseline, test, total_pixels
            )

        # Summarise
        counts: Dict[str, int] = {}
        for r in regions:
            counts[r.classification] = counts.get(r.classification, 0) + 1
        logger.info(f"Classification summary: {counts}")

        return regions

    def _classify_region(
        self,
        region: DiffRegion,
        baseline: np.ndarray,
        test: np.ndarray,
        total_pixels: int,
    ) -> Tuple[str, float]:
        """
        Apply heuristics to classify a single DiffRegion.

        Returns:
            (classification_label, confidence_score)
        """
        x1, y1, x2, y2 = region.bbox

        # Crop patches from each image
        patch_base = baseline[y1:y2, x1:x2]
        patch_test = test[y1:y2, x1:x2]

        if patch_base.size == 0 or patch_test.size == 0:
            return "unknown", 0.0

        # ── Heuristic 1: Missing / New element ──────────────────────────────
        mean_base = float(cv2.mean(to_gray(patch_base))[0])
        mean_test = float(cv2.mean(to_gray(patch_test))[0])

        # A very dark patch in baseline + bright in test → new element (and vice versa)
        brightness_delta = abs(mean_base - mean_test)
        if brightness_delta > 80:
            if mean_base > mean_test:
                return "missing_element", min(brightness_delta / 200.0, 0.99)
            else:
                return "new_element", min(brightness_delta / 200.0, 0.99)

        # ── Heuristic 2: Layout shift ────────────────────────────────────────
        area_ratio = region.area / total_pixels
        if area_ratio >= self.layout_area_ratio:
            return "layout_shift", min(area_ratio / 0.30, 0.95)

        # ── Heuristic 3: Text-region change ─────────────────────────────────
        if region.aspect_ratio >= self.text_min_aspect or (
            region.width > 100 and region.height < 40
        ):
            # Look for horizontal edge dominance (text-like)
            edges_base = cv2.Canny(to_gray(patch_base), 50, 150)
            horizontal_density = self._horizontal_edge_density(edges_base)
            if horizontal_density > 0.15:
                return "text_change", min(horizontal_density * 4, 0.90)

        # ── Heuristic 4: Colour change ───────────────────────────────────────
        color_diff = self._color_channel_diff(patch_base, patch_test)
        structural_similarity = self._fast_structural_similarity(
            to_gray(patch_base), to_gray(patch_test)
        )
        if structural_similarity > self.color_ssim_thresh and color_diff > 15:
            return "color_change", min(color_diff / 80.0, 0.95)

        # ── Fallback ─────────────────────────────────────────────────────────
        return "unknown", 0.3

    # ── Helper methods ───────────────────────────────────────────────────────

    @staticmethod
    def _horizontal_edge_density(edge_map: np.ndarray) -> float:
        """Fraction of rows that have a significant horizontal edge run."""
        if edge_map.size == 0:
            return 0.0
        h, w = edge_map.shape
        count = 0
        for row in edge_map:
            if row.sum() / 255 > w * 0.05:
                count += 1
        return count / h if h > 0 else 0.0

    @staticmethod
    def _color_channel_diff(patch_a: np.ndarray, patch_b: np.ndarray) -> float:
        """Mean absolute difference in the HSV hue channel."""
        if patch_a.size == 0 or patch_b.size == 0:
            return 0.0
        try:
            hsv_a = cv2.cvtColor(patch_a, cv2.COLOR_BGR2HSV)
            hsv_b = cv2.cvtColor(patch_b, cv2.COLOR_BGR2HSV)
            hue_diff = np.abs(hsv_a[:, :, 0].astype(float) - hsv_b[:, :, 0].astype(float))
            return float(hue_diff.mean())
        except Exception:
            return 0.0

    @staticmethod
    def _fast_structural_similarity(gray_a: np.ndarray, gray_b: np.ndarray) -> float:
        """
        Lightweight NCC-based structural similarity proxy
        (avoids importing skimage inside a tight loop).
        """
        if gray_a.size == 0 or gray_b.size == 0:
            return 0.0
        a = gray_a.astype(np.float32)
        b = gray_b.astype(np.float32)
        mu_a, mu_b = a.mean(), b.mean()
        std_a, std_b = a.std(), b.std()
        if std_a < 1e-6 or std_b < 1e-6:
            return 1.0 if abs(mu_a - mu_b) < 5 else 0.0
        ncc = float(np.mean((a - mu_a) * (b - mu_b)) / (std_a * std_b))
        return max(0.0, min(ncc, 1.0))


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

CLASSIFICATION_COLORS = {
    "layout_shift":    (0, 0, 255),    # Red
    "missing_element": (0, 128, 255),  # Orange
    "new_element":     (0, 255, 128),  # Green
    "color_change":    (255, 0, 200),  # Magenta
    "text_change":     (255, 200, 0),  # Cyan-yellow
    "unknown":         (180, 180, 180),# Gray
}


def draw_classified_regions(
    image: np.ndarray,
    regions: List[DiffRegion],
    alpha: float = 0.25,
) -> np.ndarray:
    """
    Draw semi-transparent bounding boxes with classification labels.

    Args:
        image: Source BGR image.
        regions: Classified DiffRegion objects.
        alpha: Overlay transparency.

    Returns:
        Annotated BGR image.
    """
    vis = image.copy()
    overlay = image.copy()

    for region in regions:
        color = CLASSIFICATION_COLORS.get(region.classification, (180, 180, 180))
        x1, y1, x2, y2 = region.bbox

        # Fill
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(overlay, alpha, vis, 1 - alpha, 0, vis)
        overlay = vis.copy()

        # Border
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

        # Label
        label = f"{region.classification} ({region.confidence:.0%})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        bg_y1 = max(0, y1 - th - 6)
        cv2.rectangle(vis, (x1, bg_y1), (x1 + tw + 6, y1), color, -1)
        cv2.putText(
            vis, label, (x1 + 3, y1 - 3),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA,
        )

    return vis
