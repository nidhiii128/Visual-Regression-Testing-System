"""
features.py — Feature extraction and matching pipeline.

Implements Stage 2 (ORB/SIFT feature matching) and
Stage 3 (Canny edge analysis) of the hybrid comparison engine.
"""

import cv2
import numpy as np
from typing import Dict, Any, Tuple, List, Optional

from src.utils import setup_logger, to_gray, clamp

logger = setup_logger("features")


# ---------------------------------------------------------------------------
# Stage 2: Feature Matching (ORB / SIFT)
# ---------------------------------------------------------------------------

class FeatureMatcher:
    """
    Extracts keypoints from two images and computes a similarity score
    based on the ratio of good matches to total detected keypoints.

    Supports ORB (fast, free) and SIFT (more robust, requires opencv-contrib).

    Usage:
        fm = FeatureMatcher(config)
        result = fm.match(baseline, test)
        print(result["score"])  # 0.0 – 1.0
    """

    def __init__(self, config: Dict[str, Any]):
        cfg = config.get("comparison", {}).get("feature", {})
        self.method: str = cfg.get("method", "ORB").upper()
        self.max_keypoints: int = cfg.get("max_keypoints", 500)
        self.match_ratio: float = cfg.get("match_ratio", 0.75)

        self._setup_detector()

    def _setup_detector(self):
        """Initialise the chosen keypoint detector and descriptor matcher."""
        if self.method == "SIFT":
            try:
                self.detector = cv2.SIFT_create(nfeatures=self.max_keypoints)
                self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
                logger.debug("Feature detector: SIFT")
            except AttributeError:
                logger.warning("SIFT unavailable — falling back to ORB.")
                self.method = "ORB"

        if self.method == "ORB":
            self.detector = cv2.ORB_create(nfeatures=self.max_keypoints)
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            logger.debug("Feature detector: ORB")

    def match(
        self,
        baseline: np.ndarray,
        test: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Compare two images via keypoint matching.

        Args:
            baseline: Reference image.
            test: Test image (must be same size as baseline).

        Returns:
            Dict with keys:
                score (float 0-1), good_matches (int),
                total_keypoints (int), match_pairs (list),
                keypoints_baseline (list), keypoints_test (list)
        """
        gray_base = to_gray(baseline)
        gray_test = to_gray(test)

        kp_base, des_base = self.detector.detectAndCompute(gray_base, None)
        kp_test, des_test = self.detector.detectAndCompute(gray_test, None)

        # Handle edge case: no descriptors
        if des_base is None or des_test is None or len(kp_base) == 0 or len(kp_test) == 0:
            logger.warning("Feature matching: no keypoints detected in one or both images.")
            return {
                "score": 0.0,
                "good_matches": 0,
                "total_keypoints": 0,
                "match_pairs": [],
                "keypoints_baseline": kp_base or [],
                "keypoints_test": kp_test or [],
            }

        # KNN match (k=2 for ratio test)
        try:
            matches = self.matcher.knnMatch(des_test, des_base, k=2)
        except cv2.error as exc:
            logger.error(f"KNN match failed: {exc}")
            return {"score": 0.0, "good_matches": 0, "total_keypoints": max(len(kp_base), len(kp_test)), "match_pairs": [], "keypoints_baseline": kp_base, "keypoints_test": kp_test}

        # Lowe's ratio test
        good = []
        for pair in matches:
            if len(pair) == 2:
                m, n = pair
                if m.distance < self.match_ratio * n.distance:
                    good.append(m)

        total_kp = max(len(kp_base), len(kp_test))
        score = clamp(len(good) / total_kp) if total_kp > 0 else 0.0

        logger.debug(f"Feature match: {len(good)}/{total_kp} good → score={score:.3f}")

        return {
            "score": score,
            "good_matches": len(good),
            "total_keypoints": total_kp,
            "match_pairs": good,
            "keypoints_baseline": kp_base,
            "keypoints_test": kp_test,
        }

    def draw_matches(
        self,
        baseline: np.ndarray,
        test: np.ndarray,
        match_result: Dict[str, Any],
        max_draw: int = 60,
    ) -> np.ndarray:
        """
        Render a side-by-side match visualisation.

        Args:
            baseline: Reference image.
            test: Test image.
            match_result: Output of self.match().
            max_draw: Maximum number of match lines to render.

        Returns:
            Side-by-side BGR visualisation image.
        """
        good = match_result["match_pairs"][:max_draw]
        vis = cv2.drawMatches(
            test, match_result["keypoints_test"],
            baseline, match_result["keypoints_baseline"],
            good, None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
        return vis


# ---------------------------------------------------------------------------
# Stage 3: Edge Analysis
# ---------------------------------------------------------------------------

class EdgeAnalyzer:
    """
    Computes Canny edge maps and measures structural edge similarity
    between baseline and test images.

    Usage:
        ea = EdgeAnalyzer(config)
        result = ea.compare(baseline, test)
        print(result["score"])  # 0.0 – 1.0
    """

    def __init__(self, config: Dict[str, Any]):
        cfg = config.get("comparison", {}).get("edge", {})
        self.canny_low: int = cfg.get("canny_low", 50)
        self.canny_high: int = cfg.get("canny_high", 150)

    def edge_map(self, img: np.ndarray) -> np.ndarray:
        """
        Compute a Canny edge map for an image.

        Args:
            img: Input BGR or grayscale image.

        Returns:
            Binary edge map (uint8, 0 or 255).
        """
        gray = to_gray(img)
        # Gaussian blur to reduce noise before edge detection
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, self.canny_low, self.canny_high)
        return edges

    def compare(
        self,
        baseline: np.ndarray,
        test: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Compute edge similarity between baseline and test images.

        Similarity is measured as the intersection-over-union (IoU) of
        edge pixels, which is robust to slight positional variation.

        Args:
            baseline: Reference image.
            test: Test image (same size).

        Returns:
            Dict with:
                score (float 0-1), edge_baseline, edge_test,
                edge_diff (XOR map), iou (float)
        """
        edge_base = self.edge_map(baseline)
        edge_test = self.edge_map(test)

        # Convert to binary
        bin_base = (edge_base > 0).astype(np.uint8)
        bin_test = (edge_test > 0).astype(np.uint8)

        # IoU = intersection / union
        intersection = np.logical_and(bin_base, bin_test).sum()
        union = np.logical_or(bin_base, bin_test).sum()
        iou = float(intersection / union) if union > 0 else 1.0

        # XOR difference map (edges that exist in one but not the other)
        edge_diff = cv2.bitwise_xor(edge_base, edge_test)

        logger.debug(f"Edge analysis: IoU={iou:.3f}")

        return {
            "score": clamp(iou),
            "edge_baseline": edge_base,
            "edge_test": edge_test,
            "edge_diff": edge_diff,
            "iou": iou,
        }

    def diff_heatmap(self, edge_diff: np.ndarray) -> np.ndarray:
        """
        Convert an edge difference map to a colour-coded heatmap.

        Args:
            edge_diff: XOR edge map (output of compare()).

        Returns:
            BGR heatmap image.
        """
        # Dilate to make differences more visible
        kernel = np.ones((5, 5), np.uint8)
        dilated = cv2.dilate(edge_diff, kernel, iterations=1)
        # Map to COLORMAP_HOT: black=no diff, red/white=big diff
        heatmap = cv2.applyColorMap(dilated, cv2.COLORMAP_HOT)
        return heatmap
