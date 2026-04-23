"""
alignment.py — Image alignment via homography (ORB + RANSAC).

When test pages have minor layout shifts, geometric drift, or scroll offsets,
this module warps the test image to align with the baseline before comparison.
"""

import cv2
import numpy as np
from typing import Optional, Tuple, Dict, Any

from src.utils import setup_logger, to_gray

logger = setup_logger("alignment")


# ---------------------------------------------------------------------------
# Aligner
# ---------------------------------------------------------------------------

class ImageAligner:
    """
    Aligns two images using ORB keypoint matching and homography estimation.

    The test image is warped to match the baseline's perspective/position.
    Falls back to returning the unmodified test image if alignment fails.

    Usage:
        aligner = ImageAligner(config)
        aligned_test = aligner.align(baseline_img, test_img)
    """

    def __init__(self, config: Dict[str, Any]):
        cfg = config.get("alignment", {})
        self.enabled: bool = cfg.get("enabled", True)
        self.min_match_count: int = cfg.get("min_match_count", 10)
        self.ransac_threshold: float = cfg.get("ransac_threshold", 5.0)

        # ORB detector — fast, patent-free
        self.orb = cv2.ORB_create(nfeatures=2000)
        # Brute-force matcher with Hamming distance (suited for ORB)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    def align(
        self,
        baseline: np.ndarray,
        test: np.ndarray,
    ) -> Tuple[np.ndarray, bool]:
        """
        Warp `test` image to align with `baseline`.

        Args:
            baseline: Reference (baseline) image.
            test: Image to align (test screenshot).

        Returns:
            (aligned_test, success_flag)
            If alignment fails or is disabled, returns (original_test, False).
        """
        if not self.enabled:
            return test, False

        try:
            gray_base = to_gray(baseline)
            gray_test = to_gray(test)

            # Detect and compute ORB descriptors
            kp_base, des_base = self.orb.detectAndCompute(gray_base, None)
            kp_test, des_test = self.orb.detectAndCompute(gray_test, None)

            if des_base is None or des_test is None:
                logger.warning("Alignment: no descriptors found — skipping.")
                return test, False

            # KNN match, apply Lowe's ratio test
            matches = self.matcher.knnMatch(des_test, des_base, k=2)
            good = [m for m, n in matches if m.distance < 0.75 * n.distance]

            logger.debug(f"Alignment: {len(good)} good matches out of {len(matches)}")

            if len(good) < self.min_match_count:
                logger.warning(
                    f"Alignment: only {len(good)} matches (need {self.min_match_count}) — skipping."
                )
                return test, False

            # Extract matched point coordinates
            src_pts = np.float32([kp_test[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp_base[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

            # Compute homography
            H, mask = cv2.findHomography(
                src_pts, dst_pts,
                cv2.RANSAC,
                self.ransac_threshold,
            )

            if H is None:
                logger.warning("Alignment: homography computation failed — skipping.")
                return test, False

            inliers = int(mask.sum()) if mask is not None else 0
            logger.info(f"Alignment: homography computed with {inliers} inliers.")

            # Warp test image to baseline space
            h, w = baseline.shape[:2]
            aligned = cv2.warpPerspective(test, H, (w, h), flags=cv2.INTER_LANCZOS4)
            return aligned, True

        except Exception as exc:
            logger.error(f"Alignment error: {exc} — returning unaligned test.")
            return test, False

    def visualize_matches(
        self,
        baseline: np.ndarray,
        test: np.ndarray,
        max_matches: int = 50,
    ) -> np.ndarray:
        """
        Draw keypoint matches between baseline and test for debugging.

        Args:
            baseline: Baseline image.
            test: Test image.
            max_matches: How many matches to draw.

        Returns:
            Side-by-side image with drawn matches.
        """
        gray_base = to_gray(baseline)
        gray_test = to_gray(test)

        kp_base, des_base = self.orb.detectAndCompute(gray_base, None)
        kp_test, des_test = self.orb.detectAndCompute(gray_test, None)

        if des_base is None or des_test is None:
            return np.hstack([baseline, test])

        matches = self.matcher.knnMatch(des_test, des_base, k=2)
        good = sorted(
            [m for m, n in matches if m.distance < 0.75 * n.distance],
            key=lambda x: x.distance,
        )[:max_matches]

        vis = cv2.drawMatches(
            test, kp_test,
            baseline, kp_base,
            good, None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
        return vis
