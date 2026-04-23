"""
compare.py — Hybrid Comparison Engine (Stage orchestrator).

Runs all comparison stages in sequence:
  Stage 1: SSIM (structural similarity)
  Stage 2: Feature matching (ORB/SIFT)
  Stage 3: Edge analysis (Canny IoU)
  Stage 4: Autoencoder anomaly detection (optional)

Also produces diff images, heatmaps, and annotated overlays.
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless environments
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
from datetime import datetime

from skimage.metrics import structural_similarity as ssim_fn

from src.utils import (
    setup_logger, load_image, save_image, resize_to_match,
    to_gray, to_bgr, get_dir, url_to_slug, image_path,
    format_resolution, elapsed_ms, clamp
)
from src.alignment import ImageAligner
from src.masking import apply_masks, get_all_masks
from src.features import FeatureMatcher, EdgeAnalyzer
from src.classifier import ChangeClassifier, draw_classified_regions
from src.scoring import HybridScorer, ComparisonScore

logger = setup_logger("compare")


# ---------------------------------------------------------------------------
# Result Container
# ---------------------------------------------------------------------------

class ComparisonResult:
    """
    Full output of a comparison run.

    Holds all stage scores, paths to output images, classified regions,
    and the final ComparisonScore.
    """

    def __init__(self):
        self.url: str = ""
        self.slug: str = ""
        self.resolution: Optional[Tuple[int, int]] = None
        self.baseline_path: str = ""
        self.test_path: str = ""
        self.diff_path: str = ""
        self.heatmap_path: str = ""
        self.annotated_path: str = ""
        self.score: Optional[ComparisonScore] = None
        self.regions: List = []
        self.alignment_used: bool = False
        self.masks_applied: int = 0
        self.stage_details: Dict[str, Any] = {}
        self.timestamp: str = datetime.now().isoformat()
        self.elapsed_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "url": self.url,
            "slug": self.slug,
            "resolution": list(self.resolution) if self.resolution else None,
            "resolution_str": format_resolution(self.resolution) if self.resolution else "",
            "baseline_path": self.baseline_path,
            "test_path": self.test_path,
            "diff_path": self.diff_path,
            "heatmap_path": self.heatmap_path,
            "annotated_path": self.annotated_path,
            "score": self.score.to_dict() if self.score else None,
            "regions": [r.to_dict() for r in self.regions],
            "alignment_used": self.alignment_used,
            "masks_applied": self.masks_applied,
            "stage_details": self.stage_details,
            "timestamp": self.timestamp,
            "elapsed_ms": round(self.elapsed_ms, 1),
        }


# ---------------------------------------------------------------------------
# Main Comparison Engine
# ---------------------------------------------------------------------------

class HybridComparisonEngine:
    """
    Orchestrates all comparison stages and produces a ComparisonResult.

    Usage:
        engine = HybridComparisonEngine(config)
        result = engine.compare(
            baseline_path="baseline_images/example_com_1920x1080.png",
            test_path="test_images/example_com_1920x1080.png",
            url="https://example.com",
        )
        print(result.score.summary_line())
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.aligner = ImageAligner(config)
        self.feat_matcher = FeatureMatcher(config)
        self.edge_analyzer = EdgeAnalyzer(config)
        self.classifier = ChangeClassifier(config)
        self.scorer = HybridScorer(config)

        # Optional autoencoder
        self.ae_enabled = config.get("autoencoder", {}).get("enabled", False)
        self._autoencoder = None
        if self.ae_enabled:
            self._load_autoencoder()

    # ── Public API ───────────────────────────────────────────────────────────

    def compare(
        self,
        baseline_path: str | Path,
        test_path: str | Path,
        url: str = "",
        resolution: Optional[Tuple[int, int]] = None,
        extra_images: Optional[List[np.ndarray]] = None,
    ) -> ComparisonResult:
        """
        Run the full hybrid comparison pipeline.

        Args:
            baseline_path: Path to the baseline screenshot.
            test_path:     Path to the test screenshot.
            url:           Source URL (for masking lookups).
            resolution:    Screenshot resolution as (width, height).
            extra_images:  Additional baseline images for auto-masking.

        Returns:
            ComparisonResult with all scores, paths, and classified regions.
        """
        start = datetime.now()
        result = ComparisonResult()
        result.url = url
        result.slug = url_to_slug(url) if url else Path(baseline_path).stem
        result.resolution = resolution
        result.baseline_path = str(baseline_path)
        result.test_path = str(test_path)
        result.timestamp = start.isoformat()

        logger.info(f"Starting comparison: {Path(baseline_path).name} vs {Path(test_path).name}")

        # ── Load images ──────────────────────────────────────────────────────
        baseline = load_image(baseline_path, color=True)
        test = load_image(test_path, color=True)

        # ── Resize to same dimensions ────────────────────────────────────────
        baseline, test = resize_to_match(baseline, test)

        # ── Alignment (Stage 0) ──────────────────────────────────────────────
        test, aligned = self.aligner.align(baseline, test)
        result.alignment_used = aligned

        # ── Masking ──────────────────────────────────────────────────────────
        masks = get_all_masks(self.config, url, resolution, extra_images)
        if masks:
            baseline = apply_masks(baseline, masks)
            test = apply_masks(test, masks)
        result.masks_applied = len(masks)

        # ── Stage 1: SSIM ────────────────────────────────────────────────────
        ssim_score, diff_float = self._run_ssim(baseline, test)
        result.stage_details["ssim"] = {"score": ssim_score}
        logger.info(f"  Stage 1 SSIM       : {ssim_score:.4f}")

        # Build uint8 diff map for downstream use
        diff_map = (diff_float * 255).astype(np.uint8)

        # ── Stage 2: Feature Matching ────────────────────────────────────────
        feat_result = self.feat_matcher.match(baseline, test)
        feat_score = feat_result["score"]
        result.stage_details["feature"] = {
            "score": feat_score,
            "good_matches": feat_result["good_matches"],
            "total_keypoints": feat_result["total_keypoints"],
        }
        logger.info(f"  Stage 2 Feature    : {feat_score:.4f}")

        # ── Stage 3: Edge Analysis ───────────────────────────────────────────
        edge_result = self.edge_analyzer.compare(baseline, test)
        edge_score = edge_result["score"]
        result.stage_details["edge"] = {
            "score": edge_score,
            "iou": edge_result["iou"],
        }
        logger.info(f"  Stage 3 Edge       : {edge_score:.4f}")

        # ── Stage 4: Autoencoder (optional) ──────────────────────────────────
        ae_score = None
        if self.ae_enabled and self._autoencoder is not None:
            ae_score = self._run_autoencoder(baseline, test)
            result.stage_details["autoencoder"] = {"score": ae_score}
            logger.info(f"  Stage 4 Autoencoder: {ae_score:.4f}")

        # ── Compute final score ───────────────────────────────────────────────
        score = self.scorer.compute(
            ssim=ssim_score,
            feature=feat_score,
            edge=edge_score,
            ae=ae_score,
            metadata={
                "alignment_used": aligned,
                "masks_applied": len(masks),
                "resolution": format_resolution(resolution) if resolution else "unknown",
            },
        )
        result.score = score

        # ── Classify diff regions ─────────────────────────────────────────────
        regions = self.classifier.classify(baseline, test, diff_map)
        result.regions = regions

        # ── Save output images ────────────────────────────────────────────────
        diff_path, heatmap_path, annotated_path = self._save_outputs(
            baseline, test, diff_map, edge_result, regions, result
        )
        result.diff_path = str(diff_path)
        result.heatmap_path = str(heatmap_path)
        result.annotated_path = str(annotated_path)

        result.elapsed_ms = elapsed_ms(start)
        logger.info(f"Comparison done in {result.elapsed_ms:.0f}ms — {score.summary_line()}")
        return result

    # ── Stage Implementations ────────────────────────────────────────────────

    def _run_ssim(
        self, baseline: np.ndarray, test: np.ndarray
    ) -> Tuple[float, np.ndarray]:
        """
        Compute SSIM between baseline and test images.

        Returns:
            (ssim_score, diff_image_float_0_1)
        """
        cfg = self.config.get("comparison", {}).get("ssim", {})
        win_size = cfg.get("win_size", 7)

        gray_base = to_gray(baseline)
        gray_test = to_gray(test)

        score, diff = ssim_fn(
            gray_base,
            gray_test,
            win_size=win_size,
            full=True,
            data_range=255,
        )
        # diff is in [-1, 1]; invert and normalise to [0, 1] (1 = big diff)
        diff_normalised = 1.0 - ((diff + 1.0) / 2.0)
        return clamp(float(score)), diff_normalised

    def _run_autoencoder(
        self, baseline: np.ndarray, test: np.ndarray
    ) -> float:
        """Run the optional autoencoder and return a similarity score."""
        try:
            from src.models.autoencoder import AnomalyDetector
            if self._autoencoder is None:
                return 0.5
            ae_score = self._autoencoder.similarity_score(baseline, test)
            return clamp(float(ae_score))
        except Exception as exc:
            logger.warning(f"Autoencoder failed: {exc}")
            return 0.5

    def _load_autoencoder(self):
        """Attempt to load a trained autoencoder model."""
        try:
            from src.models.autoencoder import AnomalyDetector
            model_path = self.config.get("autoencoder", {}).get("model_path", "")
            if Path(model_path).exists():
                self._autoencoder = AnomalyDetector(self.config)
                self._autoencoder.load(model_path)
                logger.info(f"Autoencoder loaded from {model_path}")
            else:
                logger.warning(f"Autoencoder model not found at {model_path} — stage disabled.")
                self.ae_enabled = False
        except ImportError as exc:
            logger.warning(f"Autoencoder dependencies not available: {exc}")
            self.ae_enabled = False

    # ── Output Generation ────────────────────────────────────────────────────

    def _save_outputs(
        self,
        baseline: np.ndarray,
        test: np.ndarray,
        diff_map: np.ndarray,
        edge_result: Dict[str, Any],
        regions,
        result: ComparisonResult,
    ) -> Tuple[Path, Path, Path]:
        """
        Generate and save diff image, heatmap, and annotated overlay.

        Returns:
            (diff_path, heatmap_path, annotated_path)
        """
        slug = result.slug
        res = result.resolution
        diff_dir = get_dir(self.config, "diff")
        heatmap_dir = get_dir(self.config, "heatmaps")

        # ── Diff image (amplified absolute difference, colourised) ───────────
        diff_bgr = self._colorize_diff(baseline, test, diff_map)
        diff_path = image_path(diff_dir, slug, resolution=res)
        save_image(diff_bgr, diff_path)

        # ── Heatmap (matplotlib-based, jet colormap) ─────────────────────────
        heatmap_path = image_path(heatmap_dir, slug, resolution=res)
        self._save_heatmap(diff_map, heatmap_path)

        # ── Annotated overlay (classified bounding boxes on test) ─────────────
        annotated = draw_classified_regions(test, regions)
        annotated_path = image_path(diff_dir, f"{slug}_annotated", resolution=res)
        save_image(annotated, annotated_path)

        return diff_path, heatmap_path, annotated_path

    @staticmethod
    def _colorize_diff(
        baseline: np.ndarray,
        test: np.ndarray,
        diff_map: np.ndarray,
    ) -> np.ndarray:
        """
        Produce a colour-coded difference image:
          - Green tint: unchanged regions
          - Red tint: changed regions
        """
        # Amplify diff for visibility
        amplified = cv2.multiply(diff_map, 3)

        # Create diff overlay
        diff_color = cv2.applyColorMap(amplified, cv2.COLORMAP_JET)

        # Blend with test image
        blend = cv2.addWeighted(test, 0.6, diff_color, 0.4, 0)
        return blend

    @staticmethod
    def _save_heatmap(diff_map: np.ndarray, path: Path) -> None:
        """
        Save a pixel-intensity heatmap using matplotlib.

        Args:
            diff_map: Grayscale difference map (uint8).
            path: Output file path.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(12, 8), dpi=100)
        im = ax.imshow(diff_map, cmap="hot", vmin=0, vmax=255)
        plt.colorbar(im, ax=ax, label="Pixel Intensity Difference")
        ax.set_title("Pixel Difference Heatmap", fontsize=14, fontweight="bold")
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(str(path), bbox_inches="tight", pad_inches=0.1)
        plt.close(fig)
        logger.debug(f"Heatmap saved → {path}")
