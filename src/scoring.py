"""
scoring.py — Weighted scoring system for the hybrid comparison pipeline.

Final Score = w_ssim * SSIM + w_feat * FeatureMatch + w_edge * EdgeSimilarity

The score ranges 0.0 (completely different) to 1.0 (identical).
A configurable threshold determines PASS vs FAIL.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional

from src.utils import setup_logger, clamp, score_label

logger = setup_logger("scoring")


# ---------------------------------------------------------------------------
# Score Data Container
# ---------------------------------------------------------------------------

@dataclass
class ComparisonScore:
    """
    Holds all stage scores and the final weighted score.

    Attributes:
        ssim_score:     SSIM similarity (0–1).
        feature_score:  Feature matching similarity (0–1).
        edge_score:     Edge IoU similarity (0–1).
        ae_score:       Autoencoder reconstruction score (0–1), optional.
        final_score:    Weighted aggregate score (0–1).
        verdict:        "PASS" or "FAIL".
        threshold:      Configured pass threshold.
        weights:        Dict of applied weights.
        metadata:       Extra info (e.g. alignment used, mask count).
    """
    ssim_score: float = 0.0
    feature_score: float = 0.0
    edge_score: float = 0.0
    ae_score: Optional[float] = None

    final_score: float = 0.0
    verdict: str = "FAIL"
    threshold: float = 0.85
    weights: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ssim_score": round(self.ssim_score, 4),
            "feature_score": round(self.feature_score, 4),
            "edge_score": round(self.edge_score, 4),
            "ae_score": round(self.ae_score, 4) if self.ae_score is not None else None,
            "final_score": round(self.final_score, 4),
            "verdict": self.verdict,
            "threshold": self.threshold,
            "weights": self.weights,
            "metadata": self.metadata,
        }

    def summary_line(self) -> str:
        ae = f"  AE={self.ae_score:.3f}" if self.ae_score is not None else ""
        return (
            f"Score: {self.final_score:.4f} [{self.verdict}]  "
            f"SSIM={self.ssim_score:.3f}  "
            f"Feat={self.feature_score:.3f}  "
            f"Edge={self.edge_score:.3f}"
            f"{ae}"
        )


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------

class HybridScorer:
    """
    Computes the final weighted comparison score from stage results.

    Weights come from config:
        comparison.ssim_weight    (default 0.4)
        comparison.feature_weight (default 0.3)
        comparison.edge_weight    (default 0.3)
        comparison.pass_threshold (default 0.85)

    If the autoencoder is enabled and provides a score, the weights are
    redistributed proportionally to accommodate a fourth stage.

    Usage:
        scorer = HybridScorer(config)
        score = scorer.compute(ssim=0.95, feature=0.88, edge=0.92)
        print(score.summary_line())
    """

    def __init__(self, config: Dict[str, Any]):
        cmp = config.get("comparison", {})
        self.w_ssim: float = cmp.get("ssim_weight", 0.4)
        self.w_feat: float = cmp.get("feature_weight", 0.3)
        self.w_edge: float = cmp.get("edge_weight", 0.3)
        self.threshold: float = cmp.get("pass_threshold", 0.85)

        # Validate weights sum ≈ 1.0
        total = self.w_ssim + self.w_feat + self.w_edge
        if abs(total - 1.0) > 0.01:
            logger.warning(
                f"Weights don't sum to 1.0 (sum={total:.2f}) — normalising."
            )
            self.w_ssim /= total
            self.w_feat /= total
            self.w_edge /= total

    def compute(
        self,
        ssim: float,
        feature: float,
        edge: float,
        ae: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ComparisonScore:
        """
        Compute the weighted final score.

        Args:
            ssim:     SSIM stage score (0–1).
            feature:  Feature matching score (0–1).
            edge:     Edge similarity score (0–1).
            ae:       Autoencoder score (0–1), optional.
            metadata: Extra context to attach to the result.

        Returns:
            ComparisonScore instance.
        """
        ssim = clamp(ssim)
        feature = clamp(feature)
        edge = clamp(edge)

        if ae is not None:
            ae = clamp(ae)
            # Redistribute weights: SSIM 35%, Feat 25%, Edge 25%, AE 15%
            w_s, w_f, w_e, w_a = 0.35, 0.25, 0.25, 0.15
            final = w_s * ssim + w_f * feature + w_e * edge + w_a * ae
            weights = {"ssim": w_s, "feature": w_f, "edge": w_e, "autoencoder": w_a}
        else:
            final = self.w_ssim * ssim + self.w_feat * feature + self.w_edge * edge
            weights = {
                "ssim": self.w_ssim,
                "feature": self.w_feat,
                "edge": self.w_edge,
            }

        final = clamp(final)
        verdict = score_label(final, self.threshold)

        result = ComparisonScore(
            ssim_score=ssim,
            feature_score=feature,
            edge_score=edge,
            ae_score=ae,
            final_score=final,
            verdict=verdict,
            threshold=self.threshold,
            weights=weights,
            metadata=metadata or {},
        )

        logger.info(result.summary_line())
        return result

    def explain(self, score: ComparisonScore) -> str:
        """
        Return a human-readable explanation of what the score means.

        Args:
            score: ComparisonScore to explain.

        Returns:
            Multi-line explanation string.
        """
        lines = [
            f"Final Score  : {score.final_score:.4f} (threshold={score.threshold})",
            f"Verdict      : {score.verdict}",
            "",
            "Stage Breakdown:",
            f"  SSIM          {score.ssim_score:.4f}  × {score.weights.get('ssim', '?')}",
            f"  Feature Match {score.feature_score:.4f}  × {score.weights.get('feature', '?')}",
            f"  Edge IoU      {score.edge_score:.4f}  × {score.weights.get('edge', '?')}",
        ]
        if score.ae_score is not None:
            lines.append(
                f"  Autoencoder   {score.ae_score:.4f}  × {score.weights.get('autoencoder', '?')}"
            )
        if score.metadata:
            lines += ["", "Metadata:"]
            for k, v in score.metadata.items():
                lines.append(f"  {k}: {v}")
        return "\n".join(lines)
