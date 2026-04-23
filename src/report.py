"""
report.py — HTML Report Generator.

Generates a clean, self-contained HTML report for each comparison run,
including: baseline/test/diff images, heatmap, scores, and classification summary.
"""

import base64
import json
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime

from jinja2 import Environment, BaseLoader

from src.utils import setup_logger, get_dir

logger = setup_logger("report")


# ---------------------------------------------------------------------------
# HTML Template (inline Jinja2 — no external file needed)
# ---------------------------------------------------------------------------

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Visual Regression Report — {{ slug }}</title>
  <style>
    :root {
      --pass: #22c55e; --fail: #ef4444;
      --bg: #0f172a; --surface: #1e293b; --border: #334155;
      --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: 'Segoe UI', system-ui, sans-serif; background: var(--bg); color: var(--text); line-height: 1.6; }
    header { background: var(--surface); border-bottom: 1px solid var(--border); padding: 1.5rem 2rem; display: flex; align-items: center; gap: 1rem; }
    .logo { font-size: 1.6rem; font-weight: 800; color: var(--accent); letter-spacing: -0.03em; }
    .logo span { color: var(--text); }
    header .meta { margin-left: auto; text-align: right; font-size: 0.8rem; color: var(--muted); }
    main { max-width: 1400px; margin: 0 auto; padding: 2rem; }

    .verdict-banner {
      display: flex; align-items: center; gap: 1rem;
      padding: 1.25rem 1.75rem; border-radius: 12px; margin-bottom: 2rem;
      border: 1.5px solid; font-size: 1.05rem;
    }
    .verdict-banner.pass { background: rgba(34,197,94,0.1); border-color: var(--pass); }
    .verdict-banner.fail { background: rgba(239,68,68,0.1); border-color: var(--fail); }
    .verdict-badge {
      font-size: 1.1rem; font-weight: 800; letter-spacing: 0.08em;
      padding: 0.3rem 0.9rem; border-radius: 6px;
    }
    .verdict-badge.pass { background: var(--pass); color: #fff; }
    .verdict-badge.fail { background: var(--fail); color: #fff; }

    .scores-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 1rem; margin-bottom: 2rem; }
    .score-card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 1.2rem; text-align: center; }
    .score-card .label { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.1em; color: var(--muted); margin-bottom: 0.4rem; }
    .score-card .value { font-size: 2rem; font-weight: 800; }
    .score-card .value.high { color: var(--pass); }
    .score-card .value.mid { color: #f59e0b; }
    .score-card .value.low { color: var(--fail); }
    .score-card .sub { font-size: 0.75rem; color: var(--muted); margin-top: 0.2rem; }

    h2 { font-size: 1.1rem; font-weight: 700; color: var(--accent); margin-bottom: 1rem; padding-bottom: 0.4rem; border-bottom: 1px solid var(--border); }

    .image-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 1.5rem; margin-bottom: 2rem; }
    .image-card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
    .image-card .image-label { padding: 0.6rem 1rem; font-size: 0.8rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; background: rgba(255,255,255,0.04); border-bottom: 1px solid var(--border); color: var(--muted); }
    .image-card img { width: 100%; display: block; }

    .regions-table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
    .regions-table th { background: var(--surface); padding: 0.6rem 0.9rem; text-align: left; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.07em; color: var(--muted); border-bottom: 1px solid var(--border); }
    .regions-table td { padding: 0.55rem 0.9rem; border-bottom: 1px solid rgba(255,255,255,0.05); }
    .regions-table tr:last-child td { border-bottom: none; }
    .tag { display: inline-block; padding: 0.18rem 0.55rem; border-radius: 4px; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.04em; }
    .tag.layout_shift    { background: rgba(239,68,68,0.2);   color: #fca5a5; }
    .tag.missing_element { background: rgba(249,115,22,0.2);  color: #fdba74; }
    .tag.new_element     { background: rgba(34,197,94,0.2);   color: #86efac; }
    .tag.color_change    { background: rgba(168,85,247,0.2);  color: #d8b4fe; }
    .tag.text_change     { background: rgba(56,189,248,0.2);  color: #7dd3fc; }
    .tag.unknown         { background: rgba(148,163,184,0.2); color: #cbd5e1; }

    .meta-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; margin-bottom: 2rem; }
    .meta-item { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 0.9rem 1.1rem; }
    .meta-item .k { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.07em; color: var(--muted); margin-bottom: 0.2rem; }
    .meta-item .v { font-weight: 600; word-break: break-all; }

    footer { text-align: center; padding: 2rem; color: var(--muted); font-size: 0.78rem; border-top: 1px solid var(--border); margin-top: 2rem; }
    section { margin-bottom: 2.5rem; }
  </style>
</head>
<body>
<header>
  <div class="logo">Machine<span>Vision</span></div>
  <div>
    <div style="font-weight:700;">Visual Regression Report</div>
    <div style="font-size:0.8rem;color:var(--muted);">{{ slug }}</div>
  </div>
  <div class="meta">
    Generated {{ timestamp }}<br>
    Resolution: {{ resolution }}
  </div>
</header>
<main>

  <!-- Verdict Banner -->
  <div class="verdict-banner {{ verdict_lower }}">
    <span class="verdict-badge {{ verdict_lower }}">{{ verdict }}</span>
    <span>
      Final score <strong>{{ "%.4f"|format(final_score) }}</strong> vs threshold <strong>{{ threshold }}</strong>.
      {% if verdict == "PASS" %}No significant regressions detected.{% else %}Visual regressions detected — review required.{% endif %}
    </span>
  </div>

  <!-- Score Cards -->
  <section>
    <h2>Stage Scores</h2>
    <div class="scores-grid">
      <div class="score-card">
        <div class="label">Final Score</div>
        <div class="value {{ score_class(final_score) }}">{{ "%.3f"|format(final_score) }}</div>
        <div class="sub">Weighted aggregate</div>
      </div>
      <div class="score-card">
        <div class="label">SSIM</div>
        <div class="value {{ score_class(ssim_score) }}">{{ "%.3f"|format(ssim_score) }}</div>
        <div class="sub">Structural Similarity × {{ "%.0f%%"|format(weights.ssim * 100) }}</div>
      </div>
      <div class="score-card">
        <div class="label">Feature Match</div>
        <div class="value {{ score_class(feature_score) }}">{{ "%.3f"|format(feature_score) }}</div>
        <div class="sub">ORB/SIFT Keypoints × {{ "%.0f%%"|format(weights.feature * 100) }}</div>
      </div>
      <div class="score-card">
        <div class="label">Edge IoU</div>
        <div class="value {{ score_class(edge_score) }}">{{ "%.3f"|format(edge_score) }}</div>
        <div class="sub">Canny Edge Similarity × {{ "%.0f%%"|format(weights.edge * 100) }}</div>
      </div>
      {% if ae_score is not none %}
      <div class="score-card">
        <div class="label">Autoencoder</div>
        <div class="value {{ score_class(ae_score) }}">{{ "%.3f"|format(ae_score) }}</div>
        <div class="sub">Reconstruction Error × {{ "%.0f%%"|format(weights.autoencoder * 100) }}</div>
      </div>
      {% endif %}
    </div>
  </section>

  <!-- Images -->
  <section>
    <h2>Visual Comparison</h2>
    <div class="image-grid">
      <div class="image-card">
        <div class="image-label">📸 Baseline</div>
        <img src="{{ baseline_img }}" alt="Baseline" loading="lazy">
      </div>
      <div class="image-card">
        <div class="image-label">🧪 Test</div>
        <img src="{{ test_img }}" alt="Test" loading="lazy">
      </div>
      <div class="image-card">
        <div class="image-label">🔀 Diff Overlay</div>
        <img src="{{ diff_img }}" alt="Diff" loading="lazy">
      </div>
      {% if heatmap_img %}
      <div class="image-card">
        <div class="image-label">🌡 Heatmap</div>
        <img src="{{ heatmap_img }}" alt="Heatmap" loading="lazy">
      </div>
      {% endif %}
      {% if annotated_img %}
      <div class="image-card">
        <div class="image-label">🏷 Classified Regions</div>
        <img src="{{ annotated_img }}" alt="Annotated" loading="lazy">
      </div>
      {% endif %}
    </div>
  </section>

  <!-- Classified Regions -->
  {% if regions %}
  <section>
    <h2>Detected Changes ({{ regions|length }})</h2>
    <table class="regions-table">
      <thead>
        <tr>
          <th>#</th>
          <th>Classification</th>
          <th>Confidence</th>
          <th>Bbox (x1, y1, x2, y2)</th>
          <th>Area (px²)</th>
          <th>W × H</th>
        </tr>
      </thead>
      <tbody>
        {% for r in regions %}
        <tr>
          <td>{{ loop.index }}</td>
          <td><span class="tag {{ r.classification }}">{{ r.classification.replace('_', ' ') }}</span></td>
          <td>{{ "%.1f%%"|format(r.confidence * 100) }}</td>
          <td>{{ r.bbox }}</td>
          <td>{{ "{:,}".format(r.area) }}</td>
          <td>{{ r.width }} × {{ r.height }}</td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
  </section>
  {% endif %}

  <!-- Metadata -->
  <section>
    <h2>Run Metadata</h2>
    <div class="meta-grid">
      <div class="meta-item"><div class="k">URL</div><div class="v">{{ url }}</div></div>
      <div class="meta-item"><div class="k">Resolution</div><div class="v">{{ resolution }}</div></div>
      <div class="meta-item"><div class="k">Alignment Used</div><div class="v">{{ alignment_used }}</div></div>
      <div class="meta-item"><div class="k">Masks Applied</div><div class="v">{{ masks_applied }}</div></div>
      <div class="meta-item"><div class="k">Elapsed</div><div class="v">{{ elapsed_ms }} ms</div></div>
      <div class="meta-item"><div class="k">Timestamp</div><div class="v">{{ timestamp }}</div></div>
    </div>
  </section>

</main>
<footer>Generated by Hybrid Machine Vision System &mdash; Anthropic Claude &mdash; {{ timestamp }}</footer>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Report Builder
# ---------------------------------------------------------------------------

class ReportGenerator:
    """
    Generates an HTML visual regression report from a ComparisonResult.

    Images are embedded as base64 data URIs so the report is fully
    self-contained (no external file references).

    Usage:
        gen = ReportGenerator(config)
        report_path = gen.generate(result)
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.report_dir = get_dir(config, "reports")
        self.report_dir.mkdir(parents=True, exist_ok=True)
        self.env = Environment(loader=BaseLoader())
        self.env.globals["score_class"] = self._score_class

    @staticmethod
    def _score_class(val: float) -> str:
        if val >= 0.85:
            return "high"
        if val >= 0.60:
            return "mid"
        return "low"

    @staticmethod
    def _encode_image(path: str | Path) -> str:
        """Base64-encode an image for embedding in HTML."""
        p = Path(path)
        if not p.exists():
            return ""
        with open(p, "rb") as f:
            data = base64.b64encode(f.read()).decode("ascii")
        ext = p.suffix.lstrip(".").lower()
        mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg"}.get(ext, "image/png")
        return f"data:{mime};base64,{data}"

    def generate(self, result: Any) -> Path:
        """
        Build and write the HTML report.

        Args:
            result: ComparisonResult instance.

        Returns:
            Path to the generated HTML report.
        """
        score = result.score
        weights = score.weights if score else {}

        # Encode images as base64
        baseline_img = self._encode_image(result.baseline_path)
        test_img = self._encode_image(result.test_path)
        diff_img = self._encode_image(result.diff_path)
        heatmap_img = self._encode_image(result.heatmap_path) if result.heatmap_path else ""
        annotated_img = self._encode_image(result.annotated_path) if result.annotated_path else ""

        context = {
            "slug": result.slug,
            "url": result.url or result.slug,
            "resolution": result.resolution_str if hasattr(result, "resolution_str") else (
                f"{result.resolution[0]}x{result.resolution[1]}" if result.resolution else "N/A"
            ),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "verdict": score.verdict if score else "N/A",
            "verdict_lower": (score.verdict or "fail").lower(),
            "final_score": score.final_score if score else 0.0,
            "ssim_score": score.ssim_score if score else 0.0,
            "feature_score": score.feature_score if score else 0.0,
            "edge_score": score.edge_score if score else 0.0,
            "ae_score": score.ae_score if score else None,
            "threshold": score.threshold if score else 0.85,
            "weights": type("W", (), {
                "ssim": weights.get("ssim", 0.4),
                "feature": weights.get("feature", 0.3),
                "edge": weights.get("edge", 0.3),
                "autoencoder": weights.get("autoencoder", 0.0),
            })(),
            "regions": [r.to_dict() for r in result.regions],
            "alignment_used": result.alignment_used,
            "masks_applied": result.masks_applied,
            "elapsed_ms": round(result.elapsed_ms, 1),
            "baseline_img": baseline_img,
            "test_img": test_img,
            "diff_img": diff_img,
            "heatmap_img": heatmap_img,
            "annotated_img": annotated_img,
        }

        template = self.env.from_string(HTML_TEMPLATE)
        html = template.render(**context)

        # Write report
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_name = f"report_{result.slug}_{ts}.html"
        report_path = self.report_dir / report_name
        report_path.write_text(html, encoding="utf-8")

        logger.info(f"Report generated → {report_path}")
        return report_path

    def generate_batch(self, results: List[Any]) -> Path:
        """
        Generate an index report listing all comparison results.

        Args:
            results: List of ComparisonResult objects.

        Returns:
            Path to the index HTML file.
        """
        rows = []
        for r in results:
            s = r.score
            verdict = s.verdict if s else "N/A"
            color = "#22c55e" if verdict == "PASS" else "#ef4444"
            rows.append(f"""<tr>
              <td>{r.slug}</td>
              <td>{getattr(r, 'resolution_str', '')}</td>
              <td style="color:{color};font-weight:700;">{verdict}</td>
              <td>{s.final_score:.4f if s else 'N/A'}</td>
              <td>{s.ssim_score:.3f if s else '-'}</td>
              <td>{s.feature_score:.3f if s else '-'}</td>
              <td>{s.edge_score:.3f if s else '-'}</td>
              <td>{len(r.regions)}</td>
              <td>{r.timestamp[:19]}</td>
            </tr>""")

        html = f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8"><title>Batch Report Index</title>
<style>
body {{font-family:system-ui;background:#0f172a;color:#e2e8f0;padding:2rem;}}
table {{width:100%;border-collapse:collapse;font-size:0.9rem;}}
th {{background:#1e293b;padding:0.7rem;text-align:left;color:#94a3b8;font-size:0.75rem;text-transform:uppercase;letter-spacing:0.05em;}}
td {{padding:0.6rem 0.7rem;border-bottom:1px solid #1e293b;}}
</style></head><body>
<h1 style="font-size:1.5rem;margin-bottom:1.5rem;">Batch Comparison Index</h1>
<table><thead><tr>
  <th>Slug</th><th>Resolution</th><th>Verdict</th><th>Final</th>
  <th>SSIM</th><th>Feature</th><th>Edge</th><th>Regions</th><th>Timestamp</th>
</tr></thead><tbody>{"".join(rows)}</tbody></table>
</body></html>"""

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        index_path = self.report_dir / f"batch_index_{ts}.html"
        index_path.write_text(html, encoding="utf-8")
        logger.info(f"Batch index generated → {index_path}")
        return index_path
