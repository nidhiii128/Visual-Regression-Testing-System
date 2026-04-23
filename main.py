"""
main.py — CLI Entry Point for the Hybrid Machine Vision System.

Usage examples:

  # Capture baseline
  python main.py --url "https://example.com" --baseline

  # Capture test and compare
  python main.py --url "https://example.com" --test

  # Compare existing screenshots (no capture)
  python main.py --compare \
    --baseline-img baseline_images/example_com_1920x1080.png \
    --test-img test_images/example_com_1920x1080.png

  # Set custom threshold
  python main.py --url "https://example.com" --test --threshold 0.90

  # Apply resolution override
  python main.py --url "https://example.com" --baseline --resolution 1280x720

  # Train autoencoder
  python main.py --train-ae --image-dir baseline_images --epochs 20
"""

import sys
import json
from pathlib import Path

import click

# Ensure src/ is on path when running from project root
sys.path.insert(0, str(Path(__file__).parent))

from src.utils import load_config, ensure_dirs, setup_logger, url_to_slug, format_resolution
from src.capture import capture_sync, find_matching_pair
from src.compare import HybridComparisonEngine
from src.report import ReportGenerator
from src.scoring import HybridScorer

logger = setup_logger("main")


# ---------------------------------------------------------------------------
# CLI Setup
# ---------------------------------------------------------------------------

@click.group(invoke_without_command=True)
@click.pass_context
def cli(ctx):
    """
    \b
    ╔══════════════════════════════════════════════╗
    ║  Hybrid Machine Vision — Visual Regression   ║
    ║  & Anomaly Detection System                  ║
    ╚══════════════════════════════════════════════╝
    """
    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------

@cli.command("capture")
@click.option("--url", required=True, help="Target URL to screenshot.")
@click.option("--mode", default="baseline", type=click.Choice(["baseline", "test"]),
              help="Screenshot mode: baseline or test.")
@click.option("--resolution", default=None,
              help="Override resolution, e.g. 1920x1080 (use once). Config list used by default.")
@click.option("--config", "config_path", default="config.yaml",
              help="Path to config.yaml.")
def cmd_capture(url, mode, resolution, config_path):
    """Capture screenshots for a URL (baseline or test mode)."""
    config = load_config(config_path)
    ensure_dirs(config)

    res_override = None
    if resolution:
        w, h = map(int, resolution.lower().split("x"))
        res_override = [(w, h)]

    results = capture_sync(url, config, mode=mode, resolutions=res_override)

    click.echo(f"\n✓ Captured {len(results)} screenshot(s) [{mode.upper()}]")
    for r in results:
        click.echo(f"  {r['resolution_str']} → {r['path']}")


# ---------------------------------------------------------------------------
# Compare
# ---------------------------------------------------------------------------

@cli.command("compare")
@click.option("--url", default=None, help="URL (used to locate matching baseline/test pair).")
@click.option("--baseline-img", "baseline_img", default=None, help="Explicit baseline image path.")
@click.option("--test-img", "test_img", default=None, help="Explicit test image path.")
@click.option("--resolution", default=None, help="Resolution string, e.g. 1920x1080.")
@click.option("--threshold", default=None, type=float,
              help="Override pass/fail threshold (0–1).")
@click.option("--no-report", is_flag=True, default=False, help="Skip HTML report generation.")
@click.option("--json-out", default=None, help="Path to write JSON result.")
@click.option("--config", "config_path", default="config.yaml")
def cmd_compare(url, baseline_img, test_img, resolution, threshold, no_report, json_out, config_path):
    """Compare a baseline and test screenshot pair."""
    config = load_config(config_path)
    ensure_dirs(config)

    if threshold is not None:
        config["comparison"]["pass_threshold"] = threshold
        click.echo(f"  Threshold override: {threshold}")

    # Resolve image paths
    if baseline_img and test_img:
        base_path = Path(baseline_img)
        test_path = Path(test_img)
    elif url:
        slug = url_to_slug(url)
        res_tuple = None
        if resolution:
            w, h = map(int, resolution.lower().split("x"))
            res_tuple = (w, h)
        pair = find_matching_pair(config, slug, resolution=res_tuple)
        if not pair:
            click.echo(f"✗ No matching baseline/test pair found for {url} (resolution={resolution})", err=True)
            click.echo("  Run: python main.py capture --url <url> --mode baseline", err=True)
            click.echo("  Then: python main.py capture --url <url> --mode test", err=True)
            sys.exit(1)
        base_path, test_path = pair
    else:
        click.echo("✗ Provide either --url or both --baseline-img and --test-img.", err=True)
        sys.exit(1)

    res_tuple = None
    if resolution:
        w, h = map(int, resolution.lower().split("x"))
        res_tuple = (w, h)

    # Run comparison
    click.echo(f"\n🔍 Comparing:")
    click.echo(f"   Baseline : {base_path}")
    click.echo(f"   Test     : {test_path}")

    engine = HybridComparisonEngine(config)
    result = engine.compare(
        baseline_path=base_path,
        test_path=test_path,
        url=url or "",
        resolution=res_tuple,
    )

    # Print summary
    score = result.score
    verdict_color = "green" if score.verdict == "PASS" else "red"
    click.echo(f"\n{'─'*50}")
    click.echo(f"  Final Score : {score.final_score:.4f}")
    click.echo(click.style(f"  Verdict     : {score.verdict}", fg=verdict_color, bold=True))
    click.echo(f"  SSIM        : {score.ssim_score:.4f}")
    click.echo(f"  Feature     : {score.feature_score:.4f}")
    click.echo(f"  Edge        : {score.edge_score:.4f}")
    click.echo(f"  Regions     : {len(result.regions)}")
    click.echo(f"  Elapsed     : {result.elapsed_ms:.0f}ms")
    click.echo(f"{'─'*50}")

    if result.regions:
        click.echo("\n  Classified Regions:")
        for r in result.regions[:10]:  # Show first 10
            click.echo(f"    [{r.classification:18s}] conf={r.confidence:.0%}  area={r.area:6,}px²")
        if len(result.regions) > 10:
            click.echo(f"    … and {len(result.regions)-10} more")

    # JSON output
    if json_out:
        out = Path(json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as fh:
            json.dump(result.to_dict(), fh, indent=2)
        click.echo(f"\n  JSON result → {out}")

    # HTML report
    if not no_report:
        gen = ReportGenerator(config)
        report_path = gen.generate(result)
        click.echo(f"  HTML report → {report_path}")

    # Exit code based on verdict
    sys.exit(0 if score.verdict == "PASS" else 1)


# ---------------------------------------------------------------------------
# Full Flow: capture + compare in one command
# ---------------------------------------------------------------------------

@cli.command("run")
@click.option("--url", required=True, help="Target URL.")
@click.option("--baseline", "mode", flag_value="baseline", default=True,
              help="Capture and save as baseline (default).")
@click.option("--test", "mode", flag_value="test",
              help="Capture, compare against baseline, and report.")
@click.option("--resolution", default=None, help="Single resolution, e.g. 1920x1080.")
@click.option("--threshold", default=None, type=float)
@click.option("--no-report", is_flag=True, default=False)
@click.option("--config", "config_path", default="config.yaml")
def cmd_run(url, mode, resolution, threshold, no_report, config_path):
    """
    Full pipeline: capture screenshot then (if --test) compare and report.

    \b
    Examples:
      python main.py run --url https://example.com --baseline
      python main.py run --url https://example.com --test
    """
    config = load_config(config_path)
    ensure_dirs(config)

    if threshold is not None:
        config["comparison"]["pass_threshold"] = threshold

    res_override = None
    res_tuple = None
    if resolution:
        w, h = map(int, resolution.lower().split("x"))
        res_override = [(w, h)]
        res_tuple = (w, h)

    # Step 1: Capture
    click.echo(f"\n📸 Capturing [{mode.upper()}] {url}")
    captures = capture_sync(url, config, mode=mode, resolutions=res_override)

    if not captures:
        click.echo("✗ No screenshots captured.", err=True)
        sys.exit(1)

    for cap in captures:
        click.echo(f"   ✓ {cap['resolution_str']} → {cap['path']}")

    # Step 2: Compare (test mode only)
    if mode == "test":
        click.echo(f"\n🔍 Running comparison…")
        slug = url_to_slug(url)

        from src.utils import get_dir, image_path
        from pathlib import Path

        for cap in captures:
            res = cap["resolution"]
            base_dir = get_dir(config, "baseline")
            base_path = image_path(base_dir, slug, resolution=res)

            if not base_path.exists():
                click.echo(f"  ⚠ Baseline not found for {res} — run with --baseline first.", err=True)
                continue

            test_path = Path(cap["path"])
            engine = HybridComparisonEngine(config)
            result = engine.compare(
                baseline_path=base_path,
                test_path=test_path,
                url=url,
                resolution=res,
            )
            result.resolution_str = cap["resolution_str"]

            score = result.score
            verdict_color = "green" if score.verdict == "PASS" else "red"
            click.echo(f"\n  Resolution {cap['resolution_str']}:")
            click.echo(f"    Score   : {score.final_score:.4f}")
            click.echo(click.style(f"    Verdict : {score.verdict}", fg=verdict_color, bold=True))

            if not no_report:
                gen = ReportGenerator(config)
                report_path = gen.generate(result)
                click.echo(f"    Report  : {report_path}")

        click.echo("")

    else:
        click.echo(f"\n✓ Baseline saved. Run with --test to compare.")


# ---------------------------------------------------------------------------
# Update baseline
# ---------------------------------------------------------------------------

@cli.command("update-baseline")
@click.option("--url", required=True)
@click.option("--resolution", default=None)
@click.option("--config", "config_path", default="config.yaml")
def cmd_update_baseline(url, resolution, config_path):
    """Re-capture and overwrite baseline screenshots."""
    config = load_config(config_path)
    ensure_dirs(config)

    res_override = None
    if resolution:
        w, h = map(int, resolution.lower().split("x"))
        res_override = [(w, h)]

    click.echo(f"⟳ Updating baseline for {url}…")
    results = capture_sync(url, config, mode="baseline", resolutions=res_override)
    click.echo(f"✓ Baseline updated ({len(results)} screenshot(s))")


# ---------------------------------------------------------------------------
# Train autoencoder
# ---------------------------------------------------------------------------

@cli.command("train-ae")
@click.option("--image-dir", default="baseline_images", help="Directory of training images.")
@click.option("--model-path", default="models/autoencoder.pth", help="Output model path.")
@click.option("--epochs", default=20, type=int)
@click.option("--batch-size", default=8, type=int)
@click.option("--lr", default=1e-3, type=float)
@click.option("--config", "config_path", default="config.yaml")
def cmd_train_ae(image_dir, model_path, epochs, batch_size, lr, config_path):
    """Train the optional autoencoder on baseline images."""
    try:
        from models.autoencoder import train_autoencoder
        config = load_config(config_path)
        click.echo(f"🧠 Training autoencoder on {image_dir}…")
        train_autoencoder(image_dir, model_path, config, epochs=epochs, batch_size=batch_size, lr=lr)
        click.echo(f"✓ Model saved → {model_path}")
    except ImportError as exc:
        click.echo(f"✗ PyTorch not installed: {exc}", err=True)
        sys.exit(1)


# ---------------------------------------------------------------------------
# Info / status
# ---------------------------------------------------------------------------

@cli.command("status")
@click.option("--config", "config_path", default="config.yaml")
def cmd_status(config_path):
    """Print system status and directory stats."""
    config = load_config(config_path)
    ensure_dirs(config)

    from src.utils import get_dir
    click.echo("\n📂 Directory Status:")
    for key in ["baseline", "test", "diff", "heatmaps", "reports"]:
        d = get_dir(config, key)
        files = list(d.glob("*"))
        click.echo(f"   {key:12s}: {d}  ({len(files)} files)")

    click.echo("\n⚙  Config:")
    cmp = config.get("comparison", {})
    click.echo(f"   Threshold  : {cmp.get('pass_threshold', 0.85)}")
    click.echo(f"   SSIM weight: {cmp.get('ssim_weight', 0.4)}")
    click.echo(f"   Feat weight: {cmp.get('feature_weight', 0.3)}")
    click.echo(f"   Edge weight: {cmp.get('edge_weight', 0.3)}")
    click.echo(f"   AE enabled : {config.get('autoencoder', {}).get('enabled', False)}")

    click.echo("\n📦 Dependency Check:")
    deps = {
        "opencv-python": "cv2",
        "scikit-image": "skimage",
        "numpy": "numpy",
        "playwright": "playwright",
        "jinja2": "jinja2",
        "matplotlib": "matplotlib",
        "torch (optional)": "torch",
    }
    for name, mod in deps.items():
        try:
            __import__(mod)
            click.echo(click.style(f"   ✓ {name}", fg="green"))
        except ImportError:
            optional = "(optional)" in name
            marker = "⚠" if optional else "✗"
            color = "yellow" if optional else "red"
            click.echo(click.style(f"   {marker} {name}", fg=color))

    click.echo("")


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cli()
