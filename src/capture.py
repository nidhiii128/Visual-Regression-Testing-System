"""
capture.py — Screenshot capture module using Playwright.

Supports full-page screenshots at multiple resolutions,
with structured output directories and optional wait strategies.
"""

import asyncio
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
from datetime import datetime

from src.utils import (
    setup_logger, url_to_slug, image_path, ensure_dirs,
    get_dir, format_resolution, elapsed_ms
)

logger = setup_logger("capture")


# ---------------------------------------------------------------------------
# Core Capture
# ---------------------------------------------------------------------------

class ScreenshotCapture:
    """
    Captures full-page screenshots using Playwright at multiple resolutions.

    Usage:
        capture = ScreenshotCapture(config)
        paths = await capture.capture(url, mode="baseline")
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.capture_cfg = config.get("capture", {})
        self.resolutions: List[List[int]] = self.capture_cfg.get(
            "resolutions", [[1920, 1080]]
        )
        self.timeout: int = self.capture_cfg.get("timeout", 30000)
        self.wait_until: str = self.capture_cfg.get("wait_until", "networkidle")
        self.full_page: bool = self.capture_cfg.get("full_page", True)
        ensure_dirs(config)

    async def capture(
        self,
        url: str,
        mode: str = "baseline",
        resolutions: Optional[List[Tuple[int, int]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Capture screenshots for the given URL at all configured resolutions.

        Args:
            url: Target URL to capture.
            mode: 'baseline' or 'test' — determines output directory.
            resolutions: Override resolution list (optional).

        Returns:
            List of dicts with keys: url, resolution, path, mode, timestamp.
        """
        from playwright.async_api import async_playwright

        res_list = resolutions or self.resolutions
        slug = url_to_slug(url)
        out_dir = get_dir(self.config, mode if mode in ("baseline", "test") else "test")

        results = []
        start = datetime.now()

        logger.info(f"Capturing [{mode.upper()}] {url} at {len(res_list)} resolution(s)…")

        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True)

            for res in res_list:
                width, height = int(res[0]), int(res[1])
                page = await browser.new_page(
                    viewport={"width": width, "height": height}
                )

                try:
                    await page.goto(url, wait_until=self.wait_until, timeout=self.timeout)
                    # Extra stability: wait for fonts / lazy images
                    await page.wait_for_timeout(800)

                    dest = image_path(out_dir, slug, resolution=(width, height))
                    await page.screenshot(
                        path=str(dest),
                        full_page=self.full_page,
                        type="png",
                    )

                    result = {
                        "url": url,
                        "slug": slug,
                        "resolution": (width, height),
                        "resolution_str": format_resolution((width, height)),
                        "path": str(dest),
                        "mode": mode,
                        "timestamp": datetime.now().isoformat(),
                    }
                    results.append(result)
                    logger.info(f"  ✓ {format_resolution((width, height))} → {dest.name}")

                except Exception as exc:
                    logger.error(f"  ✗ {format_resolution((width, height))} failed: {exc}")
                finally:
                    await page.close()

            await browser.close()

        logger.info(f"Capture complete in {elapsed_ms(start):.0f}ms — {len(results)} screenshot(s)")
        return results


# ---------------------------------------------------------------------------
# Sync wrapper (for CLI use)
# ---------------------------------------------------------------------------

def capture_sync(
    url: str,
    config: Dict[str, Any],
    mode: str = "baseline",
    resolutions: Optional[List[Tuple[int, int]]] = None,
) -> List[Dict[str, Any]]:
    """
    Synchronous wrapper around ScreenshotCapture.capture().

    Args:
        url: Target URL.
        config: Parsed config dict.
        mode: 'baseline' or 'test'.
        resolutions: Optional resolution override.

    Returns:
        List of capture result dicts.
    """
    capturer = ScreenshotCapture(config)
    return asyncio.run(capturer.capture(url, mode=mode, resolutions=resolutions))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def list_captured_images(config: Dict[str, Any], mode: str = "baseline") -> List[Path]:
    """Return all PNG files in the specified mode directory."""
    directory = get_dir(config, mode)
    return sorted(directory.glob("*.png"))


def find_matching_pair(
    config: Dict[str, Any],
    slug: str,
    resolution: Optional[Tuple[int, int]] = None,
) -> Optional[Tuple[Path, Path]]:
    """
    Find baseline and test image paths for a slug+resolution pair.

    Returns:
        (baseline_path, test_path) or None if either is missing.
    """
    baseline_dir = get_dir(config, "baseline")
    test_dir = get_dir(config, "test")

    baseline = image_path(baseline_dir, slug, resolution=resolution)
    test = image_path(test_dir, slug, resolution=resolution)

    if baseline.exists() and test.exists():
        return baseline, test
    return None
