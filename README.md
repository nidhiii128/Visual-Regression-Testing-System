# 🔍 Hybrid Machine Vision System
### Intelligent Visual Regression & Anomaly Detection for Web Applications

A production-grade, multi-stage computer vision pipeline that detects, classifies, and visualises UI differences between baseline and test screenshots.

---

## 📐 Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     CLI (main.py)                           │
└──────────────────┬──────────────────────────────────────────┘
                   │
      ┌────────────▼────────────┐
      │   Screenshot Capture    │  ← Playwright, multi-resolution
      │   (src/capture.py)      │
      └────────────┬────────────┘
                   │
      ┌────────────▼────────────┐
      │   Image Alignment       │  ← ORB + Homography (RANSAC)
      │   (src/alignment.py)    │
      └────────────┬────────────┘
                   │
      ┌────────────▼────────────┐
      │   Smart Masking         │  ← Manual + Auto-detected masks
      │   (src/masking.py)      │
      └────────────┬────────────┘
                   │
      ┌────────────▼────────────┐
      │  Hybrid Comparison      │
      │  Engine (src/compare.py)│
      │                         │
      │  Stage 1: SSIM          │  ← scikit-image
      │  Stage 2: Feature Match │  ← ORB/SIFT keypoints
      │  Stage 3: Edge Analysis │  ← Canny IoU
      │  Stage 4: Autoencoder*  │  ← PyTorch CNN (optional)
      └────────────┬────────────┘
                   │
      ┌────────────▼────────────┐
      │   Change Classifier     │  ← Layout/Missing/New/Color/Text
      │   (src/classifier.py)   │
      └────────────┬────────────┘
                   │
      ┌────────────▼────────────┐
      │   Weighted Scorer       │  ← 0.4·SSIM + 0.3·Feat + 0.3·Edge
      │   (src/scoring.py)      │
      └────────────┬────────────┘
                   │
      ┌────────────▼────────────┐
      │   HTML Report           │  ← Self-contained, base64 images
      │   (src/report.py)       │
      └─────────────────────────┘
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
# Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate      # Linux/Mac
.venv\Scripts\activate         # Windows

# Install Python packages
pip install -r requirements.txt

# Install Playwright browsers
playwright install chromium
```

### 2. Capture baseline

```bash
python main.py run --url "https://example.com" --baseline
```

### 3. Capture test & compare

```bash
python main.py run --url "https://example.com" --test
```

The system will:
- Capture a fresh screenshot
- Align it to the baseline
- Run all 3 (or 4) comparison stages
- Classify detected differences
- Compute a weighted score
- Generate an HTML report in `reports/`

---

## 📟 CLI Reference

### `run` — Full pipeline
```bash
python main.py run --url <URL> --baseline         # Save baseline
python main.py run --url <URL> --test             # Capture + compare
python main.py run --url <URL> --test --threshold 0.92
python main.py run --url <URL> --test --resolution 1280x720
```

### `capture` — Screenshot only
```bash
python main.py capture --url <URL> --mode baseline
python main.py capture --url <URL> --mode test
```

### `compare` — Compare existing images
```bash
# Auto-locate by URL
python main.py compare --url "https://example.com" --resolution 1920x1080

# Explicit paths
python main.py compare \
  --baseline-img baseline_images/example_com_1920x1080.png \
  --test-img     test_images/example_com_1920x1080.png

# With JSON output
python main.py compare --url <URL> --json-out results/run1.json
```

### `update-baseline` — Refresh baseline
```bash
python main.py update-baseline --url "https://example.com"
```

### `train-ae` — Train autoencoder (optional)
```bash
python main.py train-ae \
  --image-dir baseline_images \
  --model-path models/autoencoder.pth \
  --epochs 30
```

### `status` — Check system
```bash
python main.py status
```

---

## ⚙️ Configuration (`config.yaml`)

```yaml
comparison:
  ssim_weight: 0.4        # Weight for SSIM stage
  feature_weight: 0.3     # Weight for feature matching stage
  edge_weight: 0.3        # Weight for edge analysis stage
  pass_threshold: 0.85    # Score >= this → PASS

  feature:
    method: "ORB"         # ORB (fast) or SIFT (robust)
    max_keypoints: 500

alignment:
  enabled: true           # Auto-align test to baseline

autoencoder:
  enabled: false          # Set true after training
  model_path: "models/autoencoder.pth"
```

---

## 🎭 Manual Masking (`masks.yaml`)

Create a `masks.yaml` to exclude dynamic regions from comparison:

```yaml
"https://example.com":
  masks:
    - {x: 0, y: 0, width: 1920, height: 80, label: "navigation"}
    - {x: 100, y: 500, width: 300, height: 250, label: "ad-slot"}
  "375x812":
    - {x: 0, y: 0, width: 375, height: 60, label: "mobile-nav"}
```

---

## 📊 Scoring System

```
Final Score = 0.4 × SSIM + 0.3 × FeatureMatch + 0.3 × EdgeIoU
```

| Score Range | Meaning                         |
|-------------|----------------------------------|
| 0.95 – 1.00 | Near-identical, no regressions   |
| 0.85 – 0.95 | Minor acceptable differences     |
| 0.70 – 0.85 | Moderate changes, review needed  |
| < 0.70      | Significant regression detected  |

---

## 🏷 Change Classifications

| Label            | Meaning                                     |
|-----------------|---------------------------------------------|
| `layout_shift`   | Large structural displacement of elements   |
| `missing_element`| Content present in baseline, gone in test  |
| `new_element`    | Content not in baseline, appears in test   |
| `color_change`   | Same structure, different colours           |
| `text_change`    | Text content or font rendering changed      |
| `unknown`        | Does not match any heuristic                |

---

## 📁 Project Structure

```
vision_system/
├── main.py                  # CLI entry point
├── config.yaml              # All configuration
├── masks.yaml               # Optional manual masks
├── requirements.txt
├── README.md
│
├── src/
│   ├── __init__.py
│   ├── capture.py           # Playwright screenshot capture
│   ├── compare.py           # Hybrid comparison engine
│   ├── features.py          # ORB/SIFT + Canny edge analysis
│   ├── masking.py           # Manual + auto smart masking
│   ├── alignment.py         # Homography image alignment
│   ├── classifier.py        # Change classification engine
│   ├── scoring.py           # Weighted scoring system
│   ├── report.py            # HTML report generator
│   └── utils.py             # Shared utilities
│
├── models/
│   ├── __init__.py
│   └── autoencoder.py       # Optional CNN autoencoder (PyTorch)
│
├── baseline_images/         # Baseline screenshots
├── test_images/             # Test screenshots
├── diff_images/             # Diff overlays + annotated images
├── heatmaps/                # Pixel difference heatmaps
└── reports/                 # HTML reports
```

---

## 🔧 CI/CD Integration

```bash
# Returns exit code 0 on PASS, 1 on FAIL
python main.py run --url "https://staging.example.com" --test --threshold 0.90
echo "Exit code: $?"
```

**GitHub Actions example:**
```yaml
- name: Visual Regression Test
  run: python main.py run --url ${{ env.STAGING_URL }} --test
  env:
    STAGING_URL: https://staging.example.com
```

---

## 🧪 Running Without a Browser (existing images)

```bash
python main.py compare \
  --baseline-img path/to/baseline.png \
  --test-img path/to/test.png \
  --no-report   # Skip HTML generation
```

---

## 📄 License

MIT — Free for commercial and personal use.
