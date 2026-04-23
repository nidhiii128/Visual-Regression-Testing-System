"""
app.py - Flask Web Dashboard for the Hybrid Machine Vision System.

Plug-and-play with your existing src/ modules.
Run: python app.py
Then open: http://localhost:5000
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import glob
import json
import base64
import logging
from pathlib import Path
from datetime import datetime

from flask import Flask, jsonify, render_template_string, request, send_file

# ── Import your existing modules ────────────────────────────────────────────
from src.utils import load_config, ensure_dirs, setup_logger, url_to_slug, get_dir, image_path
from src.capture import capture_sync, find_matching_pair
from src.compare import HybridComparisonEngine
from src.report import ReportGenerator

# ── App setup ───────────────────────────────────────────────────────────────
app = Flask(__name__)
logger = setup_logger("dashboard")
config = load_config("config.yaml")
ensure_dirs(config)

PORT = int(os.environ.get("PORT", 5000))

# ── Helpers ──────────────────────────────────────────────────────────────────

def img_to_b64(path):
    p = Path(path)
    if not p.exists():
        return ""
    with open(p, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()

def list_pngs(folder):
    d = Path(folder)
    if not d.exists():
        return []
    return sorted([p.name for p in d.glob("*.png")])

def list_reports():
    d = get_dir(config, "reports")
    if not d.exists():
        return []
    return sorted([p.name for p in d.glob("*.html")], reverse=True)


# ── Dashboard HTML ───────────────────────────────────────────────────────────

DASHBOARD = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>Machine Vision Dashboard</title>
<style>
  :root{--bg:#0f172a;--sur:#1e293b;--bdr:#334155;--txt:#e2e8f0;
        --mut:#94a3b8;--acc:#38bdf8;--grn:#22c55e;--red:#ef4444;--ylw:#f59e0b}
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:var(--bg);color:var(--txt);font-family:'Segoe UI',system-ui,sans-serif}
  nav{background:var(--sur);border-bottom:1px solid var(--bdr);
      padding:.9rem 2rem;display:flex;align-items:center;gap:1rem}
  .logo{font-size:1.15rem;font-weight:800;color:var(--acc)}
  .logo span{color:var(--txt)}
  .nav-sub{color:var(--mut);font-size:.82rem}
  .container{max-width:1200px;margin:0 auto;padding:2rem}
  .grid2{display:grid;grid-template-columns:1fr 1fr;gap:1.5rem;margin-bottom:1.5rem}
  .grid3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:1.5rem;margin-bottom:1.5rem}
  .card{background:var(--sur);border:1px solid var(--bdr);border-radius:10px;padding:1.5rem}
  .card h2{font-size:.95rem;font-weight:700;color:var(--acc);
            margin-bottom:1.1rem;padding-bottom:.5rem;border-bottom:1px solid var(--bdr)}
  label{display:block;font-size:.78rem;color:var(--mut);margin-bottom:.25rem}
  input,select{width:100%;background:#0f172a;border:1px solid var(--bdr);border-radius:6px;
               color:var(--txt);padding:.5rem .75rem;font-size:.88rem;margin-bottom:.85rem}
  input:focus,select:focus{outline:none;border-color:var(--acc)}
  .btn{display:inline-block;background:var(--acc);color:#0f172a;border:none;
       border-radius:6px;padding:.55rem 1.2rem;font-size:.88rem;font-weight:700;
       cursor:pointer;transition:opacity .15s;width:100%}
  .btn:hover{opacity:.85}
  .btn-grn{background:var(--grn)}
  .btn-red{background:var(--red);color:#fff}
  .btn-sm{width:auto;padding:.3rem .8rem;font-size:.78rem}
  .out{margin-top:.9rem;padding:.75rem;border-radius:6px;font-size:.82rem;
       border:1px solid var(--bdr);display:none;white-space:pre-wrap;
       font-family:monospace;max-height:200px;overflow-y:auto}
  .out.info{border-color:var(--acc);background:#0c1a2e}
  .out.pass{border-color:var(--grn);background:#0a1f0a}
  .out.fail{border-color:var(--red);background:#1f0a0a}
  .score-bar{display:flex;gap:1rem;margin-top:.9rem;flex-wrap:wrap}
  .score-pill{background:#0f172a;border:1px solid var(--bdr);border-radius:6px;
              padding:.4rem .8rem;font-size:.78rem;text-align:center;min-width:90px}
  .score-pill .lbl{color:var(--mut);font-size:.68rem;text-transform:uppercase}
  .score-pill .val{font-weight:800;font-size:1.1rem;margin-top:.1rem}
  .high{color:var(--grn)} .mid{color:var(--ylw)} .low{color:var(--red)}
  .preview{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:1rem}
  .preview div{text-align:center;font-size:.72rem;color:var(--mut)}
  .preview img{width:100%;border-radius:4px;border:1px solid var(--bdr);display:block}
  table{width:100%;border-collapse:collapse;font-size:.82rem}
  th{text-align:left;color:var(--mut);font-size:.72rem;text-transform:uppercase;
     letter-spacing:.05em;border-bottom:1px solid var(--bdr);padding:.4rem .6rem}
  td{padding:.4rem .6rem;border-bottom:1px solid #1e293b}
  td a{color:var(--acc);text-decoration:none}
  td a:hover{text-decoration:underline}
  .badge{display:inline-block;padding:.15rem .5rem;border-radius:3px;
         font-size:.7rem;font-weight:700}
  .badge-pass{background:rgba(34,197,94,.2);color:var(--grn)}
  .badge-fail{background:rgba(239,68,68,.2);color:var(--red)}
  .tabs{display:flex;gap:.5rem;margin-bottom:1.5rem;flex-wrap:wrap}
  .tab{padding:.5rem 1.2rem;border-radius:6px;border:1px solid var(--bdr);
       background:var(--sur);color:var(--mut);cursor:pointer;font-size:.85rem;font-weight:600}
  .tab.active{background:var(--acc);color:#0f172a;border-color:var(--acc)}
  .tab-content{display:none} .tab-content.active{display:block}
  .stat-row{display:flex;gap:1.5rem;margin-bottom:1.5rem;flex-wrap:wrap}
  .stat{background:var(--sur);border:1px solid var(--bdr);border-radius:8px;
        padding:.8rem 1.2rem;min-width:120px}
  .stat .lbl{font-size:.7rem;text-transform:uppercase;color:var(--mut)}
  .stat .val{font-size:1.6rem;font-weight:800;margin-top:.1rem}
  @media(max-width:700px){.grid2,.grid3{grid-template-columns:1fr}.preview{grid-template-columns:1fr}}
</style>
</head>
<body>

<nav>
  <div class="logo">Machine<span>Vision</span></div>
  <div class="nav-sub">Visual Regression &amp; Anomaly Detection Dashboard</div>
</nav>

<div class="container">

  <!-- Tabs -->
  <div class="tabs">
    <div class="tab active" onclick="switchTab('capture')">📸 Capture</div>
    <div class="tab" onclick="switchTab('compare')">🔍 Compare</div>
    <div class="tab" onclick="switchTab('reports')">📄 Reports</div>
    <div class="tab" onclick="switchTab('images')">🖼 Images</div>
    <div class="tab" onclick="switchTab('status')">⚙️ Status</div>
  </div>

  <!-- ── CAPTURE TAB ── -->
  <div id="tab-capture" class="tab-content active">
    <div class="grid2">
      <div class="card">
        <h2>📸 Capture Screenshot</h2>
        <label>URL</label>
        <input id="cap-url" type="url" placeholder="https://example.com"/>
        <label>Mode</label>
        <select id="cap-mode">
          <option value="baseline">Baseline (save as reference)</option>
          <option value="test">Test (for comparison)</option>
        </select>
        <label>Resolution Override (optional)</label>
        <select id="cap-res">
          <option value="">Use all config resolutions</option>
          <option value="1920x1080">1920×1080 Desktop</option>
          <option value="1280x720">1280×720 Laptop</option>
          <option value="375x812">375×812 Mobile</option>
        </select>
        <button class="btn" onclick="doCapture()">Capture</button>
        <div id="cap-out" class="out"></div>
      </div>

      <div class="card">
        <h2>🔄 Update Baseline</h2>
        <label>URL (re-capture and overwrite baseline)</label>
        <input id="upd-url" type="url" placeholder="https://example.com"/>
        <label>Resolution Override (optional)</label>
        <select id="upd-res">
          <option value="">All resolutions</option>
          <option value="1920x1080">1920×1080</option>
          <option value="1280x720">1280×720</option>
          <option value="375x812">375×812</option>
        </select>
        <button class="btn btn-red" onclick="doUpdateBaseline()">Update Baseline</button>
        <div id="upd-out" class="out"></div>
      </div>
    </div>
  </div>

  <!-- ── COMPARE TAB ── -->
  <div id="tab-compare" class="tab-content">
    <div class="card" style="margin-bottom:1.5rem">
      <h2>🔍 Run Comparison</h2>
      <div class="grid2">
        <div>
          <label>URL</label>
          <input id="cmp-url" type="url" placeholder="https://example.com"/>
          <label>Resolution</label>
          <select id="cmp-res">
            <option value="1920x1080">1920×1080 Desktop</option>
            <option value="1280x720">1280×720 Laptop</option>
            <option value="375x812">375×812 Mobile</option>
          </select>
        </div>
        <div>
          <label>Threshold Override (0–1, blank = use config)</label>
          <input id="cmp-thresh" type="number" min="0" max="1" step="0.01" placeholder="0.85"/>
          <label>&nbsp;</label>
          <button class="btn btn-grn" onclick="doCompare()" style="margin-top:.5rem">Run Comparison</button>
        </div>
      </div>
      <div id="cmp-out" class="out"></div>
      <div id="cmp-scores" class="score-bar" style="display:none"></div>
      <div id="cmp-preview" class="preview" style="display:none"></div>
    </div>
  </div>

  <!-- ── REPORTS TAB ── -->
  <div id="tab-reports" class="tab-content">
    <div class="card">
      <h2>📄 Saved Reports</h2>
      <table>
        <thead><tr><th>Filename</th><th>Date</th><th>Action</th></tr></thead>
        <tbody id="reports-tbody"><tr><td colspan="3">Loading…</td></tr></tbody>
      </table>
    </div>
  </div>

  <!-- ── IMAGES TAB ── -->
  <div id="tab-images" class="tab-content">
    <div class="grid3">
      <div class="card">
        <h2>📐 Baseline Images</h2>
        <table><thead><tr><th>File</th></tr></thead>
        <tbody id="bl-tbody"><tr><td>Loading…</td></tr></tbody></table>
      </div>
      <div class="card">
        <h2>🖥 Test Images</h2>
        <table><thead><tr><th>File</th></tr></thead>
        <tbody id="tst-tbody"><tr><td>Loading…</td></tr></tbody></table>
      </div>
      <div class="card">
        <h2>🔴 Diff Images</h2>
        <table><thead><tr><th>File</th></tr></thead>
        <tbody id="diff-tbody"><tr><td>Loading…</td></tr></tbody></table>
      </div>
    </div>
  </div>

  <!-- ── STATUS TAB ── -->
  <div id="tab-status" class="tab-content">
    <div class="card">
      <h2>⚙️ System Status</h2>
      <div id="status-content">Loading…</div>
    </div>
  </div>

</div><!-- /container -->

<script>
// ── Tab switching ──────────────────────────────────────────────────────────
function switchTab(name) {
  document.querySelectorAll('.tab').forEach((t,i) => t.classList.remove('active'));
  document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab')[['capture','compare','reports','images','status'].indexOf(name)].classList.add('active');
  document.getElementById('tab-'+name).classList.add('active');
  if (name === 'reports') loadReports();
  if (name === 'images')  loadImages();
  if (name === 'status')  loadStatus();
}

// ── API helpers ────────────────────────────────────────────────────────────
async function post(url, data) {
  const r = await fetch(url, {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
  return r.json();
}
async function get(url) { return (await fetch(url)).json(); }

function show(id, text, cls) {
  const el = document.getElementById(id);
  el.textContent = text; el.className = 'out '+cls; el.style.display = 'block';
}

function scoreClass(v) { return v >= 0.85 ? 'high' : v >= 0.6 ? 'mid' : 'low'; }

// ── Capture ────────────────────────────────────────────────────────────────
async function doCapture() {
  const url  = document.getElementById('cap-url').value.trim();
  const mode = document.getElementById('cap-mode').value;
  const res  = document.getElementById('cap-res').value;
  if (!url) { show('cap-out','⚠ Enter a URL','fail'); return; }
  show('cap-out','Launching browser and capturing…','info');
  const r = await post('/api/capture', {url, mode, resolution: res||null});
  show('cap-out', r.message || JSON.stringify(r,null,2), r.success?'pass':'fail');
}

// ── Update baseline ────────────────────────────────────────────────────────
async function doUpdateBaseline() {
  const url = document.getElementById('upd-url').value.trim();
  const res = document.getElementById('upd-res').value;
  if (!url) { show('upd-out','⚠ Enter a URL','fail'); return; }
  show('upd-out','Re-capturing baseline…','info');
  const r = await post('/api/capture', {url, mode:'baseline', resolution: res||null});
  show('upd-out', r.message || JSON.stringify(r,null,2), r.success?'pass':'fail');
}

// ── Compare ────────────────────────────────────────────────────────────────
async function doCompare() {
  const url    = document.getElementById('cmp-url').value.trim();
  const res    = document.getElementById('cmp-res').value;
  const thresh = document.getElementById('cmp-thresh').value;
  if (!url) { show('cmp-out','⚠ Enter a URL','fail'); return; }
  show('cmp-out','Running hybrid comparison (SSIM + Feature + Edge)…','info');
  document.getElementById('cmp-scores').style.display = 'none';
  document.getElementById('cmp-preview').style.display = 'none';

  const r = await post('/api/compare', {
    url, resolution: res,
    threshold: thresh ? parseFloat(thresh) : null
  });

  if (r.error) { show('cmp-out', '❌ '+r.error, 'fail'); return; }

  const cls = r.passed ? 'pass' : 'fail';
  const verdict = r.passed ? '✅ PASS' : '❌ FAIL';
  show('cmp-out',
    `${verdict}\nFinal Score : ${r.final_score}\nSSIM        : ${r.ssim_score}\nFeature     : ${r.feature_score}\nEdge        : ${r.edge_score}\nRegions     : ${r.num_regions}\nElapsed     : ${r.elapsed_ms}ms\nReport      : ${r.report_path||'N/A'}`,
    cls);

  // Score pills
  const sb = document.getElementById('cmp-scores');
  sb.style.display = 'flex';
  sb.innerHTML = ['Final|'+r.final_score,'SSIM|'+r.ssim_score,
                  'Feature|'+r.feature_score,'Edge|'+r.edge_score]
    .map(s => { const [l,v]=s.split('|'); const f=parseFloat(v);
      return `<div class="score-pill"><div class="lbl">${l}</div>
              <div class="val ${scoreClass(f)}">${f.toFixed(3)}</div></div>`; }).join('');

  // Image previews
  if (r.baseline_b64 || r.test_b64 || r.diff_b64) {
    const pv = document.getElementById('cmp-preview');
    pv.style.display = 'grid';
    pv.innerHTML = `
      <div><div>Baseline</div><img src="${r.baseline_b64}" onerror="this.style.display='none'"/></div>
      <div><div>Test</div><img src="${r.test_b64}" onerror="this.style.display='none'"/></div>
      <div><div>Diff</div><img src="${r.diff_b64}" onerror="this.style.display='none'"/></div>`;
  }
}

// ── Load lists ─────────────────────────────────────────────────────────────
async function loadReports() {
  const d = await get('/api/reports');
  document.getElementById('reports-tbody').innerHTML = d.files.length
    ? d.files.map(f => {
        const date = f.replace('report_','').replace('.html','').split('_').slice(-2).join(' ');
        return `<tr><td>${f}</td><td>${date}</td>
          <td><a href="/api/report/${f}" target="_blank">Open ↗</a></td></tr>`;
      }).join('')
    : '<tr><td colspan="3" style="color:var(--mut)">No reports yet</td></tr>';
}

async function loadImages() {
  const [bl, tst, diff] = await Promise.all([
    get('/api/images/baseline'), get('/api/images/test'), get('/api/images/diff')
  ]);
  const rows = files => files.length
    ? files.map(f => `<tr><td>${f}</td></tr>`).join('')
    : '<tr><td style="color:var(--mut)">None</td></tr>';
  document.getElementById('bl-tbody').innerHTML   = rows(bl.files);
  document.getElementById('tst-tbody').innerHTML  = rows(tst.files);
  document.getElementById('diff-tbody').innerHTML = rows(diff.files);
}

async function loadStatus() {
  const d = await get('/api/status');
  document.getElementById('status-content').innerHTML = `
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:1rem;margin-bottom:1.5rem">
      ${Object.entries(d.dirs).map(([k,v]) => `
        <div class="stat"><div class="lbl">${k}</div>
        <div class="val" style="font-size:1.1rem;color:var(--acc)">${v.count} files</div>
        <div style="font-size:.7rem;color:var(--mut);margin-top:.2rem">${v.path}</div></div>`).join('')}
    </div>
    <h2 style="margin-bottom:.8rem">Config</h2>
    <table><thead><tr><th>Setting</th><th>Value</th></tr></thead><tbody>
      ${Object.entries(d.config).map(([k,v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join('')}
    </tbody></table>`;
}
</script>
</body>
</html>"""


# ── API Routes ────────────────────────────────────────────────────────────────

@app.route("/")
def dashboard():
    return render_template_string(DASHBOARD)


@app.route("/api/capture", methods=["POST"])
def api_capture():
    data = request.get_json(force=True)
    url  = data.get("url")
    mode = data.get("mode", "baseline")
    res  = data.get("resolution")   # e.g. "1280x720" or None

    if not url:
        return jsonify({"success": False, "error": "url is required"}), 400

    res_override = None
    if res:
        w, h = map(int, res.lower().split("x"))
        res_override = [(w, h)]

    try:
        results = capture_sync(url, config, mode=mode, resolutions=res_override)
        lines = [f"  {r['resolution_str']} → {r['path']}" for r in results]
        msg = f"✅ Captured {len(results)} screenshot(s) [{mode.upper()}]\n" + "\n".join(lines)
        return jsonify({"success": True, "message": msg, "captures": results})
    except Exception as exc:
        logger.exception("Capture failed")
        return jsonify({"success": False, "error": str(exc)}), 500


@app.route("/api/compare", methods=["POST"])
def api_compare():
    data      = request.get_json(force=True)
    url       = data.get("url")
    res_str   = data.get("resolution", "1280x720")
    threshold = data.get("threshold")

    if not url:
        return jsonify({"error": "url is required"}), 400

    # Apply threshold override
    if threshold is not None:
        config["comparison"]["pass_threshold"] = float(threshold)

    # Parse resolution
    try:
        w, h = map(int, res_str.lower().split("x"))
        res_tuple = (w, h)
    except Exception:
        return jsonify({"error": f"Invalid resolution: {res_str}"}), 400

    # Find matching baseline/test pair
    slug = url_to_slug(url)
    pair = find_matching_pair(config, slug, resolution=res_tuple)
    if not pair:
        return jsonify({
            "error": (
                f"No baseline/test pair found for {url} at {res_str}. "
                "Capture a baseline first, then a test screenshot."
            )
        }), 404

    base_path, test_path = pair

    try:
        engine = HybridComparisonEngine(config)
        result = engine.compare(
            baseline_path=base_path,
            test_path=test_path,
            url=url,
            resolution=res_tuple,
        )

        # Generate HTML report
        gen = ReportGenerator(config)
        report_path = gen.generate(result)

        score = result.score
        return jsonify({
            "passed":        score.verdict == "PASS",
            "final_score":   round(score.final_score, 4),
            "ssim_score":    round(score.ssim_score, 4),
            "feature_score": round(score.feature_score, 4),
            "edge_score":    round(score.edge_score, 4),
            "num_regions":   len(result.regions),
            "elapsed_ms":    round(result.elapsed_ms, 1),
            "report_path":   str(report_path),
            "baseline_b64":  img_to_b64(result.baseline_path),
            "test_b64":      img_to_b64(result.test_path),
            "diff_b64":      img_to_b64(result.diff_path),
        })
    except Exception as exc:
        logger.exception("Comparison failed")
        return jsonify({"error": str(exc)}), 500


@app.route("/api/images/<folder>")
def api_images(folder):
    folder_map = {
        "baseline": get_dir(config, "baseline"),
        "test":     get_dir(config, "test"),
        "diff":     get_dir(config, "diff"),
        "heatmaps": get_dir(config, "heatmaps"),
    }
    if folder not in folder_map:
        return jsonify({"error": "unknown folder"}), 404
    return jsonify({"files": list_pngs(folder_map[folder])})


@app.route("/api/reports")
def api_reports():
    return jsonify({"files": list_reports()})


@app.route("/api/report/<filename>")
def api_serve_report(filename):
    report_dir = get_dir(config, "reports")
    path = report_dir / filename
    if not path.exists():
        return jsonify({"error": "Report not found"}), 404
    return send_file(str(path.resolve()))


@app.route("/api/status")
def api_status():
    dirs = {}
    for key in ["baseline", "test", "diff", "heatmaps", "reports"]:
        d = get_dir(config, key)
        files = list(d.glob("*")) if d.exists() else []
        dirs[key] = {"path": str(d), "count": len(files)}

    cmp = config.get("comparison", {})
    cfg_summary = {
        "pass_threshold":  cmp.get("pass_threshold", 0.85),
        "ssim_weight":     cmp.get("ssim_weight", 0.4),
        "feature_weight":  cmp.get("feature_weight", 0.3),
        "edge_weight":     cmp.get("edge_weight", 0.3),
        "feature_method":  cmp.get("feature", {}).get("method", "ORB"),
        "ae_enabled":      config.get("autoencoder", {}).get("enabled", False),
        "alignment":       config.get("alignment", {}).get("enabled", True),
    }
    return jsonify({"dirs": dirs, "config": cfg_summary})


# ── Entry ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"\n🔬  Machine Vision Dashboard → http://localhost:{PORT}\n")
    app.run(host="0.0.0.0", port=PORT, debug=False)
