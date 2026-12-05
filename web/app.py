"""
Inference Intelligence Dashboard — Flask server
------------------------------------------------
Serves the profiler UI and JSON API endpoints.
Drop this file next to your web/ directory and run:
    python app.py
Then open http://127.0.0.1:5000
"""

import json
from pathlib import Path

from flask import Flask, Response, jsonify, send_from_directory

app = Flask(__name__, static_folder=None)

PROJECT_ROOT        = Path(__file__).resolve().parents[1]
PROFILE_DIR         = PROJECT_ROOT / "web" / "data" / "profiles"
LATEST_PROFILE_PATH = PROFILE_DIR / "latest_profile.json"
HISTORY_DIR         = PROFILE_DIR / "history"
STATIC_DIR          = Path(__file__).resolve().parent / "static"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _read_json(path: Path):
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
@app.get("/api/profile/latest")
def api_latest():
    payload = _read_json(LATEST_PROFILE_PATH)
    if payload is None:
        return jsonify({"error": "No profile data yet. Run the profiler first."}), 404
    return jsonify(payload)


@app.get("/api/profile/history")
def api_history_list():
    if not HISTORY_DIR.exists():
        return jsonify({"files": []})
    files = sorted(HISTORY_DIR.glob("profile_*.json"), reverse=True)
    return jsonify({"files": [f.name for f in files]})


@app.get("/api/profile/history/<filename>")
def api_history_file(filename: str):
    safe = HISTORY_DIR / Path(filename).name   # prevent path traversal
    if not safe.exists():
        return jsonify({"error": "File not found."}), 404
    return jsonify(_read_json(safe))


@app.get("/api/optimization/pareto")
def api_optimization_pareto():
    """Return persisted optimization points and their non-dominated front."""
    records = []
    for path in sorted(HISTORY_DIR.glob("optimization_*.json"), reverse=True):
        payload = _read_json(path)
        meta = (payload or {}).get("meta", {})
        objectives = (payload or {}).get("objectives", {})
        if meta.get("profile_type") != "optimization" or not objectives:
            continue
        records.append({
            "id": path.name,
            "run_id": meta.get("optimization_run_id"),
            "combo": meta.get("strategy_combo", ["baseline"]),
            "label": " + ".join(meta.get("strategy_combo", ["baseline"])),
            "model": meta.get("model_path_arg"),
            "input": meta.get("input_path_arg"),
            "device": meta.get("device"),
            "timestamp": meta.get("timestamp_utc"),
            "objectives": objectives,
        })

    directions = {"throughput": "max", "p95_latency_ms": "min", "peak_memory_mb": "min", "overall_health": "max"}

    def dominates(left, right):
        strictly_better = False
        for key, direction in directions.items():
            lv, rv = left["objectives"].get(key), right["objectives"].get(key)
            if lv is None or rv is None:
                return False
            if direction == "max":
                if lv < rv:
                    return False
                strictly_better |= lv > rv
            else:
                if lv > rv:
                    return False
                strictly_better |= lv < rv
        return strictly_better

    frontier = [point for point in records if not any(
      other is not point and dominates(other, point) for other in records
    )]
    frontier_ids = {point["id"] for point in frontier}
    for point in records:
      point["is_frontier"] = point["id"] in frontier_ids

    return jsonify({
      "objectives": directions,
      "points": records,
      "frontier": frontier,
      "runs": sorted({point["run_id"] for point in records if point["run_id"]}),
    })


# ---------------------------------------------------------------------------
# Dashboard (single HTML page — all JS/CSS inline)
# ---------------------------------------------------------------------------
DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Inference Intelligence Dashboard</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500&family=DM+Mono&display=swap" rel="stylesheet">
  <script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

    :root {
      --bg:        #F7F8FA;
      --surface:   #FFFFFF;
      --surface2:  #F1F3F7;
      --border:    rgba(0,0,0,0.08);
      --text:      #1A1A1A;
      --muted:     #6B7280;
      --hint:      #9CA3AF;
      --accent:    #378ADD;
      --success:   #1D9E75;
      --warning:   #EF9F27;
      --danger:    #E24B4A;
      --purple:    #534AB7;
      --radius-md: 8px;
      --radius-lg: 12px;
      --gap:       14px;
    }

    @media (prefers-color-scheme: dark) {
      :root {
        --bg:      #111214;
        --surface: #1C1E21;
        --surface2:#252729;
        --border:  rgba(255,255,255,0.08);
        --text:    #F0F0F0;
        --muted:   #9CA3AF;
        --hint:    #6B7280;
      }
    }

    body {
      font-family: 'DM Sans', sans-serif;
      background: var(--bg);
      color: var(--text);
      font-size: 14px;
      line-height: 1.6;
      min-height: 100vh;
    }

    /* Layout */
    .container { max-width: 1200px; margin: 0 auto; padding: 24px 20px; }

    /* Topbar */
    .topbar { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 20px; flex-wrap: wrap; }
    .topbar-brand { display: flex; align-items: center; gap: 10px; }
    .topbar-brand h1 { font-size: 16px; font-weight: 500; }
    .topbar-brand .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--success); animation: pulse 2s infinite; }
    @keyframes pulse { 0%,100%{opacity:1;} 50%{opacity:0.4;} }
    .badge { font-size: 11px; padding: 3px 10px; border-radius: 20px; background: var(--surface2); border: 1px solid var(--border); color: var(--muted); }
    .ctrl-row { display: flex; gap: 8px; align-items: center; }
    button { font-family: inherit; font-size: 12px; padding: 7px 14px; border-radius: var(--radius-md); border: 1px solid var(--border); background: var(--surface); color: var(--text); cursor: pointer; transition: background 0.15s; }
    button:hover { background: var(--surface2); }
    select { font-family: inherit; font-size: 12px; padding: 7px 10px; border-radius: var(--radius-md); border: 1px solid var(--border); background: var(--surface); color: var(--text); cursor: pointer; }
    .statusbar { font-size: 11px; color: var(--hint); margin-bottom: 16px; min-height: 16px; }

    /* Executive summary */
    .exec-banner {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      padding: 20px;
      display: flex;
      gap: 20px;
      align-items: center;
      flex-wrap: wrap;
      margin-bottom: var(--gap);
    }
    .exec-right { flex: 1; min-width: 200px; }
    .exec-right h2 { font-size: 15px; font-weight: 500; margin-bottom: 4px; }
    .exec-narrative { font-size: 13px; color: var(--muted); line-height: 1.6; }
    .exec-note { font-size: 12px; color: var(--hint); margin-top: 6px; }
    .exec-latency { font-size: 12px; color: var(--muted); margin-top: 4px; font-family: 'DM Mono', monospace; }

    /* Metric cards */
    .metric-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: var(--gap); margin-bottom: var(--gap); }
    .metric-card { background: var(--surface2); border-radius: var(--radius-md); padding: 14px; }
    .metric-label { font-size: 11px; color: var(--hint); text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 6px; }
    .metric-value { font-size: 24px; font-weight: 500; line-height: 1; }
    .metric-sub { font-size: 11px; color: var(--hint); margin-top: 3px; }

    /* Grid layouts */
    .two-col { display: grid; grid-template-columns: 1fr 1fr; gap: var(--gap); margin-bottom: var(--gap); }
    .three-col { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: var(--gap); margin-bottom: var(--gap); }
    @media (max-width: 720px) { .two-col, .three-col { grid-template-columns: 1fr; } }

    /* Section card */
    .card { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius-lg); padding: 18px 20px; }
    .card-title { font-size: 11px; font-weight: 500; color: var(--hint); text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 14px; }

    /* Health score rows */
    .score-row { display: flex; align-items: center; gap: 8px; margin-bottom: 9px; }
    .score-label { font-size: 12px; color: var(--muted); width: 90px; flex-shrink: 0; }
    .score-track { flex: 1; height: 5px; background: var(--surface2); border-radius: 4px; overflow: hidden; }
    .score-fill { height: 100%; border-radius: 4px; }
    .score-val { font-size: 12px; font-weight: 500; width: 32px; text-align: right; flex-shrink: 0; }
    .score-badge { font-size: 10px; padding: 2px 8px; border-radius: 20px; flex-shrink: 0; }

    /* Bottlenecks */
    .bn-item { border-left: 2px solid; padding: 9px 12px; margin-bottom: 8px; border-radius: 0 var(--radius-md) var(--radius-md) 0; background: var(--surface2); }
    .bn-header { display: flex; align-items: baseline; gap: 6px; margin-bottom: 3px; }
    .bn-title { font-size: 13px; font-weight: 500; }
    .bn-impact { font-size: 11px; color: var(--hint); margin-left: auto; white-space: nowrap; }
    .bn-desc { font-size: 12px; color: var(--muted); line-height: 1.5; }
    .sev-critical { border-color: var(--danger); }
    .sev-warning  { border-color: var(--warning); }
    .sev-info     { border-color: var(--accent); }

    /* Operator table */
    .ops-table { width: 100%; border-collapse: collapse; font-size: 12px; table-layout: fixed; }
    .ops-table th { font-size: 11px; font-weight: 500; color: var(--hint); text-align: left; padding: 0 8px 8px 0; border-bottom: 1px solid var(--border); }
    .ops-table td { padding: 8px 8px 8px 0; border-bottom: 1px solid var(--border); color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; vertical-align: middle; }
    .ops-table tr:last-child td { border-bottom: none; }
    .cat-pill { font-size: 10px; padding: 2px 8px; border-radius: 20px; background: var(--surface2); color: var(--muted); border: 1px solid var(--border); }

    /* Opportunities */
    .opp-item { display: flex; gap: 12px; padding: 10px 0; border-bottom: 1px solid var(--border); }
    .opp-item:last-child { border-bottom: none; }
    .opp-icon { width: 30px; height: 30px; border-radius: var(--radius-md); display: flex; align-items: center; justify-content: center; flex-shrink: 0; font-size: 14px; }
    .opp-body { flex: 1; }
    .opp-action { font-size: 13px; font-weight: 500; color: var(--text); font-family: 'DM Mono', monospace; }
    .opp-benefit { font-size: 12px; color: var(--muted); margin-top: 2px; }
    .opp-meta { font-size: 11px; color: var(--hint); margin-top: 2px; }

    /* Transformer chips */
    .tx-chip { display: inline-flex; align-items: center; gap: 5px; font-size: 12px; padding: 4px 10px; border-radius: 20px; margin: 0 6px 6px 0; background: var(--surface2); color: var(--muted); border: 1px solid var(--border); }
    .tx-chip.warn { background: #FAEEDA; color: #854F0B; border-color: #FAC775; }
    .tx-signals { margin-top: 10px; }
    .tx-signal { font-size: 12px; color: var(--muted); padding: 3px 0; }

    /* GPU bars */
    .gpu-row { display: flex; align-items: center; gap: 8px; margin-bottom: 8px; }
    .gpu-label { font-size: 12px; color: var(--muted); width: 120px; flex-shrink: 0; }
    .gpu-track { flex: 1; height: 5px; background: var(--surface2); border-radius: 4px; overflow: hidden; }
    .gpu-fill { height: 100%; border-radius: 4px; }
    .gpu-val { font-size: 12px; font-weight: 500; width: 36px; text-align: right; flex-shrink: 0; }
    .gpu-narrative { font-size: 12px; color: var(--muted); margin-top: 10px; line-height: 1.6; }

    /* Mem table */
    .mem-row { display: flex; justify-content: space-between; padding: 6px 0; border-bottom: 1px solid var(--border); font-size: 12px; }
    .mem-row:last-child { border-bottom: none; }
    .mem-key { color: var(--hint); }
    .mem-val { font-weight: 500; }

    /* No data */
    .no-data { text-align: center; padding: 48px 16px; color: var(--hint); font-size: 13px; }

    /* footer meta */
    .meta-footer { font-size: 11px; color: var(--hint); padding: 8px 0 4px; font-family: 'DM Mono', monospace; }

    /* p-tile grid */
    .pct-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-top: 12px; }
    .pct-cell { }
    .pct-name { font-size: 10px; color: var(--hint); }
    .pct-val { font-size: 14px; font-weight: 500; }
    .pct-bar-track { height: 3px; background: var(--surface2); border-radius: 2px; overflow: hidden; margin-top: 3px; }
    .pct-bar-fill { height: 100%; border-radius: 2px; background: var(--accent); }
    .pct-unit { font-size: 10px; color: var(--hint); }

    /* inline bar in ops table */
    .op-bar-track { height: 3px; background: var(--surface2); border-radius: 2px; overflow: hidden; margin-top: 3px; }
    .op-bar-fill { height: 100%; border-radius: 2px; background: #378ADD55; }

    /* Pareto comparison */
    .pareto-controls { display:flex; gap:10px; align-items:end; flex-wrap:wrap; margin-bottom:14px; }
    .pareto-control { display:flex; flex-direction:column; gap:4px; min-width:150px; }
    .pareto-control label { font-size:10px; color:var(--hint); text-transform:uppercase; letter-spacing:.06em; }
    .pareto-chart-wrap { position:relative; height:360px; }
    .pareto-note { font-size:12px; color:var(--muted); margin-bottom:14px; }
    .pareto-table { width:100%; border-collapse:collapse; font-size:12px; }
    .pareto-table th { text-align:left; color:var(--hint); font-size:10px; text-transform:uppercase; letter-spacing:.05em; padding:0 8px 8px 0; border-bottom:1px solid var(--border); }
    .pareto-table td { padding:8px 8px 8px 0; border-bottom:1px solid var(--border); color:var(--muted); }
    .pareto-table tr.frontier td { color:var(--text); font-weight:500; }
    .frontier-mark { display:inline-block; width:7px; height:7px; border-radius:50%; background:var(--success); margin-right:6px; }
    .all-points-mark { display:inline-block; width:7px; height:7px; border-radius:50%; background:var(--accent); margin-right:6px; }
  </style>
</head>
<body>
<div class="container">

  <!-- topbar -->
  <div class="topbar">
    <div class="topbar-brand">
      <div class="dot"></div>
      <h1>Inference Intelligence</h1>
      <span class="badge" id="badgeDevice">—</span>
      <span class="badge" id="badgeTs" style="background:transparent;border:none;">—</span>
    </div>
    <div class="ctrl-row">
      <button onclick="loadLatest()">↻ Latest</button>
      <button onclick="showProfileView()">Profile</button>
      <button onclick="showParetoView()">Pareto</button>
      <select id="historySelect" onchange="loadHistory()"><option value="">History</option></select>
    </div>
  </div>

  <div class="statusbar" id="statusbar">Loading…</div>

  <section id="paretoView" style="display:none;">
    <div class="card" style="margin-bottom:var(--gap);">
      <div class="card-title">Optimization comparison</div>
      <p class="pareto-note">Each point is one profiled strategy combination. Green points are non-dominated under the selected objectives.</p>
      <div class="pareto-controls">
        <div class="pareto-control"><label for="paretoX">Horizontal objective</label><select id="paretoX" onchange="renderPareto()"><option value="p95_latency_ms">P95 latency</option><option value="throughput">Throughput</option><option value="peak_memory_mb">Memory</option><option value="overall_health">Health</option></select></div>
        <div class="pareto-control"><label for="paretoY">Vertical objective</label><select id="paretoY" onchange="renderPareto()"><option value="throughput">Throughput</option><option value="p95_latency_ms">P95 latency</option><option value="peak_memory_mb">Memory</option><option value="overall_health">Health</option></select></div>
        <div class="pareto-control"><label for="paretoRun">Profiling run</label><select id="paretoRun" onchange="renderPareto()"><option value="">All runs</option></select></div>
      </div>
      <div class="pareto-chart-wrap"><canvas id="paretoChart" role="img" aria-label="Pareto optimization comparison"></canvas></div>
    </div>
    <div class="card" style="margin-bottom:var(--gap);">
      <div class="card-title">Strategy combinations</div>
      <div style="overflow-x:auto;"><table class="pareto-table"><thead><tr><th>Front</th><th>Combination</th><th>Throughput</th><th>P95 ms</th><th>Memory MB</th><th>Health</th><th>Run</th></tr></thead><tbody id="paretoBody"></tbody></table></div>
    </div>
  </section>

  <section id="profileView">

  <!-- exec banner -->
  <div class="exec-banner">
    <canvas id="ringCanvas" width="80" height="80" aria-label="Overall health score"></canvas>
    <div class="exec-right">
      <h2 id="execLabel">—</h2>
      <p class="exec-narrative" id="execNarrative">Run the profiler to see results.</p>
      <p class="exec-note" id="execNote"></p>
      <p class="exec-latency" id="execLatency"></p>
    </div>
  </div>

  <!-- metrics -->
  <div class="metric-grid">
    <div class="metric-card"><div class="metric-label">Mean latency</div><div class="metric-value" id="mMean">—</div><div class="metric-sub">milliseconds</div></div>
    <div class="metric-card"><div class="metric-label">P95 latency</div><div class="metric-value" id="mP95">—</div><div class="metric-sub">milliseconds</div></div>
    <div class="metric-card"><div class="metric-label">Throughput</div><div class="metric-value" id="mTput">—</div><div class="metric-sub">samples / sec</div></div>
    <div class="metric-card"><div class="metric-label">Stability</div><div class="metric-value" id="mStab">—</div><div class="metric-sub">/ 100</div></div>
    <div class="metric-card"><div class="metric-label">Peak VRAM</div><div class="metric-value" id="mVram">—</div><div class="metric-sub">MB</div></div>
  </div>

  <!-- health scores + bottlenecks -->
  <div class="two-col">
    <div class="card">
      <div class="card-title">Health scores</div>
      <div id="healthScores"></div>
    </div>
    <div class="card">
      <div class="card-title">Top bottlenecks</div>
      <div id="bottlenecks"></div>
    </div>
  </div>

  <!-- latency chart + category pie -->
  <div class="two-col">
    <div class="card">
      <div class="card-title">Latency distribution</div>
      <div style="position:relative;height:180px;">
        <canvas id="latencyChart" role="img" aria-label="Latency histogram"></canvas>
      </div>
      <div class="pct-grid" id="percentileGrid"></div>
    </div>
    <div class="card">
      <div class="card-title">Operator categories</div>
      <div style="display:flex;align-items:center;gap:16px;">
        <div style="position:relative;width:140px;height:140px;flex-shrink:0;">
          <canvas id="catPie" role="img" aria-label="Operator category breakdown"></canvas>
        </div>
        <div id="catLegend" style="flex:1;"></div>
      </div>
    </div>
  </div>

  <!-- GPU + memory -->
  <div class="two-col">
    <div class="card">
      <div class="card-title">GPU efficiency</div>
      <div id="gpuContent"><p style="font-size:12px;color:var(--hint);">CPU mode — no CUDA device.</p></div>
    </div>
    <div class="card">
      <div class="card-title">Memory health</div>
      <div id="memContent"></div>
    </div>
  </div>

  <!-- Optimization opportunities -->
  <div class="card" style="margin-bottom:var(--gap);">
    <div class="card-title">Optimization opportunities</div>
    <div id="oppList"></div>
  </div>

  <!-- Operator table -->
  <div class="card" style="margin-bottom:var(--gap);">
    <div class="card-title">Top operators <span style="font-weight:400;text-transform:none;letter-spacing:0;font-size:11px;color:var(--hint);">— sorted by execution time</span></div>
    <div style="overflow-x:auto;">
      <table class="ops-table">
        <thead>
          <tr>
            <th style="width:35%;">Name</th>
            <th style="width:14%;">Category</th>
            <th style="width:9%;">Calls</th>
            <th style="width:14%;">CPU ms</th>
            <th style="width:14%;">CUDA ms</th>
            <th style="width:14%;">Self CPU ms</th>
          </tr>
        </thead>
        <tbody id="opsBody"></tbody>
      </table>
    </div>
  </div>

  <!-- Transformer -->
  <div class="card" id="txCard" style="display:none;margin-bottom:var(--gap);">
    <div class="card-title">Transformer analysis</div>
    <div id="txContent"></div>
  </div>

  </section>

  <!-- footer -->
  <div class="meta-footer">
    model: <span id="metaModel">—</span> &nbsp;|&nbsp;
    warmup: <span id="metaWarmup">—</span> &nbsp;|&nbsp;
    timed: <span id="metaTimed">—</span> &nbsp;|&nbsp;
    v<span id="metaVer">—</span>
    &nbsp;·&nbsp; auto-refresh every 5s
  </div>

</div>

<script>
let latChartInst=null, pieInst=null, paretoChartInst=null;
let activeMode='latest', activeFile='';
let paretoData={points:[],frontier:[],objectives:{}};

const CAT_COLORS={
  attention:'#534AB7',matmul_gemm:'#378ADD',normalization:'#1D9E75',
  activation:'#EF9F27',embedding:'#D4537E',tensor_movement:'#888780',
  memory_ops:'#D85A30',miscellaneous:'#B4B2A9'
};

function sc(s){ return s>=80?'#1D9E75':s>=60?'#378ADD':s>=40?'#EF9F27':'#E24B4A'; }
function status(m){ document.getElementById('statusbar').textContent=m; }
function fms(v){ return v!=null?(+v).toFixed(2):'—'; }

function drawRing(score,label){
  const c=document.getElementById('ringCanvas'),ctx=c.getContext('2d');
  ctx.clearRect(0,0,80,80);
  const cx=40,cy=40,r=32,lw=8;
  ctx.beginPath();ctx.arc(cx,cy,r,0,Math.PI*2);ctx.strokeStyle='rgba(128,128,128,0.12)';ctx.lineWidth=lw;ctx.stroke();
  const pct=Math.min(score||0,100)/100;
  ctx.beginPath();ctx.arc(cx,cy,r,-Math.PI/2,-Math.PI/2+Math.PI*2*pct);
  ctx.strokeStyle=sc(score||0);ctx.lineWidth=lw;ctx.lineCap='round';ctx.stroke();
  ctx.fillStyle=sc(score||0);ctx.font='bold 18px DM Sans,sans-serif';ctx.textAlign='center';ctx.textBaseline='middle';
  ctx.fillText(Math.round(score||0),cx,cy-6);
  ctx.fillStyle='rgba(128,128,128,0.6)';ctx.font='10px DM Sans,sans-serif';ctx.fillText(label||'',cx,cy+10);
}

function renderHealthScores(s){
  if(!s){document.getElementById('healthScores').innerHTML='<p style="font-size:12px;color:var(--hint);">No data</p>';return;}
  const map={overall:'Overall',latency:'Latency',gpu:'GPU',memory:'Memory',throughput:'Throughput'};
  document.getElementById('healthScores').innerHTML=Object.entries(map).map(([k,lbl])=>{
    const e=s[k]; if(!e)return '';
    const col=sc(e.score);
    return `<div class="score-row">
      <span class="score-label">${lbl}</span>
      <div class="score-track"><div class="score-fill" style="width:${e.score}%;background:${col};"></div></div>
      <span class="score-val" style="color:${col};">${Math.round(e.score)}</span>
      <span class="score-badge" style="background:${col}18;color:${col};">${e.label}</span>
    </div>`;
  }).join('');
}

function renderBottlenecks(bns){
  const el=document.getElementById('bottlenecks');
  if(!bns||!bns.length){el.innerHTML='<p style="font-size:12px;color:var(--hint);">No critical bottlenecks detected.</p>';return;}
  const sevCol={critical:'var(--danger)',warning:'var(--warning)',info:'var(--accent)'};
  el.innerHTML=bns.slice(0,4).map(b=>`
    <div class="bn-item sev-${b.severity}">
      <div class="bn-header">
        <span class="bn-title">${b.title}</span>
        <span class="bn-impact">≈${b.impact}% impact</span>
      </div>
      <div class="bn-desc">${b.explanation}</div>
    </div>`).join('');
}

function renderLatencyChart(lat){
  if(!lat||!lat.histogram)return;
  const h=lat.histogram,n=h.buckets.length,lo=h.lo_ms,hi=h.hi_ms,step=(hi-lo)/n;
  const labels=h.buckets.map((_,i)=>(lo+step*i).toFixed(1));
  if(latChartInst){latChartInst.destroy();latChartInst=null;}
  latChartInst=new Chart(document.getElementById('latencyChart'),{
    type:'bar',
    data:{labels,datasets:[{label:'Runs',data:h.buckets,backgroundColor:'rgba(55,138,221,0.35)',borderColor:'#378ADD',borderWidth:1,borderRadius:3}]},
    options:{
      responsive:true,maintainAspectRatio:false,
      plugins:{legend:{display:false},tooltip:{callbacks:{title:t=>`~${labels[t[0].dataIndex]}ms`,label:c=>`${c.raw} runs`}}},
      scales:{
        x:{ticks:{font:{size:10},color:'rgba(128,128,128,0.6)',maxRotation:0},grid:{display:false}},
        y:{ticks:{font:{size:10},color:'rgba(128,128,128,0.6)'},grid:{color:'rgba(128,128,128,0.08)'}}
      }
    }
  });
  const percs=[{l:'P50',v:lat.p50_ms},{l:'P90',v:lat.p90_ms},{l:'P95',v:lat.p95_ms},{l:'P99',v:lat.p99_ms}];
  const maxP=Math.max(...percs.map(p=>p.v||0))||1;
  document.getElementById('percentileGrid').innerHTML=percs.map(p=>`
    <div class="pct-cell">
      <div class="pct-name">${p.l}</div>
      <div class="pct-val">${(p.v||0).toFixed(2)}</div>
      <div class="pct-bar-track"><div class="pct-bar-fill" style="width:${((p.v||0)/maxP*100).toFixed(0)}%;"></div></div>
      <div class="pct-unit">ms</div>
    </div>`).join('');
}

function renderCatPie(cats){
  if(!cats||!Object.keys(cats).length)return;
  const entries=Object.entries(cats).sort((a,b)=>b[1].percentage-a[1].percentage);
  if(pieInst){pieInst.destroy();pieInst=null;}
  pieInst=new Chart(document.getElementById('catPie'),{
    type:'doughnut',
    data:{
      labels:entries.map(e=>e[0]),
      datasets:[{data:entries.map(e=>e[1].percentage),backgroundColor:entries.map(e=>CAT_COLORS[e[0]]||'#B4B2A9'),borderWidth:1,borderColor:'rgba(255,255,255,0.1)',hoverOffset:4}]
    },
    options:{responsive:true,maintainAspectRatio:false,cutout:'64%',plugins:{legend:{display:false},tooltip:{callbacks:{label:c=>`${c.label}: ${c.raw.toFixed(1)}%`}}}}
  });
  document.getElementById('catLegend').innerHTML=entries.map(([k,v])=>`
    <div style="display:flex;align-items:center;gap:6px;margin-bottom:6px;font-size:12px;">
      <span style="width:9px;height:9px;border-radius:2px;background:${CAT_COLORS[k]||'#B4B2A9'};flex-shrink:0;"></span>
      <span style="color:var(--muted);flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${k.replace(/_/g,' ')}</span>
      <span style="font-weight:500;color:var(--text);">${v.percentage.toFixed(0)}%</span>
    </div>`).join('');
}

function renderGpu(gpu){
  const el=document.getElementById('gpuContent');
  if(!gpu||!gpu.available){el.innerHTML='<p style="font-size:12px;color:var(--hint);">CPU mode — no CUDA device detected.</p>';return;}
  const bars=[
    {l:'Active',v:gpu.gpu_active_pct,c:'#1D9E75'},{l:'Idle',v:gpu.gpu_idle_pct,c:'#E24B4A'},
    {l:'Compute-bound',v:gpu.compute_bound_estimate,c:'#378ADD'},{l:'Memory-bound',v:gpu.memory_bound_estimate,c:'#EF9F27'},
    {l:'Tensor core est.',v:gpu.tensor_core_estimate,c:'#534AB7'},
  ];
  el.innerHTML=bars.map(b=>`<div class="gpu-row">
    <span class="gpu-label">${b.l}</span>
    <div class="gpu-track"><div class="gpu-fill" style="width:${b.v||0}%;background:${b.c};"></div></div>
    <span class="gpu-val">${(b.v||0).toFixed(0)}%</span>
  </div>`).join('')+`<div class="gpu-narrative">${gpu.narrative||''}</div>`;
}

function renderMem(mem){
  if(!mem){document.getElementById('memContent').innerHTML='';return;}
  const rows=[
    {k:'Peak VRAM',v:mem.peak_vram_mb!=null?mem.peak_vram_mb.toFixed(1)+' MB':'—'},
    {k:'Reserved',v:mem.reserved_vram_mb!=null?mem.reserved_vram_mb.toFixed(1)+' MB':'—'},
    {k:'Fragmentation',v:mem.fragmentation_pct!=null?mem.fragmentation_pct.toFixed(0)+'%':'—'},
    {k:'Alloc churn',v:mem.allocation_churn||'—'},
    {k:'Memory score',v:mem.memory_score!=null?Math.round(mem.memory_score)+' / 100':'—'},
  ];
  document.getElementById('memContent').innerHTML=rows.map(r=>`
    <div class="mem-row"><span class="mem-key">${r.k}</span><span class="mem-val">${r.v}</span></div>`).join('');
}

function renderOpportunities(opps){
  const el=document.getElementById('oppList');
  if(!opps||!opps.length){el.innerHTML='<p style="font-size:12px;color:var(--hint);">No opportunities found.</p>';return;}
  const pc={critical:'#E24B4A',warning:'#EF9F27',info:'#378ADD'};
  const cc={low:'#1D9E75',medium:'#EF9F27',high:'#E24B4A'};
  el.innerHTML=opps.slice(0,7).map(o=>{
    const col=pc[o.priority]||'#378ADD';
    return `<div class="opp-item">
      <div class="opp-icon" style="background:${col}15;color:${col};">●</div>
      <div class="opp-body">
        <div class="opp-action">${o.action}</div>
        <div class="opp-benefit">${o.benefit}</div>
        <div class="opp-meta">complexity: <span style="color:${cc[o.complexity]||'var(--hint)'};">${o.complexity}</span> &nbsp;·&nbsp; ${o.source}</div>
      </div>
    </div>`;
  }).join('');
}

function renderOpsTable(ops,device){
  const sk=device==='cuda'?'cuda_time_total_ms':'cpu_time_total_ms';
  const sorted=[...ops].sort((a,b)=>(b[sk]||0)-(a[sk]||0));
  const maxT=sorted[0]?(sorted[0][sk]||1):1;
  document.getElementById('opsBody').innerHTML=sorted.map(op=>{
    const t=op[sk]||0,pct=(t/maxT*100).toFixed(0);
    return `<tr>
      <td title="${op.name}">
        <div style="overflow:hidden;text-overflow:ellipsis;">${op.name}</div>
        <div class="op-bar-track"><div class="op-bar-fill" style="width:${pct}%;"></div></div>
      </td>
      <td><span class="cat-pill">${(op.category||'misc').replace(/_/g,' ')}</span></td>
      <td>${op.calls||'—'}</td>
      <td style="font-family:'DM Mono',monospace;">${fms(op.cpu_time_total_ms)}</td>
      <td style="font-family:'DM Mono',monospace;">${fms(op.cuda_time_total_ms)}</td>
      <td style="font-family:'DM Mono',monospace;">${fms(op.self_cpu_time_total_ms)}</td>
    </tr>`;
  }).join('');
}

function renderTransformer(tx){
  const card=document.getElementById('txCard');
  if(!tx||!tx.detected){card.style.display='none';return;}
  card.style.display='block';
  const chips=[
    {l:`Attention ${(tx.attention_pct||0).toFixed(0)}%`,w:tx.attention_dominant},
    {l:`GEMM ${(tx.matmul_pct||0).toFixed(0)}%`,w:false},
    {l:tx.kv_cache_pressure?'KV pressure ⚠':'KV cache OK',w:tx.kv_cache_pressure},
    {l:tx.reshape_overhead?'Reshape overhead':'Reshape OK',w:tx.reshape_overhead},
  ];
  document.getElementById('txContent').innerHTML=
    chips.map(c=>`<span class="tx-chip${c.w?' warn':''}">${c.l}</span>`).join('')+
    (tx.signals&&tx.signals.length?`<div class="tx-signals">${tx.signals.map(s=>`<div class="tx-signal">→ ${s}</div>`).join('')}</div>`:'');
}

const PARETO_LABELS={throughput:'Throughput (samples/sec)',p95_latency_ms:'P95 latency (ms)',peak_memory_mb:'Memory (MB)',overall_health:'Overall health'};
function showProfileView(){
  document.getElementById('profileView').style.display='block';
  document.getElementById('paretoView').style.display='none';
  status('Profile view');
}
async function showParetoView(){
  document.getElementById('profileView').style.display='none';
  document.getElementById('paretoView').style.display='block';
  try{
    const r=await fetch('/api/optimization/pareto');
    if(!r.ok)throw new Error('No optimization data');
    paretoData=await r.json();
    const runSel=document.getElementById('paretoRun');
    runSel.innerHTML='<option value="">All runs</option>'+(paretoData.runs||[]).map(run=>`<option value="${run}">${run}</option>`).join('');
    renderPareto();
    status(`${paretoData.points.length} optimization points loaded`);
  }catch(e){
    document.getElementById('paretoBody').innerHTML='<tr><td colspan="7" class="no-data">No optimization records yet. Run the Pareto engine to populate this view.</td></tr>';
    status('No optimization records found.');
  }
}
function renderPareto(){
  const xKey=document.getElementById('paretoX').value,yKey=document.getElementById('paretoY').value,run=document.getElementById('paretoRun').value;
  const points=(paretoData.points||[]).filter(p=>!run||p.run_id===run);
  const xDirection=paretoData.objectives[xKey],yDirection=paretoData.objectives[yKey];
  const dominates2D=(left,right)=>{
    let strictlyBetter=false;
    for(const [key,direction] of [[xKey,xDirection],[yKey,yDirection]]){
      const lv=left.objectives[key],rv=right.objectives[key];
      if((direction==='max'&&lv<rv)||(direction==='min'&&lv>rv))return false;
      strictlyBetter ||= lv!==rv;
    }
    return strictlyBetter;
  };
  const frontier=points.filter(point=>!points.some(other=>other!==point&&dominates2D(other,point)));
  const frontierIds=new Set(frontier.map(point=>point.id));
  if(paretoChartInst){paretoChartInst.destroy();paretoChartInst=null;}
  if(!points.length){
    document.getElementById('paretoBody').innerHTML='<tr><td colspan="7" class="no-data">No points match this filter.</td></tr>';
    return;
  }
  const makePoint=p=>({x:p.objectives[xKey],y:p.objectives[yKey],label:p.label,point:p});
  paretoChartInst=new Chart(document.getElementById('paretoChart'),{
    type:'scatter',
    data:{datasets:[
      {label:'All combinations',data:points.map(makePoint),backgroundColor:'#378ADD99',borderColor:'#378ADD',pointRadius:5},
      {label:'Pareto front',data:frontier.map(makePoint),backgroundColor:'#1D9E75',borderColor:'#1D9E75',pointRadius:7,pointStyle:'triangle'}
    ]},
    options:{responsive:true,maintainAspectRatio:false,
      plugins:{legend:{labels:{color:'var(--text)'}},tooltip:{callbacks:{label:c=>{const p=c.raw.point,o=p.objectives;return `${p.label}: ${PARETO_LABELS[xKey]} ${o[xKey].toFixed(2)}, ${PARETO_LABELS[yKey]} ${o[yKey].toFixed(2)}`;}}}},
      scales:{x:{title:{display:true,text:`${PARETO_LABELS[xKey]} (${xDirection})`},grid:{color:'rgba(128,128,128,.12)'}},y:{title:{display:true,text:`${PARETO_LABELS[yKey]} (${yDirection})`},grid:{color:'rgba(128,128,128,.12)'}}}}
  });
  document.getElementById('paretoBody').innerHTML=points.sort((a,b)=>Number(frontierIds.has(b.id))-Number(frontierIds.has(a.id))).map(p=>{
    const o=p.objectives;
    const isFrontier=frontierIds.has(p.id);
    return `<tr class="${isFrontier?'frontier':''}"><td>${isFrontier?'<span class="frontier-mark"></span>Frontier':'<span class="all-points-mark"></span>Other'}</td><td>${p.label}</td><td>${o.throughput.toFixed(2)}</td><td>${o.p95_latency_ms.toFixed(2)}</td><td>${o.peak_memory_mb.toFixed(2)}</td><td>${o.overall_health.toFixed(1)}</td><td>${p.run_id||'—'}</td></tr>`;
  }).join('');
}

function render(p){
  if(!p)return;
  const meta=p.meta||{},ex=p.executive_summary||{},lat=p.latency||{},tpu=p.throughput||{},
        gpu=p.gpu_efficiency||{},mem=p.memory_health||{},sc2=p.health_scores||{},
        bns=p.bottlenecks||[],opps=p.optimization_opportunities||[],opAn=p.operator_analysis||{},tx=p.transformer_analysis||{};

  document.getElementById('badgeDevice').textContent=meta.device_name?`${meta.device_name} (${(meta.device||'').toUpperCase()})`:'—';
  document.getElementById('badgeTs').textContent=meta.timestamp_utc||'';
  document.getElementById('metaModel').textContent=meta.model_path_arg||'—';
  document.getElementById('metaWarmup').textContent=meta.warmup_runs||'—';
  document.getElementById('metaTimed').textContent=meta.timed_runs||'—';
  document.getElementById('metaVer').textContent=meta.profiler_version||'—';

  drawRing(ex.overall_score||0,ex.health_label||'');
  document.getElementById('execLabel').textContent=`${ex.health_label||'—'} — ${ex.primary_bottleneck||'No bottlenecks'}`;
  document.getElementById('execNarrative').textContent=ex.narrative||'Run the profiler to see results.';
  document.getElementById('execNote').textContent=ex.device_note||'';
  document.getElementById('execLatency').textContent=ex.latency_summary||'';

  document.getElementById('mMean').textContent=fms(lat.mean_ms);
  document.getElementById('mP95').textContent=fms(lat.p95_ms);
  document.getElementById('mTput').textContent=tpu.samples_per_sec!=null?(+tpu.samples_per_sec).toFixed(1):'—';
  document.getElementById('mStab').textContent=lat.stability_score!=null?Math.round(lat.stability_score):'—';
  document.getElementById('mVram').textContent=mem.peak_vram_mb!=null?(+mem.peak_vram_mb).toFixed(1):'—';

  renderHealthScores(sc2);
  renderBottlenecks(bns);
  renderLatencyChart(lat);
  renderCatPie(opAn.category_breakdown||{});
  renderGpu(gpu);
  renderMem(mem);
  renderOpportunities(opps);
  if(opAn.top_operators)renderOpsTable(opAn.top_operators,meta.device||'cpu');
  renderTransformer(tx);
}

async function loadHistoryList(){
  try{
    const r=await fetch('/api/profile/history');const d=await r.json();
    const sel=document.getElementById('historySelect');const cur=sel.value;
    sel.innerHTML=`<option value="">History</option>`+(d.files||[]).map(f=>`<option value="${f}"${f===cur?' selected':''}>${f}</option>`).join('');
  }catch(e){}
}

async function fetchAndRender(url){
  try{
    const r=await fetch(url);
    if(!r.ok){const e=await r.json();status(e.error||'No data.');return;}
    const d=await r.json();render(d);status(`Updated ${new Date().toLocaleTimeString()}`);
  }catch(e){status('Failed to load data.');}
}

async function loadLatest(){activeMode='latest';activeFile='';await fetchAndRender('/api/profile/latest');}
async function loadHistory(){const f=document.getElementById('historySelect').value;if(!f)return;activeMode='history';activeFile=f;await fetchAndRender(`/api/profile/history/${encodeURIComponent(f)}`);}

setInterval(async()=>{await loadHistoryList();if(activeMode==='latest')await fetchAndRender('/api/profile/latest');},5000);
(async()=>{await loadHistoryList();await loadLatest();})();
</script>
</body>
</html>"""


@app.get("/")
def index():
    return Response(DASHBOARD_HTML, mimetype="text/html")


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)