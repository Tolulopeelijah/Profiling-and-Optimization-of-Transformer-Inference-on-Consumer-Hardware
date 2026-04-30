import json
from pathlib import Path

from flask import Flask, jsonify, render_template_string

app = Flask(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROFILE_DIR = PROJECT_ROOT / "web" / "data" / "profiles"
LATEST_PROFILE_PATH = PROFILE_DIR / "latest_profile.json"
HISTORY_DIR = PROFILE_DIR / "history"


def read_json(path: Path):
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/profile/latest")
def api_latest_profile():
    payload = read_json(LATEST_PROFILE_PATH)
    if payload is None:
        return jsonify({"error": "No profile data found yet. Run profiler first."}), 404
    return jsonify(payload)


@app.get("/api/profile/history")
def api_profile_history():
    if not HISTORY_DIR.exists():
        return jsonify({"files": []})
    files = sorted(HISTORY_DIR.glob("profile_*.json"), reverse=True)
    return jsonify({"files": [f.name for f in files]})


@app.get("/api/profile/history/<filename>")
def api_profile_by_file(filename: str):
    target = HISTORY_DIR / filename
    if not target.exists():
        return jsonify({"error": "Profile file not found."}), 404
    payload = read_json(target)
    return jsonify(payload)


@app.get("/")
def index():
    return render_template_string(
        """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Model Profiler Dashboard</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 24px; background: #f7f8fa; color: #222; }
    h1 { margin: 0 0 6px; }
    .sub { color: #666; margin-bottom: 18px; }
    .row { display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 14px; }
    .card { background: #fff; border-radius: 10px; padding: 14px; box-shadow: 0 1px 4px rgba(0,0,0,.08); min-width: 200px; }
    .label { color: #666; font-size: 12px; text-transform: uppercase; }
    .value { font-size: 22px; font-weight: 600; margin-top: 4px; }
    .meta { font-size: 13px; background: #fff; border-radius: 10px; padding: 14px; box-shadow: 0 1px 4px rgba(0,0,0,.08); margin-bottom: 14px; }
    table { width: 100%; border-collapse: collapse; background: #fff; border-radius: 10px; overflow: hidden; box-shadow: 0 1px 4px rgba(0,0,0,.08); }
    th, td { padding: 10px; border-bottom: 1px solid #eee; text-align: left; font-size: 13px; }
    th { background: #f1f3f7; }
    .topbar { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; gap: 8px; flex-wrap: wrap; }
    select, button { padding: 8px 10px; }
    .muted { color: #777; font-size: 12px; }
    code { background: #eef1f6; padding: 2px 5px; border-radius: 4px; }
  </style>
</head>
<body>
  <h1>Model Profiler Dashboard</h1>
  <div class="sub">Terminal shows concise summary. Browser shows richer rendered details from saved JSON.</div>

  <div class="topbar">
    <div>
      <button onclick="loadLatest()">Load Latest</button>
      <button onclick="refreshNow()">Refresh</button>
      <label for="historySelect">History:</label>
      <select id="historySelect" onchange="loadSelectedHistory()">
        <option value="">-- select a run --</option>
      </select>
    </div>
    <div class="muted">Auto-refresh every 5 seconds</div>
  </div>

  <div id="status" class="muted"></div>

  <div class="meta" id="meta"></div>

  <div class="row" id="summaryCards"></div>

  <h3>Top Operators</h3>
  <table>
    <thead>
      <tr>
        <th>Operator</th>
        <th>Calls</th>
        <th>CPU Total (ms)</th>
        <th>CUDA Total (ms)</th>
        <th>Self CPU (ms)</th>
        <th>Self CUDA (ms)</th>
      </tr>
    </thead>
    <tbody id="opsTableBody"></tbody>
  </table>

<script>
  let activeMode = "latest";
  let activeHistoryFile = "";

  function fmt(v) {
    if (v === null || v === undefined) return "-";
    if (typeof v === "number") return Number(v).toFixed(4);
    return String(v);
  }

  function setStatus(msg) {
    document.getElementById("status").textContent = msg;
  }

  function render(payload) {
    const meta = payload.meta || {};
    const summary = payload.summary || {};
    const ops = payload.operators || [];

    document.getElementById("meta").innerHTML = `
      <div><b>Timestamp:</b> ${meta.timestamp_utc || "-"}</div>
      <div><b>Device:</b> ${meta.device_name || "-"} (${meta.device || "-"})</div>
      <div><b>Model arg:</b> <code>${meta.model_path_arg || "-"}</code></div>
      <div><b>Input arg:</b> <code>${meta.input_path_arg || "-"}</code></div>
      <div><b>Warmup:</b> ${meta.warmup_runs || "-"} | <b>Timed runs:</b> ${meta.timed_runs || "-"}</div>
    `;

    const cards = [
      ["Mean Latency (ms)", summary.mean_latency_ms],
      ["Median Latency (ms)", summary.median_latency_ms],
      ["Std Dev (ms)", summary.std_latency_ms],
      ["Min Latency (ms)", summary.min_latency_ms],
      ["Max Latency (ms)", summary.max_latency_ms],
      ["Throughput (samples/s)", summary.throughput_samples_per_sec],
    ];

    document.getElementById("summaryCards").innerHTML = cards.map(([label, value]) => `
      <div class="card">
        <div class="label">${label}</div>
        <div class="value">${fmt(value)}</div>
      </div>
    `).join("");

    document.getElementById("opsTableBody").innerHTML = ops.map(op => `
      <tr>
        <td>${op.name || "-"}</td>
        <td>${op.calls ?? "-"}</td>
        <td>${fmt(op.cpu_time_total_ms)}</td>
        <td>${fmt(op.cuda_time_total_ms)}</td>
        <td>${fmt(op.self_cpu_time_total_ms)}</td>
        <td>${fmt(op.self_cuda_time_total_ms)}</td>
      </tr>
    `).join("");
  }

  async function loadHistoryList() {
    try {
      const res = await fetch("/api/profile/history");
      const data = await res.json();
      const select = document.getElementById("historySelect");
      const current = select.value;
      select.innerHTML = `<option value="">-- select a run --</option>` +
        (data.files || []).map(f => `<option value="${f}">${f}</option>`).join("");
      if (current) select.value = current;
    } catch (e) {
      setStatus("Failed to load history list.");
    }
  }

  async function loadLatest() {
    activeMode = "latest";
    activeHistoryFile = "";
    await fetchAndRender("/api/profile/latest");
  }

  async function loadSelectedHistory() {
    const file = document.getElementById("historySelect").value;
    if (!file) return;
    activeMode = "history";
    activeHistoryFile = file;
    await fetchAndRender(`/api/profile/history/${encodeURIComponent(file)}`);
  }

  async function fetchAndRender(url) {
    try {
      const res = await fetch(url);
      if (!res.ok) {
        const err = await res.json();
        setStatus(err.error || "No data available.");
        document.getElementById("meta").innerHTML = "No profile data yet. Run the profiler script first.";
        document.getElementById("summaryCards").innerHTML = "";
        document.getElementById("opsTableBody").innerHTML = "";
        return;
      }
      const data = await res.json();
      render(data);
      setStatus(`Loaded: ${new Date().toLocaleTimeString()}`);
    } catch (e) {
      setStatus("Failed to load profile data.");
    }
  }

  async function refreshNow() {
    if (activeMode === "history" && activeHistoryFile) {
      await fetchAndRender(`/api/profile/history/${encodeURIComponent(activeHistoryFile)}`);
      return;
    }
    await loadLatest();
  }

  setInterval(async () => {
    await loadHistoryList();
    await refreshNow();
  }, 5000);

  (async () => {
    await loadHistoryList();
    await loadLatest();
  })();
</script>
</body>
</html>
        """
    )


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
