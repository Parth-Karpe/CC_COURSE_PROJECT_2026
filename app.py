import csv
import io
import json
import subprocess
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = "0.0.0.0"
PORT = 8765
HISTORY = []
LOCK = threading.Lock()

QUERY = [
    "nvidia-smi",
    "--query-gpu=index,name,utilization.gpu,utilization.memory,"
    "memory.total,memory.used,memory.free,power.draw,temperature.gpu",
    "--format=csv,noheader,nounits",
]


def number(value, cast=float):
    try:
        if value is None or value.strip().upper() in ("N/A", "[N/A]", ""):
            return None
        return cast(float(value))
    except (ValueError, TypeError):
        return None


def get_gpus():
    try:
        result = subprocess.run(
            QUERY, capture_output=True, text=True, timeout=5
        )
        if result.returncode != 0:
            return {"available": False, "error": result.stderr.strip()}

        gpus = []
        for row in csv.reader(io.StringIO(result.stdout)):
            if len(row) < 9:
                continue

            row = [item.strip() for item in row]
            total = number(row[4], int)
            used = number(row[5], int)
            free = number(row[6], int)

            gpus.append({
                "index": number(row[0], int),
                "name": row[1],
                "utilization": number(row[2]),
                "memory_utilization": number(row[3]),
                "memory_total_mb": total,
                "memory_used_mb": used,
                "memory_free_mb": free,
                "power_w": number(row[7]),
                "temperature_c": number(row[8], int),
            })

        return {"available": True, "gpus": gpus}

    except FileNotFoundError:
        return {"available": False, "error": "nvidia-smi was not found."}
    except subprocess.TimeoutExpired:
        return {"available": False, "error": "nvidia-smi timed out."}
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def recommend_gpu(name, vram_mb, slo_ms):
    telemetry = get_gpus()

    if not telemetry["available"]:
        return {
            "status": "ERROR",
            "reason": telemetry.get("error", "GPU telemetry unavailable."),
            "gpu_index": None,
        }

    gpus = telemetry["gpus"]
    if not gpus:
        return {
            "status": "ERROR",
            "reason": "No GPUs were detected.",
            "gpu_index": None,
        }

    # Keep a 512 MiB safety reserve instead of allocating all reported free VRAM.
    candidates = [
        gpu for gpu in gpus
        if gpu["memory_free_mb"] is not None
        and gpu["memory_free_mb"] >= vram_mb + 512
    ]

    if not candidates:
        reason = (
            f"No GPU has the requested {vram_mb} MiB plus a "
            "512 MiB safety reserve available."
        )
        decision = {
            "status": "QUEUED",
            "gpu_index": None,
            "reason": reason,
        }
    else:
        # Baseline policy: prefer lower GPU utilization, then more free VRAM.
        selected = min(
            candidates,
            key=lambda gpu: (
                gpu["utilization"] if gpu["utilization"] is not None else 100,
                -(gpu["memory_free_mb"] or 0),
            ),
        )

        decision = {
            "status": "PLACEMENT_RECOMMENDED",
            "gpu_index": selected["index"],
            "gpu_name": selected["name"],
            "reason": (
                f"GPU {selected['index']} has "
                f"{selected['memory_free_mb']:,} MiB free and "
                f"{selected['utilization']}% current utilization. "
                "It satisfies the VRAM requirement and has the lowest "
                "utilization among eligible GPUs."
            ),
        }

    decision["workload"] = name
    decision["requested_vram_mb"] = vram_mb
    decision["latency_slo_ms"] = slo_ms
    decision["mode"] = "baseline_heuristic"
    decision["timestamp"] = datetime.now().astimezone().isoformat()
    decision["slo_note"] = (
        "SLO recorded, but latency prediction is not connected yet. "
        "This recommendation does not certify SLO compliance."
        if slo_ms is not None else
        "No latency SLO supplied."
    )

    with LOCK:
        HISTORY.insert(0, decision.copy())
        del HISTORY[100:]

    return decision


HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GPU Scheduler | Control Center</title>
<style>
:root {
  color-scheme: dark;
  --bg:#090d18; --panel:#111827; --panel2:#151f31;
  --line:#263449; --text:#e8eef8; --muted:#8c9bb1;
  --blue:#64a9ff; --green:#4bd6a0; --amber:#f3bd63;
  --red:#ff7777;
}
* { box-sizing:border-box; }
body {
  margin:0; background:var(--bg); color:var(--text);
  font-family:Inter,ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif;
}
header {
  padding:23px 5%; border-bottom:1px solid var(--line);
  display:flex; justify-content:space-between; align-items:center;
  background:#0c1220;
}
.brand { font-size:18px; font-weight:750; letter-spacing:.2px; }
.brand span { color:var(--blue); }
.status { color:var(--green); font-size:12px; }
main { max-width:1250px; margin:30px auto; padding:0 22px; }
.eyebrow { color:var(--blue); font-size:11px; letter-spacing:2px; font-weight:700; }
h1 { font-size:29px; margin:8px 0; }
.subtitle { color:var(--muted); margin:0 0 24px; font-size:14px; }
.notice {
  border:1px solid #67502a; background:#241d13; color:#f1d29b;
  border-radius:10px; padding:12px 15px; font-size:12px; margin-bottom:22px;
}
.metrics { display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin-bottom:24px; }
.metric,.panel,.gpu {
  background:var(--panel); border:1px solid var(--line);
  border-radius:13px;
}
.metric { padding:17px 19px; }
.metric .label { color:var(--muted); font-size:12px; }
.metric .value { font-size:25px; font-weight:750; margin-top:8px; }
.section-head { display:flex; justify-content:space-between; align-items:center; margin:26px 0 13px; }
h2 { font-size:16px; margin:0; }
.small { font-size:11px; color:var(--muted); }
.gpus { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:15px; }
.gpu { padding:19px; }
.gpu-top { display:flex; justify-content:space-between; gap:12px; }
.gpu-name { font-weight:700; font-size:14px; }
.gpu-id { color:var(--blue); font-size:11px; margin-top:5px; }
.pill { font-size:10px; color:var(--green); background:#12352c; padding:5px 9px; border-radius:30px; height:fit-content; }
.bars { margin-top:21px; }
.bar-label { display:flex; justify-content:space-between; color:var(--muted); font-size:11px; margin:12px 0 7px; }
.track { height:7px; background:#263247; border-radius:10px; overflow:hidden; }
.fill { height:100%; background:var(--blue); border-radius:10px; transition:width .3s; }
.gpu-stats { display:grid; grid-template-columns:repeat(3,1fr); gap:10px; margin-top:20px; }
.stat { background:var(--panel2); border-radius:8px; padding:10px; }
.stat .k { font-size:10px; color:var(--muted); }
.stat .v { font-size:15px; font-weight:700; margin-top:5px; }
.columns { display:grid; grid-template-columns:1fr 1fr; gap:15px; margin-top:25px; }
.panel { padding:20px; }
.panel p { font-size:12px; color:var(--muted); line-height:1.5; }
label { display:block; margin:14px 0 6px; color:#aebbd0; font-size:12px; }
input {
  width:100%; padding:11px 12px; border:1px solid var(--line);
  border-radius:8px; background:#0b1321; color:var(--text); outline:none;
}
input:focus { border-color:var(--blue); }
button {
  width:100%; margin-top:18px; padding:12px; border:0; border-radius:8px;
  background:var(--blue); color:#081322; font-weight:750; cursor:pointer;
}
button:disabled { opacity:.5; cursor:wait; }
.result { display:none; padding:13px; margin-top:15px; border-radius:9px; font-size:12px; line-height:1.6; }
.result.good { display:block; background:#12352c; border:1px solid #28654f; }
.result.wait { display:block; background:#342a18; border:1px solid #705625; }
.result.bad { display:block; background:#3b2025; border:1px solid #713942; }
.history { margin-top:25px; }
.history-list { margin-top:13px; display:grid; gap:9px; }
.history-item { background:var(--panel2); border:1px solid var(--line); padding:12px 14px; border-radius:9px; }
.history-line { display:flex; justify-content:space-between; gap:12px; font-size:12px; }
.history-reason { color:var(--muted); font-size:11px; margin-top:6px; line-height:1.5; }
.empty { color:var(--muted); font-size:12px; padding:15px 0; }
footer { text-align:center; color:#64748b; padding:30px 0 45px; font-size:11px; }
@media(max-width:760px) {
  .metrics { grid-template-columns:1fr; }
  .gpus,.columns { grid-template-columns:1fr; }
  h1 { font-size:23px; }
  header { padding:18px 20px; }
}
</style>
</head>
<body>
<header>
  <div class="brand">GPU<span>•</span>SCHEDULER <span>CONTROL CENTER</span></div>
  <div class="status">● LOCAL SYSTEM</div>
</header>
<main>
  <div class="eyebrow">MULTI-GPU RESOURCE MANAGEMENT</div>
  <h1>GPU Scheduling Dashboard</h1>
  <p class="subtitle">Live hardware telemetry and workload placement recommendations.</p>

  <div class="notice">
    BASELINE MODE · Rule-based placement is active. The ML latency predictor,
    conformal calibration and Kubernetes scheduler integration are not connected yet.
    Recommendations do not launch workloads.
  </div>

  <div class="metrics">
    <div class="metric"><div class="label">GPUs DETECTED</div><div class="value" id="gpu-count">—</div></div>
    <div class="metric"><div class="label">AVERAGE GPU UTILIZATION</div><div class="value" id="avg-util">—</div></div>
    <div class="metric"><div class="label">TOTAL VRAM USED</div><div class="value" id="total-vram">—</div></div>
  </div>

  <div class="section-head">
    <h2>Hardware telemetry</h2><span class="small" id="updated">Waiting for telemetry…</span>
  </div>
  <div class="gpus" id="gpu-cards">
    <div class="gpu">Connecting to NVIDIA telemetry…</div>
  </div>

  <div class="columns">
    <section class="panel">
      <h2>Submit a workload</h2>
      <p>Enter the workload's resource requirement to receive a GPU placement recommendation.</p>
      <form id="workload-form">
        <label for="workload">Workload name</label>
        <input id="workload" value="ResNet Training" maxlength="60" required>
        <label for="vram">Estimated VRAM requirement (MiB)</label>
        <input id="vram" type="number" min="1" max="24570" value="4000" required>
        <label for="slo">Latency SLO (milliseconds, optional)</label>
        <input id="slo" type="number" min="1" step="1" placeholder="Example: 100">
        <button id="submit-btn" type="submit">Evaluate placement →</button>
      </form>
      <div class="result" id="result"></div>
    </section>

    <section class="panel">
      <h2>Scheduling policy</h2>
      <p><b>1. Resource feasibility</b><br>Reject GPUs that cannot fit the requested VRAM plus a 512 MiB reserve.</p>
      <p><b>2. Interference-aware baseline</b><br>Among eligible GPUs, prefer the one with lower current GPU utilization. Use free VRAM as a tie-breaker.</p>
      <p><b>3. Decision output</b><br>Return a placement recommendation or mark the workload as queued.</p>
      <p><b>Current limitation</b><br>Latency prediction and SLO admission are not implemented in this baseline.</p>
    </section>
  </div>

  <section class="history">
    <div class="section-head"><h2>Recent scheduling decisions</h2><span class="small">Latest 100 decisions</span></div>
    <div class="history-list" id="history"><div class="empty">No workloads submitted yet.</div></div>
  </section>
</main>
<footer>GPU Interference-Aware Scheduler · MVP · Live data from nvidia-smi</footer>

<script>
const el = id => document.getElementById(id);
const fmt = v => v === null || v === undefined ? "N/A" : Number(v).toLocaleString();
const clamp = v => Math.max(0, Math.min(100, Number(v) || 0));
const esc = s => String(s ?? "").replace(/[&<>"']/g, c =>
  ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));

function gpuCard(g) {
  const util = g.utilization;
  const memPct = g.memory_total_mb
    ? (g.memory_used_mb / g.memory_total_mb) * 100 : 0;
  return `<article class="gpu">
    <div class="gpu-top">
      <div><div class="gpu-name">${esc(g.name)}</div><div class="gpu-id">GPU ${g.index}</div></div>
      <span class="pill">DETECTED</span>
    </div>
    <div class="bars">
      <div class="bar-label"><span>GPU utilization</span><b>${fmt(util)}%</b></div>
      <div class="track"><div class="fill" style="width:${clamp(util)}%"></div></div>
      <div class="bar-label"><span>VRAM usage</span><b>${fmt(g.memory_used_mb)} / ${fmt(g.memory_total_mb)} MiB</b></div>
      <div class="track"><div class="fill" style="width:${clamp(memPct)}%"></div></div>
    </div>
    <div class="gpu-stats">
      <div class="stat"><div class="k">FREE VRAM</div><div class="v">${fmt(g.memory_free_mb)} <small>MiB</small></div></div>
      <div class="stat"><div class="k">POWER</div><div class="v">${fmt(g.power_w)} <small>W</small></div></div>
      <div class="stat"><div class="k">TEMPERATURE</div><div class="v">${fmt(g.temperature_c)} <small>°C</small></div></div>
    </div>
  </article>`;
}

async function refreshTelemetry() {
  try {
    const response = await fetch("/api/gpus", {cache:"no-store"});
    const data = await response.json();
    if (!data.available) throw new Error(data.error || "Telemetry unavailable");

    const gpus = data.gpus;
    el("gpu-count").textContent = gpus.length;
    const validUtil = gpus.map(g => g.utilization).filter(v => v !== null);
    el("avg-util").textContent = validUtil.length
      ? (validUtil.reduce((a,b)=>a+b,0)/validUtil.length).toFixed(1)+"%" : "N/A";

    const used = gpus.reduce((a,g)=>a+(g.memory_used_mb||0),0);
    const total = gpus.reduce((a,g)=>a+(g.memory_total_mb||0),0);
    el("total-vram").textContent = `${fmt(used)} / ${fmt(total)} MiB`;
    el("gpu-cards").innerHTML = gpus.length
      ? gpus.map(gpuCard).join("") : '<div class="gpu">No GPUs detected.</div>';
    el("updated").textContent = "Updated " + new Date().toLocaleTimeString();
  } catch (error) {
    el("gpu-cards").innerHTML =
      `<div class="gpu" style="color:#ff9999">Telemetry error: ${esc(error.message)}</div>`;
    el("updated").textContent = "Connection error";
  }
}

function renderHistory(items) {
  if (!items.length) {
    el("history").innerHTML = '<div class="empty">No workloads submitted yet.</div>';
    return;
  }
  el("history").innerHTML = items.map(item => {
    const good = item.status === "PLACEMENT_RECOMMENDED";
    const label = good ? `GPU ${item.gpu_index} recommended` : item.status;
    return `<div class="history-item">
      <div class="history-line"><b>${esc(item.workload)}</b>
      <span style="color:${good ? "#4bd6a0" : "#f3bd63"}">${esc(label)}</span></div>
      <div class="history-reason">${esc(item.reason)}</div>
    </div>`;
  }).join("");
}

async function refreshHistory() {
  try {
    const response = await fetch("/api/history");
    const items = await response.json();
    renderHistory(items);
  } catch (_) {}
}

el("workload-form").addEventListener("submit", async event => {
  event.preventDefault();
  const button = el("submit-btn");
  const result = el("result");
  button.disabled = true;
  button.textContent = "Evaluating…";
  result.className = "result";
  result.style.display = "none";

  try {
    const payload = {
      name: el("workload").value.trim(),
      vram_mb: Number(el("vram").value),
      slo_ms: el("slo").value ? Number(el("slo").value) : null
    };
    const response = await fetch("/api/schedule", {
      method:"POST",
      headers:{"Content-Type":"application/json"},
      body:JSON.stringify(payload)
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Request failed");

    const good = data.status === "PLACEMENT_RECOMMENDED";
    const queued = data.status === "QUEUED";
    result.className = "result " + (good ? "good" : queued ? "wait" : "bad");
    result.innerHTML = `<b>${esc(data.status.replaceAll("_"," "))}</b><br>
      ${esc(data.reason)}<br><br><b>SLO:</b> ${esc(data.slo_note)}
      <br><span class="small">Baseline heuristic · Placement recommendation only</span>`;
    result.style.display = "block";
    await refreshHistory();
    await refreshTelemetry();
  } catch (error) {
    result.className = "result bad";
    result.textContent = error.message;
    result.style.display = "block";
  } finally {
    button.disabled = false;
    button.textContent = "Evaluate placement →";
  }
});

refreshTelemetry();
refreshHistory();
setInterval(refreshTelemetry, 3000);
setInterval(refreshHistory, 5000);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def send_json(self, data, status=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            body = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/gpus":
            self.send_json(get_gpus())
        elif self.path == "/api/history":
            with LOCK:
                self.send_json(HISTORY)
        elif self.path == "/api/health":
            self.send_json({"status": "ok", "mode": "baseline_heuristic"})
        else:
            self.send_json({"error": "Not found"}, 404)

    def do_POST(self):
        if self.path != "/api/schedule":
            self.send_json({"error": "Not found"}, 404)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 20000:
                raise ValueError("Invalid request size.")
            payload = json.loads(self.rfile.read(length))

            name = str(payload.get("name", "")).strip()
            vram = int(payload.get("vram_mb", 0))
            slo_raw = payload.get("slo_ms")
            slo = float(slo_raw) if slo_raw not in (None, "") else None

            if not name or len(name) > 60:
                raise ValueError("Workload name must contain 1–60 characters.")
            if vram < 1 or vram > 24570:
                raise ValueError("VRAM must be between 1 and 24570 MiB.")
            if slo is not None and slo <= 0:
                raise ValueError("Latency SLO must be positive.")

            self.send_json(recommend_gpu(name, vram, slo))

        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.send_json({"error": str(exc)}, 400)
        except Exception as exc:
            self.send_json({"error": str(exc)}, 500)

    def log_message(self, fmt, *args):
        print("[HTTP]", fmt % args)


if __name__ == "__main__":
    print(f"\nGPU Scheduler MVP running at http://localhost:{PORT}")
    print("Press Ctrl+C to stop.\n")
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping GPU Scheduler MVP...")
        server.server_close()
