"""Built-in dark-mode web dashboard for pexo (served at GET /)."""

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>pexo — Distributed GPU Cluster</title>
<style>
  :root {
    --bg: #0b0e14;
    --panel: #131823;
    --panel-2: #19202e;
    --border: #252e42;
    --text: #e6edf3;
    --muted: #8b98b2;
    --accent: #38bdf8;
    --nvidia: #76b900;
    --amd: #ed1c24;
    --intel: #0071c5;
    --android: #3ddc84;
    --cpu: #94a3b8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
  }
  header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 14px 22px;
    border-bottom: 1px solid var(--border);
    background: var(--panel);
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 18px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--android); box-shadow: 0 0 10px var(--android); }
  .stats { display: flex; gap: 18px; color: var(--muted); font-size: 13px; }
  .stats strong { color: var(--text); }
  main {
    display: grid;
    grid-template-columns: 1.15fr 1fr;
    gap: 16px;
    padding: 16px 22px 24px;
    max-width: 1400px;
    margin: 0 auto;
  }
  @media (max-width: 960px) { main { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 16px;
  }
  h2 {
    margin: 0 0 12px;
    font-size: 14px;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--muted);
  }
  .node-card {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
    margin-bottom: 10px;
  }
  .node-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  .badge {
    font-size: 11px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    text-transform: uppercase;
    border: 1px solid transparent;
  }
  .badge-nvidia { background: rgba(118,185,0,.15); color: #9ae328; border-color: rgba(118,185,0,.4); }
  .badge-amd { background: rgba(237,28,36,.15); color: #ff6b72; border-color: rgba(237,28,36,.4); }
  .badge-intel { background: rgba(0,113,197,.18); color: #5eb9ff; border-color: rgba(0,113,197,.45); }
  .badge-android, .badge-qualcomm, .badge-arm, .badge-samsung {
    background: rgba(61,220,132,.15); color: #3ddc84; border-color: rgba(61,220,132,.4);
  }
  .badge-cpu, .badge-unknown { background: rgba(148,163,184,.15); color: #cbd5e1; border-color: rgba(148,163,184,.35); }
  .gpu-line { font-size: 12px; color: var(--muted); margin-top: 6px; display: flex; justify-content: space-between; gap: 8px; }
  .row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  select, input, button {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 11px;
    font-size: 13px;
  }
  button {
    background: #0ea5e9;
    border-color: #0ea5e9;
    color: #04121d;
    font-weight: 600;
    cursor: pointer;
  }
  button:hover { background: #38bdf8; }
  button.secondary { background: var(--panel-2); color: var(--text); border-color: var(--border); }
  .shard-bar { display: flex; height: 22px; border-radius: 6px; overflow: hidden; margin-top: 8px; border: 1px solid var(--border); }
  .shard-seg {
    display: flex; align-items: center; justify-content: center;
    font-size: 10px; font-weight: 700; color: #0b0e14; white-space: nowrap; overflow: hidden; padding: 0 4px;
  }
  #ring-svg { width: 100%; height: 220px; display: block; background: #0e131d; border-radius: 10px; border: 1px solid var(--border); }
  #chat-log {
    height: 360px; overflow-y: auto; background: #0e131d; border: 1px solid var(--border);
    border-radius: 10px; padding: 12px; margin-bottom: 10px; font-size: 13px; line-height: 1.5;
  }
  .msg { margin-bottom: 10px; padding: 8px 10px; border-radius: 8px; }
  .msg.user { background: rgba(56,189,248,.12); border: 1px solid rgba(56,189,248,.25); }
  .msg.assistant { background: var(--panel-2); border: 1px solid var(--border); white-space: pre-wrap; }
  .meta { font-size: 11px; color: var(--muted); margin-top: 4px; }
</style>
</head>
<body>
<header>
  <div class="brand"><span class="dot"></span> pexo <span style="font-weight:400;color:var(--muted);font-size:13px;">Linux · Android · Nvidia · AMD · Intel</span></div>
  <div class="stats">
    <span>Nodes: <strong id="stat-nodes">-</strong></span>
    <span>Cluster Memory: <strong id="stat-mem">-</strong></span>
    <span>Leader: <strong id="stat-leader">-</strong></span>
  </div>
</header>
<main>
  <section>
    <div class="card">
      <h2>Ring Topology</h2>
      <svg id="ring-svg" viewBox="0 0 500 220"></svg>
    </div>
    <div class="card">
      <h2>Cluster Nodes & GPUs</h2>
      <div id="nodes-list"></div>
    </div>
    <div class="card">
      <h2>Model Placement & Layer Sharding</h2>
      <div class="row" style="margin-bottom:10px;">
        <select id="model-select" style="flex:1;"></select>
        <button id="place-btn">Place Model</button>
      </div>
      <div id="instances-list"></div>
    </div>
  </section>
  <section>
    <div class="card">
      <h2>Distributed Chat (/v1/chat/completions)</h2>
      <div id="chat-log"></div>
      <div class="row">
        <input id="chat-input" type="text" placeholder="Ask the cluster anything..." style="flex:1;" />
        <button id="send-btn">Send</button>
      </div>
      <div class="meta" id="chat-meta">OpenAI-compatible endpoint: <code>POST /v1/chat/completions</code></div>
    </div>
  </section>
</main>
<script>
const COLORS = ['#38bdf8','#76b900','#3ddc84','#f59e0b','#a78bfa','#fb7185'];
const fmtBytes = (b) => {
  const units = ['B','KB','MB','GB','TB'];
  let v = Math.max(0, Number(b || 0)), i = 0;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
  return `${v.toFixed(i >= 3 ? 2 : 0)} ${units[i]}`;
};

function badgeClass(vendor) {
  const v = (vendor || 'unknown').toLowerCase();
  if (['nvidia','amd','intel','qualcomm','arm','samsung','android'].includes(v)) return 'badge-' + v;
  return 'badge-cpu';
}

function drawRing(nodes) {
  const svg = document.getElementById('ring-svg');
  svg.innerHTML = '';
  const cx = 250, cy = 110, r = nodes.length > 1 ? 74 : 0;
  const coords = nodes.map((n, i) => {
    const angle = (Math.PI * 2 * i) / nodes.length - Math.PI / 2;
    return { n, x: cx + r * Math.cos(angle), y: cy + r * Math.sin(angle) };
  });
  if (coords.length > 1) {
    coords.forEach((p, i) => {
      const q = coords[(i + 1) % coords.length];
      const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
      line.setAttribute('x1', p.x); line.setAttribute('y1', p.y);
      line.setAttribute('x2', q.x); line.setAttribute('y2', q.y);
      line.setAttribute('stroke', '#38bdf8'); line.setAttribute('stroke-width', '2');
      line.setAttribute('stroke-dasharray', '5,4'); line.setAttribute('opacity', '0.7');
      svg.appendChild(line);
    });
  }
  coords.forEach((p, i) => {
    const g = document.createElementNS('http://www.w3.org/2000/svg', 'g');
    const c = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
    c.setAttribute('cx', p.x); c.setAttribute('cy', p.y); c.setAttribute('r', '26');
    c.setAttribute('fill', '#19202e'); c.setAttribute('stroke', COLORS[i % COLORS.length]); c.setAttribute('stroke-width', '2.5');
    const t1 = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    t1.setAttribute('x', p.x); t1.setAttribute('y', p.y - 2);
    t1.setAttribute('text-anchor', 'middle'); t1.setAttribute('fill', '#e6edf3'); t1.setAttribute('font-size', '9');
    t1.textContent = p.n.node_id.slice(0, 10);
    const t2 = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    t2.setAttribute('x', p.x); t2.setAttribute('y', p.y + 11);
    t2.setAttribute('text-anchor', 'middle'); t2.setAttribute('fill', '#8b98b2'); t2.setAttribute('font-size', '8');
    t2.textContent = fmtBytes(p.n.capabilities.usable_memory_bytes);
    g.appendChild(c); g.appendChild(t1); g.appendChild(t2);
    svg.appendChild(g);
  });
}

async function refreshState() {
  const res = await fetch('/state');
  const data = await res.json();
  const nodes = Object.values(data.nodes || {});
  document.getElementById('stat-nodes').textContent = `${data.online_node_count}/${data.node_count}`;
  document.getElementById('stat-mem').textContent = fmtBytes(data.total_usable_memory_bytes);
  document.getElementById('stat-leader').textContent = (data.leader_id || '-').slice(0, 14);
  drawRing(nodes);

  const list = document.getElementById('nodes-list');
  list.innerHTML = nodes.map((n) => {
    const cap = n.capabilities || {};
    const gpus = cap.gpus || [];
    const osBadge = cap.is_android ? '<span class="badge badge-android">Android</span>' : `<span class="badge badge-cpu">${cap.os_name}</span>`;
    const gpuHtml = gpus.length
      ? gpus.map((g) => `<div class="gpu-line"><span><span class="badge ${badgeClass(g.vendor)}">${g.vendor}</span> ${g.name}</span><span>${g.backend} · ${fmtBytes(g.memory_total_bytes)}</span></div>`).join('')
      : `<div class="gpu-line"><span>CPU fallback (${cap.cpu_count} cores)</span><span>${fmtBytes(cap.ram_available_bytes)} free RAM</span></div>`;
    return `<div class="node-card">
      <div class="node-head">
        <strong>${n.node_id}</strong>
        <div class="row">${osBadge}<span class="badge badge-cpu">${cap.preferred_backend}</span></div>
      </div>
      <div class="meta">${n.base_url} · Usable: ${fmtBytes(cap.usable_memory_bytes)}${n.rtt_ms != null ? ` · RTT ${n.rtt_ms} ms` : ''}</div>
      ${gpuHtml}
    </div>`;
  }).join('');

  const insts = Object.values(data.instances || {});
  const instEl = document.getElementById('instances-list');
  if (!insts.length) {
    instEl.innerHTML = '<div class="meta">No models placed yet. Select a model above and click Place Model.</div>';
  } else {
    instEl.innerHTML = insts.map((inst) => {
      const total = inst.shards.reduce((a, s) => a + s.layer_count, 0) || 1;
      const bar = inst.shards.map((s, i) => {
        const pct = (s.layer_count / total) * 100;
        return `<div class="shard-seg" title="${s.node_id}: layers ${s.start_layer}-${s.end_layer - 1}" style="width:${pct}%;background:${COLORS[i % COLORS.length]}">${s.start_layer}-${s.end_layer - 1} (${s.backend})</div>`;
      }).join('');
      return `<div class="node-card">
        <div class="node-head">
          <strong>${inst.model_id} <span style="color:var(--muted);font-weight:400;">(${inst.quant})</span></strong>
          <button class="secondary" onclick="removeInst('${inst.instance_id}')">Remove</button>
        </div>
        <div class="shard-bar">${bar}</div>
      </div>`;
    }).join('');
  }
}

async function loadModels() {
  const res = await fetch('/models');
  const data = await res.json();
  const sel = document.getElementById('model-select');
  sel.innerHTML = (data.models || []).map((m) =>
    `<option value="${m.id}">${m.id} — ${m.n_layers} layers (~${fmtBytes(m.estimated_memory_bytes)})</option>`
  ).join('');
}

async function placeModel() {
  const modelId = document.getElementById('model-select').value;
  await fetch('/models/place', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ model_id: modelId })
  });
  await refreshState();
}

async function removeInst(id) {
  await fetch(`/models/instances/${id}`, { method: 'DELETE' });
  await refreshState();
}

async function sendChat() {
  const input = document.getElementById('chat-input');
  const text = input.value.trim();
  if (!text) return;
  input.value = '';
  const modelId = document.getElementById('model-select').value || 'llama-3.2-3b';
  const log = document.getElementById('chat-log');
  log.innerHTML += `<div class="msg user"><strong>You:</strong> ${text.replace(/</g, '&lt;')}</div>`;
  const bot = document.createElement('div');
  bot.className = 'msg assistant';
  bot.textContent = '...';
  log.appendChild(bot);
  log.scrollTop = log.scrollHeight;

  const res = await fetch('/v1/chat/completions', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      model: modelId,
      stream: true,
      messages: [{ role: 'user', content: text }]
    })
  });
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = '', out = '';
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    const lines = buf.split('\\n');
    buf = lines.pop();
    for (const line of lines) {
      if (!line.startsWith('data: ')) continue;
      const payload = line.slice(6).trim();
      if (payload === '[DONE]') continue;
      try {
        const obj = JSON.parse(payload);
        const delta = obj.choices?.[0]?.delta?.content || '';
        out += delta;
        bot.textContent = out;
        log.scrollTop = log.scrollHeight;
      } catch {}
    }
  }
}

document.getElementById('place-btn').onclick = placeModel;
document.getElementById('send-btn').onclick = sendChat;
document.getElementById('chat-input').addEventListener('keydown', (e) => { if (e.key === 'Enter') sendChat(); });

loadModels();
refreshState();
setInterval(refreshState, 3000);
</script>
</body>
</html>
"""
