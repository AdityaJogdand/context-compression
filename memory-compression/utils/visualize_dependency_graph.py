from __future__ import annotations

import os
import json
import webbrowser
from typing import Dict, Optional

import networkx as nx

# ── Obsidian-inspired color palette ───────────────────────────────────────────
# Muted, harmonious tones against deep dark backgrounds

NODE_COLORS = {
    "task":       {"fill": "#c4a7e7", "glow": "rgba(196,167,231,0.35)"},   # soft lavender
    "goal":       {"fill": "#9ccfd8", "glow": "rgba(156,207,216,0.35)"},   # muted teal
    "entity":     {"fill": "#f6c177", "glow": "rgba(246,193,119,0.35)"},   # warm amber
    "fact":       {"fill": "#eb6f92", "glow": "rgba(235,111,146,0.35)"},   # rose pink
    "reasoning":  {"fill": "#e0def4", "glow": "rgba(224,222,244,0.30)"},   # pale grey-lilac
    "preference": {"fill": "#3e8fb0", "glow": "rgba(62,143,176,0.35)"},    # ocean blue
    "identity":   {"fill": "#ea9a97", "glow": "rgba(234,154,151,0.35)"},   # blush salmon
}

EDGE_COLORS = {
    "requires":    "rgba(235,111,146,0.45)",   # rose — hard dep
    "supports":    "rgba(156,207,216,0.30)",    # teal — soft dep
    "contradicts": "rgba(246,193,119,0.50)",    # amber — override
}

FALLBACK_NODE = {"fill": "#908caa", "glow": "rgba(144,140,170,0.25)"}
FALLBACK_EDGE = "rgba(110,106,134,0.20)"


def _node_style(node_type: str) -> dict:
    return NODE_COLORS.get(str(node_type).lower(), FALLBACK_NODE)


def _edge_style(edge_type: str) -> str:
    return EDGE_COLORS.get(str(edge_type).lower(), FALLBACK_EDGE)


def visualize_dependency_graph(
    G: nx.DiGraph,
    output_path: str = "data/outputs/dependency_graph.html",
) -> str:
    """
    Generate a premium Obsidian-style interactive graph visualisation.

    Writes a self-contained HTML file using <canvas> rendering with a
    custom force-directed layout. No external dependencies at runtime.
    """

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # ── Prepare serialisable data ─────────────────────────────────────────────

    nodes_data = []
    for nid, data in G.nodes(data=True):
        style = _node_style(data.get("type", ""))
        label = str(data.get("label", nid))
        if len(label) > 45:
            label = label[:42] + "…"
        nodes_data.append({
            "id":       nid,
            "label":    label,
            "type":     str(data.get("type", "unknown")),
            "tier":     data.get("tier", 0),
            "salience": round(float(data.get("salience", 0)), 4),
            "fill":     style["fill"],
            "glow":     style["glow"],
        })

    edges_data = []
    for src, tgt, data in G.edges(data=True):
        edge_type = str(data.get("type", ""))
        edges_data.append({
            "source": src,
            "target": tgt,
            "type":   edge_type,
            "reason": data.get("reason", ""),
            "color":  _edge_style(edge_type),
        })

    graph_json = json.dumps({"nodes": nodes_data, "edges": edges_data})

    # ── Edge & node counts for stats ──────────────────────────────────────────
    type_counts = {}
    for n in nodes_data:
        t = n["type"]
        type_counts[t] = type_counts.get(t, 0) + 1

    edge_type_counts = {}
    for e in edges_data:
        t = e["type"]
        edge_type_counts[t] = edge_type_counts.get(t, 0) + 1

    # ── Write HTML ────────────────────────────────────────────────────────────

    html = _build_html(graph_json, type_counts, edge_type_counts, len(nodes_data), len(edges_data))

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    try:
        webbrowser.open("file://" + os.path.abspath(output_path))
    except Exception:
        pass

    return os.path.abspath(output_path)


def _build_html(graph_json, type_counts, edge_type_counts, total_nodes, total_edges):
    """Build the full self-contained HTML string."""

    # Build legend items from NODE_COLORS
    legend_items = ""
    for ntype, colors in NODE_COLORS.items():
        count = type_counts.get(ntype, 0)
        if count > 0:
            legend_items += f'''
            <div class="legend-item" data-type="{ntype}">
                <span class="legend-dot" style="background:{colors['fill']};box-shadow:0 0 6px {colors['glow']}"></span>
                <span class="legend-label">{ntype.title()}</span>
                <span class="legend-count">{count}</span>
            </div>'''

    return f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Memory Dependency Graph</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap');

  * {{ margin: 0; padding: 0; box-sizing: border-box; }}

  body {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background: #191724;
    color: #e0def4;
    overflow: hidden;
    height: 100vh;
    width: 100vw;
  }}

  canvas {{
    display: block;
    width: 100vw;
    height: 100vh;
    cursor: grab;
  }}
  canvas:active {{ cursor: grabbing; }}

  /* ── Header bar ─────────────────────────────────────────────── */
  .header {{
    position: fixed;
    top: 0; left: 0; right: 0;
    height: 52px;
    background: rgba(25,23,36,0.85);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border-bottom: 1px solid rgba(110,106,134,0.15);
    display: flex;
    align-items: center;
    padding: 0 24px;
    z-index: 100;
    gap: 16px;
  }}

  .header-title {{
    font-weight: 600;
    font-size: 14px;
    letter-spacing: 0.02em;
    color: #e0def4;
    opacity: 0.9;
  }}

  .header-dot {{
    width: 6px; height: 6px;
    border-radius: 50%;
    background: #c4a7e7;
    box-shadow: 0 0 8px rgba(196,167,231,0.5);
  }}

  .header-stats {{
    margin-left: auto;
    font-size: 12px;
    font-weight: 400;
    color: #908caa;
    letter-spacing: 0.01em;
  }}
  .header-stats span {{
    color: #e0def4;
    font-weight: 500;
  }}

  /* ── Legend panel ────────────────────────────────────────────── */
  .legend {{
    position: fixed;
    bottom: 24px;
    left: 24px;
    background: rgba(30,27,46,0.88);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid rgba(110,106,134,0.12);
    border-radius: 14px;
    padding: 16px 20px;
    z-index: 100;
    min-width: 180px;
  }}

  .legend-title {{
    font-size: 10px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #6e6a86;
    margin-bottom: 12px;
  }}

  .legend-item {{
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 4px 0;
    cursor: pointer;
    transition: opacity 0.2s;
  }}
  .legend-item:hover {{ opacity: 0.7; }}

  .legend-dot {{
    width: 10px; height: 10px;
    border-radius: 50%;
    flex-shrink: 0;
  }}

  .legend-label {{
    font-size: 12px;
    font-weight: 400;
    color: #e0def4;
    flex: 1;
  }}

  .legend-count {{
    font-size: 11px;
    font-weight: 500;
    color: #6e6a86;
    font-variant-numeric: tabular-nums;
  }}

  /* ── Edge legend ────────────────────────────────────────────── */
  .edge-legend {{
    position: fixed;
    bottom: 24px;
    right: 24px;
    background: rgba(30,27,46,0.88);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid rgba(110,106,134,0.12);
    border-radius: 14px;
    padding: 16px 20px;
    z-index: 100;
  }}

  .edge-legend-item {{
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 3px 0;
  }}

  .edge-line {{
    width: 24px; height: 2px;
    border-radius: 1px;
    flex-shrink: 0;
  }}

  .edge-label {{
    font-size: 12px;
    color: #908caa;
  }}

  .edge-count {{
    font-size: 11px;
    font-weight: 500;
    color: #6e6a86;
    margin-left: auto;
    font-variant-numeric: tabular-nums;
  }}

  /* ── Tooltip ────────────────────────────────────────────────── */
  .tooltip {{
    position: fixed;
    pointer-events: none;
    background: rgba(30,27,46,0.95);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid rgba(110,106,134,0.18);
    border-radius: 12px;
    padding: 14px 18px;
    z-index: 200;
    max-width: 320px;
    opacity: 0;
    transform: translateY(4px);
    transition: opacity 0.18s, transform 0.18s;
  }}

  .tooltip.visible {{
    opacity: 1;
    transform: translateY(0);
  }}

  .tooltip-label {{
    font-size: 13px;
    font-weight: 600;
    color: #e0def4;
    margin-bottom: 6px;
    line-height: 1.4;
  }}

  .tooltip-meta {{
    font-size: 11px;
    color: #908caa;
    line-height: 1.6;
  }}
  .tooltip-meta span {{
    color: #e0def4;
    font-weight: 500;
  }}

  .tooltip-type-dot {{
    display: inline-block;
    width: 8px; height: 8px;
    border-radius: 50%;
    margin-right: 6px;
    vertical-align: middle;
  }}

  /* ── Controls hint ──────────────────────────────────────────── */
  .controls-hint {{
    position: fixed;
    top: 68px;
    right: 24px;
    font-size: 11px;
    color: #6e6a86;
    z-index: 100;
    text-align: right;
    line-height: 1.8;
    opacity: 0.7;
  }}
  .controls-hint kbd {{
    background: rgba(110,106,134,0.15);
    border: 1px solid rgba(110,106,134,0.2);
    border-radius: 4px;
    padding: 1px 6px;
    font-family: inherit;
    font-size: 10px;
    color: #908caa;
  }}
</style>
</head>
<body>

<div class="header">
  <div class="header-dot"></div>
  <div class="header-title">Memory Graph</div>
  <div class="header-stats">
    <span>{total_nodes}</span> nodes &nbsp;·&nbsp; <span>{total_edges}</span> edges
  </div>
</div>

<div class="legend">
  <div class="legend-title">Node Types</div>
  {legend_items}
</div>

<div class="edge-legend">
  <div class="legend-title">Connections</div>
  <div class="edge-legend-item">
    <div class="edge-line" style="background:rgba(235,111,146,0.7)"></div>
    <span class="edge-label">Requires</span>
    <span class="edge-count">{edge_type_counts.get('requires', 0)}</span>
  </div>
  <div class="edge-legend-item">
    <div class="edge-line" style="background:rgba(156,207,216,0.55)"></div>
    <span class="edge-label">Supports</span>
    <span class="edge-count">{edge_type_counts.get('supports', 0)}</span>
  </div>
  <div class="edge-legend-item">
    <div class="edge-line" style="background:rgba(246,193,119,0.7)"></div>
    <span class="edge-label">Contradicts</span>
    <span class="edge-count">{edge_type_counts.get('contradicts', 0)}</span>
  </div>
</div>

<div class="controls-hint">
  <kbd>Scroll</kbd> Zoom &nbsp; <kbd>Drag</kbd> Pan<br>
  <kbd>Click</kbd> Focus node &nbsp; <kbd>Esc</kbd> Reset
</div>

<div class="tooltip" id="tooltip">
  <div class="tooltip-label" id="tooltip-label"></div>
  <div class="tooltip-meta" id="tooltip-meta"></div>
</div>

<canvas id="canvas"></canvas>

<script>
// ── Data ──────────────────────────────────────────────────────────────────────
const graphData = {graph_json};

// ── Canvas setup ──────────────────────────────────────────────────────────────
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
let W, H, dpr;

function resize() {{
  dpr = window.devicePixelRatio || 1;
  W = window.innerWidth;
  H = window.innerHeight;
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  canvas.style.width = W + 'px';
  canvas.style.height = H + 'px';
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}}
window.addEventListener('resize', resize);
resize();

// ── Node & edge data structures ───────────────────────────────────────────────
const nodes = graphData.nodes.map((n, i) => {{
  const angle = (2 * Math.PI * i) / graphData.nodes.length;
  const r = 120 + Math.random() * 180;
  return {{
    ...n,
    x: W / 2 + Math.cos(angle) * r + (Math.random() - 0.5) * 60,
    y: H / 2 + Math.sin(angle) * r + (Math.random() - 0.5) * 60,
    vx: 0,
    vy: 0,
    radius: 6,
  }};
}});

const nodeMap = {{}};
nodes.forEach(n => nodeMap[n.id] = n);

const edges = graphData.edges.map(e => ({{
  ...e,
  sourceNode: nodeMap[e.source],
  targetNode: nodeMap[e.target],
}})).filter(e => e.sourceNode && e.targetNode);

// ── Camera (pan & zoom) ───────────────────────────────────────────────────────
let cam = {{ x: 0, y: 0, zoom: 1 }};

function screenToWorld(sx, sy) {{
  return {{
    x: (sx - W / 2) / cam.zoom + cam.x,
    y: (sy - H / 2) / cam.zoom + cam.y,
  }};
}}

function worldToScreen(wx, wy) {{
  return {{
    x: (wx - cam.x) * cam.zoom + W / 2,
    y: (wy - cam.y) * cam.zoom + H / 2,
  }};
}}

// ── Force simulation ──────────────────────────────────────────────────────────
const SIM = {{
  repulsion: 8000,
  attraction: 0.005,
  springLen: 200,
  centerGravity: 0.01,
  damping: 0.88,
  minVel: 0.01,
}};

function simulate() {{
  const N = nodes.length;

  // Repulsion (all pairs)
  for (let i = 0; i < N; i++) {{
    for (let j = i + 1; j < N; j++) {{
      let dx = nodes[i].x - nodes[j].x;
      let dy = nodes[i].y - nodes[j].y;
      let dist = Math.sqrt(dx * dx + dy * dy) || 1;
      let force = SIM.repulsion / (dist * dist);
      let fx = (dx / dist) * force;
      let fy = (dy / dist) * force;
      nodes[i].vx += fx;
      nodes[i].vy += fy;
      nodes[j].vx -= fx;
      nodes[j].vy -= fy;
    }}
  }}

  // Attraction (edges)
  edges.forEach(e => {{
    let dx = e.targetNode.x - e.sourceNode.x;
    let dy = e.targetNode.y - e.sourceNode.y;
    let dist = Math.sqrt(dx * dx + dy * dy) || 1;
    let force = (dist - SIM.springLen) * SIM.attraction;
    let fx = (dx / dist) * force;
    let fy = (dy / dist) * force;
    e.sourceNode.vx += fx;
    e.sourceNode.vy += fy;
    e.targetNode.vx -= fx;
    e.targetNode.vy -= fy;
  }});

  // Center gravity
  const cx = W / 2, cy = H / 2;
  nodes.forEach(n => {{
    n.vx += (cx - n.x) * SIM.centerGravity;
    n.vy += (cy - n.y) * SIM.centerGravity;
  }});

  // Apply velocity with damping
  nodes.forEach(n => {{
    n.vx *= SIM.damping;
    n.vy *= SIM.damping;
    if (n === dragNode) return;
    n.x += n.vx;
    n.y += n.vy;
  }});
}}

// ── Drawing ───────────────────────────────────────────────────────────────────
let hoveredNode = null;
let focusedNode = null;
let time = 0;

function draw() {{
  time += 0.012;
  ctx.clearRect(0, 0, W, H);

  // Background
  ctx.fillStyle = '#191724';
  ctx.fillRect(0, 0, W, H);

  // Subtle grid dots
  const gridSize = 40;
  ctx.fillStyle = 'rgba(110,106,134,0.06)';
  for (let gx = ((-cam.x * cam.zoom + W/2) % (gridSize * cam.zoom) + gridSize * cam.zoom) % (gridSize * cam.zoom);
       gx < W; gx += gridSize * cam.zoom) {{
    for (let gy = ((-cam.y * cam.zoom + H/2) % (gridSize * cam.zoom) + gridSize * cam.zoom) % (gridSize * cam.zoom);
         gy < H; gy += gridSize * cam.zoom) {{
      ctx.fillRect(gx - 0.5, gy - 0.5, 1, 1);
    }}
  }}

  ctx.save();
  ctx.translate(W / 2, H / 2);
  ctx.scale(cam.zoom, cam.zoom);
  ctx.translate(-cam.x, -cam.y);

  const isFocusing = focusedNode !== null;
  const connectedToFocus = new Set();
  if (isFocusing) {{
    edges.forEach(e => {{
      if (e.sourceNode === focusedNode) connectedToFocus.add(e.targetNode.id);
      if (e.targetNode === focusedNode) connectedToFocus.add(e.sourceNode.id);
    }});
    connectedToFocus.add(focusedNode.id);
  }}

  // Hover neighbourhood
  const isHovering = hoveredNode !== null && !isFocusing;
  const connectedToHover = new Set();
  if (isHovering) {{
    edges.forEach(e => {{
      if (e.sourceNode === hoveredNode) connectedToHover.add(e.targetNode.id);
      if (e.targetNode === hoveredNode) connectedToHover.add(e.sourceNode.id);
    }});
    connectedToHover.add(hoveredNode.id);
  }}

  // ── Draw edges ──────────────────────────────────────────────────────────────
  edges.forEach(e => {{
    const s = e.sourceNode;
    const t = e.targetNode;

    let alpha = 1;
    let isActiveEdge = false;
    if (isFocusing) {{
      const connected = (s === focusedNode || t === focusedNode);
      alpha = connected ? 1 : 0.06;
      isActiveEdge = connected;
    }} else if (isHovering) {{
      const connected = (s === hoveredNode || t === hoveredNode);
      alpha = connected ? 1 : 0.08;
      isActiveEdge = connected;
    }}

    // Curved bezier
    const mx = (s.x + t.x) / 2;
    const my = (s.y + t.y) / 2;
    const dx = t.x - s.x;
    const dy = t.y - s.y;
    const dist = Math.sqrt(dx*dx + dy*dy) || 1;
    const offset = Math.min(dist * 0.15, 40);
    const cpx = mx + (-dy / dist) * offset;
    const cpy = my + (dx / dist) * offset;

    // Glow pass for active edges
    if (isActiveEdge) {{
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(s.x, s.y);
      ctx.quadraticCurveTo(cpx, cpy, t.x, t.y);
      ctx.strokeStyle = e.color.replace(/[\\d.]+\\)$/, '0.6)');
      ctx.lineWidth = 6;
      ctx.shadowColor = e.color.replace(/[\\d.]+\\)$/, '0.8)');
      ctx.shadowBlur = 12;
      ctx.globalAlpha = 0.5;
      ctx.stroke();
      ctx.restore();
    }}

    ctx.beginPath();
    ctx.moveTo(s.x, s.y);
    ctx.quadraticCurveTo(cpx, cpy, t.x, t.y);

    // Parse edge color and apply alpha
    let color = e.color;
    if (isActiveEdge) {{
      // Brighter version for active edges
      color = color.replace(/[\\d.]+\\)$/, '0.9)');
    }} else if (alpha < 1) {{
      color = color.replace(/[\\d.]+\\)$/, (alpha * 0.3).toFixed(2) + ')');
    }}
    ctx.strokeStyle = color;
    ctx.lineWidth = isActiveEdge ? 2.5 : (e.type === 'requires' ? 1.5 : 1);
    ctx.stroke();

    // Arrow
    if (alpha > 0.1) {{
      const arrowLen = isActiveEdge ? 10 : 8;
      const t2 = 0.85;
      const ax = (1-t2)*(1-t2)*s.x + 2*(1-t2)*t2*cpx + t2*t2*t.x;
      const ay = (1-t2)*(1-t2)*s.y + 2*(1-t2)*t2*cpy + t2*t2*t.y;
      const dxA = 2*(1-t2)*(cpx-s.x) + 2*t2*(t.x-cpx);
      const dyA = 2*(1-t2)*(cpy-s.y) + 2*t2*(t.y-cpy);
      const dA = Math.sqrt(dxA*dxA + dyA*dyA) || 1;
      const angle = Math.atan2(dyA, dxA);

      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(ax - arrowLen * Math.cos(angle - 0.35), ay - arrowLen * Math.sin(angle - 0.35));
      ctx.moveTo(ax, ay);
      ctx.lineTo(ax - arrowLen * Math.cos(angle + 0.35), ay - arrowLen * Math.sin(angle + 0.35));
      ctx.strokeStyle = color;
      ctx.lineWidth = isActiveEdge ? 1.8 : 1.2;
      ctx.stroke();
    }}
  }});

  // ── Draw nodes ──────────────────────────────────────────────────────────────
  nodes.forEach(n => {{
    let alpha = 1;
    let nodeRadius = n.radius;
    const isHovered = (n === hoveredNode);
    const isFocused = (n === focusedNode);
    const isHoverNeighbor = isHovering && connectedToHover.has(n.id) && !isHovered;

    if (isFocusing && !connectedToFocus.has(n.id)) {{
      alpha = 0.08;
    }} else if (isHovering && !connectedToHover.has(n.id)) {{
      alpha = 0.10;
    }}

    if (isHovered || isFocused) {{
      nodeRadius = 10;
    }} else if (isHoverNeighbor) {{
      nodeRadius = 8;
    }}

    // Glow — enhanced for hovered node and its neighbors
    if (alpha > 0.1) {{
      const pulse = 1 + Math.sin(time * 1.5 + nodes.indexOf(n) * 0.3) * 0.08;
      const glowMult = (isHovered || isFocused) ? 5.0 : (isHoverNeighbor ? 4.0 : 3.5);
      const glowAlpha = (isHovered || isFocused) ? 1.2 : (isHoverNeighbor ? 1.0 : 1.0);
      const glowRadius = nodeRadius * glowMult * pulse;
      const gradient = ctx.createRadialGradient(n.x, n.y, nodeRadius * 0.5, n.x, n.y, glowRadius);
      gradient.addColorStop(0, n.glow);
      gradient.addColorStop(1, 'transparent');
      ctx.fillStyle = gradient;
      ctx.globalAlpha = alpha * glowAlpha;
      ctx.beginPath();
      ctx.arc(n.x, n.y, glowRadius, 0, Math.PI * 2);
      ctx.fill();
    }}

    // Node circle
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    ctx.arc(n.x, n.y, nodeRadius, 0, Math.PI * 2);
    ctx.fillStyle = n.fill;
    ctx.fill();

    // Bright ring on hover/focus/neighbor
    if ((isHovered || isFocused || isHoverNeighbor) && alpha > 0.5) {{
      ctx.beginPath();
      ctx.arc(n.x, n.y, nodeRadius + 3, 0, Math.PI * 2);
      ctx.strokeStyle = n.fill;
      ctx.lineWidth = (isHovered || isFocused) ? 2 : 1.2;
      ctx.globalAlpha = (isHovered || isFocused) ? 0.55 : 0.35;
      ctx.stroke();
    }}

    // Label
    if (alpha > 0.15) {{
      ctx.globalAlpha = (isHovered || isFocused || isHoverNeighbor) ? alpha * 0.95 : alpha * 0.85;
      ctx.font = (isHovered || isFocused) ? '500 12px Inter, sans-serif'
               : isHoverNeighbor ? '500 11px Inter, sans-serif'
               : '400 11px Inter, sans-serif';
      ctx.fillStyle = '#e0def4';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';

      // Truncate label for rendering — show full for hovered/focused/neighbor
      let label = n.label;
      if (label.length > 30 && !(isHovered || isFocused || isHoverNeighbor)) {{
        label = label.substring(0, 27) + '…';
      }}

      ctx.fillText(label, n.x, n.y + nodeRadius + 6);
    }}

    ctx.globalAlpha = 1;
  }});

  ctx.restore();
}}

// ── Interaction ───────────────────────────────────────────────────────────────
let dragNode = null;
let isPanning = false;
let panStart = {{ x: 0, y: 0 }};
let lastMouse = {{ x: 0, y: 0 }};

function getNodeAt(sx, sy) {{
  const w = screenToWorld(sx, sy);
  let closest = null;
  let closestDist = Infinity;
  nodes.forEach(n => {{
    const dx = n.x - w.x;
    const dy = n.y - w.y;
    const dist = Math.sqrt(dx * dx + dy * dy);
    const hitRadius = Math.max(n.radius * 2, 16) / cam.zoom;
    if (dist < hitRadius && dist < closestDist) {{
      closest = n;
      closestDist = dist;
    }}
  }});
  return closest;
}}

canvas.addEventListener('mousedown', e => {{
  const node = getNodeAt(e.clientX, e.clientY);
  if (node) {{
    dragNode = node;
  }} else {{
    isPanning = true;
    panStart = {{ x: e.clientX, y: e.clientY }};
  }}
}});

canvas.addEventListener('mousemove', e => {{
  lastMouse = {{ x: e.clientX, y: e.clientY }};

  if (dragNode) {{
    const w = screenToWorld(e.clientX, e.clientY);
    dragNode.x = w.x;
    dragNode.y = w.y;
    dragNode.vx = 0;
    dragNode.vy = 0;
    return;
  }}

  if (isPanning) {{
    cam.x -= (e.clientX - panStart.x) / cam.zoom;
    cam.y -= (e.clientY - panStart.y) / cam.zoom;
    panStart = {{ x: e.clientX, y: e.clientY }};
    return;
  }}

  const node = getNodeAt(e.clientX, e.clientY);
  hoveredNode = node;
  canvas.style.cursor = node ? 'pointer' : 'grab';

  // Tooltip
  const tooltip = document.getElementById('tooltip');
  if (node) {{
    const tLabel = document.getElementById('tooltip-label');
    const tMeta = document.getElementById('tooltip-meta');

    tLabel.innerHTML = '<span class="tooltip-type-dot" style="background:' + node.fill + '"></span>' + node.label;
    tMeta.innerHTML = 'Type: <span>' + node.type + '</span><br>'
                    + 'Tier: <span>' + (node.tier || '—') + '</span><br>'
                    + 'Salience: <span>' + (node.salience || '—') + '</span>';

    tooltip.style.left = Math.min(e.clientX + 16, W - 340) + 'px';
    tooltip.style.top = Math.min(e.clientY + 16, H - 120) + 'px';
    tooltip.classList.add('visible');
  }} else {{
    tooltip.classList.remove('visible');
  }}
}});

canvas.addEventListener('mouseup', () => {{
  dragNode = null;
  isPanning = false;
}});

canvas.addEventListener('click', e => {{
  const node = getNodeAt(e.clientX, e.clientY);
  if (node) {{
    focusedNode = (focusedNode === node) ? null : node;
  }} else {{
    focusedNode = null;
  }}
}});

canvas.addEventListener('wheel', e => {{
  e.preventDefault();
  const factor = e.deltaY > 0 ? 0.92 : 1.08;
  const newZoom = Math.max(0.15, Math.min(5, cam.zoom * factor));

  // Zoom toward mouse
  const wx = (e.clientX - W/2) / cam.zoom + cam.x;
  const wy = (e.clientY - H/2) / cam.zoom + cam.y;
  cam.zoom = newZoom;
  cam.x = wx - (e.clientX - W/2) / cam.zoom;
  cam.y = wy - (e.clientY - H/2) / cam.zoom;
}}, {{ passive: false }});

document.addEventListener('keydown', e => {{
  if (e.key === 'Escape') {{
    focusedNode = null;
    hoveredNode = null;
    document.getElementById('tooltip').classList.remove('visible');
  }}
}});

// ── Legend filtering ──────────────────────────────────────────────────────────
document.querySelectorAll('.legend-item').forEach(item => {{
  item.addEventListener('click', () => {{
    const type = item.dataset.type;
    // Find first node of this type and center on it
    const target = nodes.find(n => n.type === type);
    if (target) {{
      cam.x = target.x;
      cam.y = target.y;
      cam.zoom = 1.5;
    }}
  }});
}});

// ── Animation loop ────────────────────────────────────────────────────────────
let frame = 0;
function loop() {{
  // Run simulation more aggressively at start
  const iterations = frame < 100 ? 3 : 1;
  for (let i = 0; i < iterations; i++) simulate();
  draw();
  frame++;
  requestAnimationFrame(loop);
}}
loop();
</script>
</body>
</html>'''