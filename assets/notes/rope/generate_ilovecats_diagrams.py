"""Generate custom SVG diagrams for the RoPE notes ('I love cats' examples)."""

import math
from pathlib import Path

OUT_DIR = Path(__file__).parent


def write_abs_vs_rope_svg() -> None:
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 290" role="img" aria-labelledby="abs-rope-title abs-rope-desc">
  <title id="abs-rope-title">Absolute position encoding vs. RoPE on "I love cats"</title>
  <desc id="abs-rope-desc">Left: Absolute PE adds position vectors p0, p1, p2 to token embeddings once before Layer 1, so q, k, v, and the MLP all see them. Right: RoPE leaves embeddings and v alone, and rotates q and k by R(m) inside every attention layer.</desc>
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 8 5 L 0 9 z" fill="#475569"/>
    </marker>
    <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 8 5 L 0 9 z" fill="#245e93"/>
    </marker>
    <style>
      .bg { fill: #fafbfd; stroke: #e2e8f0; stroke-width: 1; }
      .panel { fill: #ffffff; stroke: #cbd5e1; stroke-width: 1.2; rx: 10; }
      .title { font: 600 14px system-ui, -apple-system, sans-serif; fill: #0f172a; }
      .sub { font: 400 11.5px system-ui, -apple-system, sans-serif; fill: #475569; }
      .tok { font: 600 12.5px system-ui, -apple-system, sans-serif; fill: #1e293b; }
      .box { fill: #f1f5f9; stroke: #94a3b8; stroke-width: 1; rx: 6; }
      .box-accent { fill: #eff6ff; stroke: #245e93; stroke-width: 1.3; rx: 6; }
      .box-pos { fill: #fff7ed; stroke: #c2410c; stroke-width: 1.1; rx: 5; }
      .math { font: 600 12px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #0f172a; }
      .math-blue { font: 600 12px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #1d4ed8; }
      .math-orange { font: 600 11.5px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #c2410c; }
      .line { stroke: #475569; stroke-width: 1.3; fill: none; }
      .line-blue { stroke: #245e93; stroke-width: 1.5; fill: none; }
    </style>
  </defs>

  <rect class="bg" x="1" y="1" width="758" height="288" rx="12"/>

  <!-- Left Panel: Absolute PE -->
  <rect class="panel" x="16" y="16" width="354" height="258"/>
  <text class="title" x="32" y="42">Absolute PE (added once at input)</text>
  <text class="sub" x="32" y="60">Position enters the residual stream before Layer 1</text>

  <!-- Tokens -->
  <rect class="box" x="32" y="80" width="88" height="32"/>
  <text class="tok" x="76" y="100" text-anchor="middle">emb("I")</text>
  <rect class="box" x="148" y="80" width="96" height="32"/>
  <text class="tok" x="196" y="100" text-anchor="middle">emb("love")</text>
  <rect class="box" x="268" y="80" width="88" height="32"/>
  <text class="tok" x="312" y="100" text-anchor="middle">emb("cats")</text>

  <!-- Plus circles and p_t -->
  <rect class="box-pos" x="52" y="124" width="48" height="24"/>
  <text class="math-orange" x="76" y="140" text-anchor="middle">+ p₀</text>
  <rect class="box-pos" x="172" y="124" width="48" height="24"/>
  <text class="math-orange" x="196" y="140" text-anchor="middle">+ p₁</text>
  <rect class="box-pos" x="288" y="124" width="48" height="24"/>
  <text class="math-orange" x="312" y="140" text-anchor="middle">+ p₂</text>

  <path class="line" d="M76 148 V170" marker-end="url(#arr)"/>
  <path class="line" d="M196 148 V170" marker-end="url(#arr)"/>
  <path class="line" d="M312 148 V170" marker-end="url(#arr)"/>

  <rect class="box" x="32" y="176" width="324" height="38"/>
  <text class="sub" x="194" y="199" text-anchor="middle">Layer 1..L: q, k, v, and MLP all see (xₜ + pₜ)</text>

  <text class="sub" x="194" y="242" text-anchor="middle">Score depends on absolute positions m and n</text>

  <!-- Right Panel: RoPE -->
  <rect class="panel" x="390" y="16" width="354" height="258"/>
  <text class="title" x="406" y="42">RoPE (rotated in every attention layer)</text>
  <text class="sub" x="406" y="60">Only q and k are rotated; v and MLP stay position-free</text>

  <!-- Projection inputs -->
  <rect class="box" x="406" y="80" width="322" height="34"/>
  <text class="sub" x="567" y="101" text-anchor="middle">Token vectors x₀ ("I"), x₁ ("love"), x₂ ("cats")</text>

  <!-- Split to q, k, v -->
  <path class="line" d="M475 114 V134" marker-end="url(#arr)"/>
  <path class="line" d="M567 114 V134" marker-end="url(#arr)"/>
  <path class="line" d="M665 114 V196" marker-end="url(#arr)"/>

  <rect class="box-accent" x="418" y="138" width="114" height="38"/>
  <text class="math-blue" x="475" y="155" text-anchor="middle">qₘ → R(m)qₘ</text>
  <text class="sub" x="475" y="170" text-anchor="middle">rotate query</text>

  <rect class="box-accent" x="542" y="138" width="114" height="38"/>
  <text class="math-blue" x="599" y="155" text-anchor="middle">kₙ → R(n)kₙ</text>
  <text class="sub" x="599" y="170" text-anchor="middle">rotate key</text>

  <rect class="box" x="666" y="138" width="62" height="38"/>
  <text class="math" x="697" y="155" text-anchor="middle">vₙ</text>
  <text class="sub" x="697" y="170" text-anchor="middle">untouched</text>

  <path class="line-blue" d="M475 176 V196" marker-end="url(#arr-blue)"/>
  <path class="line-blue" d="M599 176 V196" marker-end="url(#arr-blue)"/>

  <rect class="box-accent" x="406" y="200" width="322" height="34"/>
  <text class="math-blue" x="567" y="221" text-anchor="middle">score = (R(m)qₘ) · (R(n)kₙ) = qₘᵀ R(n−m) kₙ</text>

  <text class="sub" x="567" y="256" text-anchor="middle">Score depends only on relative offset (n − m)</text>
</svg>
"""
    (OUT_DIR / "abs-vs-rope-ilovecats.svg").write_text(svg, encoding="utf-8")


def write_2d_rotation_shift_svg() -> None:
    # Draw two side-by-side unit-circle panels:
    # Left: "I love cats": love at n=1 (angle 1*theta), cats at m=2 (angle 2*theta)
    # Right: "Oh I love cats": love at n=2 (angle 2*theta), cats at m=3 (angle 3*theta)
    # Use theta = 32 deg so angles are clear and well-separated visually.
    theta_deg = 32.0
    r = 72.0

    def pt(cx: float, cy: float, deg: float, radius: float = r) -> tuple[float, float]:
        rad = math.radians(deg)
        return cx + radius * math.cos(rad), cy - radius * math.sin(rad)

    def arc_path(cx: float, cy: float, deg1: float, deg2: float, radius: float) -> str:
        x1, y1 = pt(cx, cy, deg1, radius)
        x2, y2 = pt(cx, cy, deg2, radius)
        return f"M {x1:.2f} {y1:.2f} A {radius} {radius} 0 0 0 {x2:.2f} {y2:.2f}"

    # Base vector angle for q_cats and k_love (say both start near 20 deg / 20 deg for pure angle illustration,
    # or k_love at 15 deg + n*theta, q_cats at 15 deg + m*theta so gap is exact theta)
    base = 15.0
    # Left panel center (185, 145)
    c1x, c1y = 185.0, 155.0
    k1_deg = base + 1 * theta_deg  # 47 deg
    q1_deg = base + 2 * theta_deg  # 79 deg
    k1x, k1y = pt(c1x, c1y, k1_deg)
    q1x, q1y = pt(c1x, c1y, q1_deg)
    k1_lbl_x, k1_lbl_y = pt(c1x, c1y, k1_deg, r + 24)
    q1_lbl_x, q1_lbl_y = pt(c1x, c1y, q1_deg, r + 20)
    gap1_x, gap1_y = pt(c1x, c1y, (k1_deg + q1_deg) / 2, 46)

    # Right panel center (545, 155)
    c2x, c2y = 545.0, 155.0
    k2_deg = base + 2 * theta_deg  # 79 deg
    q2_deg = base + 3 * theta_deg  # 111 deg
    k2x, k2y = pt(c2x, c2y, k2_deg)
    q2x, q2y = pt(c2x, c2y, q2_deg)
    k2_lbl_x, k2_lbl_y = pt(c2x, c2y, k2_deg, r + 22)
    q2_lbl_x, q2_lbl_y = pt(c2x, c2y, q2_deg, r + 22)
    gap2_x, gap2_y = pt(c2x, c2y, (k2_deg + q2_deg) / 2, 46)

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 730 275" role="img" aria-labelledby="rot-shift-title rot-shift-desc">
  <title id="rot-shift-title">Why shifting both tokens preserves their attention score</title>
  <desc id="rot-shift-desc">In "I love cats", love is at position 1 and cats at position 2. In "Oh I love cats", both shift by +1 to positions 2 and 3. Both vectors rotate by the same extra angle theta, so the angle between them and their dot product stay unchanged.</desc>
  <defs>
    <marker id="arr-q" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 8 5 L 0 9 z" fill="#245e93"/>
    </marker>
    <marker id="arr-k" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 8 5 L 0 9 z" fill="#a04713"/>
    </marker>
    <style>
      .bg {{ fill: #fafbfd; stroke: #e2e8f0; stroke-width: 1; }}
      .panel {{ fill: #ffffff; stroke: #cbd5e1; stroke-width: 1.2; rx: 10; }}
      .title {{ font: 600 13.5px system-ui, -apple-system, sans-serif; fill: #0f172a; }}
      .sub {{ font: 400 11.5px system-ui, -apple-system, sans-serif; fill: #475569; }}
      .axis {{ stroke: #e2e8f0; stroke-width: 1.1; }}
      .orbit {{ fill: none; stroke: #cbd5e1; stroke-width: 1; stroke-dasharray: 3 3; }}
      .vec-q {{ stroke: #245e93; stroke-width: 2.4; }}
      .vec-k {{ stroke: #a04713; stroke-width: 2.4; }}
      .lbl-q {{ font: 600 12px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #245e93; }}
      .lbl-k {{ font: 600 12px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #a04713; }}
      .arc {{ fill: none; stroke: #0f766e; stroke-width: 1.8; }}
      .lbl-arc {{ font: 600 12px system-ui, -apple-system, sans-serif; fill: #0f766e; }}
    </style>
  </defs>

  <rect class="bg" x="1" y="1" width="728" height="273" rx="12"/>

  <!-- Left Panel -->
  <rect class="panel" x="14" y="14" width="342" height="247"/>
  <text class="title" x="185" y="38" text-anchor="middle">"I love cats"  (n = 1, m = 2)</text>
  <line class="axis" x1="85" y1="{c1y}" x2="285" y2="{c1y}"/>
  <line class="axis" x1="{c1x}" y1="62" x2="{c1x}" y2="242"/>
  <circle class="orbit" cx="{c1x}" cy="{c1y}" r="{r}"/>
  <path class="arc" d="{arc_path(c1x, c1y, k1_deg, q1_deg, 34)}"/>
  <line class="vec-k" x1="{c1x}" y1="{c1y}" x2="{k1x:.2f}" y2="{k1y:.2f}" marker-end="url(#arr-k)"/>
  <line class="vec-q" x1="{c1x}" y1="{c1y}" x2="{q1x:.2f}" y2="{q1y:.2f}" marker-end="url(#arr-q)"/>
  <circle cx="{c1x}" cy="{c1y}" r="3" fill="#0f172a"/>
  <text class="lbl-k" x="{k1_lbl_x:.1f}" y="{k1_lbl_y:.1f}" text-anchor="middle">R(1)k</text>
  <text class="lbl-q" x="{q1_lbl_x:.1f}" y="{q1_lbl_y:.1f}" text-anchor="middle">R(2)q</text>
  <text class="lbl-arc" x="{gap1_x:.1f}" y="{gap1_y:.1f}" text-anchor="middle">θ</text>
  <text class="sub" x="185" y="248" text-anchor="middle">Gap = (2 − 1)θ = θ</text>

  <!-- Right Panel -->
  <rect class="panel" x="374" y="14" width="342" height="247"/>
  <text class="title" x="545" y="38" text-anchor="middle">"Oh I love cats"  (n = 2, m = 3)</text>
  <line class="axis" x1="445" y1="{c2y}" x2="645" y2="{c2y}"/>
  <line class="axis" x1="{c2x}" y1="62" x2="{c2x}" y2="242"/>
  <circle class="orbit" cx="{c2x}" cy="{c2y}" r="{r}"/>
  <path class="arc" d="{arc_path(c2x, c2y, k2_deg, q2_deg, 34)}"/>
  <line class="vec-k" x1="{c2x}" y1="{c2y}" x2="{k2x:.2f}" y2="{k2y:.2f}" marker-end="url(#arr-k)"/>
  <line class="vec-q" x1="{c2x}" y1="{c2y}" x2="{q2x:.2f}" y2="{q2y:.2f}" marker-end="url(#arr-q)"/>
  <circle cx="{c2x}" cy="{c2y}" r="3" fill="#0f172a"/>
  <text class="lbl-k" x="{k2_lbl_x:.1f}" y="{k2_lbl_y:.1f}" text-anchor="middle">R(2)k</text>
  <text class="lbl-q" x="{q2_lbl_x:.1f}" y="{q2_lbl_y:.1f}" text-anchor="middle">R(3)q</text>
  <text class="lbl-arc" x="{gap2_x:.1f}" y="{gap2_y:.1f}" text-anchor="middle">θ</text>
  <text class="sub" x="545" y="248" text-anchor="middle">Both rotate by +θ → same gap θ, same score</text>
</svg>
"""
    (OUT_DIR / "rope-2d-rotation-shift.svg").write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    write_abs_vs_rope_svg()
    write_2d_rotation_shift_svg()
    print("Generated SVGs in", OUT_DIR)
