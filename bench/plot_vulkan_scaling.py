#!/usr/bin/env python3
"""Generate vulkan-scaling.svg from the Vulkan sweeps in bench/gpus/.

Reads the per-device sweep files, plots throughput (cells*evals/s) against
grid size on log-log axes, and writes bench/vulkan-scaling.svg.

Usage: python3 bench/plot_vulkan_scaling.py
"""
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
GPUS = os.path.join(HERE, "gpus")
OUT = os.path.join(HERE, "vulkan-scaling.svg")

# (legend label, data file, colour, marker shape)
SERIES = [
    ("RTX 2060 (Vulkan, staged)", "RTX 2060 (Vulkan).txt", "#d62728", "circle"),
    ("Intel UHD Graphics 730 (Vulkan APU, mapped)",
     "Intel UHD Graphics 730 (Vulkan APU).txt", "#2ca02c", "square"),
    ("Intel Arc 140T (Vulkan APU)",
     "Intel Arc 140T (Vulkan APU).txt", "#1f77b4", "diamond"),
    ("Intel UHD Graphics 770 (Vulkan APU, mapped)",
     "Intel UHD Graphics 770 (Vulkan APU).txt", "#ff7f0e", "triangle"),
    ("Radeon 8060S (Vulkan APU, mapped)",
     "Radeon 8060S (Vulkan APU).txt", "#9467bd", "pentagon"),
    ("Apple M4 (Vulkan APU, MoltenVK)",
     "Apple M4 (Vulkan APU, MoltenVK).txt", "#8c564b", "hexagon"),
]

# Plot geometry (matches the original hand-generated chart).
X0, Y_TOP, Y_BOT, X_STEP = 90.0, 110.0, 530.0, 101.25
Y_PER_DECADE = 105.0
Y_MIN_VAL = 1e5


def read_sweep(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        f = line.split()
        if len(f) < 3:
            continue
        cells, perf = float(f[0]), float(f[1])
        idx = int(round(math.log2(cells) / 2)) - 5  # 32^2 -> 0 ... 8192^2 -> 8
        rows.append((idx, cells, perf))
    rows.sort()
    return rows


def x_of(idx):
    return X0 + idx * X_STEP


def y_of(val):
    return Y_BOT - Y_PER_DECADE * math.log10(val / Y_MIN_VAL)


def grid_label(idx):
    return f"{32 * 2 ** idx}²"


def marker(shape, x, y, color, title):
    t = f"<title>{title}</title>"
    if shape == "circle":
        return (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="#ffffff" '
                f'stroke="{color}" stroke-width="2">{t}</circle>')
    if shape == "square":
        return (f'<rect x="{x - 4.2:.1f}" y="{y - 4.2:.1f}" width="8.4" height="8.4" '
                f'fill="#ffffff" stroke="{color}" stroke-width="2">{t}</rect>')
    if shape == "diamond":
        pts = [(x, y - 5), (x + 5, y), (x, y + 5), (x - 5, y)]
    elif shape == "triangle":
        pts = [(x, y - 5.6), (x + 5.2, y + 4.4), (x - 5.2, y + 4.4)]
    elif shape == "pentagon":
        pts = [(x, y - 5.2), (x + 4.9, y - 1.6), (x + 3.1, y + 4.2),
               (x - 3.1, y + 4.2), (x - 4.9, y - 1.6)]
    elif shape == "hexagon":
        pts = [(x, y - 5.2), (x + 4.5, y - 2.6), (x + 4.5, y + 2.6),
               (x, y + 5.2), (x - 4.5, y + 2.6), (x - 4.5, y - 2.6)]
    else:
        raise ValueError(shape)
    d = "M " + " L ".join(f"{px:.1f} {py:.1f}" for px, py in pts) + " Z"
    return (f'<path d="{d}" fill="#ffffff" stroke="{color}" '
            f'stroke-width="2">{t}</path>')


def main():
    data = []
    for label, fname, color, shape in SERIES:
        data.append((label, color, shape, read_sweep(os.path.join(GPUS, fname))))

    out = []
    w = out.append
    w('<svg xmlns="http://www.w3.org/2000/svg" width="940" height="600" viewBox="0 0 940 600">')
    w('<style>')
    w('text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; fill: #24292f; }')
    w('.title { font-size: 18px; font-weight: 600; }')
    w('.subtitle { font-size: 12px; fill: #57606a; }')
    w('.axis { stroke: #8c959f; stroke-width: 1; }')
    w('.grid { stroke: #d8dee4; stroke-width: 1; stroke-dasharray: 3 4; }')
    w('.tick { font-size: 11px; fill: #57606a; }')
    w('.legend { font-size: 12px; }')
    w('</style>')
    w('<rect width="940" height="600" fill="#ffffff"/>')
    w('<text x="90" y="28" class="title">Vulkan devices across grid sizes</text>')
    w('<text x="90" y="48" class="subtitle">bench/bench.mx3, Heun solver · throughput in cells·evals/s (log scale)</text>')

    # Legend: 2 rows above the plot, flowed left to right.
    lx, ly = 90.0, 74.0
    for label, color, shape, _ in data:
        sw = 36.0 + 6.4 * len(label)  # swatch + text + gap
        if lx > 90.0 and lx + sw > 900.0:
            lx, ly = 90.0, ly + 22.0
        w(f'<line x1="{lx:.1f}" y1="{ly:.1f}" x2="{lx + 28:.1f}" y2="{ly:.1f}" stroke="{color}" stroke-width="2.5"/>')
        w(marker(shape, lx + 14.0, ly, color, label))
        w(f'<text x="{lx + 36:.1f}" y="{ly + 4:.1f}" class="legend">{label}</text>')
        lx += sw

    # Horizontal grid lines: 100K .. 1G (5 decades).
    for i, tick in enumerate(["100K", "1M", "10M", "100M", "1G"]):
        y = Y_BOT - i * Y_PER_DECADE
        w(f'<line x1="90" y1="{y:.1f}" x2="900" y2="{y:.1f}" class="grid"/>')
        w(f'<text x="80" y="{y + 4:.1f}" text-anchor="end" class="tick">{tick}</text>')
    w(f'<line x1="90" y1="{Y_TOP:.1f}" x2="90" y2="{Y_BOT:.1f}" class="axis"/>')
    w(f'<line x1="90" y1="{Y_BOT:.1f}" x2="900" y2="{Y_BOT:.1f}" class="axis"/>')
    w(f'<text x="24" y="{Y_BOT - 2 * Y_PER_DECADE:.1f}" transform="rotate(-90 24 {Y_BOT - 2 * Y_PER_DECADE:.1f})" text-anchor="middle" class="tick">throughput (cells·evals/s)</text>')

    # X ticks for 32^2 .. 8192^2.
    for idx in range(9):
        x = x_of(idx)
        w(f'<line x1="{x:.1f}" y1="530" x2="{x:.1f}" y2="535" class="axis"/>')
        w(f'<text x="{x:.1f}" y="556" text-anchor="middle" class="tick">{grid_label(idx)}</text>')
    w('<text x="495.0" y="582" text-anchor="middle" class="tick">FFT grid size (Nx × Ny × 1)</text>')

    # Curves and markers.
    for label, color, shape, rows in data:
        pts = " ".join(f"{x_of(idx):.1f},{y_of(perf):.1f}" for idx, _, perf in rows)
        w(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" '
          f'stroke-linejoin="round" stroke-linecap="round" points="{pts}"/>')
        for idx, _, perf in rows:
            title = f"{label}, {grid_label(idx)}: {perf:.3e}"
            w(marker(shape, x_of(idx), y_of(perf), color, title))

    w('</svg>')
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
