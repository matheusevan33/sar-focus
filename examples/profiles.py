"""Generate profiles.svg from synthetic data. Run with python -m examples.profiles."""

from pathlib import Path

import numpy as np

from .point import focus_point


def panel(axis, power, title, left, color):
    # Fixed limits make changes in the profiles easy to compare.
    scale_x = lambda x: 195 + 185 * x / axis[-1]
    scale_y = lambda db: 65 - 4.5 * np.clip(db, -40, 0)
    coords = " ".join(f"{scale_x(t):.1f},{scale_y(p):.1f}" for t, p in zip(axis, power))
    lines = [f'<g transform="translate({left},0)">',
             f'<text x="195" y="43" font-size="16" font-weight="bold">{title}</text>']
    for db in (0, -10, -20, -30, -40):
        y = scale_y(db)
        lines.extend([f'<path stroke="#d8e3e8" d="M10 {y}h370"/>',
                      f'<text x="-10" y="{y+4}">{db}</text>'])
    for tick in np.linspace(-axis[-1], axis[-1], 5):
        x = scale_x(tick)
        lines.extend([f'<path stroke="#e6edf1" d="M{x} 65v180"/>',
                      f'<text x="{x}" y="265">{tick:g}</text>'])
    lines.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>')
    lines.append('<text x="195" y="290">Offset (m)</text></g>')
    return "\n".join(lines)


if __name__ == "__main__":
    x, y, db, _ = focus_point()
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 332" width="920" height="332">',
        '<title>Normalized synthetic point response in decibels</title>',
        '<rect width="920" height="332" rx="12" fill="#fbfdff"/>',
        '<g font-family="Arial,sans-serif" font-size="13" fill="#21394d" text-anchor="middle">',
        panel(x, db[len(y)//2], "Azimuth", 50, "#12617c"),
        panel(y, db[:, len(x)//2], "Ground range", 505, "#08745f"),
        '<text x="460" y="316" fill="#496273">Simulated point • Relative power in dB • Display floor at −40 dB</text>',
        '</g></svg>',
    ]
    Path(__file__).with_name("profiles.svg").write_text("\n".join(svg)+"\n", encoding="utf8")
