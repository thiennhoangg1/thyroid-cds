"""Latency chart for the deployment slide, from results/loadtest.json.

For each percentile (p50/p95/p99) it draws the range across runs (line) and the middle run (dot), for the
Docker container and for native uvicorn (async endpoints). Synthetic payloads only.

Run: python scripts/plot_loadtest.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RES = Path("data/processed/results")


def main():
    d = json.loads((RES / "loadtest.json").read_text())
    groups = {"Docker": [v for k, v in d.items() if k.startswith("load_docker_")],
              "Native": [v for k, v in d.items() if k.startswith("load_async_")]}
    colors = {"Docker": "#2a78d6", "Native": "#8a8994"}
    pcts = ["p50_ms", "p95_ms", "p99_ms"]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for i, p in enumerate(pcts):
        for j, (name, runs) in enumerate(groups.items()):
            vals = np.array([r[p] for r in runs])
            y = -(i * 3 + j)
            ax.plot([vals.min(), vals.max()], [y, y], color=colors[name], lw=3, alpha=0.5, solid_capstyle="round")
            ax.plot(np.median(vals), y, "o", color=colors[name], ms=8)
            ax.text(vals.max() + 8, y, f"{vals.min():.0f}–{vals.max():.0f} ms", va="center", fontsize=9.5,
                    color="#333")
    ax.set_yticks([-(i * 3 + j) for i in range(3) for j in range(2)],
                  [f"{p[:3]} · {n}" for p in pcts for n in groups], fontsize=10)
    ax.set_xlabel(f"Latency per request (ms), {len(groups['Docker'])} Docker and "
                  f"{len(groups['Native'])} native runs, 20 concurrent clients", fontsize=9.5)
    ax.set_xlim(0, 340)
    ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.grid(alpha=0.25, linewidth=0.6, axis="x")
    fig.tight_layout(); fig.savefig(RES / "figures" / "api_latency.png", dpi=200); plt.close(fig)
    print("Wrote", RES / "figures" / "api_latency.png")


if __name__ == "__main__":
    main()
