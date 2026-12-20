"""Crta dijagram arhitekture sistema -> docs/arhitektura.png

Pokretanje: python docs/make_architecture.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

W, H = 2.9, 1.3
BOXES = {
    # ključ: (x, y, naslov, opis, boja)
    "ui": (1.2, 6.0, "Streamlit (app.py)", "unos verovatnoća, koraka,\nstrategije, ε, c, semena", "#dbeafe"),
    "exp": (5.8, 6.0, "Eksperimenti", "experiments/run_experiments.py\n3 scenarija × 30 ponavljanja", "#dbeafe"),
    "env": (-0.3, 3.4, "Okruženje", "src/environment.py\nK ≥ 5 reklama, Bernuli 0/1", "#d5f5ec"),
    "sim": (3.55, 3.4, "Simulacija", "src/simulation.py\nisto seme za sve strategije", "#fde7d9"),
    "str": (7.4, 3.4, "Strategije", "src/strategies.py\nSlučajni · ε-Greedy · UCB · TS", "#d5f5ec"),
    "met": (1.2, 0.8, "Metrike", "src/metrics.py\nnagrada, regret, % optimalnih", "#f3e8ff"),
    "plt": (5.8, 0.8, "Grafikoni", "src/plots.py\naplikacija i results/figures", "#f3e8ff"),
}


def pt(k, side):
    x, y = BOXES[k][:2]
    return {"top": (x + W / 2, y + H), "bottom": (x + W / 2, y),
            "left": (x, y + H / 2), "right": (x + W, y + H / 2)}[side]


ARROWS = [  # (od, strana, do, strana, oznaka, pomeraj oznake)
    (pt("ui", "bottom"), pt("sim", "top"), "parametri", (-1.25, 0.0)),
    (pt("exp", "bottom"), pt("sim", "top"), "parametri", (0.25, 0.0)),
    (pt("sim", "left"), pt("env", "right"), "reklama\n↔ klik", (-0.35, -0.45)),
    (pt("sim", "right"), pt("str", "left"), "izbor\n↔ učenje", (-0.35, -0.45)),
    (pt("sim", "bottom"), pt("met", "top"), "rezultati", (-1.2, 0.0)),
    (pt("sim", "bottom"), pt("plt", "top"), "rezultati", (0.25, 0.0)),
]

fig, ax = plt.subplots(figsize=(10, 7.6), dpi=130)
for k, (x, y, title, desc, col) in BOXES.items():
    w, h = W, H
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.15",
                                facecolor=col, edgecolor="#555555", linewidth=1.2))
    ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="center", fontsize=10.5, weight="bold", color="#222")
    ax.text(x + w / 2, y + 0.45, desc, ha="center", va="center", fontsize=9, color="#333")
for p1, p2, label, (dx, dy) in ARROWS:
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="<|-|>" if "klik" in label or "učenje" in label else "-|>",
                                 mutation_scale=14, color="#555", linewidth=1.3))
    ax.text((p1[0] + p2[0]) / 2 + dx, (p1[1] + p2[1]) / 2 + dy, label, fontsize=8, color="#444",
            ha="left", va="center")
ax.text(5, 7.9, "CS420-P01 – Arhitektura sistema za adaptivni izbor reklama",
        ha="center", fontsize=13, weight="bold", color="#222")
ax.set_xlim(-0.5, 10.5)
ax.set_ylim(0.5, 8.3)
ax.axis("off")
out = Path(__file__).parent / "arhitektura.png"
fig.savefig(out, bbox_inches="tight")
print("Sačuvano:", out)
