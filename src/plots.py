"""Grafikoni (Matplotlib) – koriste ih i eksperimenti i Streamlit aplikacija.

Boje su fiksno dodeljene strategijama (ista strategija = ista boja na svim
grafikonima), a referentna slučajna strategija je siva.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # crtanje bez prozora (radi i u Streamlit-u i u terminalu)
import matplotlib.pyplot as plt
import numpy as np

from .simulation import ExperimentResult

# Validirana kategorička paleta (bezbedna za daltonizam po susednim parovima).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BASELINE_GRAY = "#8a8a8a"
STRATEGY_COLORS = {
    "Slučajni izbor": BASELINE_GRAY,
    "Epsilon-Greedy": PALETTE[0],
    "UCB": PALETTE[1],
    "Thompson Sampling": PALETTE[2],
}
TEXT = "#333333"


def color_for(name: str) -> str:
    for key, col in STRATEGY_COLORS.items():
        if name.startswith(key):
            return col
    return PALETTE[6]


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=11, color=TEXT, loc="left")
    ax.set_xlabel(xlabel, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors="#555555")


def _band(ax, x, data: np.ndarray, color: str, label: str) -> None:
    """Linija srednje vrednosti + osenčen pojas ±1 standardna devijacija."""
    mean = data.mean(axis=0)
    std = data.std(axis=0, ddof=1) if data.shape[0] > 1 else np.zeros_like(mean)
    ax.plot(x, mean, color=color, linewidth=2, label=label)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)


def plot_metric(results: list[ExperimentResult], metric: str, title: str = "",
                window: int = 100) -> plt.Figure:
    """metric: 'cum_regret', 'cum_rewards' ili 'optimal' (udeo optimalnih, klizni prosek)."""
    fig, ax = plt.subplots(figsize=(7, 4), dpi=110)
    for res in results:
        if metric == "optimal":
            data = _rolling(res.optimal.astype(float), window) * 100
            ylabel = f"% optimalnih izbora (klizni prozor {window})"
        elif metric == "cum_rewards":
            data, ylabel = res.cum_rewards.astype(float), "Kumulativna nagrada (broj klikova)"
        else:
            data, ylabel = res.cum_regret, "Kumulativni regret"
        x = np.arange(1, data.shape[1] + 1)
        _band(ax, x, data, color_for(res.name), res.name)
    _style(ax, title, "Korak (broj prikaza)", ylabel)
    if metric == "optimal":
        ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    return fig


def _rolling(data: np.ndarray, window: int) -> np.ndarray:
    """Klizni prosek po redovima (za prvih `window` koraka prosek do tog trenutka)."""
    c = np.cumsum(data, axis=1)
    out = np.empty_like(data, dtype=float)
    w = min(window, data.shape[1])
    out[:, :w] = c[:, :w] / np.arange(1, w + 1)
    if data.shape[1] > w:
        out[:, w:] = (c[:, w:] - c[:, :-w]) / w
    return out


def plot_arm_counts(results: list[ExperimentResult], title: str = "") -> plt.Figure:
    """Prosečan broj prikaza svake reklame po strategiji (grupisani stubići)."""
    fig, ax = plt.subplots(figsize=(7, 4), dpi=110)
    K = results[0].counts.shape[1]
    n = len(results)
    width = 0.8 / n
    x = np.arange(K)
    for j, res in enumerate(results):
        ax.bar(x + (j - (n - 1) / 2) * width, res.counts.mean(axis=0), width * 0.92,
               color=color_for(res.name), label=res.name)
    labels = [f"R{i+1}\np={p:g}" for i, p in enumerate(results[0].probs)]
    ax.set_xticks(x, labels, fontsize=8)
    _style(ax, title, "Reklama (stvarna verovatnoća klika)", "Prosečan broj prikaza")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def plot_choices_over_time(arms: np.ndarray, probs: np.ndarray, title: str = "",
                           window: int = 100) -> plt.Figure:
    """Za JEDNO pokretanje: udeo prikaza svake reklame kroz vreme (naslagane površine)."""
    K, T = len(probs), len(arms)
    onehot = np.zeros((K, T))
    onehot[arms, np.arange(T)] = 1
    shares = _rolling(onehot, window) * 100
    fig, ax = plt.subplots(figsize=(7, 4), dpi=110)
    x = np.arange(1, T + 1)
    colors = [PALETTE[i % len(PALETTE)] for i in range(K)]
    labels = [f"R{i+1} (p={p:g})" for i, p in enumerate(probs)]
    ax.stackplot(x, shares, colors=colors, labels=labels, edgecolor="white", linewidth=0.3)
    ax.set_ylim(0, 100)
    ax.set_xlim(1, T)
    _style(ax, title, "Korak", f"Udeo prikaza (%), klizni prozor {window}")
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    return fig


def plot_explore_exploit(results: list[ExperimentResult], title: str = "",
                         window: int = 200) -> plt.Figure:
    """Udeo koraka u kojima strategija istražuje (ne bira trenutno najbolju procenu)."""
    fig, ax = plt.subplots(figsize=(7, 4), dpi=110)
    for res in results:
        data = _rolling(res.explore.astype(float), window) * 100
        x = np.arange(1, data.shape[1] + 1)
        _band(ax, x, data, color_for(res.name), res.name)
    _style(ax, title, "Korak", f"% istraživanja (klizni prozor {window})")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    return fig


def plot_param_sweep(values, means, stds, xlabel: str, ylabel: str, title: str = "",
                     color: str = PALETTE[0]) -> plt.Figure:
    """Uticaj parametra (npr. epsilon) na krajnju meru: tačke + linija + greška (±std)."""
    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=110)
    ax.errorbar(values, means, yerr=stds, color=color, linewidth=2, marker="o",
                markersize=7, capsize=4)
    _style(ax, title, xlabel, ylabel)
    fig.tight_layout()
    return fig
