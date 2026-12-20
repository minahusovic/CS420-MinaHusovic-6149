"""Metrike i zbirne tabele (srednja vrednost i varijabilnost preko ponavljanja)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .simulation import ExperimentResult


def mean_std(x: np.ndarray) -> tuple[float, float]:
    """Srednja vrednost i standardna devijacija uzorka (ddof=1)."""
    x = np.asarray(x, dtype=float)
    std = float(x.std(ddof=1)) if x.size > 1 else 0.0
    return float(x.mean()), std


def ci95(x: np.ndarray) -> float:
    """Polu-širina 95 % intervala poverenja za srednju vrednost (normalna aproksimacija)."""
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        return 0.0
    return float(1.96 * x.std(ddof=1) / np.sqrt(x.size))


def summarize(res: ExperimentResult, last_fraction: float = 0.1) -> dict:
    """Zbirne mere za jednu strategiju na jednom scenariju."""
    T = res.rewards.shape[1]
    tail = max(1, int(T * last_fraction))
    final_reward = res.cum_rewards[:, -1]
    final_regret = res.cum_regret[:, -1]
    opt_all = res.optimal.mean(axis=1) * 100
    opt_tail = res.optimal[:, -tail:].mean(axis=1) * 100
    explore = res.explore.mean(axis=1) * 100

    r_m, r_s = mean_std(final_reward)
    g_m, g_s = mean_std(final_regret)
    o_m, o_s = mean_std(opt_all)
    ot_m, ot_s = mean_std(opt_tail)
    e_m, e_s = mean_std(explore)
    return {
        "strategija": res.name,
        "kum. nagrada (sr.)": r_m,
        "kum. nagrada (std)": r_s,
        "kum. regret (sr.)": g_m,
        "kum. regret (std)": g_s,
        "kum. regret (95% CI ±)": ci95(final_regret),
        "% optimalnih (ukupno)": o_m,
        "% optimalnih (ukupno, std)": o_s,
        f"% optimalnih (posl. {int(last_fraction*100)}%)": ot_m,
        f"% optimalnih (posl. {int(last_fraction*100)}%, std)": ot_s,
        "% istraživanja": e_m,
        "% istraživanja (std)": e_s,
        "CTR (sr.)": r_m / T,
        "najbolji mogući CTR": float(res.probs.max()),
    }


def summary_table(results: list[ExperimentResult]) -> pd.DataFrame:
    return pd.DataFrame([summarize(r) for r in results])
