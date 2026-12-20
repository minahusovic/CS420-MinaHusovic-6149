"""Svi eksperimenti projekta CS420-P01.

Pokretanje (iz korenskog direktorijuma projekta, sa aktiviranim .venv):
    python -m experiments.run_experiments           # puna verzija (~2–4 min)
    python -m experiments.run_experiments --quick   # brza provera (~30 s)

Rezultati: results/*.csv, results/figures/*.png, results/run_info.json
Brza provera (--quick) piše u results/quick/ i NE prepisuje originalne rezultate.
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from src.environment import EDGE_SCENARIO, SCENARIOS
from src.metrics import mean_std, summarize, summary_table
from src.plots import PALETTE, plot_arm_counts, plot_explore_exploit, plot_metric, plot_param_sweep
from src.simulation import run_experiment

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"          # originalni (puni) rezultati
FIGS = RESULTS / "figures"
QUICK_DIR = RESULTS / "quick"       # izlaz za --quick, odvojen od originalnih rezultata

# ---- Parametri eksperimenata (sve na jednom mestu) -------------------------
BASE_SEED = 42
EPSILON_DEFAULT = 0.1
UCB_C_DEFAULT = float(np.sqrt(2))
EPSILONS = [0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
UCB_CS = [0.1, 0.5, float(np.sqrt(2)), 3.0]
MAIN_STRATEGIES = [
    ("Slučajni izbor", {}),
    ("Epsilon-Greedy", {"epsilon": EPSILON_DEFAULT}),
    ("UCB", {"c": UCB_C_DEFAULT}),
    ("Thompson Sampling", {}),
]


def slug(text: str) -> str:
    """'lak (velika razlika)' -> 'lak' (kratko ime za fajlove)."""
    first = text.split(" (")[0]
    first = first.translate(str.maketrans("čćžšđ", "cczsd"))
    return re.sub(r"[^a-z0-9]+", "_", first.lower()).strip("_")


def save(fig, name: str) -> None:
    fig.savefig(FIGS / f"{name}.png", bbox_inches="tight")
    matplotlib.pyplot.close(fig)


def exp1_comparison(T: int, R: int) -> pd.DataFrame:
    """E1: poređenje 4 strategije na 3 raspodele, isti uslovi, R ponavljanja."""
    rows = []
    for scen, probs in SCENARIOS.items():
        results = [run_experiment(probs, k, T, R, BASE_SEED, **p) for k, p in MAIN_STRATEGIES]
        df = summary_table(results)
        df.insert(0, "scenario", scen)
        rows.append(df)
        s = slug(scen)
        save(plot_metric(results, "cum_regret", f"Kumulativni regret – {scen}"), f"e1_{s}_regret")
        save(plot_metric(results, "cum_rewards", f"Kumulativna nagrada – {scen}"), f"e1_{s}_nagrada")
        save(plot_metric(results, "optimal", f"Udeo optimalnih izbora – {scen}"), f"e1_{s}_optimalni")
        save(plot_arm_counts(results, f"Izbor reklama – {scen}"), f"e1_{s}_izbor_reklama")
        save(plot_explore_exploit(results, f"Istraživanje vs. eksploatacija – {scen}"), f"e1_{s}_istrazivanje")
        print(f"  E1 gotovo: {scen}")
    return pd.concat(rows, ignore_index=True)


def exp_sweep(T: int, R: int, kind: str, param: str, values: list[float], tag: str) -> pd.DataFrame:
    """E2/E3: uticaj parametra (epsilon za Epsilon-Greedy, c za UCB)."""
    rows = []
    for scen, probs in SCENARIOS.items():
        regrets, stds = [], []
        for v in values:
            res = run_experiment(probs, kind, T, R, BASE_SEED, **{param: v})
            row = summarize(res)
            row.update({"scenario": scen, param: v})
            rows.append(row)
            regrets.append(row["kum. regret (sr.)"])
            stds.append(row["kum. regret (std)"])
        save(plot_param_sweep(values, regrets, stds, param, "Kumulativni regret (kraj)",
                              f"{kind}: uticaj parametra {param} – {scen}",
                              color=PALETTE[0] if kind == "Epsilon-Greedy" else PALETTE[1]),
             f"{tag}_{slug(scen)}")
        print(f"  {tag} gotovo: {scen}")
    df = pd.DataFrame(rows)
    cols = ["scenario", param] + [c for c in df.columns if c not in ("scenario", param)]
    return df[cols]


def exp4_edge_cases(T: int, R: int) -> pd.DataFrame:
    """E4: neuspešni i granični slučajevi."""
    rows = []

    # (a) Čisto pohlepna strategija (ε=0) se "zaglavi" na lošoj reklami.
    probs = SCENARIOS["lak (velika razlika)"]
    res = run_experiment(probs, "Epsilon-Greedy", T, R, BASE_SEED, epsilon=0.0)
    stuck = (res.counts.argmax(axis=1) != int(np.argmax(probs))).mean() * 100
    rows.append({"slučaj": "a) Greedy ε=0, lak scenario",
                 "opis": "% ponavljanja u kojima je najčešće prikazivana reklama NIJE najbolja",
                 "vrednost": stuck, **summarize(res)})

    # (b) Dve najbolje reklame gotovo iste (0.495 vs 0.50).
    scen, probs = next(iter(EDGE_SCENARIO.items()))
    results = [run_experiment(probs, k, T, R, BASE_SEED, **p) for k, p in MAIN_STRATEGIES]
    for r in results:
        s = summarize(r)
        rows.append({"slučaj": f"b) {scen}", "opis": "% optimalnih izbora ostaje oko 50 % (ne razlikuje R4 i R5)",
                     "vrednost": s["% optimalnih (posl. 10%)"], **s})
    save(plot_metric(results, "optimal", f"Granični slučaj – {scen}"), "e4_granicni_optimalni")
    save(plot_metric(results, "cum_regret", f"Granični slučaj – {scen}"), "e4_granicni_regret")

    # (c) Kratak horizont (200 koraka) i nizak CTR: premalo podataka za učenje.
    probs = SCENARIOS["realističan CTR (niske verovatnoće)"]
    short = [run_experiment(probs, k, 200, R, BASE_SEED, **p) for k, p in MAIN_STRATEGIES]
    for r in short:
        s = summarize(r)
        rows.append({"slučaj": "c) realističan CTR, samo 200 koraka",
                     "opis": "% optimalnih izbora u celom periodu", "vrednost": s["% optimalnih (ukupno)"], **s})
    save(plot_metric(short, "cum_regret", "Kratak horizont (200 koraka) – realističan CTR"), "e4_kratak_horizont_regret")
    print("  E4 gotovo")
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="CS420-P01 eksperimenti")
    parser.add_argument("--steps", type=int, default=5000, help="broj koraka T (podrazumevano 5000)")
    parser.add_argument("--runs", type=int, default=30, help="broj nezavisnih ponavljanja (najmanje 30)")
    parser.add_argument("--quick", action="store_true", help="brza provera: T=1000, 30 ponavljanja; piše u results/quick/")
    args = parser.parse_args()
    T, R = (1000, 30) if args.quick else (args.steps, args.runs)
    if R < 30:
        print("UPOZORENJE: tema zahteva najmanje 30 ponavljanja.")

    global RESULTS, FIGS
    if args.quick:
        RESULTS = QUICK_DIR          # originalni rezultati u results/ ostaju netaknuti
        FIGS = RESULTS / "figures"
    FIGS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"Pokrećem eksperimente: T={T}, ponavljanja={R}, seme={BASE_SEED}")

    exp1_comparison(T, R).round(3).to_csv(RESULTS / "e1_poredjenje_strategija.csv", index=False)
    exp_sweep(T, R, "Epsilon-Greedy", "epsilon", EPSILONS, "e2_epsilon").round(3).to_csv(
        RESULTS / "e2_uticaj_epsilon.csv", index=False)
    exp_sweep(T, R, "UCB", "c", UCB_CS, "e3_ucb_c").round(3).to_csv(
        RESULTS / "e3_uticaj_ucb_c.csv", index=False)
    exp4_edge_cases(T, R).round(3).to_csv(RESULTS / "e4_granicni_slucajevi.csv", index=False)

    import streamlit  # samo zbog evidencije verzije
    info = {
        "koraka_T": T, "ponavljanja": R, "osnovno_seme": BASE_SEED,
        "seme_okruzenja": f"{BASE_SEED} + r (r = 0..{R-1}), isto za sve strategije",
        "seme_strategije": f"{BASE_SEED} + 100000 + r",
        "epsilon_podrazumevano": EPSILON_DEFAULT, "ucb_c_podrazumevano": UCB_C_DEFAULT,
        "epsilon_vrednosti": EPSILONS, "ucb_c_vrednosti": UCB_CS,
        "scenariji": {**SCENARIOS, **EDGE_SCENARIO},
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__, "streamlit": streamlit.__version__,
        "trajanje_s": round(time.time() - t0, 1),
    }
    (RESULTS / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Gotovo za {info['trajanje_s']} s. Rezultati su u {RESULTS}")


if __name__ == "__main__":
    main()
