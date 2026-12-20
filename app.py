"""Streamlit aplikacija – CS420-P01 Adaptivni izbor reklamnog sadržaja.

Pokretanje:  streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.environment import MIN_ADS, SCENARIOS, parse_probabilities
from src.metrics import summary_table
from src.plots import plot_arm_counts, plot_choices_over_time, plot_explore_exploit, plot_metric
from src.simulation import BernoulliBanditEnv, run_experiment, run_single
from src.strategies import STRATEGY_NAMES, make_strategy

RESULTS = Path(__file__).parent / "results"
MAX_STEPS, MAX_RUNS = 20_000, 100

st.set_page_config(page_title="CS420-P01 Reklame", page_icon="🎯", layout="wide")


# ---------------------------------------------------------------- pomoćne funkcije
@st.cache_data(show_spinner=False)
def cached_experiment(probs: tuple, kind: str, steps: int, runs: int, seed: int,
                      epsilon: float, c: float):
    """Keširano: ista podešavanja se ne računaju ponovo."""
    params = {"epsilon": epsilon} if kind == "Epsilon-Greedy" else {"c": c} if kind == "UCB" else {}
    return run_experiment(list(probs), kind, steps, runs, seed, **params)


@st.cache_data(show_spinner=False)
def cached_single(probs: tuple, kind: str, steps: int, seed: int, epsilon: float, c: float):
    env = BernoulliBanditEnv(list(probs), steps, seed=seed)
    strategy = make_strategy(kind, env.n_arms, seed=seed + 100_000, epsilon=epsilon, c=c)
    return run_single(env, strategy)


def show(fig) -> None:
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def fmt_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["strategija", "kum. nagrada (sr.)", "kum. nagrada (std)", "kum. regret (sr.)",
            "kum. regret (std)", "% optimalnih (ukupno)", "% optimalnih (posl. 10%)",
            "% istraživanja", "CTR (sr.)"]
    return df[cols].round(3)


# ---------------------------------------------------------------- zaglavlje
st.title("🎯 Adaptivni izbor reklamnog sadržaja")
st.caption("CS420 – Primene veštačke inteligencije · Tema P01 · Mina Husović, 6149")
st.markdown(
    "Agent bira koju od više reklama da prikaže korisniku. **Verovatnoća klika nije "
    "unapred poznata** – agent je uči iz klikova (nagrada 1) i izostanaka klika (nagrada 0). "
    "Ovo je problem *višerukog bandita* (multi-armed bandit)."
)

# ---------------------------------------------------------------- bočni meni (ulazi)
with st.sidebar:
    st.header("1. Reklame")
    source = st.radio("Izvor verovatnoća", ["Unapred definisan scenario", "Ručni unos"])
    if source == "Unapred definisan scenario":
        scen = st.selectbox("Scenario", list(SCENARIOS))
        default_text = ", ".join(f"{p:g}" for p in SCENARIOS[scen])
        text = st.text_input("Verovatnoće klika", default_text, disabled=True)
    else:
        text = st.text_input("Verovatnoće klika (najmanje 5, odvojene zarezom)",
                             "0.05, 0.10, 0.15, 0.20, 0.25")

    st.header("2. Simulacija")
    steps = st.number_input("Broj koraka (prikaza)", 50, MAX_STEPS, 2000, step=500)
    runs = st.number_input("Broj nezavisnih ponavljanja", 1, MAX_RUNS, 30, step=5,
                           help="Tema zahteva najmanje 30 ponavljanja u eksperimentima.")
    seed = st.number_input("Slučajno seme", 0, 1_000_000, 42)

    st.header("3. Strategija")
    strategy = st.selectbox("Strategija za detaljan prikaz", STRATEGY_NAMES, index=3)
    epsilon = st.slider("ε (Epsilon-Greedy)", 0.0, 1.0, 0.10, 0.01)
    c = st.slider("c (UCB)", 0.0, 5.0, float(round(np.sqrt(2), 2)), 0.05)

# ---------------------------------------------------------------- validacija ulaza
try:
    probs = parse_probabilities(text)
except ValueError as err:
    st.error(f"Neispravan unos verovatnoća: {err}")
    st.info(f"Primer ispravnog unosa: 0.05, 0.10, 0.15, 0.20, 0.25 (najmanje {MIN_ADS} reklama, vrednosti od 0 do 1).")
    st.stop()

if runs < 30:
    st.sidebar.warning("Manje od 30 ponavljanja – rezultati su manje pouzdani.")
if np.isclose(probs.max(), 0):
    st.warning("Sve verovatnoće su 0: nijedna reklama ne donosi klik, pa nema šta da se nauči.")
if np.sum(np.isclose(probs, probs.max())) > 1:
    st.info("Više reklama deli najveću verovatnoću – sve se računaju kao optimalan izbor.")

probs_key = tuple(float(p) for p in probs)
ads = pd.DataFrame({"reklama": [f"R{i+1}" for i in range(len(probs))],
                    "stvarna verovatnoća klika": probs})

tab1, tab2, tab3, tab4 = st.tabs(["🎯 Jedna strategija", "⚖️ Poređenje strategija",
                                  "📊 Rezultati eksperimenata", "ℹ️ Kada koja strategija"])

# ---------------------------------------------------------------- TAB 1
with tab1:
    st.subheader(f"Strategija: {strategy}")
    with st.spinner("Simulacija u toku..."):
        single = cached_single(probs_key, strategy, int(steps), int(seed), epsilon, c)
        exp = cached_experiment(probs_key, strategy, int(steps), int(runs), int(seed), epsilon, c)

    best = probs.max()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Klikova (jedno pokretanje)", int(single.rewards.sum()),
              help=f"Najbolji mogući očekivani broj: {best * steps:.0f}")
    m2.metric("Ostvaren CTR", f"{single.rewards.mean():.3f}", f"najbolji p = {best:g}", delta_color="off")
    m3.metric("Kumulativni regret", f"{single.regret.sum():.1f}")
    m4.metric("Optimalnih izbora", f"{single.optimal.mean() * 100:.1f} %")

    col_a, col_b = st.columns(2)
    with col_a:
        show(plot_choices_over_time(single.arms, probs, "Izbor reklama kroz vreme (jedno pokretanje)",
                                    window=max(10, int(steps) // 50)))
    with col_b:
        cum = np.cumsum(single.rewards)
        fig, ax = plt.subplots(figsize=(7, 4), dpi=110)
        x = np.arange(1, len(cum) + 1)
        ax.plot(x, cum, color="#00b894", linewidth=2, label="ostvareni klikovi")
        ax.plot(x, best * x, color="#8a8a8a", linewidth=1.5, linestyle="--", label="očekivano uz najbolju reklamu")
        ax.set_title("Kumulativna nagrada (jedno pokretanje)", loc="left", fontsize=11)
        ax.set_xlabel("Korak"); ax.set_ylabel("Broj klikova")
        ax.grid(True, color="#e6e6e6"); ax.legend(frameon=False, fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        show(fig)

    st.markdown("**Šta je agent naučio** (jedno pokretanje)")
    learned = ads.copy()
    learned["procena agenta"] = single.estimates.round(3)
    learned["broj prikaza"] = single.counts
    learned["udeo prikaza %"] = (single.counts / single.counts.sum() * 100).round(1)
    st.dataframe(learned, hide_index=True, width="stretch")

    st.markdown(f"**Prosek preko {int(runs)} ponavljanja** (linija = sr. vrednost, pojas = ±1 std)")
    col_c, col_d = st.columns(2)
    with col_c:
        show(plot_metric([exp], "cum_regret", "Kumulativni regret"))
    with col_d:
        show(plot_arm_counts([exp], "Prosečan broj prikaza po reklami"))

# ---------------------------------------------------------------- TAB 2
with tab2:
    chosen = st.multiselect("Strategije za poređenje", STRATEGY_NAMES, default=STRATEGY_NAMES)
    if not chosen:
        st.warning("Izaberite bar jednu strategiju.")
    else:
        work = int(steps) * int(runs) * len(chosen)
        if work > 1_500_000:
            st.info("Velik broj koraka × ponavljanja – izračunavanje može trajati desetak sekundi ili više.")
        with st.spinner("Pokrećem sve strategije u istim uslovima..."):
            results = [cached_experiment(probs_key, k, int(steps), int(runs), int(seed), epsilon, c)
                       for k in chosen]
        st.caption(f"Sve strategije vide iste tabele klikova (seme okruženja {seed}…{seed + runs - 1}).")
        table = fmt_table(summary_table(results))
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Preuzmi tabelu (CSV)", table.to_csv(index=False).encode("utf-8"),
                           "poredjenje_strategija.csv", "text/csv")

        col1, col2 = st.columns(2)
        with col1:
            show(plot_metric(results, "cum_regret", "Kumulativni regret"))
            show(plot_metric(results, "optimal", "Udeo optimalnih izbora",
                             window=max(10, int(steps) // 50)))
        with col2:
            show(plot_metric(results, "cum_rewards", "Kumulativna nagrada"))
            show(plot_explore_exploit(results, "Istraživanje vs. eksploatacija",
                                      window=max(10, int(steps) // 25)))
        show(plot_arm_counts(results, "Prosečan broj prikaza po reklami"))

# ---------------------------------------------------------------- TAB 3
with tab3:
    files = {
        "E1 – poređenje strategija": "e1_poredjenje_strategija.csv",
        "E2 – uticaj ε (Epsilon-Greedy)": "e2_uticaj_epsilon.csv",
        "E3 – uticaj c (UCB)": "e3_uticaj_ucb_c.csv",
        "E4 – neuspešni i granični slučajevi": "e4_granicni_slucajevi.csv",
    }
    if not (RESULTS / files["E1 – poređenje strategija"]).exists():
        st.warning("Rezultati još nisu generisani. Pokrenite: `python -m experiments.run_experiments`")
    else:
        choice = st.selectbox("Eksperiment", list(files))
        st.dataframe(pd.read_csv(RESULTS / files[choice]), hide_index=True, width="stretch")
        prefix = files[choice][:2]
        figs = sorted((RESULTS / "figures").glob(f"{prefix}_*.png"))
        if figs:
            fig_name = st.selectbox("Grafikon", [f.stem for f in figs])
            st.image(str(RESULTS / "figures" / f"{fig_name}.png"))
        info = RESULTS / "run_info.json"
        if info.exists():
            with st.expander("Parametri, seme i verzije biblioteka"):
                st.json(info.read_text(encoding="utf-8"))

# ---------------------------------------------------------------- TAB 4
with tab4:
    st.markdown("""
### Istraživanje i eksploatacija
- **Istraživanje** – prikazati reklamu o kojoj znamo malo, da bismo naučili njen CTR.
- **Eksploatacija** – prikazati reklamu koja je *do sada* najbolja, da bismo dobili klik.

Previše istraživanja troši prikaze na loše reklame; premalo istraživanja može trajno
zaglaviti agenta na pogrešnoj reklami (vidi eksperiment E4a, ε = 0).

| Strategija | Kako istražuje | Kada je pogodna |
|---|---|---|
| **Slučajni izbor** | uvek (100 %) | samo kao referenca; ne uči ništa |
| **Epsilon-Greedy** | fiksni udeo ε, nasumično | jednostavna, laka za objašnjenje; dobra kad su razlike velike; ε treba podesiti, a istraživanje nikad ne prestaje |
| **UCB** | deterministički, bonus za retko prikazivane reklame | kada želimo ponovljivo ponašanje bez slučajnosti i garanciju regreta; osetljiv na parametar c |
| **Thompson Sampling** | verovatnosno, iz Beta raspodela | najmanji regret u E1 sa početnim parametrima; ne zahteva podešavanje parametra; prirodno smanjuje istraživanje (podešeni UCB/ε-Greedy ga u E2/E3 mogu nadmašiti) |

**Metrike:** kumulativna nagrada (broj klikova), kumulativni regret = Σ(p* − p izabrane reklame),
udeo optimalnih izbora, i za svaku – srednja vrednost i standardna devijacija preko ponavljanja.
""")
