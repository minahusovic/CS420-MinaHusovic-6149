# Vodič kroz projekat i kod (CS420-P01)

Ovaj vodič prati redosled kojim projekat treba da se razvija, testira i postavlja na GitHub.
Za svaki deo koda objašnjeno je **šta radi i zašto**, kako bi na odbrani mogla da ga objasniš
i izmeniš (nastavnik može tražiti promenu parametra ili novi scenario).

---

## Korak 0 – Priprema okruženja (macOS)

```bash
python3 --version            # mora biti 3.12 ili novije
cd CS420-MinaHusovic-6149
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`.venv/` je u `.gitignore`, pa se okruženje ne postavlja na GitHub (zahtev 4 i 5).

## Korak 1 – Okruženje: `src/environment.py`

**Ideja:** svaka reklama i ima stvarnu verovatnoću klika `pᵢ` koju agent ne zna.

- `SCENARIOS` – tri obavezne raspodele (lak, težak, realističan CTR) i `EDGE_SCENARIO` za granični slučaj.
- `validate_probabilities()` – proverava ≥ 5 reklama, brojeve, interval [0, 1]. Baca `ValueError` sa
  porukom na srpskom; aplikacija tu poruku prikazuje korisniku (obrada neispravnih ulaza).
- `parse_probabilities()` – pretvara tekst `"0.1, 0.2; 0.3"` iz aplikacije u niz brojeva.
- `BernoulliBanditEnv` – u konstruktoru generiše **tabelu klikova** `rewards_table` oblika (T, K):
  `rng.random((T, K)) < probs` daje True sa verovatnoćom pᵢ, tj. Bernulijevu nagradu.
  `pull(t, arm)` samo pročita ishod iz tabele.

**Zašto unapred generisana tabela?** Ako Epsilon-Greedy i UCB u koraku 100 izaberu istu reklamu,
dobijaju **isti** ishod. Tako poređenje nije pod uticajem sreće („isti uslovi“ iz zahteva teme).

## Korak 2 – Strategije: `src/strategies.py`

Sve strategije nasleđuju klasu `Strategy` i imaju dve metode:
`select_arm()` (koju reklamu prikazati) i `update(arm, reward)` (učenje iz ishoda).

`Strategy` čuva `counts` (broj prikaza) i `successes` (broj klikova); `estimates` = klikovi / prikazi.
`_argmax_random_tie` bira nasumično među izjednačenim najboljim – inače bi na početku (sve procene 0)
uvek bila izabrana prva reklama.

| Klasa | Ključni red koda | Objašnjenje |
|---|---|---|
| `RandomStrategy` | `rng.integers(n_arms)` | referenca; ne uči ništa |
| `EpsilonGreedy` | `if rng.random() < epsilon: nasumično else: argmax(estimates)` | ε = udeo istraživanja; ε = 0 je pohlepna strategija |
| `UCB1` | `estimates + c * sqrt(log(t) / counts)` | bonus je veliki za retko prikazane reklame; prvo se svaka prikaže jednom |
| `ThompsonSampling` | `rng.beta(1 + klikovi, 1 + promašaji)` | uzorak iz uverenja o CTR-u; neizvesne reklame ponekad daju visok uzorak pa se istražuju |

`make_strategy()` je „fabrika“ – jedno mesto koje od imena pravi objekat (koriste ga i aplikacija i eksperimenti).

**Pitanja na odbrani:**
- *Zašto Beta raspodela?* Beta je konjugovana Bernulijevoj: posle klika α += 1, posle promašaja β += 1.
- *Šta je c u UCB?* Širina „optimizma“. Veće c → više istraživanja. Mora odgovarati skali nagrada (E3).
- *Zašto UCB prvo prikaže svaku reklamu?* Za nᵢ = 0 bonus deli nulom (beskonačan).

## Korak 3 – Simulacija: `src/simulation.py`

- `run_single(env, strategy)` – petlja od T koraka: pre izbora zapamti trenutno najbolje procene,
  izaberi reklamu, pročitaj klik, ažuriraj strategiju, zabeleži:
  - `regret = p* − p_izabrane` (koliko je u proseku izgubljeno u tom koraku),
  - `optimal` = da li je izabrana najbolja reklama,
  - `explore` = izabrana reklama **nije** trenutno najbolja procena → istraživanje.
    Ovo je zajednička definicija za sve strategije, pa se odnos istraživanja i eksploatacije može porediti.
- `run_experiment(probs, kind, T, n_runs, base_seed)` – ponavlja `run_single` n_runs puta.
  Seme okruženja `base_seed + r` **ne zavisi od strategije** → iste tabele klikova za sve strategije.

## Korak 4 – Metrike i grafikoni: `src/metrics.py`, `src/plots.py`

- `summarize()` – za svaku strategiju: kumulativna nagrada, kumulativni regret (+ 95 % CI),
  % optimalnih (ukupno i u poslednjih 10 %), % istraživanja – sve kao **srednja vrednost i std** preko ponavljanja.
- `plots.py` – linija = srednja vrednost, osenčen pojas = ±1 std. Svaka strategija uvek ima istu boju,
  slučajni izbor je siv (referenca). `_rolling` računa klizni prosek (udeo optimalnih kroz vreme).

## Korak 5 – Testovi: `tests/test_bandit.py`

```bash
python -m pytest -q     # očekivano: 14 passed
```

Šta se proverava: validacija ulaza; da je prosečan klik ≈ pᵢ (Bernuli); isto seme = isti uslovi;
UCB prvo prikaže sve reklame; ε = 0 uvek bira najbolju procenu, ε = 1 bira sve; sve tri strategije
nađu najbolju reklamu na lakom problemu (> 80 %); Thompson ima bar 3× manji regret od slučajnog;
regret nikad nije negativan; eksperiment je ponovljiv.

## Korak 6 – Eksperimenti: `experiments/run_experiments.py`

```bash
python -m experiments.run_experiments           # T = 5000, 30 ponavljanja, ~2 min
python -m experiments.run_experiments --quick   # T = 1000, brza provera
python -m experiments.run_experiments --steps 10000 --runs 50   # sopstvena podešavanja
```

E1 poređenje (4 strategije × 3 raspodele), E2 ε ∈ {0 … 0.5}, E3 c ∈ {0.1, 0.5, √2, 3},
E4 neuspešni slučajevi. Svi parametri su na vrhu fajla (`EPSILONS`, `UCB_CS`, `BASE_SEED`).

**Kako dodati novi scenario** (čest zahtev na odbrani): dodaj red u `SCENARIOS` u
`src/environment.py`, npr. `"moj": [0.3, 0.3, 0.3, 0.3, 0.35]`, i ponovo pokreni eksperimente –
pojaviće se i u aplikaciji.

## Korak 7 – Aplikacija: `app.py`

```bash
streamlit run app.py
```

1. Bočni meni prikuplja ulaze (scenario ili ručni unos, T, broj ponavljanja, seme, strategija, ε, c).
2. `parse_probabilities` u `try/except` → kod greške `st.error` + primer ispravnog unosa i `st.stop()`.
3. `@st.cache_data` pamti rezultate za ista podešavanja, pa se aplikacija ne preračunava pri svakom kliku.
4. Kartice: *Jedna strategija*, *Poređenje strategija*, *Rezultati eksperimenata*, *Kada koja strategija*.

**Predlog demonstracije (4 min):** (1) lak scenario, Thompson – izbor reklama se brzo skuplja na R5;
(2) Poređenje – regret i istraživanje; (3) realističan CTR – UCB c = 1.41 ≈ slučajan, pa c = 0.1;
(4) Epsilon-Greedy ε = 0 – zaglavljivanje; (5) neispravan unos „0.1, 0.2, 2“ – poruka o grešci.

## Korak 8 – GitHub (istorija commit-a)

Zahtev je **istorija smislenih commit-a**, ne jedan finalni. Predlog redosleda (commit posle svakog koraka):

```bash
git init
git add .gitignore requirements.txt README.md && git commit -m "Početna struktura projekta i README"
git add src/environment.py src/__init__.py      && git commit -m "Okruženje sa Bernulijevim nagradama i scenarijima"
git add src/strategies.py                       && git commit -m "Strategije: slučajni, Epsilon-Greedy, UCB, Thompson Sampling"
git add src/simulation.py src/metrics.py        && git commit -m "Simulacija u istim uslovima i metrike"
git add tests/                                  && git commit -m "Automatski testovi"
git add src/plots.py experiments/ results/      && git commit -m "Eksperimenti E1-E4 i grafikoni"
git add app.py run.sh                           && git commit -m "Streamlit aplikacija"
git add docs/                                   && git commit -m "Dijagram arhitekture, vodič i prezentacija"
```

Repozitorijum napravi na GitHub-u kao `CS420-MinaHusovic-6149` (može privatan, uz pristup nastavniku), pa:

```bash
git branch -M main
git remote add origin https://github.com/<korisnicko-ime>/CS420-MinaHusovic-6149.git
git push -u origin main
```

## Korak 9 – Završna provera pre predaje

```bash
rm -rf .venv && python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q && python -m experiments.run_experiments --quick && streamlit run app.py
```

Napomena: `--quick` prepisuje `results/` sa T = 1000; posle provere pokreni pun eksperiment
(`python -m experiments.run_experiments`) da bi README tabele odgovarale fajlovima.
