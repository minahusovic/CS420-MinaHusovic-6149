# CS420-P01 – Adaptivni izbor reklamnog sadržaja

**Predmet:** CS420 – Primene veštačke inteligencije (2026/2027)
**Tema:** P01 – Adaptivni izbor reklamnog sadržaja (oblast: donošenje složenih odluka)
**Student:** Mina Husović, broj indeksa 6149  
**GitHub:** https://github.com/minahusovic/CS420-MinaHusovic-6149

## 1. Problem i cilj

Sajt ima više reklama, a za svaki prikaz bira **jednu**. Verovatnoća da korisnik klikne na
reklamu (CTR) **nije unapred poznata** agentu. Agent je uči iz povratne informacije
(klik / bez klika) i pokušava da ostvari što više klikova. Ovo je klasičan problem
**višerukog bandita** (*multi-armed bandit*) u kome se stalno bira između:

- **istraživanja** – prikazati reklamu o kojoj znamo malo, da bismo je bolje procenili;
- **eksploatacije** – prikazati reklamu koja je do sada najbolja.

Cilj je da se implementiraju i u istim uslovima uporede strategije **Epsilon-Greedy**, **UCB**
i **Thompson Sampling**, uz **slučajni izbor** kao referencu.

## 2. Reprezentacija problema (okruženje)

| Element | Definicija u projektu |
|---|---|
| Akcije | izbor jedne od K reklama, K ≥ 5 (scenariji imaju 5 ili 8 reklama) |
| Nagrada | Bernulijeva: 1 = klik (verovatnoća pᵢ), 0 = nema klika |
| Stanje | okruženje nema stanje koje se menja (stacionaran bandit); „stanje znanja“ agenta su brojači prikaza i klikova po reklami |
| Cilj | maksimizovati kumulativnu nagradu = minimizovati kumulativni regret |
| Regret | Σₜ (p* − p izabrane reklame), gde je p* najveća stvarna verovatnoća (očekivani, tzv. pseudo-regret) |
| Ograničenja | jedna reklama po koraku; fiksan broj koraka T; agent ne zna pᵢ |
| Pretpostavke | pᵢ su konstantne u vremenu; korisnici su nezavisni; klik se vidi odmah |

**Podaci su sintetički** – generišu se simulacijom (nema preuzimanja podataka). Raspodele verovatnoća:

| Scenario | Verovatnoće klika | Zašto |
|---|---|---|
| lak (velika razlika) | 0.10, 0.20, 0.30, 0.40, **0.70** | jasna najbolja reklama |
| težak (bliske verovatnoće) | 0.45, 0.47, 0.50, 0.52, **0.55** | male razlike, teško se razlikuju |
| realističan CTR (niske verovatnoće) | 0.010, 0.015, 0.020, 0.030, **0.050**, 0.025, 0.012, 0.018 | realni CTR na internetu, 8 reklama |
| granični (za neuspešan slučaj) | 0.20, 0.30, 0.40, 0.495, **0.50** | dve skoro iste najbolje reklame |

## 3. Metode

| Strategija | Ideja | Parametri |
|---|---|---|
| Slučajni izbor | uvek nasumično (referenca) | – |
| Epsilon-Greedy | sa verovatnoćom ε nasumična reklama, inače najbolja procena | ε ∈ {0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5} |
| UCB1 | bira max( p̂ᵢ + c·√(ln t / nᵢ) ) – „optimizam pred neizvesnošću“ | c ∈ {0.1, 0.5, √2, 3} |
| Thompson Sampling | Beta(1+klikovi, 1+promašaji) za svaku reklamu, uzorak → max | prior Beta(1,1) |

Sva logika algoritama je napisana ručno (NumPy se koristi samo za brojeve i slučajne vrednosti).

**Arhitektura** (detaljno objašnjenje koda: [docs/VODIC.md](docs/VODIC.md)):

![Arhitektura](docs/arhitektura.png)

```
CS420-MinaHusovic-6149/
├── app.py                     # Streamlit aplikacija
├── run.sh                     # pokretanje jednom komandom (macOS/Linux)
├── requirements.txt
├── src/
│   ├── environment.py         # reklame, Bernulijeve nagrade, scenariji, validacija ulaza
│   ├── strategies.py          # Slučajni, Epsilon-Greedy, UCB1, Thompson Sampling
│   ├── simulation.py          # jedno pokretanje i više ponavljanja u istim uslovima
│   ├── metrics.py             # nagrada, regret, % optimalnih, % istraživanja, sr. vrednost ± std
│   └── plots.py               # grafikoni (Matplotlib)
├── experiments/run_experiments.py   # svi eksperimenti E1–E4
├── tests/test_bandit.py       # automatski testovi (pytest)
├── results/                   # CSV tabele, grafikoni, run_info.json (verzije, seme)
└── docs/                      # dijagram arhitekture, vodič kroz kod, provera zahteva, prezentacija
```

## 4. Instalacija i pokretanje (macOS)

Potreban je **Python 3.12 ili noviji** (testirano na 3.13). Proverite verziju: `python3 --version`.
Ako je starija, instalirajte Python 3.13 sa https://www.python.org/downloads/macos/
ili preko Homebrew-a: `brew install python@3.13`.

```bash
cd CS420-MinaHusovic-6149
python3 -m venv .venv               # 1. kreiranje virtuelnog okruženja
source .venv/bin/activate           # 2. aktiviranje (u promptu se pojavi (.venv))
pip install -r requirements.txt     # 3. instalacija zavisnosti
python -m pytest -q                 # 4. testovi (očekivano: 14 passed)
python -m experiments.run_experiments   # 5. eksperimenti (~2 min) -> results/
streamlit run app.py                # 6. aplikacija se otvara na http://localhost:8501
```

Kraća varijanta: `bash run.sh` (sama kreira `.venv`, instalira pakete i pokreće aplikaciju).
Brza provera eksperimenata (T = 1000): `python -m experiments.run_experiments --quick`.
Deaktiviranje okruženja: `deactivate`. Na Windows-u se aktivira sa `.\.venv\Scripts\Activate.ps1`.

Projekat ne koristi API ključeve, spoljne servise ni modele, pa `.env` nije potreban.

## 5. Streamlit aplikacija

- **Ulazi (bočni meni):** scenario ili ručni unos verovatnoća (≥ 5 vrednosti u [0, 1]), broj koraka,
  broj ponavljanja, slučajno seme, strategija, ε i c.
- **Jedna strategija:** klikovi, CTR, regret, % optimalnih; izbor reklama kroz vreme; kumulativna nagrada;
  tabela „šta je agent naučio“ (procena vs. stvarna verovatnoća); prosek preko ponavljanja.
- **Poređenje strategija:** sve izabrane strategije u istim uslovima – tabela (sr. vrednost i std),
  regret, nagrada, % optimalnih, istraživanje vs. eksploatacija, broj prikaza po reklami, izvoz CSV.
- **Rezultati eksperimenata:** tabele i grafikoni iz `results/`, parametri i verzije biblioteka.
- **Neispravni ulazi:** manje od 5 reklama, vrednost van [0, 1], tekst umesto broja → jasna poruka, bez pada.

## 6. Eksperimentalni postupak

- **Isti uslovi:** u ponavljanju r okruženje koristi seme `42 + r` i unapred generiše tabelu klikova
  T × K. Sve strategije vide **istu** tabelu (tehnika zajedničkih slučajnih brojeva), pa razlike potiču
  od strategije, a ne od sreće. Sopstvena slučajnost strategije ima posebno seme `42 + 100000 + r`.
- **T = 5000 koraka, 30 nezavisnih ponavljanja** po kombinaciji; prikazuje se srednja vrednost i
  standardna devijacija (i 95 % interval poverenja za regret u CSV-u).
- **Metrike:** kumulativna nagrada, kumulativni regret, udeo optimalnih izbora (ukupno i u poslednjih
  10 % koraka), udeo istraživanja (korak u kome izabrana reklama nije trenutno najbolja procena).
- Parametri, semena i verzije su automatski upisani u `results/run_info.json`.

| Eksperiment | Šta ispituje | Izlaz |
|---|---|---|
| E1 | 4 strategije × 3 raspodele | `results/e1_poredjenje_strategija.csv`, `figures/e1_*` |
| E2 | uticaj ε (7 vrednosti) × 3 raspodele | `results/e2_uticaj_epsilon.csv`, `figures/e2_*` |
| E3 | uticaj c kod UCB (4 vrednosti) × 3 raspodele | `results/e3_uticaj_ucb_c.csv`, `figures/e3_*` |
| E4 | neuspešni i granični slučajevi | `results/e4_granicni_slucajevi.csv`, `figures/e4_*` |

## 7. Rezultati (T = 5000, 30 ponavljanja, sr. vrednost ± std)

**E1 – kumulativni regret na kraju (manje je bolje) i % optimalnih izbora u poslednjih 10 % koraka**

| Strategija | lak | težak | realističan CTR |
|---|---|---|---|
| Slučajni izbor | 1804 ± 15 (20 %) | 261 ± 3 (20 %) | 137.6 ± 0.8 (13 %) |
| Epsilon-Greedy (ε = 0.1) | 203 ± 29 (92 %) | 87 ± 75 (71 %) | 56.0 ± 40.2 (64 %) |
| UCB (c = √2) | 128 ± 14 (98 %) | 165 ± 16 (56 %) | 127.1 ± 2.2 (21 %) |
| **Thompson Sampling** | **24 ± 7 (99.8 %)** | **74 ± 33 (82 %)** | **54.9 ± 9.6 (86 %)** |

Glavni zaključci:

1. **Thompson Sampling** ima najmanji regret u sva tri scenarija i najmanju varijabilnost u odnosu na
   Epsilon-Greedy – istraživanje se samo smanjuje kako raste sigurnost.
2. **Epsilon-Greedy** je jednostavan i dobar kad su razlike velike, ali stalno troši ε prikaza na
   nasumične reklame (regret raste linearno) i ima veliku std (ponekad se „zaključa“ na pogrešnoj reklami).
3. **UCB sa c = √2** je odličan na lakom scenariju, ali kod **niskog CTR-a** previše istražuje:
   bonus √(ln t / n) je mnogo veći od razlika od nekoliko procenata, pa je skoro kao slučajni izbor.
   Sa c = 0.1 (E3) regret pada sa 127 na 21 – **c mora da odgovara skali nagrada**.
4. **Uticaj ε (E2):** optimum je ε ≈ 0.05 (lak, težak) i ε ≈ 0.2 (realističan CTR); ε = 0 je najgori,
   a veliko ε (0.5) troši previše prikaza.

**E4 – neuspešni i granični slučajevi**

- **ε = 0 (čisto pohlepno):** u **66.7 %** ponavljanja najčešće prikazivana reklama nije najbolja
  (agent se zaključa na prvoj reklami koja da klik); regret 1267 ± 980.
- **Dve skoro iste reklame (0.495 vs 0.50):** sve strategije ostaju oko 50 % „optimalnih“ izbora –
  posle 5000 koraka ne mogu da ih razlikuju. Regret je ipak mali (TS 45.8), jer je greška jeftina.
- **Kratak horizont (200 koraka, nizak CTR):** očekuje se samo ~4–10 klikova, premalo za učenje;
  sve strategije su blizu slučajnog izbora.

## 8. Kada je koja strategija pogodna

| Situacija | Preporuka |
|---|---|
| Treba nešto jednostavno i lako objašnjivo, razlike su velike | Epsilon-Greedy sa malim ε (0.05–0.1) |
| Želi se determinističko ponašanje i teorijska garancija | UCB, uz c prilagođen skali nagrada |
| Nizak CTR, bliske verovatnoće, mali broj prikaza | Thompson Sampling |
| Merenje „bez pristrasnosti“ / A/B test | slučajni izbor (ali uz najveći gubitak klikova) |

## 9. Ograničenja i mogućа unapređenja

- Pretpostavljene su **stacionarne** verovatnoće; u praksi se CTR menja (umor od reklame, doba dana).
  Unapređenje: klizni prozor ili diskontovanje starih podataka.
- Nema konteksta o korisniku – unapređenje: kontekstualni bandit (npr. LinUCB).
- Klik je trenutan i binaran; stvarni sistemi imaju kašnjenje i različitu vrednost konverzija.
- Podaci su sintetički, pa rezultati pokazuju ponašanje algoritama, a ne stvarnu kampanju.

## 10. Privatnost, bezbednost i etika

- Projekat ne koristi lične podatke; svi podaci su simulirani.
- U stvarnoj primeni optimizacija samo na klikove može favorizovati senzacionalističke ili
  manipulativne reklame (clickbait) i izložiti ranjive grupe neodgovarajućem sadržaju.
- Personalizacija reklama zahteva saglasnost korisnika (GDPR / Zakon o zaštiti podataka o ličnosti).
- Treba ograničiti koje reklame uopšte smeju da učestvuju i pratiti pravičnost prikaza.

## 11. Verzije i ponovljivost

Python 3.13, NumPy 2.5.5, Pandas 3.1.2, Matplotlib 3.11.2, Streamlit 1.68.0, pytest 9.2.0
(tačne verzije: `requirements.txt` i `results/run_info.json`). Osnovno seme: 42.
Svi rezultati se mogu ponovo dobiti komandom `python -m experiments.run_experiments`.

## 12. Izvori i korišćenje AI alata

- R. S. Sutton, A. G. Barto, *Reinforcement Learning: An Introduction*, 2. izd., MIT Press, 2018 – pogl. 2 (Multi-armed Bandits).
- P. Auer, N. Cesa-Bianchi, P. Fischer, „Finite-time Analysis of the Multiarmed Bandit Problem“, *Machine Learning* 47, 2002 (UCB1).
- D. Russo i sar., „A Tutorial on Thompson Sampling“, *Foundations and Trends in ML* 11(1), 2018.
- T. Lattimore, C. Szepesvári, *Bandit Algorithms*, Cambridge University Press, 2020.
- Dokumentacija: NumPy, Pandas, Matplotlib, Streamlit.

**Deklaracija AI alata:** Pri izradi projekta korišćen je Claude (Anthropic) kao pomoć pri
planiranju strukture, pisanju i objašnjavanju koda, i pripremi dokumentacije. Generisani kod
je proveren: pročitan i objašnjen deo po deo (docs/VODIC.md), proveren automatskim testovima
(`tests/`), ručnim pokretanjem aplikacije i poređenjem rezultata sa teorijskim očekivanjima
(npr. regret slučajnog izbora ≈ T·(p* − p̄)). Aplikacija sama ne koristi nikakav AI model ni API.
