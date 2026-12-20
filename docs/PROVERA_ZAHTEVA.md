# Provera obaveznih zahteva – CS420-P01

## Specifični zahtevi teme P01

| Zahtev | Gde je ispunjen | ✓ |
|---|---|---|
| Najmanje 5 reklama, Bernulijeve nagrade | `src/environment.py` (`MIN_ADS = 5`, `BernoulliBanditEnv`); scenariji sa 5 i 8 reklama | ✓ |
| Epsilon-Greedy, UCB, Thompson Sampling | `src/strategies.py` (sopstvena implementacija) | ✓ |
| Slučajni izbor kao referenca | `RandomStrategy` | ✓ |
| ≥ 3 raspodele verovatnoća | `SCENARIOS`: lak, težak, realističan CTR (+ granični) | ✓ |
| Nekoliko vrednosti ε | E2: 0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5 | ✓ |
| Isti uslovi | zajednička tabela klikova po ponavljanju (`run_experiment`) | ✓ |
| ≥ 30 nezavisnih ponavljanja | `--runs 30` (podrazumevano), upozorenje ako je manje | ✓ |
| Odnos istraživanja i eksploatacije | metrika `% istraživanja`, grafikoni `e1_*_istrazivanje`, kartica u aplikaciji | ✓ |
| Kada je koja strategija pogodna | README §8, aplikacija – kartica „Kada koja strategija“ | ✓ |
| Kumulativna nagrada | `metrics.summarize`, grafikoni `e1_*_nagrada` | ✓ |
| Kumulativni regret u odnosu na najbolju očekivanu nagradu | `regret = p* − p_izabrane`, `e1_*_regret` | ✓ |
| Udeo optimalnih izbora | `% optimalnih`, `e1_*_optimalni` | ✓ |
| Srednja vrednost i varijabilnost | sr., std, 95 % CI u CSV-u; pojasevi ±1 std na grafikonima | ✓ |
| Aplikacija: unos verovatnoća, broja koraka i strategije | bočni meni `app.py` | ✓ |
| Aplikacija: grafikoni nagrade i izbora reklama | kartice 1 i 2 | ✓ |
| Sintetički podaci; NumPy, Pandas, Matplotlib | da | ✓ |

## Opšti zahtevi

| Zahtev | Gde | ✓ |
|---|---|---|
| Python, zasebno virtuelno okruženje (venv) | README §4, `run.sh` | ✓ |
| `requirements.txt` sa verzijama | da | ✓ |
| Provera u novom okruženju (`pip install -r requirements.txt`) | VODIC korak 9 (provereno: 14/14 testova, aplikacija bez grešaka) | ✓ |
| `.venv/` i `.env` u `.gitignore` | `.gitignore` | ✓ |
| README: problem, student, metode, izvor podataka, verzija Python-a, venv, instalacija, pokretanje, rezultati | `README.md` | ✓ |
| Modularan, čitljiv, ponovljiv kod | `src/` moduli, semena, `run_info.json` | ✓ |
| Dijagram arhitekture | `docs/arhitektura.png` (+ u prezentaciji) | ✓ |
| Stanja, akcije, nagrade, ograničenja, pretpostavke | README §2 | ✓ |
| Uticaj promene parametara | E2 (ε), E3 (c) | ✓ |
| Dokumentovane verzije, parametri, scenariji, seme | README §6, §11, `results/run_info.json` | ✓ |
| Najmanje jedan neuspešan / granični slučaj | E4 a/b/c | ✓ |
| Streamlit: unos, pokretanje, rezultati, grafikoni, poređenje, neispravni ulazi | `app.py` | ✓ |
| PowerPoint 10–15 slajdova sa arhitekturom, metodama, eksperimentima, rezultatima, ograničenjima, etikom, izvorima, AI deklaracijom | `docs/CS420-P01-MinaHusovic-6149.pptx` (15 slajdova) | ✓ |
| Stvarni snimak ekrana aplikacije u prezentaciji | slajd 13, `docs/screenshots/` | ✓ |
| Brza provera (`--quick`) ne prepisuje originalne rezultate | piše u `results/quick/` | ✓ |
| AI alati navedeni u README i prezentaciji | README §12, slajd 15 | ✓ |
| Bez lozinki / API ključeva | nema ih | ✓ |

## Šta moraš da uradiš sama

1. Rezervisati temu P01 upisom imena i indeksa (ako već nije urađeno).
2. Napraviti GitHub repozitorijum `CS420-MinaHusovic-6149` i commit-ovati postepeno (VODIC korak 8) –
   istoriju commit-a ne može niko drugi da napravi umesto tebe.
3. Pokrenuti projekat na svom Mac-u u novom `.venv` (VODIC korak 9).
4. Pregledati prezentaciju i dopuniti je sopstvenim tumačenjem.
5. Proći kroz VODIC i biti spremna da objasniš svaki modul i promeniš parametar uživo.
