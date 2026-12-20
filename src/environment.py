"""Okruženje: skup reklama sa Bernulijevim nagradama.

Svaka reklama i ima stvarnu (agentu nepoznatu) verovatnoću klika p_i.
Kada agent prikaže reklamu i, nagrada je:
    1 (klik)          sa verovatnoćom p_i
    0 (nema klika)    sa verovatnoćom 1 - p_i
"""
from __future__ import annotations

import numpy as np

# Najmanji broj reklama koji tema propisuje.
MIN_ADS = 5

# Tri (+1) unapred definisane raspodele verovatnoća klika (scenariji).
# Imena su kratka i služe kao ključevi u eksperimentima i aplikaciji.
SCENARIOS: dict[str, list[float]] = {
    # Jasna razlika između najbolje i ostalih reklama -> lak problem.
    "lak (velika razlika)": [0.10, 0.20, 0.30, 0.40, 0.70],
    # Verovatnoće su bliske -> teško razlikovati najbolju reklamu.
    "težak (bliske verovatnoće)": [0.45, 0.47, 0.50, 0.52, 0.55],
    # Realni CTR (click-through rate) na internetu je nizak, 1–5 %.
    "realističan CTR (niske verovatnoće)": [0.010, 0.015, 0.020, 0.030, 0.050, 0.025, 0.012, 0.018],
}

# Granični scenario: dve najbolje reklame skoro jednake (koristi se za neuspešan slučaj).
EDGE_SCENARIO: dict[str, list[float]] = {
    "granični (skoro iste najbolje)": [0.20, 0.30, 0.40, 0.495, 0.50],
}


def validate_probabilities(probs) -> np.ndarray:
    """Proverava ulazne verovatnoće i vraća ih kao NumPy niz.

    Baca ValueError sa razumljivom porukom ako ulaz nije ispravan.
    """
    try:
        arr = np.asarray(probs, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("Verovatnoće moraju biti brojevi.") from None
    if arr.ndim != 1:
        raise ValueError("Verovatnoće moraju biti jednodimenzionalna lista.")
    if arr.size < MIN_ADS:
        raise ValueError(f"Potrebno je najmanje {MIN_ADS} reklama (uneto: {arr.size}).")
    if np.any(np.isnan(arr)):
        raise ValueError("Verovatnoće ne smeju sadržati prazne vrednosti.")
    if np.any((arr < 0) | (arr > 1)):
        raise ValueError("Svaka verovatnoća mora biti u intervalu [0, 1].")
    return arr


def parse_probabilities(text: str) -> np.ndarray:
    """Pretvara tekst tipa "0.1, 0.2; 0.3 0.4 0.5" u niz verovatnoća.

    Dozvoljeni separatori su zarez, tačka-zarez i razmak.
    Decimalni zarez (0,1) nije podržan jer je zarez separator.
    """
    tokens = text.replace(";", ",").replace(" ", ",").split(",")
    tokens = [t for t in tokens if t.strip()]
    values = []
    for t in tokens:
        try:
            values.append(float(t))
        except ValueError:
            raise ValueError(f"'{t}' nije broj. Koristite decimalnu tačku, npr. 0.25.") from None
    return validate_probabilities(values)


class BernoulliBanditEnv:
    """Okruženje sa K reklama i Bernulijevim nagradama.

    Da bi sve strategije radile u ISTIM uslovima, ishodi klikova se unapred
    generišu: rewards_table[t, i] = da li bi korisnik u koraku t kliknuo
    na reklamu i. Tako dve strategije koje u koraku t izaberu istu reklamu
    dobijaju isti ishod (tehnika "zajedničkih slučajnih brojeva").
    """

    def __init__(self, probs, n_steps: int, seed: int | None = None):
        self.probs = validate_probabilities(probs)
        self.n_arms = self.probs.size
        self.n_steps = int(n_steps)
        rng = np.random.default_rng(seed)
        # Matrica oblika (T, K) sa vrednostima 0/1.
        self.rewards_table = (rng.random((self.n_steps, self.n_arms)) < self.probs).astype(np.int8)

    @property
    def best_arm(self) -> int:
        return int(np.argmax(self.probs))

    @property
    def best_prob(self) -> float:
        return float(np.max(self.probs))

    def pull(self, t: int, arm: int) -> int:
        """Prikaz reklame `arm` u koraku `t`; vraća 1 (klik) ili 0."""
        return int(self.rewards_table[t, arm])
