"""Strategije (agenti) za izbor reklame.

Svaka strategija ima isti interfejs:
    select_arm()        -> indeks reklame koju prikazujemo
    update(arm, reward) -> ažuriranje znanja posle ishoda (0 ili 1)

Logika algoritama je implementirana ručno, samo uz NumPy.
"""
from __future__ import annotations

import numpy as np


class Strategy:
    """Zajednička osnova: broji prikaze i klikove po reklami."""

    name = "Strategija"

    def __init__(self, n_arms: int, seed: int | None = None):
        self.n_arms = n_arms
        self.rng = np.random.default_rng(seed)
        self.counts = np.zeros(n_arms, dtype=np.int64)   # n_i: broj prikaza reklame i
        self.successes = np.zeros(n_arms, dtype=np.int64)  # broj klikova na reklamu i

    @property
    def estimates(self) -> np.ndarray:
        """Procenjena verovatnoća klika (empirijski CTR) za svaku reklamu."""
        return np.divide(self.successes, self.counts,
                         out=np.zeros(self.n_arms), where=self.counts > 0)

    def select_arm(self) -> int:  # pragma: no cover - implementiraju podklase
        raise NotImplementedError

    def update(self, arm: int, reward: int) -> None:
        self.counts[arm] += 1
        self.successes[arm] += reward

    def _argmax_random_tie(self, values: np.ndarray) -> int:
        """argmax koji nasumično bira među jednakim maksimumima.

        Bez ovoga bi algoritam uvek favorizovao reklamu sa najmanjim indeksom.
        """
        best = np.flatnonzero(values == values.max())
        return int(self.rng.choice(best))


class RandomStrategy(Strategy):
    """Referentna (baseline) strategija: svaka reklama sa istom verovatnoćom 1/K."""

    name = "Slučajni izbor"

    def select_arm(self) -> int:
        return int(self.rng.integers(self.n_arms))


class EpsilonGreedy(Strategy):
    """Epsilon-Greedy.

    Sa verovatnoćom epsilon ISTRAŽUJE (nasumična reklama),
    inače EKSPLOATIŠE (reklama sa najvećim procenjenim CTR-om).
    epsilon = 0 je čisto pohlepna (greedy) strategija.
    """

    def __init__(self, n_arms: int, epsilon: float = 0.1, seed: int | None = None):
        super().__init__(n_arms, seed)
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon mora biti u intervalu [0, 1].")
        self.epsilon = epsilon
        self.name = f"Epsilon-Greedy (ε={epsilon:g})"

    def select_arm(self) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_arms))   # istraživanje
        return self._argmax_random_tie(self.estimates)   # eksploatacija


class UCB1(Strategy):
    """Upper Confidence Bound (UCB1).

    Bira reklamu sa najvećom "optimističnom" ocenom:
        UCB_i = procena_i + c * sqrt( ln(t) / n_i )
    Drugi sabirak (bonus) je veliki za retko prikazivane reklame,
    pa algoritam sam odlučuje koliko da istražuje. Klasični UCB1 ima c = sqrt(2).
    """

    def __init__(self, n_arms: int, c: float = float(np.sqrt(2)), seed: int | None = None):
        super().__init__(n_arms, seed)
        if c < 0:
            raise ValueError("Parametar c mora biti nenegativan.")
        self.c = c
        self.name = f"UCB (c={c:.2g})"

    def select_arm(self) -> int:
        # Prvo svaku reklamu prikaži bar jednom (inače je bonus beskonačan).
        untried = np.flatnonzero(self.counts == 0)
        if untried.size > 0:
            return int(untried[0])
        t = self.counts.sum()
        bonus = self.c * np.sqrt(np.log(t) / self.counts)
        return self._argmax_random_tie(self.estimates + bonus)


class ThompsonSampling(Strategy):
    """Thompson Sampling sa Beta-Bernuli modelom.

    Za svaku reklamu čuvamo Beta(alfa, beta) raspodelu verovanja o CTR-u:
        alfa = 1 + broj klikova,  beta = 1 + broj izostanaka klika.
    U svakom koraku izvučemo po jedan uzorak iz svake raspodele
    i prikažemo reklamu sa najvećim uzorkom.
    """

    name = "Thompson Sampling"

    def __init__(self, n_arms: int, seed: int | None = None, alpha0: float = 1.0, beta0: float = 1.0):
        super().__init__(n_arms, seed)
        self.alpha0 = alpha0
        self.beta0 = beta0

    def select_arm(self) -> int:
        alpha = self.alpha0 + self.successes
        beta = self.beta0 + (self.counts - self.successes)
        samples = self.rng.beta(alpha, beta)
        return self._argmax_random_tie(samples)


# Nazivi strategija kakvi se koriste u aplikaciji i eksperimentima.
STRATEGY_NAMES = ["Slučajni izbor", "Epsilon-Greedy", "UCB", "Thompson Sampling"]


def make_strategy(kind: str, n_arms: int, seed: int | None = None,
                  epsilon: float = 0.1, c: float = float(np.sqrt(2))) -> Strategy:
    """Fabrika: pravi strategiju po imenu (jedno mesto za kreiranje svih agenata)."""
    if kind == "Slučajni izbor":
        return RandomStrategy(n_arms, seed=seed)
    if kind == "Epsilon-Greedy":
        return EpsilonGreedy(n_arms, epsilon=epsilon, seed=seed)
    if kind == "UCB":
        return UCB1(n_arms, c=c, seed=seed)
    if kind == "Thompson Sampling":
        return ThompsonSampling(n_arms, seed=seed)
    raise ValueError(f"Nepoznata strategija: {kind}")
