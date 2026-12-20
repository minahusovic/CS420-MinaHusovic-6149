"""Simulacija interakcije strategije i okruženja.

Jedan "run" = T koraka. U svakom koraku:
  1. strategija bira reklamu,
  2. okruženje vraća klik (1) ili izostanak klika (0),
  3. strategija ažurira svoje procene,
  4. beležimo nagradu, regret, da li je izbor optimalan i da li je to bilo istraživanje.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .environment import BernoulliBanditEnv, validate_probabilities
from .strategies import Strategy, make_strategy


@dataclass
class RunResult:
    """Rezultat jednog pokretanja (svi nizovi imaju dužinu T)."""
    arms: np.ndarray       # izabrana reklama u svakom koraku
    rewards: np.ndarray    # 0/1 klik
    regret: np.ndarray     # p* - p_izabrane (očekivani gubitak u koraku)
    optimal: np.ndarray    # True ako je izabrana najbolja reklama
    explore: np.ndarray    # True ako izbor NIJE trenutno najbolja procenjena reklama
    estimates: np.ndarray  # završne procene CTR-a po reklami
    counts: np.ndarray     # broj prikaza po reklami


def run_single(env: BernoulliBanditEnv, strategy: Strategy) -> RunResult:
    T, K = env.n_steps, env.n_arms
    arms = np.empty(T, dtype=np.int64)
    rewards = np.empty(T, dtype=np.int8)
    explore = np.empty(T, dtype=bool)

    for t in range(T):
        # Koje reklame agent TRENUTNO smatra najboljim (pre izbora)?
        est = strategy.estimates
        current_best = np.flatnonzero(est == est.max())

        arm = strategy.select_arm()
        reward = env.pull(t, arm)
        strategy.update(arm, reward)

        arms[t] = arm
        rewards[t] = reward
        explore[t] = arm not in current_best

    regret = env.best_prob - env.probs[arms]   # pseudo-regret po koraku
    optimal = env.probs[arms] == env.best_prob  # više reklama može deliti maksimum
    return RunResult(arms, rewards, regret, optimal, explore,
                     strategy.estimates.copy(), strategy.counts.copy())


@dataclass
class ExperimentResult:
    """Rezultati više nezavisnih ponavljanja; nizovi oblika (n_runs, T)."""
    name: str
    probs: np.ndarray
    rewards: np.ndarray
    regret: np.ndarray
    optimal: np.ndarray
    explore: np.ndarray
    counts: np.ndarray     # (n_runs, K)

    @property
    def cum_rewards(self) -> np.ndarray:
        return np.cumsum(self.rewards, axis=1)

    @property
    def cum_regret(self) -> np.ndarray:
        return np.cumsum(self.regret, axis=1)


def run_experiment(probs, kind: str, n_steps: int, n_runs: int = 30,
                   base_seed: int = 42, **params) -> ExperimentResult:
    """Pokreće strategiju `kind` n_runs puta.

    Ponavljanje r koristi seme okruženja base_seed + r, NEZAVISNO od strategije.
    Zato sve strategije u ponavljanju r vide istu tabelu klikova (isti uslovi).
    Seme strategije (njeno sopstveno slučajno odlučivanje) je posebno.
    """
    probs = validate_probabilities(probs)
    if n_steps < 1:
        raise ValueError("Broj koraka mora biti najmanje 1.")
    if n_runs < 1:
        raise ValueError("Broj ponavljanja mora biti najmanje 1.")

    results = []
    name = None
    for r in range(n_runs):
        env = BernoulliBanditEnv(probs, n_steps, seed=base_seed + r)
        strategy = make_strategy(kind, env.n_arms, seed=base_seed + 100_000 + r, **params)
        name = strategy.name
        results.append(run_single(env, strategy))

    return ExperimentResult(
        name=name,
        probs=probs,
        rewards=np.stack([x.rewards for x in results]),
        regret=np.stack([x.regret for x in results]),
        optimal=np.stack([x.optimal for x in results]),
        explore=np.stack([x.explore for x in results]),
        counts=np.stack([x.counts for x in results]),
    )
