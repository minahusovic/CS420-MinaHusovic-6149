"""Automatski testovi ispravnosti (pokretanje: python -m pytest -q)."""
import numpy as np
import pytest

from src.environment import BernoulliBanditEnv, parse_probabilities, validate_probabilities
from src.metrics import summarize
from src.simulation import run_experiment, run_single
from src.strategies import EpsilonGreedy, ThompsonSampling, UCB1, make_strategy

EASY = [0.1, 0.2, 0.3, 0.4, 0.8]


# ---------- Okruženje i validacija ulaza ----------
def test_validation_rejects_bad_input():
    with pytest.raises(ValueError):
        validate_probabilities([0.1, 0.2, 0.3])          # manje od 5 reklama
    with pytest.raises(ValueError):
        validate_probabilities([0.1, 0.2, 0.3, 0.4, 1.5])  # izvan [0, 1]
    with pytest.raises(ValueError):
        parse_probabilities("0.1, abc, 0.3, 0.4, 0.5")    # nije broj


def test_parse_accepts_separators():
    assert parse_probabilities("0.1, 0.2; 0.3 0.4 0.5").tolist() == [0.1, 0.2, 0.3, 0.4, 0.5]


def test_rewards_are_bernoulli_with_correct_mean():
    env = BernoulliBanditEnv(EASY, n_steps=20_000, seed=1)
    assert set(np.unique(env.rewards_table)) <= {0, 1}
    assert np.allclose(env.rewards_table.mean(axis=0), EASY, atol=0.02)


def test_same_seed_same_conditions():
    a = BernoulliBanditEnv(EASY, 100, seed=7).rewards_table
    b = BernoulliBanditEnv(EASY, 100, seed=7).rewards_table
    assert np.array_equal(a, b)


# ---------- Strategije ----------
def test_ucb_tries_every_arm_first():
    s = UCB1(5, seed=0)
    first = []
    for _ in range(5):
        arm = s.select_arm()
        first.append(arm)
        s.update(arm, 0)
    assert sorted(first) == [0, 1, 2, 3, 4]


def test_epsilon_one_is_uniform_and_zero_is_greedy():
    s = EpsilonGreedy(5, epsilon=0.0, seed=0)
    s.counts[:] = 10
    s.successes[:] = [1, 2, 9, 3, 4]
    assert all(s.select_arm() == 2 for _ in range(50))
    s1 = EpsilonGreedy(5, epsilon=1.0, seed=0)
    s1.counts[:] = 10
    s1.successes[:] = [1, 2, 9, 3, 4]
    assert len({s1.select_arm() for _ in range(200)}) == 5


def test_invalid_parameters():
    with pytest.raises(ValueError):
        EpsilonGreedy(5, epsilon=1.2)
    with pytest.raises(ValueError):
        make_strategy("Nepostojeća", 5)


@pytest.mark.parametrize("kind", ["Epsilon-Greedy", "UCB", "Thompson Sampling"])
def test_learning_strategies_find_best_ad(kind):
    res = run_experiment(EASY, kind, n_steps=2000, n_runs=5, base_seed=3)
    tail = res.optimal[:, -500:].mean()
    assert tail > 0.8, f"{kind} ne pronalazi najbolju reklamu ({tail:.2f})"


def test_learning_beats_random():
    rnd = run_experiment(EASY, "Slučajni izbor", 2000, 5, base_seed=3)
    ts = run_experiment(EASY, "Thompson Sampling", 2000, 5, base_seed=3)
    assert ts.cum_regret[:, -1].mean() < rnd.cum_regret[:, -1].mean() / 3


# ---------- Simulacija i metrike ----------
def test_regret_is_nonnegative_and_consistent():
    env = BernoulliBanditEnv(EASY, 500, seed=0)
    r = run_single(env, ThompsonSampling(5, seed=0))
    assert np.all(r.regret >= 0)
    assert np.allclose(r.regret, 0.8 - np.array(EASY)[r.arms])
    assert r.counts.sum() == 500


def test_reproducible_experiment():
    a = run_experiment(EASY, "UCB", 300, 3, base_seed=11)
    b = run_experiment(EASY, "UCB", 300, 3, base_seed=11)
    assert np.array_equal(a.rewards, b.rewards)


def test_summary_contains_required_metrics():
    s = summarize(run_experiment(EASY, "Thompson Sampling", 300, 3))
    for key in ["kum. nagrada (sr.)", "kum. nagrada (std)", "kum. regret (sr.)",
                "kum. regret (std)", "% optimalnih (ukupno)", "% istraživanja"]:
        assert key in s
