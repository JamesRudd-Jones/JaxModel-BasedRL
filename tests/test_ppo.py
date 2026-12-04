import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import pytest

from project_name.agents.model_free.PPO.PPO import RunningStats
from project_name.agents.model_free.PPO.PPO import calculate_gae
from project_name.agents.model_free.PPO.PPO import scale_rewards
from project_name.config import get_config
from project_name.main import build


def gae_reference(reward, value, next_value, terminated, done, gamma, gae_lambda):
    """Plain loop straight from the GAE definition, one env"""
    advantages = np.zeros_like(reward)
    gae = 0.0
    for t in reversed(range(len(reward))):
        delta = reward[t] + gamma * next_value[t] * (1 - terminated[t]) - value[t]
        gae = delta + gamma * gae_lambda * (1 - done[t]) * gae
        advantages[t] = gae
    return advantages


def test_gae_matches_reference_through_termination_and_truncation():
    rng = np.random.default_rng(0)
    num_steps, num_envs = 12, 3
    reward, value, next_value = (rng.normal(size=(num_steps, num_envs)) for _ in range(3))
    terminated = np.zeros((num_steps, num_envs), dtype=bool)
    truncated = np.zeros((num_steps, num_envs), dtype=bool)
    terminated[3, 0] = terminated[7, 1] = True
    truncated[5, 0] = truncated[9, 2] = True
    done = terminated | truncated

    advantages, targets = calculate_gae(jnp.asarray(reward), jnp.asarray(value), jnp.asarray(next_value),
                                        jnp.asarray(terminated), jnp.asarray(done), 0.99, 0.95)

    for n in range(num_envs):
        expected = gae_reference(reward[:, n], value[:, n], next_value[:, n], terminated[:, n], done[:, n], 0.99, 0.95)
        np.testing.assert_allclose(np.asarray(advantages[:, n]), expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(targets), np.asarray(advantages) + value, rtol=1e-6)

    # a truncated step still bootstraps, a terminated one does not
    assert advantages[5, 0] == pytest.approx(reward[5, 0] + 0.99 * next_value[5, 0] - value[5, 0], abs=1e-6)
    assert advantages[3, 0] == pytest.approx(reward[3, 0] - value[3, 0], abs=1e-6)


def test_reward_scaling_matches_gym_normalize_reward():
    """Reference: gym 0.23's NormalizeReward and RunningMeanStd, as CleanRL's continuous PPO uses"""
    rng = np.random.default_rng(1)
    num_steps, num_envs, gamma = 20, 3, 0.99
    reward = rng.normal(loc=-5.0, scale=3.0, size=(num_steps, num_envs))
    done = rng.random((num_steps, num_envs)) < 0.1

    mean, var, count = 0.0, 1.0, 1e-4
    returns = np.zeros(num_envs)
    expected = np.zeros_like(reward)
    for t in range(num_steps):
        returns = returns * gamma + reward[t]
        batch_mean, batch_var, batch_count = returns.mean(), returns.var(), num_envs
        delta, total = batch_mean - mean, count + batch_count
        var = (var * count + batch_var * batch_count + delta ** 2 * count * batch_count / total) / total
        mean, count = mean + delta * batch_count / total, total
        expected[t] = np.clip(reward[t] / np.sqrt(var + 1e-8), -10.0, 10.0)
        returns[done[t]] = 0.0

    stats = RunningStats(mean=jnp.zeros(()), var=jnp.ones(()), count=jnp.asarray(1e-4))
    scaled, final_returns, final_stats = scale_rewards(jnp.asarray(reward), jnp.asarray(done), jnp.zeros(num_envs),
                                                       stats, gamma, 10.0)

    np.testing.assert_allclose(np.asarray(scaled), expected, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(final_returns), returns, rtol=1e-5)
    assert float(final_stats.var) == pytest.approx(var, rel=1e-5)


def ppo_config(**changes):
    config = get_config()
    config.update({"AGENT_TYPE": "PPO", "NUM_EVAL_EPISODES": 4, **changes})
    return config


@pytest.mark.parametrize("env_name, cont_action", [("Pendulum-v0", True), ("CartPole-v0", False)])
def test_ppo_runs_and_reports_finite_losses(env_name, cont_action):
    config, run = build(ppo_config(ENV_NAME=env_name, CONT_ACTION=cont_action, NUM_ENVS=4, NUM_INNER_STEPS=32,
                                   TOTAL_TIMESTEPS=1024, EVAL_FREQ=4))
    out = jax.block_until_ready(jax.jit(run)(jrandom.key(0)))

    for name in ("agent/value_loss", "agent/actor_loss", "agent/entropy", "agent/approx_kl"):
        assert np.all(np.isfinite(out["metrics"][name])), name
    assert np.all(np.isfinite(out["eval_returns"]))


@pytest.mark.slow
def test_ppo_solves_cartpole():
    """
    Learning regression: CleanRL's PPO reaches balance CartPole's 1000 step ceiling (dt 0.05) within 500k steps.
    Measured 4 December 2026, continuous, seeds 0-2: 1000 from 179k on all three; a 300k budget anneals the LR too soon
    (seed 1 ends at 659)
    """
    config = ppo_config(ENV_NAME="CartPole-v0", CONT_ACTION=True, NUM_ENVS=4, NUM_INNER_STEPS=128,
                        TOTAL_TIMESTEPS=500_000, EVAL_FREQ=100, NUM_EVAL_EPISODES=16)
    config.ENV_KWARGS.swing_up = False  # in swing up a still cart also lasts 500 steps
    config, run = build(config)
    out = jax.block_until_ready(jax.jit(run)(jrandom.key(0)))
    final_lengths = np.asarray(out["eval_lengths"][-1])

    assert final_lengths.mean() >= 950, f"final eval lengths {final_lengths}"
