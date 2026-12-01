from typing import Any, Callable, NamedTuple

from bifurcagym import analysis
import chex
import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
from scipy import stats


class Baselines(NamedTuple):
    random: float
    zero: float


def rollout(agent, train_state: Any, env, params, key: chex.PRNGKey, num_episodes: int, deterministic: bool = True
            ) -> tuple[chex.Array, chex.Array]:
    """
    Undiscounted returns and lengths of whole episodes, run in parallel for max_steps(params) without autoreset. We stop
    counting once an env reaches done
    """
    max_steps = env.max_steps(params)
    reset_key, run_key = jrandom.split(key)
    obs_EO, env_state_E = jax.vmap(env.reset, in_axes=(None, 0))(params, jrandom.split(reset_key, num_episodes))
    mem_state = agent.init_memory(num_episodes)

    def _step(carry, step_key):
        obs_EO, env_state_E, mem_state, alive_E, return_E, length_E = carry
        act_key, step_key = jrandom.split(step_key)

        mem_state, action_EA = agent.policy(train_state, mem_state, obs_EO, env_state_E, act_key, deterministic)
        nobs_EO, _, nenv_state_E, reward_E, done_E, _ = jax.vmap(env.step, in_axes=(0, 0, None, 0))(
            action_EA, env_state_E, params, jrandom.split(step_key, num_episodes))

        return_E = return_E + jnp.where(alive_E, reward_E, 0.0)
        length_E = length_E + alive_E.astype(length_E.dtype)
        nobs_EO = jnp.where(alive_E[:, None], nobs_EO, obs_EO)
        nenv_state_E = jax.tree.map(lambda x, y: jnp.where(alive_E.reshape((-1,) + (1,) * (x.ndim - 1)), x, y),
                                    nenv_state_E, env_state_E)

        return (nobs_EO, nenv_state_E, mem_state, alive_E & ~done_E, return_E, length_E), None

    carry = (obs_EO,
             env_state_E,
             mem_state,
             jnp.ones(num_episodes, dtype=bool),
             jnp.zeros(num_episodes),
             jnp.zeros(num_episodes, dtype=jnp.int32))
    (_, _, _, _, return_E, length_E), _ = jax.lax.scan(_step, carry, jrandom.split(run_key, max_steps))

    return return_E, length_E


def reference_baselines(env, params, n_episodes: int = 32, key: chex.PRNGKey | None = None) -> Baselines:
    """
    Random and zero control mean returns from BifurcaGym
    """
    scores = analysis.reference_scores(env, params, n_episodes=n_episodes, key=key)

    return Baselines(random=scores.random.mean_return, zero=scores.zero.mean_return)


def normalise(returns: np.ndarray, lower: float, upper: float) -> np.ndarray:
    if upper == lower:
        raise ValueError(f"Normalising anchors are equal ({lower}), so every score would be infinite")

    return (np.asarray(returns) - lower) / (upper - lower)


def iqm(scores: np.ndarray) -> float:
    return float(stats.trim_mean(np.asarray(scores).ravel(), proportiontocut=0.25))


def stratified_bootstrap_ci(scores_RT: np.ndarray,
                            statistic: Callable[[np.ndarray], float] = iqm,
                            num_resamples: int = 2000,
                            confidence: float = 0.95,
                            seed: int = 0,
                            ) -> tuple[float, tuple[float, float]]:
    scores_RT = np.asarray(scores_RT)

    num_runs, num_tasks = scores_RT.shape

    rng = np.random.default_rng(seed)
    run_idx = rng.integers(0, num_runs, size=(num_resamples, num_runs, num_tasks))
    resampled = scores_RT[run_idx, np.arange(num_tasks)]
    boot = np.array([statistic(sample) for sample in resampled])
    tail = 100 * (1 - confidence) / 2

    return statistic(scores_RT), (float(np.percentile(boot, tail)), float(np.percentile(boot, 100 - tail)))
