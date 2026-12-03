from typing import Callable

from bifurcagym import analysis
import jax
import jax.numpy as jnp
import jax.random as jrandom
from ml_collections import config_dict


def get_icem_config():
    """
    iCEM: Pinneri et al. 2020, "Sample-efficient Cross-Entropy Method for Real-time Planning". Refits the sampling
    distribution to the top ELITES and executes the best sequence's first action
    """
    config = config_dict.ConfigDict()
    config.HORIZON = 30
    config.POPULATION = 64  # first iteration, shrinks by POP_DECAY each iteration down to 2 * ELITES
    config.ELITES = 8
    config.ITERATIONS = 3
    config.POP_DECAY = 1.25
    config.KEEP_ELITES_FRAC = 0.3  # of the previous iteration's elites added to the next population
    config.NOISE_BETA = 2.0  # coloured noise exponent, 0 is white, 2 is smooth (Brownian like) in time
    config.INIT_STD = 0.5  # in normalised action units
    config.MOMENTUM = 0.1  # weight of the previous mean and std when refitting to the elites
    config.TEMPERATURE = 1.0  # MPPI only, done so both planners share same keys

    return config


def get_mppi_config():
    """
    MPPI: Williams et al. 2017, "Information Theoretic MPC for Model-Based Reinforcement Learning". Every sample weighted
    by exp(score / TEMPERATURE) with the std at INIT_STD and the weighted mean's first action executed. Classic MPPI is
    a single iteration of white noise; ITERATIONS and NOISE_BETA can be raised to be similar to iCEM
    """
    config = get_icem_config()
    config.ITERATIONS = 1
    config.NOISE_BETA = 0.0
    config.TEMPERATURE = 1.0  # lambda, in units of the population's score std so it is comparable across envs

    return config


def get_icem_search_space(trial):
    return {"HORIZON": trial.suggest_categorical("HORIZON", [10, 20, 30, 50, 100]),
            "NOISE_BETA": trial.suggest_categorical("NOISE_BETA", [0.0, 1.0, 2.0, 3.0]),
            "INIT_STD": trial.suggest_categorical("INIT_STD", [0.1, 0.25, 0.5, 1.0]),
            "POP_DECAY": trial.suggest_categorical("POP_DECAY", [1.0, 1.25, 1.5]),
            }


def get_mppi_search_space(trial):
    return {"HORIZON": trial.suggest_categorical("HORIZON", [10, 20, 30, 50, 100]),
            "INIT_STD": trial.suggest_categorical("INIT_STD", [0.1, 0.25, 0.5, 1.0]),
            "TEMPERATURE": trial.suggest_float("TEMPERATURE", 0.03, 3.0, log=True),
            }


def coloured_noise(key, beta: float, num_samples: int, horizon: int, action_dim: int):
    """
    JAX implementation of Gaussian (1/f)**beta noise.

    Based on the algorithm in: Timmer, J. and Koenig, M.: On generating power law noise.
    Astron. Astrophys. 300, 707-710 (1995)
    """
    freqs = jnp.fft.rfftfreq(horizon)
    freqs = freqs.at[0].set(1.0 / horizon)  # the lowest frequency stands in for f = 0
    scale = freqs ** (-beta / 2.0)

    real_key, imag_key = jrandom.split(key)
    shape = (num_samples, action_dim, freqs.shape[0])
    real = jrandom.normal(real_key, shape) * scale
    imag = jrandom.normal(imag_key, shape) * scale

    # Set imaginary part of Nyquist freq to 0 and multiply real part by sqrt(2)
    imag = imag.at[..., 0].set(0.0)
    real = real.at[..., 0].multiply(jnp.sqrt(2.0))  # DC component must be real

    if horizon % 2 == 0:
        imag = imag.at[..., -1].set(0.0)
        real = real.at[..., -1].multiply(jnp.sqrt(2.0))

    weights = scale[1:].at[-1].multiply((1 + horizon % 2) / 2.0)
    sigma = 2.0 * jnp.sqrt(jnp.sum(weights ** 2)) / horizon
    noise = jnp.fft.irfft(real + 1j * imag, n=horizon, axis=-1) / sigma  # Transform to time domain and normalise

    return jnp.swapaxes(noise, 1, 2)


class ICEMPlanner:
    """
    iCEM / MPPI, sampling based planning over action sequences in normalised action units. PLANNER="icem" refits to the
    top elites, PLANNER="mppi" weights every sample by exp(score / temperature); everything else (coloured noise, shift
    initialisation, the objective) is shared. The caller's objective_fn(actions_BSA, key) -> scores_B (higher is better)
    sets what signal is to be optimised as this makes it general for many algorithms, e.g.: the return on the true env
    for the ORACLE, the return under a learnt model for PETS, and an information gain for TIP
    """

    def __init__(self, planner_config, env, env_params, action_dim: int, action_space):
        self.config = planner_config
        self.action_dim = action_dim
        self.mppi = planner_config.PLANNER == "mppi"

        u_star_A = analysis.zero_action(env, env_params)

        if hasattr(env, "normalise_action"):
            u_star_A = env.normalise_action(u_star_A, env_params)

        self.u_star_A = jnp.asarray(u_star_A, dtype=jnp.float64)

        self.low_A = jnp.broadcast_to(jnp.asarray(action_space.low), (action_dim,))
        self.high_A = jnp.broadcast_to(jnp.asarray(action_space.high), (action_dim,))

        # iteration sizes are static so the unrolled loop compiles to fixed shapes
        self.population_sizes = [max(int(planner_config.POPULATION * planner_config.POP_DECAY ** -r),
                                     2 * planner_config.ELITES) for r in range(planner_config.ITERATIONS)]
        self.num_kept = int(planner_config.KEEP_ELITES_FRAC * planner_config.ELITES)

    def init_mean(self, num_envs: int):
        return jnp.broadcast_to(self.u_star_A, (num_envs, self.config.HORIZON, self.action_dim))

    def reset_mean(self, mean_NSA, done_N):
        return jnp.where(done_N[:, None, None], self.init_mean(done_N.shape[0]), mean_NSA)

    def plan(self, objective_fn: Callable, mean_SA, key):
        """
        Returns the action to take now, the shifted plan to start from next step, and info with the best sequence found
        and its score (TIP uses the planned trajectory rather than just the first action)
        """
        config = self.config
        std_SA = jnp.full_like(mean_SA, config.INIT_STD)
        best_SA, best_return = mean_SA, -jnp.inf
        elites_ISA = None
        rollout_key, *iteration_keys = jrandom.split(key, config.ITERATIONS + 1)

        for r, population in enumerate(self.population_sizes):
            noise_BSA = coloured_noise(iteration_keys[r], config.NOISE_BETA, population, config.HORIZON,
                                       self.action_dim)
            candidates_BSA = jnp.clip(mean_SA + std_SA * noise_BSA, self.low_A, self.high_A)
            if r > 0 and self.num_kept > 0:
                candidates_BSA = jnp.concatenate([candidates_BSA, elites_ISA[:self.num_kept]])
            if r == config.ITERATIONS - 1:
                candidates_BSA = jnp.concatenate([candidates_BSA, mean_SA[None]])

            returns_B = objective_fn(candidates_BSA, rollout_key)  # common random numbers across iterations
            elite_returns_I, elite_idx = jax.lax.top_k(returns_B, config.ELITES)
            elites_ISA = candidates_BSA[elite_idx]

            if self.mppi:
                weights_B = jax.nn.softmax(returns_B / (config.TEMPERATURE * returns_B.std() + 1e-8))
                weighted_SA = jnp.einsum("b,bsa->sa",weights_B, candidates_BSA)
                mean_SA = config.MOMENTUM * mean_SA + (1 - config.MOMENTUM) * weighted_SA
            else:
                mean_SA = config.MOMENTUM * mean_SA + (1 - config.MOMENTUM) * elites_ISA.mean(axis=0)
                std_SA = config.MOMENTUM * std_SA + (1 - config.MOMENTUM) * elites_ISA.std(axis=0)

            improved = elite_returns_I[0] > best_return
            best_SA = jnp.where(improved, elites_ISA[0], best_SA)
            best_return = jnp.where(improved, elite_returns_I[0], best_return)

        shifted_mean_SA = jnp.concatenate([mean_SA[1:], self.u_star_A[None]])  # shift initialisation for the next step

        # MPPI carries out the weighted mean's first action whereas iCEM the best sequence found
        action_A = mean_SA[0] if self.mppi else best_SA[0]

        return action_A, shifted_mean_SA, {"best_sequence": best_SA, "best_score": best_return}
