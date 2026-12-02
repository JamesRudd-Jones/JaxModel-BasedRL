from typing import Any, Callable, Dict, Tuple

import chex
import jax.numpy as jnp


class DynamicsModelBase:
    """
    Setup for ensembles defined by the U suffix, a single model has num_members=1

    A model predicts either the change in obs (PREDICTS="delta": ensembles, PILCO) or the next obs itself
    (PREDICTS="next_obs": neural operators, latent world models, Koopman), implements that one of sample_delta and
    sample_next_obs, and gets the other for free. apply_delta wraps periodic dims, obs_difference takes the short way
    round them, so neither kind of model has to learn the wrap
    """
    num_members: int = 1
    PREDICTS: str = "delta"

    def __init__(self, obs_dim: int, action_dim: int, model_config, dtype=jnp.float32,
                 apply_delta: Callable = None, obs_difference: Callable = None):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.model_config = model_config
        self.dtype = dtype
        self.apply_delta = apply_delta if apply_delta is not None else lambda obs, delta: obs + delta
        self.obs_difference = obs_difference if obs_difference is not None else lambda nobs, obs: nobs - obs

    def init(self, key: chex.PRNGKey) -> Any:
        raise NotImplementedError

    def fit(self, model_state: Any, buffer, buffer_state, key: chex.PRNGKey) -> Tuple[Any, Dict[str, chex.Array]]:
        """
        Called after each batch of new data. buffer is the flashbax item buffer of {"obs", "action", "delta_obs",
        "next_obs"} and buffer_state its state: sample minibatches with buffer.sample, or read buffer_state.experience
        in full
        """
        raise NotImplementedError

    def sample_delta(self, model_state: Any, obs_UBO: chex.Array, action_UBA: chex.Array, key: chex.PRNGKey
                     ) -> chex.Array:
        if self.PREDICTS == "delta":
            raise NotImplementedError
        return self.obs_difference(self.sample_next_obs(model_state, obs_UBO, action_UBA, key), obs_UBO)

    def sample_next_obs(self, model_state: Any, obs_UBO: chex.Array, action_UBA: chex.Array, key: chex.PRNGKey
                        ) -> chex.Array:
        if self.PREDICTS == "next_obs":
            raise NotImplementedError
        return self.apply_delta(obs_UBO, self.sample_delta(model_state, obs_UBO, action_UBA, key).astype(obs_UBO.dtype))


def obs_ops(env, env_params) -> Tuple[Callable, Callable]:
    """apply_delta and obs_difference for env, both shape agnostic so they work on (U, B, O) arrays"""
    space = env.observation_space(env_params)
    periodic = getattr(env, "periodic_dim", None)
    periodic_O = jnp.zeros(space.shape, dtype=bool) if periodic is None else jnp.asarray(periodic, dtype=bool)
    period_O = jnp.broadcast_to(jnp.asarray(space.high) - jnp.asarray(space.low), space.shape)

    def apply_delta(obs, delta):
        return env.apply_delta_obs(obs, delta, env_params)

    def obs_difference(nobs, obs):
        delta = nobs - obs
        wrapped = jnp.remainder(delta + period_O / 2, period_O) - period_O / 2
        return jnp.where(periodic_O, wrapped, delta)

    return apply_delta, obs_difference


def valid_size(buffer_state) -> chex.Array:
    capacity = buffer_state.experience["obs"].shape[1]

    return jnp.where(buffer_state.is_full, capacity, buffer_state.current_index)
