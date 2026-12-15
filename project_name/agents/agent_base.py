from typing import Any, Tuple

import chex
import jax
import jax.numpy as jnp

from project_name.utils import MemoryState


class AgentBase:
    """
    - train_state: everything the agent keeps between updates (network params, optimiser state, a replay buffer...)
    - mem_state: per env memory carried between steps, a MemoryState with a leading N axis
    """
    family: str = None
    resets_every_update: bool = False  # True starts each update's rollout from a fresh env reset as PILCO's trials do

    def __init__(self, env, env_params, config):
        self.env = env
        self.env_params = env_params
        self.config = config
        self.agent_config = config.AGENT_CONFIG

        self.obs_dim = env.observation_space(env_params).shape[0]
        self.action_space = env.action_space(env_params)
        self.discrete_action = not hasattr(self.action_space, "low")
        self.action_dim = 1 if self.discrete_action else self.action_space.shape[0]
        self.num_action_choices = self.action_space.n if self.discrete_action else None

        if "NETWORK_DTYPE" in self.agent_config:
            self.network_dtype = jnp.dtype(self.agent_config.NETWORK_DTYPE)

            if self.network_dtype == jnp.float64 and not jax.config.jax_enable_x64:
                raise ValueError("NETWORK_DTYPE=float64 needs x64")

    @staticmethod
    def adjust_run_config(config):
        return config

    def create_train_state(self, key: chex.PRNGKey) -> Tuple[Any, MemoryState]:
        raise NotImplementedError

    def init_memory(self, num_envs: int) -> MemoryState:
        return MemoryState(hstate=jnp.zeros((num_envs, 1)), extras={})

    def reset_memory(self, mem_state: MemoryState, done_N: chex.Array) -> MemoryState:
        return mem_state

    def act(self,
            train_state: Any,
            mem_state: MemoryState,
            obs_NO: chex.Array,
            key: chex.PRNGKey,
            deterministic: bool = False,
            ) -> Tuple[MemoryState, chex.Array]:
        raise NotImplementedError

    def policy(self,
               train_state: Any,
               mem_state: MemoryState,
               obs_NO: chex.Array,
               env_state_N: Any,
               key: chex.PRNGKey,
               deterministic: bool = False,
               ) -> Tuple[MemoryState, chex.Array]:
        return self.act(train_state, mem_state, obs_NO, key, deterministic)
