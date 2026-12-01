from bifurcagym import analysis
import jax.numpy as jnp

from project_name.agents.known_model.known_model_base import KnownModelBase


class ZEROAgent(KnownModelBase):
    """
    Zero control so an uncontrolled system
    """

    def __init__(self, env, env_params, config, key):
        super().__init__(env, env_params, config, key)

        zero_action_A = analysis.zero_action(env, env_params)

        if not self.discrete_action and hasattr(env, "normalise_action"):
            zero_action_A = env.normalise_action(zero_action_A, env_params)

        self.zero_action_A = zero_action_A

    def create_train_state(self, key):
        return jnp.zeros(()), self.init_memory(self.config.NUM_ENVS)

    def policy(self, train_state, mem_state, obs_NO, env_state_N, key, deterministic=False):
        return mem_state, jnp.broadcast_to(self.zero_action_A, (obs_NO.shape[0],) + self.zero_action_A.shape)
