import jax
import jax.numpy as jnp
import jax.random as jrandom

from project_name.agents.model_free.model_free_base import ModelFreeBase


class RANDOMAgent(ModelFreeBase):

    def create_train_state(self, key):
        return jnp.zeros(()), self.init_memory(self.config.NUM_ENVS)

    def act(self, train_state, mem_state, obs_NO, key, deterministic=False):
        action_NA = jax.vmap(self.action_space.sample)(jrandom.split(key, obs_NO.shape[0]))

        return mem_state, action_NA

    def update(self, train_state, mem_state, traj_batch_LN, key):
        return train_state, mem_state, {}
