import flax.linen as nn
from flax.linen.initializers import constant
import jax.numpy as jnp


class QNetwork(nn.Module):
    num_action_choices: int
    hidden_size: int = 128
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, obs_BO):
        obs_BO = obs_BO.astype(self.dtype)

        q = nn.Dense(self.hidden_size, bias_init=constant(0.0), dtype=self.dtype, param_dtype=self.dtype)(obs_BO)
        q = nn.relu(q)
        q = nn.Dense(self.hidden_size, bias_init=constant(0.0), dtype=self.dtype, param_dtype=self.dtype)(q)
        q = nn.relu(q)
        q_BC = nn.Dense(self.num_action_choices, bias_init=constant(0.0), dtype=self.dtype, param_dtype=self.dtype)(q)

        return q_BC
