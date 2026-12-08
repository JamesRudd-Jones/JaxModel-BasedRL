import flax.linen as nn
from flax.linen.initializers import constant
import jax.numpy as jnp


class DeterministicActor(nn.Module):
    action_dim: int
    hidden_size: int = 256
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, obs_BO):
        obs_BO = obs_BO.astype(self.dtype)

        actor = nn.Dense(self.hidden_size, bias_init=constant(0.0), dtype=self.dtype, param_dtype=self.dtype)(obs_BO)
        actor = nn.relu(actor)
        actor = nn.Dense(self.hidden_size, bias_init=constant(0.0), dtype=self.dtype, param_dtype=self.dtype)(actor)
        actor = nn.relu(actor)
        actor = nn.Dense(self.action_dim, bias_init=constant(0.0), dtype=self.dtype, param_dtype=self.dtype)(actor)

        return jnp.tanh(actor)
