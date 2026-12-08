import flax.linen as nn
from flax.linen.initializers import constant
import jax.numpy as jnp


class Actor(nn.Module):
    action_dim: int
    hidden_size: int = 64
    init_log_std: float = -1.0
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, obs_BO):
        obs_BO = obs_BO.astype(self.dtype)

        actor = nn.Dense(self.hidden_size, bias_init=constant(0.0), dtype=self.dtype, param_dtype=self.dtype)(obs_BO)
        actor = nn.elu(actor)
        actor = nn.LayerNorm(dtype=self.dtype, param_dtype=self.dtype)(actor)
        actor = nn.Dense(self.hidden_size, bias_init=constant(0.0), dtype=self.dtype, param_dtype=self.dtype)(actor)
        actor = nn.elu(actor)
        actor = nn.LayerNorm(dtype=self.dtype, param_dtype=self.dtype)(actor)

        mean_BA = nn.Dense(self.action_dim, bias_init=constant(0.0), dtype=self.dtype, param_dtype=self.dtype)(actor)
        log_std_A = self.param("log_std", constant(self.init_log_std), (self.action_dim,), self.dtype)

        return mean_BA, jnp.broadcast_to(log_std_A, mean_BA.shape)


class Critic(nn.Module):
    hidden_size: int = 64
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, obs_BO):
        obs_BO = obs_BO.astype(self.dtype)

        critic = nn.Dense(self.hidden_size, bias_init=constant(0.0), dtype=self.dtype, param_dtype=self.dtype)(obs_BO)
        critic = nn.elu(critic)
        critic = nn.LayerNorm(dtype=self.dtype, param_dtype=self.dtype)(critic)
        critic = nn.Dense(self.hidden_size, bias_init=constant(0.0), dtype=self.dtype, param_dtype=self.dtype)(critic)
        critic = nn.elu(critic)
        critic = nn.LayerNorm(dtype=self.dtype, param_dtype=self.dtype)(critic)
        critic = nn.Dense(1, bias_init=constant(0.0), dtype=self.dtype, param_dtype=self.dtype)(critic)

        return jnp.squeeze(critic, axis=-1)
