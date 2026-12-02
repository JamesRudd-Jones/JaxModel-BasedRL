import flax.linen as nn
from flax.linen.initializers import constant
import jax.numpy as jnp


class Actor(nn.Module):
    action_dim: int
    hidden_size: int = 256
    log_std_min: float = -20.0
    log_std_max: float = 2.0
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, obs_BO):
        obs_BO = obs_BO.astype(self.dtype)

        actor = nn.Dense(self.hidden_size, bias_init=constant(0.0), dtype=self.dtype, param_dtype=self.dtype)(obs_BO)
        actor = nn.relu(actor)
        actor = nn.Dense(self.hidden_size, bias_init=constant(0.0), dtype=self.dtype, param_dtype=self.dtype)(actor)
        actor = nn.relu(actor)
        mean_BA = nn.Dense(self.action_dim, bias_init=constant(0.0), dtype=self.dtype, param_dtype=self.dtype)(actor)
        log_std_BA = nn.Dense(self.action_dim, bias_init=constant(0.0), dtype=self.dtype, param_dtype=self.dtype)(actor)
        log_std_BA = jnp.clip(log_std_BA, self.log_std_min, self.log_std_max)

        return mean_BA, log_std_BA


class Critic(nn.Module):
    hidden_size: int = 256
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, obs_BO, action_BA):
        obs_action_BOPA = jnp.concatenate([obs_BO.astype(self.dtype), action_BA.astype(self.dtype)], axis=-1)

        critic = nn.Dense(self.hidden_size, bias_init=constant(0.0), dtype=self.dtype, param_dtype=self.dtype)(
            obs_action_BOPA)
        critic = nn.relu(critic)
        critic = nn.Dense(self.hidden_size, bias_init=constant(0.0), dtype=self.dtype, param_dtype=self.dtype)(critic)
        critic = nn.relu(critic)
        critic = nn.Dense(1, bias_init=constant(0.0), dtype=self.dtype, param_dtype=self.dtype)(critic)

        return jnp.squeeze(critic, axis=-1)


class EnsembleCritic(nn.Module):
    num_critics: int = 2
    hidden_size: int = 256
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, obs_BO, action_BA):
        ensemble = nn.vmap(Critic,
                           variable_axes={"params": 0},
                           split_rngs={"params": True},
                           in_axes=None,
                           out_axes=0,
                           axis_size=self.num_critics)

        return ensemble(hidden_size=self.hidden_size, dtype=self.dtype)(obs_BO, action_BA)
