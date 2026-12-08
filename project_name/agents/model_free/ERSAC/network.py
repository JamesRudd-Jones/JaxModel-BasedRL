import distrax
import flax.linen as nn
from flax.linen.initializers import constant
from flax.linen.initializers import orthogonal
import jax.numpy as jnp
import numpy as np


class ActorCritic(nn.Module):
    num_action_choices: int
    hidden_size: int = 64
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, obs_BO):
        obs_BO = obs_BO.astype(self.dtype)

        actor = nn.tanh(nn.Dense(self.hidden_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0),
                                 dtype=self.dtype, param_dtype=self.dtype)(obs_BO))
        actor = nn.tanh(nn.Dense(self.hidden_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0),
                                 dtype=self.dtype, param_dtype=self.dtype)(actor))

        critic = nn.tanh(nn.Dense(self.hidden_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0),
                                  dtype=self.dtype, param_dtype=self.dtype)(obs_BO))
        critic = nn.tanh(nn.Dense(self.hidden_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0),
                                  dtype=self.dtype, param_dtype=self.dtype)(critic))

        logits_BC = nn.Dense(self.num_action_choices, kernel_init=orthogonal(0.01), bias_init=constant(0.0),
                             dtype=self.dtype, param_dtype=self.dtype)(actor)

        value_B = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0),
                           dtype=self.dtype, param_dtype=self.dtype)(critic)

        return distrax.Categorical(logits=logits_BC), jnp.squeeze(value_B, axis=-1)


class RewardNet(nn.Module):
    hidden_size: int = 64
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, obs_BO, action_onehot_BC):
        x = jnp.concatenate((obs_BO, action_onehot_BC), axis=-1).astype(self.dtype)

        x = nn.relu(nn.Dense(self.hidden_size, dtype=self.dtype, param_dtype=self.dtype)(x))
        x = nn.relu(nn.Dense(self.hidden_size, dtype=self.dtype, param_dtype=self.dtype)(x))

        return jnp.squeeze(nn.Dense(1, dtype=self.dtype, param_dtype=self.dtype)(x), axis=-1)
