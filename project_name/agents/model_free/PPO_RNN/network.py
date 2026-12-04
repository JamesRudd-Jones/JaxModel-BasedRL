import functools

import distrax
import flax.linen as nn
from flax.linen.initializers import constant
from flax.linen.initializers import orthogonal
import jax.numpy as jnp
import numpy as np


class ScannedGRU(nn.Module):
    hidden_size: int
    dtype: jnp.dtype = jnp.float32

    @functools.partial(nn.scan, variable_broadcast="params", in_axes=0, out_axes=0, split_rngs={"params": False})
    @nn.compact
    def __call__(self, hstate_NH, inputs):
        embedding_NZ, reset_N = inputs
        hstate_NH = jnp.where(reset_N[:, None], jnp.zeros_like(hstate_NH), hstate_NH)
        hstate_NH, out_NH = nn.GRUCell(features=self.hidden_size, dtype=self.dtype, param_dtype=self.dtype)(hstate_NH,
                                                                                                           embedding_NZ)

        return hstate_NH, out_NH


class ActorCriticRNN(nn.Module):
    action_dim: int
    discrete: bool
    hidden_size: int = 64
    gru_size: int = 64
    activation: str = "tanh"
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, hstate_NH, obs_LNO, reset_LN):
        if self.activation == "relu":
            activation = nn.relu
        else:
            activation = nn.tanh

        obs_LNO = obs_LNO.astype(self.dtype)

        embedding = nn.Dense(self.hidden_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0),
                             dtype=self.dtype, param_dtype=self.dtype)(obs_LNO)
        embedding = activation(embedding)
        hstate_NH, embedding = ScannedGRU(self.gru_size, dtype=self.dtype)(hstate_NH.astype(self.dtype),
                                                                           (embedding, reset_LN))

        actor = nn.Dense(self.hidden_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0),
                         dtype=self.dtype, param_dtype=self.dtype)(embedding)
        actor = activation(actor)
        actor_out = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0),
                             dtype=self.dtype, param_dtype=self.dtype)(actor)

        if self.discrete:
            pi = distrax.Categorical(logits=actor_out)
        else:
            actor_log_std_A = self.param("log_std", nn.initializers.zeros, (self.action_dim,), self.dtype)
            pi = distrax.MultivariateNormalDiag(actor_out, jnp.exp(actor_log_std_A))

        critic = nn.Dense(self.hidden_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0),
                          dtype=self.dtype, param_dtype=self.dtype)(embedding)
        critic = activation(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0),
                          dtype=self.dtype, param_dtype=self.dtype)(critic)

        return hstate_NH, pi, jnp.squeeze(critic, axis=-1)
