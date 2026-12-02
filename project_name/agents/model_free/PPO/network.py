import distrax
import flax.linen as nn
from flax.linen.initializers import constant
from flax.linen.initializers import orthogonal
import jax.numpy as jnp
import numpy as np


class ActorCritic(nn.Module):
    action_dim: int  # number of action choices if discrete
    discrete: bool
    hidden_size: int = 64
    activation: str = "tanh"
    dtype: jnp.dtype = jnp.float32  # params and computation, saves computational overhead from float64 obs

    @nn.compact
    def __call__(self, obs_BO):
        if self.activation == "relu":
            activation = nn.relu
        else:
            activation = nn.tanh

        obs_BO = obs_BO.astype(self.dtype)

        actor = nn.Dense(self.hidden_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0),
                         dtype=self.dtype, param_dtype=self.dtype)(obs_BO)
        actor = activation(actor)
        actor = nn.Dense(self.hidden_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0),
                         dtype=self.dtype, param_dtype=self.dtype)(actor)
        actor = activation(actor)
        actor_out = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0),
                             dtype=self.dtype, param_dtype=self.dtype)(actor)

        if self.discrete:
            pi = distrax.Categorical(logits=actor_out)
        else:
            actor_log_std_A = self.param("log_std", nn.initializers.zeros, (self.action_dim,), self.dtype)
            pi = distrax.MultivariateNormalDiag(actor_out, jnp.exp(actor_log_std_A))

        critic = nn.Dense(self.hidden_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0),
                          dtype=self.dtype, param_dtype=self.dtype)(obs_BO)
        critic = activation(critic)
        critic = nn.Dense(self.hidden_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0),
                          dtype=self.dtype, param_dtype=self.dtype)(critic)
        critic = activation(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0),
                          dtype=self.dtype, param_dtype=self.dtype)(critic)

        return pi, jnp.squeeze(critic, axis=-1)
