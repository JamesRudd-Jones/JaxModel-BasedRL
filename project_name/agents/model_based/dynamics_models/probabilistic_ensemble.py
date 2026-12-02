from typing import NamedTuple

import flax.linen as nn
from flax.linen.initializers import constant
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import jax.random as jrandom
import optax

from project_name.agents.model_based.dynamics_models.dynamics_model_base import DynamicsModelBase
from project_name.agents.model_based.dynamics_models.dynamics_model_base import valid_size


class Normaliser(NamedTuple):
    in_mean: jnp.ndarray
    in_std: jnp.ndarray
    out_mean: jnp.ndarray
    out_std: jnp.ndarray


class EnsembleState(NamedTuple):
    train_state: TrainState
    normaliser: Normaliser


class GaussianNetwork(nn.Module):
    obs_dim: int
    hidden_size: int = 200
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, inputs_BOPA):
        x = nn.Dense(self.hidden_size, bias_init=constant(0.0), dtype=self.dtype, param_dtype=self.dtype)(inputs_BOPA)
        x = nn.swish(x)
        x = nn.Dense(self.hidden_size, bias_init=constant(0.0), dtype=self.dtype, param_dtype=self.dtype)(x)
        x = nn.swish(x)
        x = nn.Dense(self.hidden_size, bias_init=constant(0.0), dtype=self.dtype, param_dtype=self.dtype)(x)
        x = nn.swish(x)
        out = nn.Dense(2 * self.obs_dim, bias_init=constant(0.0), dtype=self.dtype, param_dtype=self.dtype)(x)
        mean_BO, raw_logvar_BO = jnp.split(out, 2, axis=-1)

        max_logvar = self.param("max_logvar", nn.initializers.constant(0.5), (self.obs_dim,), self.dtype)
        min_logvar = self.param("min_logvar", nn.initializers.constant(-10.0), (self.obs_dim,), self.dtype)
        logvar_BO = max_logvar - nn.softplus(max_logvar - raw_logvar_BO)
        logvar_BO = min_logvar + nn.softplus(logvar_BO - min_logvar)

        return mean_BO, logvar_BO


class ProbabilisticEnsemble(DynamicsModelBase):
    """
    PETS's model: an ensemble of Gaussian networks trained by negative log likelihood
    """
    PREDICTS = "delta"

    def __init__(self, obs_dim, action_dim, model_config, dtype=jnp.float32, apply_delta=None, obs_difference=None):
        super().__init__(obs_dim, action_dim, model_config, dtype, apply_delta, obs_difference)
        self.num_members = model_config.NUM_MEMBERS
        self.network = GaussianNetwork(obs_dim=obs_dim, hidden_size=model_config.MODEL_HIDDEN_SIZE, dtype=dtype)
        self.tx = optax.adamw(model_config.MODEL_LR, weight_decay=model_config.MODEL_WEIGHT_DECAY)

    def init(self, key):
        inputs_BOPA = jnp.zeros((1, self.obs_dim + self.action_dim), dtype=self.dtype)
        params = jax.vmap(lambda k: self.network.init(k, inputs_BOPA))(jrandom.split(key, self.num_members))
        input_dim = self.obs_dim + self.action_dim
        normaliser = Normaliser(in_mean=jnp.zeros(input_dim, self.dtype),
                                in_std=jnp.ones(input_dim, self.dtype),
                                out_mean=jnp.zeros(self.obs_dim, self.dtype),
                                out_std=jnp.ones(self.obs_dim, self.dtype))

        return EnsembleState(train_state=TrainState.create(apply_fn=self.network.apply, params=params, tx=self.tx),
                             normaliser=normaliser)

    def _normaliser(self, buffer_state):
        data = buffer_state.experience
        valid_B = jnp.arange(data["obs"].shape[1]) < valid_size(buffer_state)
        inputs_BOPA = jnp.concatenate([data["obs"][0], data["action"][0]], axis=-1)
        targets_BO = data["delta_obs"][0]

        def stats(x_BZ):
            count = valid_B.sum()
            mean_Z = jnp.where(valid_B[:, None], x_BZ, 0.0).sum(0) / count
            var_Z = jnp.where(valid_B[:, None], (x_BZ - mean_Z) ** 2, 0.0).sum(0) / count

            return mean_Z, jnp.sqrt(var_Z) + 1e-6

        in_mean, in_std = stats(inputs_BOPA)
        out_mean, out_std = stats(targets_BO)

        return Normaliser(in_mean, in_std, out_mean, out_std)

    def fit(self, model_state, buffer, buffer_state, key):
        normaliser = self._normaliser(buffer_state)
        train_state = model_state.train_state

        def member_loss(params, batch):
            inputs_BOPA = jnp.concatenate([batch["obs"], batch["action"]], axis=-1)
            inputs_BOPA = (inputs_BOPA - normaliser.in_mean) / normaliser.in_std
            targets_BO = (batch["delta_obs"] - normaliser.out_mean) / normaliser.out_std
            mean_BO, logvar_BO = self.network.apply(params, inputs_BOPA)
            nll = (jnp.square(mean_BO - targets_BO) * jnp.exp(-logvar_BO) + logvar_BO).mean()
            bounds = 0.01 * (params["params"]["max_logvar"].sum() - params["params"]["min_logvar"].sum())

            return nll + bounds, nll

        def step(train_state, step_key):
            batches = jax.vmap(lambda k: buffer.sample(buffer_state, k).experience)(
                jrandom.split(step_key, self.num_members))
            (_, nll_U), grads = jax.vmap(jax.value_and_grad(member_loss, has_aux=True))(train_state.params, batches)

            return train_state.apply_gradients(grads=grads), nll_U.mean()

        train_state, nll_G = jax.lax.scan(step, train_state, jrandom.split(key, self.model_config.FIT_STEPS))

        return EnsembleState(train_state=train_state, normaliser=normaliser), {"model_nll": nll_G[-1]}

    def sample_delta(self, model_state, obs_UBO, action_UBA, key):
        normaliser = model_state.normaliser
        inputs_UBOPA = (jnp.concatenate([obs_UBO, action_UBA], axis=-1).astype(self.dtype)
                      - normaliser.in_mean) / normaliser.in_std
        mean_UBO, logvar_UBO = jax.vmap(self.network.apply)(model_state.train_state.params, inputs_UBOPA)
        sample_UBO = mean_UBO + jnp.exp(0.5 * logvar_UBO) * jrandom.normal(key, mean_UBO.shape, dtype=mean_UBO.dtype)

        return sample_UBO * normaliser.out_std + normaliser.out_mean
