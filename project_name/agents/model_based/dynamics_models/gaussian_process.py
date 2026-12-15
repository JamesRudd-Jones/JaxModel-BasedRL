from typing import Any, Callable, NamedTuple

import gpjax as gpx
from gpjax.parameters import val
import jax
import jax.numpy as jnp
import jax.random as jrandom
import optax

from project_name.agents.model_based.dynamics_models.dynamics_model_base import DynamicsModelBase, valid_size
from project_name.agents.model_based.dynamics_models.moment_matching import rbf_moments


class GPState(NamedTuple):
    models: Any  # GPJax ConjugateModel
    inputs_BOPA: jnp.ndarray
    targets_BO: jnp.ndarray
    valid_B: jnp.ndarray
    chol_OBB: jnp.ndarray
    weights_OB: jnp.ndarray
    inverse_OBB: jnp.ndarray
    in_mean: jnp.ndarray
    in_std: jnp.ndarray
    out_std: jnp.ndarray


class GaussianProcess(DynamicsModelBase):
    PREDICTS = "delta"

    def init(self, key):
        input_dim = self.obs_dim + self.action_dim

        def _build(_):
            kernel = gpx.kernels.RBF(lengthscale=jnp.ones(input_dim), variance=jnp.array(1.0))
            prior = gpx.gps.Prior(kernel=kernel, mean_function=gpx.mean_functions.Zero(),
                                  jitter=self.model_config.GP_JITTER)

            return prior * gpx.likelihoods.Gaussian(obs_stddev=jnp.array(0.1))

        models = jax.vmap(_build)(jnp.arange(self.obs_dim))
        valid_B = jnp.zeros(self.model_config.NUM_GP_POINTS, dtype=bool)

        return self._condition(models,
                               jnp.zeros((self.model_config.NUM_GP_POINTS, input_dim)),
                               jnp.zeros((self.model_config.NUM_GP_POINTS, self.obs_dim)),
                               valid_B,
                               jnp.zeros(input_dim),
                               jnp.ones(input_dim),
                               jnp.ones(self.obs_dim))

    @staticmethod
    def _pad(inputs_BOPA, targets_BO, valid_B):
        far_B1 = 1e6 * (1.0 + jnp.arange(valid_B.shape[0]))[:, None]

        return jnp.where(valid_B[:, None], inputs_BOPA, far_B1), jnp.where(valid_B[:, None], targets_BO, 0.0)

    def _condition(self, models, inputs_BOPA, targets_BO, valid_B, in_mean, in_std, out_std):
        inputs_BOPA, targets_BO = self._pad(inputs_BOPA, targets_BO, valid_B)

        def _factors(model, target_B):
            posterior = model.condition(gpx.Dataset(inputs_BOPA, target_B[:, None]))

            return posterior.cholesky_factor, posterior.representer_weights[:, 0]

        chol_OBB, weights_OB = jax.vmap(_factors, in_axes=(0, 1))(models, targets_BO)
        inverse_OBB = jax.vmap(lambda chol_BB: jax.scipy.linalg.cho_solve((chol_BB, True), jnp.eye(valid_B.shape[0]))
                               )(chol_OBB)
        inverse_OBB = jnp.where(valid_B[:, None] & valid_B[None, :], inverse_OBB, 0.0)

        return GPState(models, inputs_BOPA, targets_BO, valid_B, chol_OBB, weights_OB, inverse_OBB, in_mean, in_std,
                       out_std)

    def fit(self, model_state, buffer, buffer_state, key):
        select_key, fit_key = jrandom.split(key)
        data = buffer_state.experience
        capacity = data["obs"].shape[1]
        stored_B = jnp.arange(capacity) < valid_size(buffer_state)
        score_B = jnp.where(stored_B, jrandom.uniform(select_key, (capacity,)), -1.0)
        score_B = jnp.pad(score_B, (0, max(self.model_config.NUM_GP_POINTS - capacity, 0)), constant_values=-1.0)
        score_B, index_B = jax.lax.top_k(score_B, self.model_config.NUM_GP_POINTS)
        valid_B = score_B >= 0.0
        rows_BZ = {name: data[name][0][jnp.minimum(index_B, capacity - 1)].astype(jnp.float64)
                   for name in ("obs", "action", "delta_obs")}

        return self.fit_data(model_state, jnp.concatenate([rows_BZ["obs"], rows_BZ["action"]], axis=-1),
                             rows_BZ["delta_obs"], valid_B, fit_key)

    def fit_data(self, model_state, obsact_BOPA, delta_BO, valid_B, key):
        count = jnp.maximum(valid_B.sum(), 1)

        def _moments(x_BZ):
            mean_Z = jnp.where(valid_B[:, None], x_BZ, 0.0).sum(axis=0) / count

            return mean_Z, jnp.sqrt(jnp.where(valid_B[:, None], (x_BZ - mean_Z) ** 2, 0.0).sum(axis=0) / count) + 1e-6

        in_mean, in_std = _moments(obsact_BOPA)
        out_std = jnp.sqrt(jnp.where(valid_B[:, None], delta_BO ** 2, 0.0).sum(axis=0) / count) + 1e-6  # zero mean GP
        inputs_BOPA, targets_BO = self._pad((obsact_BOPA - in_mean) / in_std, delta_BO / out_std, valid_B)
        num_padding = valid_B.shape[0] - valid_B.sum()

        def _loss(model, dataset):
            diagonal = (val(model.prior.kernel.variance) + val(model.likelihood.obs_stddev) ** 2
                        + self.model_config.GP_JITTER)
            padding = 0.5 * num_padding * jnp.log(2.0 * jnp.pi * diagonal)

            return -(gpx.objectives.conjugate_mll(model, dataset) + padding) / count

        def _fit(model, target_B):
            return gpx.fit(model=model,
                           objective=_loss,
                           train_data=gpx.Dataset(inputs_BOPA, target_B[:, None]),
                           optim=optax.adam(self.model_config.GP_LR),
                           num_iters=self.model_config.GP_FIT_STEPS,
                           key=key,
                           verbose=False,
                           safe=False)

        models, nll_OG = jax.vmap(_fit, in_axes=(0, 1))(model_state.models, targets_BO)
        model_state = self._condition(models, inputs_BOPA, targets_BO, valid_B, in_mean, in_std, out_std)

        return model_state, {"model_nll": nll_OG[:, -1].mean()}

    def _hypers(self, model_state):
        models = model_state.models
        return (val(models.prior.kernel.lengthscale), val(models.prior.kernel.variance),
                val(models.likelihood.obs_stddev) ** 2 + self.model_config.GP_JITTER)

    def _normalise(self, model_state, obsact_BOPA):
        return (obsact_BOPA - model_state.in_mean) / model_state.in_std

    def predict(self, model_state, obsact_BOPA):
        x_BOPA = self._normalise(model_state, obsact_BOPA)

        def _predict(model, chol_BB, weights_B):
            cross_MB = model.prior.kernel.cross_covariance(x_BOPA, model_state.inputs_BOPA)
            solved_BM = jax.scipy.linalg.solve_triangular(chol_BB, cross_MB.T, lower=True)

            return cross_MB @ weights_B, val(model.prior.kernel.variance) - jnp.square(solved_BM).sum(axis=0)

        mean_OB, var_OB = jax.vmap(_predict)(model_state.models, model_state.chol_OBB, model_state.weights_OB)

        return mean_OB.T * model_state.out_std, jnp.maximum(var_OB.T, 1e-12) * model_state.out_std ** 2

    def predict_mean(self, model_state, obsact_BOPA):
        x_BOPA = self._normalise(model_state, obsact_BOPA)

        def _predict(model, weights_B):
            return model.prior.kernel.cross_covariance(x_BOPA, model_state.inputs_BOPA) @ weights_B

        return jax.vmap(_predict)(model_state.models, model_state.weights_OB).T * model_state.out_std

    def add_inputs(self, model_state, obsact_LOPA, valid_L):
        extra_LOPA, _ = self._pad(self._normalise(model_state, obsact_LOPA), jnp.zeros((valid_L.shape[0], 1)), valid_L)
        extra_LOPA = jnp.where(valid_L[:, None], extra_LOPA, -extra_LOPA)  # away from the data's own padding
        inputs_BPLOPA = jnp.concatenate([model_state.inputs_BOPA, extra_LOPA])
        noise_O = self._hypers(model_state)[2]

        def _factor(model, noise):
            gram = model.prior.kernel.cross_covariance(inputs_BPLOPA, inputs_BPLOPA)
            return jnp.linalg.cholesky(gram + noise * jnp.eye(gram.shape[0]))

        return inputs_BPLOPA, jax.vmap(_factor)(model_state.models, noise_O)

    def joint_entropy(self, model_state, inputs_BOPA, chol_OBB, obsact_SOPA):
        x_SOPA = self._normalise(model_state, obsact_SOPA)
        noise_O = self._hypers(model_state)[2] + 1e-5

        def _entropy(model, chol_BB, noise):
            kernel = model.prior.kernel
            solved_BS = jax.scipy.linalg.solve_triangular(chol_BB, kernel.cross_covariance(inputs_BOPA, x_SOPA),
                                                          lower=True)
            cov_SS = kernel.cross_covariance(x_SOPA, x_SOPA) - solved_BS.T @ solved_BS

            return 0.5 * jnp.linalg.slogdet(cov_SS + noise * jnp.eye(cov_SS.shape[0]))[1]

        return jax.vmap(_entropy)(model_state.models, chol_OBB, noise_O).sum()

    def sample_delta(self, model_state, obs_UBO, action_UBA, key):
        inputs_UBOPA = jnp.concatenate([obs_UBO, action_UBA], axis=-1).astype(jnp.float64)
        mean_UBO, var_UBO = jax.vmap(self.predict, in_axes=(None, 0))(model_state, inputs_UBOPA)
        noise_O = self._hypers(model_state)[2] * model_state.out_std ** 2

        return mean_UBO + jnp.sqrt(var_UBO + noise_O) * jrandom.normal(key, mean_UBO.shape, mean_UBO.dtype)

    def sample_functions(self, model_state, num_samples: int, key) -> Callable:
        sample_fns = []

        for o, sample_key in enumerate(jrandom.split(key, self.obs_dim)):
            model = jax.tree.map(lambda x, o=o: x[o], model_state.models)
            dataset = gpx.Dataset(model_state.inputs_BOPA, model_state.targets_BO[:, o, None])
            sample_fns.append(model.condition(dataset).sample_approx(num_samples, sample_key,
                                                                     self.model_config.GP_FEATURES))

        def _sample(obsact_BOPA):
            x_BOPA = self._normalise(model_state, obsact_BOPA)

            return jnp.stack([sample_fn(x_BOPA) for sample_fn in sample_fns], axis=1) * model_state.out_std[:, None]

        return _sample

    def predict_moments(self, model_state, mean_OPA, cov_OPAOPA):
        lengthscale_OOPA, variance_O, noise_O = self._hypers(model_state)
        in_std, out_std, valid_B = model_state.in_std, model_state.out_std, model_state.valid_B
        mean_O, cov_OO, gain_OPAO, Q_OBB = rbf_moments(jnp.where(valid_B[:, None], model_state.inputs_BOPA, 0.0),
                                                       jnp.where(valid_B, model_state.weights_OB, 0.0),
                                                       lengthscale_OOPA,
                                                       variance_O,
                                                       self._normalise(model_state, mean_OPA),
                                                       cov_OPAOPA / jnp.outer(in_std, in_std))
        explained_O = (model_state.inverse_OBB * Q_OBB).sum(axis=(1, 2))
        cov_OO = cov_OO + jnp.diag(variance_O - explained_O + noise_O)

        return mean_O * out_std, cov_OO * jnp.outer(out_std, out_std), gain_OPAO * out_std / in_std[:, None]
